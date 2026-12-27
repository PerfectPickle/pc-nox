r"""graph/uncertainty.py

Post-Settle Diagonal Laplace / Gauss–Newton State Uncertainty &
Open-Loop Multi-Particle Expected Free Energy (EFE) Rollouts (Pillar 3).

Complements Pillar 1 (`precision.py`) and Pillar 2 (`bayesian_heads.py`) to
expose all four quantities required for Active Inference planning without
disturbing `GraphModel`'s fast deterministic online perception loop
(`settle_scan`, `HEP`, `bPC`, `DPC`, `tPC-H` eligibility traces):

1. **Post-Settle Diagonal State Uncertainty (`estimate_state_uncertainty`):**
   Around settled states $z^*$, estimates per-unit diagonal posterior
   precision $\Lambda_{z_\ell}^{\text{post}}$ and variance
   $\Sigma_{z_\ell} = (\Lambda_{z_\ell}^{\text{post}})^{-1}$ via:
     * `"exact_ggn"`: Exact Generalized Gauss–Newton diagonal
       $\operatorname{diag}(J_r(z^*)^\top J_r(z^*))$ over the whitened
       prediction-error residual vector $r(z)$ (guaranteed strictly positive
       definite, exact Kalman posterior precision for linear-Gaussian graphs).
     * `"hutchinson_ggn"`: Matrix-free Rademacher VJP estimator
       $\frac{1}{P}\sum_{p=1}^P (J_r(z^*)^\top v_p)^2$ ($\mathcal{O}(P)$ VJPs
       independent of latent dimension $D$; scales to deep conv stacks).
     * `"exact_hessian"`: True diagonal Hessian $\operatorname{diag}(\nabla_z^2 E(z^*))$
       clamped at `min_precision`.

2. **Open-Loop Multi-Particle Rollouts (`rollout_particles`):**
   Runs $K$ parallel particles forward via `jax.vmap` + `jax.lax.scan`,
   combining initial state draws $z_0^{(k)} \sim q(z_0)$, Pillar-1 predicted
   heteroscedastic precisions, Pillar-2 trajectory-level posterior weight draws
   $\mathbf{W}^{(k)} \sim q(\mathbf{W})$, and optional Tier-3 `W-MCAHN`
   branch-aware multimodal continuations.

3. **Active Inference Expected Free Energy (`compute_efe`, `evaluate_action_sequences`,
   `plan_cem_efe`):**
   Decomposes $G(\pi)$ into Pragmatic Risk, Expected Ambiguity, State
   Information Gain (Salience, $\ge 0$ via Gaussian law of total variance), and
   Parameter Information Gain (Novelty, $\ge 0$ from Pillar-2 Bayesian/Dirichlet
   heads), with a pure-JAX CEM planner over action sequences.
"""

import math
from math import prod
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .bayesian_heads import (
    BayesianHeadConfig,
    BayesianLinearHeadState,
    DirichletSwitchState,
    apply_sampled_bayesian_weights,
    dirichlet_bmr_posterior,
    dirichlet_model_ig,
    dirichlet_switch_ig,
    extract_graph_features,
    gaussian_bmr_posterior,
    gaussian_model_ig,
    predict_bayesian_linear_head,
    sample_bayesian_linear_head_weights,
)
from .model import AttentionGains, GraphModel, States

LAPLACE_METHODS = ("auto", "exact_ggn", "hutchinson_ggn", "exact_hessian")


class StateUncertainty(NamedTuple):
    """Diagonal Gaussian posterior $q(z) = \\mathcal{N}(\\mu, \\operatorname{diag}(\\sigma^2))$
    estimated around settled `GraphModel` states."""
    mean: States
    precision: States
    variance: States
    std: States
    entropy: Dict[str, Array]


class ParticleRollout(NamedTuple):
    """Open-loop multi-particle imagination trajectories of leading shape `(K, H, ...)`."""
    states: States
    obs_preds: Dict[str, Array]
    obs_precisions: Dict[str, Array]
    head_samples: Dict[str, Array]
    head_means: Dict[str, Array]
    head_param_ig: Dict[str, Array]
    head_aleatoric_var: Dict[str, Array]


class EFEBreakdown(NamedTuple):
    """Decomposed Active Inference Expected Free Energy $G(\\pi)$ (lower is better)."""
    total: Array
    pragmatic_risk: Array
    expected_ambiguity: Array
    state_ig: Array
    param_ig: Array
    per_step: Dict[str, Array]
    model_ig: Optional[Array] = None


class CEMPlanResult(NamedTuple):
    """Result of pure-JAX Cross-Entropy Method EFE planning."""
    best_actions: Array     # (H, action_dim)
    best_efe: Array         # () scalar
    mean_actions: Array     # (H, action_dim)
    std_actions: Array      # (H, action_dim)
    breakdown: EFEBreakdown


# --------------------------------------------------------------------------- #
# Flat-vector pack / unpack helpers for inferred states
# --------------------------------------------------------------------------- #

def _pack_states(states: States, names: Sequence[str]) -> Array:
    return jnp.concatenate([jnp.reshape(states[n], (-1,)) for n in names])


def _unpack_states(vec: Array, names: Sequence[str], shapes: Sequence[Tuple[int, ...]]) -> States:
    out: States = {}
    offset = 0
    for name, shape in zip(names, shapes):
        size = int(prod(shape))
        out[name] = jnp.reshape(vec[offset:offset + size], shape)
        offset += size
    return out


# --------------------------------------------------------------------------- #
# 1. Post-Settle Diagonal Laplace / Generalized Gauss-Newton Uncertainty
# --------------------------------------------------------------------------- #

def estimate_state_uncertainty(
    model: GraphModel,
    states_prev: States,
    states_curr: States,
    observation: Optional[Mapping[str, Array]] = None,
    control_input: Optional[Array] = None,
    *,
    method: str = "auto",
    n_probes: int = 32,
    min_precision: float = 1e-4,
    auto_exact_threshold: int = 256,
    modulator_gates: Optional[Mapping[str, Array]] = None,
    external_priors: Optional[Mapping[str, Tuple[Array, Array]]] = None,
    attention_gains: Optional[AttentionGains] = None,
    key: Optional[PRNGKeyArray] = None,
) -> StateUncertainty:
    r"""Estimate diagonal posterior state precision & variance around settled states $z^*$.

    Runs *after* `settle_scan` / `settle_diffrax` so it introduces zero overhead
    or disturbance to online settling, `HEP`, `bPC`, `DPC`, or `tPC-H` traces.

    Args:
        model: `GraphModel`.
        states_prev: Previous-step states dict (`{}` for static graphs).
        states_curr: Settled inferred states $z^*$.
        observation: Clamped observations at the current step (or `None`).
        control_input: Optional external control input.
        method:
            - `"auto"`: `"exact_ggn"` when total inferred state dim $\le$
              `auto_exact_threshold`, else `"hutchinson_ggn"`.
            - `"exact_ggn"`: Exact diagonal of $J_r(z^*)^\top J_r(z^*)$ (strictly
              SPD; matches exact Kalman posterior precision for linear-Gaussian graphs).
            - `"hutchinson_ggn"`: Unbiased Rademacher VJP estimator using `n_probes`
              parallel probes (dimension-independent cost; ideal for deep conv stacks).
            - `"exact_hessian"`: True diagonal Hessian of `model.energy_fn`,
              clamped below by `min_precision`.
        n_probes: Number of Rademacher probes for `"hutchinson_ggn"`.
        min_precision: Positive floor preventing zero/negative variance.
        auto_exact_threshold: Total inferred dimension cutoff for `"auto"`.
        modulator_gates, external_priors, attention_gains: Same optional arguments
            used during settling.
        key: PRNG key required when `method="hutchinson_ggn"` (or `"auto"` above
            threshold); defaults to `jr.PRNGKey(0)` if omitted.

    Returns:
        `StateUncertainty(mean, precision, variance, std, entropy)`.
    """
    if method not in LAPLACE_METHODS:
        raise ValueError(f"method must be one of {LAPLACE_METHODS}, got {method!r}")
    if min_precision <= 0.0:
        raise ValueError(f"min_precision must be > 0, got {min_precision}")

    inferred_names = tuple(s.name for s in model.inferred_specs(observation) if s.name in states_curr)
    if not inferred_names:
        return StateUncertainty(mean=dict(states_curr), precision={}, variance={}, std={}, entropy={})
    inferred_shapes = tuple(states_curr[n].shape for n in inferred_names)
    z0_flat = _pack_states(states_curr, inferred_names)
    total_dim = z0_flat.shape[0]

    resolved_method = (
        ("exact_ggn" if total_dim <= auto_exact_threshold else "hutchinson_ggn")
        if method == "auto"
        else method
    )

    if resolved_method == "exact_hessian":
        def energy_flat(z_vec: Array) -> Array:
            s_dict = _unpack_states(z_vec, inferred_names, inferred_shapes)
            return model.energy_fn(
                states_prev, s_dict, observation, control_input,
                modulator_gates=modulator_gates,
                external_priors=external_priors,
                attention_gains=attention_gains,
            )

        hess = jax.jacfwd(jax.grad(energy_flat))(z0_flat)
        diag_prec_flat = jnp.maximum(jnp.diag(hess), min_precision)
    else:
        # Freeze effective precisions at z* (stop_gradient) for true Gauss-Newton curvature.
        obs_map = observation or {}
        curr0 = {**states_curr, **obs_map}
        fixed_precs = {
            spec.name: {
                k: jax.lax.stop_gradient(jnp.asarray(v.effective, dtype=z0_flat.dtype))
                for k, v in model._node_path_weights(
                    spec, curr0, modulator_gates=modulator_gates, attention_gains=attention_gains,
                ).items()
            }
            for spec in model.config.node_specs
            if not (spec.clamped and spec.name not in curr0)
        }
        # For cross-entropy nodes, precompute frozen softmax probabilities p* at z*
        preds0, _ = model.predict(states_prev, states_curr, control_input, observation, modulator_gates=modulator_gates)
        fixed_ce_probs = {
            spec.name: jax.lax.stop_gradient(jax.nn.softmax(preds0[spec.name].predictions["td"]))
            for spec in model.config.node_specs
            if (not (spec.clamped and spec.name not in curr0))
            and model.config.get(spec, "energy") == "ce"
            and "td" in preds0[spec.name].predictions
        }

        def residual_flat(z_vec: Array) -> Array:
            s_dict = _unpack_states(z_vec, inferred_names, inferred_shapes)
            preds, _ = model.predict(states_prev, s_dict, control_input, observation, modulator_gates=modulator_gates)
            curr = {**s_dict, **obs_map}
            parts = []
            for spec in model.config.node_specs:
                if spec.clamped and spec.name not in curr:
                    continue
                energy_name = model.config.get(spec, "energy")
                p_weights = fixed_precs[spec.name]
                if energy_name == "ce" and spec.name in fixed_ce_probs:
                    # Exact Fisher/GGN for categorical CE: H_logits = w * (diag(p) - p p^T).
                    # Whitened residual r_ce = sqrt(w * p) * (mu - sum_c p_c mu_c) satisfies
                    # J_{r_ce}^T J_{r_ce} = J_mu^T (w * (diag(p) - p p^T)) J_mu identically!
                    p_prob = fixed_ce_probs[spec.name]
                    mu = preds[spec.name].predictions["td"]
                    centered = mu - jnp.sum(p_prob * mu)
                    parts.append(jnp.reshape(jnp.sqrt(jnp.maximum(p_weights["td"] * p_prob, 0.0)) * centered, (-1,)))
                else:
                    for path, pred_arr in preds[spec.name].predictions.items():
                        sqrt_w = jnp.sqrt(jnp.maximum(p_weights[path], 0.0))
                        parts.append(jnp.reshape(sqrt_w * (curr[spec.name] - pred_arr), (-1,)))

                if external_priors is not None and spec.name in external_priors and spec.name in s_dict:
                    prior_target, prior_prec = external_priors[spec.name]
                    sqrt_pp = jnp.sqrt(jnp.maximum(jnp.asarray(prior_prec, dtype=z_vec.dtype), 0.0))
                    parts.append(jnp.reshape(sqrt_pp * (s_dict[spec.name] - prior_target), (-1,)))

                if spec.name in s_dict and model.config.activity_reg_type == "l2":
                    act_decay = float(model.config.get(spec, "activity_decay"))
                    if act_decay > 0.0:
                        # activity_reg L2 is coef * 0.5 * sum(z^2) or coef * sum(z^2): check penalties.py -> coef * 0.5 * sum(z^2)
                        parts.append(jnp.reshape(math.sqrt(act_decay) * s_dict[spec.name], (-1,)))

            if not parts:
                return jnp.zeros((1,), dtype=z_vec.dtype)
            return jnp.concatenate(parts)

        if resolved_method == "exact_ggn":
            jac = jax.jacfwd(residual_flat)(z0_flat)                      # (d_r, total_dim)
            diag_prec_flat = jnp.maximum(jnp.sum(jac * jac, axis=0), min_precision)
        else:
            # Matrix-free Hutchinson / Rademacher GGN diagonal: E[(J_r^T v)^2] = diag(J_r^T J_r)
            rng_key = jr.PRNGKey(0) if key is None else key
            r0, vjp_fn = jax.vjp(residual_flat, z0_flat)
            probes = jr.rademacher(rng_key, (int(n_probes), r0.shape[0]), dtype=z0_flat.dtype)
            vjp_vals = jax.vmap(lambda v: vjp_fn(v)[0])(probes)           # (n_probes, total_dim)
            diag_prec_flat = jnp.maximum(jnp.mean(vjp_vals * vjp_vals, axis=0), min_precision)

    prec_dict = _unpack_states(diag_prec_flat, inferred_names, inferred_shapes)
    var_dict = {n: 1.0 / prec_dict[n] for n in inferred_names}
    std_dict = {n: jnp.sqrt(var_dict[n]) for n in inferred_names}
    const = math.log(2.0 * math.pi * math.e)
    ent_dict = {n: 0.5 * jnp.sum(const + jnp.log(var_dict[n])) for n in inferred_names}
    return StateUncertainty(
        mean=dict(states_curr),
        precision=prec_dict,
        variance=var_dict,
        std=std_dict,
        entropy=ent_dict,
    )


def sample_state_posterior(
    uncertainty: StateUncertainty,
    *,
    key: PRNGKeyArray,
    n_samples: int = 1,
) -> States:
    """Draw `n_samples` independent samples from diagonal Gaussian `StateUncertainty`."""
    names = tuple(uncertainty.mean.keys())
    keys = jr.split(key, len(names))
    out: States = {}
    for name, k in zip(names, keys):
        mu = uncertainty.mean[name]
        if name in uncertainty.std:
            eps = jr.normal(k, (n_samples,) + mu.shape, dtype=mu.dtype)
            out[name] = mu[None, ...] + eps * uncertainty.std[name][None, ...]
        else:
            out[name] = jnp.broadcast_to(mu[None, ...], (n_samples,) + mu.shape)
    return out


# --------------------------------------------------------------------------- #
# 2. Open-Loop Multi-Particle Rollouts (GraphModel + Pillar 1 + Pillar 2 + W-MCAHN)
# --------------------------------------------------------------------------- #

def rollout_particles(
    model: GraphModel,
    states_init: States,
    *,
    horizon: Optional[int] = None,
    control_seq: Optional[Array] = None,
    key: PRNGKeyArray,
    n_particles: int = 16,
    state_uncertainty: Optional[StateUncertainty] = None,
    latent_noise_scale: float = 0.0,
    bayesian_heads: Optional[
        Mapping[str, Tuple[BayesianLinearHeadState, BayesianHeadConfig, Sequence[str]]]
    ] = None,
    wmcahn_memory: Optional[Tuple[Any, Any, Sequence[str]]] = None,
    wmcahn_branch_k: int = 4,
    wmcahn_blend: float = 1.0,
    wmcahn_action_scale: float = 1.0,
    modulator_gates: Optional[Mapping[str, Array]] = None,
    attention_gains: Optional[AttentionGains] = None,
) -> ParticleRollout:
    r"""Run $K$ open-loop imagination particles in parallel (`jax.vmap` + `jax.lax.scan`).

    Propagates:
      * Initial latent uncertainty from `state_uncertainty` (Pillar 3 Laplace).
      * Optional latent transition noise scaled by Pillar-1 precisions
        (`latent_noise_scale / sqrt(pi_td)`).
      * Trajectory-consistent posterior weight draws $\mathbf{W}^{(k)} \sim q(\mathbf{W})$
        and exact closed-form Parameter IG from attached Pillar-2 `bayesian_heads`.
      * Optional Tier-3 `W-MCAHN` multimodal branch sampling (`query_top_k_branches`)
        when `wmcahn_memory=(mem_state, mem_cfg, latent_nodes)` is supplied.

    Returns:
        `ParticleRollout` with leading axes `(n_particles, horizon, ...)`.
    """
    if control_seq is not None:
        h_steps = int(control_seq.shape[0])
        if horizon is not None and horizon != h_steps:
            raise ValueError(f"horizon ({horizon}) != control_seq.shape[0] ({h_steps})")
    elif horizon is not None:
        h_steps = int(horizon)
    else:
        raise ValueError("either `horizon` or `control_seq` must be provided")
    if h_steps < 1 or n_particles < 1:
        raise ValueError(f"horizon ({h_steps}) and n_particles ({n_particles}) must be >= 1")

    k_init, k_heads, k_roll = jr.split(key, 3)

    # 1. Initialise K particles from state_uncertainty (or replicate states_init)
    if state_uncertainty is not None:
        s0_batch = sample_state_posterior(state_uncertainty, key=k_init, n_samples=n_particles)
    else:
        s0_batch = jax.tree_util.tree_map(
            lambda a: jnp.broadcast_to(a[None, ...], (n_particles,) + a.shape),
            states_init,
        )

    # 2. Sample K trajectory-consistent weight matrices for each Pillar-2 Bayesian head
    head_specs = dict(bayesian_heads or {})
    head_names = tuple(head_specs.keys())
    sampled_weights: Dict[str, Array] = {}
    if head_names:
        h_keys = jr.split(k_heads, len(head_names))
        for h_name, hk in zip(head_names, h_keys):
            h_state, h_cfg, _ = head_specs[h_name]
            sampled_weights[h_name] = sample_bayesian_linear_head_weights(
                h_state, h_cfg, key=hk, n_samples=n_particles,
            )

    # Lazy import W-MCAHN helpers only if memory is provided (keeps graph/ decoupled from memory/)
    if wmcahn_memory is not None:
        from pc_nox.memory.episodic import pack_context, unpack_context
        from pc_nox.memory.whitened_sequence import query_top_k_branches
        wm_state, wm_cfg, wm_nodes = wmcahn_memory
    else:
        wm_state = wm_cfg = wm_nodes = None

    clamped_obs_names = tuple(
        s.name for s in model.config.clamped if "td" in model.nodes[s.name].prediction_keys
    )
    unclamped_names = tuple(s.name for s in model.config.unclamped)

    def _roll_one_particle(s_prev_0: States, w_particle: Dict[str, Array], p_key: PRNGKeyArray):
        step_keys = jr.split(p_key, h_steps)

        def _step(s_prev: States, xs):
            ctrl_t, step_key = xs
            # Top-down open-loop prior sweep (observation=None)
            s_next = model.init_activities(
                s_prev, ctrl_t, observation=None, direction="td", modulator_gates=modulator_gates,
            )

            # Optional Tier-3 W-MCAHN branch-aware multimodal jump
            # Automatically appends `ctrl_t` when W-MCAHN was initialised with
            # action-conditioned keys (`keys.shape[1] > q_prev.shape[0]`).
            if wm_state is not None:
                step_key, k_br = jr.split(step_key)
                q_prev = pack_context(s_prev, wm_nodes)
                if ctrl_t is not None and wm_state.keys.shape[1] > q_prev.shape[0]:
                    q_prev = jnp.concatenate([
                        q_prev,
                        jnp.asarray(wmcahn_action_scale, dtype=q_prev.dtype) * jnp.reshape(ctrl_t, (-1,)),
                    ])
                br = query_top_k_branches(wm_state, q_prev, k=wmcahn_branch_k, config=wm_cfg)
                br_idx = jr.categorical(k_br, jnp.log(jnp.maximum(br.probs, 1e-12)))
                chosen_lat = br.values[br_idx]
                unpacked = unpack_context(model, chosen_lat, wm_nodes)
                s_next = {
                    n: (
                        jnp.where(
                            br.hit,
                            (1.0 - wmcahn_blend) * s_next[n] + wmcahn_blend * unpacked[n],
                            s_next[n],
                        )
                        if n in unpacked
                        else s_next[n]
                    )
                    for n in s_next
                }

            # Optional latent process noise scaled by Pillar-1 top-down precision
            if latent_noise_scale > 0.0:
                precs_lat = model.predict_precisions(
                    s_next, observation=None, modulator_gates=modulator_gates, attention_gains=attention_gains,
                )
                n_keys = jr.split(step_key, len(unclamped_names))
                noisy = {}
                for n, nk in zip(unclamped_names, n_keys):
                    pi_n = precs_lat.get(n, {}).get("td", jnp.ones_like(s_next[n]))
                    sigma_n = latent_noise_scale / jnp.sqrt(jnp.maximum(pi_n, 1e-6))
                    noisy[n] = s_next[n] + sigma_n * jr.normal(nk, s_next[n].shape, dtype=s_next[n].dtype)
                s_next = noisy

            # Predict observations & effective observation precisions
            _, y_hat = model.predict(
                s_prev, s_next, ctrl_t, observation=None, modulator_gates=modulator_gates,
            )
            obs_preds_t = {n: y_hat[n] for n in clamped_obs_names}
            all_precs_t = model.predict_precisions(
                s_next, observation=None, modulator_gates=modulator_gates, attention_gains=attention_gains,
            )
            obs_precs_t = {
                n: all_precs_t[n]["td"]
                for n in clamped_obs_names
                if "td" in all_precs_t.get(n, {})
            }

            # Evaluate Pillar-2 Bayesian heads (sampled output + exact epistemic IG)
            h_samps_t: Dict[str, Array] = {}
            h_means_t: Dict[str, Array] = {}
            h_ig_t: Dict[str, Array] = {}
            h_alea_t: Dict[str, Array] = {}
            for h_name in head_names:
                h_state, h_cfg, feat_nodes = head_specs[h_name]
                feat = extract_graph_features(s_next, feat_nodes)
                pred = predict_bayesian_linear_head(h_state, feat, h_cfg)
                h_samps_t[h_name] = apply_sampled_bayesian_weights(w_particle[h_name], feat, h_cfg.use_bias)
                h_means_t[h_name] = pred.mean
                h_ig_t[h_name] = pred.param_ig
                h_alea_t[h_name] = pred.aleatoric_var

            return s_next, (s_next, obs_preds_t, obs_precs_t, h_samps_t, h_means_t, h_ig_t, h_alea_t)

        ctrl_xs = control_seq if control_seq is not None else None
        if ctrl_xs is None:
            _, traj = jax.lax.scan(lambda st, k_t: _step(st, (None, k_t)), s_prev_0, step_keys)
        else:
            _, traj = jax.lax.scan(_step, s_prev_0, (ctrl_xs, step_keys))
        return traj

    p_keys = jr.split(k_roll, n_particles)
    states_tr, obs_p_tr, obs_pr_tr, hs_tr, hm_tr, hig_tr, hal_tr = jax.vmap(_roll_one_particle)(
        s0_batch, sampled_weights, p_keys,
    )
    return ParticleRollout(
        states=states_tr,
        obs_preds=obs_p_tr,
        obs_precisions=obs_pr_tr,
        head_samples=hs_tr,
        head_means=hm_tr,
        head_param_ig=hig_tr,
        head_aleatoric_var=hal_tr,
    )


# --------------------------------------------------------------------------- #
# 3. Expected Free Energy (EFE) Scoring & Pure-JAX CEM Action Planner
# --------------------------------------------------------------------------- #

def compute_efe(
    rollout: ParticleRollout,
    *,
    preference_fn: Optional[Callable[[Dict[str, Array], States, Dict[str, Array]], Array]] = None,
    target_obs: Optional[Mapping[str, Array]] = None,
    preference_precision: Union[float, Mapping[str, Union[float, Array]]] = 1.0,
    obs_nodes: Optional[Sequence[str]] = None,
    dirichlet_head: Optional[Tuple[DirichletSwitchState, Optional[Array]]] = None,
    dirichlet_bmr: Optional[Tuple[Array, Array, Optional[Array], Optional[Array]]] = None,
    gaussian_bmr: Optional[
        Mapping[str, Tuple[BayesianLinearHeadState, BayesianHeadConfig, Sequence[str], Array]]
    ] = None,
    discount: float = 0.99,
    w_pragmatic: float = 1.0,
    w_ambiguity: float = 0.0,
    w_state_ig: float = 1.0,
    w_param_ig: float = 1.0,
    w_model_ig: float = 0.0,
    entropy_coupled_model_ig: bool = False,
) -> EFEBreakdown:
    r"""Compute Active Inference Expected Free Energy $G(\pi)$ from a `ParticleRollout`.

    Decomposes per-step EFE (lower is better):
      * **Pragmatic risk:** $-\mathbb{E}_k[\ln p(o_\tau^{(k)} \mid C)]$ from
        `preference_fn(obs_tau, states_tau, head_samples_tau) -> (K,)` (log-preference)
        or Gaussian goal risk $\frac{1}{2}\sum_n \pi_{C, n} \|o_{n, \tau}^{(k)} - o_n^\star\|^2$.
      * **Expected ambiguity:** $\frac{1}{2}\sum_{n, i} \mathbb{E}_k[\log(2\pi e / \pi_{n, \tau, i}^{(k)})]$.
      * **State Information Gain (Salience, $\ge 0$):**
        $\frac{1}{2}\sum_{n, i} \log\!\big(1 + \operatorname{Var}_k(\hat{o}_{n, \tau, i}^{(k)}) / \mathbb{E}_k[1/\pi_{n, \tau, i}^{(k)}]\big)$.
      * **Parameter Information Gain (Novelty, $\ge 0$):**
        Sum of Pillar-2 `head_param_ig` across all attached Bayesian heads (+ optional
        Dirichlet switch IG).

    Note on `w_ambiguity`:
      By default `w_ambiguity=0.0` so the objective implements the standard
      `Risk - State_IG - Param_IG` decomposition (remembering that State IG already
      subtracts Expected Ambiguity from Predictive Entropy:
      $I(s; o) = H[q(o)] - \mathbb{E}[H[p(o|s)]]$). Set `w_ambiguity > 0` to
      additionally penalise entering high-ambiguity (noisy/occluded) regimes directly.
    """
    any_arr = next(iter(rollout.states.values()))
    horizon = any_arr.shape[1]
    selected_obs = tuple(obs_nodes) if obs_nodes is not None else tuple(rollout.obs_preds.keys())
    const = math.log(2.0 * math.pi * math.e)

    # 1. Expected Ambiguity & State IG across horizon (vectorised over time axis=1)
    ambig_steps = jnp.zeros((horizon,), dtype=any_arr.dtype)
    state_ig_steps = jnp.zeros((horizon,), dtype=any_arr.dtype)
    for n in selected_obs:
        preds_kh = rollout.obs_preds[n]                                   # (K, H, ...)
        precs_kh = rollout.obs_precisions.get(n, jnp.ones_like(preds_kh)) # (K, H, ...)
        var_alea_kh = 1.0 / jnp.maximum(precs_kh, 1e-6)
        mean_var_alea = jnp.mean(var_alea_kh, axis=0)                     # (H, ...)
        var_across_k = jnp.var(preds_kh, axis=0)                          # (H, ...)
        reduce_axes = tuple(range(1, mean_var_alea.ndim))

        ambig_n = 0.5 * jnp.sum(const + jnp.mean(jnp.log(var_alea_kh), axis=0), axis=reduce_axes)
        ig_n = 0.5 * jnp.sum(jnp.log1p(var_across_k / jnp.maximum(mean_var_alea, 1e-8)), axis=reduce_axes)
        ambig_steps = ambig_steps + ambig_n
        state_ig_steps = state_ig_steps + ig_n

    # 2. Parameter IG across attached Pillar-2 Bayesian heads
    param_ig_steps = jnp.zeros((horizon,), dtype=any_arr.dtype)
    for h_ig in rollout.head_param_ig.values():
        param_ig_steps = param_ig_steps + jnp.mean(h_ig, axis=0)          # (H,)
    if dirichlet_head is not None:
        d_state, d_ctx_weights = dirichlet_head
        d_ig = (
            dirichlet_switch_ig(d_state, context_weights=d_ctx_weights)
            if d_ctx_weights is not None
            else dirichlet_switch_ig(d_state)
        )
        param_ig_steps = param_ig_steps + d_ig

    # 2b. Model Information Gain (Active Reasoning via exact closed-form BMR)
    model_ig_steps = jnp.zeros((horizon,), dtype=any_arr.dtype)
    if dirichlet_bmr is not None:
        d_counts, d_reduced_priors, d_full_prior, d_ctx_w = dirichlet_bmr
        if d_ctx_w is not None and jnp.asarray(d_ctx_w).ndim == 2:
            # Per-step soft context weights (H, C)
            d_mig = jax.vmap(
                lambda cw: dirichlet_model_ig(
                    d_counts, d_reduced_priors, full_prior=d_full_prior, context_weights=cw,
                )
            )(d_ctx_w)
        else:
            d_mig = dirichlet_model_ig(
                d_counts, d_reduced_priors, full_prior=d_full_prior, context_weights=d_ctx_w,
            )
        if entropy_coupled_model_ig:
            bmr_cur = dirichlet_bmr_posterior(d_counts, d_reduced_priors, full_prior=d_full_prior)
            max_ent = max(math.log(max(int(jnp.asarray(d_reduced_priors).shape[0]), 2)), 1e-6)
            d_mig = d_mig * jnp.clip(bmr_cur.entropy / max_ent, 0.0, 1.0)
        model_ig_steps = model_ig_steps + d_mig

    if gaussian_bmr is not None:
        for h_state, h_cfg, feat_nodes, red_precs in gaussian_bmr.values():
            # Evaluate EIG over models across (K, H) imagined trajectory states
            def _mig_at_t(t_idx):
                def _mig_one_k(k_idx):
                    st_kt = {n: rollout.states[n][k_idx, t_idx] for n in feat_nodes}
                    feat = extract_graph_features(st_kt, feat_nodes)
                    return gaussian_model_ig(h_state, h_cfg, feat, red_precs)
                n_k = any_arr.shape[0]
                return jnp.mean(jax.vmap(_mig_one_k)(jnp.arange(n_k)))
            g_mig = jax.vmap(_mig_at_t)(jnp.arange(horizon))
            if entropy_coupled_model_ig:
                gbmr_cur = gaussian_bmr_posterior(h_state, h_cfg, red_precs)
                max_ent = max(math.log(max(int(jnp.asarray(red_precs).shape[0]), 2)), 1e-6)
                g_mig = g_mig * jnp.clip(gbmr_cur.entropy / max_ent, 0.0, 1.0)
            model_ig_steps = model_ig_steps + g_mig

    # 3. Pragmatic Risk across horizon
    if preference_fn is not None:
        def _risk_at_t(t_idx):
            obs_t = {k: v[:, t_idx] for k, v in rollout.obs_preds.items()}
            st_t = {k: v[:, t_idx] for k, v in rollout.states.items()}
            hs_t = {k: v[:, t_idx] for k, v in rollout.head_samples.items()}
            log_pref = preference_fn(obs_t, st_t, hs_t)                   # (K,)
            return -jnp.mean(log_pref)
        risk_steps = jax.vmap(_risk_at_t)(jnp.arange(horizon))
    elif target_obs is not None:
        risk_steps = jnp.zeros((horizon,), dtype=any_arr.dtype)
        for n, goal in target_obs.items():
            preds_kh = rollout.obs_preds[n]                               # (K, H, ...)
            prec_c = preference_precision[n] if isinstance(preference_precision, Mapping) else preference_precision
            goal_arr = jnp.asarray(goal, dtype=preds_kh.dtype)
            if goal_arr.ndim == preds_kh.ndim - 2:
                goal_arr = goal_arr[None, None, ...]
            elif goal_arr.ndim == preds_kh.ndim - 1:
                goal_arr = goal_arr[None, ...]
            sq = 0.5 * prec_c * (preds_kh - goal_arr) ** 2
            reduce_axes = tuple(range(2, sq.ndim))
            risk_steps = risk_steps + jnp.mean(jnp.sum(sq, axis=reduce_axes), axis=0)
    else:
        risk_steps = jnp.zeros((horizon,), dtype=any_arr.dtype)

    discounts = jnp.power(jnp.asarray(discount, dtype=any_arr.dtype), jnp.arange(horizon, dtype=any_arr.dtype))
    step_total = (
        w_pragmatic * risk_steps
        + w_ambiguity * ambig_steps
        - w_state_ig * state_ig_steps
        - w_param_ig * param_ig_steps
        - w_model_ig * model_ig_steps
    )
    return EFEBreakdown(
        total=jnp.sum(discounts * step_total),
        pragmatic_risk=jnp.sum(discounts * risk_steps),
        expected_ambiguity=jnp.sum(discounts * ambig_steps),
        state_ig=jnp.sum(discounts * state_ig_steps),
        param_ig=jnp.sum(discounts * param_ig_steps),
        per_step={
            "total": step_total,
            "pragmatic_risk": risk_steps,
            "expected_ambiguity": ambig_steps,
            "state_ig": state_ig_steps,
            "param_ig": param_ig_steps,
            "model_ig": model_ig_steps,
        },
        model_ig=jnp.sum(discounts * model_ig_steps),
    )


def evaluate_action_sequences(
    model: GraphModel,
    states_init: States,
    action_sequences: Array,
    *,
    key: PRNGKeyArray,
    n_particles: int = 8,
    state_uncertainty: Optional[StateUncertainty] = None,
    latent_noise_scale: float = 0.0,
    bayesian_heads: Optional[
        Mapping[str, Tuple[BayesianLinearHeadState, BayesianHeadConfig, Sequence[str]]]
    ] = None,
    wmcahn_memory: Optional[Tuple[Any, Any, Sequence[str]]] = None,
    wmcahn_branch_k: int = 4,
    wmcahn_blend: float = 1.0,
    wmcahn_action_scale: float = 1.0,
    modulator_gates: Optional[Mapping[str, Array]] = None,
    attention_gains: Optional[AttentionGains] = None,
    efe_kwargs: Optional[Mapping[str, Any]] = None,
) -> Tuple[Array, EFEBreakdown]:
    """Score `P` candidate action sequences of shape `(P, H, action_dim)` in parallel
    via `jax.vmap` over `rollout_particles` + `compute_efe`."""
    n_policies = action_sequences.shape[0]
    keys = jr.split(key, n_policies)
    efe_kw = dict(efe_kwargs or {})

    def _score_one(act_seq: Array, k: PRNGKeyArray) -> EFEBreakdown:
        roll = rollout_particles(
            model,
            states_init,
            control_seq=act_seq,
            key=k,
            n_particles=n_particles,
            state_uncertainty=state_uncertainty,
            latent_noise_scale=latent_noise_scale,
            bayesian_heads=bayesian_heads,
            wmcahn_memory=wmcahn_memory,
            wmcahn_branch_k=wmcahn_branch_k,
            wmcahn_blend=wmcahn_blend,
            wmcahn_action_scale=wmcahn_action_scale,
            modulator_gates=modulator_gates,
            attention_gains=attention_gains,
        )
        return compute_efe(roll, **efe_kw)

    breakdowns = jax.vmap(_score_one)(action_sequences, keys)
    return breakdowns.total, breakdowns


def plan_cem_efe(
    model: GraphModel,
    states_init: States,
    *,
    horizon: int,
    action_dim: int,
    key: PRNGKeyArray,
    n_candidates: int = 64,
    n_elites: int = 8,
    n_iters: int = 3,
    n_particles: int = 8,
    action_low: Union[float, Array] = -1.0,
    action_high: Union[float, Array] = 1.0,
    init_mean: Optional[Array] = None,
    init_std: Union[float, Array] = 0.5,
    min_std: float = 0.05,
    include_mean_candidate: bool = True,
    state_uncertainty: Optional[StateUncertainty] = None,
    latent_noise_scale: float = 0.0,
    bayesian_heads: Optional[
        Mapping[str, Tuple[BayesianLinearHeadState, BayesianHeadConfig, Sequence[str]]]
    ] = None,
    wmcahn_memory: Optional[Tuple[Any, Any, Sequence[str]]] = None,
    wmcahn_branch_k: int = 4,
    wmcahn_blend: float = 1.0,
    wmcahn_action_scale: float = 1.0,
    modulator_gates: Optional[Mapping[str, Array]] = None,
    attention_gains: Optional[AttentionGains] = None,
    efe_kwargs: Optional[Mapping[str, Any]] = None,
) -> CEMPlanResult:
    """Pure-JAX Cross-Entropy Method (CEM) Active Inference planner minimising EFE $G(\\pi)$.

    Iteratively samples `n_candidates` action sequences `(H, action_dim)`, scores
    them in parallel via `evaluate_action_sequences`, and refits a diagonal Gaussian
    proposal to the top `n_elites` lowest-EFE sequences.
    """
    if n_elites < 1 or n_elites > n_candidates:
        raise ValueError(f"n_elites ({n_elites}) must satisfy 1 <= n_elites <= n_candidates ({n_candidates})")
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}")

    mean0 = (
        jnp.zeros((horizon, action_dim), dtype=jnp.float32)
        if init_mean is None
        else jnp.asarray(init_mean, dtype=jnp.float32)
    )
    std0 = jnp.broadcast_to(
        jnp.asarray(init_std, dtype=jnp.float32), (horizon, action_dim),
    ).copy()
    a_lo = jnp.asarray(action_low, dtype=jnp.float32)
    a_hi = jnp.asarray(action_high, dtype=jnp.float32)
    iter_keys = jr.split(key, n_iters)

    def _cem_iter(carry, k_iter):
        mean, std = carry
        k_samp, k_eval = jr.split(k_iter)
        eps = jr.normal(k_samp, (n_candidates, horizon, action_dim), dtype=mean.dtype)
        seqs = jnp.clip(mean[None, :, :] + eps * std[None, :, :], a_lo, a_hi)
        if include_mean_candidate:
            seqs = seqs.at[0].set(jnp.clip(mean, a_lo, a_hi))
        totals, breakdowns = evaluate_action_sequences(
            model,
            states_init,
            seqs,
            key=k_eval,
            n_particles=n_particles,
            state_uncertainty=state_uncertainty,
            latent_noise_scale=latent_noise_scale,
            bayesian_heads=bayesian_heads,
            wmcahn_memory=wmcahn_memory,
            wmcahn_branch_k=wmcahn_branch_k,
            wmcahn_blend=wmcahn_blend,
            wmcahn_action_scale=wmcahn_action_scale,
            modulator_gates=modulator_gates,
            attention_gains=attention_gains,
            efe_kwargs=efe_kwargs,
        )
        elite_idx = jnp.argsort(totals)[:n_elites]
        elites = seqs[elite_idx]
        new_mean = jnp.mean(elites, axis=0)
        new_std = jnp.maximum(jnp.std(elites, axis=0), min_std)
        best_i = elite_idx[0]
        best_bd = jax.tree_util.tree_map(lambda a: a[best_i], breakdowns)
        return (new_mean, new_std), (seqs[best_i], totals[best_i], best_bd)

    (final_mean, final_std), (best_seqs, best_efes, best_bds) = jax.lax.scan(
        _cem_iter, (mean0, std0), iter_keys,
    )
    overall_best = jnp.argmin(best_efes)
    return CEMPlanResult(
        best_actions=best_seqs[overall_best],
        best_efe=best_efes[overall_best],
        mean_actions=final_mean,
        std_actions=final_std,
        breakdown=jax.tree_util.tree_map(lambda a: a[overall_best], best_bds),
    )
