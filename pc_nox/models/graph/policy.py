r"""graph/policy.py

Discrete Action Selection, Active Inference EFE Planning, Amortised Policies,
and Action-Conditioned Multi-Horizon / VFE Control for `GraphModel`.

Unifies five mathematically distinct discrete-action families on top of
`GraphModel`'s perception backbone (`tPC-H`, `tPC-E`, Orthogonal `DPC`,
`HEP`, `bPC`, Pillars 1–3 uncertainty, and 3-tier memory):

1. **Design A1 — Discrete Multi-Step EFE Rollout Planner (`plan_discrete_efe`)**:
   Extends Pillar 3 (`uncertainty.py`) to discrete actions $a \in \{0, \dots, A-1\}$
   with exact policy enumeration ($A^H \le P_{\max}$), discrete Categorical CEM
   (for larger $A, H$), optional action-repeat macro-actions, optional terminal
   bootstrap critic $G_{\text{term}}(z_H)$, and exact Active Inference marginal
   posterior $q(a_0) \propto \sum_{\pi:\,\pi_0=a_0} \exp(-\beta G(\pi) + \log p_{\text{habit}}(\pi))$.

2. **Design A2 — Amortised Habitual Policy & Differentiable Soft-Action Control
   (`DiscretePolicyHead`, `soft_action_imagination_loss`)**:
   System-1 discrete policy $\pi_\phi(a \mid z_t)$ supporting:
     * EFE distillation ($\operatorname{KL}(q_{\text{plan}} \,\|\, \pi_\phi)$),
     * Differentiable soft-action imagination feeding action probabilities
       $\pi_\phi(z_t) \in \Delta^{A-1}$ (or Straight-Through Gumbel-Softmax)
       directly into `TpchControlNode.control_input`!

3. **Design A3 — Direct Action-Conditioned Multi-Horizon Bayesian Controller
   (`BayesianActionHorizonBank`)**:
   Uses Pillar-2 conjugate Normal–Gamma `BayesianLinearHeadState` across
   `(action, horizon)` pairs to predict future interoceptive/exteroceptive
   outcomes AND closed-form Parameter Information Gain $\operatorname{IG}_{\text{param}}$
   in a single $O(A \cdot |\mathcal{H}|)$ pass — zero rollouts, zero particles,
   exact online RLS updates without catastrophic forgetting.

4. **Design A4 — Action-Conditioned Multi-Horizon VFE Prediction (`compute_decomposed_vfe`)**:
   Tracks decomposed exteroceptive vs. interoceptive live VFE from `GraphModel`
   so `BayesianActionHorizonBank` (or `DeltaTFiLMHead`) can directly forecast
   future VFE $\hat{F}_{t+h}(z_t, a)$ across log-spaced horizons, with Bayesian
   epistemic novelty escaping the Dark Room problem.

5. **Design A5 — Hybrid Short-Rollout EFE + Long-Horizon Direct Bootstrap**:
   Plug `terminal_value_fn` from Design A3/A4 directly into `plan_discrete_efe`,
   combining crisp short-term physics & Pillar-3 State IG with compounding-free
   long-horizon foresight!
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple, Union, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from .bayesian_heads import (
    BayesianHeadConfig,
    BayesianLinearHeadState,
    extract_graph_features,
    init_bayesian_linear_head,
    predict_bayesian_linear_head,
    update_bayesian_linear_head,
)
from .multihorizon import auto_bayesian_head_config, auto_rf_dim
from .model import AttentionGains, GraphModel, States
from .uncertainty import (
    EFEBreakdown,
    ParticleRollout,
    StateUncertainty,
    compute_efe,
    rollout_particles,
)


# --------------------------------------------------------------------------- #
# 1. Discrete Action Encoding & Sequence Helpers
# --------------------------------------------------------------------------- #

def encode_discrete_action(
    action: Array,
    num_actions: int,
    *,
    extra_features: Optional[Array] = None,
    dtype=jnp.float32,
) -> Array:
    """Encode integer action index `action` as one-hot (optionally appending extra
    control flags such as an episode-boundary bit)."""
    oh = jax.nn.one_hot(jnp.asarray(action, dtype=jnp.int32), int(num_actions), dtype=dtype)
    if extra_features is None:
        return oh
    return jnp.concatenate([oh, jnp.asarray(extra_features, dtype=dtype)], axis=-1)


def enumerate_discrete_sequences(num_actions: int, horizon: int) -> Array:
    """Return all $A^H$ discrete action index sequences of shape `(A**H, H)`."""
    seqs = list(itertools.product(range(int(num_actions)), repeat=int(horizon)))
    return jnp.asarray(seqs, dtype=jnp.int32)


def sequences_to_control(
    action_seqs: Array,
    num_actions: int,
    *,
    action_repeat: int = 1,
    extra_control: Optional[Array] = None,
    dtype=jnp.float32,
) -> Array:
    """Convert `(P, H)` integer action sequences to `(P, H * action_repeat, ctrl_dim)`
    one-hot control arrays (optionally appending `extra_control` per step)."""
    if action_repeat > 1:
        action_seqs = jnp.repeat(action_seqs, int(action_repeat), axis=1)
    oh = jax.nn.one_hot(action_seqs, int(num_actions), dtype=dtype)
    if extra_control is None:
        return oh
    ex = jnp.broadcast_to(
        jnp.asarray(extra_control, dtype=dtype)[None, None, :],
        oh.shape[:-1] + (jnp.asarray(extra_control).shape[-1],),
    )
    return jnp.concatenate([oh, ex], axis=-1)


# --------------------------------------------------------------------------- #
# 2. Design A1 (+ A5 Hook): Discrete Multi-Step EFE Planner
# --------------------------------------------------------------------------- #

class DiscreteEFEPlanResult(NamedTuple):
    """Result of discrete Active Inference EFE planning."""
    best_action: Array               # () int32 greedy / MAP first action
    sampled_action: Array            # () int32 sampled from marginal posterior q(a_0)
    action_probs: Array              # (A,) marginal Active Inference posterior q(a_0)
    action_efe: Array                # (A,) softmin EFE per first action
    best_sequence: Array             # (H,) int32 best action sequence
    best_efe: Array                  # () scalar lowest total EFE
    breakdown: EFEBreakdown          # EFEBreakdown of the winning sequence


def plan_discrete_efe(
    model: GraphModel,
    states_init: States,
    *,
    num_actions: int,
    horizon: int,
    key: PRNGKeyArray,
    method: str = "auto",
    exact_max_policies: int = 64,
    action_repeat: int = 1,
    n_candidates: int = 64,
    n_elites: int = 8,
    n_iters: int = 3,
    n_particles: int = 8,
    beta: float = 4.0,
    habit_logits: Optional[Array] = None,
    habit_weight: float = 0.0,
    extra_control: Optional[Array] = None,
    state_uncertainty: Optional[StateUncertainty] = None,
    latent_noise_scale: float = 0.0,
    bayesian_heads: Optional[
        Mapping[str, Tuple[Any, Any, Sequence[str]]]
    ] = None,
    wmcahn_memory: Optional[Tuple[Any, Any, Sequence[str]]] = None,
    wmcahn_branch_k: int = 4,
    wmcahn_blend: float = 1.0,
    wmcahn_action_scale: float = 1.0,
    modulator_gates: Optional[Mapping[str, Array]] = None,
    attention_gains: Optional[AttentionGains] = None,
    efe_kwargs: Optional[Mapping[str, Any]] = None,
    terminal_efe_fn: Optional[Callable[[States], Array]] = None,
) -> DiscreteEFEPlanResult:
    r"""Pure-JAX Discrete Active Inference EFE Planner (`exact` or `cem`).

    Computes multi-particle open-loop rollouts under discrete candidate action
    sequences, scores full Active Inference Expected Free Energy $G(\pi)$
    (Pragmatic Risk + Ambiguity - State IG - Param IG), optionally adds a
    discounted **terminal long-horizon bootstrap** $\gamma^{H_{\text{eff}}}
    \mathbb{E}_k[G_{\text{term}}(z_{H_{\text{eff}}}^{(k)})]$ (Design A5), and
    returns the exact marginal first-action posterior:

    $$q(a_0) \propto \sum_{\pi:\, \pi_0 = a_0} \exp\!\big(-\beta\, G(\pi) + w_{\text{hab}} \log p_{\text{habit}}(a_0)\big).$$
    """
    if num_actions < 2 or horizon < 1:
        raise ValueError(f"num_actions ({num_actions}) must be >= 2 and horizon ({horizon}) >= 1")
    if method not in ("auto", "exact", "cem"):
        raise ValueError(f"method must be 'auto', 'exact', or 'cem', got {method!r}")

    total_exact = int(num_actions) ** int(horizon)
    use_exact = (total_exact <= int(exact_max_policies)) if method == "auto" else (method == "exact")
    efe_kw = dict(efe_kwargs or {})
    gamma_disc = float(efe_kw.get("discount", 0.99))
    eff_horizon = int(horizon) * int(action_repeat)

    def _score_sequences(seq_ints: Array, eval_key: PRNGKeyArray) -> Tuple[Array, EFEBreakdown]:
        ctrl_seqs = sequences_to_control(
            seq_ints, num_actions, action_repeat=action_repeat, extra_control=extra_control,
        )
        p_keys = jr.split(eval_key, seq_ints.shape[0])

        def _score_one(ctrl_seq: Array, k_p: PRNGKeyArray) -> EFEBreakdown:
            roll = rollout_particles(
                model,
                states_init,
                control_seq=ctrl_seq,
                key=k_p,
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
            bd = compute_efe(roll, **efe_kw)
            if terminal_efe_fn is not None:
                # Extract final step's K particles: each leaf (K, *shape)
                z_final = jax.tree_util.tree_map(lambda a: a[:, -1], roll.states)
                term_vals = jax.vmap(terminal_efe_fn)(z_final)  # (K,)
                term_g = (gamma_disc ** eff_horizon) * jnp.mean(term_vals)
                bd = EFEBreakdown(
                    total=bd.total + term_g,
                    pragmatic_risk=bd.pragmatic_risk + term_g,
                    expected_ambiguity=bd.expected_ambiguity,
                    state_ig=bd.state_ig,
                    param_ig=bd.param_ig,
                    per_step=bd.per_step,
                )
            return bd

        bds = jax.vmap(_score_one)(ctrl_seqs, p_keys)
        return bds.total, bds

    k_plan, k_samp = jr.split(key, 2)

    if use_exact:
        all_seqs = enumerate_discrete_sequences(num_actions, horizon)  # (A^H, H)
        totals, breakdowns = _score_sequences(all_seqs, k_plan)
    else:
        # Discrete Categorical CEM over per-step probabilities p_tau(a)
        if habit_logits is not None:
            p0_first = jax.nn.softmax(habit_logits)
            p_init = jnp.tile(jnp.full((num_actions,), 1.0 / num_actions), (horizon, 1))
            p_init = p_init.at[0].set(0.5 * p0_first + 0.5 / num_actions)
        else:
            p_init = jnp.full((horizon, num_actions), 1.0 / num_actions, dtype=jnp.float32)

        iter_keys = jr.split(k_plan, n_iters)

        def _cem_iter(probs, k_it):
            ks, ke = jr.split(k_it)
            # Sample (n_candidates, horizon) discrete actions from current categorical probs
            log_p = jnp.log(jnp.maximum(probs, 1e-8))
            cand_keys = jr.split(ks, n_candidates)
            seqs = jax.vmap(lambda ck: jr.categorical(ck, log_p, axis=-1))(cand_keys)
            # Guarantee every first action a in 0..A-1 is represented at least once!
            first_cover = jnp.arange(num_actions, dtype=jnp.int32)
            seqs = seqs.at[:num_actions, 0].set(first_cover)
            tots, bds = _score_sequences(seqs, ke)
            elite_idx = jnp.argsort(tots)[:n_elites]
            elites = seqs[elite_idx]  # (n_elites, H)
            oh_elites = jax.nn.one_hot(elites, num_actions)
            new_probs = 0.85 * jnp.mean(oh_elites, axis=0) + 0.15 / num_actions
            return new_probs, (seqs, tots, bds)

        _, (hist_seqs, hist_tots, hist_bds) = jax.lax.scan(_cem_iter, p_init, iter_keys)
        # Use final iteration's candidates for marginalisation
        all_seqs = hist_seqs[-1]
        totals = hist_tots[-1]
        breakdowns = jax.tree_util.tree_map(lambda a: a[-1], hist_bds)

    # Marginalise Active Inference policy posterior over first action a_0:
    # G_eff(a_0) = -(1/beta) * logsumexp_{pi: pi_0 = a_0} (-beta * G(pi))
    first_acts = all_seqs[:, 0]
    neg_beta_g = -float(beta) * totals

    def _per_action_logmass(a_idx: Array) -> Array:
        mask = (first_acts == a_idx)
        masked = jnp.where(mask, neg_beta_g, -1e9)
        return jax.scipy.special.logsumexp(masked)

    log_masses = jax.vmap(_per_action_logmass)(jnp.arange(num_actions, dtype=jnp.int32))
    action_efe = -log_masses / max(float(beta), 1e-6)

    policy_logits = log_masses
    if habit_logits is not None and habit_weight != 0.0:
        policy_logits = policy_logits + float(habit_weight) * jax.nn.log_softmax(habit_logits)

    action_probs = jax.nn.softmax(policy_logits)
    best_action = jnp.argmin(action_efe)
    sampled_action = jr.categorical(k_samp, policy_logits)

    best_seq_idx = jnp.argmin(totals)
    return DiscreteEFEPlanResult(
        best_action=best_action,
        sampled_action=sampled_action,
        action_probs=action_probs,
        action_efe=action_efe,
        best_sequence=all_seqs[best_seq_idx],
        best_efe=totals[best_seq_idx],
        breakdown=jax.tree_util.tree_map(lambda a: a[best_seq_idx], breakdowns),
    )


# --------------------------------------------------------------------------- #
# 3. Design A2: Amortised Habitual Policy & Differentiable Soft-Action Control
# --------------------------------------------------------------------------- #

class DiscretePolicyHead(eqx.Module):
    """Amortised discrete policy head $\\pi_\\phi(a \\mid z_t)$ over settled `GraphModel` states."""

    op1: eqx.nn.Linear
    op2: Optional[eqx.nn.Linear]
    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    num_actions: int = eqx.field(static=True)
    hidden_dim: Optional[int] = eqx.field(static=True)

    def __init__(
        self,
        model_or_config,
        source_nodes: Sequence[str],
        num_actions: int,
        *,
        hidden_dim: Optional[int] = 32,
        key: PRNGKeyArray,
    ):
        cfg = getattr(model_or_config, "config", model_or_config)
        self.source_nodes = tuple(source_nodes)
        self.num_actions = int(num_actions)
        self.hidden_dim = hidden_dim
        in_dim = sum(int(math.prod(cfg.spec(n).shape)) for n in self.source_nodes)
        k1, k2 = jr.split(key, 2)
        if hidden_dim is None:
            lin = eqx.nn.Linear(in_dim, self.num_actions, use_bias=True, key=k1)
            self.op1 = eqx.tree_at(lambda l: (l.weight, l.bias), lin, (0.05 * lin.weight, jnp.zeros((self.num_actions,))))
            self.op2 = None
        else:
            self.op1 = eqx.nn.Linear(in_dim, int(hidden_dim), use_bias=True, key=k1)
            lin2 = eqx.nn.Linear(int(hidden_dim), self.num_actions, use_bias=True, key=k2)
            self.op2 = eqx.tree_at(lambda l: (l.weight, l.bias), lin2, (0.05 * lin2.weight, jnp.zeros((self.num_actions,))))

    def __call__(self, states: Mapping[str, Array]) -> Array:
        """Return unnormalised discrete action logits of shape `(num_actions,)`."""
        z = extract_graph_features(states, self.source_nodes)
        if self.op2 is None:
            return self.op1(z)
        return self.op2(jax.nn.tanh(self.op1(z)))

    def probs(self, states: Mapping[str, Array], temperature: float = 1.0) -> Array:
        return jax.nn.softmax(self(states) / float(temperature))


def policy_distillation_loss(
    policy: DiscretePolicyHead,
    states: Mapping[str, Array],
    target_probs: Array,
    *,
    entropy_coef: float = 0.01,
) -> Array:
    """Cross-entropy distillation $\\operatorname{KL}(q_{\\text{plan}} \\|\\, \\pi_\\phi)$
    plus optional small entropy bonus to prevent premature collapse."""
    logits = policy(states)
    log_p = jax.nn.log_softmax(logits)
    p = jnp.exp(log_p)
    ce = -jnp.sum(jax.lax.stop_gradient(target_probs) * log_p)
    ent = -jnp.sum(p * log_p)
    return ce - float(entropy_coef) * ent


def soft_action_imagination_loss(
    policy: DiscretePolicyHead,
    model: GraphModel,
    states_init: States,
    *,
    horizon: int,
    preference_fn: Callable[[Dict[str, Array], States], Array],
    discount: float = 0.95,
    entropy_coef: float = 0.02,
    temperature: float = 1.0,
    extra_control: Optional[Array] = None,
    use_straight_through: bool = False,
    key: Optional[PRNGKeyArray] = None,
    terminal_efe_fn: Optional[Callable[[States], Array]] = None,
) -> Array:
    r"""Differentiable closed-loop imagination loss feeding **action probabilities**
    $\pi_\phi(z_\tau) \in \Delta^{A-1}$ (or Straight-Through Gumbel-Softmax) directly
    into `TpchControlNode.control_input`!

    Differentiating this loss w.r.t. `policy` propagates gradients straight through
    `GraphModel`'s open-loop top-down dynamics (`init_activities` + `predict`) into
    the amortised policy parameters $\phi$, while keeping `model` frozen!
    """
    keys = jr.split(jr.PRNGKey(0) if key is None else key, horizon)

    def _step(s_prev: States, k_t: PRNGKeyArray):
        logits = policy(s_prev)
        probs = jax.nn.softmax(logits / float(temperature))
        log_p = jax.nn.log_softmax(logits)
        ent = -jnp.sum(jax.nn.softmax(logits) * log_p)

        if use_straight_through:
            g = -jnp.log(-jnp.log(jnp.clip(jr.uniform(k_t, logits.shape), 1e-6, 1.0 - 1e-6)))
            y_soft = jax.nn.softmax((logits + g) / float(temperature))
            idx = jnp.argmax(y_soft)
            y_hard = jax.nn.one_hot(idx, logits.shape[-1], dtype=logits.dtype)
            act_vec = y_hard - jax.lax.stop_gradient(y_soft) + y_soft
        else:
            act_vec = probs

        ctrl = (
            act_vec
            if extra_control is None
            else jnp.concatenate([act_vec, jnp.asarray(extra_control, dtype=act_vec.dtype)])
        )
        s_next = model.init_activities(s_prev, ctrl, observation=None, direction="td")
        _, y_hat = model.predict(s_prev, s_next, ctrl, observation=None)
        risk_t = -preference_fn(y_hat, s_next)
        return s_next, risk_t - float(entropy_coef) * ent

    s_final, step_costs = jax.lax.scan(_step, states_init, keys)
    discounts = jnp.power(jnp.asarray(discount, dtype=step_costs.dtype), jnp.arange(horizon))
    total = jnp.sum(discounts * step_costs)
    if terminal_efe_fn is not None:
        total = total + (float(discount) ** horizon) * terminal_efe_fn(s_final)
    return total


# --------------------------------------------------------------------------- #
# 4. Designs A3 & A4: Action-Conditioned Multi-Horizon Bayesian Bank
#    (Predicts Future Interoception / Outcomes AND/OR Future Decomposed VFE!)
# --------------------------------------------------------------------------- #

class BayesianActionHorizonBank(eqx.Module):
    r"""Bank of Pillar-2 conjugate Normal–Gamma `BayesianLinearHeadState`s indexed
    by `(action_idx, horizon_idx)` — batched via leading axes `(A, M, ...)`.

    Evaluates ALL discrete actions $a \in \{0, \dots, A-1\}$ across ALL log-spaced
    horizons $h \in \mathcal{H}$ in a single `jax.vmap` forward pass:
      * Predictive mean $\hat{y}_{a, h}(z_t)$ of shape `(A, M, out_dim)`.
      * Closed-form Parameter Information Gain $\operatorname{IG}_{\text{param}}(z_t, a, h) \ge 0$
        of shape `(A, M)`.
      * Exact aleatoric variance $\hat{\sigma}^2_{\text{alea}}(a, h)$ of shape `(A, M, out_dim)`.

    Can predict ANY delayed scalar/vector target:
      * **Design A3**: future interoception (reward, homeostatic comfort, failure risk)
        and/or pooled observations.
      * **Design A4**: future decomposed Variational Free Energy
        $(F_{\text{ext}}(t+h),\; F_{\text{int}}(t+h))$!
    """

    heads: BayesianLinearHeadState       # batched PyTree with leading axes (A, M, ...)
    rf_weight: Optional[Array]           # optional (rf_dim, z_dim) fixed random nonlinear basis
    rf_bias: Optional[Array]             # optional (rf_dim,) fixed random bias
    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    num_actions: int = eqx.field(static=True)
    horizons: Tuple[int, ...] = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    head_config: BayesianHeadConfig = eqx.field(static=True)


def init_bayesian_action_horizon_bank(
    model_or_config,
    source_nodes: Sequence[str],
    num_actions: int,
    horizons: Sequence[int],
    out_dim: int = 1,
    *,
    rf_dim: Union[int, str, None] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
    head_config: Optional[BayesianHeadConfig] = None,
    dtype=jnp.float32,
) -> BayesianActionHorizonBank:
    """Initialise a `(num_actions, len(horizons))` conjugate Bayesian predictor bank.

    Args:
        rf_dim: Optional fixed nonlinear random-feature dimension
            $\\phi(z) = \\tanh(W_{\\text{rf}} z + b_{\\text{rf}})$:
            - `None` (default): linear Bayesian readout over `source_nodes`.
            - `"auto"`: derives `rf_dim = auto_rf_dim(z_dim)` (`clamp(2*z_dim, 64, 256)`).
            - `int`: explicit random-feature dimension.
        head_config: Optional `BayesianHeadConfig`. When `None`, auto-selects
            `sherman_morrison` (`<= 256` features) or `low_rank_diag` (`> 256`).
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    nodes = tuple(source_nodes)
    hs = tuple(sorted(set(int(h) for h in horizons)))
    z_dim = sum(int(math.prod(cfg.spec(n).shape)) for n in nodes)
    if rf_dim is not None:
        resolved_rf = auto_rf_dim(z_dim) if rf_dim == "auto" else int(rf_dim)
        if resolved_rf < 1:
            raise ValueError(f"rf_dim must be >= 1, got {rf_dim}")
        kw, kb = jr.split(key)
        rf_w = jr.normal(kw, (resolved_rf, z_dim), dtype=dtype) / math.sqrt(z_dim)
        rf_b = jr.uniform(kb, (resolved_rf,), minval=-0.5, maxval=0.5, dtype=dtype)
        in_dim = resolved_rf
    else:
        rf_w = None
        rf_b = None
        in_dim = z_dim

    eff_cfg = auto_bayesian_head_config(in_dim) if head_config is None else head_config
    single_state, resolved_cfg = init_bayesian_linear_head(in_dim, out_dim, eff_cfg, dtype=dtype)
    batched = jax.tree_util.tree_map(
        lambda a: jnp.broadcast_to(a[None, None, ...], (int(num_actions), len(hs)) + a.shape).copy(),
        single_state,
    )
    return BayesianActionHorizonBank(
        heads=batched,
        rf_weight=rf_w,
        rf_bias=rf_b,
        source_nodes=nodes,
        num_actions=int(num_actions),
        horizons=hs,
        out_dim=int(out_dim),
        head_config=resolved_cfg,
    )


def _bank_feature(bank: BayesianActionHorizonBank, states: Mapping[str, Array]) -> Array:
    z = extract_graph_features(states, bank.source_nodes)
    if bank.rf_weight is not None and bank.rf_bias is not None:
        return jnp.tanh(jnp.matmul(bank.rf_weight, z, precision=jax.lax.Precision.HIGHEST) + bank.rf_bias)
    return z


def predict_action_horizon_bank(
    bank: BayesianActionHorizonBank,
    states: Mapping[str, Array],
) -> Tuple[Array, Array, Array]:
    """Predict `(means, param_igs, aleatoric_vars)` for all `(A, M)` pairs.

    Returns:
        means: `(A, M, out_dim)`
        param_igs: `(A, M)` non-negative epistemic novelty
        aleatoric_vars: `(A, M, out_dim)`
    """
    feat = _bank_feature(bank, states)

    def _pred_one(h_state):
        pr = predict_bayesian_linear_head(h_state, feat, bank.head_config)
        return pr.mean, pr.param_ig, pr.aleatoric_var

    return jax.vmap(jax.vmap(_pred_one))(bank.heads)


def update_action_horizon_bank(
    bank: BayesianActionHorizonBank,
    anchor_states: Mapping[str, Array],
    action_idx: Array,
    horizon_idx: int,
    target: Array,
    valid: Array,
) -> BayesianActionHorizonBank:
    """Update the single `(action_idx, horizon_idx)` conjugate Bayesian head in-place
    (pure JAX, gated by `valid`)."""
    feat = _bank_feature(bank, anchor_states)
    a_i = jnp.asarray(action_idx, dtype=jnp.int32)
    h_i = int(horizon_idx)
    cur_head = jax.tree_util.tree_map(lambda arr: arr[a_i, h_i], bank.heads)
    upd_head = update_bayesian_linear_head(cur_head, feat, target, bank.head_config)
    final_head = jax.tree_util.tree_map(lambda u, c: jnp.where(valid, u, c), upd_head, cur_head)
    new_heads = jax.tree_util.tree_map(
        lambda full, leaf: full.at[a_i, h_i].set(leaf),
        bank.heads,
        final_head,
    )
    return eqx.tree_at(lambda b: b.heads, bank, new_heads)


def score_actions_from_bank(
    bank: BayesianActionHorizonBank,
    states: Mapping[str, Array],
    *,
    risk_fn: Callable[[Array], Array],
    horizon_weights: Optional[Array] = None,
    w_pragmatic: float = 1.0,
    w_param_ig: float = 0.2,
    beta: float = 4.0,
) -> Tuple[Array, Array, Array, Array]:
    r"""Score every discrete action $a \in \{0, \dots, A-1\}$ directly from the
    multi-horizon Bayesian bank (ZERO rollouts!).

    Args:
        risk_fn: Maps `(A, M, out_dim)` predicted means to `(A, M)` pragmatic risk
            (lower is better). E.g. for VFE prediction `lambda m: m[..., 0]`, or
            for interoceptive reward `lambda m: -m[..., 0]`.
        horizon_weights: Optional `(M,)` non-negative weights over horizons
            (defaults to uniform $1/M$).
        w_pragmatic: Weight on pragmatic risk.
        w_param_ig: Weight on Bayesian Parameter Information Gain (epistemic
            novelty — escapes the Dark Room!).
        beta: Inverse temperature for Boltzmann action probabilities.

    Returns:
        `(action_probs, action_efe, pragmatic_per_action, ig_per_action)` each `(A,)`.
    """
    means, param_igs, _ = predict_action_horizon_bank(bank, states)  # (A, M, D), (A, M)
    risks = risk_fn(means)  # (A, M)
    m_len = len(bank.horizons)
    hw = (
        jnp.full((m_len,), 1.0 / m_len, dtype=means.dtype)
        if horizon_weights is None
        else jnp.asarray(horizon_weights, dtype=means.dtype)
    )
    prag = jnp.sum(risks * hw[None, :], axis=1)        # (A,)
    epi = jnp.sum(param_igs * hw[None, :], axis=1)     # (A,)
    efe = float(w_pragmatic) * prag - float(w_param_ig) * epi
    probs = jax.nn.softmax(-float(beta) * efe)
    return probs, efe, prag, epi


def bank_state_value(
    bank: BayesianActionHorizonBank,
    states: Mapping[str, Array],
    *,
    risk_fn: Callable[[Array], Array],
    horizon_weights: Optional[Array] = None,
    beta: float = 8.0,
    w_param_ig: float = 0.0,
    mode: str = "soft",
) -> Array:
    r"""Compute recursive off-policy state value $V_{\text{bank}}(z)$ for
    bootstrapped multi-horizon Active Inference / Sophisticated Inference backups:

      * `mode="soft"` (default): Boltzmann-weighted pragmatic value
        $\mathbb{E}_{a \sim q_\beta}[-\text{Risk}(z, a)]$, smooth and resistant
        to max-overestimation bias.
      * `mode="max"`: greedy $\max_a (-\text{Risk}(z, a))$.
    """
    probs, _, prag, _ = score_actions_from_bank(
        bank,
        states,
        risk_fn=risk_fn,
        horizon_weights=horizon_weights,
        w_pragmatic=1.0,
        w_param_ig=w_param_ig,
        beta=beta,
    )
    vals = -prag  # utility = -risk
    if mode == "max":
        return jnp.max(vals)
    return jnp.sum(probs * vals)


# --------------------------------------------------------------------------- #
# 5. Live Decomposed VFE Helper (Exteroceptive vs. Interoceptive)
# --------------------------------------------------------------------------- #

def recommended_vfe_weights(
    obs_shape_or_model,
    intero_dim: int = 0,
    *,
    obs_node: str = "obs",
    visual_dim_threshold: int = 64,
) -> Tuple[float, float]:
    """Return `(w_extero, w_intero)` avoiding the high-dimensional Visual Dark Room trap.

    - High-dimensional / visual observations (`obs_dim >= 64`) with interoception:
      returns `(0.0, 1.0)` (pure homeostatic/interoceptive VFE, preventing agents
      from stopping on static low-entropy pixels to minimise optical-flow VFE).
    - Low-dimensional kinematics (`obs_dim < 64`) with interoception:
      returns `(0.02 / max(obs_dim, 1), 1.0)` (gentle stability bonus + homeostatic VFE).
    - No interoception (`intero_dim == 0`): returns `(1.0, 0.0)`.
    """
    if hasattr(obs_shape_or_model, "config"):
        obs_dim = int(math.prod(obs_shape_or_model.config.spec(obs_node).shape))
    elif hasattr(obs_shape_or_model, "spec"):
        obs_dim = int(math.prod(obs_shape_or_model.spec(obs_node).shape))
    elif isinstance(obs_shape_or_model, int):
        obs_dim = int(obs_shape_or_model)
    else:
        obs_dim = int(math.prod(obs_shape_or_model))

    if int(intero_dim) <= 0:
        return (1.0, 0.0)
    if obs_dim >= int(visual_dim_threshold):
        return (0.0, 1.0)
    return (0.02 / max(obs_dim, 1), 1.0)


def compute_decomposed_vfe(
    model: GraphModel,
    states_prev: States,
    states_eval: States,
    observation: Mapping[str, Array],
    control_input: Optional[Array] = None,
    *,
    extero_nodes: Sequence[str] = ("obs",),
    intero_nodes: Sequence[str] = ("intero",),
    modulator_gates: Optional[Mapping[str, Array]] = None,
    attention_gains: Optional[AttentionGains] = None,
) -> Tuple[Array, Array, Array]:
    """Compute `(vfe_extero, vfe_intero, vfe_total)` from `GraphModel`'s
    layerwise free energy (evaluated at prior `states_init` or settled `states_curr`)."""
    lw = model.energy_fn(
        states_prev, states_eval, observation, control_input,
        return_layerwise=True, modulator_gates=modulator_gates, attention_gains=attention_gains,
    )
    name_to_idx = {n: i for i, n in enumerate(model.config.names)}
    v_ext = sum((lw[name_to_idx[n]] for n in extero_nodes if n in name_to_idx), jnp.asarray(0.0))
    v_int = sum((lw[name_to_idx[n]] for n in intero_nodes if n in name_to_idx), jnp.asarray(0.0))
    return v_ext, v_int, jnp.sum(lw)
