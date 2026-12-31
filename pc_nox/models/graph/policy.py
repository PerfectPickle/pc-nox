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
from .multihorizon import auto_bayesian_head_config, auto_rf_dim, pool_spatial_target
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

class DiscreteCEMState(eqx.Module):
    """Persistent warm-started CEM proposal state (AXIOM Alg. 3, pure JAX PyTree).

    Carrying this state across environment steps (shifted left by 1 via
    `shift_discrete_cem_state` or automatically inside `plan_discrete_efe`) lets
    discrete CEM run in a single iteration (`n_iters=1`) with ~3x lower planning
    latency while preserving multi-step commitment and exploratory diversity.
    """
    proposal_probs: Array   # (H, A) categorical action proposal per horizon step
    prev_best_seq: Array    # (H,) int32 best action sequence from previous step
    initialized: Array      # () bool whether prev_best_seq is valid


def init_discrete_cem_state(
    num_actions: int,
    horizon: int,
    *,
    dtype=jnp.float32,
) -> DiscreteCEMState:
    """Initialise a uniform, uninitialised `DiscreteCEMState` for `(horizon, num_actions)`."""
    if num_actions < 2 or horizon < 1:
        raise ValueError(f"num_actions ({num_actions}) must be >= 2 and horizon ({horizon}) >= 1")
    return DiscreteCEMState(
        proposal_probs=jnp.full((int(horizon), int(num_actions)), 1.0 / int(num_actions), dtype=dtype),
        prev_best_seq=jnp.zeros((int(horizon),), dtype=jnp.int32),
        initialized=jnp.asarray(False, dtype=jnp.bool_),
    )


def shift_discrete_cem_state(cem_state: DiscreteCEMState) -> DiscreteCEMState:
    """Shift a `DiscreteCEMState` left by 1 horizon step for warm-starting step `t+1`.

    The newly appended final horizon slot resets to a uniform proposal `1/A`
    and repeats the last action in `prev_best_seq`.
    """
    horizon, num_actions = cem_state.proposal_probs.shape
    uniform_row = jnp.full((1, num_actions), 1.0 / num_actions, dtype=cem_state.proposal_probs.dtype)
    if horizon == 1:
        shifted_probs = uniform_row
        shifted_seq = cem_state.prev_best_seq
    else:
        shifted_probs = jnp.concatenate([cem_state.proposal_probs[1:], uniform_row], axis=0)
        shifted_seq = jnp.concatenate([cem_state.prev_best_seq[1:], cem_state.prev_best_seq[-1:]], axis=0)
    return DiscreteCEMState(
        proposal_probs=shifted_probs,
        prev_best_seq=shifted_seq,
        initialized=cem_state.initialized,
    )


def _sample_smooth_random_walks(
    key: PRNGKeyArray,
    n_walks: int,
    horizon: int,
    num_actions: int,
    stay_prob: float = 0.7,
) -> Array:
    """Sample `(n_walks, horizon)` temporally smooth Markov random-walk action sequences."""
    if n_walks <= 0:
        return jnp.zeros((0, horizon), dtype=jnp.int32)
    k0, k_steps = jr.split(key, 2)
    a0 = jr.randint(k0, (n_walks,), 0, num_actions, dtype=jnp.int32)
    if horizon == 1:
        return a0[:, None]
    step_keys = jr.split(k_steps, horizon - 1)

    def _rw_step(prev_a: Array, k_t: PRNGKeyArray):
        ku, ka = jr.split(k_t, 2)
        stay = jr.uniform(ku, (n_walks,)) < float(stay_prob)
        rand_a = jr.randint(ka, (n_walks,), 0, num_actions, dtype=jnp.int32)
        nxt = jnp.where(stay, prev_a, rand_a)
        return nxt, nxt

    _, rest = jax.lax.scan(_rw_step, a0, step_keys)  # (horizon-1, n_walks)
    return jnp.concatenate([a0[:, None], rest.T], axis=1)


class DiscreteEFEPlanResult(NamedTuple):
    """Result of discrete Active Inference EFE planning."""
    best_action: Array               # () int32 greedy / MAP first action
    sampled_action: Array            # () int32 sampled from marginal posterior q(a_0)
    action_probs: Array              # (A,) marginal Active Inference posterior q(a_0)
    action_efe: Array                # (A,) softmin EFE per first action
    best_sequence: Array             # (H,) int32 best action sequence
    best_efe: Array                  # () scalar lowest total EFE
    breakdown: EFEBreakdown          # EFEBreakdown of the winning sequence
    cem_state: Optional[DiscreteCEMState] = None  # updated warm-start state (CEM mode)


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
    cem_state: Optional[DiscreteCEMState] = None,
    auto_shift_cem_state: bool = True,
    structured_candidates: Optional[bool] = None,
    random_walk_frac: float = 0.25,
    random_walk_stay_prob: float = 0.7,
    cem_smooth: float = 0.85,
    cem_temperature: Optional[float] = None,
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
                    model_ig=bd.model_ig,
                )
            return bd

        bds = jax.vmap(_score_one)(ctrl_seqs, p_keys)
        return bds.total, bds

    k_plan, k_samp = jr.split(key, 2)
    out_cem_state: Optional[DiscreteCEMState] = None

    if use_exact:
        all_seqs = enumerate_discrete_sequences(num_actions, horizon)  # (A^H, H)
        totals, breakdowns = _score_sequences(all_seqs, k_plan)
    else:
        # Discrete Categorical CEM over per-step probabilities p_tau(a)
        use_structured = (cem_state is not None) if structured_candidates is None else bool(structured_candidates)
        if cem_state is not None:
            shifted_cem = shift_discrete_cem_state(cem_state) if auto_shift_cem_state else cem_state
            p_init = shifted_cem.proposal_probs
            prev_best = shifted_cem.prev_best_seq
            has_prev_best = shifted_cem.initialized
            if habit_logits is not None:
                p0_first = jax.nn.softmax(habit_logits)
                p_init = p_init.at[0].set(0.75 * p_init[0] + 0.25 * p0_first)
        elif habit_logits is not None:
            p0_first = jax.nn.softmax(habit_logits)
            p_init = jnp.tile(jnp.full((num_actions,), 1.0 / num_actions), (horizon, 1))
            p_init = p_init.at[0].set(0.5 * p0_first + 0.5 / num_actions)
            prev_best = jnp.zeros((horizon,), dtype=jnp.int32)
            has_prev_best = jnp.asarray(False, dtype=jnp.bool_)
        else:
            p_init = jnp.full((horizon, num_actions), 1.0 / num_actions, dtype=jnp.float32)
            prev_best = jnp.zeros((horizon,), dtype=jnp.int32)
            has_prev_best = jnp.asarray(False, dtype=jnp.bool_)

        iter_keys = jr.split(k_plan, n_iters)
        const_seqs = jnp.tile(jnp.arange(num_actions, dtype=jnp.int32)[:, None], (1, horizon))  # (A, H)

        def _cem_iter(carry, k_it):
            probs, best_carry, has_best = carry
            ks, krw, ke = jr.split(k_it, 3)
            log_p = jnp.log(jnp.maximum(probs, 1e-8))

            if use_structured and n_candidates >= num_actions + 1:
                # AXIOM Alg. 3 structured batch: [prev_best, A constant seqs, CEM samples, smooth random walks]
                n_rem = int(n_candidates) - (1 + int(num_actions))
                n_rw = min(n_rem, max(0, int(round(n_rem * float(random_walk_frac)))))
                n_cem_samp = n_rem - n_rw

                # Slot 0: prev_best if available, else a fresh sample from probs
                k_s0, k_cem = jr.split(ks, 2)
                s0_fallback = jr.categorical(k_s0, log_p, axis=-1)
                slot0 = jnp.where(has_best, best_carry, s0_fallback)[None, :]  # (1, H)

                parts = [slot0, const_seqs]
                if n_cem_samp > 0:
                    cem_keys = jr.split(k_cem, n_cem_samp)
                    cem_seqs = jax.vmap(lambda ck: jr.categorical(ck, log_p, axis=-1))(cem_keys)
                    parts.append(cem_seqs)
                if n_rw > 0:
                    rw_seqs = _sample_smooth_random_walks(
                        krw, n_rw, horizon, num_actions, stay_prob=random_walk_stay_prob,
                    )
                    parts.append(rw_seqs)
                seqs = jnp.concatenate(parts, axis=0)
            else:
                cand_keys = jr.split(ks, n_candidates)
                seqs = jax.vmap(lambda ck: jr.categorical(ck, log_p, axis=-1))(cand_keys)
                # Guarantee every first action a in 0..A-1 is represented at least once
                first_cover = jnp.arange(num_actions, dtype=jnp.int32)
                seqs = seqs.at[:num_actions, 0].set(first_cover)

            tots, bds = _score_sequences(seqs, ke)
            elite_idx = jnp.argsort(tots)[:n_elites]
            elites = seqs[elite_idx]  # (n_elites, H)
            oh_elites = jax.nn.one_hot(elites, num_actions)
            elite_hist = jnp.mean(oh_elites, axis=0)  # (H, A)
            if cem_temperature is not None:
                target_probs = jax.nn.softmax(elite_hist / max(float(cem_temperature), 1e-6), axis=-1)
            else:
                target_probs = elite_hist
            sm = float(cem_smooth)
            new_probs = sm * target_probs + (1.0 - sm) * probs
            # Keep a tiny exploration floor so categorical proposal never collapses to exact 0
            new_probs = 0.95 * new_probs + 0.05 / num_actions
            iter_best_seq = seqs[elite_idx[0]]
            return (new_probs, iter_best_seq, jnp.asarray(True, dtype=jnp.bool_)), (seqs, tots, bds)

        (final_probs, final_best_seq, _), (hist_seqs, hist_tots, hist_bds) = jax.lax.scan(
            _cem_iter, (p_init, prev_best, has_prev_best), iter_keys,
        )
        # Use final iteration's candidates for marginalisation
        all_seqs = hist_seqs[-1]
        totals = hist_tots[-1]
        breakdowns = jax.tree_util.tree_map(lambda a: a[-1], hist_bds)
        out_cem_state = DiscreteCEMState(
            proposal_probs=final_probs,
            prev_best_seq=final_best_seq,
            initialized=jnp.asarray(True, dtype=jnp.bool_),
        )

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
        cem_state=out_cem_state,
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
        feature_dim: Optional[int] = None,
        key: PRNGKeyArray,
    ):
        self.source_nodes = tuple(source_nodes)
        self.num_actions = int(num_actions)
        self.hidden_dim = hidden_dim
        if feature_dim is not None:
            in_dim = int(feature_dim)
        else:
            cfg = getattr(model_or_config, "config", model_or_config)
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

    def logits_from_features(self, feat: Array) -> Array:
        """Compute unnormalised discrete action logits from a pre-extracted/normalised feature vector."""
        if self.op2 is None:
            return self.op1(feat)
        return self.op2(jax.nn.tanh(self.op1(feat)))

    def __call__(self, states: Mapping[str, Array]) -> Array:
        """Return unnormalised discrete action logits of shape `(num_actions,)`."""
        z = extract_graph_features(states, self.source_nodes)
        return self.logits_from_features(z)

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
    baseline: Optional[BayesianLinearHeadState]  # optional shared dueling baseline V_h(z) with leading axis (M, ...)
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
    dueling_baseline: bool = False,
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
        dueling_baseline: If True, fits a shared state-value baseline $\\hat{V}_h(z)$
            across all actions and trains per-action heads only on the residual
            advantage $y_{t,h} - \\hat{V}_h(z_t)$ (dramatically improves SNR when
            state-value variance dominates action advantage).
        head_config: Optional `BayesianHeadConfig`. When `None`, auto-selects
            covariance mode and dimension-scaled priors via `auto_bayesian_head_config`.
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
    base_state = (
        jax.tree_util.tree_map(
            lambda a: jnp.broadcast_to(a[None, ...], (len(hs),) + a.shape).copy(),
            single_state,
        )
        if dueling_baseline
        else None
    )
    return BayesianActionHorizonBank(
        heads=batched,
        baseline=base_state,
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

    means, param_igs, alea_vars = jax.vmap(jax.vmap(_pred_one))(bank.heads)
    if bank.baseline is not None:
        v_means, _, _ = jax.vmap(_pred_one)(bank.baseline)  # (M, out_dim)
        means = v_means[None, :, :] + means
    return means, param_igs, alea_vars


def update_action_horizon_bank(
    bank: BayesianActionHorizonBank,
    anchor_states: Mapping[str, Array],
    action_idx: Array,
    horizon_idx: int,
    target: Array,
    valid: Array,
) -> BayesianActionHorizonBank:
    """Update the single `(action_idx, horizon_idx)` conjugate Bayesian head in-place
    (pure JAX, gated by `valid`). When `dueling_baseline=True`, also updates the shared
    baseline `baseline[horizon_idx]` on `target` and trains the action head on the residual."""
    feat = _bank_feature(bank, anchor_states)
    a_i = jnp.asarray(action_idx, dtype=jnp.int32)
    h_i = int(horizon_idx)

    if bank.baseline is not None:
        cur_base = jax.tree_util.tree_map(lambda arr: arr[h_i], bank.baseline)
        v_pred = predict_bayesian_linear_head(cur_base, feat, bank.head_config).mean
        upd_base = update_bayesian_linear_head(cur_base, feat, target, bank.head_config)
        final_base = jax.tree_util.tree_map(lambda u, c: jnp.where(valid, u, c), upd_base, cur_base)
        new_baseline = jax.tree_util.tree_map(
            lambda full, leaf: full.at[h_i].set(leaf),
            bank.baseline,
            final_base,
        )
        head_target = jnp.reshape(target, (-1,)) - v_pred
    else:
        new_baseline = None
        head_target = target

    cur_head = jax.tree_util.tree_map(lambda arr: arr[a_i, h_i], bank.heads)
    upd_head = update_bayesian_linear_head(cur_head, feat, head_target, bank.head_config)
    final_head = jax.tree_util.tree_map(lambda u, c: jnp.where(valid, u, c), upd_head, cur_head)
    new_heads = jax.tree_util.tree_map(
        lambda full, leaf: full.at[a_i, h_i].set(leaf),
        bank.heads,
        final_head,
    )
    if new_baseline is not None:
        return eqx.tree_at(lambda b: (b.heads, b.baseline), bank, (new_heads, new_baseline))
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
# 4b. Conjugate-RLS Multi-Scale Successor Features (Zero-Shot Goal Replanning)
#     (Inspired by Rangarajan & Rao 2026 + Barreto SF + Pillar-2 Param IG)
# --------------------------------------------------------------------------- #

class SuccessorFeatureBank(eqx.Module):
    r"""Multi-scale Conjugate Normal–Gamma Successor Feature (SF) bank `(A, M, sf_dim)`.

    Unlike `BayesianActionHorizonBank` (which predicts task-specific future rewards
    or VFE and must relearn when goals change), each `(action, gamma_m)` head learns
    the discounted expected future canonical features:

    $$\hat{\boldsymbol{\psi}}_{\gamma_m}(z_t, a) = \mathbb{E}\!\left[\sum_{k=0}^\infty
      \gamma_m^k\, \boldsymbol{\phi}(z_{t+k}) \;\middle|\; z_t, a\right] \in \mathbb{R}^{d_\phi}$$

    Any linear goal preference $u(z) = \mathbf{w}_C^\top \boldsymbol{\phi}(z)$ then
    evaluates **zero-shot on goal changes** via $\mathbf{w}_C^\top \hat{\boldsymbol{\psi}}_{\gamma_m}(z_t, a)$
    while retaining exact Pillar-2 epistemic Parameter Information Gain
    $\operatorname{IG}_{\text{param}}(z_t, a, m) \ge 0$ (fixing tabular SR-AIF's
    lack of epistemic exploration).

    Topology-agnostic: accepts EITHER a `GraphModel` states dict (reading
    `source_nodes`, whether dense deep traced `tPC-H`, conv+dense, or multimodal)
    OR a direct pre-extracted 1-D feature array (e.g. pretrained embeddings or
    `extract_pc_sensory_belief`).
    """

    heads: BayesianLinearHeadState       # batched PyTree with leading axes (A, M, ...)
    rf_weight: Optional[Array]           # optional (rf_dim, in_dim) fixed random nonlinear basis
    rf_bias: Optional[Array]             # optional (rf_dim,) fixed random bias
    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    num_actions: int = eqx.field(static=True)
    gammas: Tuple[float, ...] = eqx.field(static=True)
    sf_dim: int = eqx.field(static=True)
    head_config: BayesianHeadConfig = eqx.field(static=True)


def init_successor_feature_bank(
    model_or_config=None,
    source_nodes: Sequence[str] = (),
    *,
    num_actions: int,
    sf_dim: int,
    gammas: Sequence[float] = (0.5, 0.85, 0.96),
    feature_dim: Optional[int] = None,
    rf_dim: Union[int, str, None] = "auto",
    key: PRNGKeyArray = jr.PRNGKey(0),
    head_config: Optional[BayesianHeadConfig] = None,
    dtype=jnp.float32,
) -> SuccessorFeatureBank:
    """Initialise a multi-discount `(num_actions, len(gammas))` Conjugate-RLS Successor Feature bank.

    Pass either `(model_or_config, source_nodes)` OR `feature_dim` (for direct 1-D feature vectors).
    """
    if num_actions < 2:
        raise ValueError(f"num_actions must be >= 2, got {num_actions}")
    if sf_dim < 1:
        raise ValueError(f"sf_dim must be >= 1, got {sf_dim}")
    gs = tuple(float(g) for g in gammas)
    if not gs or any(not (0.0 <= g < 1.0) for g in gs):
        raise ValueError(f"gammas must be non-empty floats in [0, 1), got {gammas}")

    nodes = tuple(source_nodes)
    if feature_dim is not None:
        z_dim = int(feature_dim)
    else:
        if model_or_config is None or not nodes:
            raise ValueError("Provide either (model_or_config, source_nodes) or explicit feature_dim")
        cfg = getattr(model_or_config, "config", model_or_config)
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
    single_state, resolved_cfg = init_bayesian_linear_head(in_dim, int(sf_dim), eff_cfg, dtype=dtype)
    batched = jax.tree_util.tree_map(
        lambda a: jnp.broadcast_to(a[None, None, ...], (int(num_actions), len(gs)) + a.shape).copy(),
        single_state,
    )
    return SuccessorFeatureBank(
        heads=batched,
        rf_weight=rf_w,
        rf_bias=rf_b,
        source_nodes=nodes,
        num_actions=int(num_actions),
        gammas=gs,
        sf_dim=int(sf_dim),
        head_config=resolved_cfg,
    )


def _sf_feature(bank: SuccessorFeatureBank, state_or_feat: Union[Mapping[str, Array], Array]) -> Array:
    if isinstance(state_or_feat, Mapping):
        z = extract_graph_features(state_or_feat, bank.source_nodes)
    else:
        z = jnp.reshape(jnp.asarray(state_or_feat, dtype=jnp.float32), (-1,))
    if bank.rf_weight is not None and bank.rf_bias is not None:
        return jnp.tanh(jnp.matmul(bank.rf_weight, z, precision=jax.lax.Precision.HIGHEST) + bank.rf_bias)
    return z


def predict_successor_features(
    bank: SuccessorFeatureBank,
    state_or_feat: Union[Mapping[str, Array], Array],
) -> Tuple[Array, Array, Array]:
    """Predict `(psi_means, param_igs, aleatoric_vars)` across all `(A, M)` heads.

    Returns:
        psi_means: `(A, M, sf_dim)` expected discounted future features
        param_igs: `(A, M)` non-negative Pillar-2 epistemic Parameter IG
        aleatoric_vars: `(A, M, sf_dim)` per-feature aleatoric variance
    """
    feat = _sf_feature(bank, state_or_feat)

    def _pred_one(h_state):
        pr = predict_bayesian_linear_head(h_state, feat, bank.head_config)
        return pr.mean, pr.param_ig, pr.aleatoric_var

    return jax.vmap(jax.vmap(_pred_one))(bank.heads)


def update_successor_feature_bank(
    bank: SuccessorFeatureBank,
    prev_state_or_feat: Union[Mapping[str, Array], Array],
    action_idx: Array,
    phi_curr: Array,
    next_state_or_feat: Union[Mapping[str, Array], Array],
    done: Array = jnp.asarray(False),
    *,
    next_action_probs: Optional[Array] = None,
    valid: Array = jnp.asarray(True),
) -> SuccessorFeatureBank:
    r"""Online conjugate-RLS TD(0) / Expected-SARSA update across all discount scales $\gamma_m$.

    For each discount $\gamma_m \in \text{bank.gammas}$, updates head `(action_idx, m)`
    on the bootstrapped successor target:
    $$\mathbf{y}_m = \boldsymbol{\phi}_t + (1 - \text{done})\, \gamma_m\,
      \sum_{a'=0}^{A-1} \pi'(a')\, \hat{\boldsymbol{\psi}}_{\gamma_m}(z_{t+1}, a')$$
    where $\pi'$ defaults to uniform exploration (`1/A`, matching Dayan SR / Rangarajan & Rao)
    or can be set to the current policy posterior `next_action_probs` for on-policy SF.
    """
    prev_feat = _sf_feature(bank, prev_state_or_feat)
    phi = jnp.reshape(jnp.asarray(phi_curr, dtype=prev_feat.dtype), (bank.sf_dim,))
    a_i = jnp.asarray(action_idx, dtype=jnp.int32)
    not_done = 1.0 - jnp.asarray(done, dtype=prev_feat.dtype)
    val_flag = jnp.asarray(valid, dtype=jnp.bool_)

    next_psi, _, _ = predict_successor_features(bank, next_state_or_feat)  # (A, M, sf_dim)
    if next_action_probs is None:
        pi_next = jnp.full((bank.num_actions,), 1.0 / bank.num_actions, dtype=prev_feat.dtype)
    else:
        pi_next = jnp.reshape(jnp.asarray(next_action_probs, dtype=prev_feat.dtype), (bank.num_actions,))
    exp_next_psi = jax.lax.stop_gradient(jnp.sum(pi_next[:, None, None] * next_psi, axis=0))  # (M, sf_dim)

    gammas_arr = jnp.asarray(bank.gammas, dtype=prev_feat.dtype)
    targets = phi[None, :] + not_done * gammas_arr[:, None] * exp_next_psi  # (M, sf_dim)

    # Update all M discount heads for `action_idx` in parallel via vmap
    action_heads = jax.tree_util.tree_map(lambda arr: arr[a_i], bank.heads)  # (M, ...)

    def _upd_m(h_m, tgt_m):
        upd = update_bayesian_linear_head(h_m, prev_feat, tgt_m, bank.head_config)
        return jax.tree_util.tree_map(lambda u, c: jnp.where(val_flag, u, c), upd, h_m)

    new_action_heads = jax.vmap(_upd_m)(action_heads, targets)
    new_heads = jax.tree_util.tree_map(
        lambda full, leaf: full.at[a_i].set(leaf),
        bank.heads,
        new_action_heads,
    )
    return eqx.tree_at(lambda b: b.heads, bank, new_heads)


def score_actions_from_sf(
    bank: SuccessorFeatureBank,
    state_or_feat: Union[Mapping[str, Array], Array],
    preference_weights: Array,
    *,
    gamma_weights: Optional[Array] = None,
    w_pragmatic: float = 1.0,
    w_param_ig: float = 0.2,
    beta: float = 4.0,
) -> Tuple[Array, Array, Array, Array]:
    r"""Zero-shot action scoring for ANY linear goal preference $\mathbf{w}_C \in \mathbb{R}^{d_\phi}$.

    Computes pragmatic risk $-\mathbf{w}_C^\top \hat{\boldsymbol{\psi}}_{\gamma_m}(z_t, a)$
    combined with exact Pillar-2 epistemic novelty $\operatorname{IG}_{\text{param}}(z_t, a, m)$:

    $$G_{\text{SF}}(a \mid z_t; \mathbf{w}_C) = \sum_{m=1}^M w_m \Big(
      -w_{\text{prag}}\, \mathbf{w}_C^\top \hat{\boldsymbol{\psi}}_{\gamma_m}(z_t, a)
      - w_{\text{param}}\, \operatorname{IG}_{\text{param}}(z_t, a, m)\Big)$$

    Returns:
        `(action_probs, action_efe, pragmatic_per_action, ig_per_action)` each `(A,)`.
    """
    psi_means, param_igs, _ = predict_successor_features(bank, state_or_feat)  # (A, M, D), (A, M)
    w_c = jnp.reshape(jnp.asarray(preference_weights, dtype=psi_means.dtype), (bank.sf_dim,))
    utilities = jnp.einsum("amd,d->am", psi_means, w_c, precision=jax.lax.Precision.HIGHEST)
    risks = -utilities  # lower risk = higher utility

    m_len = len(bank.gammas)
    gw = (
        jnp.full((m_len,), 1.0 / m_len, dtype=psi_means.dtype)
        if gamma_weights is None
        else jnp.asarray(gamma_weights, dtype=psi_means.dtype)
    )
    prag = jnp.sum(risks * gw[None, :], axis=1)
    epi = jnp.sum(param_igs * gw[None, :], axis=1)
    efe = float(w_pragmatic) * prag - float(w_param_ig) * epi
    probs = jax.nn.softmax(-float(beta) * efe)
    return probs, efe, prag, epi


def make_sf_terminal_efe_fn(
    bank: SuccessorFeatureBank,
    preference_weights: Array,
    *,
    gamma_weights: Optional[Array] = None,
    w_pragmatic: float = 1.0,
    w_param_ig: float = 0.1,
    beta: float = 6.0,
    state_to_feat_fn: Optional[Callable[[States], Array]] = None,
) -> Callable[[States], Array]:
    """Build a `terminal_efe_fn(z_H) -> scalar` plugging `SuccessorFeatureBank` directly into
    `plan_discrete_efe(..., terminal_efe_fn=...)` (Design A5) for zero-shot goal replanning."""
    def _term_efe(states: States) -> Array:
        inp = states if state_to_feat_fn is None else state_to_feat_fn(states)
        probs, efe, _, _ = score_actions_from_sf(
            bank,
            inp,
            preference_weights,
            gamma_weights=gamma_weights,
            w_pragmatic=w_pragmatic,
            w_param_ig=w_param_ig,
            beta=beta,
        )
        return jnp.sum(probs * efe)

    return _term_efe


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


# --------------------------------------------------------------------------- #
# 6. Online Feature Standardisation, Auto Spatial Node Selection &
#    System-1 Active Inference Bayesian Habitual Policy (`BayesianHabitualPolicy`)
# --------------------------------------------------------------------------- #

class RunningFeatureNormState(NamedTuple):
    """Pure-JAX running per-coordinate mean/variance standardisation state."""
    mean: Array   # (D,)
    var: Array    # (D,)
    count: Array  # ()


def init_running_feature_norm(dim: int, dtype=jnp.float32) -> RunningFeatureNormState:
    """Initialise an identity `RunningFeatureNormState` for `dim`-D features."""
    return RunningFeatureNormState(
        mean=jnp.zeros((int(dim),), dtype=dtype),
        var=jnp.ones((int(dim),), dtype=dtype),
        count=jnp.asarray(0.0, dtype=dtype),
    )


def apply_running_feature_norm(
    state: RunningFeatureNormState,
    x: Array,
    *,
    update: bool = True,
    decay: float = 0.999,
    eps: float = 1e-2,
) -> Tuple[RunningFeatureNormState, Array]:
    """Standardise `x` with running statistics (pure JAX, zero host syncs).

    Using `eps=1e-2` avoids amplifying early near-zero activations in an
    online-learning `GraphModel` while keeping settled spatial maps near unit scale.
    """
    if update:
        c = state.count + 1.0
        alpha = jnp.maximum(1.0 / c, 1.0 - float(decay))
        d = x - state.mean
        mean = state.mean + alpha * d
        var = (1.0 - alpha) * (state.var + alpha * d * d)
        state = RunningFeatureNormState(mean=mean, var=var, count=c)
    x_norm = (x - state.mean) / jnp.sqrt(state.var + float(eps))
    return state, x_norm


def recommended_policy_nodes(
    model_or_config,
    *,
    include_intero: bool = True,
    obs_node: str = "obs",
    intero_node: str = "intero",
) -> Tuple[str, ...]:
    """Select spatially grounded, lowest-drift `GraphModel` nodes for policy/critic readouts.

    - For convolutional hierarchies, selects the finest spatial hidden node directly
      predicting `obs_node` (e.g. `c2`), avoiding spatially collapsed or faster-drifting
      upper bottlenecks (`core`, `c0`).
    - For dense/flat temporal hierarchies, selects the non-clamped temporal hidden/control
      nodes (excluding modulators).
    - Appends `intero_node` when present and `include_intero=True`.
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    names_set = set(cfg.names)
    selected: list[str] = []

    if obs_node in names_set:
        obs_spec = cfg.spec(obs_node)
        conv_parents = [
            p for p in obs_spec.parents
            if p in names_set and (not cfg.spec(p).clamped) and cfg.spec(p).kind in ("tpch_conv", "pcn_conv")
        ]
        if conv_parents:
            selected.extend(conv_parents)

    if not selected:
        temporal_nodes = [
            s.name for s in cfg.node_specs
            if (not s.clamped) and s.kind in ("tpch_control", "tpch_hidden", "tpch_conv")
        ]
        if not temporal_nodes:
            temporal_nodes = [
                s.name for s in cfg.node_specs
                if (not s.clamped) and s.kind != "dpc_modulator"
            ]
        selected.extend(temporal_nodes)

    if include_intero and intero_node in names_set and intero_node not in selected:
        selected.append(intero_node)
    return tuple(selected)


def extract_pc_sensory_belief(
    obs: Array,
    y_hat_after: Array,
    y_hat_prior: Array,
    intero: Optional[Array] = None,
    *,
    err_pool_shape: Optional[Tuple[int, int]] = None,
    rgb_to_gray: bool = True,
) -> Array:
    r"""Extract a **canonical, rotation-drift-free Predictive Coding sensory belief**
    vector directly from `GraphModel`'s generative outputs:

      * **Visual 3-D `(C, H, W)` observations:** Concatenates:
          1. Settled top-down reconstruction $\hat{y}_t$ (luminance `(H*W,)` when
             `rgb_to_gray=True` and `C == 3`, else flattened),
          2. Pooled 1-step temporal prediction error $\varepsilon_t = y_t - \hat{y}_{t|t-1}$
             (optical flow / velocity / surprise at `err_pool_shape`, default `(H//2, W//2)`),
          3. Optional interoceptive vector `intero`.
      * **Flat 1-D `(D,)` observations:** Concatenates `[y_hat_after, obs - y_hat_prior, intero]`.

    Because $\hat{y}_t$ and $\varepsilon_t$ always live in the fixed canonical sensory
    frame, policy/critic readouts suffer **zero internal basis rotation drift** even
    while the 3-tier world model trains 100% online at high learning rates!
    """
    obs_a = jnp.asarray(obs, dtype=jnp.float32)
    after_a = jnp.asarray(y_hat_after, dtype=jnp.float32)
    prior_a = jnp.asarray(y_hat_prior, dtype=jnp.float32)
    err_a = obs_a - prior_a

    if obs_a.ndim == 3:
        c, h, w = obs_a.shape
        if rgb_to_gray and c == 3:
            gw = jnp.asarray([0.299, 0.587, 0.114], dtype=jnp.float32)
            recon_part = jnp.tensordot(gw, after_a, axes=([0], [0])).reshape(-1)
            err_spatial = jnp.tensordot(gw, err_a, axes=([0], [0]))[None, :, :]
        else:
            recon_part = after_a.reshape(-1)
            err_spatial = err_a
        target_hw = err_pool_shape if err_pool_shape is not None else (max(1, h // 2), max(1, w // 2))
        err_part = pool_spatial_target(err_spatial, target_hw).reshape(-1)
    else:
        recon_part = after_a.reshape(-1)
        err_part = err_a.reshape(-1)

    parts = [recon_part, err_part]
    if intero is not None:
        parts.append(jnp.asarray(intero, dtype=jnp.float32).reshape(-1))
    return jnp.concatenate(parts, axis=0)


@dataclass(frozen=True)
class BayesianHabitualPolicyConfig:
    """Plug-and-play configuration for `BayesianHabitualPolicyState`."""
    horizons: Tuple[int, ...] = (5, 20, 40)
    horizon_weights: Optional[Tuple[float, ...]] = None
    hidden_dim: Optional[int] = None      # None = spatial-preserving linear readout over normalised features
    policy_lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    grad_accum: int = 4
    ema_decay: float = 0.99
    ema_gate_positive: bool = False       # Freeze policy_ema anchor on negative-advantage steps
    kl_ema_coef: float = 0.10             # Active Inference habitual trust-region KL(pi_ema || pi)
    entropy_coef: float = 0.015           # Shannon entropy bonus preventing single-action collapse
    target_clip: Optional[Tuple[float, float]] = (-10.0, 15.0)  # Safe TD target bounds preventing bootstrap drift
    adv_clip: float = 5.0                 # Clip advantage outliers to adv_clip * running |A|
    adv_floor: float = 0.05
    adv_ema_decay: float = 0.99
    norm_decay: float = 0.999
    norm_eps: float = 1e-2
    critic_config: Optional[BayesianHeadConfig] = None


class BayesianHabitualPolicyState(eqx.Module):
    r"""System-1 Active Inference Habitual Policy + Pillar-2 Conjugate Bayesian Critic.

    Combines:
      1. Pure-JAX `RunningFeatureNormState` standardising online-learning latents.
      2. Pillar-2 conjugate Normal–Gamma multi-horizon state-value critic
         $\hat{V}_h(z_t)$ (`BayesianLinearHeadState` with dimension-scaled weight prior,
         unpenalised `bias_prior_precision=1.0`, and innovation-gated `adaptive_forgetting=True`),
         giving fast second-order RLS tracking even while the world model learns 100% online.
      3. `DiscretePolicyHead` $\pi_\theta(a \mid \phi_t)$ with EMA acting/trust-region
         copy $\pi_{\text{ema}}$ updated via KL-anchored Active Inference policy loss:
         $$\mathcal{L}(\theta) = -\tilde{A}_t \log \pi_\theta(a_t \mid \phi_t)
           - \lambda_{\text{ent}} H(\pi_\theta)
           + \lambda_{\text{KL}} \operatorname{KL}(\pi_{\text{ema}} \,\|\, \pi_\theta).$$

    Directly supplies `habit_logits` to `plan_discrete_efe` for System-1 + System-2
    hybrid Active Inference!
    """

    norm: RunningFeatureNormState
    critic: BayesianLinearHeadState
    policy: DiscretePolicyHead
    policy_ema: DiscretePolicyHead
    opt_state: Any
    adv_mean: Array
    adv_ema: Array
    adv_scale: Array
    adv_count: Array
    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    num_actions: int = eqx.field(static=True)
    horizons: Tuple[int, ...] = eqx.field(static=True)
    horizon_weights: Tuple[float, ...] = eqx.field(static=True)
    critic_config: BayesianHeadConfig = eqx.field(static=True)


def init_bayesian_habitual_policy(
    model_or_config,
    num_actions: int,
    *,
    source_nodes: Optional[Sequence[str]] = None,
    feature_dim: Optional[int] = None,
    config: BayesianHabitualPolicyConfig = BayesianHabitualPolicyConfig(),
    key: PRNGKeyArray = jr.PRNGKey(0),
    dtype=jnp.float32,
) -> Tuple[BayesianHabitualPolicyState, optax.GradientTransformation, BayesianHabitualPolicyConfig]:
    """Initialise a plug-and-play `BayesianHabitualPolicyState` and its Optax optimiser.

    Pass `feature_dim` (with `source_nodes=()`) when feeding canonical PC sensory belief
    vectors via `extract_pc_sensory_belief`, or omit `feature_dim` to read settled
    `GraphModel` node states (`recommended_policy_nodes(model)` by default).
    """
    hs = tuple(sorted(set(int(h) for h in config.horizons)))
    if config.horizon_weights is None:
        hw = tuple(1.0 / len(hs) for _ in hs)
    else:
        if len(config.horizon_weights) != len(hs):
            raise ValueError("horizon_weights length must match horizons")
        s_w = sum(float(w) for w in config.horizon_weights)
        hw = tuple(float(w) / s_w for w in config.horizon_weights)

    if feature_dim is not None:
        nodes = tuple(source_nodes) if source_nodes is not None else ()
        feat_dim = int(feature_dim)
        cfg = None
    else:
        cfg = getattr(model_or_config, "config", model_or_config)
        nodes = recommended_policy_nodes(cfg) if source_nodes is None else tuple(source_nodes)
        feat_dim = sum(int(math.prod(cfg.spec(n).shape)) for n in nodes)

    norm_state = init_running_feature_norm(feat_dim, dtype=dtype)

    if config.critic_config is not None:
        eff_critic_cfg = config.critic_config
    elif feat_dim > 256:
        # Contractive diagonal Normal-Gamma RLS with dimension-scaled weight prior & unpenalised bias:
        # fast O(D) per step and rock-solid under online TD bootstrapping!
        eff_critic_cfg = BayesianHeadConfig(
            cov_mode="diagonal",
            prior_precision=max(2.0, 0.05 * feat_dim),
            bias_prior_precision=1.0,
            forgetting=0.998,
            adaptive_forgetting=True,
            forgetting_min=0.994,
        )
    else:
        eff_critic_cfg = auto_bayesian_head_config(feat_dim)

    critic_state, resolved_critic_cfg = init_bayesian_linear_head(
        feat_dim, len(hs), eff_critic_cfg, dtype=dtype,
    )

    k_pol = jr.fold_in(key, 1)
    pol = DiscretePolicyHead(
        cfg, nodes, int(num_actions), hidden_dim=config.hidden_dim, feature_dim=feat_dim, key=k_pol,
    )
    # Match ~0.01 initial weight scale so early logits start smoothly near uniform
    pol = eqx.tree_at(
        lambda p: p.op1.weight,
        pol,
        0.01 * jr.normal(jr.fold_in(k_pol, 2), pol.op1.weight.shape, dtype=dtype),
    )
    pol_ema = jax.tree_util.tree_map(lambda a: a.copy() if eqx.is_array(a) else a, pol)

    base_opt = optax.chain(
        optax.clip_by_global_norm(float(config.grad_clip)),
        optax.adamw(float(config.policy_lr), weight_decay=float(config.weight_decay)),
    )
    optim = (
        optax.MultiSteps(base_opt, every_k_schedule=int(config.grad_accum)).gradient_transformation()
        if int(config.grad_accum) > 1
        else base_opt
    )
    opt_state = optim.init(eqx.filter(pol, eqx.is_array))

    state = BayesianHabitualPolicyState(
        norm=norm_state,
        critic=critic_state,
        policy=pol,
        policy_ema=pol_ema,
        opt_state=opt_state,
        adv_mean=jnp.asarray(0.0, dtype=dtype),
        adv_ema=jnp.asarray(0.0, dtype=dtype),
        adv_scale=jnp.asarray(0.0, dtype=dtype),
        adv_count=jnp.asarray(0.0, dtype=dtype),
        source_nodes=nodes,
        num_actions=int(num_actions),
        horizons=hs,
        horizon_weights=hw,
        critic_config=resolved_critic_cfg,
    )
    resolved_cfg = BayesianHabitualPolicyConfig(
        horizons=hs,
        horizon_weights=hw,
        hidden_dim=config.hidden_dim,
        policy_lr=config.policy_lr,
        weight_decay=config.weight_decay,
        grad_clip=config.grad_clip,
        grad_accum=config.grad_accum,
        ema_decay=config.ema_decay,
        ema_gate_positive=config.ema_gate_positive,
        kl_ema_coef=config.kl_ema_coef,
        entropy_coef=config.entropy_coef,
        target_clip=config.target_clip,
        adv_clip=config.adv_clip,
        adv_floor=config.adv_floor,
        adv_ema_decay=config.adv_ema_decay,
        norm_decay=config.norm_decay,
        norm_eps=config.norm_eps,
        critic_config=resolved_critic_cfg,
    )
    return state, optim, resolved_cfg


def act_bayesian_habitual_policy(
    state: BayesianHabitualPolicyState,
    graph_states: Optional[Mapping[str, Array]] = None,
    *,
    features: Optional[Array] = None,
    config: BayesianHabitualPolicyConfig,
    key: PRNGKeyArray,
    explore_eps: Array = jnp.asarray(0.0, dtype=jnp.float32),
    prior_probs: Optional[Array] = None,
    update_norm: bool = True,
    greedy: bool = False,
) -> Tuple[BayesianHabitualPolicyState, Array, Array, Array, Array, Array]:
    """Normalise features, predict multi-horizon values & logits, and select an action.

    Pass either `features` (e.g. from `extract_pc_sensory_belief`) or `graph_states`
    (extracting `state.source_nodes`).

    Returns:
        `(new_state, phi, logits, probs, values, action)`
    """
    if features is not None:
        raw_feat = jnp.reshape(jnp.asarray(features, dtype=jnp.float32), (-1,))
    elif graph_states is not None:
        raw_feat = extract_graph_features(graph_states, state.source_nodes)
    else:
        raise ValueError("Pass either `graph_states` or `features` to `act_bayesian_habitual_policy`")
    new_norm, phi = apply_running_feature_norm(
        state.norm, raw_feat, update=update_norm, decay=config.norm_decay, eps=config.norm_eps,
    )
    values = predict_bayesian_linear_head(state.critic, phi, state.critic_config).mean
    logits = state.policy_ema.logits_from_features(phi)
    probs = jax.nn.softmax(logits)
    if greedy:
        action = jnp.argmax(logits)
    else:
        prior = (
            jnp.full((state.num_actions,), 1.0 / state.num_actions, dtype=probs.dtype)
            if prior_probs is None
            else jnp.asarray(prior_probs, dtype=probs.dtype)
        )
        mixed = (1.0 - explore_eps) * probs + explore_eps * prior
        action = jr.categorical(key, jnp.log(jnp.maximum(mixed, 1e-8)))
    new_state = eqx.tree_at(lambda s: s.norm, state, new_norm) if update_norm else state
    return new_state, phi, logits, probs, values, action


def update_bayesian_habitual_policy(
    state: BayesianHabitualPolicyState,
    optim: optax.GradientTransformation,
    phi: Array,
    action_idx: Array,
    value_targets: Array,
    *,
    config: BayesianHabitualPolicyConfig,
    value_preds_at_t: Optional[Array] = None,
    valid: Array = jnp.asarray(True),
) -> BayesianHabitualPolicyState:
    """Pure-JAX online update for both the Pillar-2 Bayesian critic and the KL-anchored
    Active Inference habitual policy (gated by `valid` for scan/mask compatibility)."""
    tgs = jnp.reshape(jnp.asarray(value_targets, dtype=phi.dtype), (len(state.horizons),))
    if config.target_clip is not None:
        tgs = jnp.clip(tgs, float(config.target_clip[0]), float(config.target_clip[1]))
    a_i = jnp.asarray(action_idx, dtype=jnp.int32)
    hw = jnp.asarray(state.horizon_weights, dtype=phi.dtype)

    v_ref = (
        predict_bayesian_linear_head(state.critic, phi, state.critic_config).mean
        if value_preds_at_t is None
        else jnp.reshape(jnp.asarray(value_preds_at_t, dtype=phi.dtype), (len(state.horizons),))
    )
    raw_adv = jnp.sum(hw * (tgs - v_ref))

    # 1. Exact conjugate Bayesian update for multi-horizon state-value critic V_h(z)
    crit_cand = update_bayesian_linear_head(state.critic, phi, tgs, state.critic_config)
    new_critic = jax.tree_util.tree_map(lambda n, o: jnp.where(valid, n, o), crit_cand, state.critic)

    # 2. Pure-JAX running advantage outlier clip, centring, and scaling
    has_stats = state.adv_count > 0.0
    d_ema = float(config.adv_ema_decay)
    floor = float(config.adv_floor)
    bnd = float(config.adv_clip) * jnp.maximum(state.adv_ema, floor)
    adv_c = jnp.where(has_stats & (config.adv_clip > 0.0), jnp.clip(raw_adv, -bnd, bnd), raw_adv)
    new_mean = jnp.where(has_stats, d_ema * state.adv_mean + (1.0 - d_ema) * adv_c, adv_c)
    adv_cent = adv_c - new_mean
    mag = jnp.abs(adv_cent)
    new_ema = jnp.where(has_stats, d_ema * state.adv_ema + (1.0 - d_ema) * mag, mag)
    new_scale = jnp.where(has_stats, d_ema * state.adv_scale + (1.0 - d_ema) * mag, mag)
    adv_norm = adv_cent / (jnp.maximum(new_scale, floor) + 1e-8)

    # 3. KL-Anchored Active Inference habitual policy gradient update
    ref_probs = jax.lax.stop_gradient(jax.nn.softmax(state.policy_ema.logits_from_features(phi)))
    ent_c = float(config.entropy_coef)
    kl_c = float(config.kl_ema_coef)

    def _pol_loss(pol_params, pol_static):
        pol = eqx.combine(pol_params, pol_static)
        logits = pol.logits_from_features(phi)
        log_p = jax.nn.log_softmax(logits)
        probs = jnp.exp(log_p)
        pg = -adv_norm * log_p[a_i]
        ent = -jnp.sum(probs * log_p)
        kl_trust = jnp.sum(ref_probs * (jnp.log(jnp.maximum(ref_probs, 1e-8)) - log_p))
        return pg - ent_c * ent + kl_c * kl_trust

    pol_params, pol_static = eqx.partition(state.policy, eqx.is_array)
    grads = jax.grad(_pol_loss)(pol_params, pol_static)
    updates, opt_cand = optim.update(grads, state.opt_state, pol_params)
    new_pol_params = optax.apply_updates(pol_params, updates)
    pol_cand = eqx.combine(new_pol_params, pol_static)

    ema_d = float(config.ema_decay)
    ema_params, _ = eqx.partition(state.policy_ema, eqx.is_array)
    ema_advance = valid & ((raw_adv >= 0.0) if bool(config.ema_gate_positive) else jnp.asarray(True))
    ema_params_cand = jax.tree_util.tree_map(
        lambda e, n: jnp.where(ema_advance, ema_d * e + (1.0 - ema_d) * n, e),
        ema_params,
        new_pol_params,
    )
    ema_cand = eqx.combine(ema_params_cand, pol_static)

    # Gate all state updates cleanly by `valid`
    def _gate(cand, cur):
        return jax.tree_util.tree_map(
            lambda n, o: jnp.where(valid, n, o) if eqx.is_array(n) else n, cand, cur,
        )

    return BayesianHabitualPolicyState(
        norm=state.norm,
        critic=new_critic,
        policy=_gate(pol_cand, state.policy),
        policy_ema=_gate(ema_cand, state.policy_ema),
        opt_state=_gate(opt_cand, state.opt_state),
        adv_mean=jnp.where(valid, new_mean, state.adv_mean),
        adv_ema=jnp.where(valid, new_ema, state.adv_ema),
        adv_scale=jnp.where(valid, new_scale, state.adv_scale),
        adv_count=jnp.where(valid, state.adv_count + 1.0, state.adv_count),
        source_nodes=state.source_nodes,
        num_actions=state.num_actions,
        horizons=state.horizons,
        horizon_weights=state.horizon_weights,
        critic_config=state.critic_config,
    )


# --------------------------------------------------------------------------- #
# 7. Continuous Active Inference Habitual Policy (`ContinuousPolicyHead` +
#    `BayesianContinuousHabitualPolicyState`)
# --------------------------------------------------------------------------- #

class ContinuousPolicyHead(eqx.Module):
    r"""Squashed-Gaussian continuous habitual policy $\pi_\theta(a \mid \phi)$
    with spatial-preserving linear path + optional nonlinear residual MLP
    (learns proportional steering on episode 1 and nonlinear speed$\times$curve
    throttle/braking smoothly online)."""

    lin_mean: eqx.nn.Linear
    mlp_in: Optional[eqx.nn.Linear]
    mlp_out: Optional[eqx.nn.Linear]
    log_std: Array
    action_low: Tuple[float, ...] = eqx.field(static=True)
    action_high: Tuple[float, ...] = eqx.field(static=True)
    feat_scale: float = eqx.field(static=True)
    max_mean: float = eqx.field(static=True)
    log_std_min: float = eqx.field(static=True)
    log_std_max: float = eqx.field(static=True)
    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)

    def __init__(
        self,
        feature_dim: int,
        action_dim: int,
        *,
        action_low: Sequence[float],
        action_high: Sequence[float],
        hidden_dim: Optional[int] = 128,
        init_mean_bias: Optional[Sequence[float]] = None,
        init_log_std: float = -0.75,
        log_std_min: float = -1.6,
        log_std_max: float = -0.15,
        max_mean: float = 2.2,
        source_nodes: Sequence[str] = (),
        key: PRNGKeyArray,
        dtype=jnp.float32,
    ):
        k1, k2, k3 = jr.split(key, 3)
        f_dim = int(feature_dim)
        a_dim = int(action_dim)
        # Dimension-invariant scaling keeps AdamW step size O(0.02) regardless of feature_dim
        f_scale = 1.0 / math.sqrt(max(f_dim / 64.0, 1.0))
        lin = eqx.nn.Linear(f_dim, a_dim, key=k1, dtype=dtype)
        lin = eqx.tree_at(
            lambda l: l.weight,
            lin,
            0.005 * jr.normal(k1, lin.weight.shape, dtype=dtype),
        )
        if init_mean_bias is not None:
            lin = eqx.tree_at(
                lambda l: l.bias,
                lin,
                jnp.asarray(init_mean_bias, dtype=dtype).reshape((a_dim,)),
            )
        else:
            lin = eqx.tree_at(lambda l: l.bias, lin, jnp.zeros((a_dim,), dtype=dtype))
        self.lin_mean = lin

        if hidden_dim is not None and int(hidden_dim) > 0:
            h_dim = int(hidden_dim)
            m_in = eqx.nn.Linear(f_dim, h_dim, key=k2, dtype=dtype)
            m_out = eqx.nn.Linear(h_dim, a_dim, use_bias=False, key=k3, dtype=dtype)
            m_out = eqx.tree_at(
                lambda l: l.weight,
                m_out,
                0.002 * jr.normal(k3, m_out.weight.shape, dtype=dtype),
            )
            self.mlp_in = m_in
            self.mlp_out = m_out
        else:
            self.mlp_in = None
            self.mlp_out = None

        self.log_std = jnp.full((a_dim,), float(init_log_std), dtype=dtype)
        self.action_low = tuple(float(x) for x in action_low)
        self.action_high = tuple(float(x) for x in action_high)
        self.feat_scale = float(f_scale)
        self.max_mean = float(max_mean)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.source_nodes = tuple(source_nodes)
        self.action_dim = a_dim

    def mean_and_std(self, phi: Array) -> Tuple[Array, Array]:
        """Return smoothly bounded pre-squash Gaussian `(mu, std)` of shape `(action_dim,)`."""
        mu_raw = self.lin_mean(phi * self.feat_scale)
        if self.mlp_in is not None and self.mlp_out is not None:
            h = self.mlp_in(phi)
            h = h / jnp.sqrt(jnp.mean(h * h) + 1e-4)  # RMSNorm stabilises online B=1 MLP!
            mu_raw = mu_raw + self.mlp_out(jax.nn.silu(h))
        # Smooth saturation guard prevents tanh dead-zone collapse while preserving 98% range
        mu = self.max_mean * jnp.tanh(mu_raw / self.max_mean)
        ls = jnp.clip(self.log_std, self.log_std_min, self.log_std_max)
        return mu, jnp.exp(ls)

    def squash(self, raw_u: Array) -> Array:
        """Map unconstrained `raw_u` to `[action_low, action_high]` via smooth `tanh`."""
        lo = jnp.asarray(self.action_low, dtype=raw_u.dtype)
        hi = jnp.asarray(self.action_high, dtype=raw_u.dtype)
        center = 0.5 * (hi + lo)
        half = 0.5 * (hi - lo)
        return center + half * jnp.tanh(raw_u)

    def log_prob_raw(self, phi: Array, raw_u: Array) -> Tuple[Array, Array, Array]:
        """Exact squashed-Gaussian `(log_prob, mu, std)` evaluated at `raw_u`."""
        mu, std = self.mean_and_std(phi)
        lo = jnp.asarray(self.action_low, dtype=raw_u.dtype)
        hi = jnp.asarray(self.action_high, dtype=raw_u.dtype)
        half = jnp.maximum(0.5 * (hi - lo), 1e-6)
        z = (raw_u - mu) / std
        lp_gauss = -0.5 * (z * z + 2.0 * jnp.log(std) + math.log(2.0 * math.pi))
        t = jnp.tanh(raw_u)
        log_det = jnp.log(half * jnp.maximum(1.0 - t * t, 1e-6))
        return jnp.sum(lp_gauss - log_det), mu, std


@dataclass(frozen=True)
class BayesianContinuousHabitualPolicyConfig:
    """Plug-and-play configuration for `BayesianContinuousHabitualPolicyState`."""
    horizons: Tuple[int, ...] = (5, 20, 40)
    horizon_weights: Optional[Tuple[float, ...]] = None
    hidden_dim: Optional[int] = None
    action_low: Tuple[float, ...] = (-1.0, 0.0, 0.0)
    action_high: Tuple[float, ...] = (1.0, 1.0, 1.0)
    init_mean_bias: Optional[Tuple[float, ...]] = None
    init_log_std: float = -0.50
    log_std_min: float = -1.4
    log_std_max: float = 0.0
    policy_lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    grad_accum: int = 4
    ema_decay: float = 0.99
    ema_gate_positive: bool = False
    kl_ema_coef: float = 0.10
    kl_prior_coef: float = 0.025
    prior_raw_u: Optional[Tuple[float, ...]] = None
    prior_std: float = 1.0
    entropy_coef: float = 0.005
    update_mode: str = "reinforce"
    natural_grad: bool = True
    awr_temperature: float = 0.75
    awr_max_weight: float = 8.0
    awr_neg_repel: float = 0.0
    awr_neg_margin: float = 1.0
    target_clip: Optional[Tuple[float, float]] = (-10.0, 15.0)
    adv_clip: float = 5.0
    adv_floor: float = 0.05
    adv_ema_decay: float = 0.99
    norm_decay: float = 0.999
    norm_eps: float = 1e-2
    critic_config: Optional[BayesianHeadConfig] = None


class BayesianContinuousHabitualPolicyState(eqx.Module):
    """System-1 Continuous Active Inference Habitual Policy + Pillar-2 Conjugate Bayesian Critic."""
    norm: RunningFeatureNormState
    critic: BayesianLinearHeadState
    policy: ContinuousPolicyHead
    policy_ema: ContinuousPolicyHead
    opt_state: Any
    adv_mean: Array
    adv_ema: Array
    adv_scale: Array
    adv_count: Array
    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    horizons: Tuple[int, ...] = eqx.field(static=True)
    horizon_weights: Tuple[float, ...] = eqx.field(static=True)
    critic_config: BayesianHeadConfig = eqx.field(static=True)


def init_bayesian_continuous_habitual_policy(
    model_or_config,
    action_dim: int,
    *,
    source_nodes: Optional[Sequence[str]] = None,
    feature_dim: Optional[int] = None,
    config: BayesianContinuousHabitualPolicyConfig = BayesianContinuousHabitualPolicyConfig(),
    key: PRNGKeyArray = jr.PRNGKey(0),
    dtype=jnp.float32,
) -> Tuple[BayesianContinuousHabitualPolicyState, optax.GradientTransformation, BayesianContinuousHabitualPolicyConfig]:
    """Initialise a continuous `BayesianContinuousHabitualPolicyState` and its Optax optimiser."""
    hs = tuple(sorted(set(int(h) for h in config.horizons)))
    if config.horizon_weights is None:
        hw = tuple(1.0 / len(hs) for _ in hs)
    else:
        s_w = sum(float(w) for w in config.horizon_weights)
        hw = tuple(float(w) / s_w for w in config.horizon_weights)

    if feature_dim is not None:
        nodes = tuple(source_nodes) if source_nodes is not None else ()
        feat_dim = int(feature_dim)
    else:
        cfg = getattr(model_or_config, "config", model_or_config)
        nodes = recommended_policy_nodes(cfg) if source_nodes is None else tuple(source_nodes)
        feat_dim = sum(int(math.prod(cfg.spec(n).shape)) for n in nodes)

    norm_state = init_running_feature_norm(feat_dim, dtype=dtype)
    if config.critic_config is not None:
        eff_critic_cfg = config.critic_config
    elif feat_dim > 256:
        eff_critic_cfg = BayesianHeadConfig(
            cov_mode="diagonal",
            prior_precision=max(2.0, 0.05 * feat_dim),
            bias_prior_precision=1.0,
            forgetting=0.998,
            adaptive_forgetting=True,
            forgetting_min=0.994,
        )
    else:
        eff_critic_cfg = auto_bayesian_head_config(feat_dim)

    critic_state, resolved_critic_cfg = init_bayesian_linear_head(
        feat_dim, len(hs), eff_critic_cfg, dtype=dtype,
    )
    pol = ContinuousPolicyHead(
        feat_dim,
        int(action_dim),
        action_low=config.action_low,
        action_high=config.action_high,
        hidden_dim=config.hidden_dim,
        init_mean_bias=config.init_mean_bias,
        init_log_std=config.init_log_std,
        log_std_min=config.log_std_min,
        log_std_max=config.log_std_max,
        source_nodes=nodes,
        key=jr.fold_in(key, 1),
        dtype=dtype,
    )
    pol_ema = jax.tree_util.tree_map(lambda a: a.copy() if eqx.is_array(a) else a, pol)

    base_opt = optax.chain(
        optax.clip_by_global_norm(float(config.grad_clip)),
        optax.adamw(float(config.policy_lr), weight_decay=float(config.weight_decay)),
    )
    optim = (
        optax.MultiSteps(base_opt, every_k_schedule=int(config.grad_accum)).gradient_transformation()
        if int(config.grad_accum) > 1
        else base_opt
    )
    opt_state = optim.init(eqx.filter(pol, eqx.is_array))

    state = BayesianContinuousHabitualPolicyState(
        norm=norm_state,
        critic=critic_state,
        policy=pol,
        policy_ema=pol_ema,
        opt_state=opt_state,
        adv_mean=jnp.asarray(0.0, dtype=dtype),
        adv_ema=jnp.asarray(0.0, dtype=dtype),
        adv_scale=jnp.asarray(0.0, dtype=dtype),
        adv_count=jnp.asarray(0.0, dtype=dtype),
        source_nodes=nodes,
        action_dim=int(action_dim),
        horizons=hs,
        horizon_weights=hw,
        critic_config=resolved_critic_cfg,
    )
    resolved_cfg = BayesianContinuousHabitualPolicyConfig(
        horizons=hs,
        horizon_weights=hw,
        hidden_dim=config.hidden_dim,
        action_low=config.action_low,
        action_high=config.action_high,
        init_mean_bias=config.init_mean_bias,
        init_log_std=config.init_log_std,
        log_std_min=config.log_std_min,
        log_std_max=config.log_std_max,
        policy_lr=config.policy_lr,
        weight_decay=config.weight_decay,
        grad_clip=config.grad_clip,
        grad_accum=config.grad_accum,
        ema_decay=config.ema_decay,
        ema_gate_positive=config.ema_gate_positive,
        kl_ema_coef=config.kl_ema_coef,
        kl_prior_coef=config.kl_prior_coef,
        prior_raw_u=config.prior_raw_u if config.prior_raw_u is not None else config.init_mean_bias,
        prior_std=config.prior_std,
        entropy_coef=config.entropy_coef,
        update_mode=config.update_mode,
        natural_grad=config.natural_grad,
        awr_temperature=config.awr_temperature,
        awr_max_weight=config.awr_max_weight,
        awr_neg_repel=config.awr_neg_repel,
        awr_neg_margin=config.awr_neg_margin,
        target_clip=config.target_clip,
        adv_clip=config.adv_clip,
        adv_floor=config.adv_floor,
        adv_ema_decay=config.adv_ema_decay,
        norm_decay=config.norm_decay,
        norm_eps=config.norm_eps,
        critic_config=resolved_critic_cfg,
    )
    return state, optim, resolved_cfg


def act_bayesian_continuous_habitual_policy(
    state: BayesianContinuousHabitualPolicyState,
    graph_states: Optional[Mapping[str, Array]] = None,
    *,
    features: Optional[Array] = None,
    config: BayesianContinuousHabitualPolicyConfig,
    key: PRNGKeyArray,
    explore_eps: Array = jnp.asarray(0.0, dtype=jnp.float32),
    prior_raw_u: Optional[Array] = None,
    explore_noise_scale: Array = jnp.asarray(1.0, dtype=jnp.float32),
    update_norm: bool = True,
    greedy: bool = False,
) -> Tuple[BayesianContinuousHabitualPolicyState, Array, Array, Array, Array, Array, Array]:
    """Normalise features, predict multi-horizon values & Squashed-Gaussian continuous action.

    When `not greedy` and `prior_raw_u` is provided, smoothly mixes `explore_eps`
    of the Active Inference habitual prior `prior_raw_u` into the sampling mean
    (exact continuous analogue of discrete `prior_probs` mixing).

    Returns:
        `(new_state, phi, mean_action, raw_u, std, values, action)`
    """
    if features is not None:
        raw_feat = jnp.reshape(jnp.asarray(features, dtype=jnp.float32), (-1,))
    elif graph_states is not None:
        raw_feat = extract_graph_features(graph_states, state.source_nodes)
    else:
        raise ValueError("Pass either `graph_states` or `features`")
    new_norm, phi = apply_running_feature_norm(
        state.norm, raw_feat, update=update_norm, decay=config.norm_decay, eps=config.norm_eps,
    )
    values = predict_bayesian_linear_head(state.critic, phi, state.critic_config).mean
    mu, std = state.policy_ema.mean_and_std(phi)
    mean_action = state.policy_ema.squash(mu)
    if greedy:
        raw_u = mu
    else:
        if prior_raw_u is not None:
            eps_c = jnp.clip(jnp.asarray(explore_eps, dtype=mu.dtype), 0.0, 1.0)
            mu_samp = (1.0 - eps_c) * mu + eps_c * jnp.asarray(prior_raw_u, dtype=mu.dtype)
        else:
            mu_samp = mu
        raw_u = mu_samp + (std * jnp.asarray(explore_noise_scale, dtype=std.dtype)) * jr.normal(key, mu.shape, dtype=mu.dtype)
    action = state.policy_ema.squash(raw_u)
    new_state = eqx.tree_at(lambda s: s.norm, state, new_norm) if update_norm else state
    return new_state, phi, mean_action, raw_u, std, values, action


def update_bayesian_continuous_habitual_policy(
    state: BayesianContinuousHabitualPolicyState,
    optim: optax.GradientTransformation,
    phi: Array,
    raw_u: Array,
    value_targets: Array,
    *,
    config: BayesianContinuousHabitualPolicyConfig,
    value_preds_at_t: Optional[Array] = None,
    behavior_mu: Optional[Array] = None,
    behavior_std: Optional[Array] = None,
    kl_prior_coef: Optional[Array] = None,
    prior_raw_u: Optional[Array] = None,
    valid: Array = jnp.asarray(True),
) -> BayesianContinuousHabitualPolicyState:
    """Pure-JAX online update for the Pillar-2 Bayesian critic and KL-anchored
    Squashed-Gaussian continuous Active Inference habitual policy.

    Optional `kl_prior_coef` and `prior_raw_u` JAX arrays override the static
    config values dynamically without triggering JIT recompilation (enabling
    smooth annealing of early exploration priors toward neutral control).
    """
    tgs = jnp.reshape(jnp.asarray(value_targets, dtype=phi.dtype), (len(state.horizons),))
    if config.target_clip is not None:
        tgs = jnp.clip(tgs, float(config.target_clip[0]), float(config.target_clip[1]))
    u_act = jnp.reshape(jnp.asarray(raw_u, dtype=phi.dtype), (state.action_dim,))
    hw = jnp.asarray(state.horizon_weights, dtype=phi.dtype)

    v_ref = (
        predict_bayesian_linear_head(state.critic, phi, state.critic_config).mean
        if value_preds_at_t is None
        else jnp.reshape(jnp.asarray(value_preds_at_t, dtype=phi.dtype), (len(state.horizons),))
    )
    raw_adv = jnp.sum(hw * (tgs - v_ref))

    # 1. Exact conjugate Bayesian update for multi-horizon state-value critic V_h(z)
    crit_cand = update_bayesian_linear_head(state.critic, phi, tgs, state.critic_config)
    new_critic = jax.tree_util.tree_map(lambda n, o: jnp.where(valid, n, o), crit_cand, state.critic)

    # 2. Pure-JAX running advantage outlier clip, centring, and scaling
    has_stats = state.adv_count > 0.0
    d_ema = float(config.adv_ema_decay)
    floor = float(config.adv_floor)
    bnd = float(config.adv_clip) * jnp.maximum(state.adv_ema, floor)
    adv_c = jnp.where(has_stats & (config.adv_clip > 0.0), jnp.clip(raw_adv, -bnd, bnd), raw_adv)
    new_mean = jnp.where(has_stats, d_ema * state.adv_mean + (1.0 - d_ema) * adv_c, adv_c)
    adv_cent = adv_c - new_mean
    mag = jnp.abs(adv_cent)
    new_ema = jnp.where(has_stats, d_ema * state.adv_ema + (1.0 - d_ema) * mag, mag)
    new_scale = jnp.where(has_stats, d_ema * state.adv_scale + (1.0 - d_ema) * mag, mag)
    adv_norm = adv_cent / (jnp.maximum(new_scale, floor) + 1e-8)

    # 3. Exact analytical Gaussian KL-anchored continuous Active Inference policy update
    #    * `kl_ema_coef`: trust region KL(pi_ema || pi_theta)
    #    * `kl_prior_coef`: Active Inference prior KL(pi_theta || N(prior_raw_u, prior_std^2))
    #      (continuous analogue of discrete entropy pulling logits from dead corners!)
    #    * Optional detached importance-sampling ratio `rho` when `behavior_mu` differs from `ref_mu`
    ref_mu, ref_std = jax.lax.stop_gradient(state.policy_ema.mean_and_std(phi))
    ent_c = float(config.entropy_coef)
    kl_c = float(config.kl_ema_coef)
    kl_p_c = (
        jnp.asarray(float(config.kl_prior_coef), dtype=phi.dtype)
        if kl_prior_coef is None
        else jnp.asarray(kl_prior_coef, dtype=phi.dtype)
    )
    if prior_raw_u is not None:
        prior_mu = jnp.asarray(prior_raw_u, dtype=phi.dtype).reshape((state.action_dim,))
    elif config.prior_raw_u is None:
        prior_mu = jnp.zeros((state.action_dim,), dtype=phi.dtype)
    else:
        prior_mu = jnp.asarray(config.prior_raw_u, dtype=phi.dtype).reshape((state.action_dim,))
    prior_sd = jnp.asarray(max(float(config.prior_std), 1e-3), dtype=phi.dtype)

    if behavior_mu is not None:
        b_mu = jnp.reshape(jnp.asarray(behavior_mu, dtype=phi.dtype), (state.action_dim,))
        b_sd = (
            ref_std
            if behavior_std is None
            else jnp.maximum(jnp.reshape(jnp.asarray(behavior_std, dtype=phi.dtype), (state.action_dim,)), 1e-4)
        )
        lp_ema = -0.5 * jnp.sum(((u_act - ref_mu) / ref_std) ** 2 + 2.0 * jnp.log(ref_std))
        lp_beh = -0.5 * jnp.sum(((u_act - b_mu) / b_sd) ** 2 + 2.0 * jnp.log(b_sd))
        is_ratio = jax.lax.stop_gradient(jnp.clip(jnp.exp(jnp.clip(lp_ema - lp_beh, -4.0, 2.0)), 0.2, 2.0))
    else:
        is_ratio = jnp.asarray(1.0, dtype=phi.dtype)

    neg_repel_w = jnp.asarray(0.0, dtype=phi.dtype)
    if config.update_mode == "awr":
        pg_weight = jnp.clip(
            jnp.exp(jnp.clip(adv_norm, -3.0, 3.0) / max(float(config.awr_temperature), 1e-4)),
            0.0,
            float(config.awr_max_weight),
        )
    elif config.update_mode == "awr_pos":
        # Online B=1 Self-Imitation AWR: strictly zero imitation when raw advantage <= 0
        # (prevents temporally-correlated off-track episodes from being self-cloned) and
        # smooth C^0 exponential amplification expm1(adv / (scale * tau)) for positive surprises.
        adv_pos_norm = jnp.maximum(adv_c, 0.0) / (jnp.maximum(new_scale, floor) + 1e-8)
        pg_weight = jnp.where(
            adv_c > 0.0,
            jnp.clip(
                jnp.expm1(jnp.clip(adv_pos_norm, 0.0, 3.0) / max(float(config.awr_temperature), 1e-4)),
                0.0,
                float(config.awr_max_weight),
            ),
            jnp.asarray(0.0, dtype=phi.dtype),
        )
        if float(config.awr_neg_repel) > 0.0:
            # Bounded, proximity-masked mean repulsion for severe crashes (A < -margin * scale)
            adv_neg_norm = jnp.maximum(-adv_c, 0.0) / (jnp.maximum(new_scale, floor) + 1e-8)
            excess = jax.nn.relu(adv_neg_norm - float(config.awr_neg_margin))
            max_repel = 0.5 * max(kl_c, 0.2)
            neg_repel_w = jnp.clip(float(config.awr_neg_repel) * excess, 0.0, max_repel)
    else:
        pg_weight = is_ratio * adv_norm

    use_nat = bool(config.natural_grad)

    def _pol_loss(pol_params, pol_static):
        pol = eqx.combine(pol_params, pol_static)
        if use_nat:
            mu, std = pol.mean_and_std(phi)
            mu_sg = jax.lax.stop_gradient(mu)
            # Exact Fisher-Natural Policy Gradient for diagonal Gaussian:
            #   F_mu = 1 / std^2  => F_mu^{-1} grad_mu(-log pi) = -(u - mu)  [eliminates 1/std^2 blowup!]
            #   F_log_std = 2     => damped 0.25x score prevents single-episode variance collapse
            lp_mu_nat = -0.5 * jnp.sum((u_act - mu) ** 2)
            lp_std_nat = -0.125 * jnp.sum(((u_act - mu_sg) / std) ** 2 + 2.0 * jnp.log(std))
            pg = -pg_weight * (lp_mu_nat + lp_std_nat)
        else:
            lp, mu, std = pol.log_prob_raw(phi, u_act)
            pg = -pg_weight * lp
        if float(config.awr_neg_repel) > 0.0:
            # Proximity-masked Gaussian kernel repulsion on mu ONLY (never collapses std or blows up far away)
            std_sg = jax.lax.stop_gradient(jnp.maximum(std, 1e-2))
            mu_sg_r = jax.lax.stop_gradient(mu)
            dist2 = jnp.mean(((u_act - mu_sg_r) / std_sg) ** 2)
            prox = jnp.exp(-0.5 * jnp.minimum(dist2, 16.0))
            pg = pg - neg_repel_w * prox * (0.5 * jnp.sum((u_act - mu) ** 2))
        ent = jnp.sum(jnp.log(std) + 0.5 * (1.0 + math.log(2.0 * math.pi)))
        kl_trust = jnp.sum(
            jnp.log(std / ref_std) + (ref_std ** 2 + (ref_mu - mu) ** 2) / (2.0 * std ** 2) - 0.5
        )
        kl_prior = jnp.sum(
            jnp.log(prior_sd / std) + (std ** 2 + (mu - prior_mu) ** 2) / (2.0 * prior_sd ** 2) - 0.5
        )
        return pg - ent_c * ent + kl_c * kl_trust + kl_p_c * kl_prior

    pol_params, pol_static = eqx.partition(state.policy, eqx.is_array)
    grads = jax.grad(_pol_loss)(pol_params, pol_static)
    updates, opt_cand = optim.update(grads, state.opt_state, pol_params)
    new_pol_params = optax.apply_updates(pol_params, updates)
    pol_cand = eqx.combine(new_pol_params, pol_static)

    ema_d = float(config.ema_decay)
    ema_params, _ = eqx.partition(state.policy_ema, eqx.is_array)
    ema_advance = valid & ((raw_adv >= 0.0) if bool(config.ema_gate_positive) else jnp.asarray(True))
    ema_params_cand = jax.tree_util.tree_map(
        lambda e, n: jnp.where(ema_advance, ema_d * e + (1.0 - ema_d) * n, e),
        ema_params,
        new_pol_params,
    )
    ema_cand = eqx.combine(ema_params_cand, pol_static)

    def _gate(cand, cur):
        return jax.tree_util.tree_map(
            lambda n, o: jnp.where(valid, n, o) if eqx.is_array(n) else n, cand, cur,
        )

    return BayesianContinuousHabitualPolicyState(
        norm=state.norm,
        critic=new_critic,
        policy=_gate(pol_cand, state.policy),
        policy_ema=_gate(ema_cand, state.policy_ema),
        opt_state=_gate(opt_cand, state.opt_state),
        adv_mean=jnp.where(valid, new_mean, state.adv_mean),
        adv_ema=jnp.where(valid, new_ema, state.adv_ema),
        adv_scale=jnp.where(valid, new_scale, state.adv_scale),
        adv_count=jnp.where(valid, state.adv_count + 1.0, state.adv_count),
        source_nodes=state.source_nodes,
        action_dim=state.action_dim,
        horizons=state.horizons,
        horizon_weights=state.horizon_weights,
        critic_config=state.critic_config,
    )
