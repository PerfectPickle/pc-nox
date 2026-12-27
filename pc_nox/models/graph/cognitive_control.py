r"""graph/cognitive_control.py

Closed-Loop Reactive Active Inference ($F_{\text{active}}$), 4-Tier Meta-Cognitive
Control (Habit vs. Deliberation & Prospective Precision Override), and
Calibration-Free Intermittent Active Inference for `pc-nox`.

All components are orthogonal, static-shape Equinox PyTrees (`jax.jit` /
`jax.vmap` / `jax.lax.scan` safe) that compose seamlessly with `GraphModel`,
`BayesianHabitualPolicyState`, `plan_discrete_efe`, `plan_cem_efe`,
`ExpandingRegimeState`, and `RetryPomdpState`:

1. **Temporally Factorized Closed-Loop Reactive $F_{\text{active}}$ Planner
   (`plan_reactive_f_active`)** (Nuijten, van de Laar & de Vries, *TMLR* 2026):
   Fixes open-loop planning myopia by optimising a causal, observation/memory-
   contingent reactive policy $q_t(u_t \mid m_t)$ minimizing Expected Free Energy
   directly as Variational Free Energy with epistemic priors (risk + ambiguity
   - state IG - optional parameter IG) in linear-in-horizon $\mathcal{O}(T)$ time.
2. **4-Tier Effort-Aware Cognitive Control (`MetaControlState`)**
   (Proietti, Parr, Tessari, Friston & Pezzulo, *Phys. Life Rev.* 2025;
   Fountas et al., *NeurIPS* 2020):
   Monitors Bayesian surprise (LC) and Cognitive Conflict
   $D_{\text{KL}}[\pi_{\text{delib}} \| \pi_{\text{habit}}]$ (dACC) to arbitrate
   M3 (Habit-only) $\to$ M2 (Surprise-triggered deliberation) $\to$ M1 (Prospective
   fictive-rollout precision override $\gamma'$), breaking the standard-AIF
   habit lock-in vicious cycle. Learns net Value of Control online via a Pillar-2
   conjugate `BayesianLinearHeadState` and outputs Fountas et al.'s logistic
   habit-divergence transition precision annealing factor $\omega_t$.
3. **Calibration-Free Intermittent Active Inference (`IntermittentPlanState`)**
   (Klar et al., *Entropy* 2026; Fountas et al., 2020; Yokozawa et al., 2025):
   Decouples planning from acting via the zero-threshold EFE Error Trigger
   ($G(k) > \hat{G}(k)$), closed-form diagonal Gaussian $D_{\text{JS}}$ belief
   divergence trigger, refractory open-loop intervals (protecting online $B=1$
   system ID), decision-margin early stopping $T_{\text{dec}}$, and multi-modal
   action-chunk CEM proposal seeding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jax.scipy.special import digamma
from jaxtyping import Array, PRNGKeyArray

from .bayesian_heads import (
    BayesianHeadConfig,
    BayesianLinearHeadState,
    init_bayesian_linear_head,
    predict_bayesian_linear_head,
    update_bayesian_linear_head,
)

_EPS = 1e-8


# --------------------------------------------------------------------------- #
# 1. Closed-Loop Reactive F_active Planner (Nuijten, van de Laar & de Vries, 2026)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ReactiveFActiveConfig:
    """Static configuration for closed-loop reactive $F_{\\text{active}}$ planning.

    Attributes:
        horizon: Planning horizon $T \\ge 1$.
        n_opt_steps: Number of Adam variational optimisation steps over the
            reactive finite-state controller logits.
        lr: Adam learning rate for variational policy optimisation.
        w_pragmatic: Weight on pragmatic risk $-\\mathbb{E}[\\ln \\hat{p}(o)]$.
        w_ambiguity: Weight on expected ambiguity $\\mathbb{E}_{q(s)}[H[P(o|s)]]$.
        w_state_ig: Weight on State Information Gain (epistemic salience).
        w_param_ig: Weight on Dirichlet Parameter IG (novelty) when `A_counts`
            or `B_counts` are provided.
        policy_entropy_weight: Regularising action-entropy temperature $\\tau_u$.
        discount: Per-step temporal discount $\\gamma \\in (0, 1]$.
        use_memory_latch: If True, maintains an $M$-slot belief-memory index
            updated from informative observations so reactive policies remember
            earlier cues across uninformative intermediate steps.
    """
    horizon: int = 3
    n_opt_steps: int = 120
    lr: float = 0.15
    w_pragmatic: float = 1.0
    w_ambiguity: float = 1.0
    w_state_ig: float = 1.0
    w_param_ig: float = 0.5
    policy_entropy_weight: float = 0.05
    discount: float = 0.98
    use_memory_latch: bool = True

    def __post_init__(self):
        if self.horizon < 1 or self.n_opt_steps < 1:
            raise ValueError("horizon and n_opt_steps must be >= 1")
        if self.lr <= 0.0 or not (0.0 < self.discount <= 1.0):
            raise ValueError("lr > 0 and discount in (0, 1] required")


class ReactivePlanResult(NamedTuple):
    """Output of `plan_reactive_f_active`."""
    action: Array                # () int32 optimal immediate action
    action_probs: Array          # (A,) q_0(u_0)
    reactive_policies: Array     # (T-1, M, A) closed-loop contingency policies q_t(u_t | m_t)
    f_active: Array              # () scalar optimised F_active objective (lower is better)
    pragmatic_risk: Array        # () scalar discounted pragmatic risk
    expected_ambiguity: Array    # () scalar discounted ambiguity
    state_ig: Array              # () scalar discounted state information gain
    param_ig: Array              # () scalar discounted parameter information gain


def _dirichlet_salience_vector(counts: Array) -> Array:
    """Expected Dirichlet novelty $\\frac{1}{2}\\sum_k \\bar{p}_k (1/a_k - 1/A_0)$
    approximating exact parameter IG per column of a Dirichlet tensor `(..., K, cols)`."""
    a = jnp.maximum(counts, 1e-4)
    a0 = jnp.sum(a, axis=-2, keepdims=True)
    p = a / a0
    # Exact expected KL of 1-step Dirichlet update (Friston et al., 2017)
    # E_k[ log(A0/a_k) + psi(a_k) - psi(A0) + 1/a_k - 1/A0 ]
    kl_k = jnp.log(a0 / a) + digamma(a) - digamma(a0) + (1.0 / a) - (1.0 / a0)
    return jnp.maximum(jnp.sum(p * kl_k, axis=-2), 0.0)


def _reactive_rollout_objective(
    logits_0: Array,
    logits_react: Array,
    mem_gate_logits: Array,
    A: Array,
    B: Array,
    C_obs: Array,
    D: Array,
    config: ReactiveFActiveConfig,
    *,
    A_counts: Optional[Array] = None,
    B_counts: Optional[Array] = None,
    habit_log_prior: Optional[Array] = None,
):
    """Differentiable linear-in-$T$ closed-loop rollout of $F_{\\text{active}}$.

    Carries joint `(M, S)` distribution $q_t(m_t, s_t)$ over `(memory_slot, hidden_state)`
    where $M = O$ (observation-indexed memory slots). At each step $t$:
      - Action $u_t$ is strictly causal: $q_0(u_0)$ at $t=0$, and $q_t(u_t \\mid m_t)$
        for $t \\ge 1$, so the agent can ONLY react to information actually observed!
      - Given observation $o_{t+1}$, memory slot $m_{t+1}$ either latches $o_{t+1}$
        or retains $m_t$ via a learned differentiable gate $g_t(m_t, o_{t+1}) \\in (0, 1)$,
        allowing multi-step memory of earlier epistemic cues across neutral corridors.
    """
    O_dim, S_dim = A.shape
    A_dim = B.shape[0]
    A_safe = jnp.clip(A, _EPS, 1.0)
    A_safe = A_safe / jnp.sum(A_safe, axis=0, keepdims=True)
    B_safe = jnp.clip(B, _EPS, 1.0)
    B_safe = B_safe / jnp.sum(B_safe, axis=1, keepdims=True)

    # Precompute per-state observation entropy H[P(o|s)]
    H_A = -jnp.sum(A_safe * jnp.log(A_safe), axis=0)  # (S,)
    a_nov = _dirichlet_salience_vector(A_counts) if A_counts is not None else jnp.zeros((S_dim,), dtype=jnp.float32)
    b_nov = (
        _dirichlet_salience_vector(B_counts)  # (A, S)
        if B_counts is not None
        else jnp.zeros((A_dim, S_dim), dtype=jnp.float32)
    )

    T = config.horizon
    q_u0 = jax.nn.softmax(logits_0)  # (A,)
    # Initial joint (M, S): concentrate all probability on slot 0 at t=0
    q_ms = jnp.zeros((O_dim, S_dim), dtype=jnp.float32).at[0].set(D / jnp.maximum(jnp.sum(D), _EPS))

    total_risk = jnp.asarray(0.0, dtype=jnp.float32)
    total_ambig = jnp.asarray(0.0, dtype=jnp.float32)
    total_sig = jnp.asarray(0.0, dtype=jnp.float32)
    total_pig = jnp.asarray(0.0, dtype=jnp.float32)
    total_ent = jnp.asarray(0.0, dtype=jnp.float32)

    for t in range(T):
        disc = float(config.discount ** t)
        if t == 0:
            # Broadcast initial policy across memory slots (only slot 0 has mass)
            pi_t = jnp.broadcast_to(q_u0[None, :], (O_dim, A_dim))
            ent_t = -jnp.sum(q_u0 * jnp.log(jnp.maximum(q_u0, _EPS)))
            if habit_log_prior is not None:
                total_risk = total_risk - jnp.sum(q_u0 * habit_log_prior)
        else:
            pi_t = jax.nn.softmax(logits_react[t - 1], axis=-1)  # (M, A)
            q_m = jnp.sum(q_ms, axis=-1)  # (M,)
            ent_per_m = -jnp.sum(pi_t * jnp.log(jnp.maximum(pi_t, _EPS)), axis=-1)
            ent_t = jnp.sum(q_m * ent_per_m)

        # Per-(m, a) state transition: (M, A, S') for EXACT action-conditioned State IG I(S'; O | M, U)
        q_ms_given_m = q_ms / jnp.maximum(jnp.sum(q_ms, axis=-1, keepdims=True), _EPS)  # (M, S)
        q_s_next_ma = jnp.einsum("ms,ans->man", q_ms_given_m, B_safe)                   # (M, A, S')
        q_o_next_ma = jnp.einsum("os,mas->mao", A_safe, q_s_next_ma)                    # (M, A, O)
        H_o_ma = -jnp.sum(q_o_next_ma * jnp.log(jnp.maximum(q_o_next_ma, _EPS)), axis=-1)  # (M, A)
        H_A_ma = jnp.einsum("mas,s->ma", q_s_next_ma, H_A)                              # (M, A)
        q_m_mass = jnp.sum(q_ms, axis=-1)                                               # (M,)
        q_ma_weight = q_m_mass[:, None] * pi_t                                          # (M, A)
        sig_t = jnp.sum(q_ma_weight * jnp.maximum(H_o_ma - H_A_ma, 0.0))

        # Joint (M, S, A) = q(m, s) * q(u | m)
        q_msa = q_ms[:, :, None] * pi_t[:, None, :]  # (M, S, A)
        # Transition to next state s' per memory branch: (M, S')
        q_ms_next = jnp.einsum("msa,ans->mn", q_msa, B_safe)
        q_s_next = jnp.sum(q_ms_next, axis=0)  # (S',)

        # Observation likelihood per memory branch: (M, O, S')
        q_mos = q_ms_next[:, None, :] * A_safe[None, :, :]  # (M, O, S')
        # Marginal observation distribution: (O,)
        q_o_next = jnp.sum(q_mos, axis=(0, 2))

        # Pragmatic risk: -E_{q(o)}[C_obs(o)]
        risk_t = -jnp.sum(q_o_next * C_obs)
        # Expected ambiguity: E_{q(s')}[H[P(o|s')]]
        ambig_t = jnp.sum(q_s_next * H_A)

        # Parameter IG (novelty over A and B)
        q_sa = jnp.sum(q_msa, axis=0)  # (S, A)
        pig_t = jnp.sum(q_s_next * a_nov) + jnp.sum(q_sa.T * b_nov)

        total_risk = total_risk + disc * risk_t
        total_ambig = total_ambig + disc * ambig_t
        total_sig = total_sig + disc * sig_t
        total_pig = total_pig + disc * pig_t
        total_ent = total_ent + disc * ent_t

        # Advance memory slot m_{t+1}: either latch new observation o_{t+1} or keep m_t
        if t < T - 1:
            if config.use_memory_latch:
                gate = jax.nn.sigmoid(mem_gate_logits[t])  # (M, O)
                # Latch branch: new slot index = o (sum over old m)
                latched = jnp.einsum("mo,mos->os", gate, q_mos)        # (O, S')
                # Retain branch: keep slot index = m (sum over o)
                retained = jnp.einsum("mo,mos->ms", 1.0 - gate, q_mos) # (M, S')
                q_ms = latched + retained
            else:
                q_ms = jnp.sum(q_mos, axis=0)  # (O, S')

    f_active = (
        config.w_pragmatic * total_risk
        + config.w_ambiguity * total_ambig
        - config.w_state_ig * total_sig
        - config.w_param_ig * total_pig
        - config.policy_entropy_weight * total_ent
    )
    return f_active, (total_risk, total_ambig, total_sig, total_pig)


def plan_reactive_f_active(
    A: Array,
    B: Array,
    C_obs: Array,
    D: Array,
    config: ReactiveFActiveConfig = ReactiveFActiveConfig(),
    *,
    A_counts: Optional[Array] = None,
    B_counts: Optional[Array] = None,
    habit_log_prior: Optional[Array] = None,
) -> ReactivePlanResult:
    r"""Plan a closed-loop, observation/memory-contingent reactive policy via
    Expected Free Energy as Variational Inference ($F_{\text{active}}$,
    Nuijten, van de Laar & de Vries, *TMLR* 2026).

    Unlike open-loop EFE over fixed action sequences $u_{0:T-1}$, this optimises
    strictly causal contingency policies $q_t(u_t \mid m_t)$ in $\mathcal{O}(T)$
    time, enabling true epistemic cue-seeking in stochastic environments where
    later actions must adapt to intermediate observations (e.g. Stochastic
    Reactivity Maze, T-Maze, DoorKey).

    Args:
        A: `(O, S)` observation likelihood $P(o \mid s)$.
        B: `(A, S, S)` transition tensor $B[a, s', s] = P(s' \mid s, a)$.
        C_obs: `(O,)` log preference prior $\ln \hat{p}(o)$.
        D: `(S,)` current state belief $q(s_0)$.
        config: Static `ReactiveFActiveConfig`.
        A_counts: Optional `(O, S)` Dirichlet counts for observation parameter IG.
        B_counts: Optional `(A, S, S)` Dirichlet counts for transition parameter IG.
        habit_log_prior: Optional `(A,)` log habit prior on immediate action $u_0$.

    Returns:
        `ReactivePlanResult` with immediate optimal action, distribution $q_0(u_0)$,
        contingency policies $q_t(u_t \mid m_t)$, and decomposed EFE terms.
    """
    A_arr = jnp.asarray(A, dtype=jnp.float32)
    B_arr = jnp.asarray(B, dtype=jnp.float32)
    C_arr = jnp.asarray(C_obs, dtype=jnp.float32)
    D_arr = jnp.asarray(D, dtype=jnp.float32)

    O_dim = A_arr.shape[0]
    A_dim = B_arr.shape[0]
    T = config.horizon

    params0 = (
        jnp.zeros((A_dim,), dtype=jnp.float32),
        jnp.zeros((max(T - 1, 1), O_dim, A_dim), dtype=jnp.float32),
        jnp.full((max(T - 1, 1), O_dim, O_dim), 2.0, dtype=jnp.float32),  # start mostly latching
    )
    opt = optax.adam(config.lr)
    opt_state0 = opt.init(params0)

    def loss_fn(params):
        l0, lr_, lg = params
        return _reactive_rollout_objective(
            l0, lr_, lg, A_arr, B_arr, C_arr, D_arr, config,
            A_counts=A_counts, B_counts=B_counts, habit_log_prior=habit_log_prior,
        )

    def opt_step(carry, _):
        params, ost = carry
        (val, _), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, ost = opt.update(grads, ost, params)
        params = optax.apply_updates(params, updates)
        return (params, ost), val

    (params_f, _), _ = jax.lax.scan(opt_step, (params0, opt_state0), xs=None, length=config.n_opt_steps)
    f_val, (risk, ambig, sig, pig) = loss_fn(params_f)
    q_u0 = jax.nn.softmax(params_f[0])
    react_pi = jax.nn.softmax(params_f[1], axis=-1) if T > 1 else jnp.zeros((0, O_dim, A_dim), dtype=jnp.float32)

    return ReactivePlanResult(
        action=jnp.argmax(q_u0).astype(jnp.int32),
        action_probs=q_u0,
        reactive_policies=react_pi,
        f_active=f_val,
        pragmatic_risk=risk,
        expected_ambiguity=ambig,
        state_ig=sig,
        param_ig=pig,
    )


# --------------------------------------------------------------------------- #
# 2. 4-Tier Cognitive Control: Habits vs. Deliberation & Prospective Override
#    (Proietti, Friston, Pezzulo et al., 2025; Fountas et al., 2020)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MetaControlConfig:
    """Static configuration for effort-aware 3-mode cognitive control (M3/M2/M1)
    and habit-divergence transition precision annealing $\\omega_t$."""
    gamma_init: float = 2.0             # initial deliberative policy precision gamma
    gamma_min: float = 0.5
    gamma_max: float = 16.0
    prospective_lr: float = 2.5         # boost rate for prospective fictive precision gamma'
    prospective_decay: float = 0.08     # gentle decay of gamma' back toward baseline when conflict resolves
    surprise_trigger_z: float = 1.2     # Bayesian surprise threshold waking M3 -> M2
    conflict_override_kl: float = 0.35  # cognitive conflict D_KL[pi_G || pi_E] waking M2 -> M1
    habit_weight_m2: float = 1.0        # habit prior weight in normal M2 deliberation
    habit_weight_m1: float = 0.05       # relaxed habit weight during M1 prospective override
    effort_cost_m2: float = 0.05        # compute penalty for engaging deliberation
    effort_cost_m1: float = 0.12        # compute penalty for full prospective override
    # Fountas et al. (2020) Eq. 10 logistic transition precision annealing omega_t
    omega_min: float = 0.35
    omega_max: float = 1.5
    omega_midpoint_kl: float = 0.35
    omega_slope: float = 0.15
    voc_forgetting: float = 0.99

    def __post_init__(self):
        if not (0.0 < self.gamma_min <= self.gamma_init <= self.gamma_max):
            raise ValueError("Require 0 < gamma_min <= gamma_init <= gamma_max")
        if not (0.0 < self.omega_min <= self.omega_max):
            raise ValueError("Require 0 < omega_min <= omega_max")


class MetaControlState(eqx.Module):
    """Online state for 3-mode meta-cognitive control & Value-of-Control head."""
    gamma_delib: Array                  # () current behavioural precision gamma
    gamma_prospective: Array            # () higher-level prospective precision gamma'
    voc_head: BayesianLinearHeadState   # online conjugate head predicting net VoC
    last_mode: Array                    # () int32: 0=M3(habit), 1=M2(delib), 2=M1(override)
    last_conflict: Array                # () float32 D_KL[pi_G || pi_E]
    transition_omega: Array             # () float32 Fountas precision-annealing factor
    steps: Array                        # () int32


class MetaControlDecision(NamedTuple):
    """Per-step cognitive control arbitration result."""
    mode: Array                         # () int32: 0=M3, 1=M2, 2=M1
    action_probs: Array                 # (A,) final arbitrated action distribution
    action: Array                       # () int32 greedy action
    cognitive_conflict: Array           # () D_KL[pi_delib || pi_habit]
    effective_gamma: Array              # () policy precision applied to EFE
    effective_habit_weight: Array       # () habit prior weight applied
    transition_omega: Array             # () top-down transition prior precision multiplier
    predicted_voc: Array                # () predicted net Value of Control
    relax_ema_anchor: Array             # () bool signal to relax BayesianHabitualPolicyState KL-EMA


def _voc_head_config(cfg: MetaControlConfig) -> BayesianHeadConfig:
    return BayesianHeadConfig(
        cov_mode="sherman_morrison",
        forgetting=cfg.voc_forgetting,
        prior_precision=2.0,
        bias_prior_precision=1.0,
    )


def init_meta_control(config: MetaControlConfig = MetaControlConfig()) -> MetaControlState:
    """Initialise a `MetaControlState` with conjugate Value-of-Control tracker."""
    voc_cfg = _voc_head_config(config)
    # 4 telemetry features: [surprise_z, conflict_kl, habit_entropy, prev_mode_frac]
    voc_head, _ = init_bayesian_linear_head(in_dim=4, out_dim=1, config=voc_cfg)
    return MetaControlState(
        gamma_delib=jnp.asarray(config.gamma_init, dtype=jnp.float32),
        gamma_prospective=jnp.asarray(config.gamma_init, dtype=jnp.float32),
        voc_head=voc_head,
        last_mode=jnp.asarray(0, dtype=jnp.int32),
        last_conflict=jnp.asarray(0.0, dtype=jnp.float32),
        transition_omega=jnp.asarray(1.0, dtype=jnp.float32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def habit_divergence_transition_precision(
    conflict_kl: Array,
    config: MetaControlConfig = MetaControlConfig(),
) -> Array:
    r"""Fountas et al. (2020) Eq. 10 logistic transition precision annealing:

    $$\omega_t = \omega_{\min} + (\omega_{\max} - \omega_{\min})\,
      \sigma\!\left(\frac{b - D_t}{c}\right)$$

    High habit–planner divergence relaxes top-down transition priors (trusting
    bottom-up sensory evidence during regime shifts); low divergence tightens
    priors to encourage disentangled slow factors.
    """
    logit = (config.omega_midpoint_kl - jnp.asarray(conflict_kl, dtype=jnp.float32)) / max(config.omega_slope, 1e-4)
    return config.omega_min + (config.omega_max - config.omega_min) * jax.nn.sigmoid(logit)


def decide_meta_control(
    state: MetaControlState,
    habit_probs: Array,
    *,
    surprise_z: Array,
    delib_efe_per_action: Optional[Array] = None,
    config: MetaControlConfig = MetaControlConfig(),
) -> Tuple[MetaControlState, MetaControlDecision]:
    r"""Arbitrate M3 (Habit) vs M2 (Deliberate) vs M1 (Prospective Override).

    Fixes standard AIF's habit lock-in vicious cycle (Proietti et al., 2025):
    when Bayesian surprise wakes deliberation and Cognitive Conflict
    $D_{\text{KL}}[\pi_G \| \pi_E]$ exceeds `conflict_override_kl`, fictive
    rollouts evaluated *without* the habit prior boost prospective precision
    $\gamma'$ and suppress the entrenched habit prior until the new regime
    consolidates.

    Args:
        state: Current `MetaControlState`.
        habit_probs: `(A,)` habitual policy distribution $\pi_E(a)$.
        surprise_z: Scalar normalised Bayesian surprise z-score.
        delib_efe_per_action: Optional `(A,)` deliberative EFE $G(a)$ (lower is
            better). When omitted (`None`), stays in M3 habit mode unless
            `surprise_z` triggers deliberation (caller should then invoke planner
            and re-call with `delib_efe_per_action`).
        config: Static `MetaControlConfig`.

    Returns:
        `(next_state, decision)`.
    """
    p_hab = jnp.clip(jnp.asarray(habit_probs, dtype=jnp.float32), _EPS, 1.0)
    p_hab = p_hab / jnp.sum(p_hab)
    log_hab = jnp.log(p_hab)
    hab_ent = -jnp.sum(p_hab * log_hab)
    surp = jnp.asarray(surprise_z, dtype=jnp.float32)

    voc_cfg = _voc_head_config(config)
    meta_feat = jnp.array(
        [surp, state.last_conflict, hab_ent, state.last_mode.astype(jnp.float32) * 0.5],
        dtype=jnp.float32,
    )
    voc_pred = predict_bayesian_linear_head(state.voc_head, meta_feat, voc_cfg)
    pred_voc = voc_pred.mean[0]

    wake_m2 = (surp >= config.surprise_trigger_z) | (pred_voc > config.effort_cost_m2)

    if delib_efe_per_action is None:
        mode = jnp.where(wake_m2, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32))
        omega = habit_divergence_transition_precision(state.last_conflict, config)
        next_st = MetaControlState(
            gamma_delib=state.gamma_delib,
            gamma_prospective=state.gamma_prospective,
            voc_head=state.voc_head,
            last_mode=mode,
            last_conflict=state.last_conflict,
            transition_omega=omega,
            steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
        )
        dec = MetaControlDecision(
            mode=mode,
            action_probs=p_hab,
            action=jnp.argmax(p_hab).astype(jnp.int32),
            cognitive_conflict=state.last_conflict,
            effective_gamma=state.gamma_delib,
            effective_habit_weight=jnp.asarray(1.0, dtype=jnp.float32),
            transition_omega=omega,
            predicted_voc=pred_voc,
            relax_ema_anchor=jnp.asarray(False),
        )
        return next_st, dec

    G = jnp.asarray(delib_efe_per_action, dtype=jnp.float32)
    # Unbiased fictive deliberative policy pi_G = softmax(-gamma * G) (no habit prior E!)
    pi_delib_base = jax.nn.softmax(-state.gamma_delib * G)
    pi_delib_safe = jnp.clip(pi_delib_base, _EPS, 1.0)
    conflict_kl = jnp.sum(pi_delib_safe * (jnp.log(pi_delib_safe) - log_hab))

    # Fictive improvement of unbiased deliberation over entrenched habit (positive = delib beats habit)
    efe_hab = jnp.sum(p_hab * G)
    efe_delib = jnp.sum(pi_delib_base * G)
    fictive_gain = jnp.maximum(efe_hab - efe_delib, 0.0)

    # Trigger M1 prospective override if conflict is high AND deliberation predicts strictly lower EFE
    use_m1 = (conflict_kl >= config.conflict_override_kl) & (fictive_gain > config.effort_cost_m1)
    use_m2 = (~use_m1) & (wake_m2 | (fictive_gain > config.effort_cost_m2))
    mode = jnp.where(
        use_m1,
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(use_m2, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
    )

    # Prospective precision gamma' update (Simulation 2/3 of Proietti et al., 2025)
    gamma_p_boosted = jnp.clip(
        state.gamma_prospective + config.prospective_lr * fictive_gain,
        config.gamma_min,
        config.gamma_max,
    )
    gamma_p_decayed = (1.0 - config.prospective_decay) * state.gamma_prospective + config.prospective_decay * config.gamma_init
    gamma_p_next = jnp.where(use_m1, gamma_p_boosted, gamma_p_decayed)

    eff_gamma = jnp.where(use_m1, gamma_p_next, state.gamma_delib)
    eff_hab_w = jnp.where(
        use_m1,
        jnp.asarray(config.habit_weight_m1, dtype=jnp.float32),
        jnp.where(use_m2, jnp.asarray(config.habit_weight_m2, dtype=jnp.float32), jnp.asarray(1.0, dtype=jnp.float32)),
    )

    pi_m2_or_m1 = jax.nn.softmax(-eff_gamma * G + eff_hab_w * log_hab)
    final_probs = jnp.where(mode == 0, p_hab, pi_m2_or_m1)

    # Update online conjugate Value-of-Control head with observed net fictive gain
    effort_paid = jnp.where(use_m1, config.effort_cost_m1, jnp.where(use_m2, config.effort_cost_m2, 0.0))
    net_voc_target = jnp.array([fictive_gain - effort_paid], dtype=jnp.float32)
    voc_next = update_bayesian_linear_head(state.voc_head, meta_feat, net_voc_target, voc_cfg)

    omega = habit_divergence_transition_precision(conflict_kl, config)
    gamma_delib_decayed = (
        (1.0 - config.prospective_decay) * state.gamma_delib
        + config.prospective_decay * config.gamma_init
    )
    gamma_delib_next = jnp.where(
        use_m1,
        jnp.minimum(gamma_p_next, config.gamma_max),
        gamma_delib_decayed,
    )
    next_st = MetaControlState(
        gamma_delib=gamma_delib_next,
        gamma_prospective=gamma_p_next,
        voc_head=voc_next,
        last_mode=mode,
        last_conflict=conflict_kl,
        transition_omega=omega,
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )
    dec = MetaControlDecision(
        mode=mode,
        action_probs=final_probs,
        action=jnp.argmax(final_probs).astype(jnp.int32),
        cognitive_conflict=conflict_kl,
        effective_gamma=eff_gamma,
        effective_habit_weight=eff_hab_w,
        transition_omega=omega,
        predicted_voc=pred_voc,
        relax_ema_anchor=use_m1,
    )
    return next_st, dec


# --------------------------------------------------------------------------- #
# 3. Calibration-Free Intermittent Active Inference (Klar et al., Entropy 2026)
#    + Decision-Margin Early Stop (Fountas et al., 2020)
#    + Multi-Modal Action-Chunk CEM Proposals (Yokozawa et al., 2025)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class IntermittentPlanConfig:
    """Static configuration for Intermittent Active Inference (Klar et al., 2026)."""
    horizon: int = 8
    min_replan_interval: int = 1        # refractory open-loop steps (>=1 protects online system ID)
    max_replan_interval: int = 8        # hard cap preventing horizon-shortening myopia
    efe_error_margin: float = 0.0       # 0.0 = strictly calibration-free G(k) > G_hat(k)
    enable_efe_trigger: bool = True
    enable_div_trigger: bool = True
    div_threshold: float = 0.25         # mean per-dim symmetric Gaussian JS divergence threshold

    def __post_init__(self):
        if self.horizon < 1 or self.min_replan_interval < 1 or self.max_replan_interval < 1:
            raise ValueError("horizon, min_replan_interval, max_replan_interval must be >= 1")
        if self.div_threshold <= 0.0:
            raise ValueError(f"div_threshold must be > 0, got {self.div_threshold}")


class IntermittentPlanState(eqx.Module):
    """Static-shape JAX carry holding the cached open-loop plan suffix & telemetry."""
    plan_actions: Array                 # (H, action_dim) or (H,) int32
    plan_step_efes: Array               # (H,) predicted per-step EFE from plan time
    plan_pred_means: Array              # (H, latent_dim) plan-time predicted latent means
    plan_pred_vars: Array               # (H, latent_dim) plan-time predicted latent vars
    step_idx: Array                     # () int32 next action index in cached plan
    steps_since_replan: Array           # () int32 refractory counter
    has_plan: Array                     # () bool
    total_replans: Array                # () int32
    total_steps: Array                  # () int32


class IntermittentTriggerResult(NamedTuple):
    """Breakdown of which intermittent trigger fired."""
    should_replan: Array                # () bool
    efe_triggered: Array                # () bool
    div_triggered: Array                # () bool
    exhausted_triggered: Array          # () bool
    in_refractory: Array                # () bool
    belief_js_div: Array                # () float32
    efe_error: Array                    # () float32 G_curr(k) - G_hat(k)


def init_intermittent_plan_state(
    horizon: int,
    action_shape: Tuple[int, ...],
    latent_dim: int,
    *,
    action_dtype=jnp.float32,
) -> IntermittentPlanState:
    """Allocate an empty `IntermittentPlanState` for continuous `(H, D_a)` or discrete `(H,)` plans."""
    H = int(horizon)
    return IntermittentPlanState(
        plan_actions=jnp.zeros((H, *action_shape), dtype=action_dtype),
        plan_step_efes=jnp.zeros((H,), dtype=jnp.float32),
        plan_pred_means=jnp.zeros((H, int(latent_dim)), dtype=jnp.float32),
        plan_pred_vars=jnp.ones((H, int(latent_dim)), dtype=jnp.float32),
        step_idx=jnp.asarray(H, dtype=jnp.int32),
        steps_since_replan=jnp.asarray(H, dtype=jnp.int32),
        has_plan=jnp.asarray(False),
        total_replans=jnp.asarray(0, dtype=jnp.int32),
        total_steps=jnp.asarray(0, dtype=jnp.int32),
    )


def diagonal_gaussian_js_divergence(
    mean_p: Array,
    var_p: Array,
    mean_q: Array,
    var_q: Array,
) -> Array:
    """Mean per-dimension moment-matched Jensen–Shannon divergence between two
    diagonal Gaussians $\\mathcal{N}(\\mu_p, \\sigma_p^2)$ and $\\mathcal{N}(\\mu_q, \\sigma_q^2)$."""
    mp = jnp.reshape(jnp.asarray(mean_p, dtype=jnp.float32), (-1,))
    mq = jnp.reshape(jnp.asarray(mean_q, dtype=jnp.float32), (-1,))
    vp = jnp.maximum(jnp.reshape(jnp.asarray(var_p, dtype=jnp.float32), (-1,)), 1e-5)
    vq = jnp.maximum(jnp.reshape(jnp.asarray(var_q, dtype=jnp.float32), (-1,)), 1e-5)

    mm = 0.5 * (mp + mq)
    vm = 0.5 * (vp + vq + 0.25 * (mp - mq) ** 2)

    def _kl(m1, v1, m2, v2):
        return 0.5 * (jnp.log(v2 / v1) + (v1 + (m1 - m2) ** 2) / v2 - 1.0)

    js = 0.5 * _kl(mp, vp, mm, vm) + 0.5 * _kl(mq, vq, mm, vm)
    return jnp.maximum(jnp.mean(js), 0.0)


def check_intermittent_replan_trigger(
    state: IntermittentPlanState,
    config: IntermittentPlanConfig = IntermittentPlanConfig(),
    *,
    curr_suffix_mean_efe: Optional[Array] = None,
    curr_latent_mean: Optional[Array] = None,
    curr_latent_var: Optional[Array] = None,
) -> IntermittentTriggerResult:
    r"""Evaluate Klar et al. (2026)'s intermittent re-planning triggers:

    1. Exhaustion / max-interval trigger (`step_idx >= H` or `steps_since_replan >= max_interval`).
    2. Refractory lock (`steps_since_replan < min_replan_interval`) blocks non-exhaustion replans.
    3. Calibration-free **EFE Error Trigger**: $G_{\text{curr}}(k) > \hat{G}(k) + \epsilon_{\text{efe}}$.
    4. **Belief Divergence Trigger**: $D_{\text{JS}}(\hat{Q}_s[t] \| Q_s[t]) > \epsilon_{\text{div}}$.
    """
    H = state.plan_step_efes.shape[0]
    k = jnp.clip(state.step_idx, 0, H - 1)
    exhausted = (~state.has_plan) | (state.step_idx >= H) | (state.steps_since_replan >= config.max_replan_interval)
    in_refractory = state.has_plan & (state.steps_since_replan < config.min_replan_interval)

    # Plan-time expected mean EFE over remaining suffix [k .. H-1]
    idx = jnp.arange(H, dtype=jnp.int32)
    rem_mask = (idx >= state.step_idx).astype(jnp.float32)
    rem_count = jnp.maximum(jnp.sum(rem_mask), 1.0)
    plan_suffix_mean = jnp.sum(state.plan_step_efes * rem_mask) / rem_count

    if config.enable_efe_trigger and curr_suffix_mean_efe is not None:
        efe_err = jnp.asarray(curr_suffix_mean_efe, dtype=jnp.float32) - plan_suffix_mean
        efe_trig = state.has_plan & (efe_err > config.efe_error_margin)
    else:
        efe_err = jnp.asarray(0.0, dtype=jnp.float32)
        efe_trig = jnp.asarray(False)

    if config.enable_div_trigger and curr_latent_mean is not None and curr_latent_var is not None:
        js_div = diagonal_gaussian_js_divergence(
            state.plan_pred_means[k], state.plan_pred_vars[k],
            curr_latent_mean, curr_latent_var,
        )
        div_trig = state.has_plan & (js_div > config.div_threshold)
    else:
        js_div = jnp.asarray(0.0, dtype=jnp.float32)
        div_trig = jnp.asarray(False)

    should_replan = exhausted | ((~in_refractory) & (efe_trig | div_trig))
    return IntermittentTriggerResult(
        should_replan=should_replan,
        efe_triggered=efe_trig,
        div_triggered=div_trig,
        exhausted_triggered=exhausted,
        in_refractory=in_refractory,
        belief_js_div=js_div,
        efe_error=efe_err,
    )


def commit_intermittent_plan(
    state: IntermittentPlanState,
    new_actions: Array,
    new_step_efes: Array,
    *,
    new_pred_means: Optional[Array] = None,
    new_pred_vars: Optional[Array] = None,
) -> Tuple[Array, IntermittentPlanState]:
    """Store a freshly computed plan and emit its immediate action `new_actions[0]`."""
    H = state.plan_step_efes.shape[0]
    means = state.plan_pred_means if new_pred_means is None else jnp.asarray(new_pred_means, dtype=jnp.float32)
    vars_ = state.plan_pred_vars if new_pred_vars is None else jnp.asarray(new_pred_vars, dtype=jnp.float32)
    next_st = IntermittentPlanState(
        plan_actions=new_actions,
        plan_step_efes=jnp.asarray(new_step_efes, dtype=jnp.float32),
        plan_pred_means=means,
        plan_pred_vars=vars_,
        step_idx=jnp.asarray(1, dtype=jnp.int32),
        steps_since_replan=jnp.asarray(1, dtype=jnp.int32),
        has_plan=jnp.asarray(True),
        total_replans=state.total_replans + jnp.asarray(1, dtype=jnp.int32),
        total_steps=state.total_steps + jnp.asarray(1, dtype=jnp.int32),
    )
    return new_actions[0], next_st


def advance_intermittent_plan(state: IntermittentPlanState) -> Tuple[Array, IntermittentPlanState]:
    """Execute the next cached open-loop action without invoking the planner."""
    H = state.plan_step_efes.shape[0]
    k = jnp.clip(state.step_idx, 0, H - 1)
    action = state.plan_actions[k]
    next_st = IntermittentPlanState(
        plan_actions=state.plan_actions,
        plan_step_efes=state.plan_step_efes,
        plan_pred_means=state.plan_pred_means,
        plan_pred_vars=state.plan_pred_vars,
        step_idx=state.step_idx + jnp.asarray(1, dtype=jnp.int32),
        steps_since_replan=state.steps_since_replan + jnp.asarray(1, dtype=jnp.int32),
        has_plan=state.has_plan,
        total_replans=state.total_replans,
        total_steps=state.total_steps + jnp.asarray(1, dtype=jnp.int32),
    )
    return action, next_st


def should_early_stop_planning(
    action_probs: Array,
    *,
    margin_threshold: float = 0.5,
    entropy_threshold: Optional[float] = None,
) -> Array:
    r"""Confidence-based early-stopping predicate for iterative planning / MCTS
    (Fountas et al., 2020: $\max P(a) - 1/|A| > T_{\text{dec}}$; Friston et al.,
    2018: $H[P(a)] < H_{\text{tol}}$)."""
    p = jnp.clip(jnp.asarray(action_probs, dtype=jnp.float32), _EPS, 1.0)
    p = p / jnp.sum(p)
    n_a = float(p.shape[0])
    margin_ok = (jnp.max(p) - (1.0 / n_a)) > margin_threshold
    if entropy_threshold is not None:
        ent = -jnp.sum(p * jnp.log(p))
        return margin_ok | (ent < entropy_threshold)
    return margin_ok


def seed_multimodal_cem_proposals(
    anchor_chunks: Array,
    n_samples: int,
    *,
    key: PRNGKeyArray,
    noise_std: float = 0.15,
    action_min: float = -1.0,
    action_max: float = 1.0,
) -> Array:
    """Generate a multi-modal continuous action-chunk proposal batch `(n_samples, H, D_a)`
    seeded from distinct candidate modes `anchor_chunks: (M, H, D_a)` (e.g., recalled
    from W-MCAHN / OptionModulatedPolicy), avoiding unimodal Gaussian CEM averaging
    between competing obstacle-avoidance trajectories (Yokozawa et al., 2025)."""
    anchors = jnp.asarray(anchor_chunks, dtype=jnp.float32)
    m, H, d_a = anchors.shape
    k1, k2 = jr.split(key)
    # Keep exact anchors first, then jittered perturbations sampled uniformly across modes
    n_keep = min(m, int(n_samples))
    n_rest = max(int(n_samples) - n_keep, 0)
    if n_rest == 0:
        return jnp.clip(anchors[:n_keep], action_min, action_max)
    mode_idx = jr.randint(k1, (n_rest,), 0, m)
    jitter = jr.normal(k2, (n_rest, H, d_a), dtype=jnp.float32) * float(noise_std)
    samples = jnp.concatenate([anchors[:n_keep], anchors[mode_idx] + jitter], axis=0)
    return jnp.clip(samples, action_min, action_max)
