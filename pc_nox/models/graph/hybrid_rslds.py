r"""graph/hybrid_rslds.py

Online $B=1$ Nonparametric Hybrid `rSLDS` + First-Exit Semi-MDP + Cached DARE/LQR
Controllers, Velocity Laplace-BMR Evidence Accumulation, Maxwell's Demon Mutual-
Information Active Learning, and Proactive Cognitive Map Upgrades for `pc-nox`.

Composes orthogonally with `ExpandingRegimeState`, `MacroSRState`, `DpcModulatorNode`,
`BayesianLinearHeadState`, and `GraphModel` (all pure, static-shape Equinox PyTrees):

1. **Maxwell's Demon Mutual-Information Active-Learning Gate & $\Delta F + \Delta G$
   Structure Selection** (Friston et al., 2024a,b):
   Scores candidate online Dirichlet updates $\Delta a = o_\tau \otimes s_\tau$ by
   their exact change in expected free energy $G(a) = -I(O; S \mid a) - \mathbb{E}[\ln P(o\mid C)]$,
   assimilating $a \leftarrow a + P(u_1)\Delta a$ so noisy/ambiguous samples never
   blur learned likelihoods or transition matrices at $B=1$.
2. **Proactive Cognitive Map Upgrades** (de Tinguy et al., 2023, 2026; Friston et al., 2024a):
   - **Prospective Frontier Slots:** Pre-allocates tentative unvisited frontier nodes
     (capped at `max_out_degree`) so `MacroSRState` plans multi-step routes back to
     forgotten frontiers.
   - **4-Regime Confidence Gating (AIMAPP):** Freezes structural writes when
     lost/kidnapped (dominance Z-score $< \theta_z$) and signals non-destructive
     multi-view attachment under appearance drift.
   - **Asymmetric Signed Edge Unlearning**, **Exact Backward Inductive Reachability $H$**,
     **Jeffreys-KL Information-Geometry Cluster Affinity**, and **Cross-Boundary
     Imagination Prior Swapping**.
3. **Online $B=1$ Nonparametric Hybrid `rSLDS` + First-Exit Semi-MDP + DARE/LQR +
   Velocity Laplace-BMR** (Collis, Singh, Kinghorn & Buckley, 2024; Priorelli & Stoianov, 2025):
   Partitions continuous state-action space via an online softmax classifier
   $P(z \mid h, a)$ paired with per-mode conjugate RLS linear dynamics $(A_k, B_k, b_k)$,
   event-triggered first-exit Semi-MDP re-planning, interior subgoal extraction
   ($\theta = 0.7$), pure-JAX Discrete Algebraic Riccati Equation (`DARE`) closed-loop
   controllers with lifted costs, and diagonal Laplace-BMR velocity evidence for
   `DpcModulatorNode` $K$-bases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .discrete_aif import ExpandingRegimeConfig, ExpandingRegimeState, MacroSRState

_HI = jax.lax.Precision.HIGHEST
_EPS = 1e-8


# --------------------------------------------------------------------------- #
# 1. Maxwell's Demon MI Active-Learning Gate & Active Model Selection
#    (Friston et al., 2024a Supervised Structure Learning; 2024b RGM)
# --------------------------------------------------------------------------- #

def dirichlet_mutual_information(counts: Array, *, pref_log_probs: Optional[Array] = None) -> Array:
    r"""Exact mutual information $I(O; S \mid a) = H[\bar{p}(o)] - \sum_s \bar{p}(s)
    H[\bar{p}(o \mid s)]$ (plus optional preference alignment $\mathbb{E}[\ln P(o \mid C)]$)
    for a Dirichlet likelihood/transition table `counts: (O, S)`."""
    a = jnp.maximum(jnp.asarray(counts, dtype=jnp.float32), _EPS)
    total = jnp.sum(a)
    p_joint = a / jnp.maximum(total, _EPS)           # (O, S)
    p_o = jnp.sum(p_joint, axis=1)                   # (O,)
    p_s = jnp.sum(p_joint, axis=0)                   # (S,)
    p_o_given_s = a / jnp.maximum(jnp.sum(a, axis=0, keepdims=True), _EPS)

    H_o = -jnp.sum(p_o * jnp.log(jnp.maximum(p_o, _EPS)))
    H_o_given_s = -jnp.sum(p_o_given_s * jnp.log(jnp.maximum(p_o_given_s, _EPS)), axis=0)
    mi = jnp.maximum(H_o - jnp.sum(p_s * H_o_given_s), 0.0)
    if pref_log_probs is not None:
        c = jnp.asarray(pref_log_probs, dtype=jnp.float32)
        return mi + jnp.sum(p_o * c)
    return mi


def maxwells_demon_dirichlet_gate(
    counts: Array,
    delta_counts: Array,
    *,
    precision_alpha: float = 16.0,
    pref_log_probs: Optional[Array] = None,
) -> Tuple[Array, Array]:
    r"""Maxwell's Demon active-learning gate (Friston et al., 2024b Eqs. 5–7):

    $$G(a) = -I(O; S \mid a) - \mathbb{E}_{Q_a}[\ln P(o \mid C)], \qquad
      P(u_1) = \sigma\!\big(-\alpha_{\text{md}}\,(G(a + \Delta a) - G(a))\big)$$

    Returns `(gate_prob, delta_mi)` where `gate_prob` $\in (0, 1)$ approaches
    $1$ for informative MI-increasing samples and $0$ for blurring/noisy samples.
    """
    mi_before = dirichlet_mutual_information(counts, pref_log_probs=pref_log_probs)
    mi_after = dirichlet_mutual_information(counts + delta_counts, pref_log_probs=pref_log_probs)
    delta_mi = mi_after - mi_before
    # G(a) = -mi, so -(G_after - G_before) = +delta_mi
    gate_prob = jax.nn.sigmoid(jnp.asarray(precision_alpha, dtype=jnp.float32) * delta_mi)
    return gate_prob, delta_mi


def maxwells_demon_dirichlet_update(
    counts: Array,
    obs_probs: Array,
    state_probs: Array,
    *,
    precision_alpha: float = 16.0,
    lr: float = 1.0,
    pref_log_probs: Optional[Array] = None,
) -> Tuple[Array, Array, Array]:
    """Perform a Maxwell's Demon MI-gated online Dirichlet update
    $a \\leftarrow a + \\text{lr}\\cdot P(u_1)\\,(o \\otimes s)$."""
    delta = jnp.outer(jnp.asarray(obs_probs, dtype=jnp.float32), jnp.asarray(state_probs, dtype=jnp.float32))
    gate, delta_mi = maxwells_demon_dirichlet_gate(
        counts, delta, precision_alpha=precision_alpha, pref_log_probs=pref_log_probs,
    )
    updated = counts + jnp.asarray(lr, dtype=jnp.float32) * gate * delta
    return updated, gate, delta_mi


def active_model_selection_score(
    delta_vfe: Array,
    delta_mi: Array,
    *,
    novelty_prior_prob: float = 0.05,
    mi_weight: float = 1.0,
) -> Array:
    r"""Friston et al. (2024a) Eq. 7 active structure growth log-odds:
    $\text{score} = \Delta F + w_{\text{mi}}\,\Delta I + \ln\frac{p}{1-p}$
    (positive score $\implies$ accept new cluster/factor)."""
    p = min(max(float(novelty_prior_prob), 1e-6), 1.0 - 1e-6)
    delta_h = math.log(p / (1.0 - p))
    return jnp.asarray(delta_vfe, dtype=jnp.float32) + mi_weight * jnp.asarray(delta_mi, dtype=jnp.float32) + delta_h


# --------------------------------------------------------------------------- #
# 2. Proactive Cognitive Map Upgrades (AIMAPP, de Tinguy et al. 2023/2026;
#    Jeffreys-KL Geometry, Friston et al. 2024a)
# --------------------------------------------------------------------------- #

class ConfidenceGateResult(NamedTuple):
    """4-regime localization confidence arbitration (AIMAPP Sec. 3.3)."""
    regime: Array               # () int32: 0=confident, 1=loop_closure_snap, 2=lost_freeze, 3=multiview_attach
    z_dominance: Array          # () float32 MAP belief Z-score over active clusters
    allow_structural_write: Array  # () bool False when lost/kidnapped
    suggest_multiview: Array    # () bool True when transition sharp but obs mismatched
    boost_epistemic: Array      # () bool True when lost and actively re-localizing


def check_localization_confidence(
    belief: Array,
    active_mask: Array,
    *,
    transition_entropy: Optional[Array] = None,
    obs_log_lik: Optional[Array] = None,
    z_lost_threshold: float = 2.0,
    obs_drift_ll_threshold: float = -3.0,
    sharp_trans_entropy: float = 0.4,
) -> ConfidenceGateResult:
    """4-regime localization arbitration (de Tinguy et al., 2026 Sec. 3.3).

    Computes the MAP belief dominance Z-score over active clusters:
      - If belief is diffuse (`z_dominance < z_lost_threshold`) and at least 3 clusters
        are active: **Regime 2 (Lost/Kidnapped)** — freeze structural writes and boost
        epistemic re-localization!
      - If transition belief is sharp (`transition_entropy < sharp_trans_entropy`) but
        observation log-likelihood is low: **Regime 3 (Appearance Drift)** — attach a
        non-destructive multi-view sub-prototype rather than overwriting or splitting.
      - Otherwise: **Regime 0 (Confident)**.
    """
    b = jnp.asarray(belief, dtype=jnp.float32)
    mask = jnp.asarray(active_mask, dtype=jnp.bool_)
    n_act = jnp.sum(mask.astype(jnp.float32))
    b_act = jnp.where(mask, b, 0.0)
    mean_b = jnp.sum(b_act) / jnp.maximum(n_act, 1.0)
    var_b = jnp.sum(jnp.where(mask, (b - mean_b) ** 2, 0.0)) / jnp.maximum(n_act, 1.0)
    max_b = jnp.max(jnp.where(mask, b, -1.0))
    z_dom = (max_b - mean_b) / jnp.sqrt(jnp.maximum(var_b, 1e-6))

    enough_clusters = n_act >= 3.0
    is_lost = enough_clusters & (z_dom < z_lost_threshold)

    has_drift = (
        jnp.asarray(False)
        if (transition_entropy is None or obs_log_lik is None)
        else (
            (~is_lost)
            & (jnp.asarray(transition_entropy, dtype=jnp.float32) < sharp_trans_entropy)
            & (jnp.asarray(obs_log_lik, dtype=jnp.float32) < obs_drift_ll_threshold)
        )
    )
    regime = jnp.where(
        is_lost,
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(has_drift, jnp.asarray(3, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
    )
    return ConfidenceGateResult(
        regime=regime,
        z_dominance=z_dom,
        allow_structural_write=~is_lost,
        suggest_multiview=has_drift,
        boost_epistemic=is_lost,
    )


def register_prospective_frontier(
    regime_state: ExpandingRegimeState,
    macro_sr: MacroSRState,
    unvisited_mask: Array,
    from_cluster: Array,
    action_idx: Array,
    predicted_latent: Array,
    config: ExpandingRegimeConfig = ExpandingRegimeConfig(),
    *,
    max_out_degree: int = 6,
    frontier_init_prob: float = 0.25,
) -> Tuple[ExpandingRegimeState, MacroSRState, Array, Array, Array]:
    """Pre-allocate a tentative unvisited frontier cluster in `ExpandingRegimeState`
    & `MacroSRState` for a reachable unexplored transition (AIMAPP Eq. 7), capped at
    `max_out_degree` outgoing edges from `from_cluster`."""
    fc = jnp.asarray(from_cluster, dtype=jnp.int32)
    act = jnp.asarray(action_idx, dtype=jnp.int32)
    z_pred = jnp.reshape(jnp.asarray(predicted_latent, dtype=jnp.float32), (-1,))

    # Check capacity and degree cap
    has_free = jnp.any(~regime_state.active_mask)
    free_slot = jnp.argmax(~regime_state.active_mask).astype(jnp.int32)
    row_sum = jnp.maximum(jnp.sum(macro_sr.trans_counts[fc]), _EPS)
    cur_deg = jnp.sum(((macro_sr.trans_counts[fc] / row_sum) > 0.05).astype(jnp.int32))
    under_deg = cur_deg < int(max_out_degree)

    # Check if predicted latent is genuinely distant from existing active clusters
    dists = jnp.mean((regime_state.mean - z_pred[None, :]) ** 2, axis=-1)
    min_dist = jnp.min(jnp.where(regime_state.active_mask, dists, jnp.asarray(1e9, dtype=jnp.float32)))
    is_novel_frontier = (~jnp.any(regime_state.active_mask)) | (min_dist > config.init_spawn_var)
    do_alloc = has_free & under_deg & is_novel_frontier

    # Initialise tentative frontier cluster with high variance & uniform outcome prior
    new_active = jnp.where(do_alloc, regime_state.active_mask.at[free_slot].set(True), regime_state.active_mask)
    new_mean = jnp.where(do_alloc, regime_state.mean.at[free_slot].set(z_pred), regime_state.mean)
    new_kappa = jnp.where(do_alloc, regime_state.kappa.at[free_slot].set(config.prior_kappa), regime_state.kappa)
    new_alpha = jnp.where(do_alloc, regime_state.alpha_nig.at[free_slot].set(config.prior_alpha), regime_state.alpha_nig)
    init_beta = config.init_spawn_var * max(config.prior_alpha - 1.0, 0.5)
    new_beta = jnp.where(do_alloc, regime_state.beta_nig.at[free_slot].set(init_beta), regime_state.beta_nig)
    new_dir_act = jnp.where(do_alloc, regime_state.dir_action.at[fc, act].add(1.0), regime_state.dir_action)
    new_dir_next = jnp.where(do_alloc, regime_state.dir_next.at[fc, free_slot].add(1.0), regime_state.dir_next)
    next_reg = ExpandingRegimeState(
        active_mask=new_active,
        mean=new_mean,
        kappa=new_kappa,
        alpha_nig=new_alpha,
        beta_nig=new_beta,
        dir_action=new_dir_act,
        dir_outcome=regime_state.dir_outcome,
        dir_next=new_dir_next,
        cluster_counts=regime_state.cluster_counts,
        cluster_utility=regime_state.cluster_utility,
        alloc_temp=regime_state.alloc_temp,
        steps=regime_state.steps,
    )

    # Connect tentative frontier edge in MacroSR trans_counts
    tc_next = jnp.where(
        do_alloc,
        macro_sr.trans_counts.at[fc, free_slot].add(frontier_init_prob),
        macro_sr.trans_counts,
    )
    next_sr = MacroSRState(
        trans_counts=tc_next,
        visitation=macro_sr.visitation,
        mean_utility=macro_sr.mean_utility,
        mean_ambiguity=macro_sr.mean_ambiguity,
        steps=macro_sr.steps,
    )
    next_unvisited = jnp.where(do_alloc, unvisited_mask.at[free_slot].set(True), unvisited_mask)
    return next_reg, next_sr, next_unvisited, free_slot, do_alloc


def signed_edge_unlearning_update(
    macro_sr: MacroSRState,
    from_cluster: Array,
    to_cluster: Array,
    *,
    edge_blocked: Union[bool, Array],
    forward_decay: float = 0.7,
    reverse_decay: float = 0.45,
) -> MacroSRState:
    """Asymmetric signed transition unlearning (AIMAPP Eq. A1): rapidly severs a
    newly blocked forward edge (and attenuates its reverse) instead of waiting for
    slow EMA decay."""
    i = jnp.asarray(from_cluster, dtype=jnp.int32)
    j = jnp.asarray(to_cluster, dtype=jnp.int32)
    blocked = jnp.asarray(edge_blocked, dtype=jnp.bool_)

    tc = macro_sr.trans_counts
    tc_mod = tc.at[i, j].set(tc[i, j] * (1.0 - forward_decay))
    tc_mod = tc_mod.at[j, i].set(tc_mod[j, i] * (1.0 - reverse_decay))
    tc_next = jnp.where(blocked, tc_mod, tc)
    return MacroSRState(
        trans_counts=tc_next,
        visitation=macro_sr.visitation,
        mean_utility=macro_sr.mean_utility,
        mean_ambiguity=macro_sr.mean_ambiguity,
        steps=macro_sr.steps,
    )


def backward_inductive_reachability(
    T_macro: Array,
    goal_mask: Array,
    active_mask: Array,
    *,
    max_hops: int = 8,
    min_edge_prob: float = 0.05,
    barrier_eps: float = 1e-3,
) -> Tuple[Array, Array]:
    r"""Exact backward inductive reachability $H$ (Friston et al., 2023; AIMAPP Eq. A2):

    Propagates goal reachability backward across the transition graph for `max_hops`
    steps ($C_n = \text{clip}(T^\top C_{n-1}, 0, 1)$), returning `(hop_distance_score,
    inductive_cost_H)` where unreachable dead-end clusters receive sharp barrier cost
    $-\ln(\epsilon)$ and closer clusters score monotonically higher without $\gamma$-dilution.
    """
    M = T_macro.shape[0]
    act = jnp.asarray(active_mask, dtype=jnp.float32)
    # Binary/soft adjacency of valid transitions
    adj = jnp.where(T_macro >= min_edge_prob, T_macro, 0.0) * act[:, None] * act[None, :]
    g0 = jnp.clip(jnp.asarray(goal_mask, dtype=jnp.float32) * act, 0.0, 1.0)

    def body(carry, step_idx):
        reach, score = carry
        # One step backward: clusters that can transition into currently reachable set
        prev_reach = jnp.clip(adj @ reach, 0.0, 1.0)
        newly_reached = jnp.maximum(prev_reach - reach, 0.0)
        # Weight closer hops more strongly so shortest paths always win
        hop_w = 1.0 / (step_idx.astype(jnp.float32) + 2.0)
        next_reach = jnp.maximum(reach, prev_reach)
        return (next_reach, score + hop_w * newly_reached), None

    (final_reach, hop_score), _ = jax.lax.scan(body, (g0, g0), xs=jnp.arange(int(max_hops)))
    # Sharp inductive barrier cost H (0 at goal, -log(eps) when unreachable)
    inductive_cost = -jnp.log(jnp.clip(hop_score, barrier_eps, 1.0))
    inductive_cost = jnp.where(active_mask, inductive_cost, -math.log(barrier_eps))
    return hop_score, inductive_cost


def jeffreys_kl_cluster_affinity(
    regime_state: ExpandingRegimeState,
) -> Array:
    r"""Symmetric Jeffreys-divergence information-geometry affinity matrix `(M, M)`
    over `ExpandingRegimeState` diagonal Gaussian clusters (Friston et al., 2024a Eq. 8):

    $$d_{ij} = \frac{1}{D}\big(D_{\text{KL}}(p_i \| p_j) + D_{\text{KL}}(p_j \| p_i)\big), \qquad
      \rho_{ij} = \exp\!\big(-d_{ij} / \operatorname{scale}\big) \in (0, 1]$$
    """
    mu = regime_state.mean  # (M, D)
    var = regime_state.beta_nig / jnp.maximum(regime_state.alpha_nig - 1.0, 0.25)  # (M, D)
    var = jnp.maximum(var, 1e-4)

    # Pairwise KL(N_i || N_j) averaged per dimension
    diff_sq = (mu[:, None, :] - mu[None, :, :]) ** 2  # (M, M, D)
    vi = var[:, None, :]
    vj = var[None, :, :]
    kl_ij = 0.5 * jnp.mean(jnp.log(vj / vi) + (vi + diff_sq) / vj - 1.0, axis=-1)
    jeffreys = jnp.maximum(kl_ij + kl_ij.T, 0.0)
    act = regime_state.active_mask.astype(jnp.float32)
    valid_pair = act[:, None] * act[None, :]
    max_d = jnp.maximum(jnp.max(jeffreys * valid_pair), 1e-4)
    delta = jnp.sqrt(2.0) * jeffreys / max_d
    affinity = jnp.clip(1.0 - 0.5 * (delta ** 2), 0.0, 1.0) * valid_pair
    return 0.5 * (affinity + affinity.T)


def cross_boundary_rollout_prior(
    regime_state: ExpandingRegimeState,
    curr_belief: Array,
    *,
    prior_precision: float = 1.0,
) -> Tuple[Array, Array, Array]:
    """Predict next macro-cluster belief $q(z_{t+1} | q_t)$ and return its
    allocentric prototype `(target_latent, next_belief, precision)` for swapping
    top-down `external_priors` across predicted macro-boundaries during open-loop
    rollouts (de Tinguy et al., 2023 Fig. 11)."""
    q = jnp.asarray(curr_belief, dtype=jnp.float32)
    act_f = regime_state.active_mask.astype(jnp.float32)
    tc = regime_state.dir_next * act_f[None, :]
    P_next = tc / jnp.maximum(jnp.sum(tc, axis=-1, keepdims=True), _EPS)
    next_belief = q @ P_next
    next_belief = next_belief * act_f
    next_belief = next_belief / jnp.maximum(jnp.sum(next_belief), _EPS)
    target = next_belief @ regime_state.mean
    return target, next_belief, jnp.asarray(prior_precision, dtype=jnp.float32)


# --------------------------------------------------------------------------- #
# 3. Online B=1 Nonparametric Hybrid rSLDS + First-Exit Semi-MDP + DARE/LQR
#    + Velocity Laplace-BMR (Collis et al., 2024; Priorelli & Stoianov, 2025)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class OnlineHybridRsldsConfig:
    """Static configuration for `OnlineHybridRsldsState`."""
    max_modes: int = 8
    max_dwell_steps: int = 12           # max continuous steps before forcing Semi-MDP wakeup
    boundary_lr: float = 0.08           # online softmax boundary classifier LR
    dynamics_forgetting: float = 0.995  # conjugate RLS forgetting on per-mode (A_k, B_k, b_k)
    dynamics_ridge: float = 1.0         # prior precision on linear dynamics weights
    spawn_mse_threshold: float = 0.40   # per-dim dynamics error triggering new piecewise-affine mode
    subgoal_confidence: float = 0.70    # Collis et al. (2024) theta=0.7 interior subgoal stop
    subgoal_opt_steps: int = 20
    subgoal_lr: float = 0.25
    dare_iters: int = 25                # Riccati iterations for cached closed-loop LQR gain

    def __post_init__(self):
        if self.max_modes < 2 or self.max_dwell_steps < 1:
            raise ValueError("max_modes >= 2 and max_dwell_steps >= 1 required")
        if not (0.0 < self.dynamics_forgetting <= 1.0) or self.dynamics_ridge <= 0.0:
            raise ValueError("dynamics_forgetting in (0, 1] and dynamics_ridge > 0 required")


class OnlineHybridRsldsState(eqx.Module):
    """Online $B=1$ Nonparametric Hybrid rSLDS with polyhedral boundary classifier,
    per-mode conjugate RLS linear dynamics $(A_k, B_k, b_k)$, and Semi-MDP clock."""
    active_mask: Array          # (K,) bool
    W_bound: Array              # (K, D_h + D_a) softmax boundary weights
    b_bound: Array              # (K,) softmax boundary biases
    # Per-mode conjugate RLS linear dynamics: h_next ~ M_k @ [h; a; 1]
    dyn_weights: Array          # (K, D_h, D_h + D_a + 1)
    dyn_cov: Array              # (K, D_h + D_a + 1, D_h + D_a + 1) inverse precision V_k
    mode_centers: Array         # (K, D_h) running latent centroid per mode
    mode_visits: Array          # (K,)
    curr_mode: Array            # () int32
    dwell_steps: Array          # () int32
    steps: Array                # () int32


class HybridStepResult(NamedTuple):
    """Output of `update_online_hybrid_rslds`."""
    mode_probs: Array           # (K,) P(z_t | h_{t-1}, a_{t-1})
    active_mode: Array          # () int32 MAP mode z_t
    semi_mdp_wakeup: Array      # () bool event-triggered first-exit or max-dwell wakeup!
    spawned_mode: Array         # () bool
    pred_mse: Array             # () float32 1-step dynamics prediction MSE


def init_online_hybrid_rslds(
    latent_dim: int,
    action_dim: int,
    config: OnlineHybridRsldsConfig = OnlineHybridRsldsConfig(),
    *,
    key: Optional[PRNGKeyArray] = None,
) -> OnlineHybridRsldsState:
    """Initialise an `OnlineHybridRsldsState` with 1 active initial mode (identity dynamics)."""
    K = config.max_modes
    dh, da = int(latent_dim), int(action_dim)
    df = dh + da + 1
    active = jnp.zeros((K,), dtype=jnp.bool_).at[0].set(True)
    # Initialise dynamics A_k = I, B_k = 0, b_k = 0
    dyn_w = jnp.zeros((K, dh, df), dtype=jnp.float32)
    dyn_w = dyn_w.at[:, :, :dh].set(jnp.eye(dh, dtype=jnp.float32)[None, :, :])
    dyn_cov = jnp.broadcast_to(
        (jnp.eye(df, dtype=jnp.float32) / float(config.dynamics_ridge))[None, :, :],
        (K, df, df),
    ).copy()
    if key is not None:
        W_b = jr.normal(key, (K, dh + da), dtype=jnp.float32) * 0.05
    else:
        W_b = jnp.zeros((K, dh + da), dtype=jnp.float32)
    return OnlineHybridRsldsState(
        active_mask=active,
        W_bound=W_b,
        b_bound=jnp.zeros((K,), dtype=jnp.float32),
        dyn_weights=dyn_w,
        dyn_cov=dyn_cov,
        mode_centers=jnp.zeros((K, dh), dtype=jnp.float32),
        mode_visits=jnp.zeros((K,), dtype=jnp.float32),
        curr_mode=jnp.asarray(0, dtype=jnp.int32),
        dwell_steps=jnp.asarray(0, dtype=jnp.int32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def predict_rslds_mode_probs(
    state: OnlineHybridRsldsState,
    h_prev: Array,
    a_prev: Array,
) -> Array:
    """Compute polyhedral recurrent switch probabilities $P(z \\mid h, a)$ over active modes."""
    ha = jnp.concatenate([jnp.reshape(h_prev, (-1,)), jnp.reshape(a_prev, (-1,))], axis=0)
    logits = state.W_bound @ ha + state.b_bound
    logits = jnp.where(state.active_mask, logits, jnp.asarray(-1e9, dtype=jnp.float32))
    return jax.nn.softmax(logits)


def update_online_hybrid_rslds(
    state: OnlineHybridRsldsState,
    h_prev: Array,
    a_prev: Array,
    h_curr: Array,
    config: OnlineHybridRsldsConfig = OnlineHybridRsldsConfig(),
) -> Tuple[OnlineHybridRsldsState, HybridStepResult]:
    r"""Strictly online $B=1$ rSLDS update:
    1. Predict $P(z \mid h_{t-1}, a_{t-1})$ and per-mode linear predictions $\hat{h}_k$.
    2. Compute posterior responsibility over active modes combining boundary prior
       and dynamics likelihood; spawn a new mode if all active modes have MSE > threshold.
    3. Update winning mode(s) via exact Sherman–Morrison RLS on $(A_k, B_k, b_k)$
       and update softmax boundary weights $(W_{\text{bound}}, b_{\text{bound}})$.
    4. Emit **event-triggered first-exit Semi-MDP wakeup** iff `z_t != z_{t-1}` or
       `dwell_steps >= max_dwell_steps` (Collis et al., 2024).
    """
    hp = jnp.reshape(jnp.asarray(h_prev, dtype=jnp.float32), (-1,))
    ap = jnp.reshape(jnp.asarray(a_prev, dtype=jnp.float32), (-1,))
    hc = jnp.reshape(jnp.asarray(h_curr, dtype=jnp.float32), (-1,))
    ha = jnp.concatenate([hp, ap], axis=0)
    feat = jnp.concatenate([ha, jnp.ones((1,), dtype=jnp.float32)], axis=0)  # (dh + da + 1,)

    prior_p = predict_rslds_mode_probs(state, hp, ap)  # (K,)
    preds = jnp.einsum("kij,j->ki", state.dyn_weights, feat)  # (K, dh)
    mode_mses = jnp.mean((preds - hc[None, :]) ** 2, axis=-1)  # (K,)
    best_active_mse = jnp.min(jnp.where(state.active_mask, mode_mses, jnp.asarray(1e9, dtype=jnp.float32)))

    # Spawn a new piecewise-affine mode if dynamics error exceeds threshold & capacity allows
    has_free = jnp.any(~state.active_mask)
    free_slot = jnp.argmax(~state.active_mask).astype(jnp.int32)
    warmed = state.mode_visits[0] >= 5.0
    do_spawn = has_free & warmed & (best_active_mse > config.spawn_mse_threshold)

    active_next = jnp.where(do_spawn, state.active_mask.at[free_slot].set(True), state.active_mask)
    # Posterior mode responsibility
    log_post = jnp.log(jnp.maximum(prior_p, _EPS)) - 2.0 * mode_mses
    log_post = jnp.where(state.active_mask, log_post, jnp.asarray(-1e9, dtype=jnp.float32))
    post_existing = jax.nn.softmax(log_post)
    resp = jnp.where(
        do_spawn,
        jax.nn.one_hot(free_slot, config.max_modes, dtype=jnp.float32),
        post_existing,
    )
    z_curr = jnp.argmax(resp).astype(jnp.int32)

    # Exact conjugate RLS Sherman-Morrison update on the winning mode k* = z_curr
    gamma = jnp.asarray(config.dynamics_forgetting, dtype=jnp.float32)
    Vk = state.dyn_cov[z_curr] / gamma
    uk = jnp.matmul(Vk, feat, precision=_HI)
    sk = 1.0 + jnp.dot(feat, uk, precision=_HI)
    err_k = hc - jnp.matmul(state.dyn_weights[z_curr], feat, precision=_HI)
    Wk_new = state.dyn_weights[z_curr] + jnp.outer(err_k, uk / jnp.maximum(sk, _EPS))
    Vk_new = Vk - jnp.outer(uk, uk) / jnp.maximum(sk, _EPS)
    Vk_new = 0.5 * (Vk_new + Vk_new.T)

    dyn_w_next = state.dyn_weights.at[z_curr].set(Wk_new)
    dyn_cov_next = state.dyn_cov.at[z_curr].set(Vk_new)

    # Online cross-entropy gradient step on polyhedral softmax boundary classifier
    logits = state.W_bound @ ha + state.b_bound
    logits_m = jnp.where(active_next, logits, jnp.asarray(-1e9, dtype=jnp.float32))
    p_cur = jax.nn.softmax(logits_m)
    grad_logits = jnp.where(active_next, p_cur - resp, 0.0)
    ha_norm = 1.0 + jnp.dot(ha, ha)
    blr = jnp.asarray(config.boundary_lr, dtype=jnp.float32) / ha_norm
    W_b_next = state.W_bound - blr * jnp.outer(grad_logits, ha)
    b_b_next = state.b_bound - blr * grad_logits

    # Update running mode centroid & visit counts
    v_old = state.mode_visits[z_curr]
    v_new = v_old + 1.0
    c_new = state.mode_centers[z_curr] + (hc - state.mode_centers[z_curr]) / v_new
    centers_next = state.mode_centers.at[z_curr].set(c_new)
    visits_next = state.mode_visits.at[z_curr].set(v_new)

    # Event-triggered first-exit Semi-MDP clock
    switched = (state.steps > 0) & (z_curr != state.curr_mode)
    dwell_inc = state.dwell_steps + jnp.asarray(1, dtype=jnp.int32)
    wakeup = switched | (dwell_inc >= config.max_dwell_steps) | do_spawn
    dwell_next = jnp.where(wakeup, jnp.asarray(0, dtype=jnp.int32), dwell_inc)

    next_st = OnlineHybridRsldsState(
        active_mask=active_next,
        W_bound=W_b_next,
        b_bound=b_b_next,
        dyn_weights=dyn_w_next,
        dyn_cov=dyn_cov_next,
        mode_centers=centers_next,
        mode_visits=visits_next,
        curr_mode=z_curr,
        dwell_steps=dwell_next,
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )
    res = HybridStepResult(
        mode_probs=p_cur,
        active_mode=z_curr,
        semi_mdp_wakeup=wakeup,
        spawned_mode=do_spawn,
        pred_mse=jnp.mean((jnp.sum(prior_p[:, None] * preds, axis=0) - hc) ** 2),
    )
    return next_st, res


def extract_mode_interior_subgoal(
    state: OnlineHybridRsldsState,
    target_mode: int,
    config: OnlineHybridRsldsConfig = OnlineHybridRsldsConfig(),
    *,
    anchor_action: Optional[Array] = None,
) -> Tuple[Array, Array]:
    r"""Extract an interior continuous subgoal $h_j^* = \arg\max_h P(z=j \mid h, a)$
    via gradient ascent stopped at probability confidence $\theta = 0.7$
    (Collis et al., 2024 Sec. 3.2, handling unbounded polyhedra cleanly)."""
    dh = state.mode_centers.shape[1]
    da = state.W_bound.shape[1] - dh
    a_ref = jnp.zeros((da,), dtype=jnp.float32) if anchor_action is None else jnp.reshape(anchor_action, (da,))
    h0 = state.mode_centers[int(target_mode)]

    def prob_fn(h):
        return predict_rslds_mode_probs(state, h, a_ref)[int(target_mode)]

    def body(h, _):
        p, g = jax.value_and_grad(prob_fn)(h)
        h_next = jnp.where(p < config.subgoal_confidence, h + config.subgoal_lr * g, h)
        return h_next, p

    h_star, _ = jax.lax.scan(body, h0, xs=None, length=config.subgoal_opt_steps)
    return h_star, prob_fn(h_star)


def solve_dare_lqr_controller(
    A: Array,
    B: Array,
    Q: Array,
    R: Array,
    *,
    n_iters: int = 25,
) -> Tuple[Array, Array]:
    r"""Pure-JAX Discrete Algebraic Riccati Equation (`DARE`) solver returning
    cached closed-loop feedback gain $K$ ($u = -K(h - h^*)$) and quadratic
    cost-to-go matrix $P$ (Collis et al., 2024 Eqs. 15–17)."""
    A_m = jnp.asarray(A, dtype=jnp.float32)
    B_m = jnp.asarray(B, dtype=jnp.float32)
    Q_m = jnp.asarray(Q, dtype=jnp.float32)
    R_m = jnp.asarray(R, dtype=jnp.float32)
    da = B_m.shape[1]
    eye_a = jnp.eye(da, dtype=jnp.float32) * 1e-6

    def riccati_step(P, _):
        BtP = jnp.matmul(B_m.T, P, precision=_HI)
        S = R_m + jnp.matmul(BtP, B_m, precision=_HI) + eye_a
        K = jnp.linalg.solve(S, jnp.matmul(BtP, A_m, precision=_HI))
        AtP = jnp.matmul(A_m.T, P, precision=_HI)
        P_next = Q_m + jnp.matmul(AtP, A_m, precision=_HI) - jnp.matmul(AtP, jnp.matmul(B_m, K, precision=_HI), precision=_HI)
        P_next = 0.5 * (P_next + P_next.T)
        return P_next, None

    P_star, _ = jax.lax.scan(riccati_step, Q_m, xs=None, length=int(n_iters))
    BtP = jnp.matmul(B_m.T, P_star, precision=_HI)
    S = R_m + jnp.matmul(BtP, B_m, precision=_HI) + eye_a
    K_star = jnp.linalg.solve(S, jnp.matmul(BtP, A_m, precision=_HI))
    return K_star, P_star


def compute_rslds_mode_lqr(
    state: OnlineHybridRsldsState,
    mode_idx: int,
    h_curr: Array,
    h_target: Array,
    config: OnlineHybridRsldsConfig = OnlineHybridRsldsConfig(),
    *,
    q_weight: float = 1.0,
    r_weight: float = 0.1,
) -> Tuple[Array, Array, Array]:
    """Compute cached closed-loop action `u`, feedback gain `K`, and lifted
    quadratic transition cost `J_cost` steering mode `mode_idx` toward `h_target`."""
    dh = state.mode_centers.shape[1]
    da = state.W_bound.shape[1] - dh
    W = state.dyn_weights[int(mode_idx)]
    A_k = W[:, :dh]
    B_k = W[:, dh : dh + da]
    Q = jnp.eye(dh, dtype=jnp.float32) * float(q_weight)
    R = jnp.eye(da, dtype=jnp.float32) * float(r_weight)
    K_gain, P_mat = solve_dare_lqr_controller(A_k, B_k, Q, R, n_iters=config.dare_iters)
    err = jnp.reshape(h_curr, (dh,)) - jnp.reshape(h_target, (dh,))
    u = -jnp.matmul(K_gain, err, precision=_HI)
    cost = jnp.dot(err, jnp.matmul(P_mat, err, precision=_HI))
    return u, K_gain, cost


def accumulate_velocity_laplace_bmr(
    log_evidence_prev: Array,
    settled_velocity: Array,
    candidate_velocities: Array,
    *,
    posterior_precision: Optional[Array] = None,
    basis_precision: float = 1.0,
    prior_probs: Optional[Array] = None,
    decay: float = 0.9,
) -> Tuple[Array, Array]:
    r"""Bottom-up diagonal Laplace Bayesian Model Reduction (BMR) velocity evidence
    accumulator for `DpcModulatorNode` $K$-bases (Priorelli & Stoianov, 2025 Eq. 11).

    Compares actual settled latent velocity $\mu' = h_t - h_{t-1}$ (with Pillar-3
    diagonal GGN posterior precision $P_x$) against $K$ candidate basis velocity
    predictions $\{f_m(h_{t-1})\}_{m=1}^K$ (`candidate_velocities: (K, D)`):
      - Returns `(log_evidence_next, mode_posterior_v)` where
        $v = \operatorname{softmax}(\ln H_v + l)$.
    """
    mu_v = jnp.reshape(jnp.asarray(settled_velocity, dtype=jnp.float32), (-1,))
    f_cand = jnp.asarray(candidate_velocities, dtype=jnp.float32)  # (K, D)
    K, D = f_cand.shape
    P_x = jnp.ones((D,), dtype=jnp.float32) if posterior_precision is None else jnp.maximum(
        jnp.reshape(jnp.asarray(posterior_precision, dtype=jnp.float32), (D,)), 1e-4
    )
    Pi_m = jnp.asarray(basis_precision, dtype=jnp.float32)
    # Diagonal precision-weighted negative squared velocity mismatch (exact diagonal Laplace log-evidence)
    eff_prec = (P_x * Pi_m) / (P_x + Pi_m)
    step_ll = -0.5 * jnp.sum(eff_prec[None, :] * ((mu_v[None, :] - f_cand) ** 2), axis=-1)
    # Shift by max for numerical cleanliness
    step_ll = step_ll - jnp.max(step_ll)
    log_ev_next = float(decay) * jnp.asarray(log_evidence_prev, dtype=jnp.float32) + step_ll

    log_prior = (
        jnp.zeros((K,), dtype=jnp.float32)
        if prior_probs is None
        else jnp.log(jnp.maximum(jnp.asarray(prior_probs, dtype=jnp.float32), _EPS))
    )
    v_post = jax.nn.softmax(log_prior + log_ev_next)
    return log_ev_next, v_post
