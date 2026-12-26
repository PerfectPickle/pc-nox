r"""graph/continual.py

Orthogonal Online ($B=1$) Continual-Learning, Hierarchical Novelty, Sparsity
Routing, Slow Semantic Twin & $O(1)$ Direct Task Feedback Modules for `GraphModel`.

All states are pure, static-shape Equinox PyTrees (`jax.jit` / `jax.lax.scan` safe)
requiring zero modifications to `GraphModel` node weights when unused:

1. **Layer-Stratified Hierarchical Novelty & ART Vigilance Guard**
   (Li, Tang & Bogacz, *Neural Computation* 2025; Grossberg, 2025; Safa, 2024):
   Tracks separate online Winsorised EWMA z-scores for sensory/instance energy
   ($E_{\text{low}}$) vs. top-level semantic/regime energy ($E_{\text{high}}$),
   computing an ART vigilance plasticity scale that suppresses slow Tier-1
   weight overwrites on extreme semantic OOD events while still permitting
   Tier-3 episodic writes on sensory/instance novelty, plus a differential
   surprise gate ($S_t = E_t - E_{t-1}$).
2. **Zero-Diagonal Lateral `rPCN` OOD Novelty Probe** (Li, Tang & Bogacz, 2025):
   Purely local, inverse-free $B=1$ lateral predictor $\varepsilon = x - Wx - \nu$
   ($\operatorname{diag}(W) = 0$) whose energy penalises off-manifold principal
   components quadratically ($\lambda_k^{-2}$ vs. Mahalanobis $\lambda_k^{-1}$).
3. **Unsupervised Regime/Object-Conditioned $P_h / P_s$ Unit Routing & `AuxK`
   Dead-Unit Revival** (Sarfraz, Arani & Zonooz, AAAI 2023; Wen et al., ICML 2025):
   Tracks global ($A_g$) and per-regime/object ($A_s$) unit activity EMAs to
   route novel regimes onto under-used units ($P_h$), consolidate mature regimes
   into overlapping modular subnetworks ($P_s$), and revive dormant units on
   high prediction-error residuals (`AuxK`).
4. **Slow-EMA Tier-1 Semantic Weight Twin** (Sarfraz et al., AAAI 2023):
   Maintains an exponential moving average shadow $\theta_s$ of `GraphModel`
   array parameters for recency-bias-free Active Inference rollouts and replay
   functional consistency regularisation.
5. **$O(1)$ Low-Dimensional Task/Reward Direct Kolen–Pollack (`DKP`) Shortcut**
   (Casnici, Lefebvre, Dauwels & Frenkel, 2026):
   Broadcasts low-dimensional reward / TD / interoceptive errors directly to
   hidden nodes as soft `external_priors` nudges $\Psi_v \epsilon_{\text{task}}$,
   updated locally via Kolen–Pollack alignment $\Delta \Psi_v = \alpha \phi_v^* \epsilon_{\text{task}}^\top - \lambda \Psi_v$.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import prod
from typing import Dict, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .model import GraphModel, States


# --------------------------------------------------------------------------- #
# 1. Layer-Stratified Hierarchical Novelty, ART Vigilance & Diff-Surprise Gate
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class StratifiedNoveltyConfig:
    """Static configuration for online layer-stratified novelty & plasticity gating."""
    ewma_decay: float = 0.05
    clip_z: float = 3.5
    warmup_steps: int = 5
    eps_std: float = 1e-4
    sensory_z_threshold: float = 1.5     # E_low z-score threshold for instance/episodic novelty
    semantic_z_threshold: float = 2.0    # E_high z-score threshold for OOD/regime novelty
    vigilance_z: float = 2.5             # ART vigilance: above this, scale down slow Tier-1 overwrite
    vigilance_temp: float = 0.5
    vigilance_min_scale: float = 0.1     # minimum slow-weight plasticity scale under extreme OOD
    diff_surprise_temp: float = 0.25     # softness of differential surprise gate (E_t > E_{t-1})
    enable_diff_surprise_gate: bool = False

    def __post_init__(self):
        if not (0.0 < self.ewma_decay <= 1.0):
            raise ValueError(f"ewma_decay must be in (0, 1], got {self.ewma_decay}")
        if not (0.0 <= self.vigilance_min_scale <= 1.0):
            raise ValueError(f"vigilance_min_scale must be in [0, 1], got {self.vigilance_min_scale}")
        if self.vigilance_temp <= 0.0 or self.diff_surprise_temp <= 0.0:
            raise ValueError("temperatures must be > 0")


class StratifiedNoveltyState(eqx.Module):
    """Running online Winsorised EWMA trackers for sensory (`low`) vs semantic (`high`) energies."""
    low_mean: Array
    low_var: Array
    high_mean: Array
    high_var: Array
    prev_total: Array
    steps: Array


class StratifiedNoveltyResult(NamedTuple):
    """Per-step hierarchical novelty breakdown & plasticity scaling signals."""
    e_low: Array
    e_mid: Array
    e_high: Array
    z_low: Array
    z_high: Array
    is_sensory_novel: Array
    is_semantic_novel: Array
    vigilance_plasticity_scale: Array    # in [vigilance_min_scale, 1.0]; suppresses slow overwrite on OOD
    diff_surprise: Array                 # S_t = e_low - prev_total (or total diff)
    plasticity_scale: Array              # combined vigilance * optional diff-surprise gate


def init_stratified_novelty() -> StratifiedNoveltyState:
    """Initialise an empty `StratifiedNoveltyState`."""
    return StratifiedNoveltyState(
        low_mean=jnp.asarray(0.0, dtype=jnp.float32),
        low_var=jnp.asarray(1e-2, dtype=jnp.float32),
        high_mean=jnp.asarray(0.0, dtype=jnp.float32),
        high_var=jnp.asarray(1e-2, dtype=jnp.float32),
        prev_total=jnp.asarray(0.0, dtype=jnp.float32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def _ewma_z_update(
    val: Array,
    mean: Array,
    var: Array,
    steps: Array,
    cfg: StratifiedNoveltyConfig,
) -> Tuple[Array, Array, Array]:
    std = jnp.sqrt(jnp.maximum(var, 0.0) + cfg.eps_std)
    z = jnp.where(steps >= cfg.warmup_steps, (val - mean) / std, jnp.asarray(0.0, dtype=jnp.float32))
    is_first = steps == 0
    clipped = mean + jnp.clip(val - mean, -cfg.clip_z * std, cfg.clip_z * std)
    v_eff = jnp.where(steps < 3, val, clipped)
    decay = jnp.asarray(cfg.ewma_decay, dtype=jnp.float32)
    mean_next = jnp.where(is_first, val, (1.0 - decay) * mean + decay * v_eff)
    var_next = jnp.where(
        is_first,
        var,
        jnp.maximum((1.0 - decay) * var + decay * (v_eff - mean) ** 2, 1e-6),
    )
    return z, mean_next, var_next


def update_stratified_novelty(
    state: StratifiedNoveltyState,
    e_low: Array,
    e_mid: Array,
    e_high: Array,
    config: StratifiedNoveltyConfig = StratifiedNoveltyConfig(),
) -> Tuple[StratifiedNoveltyState, StratifiedNoveltyResult]:
    """Update layer-stratified novelty trackers and compute ART vigilance & differential surprise gates."""
    e_l = jnp.asarray(e_low, dtype=jnp.float32)
    e_m = jnp.asarray(e_mid, dtype=jnp.float32)
    e_h = jnp.asarray(e_high, dtype=jnp.float32)

    z_low, low_m, low_v = _ewma_z_update(e_l, state.low_mean, state.low_var, state.steps, config)
    z_high, high_m, high_v = _ewma_z_update(e_h, state.high_mean, state.high_var, state.steps, config)

    warmed = state.steps >= config.warmup_steps
    is_sens = warmed & (z_low >= config.sensory_z_threshold)
    is_sem = warmed & (z_high >= config.semantic_z_threshold)

    # ART vigilance: high semantic OOD surprise scales down slow neocortical overwrite
    ood_prob = jax.nn.sigmoid((z_high - config.vigilance_z) / config.vigilance_temp)
    vig_scale = jnp.where(
        warmed,
        1.0 - (1.0 - config.vigilance_min_scale) * ood_prob,
        jnp.asarray(1.0, dtype=jnp.float32),
    )

    total_e = e_l + e_m + e_h
    diff_s = jnp.where(state.steps > 0, total_e - state.prev_total, jnp.asarray(0.0, dtype=jnp.float32))
    if config.enable_diff_surprise_gate:
        # Soft positive differential surprise gate (Safa, 2024): skip redundant stationary drops
        norm_diff = diff_s / jnp.sqrt(jnp.maximum(state.low_var, 0.0) + config.eps_std)
        diff_gate = jnp.where(
            warmed,
            jax.nn.sigmoid(norm_diff / config.diff_surprise_temp),
            jnp.asarray(1.0, dtype=jnp.float32),
        )
    else:
        diff_gate = jnp.asarray(1.0, dtype=jnp.float32)

    next_state = StratifiedNoveltyState(
        low_mean=low_m,
        low_var=low_v,
        high_mean=high_m,
        high_var=high_v,
        prev_total=total_e,
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )
    res = StratifiedNoveltyResult(
        e_low=e_l,
        e_mid=e_m,
        e_high=e_h,
        z_low=z_low,
        z_high=z_high,
        is_sensory_novel=is_sens,
        is_semantic_novel=is_sem,
        vigilance_plasticity_scale=vig_scale,
        diff_surprise=diff_s,
        plasticity_scale=vig_scale * diff_gate,
    )
    return next_state, res


# --------------------------------------------------------------------------- #
# 2. Zero-Diagonal Lateral rPCN OOD Novelty Probe (Li, Tang & Bogacz, 2025)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LateralRpcnProbeConfig:
    """Configuration for the local $B=1$ zero-diagonal lateral rPCN OOD probe."""
    lr: float = 0.02
    weight_decay: float = 1e-4
    max_norm: float = 10.0

    def __post_init__(self):
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")


class LateralRpcnProbeState(eqx.Module):
    """Inverse-free zero-diagonal lateral predictive coding novelty detector."""
    W: Array        # (D, D) strictly zero diagonal
    bias: Array     # (D,)
    steps: Array    # () int32


def auto_rpcn_probe_config(dim: int) -> LateralRpcnProbeConfig:
    """Analytically scale local Hebbian LR with feature dimension $D$ for stability."""
    d = max(int(dim), 1)
    lr = float(min(0.05, max(2e-3, 0.5 / float(d))))
    return LateralRpcnProbeConfig(lr=lr, weight_decay=1e-4)


def init_lateral_rpcn_probe(dim: int) -> LateralRpcnProbeState:
    """Initialise a zero-diagonal lateral `rPCN` probe of dimension `dim`."""
    d = int(dim)
    return LateralRpcnProbeState(
        W=jnp.zeros((d, d), dtype=jnp.float32),
        bias=jnp.zeros((d,), dtype=jnp.float32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def score_lateral_rpcn_probe(state: LateralRpcnProbeState, x: Array) -> Tuple[Array, Array]:
    """Compute `(ood_energy, residual)` for input `x` with $\\varepsilon = x - Wx - \\nu$."""
    xv = jnp.reshape(jnp.asarray(x, dtype=jnp.float32), (-1,))
    eps = xv - state.W @ xv - state.bias
    energy = 0.5 * jnp.mean(eps ** 2)
    return energy, eps


def update_lateral_rpcn_probe(
    state: LateralRpcnProbeState,
    x: Array,
    config: LateralRpcnProbeConfig = LateralRpcnProbeConfig(),
    *,
    should_update: Union[bool, Array] = True,
) -> Tuple[LateralRpcnProbeState, Array]:
    """Score OOD energy and apply local zero-diagonal Hebbian update
    $\\Delta W = \\alpha (\\varepsilon x^\\top)_{\\text{diag}=0}$ (Li et al., 2025)."""
    xv = jnp.reshape(jnp.asarray(x, dtype=jnp.float32), (-1,))
    energy, eps = score_lateral_rpcn_probe(state, xv)
    # Normalise step by (1 + ||x||^2) so B=1 online updates never blow up on sudden spikes
    denom = 1.0 + jnp.dot(xv, xv)
    step_lr = jnp.asarray(config.lr, dtype=jnp.float32) / denom
    dW = step_lr * jnp.outer(eps, xv)
    dW = dW - jnp.diag(jnp.diag(dW))
    W_cand = (1.0 - config.weight_decay) * state.W + dW
    W_cand = W_cand - jnp.diag(jnp.diag(W_cand))
    b_cand = state.bias + step_lr * eps

    do_upd = jnp.asarray(should_update, dtype=jnp.bool_)
    next_state = LateralRpcnProbeState(
        W=jnp.where(do_upd, W_cand, state.W),
        bias=jnp.where(do_upd, b_cand, state.bias),
        steps=state.steps + jnp.where(do_upd, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
    )
    return next_state, energy


# --------------------------------------------------------------------------- #
# 3. Unsupervised P_h / P_s Modular Unit Routing & AuxK Revival
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class UnitRoutingConfig:
    """Configuration for unsupervised SCoMMER $P_h/P_s$ routing + CSR `AuxK` revival."""
    max_regimes: int = 64
    ema_decay: float = 0.05
    warmup_visits: float = 15.0        # regime visits below this -> Heterogeneous routing P_h
    pi_hetero: float = 2.0             # strength of under-used unit preference
    pi_semantic: float = 3.0           # strength of regime-specific modular subnetwork lock-in
    min_gain: float = 0.15             # floor on unit routing gain so gradients never vanish fully
    auxk_fraction: float = 0.15        # fraction of dormant units recruited on high residual error

    def __post_init__(self):
        if self.max_regimes < 1:
            raise ValueError(f"max_regimes must be >= 1, got {self.max_regimes}")
        if not (0.0 < self.ema_decay <= 1.0):
            raise ValueError(f"ema_decay must be in (0, 1], got {self.ema_decay}")
        if not (0.0 <= self.min_gain <= 1.0):
            raise ValueError(f"min_gain must be in [0, 1], got {self.min_gain}")
        if not (0.0 < self.auxk_fraction <= 1.0):
            raise ValueError(f"auxk_fraction must be in (0, 1], got {self.auxk_fraction}")


class UnitRoutingState(eqx.Module):
    """Per-unit global & per-regime activation usage trackers."""
    global_usage: Array        # (D,)
    regime_usage: Array        # (M_max, D)
    regime_visits: Array       # (M_max,)


def init_unit_routing(dim: int, config: UnitRoutingConfig = UnitRoutingConfig()) -> UnitRoutingState:
    """Initialise zeroed usage counters for a layer of width `dim`."""
    d = int(dim)
    m = int(config.max_regimes)
    return UnitRoutingState(
        global_usage=jnp.zeros((d,), dtype=jnp.float32),
        regime_usage=jnp.zeros((m, d), dtype=jnp.float32),
        regime_visits=jnp.zeros((m,), dtype=jnp.float32),
    )


def compute_unit_routing_gains(
    state: UnitRoutingState,
    regime_belief: Array,
    config: UnitRoutingConfig = UnitRoutingConfig(),
) -> Tuple[Array, Array]:
    r"""Compute per-unit modulation gains `(routing_gain, auxk_mask)` from an
    unsupervised regime/object belief $q(c) \in \Delta^{M-1}$.

    - Novel regimes (expected visits $< \tau_{\text{warm}}$) favour under-used units:
      $P_h = \exp(-\pi_h A_g / \max A_g)$.
    - Mature regimes reinforce consistent overlapping modular subnetworks:
      $P_s = 1 - \exp(-\pi_s A_s[c] / \max A_s[c])$.
    - `auxk_mask` identifies the bottom-$k_{\text{aux}}$ dormant units for
      residual-error revival (`AuxK`, Wen et al., ICML 2025).
    """
    q = jnp.asarray(regime_belief, dtype=jnp.float32)
    q = q / jnp.maximum(jnp.sum(q), 1e-8)

    g_max = jnp.maximum(jnp.max(state.global_usage), 1e-6)
    p_h = jnp.exp(-config.pi_hetero * (state.global_usage / g_max))

    reg_u = q @ state.regime_usage  # (D,)
    r_max = jnp.maximum(jnp.max(reg_u), 1e-6)
    p_s = 1.0 - jnp.exp(-config.pi_semantic * (reg_u / r_max))

    exp_visits = jnp.dot(q, state.regime_visits)
    maturity = jnp.clip(exp_visits / max(config.warmup_visits, 1e-6), 0.0, 1.0)
    raw = (1.0 - maturity) * p_h + maturity * p_s
    gains = config.min_gain + (1.0 - config.min_gain) * raw

    # AuxK: identify dormant units with smallest global_usage
    d = state.global_usage.shape[0]
    k_aux = max(1, min(d, int(math.ceil(config.auxk_fraction * d))))
    # Top-k of (-global_usage) gives k_aux most dormant units
    top_neg, _ = jax.lax.top_k(-state.global_usage, k_aux)
    cutoff = -top_neg[-1]
    auxk_mask = (state.global_usage <= cutoff).astype(jnp.float32)
    return gains, auxk_mask


def update_unit_routing(
    state: UnitRoutingState,
    activity: Array,
    regime_belief: Array,
    config: UnitRoutingConfig = UnitRoutingConfig(),
) -> UnitRoutingState:
    """Update global and per-regime unit usage counters from settled `activity`."""
    act = jnp.abs(jnp.reshape(jnp.asarray(activity, dtype=jnp.float32), (-1,)))
    q = jnp.asarray(regime_belief, dtype=jnp.float32)
    q = q / jnp.maximum(jnp.sum(q), 1e-8)
    d = jnp.asarray(config.ema_decay, dtype=jnp.float32)

    g_next = (1.0 - d) * state.global_usage + d * act
    # Soft regime-weighted EMA update for active regimes
    q_col = q[:, None]
    r_next = (1.0 - d * q_col) * state.regime_usage + (d * q_col) * act[None, :]
    v_next = state.regime_visits + q
    return UnitRoutingState(global_usage=g_next, regime_usage=r_next, regime_visits=v_next)


# --------------------------------------------------------------------------- #
# 4. Slow-EMA Tier-1 Semantic Weight Twin (Sarfraz et al., AAAI 2023)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SlowEmaTwinConfig:
    """Configuration for slow stochastic EMA shadow weights of `GraphModel`."""
    ema_decay: float = 0.995
    update_prob: float = 1.0          # <1.0 enables SCoMMER stochastic EMA updates
    consistency_weight: float = 0.1   # weight for functional consistency on replayed anchors

    def __post_init__(self):
        if not (0.0 < self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1), got {self.ema_decay}")
        if not (0.0 < self.update_prob <= 1.0):
            raise ValueError(f"update_prob must be in (0, 1], got {self.update_prob}")
        if self.consistency_weight < 0.0:
            raise ValueError(f"consistency_weight must be >= 0, got {self.consistency_weight}")


def init_ema_twin(model: GraphModel) -> GraphModel:
    """Create a deep-copied slow-EMA semantic twin of `model`."""
    arrays, static = eqx.partition(model, eqx.is_array)
    arrays_copy = jax.tree_util.tree_map(lambda a: jnp.array(a, copy=True), arrays)
    return eqx.combine(arrays_copy, static)


def update_ema_twin(
    semantic_model: GraphModel,
    working_model: GraphModel,
    config: SlowEmaTwinConfig = SlowEmaTwinConfig(),
    *,
    key: Optional[PRNGKeyArray] = None,
    should_update: Union[bool, Array] = True,
) -> GraphModel:
    r"""Update slow semantic twin $\theta_s \leftarrow \alpha \theta_s + (1 - \alpha)\theta_w$."""
    alpha = jnp.asarray(config.ema_decay, dtype=jnp.float32)
    do_upd = jnp.asarray(should_update, dtype=jnp.bool_)
    if config.update_prob < 1.0 and key is not None:
        do_upd = do_upd & (jr.uniform(key) < config.update_prob)

    s_arr, static = eqx.partition(semantic_model, eqx.is_array)
    w_arr, _ = eqx.partition(working_model, eqx.is_array)
    new_arr = jax.tree_util.tree_map(
        lambda s, w: jnp.where(do_upd, alpha * s + (1.0 - alpha) * w, s),
        s_arr,
        w_arr,
    )
    return eqx.combine(new_arr, static)


def ema_consistency_grad(
    working_model: GraphModel,
    semantic_model: GraphModel,
    states_prev: States,
    states_curr: States,
    observation: Optional[Mapping[str, Array]] = None,
    control_input: Optional[Array] = None,
    *,
    obs_node: str = "obs",
    modulator_gates: Optional[Mapping[str, Array]] = None,
) -> Tuple[Array, GraphModel]:
    """Compute functional consistency loss and gradient pulling `working_model`'s
    top-down prediction toward the consolidated `semantic_model` twin."""
    _, sem_yhat = semantic_model.predict(
        states_prev, states_curr, control_input, observation, modulator_gates=modulator_gates,
    )
    target = jax.lax.stop_gradient(sem_yhat[obs_node])

    def _loss(m):
        _, w_yhat = m.predict(
            states_prev, states_curr, control_input, observation, modulator_gates=modulator_gates,
        )
        return 0.5 * jnp.mean((w_yhat[obs_node] - target) ** 2)

    return eqx.filter_value_and_grad(_loss)(working_model)


# --------------------------------------------------------------------------- #
# 5. O(1) Low-Dimensional Task/Reward Direct Kolen–Pollack (DKP) Shortcut
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class DkpTaskFeedbackConfig:
    """Configuration for $O(1)$-depth Direct Kolen–Pollack feedback broadcast
    from low-dimensional reward / TD / interoceptive errors into hidden nodes
    (Casnici, Lefebvre, Dauwels & Frenkel, 2026)."""
    lr: float = 0.05
    weight_decay: float = 1e-3
    nudge_scale: float = 0.2
    prior_precision: float = 0.5
    init_scale: float = 0.05

    def __post_init__(self):
        if self.lr <= 0.0 or self.prior_precision < 0.0 or self.init_scale <= 0.0:
            raise ValueError("lr > 0, prior_precision >= 0, init_scale > 0 required")


class DkpTaskFeedbackState(eqx.Module):
    """Per-node learned direct feedback matrices $\\Psi_v \\in \\mathbb{R}^{d_v \\times d_{\\text{task}}}$."""
    feedback_matrices: Dict[str, Array]
    steps: Array


def init_dkp_task_feedback(
    model: GraphModel,
    target_nodes: Sequence[str],
    task_dim: int,
    *,
    config: DkpTaskFeedbackConfig = DkpTaskFeedbackConfig(),
    key: PRNGKeyArray,
) -> DkpTaskFeedbackState:
    """Initialise small random direct feedback matrices $\\Psi_v$ for `target_nodes`."""
    mats: Dict[str, Array] = {}
    keys = jr.split(key, max(len(target_nodes), 1))
    d_task = int(task_dim)
    for idx, name in enumerate(target_nodes):
        d_node = prod(model.config.spec(name).shape)
        scale = config.init_scale / math.sqrt(float(max(d_node + d_task, 1)))
        mats[name] = jr.normal(keys[idx], (d_node, d_task), dtype=jnp.float32) * scale
    return DkpTaskFeedbackState(
        feedback_matrices=mats,
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def dkp_external_priors(
    state: DkpTaskFeedbackState,
    states_anchor: States,
    task_error: Array,
    config: DkpTaskFeedbackConfig = DkpTaskFeedbackConfig(),
) -> Dict[str, Tuple[Array, Array]]:
    """Build soft `external_priors` nudging each hidden node in $O(1)$ hops along
    $+\\text{nudge\\_scale} \\cdot \\Psi_v \\epsilon_{\\text{task}}$ without mutating model weights."""
    err = jnp.reshape(jnp.asarray(task_error, dtype=jnp.float32), (-1,))
    prec = jnp.asarray(config.prior_precision, dtype=jnp.float32)
    out: Dict[str, Tuple[Array, Array]] = {}
    for name, psi in state.feedback_matrices.items():
        if name not in states_anchor:
            continue
        anchor = states_anchor[name]
        delta = jnp.reshape(psi @ err, anchor.shape)
        target = anchor + jnp.asarray(config.nudge_scale, dtype=anchor.dtype) * delta
        out[name] = (target, prec)
    return out


def update_dkp_task_feedback(
    state: DkpTaskFeedbackState,
    settled_states: States,
    task_error: Array,
    config: DkpTaskFeedbackConfig = DkpTaskFeedbackConfig(),
) -> DkpTaskFeedbackState:
    r"""Local Kolen–Pollack alignment update
    $\Psi_v \leftarrow (1 - \lambda)\Psi_v + \alpha\, \phi_v^* \epsilon_{\text{task}}^\top$."""
    err = jnp.reshape(jnp.asarray(task_error, dtype=jnp.float32), (-1,))
    err_denom = 1.0 + jnp.dot(err, err)
    new_mats: Dict[str, Array] = {}
    for name, psi in state.feedback_matrices.items():
        if name not in settled_states:
            new_mats[name] = psi
            continue
        z = jnp.reshape(settled_states[name], (-1,))
        z_denom = 1.0 + jnp.dot(z, z)
        lr_eff = jnp.asarray(config.lr, dtype=jnp.float32) / jnp.sqrt(z_denom * err_denom)
        new_mats[name] = (1.0 - config.weight_decay) * psi + lr_eff * jnp.outer(z, err)
    return DkpTaskFeedbackState(
        feedback_matrices=new_mats,
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )
