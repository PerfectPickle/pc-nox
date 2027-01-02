r"""pbn/memory_hierarchy.py

Unified 3-Tier Memory Hierarchy & Plug-'n-Play Online System for
`PredictiveBrainNetwork` (PBN).

Fuses PBN's single-pass local-gradient hierarchy + Online SIGReg isotropic
representation geometry with `pc-nox`'s Complementary Learning Systems (CLS)
memory stack:

1. **Tier 1 — Fast Online Local-Gradient PBN + Online SIGReg (`PredictiveBrainNetwork`):**
   Single-pass $\mathcal{O}(1)$ bottom-up/top-down perception and prediction with
   multi-timescale DPC-modulated memory (`dpc_cgc`), exact local e-prop traces,
   optional heteroscedastic `PrecisionHead` and sensory error highways. Online
   SIGReg actively pushes every level's latent toward isotropic $\mathcal{N}(0, I)$,
   naturally pre-whitening keys for downstream associative and linear memories.
2. **Tier 2 — Mid-Term Continuum Neural Memory (`TitansHopeMemoryState`):**
   Multi-frequency HOPE Continuum Memory System (CMS, e.g. periods `(1, 4, 16)`)
   with Titans surprise-momentum and adaptive forgetting — compresses recurring
   `(z_{t-1}, u_{t-1}) -> z_t` transitions online without catastrophic forgetting.
   Paired with a closed-form online RLS reconstructive readout (`z_t -> x_t`)
   enabled by SIGReg's isotropic latents for immediate zero-lag sensory decoding.
3. **Tier 3 — Fast 1-Shot Episodic Sequence Tape (`WhitenedSequenceMemoryState` + DP-PAM):**
   Whitened Modern Continuous Asymmetric Hopfield Network (W-MCAHN) storing
   de-aliased PBN posterior transitions `(z_{t-1}, u_{t-1}) -> (z_t, x_t)` with
   1-shot exact sensory anchor recall (`obs_vals`), DP-means novelty gating &
   adaptive working budget, PAM temporal co-occurrence spreading + CLS replay
   into Tier 2, TTL mismatch decay, and single-pass drift refresh.

Optional 1-flag orthogonal extensions (auto-calibrated analytically when `None`):
  * `enable_product_key`: Tier-2.5 $\mathcal{O}(\sqrt{N})$ sparse semantic
    `ProductKeyMemoryState` (`pc_nox.memory.product_key`).
  * `enable_stratified_novelty`: Layer-stratified bottom-vs-top PBN novelty &
    ART vigilance plasticity guard (`pc_nox.models.graph.continual`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from pc_nox.memory.dp_pam import (
    DpBudgetConfig,
    DpBudgetState,
    PamAssociativeConfig,
    PamAssociativeState,
    auto_dp_budget_config,
    auto_pam_config,
    dp_novelty_write_whitened_sequence_memory,
    init_dp_budget_state,
    init_pam_associative_state,
    replay_pam_to_titans_hope,
    reset_pam_episode_trace,
    update_pam_cooccurrence,
)
from pc_nox.memory.hierarchy import DpPamBundle, auto_action_key_scale
from pc_nox.memory.product_key import (
    ProductKeyMemoryConfig,
    ProductKeyMemoryState,
    auto_product_key_config,
    init_product_key_memory,
    query_product_key_memory,
    update_product_key_memory,
)
from pc_nox.memory.titans_hope import (
    TitansHopeConfig,
    TitansHopeMemoryState,
    init_titans_hope_memory,
    query_titans_hope_memory,
    resolve_titans_config,
    update_titans_hope_memory,
)
from pc_nox.memory.whitened_sequence import (
    WhitenedSequenceMemoryConfig,
    WhitenedSequenceMemoryState,
    _update_online_surprise,
    _update_whitener,
    decay_whitened_sequence_memory,
    init_whitened_sequence_memory,
    query_whitened_sequence_memory,
    reconsolidate_whitened_sequence_memory,
    resolve_wmcahn_config,
    write_whitened_sequence_memory,
)
from pc_nox.models.graph.bayesian_heads import (
    BayesianHeadConfig,
    BayesianLinearHeadState,
    init_bayesian_linear_head,
    predict_bayesian_linear_head,
    update_bayesian_linear_head,
)
from pc_nox.models.graph.continual import (
    StratifiedNoveltyConfig,
    StratifiedNoveltyState,
    init_stratified_novelty,
    update_stratified_novelty,
)

from .calibration import (
    auto_pbn_level_widths,
    auto_pbn_memory_blend,
    auto_pbn_similarity_threshold,
)
from .config import PbnConfig
from .continual import (
    PbnContinualAnchorConfig,
    PbnContinualAnchorState,
    PbnReplayBufferState,
    PbnReplayConfig,
    apply_pbn_continual_anchor,
    init_pbn_continual_anchor,
    init_pbn_replay_buffer,
    pbn_replay_consolidation_step,
    write_pbn_replay_buffer,
)
from .model import PredictiveBrainNetwork
from .runners import init_online_tick_state, make_online_tick
from .state import OnlineTickState, PbnStepOutputs

_HI = jax.lax.Precision.HIGHEST


# --------------------------------------------------------------------------- #
# Configuration & PyTree States
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PbnMemoryHierarchyConfig:
    """Static, hashable configuration for PBN's unified 3-tier memory hierarchy."""

    enable_titans_hope: bool = True
    enable_wmcahn: bool = True
    titans_config: TitansHopeConfig = TitansHopeConfig()
    wmcahn_config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(
        capacity=512,
        beta=None,  # auto-derived unit-variance c * sqrt(D)
        similarity="whitened_cosine",
        whiten_mode="auto",
        whiten_rank=None,
        whiten_ridge=0.5,  # Bayesian shrinkage toward Online SIGReg's isotropic N(0, I) prior
        recall_mode="branch_aware",
        branch_entropy_threshold=0.5,
        similarity_threshold=None,  # auto-derived from key_dim
        dedup_threshold=0.97,
        min_write_surprise=0.02,
        surprise_gated_writes=False,
        write_z_threshold=1.0,
        ttl_base=40.0,
        ttl_surprise_scale=80.0,
        ttl_mismatch_decay=0.5,
        ttl_decay_rate=0.996,
        ttl_recall_boost=40.0,
        prior_precision=1.5,
    )
    cache_obs_anchors: bool = True
    spatial_pool: str = "auto"  # "auto" | "flatten" | "mean"
    memory_scope: str = "all"   # "all" | "top_dense"
    decode_mode: str = "auto"   # "auto" | "rls" | "native_decoder"
    max_flat_latent_dim: int = 512
    # Online RLS reconstructive readout (z_t -> x_t) for Tier-2 / Tier-2.5 decoding
    readout_max_obs_dim: int = 256
    readout_ridge: float = 1e-1
    readout_forgetting: float = 0.995
    # Online trust arbitration & memory injection into PBN's posterior slot
    adaptive_tier3_trust: bool = True
    tier3_override_similarity: float = 0.985
    tier_ewma_decay: float = 0.1
    memory_blend: Optional[float] = None  # None -> auto_pbn_memory_blend(latent_dim)
    inject_memory_priors: bool = True
    include_memory_state_in_key: bool = True
    max_memory_state_key_dim: int = 128
    action_key_conditioning: bool = True
    action_key_scale: Optional[float] = None
    # Causal action timing convention:
    #   "prev_step"  (default): control_input at tick t is u_t taken at x_t
    #   "transition" (RL loop): control_input at tick t is u_{t-1} that caused x_{t-1} -> x_t
    control_timing: str = "prev_step"
    # Orthogonal composable extensions (analytically calibrated when config is None)
    timescale_hint: float = 32.0
    enable_dp_pam: bool = True
    dp_config: Optional[DpBudgetConfig] = None
    pam_config: Optional[PamAssociativeConfig] = None
    pam_replay_every: int = 8
    pam_replay_pairs: int = 2
    enable_product_key: bool = False
    product_key_config: Optional[ProductKeyMemoryConfig] = None
    enable_stratified_novelty: bool = False
    stratified_novelty_config: Optional[StratifiedNoveltyConfig] = None
    # Tier-1 PBN lifelong continual protection & closed-loop CLS generative/keyframe replay
    enable_continual_anchor: bool = False
    continual_anchor_config: Optional[PbnContinualAnchorConfig] = None
    enable_tier1_replay: bool = False
    replay_config: Optional[PbnReplayConfig] = None
    auto_refresh_every: int = 0
    prequery_next_priors: bool = True

    def __post_init__(self):
        if self.spatial_pool not in ("auto", "flatten", "mean"):
            raise ValueError(f"spatial_pool must be 'auto', 'flatten', or 'mean', got {self.spatial_pool!r}")
        if self.memory_scope not in ("all", "top_dense"):
            raise ValueError(f"memory_scope must be 'all' or 'top_dense', got {self.memory_scope!r}")
        if self.decode_mode not in ("auto", "rls", "native_decoder"):
            raise ValueError(f"decode_mode must be 'auto', 'rls', or 'native_decoder', got {self.decode_mode!r}")
        if not (0.0 < self.tier_ewma_decay <= 1.0):
            raise ValueError(f"tier_ewma_decay must be in (0, 1], got {self.tier_ewma_decay}")
        if self.memory_blend is not None and not (0.0 <= self.memory_blend <= 1.0):
            raise ValueError(f"memory_blend must be in [0, 1], got {self.memory_blend}")
        if not (0.5 <= self.readout_forgetting <= 1.0):
            raise ValueError(f"readout_forgetting must be in [0.5, 1.0], got {self.readout_forgetting}")
        if self.auto_refresh_every < 0:
            raise ValueError(f"auto_refresh_every must be >= 0, got {self.auto_refresh_every}")


class PbnObsReadoutState(eqx.Module):
    r"""Lightweight online prior-anchored Bayesian RLS reconstructive readout
    $\hat{x}_t = W z_t + b$ mapping isotropic PBN latents to observations.

    Enabled automatically when `obs_flat_dim <= readout_max_obs_dim`. Uses
    `BayesianLinearHeadState` with prior-anchored forgetting (zero covariance
    windup over arbitrarily long streams) so Tier-2 (`TitansHopeMemoryState`)
    and Tier-2.5 (`ProductKeyMemoryState`) decode predicted future latents
    $\hat{z}_{t+1}$ into sensory predictions $\hat{x}_{t+1}$ with zero lag.
    """

    bayes: Optional[BayesianLinearHeadState]
    head_config: Optional[BayesianHeadConfig] = eqx.field(static=True)
    steps: Array    # () int32
    enabled: bool = eqx.field(static=True)


class PbnMemoryHierarchyState(eqx.Module):
    """Unified Equinox PyTree carrying PBN Tier-1 + Tier-2 + Tier-3 + extensions."""

    tick_state: OnlineTickState
    titans: TitansHopeMemoryState
    wmcahn: WhitenedSequenceMemoryState
    obs_readout: PbnObsReadoutState
    prev_z: Array
    prev_h: Array
    prev_pred_x: Array
    next_memory_priors: Tuple[Optional[Tuple[Array, Array]], ...]
    tier1_err_ewma: Array
    tier2_err_ewma: Array
    tier25_err_ewma: Array
    tier3_hit_err_ewma: Array
    tier1_on_t3_err_ewma: Array
    tier3_hit_count: Array
    tier2_lat_err_ewma: Array
    tier25_lat_err_ewma: Array
    tier3_lat_err_ewma: Array
    tier1_lat_err_ewma: Array
    steps: Array
    dp_pam: Optional[DpPamBundle] = None
    product_key: Optional[ProductKeyMemoryState] = None
    stratified_novelty: Optional[StratifiedNoveltyState] = None
    continual_anchor: Optional[PbnContinualAnchorState] = None
    replay_buffer: Optional[PbnReplayBufferState] = None
    prev_top_latent: Optional[Array] = None


class PbnSystem(NamedTuple):
    """Plug-'n-play online 3-tier PBN bundle returned by `build_pbn_system`."""

    model: PredictiveBrainNetwork
    param_optim: optax.GradientTransformation
    opt_state: Any
    hier_state: PbnMemoryHierarchyState
    step_fn: Callable
    latent_levels: Tuple[int, ...]
    hier_config: PbnMemoryHierarchyConfig
    metadata: Dict[str, Any]


class LoadedPbnSystemCheckpoint(NamedTuple):
    """Restored bundle returned by `load_pbn_system_checkpoint`."""

    model: PredictiveBrainNetwork
    hier_state: PbnMemoryHierarchyState
    latent_levels: Tuple[int, ...]
    hier_config: PbnMemoryHierarchyConfig
    metadata: Dict[str, Any]
    opt_state: Any


# --------------------------------------------------------------------------- #
# Latent Context Packing, Unpacking & RLS Sensory Readout
# --------------------------------------------------------------------------- #

def default_pbn_latent_levels(
    model: PredictiveBrainNetwork,
    *,
    max_levels: int = 3,
    memory_scope: str = "all",
) -> Tuple[int, ...]:
    """Select PBN levels indexed by Tier-2/Tier-3 memory.

    * `memory_scope="all"` (default): uses all levels for compact hierarchies
      ($L \\le$ `max_levels`) and `(0, L // 2, L - 1)` for deep hierarchies.
    * `memory_scope="top_dense"`: selects only the compact, invariant 1-D dense
      upper levels (falling back to `(L - 1,)` if all levels are spatial),
      preventing destructive spatial pooling of 3-D conv feature maps!
    """
    n = model.config.n_levels
    if memory_scope == "top_dense":
        dense = tuple(i for i, s in enumerate(model.config.level_specs) if len(s.out_shape) == 1)
        if dense:
            return dense[-max_levels:]
        return (n - 1,)
    if n <= max_levels:
        return tuple(range(n))
    if max_levels == 2:
        return (0, n - 1)
    return (0, n // 2, n - 1)


def resolve_pbn_planning_levels(
    model: PredictiveBrainNetwork,
    planning_levels: Union[str, Sequence[int]] = "auto",
    *,
    memory_scope: str = "all",
    max_levels: int = 3,
) -> Tuple[int, ...]:
    """Resolve canonical non-negative PBN level indices for latent/hybrid planning.

    Supports both named strategies and explicit level indices (including negative
    indices) so arbitrarily deep PBNs can choose fast low-level control geometry,
    mid-level dynamics, deepest semantic context, or a multi-scale mix:
      * `"auto"`: delegates to `default_pbn_latent_levels(model, memory_scope=memory_scope)`.
      * `"deepest"`: `(L - 1,)` (slow semantic summary).
      * `"mid"`: `(L // 2,)` (intermediate temporal/spatial abstraction).
      * `"shallow"`: `(0,)` (fastest observation-adjacent features).
      * `"top_dense"`: trailing 1-D dense levels (fallback `(L - 1,)`).
      * `"multi_scale"`: evenly strided levels spanning shallow -> mid -> deepest
        (up to `max_levels` levels, scaling cleanly even to $L = 128$).
      * `Sequence[int]`: explicit level indices (supports negative indexing,
        deduplicated while preserving ascending order).
    """
    n = int(model.config.n_levels)
    if isinstance(planning_levels, str):
        mode = str(planning_levels)
        if mode == "auto":
            return default_pbn_latent_levels(model, max_levels=max_levels, memory_scope=memory_scope)
        if mode == "deepest":
            return (n - 1,)
        if mode == "mid":
            return (n // 2,)
        if mode == "shallow":
            return (0,)
        if mode == "top_dense":
            return default_pbn_latent_levels(model, max_levels=max_levels, memory_scope="top_dense")
        if mode == "multi_scale":
            k = max(1, min(int(max_levels), n))
            if k == 1:
                return (n - 1,)
            if k == n:
                return tuple(range(n))
            pts = sorted({int(round(i * (n - 1) / float(k - 1))) for i in range(k)})
            return tuple(pts)
        raise ValueError(
            "planning_levels must be 'auto', 'deepest', 'mid', 'shallow', 'top_dense', "
            f"'multi_scale', or a sequence of ints; got {planning_levels!r}"
        )
    resolved = []
    for raw_idx in planning_levels:
        idx = int(raw_idx)
        if idx < 0:
            idx = n + idx
        if idx < 0 or idx >= n:
            raise ValueError(f"planning level index {raw_idx} out of bounds for n_levels={n}")
        if idx not in resolved:
            resolved.append(idx)
    if not resolved:
        raise ValueError("planning_levels sequence must not be empty")
    return tuple(sorted(resolved))


def _should_pool_level(out_shape: Tuple[int, ...], config: PbnMemoryHierarchyConfig, total_flat: int) -> bool:
    if len(out_shape) <= 1:
        return False
    if config.spatial_pool == "mean":
        return True
    if config.spatial_pool == "flatten":
        return False
    return total_flat > int(config.max_flat_latent_dim)


def _level_packed_dim(out_shape: Tuple[int, ...], pool: bool) -> int:
    if pool and len(out_shape) > 1:
        return int(out_shape[0])
    return int(math.prod(out_shape))


def pbn_context_dim(
    model: PredictiveBrainNetwork,
    latent_levels: Sequence[int],
    config: PbnMemoryHierarchyConfig = PbnMemoryHierarchyConfig(),
) -> int:
    """Total 1-D packed latent dimension across `latent_levels`."""
    specs = model.config.level_specs
    total_flat = sum(int(math.prod(specs[i].out_shape)) for i in latent_levels)
    return sum(
        _level_packed_dim(specs[i].out_shape, _should_pool_level(specs[i].out_shape, config, total_flat))
        for i in latent_levels
    )


def pack_pbn_context(
    outputs: PbnStepOutputs,
    model: PredictiveBrainNetwork,
    latent_levels: Sequence[int],
    config: PbnMemoryHierarchyConfig = PbnMemoryHierarchyConfig(),
) -> Array:
    """Pack selected PBN level memory-enriched representations into a 1-D latent vector.

    Uses `outputs.memory_outputs[i]` (pre-memory-prior-injection) so Tier-2 and
    Tier-3 memories capture bottom-up + temporal de-aliased state without ever
    chasing their own injected prior echoes.
    """
    specs = model.config.level_specs
    total_flat = sum(int(math.prod(specs[i].out_shape)) for i in latent_levels)
    parts = []
    for i in latent_levels:
        q = outputs.memory_outputs[i]
        pool = _should_pool_level(specs[i].out_shape, config, total_flat)
        if pool and q.ndim > 1:
            parts.append(jnp.mean(q, axis=tuple(range(1, q.ndim))))
        else:
            parts.append(jnp.reshape(q, (-1,)))
    return jnp.concatenate(parts, axis=0)


def unpack_pbn_context(
    z_vec: Array,
    model: PredictiveBrainNetwork,
    latent_levels: Sequence[int],
    blend: Array,
    config: PbnMemoryHierarchyConfig = PbnMemoryHierarchyConfig(),
) -> Tuple[Optional[Tuple[Array, Array]], ...]:
    """Unpack a recalled 1-D latent vector into per-level `memory_priors` tuples."""
    specs = model.config.level_specs
    total_flat = sum(int(math.prod(specs[i].out_shape)) for i in latent_levels)
    priors: list[Optional[Tuple[Array, Array]]] = [None] * model.config.n_levels
    offset = 0
    for i in latent_levels:
        shp = specs[i].out_shape
        pool = _should_pool_level(shp, config, total_flat)
        dim = _level_packed_dim(shp, pool)
        chunk = z_vec[offset : offset + dim]
        offset += dim
        if pool and len(shp) > 1:
            reshaped = jnp.broadcast_to(
                chunk.reshape((shp[0],) + (1,) * (len(shp) - 1)), shp
            )
        else:
            reshaped = jnp.reshape(chunk, shp)
        priors[i] = (reshaped, jnp.asarray(blend, dtype=z_vec.dtype))
    return tuple(priors)


def pbn_memory_state_dim(
    model: PredictiveBrainNetwork,
    latent_levels: Sequence[int],
    config: PbnMemoryHierarchyConfig = PbnMemoryHierarchyConfig(),
) -> int:
    """Dimension of pooled recurrent hidden states `memories[l]` appended to keys for temporal de-aliasing."""
    if not config.include_memory_state_in_key:
        return 0
    zero_st = model.init_state()
    total = 0
    for i in latent_levels:
        h = zero_st.memories[i]
        if h.size == 0:
            continue
        d_i = int(h.shape[0]) if h.ndim > 1 else int(h.shape[0])
        if d_i <= int(config.max_memory_state_key_dim):
            total += d_i
    return total


def pack_pbn_memory_state(
    pbn_state,
    latent_levels: Sequence[int],
    config: PbnMemoryHierarchyConfig = PbnMemoryHierarchyConfig(),
) -> Array:
    """Extract compact 1-D vector from `pbn_state.memories[l]` to de-alias recurrent sequences."""
    if not config.include_memory_state_in_key:
        return jnp.zeros((0,), dtype=jnp.float32)
    parts = []
    for i in latent_levels:
        h = pbn_state.memories[i]
        if h.size == 0:
            continue
        d_i = int(h.shape[0])
        if d_i <= int(config.max_memory_state_key_dim):
            parts.append(jnp.mean(h, axis=tuple(range(1, h.ndim))) if h.ndim > 1 else h)
    if not parts:
        return jnp.zeros((0,), dtype=jnp.float32)
    return jnp.concatenate(parts, axis=0)


def build_pbn_memory_key(
    z_vec: Array,
    control_input: Optional[Array],
    model: PredictiveBrainNetwork,
    config: PbnMemoryHierarchyConfig,
    *,
    h_vec: Optional[Array] = None,
) -> Array:
    """Construct `(z, h, action_scale * u)` de-aliased key for Tier-2 / Tier-3 memory."""
    parts = [z_vec]
    if config.include_memory_state_in_key and h_vec is not None and h_vec.size > 0:
        parts.append(h_vec)
    act_dim = int(model.config.action_dim)
    if config.action_key_conditioning and act_dim > 0:
        ctrl = (
            jnp.zeros((act_dim,), dtype=z_vec.dtype)
            if control_input is None
            else jnp.reshape(jnp.asarray(control_input, dtype=z_vec.dtype), (act_dim,))
        )
        scale = (
            auto_action_key_scale(int(z_vec.shape[0]), act_dim)
            if config.action_key_scale is None
            else float(config.action_key_scale)
        )
        parts.append(scale * ctrl)
    return jnp.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


def init_pbn_obs_readout(
    latent_dim: int,
    obs_flat_dim: int,
    config: PbnMemoryHierarchyConfig,
    *,
    dtype=jnp.float32,
) -> PbnObsReadoutState:
    """Initialise the prior-anchored online Bayesian RLS reconstructive readout (`z_t -> x_t`)."""
    enabled = int(obs_flat_dim) <= int(config.readout_max_obs_dim)
    if not enabled:
        return PbnObsReadoutState(
            bayes=None,
            head_config=None,
            steps=jnp.asarray(0, dtype=jnp.int32),
            enabled=False,
        )
    hcfg = BayesianHeadConfig(
        cov_mode="auto",
        prior_precision=max(float(config.readout_ridge), 1e-4),
        bias_prior_precision=1e-2,
        forgetting=float(config.readout_forgetting),
        use_bias=True,
    )
    b_state, resolved = init_bayesian_linear_head(int(latent_dim), int(obs_flat_dim), hcfg, dtype=dtype)
    return PbnObsReadoutState(
        bayes=b_state,
        head_config=resolved,
        steps=jnp.asarray(0, dtype=jnp.int32),
        enabled=True,
    )


def decode_pbn_memory_latent(
    model: PredictiveBrainNetwork,
    readout: PbnObsReadoutState,
    z_vec: Array,
    latent_levels: Sequence[int],
    config: PbnMemoryHierarchyConfig,
    *,
    base_skips: Optional[Sequence[Optional[Array]]] = None,
    top_td: Optional[Array] = None,
) -> Tuple[Array, Array]:
    """Decode a recalled packed latent `z_vec` into observation space.

    Returns `(y_hat, can_decode)` where:
      * When `decode_mode == "rls"` (or `"auto"` with `readout.enabled=True`):
        uses the fast online Bayesian RLS readout (`can_decode = readout.steps >= 2`).
      * When `decode_mode == "native_decoder"` (or `"auto"` on high-D observations
        where `readout.enabled=False`): unpacks `z_vec` and cascades through
        `model.decode_from_latents(..., base_skips=base_skips, top_td=top_td)`,
        preserving U-Net lower-level spatial skips when decoding compact top-dense
        memories into high-resolution sensory space!
    """
    use_native = (config.decode_mode == "native_decoder") or (
        config.decode_mode == "auto" and not readout.enabled
    )
    if use_native:
        unpacked = unpack_pbn_context(z_vec, model, latent_levels, jnp.asarray(1.0, dtype=z_vec.dtype), config)
        specs = model.config.level_specs
        total_flat = sum(int(math.prod(specs[i].out_shape)) for i in latent_levels)
        lat_list = []
        for i, p in enumerate(unpacked):
            if p is None:
                lat_list.append(None)
                continue
            val = p[0]
            shp = specs[i].out_shape
            is_pooled_spatial = (len(shp) > 1) and _should_pool_level(shp, config, total_flat)
            if is_pooled_spatial and base_skips is not None and i < len(base_skips) and base_skips[i] is not None:
                # Preserve exact spatial map from `base_skips[i]` while shifting per-channel mean to recalled memory
                spatial_axes = tuple(range(1, len(shp)))
                base_mean = jnp.mean(base_skips[i], axis=spatial_axes, keepdims=True)
                lat_list.append(base_skips[i] + (val - base_mean))
            else:
                lat_list.append(val)
        y_hat = jax.lax.stop_gradient(
            model.decode_from_latents(tuple(lat_list), base_skips=base_skips, top_td=top_td, inference=True)
        )
        return y_hat, jnp.asarray(True)
    can_dec = jnp.asarray(readout.enabled) & (readout.steps >= jnp.asarray(2, dtype=jnp.int32))
    y_hat = predict_pbn_obs_readout(readout, z_vec, model.config.input_shape)
    return y_hat, can_dec


def predict_pbn_obs_readout(
    readout: PbnObsReadoutState,
    z_vec: Array,
    obs_shape: Tuple[int, ...],
) -> Array:
    """Decode latent `z_vec` into observation space via online Bayesian RLS readout."""
    if not readout.enabled or readout.bayes is None or readout.head_config is None:
        return jnp.zeros(obs_shape, dtype=z_vec.dtype)
    bp = predict_bayesian_linear_head(readout.bayes, z_vec, readout.head_config)
    return jnp.reshape(bp.mean, obs_shape)


def update_pbn_obs_readout(
    readout: PbnObsReadoutState,
    z_vec: Array,
    obs: Array,
    config: PbnMemoryHierarchyConfig,
) -> PbnObsReadoutState:
    """Prior-anchored online conjugate Bayesian RLS update on `(z_t -> x_t)` (zero windup)."""
    if not readout.enabled or readout.bayes is None or readout.head_config is None:
        return readout
    y = jnp.reshape(obs, (-1,)).astype(z_vec.dtype)
    b_next = update_bayesian_linear_head(readout.bayes, z_vec, y, readout.head_config)
    return PbnObsReadoutState(
        bayes=b_next,
        head_config=readout.head_config,
        steps=readout.steps + jnp.asarray(1, dtype=jnp.int32),
        enabled=True,
    )


# --------------------------------------------------------------------------- #
# Initialisation, Reset & Drift Refresh
# --------------------------------------------------------------------------- #

def resolve_pbn_hierarchy_config(
    model: PredictiveBrainNetwork,
    latent_levels: Sequence[int],
    config: PbnMemoryHierarchyConfig = PbnMemoryHierarchyConfig(),
) -> PbnMemoryHierarchyConfig:
    """Analytically resolve all `None` / `"auto"` fields in `PbnMemoryHierarchyConfig`."""
    z_dim = pbn_context_dim(model, latent_levels, config)
    h_dim = pbn_memory_state_dim(model, latent_levels, config)
    act_dim = int(model.config.action_dim)
    key_dim = z_dim + h_dim + (act_dim if config.action_key_conditioning and act_dim > 0 else 0)

    t_cfg = resolve_titans_config(z_dim, config.titans_config)
    w_in = config.wmcahn_config
    if w_in.similarity_threshold is None:
        w_in = replace(w_in, similarity_threshold=auto_pbn_similarity_threshold(key_dim))
    w_cfg = resolve_wmcahn_config(key_dim, w_in)
    blend = auto_pbn_memory_blend(z_dim) if config.memory_blend is None else float(config.memory_blend)
    act_scale = (
        auto_action_key_scale(z_dim, act_dim)
        if config.action_key_scale is None
        else float(config.action_key_scale)
    )

    dp_cfg = config.dp_config
    pam_cfg = config.pam_config
    if config.enable_dp_pam and config.enable_wmcahn:
        if dp_cfg is None:
            base_dp = auto_dp_budget_config(key_dim, capacity=w_cfg.capacity)
            nov_th = float(min(0.55, max(0.25, 1.0 - float(w_cfg.similarity_threshold or 0.6))))
            dp_cfg = replace(base_dp, novelty_threshold=nov_th)
        if pam_cfg is None:
            pam_cfg = auto_pam_config(capacity=w_cfg.capacity, max_delay=config.timescale_hint)

    pk_cfg = config.product_key_config
    if config.enable_product_key and pk_cfg is None:
        pk_cfg = auto_product_key_config(
            key_dim,
            action_dim=act_dim if (config.action_key_conditioning and act_dim > 0) else 0,
        )

    strat_cfg = config.stratified_novelty_config
    if config.enable_stratified_novelty and strat_cfg is None:
        strat_cfg = StratifiedNoveltyConfig()

    anc_cfg = config.continual_anchor_config
    if config.enable_continual_anchor and anc_cfg is None:
        anc_cfg = PbnContinualAnchorConfig()

    rep_cfg = config.replay_config
    if config.enable_tier1_replay and rep_cfg is None:
        rep_cfg = PbnReplayConfig()

    return replace(
        config,
        titans_config=t_cfg,
        wmcahn_config=w_cfg,
        memory_blend=blend,
        action_key_scale=act_scale,
        dp_config=dp_cfg,
        pam_config=pam_cfg,
        product_key_config=pk_cfg,
        stratified_novelty_config=strat_cfg,
        continual_anchor_config=anc_cfg,
        replay_config=rep_cfg,
    )


def init_pbn_memory_hierarchy(
    model: PredictiveBrainNetwork,
    *,
    latent_levels: Optional[Sequence[int]] = None,
    config: PbnMemoryHierarchyConfig = PbnMemoryHierarchyConfig(),
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[PbnMemoryHierarchyState, Tuple[int, ...], PbnMemoryHierarchyConfig]:
    """Allocate a fresh 3-tier `PbnMemoryHierarchyState` with analytically calibrated defaults."""
    levels = (
        default_pbn_latent_levels(model, memory_scope=config.memory_scope)
        if latent_levels is None
        else tuple(int(i) for i in latent_levels)
    )
    resolved = resolve_pbn_hierarchy_config(model, levels, config)

    z_dim = pbn_context_dim(model, levels, resolved)
    h_dim = pbn_memory_state_dim(model, levels, resolved)
    act_dim = int(model.config.action_dim)
    key_dim = z_dim + h_dim + (act_dim if resolved.action_key_conditioning and act_dim > 0 else 0)
    obs_shape = model.config.input_shape
    obs_flat_dim = int(math.prod(obs_shape))

    k_titans, k_pk = jr.split(key)
    titans = init_titans_hope_memory(z_dim, resolved.titans_config, key_dim=key_dim, key=k_titans)
    wmcahn = init_whitened_sequence_memory(
        z_dim,
        resolved.wmcahn_config,
        key_dim=key_dim,
        obs_anchor_dim=obs_flat_dim if resolved.cache_obs_anchors else 0,
    )
    obs_readout = init_pbn_obs_readout(z_dim, obs_flat_dim, resolved)

    dp_pam = None
    if resolved.enable_dp_pam and resolved.enable_wmcahn:
        dp_pam = DpPamBundle(
            dp_budget=init_dp_budget_state(resolved.wmcahn_config.capacity, resolved.dp_config),
            pam=init_pam_associative_state(resolved.wmcahn_config.capacity),
        )

    pk = None
    if resolved.enable_product_key:
        pk = init_product_key_memory(key_dim, z_dim, resolved.product_key_config, key=k_pk)

    strat = init_stratified_novelty() if resolved.enable_stratified_novelty else None
    anc_state = init_pbn_continual_anchor(model) if resolved.enable_continual_anchor else None
    rep_buf = (
        init_pbn_replay_buffer(model, resolved.replay_config)
        if resolved.enable_tier1_replay
        else None
    )
    prev_top_lat = (
        jnp.zeros(model.config.top_shape, dtype=jnp.float32)
        if resolved.enable_tier1_replay
        else None
    )

    tick_state = init_online_tick_state(model)
    zero_z = jnp.zeros((z_dim,), dtype=jnp.float32)
    zero_h = jnp.zeros((h_dim,), dtype=jnp.float32)
    zero_priors = unpack_pbn_context(zero_z, model, levels, jnp.asarray(0.0, dtype=jnp.float32), resolved)

    state = PbnMemoryHierarchyState(
        tick_state=tick_state,
        titans=titans,
        wmcahn=wmcahn,
        obs_readout=obs_readout,
        prev_z=zero_z,
        prev_h=zero_h,
        prev_pred_x=jnp.zeros(obs_shape, dtype=jnp.float32),
        next_memory_priors=zero_priors,
        tier1_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier2_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier25_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier3_hit_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier1_on_t3_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier3_hit_count=jnp.asarray(0, dtype=jnp.int32),
        tier2_lat_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier25_lat_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier3_lat_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier1_lat_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        steps=jnp.asarray(0, dtype=jnp.int32),
        dp_pam=dp_pam,
        product_key=pk,
        stratified_novelty=strat,
        continual_anchor=anc_state,
        replay_buffer=rep_buf,
        prev_top_latent=prev_top_lat,
    )
    return state, levels, resolved


def reset_pbn_hierarchy_episode(
    hier_state: PbnMemoryHierarchyState,
    model: PredictiveBrainNetwork,
    latent_levels: Sequence[int],
    config: PbnMemoryHierarchyConfig,
) -> PbnMemoryHierarchyState:
    """Reset transient per-episode PBN recurrent state & PAM trace while preserving
    all learned Tier-1 weights, Tier-2 Titans CMS, Tier-2.5 Product-Key, and Tier-3 W-MCAHN."""
    new_dp_pam = (
        DpPamBundle(
            dp_budget=hier_state.dp_pam.dp_budget,
            pam=reset_pam_episode_trace(hier_state.dp_pam.pam),
        )
        if hier_state.dp_pam is not None
        else None
    )
    zero_z = jnp.zeros_like(hier_state.prev_z)
    zero_h = jnp.zeros_like(hier_state.prev_h)
    zero_priors = unpack_pbn_context(zero_z, model, latent_levels, jnp.asarray(0.0, dtype=jnp.float32), config)
    return eqx.tree_at(
        lambda h: (h.tick_state, h.prev_z, h.prev_h, h.prev_pred_x, h.next_memory_priors, h.dp_pam),
        hier_state,
        (
            init_online_tick_state(model),
            zero_z,
            zero_h,
            jnp.zeros_like(hier_state.prev_pred_x),
            zero_priors,
            new_dp_pam,
        ),
        is_leaf=lambda x: x is None,
    )


def refresh_pbn_memory_hierarchy(
    model: PredictiveBrainNetwork,
    hier_state: PbnMemoryHierarchyState,
    latent_levels: Sequence[int],
    config: PbnMemoryHierarchyConfig,
) -> PbnMemoryHierarchyState:
    """Single-pass drift refresh: re-encode stored Tier-3 W-MCAHN observation anchors
    through updated `model` weights and rebuild the online whitener."""
    wm = hier_state.wmcahn
    if wm.obs_keys.shape[1] == 0:
        return hier_state

    obs_shape = model.config.input_shape
    state0 = model.init_state()
    z_dim = int(wm.values.shape[1])
    h_dim = int(hier_state.prev_h.shape[0])
    k_dim = int(wm.keys.shape[1])
    zh_dim = z_dim + h_dim
    has_act_suffix = k_dim > zh_dim

    def encode_pair(obs_k_flat, obs_v_flat, old_key):
        xk = jnp.reshape(obs_k_flat, obs_shape)
        xv = jnp.reshape(obs_v_flat, obs_shape)
        u_act = None
        if model.config.action_dim > 0:
            if has_act_suffix and float(config.action_key_scale) > 0.0:
                u_act = old_key[zh_dim : zh_dim + model.config.action_dim] / float(config.action_key_scale)
            else:
                u_act = jnp.zeros((model.config.action_dim,), dtype=obs_k_flat.dtype)
        u_zero = (
            None
            if model.config.action_dim == 0
            else jnp.zeros((model.config.action_dim,), dtype=obs_k_flat.dtype)
        )
        # Match live `make_pbn_hierarchy_step` phase: `hk` is the pre-step memory state
        # before observing `xk` (`state0`), while `u_act` drives the `xk -> xv` transition.
        if config.control_timing == "transition" and model.config.action_dim > 0:
            _, out1 = model.step(xk, state0, control_input=u_zero, inference=True)
            s1, _ = model.step(xk, state0, control_input=u_act, inference=True)
        else:
            s1, out1 = model.step(xk, state0, control_input=u_act, inference=True)
        _, out2 = model.step(xv, s1, control_input=u_zero, inference=True)
        zk = pack_pbn_context(out1, model, latent_levels, config)
        # Preserve stored pre-step recurrent context h_{t-2} (single-pair refresh lacks
        # the full preceding trajectory, so zeroing h would erase mid-episode de-aliasing).
        hk = old_key[z_dim:zh_dim]
        zv = pack_pbn_context(out2, model, latent_levels, config)
        base_k = jnp.concatenate([zk, hk], axis=0) if h_dim > 0 else zk
        new_k = jnp.concatenate([base_k, old_key[zh_dim:]], axis=0) if has_act_suffix else base_k
        return new_k, zv

    def scan_encode(_, inp):
        obs_k_flat, obs_v_flat, old_key, old_val, is_valid = inp
        nk, nv = jax.lax.cond(
            is_valid,
            lambda args: encode_pair(args[0], args[1], args[2]),
            lambda args: (args[2], args[3]),
            (obs_k_flat, obs_v_flat, old_key, old_val),
        )
        return None, (nk, nv)

    _, (new_keys, new_vals) = jax.lax.scan(
        scan_encode,
        None,
        (wm.obs_keys, wm.obs_vals, wm.keys, wm.values, wm.valid),
    )

    # Rebuild online whitener cleanly over valid refreshed keys
    fresh = init_whitened_sequence_memory(
        z_dim,
        config.wmcahn_config,
        key_dim=k_dim,
        obs_anchor_dim=int(wm.obs_keys.shape[1]),
    )

    def scan_whiten(carry, inp):
        mean, prec, lr_d, lr_f, cnt = carry
        k_row, is_valid = inp
        u_mean, u_prec, u_d, u_f, u_cnt = _update_whitener(
            mean, prec, lr_d, lr_f, cnt, k_row, config.wmcahn_config
        )
        return (
            jnp.where(is_valid, u_mean, mean),
            jnp.where(is_valid, u_prec, prec),
            jnp.where(is_valid, u_d, lr_d),
            jnp.where(is_valid, u_f, lr_f),
            jnp.where(is_valid, u_cnt, cnt),
        ), None

    (mean_f, prec_f, lr_d_f, lr_f_f, cnt_f), _ = jax.lax.scan(
        scan_whiten,
        (fresh.mean, fresh.precision, fresh.lr_diag, fresh.lr_factors, fresh.count),
        (new_keys, wm.valid),
    )

    wm_refreshed = eqx.tree_at(
        lambda w: (w.keys, w.values, w.mean, w.precision, w.lr_diag, w.lr_factors, w.count),
        wm,
        (new_keys, new_vals, mean_f, prec_f, lr_d_f, lr_f_f, cnt_f),
    )
    return eqx.tree_at(lambda h: h.wmcahn, hier_state, wm_refreshed)


# --------------------------------------------------------------------------- #
# Unified JIT-Compiled Online 3-Tier Step
# --------------------------------------------------------------------------- #

def make_pbn_hierarchy_step(
    param_optim: Optional[optax.GradientTransformation],
    latent_levels: Sequence[int],
    config: PbnMemoryHierarchyConfig,
    *,
    return_outputs: bool = False,
):
    """Build a single JIT-compiled $B=1, T=1$ online step executing PBN's 3-tier memory hierarchy."""
    if config.control_timing not in ("prev_step", "transition"):
        raise ValueError(
            f"control_timing must be 'prev_step' or 'transition', got {config.control_timing!r}"
        )
    levels = tuple(int(i) for i in latent_levels)
    tick_fn = (
        make_online_tick(
            param_optim,
            return_outputs=True,
            return_prev_outputs=True,
            return_curr_state=True,
            control_timing=config.control_timing,
        )
        if param_optim is not None
        else None
    )

    @eqx.filter_jit
    def step(
        model: PredictiveBrainNetwork,
        opt_state: Any,
        hier_state: PbnMemoryHierarchyState,
        x_t: Array,
        *,
        control_input: Optional[Array] = None,
        attention_gains: Optional[Tuple[Optional[Array], ...]] = None,
        intero_target: Optional[Array] = None,
        update_memory: bool = True,
        key: Optional[PRNGKeyArray] = None,
    ):
        has_prev = hier_state.tick_state.has_prev
        obs_shape = model.config.input_shape
        x_flat = jnp.reshape(x_t, (-1,))
        prev_ctrl = hier_state.tick_state.prev_control
        u_zero = (
            None
            if model.config.action_dim == 0
            else jnp.zeros((model.config.action_dim,), dtype=x_t.dtype)
        )
        ctrl_in = (
            None
            if model.config.action_dim == 0
            else (
                u_zero
                if control_input is None
                else jax.lax.stop_gradient(jnp.reshape(control_input, (model.config.action_dim,)))
            )
        )
        if config.control_timing == "transition":
            u_trans = ctrl_in
            u_curr = u_zero
        else:
            u_trans = prev_ctrl
            u_curr = ctrl_in

        k_tick, k_t3, k_rep, k_t1rep, k_t1buf = (
            jr.split(key, 5)
            if key is not None
            else (None, None, jr.PRNGKey(0), jr.PRNGKey(1), jr.PRNGKey(2))
        )

        # 1. Build causal de-aliased memory key from (z_{t-1}, h_{t-1}, u_{t-1}) BEFORE Tier-1
        #    so posterior memory prior injection uses the true action `u_trans` (even under
        #    `control_timing="transition"`) and is strictly trust-gated!
        mem_key_prev = build_pbn_memory_key(
            hier_state.prev_z, u_trans, model, config, h_vec=hier_state.prev_h
        )
        t2_res = query_titans_hope_memory(hier_state.titans, mem_key_prev, config.titans_config)
        use_pk = config.enable_product_key and (hier_state.product_key is not None)
        pk_res = (
            query_product_key_memory(hier_state.product_key, mem_key_prev, config.product_key_config)
            if use_pk
            else None
        )
        wm_state = hier_state.wmcahn
        t3_res = query_whitened_sequence_memory(wm_state, mem_key_prev, config.wmcahn_config, key=k_t3)
        t3_hit = jnp.asarray(config.enable_wmcahn) & t3_res.hit & has_prev

        # Causal trust flags computed strictly from previous-step EWMAs (zero leakage)
        t3_warmup = hier_state.tier3_hit_count < jnp.asarray(2, dtype=jnp.int32)
        t3_high_conf = t3_res.confidence >= jnp.asarray(config.tier3_override_similarity, dtype=jnp.float32)
        t3_trust_ratio = jnp.where(
            t3_warmup,
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.clip(
                (hier_state.tier1_on_t3_err_ewma + 1e-6) / (hier_state.tier3_hit_err_ewma + 1e-6),
                0.0,
                1.0,
            ),
        )
        t3_trusted = (
            t3_warmup
            | (hier_state.tier3_hit_err_ewma <= hier_state.tier1_on_t3_err_ewma * 1.05)
            | t3_high_conf
        )
        t3_prior_trusted = t3_trusted if config.adaptive_tier3_trust else jnp.asarray(True)
        t2_lat_trusted = (
            jnp.asarray(config.enable_titans_hope)
            & t2_res.ready
            & (hier_state.tier2_lat_err_ewma <= hier_state.tier1_lat_err_ewma * 1.05)
        )
        t25_ready = (
            jnp.asarray(use_pk) & (hier_state.product_key.steps >= jnp.asarray(2, dtype=jnp.int32))
            if use_pk
            else jnp.asarray(False)
        )
        t25_lat_trusted = t25_ready & (hier_state.tier25_lat_err_ewma <= hier_state.tier1_lat_err_ewma * 1.05)

        if config.inject_memory_priors:
            blend_max = float(config.memory_blend if config.memory_blend is not None else 0.5)
            sim_th = float(config.wmcahn_config.similarity_threshold or 0.75)
            t3_conf_scaled = jnp.clip((t3_res.confidence - sim_th) / max(1.0 - sim_th, 1e-4), 0.0, 1.0)
            use_t3_prior = t3_hit & t3_prior_trusted
            use_t25_prior = (~use_t3_prior) & has_prev & t25_lat_trusted
            use_t2_prior = (~use_t3_prior) & (~use_t25_prior) & has_prev & t2_lat_trusted
            z_prior_prev = jnp.where(
                use_t3_prior,
                t3_res.value,
                jnp.where(use_t25_prior, pk_res.value if pk_res is not None else t2_res.value, t2_res.value),
            )
            blend_prev = jnp.where(
                use_t3_prior,
                blend_max * t3_trust_ratio * (0.35 + 0.65 * t3_conf_scaled),
                jnp.where(
                    use_t25_prior | use_t2_prior,
                    0.5 * blend_max,
                    jnp.asarray(0.0, dtype=jnp.float32),
                ),
            )
            mem_priors_prev = unpack_pbn_context(z_prior_prev, model, levels, blend_prev, config)
        else:
            mem_priors_prev = None

        # 2. Tier-1 PBN online perception + optional local-gradient / e-prop weight update.
        #    Inject `mem_priors_prev` ONLY into `prev_x` (predicting x_t) and `memory_priors_curr=None`
        #    into `x_t` (fixing double-injection of stale z_t priors into x_t's posterior!).
        if tick_fn is not None and opt_state is not None:
            model_cand, opt_state_cand, tick_state_next, pbn_metrics, (out_curr, out_prev, state_after_curr) = tick_fn(
                model,
                opt_state,
                x_t,
                hier_state.tick_state,
                control_input=control_input,
                attention_gains=attention_gains,
                intero_target=intero_target,
                memory_priors=mem_priors_prev,
                memory_priors_curr=None,
                key=k_tick,
            )
        else:
            # Inference-only / frozen Tier-1 mode (bit-identical state semantics to make_online_tick)
            state_in = jax.lax.stop_gradient(hier_state.tick_state.pbn_state)
            prev_x = jax.lax.stop_gradient(hier_state.tick_state.prev_x)
            k_prev_e, k_curr_e, k_loss_e = (
                jr.split(k_tick, 3) if k_tick is not None else (None, None, None)
            )
            state_mid, out_prev = model.step(
                prev_x,
                state_in,
                control_input=u_trans,
                memory_priors=mem_priors_prev,
                attention_gains=attention_gains,
                key=k_prev_e,
                inference=True,
            )
            state_for_curr = jax.tree_util.tree_map(
                lambda a, b: jnp.where(has_prev, a, b),
                state_mid,
                state_in,
            )
            state_after_curr, out_curr = model.step(
                x_t,
                state_for_curr,
                control_input=u_curr,
                memory_priors=None,
                attention_gains=attention_gains,
                key=k_curr_e,
                inference=True,
                compute_online_reg=False,
            )
            combined_out = out_curr._replace(
                encoder_outputs=out_prev.encoder_outputs,
                memory_outputs=out_prev.memory_outputs,
                td_inputs=out_prev.td_inputs,
                posteriors=out_prev.posteriors,
                online_reg_losses=out_prev.online_reg_losses,
                memory_aux_losses=out_prev.memory_aux_losses,
                intero_pred=out_prev.intero_pred,
            )
            _, pbn_metrics_raw = model.compute_losses(
                combined_out,
                score_initial_step=True,
                attention_gains=attention_gains,
                intero_target=intero_target,
                key=k_loss_e,
            )
            pbn_metrics = jax.tree_util.tree_map(
                lambda v: jnp.where(has_prev, v, jnp.zeros_like(v)), pbn_metrics_raw
            )
            model_cand = model
            opt_state_cand = opt_state
            pbn_state_next = jax.tree_util.tree_map(
                lambda a, b: jnp.where(has_prev, jax.lax.stop_gradient(a), b),
                state_mid,
                state_in,
            )
            tick_state_next = OnlineTickState(
                pbn_state=pbn_state_next,
                prev_x=jax.lax.stop_gradient(x_t),
                has_prev=jnp.asarray(True),
                prev_control=ctrl_in,
                eligibility_traces=hier_state.tick_state.eligibility_traces,
            )

        # 3. Evaluate strictly causal Tier-1 PBN prediction of x_t (produced from pre-update model + x_{t-1}, u_{t-1})
        if config.control_timing == "transition":
            y_hat_t1 = jnp.where(
                has_prev,
                jax.lax.stop_gradient(out_prev.decoder_outputs[0]),
                hier_state.prev_pred_x,
            )
        else:
            y_hat_t1 = hier_state.prev_pred_x
        tier1_mse = jnp.mean((x_t - y_hat_t1) ** 2)

        # 4. Decode Tier-2 (Titans/HOPE CMS) & Tier-2.5 (Product-Key) via RLS or native PBN decoder
        #    Pass pre-step U-Net `base_skips=out_prev.memory_outputs` & `top_td=out_prev.td_inputs[-1]`
        #    so top-dense visual memory recalls stay 100% consistent with PBN's U-Net skip distribution!
        prev_skips = tuple(jax.lax.stop_gradient(m) for m in out_prev.memory_outputs)
        prev_top_td = jax.lax.stop_gradient(out_prev.td_inputs[-1])
        y_hat_t2_raw, t2_can_decode = decode_pbn_memory_latent(
            model, hier_state.obs_readout, t2_res.value, levels, config,
            base_skips=prev_skips, top_td=prev_top_td,
        )
        y_hat_t2 = jnp.where(t2_can_decode, y_hat_t2_raw, y_hat_t1)
        tier2_mse = jnp.mean((x_t - y_hat_t2) ** 2)

        tier25_mse = jnp.asarray(0.0, dtype=jnp.float32)
        y_hat_t25 = y_hat_t1
        if use_pk and pk_res is not None:
            y_hat_t25_raw, _ = decode_pbn_memory_latent(
                model, hier_state.obs_readout, pk_res.value, levels, config,
                base_skips=prev_skips, top_td=prev_top_td,
            )
            y_hat_t25 = jnp.where(t2_can_decode, y_hat_t25_raw, y_hat_t1)
            tier25_mse = jnp.mean((x_t - y_hat_t25) ** 2)

        # 5. Evaluate Tier-3 (W-MCAHN) using lower-tier residual surprise
        t2_active_ready = jnp.asarray(config.enable_titans_hope) & t2_res.ready & t2_can_decode
        t25_active_ready = t25_ready & t2_can_decode
        best_lower_mse = jnp.minimum(
            tier1_mse,
            jnp.where(t2_active_ready, tier2_mse, tier1_mse),
        )
        best_lower_mse = jnp.minimum(
            best_lower_mse,
            jnp.where(t25_active_ready, tier25_mse, best_lower_mse),
        )
        wm_surp, surprise_z, is_surprising = _update_online_surprise(
            wm_state, best_lower_mse, config.wmcahn_config
        )
        if update_memory:
            wm_state = jax.tree_util.tree_map(lambda a, b: jnp.where(has_prev, a, b), wm_surp, wm_state)

        if wm_state.obs_vals.shape[1] > 0:
            y_hat_t3 = jnp.reshape(
                jnp.matmul(t3_res.attn, wm_state.obs_vals, precision=_HI), obs_shape
            )
        else:
            y_hat_t3_raw, _ = decode_pbn_memory_latent(
                model, hier_state.obs_readout, t3_res.value, levels, config,
                base_skips=prev_skips, top_td=prev_top_td,
            )
            y_hat_t3 = jnp.where(t2_can_decode, y_hat_t3_raw, y_hat_t1)
        tier3_mse = jnp.mean((x_t - y_hat_t3) ** 2)

        # 6. Strictly causal confidence- & online-trust-arbitrated prediction routing
        t2_beats_t1 = (
            t2_active_ready
            & has_prev
            & (hier_state.tier2_err_ewma < hier_state.tier1_err_ewma * 0.98)
        )
        t25_beats_t1 = (
            t25_active_ready
            & has_prev
            & (hier_state.tier25_err_ewma < hier_state.tier1_err_ewma * 0.98)
            & ((~t2_beats_t1) | (hier_state.tier25_err_ewma < hier_state.tier2_err_ewma))
        )
        use_t3 = t3_hit & t3_prior_trusted
        use_t25 = (~use_t3) & t25_beats_t1
        use_t2 = (~use_t3) & (~use_t25) & t2_beats_t1

        active_tier = jnp.where(
            use_t3,
            jnp.asarray(2, dtype=jnp.int32),
            jnp.where(
                use_t25,
                jnp.asarray(3, dtype=jnp.int32),
                jnp.where(use_t2, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
            ),
        )
        y_hat_combined = jnp.where(
            use_t3,
            y_hat_t3,
            jnp.where(use_t25, y_hat_t25, jnp.where(use_t2, y_hat_t2, y_hat_t1)),
        )
        combined_mse = jnp.where(
            use_t3,
            tier3_mse,
            jnp.where(use_t25, tier25_mse, jnp.where(use_t2, tier2_mse, tier1_mse)),
        )

        # 6b. Optional Layer-Stratified Hierarchical Novelty & ART Vigilance Guard
        next_strat = hier_state.stratified_novelty
        vigilance_scale = jnp.asarray(1.0, dtype=jnp.float32)
        if update_memory and config.enable_stratified_novelty and hier_state.stratified_novelty is not None:
            names = model.config.names
            e_low = pbn_metrics.get(f"{names[0]}/prior", tier1_mse)
            e_high = pbn_metrics.get(f"{names[-1]}/prior", e_low)
            e_mid = pbn_metrics.get(f"{names[len(names) // 2]}/prior", 0.5 * (e_low + e_high))
            strat_upd, strat_res = update_stratified_novelty(
                hier_state.stratified_novelty, e_low, e_mid, e_high, config.stratified_novelty_config
            )
            next_strat = jax.tree_util.tree_map(
                lambda a, b: jnp.where(has_prev, a, b), strat_upd, hier_state.stratified_novelty
            )
            vigilance_scale = jnp.where(
                has_prev, strat_res.plasticity_scale, jnp.asarray(1.0, dtype=jnp.float32)
            )
            # Blend Tier-1 parameter update by ART vigilance plasticity scale
            model_next = jax.tree_util.tree_map(
                lambda new_w, old_w: old_w + vigilance_scale * (new_w - old_w)
                if eqx.is_inexact_array(new_w)
                else new_w,
                model_cand,
                model,
            )
            opt_state_next = opt_state_cand
        else:
            model_next = model_cand
            opt_state_next = opt_state_cand

        # 6c. Optional Tier-1 Slow-EMA Semantic Anchor & Synaptic Importance Protection
        next_anchor = hier_state.continual_anchor
        if (
            config.enable_continual_anchor
            and hier_state.continual_anchor is not None
            and tick_fn is not None
            and opt_state is not None
        ):
            model_next, next_anchor = apply_pbn_continual_anchor(
                model_next,
                model,
                hier_state.continual_anchor,
                config.continual_anchor_config,
                has_update=has_prev,
            )

        # 6d. Optional Closed-Loop CLS Keyframe / Top-Down Generative Replay into Tier-1 PBN
        next_rep_buf = hier_state.replay_buffer
        next_prev_top_lat = hier_state.prev_top_latent
        tier1_replay_loss = jnp.asarray(0.0, dtype=jnp.float32)
        if config.enable_tier1_replay and hier_state.replay_buffer is not None:
            curr_top_lat = jax.lax.stop_gradient(out_curr.posteriors[-1])
            next_prev_top_lat = curr_top_lat
            rep_cfg = config.replay_config
            if rep_cfg.mode == "generative_latent":
                prev_item = hier_state.prev_top_latent
                curr_item = curr_top_lat
            else:
                prev_item = hier_state.tick_state.prev_x
                curr_item = x_t
            rep_prio = 1.0 + jax.nn.relu(surprise_z - float(rep_cfg.novelty_write_z))
            if update_memory:
                next_rep_buf = write_pbn_replay_buffer(
                    hier_state.replay_buffer,
                    prev_item,
                    curr_item,
                    control=u_trans,
                    intero=intero_target,
                    priority=rep_prio,
                    should_write=has_prev,
                    key=k_t1buf,
                )
            if (
                update_memory
                and tick_fn is not None
                and opt_state is not None
                and param_optim is not None
                and rep_cfg.replay_every > 0
            ):
                step_num_t1 = hier_state.steps + jnp.asarray(1, dtype=jnp.int32)
                do_t1_replay = has_prev & ((step_num_t1 % int(rep_cfg.replay_every)) == 0)
                model_next, opt_state_next, tier1_replay_loss = jax.lax.cond(
                    do_t1_replay,
                    lambda args: pbn_replay_consolidation_step(
                        args[0],
                        args[1],
                        args[2],
                        param_optim,
                        rep_cfg,
                        anchor=args[3],
                        key=k_t1rep,
                    ),
                    lambda args: (args[0], args[1], jnp.asarray(0.0, dtype=jnp.float32)),
                    (model_next, opt_state_next, next_rep_buf, next_anchor),
                )

        # 7. Extract current PBN context z_t + pre-step recurrent context h_{t-1}
        #    (`tick_state_next.pbn_state` is state_mid, i.e., pure prior history before x_t,
        #    giving maximum de-aliasing on `A->B->C->B->D` since z_t already carries x_t + h_t).
        z_curr = jax.lax.stop_gradient(pack_pbn_context(out_curr, model_next, levels, config))
        h_curr = jax.lax.stop_gradient(pack_pbn_memory_state(tick_state_next.pbn_state, levels, config))
        readout_next = (
            update_pbn_obs_readout(hier_state.obs_readout, z_curr, x_t, config)
            if update_memory
            else hier_state.obs_readout
        )

        # Latent-space prediction errors (used for causal trust-gating on high-D tasks too!)
        z_t1_lat_mse = jnp.mean((z_curr - hier_state.prev_z) ** 2)
        z_t2_lat_mse = jnp.mean((z_curr - t2_res.value) ** 2)
        z_t25_lat_mse = (
            jnp.mean((z_curr - pk_res.value) ** 2)
            if (use_pk and pk_res is not None)
            else jnp.asarray(1.0, dtype=jnp.float32)
        )
        z_t3_lat_mse = jnp.mean((z_curr - t3_res.value) ** 2)

        # 8. Update Tier-2 (Titans/HOPE CMS) online with surprise signal
        surp_sig = jax.nn.sigmoid(surprise_z - 1.0)
        if update_memory and config.enable_titans_hope:
            titans_next, t2_lat_mse = update_titans_hope_memory(
                hier_state.titans,
                mem_key_prev,
                z_curr,
                config.titans_config,
                surprise_gate=surp_sig,
                should_update=has_prev,
            )
        else:
            titans_next = hier_state.titans
            t2_lat_mse = jnp.asarray(0.0, dtype=jnp.float32)

        # 8b. Update optional Tier-2.5 Product-Key Sparse Semantic Memory+
        next_pk = hier_state.product_key
        t25_lat_mse = jnp.asarray(0.0, dtype=jnp.float32)
        if update_memory and use_pk:
            next_pk, t25_lat_mse = update_product_key_memory(
                hier_state.product_key,
                mem_key_prev,
                z_curr,
                config.product_key_config,
                surprise_gate=surp_sig,
                should_update=has_prev,
            )

        # 9. Update Tier-3 (W-MCAHN + optional DP-PAM + CLS replay into Tier 2)
        use_dp_pam = config.enable_dp_pam and (hier_state.dp_pam is not None) and config.enable_wmcahn
        next_dp_pam = hier_state.dp_pam
        dp_allocated = jnp.asarray(False)
        pam_replay_loss = jnp.asarray(0.0, dtype=jnp.float32)
        obs_key_anchor = jnp.reshape(hier_state.tick_state.prev_x, (-1,)) if config.cache_obs_anchors else None
        obs_val_anchor = x_flat if config.cache_obs_anchors else None

        if update_memory and config.enable_wmcahn:
            t3_improved = t3_hit & (tier3_mse < best_lower_mse * 0.98)
            t3_mismatch = t3_hit & (tier3_mse > best_lower_mse * 1.05)
            wm_state = reconsolidate_whitened_sequence_memory(
                wm_state,
                t3_res.top_idx,
                t3_improved,
                config.wmcahn_config,
                penalize=t3_mismatch,
            )
            write_gate = has_prev
            if config.wmcahn_config.surprise_gated_writes:
                write_gate = write_gate & is_surprising
            if use_dp_pam:
                wm_state, dp_budget_next, dp_slot, dp_allocated = dp_novelty_write_whitened_sequence_memory(
                    wm_state,
                    hier_state.dp_pam.dp_budget,
                    mem_key_prev,
                    z_curr,
                    best_lower_mse,
                    config.wmcahn_config,
                    config.dp_config,
                    should_write=write_gate,
                    obs_key=obs_key_anchor,
                    obs_val=obs_val_anchor,
                )
                wm_state = decay_whitened_sequence_memory(wm_state, config.wmcahn_config)
                slot_act = jnp.where(
                    write_gate,
                    jax.nn.one_hot(dp_slot, wm_state.keys.shape[0], dtype=jnp.float32),
                    t3_res.attn,
                )
                pam_next = update_pam_cooccurrence(
                    hier_state.dp_pam.pam,
                    slot_act,
                    wm_state.valid,
                    config.pam_config,
                    salience=1.0 + surp_sig,
                    reset_trace=~has_prev,
                )
                if config.enable_titans_hope and config.pam_replay_every > 0 and config.pam_replay_pairs > 0:
                    step_num = hier_state.steps + jnp.asarray(1, dtype=jnp.int32)
                    do_replay = (
                        has_prev
                        & ((step_num % int(config.pam_replay_every)) == 0)
                        & (surp_sig < 0.5)
                        & (jnp.sum(wm_state.valid.astype(jnp.int32)) >= 2)
                    )
                    titans_next, pam_replay_loss = jax.lax.cond(
                        do_replay,
                        lambda args: replay_pam_to_titans_hope(
                            args[0],
                            args[1],
                            args[2],
                            config.titans_config,
                            config.pam_config,
                            key=k_rep,
                            n_pairs=int(config.pam_replay_pairs),
                        ),
                        lambda args: (args[2], jnp.asarray(0.0, dtype=jnp.float32)),
                        (wm_state, pam_next, titans_next),
                    )
                next_dp_pam = DpPamBundle(dp_budget=dp_budget_next, pam=pam_next)
            else:
                wm_state = write_whitened_sequence_memory(
                    wm_state,
                    mem_key_prev,
                    z_curr,
                    best_lower_mse,
                    config.wmcahn_config,
                    should_write=write_gate,
                    obs_key=obs_key_anchor,
                    obs_val=obs_val_anchor,
                )
                wm_state = decay_whitened_sequence_memory(wm_state, config.wmcahn_config)

        # 10. Update causal trust-arbitration EWMAs (sensory & latent)
        if update_memory:
            d_ewma = jnp.asarray(float(config.tier_ewma_decay), dtype=jnp.float32)
            t1_ewma_next = jnp.where(
                has_prev,
                (1.0 - d_ewma) * hier_state.tier1_err_ewma + d_ewma * tier1_mse,
                hier_state.tier1_err_ewma,
            )
            t2_ewma_next = jnp.where(
                has_prev & t2_active_ready,
                (1.0 - d_ewma) * hier_state.tier2_err_ewma + d_ewma * tier2_mse,
                hier_state.tier2_err_ewma,
            )
            t25_ewma_next = jnp.where(
                has_prev & t25_active_ready,
                (1.0 - d_ewma) * hier_state.tier25_err_ewma + d_ewma * tier25_mse,
                hier_state.tier25_err_ewma,
            )
            t3_hit_ewma_next = jnp.where(
                t3_hit,
                (1.0 - d_ewma) * hier_state.tier3_hit_err_ewma + d_ewma * tier3_mse,
                hier_state.tier3_hit_err_ewma,
            )
            t1_on_t3_ewma_next = jnp.where(
                t3_hit,
                (1.0 - d_ewma) * hier_state.tier1_on_t3_err_ewma + d_ewma * tier1_mse,
                hier_state.tier1_on_t3_err_ewma,
            )
            t3_hits_next = hier_state.tier3_hit_count + t3_hit.astype(jnp.int32)
            t1_lat_ewma_next = jnp.where(
                has_prev,
                (1.0 - d_ewma) * hier_state.tier1_lat_err_ewma + d_ewma * z_t1_lat_mse,
                hier_state.tier1_lat_err_ewma,
            )
            t2_lat_ewma_next = jnp.where(
                has_prev & jnp.asarray(config.enable_titans_hope) & t2_res.ready,
                (1.0 - d_ewma) * hier_state.tier2_lat_err_ewma + d_ewma * z_t2_lat_mse,
                hier_state.tier2_lat_err_ewma,
            )
            t25_lat_ewma_next = jnp.where(
                has_prev & t25_ready,
                (1.0 - d_ewma) * hier_state.tier25_lat_err_ewma + d_ewma * z_t25_lat_mse,
                hier_state.tier25_lat_err_ewma,
            )
            t3_lat_ewma_next = jnp.where(
                t3_hit,
                (1.0 - d_ewma) * hier_state.tier3_lat_err_ewma + d_ewma * z_t3_lat_mse,
                hier_state.tier3_lat_err_ewma,
            )
        else:
            t1_ewma_next = hier_state.tier1_err_ewma
            t2_ewma_next = hier_state.tier2_err_ewma
            t25_ewma_next = hier_state.tier25_err_ewma
            t3_hit_ewma_next = hier_state.tier3_hit_err_ewma
            t1_on_t3_ewma_next = hier_state.tier1_on_t3_err_ewma
            t3_hits_next = hier_state.tier3_hit_count
            t1_lat_ewma_next = hier_state.tier1_lat_err_ewma
            t2_lat_ewma_next = hier_state.tier2_lat_err_ewma
            t25_lat_ewma_next = hier_state.tier25_lat_err_ewma
            t3_lat_ewma_next = hier_state.tier3_lat_err_ewma

        # 11. Pre-query updated memories for next step (trust-gated cached priors for inspection)
        if config.prequery_next_priors:
            mem_key_curr = build_pbn_memory_key(
                z_curr, u_curr, model_next, config, h_vec=h_curr
            )
            next_t2 = query_titans_hope_memory(titans_next, mem_key_curr, config.titans_config)
            next_t3 = query_whitened_sequence_memory(wm_state, mem_key_curr, config.wmcahn_config, key=k_t3)
            next_pk_res = (
                query_product_key_memory(next_pk, mem_key_curr, config.product_key_config)
                if (use_pk and next_pk is not None)
                else None
            )
            next_t3_hit = jnp.asarray(config.enable_wmcahn) & next_t3.hit
            next_t2_ready = jnp.asarray(config.enable_titans_hope) & next_t2.ready
            next_t25_ready = (
                jnp.asarray(use_pk) & (next_pk.steps >= jnp.asarray(2, dtype=jnp.int32))
                if (use_pk and next_pk is not None)
                else jnp.asarray(False)
            )

            blend_max = float(config.memory_blend if config.memory_blend is not None else 0.5)
            sim_th = float(config.wmcahn_config.similarity_threshold or 0.75)
            next_t3_conf = jnp.clip((next_t3.confidence - sim_th) / max(1.0 - sim_th, 1e-4), 0.0, 1.0)
            next_t3_trusted = (
                (t3_hits_next < jnp.asarray(2, dtype=jnp.int32))
                | (t3_hit_ewma_next <= t1_on_t3_ewma_next * 1.05)
                | (next_t3.confidence >= jnp.asarray(config.tier3_override_similarity, dtype=jnp.float32))
            )
            next_t3_tr_ratio = jnp.where(
                t3_hits_next < jnp.asarray(2, dtype=jnp.int32),
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.clip((t1_on_t3_ewma_next + 1e-6) / (t3_hit_ewma_next + 1e-6), 0.0, 1.0),
            )
            next_use_t3 = next_t3_hit & (next_t3_trusted if config.adaptive_tier3_trust else jnp.asarray(True))
            next_use_t25 = (~next_use_t3) & next_t25_ready & (t25_lat_ewma_next <= t1_lat_ewma_next * 1.05)
            next_use_t2 = (~next_use_t3) & (~next_use_t25) & next_t2_ready & (t2_lat_ewma_next <= t1_lat_ewma_next * 1.05)
            next_blend = jnp.where(
                next_use_t3,
                blend_max * next_t3_tr_ratio * (0.35 + 0.65 * next_t3_conf),
                jnp.where(next_use_t25 | next_use_t2, 0.5 * blend_max, jnp.asarray(0.0, dtype=jnp.float32)),
            )
            next_z_prior = jnp.where(
                next_use_t3,
                next_t3.value,
                jnp.where(next_use_t25, next_pk_res.value if next_pk_res is not None else next_t2.value, next_t2.value),
            )
            next_mem_priors = unpack_pbn_context(next_z_prior, model_next, levels, next_blend, config)
        else:
            next_mem_priors = hier_state.next_memory_priors

        hier_state_next = PbnMemoryHierarchyState(
            tick_state=tick_state_next,
            titans=titans_next,
            wmcahn=wm_state,
            obs_readout=readout_next,
            prev_z=z_curr,
            prev_h=h_curr,
            prev_pred_x=jax.lax.stop_gradient(out_curr.decoder_outputs[0]),
            next_memory_priors=next_mem_priors,
            tier1_err_ewma=t1_ewma_next,
            tier2_err_ewma=t2_ewma_next,
            tier25_err_ewma=t25_ewma_next,
            tier3_hit_err_ewma=t3_hit_ewma_next,
            tier1_on_t3_err_ewma=t1_on_t3_ewma_next,
            tier3_hit_count=t3_hits_next,
            tier2_lat_err_ewma=t2_lat_ewma_next,
            tier25_lat_err_ewma=t25_lat_ewma_next,
            tier3_lat_err_ewma=t3_lat_ewma_next,
            tier1_lat_err_ewma=t1_lat_ewma_next,
            steps=hier_state.steps + jnp.asarray(1, dtype=jnp.int32),
            dp_pam=next_dp_pam,
            product_key=next_pk,
            stratified_novelty=next_strat,
            continual_anchor=next_anchor,
            replay_buffer=next_rep_buf,
            prev_top_latent=next_prev_top_lat,
        )

        # Optional automatic periodic drift refresh of Tier-3 W-MCAHN anchors
        if (
            update_memory
            and config.auto_refresh_every > 0
            and config.enable_wmcahn
            and config.cache_obs_anchors
            and tick_fn is not None
            and opt_state is not None
        ):
            do_refresh = (
                (hier_state_next.steps > 0)
                & ((hier_state_next.steps % int(config.auto_refresh_every)) == 0)
                & (jnp.sum(hier_state_next.wmcahn.valid.astype(jnp.int32)) >= 1)
            )
            hier_state_next = jax.lax.cond(
                do_refresh,
                lambda h_: refresh_pbn_memory_hierarchy(model_next, h_, levels, config),
                lambda h_: h_,
                hier_state_next,
            )

        metrics: Dict[str, Array] = {
            **pbn_metrics,
            "tier1_mse": tier1_mse,
            "tier2_mse": tier2_mse,
            "tier25_mse": tier25_mse,
            "tier3_mse": tier3_mse,
            "combined_mse": combined_mse,
            "active_tier": active_tier,
            "tier3_hit": t3_hit.astype(jnp.float32),
            "tier3_confidence": t3_res.confidence,
            "tier3_trust": t3_trust_ratio,
            "tier3_valid_slots": jnp.sum(wm_state.valid.astype(jnp.float32)),
            "tier2_lat_mse": t2_lat_mse,
            "tier25_lat_mse": t25_lat_mse,
            "surprise_z": surprise_z,
            "vigilance_scale": vigilance_scale,
            "dp_allocated": dp_allocated.astype(jnp.float32),
            "pam_replay_loss": pam_replay_loss,
            "tier1_replay_loss": tier1_replay_loss,
            "y_hat_combined": y_hat_combined,
            "y_hat_after": jax.lax.stop_gradient(out_curr.decoder_outputs[0]),
        }
        if next_dp_pam is not None:
            metrics["dp_active_budget"] = next_dp_pam.dp_budget.current_budget
        return (
            model_next,
            opt_state_next,
            hier_state_next,
            metrics,
            out_curr if return_outputs else None,
        )

    return step


# --------------------------------------------------------------------------- #
# Plug-'n-Play System Builder & Full Checkpointing
# --------------------------------------------------------------------------- #

def _json_safe(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    return obj


def _reconstruct_pbn_hierarchy_config(raw: Mapping[str, Any]) -> PbnMemoryHierarchyConfig:
    top = dict(raw)
    t_raw = dict(top["titans_config"])
    t_raw["chunk_periods"] = tuple(int(c) for c in t_raw["chunk_periods"])
    top["titans_config"] = TitansHopeConfig(**t_raw)
    top["wmcahn_config"] = WhitenedSequenceMemoryConfig(**dict(top["wmcahn_config"]))
    sub_cls = {
        "dp_config": DpBudgetConfig,
        "pam_config": PamAssociativeConfig,
        "product_key_config": ProductKeyMemoryConfig,
        "stratified_novelty_config": StratifiedNoveltyConfig,
        "continual_anchor_config": PbnContinualAnchorConfig,
        "replay_config": PbnReplayConfig,
    }
    for k, cls in sub_cls.items():
        if k in top and top[k] is not None and isinstance(top[k], Mapping):
            top[k] = cls(**dict(top[k]))
    return PbnMemoryHierarchyConfig(**top)


def build_pbn_system(
    in_dim_or_shape: Union[int, Tuple[int, ...]],
    *,
    widths: Optional[Sequence[int]] = None,
    stage_shapes: Optional[Sequence[Union[int, Tuple[int, ...]]]] = None,
    n_levels: int = 3,
    variant: str = "online_local",
    sigreg_mode: str = "ema",
    sigreg_weight: float = 0.1,
    memory_kind: str = "dpc_cgc",
    mem_dim: Optional[int] = None,
    memory_options: Optional[Mapping[str, Any]] = None,
    action_dim: int = 0,
    intero_dim: int = 0,
    enable_precision: bool = False,
    precision_granularity: str = "auto",
    conv_decoder_kind: str = "conv_upsample",
    coord_conv: bool = False,
    pool_mode: str = "gap",
    enable_eligibility_traces: bool = True,
    highway_alpha: Optional[float] = None,
    highway_grid_size: Optional[int] = None,
    max_horizon: float = 32.0,
    dropout_rate: float = 0.05,
    learning_rate: float = 3e-3,
    param_optim: Optional[optax.GradientTransformation] = None,
    enable_titans_hope: Optional[bool] = None,
    enable_wmcahn: Optional[bool] = None,
    enable_dp_pam: Optional[bool] = None,
    enable_product_key: Optional[bool] = None,
    enable_stratified_novelty: Optional[bool] = None,
    enable_continual_anchor: Optional[bool] = None,
    enable_tier1_replay: Optional[bool] = None,
    memory_scope: Optional[str] = None,
    decode_mode: Optional[str] = None,
    auto_refresh_every: Optional[int] = None,
    prior_merge: Optional[str] = None,
    hier_config: Optional[PbnMemoryHierarchyConfig] = None,
    latent_levels: Optional[Union[str, Sequence[int]]] = None,
    config_kwargs: Optional[Mapping[str, Any]] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnSystem:
    """One-call plug-'n-play builder for an online 3-tier `PredictiveBrainNetwork` system.

    Automatically derives level widths, memory dimensions, DPC modulation rank,
    log-spaced memory timescales, Online SIGReg slices/EMA rate, and Tier-2/Tier-3
    memory hyperparameters analytically from `in_dim_or_shape`, `action_dim`, and
    `max_horizon`.
    """
    from pc_nox.utils.pbn_specs import make_agentic_pbn_config

    k_model, k_hier = jr.split(key)
    cfg = make_agentic_pbn_config(
        in_dim_or_shape,
        widths=widths,
        stage_shapes=stage_shapes,
        n_levels=n_levels,
        variant=variant,
        sigreg_mode=sigreg_mode,
        sigreg_weight=sigreg_weight,
        memory_kind=memory_kind,
        mem_dim=mem_dim,
        memory_options=memory_options,
        action_dim=action_dim,
        intero_dim=intero_dim,
        enable_precision=enable_precision,
        precision_granularity=precision_granularity,
        prior_merge=prior_merge,
        conv_decoder_kind=conv_decoder_kind,
        coord_conv=coord_conv,
        pool_mode=pool_mode,
        enable_eligibility_traces=enable_eligibility_traces,
        highway_alpha=highway_alpha,
        highway_grid_size=highway_grid_size,
        max_horizon=max_horizon,
        dropout_rate=dropout_rate,
        config_kwargs=config_kwargs,
    )
    model = PredictiveBrainNetwork(cfg, key=k_model)
    optim = (
        optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(float(learning_rate), weight_decay=1e-5))
        if param_optim is None
        else param_optim
    )
    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    base_hcfg = PbnMemoryHierarchyConfig() if hier_config is None else hier_config
    eff_titans = base_hcfg.enable_titans_hope if enable_titans_hope is None else bool(enable_titans_hope)
    eff_wmcahn = base_hcfg.enable_wmcahn if enable_wmcahn is None else bool(enable_wmcahn)
    eff_dp_pam = (base_hcfg.enable_dp_pam if enable_dp_pam is None else bool(enable_dp_pam)) and eff_wmcahn
    eff_pk = base_hcfg.enable_product_key if enable_product_key is None else bool(enable_product_key)
    eff_strat = (
        base_hcfg.enable_stratified_novelty
        if enable_stratified_novelty is None
        else bool(enable_stratified_novelty)
    )
    eff_anchor = (
        base_hcfg.enable_continual_anchor
        if enable_continual_anchor is None
        else bool(enable_continual_anchor)
    )
    eff_replay = (
        base_hcfg.enable_tier1_replay
        if enable_tier1_replay is None
        else bool(enable_tier1_replay)
    )
    base_hcfg = replace(
        base_hcfg,
        enable_titans_hope=eff_titans,
        enable_wmcahn=eff_wmcahn,
        enable_dp_pam=eff_dp_pam,
        enable_product_key=eff_pk,
        enable_stratified_novelty=eff_strat,
        enable_continual_anchor=eff_anchor,
        enable_tier1_replay=eff_replay,
        memory_scope=base_hcfg.memory_scope if memory_scope is None else str(memory_scope),
        decode_mode=base_hcfg.decode_mode if decode_mode is None else str(decode_mode),
        auto_refresh_every=(
            base_hcfg.auto_refresh_every if auto_refresh_every is None else int(auto_refresh_every)
        ),
        timescale_hint=float(max_horizon),
    )
    resolved_lat_lvls = (
        resolve_pbn_planning_levels(model, latent_levels, memory_scope=base_hcfg.memory_scope)
        if latent_levels is not None
        else None
    )
    hier_state, levels, resolved_hcfg = init_pbn_memory_hierarchy(
        model, latent_levels=resolved_lat_lvls, config=base_hcfg, key=k_hier
    )
    step_fn = make_pbn_hierarchy_step(optim, levels, resolved_hcfg)
    meta = {
        "in_shape": list(cfg.input_shape),
        "n_levels": int(cfg.n_levels),
        "action_dim": int(cfg.action_dim),
        "intero_dim": int(cfg.intero_dim),
        "memory_kind": memory_kind,
        "enable_precision": bool(cfg.enable_precision),
        "enable_eligibility_traces": bool(cfg.enable_eligibility_traces),
        "highway_alpha": float(cfg.highway_alpha),
        "latent_levels": list(levels),
        "latent_dim": int(pbn_context_dim(model, levels, resolved_hcfg)),
        "memory_hierarchy": _json_safe(asdict(resolved_hcfg)),
    }
    return PbnSystem(
        model=model,
        param_optim=optim,
        opt_state=opt_state,
        hier_state=hier_state,
        step_fn=step_fn,
        latent_levels=levels,
        hier_config=resolved_hcfg,
        metadata=meta,
    )


def save_pbn_system_checkpoint(
    model: PredictiveBrainNetwork,
    hier_state: PbnMemoryHierarchyState,
    latent_levels: Sequence[int],
    hier_config: PbnMemoryHierarchyConfig,
    *,
    path: Optional[Union[str, Path]] = None,
    root: Optional[Union[str, Path]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    opt_state: Any = None,
) -> Path:
    """Save a complete 3-tier PBN checkpoint (model + opt_state + hierarchy state + JSON metadata)."""
    levels = tuple(int(i) for i in latent_levels)
    merged_meta = {
        "latent_levels": list(levels),
        "memory_hierarchy": _json_safe(asdict(hier_config)),
        **(dict(metadata) if metadata else {}),
    }
    ckpt_dir = model.save_checkpoint(
        path=path,
        root=root,
        metadata=merged_meta,
        opt_state=opt_state,
        activities=hier_state.tick_state.pbn_state,
    )
    hier_meta = {
        "latent_levels": list(levels),
        "config": _json_safe(asdict(hier_config)),
    }
    (ckpt_dir / "pbn_memory_hierarchy.json").write_text(json.dumps(hier_meta, indent=4))
    eqx.tree_serialise_leaves(ckpt_dir / "pbn_memory_hierarchy.eqx", hier_state)
    return ckpt_dir


def load_pbn_system_checkpoint(
    path: Union[str, Path],
    *,
    optim: Optional[optax.GradientTransformation] = None,
    key: Optional[PRNGKeyArray] = None,
) -> LoadedPbnSystemCheckpoint:
    """Restore a complete 3-tier PBN checkpoint saved by `save_pbn_system_checkpoint`."""
    ckpt_dir = Path(path)
    loaded = PredictiveBrainNetwork.load_checkpoint(ckpt_dir, key=key, optim=optim)
    hier_json = json.loads((ckpt_dir / "pbn_memory_hierarchy.json").read_text())
    levels = tuple(int(i) for i in hier_json["latent_levels"])
    hcfg = _reconstruct_pbn_hierarchy_config(hier_json["config"])

    init_key = jr.PRNGKey(0) if key is None else key
    skeleton, _, resolved_hcfg = init_pbn_memory_hierarchy(
        loaded.model, latent_levels=levels, config=hcfg, key=init_key
    )
    hier_state = eqx.tree_deserialise_leaves(ckpt_dir / "pbn_memory_hierarchy.eqx", skeleton)
    return LoadedPbnSystemCheckpoint(
        model=loaded.model,
        hier_state=hier_state,
        latent_levels=levels,
        hier_config=resolved_hcfg,
        metadata=loaded.metadata,
        opt_state=loaded.opt_state,
    )
