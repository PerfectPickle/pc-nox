r"""memory/hierarchy.py

Unified 3-Tier Memory Hierarchy & Plug-'n-Play Temporal System for `pc-nox`
(`GraphModel`).

Integrates the full Complementary Learning Systems + Nested Learning memory
hierarchy into a single zero-boilerplate online interface with shape-aware
automatic defaults, native tPC-E eligibility traces, optional multi-horizon
forecasting, and full checkpointing support:

1. **Tier 1 — Slow Neocortex (`tPC-H` + Single Global Orthogonal `DpcModulatorNode`):**
   Learns smooth, noise-robust, compositionally generalising dynamics online
   via local Predictive Coding + multi-timescale eligibility traces
   (`trace_mode="accumulate"`, supporting both `leaky_top_layers` and
   hierarchical `fast_bottom_layers`).
2. **Tier 2 — Mid-Term Continuum Neural Memory (`TitansHopeMemoryState`):**
   Multi-frequency HOPE Continuum Memory System (CMS, e.g. periods `(1, 4, 16)`)
   with Titans surprise-momentum and adaptive forgetting — compresses recurring
   transitions into fixed-size parametric MLPs that generalise across novel
   similar queries while resisting catastrophic forgetting across task switches.
3. **Tier 3 — Fast 1-Shot Episodic Sequence Tape (Upgraded `WhitenedSequenceMemoryState`):**
   Whitened Modern Continuous Asymmetric Hopfield Network (W-MCAHN) with
   surprise-gated / residual-error-gated writes, branch-aware multimodal recall,
   automatic $\mathcal{O}(D \cdot r)$ Woodbury whitening for high-dimensional
   latents, and observation-anchor drift refresh.

Shape-Aware Automatic Defaults (when left as `None` / `"auto"`):
  - `mod_dim`: `clamp(min_width // 4, 4, 32)`
  - `mod_rank`: `clamp(min_width // 4, 4, 16)`
  - `n_infer_steps`: `max(15, num_hidden + 6)` (prevents upper-layer trace starvation)
  - `latent_nodes`: all hidden+control nodes for compact stacks ($\le 3$ layers), or
    `(top_control, mid_hidden, bottom_hidden)` for deep stacks ($> 3$ layers)
  - `TitansHopeConfig.hidden_dim`: `clamp(2 * latent_dim, 32, 256)`
  - `WhitenedSequenceMemoryConfig.whiten_mode`: `"sherman_morrison"` ($D \le 256$)
    or `"low_rank_diag"` ($D > 256$)
  - `WhitenedSequenceMemoryConfig.whiten_rank`: `min(D, clamp(D // 16, 8, 32))`
"""

import json
import math
from collections import deque
from dataclasses import asdict, dataclass, replace
from math import prod
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray, PyTree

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
from pc_nox.memory.episodic import context_dim, pack_context, unpack_context
from pc_nox.memory.exception_and_rnns import (
    PathVectorConfig,
    PathVectorPolicyState,
    RnnSuccessorConfig,
    WhitenedRnnSuccessorState,
    adaptive_horizon_gamma,
    init_path_vector_policy,
    init_rnn_successor,
    update_path_vector_policy,
    update_rnn_successor,
)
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
    _decode_latent_to_obs,
    _update_online_surprise,
    decay_whitened_sequence_memory,
    init_whitened_sequence_memory,
    query_whitened_sequence_memory,
    reconsolidate_whitened_sequence_memory,
    refresh_whitened_sequence_memory,
    resolve_wmcahn_config,
    write_whitened_sequence_memory,
)
from pc_nox.models.graph.adaptive_dpc import (
    SurpriseState,
    compute_surprise_gates,
    init_surprise_state,
    update_surprise_state,
)
from pc_nox.models.graph.config import NodeSpec
from pc_nox.models.graph.continual import (
    StratifiedNoveltyConfig,
    StratifiedNoveltyState,
    init_stratified_novelty,
    update_stratified_novelty,
)
from pc_nox.models.graph.discrete_aif import (
    ExpandingRegimeConfig,
    ExpandingRegimeState,
    MacroSRConfig,
    MacroSRState,
    RetryPomdpConfig,
    RetryPomdpState,
    auto_expanding_regime_config,
    auto_macro_sr_config,
    bmr_consolidate_regimes,
    init_expanding_regime,
    init_macro_sr,
    init_retry_pomdp,
    reset_retry_attempt,
    update_expanding_regime,
    update_macro_sr,
)
from pc_nox.models.graph.future_runners import _future_loss_one
from pc_nox.models.graph.hybrid_rslds import (
    OnlineHybridRsldsConfig,
    OnlineHybridRsldsState,
    init_online_hybrid_rslds,
    update_online_hybrid_rslds,
)
from pc_nox.models.graph.model import EligibilityTraces, GraphModel, States
from pc_nox.models.graph.object_slots import (
    ObjectIdentityConfig,
    ObjectIdentityState,
    ObjectSlotConfig,
    ObjectSlotState,
    RelationalRuleConfig,
    RelationalRuleState,
    auto_object_identity_config,
    auto_object_slot_config,
    extract_slot_local_relations,
    infer_and_update_object_identities,
    init_object_identities,
    init_object_slots,
    init_relational_rules,
    select_default_object_slot_node,
    spatial_map_to_tokens,
    update_object_slots,
    update_relational_rules,
)
from pc_nox.models.graph.optim_utils import grouped_optimiser
from pc_nox.utils.node_specs import (
    add_action_modulator,
    add_dpc_modulator,
    add_highways,
    add_interoceptive_node,
    add_k_bases,
    add_precision_modulator,
    auto_mod_dim,
    auto_mod_rank,
    auto_n_infer_steps,
    make_config,
    make_tpch_conv_specs,
    make_tpch_specs,
    replace_specs,
)


# --------------------------------------------------------------------------- #
# Analytically Derived Plug-'n-Play Calibration Rules (Zero JIT Cost)
# --------------------------------------------------------------------------- #

def auto_obs_precision(
    obs_dim: int,
    parent_dim: int,
    *,
    base_td_precision: float = 1.0,
    max_precision: float = 12.0,
) -> float:
    """Dimensional stiffness balance between sensory `obs` likelihood and parent latent prior.

    When $D_{\\text{obs}} \\ll D_{\\text{parent}}$ (e.g. 4-D CartPole kinematics under a 32-D
    hidden layer), unit precision shrinks observations toward the latent prior by
    $D_{\\text{parent}} / D_{\\text{obs}}$. Scaling $\\pi_{\\text{obs}} = \\pi_0 \\cdot
    \\operatorname{clip}(D_{\\text{parent}} / D_{\\text{obs}}, 1, 12)$ balances total Fisher
    stiffness while leaving high-dimensional/visual sensors untouched ($1.0\\times$).
    """
    ratio = float(max(int(parent_dim), 1)) / float(max(int(obs_dim), 1))
    return float(base_td_precision) * float(min(max_precision, max(1.0, ratio)))


def auto_intero_precision(
    intero_dim: int,
    obs_dim: int,
    obs_precision: float,
    parent_dim: int,
) -> float:
    """Calibrate low-dimensional interoceptive tail precision against parent & exteroceptive stiffness.

    Prevents a 1–3-D interoceptive signal from being drowned out by high-dimensional
    exteroceptive sensors (e.g. 2,352 visual pixels) without overpowering low-D kinematics.
    """
    d_i = float(max(int(intero_dim), 1))
    raw = (0.25 * float(max(int(parent_dim), 1)) + 0.02 * float(obs_precision) * float(max(int(obs_dim), 1))) / d_i
    return float(min(30.0, max(2.0, raw)))


def auto_memory_prior_precision(
    obs_dim: int,
    obs_precision: float,
    mem_dim: int,
    *,
    target_ratio: float = 1.0,
    min_precision: float = 0.2,
    max_precision: float = 2.0,
) -> float:
    """Cap external Tier-2/Tier-3 memory prior stiffness relative to live sensory stiffness.

    Ensures $\\pi_{\\text{mem}} D_{\\text{mem}} \\lesssim \\text{target\\_ratio} \\cdot
    \\pi_{\\text{obs}} D_{\\text{obs}}$ so memory assists settling without blinding low-D
    kinematic observations.
    """
    raw = float(target_ratio) * (float(obs_precision) * float(max(int(obs_dim), 1))) / float(max(int(mem_dim), 1))
    return float(min(max_precision, max(min_precision, raw)))


def auto_action_key_scale(latent_dim: int, action_dim: int) -> float:
    """Match action-suffix norm to latent state norm during early whitener warmup."""
    if int(action_dim) <= 0:
        return 1.0
    raw = 0.35 * math.sqrt(float(max(int(latent_dim), 1)) / float(max(int(action_dim), 1)))
    return float(min(2.5, max(0.5, raw)))


@dataclass(frozen=True)
class MemoryHierarchyConfig:
    """Static, hashable configuration for the unified 3-tier memory hierarchy."""
    enable_titans_hope: bool = True
    enable_wmcahn: bool = True
    titans_config: TitansHopeConfig = TitansHopeConfig()
    wmcahn_config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(
        capacity=512,
        beta=25.0,
        similarity="whitened_cosine",
        whiten_mode="auto",
        whiten_rank=None,
        whiten_ridge=1e-2,
        recall_mode="branch_aware",
        branch_entropy_threshold=0.5,
        similarity_threshold=None,
        dedup_threshold=0.97,
        min_write_surprise=0.05,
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
    auto_low_rank_dim_threshold: int = 256
    auto_calibrate_memory_priors: bool = True
    adaptive_tier3_trust: bool = True
    tier3_override_similarity: float = 0.92
    tier_ewma_decay: float = 0.1
    surprise_z_threshold: float = 1.5
    surprise_z_temp: float = 0.5
    surprise_warmup_steps: int = 5
    surprise_ewma_decay: float = 0.05
    action_key_conditioning: bool = True
    action_key_scale: Optional[float] = None
    intero_node: Optional[str] = None
    intero_surprise_weight: float = 1.0
    # --- Composable Plug-'n-Play Extensions (auto-calibrated when config is None) ---
    timescale_hint: float = 20.0
    enable_dp_pam: bool = False
    dp_config: Optional[DpBudgetConfig] = None
    pam_config: Optional[PamAssociativeConfig] = None
    pam_replay_every: int = 8
    pam_replay_pairs: int = 2
    enable_discrete_aif: bool = False
    regime_config: Optional[ExpandingRegimeConfig] = None
    macro_sr_config: Optional[MacroSRConfig] = None
    retry_config: Optional[RetryPomdpConfig] = None
    bmr_every: int = 250
    enable_object_slots: bool = False
    object_slot_node: Optional[str] = None
    object_slot_config: Optional[ObjectSlotConfig] = None
    object_identity_config: Optional[ObjectIdentityConfig] = None
    relational_rule_config: Optional[RelationalRuleConfig] = None
    # --- v0.4 Composable Fusions (opt-in, analytically auto-calibrated when None) ---
    enable_stratified_novelty: bool = False
    stratified_novelty_config: Optional[StratifiedNoveltyConfig] = None
    enable_product_key: bool = False
    product_key_config: Optional[ProductKeyMemoryConfig] = None
    enable_rnn_successor: bool = False
    rnn_successor_config: Optional[RnnSuccessorConfig] = None
    enable_path_vector: bool = False
    path_vector_config: Optional[PathVectorConfig] = None
    enable_hybrid_rslds: bool = False
    hybrid_rslds_config: Optional[OnlineHybridRsldsConfig] = None


class DpPamBundle(eqx.Module):
    """Optional orthogonal PyTree bundle for DP-Cache novelty gating & PAM co-occurrence."""
    dp_budget: DpBudgetState
    pam: PamAssociativeState


class DiscreteAifBundle(eqx.Module):
    """Optional orthogonal PyTree bundle for nonparametric Discrete AIF (`rMM` + `Macro-SR` + `Retry`)."""
    regime: ExpandingRegimeState
    macro_sr: MacroSRState
    prev_belief: Array
    retry: Optional[RetryPomdpState] = None


class ObjectSlotsBundle(eqx.Module):
    """Optional orthogonal PyTree bundle for salience-gated latent object slots, iMM & relational rules."""
    slots: ObjectSlotState
    identities: ObjectIdentityState
    relations: Optional[RelationalRuleState]
    prev_feature_map: Array


class MemoryHierarchyState(eqx.Module):
    """Unified Equinox PyTree carrying all 3 tiers + optional orthogonal extensions (checkpointable)."""
    titans: TitansHopeMemoryState
    wmcahn: WhitenedSequenceMemoryState
    surprise: SurpriseState
    eligibility: EligibilityTraces
    states: States
    prev_obs: Array
    has_prev: Array
    tier1_err_ewma: Array
    tier2_err_ewma: Array
    tier3_hit_err_ewma: Array
    tier1_on_t3_err_ewma: Array
    tier3_hit_count: Array
    steps: Array
    dp_pam: Optional[DpPamBundle] = None
    discrete_aif: Optional[DiscreteAifBundle] = None
    object_slots: Optional[ObjectSlotsBundle] = None
    stratified_novelty: Optional[StratifiedNoveltyState] = None
    product_key: Optional[ProductKeyMemoryState] = None
    rnn_successor: Optional[WhitenedRnnSuccessorState] = None
    path_vector: Optional[PathVectorPolicyState] = None
    hybrid_rslds: Optional[OnlineHybridRsldsState] = None


class TemporalSystem(NamedTuple):
    """Plug-'n-play bundle returned by `build_temporal_system`."""
    model: GraphModel
    activity_optim: optax.GradientTransformation
    hier_state: MemoryHierarchyState
    step_fn: Callable
    latent_nodes: Tuple[str, ...]
    hier_config: MemoryHierarchyConfig
    metadata: Dict[str, Any]


class LoadedHierarchyCheckpoint(NamedTuple):
    """Restored state returned by `load_hierarchy_checkpoint`."""
    model: GraphModel
    hier_state: MemoryHierarchyState
    latent_nodes: Tuple[str, ...]
    hier_config: MemoryHierarchyConfig
    metadata: Dict[str, Any]
    opt_state: Any


class HierarchyStateHistory:
    """Host-side ring buffer of unbatched settled states (and optional per-step
    actions) for delayed multi-horizon open-loop rollout training inside
    `make_memory_hierarchy_step`."""

    def __init__(self, model: GraphModel, horizons: Sequence[int]):
        self.horizons = tuple(sorted({int(h) for h in horizons}))
        if not self.horizons or self.horizons[0] < 1:
            raise ValueError(f"horizons must be positive ints, got {horizons}")
        self._zero = GraphModel.zero_activities(model.config)
        self._ctrl_dim = int(model.config.input_size)
        self._zero_ctrl = jnp.zeros((self._ctrl_dim,), dtype=jnp.float32) if self._ctrl_dim > 0 else None
        self._buf: deque = deque(maxlen=max(self.horizons))
        self._ctrl_buf: deque = deque(maxlen=max(self.horizons))

    def reset(self) -> None:
        """Clear buffered anchors & actions at an episode boundary."""
        self._buf.clear()
        self._ctrl_buf.clear()

    def anchors(self) -> Tuple[Dict[int, States], Dict[int, Array]]:
        anchors: Dict[int, States] = {}
        valid: Dict[int, Array] = {}
        for h in self.horizons:
            ok = len(self._buf) >= h
            anchors[h] = self._buf[-h] if ok else self._zero
            valid[h] = jnp.asarray(ok, dtype=jnp.bool_)
        return anchors, valid

    def anchors_with_controls(self) -> Tuple[Dict[int, States], Dict[int, Array], Optional[Dict[int, Array]]]:
        """Return `(anchors, valid, control_seqs)` where `control_seqs[h]` has shape
        `(h, input_size)` holding the exact action sequence `[u_{t-h}, ..., u_{t-1}]`."""
        anchors, valid = self.anchors()
        if self._ctrl_dim <= 0:
            return anchors, valid, None
        ctrl_seqs: Dict[int, Array] = {}
        ctrl_list = list(self._ctrl_buf)
        for h in self.horizons:
            ok = len(ctrl_list) >= h
            if ok:
                ctrl_seqs[h] = jnp.stack(ctrl_list[-h:], axis=0)
            else:
                ctrl_seqs[h] = jnp.zeros((h, self._ctrl_dim), dtype=jnp.float32)
        return anchors, valid, ctrl_seqs

    def push(self, states_curr: States, control_input: Optional[Array] = None) -> None:
        """Record settled `states_curr` and the action `control_input` taken from it."""
        self._buf.append(states_curr)
        if self._ctrl_dim > 0:
            if control_input is None:
                self._ctrl_buf.append(self._zero_ctrl)
            else:
                self._ctrl_buf.append(jnp.reshape(jnp.asarray(control_input, dtype=jnp.float32), (self._ctrl_dim,)))


def default_latent_nodes(model: GraphModel, *, max_nodes: int = 3) -> Tuple[str, ...]:
    """Select the default `tPC-H` hidden latent slice for memory indexing.

    For compact stacks ($\\le$ `max_nodes` hidden+control layers), returns all of
    them. For deep hierarchies (e.g. 32 layers), selects `(top_control, mid_hidden,
    bottom_hidden)` so memory stays compact while preserving both direct `obs`
    decoding (`h{N-1}`) and long-range temporal de-aliasing (`core`).
    """
    # Exclude pure orthogonal precision modulators (nodes that only feed precision_parents)
    regular_parents = {p for s in model.config.node_specs for p in s.parents}
    prec_only = {
        p for s in model.config.node_specs for p in s.precision_parents
    } - regular_parents

    nodes = tuple(
        s.name for s in model.config.node_specs
        if (not s.clamped) and s.kind in ("tpch_hidden", "tpch_control") and (s.name not in prec_only)
    )
    if not nodes:
        conv_nodes = tuple(
            s.name for s in model.config.node_specs
            if (not s.clamped) and s.kind == "tpch_conv" and (s.name not in prec_only)
        )
        if conv_nodes:
            # Use the coarsest spatial conv layer (c0) to keep memory compact
            return (conv_nodes[0],)
        nodes = tuple(
            s.name for s in model.config.node_specs
            if (not s.clamped) and s.kind != "dpc_modulator" and (s.name not in prec_only)
        )
    if not nodes:
        raise ValueError("Could not infer any non-clamped latent nodes from model.")
    if len(nodes) <= max_nodes:
        return nodes
    if max_nodes == 2:
        return (nodes[0], nodes[-1])
    mid_idx = len(nodes) // 2
    return (nodes[0], nodes[mid_idx], nodes[-1])


def recommended_n_infer_steps(model: GraphModel) -> int:
    """Compute recommended PC settling steps from `model`'s temporal depth."""
    n_hidden = sum(1 for s in model.config.node_specs if s.kind in ("tpch_hidden", "tpch_conv"))
    if n_hidden == 0:
        n_hidden = sum(1 for s in model.config.node_specs if not s.clamped and s.kind != "dpc_modulator")
    return auto_n_infer_steps(n_hidden)


def _json_safe(obj: Any) -> Any:
    """Convert dataclasses/tuples into plain JSON-serialisable Python objects."""
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    return obj


def hierarchy_metadata(
    model: GraphModel,
    latent_nodes: Sequence[str],
    config: MemoryHierarchyConfig,
    *,
    obs_node: str = "obs",
    n_infer_steps: Optional[int] = None,
    activity_lr: Optional[float] = None,
    modulator_lr_scale: Optional[float] = None,
    future_horizons: Sequence[int] = (),
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a JSON-serialisable metadata dict capturing all resolved model and
    memory-hierarchy defaults, ready for `save_checkpoint(..., metadata=...)`."""
    nodes = tuple(latent_nodes)
    dim = context_dim(model, nodes)
    mod_specs = [s for s in model.config.node_specs if s.kind == "dpc_modulator"]
    meta: Dict[str, Any] = {
        "obs_node": obs_node,
        "obs_shape": list(model.config.spec(obs_node).shape),
        "input_size": int(model.config.input_size),
        "num_hidden": sum(1 for s in model.config.node_specs if s.kind == "tpch_hidden"),
        "num_nodes": len(model.config.node_specs),
        "bidirectional": bool(model.config.bidirectional),
        "trace_mode": model.config.trace_mode,
        "orthogonal_penalty": float(model.config.orthogonal_penalty),
        "highway_alpha": float(model.config.highway_alpha),
        "recommended_n_infer_steps": int(recommended_n_infer_steps(model) if n_infer_steps is None else n_infer_steps),
        "future_horizons": [int(h) for h in future_horizons],
        "dpc_modulators": [
            {
                "name": s.name,
                "dim": int(prod(s.shape)),
                "dynamics_mode": s.opts.get("dynamics_mode", "adaptive"),
            }
            for s in mod_specs
        ],
        "latent_nodes": list(nodes),
        "latent_dim": int(dim),
        "memory_hierarchy": _json_safe(asdict(config)),
    }
    if activity_lr is not None:
        meta["activity_lr"] = float(activity_lr)
    if modulator_lr_scale is not None:
        meta["modulator_lr_scale"] = float(modulator_lr_scale)
    if extra:
        meta.update(_json_safe(dict(extra)))
    return meta


def make_recommended_temporal_model(
    obs_dim: int,
    *,
    num_hidden: int = 2,
    min_width: int = 32,
    width_profile: str = "linear",
    leaky_top_layers: Optional[int] = 1,
    fast_bottom_layers: Optional[int] = None,
    max_delay: Optional[float] = 15,
    max_delay_bottom: Optional[float] = None,
    enable_dpc_modulator: bool = True,
    enable_action_modulator: Optional[bool] = None,
    mod_dim: Optional[int] = None,
    mod_mode: str = "gain",
    num_bases: int = 4,
    mod_rank: Optional[int] = None,
    dynamics_mode: str = "adaptive",
    action_dim: int = 0,
    intero_dim: int = 0,
    intero_precision: Optional[float] = None,
    bidirectional: Optional[bool] = None,
    td_precision: float = 1.0,
    obs_td_precision: Optional[float] = None,
    bu_precision: float = 0.001,
    skip_span: Optional[int] = None,
    highway_every: Optional[int] = None,
    core_highway: bool = True,
    highway_alpha: float = 0.0,
    orthogonal_penalty: float = 0.05,
    enable_precision_modulator: bool = False,
    precision_mod_kind: str = "tpch_control",
    precision_mod_dim: int = 8,
    precision_targets: Sequence[str] = ("obs",),
    precision_granularity: str = "unit",
    precision_min: float = 0.2,
    precision_max: float = 5.0,
    precision_hidden: Optional[int] = 16,
    activity_optim_fn: Callable = optax.sgd,
    activity_lr: float = 0.15,
    modulator_lr_scale: float = 2.0,
    prox_l1: float = 0.0,
    alm_alpha: float = 0.0,
    alm_decay: float = 0.08,
    lookahead_kappa: float = 0.0,
    return_metadata: bool = False,
    key: PRNGKeyArray = jr.PRNGKey(0),
):
    """Construct the recommended Tier-1 neocortical temporal backbone:
    `tPC-H` + multi-timescale eligibility traces + single global orthogonal
    `DpcModulatorNode` (modulating fast lower hidden layers while leaving leaky
    traced layers unmodulated), with optional HEP, inner skips, bidirectionality,
    and multiplicative `control_input` action modulation on `core`.
    """
    resolved_mod_dim = auto_mod_dim(min_width) if mod_dim is None else int(mod_dim)
    resolved_rank = auto_mod_rank(min_width) if mod_rank is None else int(mod_rank)
    resolved_highway_alpha = highway_alpha if highway_every is None else (highway_alpha if highway_alpha > 0.0 else 0.1)

    alpha_kwargs: Dict[str, Any] = {}
    if fast_bottom_layers is not None:
        alpha_kwargs["fast_bottom_layers"] = fast_bottom_layers
        alpha_kwargs["max_delay"] = max_delay
        alpha_kwargs["max_delay_bottom"] = max_delay_bottom
    elif leaky_top_layers is not None and leaky_top_layers > 0:
        alpha_kwargs["leaky_top_layers"] = leaky_top_layers
        alpha_kwargs["max_delay"] = max_delay
    else:
        alpha_kwargs["alpha"] = None

    use_action_mod = (action_dim > 0 and num_hidden >= 1) if enable_action_modulator is None else bool(enable_action_modulator)
    specs = make_tpch_specs(
        obs_dim=obs_dim,
        num_hidden=num_hidden,
        min_width=min_width,
        width_profile=width_profile,
        bidirectional=bidirectional,
        skip_span=skip_span,
        skip_via="aux",
        skip_placement="inner" if skip_span is not None else "outer",
        highway_every=highway_every,
        dpc_modulator=enable_dpc_modulator,
        dpc_mod_dim=resolved_mod_dim,
        dpc_mod_mode=mod_mode,
        dpc_dynamics_mode=dynamics_mode,
        dpc_num_bases=num_bases,
        dpc_mod_rank=resolved_rank,
        control_mod=(action_dim > 0),
        action_modulator=(use_action_mod and action_dim > 0),
        **alpha_kwargs,
    )
    if highway_every is not None and core_highway:
        specs = add_highways(specs, ("core",), sources="obs")
    obs_spec = next(s for s in specs if s.name == "obs")
    obs_parent_dim = sum(prod(s.shape) for s in specs if s.name in obs_spec.parents)
    resolved_obs_prec = (
        auto_obs_precision(obs_dim, obs_parent_dim, base_td_precision=td_precision)
        if obs_td_precision is None
        else float(obs_td_precision)
    )
    if resolved_obs_prec != td_precision:
        specs = replace_specs(specs, "obs", td_precision=resolved_obs_prec)

    resolved_intero_prec: Optional[float] = None
    if intero_dim > 0:
        specs = add_interoceptive_node(specs, intero_dim, td_precision=intero_precision)
        resolved_intero_prec = float(next(s for s in specs if s.name == "intero").td_precision)
    if enable_precision_modulator:
        prec_opts = {"dynamics_mode": "sticky"} if precision_mod_kind == "dpc_modulator" else {}
        specs = add_precision_modulator(
            specs,
            targets=tuple(precision_targets),
            name="prec_mod",
            kind=precision_mod_kind,
            dim=int(precision_mod_dim),
            paths=("td",),
            granularity=precision_granularity,
            precision_min=precision_min,
            precision_max=precision_max,
            precision_hidden=precision_hidden,
            options=prec_opts,
        )

    has_vec_alpha = any(isinstance(s.alpha, tuple) for s in specs)
    cfg = make_config(
        specs,
        input_size=action_dim,
        bidirectional=bool(bidirectional) if bidirectional is not None else False,
        td_precision=td_precision,
        bu_precision=bu_precision,
        highway_alpha=resolved_highway_alpha,
        td_act_fn="tanh",
        bu_act_fn="tanh",
        activity_norm="none",
        orthogonal_penalty=orthogonal_penalty,
        orthogonal_scope="rec",
        trace_mode="accumulate" if has_vec_alpha else "readout",
        prox_l1=prox_l1,
        alm_alpha=alm_alpha,
        alm_decay=alm_decay,
        lookahead_kappa=lookahead_kappa,
    )
    model = GraphModel(cfg, key=key)
    lr_scales: Dict[str, float] = {}
    if any(s.name == "dpc_mod" for s in specs):
        lr_scales["name:dpc_mod"] = modulator_lr_scale
    if any(s.name == "action_mod" for s in specs):
        # Keep known-action efference copy tightly anchored during settling
        lr_scales["name:action_mod"] = 0.05
    if enable_precision_modulator:
        lr_scales["name:prec_mod"] = modulator_lr_scale
    a_opt = grouped_optimiser(
        cfg, activity_optim_fn, activity_lr, lr_scales, target="states"
    )
    if not return_metadata:
        return model, a_opt

    meta = {
        "obs_dim": int(obs_dim),
        "num_hidden": int(num_hidden),
        "min_width": int(min_width),
        "width_profile": width_profile,
        "leaky_top_layers": leaky_top_layers if fast_bottom_layers is None else None,
        "fast_bottom_layers": fast_bottom_layers,
        "max_delay": max_delay,
        "max_delay_bottom": max_delay_bottom,
        "enable_dpc_modulator": bool(enable_dpc_modulator),
        "mod_dim": int(resolved_mod_dim),
        "mod_mode": mod_mode,
        "mod_rank": int(resolved_rank),
        "dynamics_mode": dynamics_mode,
        "enable_precision_modulator": bool(enable_precision_modulator),
        "precision_mod_kind": precision_mod_kind if enable_precision_modulator else None,
        "precision_mod_dim": int(precision_mod_dim) if enable_precision_modulator else None,
        "precision_targets": list(precision_targets) if enable_precision_modulator else [],
        "precision_granularity": precision_granularity if enable_precision_modulator else None,
        "action_dim": int(action_dim),
        "obs_td_precision": float(resolved_obs_prec),
        "intero_dim": int(intero_dim),
        "intero_precision": resolved_intero_prec,
        "bidirectional": bool(bidirectional) if bidirectional is not None else False,
        "skip_span": skip_span,
        "highway_every": highway_every,
        "highway_alpha": float(resolved_highway_alpha),
        "orthogonal_penalty": float(orthogonal_penalty),
        "activity_lr": float(activity_lr),
        "modulator_lr_scale": float(modulator_lr_scale),
        "prox_l1": float(prox_l1),
        "alm_alpha": float(alm_alpha),
        "alm_decay": float(alm_decay),
        "lookahead_kappa": float(lookahead_kappa),
        "recommended_n_infer_steps": int(auto_n_infer_steps(num_hidden)),
    }
    return model, a_opt, meta


def init_memory_hierarchy(
    model: GraphModel,
    latent_nodes: Optional[Sequence[str]] = None,
    config: MemoryHierarchyConfig = MemoryHierarchyConfig(),
    *,
    obs_node: str = "obs",
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[MemoryHierarchyState, Tuple[str, ...], MemoryHierarchyConfig]:
    """Initialise the unified 3-tier `MemoryHierarchyState` for `model`."""
    nodes = default_latent_nodes(model) if latent_nodes is None else tuple(latent_nodes)
    dim = context_dim(model, nodes)
    ctrl_dim = int(model.config.input_size)
    use_act_key = bool(config.action_key_conditioning and ctrl_dim > 0)
    key_dim = dim + ctrl_dim if use_act_key else dim
    obs_shape = model.config.spec(obs_node).shape
    obs_dim = prod(obs_shape)

    titans_cfg = resolve_titans_config(key_dim, config.titans_config)
    wm_cfg = resolve_wmcahn_config(
        key_dim, config.wmcahn_config, low_rank_threshold=config.auto_low_rank_dim_threshold,
    )
    if key_dim > config.auto_low_rank_dim_threshold and wm_cfg.whiten_mode == "sherman_morrison":
        wm_cfg = replace(wm_cfg, whiten_mode="low_rank_diag")
    if config.auto_calibrate_memory_priors:
        obs_prec = float(model.config.get(model.config.spec(obs_node), "td_precision"))
        prior_cap = auto_memory_prior_precision(obs_dim, obs_prec, dim)
        if wm_cfg.prior_precision > prior_cap:
            wm_cfg = replace(wm_cfg, prior_precision=prior_cap)
        if titans_cfg.prior_precision > prior_cap:
            titans_cfg = replace(titans_cfg, prior_precision=prior_cap)
    resolved_act_scale = (
        auto_action_key_scale(dim, ctrl_dim)
        if config.action_key_scale is None
        else float(config.action_key_scale)
    )

    # Analytically auto-derive optional extension configs when enabled and omitted
    dp_cfg = config.dp_config
    pam_cfg = config.pam_config
    if config.enable_dp_pam:
        dp_cfg = (
            auto_dp_budget_config(key_dim, wm_cfg.capacity)
            if dp_cfg is None
            else dp_cfg
        )
        pam_cfg = (
            auto_pam_config(wm_cfg.capacity, max_delay=config.timescale_hint)
            if pam_cfg is None
            else pam_cfg
        )

    reg_cfg = config.regime_config
    sr_cfg = config.macro_sr_config
    retry_cfg = config.retry_config
    if config.enable_discrete_aif:
        n_act_est = max(2, ctrl_dim // 2 if (ctrl_dim >= 4 and ctrl_dim % 2 == 0) else max(ctrl_dim, 2))
        reg_cfg = (
            auto_expanding_regime_config(
                dim, num_actions=n_act_est, num_outcomes=3, max_delay=config.timescale_hint,
            )
            if reg_cfg is None
            else reg_cfg
        )
        sr_cfg = (
            auto_macro_sr_config(reg_cfg.max_clusters, max_delay=config.timescale_hint)
            if sr_cfg is None
            else sr_cfg
        )

    obj_node = config.object_slot_node
    obj_slot_cfg = config.object_slot_config
    obj_id_cfg = config.object_identity_config
    rel_cfg = config.relational_rule_config
    obj_coord_dim = 0
    obj_node_shape: Tuple[int, ...] = (1,)
    if config.enable_object_slots:
        if obj_node is None:
            obj_node, obj_coord_dim = select_default_object_slot_node(model, obs_node=obs_node)
        else:
            obj_coord_dim = 2 if len(model.config.spec(obj_node).shape) == 3 else 0
        obj_node_shape = model.config.spec(obj_node).shape
        if len(obj_node_shape) == 3:
            obj_feat_dim = int(obj_node_shape[0])
            spatial_hw: Optional[Tuple[int, int]] = (int(obj_node_shape[1]), int(obj_node_shape[2]))
        else:
            obj_feat_dim = int(prod(obj_node_shape))
            spatial_hw = None
        obj_slot_cfg = (
            auto_object_slot_config(obj_feat_dim, spatial_shape=spatial_hw, coord_dim=obj_coord_dim)
            if obj_slot_cfg is None
            else obj_slot_cfg
        )
        obj_id_cfg = (
            auto_object_identity_config(obj_feat_dim)
            if obj_id_cfg is None
            else obj_id_cfg
        )
        rel_cfg = (
            RelationalRuleConfig(max_types=obj_id_cfg.max_types, num_outcomes=3)
            if rel_cfg is None
            else rel_cfg
        )

    strat_cfg = config.stratified_novelty_config
    if config.enable_stratified_novelty and strat_cfg is None:
        strat_cfg = StratifiedNoveltyConfig()

    pk_cfg = config.product_key_config
    if config.enable_product_key:
        if pk_cfg is None:
            pk_cfg = auto_product_key_config(key_dim, action_dim=(ctrl_dim if use_act_key else 0))
        if config.auto_calibrate_memory_priors:
            obs_prec = float(model.config.get(model.config.spec(obs_node), "td_precision"))
            prior_cap = auto_memory_prior_precision(obs_dim, obs_prec, dim)
            if pk_cfg.prior_precision > prior_cap:
                pk_cfg = replace(pk_cfg, prior_precision=prior_cap)

    rnn_sr_cfg = config.rnn_successor_config
    if config.enable_rnn_successor and rnn_sr_cfg is None:
        rnn_sr_cfg = RnnSuccessorConfig()

    pv_cfg = config.path_vector_config
    if config.enable_path_vector and pv_cfg is None:
        pv_cfg = PathVectorConfig()

    rslds_cfg = config.hybrid_rslds_config
    if config.enable_hybrid_rslds and rslds_cfg is None:
        rslds_cfg = OnlineHybridRsldsConfig()

    resolved_cfg = replace(
        config,
        titans_config=titans_cfg,
        wmcahn_config=wm_cfg,
        action_key_scale=resolved_act_scale,
        dp_config=dp_cfg,
        pam_config=pam_cfg,
        regime_config=reg_cfg,
        macro_sr_config=sr_cfg,
        retry_config=retry_cfg,
        object_slot_node=obj_node,
        object_slot_config=obj_slot_cfg,
        object_identity_config=obj_id_cfg,
        relational_rule_config=rel_cfg,
        stratified_novelty_config=strat_cfg,
        product_key_config=pk_cfg,
        rnn_successor_config=rnn_sr_cfg,
        path_vector_config=pv_cfg,
        hybrid_rslds_config=rslds_cfg,
    )

    titans_state = init_titans_hope_memory(dim, resolved_cfg.titans_config, key_dim=key_dim, key=key)
    k_pk = jr.fold_in(key, 101)
    k_pv = jr.fold_in(key, 202)
    k_rslds = jr.fold_in(key, 303)
    wmcahn_state = init_whitened_sequence_memory(
        dim,
        resolved_cfg.wmcahn_config,
        key_dim=key_dim,
        obs_anchor_dim=obs_dim if resolved_cfg.cache_obs_anchors else 0,
    )
    surp_state = init_surprise_state(model)
    elig0 = model.zero_eligibility_state()
    states0 = GraphModel.zero_activities(model.config)

    dp_pam_bundle = (
        DpPamBundle(
            dp_budget=init_dp_budget_state(wm_cfg.capacity, dp_cfg),
            pam=init_pam_associative_state(wm_cfg.capacity),
        )
        if resolved_cfg.enable_dp_pam
        else None
    )
    discrete_aif_bundle = (
        DiscreteAifBundle(
            regime=init_expanding_regime(dim, reg_cfg),
            macro_sr=init_macro_sr(sr_cfg),
            prev_belief=jnp.zeros((reg_cfg.max_clusters,), dtype=jnp.float32),
            retry=init_retry_pomdp(retry_cfg) if retry_cfg is not None else None,
        )
        if resolved_cfg.enable_discrete_aif
        else None
    )
    object_slots_bundle = (
        ObjectSlotsBundle(
            slots=init_object_slots(
                int(obj_node_shape[0]) if len(obj_node_shape) == 3 else int(prod(obj_node_shape)),
                coord_dim=obj_coord_dim,
                config=obj_slot_cfg,
            ),
            identities=init_object_identities(
                int(obj_node_shape[0]) if len(obj_node_shape) == 3 else int(prod(obj_node_shape)),
                config=obj_id_cfg,
            ),
            relations=init_relational_rules(rel_cfg) if rel_cfg is not None else None,
            prev_feature_map=jnp.zeros(obj_node_shape, dtype=jnp.float32),
        )
        if resolved_cfg.enable_object_slots
        else None
    )

    strat_state = init_stratified_novelty() if resolved_cfg.enable_stratified_novelty else None
    pk_state = (
        init_product_key_memory(key_dim, dim, pk_cfg, key=k_pk)
        if resolved_cfg.enable_product_key
        else None
    )
    rnn_sr_state = init_rnn_successor(dim) if resolved_cfg.enable_rnn_successor else None
    pv_state = (
        init_path_vector_policy(dim, pv_cfg, key=k_pv)
        if resolved_cfg.enable_path_vector
        else None
    )
    rslds_state = (
        init_online_hybrid_rslds(dim, max(ctrl_dim, 1), rslds_cfg, key=k_rslds)
        if resolved_cfg.enable_hybrid_rslds
        else None
    )

    hier_state = MemoryHierarchyState(
        titans=titans_state,
        wmcahn=wmcahn_state,
        surprise=surp_state,
        eligibility=elig0,
        states=states0,
        prev_obs=jnp.zeros(obs_shape, dtype=jnp.float32),
        has_prev=jnp.asarray(False),
        tier1_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier2_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier3_hit_err_ewma=jnp.asarray(0.0, dtype=jnp.float32),
        tier1_on_t3_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier3_hit_count=jnp.asarray(0, dtype=jnp.int32),
        steps=jnp.asarray(0, dtype=jnp.int32),
        dp_pam=dp_pam_bundle,
        discrete_aif=discrete_aif_bundle,
        object_slots=object_slots_bundle,
        stratified_novelty=strat_state,
        product_key=pk_state,
        rnn_successor=rnn_sr_state,
        path_vector=pv_state,
        hybrid_rslds=rslds_state,
    )
    return hier_state, nodes, resolved_cfg


def build_temporal_system(
    obs_dim: int,
    *,
    num_hidden: int = 2,
    min_width: int = 32,
    width_profile: str = "linear",
    leaky_top_layers: Optional[int] = 1,
    fast_bottom_layers: Optional[int] = None,
    max_delay: Optional[float] = 15,
    max_delay_bottom: Optional[float] = None,
    enable_dpc_modulator: bool = True,
    enable_action_modulator: Optional[bool] = None,
    enable_titans_hope: bool = True,
    enable_wmcahn: bool = True,
    enable_dp_pam: Optional[bool] = None,
    enable_discrete_aif: bool = False,
    enable_object_slots: bool = False,
    object_slot_node: Optional[str] = None,
    enable_stratified_novelty: bool = False,
    enable_product_key: bool = False,
    enable_rnn_successor: bool = False,
    enable_path_vector: bool = False,
    enable_hybrid_rslds: bool = False,
    prox_l1: float = 0.0,
    alm_alpha: float = 0.0,
    alm_decay: float = 0.08,
    lookahead_kappa: float = 0.0,
    num_retry_variants: int = 0,
    bmr_every: int = 250,
    pam_replay_every: int = 8,
    mod_dim: Optional[int] = None,
    mod_mode: str = "gain",
    dynamics_mode: str = "adaptive",
    action_dim: int = 0,
    intero_dim: int = 0,
    intero_precision: Optional[float] = None,
    bidirectional: Optional[bool] = None,
    td_precision: float = 1.0,
    obs_td_precision: Optional[float] = None,
    bu_precision: float = 0.001,
    skip_span: Optional[int] = None,
    highway_every: Optional[int] = None,
    core_highway: bool = True,
    highway_alpha: float = 0.0,
    orthogonal_penalty: float = 0.05,
    enable_precision_modulator: bool = False,
    precision_mod_kind: str = "tpch_control",
    precision_mod_dim: int = 8,
    precision_targets: Sequence[str] = ("obs",),
    precision_granularity: str = "unit",
    precision_min: float = 0.2,
    precision_max: float = 5.0,
    precision_hidden: Optional[int] = 16,
    param_optim: Optional[optax.GradientTransformation] = None,
    activity_optim_fn: Callable = optax.sgd,
    n_infer_steps: Optional[int] = None,
    activity_lr: float = 0.15,
    modulator_lr_scale: float = 2.0,
    future_horizons: Sequence[int] = (),
    pc_weight: float = 1.0,
    future_weight: float = 1.0,
    future_weights: Optional[Mapping[int, float]] = None,
    prior_align_weight: Optional[float] = None,
    hier_config: Optional[MemoryHierarchyConfig] = None,
    latent_nodes: Optional[Sequence[str]] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> TemporalSystem:
    """One-call plug-'n-play builder for the recommended 3-tier temporal system."""
    k_model, k_hier = jr.split(key)
    model, a_opt, model_meta = make_recommended_temporal_model(
        obs_dim=obs_dim,
        num_hidden=num_hidden,
        min_width=min_width,
        width_profile=width_profile,
        leaky_top_layers=leaky_top_layers,
        fast_bottom_layers=fast_bottom_layers,
        max_delay=max_delay,
        max_delay_bottom=max_delay_bottom,
        enable_dpc_modulator=enable_dpc_modulator,
        enable_action_modulator=enable_action_modulator,
        mod_dim=mod_dim,
        mod_mode=mod_mode,
        dynamics_mode=dynamics_mode,
        action_dim=action_dim,
        intero_dim=intero_dim,
        intero_precision=intero_precision,
        bidirectional=bidirectional,
        td_precision=td_precision,
        obs_td_precision=obs_td_precision,
        bu_precision=bu_precision,
        skip_span=skip_span,
        highway_every=highway_every,
        core_highway=core_highway,
        highway_alpha=highway_alpha,
        orthogonal_penalty=orthogonal_penalty,
        enable_precision_modulator=enable_precision_modulator,
        precision_mod_kind=precision_mod_kind,
        precision_mod_dim=precision_mod_dim,
        precision_targets=precision_targets,
        precision_granularity=precision_granularity,
        precision_min=precision_min,
        precision_max=precision_max,
        precision_hidden=precision_hidden,
        activity_optim_fn=activity_optim_fn,
        activity_lr=activity_lr,
        modulator_lr_scale=modulator_lr_scale,
        prox_l1=prox_l1,
        alm_alpha=alm_alpha,
        alm_decay=alm_decay,
        lookahead_kappa=lookahead_kappa,
        return_metadata=True,
        key=k_model,
    )
    base_hcfg = MemoryHierarchyConfig() if hier_config is None else hier_config
    use_dp_pam = bool(enable_wmcahn) if enable_dp_pam is None else bool(enable_dp_pam)
    use_dp_pam = use_dp_pam and bool(enable_wmcahn)
    retry_cfg = base_hcfg.retry_config
    if enable_discrete_aif and int(num_retry_variants) >= 2 and retry_cfg is None:
        m_est = (
            base_hcfg.regime_config.max_clusters
            if base_hcfg.regime_config is not None
            else auto_expanding_regime_config(
                context_dim(model, default_latent_nodes(model) if latent_nodes is None else tuple(latent_nodes))
            ).max_clusters
        )
        retry_cfg = RetryPomdpConfig(num_variants=int(num_retry_variants), num_contexts=m_est)
    base_hcfg = replace(
        base_hcfg,
        enable_titans_hope=enable_titans_hope,
        enable_wmcahn=enable_wmcahn,
        enable_dp_pam=use_dp_pam,
        pam_replay_every=int(pam_replay_every),
        enable_discrete_aif=bool(enable_discrete_aif),
        retry_config=retry_cfg,
        bmr_every=int(bmr_every),
        enable_object_slots=bool(enable_object_slots),
        object_slot_node=object_slot_node if object_slot_node is not None else base_hcfg.object_slot_node,
        enable_stratified_novelty=bool(enable_stratified_novelty or base_hcfg.enable_stratified_novelty),
        enable_product_key=bool(enable_product_key or base_hcfg.enable_product_key),
        enable_rnn_successor=bool(enable_rnn_successor or base_hcfg.enable_rnn_successor),
        enable_path_vector=bool(enable_path_vector or base_hcfg.enable_path_vector),
        enable_hybrid_rslds=bool(enable_hybrid_rslds or base_hcfg.enable_hybrid_rslds),
        timescale_hint=float(max_delay) if max_delay is not None else base_hcfg.timescale_hint,
        intero_node="intero" if (intero_dim > 0 and base_hcfg.intero_node is None) else base_hcfg.intero_node,
    )
    hier_state, nodes, resolved_hcfg = init_memory_hierarchy(
        model, latent_nodes=latent_nodes, config=base_hcfg, key=k_hier,
    )
    steps_eff = recommended_n_infer_steps(model) if n_infer_steps is None else int(n_infer_steps)
    pa_weight = (0.5 if action_dim > 0 else 0.0) if prior_align_weight is None else float(prior_align_weight)
    step_fn = make_memory_hierarchy_step(
        a_opt,
        nodes,
        resolved_hcfg,
        param_optim=param_optim,
        n_infer_steps=steps_eff,
        future_horizons=future_horizons,
        pc_weight=pc_weight,
        future_weight=future_weight,
        future_weights=future_weights,
        prior_align_weight=pa_weight,
    )
    meta = hierarchy_metadata(
        model,
        nodes,
        resolved_hcfg,
        n_infer_steps=steps_eff,
        activity_lr=activity_lr,
        modulator_lr_scale=modulator_lr_scale,
        future_horizons=future_horizons,
        extra={"model_defaults": model_meta},
    )
    return TemporalSystem(
        model=model,
        activity_optim=a_opt,
        hier_state=hier_state,
        step_fn=step_fn,
        latent_nodes=nodes,
        hier_config=resolved_hcfg,
        metadata=meta,
    )


def make_recommended_conv_temporal_model(
    obs_shape: Tuple[int, int, int],
    *,
    channels: Sequence[int] = (32, 24, 16, 16),
    core_dim: Optional[int] = 64,
    core_alpha: Optional[Union[float, Sequence[float], str]] = "log_spaced",
    dense_widths: Sequence[int] = (),
    dense_leaky_top_layers: Optional[int] = None,
    dense_fast_bottom_layers: Optional[int] = None,
    max_delay: float = 30.0,
    max_delay_bottom: Optional[float] = None,
    alpha_max: float = 1.0,
    dense_skip_span: Optional[int] = None,
    kernel_size: Union[int, Sequence[int]] = 3,
    rec_kernel_size: Union[int, Sequence[int]] = 3,
    top_spatial: int = 4,
    strides: Optional[Sequence[int]] = None,
    enable_dpc_modulator: bool = True,
    enable_action_modulator: Optional[bool] = None,
    mod_dim: Optional[int] = None,
    conv_mod_mode: Optional[str] = None,
    conv_num_bases: int = 5,
    conv_mod_temperature: float = 1.0,
    dynamics_mode: str = "adaptive",
    action_dim: int = 0,
    intero_dim: int = 0,
    intero_precision: Optional[float] = None,
    bidirectional: Optional[bool] = None,
    td_precision: float = 1.0,
    obs_td_precision: Optional[float] = None,
    bu_precision: float = 0.05,
    skip_span: Optional[int] = None,
    highway_every: Optional[int] = None,
    core_highway: bool = True,
    highway_alpha: float = 0.0,
    orthogonal_penalty: float = 0.005,
    weight_norm: str = "spectral_clip",
    spectral_clip_rec: float = 0.95,
    spectral_clip_ff: float = 2.0,
    spectral_clip_skip: float = 0.5,
    enable_precision_modulator: bool = False,
    precision_mod_kind: str = "tpch_control",
    precision_mod_dim: int = 8,
    precision_targets: Sequence[str] = ("obs",),
    precision_granularity: str = "unit",
    precision_min: float = 0.2,
    precision_max: float = 5.0,
    precision_hidden: Optional[int] = 16,
    activity_optim_fn: Callable = optax.adam,
    activity_lr: float = 1e-2,
    modulator_lr_scale: float = 2.0,
    prox_l1: float = 0.0,
    alm_alpha: float = 0.0,
    alm_decay: float = 0.08,
    lookahead_kappa: float = 0.0,
    channel_kwta_ratio: Optional[float] = None,
    return_metadata: bool = False,
    key: PRNGKeyArray = jr.PRNGKey(0),
):
    """Construct the recommended convolutional Tier-1 temporal backbone:
    `[core (tpch_control, leaky tPC-E) -> [d0..d{K-1} (tpch_hidden) ->]] c0..c{L-1} (tpch_conv) -> obs (pcn_conv)`
    with automatic stride/output_padding calculation, optional channel-wise FiLM
    Orthogonal `DpcModulatorNode` on the conv layers, skips, HEP, bidirectionality,
    and spectral norm clipping (`weight_norm="spectral_clip"` by default)."""
    ref_width = int(core_dim) if core_dim is not None else int(channels[0])
    resolved_mod_dim = auto_mod_dim(ref_width) if mod_dim is None else int(mod_dim)
    resolved_highway_alpha = highway_alpha if highway_every is None else (highway_alpha if highway_alpha > 0.0 else 0.1)

    specs = make_tpch_conv_specs(
        obs_shape=obs_shape,
        channels=channels,
        core_dim=core_dim,
        core_alpha=core_alpha,
        dense_widths=dense_widths,
        dense_leaky_top_layers=dense_leaky_top_layers,
        dense_fast_bottom_layers=dense_fast_bottom_layers,
        max_delay=max_delay,
        max_delay_bottom=max_delay_bottom,
        alpha_max=alpha_max,
        dense_skip_span=dense_skip_span,
        kernel_size=kernel_size,
        rec_kernel_size=rec_kernel_size,
        top_spatial=top_spatial,
        strides=strides,
        bidirectional=bidirectional,
        skip_span=skip_span,
        skip_via="aux",
        skip_placement="outer",
        highway_every=highway_every,
    )
    if highway_every is not None and core_highway and core_dim is not None:
        if not any(s.name == "core" and "obs" in s.highway_from_td for s in specs):
            specs = add_highways(specs, ("core",), sources="obs")
    resolved_conv_mod_mode = (
        ("basis" if action_dim > 0 else "gain")
        if conv_mod_mode is None
        else str(conv_mod_mode)
    )
    if enable_dpc_modulator:
        conv_targets = tuple(s.name for s in specs if s.kind == "tpch_conv")
        specs = add_dpc_modulator(
            specs,
            targets=conv_targets,
            dim=resolved_mod_dim,
            mod_mode=resolved_conv_mod_mode,
            num_bases=int(conv_num_bases),
            mod_temperature=float(conv_mod_temperature),
            dynamics_mode=dynamics_mode,
        )
    use_action_mod = (action_dim > 0) if enable_action_modulator is None else bool(enable_action_modulator)
    if action_dim > 0 and core_dim is not None:
        specs = add_k_bases(
            specs, "core", mod_mode="low_rank", num_bases=4, mod_rank=auto_mod_rank(core_dim),
            mod_channels=("rec",), mod_source="control_input",
        )
    if use_action_mod and action_dim > 0:
        conv_targets = tuple(s.name for s in specs if s.kind == "tpch_conv")
        if conv_targets:
            # Anchor `action_mod` strongly to known `control_input` so settling cannot bypass
            # action efference copy to fit the current frame!
            specs = add_dpc_modulator(
                specs,
                targets=conv_targets,
                name="action_mod",
                dim=resolved_mod_dim,
                mod_mode=resolved_conv_mod_mode,
                num_bases=int(conv_num_bases),
                mod_temperature=float(conv_mod_temperature),
                dynamics_mode="static",
                use_control_input=True,
                td_precision=20.0,
            )
    obs_flat_dim = prod(obs_shape)
    obs_spec = next(s for s in specs if s.name == "obs")
    obs_parent_dim = sum(prod(s.shape) for s in specs if s.name in obs_spec.parents)
    resolved_obs_prec = (
        auto_obs_precision(obs_flat_dim, obs_parent_dim, base_td_precision=td_precision)
        if obs_td_precision is None
        else float(obs_td_precision)
    )
    if resolved_obs_prec != td_precision:
        specs = replace_specs(specs, "obs", td_precision=resolved_obs_prec)

    resolved_intero_prec: Optional[float] = None
    if intero_dim > 0:
        # Attach 1-D intero tail to flat-layout `core` (avoids 3-D/1-D spatial child conflicts under bPC)
        intero_parent = ("core",) if core_dim is not None else (specs[0].name,)
        intero_parent_dim = sum(prod(s.shape) for s in specs if s.name in intero_parent)
        resolved_intero_prec = (
            auto_intero_precision(intero_dim, obs_flat_dim, resolved_obs_prec, intero_parent_dim)
            if intero_precision is None
            else float(intero_precision)
        )
        specs = tuple(specs) + (
            NodeSpec("intero", "tpch_obs", int(intero_dim), parents=intero_parent, clamped=True, td_precision=resolved_intero_prec),
        )
    if enable_precision_modulator:
        prec_opts = {"dynamics_mode": "sticky"} if precision_mod_kind == "dpc_modulator" else {}
        specs = add_precision_modulator(
            specs,
            targets=tuple(precision_targets),
            name="prec_mod",
            kind=precision_mod_kind,
            dim=int(precision_mod_dim),
            paths=("td",),
            granularity=precision_granularity,
            precision_min=precision_min,
            precision_max=precision_max,
            precision_hidden=precision_hidden,
            options=prec_opts,
        )

    has_vec_alpha = any(isinstance(s.alpha, tuple) for s in specs)
    cfg = make_config(
        specs,
        input_size=action_dim,
        bidirectional=bool(bidirectional) if bidirectional is not None else False,
        td_precision=td_precision,
        bu_precision=bu_precision,
        highway_alpha=resolved_highway_alpha,
        td_act_fn="tanh",
        bu_act_fn="tanh",
        activity_norm="none",
        weight_norm=weight_norm,
        spectral_clip_rec=spectral_clip_rec,
        spectral_clip_ff=spectral_clip_ff,
        spectral_clip_skip=spectral_clip_skip,
        orthogonal_penalty=orthogonal_penalty,
        orthogonal_scope="rec",
        trace_mode="accumulate" if has_vec_alpha else "readout",
        prox_l1=prox_l1,
        alm_alpha=alm_alpha,
        alm_decay=alm_decay,
        lookahead_kappa=lookahead_kappa,
        channel_kwta_ratio=channel_kwta_ratio,
    )
    model = GraphModel(cfg, key=key)
    lr_scales: Dict[str, float] = {}
    if any(s.name == "dpc_mod" for s in specs):
        lr_scales["name:dpc_mod"] = modulator_lr_scale
    if any(s.name == "action_mod" for s in specs):
        # Keep known-action efference copy tightly anchored during settling
        lr_scales["name:action_mod"] = 0.05
    if enable_precision_modulator:
        lr_scales["name:prec_mod"] = modulator_lr_scale
    a_opt = grouped_optimiser(
        cfg, activity_optim_fn, activity_lr, lr_scales, target="states"
    )
    if not return_metadata:
        return model, a_opt

    conv_pyramid = [
        {"name": s.name, "kind": s.kind, "shape": list(s.shape)}
        for s in cfg.node_specs
        if s.kind in ("tpch_control", "tpch_hidden", "tpch_conv", "pcn_conv") and s.name != "prec_mod"
    ]
    meta = {
        "obs_shape": list(obs_shape),
        "channels": [int(c) for c in channels],
        "core_dim": int(core_dim) if core_dim is not None else None,
        "core_alpha": "log_spaced" if core_alpha == "log_spaced" else core_alpha,
        "dense_widths": [int(w) for w in dense_widths],
        "dense_leaky_top_layers": dense_leaky_top_layers,
        "dense_fast_bottom_layers": dense_fast_bottom_layers,
        "max_delay": float(max_delay),
        "max_delay_bottom": float(max_delay_bottom) if max_delay_bottom is not None else None,
        "alpha_max": float(alpha_max),
        "dense_skip_span": dense_skip_span,
        "top_spatial": int(top_spatial),
        "strides": [int(s) for s in strides] if strides is not None else "auto",
        "rec_kernel_size": rec_kernel_size,
        "conv_pyramid": conv_pyramid,
        "enable_dpc_modulator": bool(enable_dpc_modulator),
        "mod_dim": int(resolved_mod_dim),
        "mod_mode": resolved_conv_mod_mode,
        "conv_num_bases": int(conv_num_bases),
        "dynamics_mode": dynamics_mode,
        "enable_precision_modulator": bool(enable_precision_modulator),
        "precision_mod_kind": precision_mod_kind if enable_precision_modulator else None,
        "precision_mod_dim": int(precision_mod_dim) if enable_precision_modulator else None,
        "precision_targets": list(precision_targets) if enable_precision_modulator else [],
        "precision_granularity": precision_granularity if enable_precision_modulator else None,
        "bidirectional": bool(bidirectional) if bidirectional is not None else False,
        "bu_precision": float(bu_precision),
        "skip_span": skip_span,
        "highway_every": highway_every,
        "highway_alpha": float(resolved_highway_alpha),
        "orthogonal_penalty": float(orthogonal_penalty),
        "weight_norm": weight_norm,
        "spectral_clip_rec": float(spectral_clip_rec),
        "spectral_clip_ff": float(spectral_clip_ff),
        "spectral_clip_skip": float(spectral_clip_skip),
        "activity_lr": float(activity_lr),
        "modulator_lr_scale": float(modulator_lr_scale),
        "prox_l1": float(prox_l1),
        "alm_alpha": float(alm_alpha),
        "alm_decay": float(alm_decay),
        "lookahead_kappa": float(lookahead_kappa),
        "channel_kwta_ratio": float(channel_kwta_ratio) if channel_kwta_ratio is not None else None,
        "recommended_n_infer_steps": int(recommended_n_infer_steps(model)),
    }
    return model, a_opt, meta


def build_conv_temporal_system(
    obs_shape: Tuple[int, int, int],
    *,
    channels: Sequence[int] = (32, 24, 16, 16),
    core_dim: Optional[int] = 64,
    core_alpha: Optional[Union[float, Sequence[float], str]] = "log_spaced",
    dense_widths: Sequence[int] = (),
    dense_leaky_top_layers: Optional[int] = None,
    dense_fast_bottom_layers: Optional[int] = None,
    max_delay: float = 30.0,
    max_delay_bottom: Optional[float] = None,
    alpha_max: float = 1.0,
    dense_skip_span: Optional[int] = None,
    kernel_size: Union[int, Sequence[int]] = 3,
    rec_kernel_size: Union[int, Sequence[int]] = 3,
    top_spatial: int = 4,
    strides: Optional[Sequence[int]] = None,
    enable_dpc_modulator: bool = True,
    enable_action_modulator: Optional[bool] = None,
    enable_titans_hope: bool = True,
    enable_wmcahn: bool = True,
    enable_dp_pam: Optional[bool] = None,
    enable_discrete_aif: bool = False,
    enable_object_slots: bool = False,
    object_slot_node: Optional[str] = None,
    enable_stratified_novelty: bool = False,
    enable_product_key: bool = False,
    enable_rnn_successor: bool = False,
    enable_path_vector: bool = False,
    enable_hybrid_rslds: bool = False,
    prox_l1: float = 0.0,
    alm_alpha: float = 0.0,
    alm_decay: float = 0.08,
    lookahead_kappa: float = 0.0,
    channel_kwta_ratio: Optional[float] = None,
    num_retry_variants: int = 0,
    bmr_every: int = 250,
    pam_replay_every: int = 8,
    mod_dim: Optional[int] = None,
    conv_mod_mode: Optional[str] = None,
    conv_num_bases: int = 5,
    conv_mod_temperature: float = 1.0,
    dynamics_mode: str = "adaptive",
    action_dim: int = 0,
    intero_dim: int = 0,
    intero_precision: Optional[float] = None,
    bidirectional: Optional[bool] = None,
    td_precision: float = 1.0,
    obs_td_precision: Optional[float] = None,
    bu_precision: float = 0.05,
    skip_span: Optional[int] = None,
    highway_every: Optional[int] = None,
    core_highway: bool = True,
    highway_alpha: float = 0.0,
    orthogonal_penalty: float = 0.005,
    weight_norm: str = "spectral_clip",
    spectral_clip_rec: float = 0.95,
    spectral_clip_ff: float = 2.0,
    spectral_clip_skip: float = 0.5,
    enable_precision_modulator: bool = False,
    precision_mod_kind: str = "tpch_control",
    precision_mod_dim: int = 8,
    precision_targets: Sequence[str] = ("obs",),
    precision_granularity: str = "unit",
    precision_min: float = 0.2,
    precision_max: float = 5.0,
    precision_hidden: Optional[int] = 16,
    param_optim: Optional[optax.GradientTransformation] = None,
    activity_optim_fn: Callable = optax.adam,
    n_infer_steps: Optional[int] = None,
    activity_lr: float = 1e-2,
    modulator_lr_scale: float = 2.0,
    future_horizons: Sequence[int] = (),
    pc_weight: float = 1.0,
    future_weight: float = 1.0,
    future_weights: Optional[Mapping[int, float]] = None,
    prior_align_weight: Optional[float] = None,
    hier_config: Optional[MemoryHierarchyConfig] = None,
    latent_nodes: Optional[Sequence[str]] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> TemporalSystem:
    """One-call plug-'n-play builder for a convolutional 3-tier `TpchConvNode`
    temporal system (auto strides + Orthogonal DPC FiLM + Titans/HOPE + W-MCAHN)."""
    k_model, k_hier = jr.split(key)
    model, a_opt, model_meta = make_recommended_conv_temporal_model(
        obs_shape=obs_shape,
        channels=channels,
        core_dim=core_dim,
        core_alpha=core_alpha,
        dense_widths=dense_widths,
        dense_leaky_top_layers=dense_leaky_top_layers,
        dense_fast_bottom_layers=dense_fast_bottom_layers,
        max_delay=max_delay,
        max_delay_bottom=max_delay_bottom,
        alpha_max=alpha_max,
        dense_skip_span=dense_skip_span,
        kernel_size=kernel_size,
        rec_kernel_size=rec_kernel_size,
        top_spatial=top_spatial,
        strides=strides,
        enable_dpc_modulator=enable_dpc_modulator,
        enable_action_modulator=enable_action_modulator,
        mod_dim=mod_dim,
        conv_mod_mode=conv_mod_mode,
        conv_num_bases=conv_num_bases,
        conv_mod_temperature=conv_mod_temperature,
        dynamics_mode=dynamics_mode,
        action_dim=action_dim,
        intero_dim=intero_dim,
        intero_precision=intero_precision,
        bidirectional=bidirectional,
        td_precision=td_precision,
        obs_td_precision=obs_td_precision,
        bu_precision=bu_precision,
        skip_span=skip_span,
        highway_every=highway_every,
        core_highway=core_highway,
        highway_alpha=highway_alpha,
        orthogonal_penalty=orthogonal_penalty,
        weight_norm=weight_norm,
        spectral_clip_rec=spectral_clip_rec,
        spectral_clip_ff=spectral_clip_ff,
        spectral_clip_skip=spectral_clip_skip,
        enable_precision_modulator=enable_precision_modulator,
        precision_mod_kind=precision_mod_kind,
        precision_mod_dim=precision_mod_dim,
        precision_targets=precision_targets,
        precision_granularity=precision_granularity,
        precision_min=precision_min,
        precision_max=precision_max,
        precision_hidden=precision_hidden,
        activity_optim_fn=activity_optim_fn,
        activity_lr=activity_lr,
        modulator_lr_scale=modulator_lr_scale,
        prox_l1=prox_l1,
        alm_alpha=alm_alpha,
        alm_decay=alm_decay,
        lookahead_kappa=lookahead_kappa,
        channel_kwta_ratio=channel_kwta_ratio,
        return_metadata=True,
        key=k_model,
    )
    base_hcfg = MemoryHierarchyConfig() if hier_config is None else hier_config
    use_dp_pam = bool(enable_wmcahn) if enable_dp_pam is None else bool(enable_dp_pam)
    use_dp_pam = use_dp_pam and bool(enable_wmcahn)
    retry_cfg = base_hcfg.retry_config
    if enable_discrete_aif and int(num_retry_variants) >= 2 and retry_cfg is None:
        m_est = (
            base_hcfg.regime_config.max_clusters
            if base_hcfg.regime_config is not None
            else auto_expanding_regime_config(
                context_dim(model, default_latent_nodes(model) if latent_nodes is None else tuple(latent_nodes))
            ).max_clusters
        )
        retry_cfg = RetryPomdpConfig(num_variants=int(num_retry_variants), num_contexts=m_est)
    base_hcfg = replace(
        base_hcfg,
        enable_titans_hope=enable_titans_hope,
        enable_wmcahn=enable_wmcahn,
        enable_dp_pam=use_dp_pam,
        pam_replay_every=int(pam_replay_every),
        enable_discrete_aif=bool(enable_discrete_aif),
        retry_config=retry_cfg,
        bmr_every=int(bmr_every),
        enable_object_slots=bool(enable_object_slots),
        object_slot_node=object_slot_node if object_slot_node is not None else base_hcfg.object_slot_node,
        enable_stratified_novelty=bool(enable_stratified_novelty or base_hcfg.enable_stratified_novelty),
        enable_product_key=bool(enable_product_key or base_hcfg.enable_product_key),
        enable_rnn_successor=bool(enable_rnn_successor or base_hcfg.enable_rnn_successor),
        enable_path_vector=bool(enable_path_vector or base_hcfg.enable_path_vector),
        enable_hybrid_rslds=bool(enable_hybrid_rslds or base_hcfg.enable_hybrid_rslds),
        timescale_hint=float(max_delay) if max_delay is not None else base_hcfg.timescale_hint,
        intero_node="intero" if (intero_dim > 0 and base_hcfg.intero_node is None) else base_hcfg.intero_node,
    )
    hier_state, nodes, resolved_hcfg = init_memory_hierarchy(
        model, latent_nodes=latent_nodes, config=base_hcfg, key=k_hier,
    )
    steps_eff = recommended_n_infer_steps(model) if n_infer_steps is None else int(n_infer_steps)
    pa_weight = (0.5 if action_dim > 0 else 0.0) if prior_align_weight is None else float(prior_align_weight)
    step_fn = make_memory_hierarchy_step(
        a_opt,
        nodes,
        resolved_hcfg,
        param_optim=param_optim,
        n_infer_steps=steps_eff,
        future_horizons=future_horizons,
        pc_weight=pc_weight,
        future_weight=future_weight,
        future_weights=future_weights,
        prior_align_weight=pa_weight,
    )
    meta = hierarchy_metadata(
        model,
        nodes,
        resolved_hcfg,
        n_infer_steps=steps_eff,
        activity_lr=activity_lr,
        modulator_lr_scale=modulator_lr_scale,
        future_horizons=future_horizons,
        extra={"model_defaults": model_meta},
    )
    return TemporalSystem(
        model=model,
        activity_optim=a_opt,
        hier_state=hier_state,
        step_fn=step_fn,
        latent_nodes=nodes,
        hier_config=resolved_hcfg,
        metadata=meta,
    )


def save_hierarchy_checkpoint(
    model: GraphModel,
    hier_state: MemoryHierarchyState,
    latent_nodes: Sequence[str],
    hier_config: MemoryHierarchyConfig,
    *,
    path: Optional[Union[str, Path]] = None,
    root: Optional[Union[str, Path]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    opt_state: Any = None,
    obs_node: str = "obs",
) -> Path:
    """Save a complete 3-tier checkpoint (GraphModel + opt_state + MemoryHierarchyState
    + resolved JSON metadata) into one checkpoint directory."""
    nodes = tuple(latent_nodes)
    auto_meta = hierarchy_metadata(model, nodes, hier_config, obs_node=obs_node)
    merged_meta = {**auto_meta, **(dict(metadata) if metadata else {})}

    ckpt_dir = model.save_checkpoint(
        path=path,
        root=root,
        metadata=merged_meta,
        opt_state=opt_state,
        activities=hier_state.states,
    )
    hier_meta = {
        "latent_nodes": list(nodes),
        "obs_node": obs_node,
        "config": _json_safe(asdict(hier_config)),
    }
    (ckpt_dir / "memory_hierarchy.json").write_text(json.dumps(hier_meta, indent=4))
    eqx.tree_serialise_leaves(ckpt_dir / "memory_hierarchy.eqx", hier_state)
    return ckpt_dir


def _reconstruct_hierarchy_config(raw: Mapping[str, Any]) -> MemoryHierarchyConfig:
    """Reconstruct a hashable `MemoryHierarchyConfig` from its JSON dict (backwards-compatible)."""
    t_raw = dict(raw["titans_config"])
    t_raw["chunk_periods"] = tuple(int(c) for c in t_raw["chunk_periods"])
    w_raw = dict(raw["wmcahn_config"])
    top = dict(raw)
    top["titans_config"] = TitansHopeConfig(**t_raw)
    top["wmcahn_config"] = WhitenedSequenceMemoryConfig(**w_raw)
    sub_cls = {
        "dp_config": DpBudgetConfig,
        "pam_config": PamAssociativeConfig,
        "regime_config": ExpandingRegimeConfig,
        "macro_sr_config": MacroSRConfig,
        "retry_config": RetryPomdpConfig,
        "object_slot_config": ObjectSlotConfig,
        "object_identity_config": ObjectIdentityConfig,
        "relational_rule_config": RelationalRuleConfig,
        "stratified_novelty_config": StratifiedNoveltyConfig,
        "product_key_config": ProductKeyMemoryConfig,
        "rnn_successor_config": RnnSuccessorConfig,
        "path_vector_config": PathVectorConfig,
        "hybrid_rslds_config": OnlineHybridRsldsConfig,
    }
    for k, cls in sub_cls.items():
        if k in top and top[k] is not None and isinstance(top[k], Mapping):
            top[k] = cls(**dict(top[k]))
    return MemoryHierarchyConfig(**top)


def load_hierarchy_checkpoint(
    path: Union[str, Path],
    *,
    optim: Optional[optax.GradientTransformation] = None,
    key: Optional[PRNGKeyArray] = None,
) -> LoadedHierarchyCheckpoint:
    """Restore a complete 3-tier checkpoint saved by `save_hierarchy_checkpoint`."""
    ckpt_dir = Path(path)
    loaded = GraphModel.load_checkpoint(ckpt_dir, key=key, optim=optim)
    hier_json = json.loads((ckpt_dir / "memory_hierarchy.json").read_text())
    nodes = tuple(hier_json["latent_nodes"])
    obs_node = hier_json.get("obs_node", "obs")
    hcfg = _reconstruct_hierarchy_config(hier_json["config"])

    skeleton, _, resolved_hcfg = init_memory_hierarchy(
        loaded.model, latent_nodes=nodes, config=hcfg, obs_node=obs_node, key=key or jr.PRNGKey(0),
    )
    hier_state = eqx.tree_deserialise_leaves(ckpt_dir / "memory_hierarchy.eqx", skeleton)
    return LoadedHierarchyCheckpoint(
        model=loaded.model,
        hier_state=hier_state,
        latent_nodes=nodes,
        hier_config=resolved_hcfg,
        metadata=loaded.metadata,
        opt_state=loaded.opt_state,
    )


def reset_hierarchy_trajectory(hier_state: MemoryHierarchyState, model: GraphModel) -> MemoryHierarchyState:
    """Reset transient per-episode hidden states (`states`, `eligibility`, `has_prev`,
    and episode traces in optional DP-PAM / Discrete AIF / Object Slots bundles)
    while preserving all learned Tier-2, Tier-3, regime, Macro-SR, and object-type memories."""
    new_dp_pam = (
        DpPamBundle(
            dp_budget=hier_state.dp_pam.dp_budget,
            pam=reset_pam_episode_trace(hier_state.dp_pam.pam),
        )
        if hier_state.dp_pam is not None
        else None
    )
    new_daif = (
        DiscreteAifBundle(
            regime=hier_state.discrete_aif.regime,
            macro_sr=hier_state.discrete_aif.macro_sr,
            prev_belief=jnp.zeros_like(hier_state.discrete_aif.prev_belief),
            retry=(
                reset_retry_attempt(hier_state.discrete_aif.retry)
                if hier_state.discrete_aif.retry is not None
                else None
            ),
        )
        if hier_state.discrete_aif is not None
        else None
    )
    new_obj = (
        ObjectSlotsBundle(
            slots=hier_state.object_slots.slots,
            identities=hier_state.object_slots.identities,
            relations=hier_state.object_slots.relations,
            prev_feature_map=jnp.zeros_like(hier_state.object_slots.prev_feature_map),
        )
        if hier_state.object_slots is not None
        else None
    )
    new_strat = (
        StratifiedNoveltyState(
            low_mean=hier_state.stratified_novelty.low_mean,
            low_var=hier_state.stratified_novelty.low_var,
            high_mean=hier_state.stratified_novelty.high_mean,
            high_var=hier_state.stratified_novelty.high_var,
            prev_total=jnp.asarray(0.0, dtype=jnp.float32),
            steps=hier_state.stratified_novelty.steps,
        )
        if hier_state.stratified_novelty is not None
        else None
    )
    new_rnn_sr = (
        WhitenedRnnSuccessorState(
            J=hier_state.rnn_successor.J,
            activity_trace=hier_state.rnn_successor.activity_trace,
            prev_phi=jnp.zeros_like(hier_state.rnn_successor.prev_phi),
            has_prev=jnp.asarray(False),
            steps=hier_state.rnn_successor.steps,
        )
        if hier_state.rnn_successor is not None
        else None
    )
    new_pv = (
        PathVectorPolicyState(
            encoder_proj=hier_state.path_vector.encoder_proj,
            encoder_bias=hier_state.path_vector.encoder_bias,
            trial_path=jnp.zeros_like(hier_state.path_vector.trial_path),
            policy_vec=hier_state.path_vector.policy_vec,
            btsp_mask=hier_state.path_vector.btsp_mask,
            btsp_timer=hier_state.path_vector.btsp_timer,
            steps=hier_state.path_vector.steps,
        )
        if hier_state.path_vector is not None
        else None
    )
    new_rslds = (
        OnlineHybridRsldsState(
            active_mask=hier_state.hybrid_rslds.active_mask,
            W_bound=hier_state.hybrid_rslds.W_bound,
            b_bound=hier_state.hybrid_rslds.b_bound,
            dyn_weights=hier_state.hybrid_rslds.dyn_weights,
            dyn_cov=hier_state.hybrid_rslds.dyn_cov,
            mode_centers=hier_state.hybrid_rslds.mode_centers,
            mode_visits=hier_state.hybrid_rslds.mode_visits,
            curr_mode=hier_state.hybrid_rslds.curr_mode,
            dwell_steps=jnp.asarray(0, dtype=jnp.int32),
            steps=hier_state.hybrid_rslds.steps,
        )
        if hier_state.hybrid_rslds is not None
        else None
    )
    return eqx.tree_at(
        lambda h: (
            h.states, h.eligibility, h.has_prev, h.prev_obs,
            h.dp_pam, h.discrete_aif, h.object_slots,
            h.stratified_novelty, h.rnn_successor, h.path_vector, h.hybrid_rslds,
        ),
        hier_state,
        (
            GraphModel.zero_activities(model.config),
            model.zero_eligibility_state(),
            jnp.asarray(False),
            jnp.zeros_like(hier_state.prev_obs),
            new_dp_pam,
            new_daif,
            new_obj,
            new_strat,
            new_rnn_sr,
            new_pv,
            new_rslds,
        ),
        is_leaf=lambda x: x is None,
    )


def refresh_memory_hierarchy(
    model: GraphModel,
    hier_state: MemoryHierarchyState,
    latent_nodes: Sequence[str],
    config: MemoryHierarchyConfig = MemoryHierarchyConfig(),
    *,
    activity_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: Optional[int] = None,
    obs_node: str = "obs",
) -> MemoryHierarchyState:
    """Re-encode Tier-3 W-MCAHN observation anchors through updated `model` weights."""
    steps_eff = recommended_n_infer_steps(model) if n_infer_steps is None else int(n_infer_steps)
    closed_gates = {
        s.name: jnp.asarray(0.0, dtype=jnp.float32)
        for s in model.config.node_specs
        if model.nodes[s.name].supports_adaptive_gate
    } or None
    wm_refreshed = refresh_whitened_sequence_memory(
        model,
        hier_state.wmcahn,
        latent_nodes,
        mem_config=config.wmcahn_config,
        activity_optim=activity_optim,
        n_infer_steps=steps_eff,
        obs_node=obs_node,
        modulator_gates=closed_gates,
        action_key_scale=1.0 if config.action_key_scale is None else float(config.action_key_scale),
    )
    return eqx.tree_at(lambda h: h.wmcahn, hier_state, wm_refreshed)


def make_memory_hierarchy_step(
    activity_optim: optax.GradientTransformation,
    latent_nodes: Sequence[str],
    config: MemoryHierarchyConfig = MemoryHierarchyConfig(),
    *,
    param_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: Optional[int] = None,
    obs_node: str = "obs",
    future_horizons: Sequence[int] = (),
    pc_weight: float = 1.0,
    future_weight: float = 1.0,
    future_weights: Optional[Mapping[int, float]] = None,
    prior_align_weight: float = 0.0,
):
    """Build a single JIT-compiled online step executing the full 3-tier hierarchy.

    Automatically uses tPC-E eligibility traces (`param_grad_traced`) whenever
    any node in `model` has `supports_trace == True`, and optionally blends
    delayed multi-horizon forecast gradients when `future_horizons` is non-empty
    (pass `anchors` and `valid` from `HierarchyStateHistory`).
    """
    nodes = tuple(latent_nodes)
    horizons = tuple(sorted({int(h) for h in future_horizons}))
    if horizons and horizons[0] < 1:
        raise ValueError(f"future_horizons must be positive ints, got {horizons}")
    fw_map = dict(future_weights or {})
    h_weights = {h: float(fw_map.get(h, 1.0)) * float(future_weight) for h in horizons}

    @eqx.filter_jit
    def step(
        model: GraphModel,
        hier_state: MemoryHierarchyState,
        observation: Mapping[str, Array],
        *,
        param_opt_state=None,
        control_input: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        anchors: Optional[Mapping[int, States]] = None,
        valid: Optional[Mapping[int, Array]] = None,
        control_seqs: Optional[Mapping[int, Array]] = None,
        utility: Optional[Array] = None,
        outcome_probs: Optional[Array] = None,
        done: Optional[Array] = None,
    ):
        steps_eff = recommended_n_infer_steps(model) if n_infer_steps is None else int(n_infer_steps)
        states_prev = hier_state.states
        has_prev = hier_state.has_prev
        obs_curr = observation[obs_node]

        # 1. Tier 1 unassisted prior & online adaptive surprise gates
        st_prior = model.init_activities(states_prev, control_input, observation, "td")
        _, y_hat_t1 = model.predict(states_prev, st_prior, control_input, observation)
        intero_name = config.intero_node
        has_intero = (intero_name is not None) and (intero_name in observation) and (intero_name in y_hat_t1)
        intero_w = float(config.intero_surprise_weight)
        tier1_obs_mse = jnp.mean((obs_curr - y_hat_t1[obs_node]) ** 2)
        tier1_mse = (
            tier1_obs_mse + intero_w * jnp.mean((observation[intero_name] - y_hat_t1[intero_name]) ** 2)
            if has_intero
            else tier1_obs_mse
        )

        gates, raw_errors = compute_surprise_gates(
            model, hier_state.surprise, observation, y_hat_t1,
            z_threshold=config.surprise_z_threshold,
            z_temp=config.surprise_z_temp,
            warmup_steps=config.surprise_warmup_steps,
        )
        surp_next = update_surprise_state(
            hier_state.surprise, raw_errors, gates, ewma_decay=config.surprise_ewma_decay,
        )
        surp_next = jax.tree_util.tree_map(lambda a, b: jnp.where(has_prev, a, b), surp_next, hier_state.surprise)
        mod_gates = gates if gates else None
        max_gate = max(gates.values()) if gates else jnp.asarray(0.0, dtype=jnp.float32)

        energy_before = model.energy_fn(states_prev, st_prior, observation, control_input, modulator_gates=mod_gates)
        z_prev = pack_context(states_prev, nodes)
        # Action-conditioned key `(z_prev, action_scale * control_input)` when enabled & action_dim > 0
        use_act_key = (
            config.action_key_conditioning
            and (model.config.input_size > 0)
            and (hier_state.wmcahn.keys.shape[1] > z_prev.shape[0])
        )
        if use_act_key:
            ctrl_vec = (
                jnp.zeros((model.config.input_size,), dtype=z_prev.dtype)
                if control_input is None
                else jnp.reshape(jnp.asarray(control_input, dtype=z_prev.dtype), (model.config.input_size,))
            )
            act_scale = 1.0 if config.action_key_scale is None else float(config.action_key_scale)
            mem_key = jnp.concatenate([z_prev, act_scale * ctrl_vec])
        else:
            mem_key = z_prev

        # 2. Query Tier 2 (Titans/HOPE CMS)
        t2_res = query_titans_hope_memory(hier_state.titans, mem_key, config.titans_config)
        _, y_hat_t2_all = _decode_latent_to_obs(
            model, states_prev, t2_res.value, nodes, control_input=control_input,
            obs_node=obs_node, return_all_y_hat=True,
        )
        y_hat_t2 = y_hat_t2_all[obs_node]
        tier2_obs_mse = jnp.mean((obs_curr - y_hat_t2) ** 2)
        tier2_mse = (
            tier2_obs_mse + intero_w * jnp.mean((observation[intero_name] - y_hat_t2_all[intero_name]) ** 2)
            if has_intero
            else tier2_obs_mse
        )

        # 2b. Optional Tier-2.5 Product-Key Sparse Semantic Memory+ query
        use_pk = config.enable_product_key and (hier_state.product_key is not None)
        pk_res = None
        tier25_mse = jnp.asarray(0.0, dtype=jnp.float32)
        y_hat_t25 = y_hat_t1[obs_node]
        if use_pk:
            pk_res = query_product_key_memory(hier_state.product_key, mem_key, config.product_key_config)
            _, y_hat_t25_all = _decode_latent_to_obs(
                model, states_prev, pk_res.value, nodes, control_input=control_input,
                obs_node=obs_node, return_all_y_hat=True,
            )
            y_hat_t25 = y_hat_t25_all[obs_node]
            t25_obs_mse = jnp.mean((obs_curr - y_hat_t25) ** 2)
            tier25_mse = (
                t25_obs_mse + intero_w * jnp.mean((observation[intero_name] - y_hat_t25_all[intero_name]) ** 2)
                if has_intero
                else t25_obs_mse
            )

        # 3. Query Tier 3 (Upgraded W-MCAHN) using residual lower-tier error
        best_lower_mse = jnp.minimum(
            tier1_mse,
            jnp.where(jnp.asarray(config.enable_titans_hope) & t2_res.ready, tier2_mse, tier1_mse),
        )
        wm_state = hier_state.wmcahn
        wm_upd_surp, surprise_z, is_surprising = _update_online_surprise(
            wm_state, best_lower_mse, config.wmcahn_config,
        )
        wm_state = jax.tree_util.tree_map(lambda a, b: jnp.where(has_prev, a, b), wm_upd_surp, wm_state)

        t3_res = query_whitened_sequence_memory(wm_state, mem_key, config.wmcahn_config, key=key)
        t3_hit = jnp.asarray(config.enable_wmcahn) & t3_res.hit & has_prev
        _, y_hat_t3_all = _decode_latent_to_obs(
            model, states_prev, t3_res.value, nodes, control_input=control_input,
            obs_node=obs_node, return_all_y_hat=True,
        )
        y_hat_t3 = y_hat_t3_all[obs_node]
        tier3_obs_mse = jnp.mean((obs_curr - y_hat_t3) ** 2)
        tier3_mse = (
            tier3_obs_mse + intero_w * jnp.mean((observation[intero_name] - y_hat_t3_all[intero_name]) ** 2)
            if has_intero
            else tier3_obs_mse
        )

        # 4. Confidence- & online-trust-arbitrated routing across the 3 tiers (strictly causal)
        t2_beats_t1 = (
            jnp.asarray(config.enable_titans_hope)
            & t2_res.ready
            & has_prev
            & (hier_state.tier2_err_ewma < hier_state.tier1_err_ewma * 0.98)
        )
        t3_warmup = hier_state.tier3_hit_count < jnp.asarray(2, dtype=jnp.int32)
        t3_high_conf = t3_res.confidence >= jnp.asarray(config.tier3_override_similarity, dtype=jnp.float32)
        t3_trust_ratio = jnp.where(
            t3_warmup,
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.clip(
                (hier_state.tier1_on_t3_err_ewma + 1e-6) / (hier_state.tier3_hit_err_ewma + 1e-6),
                0.0, 1.0,
            ),
        )
        t3_trusted = (
            t3_warmup
            | (hier_state.tier3_hit_err_ewma <= hier_state.tier1_on_t3_err_ewma * 1.05)
            | t3_high_conf
        )
        use_t3 = t3_hit & (t3_trusted if config.adaptive_tier3_trust else jnp.asarray(True))
        use_t2 = (~use_t3) & t2_beats_t1

        active_tier = jnp.where(
            use_t3, jnp.asarray(2, dtype=jnp.int32),
            jnp.where(use_t2, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
        )
        y_hat_combined = jnp.where(use_t3, y_hat_t3, jnp.where(use_t2, y_hat_t2, y_hat_t1[obs_node]))
        combined_mse = jnp.where(use_t3, tier3_mse, jnp.where(use_t2, tier2_mse, tier1_mse))

        # Build soft external_priors from winning memory tier (0 precision when Tier 1 leads)
        sim_th = float(config.wmcahn_config.similarity_threshold or 0.75)
        t3_conf_scale = jnp.clip(
            (t3_res.confidence - sim_th) / jnp.maximum(1.0 - sim_th, 1e-4),
            0.0, 1.0,
        )
        t3_trust_eff = jnp.where(t3_high_conf, jnp.asarray(1.0, dtype=jnp.float32), t3_trust_ratio)
        prec_t3 = config.wmcahn_config.prior_precision * (0.25 + 0.75 * t3_conf_scale) * (
            t3_trust_eff if config.adaptive_tier3_trust else jnp.asarray(1.0, dtype=jnp.float32)
        )
        prec_t2 = jnp.asarray(config.titans_config.prior_precision, dtype=jnp.float32)
        eff_prec = jnp.where(use_t3, prec_t3, jnp.where(use_t2, prec_t2, 0.0))
        target_vec = jnp.where(use_t3, t3_res.value, t2_res.value)
        target_ctx = unpack_context(model, target_vec, nodes)
        ext_priors = {n: (target_ctx[n], eff_prec) for n in nodes}

        # 5. Settle Tier-1 GraphModel states (with optional PC-ALM duals)
        if model._has_alm():
            states_curr, alm_duals = model.settle_scan(
                activity_optim, states_prev, observation, control_input,
                n_steps=steps_eff, modulator_gates=mod_gates, external_priors=ext_priors,
                return_alm_duals=True,
            )
        else:
            states_curr = model.settle_scan(
                activity_optim, states_prev, observation, control_input,
                n_steps=steps_eff, modulator_gates=mod_gates, external_priors=ext_priors,
            )
            alm_duals = None

        # 5b. Optional Layer-Stratified Hierarchical Novelty & ART Vigilance Guard
        next_strat = hier_state.stratified_novelty
        strat_res = None
        vigilance_scale = jnp.asarray(1.0, dtype=jnp.float32)
        if config.enable_stratified_novelty and hier_state.stratified_novelty is not None:
            e_low, e_mid, e_high, _ = model.stratified_energies(
                states_prev, states_curr, observation, control_input, modulator_gates=mod_gates,
            )
            strat_upd, strat_res = update_stratified_novelty(
                hier_state.stratified_novelty, e_low, e_mid, e_high, config.stratified_novelty_config,
            )
            next_strat = jax.tree_util.tree_map(
                lambda a, b: jnp.where(has_prev, a, b), strat_upd, hier_state.stratified_novelty,
            )
            vigilance_scale = jnp.where(has_prev, strat_res.plasticity_scale, jnp.asarray(1.0, dtype=jnp.float32))
        eff_states_curr = model.prospective_states(states_prev, states_curr)
        _, y_hat_after_dict = model.predict(
            states_prev, eff_states_curr, control_input, observation, modulator_gates=mod_gates,
        )
        energy_after = model.energy_fn(
            states_prev, states_curr, observation, control_input, modulator_gates=mod_gates,
        )
        z_curr = pack_context(states_curr, nodes)
        obs_precs = model.predict_precisions(states_curr, observation, modulator_gates=mod_gates)
        obs_prec_map = obs_precs.get(obs_node, {}).get("td", jnp.ones_like(obs_curr))
        obs_ambig = model.expected_ambiguity(
            states_curr, observation, nodes=(obs_node,), modulator_gates=mod_gates,
        ).get(obs_node, jnp.asarray(0.0, dtype=jnp.float32))

        # 6. Eligibility trace update + optional Tier-1 neocortical weight update (+ future loss)
        has_traced = any(n.supports_trace for n in model.nodes.values())
        if has_traced:
            elig_next = model.update_eligibility_state(
                hier_state.eligibility, states_prev, states_curr, control_input, observation=observation,
            )
        else:
            elig_next = hier_state.eligibility

        forecasts: Dict[int, Dict[str, Array]] = {}
        future_losses: Dict[int, Array] = {}

        if param_optim is not None and param_opt_state is not None:
            if has_traced:
                grads_pc = model.param_grad_traced(
                    elig_next, states_prev, states_curr, observation, control_input,
                    modulator_gates=mod_gates, alm_duals=alm_duals,
                )
            else:
                grads_pc = model.param_grad(
                    states_prev, states_curr, observation, control_input,
                    modulator_gates=mod_gates, alm_duals=alm_duals,
                )
            if prior_align_weight > 0.0:
                closed_g = {n: jnp.asarray(0.0, dtype=jnp.float32) for n in (mod_gates or {})} or None
                def _prior_align_loss(m):
                    sn = m.init_activities(states_prev, control_input, None, "td", modulator_gates=closed_g)
                    _, yh = m.predict(states_prev, sn, control_input, None, modulator_gates=closed_g)
                    loss = 0.5 * jnp.sum((obs_curr - yh[obs_node]) ** 2)
                    if has_intero:
                        loss = loss + 0.5 * intero_w * jnp.sum((observation[intero_name] - yh[intero_name]) ** 2)
                    return jnp.where(has_prev, loss, 0.0)
                grads_pa = eqx.filter_grad(_prior_align_loss)(model)
                grads_pc = jax.tree_util.tree_map(lambda a, b: a + float(prior_align_weight) * b, grads_pc, grads_pa)

            if horizons:
                if anchors is None or valid is None:
                    raise ValueError("`anchors` and `valid` must be supplied when `future_horizons` is non-empty.")
                closed_g_f = {n: jnp.asarray(0.0, dtype=jnp.float32) for n in (mod_gates or {})} or None

                def fut_loss_fn(m):
                    return _future_loss_one(
                        m, anchors, valid, observation, control_input, horizons, h_weights,
                        control_seqs=control_seqs, modulator_gates=closed_g_f,
                    )

                (_, (forecasts, future_losses)), grads_f = eqx.filter_value_and_grad(fut_loss_fn, has_aux=True)(model)
                grads = jax.tree_util.tree_map(lambda a, b: pc_weight * a + b, grads_pc, grads_f)
            else:
                grads = grads_pc
            if config.enable_stratified_novelty and hier_state.stratified_novelty is not None:
                grads = jax.tree_util.tree_map(
                    lambda g: g * vigilance_scale if eqx.is_inexact_array(g) else g,
                    grads,
                )
            updates, param_opt_state = param_optim.update(grads, param_opt_state, model)
            model = eqx.apply_updates(model, updates).postprocess_params()
        elif horizons and anchors is not None and valid is not None:
            closed_g_f = {n: jnp.asarray(0.0, dtype=jnp.float32) for n in (mod_gates or {})} or None
            _, (forecasts, future_losses) = _future_loss_one(
                model, anchors, valid, observation, control_input, horizons, h_weights,
                control_seqs=control_seqs, modulator_gates=closed_g_f,
            )

        # 7. Update Tier 2 (Titans/HOPE CMS) online with surprise signal (action-conditioned key)
        surp_sig = jnp.maximum(max_gate, jax.nn.sigmoid(surprise_z - 1.0))
        if config.enable_titans_hope:
            titans_next, t2_lat_mse = update_titans_hope_memory(
                hier_state.titans, mem_key, z_curr, config.titans_config,
                surprise_gate=surp_sig, should_update=has_prev,
            )
        else:
            titans_next = hier_state.titans
            t2_lat_mse = jnp.asarray(0.0, dtype=jnp.float32)

        # 7b. Update optional Tier-2.5 Product-Key Sparse Semantic Memory+
        next_pk = hier_state.product_key
        t25_lat_mse = jnp.asarray(0.0, dtype=jnp.float32)
        if use_pk:
            next_pk, t25_lat_mse = update_product_key_memory(
                hier_state.product_key, mem_key, z_curr, config.product_key_config,
                surprise_gate=surp_sig, should_update=has_prev,
            )

        # 8. Update Tier 3 (W-MCAHN: reconsolidate + stale-slot pruning, residual-gated or DP-PAM write, TTL decay)
        use_dp_pam = config.enable_dp_pam and (hier_state.dp_pam is not None) and config.enable_wmcahn
        next_dp_pam = hier_state.dp_pam
        dp_allocated = jnp.asarray(False)
        pam_replay_loss = jnp.asarray(0.0, dtype=jnp.float32)

        if config.enable_wmcahn:
            t3_improved = t3_hit & (tier3_mse < best_lower_mse * 0.98)
            t3_mismatch = t3_hit & (tier3_mse > best_lower_mse * 1.05)
            wm_state = reconsolidate_whitened_sequence_memory(
                wm_state, t3_res.top_idx, t3_improved, config.wmcahn_config,
                penalize=t3_mismatch,
            )
            write_gate = has_prev
            if config.wmcahn_config.surprise_gated_writes:
                write_gate = write_gate & is_surprising
            if use_dp_pam:
                dp_cfg = config.dp_config
                pam_cfg = config.pam_config
                wm_state, dp_budget_next, dp_slot, dp_allocated = dp_novelty_write_whitened_sequence_memory(
                    wm_state,
                    hier_state.dp_pam.dp_budget,
                    mem_key,
                    z_curr,
                    best_lower_mse,
                    config.wmcahn_config,
                    dp_cfg,
                    should_write=write_gate,
                    obs_key=hier_state.prev_obs if config.cache_obs_anchors else None,
                    obs_val=obs_curr if config.cache_obs_anchors else None,
                )
                wm_state = decay_whitened_sequence_memory(wm_state, config.wmcahn_config)
                # Update PAM temporal co-occurrence graph weighted by free-energy salience
                slot_act = jnp.where(
                    write_gate,
                    jax.nn.one_hot(dp_slot, wm_state.keys.shape[0], dtype=jnp.float32),
                    t3_res.attn,
                )
                pam_next = update_pam_cooccurrence(
                    hier_state.dp_pam.pam,
                    slot_act,
                    wm_state.valid,
                    pam_cfg,
                    salience=1.0 + max_gate,
                    reset_trace=~has_prev,
                )
                # Interleaved low-surprise CLS replay from Tier-3 PAM into Tier-2 Titans/HOPE
                if config.enable_titans_hope and config.pam_replay_every > 0 and config.pam_replay_pairs > 0:
                    step_num = hier_state.steps + jnp.asarray(1, dtype=jnp.int32)
                    do_replay = (
                        has_prev
                        & ((step_num % int(config.pam_replay_every)) == 0)
                        & (max_gate < 0.5)
                        & (jnp.sum(wm_state.valid.astype(jnp.int32)) >= 2)
                    )
                    rep_key = jr.PRNGKey(0) if key is None else jr.fold_in(key, 777)
                    titans_next, pam_replay_loss = jax.lax.cond(
                        do_replay,
                        lambda args: replay_pam_to_titans_hope(
                            args[0], args[1], args[2], config.titans_config, pam_cfg,
                            key=rep_key, n_pairs=int(config.pam_replay_pairs),
                        ),
                        lambda args: (args[2], jnp.asarray(0.0, dtype=jnp.float32)),
                        (wm_state, pam_next, titans_next),
                    )
                next_dp_pam = DpPamBundle(dp_budget=dp_budget_next, pam=pam_next)
            else:
                wm_state = write_whitened_sequence_memory(
                    wm_state, mem_key, z_curr, best_lower_mse, config.wmcahn_config,
                    should_write=write_gate,
                    obs_key=hier_state.prev_obs if config.cache_obs_anchors else None,
                    obs_val=obs_curr if config.cache_obs_anchors else None,
                )
                wm_state = decay_whitened_sequence_memory(wm_state, config.wmcahn_config)
            wrote_t3 = write_gate & (best_lower_mse >= config.wmcahn_config.min_write_surprise)
        else:
            t3_improved = jnp.asarray(False)
            wrote_t3 = jnp.asarray(False)

        # Shared utility & 3-bin outcome summary for optional Discrete AIF / Relational Object extensions
        eff_utility = (
            jnp.asarray(utility, dtype=jnp.float32)
            if utility is not None
            else (
                jnp.reshape(observation[intero_name], (-1,))[0]
                if has_intero
                else -tier1_mse
            )
        )
        eff_done = jnp.asarray(False) if done is None else jnp.asarray(done, dtype=jnp.bool_)
        if outcome_probs is not None:
            eff_out_probs = jnp.asarray(outcome_probs, dtype=jnp.float32)
        else:
            # Smooth 3-bin [negative/shock, neutral, positive] outcome summary from utility
            eff_out_probs = jax.nn.softmax(
                jnp.stack([-2.0 * eff_utility, jnp.asarray(0.0, dtype=jnp.float32), 2.0 * eff_utility])
            )

        # 8b. Optional Orthogonal Nonparametric Discrete AIF (`ExpandingRegimeState` + `MacroSRState` + BMR)
        next_daif = hier_state.discrete_aif
        regime_spawned = jnp.asarray(False)
        bmr_merged = jnp.asarray(0, dtype=jnp.int32)
        regime_outcome_ig = jnp.asarray(0.0, dtype=jnp.float32)
        if config.enable_discrete_aif and hier_state.discrete_aif is not None:
            reg_cfg = config.regime_config
            sr_cfg = config.macro_sr_config
            act_idx = (
                jnp.argmax(jnp.reshape(control_input, (-1,))[: reg_cfg.num_actions]).astype(jnp.int32)
                if (control_input is not None and model.config.input_size > 0)
                else None
            )
            out_vec = eff_out_probs if eff_out_probs.shape[0] == reg_cfg.num_outcomes else None
            reg_next, reg_inf, regime_spawned = update_expanding_regime(
                hier_state.discrete_aif.regime,
                z_curr,
                reg_cfg,
                action_idx=act_idx,
                outcome_probs=out_vec,
                utility=eff_utility,
                prev_belief=hier_state.discrete_aif.prev_belief,
            )
            regime_outcome_ig = reg_inf.outcome_param_ig
            sr_next = update_macro_sr(
                hier_state.discrete_aif.macro_sr,
                hier_state.discrete_aif.prev_belief,
                reg_inf.belief,
                reg_next.active_mask,
                sr_cfg,
                utility=eff_utility,
                ambiguity=obs_ambig,
                done=eff_done | (~has_prev),
            )
            if config.bmr_every > 0:
                step_num = hier_state.steps + jnp.asarray(1, dtype=jnp.int32)
                do_bmr = (step_num % int(config.bmr_every)) == 0
                reg_next, bmr_merged = jax.lax.cond(
                    do_bmr,
                    lambda s: bmr_consolidate_regimes(s, reg_cfg, max_merges=4),
                    lambda s: (s, jnp.asarray(0, dtype=jnp.int32)),
                    reg_next,
                )
            next_daif = DiscreteAifBundle(
                regime=reg_next,
                macro_sr=sr_next,
                prev_belief=jnp.where(eff_done, jnp.zeros_like(reg_inf.belief), reg_inf.belief),
                retry=hier_state.discrete_aif.retry,
            )

        # 8c. Optional Topology-Agnostic Salience-Gated Object Slots + Identity iMM + Local Relations
        next_obj = hier_state.object_slots
        obj_scene_summary: Optional[Array] = None
        if config.enable_object_slots and hier_state.object_slots is not None:
            slot_node = config.object_slot_node
            curr_fm = observation[slot_node] if slot_node in observation else states_curr[slot_node]
            if curr_fm.ndim == 3:
                if slot_node == obs_node:
                    tok_f, tok_c, tok_s = spatial_map_to_tokens(
                        curr_fm,
                        pred_error_map=obs_curr - y_hat_t1[obs_node],
                        precision_map=obs_prec_map,
                    )
                else:
                    tok_f, tok_c, tok_s = spatial_map_to_tokens(
                        curr_fm,
                        prev_feature_map=jnp.where(has_prev, hier_state.object_slots.prev_feature_map, curr_fm),
                    )
            else:
                tok_f = jnp.reshape(curr_fm, (1, -1))
                tok_c = None
                tok_s = jnp.ones((1,), dtype=curr_fm.dtype)

            slots_next, _, _ = update_object_slots(
                hier_state.object_slots.slots,
                tok_f,
                tok_c,
                salience=tok_s,
                config=config.object_slot_config,
            )
            ids_next, type_probs = infer_and_update_object_identities(
                hier_state.object_slots.identities,
                slots_next,
                config=config.object_identity_config,
            )
            rels = extract_slot_local_relations(slots_next, type_probs)
            obj_scene_summary = rels.scene_summary
            rel_next = hier_state.object_slots.relations
            if rel_next is not None and config.relational_rule_config is not None:
                if eff_out_probs.shape[0] == config.relational_rule_config.num_outcomes:
                    rel_next = update_relational_rules(
                        rel_next, type_probs, rels, slots_next, eff_out_probs, config.relational_rule_config,
                    )
            next_obj = ObjectSlotsBundle(
                slots=slots_next,
                identities=ids_next,
                relations=rel_next,
                prev_feature_map=curr_fm,
            )

        # 8d. Optional Single-Matrix Flexible-Horizon RNN-S (Fang et al., 2023)
        next_rnn_sr = hier_state.rnn_successor
        rnn_sr_mse = jnp.asarray(0.0, dtype=jnp.float32)
        rnn_sr_gamma_r = jnp.asarray(0.85, dtype=jnp.float32)
        if config.enable_rnn_successor and hier_state.rnn_successor is not None:
            prec_mat = (
                wm_state.precision
                if (config.enable_wmcahn and wm_state.precision.shape == (z_curr.shape[0], z_curr.shape[0]))
                else None
            )
            next_rnn_sr, rnn_sr_mse = update_rnn_successor(
                hier_state.rnn_successor,
                z_curr,
                config.rnn_successor_config,
                precision_matrix=prec_mat,
                done=eff_done,
            )
            rnn_sr_gamma_r = adaptive_horizon_gamma(surprise_z)

        # 8e. Optional Non-Hebbian HD Path Vector Policy & BTSP Windows (Pang & Recanatesi, 2025)
        next_pv = hier_state.path_vector
        if config.enable_path_vector and hier_state.path_vector is not None:
            has_explicit_rew = (utility is not None) or has_intero
            pv_rew = eff_utility if has_explicit_rew else jnp.asarray(0.0, dtype=jnp.float32)
            pv_key = None if key is None else jr.fold_in(key, 888)
            next_pv = update_path_vector_policy(
                hier_state.path_vector,
                z_curr,
                config.path_vector_config,
                reward=jnp.where(has_prev, pv_rew, jnp.asarray(0.0, dtype=jnp.float32)),
                write_gate=has_prev,
                done=eff_done,
                key=pv_key,
            )

        # 8f. Optional Online B=1 Nonparametric Hybrid rSLDS + First-Exit Semi-MDP (Collis et al., 2024)
        next_rslds = hier_state.hybrid_rslds
        rslds_res = None
        if config.enable_hybrid_rslds and hier_state.hybrid_rslds is not None:
            if model.config.input_size > 0 and control_input is not None:
                a_rslds = jnp.reshape(jnp.asarray(control_input, dtype=jnp.float32), (model.config.input_size,))
            elif model.config.input_size > 0:
                a_rslds = jnp.zeros((model.config.input_size,), dtype=jnp.float32)
            else:
                a_rslds = jnp.zeros((1,), dtype=jnp.float32)
            rslds_upd, rslds_res = update_online_hybrid_rslds(
                hier_state.hybrid_rslds, z_prev, a_rslds, z_curr, config.hybrid_rslds_config,
            )
            next_rslds = jax.tree_util.tree_map(
                lambda a, b: jnp.where(has_prev, a, b), rslds_upd, hier_state.hybrid_rslds,
            )

        # 9. Update running Tier-1 vs Tier-2 & Tier-3 causal trust trackers (only when has_prev=True)
        rho = jnp.asarray(config.tier_ewma_decay, dtype=jnp.float32)
        first_trans = has_prev & (hier_state.steps == 1)
        t1_ewma_upd = jnp.where(first_trans, tier1_mse, (1.0 - rho) * hier_state.tier1_err_ewma + rho * tier1_mse)
        t2_ewma_upd = jnp.where(first_trans, tier2_mse, (1.0 - rho) * hier_state.tier2_err_ewma + rho * tier2_mse)
        t1_ewma = jnp.where(has_prev, t1_ewma_upd, hier_state.tier1_err_ewma)
        t2_ewma = jnp.where(has_prev, t2_ewma_upd, hier_state.tier2_err_ewma)

        rho_t3 = jnp.asarray(min(0.25, max(0.15, float(config.tier_ewma_decay) * 2.0)), dtype=jnp.float32)
        first_t3_hit = t3_hit & (hier_state.tier3_hit_count == 0)
        t3_err_next = jnp.where(
            t3_hit,
            jnp.where(first_t3_hit, tier3_mse, (1.0 - rho_t3) * hier_state.tier3_hit_err_ewma + rho_t3 * tier3_mse),
            hier_state.tier3_hit_err_ewma,
        )
        t1_on_t3_next = jnp.where(
            t3_hit,
            jnp.where(first_t3_hit, best_lower_mse, (1.0 - rho_t3) * hier_state.tier1_on_t3_err_ewma + rho_t3 * best_lower_mse),
            hier_state.tier1_on_t3_err_ewma,
        )
        t3_cnt_next = hier_state.tier3_hit_count + jnp.where(t3_hit, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32))

        next_hier = MemoryHierarchyState(
            titans=titans_next,
            wmcahn=wm_state,
            surprise=surp_next,
            eligibility=elig_next,
            states=states_curr,
            prev_obs=obs_curr,
            has_prev=jnp.asarray(True),
            tier1_err_ewma=t1_ewma,
            tier2_err_ewma=t2_ewma,
            tier3_hit_err_ewma=t3_err_next,
            tier1_on_t3_err_ewma=t1_on_t3_next,
            tier3_hit_count=t3_cnt_next,
            steps=hier_state.steps + jnp.asarray(1, dtype=jnp.int32),
            dp_pam=next_dp_pam,
            discrete_aif=next_daif,
            object_slots=next_obj,
            stratified_novelty=next_strat,
            product_key=next_pk,
            rnn_successor=next_rnn_sr,
            path_vector=next_pv,
            hybrid_rslds=next_rslds,
        )
        info = {
            "tier1_mse": tier1_mse,
            "tier2_mse": tier2_mse,
            "tier3_mse": tier3_mse,
            "combined_mse": combined_mse,
            "active_tier": active_tier,
            "tier2_latent_mse": t2_lat_mse,
            "tier2_block_weights": t2_res.block_weights,
            "tier3_hit": t3_hit,
            "tier3_trust": t3_trust_ratio,
            "tier3_confidence": t3_res.confidence,
            "tier3_improved": t3_improved,
            "tier3_wrote_slot": wrote_t3,
            "surprise_z": surprise_z,
            "max_gate": max_gate,
            "energy_before": energy_before,
            "energy_after": energy_after,
            "y_hat_combined": y_hat_combined,
            "y_hat_after": y_hat_after_dict[obs_node],
            "obs_precision": obs_prec_map,
            "obs_expected_ambiguity": obs_ambig,
            "forecasts": forecasts,
            "future_losses": future_losses,
        }
        if next_dp_pam is not None:
            info["dp_allocated"] = dp_allocated
            info["dp_temperature"] = next_dp_pam.dp_budget.temperature
            info["dp_active_budget"] = next_dp_pam.dp_budget.current_budget
            info["pam_replay_loss"] = pam_replay_loss
        if next_daif is not None:
            info["regime_belief"] = next_daif.prev_belief
            info["regime_active_count"] = jnp.sum(next_daif.regime.active_mask.astype(jnp.int32))
            info["regime_spawned"] = regime_spawned
            info["regime_outcome_ig"] = regime_outcome_ig
            info["bmr_merged"] = bmr_merged
        if next_obj is not None:
            info["object_active_slots"] = jnp.sum(next_obj.slots.active_mask.astype(jnp.int32))
            info["object_active_types"] = jnp.sum(next_obj.identities.active_mask.astype(jnp.int32))
            if obj_scene_summary is not None:
                info["object_scene_summary"] = obj_scene_summary
        if next_strat is not None and strat_res is not None:
            info["strat_e_low"] = strat_res.e_low
            info["strat_e_high"] = strat_res.e_high
            info["strat_z_low"] = strat_res.z_low
            info["strat_z_high"] = strat_res.z_high
            info["vigilance_plasticity_scale"] = vigilance_scale
        if next_pk is not None and pk_res is not None:
            info["tier25_mse"] = tier25_mse
            info["tier25_latent_mse"] = t25_lat_mse
            info["tier25_confidence"] = pk_res.confidence
            info["y_hat_t25"] = y_hat_t25
        if next_rnn_sr is not None:
            info["rnn_sr_mse"] = rnn_sr_mse
            info["rnn_sr_gamma_r"] = rnn_sr_gamma_r
        if next_pv is not None:
            info["path_vector_norm"] = jnp.linalg.norm(next_pv.policy_vec)
        if next_rslds is not None and rslds_res is not None:
            info["rslds_mode"] = rslds_res.active_mode
            info["rslds_active_modes"] = jnp.sum(next_rslds.active_mask.astype(jnp.int32))
            info["rslds_semi_mdp_wakeup"] = jnp.where(has_prev, rslds_res.semi_mdp_wakeup, jnp.asarray(False))
            info["rslds_pred_mse"] = jnp.where(has_prev, rslds_res.pred_mse, jnp.asarray(0.0, dtype=jnp.float32))
        return model, param_opt_state, next_hier, info

    return step
