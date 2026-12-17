r"""memory/episodic.py

Automatic Modern-Hopfield Episodic Memory for Orthogonal DPC + `tPC-H`
(`GraphModel`).

Replaces DPC's manual, offline 1-layer linear PCN memory (Jiang & Rao, 2024,
Eqs. 31–36) with a pure-JAX, GPU-accelerated, fixed-capacity hetero-associative
Modern Continuous Hopfield Network (Ramsauer et al., 2020) featuring:

1. **Factorised Episodic Tuples:** Binds an onset sensory/latent cue
   $\mathbf{k} \in \mathbb{R}^{d_k}$ (e.g. `obs` or lowest hidden state $\hat{z}_{\text{low}, t_0}$)
   to the settled context + dynamics vector
   $\mathbf{v} = [\hat{s};\, \hat{\mathbf{r}}^h] \in \mathbb{R}^{d_v}$
   (disambiguating initial `tPC-H` context AND reconfiguring DPC transition
   dynamics in a single vector!).
2. **Modern Hopfield Retrieval:**
   $$\mathbf{a} = \operatorname{softmax}\!\big(\beta \cdot \operatorname{sim}(\mathbf{K}, \mathbf{q})\big), \qquad
     \tilde{\mathbf{v}} = \sum_{i=1}^{C} a_i \mathbf{v}_i$$
   with exponential capacity, 1-shot writes, zero catastrophic forgetting, and
   confidence gating (`max(sim) >= similarity_threshold`).
3. **Surprise-Initialised TTL, Decay & Reconsolidation:**
   - New episodes receive initial $\text{TTL} = \text{ttl\_base} + \text{ttl\_surprise\_scale} \cdot \text{surprise}$.
   - Every step decays $\text{TTL} \leftarrow \gamma \cdot \text{TTL} - \delta$ and evicts expired entries (or lowest-TTL slot when full).
   - When a recalled episode reduces prediction error on the following frame,
     its TTL is boosted and `recall_count` incremented (**reconsolidation**).
4. **Automatic Online Segmentation & Replay Consolidation:**
   - `make_episodic_step` runs inside `jax.jit` / `jax.lax.scan`, automatically
     recording segments at surprise/regime boundaries, recalling matching
     episodes as precision-weighted priors during settling, and reconsolidating
     helpful hits.
   - `recall_sequence` performs cue-triggered open-loop sequence recall from a
     single starting frame (generalising DPC Fig. 5 & SI Fig. B).
   - `consolidate_replay` samples high-priority episodes, unrolls them
     generatively through `GraphModel`, and applies slow neocortical weight
     consolidation updates.
"""

from dataclasses import dataclass
from math import prod
from typing import Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array

from pc_nox.models.graph.adaptive_dpc import (
    SurpriseState,
    compute_surprise_gates,
    init_surprise_state,
    update_surprise_state,
)
from pc_nox.models.graph.future_runners import rollout_forecast
from pc_nox.models.graph.model import GraphModel, States


@dataclass(frozen=True)
class EpisodicMemoryConfig:
    """Static, hashable configuration for `EpisodicMemoryState` operations."""
    capacity: int = 256
    beta: float = 16.0
    similarity: str = "cosine"           # "cosine" | "dot"
    similarity_threshold: float = 0.75   # minimum top similarity to trigger recall
    dedup_threshold: float = 0.96        # reinforce in-place if key similarity >= this
    ttl_base: float = 20.0
    ttl_surprise_scale: float = 40.0
    ttl_max: float = 500.0
    ttl_decay_rate: float = 0.995
    ttl_decay_step: float = 0.0
    ttl_evict_threshold: float = 1.0
    ttl_recall_boost: float = 30.0
    min_write_surprise: float = 0.0
    value_blend: float = 0.5
    prior_precision: float = 1.0         # quadratic prior strength on recalled context
    write_gate_threshold: float = 0.55   # surprise gate threshold triggering segment write
    recall_on_surprise_only: bool = False  # if True, only inject recall on onset or surprise >= recall_gate_threshold
    recall_gate_threshold: float = 0.25
    min_segment_len: int = 3
    max_segment_len: int = 30

    def __post_init__(self):
        if self.capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {self.capacity}")
        if self.beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if self.similarity not in ("cosine", "dot"):
            raise ValueError(f"similarity must be 'cosine' or 'dot', got {self.similarity!r}")
        if not (0.0 < self.ttl_decay_rate <= 1.0):
            raise ValueError(f"ttl_decay_rate must be in (0, 1], got {self.ttl_decay_rate}")


class EpisodicMemoryState(NamedTuple):
    """Fixed-capacity JAX-array episodic store (fully JIT & scan compatible)."""
    keys: Array          # (C, key_dim)
    values: Array        # (C, val_dim)
    ttl: Array           # (C,)
    valid: Array         # (C,) bool
    recall_count: Array  # (C,) int32
    surprise: Array      # (C,) float32


class RecallResult(NamedTuple):
    """Output of a single Modern Hopfield episodic query."""
    value: Array         # (val_dim,) retrieved weighted average
    confidence: Array    # () scalar top similarity (-1 when memory empty)
    hit: Array           # () bool: valid & confidence >= similarity_threshold
    top_idx: Array       # () int32 index of strongest matching slot
    attn: Array          # (C,) softmax attention weights


class SegmentTrackerState(NamedTuple):
    """Online segment-onset cue + pending recall verification state."""
    onset_key: Array            # (key_dim,) cue captured at start of active segment
    seg_len: Array              # () int32 steps elapsed in active segment
    seg_surprise_peak: Array    # () float32 peak surprise observed during active segment
    seg_active: Array           # () bool whether onset_key has been initialised
    pending_recall_hit: Array   # () bool whether previous step injected a recall
    pending_recall_idx: Array   # () int32 slot index of previous step's recall
    pending_unassisted_err: Array  # () float32 previous step's unassisted prior error (optional baseline)
    pending_states_unassisted: States  # previous step's states without recall (for fair reconsolidation check)


# --------------------------------------------------------------------------- #
# Pure-JAX Modern Hopfield Episodic Memory Primitives
# --------------------------------------------------------------------------- #

def init_episodic_memory(
    key_dim: int,
    val_dim: int,
    config: EpisodicMemoryConfig = EpisodicMemoryConfig(),
) -> EpisodicMemoryState:
    """Allocate an empty fixed-capacity `EpisodicMemoryState`."""
    C = config.capacity
    return EpisodicMemoryState(
        keys=jnp.zeros((C, key_dim), dtype=jnp.float32),
        values=jnp.zeros((C, val_dim), dtype=jnp.float32),
        ttl=jnp.zeros((C,), dtype=jnp.float32),
        valid=jnp.zeros((C,), dtype=jnp.bool_),
        recall_count=jnp.zeros((C,), dtype=jnp.int32),
        surprise=jnp.zeros((C,), dtype=jnp.float32),
    )


def _similarities(keys: Array, query: Array, similarity: str, eps: float = 1e-8) -> Array:
    """Compute `(C,)` similarities between stored `keys` and 1-D `query`."""
    if similarity == "cosine":
        k_norm = keys / (jnp.linalg.norm(keys, axis=-1, keepdims=True) + eps)
        q_norm = query / (jnp.linalg.norm(query) + eps)
        return k_norm @ q_norm
    return keys @ query


def query_episodic_memory(
    mem: EpisodicMemoryState,
    query_key: Array,
    config: EpisodicMemoryConfig = EpisodicMemoryConfig(),
) -> RecallResult:
    """Modern Continuous Hopfield retrieval over valid episodic slots."""
    q = jnp.reshape(query_key, (-1,))
    sims = _similarities(mem.keys, q, config.similarity)
    has_any = jnp.any(mem.valid)

    masked_sims = jnp.where(mem.valid, sims, -1e9)
    top_idx = jnp.argmax(masked_sims).astype(jnp.int32)
    confidence = jnp.where(has_any, masked_sims[top_idx], jnp.asarray(-1.0, dtype=sims.dtype))
    hit = has_any & (confidence >= config.similarity_threshold)

    # Safe softmax even when empty (falls back to uniform zeros -> zero value)
    logits = jnp.where(mem.valid, config.beta * sims, -1e9)
    attn = jnp.where(has_any, jax.nn.softmax(logits), jnp.zeros_like(sims))
    value = attn @ mem.values
    return RecallResult(value=value, confidence=confidence, hit=hit, top_idx=top_idx, attn=attn)


def write_episodic_memory(
    mem: EpisodicMemoryState,
    key: Array,
    value: Array,
    surprise: Array,
    config: EpisodicMemoryConfig = EpisodicMemoryConfig(),
    *,
    should_write: Optional[Array] = None,
) -> EpisodicMemoryState:
    """Write or reinforce `(key, value)` with surprise-initialised TTL.

    If an existing valid slot matches `key` at similarity `>= dedup_threshold`,
    blends `value` in-place and boosts TTL; otherwise writes into the first
    invalid slot, or evicts the lowest-TTL slot if full.
    """
    k = jnp.reshape(key, (-1,))
    v = jnp.reshape(value, (-1,))
    surp = jnp.maximum(jnp.asarray(surprise, dtype=jnp.float32), 0.0)
    gate = (surp >= config.min_write_surprise)
    if should_write is not None:
        gate = gate & jnp.asarray(should_write, dtype=jnp.bool_)

    sims = _similarities(mem.keys, k, config.similarity)
    masked_sims = jnp.where(mem.valid, sims, -1e9)
    best_idx = jnp.argmax(masked_sims)
    is_dup = jnp.any(mem.valid) & (masked_sims[best_idx] >= config.dedup_threshold)

    # Choose target slot: duplicate slot, else first free slot, else lowest-TTL slot
    has_free = jnp.any(~mem.valid)
    free_idx = jnp.argmax(~mem.valid)
    evict_idx = jnp.argmin(jnp.where(mem.valid, mem.ttl, 1e9))
    insert_idx = jnp.where(has_free, free_idx, evict_idx)
    slot = jnp.where(is_dup, best_idx, insert_idx)

    ttl_init = jnp.clip(config.ttl_base + config.ttl_surprise_scale * surp, 0.0, config.ttl_max)
    ttl_dup = jnp.minimum(mem.ttl[slot] + 0.5 * ttl_init, config.ttl_max)
    new_ttl_val = jnp.where(is_dup, ttl_dup, ttl_init)

    blended_v = (1.0 - config.value_blend) * mem.values[slot] + config.value_blend * v
    new_v = jnp.where(is_dup, blended_v, v)
    new_k = jnp.where(is_dup, (1.0 - config.value_blend) * mem.keys[slot] + config.value_blend * k, k)
    new_rc = jnp.where(is_dup, mem.recall_count[slot], jnp.asarray(0, dtype=jnp.int32))
    new_surp = jnp.where(is_dup, jnp.maximum(mem.surprise[slot], surp), surp)

    updated = EpisodicMemoryState(
        keys=mem.keys.at[slot].set(new_k),
        values=mem.values.at[slot].set(new_v),
        ttl=mem.ttl.at[slot].set(new_ttl_val),
        valid=mem.valid.at[slot].set(True),
        recall_count=mem.recall_count.at[slot].set(new_rc),
        surprise=mem.surprise.at[slot].set(new_surp),
    )
    return jax.tree_util.tree_map(lambda a, b: jnp.where(gate, a, b), updated, mem)


def decay_episodic_memory(
    mem: EpisodicMemoryState,
    config: EpisodicMemoryConfig = EpisodicMemoryConfig(),
) -> EpisodicMemoryState:
    """Decay TTL on all valid slots and evict those falling below threshold."""
    decayed_ttl = jnp.maximum(mem.ttl * config.ttl_decay_rate - config.ttl_decay_step, 0.0)
    still_valid = mem.valid & (decayed_ttl >= config.ttl_evict_threshold)
    return EpisodicMemoryState(
        keys=mem.keys,
        values=mem.values,
        ttl=jnp.where(still_valid, decayed_ttl, 0.0),
        valid=still_valid,
        recall_count=jnp.where(still_valid, mem.recall_count, 0),
        surprise=jnp.where(still_valid, mem.surprise, 0.0),
    )


def reconsolidate_episodic_memory(
    mem: EpisodicMemoryState,
    slot_idx: Array,
    improved: Array,
    config: EpisodicMemoryConfig = EpisodicMemoryConfig(),
) -> EpisodicMemoryState:
    """Boost TTL and increment `recall_count` of `slot_idx` when recall helped."""
    do_boost = jnp.asarray(improved, dtype=jnp.bool_) & mem.valid[slot_idx]
    boosted_ttl = jnp.minimum(mem.ttl[slot_idx] + config.ttl_recall_boost, config.ttl_max)
    updated = EpisodicMemoryState(
        keys=mem.keys,
        values=mem.values,
        ttl=mem.ttl.at[slot_idx].set(boosted_ttl),
        valid=mem.valid,
        recall_count=mem.recall_count.at[slot_idx].set(mem.recall_count[slot_idx] + 1),
        surprise=mem.surprise,
    )
    return jax.tree_util.tree_map(lambda a, b: jnp.where(do_boost, a, b), updated, mem)


# --------------------------------------------------------------------------- #
# Packing / Unpacking GraphModel Context States
# --------------------------------------------------------------------------- #

def context_dim(model: GraphModel, context_nodes: Sequence[str]) -> int:
    """Total flattened dimension of `context_nodes`."""
    return sum(prod(model.config.spec(n).shape) for n in context_nodes)


def cue_dim(model: GraphModel, cue_node: str) -> int:
    """Flattened dimension of `cue_node`."""
    return prod(model.config.spec(cue_node).shape)


def pack_context(states: Mapping[str, Array], context_nodes: Sequence[str]) -> Array:
    """Flatten and concatenate `context_nodes` from `states` into a 1-D vector."""
    return jnp.concatenate([jnp.reshape(states[n], (-1,)) for n in context_nodes], axis=0)


def unpack_context(model: GraphModel, vec: Array, context_nodes: Sequence[str]) -> Dict[str, Array]:
    """Split a 1-D value vector back into `{node_name: array}` matching node shapes."""
    out: Dict[str, Array] = {}
    offset = 0
    for n in context_nodes:
        shape = model.config.spec(n).shape
        sz = prod(shape)
        out[n] = jnp.reshape(vec[offset:offset + sz], shape)
        offset += sz
    return out


def init_segment_tracker(model: GraphModel, cue_node: str) -> SegmentTrackerState:
    """Initialise online segment tracking state for one trajectory."""
    zeros = GraphModel.zero_activities(model.config)
    return SegmentTrackerState(
        onset_key=jnp.zeros((cue_dim(model, cue_node),), dtype=jnp.float32),
        seg_len=jnp.asarray(0, dtype=jnp.int32),
        seg_surprise_peak=jnp.asarray(0.0, dtype=jnp.float32),
        seg_active=jnp.asarray(False),
        pending_recall_hit=jnp.asarray(False),
        pending_recall_idx=jnp.asarray(0, dtype=jnp.int32),
        pending_unassisted_err=jnp.asarray(0.0, dtype=jnp.float32),
        pending_states_unassisted=zeros,
    )


def _extract_cue(cue_node: str, states: Mapping[str, Array], observation: Mapping[str, Array]) -> Array:
    """Extract flattened cue vector from `observation` (if clamped) or `states`."""
    if cue_node in observation:
        return jnp.reshape(observation[cue_node], (-1,))
    return jnp.reshape(states[cue_node], (-1,))


# --------------------------------------------------------------------------- #
# Automatic Online Episodic Step (Write + Recall + Reconsolidation + Decay)
# --------------------------------------------------------------------------- #

def make_episodic_step(
    activity_optim: optax.GradientTransformation,
    cue_node: str,
    context_nodes: Sequence[str],
    mem_config: EpisodicMemoryConfig = EpisodicMemoryConfig(),
    *,
    param_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: int = 15,
    z_threshold: float = 1.5,
    z_temp: float = 0.5,
    warmup_steps: int = 5,
    ewma_decay: float = 0.05,
    obs_node: str = "obs",
):
    """Build a JIT-compiled single-frame automatic episodic step for `GraphModel`.

    On each frame $t$:
      1. Computes unassisted prior prediction & online normalised surprise gate $g_t$.
      2. If the previous step injected an episodic recall, verifies whether the
         recalled trajectory reduced today's observation prediction error relative
         to the unassisted trajectory — if so, **reconsolidates** (boosts TTL).
      3. Queries the Modern Hopfield store with the current frame's cue; on a
         confident hit, injects the recalled context (`context_nodes`, e.g.
         `("core", "dpc_mod")`) as a warm-start and precision-weighted prior
         during `settle_scan`.
      4. On a surprise/regime boundary (or `max_segment_len`), writes the
         just-finished segment's `(onset_key, settled_context)` into the memory
         with surprise-initialised TTL, and resets the segment tracker.
      5. Decays TTL on all stored slots (evicting stale entries) and optionally
         applies an online parameter update when `param_optim` is provided.
    """
    ctx_nodes = tuple(context_nodes)

    @eqx.filter_jit
    def episodic_step(
        model: GraphModel,
        mem: EpisodicMemoryState,
        tracker: SegmentTrackerState,
        surprise_state: SurpriseState,
        states_prev: States,
        observation: Mapping[str, Array],
        *,
        param_opt_state=None,
        control_input: Optional[Array] = None,
    ):
        # 1. Unassisted prior prediction & online surprise
        st_init_unassisted = model.init_activities(states_prev, control_input, observation, "td")
        _, y_hat_before = model.predict(states_prev, st_init_unassisted, control_input, observation)
        prior_mse = jnp.mean((observation[obs_node] - y_hat_before[obs_node]) ** 2)

        gates, raw_errors = compute_surprise_gates(
            model, surprise_state, observation, y_hat_before,
            z_threshold=z_threshold, z_temp=z_temp, warmup_steps=warmup_steps,
        )
        surprise_next = update_surprise_state(surprise_state, raw_errors, gates, ewma_decay=ewma_decay)
        max_gate = max(gates.values()) if gates else jnp.asarray(0.0)

        # 2. Reconsolidation check: did previous step's recall beat unassisted rollout on today's obs?
        st_alt_init = model.init_activities(tracker.pending_states_unassisted, control_input, observation, "td")
        _, y_hat_alt = model.predict(tracker.pending_states_unassisted, st_alt_init, control_input, observation)
        alt_mse = jnp.mean((observation[obs_node] - y_hat_alt[obs_node]) ** 2)
        recall_improved = tracker.pending_recall_hit & (prior_mse < alt_mse * 0.98)
        mem = reconsolidate_episodic_memory(mem, tracker.pending_recall_idx, recall_improved, mem_config)

        # 3. Automatic event-boundary write of the JUST-COMPLETED segment (before overwriting states)
        boundary = tracker.seg_active & (
            ((max_gate >= mem_config.write_gate_threshold) & (tracker.seg_len >= mem_config.min_segment_len))
            | (tracker.seg_len >= mem_config.max_segment_len)
        )
        finished_val = pack_context(states_prev, ctx_nodes)
        mem = write_episodic_memory(
            mem, tracker.onset_key, finished_val, tracker.seg_surprise_peak,
            mem_config, should_write=boundary,
        )

        # 4. Automatic cue-triggered Modern Hopfield recall
        # For latent cues, do a quick 1-step sensory settle or use observation directly if cue_node is observed
        if cue_node in observation:
            q_key = _extract_cue(cue_node, states_prev, observation)
        else:
            st_quick = model.settle_scan(
                activity_optim, states_prev, observation, control_input,
                n_steps=max(2, n_infer_steps // 3), modulator_gates=gates,
            )
            q_key = _extract_cue(cue_node, st_quick, observation)

        recall = query_episodic_memory(mem, q_key, mem_config)
        allow_recall = (
            (~tracker.seg_active) | (max_gate >= mem_config.recall_gate_threshold)
            if mem_config.recall_on_surprise_only
            else jnp.asarray(True)
        )
        effective_hit = recall.hit & allow_recall
        recalled_ctx = unpack_context(model, recall.value, ctx_nodes)

        # Build external priors & warm-start states when recall hits
        conf_scale = jnp.clip(
            (recall.confidence - mem_config.similarity_threshold)
            / jnp.maximum(1.0 - mem_config.similarity_threshold, 1e-4),
            0.0, 1.0,
        )
        eff_prec = jnp.where(effective_hit, mem_config.prior_precision * (0.25 + 0.75 * conf_scale), 0.0)
        external_priors = {n: (recalled_ctx[n], eff_prec) for n in ctx_nodes}

        st_settle_init = model.init_activities(
            states_prev, control_input, observation, "td", modulator_gates=gates,
        )
        # Warm-start recalled context nodes when hit
        st_settle_init_rec = {
            k: (jnp.where(effective_hit, recalled_ctx[k], v) if k in recalled_ctx else v)
            for k, v in st_settle_init.items()
        }

        states_curr = model.settle_scan(
            activity_optim, states_prev, observation, control_input,
            n_steps=n_infer_steps, states_init=st_settle_init_rec,
            modulator_gates=gates, external_priors=external_priors,
        )
        # Also track unassisted settled state only if recall hit (for next step's reconsolidation check)
        states_unassisted = model.settle_scan(
            activity_optim, states_prev, observation, control_input,
            n_steps=n_infer_steps, states_init=st_settle_init,
            modulator_gates=gates,
        )

        # 5. Optional online parameter update
        if param_optim is not None and param_opt_state is not None:
            grads = model.param_grad(
                states_prev, states_curr, observation, control_input, modulator_gates=gates,
            )
            updates, param_opt_state = param_optim.update(grads, param_opt_state, model)
            model = eqx.apply_updates(model, updates).postprocess_params()

        # 6. Decay TTL & advance segment tracker
        mem = decay_episodic_memory(mem, mem_config)

        new_cue = _extract_cue(cue_node, states_curr, observation)
        start_new_seg = (~tracker.seg_active) | boundary
        next_onset = jnp.where(start_new_seg, new_cue, tracker.onset_key)
        next_seg_len = jnp.where(start_new_seg, jnp.asarray(1, dtype=jnp.int32), tracker.seg_len + 1)
        next_peak = jnp.where(start_new_seg, prior_mse, jnp.maximum(tracker.seg_surprise_peak, prior_mse))

        next_tracker = SegmentTrackerState(
            onset_key=next_onset,
            seg_len=next_seg_len,
            seg_surprise_peak=next_peak,
            seg_active=jnp.asarray(True),
            pending_recall_hit=effective_hit,
            pending_recall_idx=recall.top_idx,
            pending_unassisted_err=prior_mse,
            pending_states_unassisted=states_unassisted,
        )

        info = {
            "prior_mse": prior_mse,
            "recall_hit": effective_hit,
            "recall_confidence": recall.confidence,
            "recall_improved": recall_improved,
            "wrote_segment": boundary,
            "max_gate": max_gate,
            "y_hat_before": y_hat_before,
        }
        return model, param_opt_state, mem, next_tracker, surprise_next, states_curr, info

    return episodic_step


# --------------------------------------------------------------------------- #
# Cue-Triggered Open-Loop Sequence Recall (Generalised DPC Fig. 5 / SI Fig. B)
# --------------------------------------------------------------------------- #

def _const_adaptive_gates(model: GraphModel, value: float) -> Optional[Dict[str, Array]]:
    """Build constant `{name: value}` gates for all adaptive DPC modulators."""
    gates = {
        s.name: jnp.asarray(value, dtype=jnp.float32)
        for s in model.config.node_specs
        if model.nodes[s.name].supports_adaptive_gate
    }
    return gates or None


def recall_sequence(
    model: GraphModel,
    mem: EpisodicMemoryState,
    cue_observation: Mapping[str, Array],
    cue_node: str,
    context_nodes: Sequence[str],
    horizon: int,
    *,
    mem_config: EpisodicMemoryConfig = EpisodicMemoryConfig(),
    activity_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: int = 20,
    control_input: Optional[Array] = None,
    obs_node: str = "obs",
) -> Tuple[Array, RecallResult]:
    r"""Cue-triggered open-loop sequence recall from a single starting frame.

    1. Settles the initial sensory/latent state on `cue_observation`.
    2. Queries `mem` via Modern Hopfield retrieval to recall the stored
       context + dynamics vector (`context_nodes`, e.g. `("core", "dpc_mod")`).
    3. Injects the recalled context into the settled cue state (re-settling
       lower layers against the cue observation while holding the recalled
       context prior strong) and rolls out `horizon` frames open-loop.

    Returns:
        `(recalled_frames, recall_result)` where `recalled_frames` has shape
        `(horizon, *obs_shape)` starting at $t = 1 \dots \text{horizon}$.
    """
    a_opt = optax.sgd(0.15) if activity_optim is None else activity_optim
    zeros = GraphModel.zero_activities(model.config)
    open_gates = _const_adaptive_gates(model, 1.0)
    closed_gates = _const_adaptive_gates(model, 0.0)

    # Settle cue frame to extract onset cue (or directly from obs)
    st0 = model.settle_scan(
        a_opt, zeros, cue_observation, control_input,
        n_steps=n_infer_steps, modulator_gates=open_gates,
    )
    q_key = _extract_cue(cue_node, st0, cue_observation)
    recall = query_episodic_memory(mem, q_key, mem_config)
    recalled_ctx = unpack_context(model, recall.value, context_nodes)

    # Inject recalled context and align lower layers with cue observation.
    # IMPORTANT: Use `zeros` (not `st0`) as `states_prev` so `op_rec` does not
    # treat the single cue frame as two consecutive identical frames (zero velocity).
    st_seed = {k: (recalled_ctx[k] if k in recalled_ctx else v) for k, v in st0.items()}
    ext_priors = {k: (recalled_ctx[k], jnp.asarray(10.0)) for k in context_nodes}
    st_anchor = model.settle_scan(
        a_opt, zeros, cue_observation, control_input,
        n_steps=n_infer_steps, states_init=st_seed,
        modulator_gates=closed_gates, external_priors=ext_priors,
    )
    # Pin recalled context cleanly at anchor before open-loop rollout
    st_anchor = {k: (recalled_ctx[k] if k in recalled_ctx else v) for k, v in st_anchor.items()}

    # Open-loop multi-step rollout
    def body(s_prev, _):
        s_next = model.init_activities(s_prev, control_input, None, "td")
        _, y_hat = model.predict(s_prev, s_next, control_input, None)
        return s_next, y_hat[obs_node]

    _, frames = jax.lax.scan(body, st_anchor, xs=None, length=horizon)
    return frames, recall


# --------------------------------------------------------------------------- #
# Offline / Idle Replay Consolidation into Neocortical GraphModel Weights
# --------------------------------------------------------------------------- #

def consolidate_replay(
    model: GraphModel,
    param_opt_state,
    param_optim: optax.GradientTransformation,
    mem: EpisodicMemoryState,
    cue_node: str,
    context_nodes: Sequence[str],
    *,
    n_episodes: int = 4,
    rollout_len: int = 6,
    activity_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: int = 8,
    obs_node: str = "obs",
) -> Tuple[GraphModel, object, Array]:
    """Consolidate top-priority episodic memories into `GraphModel` weights via
    generative replay.

    Selects up to `n_episodes` highest-priority valid slots (ranked by
    `ttl * (1 + recall_count)`), regenerates each episode's sensory trajectory
    open-loop from its stored `(key, context)` pair, and applies local PC
    parameter updates along the replayed frames.

    Returns:
        `(updated_model, updated_opt_state, mean_replay_energy)`.
    """
    a_opt = optax.sgd(0.1) if activity_optim is None else activity_optim
    priority = jnp.where(mem.valid, mem.ttl * (1.0 + mem.recall_count.astype(jnp.float32)), -1.0)
    k = min(int(n_episodes), mem.keys.shape[0])
    top_indices = jnp.argsort(priority)[::-1][:k]

    zeros = GraphModel.zero_activities(model.config)
    closed_gates = _const_adaptive_gates(model, 0.0)
    total_e = jnp.asarray(0.0)
    n_used = 0

    for idx in [int(i) for i in top_indices]:
        if not bool(mem.valid[idx]):
            continue
        n_used += 1
        ctx = unpack_context(model, mem.values[idx], context_nodes)
        # Reconstruct anchor state from stored context (+ cue if cue is an unclamped node)
        st = {name: (ctx[name] if name in ctx else val) for name, val in zeros.items()}
        if cue_node in st:
            st[cue_node] = jnp.reshape(mem.keys[idx], model.config.spec(cue_node).shape)
        elif cue_node == obs_node:
            cue_obs = {obs_node: jnp.reshape(mem.keys[idx], model.config.spec(obs_node).shape)}
            ext_priors = {name: (ctx[name], jnp.asarray(10.0)) for name in context_nodes}
            st = model.settle_scan(
                a_opt, zeros, cue_obs, n_steps=n_infer_steps,
                states_init=st, modulator_gates=closed_gates, external_priors=ext_priors,
            )
            st = {name: (ctx[name] if name in ctx else val) for name, val in st.items()}

        # Generate pseudo-observations open-loop, then consolidate weights with local PC
        st_prev = st
        for _ in range(rollout_len):
            st_pred = model.init_activities(st_prev, None, None, "td")
            _, y_pseudo = model.predict(st_prev, st_pred, None, None)
            pseudo_obs = {obs_node: jax.lax.stop_gradient(y_pseudo[obs_node])}
            st_curr = model.settle_scan(
                a_opt, st_prev, pseudo_obs, n_steps=n_infer_steps, modulator_gates=closed_gates,
            )
            e = model.energy_fn(st_prev, st_curr, pseudo_obs, modulator_gates=closed_gates)
            grads = model.param_grad(st_prev, st_curr, pseudo_obs, modulator_gates=closed_gates)
            updates, param_opt_state = param_optim.update(grads, param_opt_state, model)
            model = eqx.apply_updates(model, updates).postprocess_params()
            total_e = total_e + e
            st_prev = st_curr

    mean_e = total_e / max(1, n_used * rollout_len)
    return model, param_opt_state, mean_e
