r"""memory/hierarchy.py

Unified 3-Tier Memory Hierarchy for `pc-nox` (`GraphModel`).

Integrates the full Complementary Learning Systems + Nested Learning memory
hierarchy into a single zero-boilerplate online interface:

1. **Tier 1 — Slow Neocortex (`tPC-H` + Single Global Orthogonal `DpcModulatorNode`):**
   Learns smooth, noise-robust, compositionally generalising dynamics online
   via local Predictive Coding + Stage-1 multi-timescale eligibility traces.
2. **Tier 2 — Mid-Term Continuum Neural Memory (`TitansHopeMemoryState`):**
   Multi-frequency HOPE Continuum Memory System (CMS, e.g. periods `(1, 4, 16)`)
   with Titans surprise-momentum and adaptive forgetting — compresses recurring
   transitions into fixed-size parametric MLPs that generalise across novel
   similar queries while resisting catastrophic forgetting across task switches.
3. **Tier 3 — Fast 1-Shot Episodic Sequence Tape (Upgraded `WhitenedSequenceMemoryState`):**
   Whitened Modern Continuous Asymmetric Hopfield Network (W-MCAHN) with
   surprise-gated keyframe writes, branch-aware multimodal recall, automatic
   $\mathcal{O}(D \cdot r)$ Woodbury whitening for high-dimensional latents,
   and observation-anchor drift refresh — delivering instant 1-shot verbatim
   and aliased sequence recall.

On every incoming frame, `make_memory_hierarchy_step` automatically computes
online surprise gates (driving adaptive DPC modulators without manual plumbing),
arbitrates across all three tiers by confidence and running accuracy, injects
soft `external_priors` into `GraphModel.settle_scan`, and updates all active
tiers in one `eqx.filter_jit` call.
"""

from dataclasses import dataclass, replace
from math import prod
from typing import Mapping, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from pc_nox.memory.episodic import context_dim, pack_context, unpack_context
from pc_nox.memory.titans_hope import (
    TitansHopeConfig,
    TitansHopeMemoryState,
    init_titans_hope_memory,
    query_titans_hope_memory,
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
    write_whitened_sequence_memory,
)
from pc_nox.models.graph.adaptive_dpc import (
    SurpriseState,
    compute_surprise_gates,
    init_surprise_state,
    update_surprise_state,
)
from pc_nox.models.graph.model import GraphModel, States
from pc_nox.models.graph.optim_utils import grouped_optimiser
from pc_nox.utils.node_specs import add_dpc_modulator, add_k_bases, make_config, make_tpch_specs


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
        whiten_mode="sherman_morrison",
        whiten_rank=16,
        whiten_ridge=1e-2,
        recall_mode="branch_aware",
        branch_entropy_threshold=0.5,
        similarity_threshold=0.75,
        dedup_threshold=0.97,
        min_write_surprise=0.05,
        surprise_gated_writes=False,
        write_z_threshold=1.0,
        ttl_base=40.0,
        ttl_surprise_scale=80.0,
        ttl_decay_rate=0.996,
        ttl_recall_boost=40.0,
        prior_precision=1.5,
    )
    cache_obs_anchors: bool = True
    auto_low_rank_dim_threshold: int = 256
    tier_ewma_decay: float = 0.1
    surprise_z_threshold: float = 1.5
    surprise_z_temp: float = 0.5
    surprise_warmup_steps: int = 5
    surprise_ewma_decay: float = 0.05


class MemoryHierarchyState(eqx.Module):
    """Unified Equinox PyTree carrying all 3 tiers' online state (checkpointable)."""
    titans: TitansHopeMemoryState
    wmcahn: WhitenedSequenceMemoryState
    surprise: SurpriseState
    states: States
    prev_obs: Array
    has_prev: Array
    tier1_err_ewma: Array
    tier2_err_ewma: Array
    steps: Array


def default_latent_nodes(model: GraphModel) -> Tuple[str, ...]:
    """Select the default `tPC-H` hidden latent slice for memory indexing.

    Returns all unclamped `tpch_hidden` and `tpch_control` nodes in top-down
    order (excluding `dpc_modulator`, auxiliary, and clamped observation nodes).
    """
    nodes = tuple(
        s.name for s in model.config.node_specs
        if (not s.clamped) and s.kind in ("tpch_hidden", "tpch_control")
    )
    if not nodes:
        nodes = tuple(
            s.name for s in model.config.node_specs
            if (not s.clamped) and s.kind != "dpc_modulator"
        )
    if not nodes:
        raise ValueError("Could not infer any non-clamped latent nodes from model.")
    return nodes


def make_recommended_temporal_model(
    obs_dim: int,
    *,
    num_hidden: int = 2,
    min_width: int = 32,
    leaky_top_layers: int = 1,
    max_delay: int = 15,
    mod_dim: int = 8,
    mod_mode: str = "gain",
    num_bases: int = 4,
    mod_rank: int = 4,
    dynamics_mode: str = "adaptive",
    action_dim: int = 0,
    orthogonal_penalty: float = 0.05,
    activity_lr: float = 0.15,
    modulator_lr_scale: float = 2.0,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[GraphModel, optax.GradientTransformation]:
    """Construct the recommended Tier-1 neocortical temporal backbone:
    Stage-1 `tPC-H` + single global orthogonal `DpcModulatorNode` (modulating
    fast lower hidden layers while leaving leaky traced `core` unmodulated),
    with optional multiplicative `control_input` action modulation on `core`.

    Returns:
        `(model, activity_optim)` ready for `init_memory_hierarchy` and
        `make_memory_hierarchy_step`.
    """
    specs = make_tpch_specs(
        obs_dim=obs_dim,
        num_hidden=num_hidden,
        min_width=min_width,
        leaky_top_layers=leaky_top_layers,
        max_delay=max_delay,
    )
    fast_hidden = [
        s.name for s in specs
        if s.kind == "tpch_hidden" and s.alpha is None
    ]
    if not fast_hidden:
        fast_hidden = [s.name for s in specs if s.kind == "tpch_hidden"]

    mod_kw = (
        {"num_bases": 1, "mod_mode": "gain"}
        if mod_mode == "gain"
        else {"num_bases": num_bases, "mod_mode": mod_mode, "mod_rank": mod_rank}
    )
    if fast_hidden:
        specs = add_dpc_modulator(
            specs,
            fast_hidden,
            name="dpc_mod",
            dim=mod_dim,
            dynamics_mode=dynamics_mode,
            alpha_min=0.02,
            alpha_max=0.85,
            min_precision_scale=0.05,
            td_precision=0.3,
            **mod_kw,
        )
    if action_dim > 0:
        core_names = [s.name for s in specs if s.kind == "tpch_control"]
        if core_names:
            specs = add_k_bases(
                specs,
                core_names,
                num_bases=max(2, num_bases),
                mod_mode="low_rank",
                mod_rank=mod_rank,
                mod_channels=("rec",),
                mod_source="control_input",
            )

    cfg = make_config(
        specs,
        input_size=action_dim,
        td_act_fn="tanh",
        orthogonal_penalty=orthogonal_penalty,
        orthogonal_scope="rec",
        trace_mode="accumulate",
    )
    model = GraphModel(cfg, key=key)
    a_opt = grouped_optimiser(
        cfg, optax.sgd, activity_lr, {"kind:dpc_modulator": modulator_lr_scale}, target="states"
    )
    return model, a_opt


def init_memory_hierarchy(
    model: GraphModel,
    latent_nodes: Optional[Sequence[str]] = None,
    config: MemoryHierarchyConfig = MemoryHierarchyConfig(),
    *,
    obs_node: str = "obs",
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[MemoryHierarchyState, Tuple[str, ...], MemoryHierarchyConfig]:
    """Initialise the unified 3-tier `MemoryHierarchyState` for `model`.

    Automatically selects `default_latent_nodes(model)` if `latent_nodes` is
    omitted, and automatically switches W-MCAHN to $\\mathcal{O}(D \\cdot r)$
    `whiten_mode="low_rank_diag"` whenever packed latent dimension exceeds
    `config.auto_low_rank_dim_threshold`.

    Returns:
        `(hier_state, resolved_latent_nodes, resolved_config)`.
    """
    nodes = default_latent_nodes(model) if latent_nodes is None else tuple(latent_nodes)
    dim = context_dim(model, nodes)
    obs_shape = model.config.spec(obs_node).shape
    obs_dim = prod(obs_shape)

    wm_cfg = config.wmcahn_config
    if dim > config.auto_low_rank_dim_threshold and wm_cfg.whiten_mode == "sherman_morrison":
        wm_cfg = replace(wm_cfg, whiten_mode="low_rank_diag")
    resolved_cfg = replace(config, wmcahn_config=wm_cfg)

    titans_state = init_titans_hope_memory(dim, resolved_cfg.titans_config, key=key)
    wmcahn_state = init_whitened_sequence_memory(
        dim,
        resolved_cfg.wmcahn_config,
        obs_anchor_dim=obs_dim if resolved_cfg.cache_obs_anchors else 0,
    )
    surp_state = init_surprise_state(model)
    states0 = GraphModel.zero_activities(model.config)

    hier_state = MemoryHierarchyState(
        titans=titans_state,
        wmcahn=wmcahn_state,
        surprise=surp_state,
        states=states0,
        prev_obs=jnp.zeros(obs_shape, dtype=jnp.float32),
        has_prev=jnp.asarray(False),
        tier1_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        tier2_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )
    return hier_state, nodes, resolved_cfg


def reset_hierarchy_trajectory(hier_state: MemoryHierarchyState, model: GraphModel) -> MemoryHierarchyState:
    """Reset transient per-episode hidden states (`states`, `has_prev`) while
    preserving all learned Tier-2 (Titans/HOPE) and Tier-3 (W-MCAHN) memories."""
    return eqx.tree_at(
        lambda h: (h.states, h.has_prev, h.prev_obs),
        hier_state,
        (GraphModel.zero_activities(model.config), jnp.asarray(False), jnp.zeros_like(hier_state.prev_obs)),
    )


def refresh_memory_hierarchy(
    model: GraphModel,
    hier_state: MemoryHierarchyState,
    latent_nodes: Sequence[str],
    config: MemoryHierarchyConfig = MemoryHierarchyConfig(),
    *,
    activity_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: int = 15,
    obs_node: str = "obs",
) -> MemoryHierarchyState:
    """Re-encode Tier-3 W-MCAHN observation anchors through updated `model` weights."""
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
        n_infer_steps=n_infer_steps,
        obs_node=obs_node,
        modulator_gates=closed_gates,
    )
    return eqx.tree_at(lambda h: h.wmcahn, hier_state, wm_refreshed)


def make_memory_hierarchy_step(
    activity_optim: optax.GradientTransformation,
    latent_nodes: Sequence[str],
    config: MemoryHierarchyConfig = MemoryHierarchyConfig(),
    *,
    param_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: int = 15,
    obs_node: str = "obs",
):
    """Build a single JIT-compiled online step executing the full 3-tier hierarchy.

    On each frame $t$:
      1. Runs Tier 1 (`tPC-H` + Orthogonal DPC) unassisted prior and computes
         online normalised surprise gates $g_t$ (automatically driving adaptive
         `DpcModulatorNode`s with zero manual gate plumbing).
      2. Queries Tier 2 (Titans/HOPE CMS) and Tier 3 (W-MCAHN, branch-aware).
      3. Arbitrates prediction & soft `external_priors` across tiers:
         Tier 3 (1-shot confident hit) > Tier 2 (if warmed up & beating Tier 1)
         > Tier 1 (smooth neocortical world model).
      4. Settles $\\hat{z}_t$, optionally updates Tier-1 weights (`param_optim`),
         updates Tier 2 (Titans momentum + HOPE multi-frequency CMS chunks),
         and updates Tier 3 (surprise-gated write + reconsolidation + TTL decay).
    """
    nodes = tuple(latent_nodes)

    @eqx.filter_jit
    def step(
        model: GraphModel,
        hier_state: MemoryHierarchyState,
        observation: Mapping[str, Array],
        *,
        param_opt_state=None,
        control_input: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
    ):
        states_prev = hier_state.states
        has_prev = hier_state.has_prev
        obs_curr = observation[obs_node]

        # 1. Tier 1 unassisted prior & online adaptive surprise gates
        st_prior = model.init_activities(states_prev, control_input, observation, "td")
        _, y_hat_t1 = model.predict(states_prev, st_prior, control_input, observation)
        tier1_mse = jnp.mean((obs_curr - y_hat_t1[obs_node]) ** 2)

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

        z_prev = pack_context(states_prev, nodes)

        # 2. Query Tier 2 (Titans/HOPE CMS)
        t2_res = query_titans_hope_memory(hier_state.titans, z_prev, config.titans_config)
        _, y_hat_t2 = _decode_latent_to_obs(
            model, states_prev, t2_res.value, nodes, control_input=control_input, obs_node=obs_node,
        )
        tier2_mse = jnp.mean((obs_curr - y_hat_t2) ** 2)

        # 3. Query Tier 3 (Upgraded W-MCAHN) using residual lower-tier error (what neither T1 nor T2 predicted!)
        best_lower_mse = jnp.minimum(
            tier1_mse,
            jnp.where(jnp.asarray(config.enable_titans_hope) & t2_res.ready, tier2_mse, tier1_mse),
        )
        wm_state = hier_state.wmcahn
        wm_upd_surp, surprise_z, is_surprising = _update_online_surprise(
            wm_state, best_lower_mse, config.wmcahn_config,
        )
        wm_state = jax.tree_util.tree_map(lambda a, b: jnp.where(has_prev, a, b), wm_upd_surp, wm_state)

        t3_res = query_whitened_sequence_memory(wm_state, z_prev, config.wmcahn_config, key=key)
        t3_hit = jnp.asarray(config.enable_wmcahn) & t3_res.hit & has_prev
        _, y_hat_t3 = _decode_latent_to_obs(
            model, states_prev, t3_res.value, nodes, control_input=control_input, obs_node=obs_node,
        )
        tier3_mse = jnp.mean((obs_curr - y_hat_t3) ** 2)

        # 4. Confidence-arbitrated routing across the 3 tiers
        t2_beats_t1 = (
            jnp.asarray(config.enable_titans_hope)
            & t2_res.ready
            & has_prev
            & (hier_state.tier2_err_ewma < hier_state.tier1_err_ewma * 0.98)
        )
        use_t3 = t3_hit
        use_t2 = (~use_t3) & t2_beats_t1

        active_tier = jnp.where(use_t3, jnp.asarray(2, dtype=jnp.int32), jnp.where(use_t2, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)))
        y_hat_combined = jnp.where(use_t3, y_hat_t3, jnp.where(use_t2, y_hat_t2, y_hat_t1[obs_node]))
        combined_mse = jnp.where(use_t3, tier3_mse, jnp.where(use_t2, tier2_mse, tier1_mse))

        # Build soft external_priors from winning memory tier (0 precision when Tier 1 leads)
        t3_conf_scale = jnp.clip(
            (t3_res.confidence - config.wmcahn_config.similarity_threshold)
            / jnp.maximum(1.0 - config.wmcahn_config.similarity_threshold, 1e-4),
            0.0, 1.0,
        )
        prec_t3 = config.wmcahn_config.prior_precision * (0.25 + 0.75 * t3_conf_scale)
        prec_t2 = jnp.asarray(config.titans_config.prior_precision, dtype=jnp.float32)
        eff_prec = jnp.where(use_t3, prec_t3, jnp.where(use_t2, prec_t2, 0.0))
        target_vec = jnp.where(use_t3, t3_res.value, t2_res.value)
        target_ctx = unpack_context(model, target_vec, nodes)
        ext_priors = {n: (target_ctx[n], eff_prec) for n in nodes}

        # 5. Settle Tier-1 GraphModel states
        states_curr = model.settle_scan(
            activity_optim, states_prev, observation, control_input,
            n_steps=n_infer_steps, modulator_gates=mod_gates, external_priors=ext_priors,
        )
        z_curr = pack_context(states_curr, nodes)

        # 6. Optional online Tier-1 neocortical weight update
        if param_optim is not None and param_opt_state is not None:
            grads = model.param_grad(
                states_prev, states_curr, observation, control_input, modulator_gates=mod_gates,
            )
            updates, param_opt_state = param_optim.update(grads, param_opt_state, model)
            model = eqx.apply_updates(model, updates).postprocess_params()

        # 7. Update Tier 2 (Titans/HOPE CMS) online with surprise signal
        if config.enable_titans_hope:
            # Blend adaptive DPC gate with W-MCAHN surprise z-score into [0, 1]
            surp_sig = jnp.maximum(max_gate, jax.nn.sigmoid(surprise_z - 1.0))
            titans_next, t2_lat_mse = update_titans_hope_memory(
                hier_state.titans, z_prev, z_curr, config.titans_config,
                surprise_gate=surp_sig, should_update=has_prev,
            )
        else:
            titans_next = hier_state.titans
            t2_lat_mse = jnp.asarray(0.0, dtype=jnp.float32)

        # 8. Update Tier 3 (W-MCAHN: reconsolidate, surprise-gated write, TTL decay)
        if config.enable_wmcahn:
            t3_improved = t3_hit & (tier3_mse < best_lower_mse * 0.98)
            wm_state = reconsolidate_whitened_sequence_memory(
                wm_state, t3_res.top_idx, t3_improved, config.wmcahn_config,
            )
            write_gate = has_prev
            if config.wmcahn_config.surprise_gated_writes:
                write_gate = write_gate & is_surprising
            wm_state = write_whitened_sequence_memory(
                wm_state, z_prev, z_curr, best_lower_mse, config.wmcahn_config,
                should_write=write_gate,
                obs_key=hier_state.prev_obs if config.cache_obs_anchors else None,
                obs_val=obs_curr if config.cache_obs_anchors else None,
            )
            wm_state = decay_whitened_sequence_memory(wm_state, config.wmcahn_config)
            wrote_t3 = write_gate & (best_lower_mse >= config.wmcahn_config.min_write_surprise)
        else:
            t3_improved = jnp.asarray(False)
            wrote_t3 = jnp.asarray(False)

        # 9. Update running Tier-1 vs Tier-2 obs MSE trackers (only when has_prev=True)
        rho = jnp.asarray(config.tier_ewma_decay, dtype=jnp.float32)
        first_trans = has_prev & (hier_state.steps == 1)
        t1_ewma_upd = jnp.where(first_trans, tier1_mse, (1.0 - rho) * hier_state.tier1_err_ewma + rho * tier1_mse)
        t2_ewma_upd = jnp.where(first_trans, tier2_mse, (1.0 - rho) * hier_state.tier2_err_ewma + rho * tier2_mse)
        t1_ewma = jnp.where(has_prev, t1_ewma_upd, hier_state.tier1_err_ewma)
        t2_ewma = jnp.where(has_prev, t2_ewma_upd, hier_state.tier2_err_ewma)

        next_hier = MemoryHierarchyState(
            titans=titans_next,
            wmcahn=wm_state,
            surprise=surp_next,
            states=states_curr,
            prev_obs=obs_curr,
            has_prev=jnp.asarray(True),
            tier1_err_ewma=t1_ewma,
            tier2_err_ewma=t2_ewma,
            steps=hier_state.steps + jnp.asarray(1, dtype=jnp.int32),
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
            "tier3_confidence": t3_res.confidence,
            "tier3_improved": t3_improved,
            "tier3_wrote_slot": wrote_t3,
            "surprise_z": surprise_z,
            "max_gate": max_gate,
            "y_hat_combined": y_hat_combined,
        }
        return model, param_opt_state, next_hier, info

    return step
