"""Plug-'n-play general-purpose online learning & Active Inference PBN agent.

Composes all five pillars of the online Predictive Brain Network stack behind a
clean, JAX/Equinox-idiomatic functional API (`build_pbn_agent`,
`pbn_agent_observe`, `pbn_agent_act`, `reset_pbn_agent_episode`,
`save_pbn_agent_checkpoint`, `load_pbn_agent_checkpoint`):

1. **Tier-1 Online Local-Gradient PBN**: `dpc_cgc` multi-timescale posterior
   memory + exact single-pass local e-prop traces + Online SIGReg + spatially
   pooled sensory error highways + learned spatial/unit precision heads +
   precision-weighted forward attention (`kalman_precision` /
   `precision_error_gate`) driven by internal surprise + top-down goal salience.
2. **Lifelong Multi-Tier Memory & Consolidation**: Tier-2 Titans/HOPE CMS +
   Tier-2.5 Product-Key Semantic Memory + Tier-3 DP-PAM W-MCAHN operating on
   compact semantic latents (`memory_scope="top_dense"` on 3-D visual inputs,
   `decode_mode="auto"` using PBN's native top-down decoder), protected by a
   slow-EMA continual anchor and closed-loop generative latent CLS replay into
   Tier-1 PBN.
3. **Fast Latent-Space Imagination & Full-Spectrum Epistemic EFE**: Online
   heteroscedastic residual dynamics ensemble (`PbnLatentDynamicsEnsemble`)
   disentangling reducible epistemic BALD IG from irreducible aleatoric
   ambiguity (Noisy-TV safe), fused directly with `PbnMultiHorizonState`
   long-horizon shortcuts and trusted Tier-2/2.5/3 latent memory recall.
4. **Amortised System-2 -> System-1 Habit Distillation**: Continuously distills
   System-2 EFE posteriors into fast System-1 habitual policies
   (`BayesianHabitualPolicyState` or `BayesianContinuousHabitualPolicyState`)
   over compact resolution-invariant `extract_pbn_latent_belief` features.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray
import optax

from pc_nox.models.graph.policy import (
    BayesianContinuousHabitualPolicyConfig,
    BayesianContinuousHabitualPolicyState,
    BayesianHabitualPolicyConfig,
    BayesianHabitualPolicyState,
    DiscreteCEMState,
    act_bayesian_continuous_habitual_policy,
    act_bayesian_habitual_policy,
    init_bayesian_continuous_habitual_policy,
    init_bayesian_habitual_policy,
    init_discrete_cem_state,
)

from .agentic import (
    PbnMultiHorizonState,
    compute_pbn_system2_trust,
    init_pbn_multihorizon,
    update_pbn_multihorizon,
)
from .continual import PbnContinualAnchorConfig, PbnReplayConfig
from .latent_aif import (
    PbnLatentContinuousPlanResult,
    PbnLatentDiscretePlanResult,
    PbnLatentDynamicsEnsemble,
    PbnLatentEFEWeights,
    PbnLatentEnsembleConfig,
    PbnLatentRollout,
    distill_efe_to_continuous_habit,
    distill_efe_to_discrete_habit,
    extract_pbn_latent_belief,
    init_pbn_latent_ensemble,
    plan_pbn_latent_continuous_efe,
    plan_pbn_latent_discrete_efe,
    update_pbn_latent_ensemble,
)
from .memory_hierarchy import (
    PbnMemoryHierarchyConfig,
    PbnMemoryHierarchyState,
    PbnSystem,
    _json_safe,
    build_pbn_system,
    load_pbn_system_checkpoint,
    make_pbn_hierarchy_step,
    reset_pbn_hierarchy_episode,
    save_pbn_system_checkpoint,
)
from .model import PredictiveBrainNetwork
from .precision import compute_pbn_attention_gains


Shape = Union[int, Tuple[int, ...]]


@dataclass(frozen=True)
class PbnAgentConfig:
    """Configuration for a general-purpose online learning & Active Inference PBN agent."""

    # --- Tier-1 PBN perception, memory cell & precision/attention ---
    widths: Optional[Tuple[int, ...]] = None
    stage_shapes: Optional[Tuple[Shape, ...]] = None
    n_levels: int = 3
    variant: str = "online_local"
    sigreg_mode: str = "ema"
    sigreg_weight: float = 0.05
    memory_kind: str = "dpc_cgc"
    enable_eligibility_traces: bool = True
    enable_precision: bool = True
    precision_granularity: str = "auto"  # "auto" -> "spatial" on 3-D, "unit" on 1-D
    prior_merge: str = "kalman_precision"  # "kalman_precision" | "precision_error_gate" | "pass_through"
    conv_decoder_kind: str = "conv_upsample"
    coord_conv: bool = False
    pool_mode: str = "gap"  # "gap" | "spatial_softmax" | "gap_and_softmax"
    highway_alpha: Optional[float] = None
    highway_grid_size: Optional[int] = None
    max_horizon: float = 32.0
    dropout_rate: float = 0.05
    wm_lr: float = 1e-3

    # --- Internal surprise + goal-gradient forward attention ---
    enable_internal_attention: bool = True
    attention_gain_min: float = 0.5
    attention_gain_max: float = 2.0
    attention_temperature: float = 1.5
    attention_surprise_weight: float = 1.0
    attention_goal_weight: float = 1.0

    # --- Lifelong multi-tier memory & Tier-1 continual consolidation ---
    enable_3tier: bool = True
    enable_dp_pam: bool = True
    enable_product_key: bool = True
    enable_stratified_novelty: bool = True
    memory_scope: str = "auto"  # "auto" -> "top_dense" on 3-D, "all" on 1-D
    decode_mode: str = "auto"  # "auto" | "rls" | "native_decoder"
    enable_continual_anchor: bool = True
    anchor_strength: float = 0.05
    anchor_ema_decay: float = 0.995
    enable_tier1_replay: bool = True
    replay_mode: str = "generative_latent"  # "generative_latent" | "keyframe"
    replay_capacity: int = 64
    replay_every: int = 8
    replay_batch_size: int = 2
    replay_min_fill: int = 4
    auto_refresh_every: int = 200
    control_timing: str = "transition"

    # --- Action space & interoception ---
    action_mode: str = "discrete"  # "discrete" | "continuous"
    num_actions: int = 4
    action_low: Tuple[float, ...] = (-1.0,)
    action_high: Tuple[float, ...] = (1.0,)
    intero_dim: int = 0

    # --- Latent-space ensemble imagination & EFE planning ---
    ensemble_members: int = 5
    ensemble_hidden_dim: int = 128
    ensemble_lr: float = 1e-3
    ensemble_replay_capacity: int = 256
    ensemble_replay_batch_size: int = 4
    efe_horizon: int = 5
    efe_beta: float = 4.0
    efe_max_exact_policies: int = 64
    efe_cem_samples: int = 32
    efe_cem_elites: int = 8
    efe_cem_iters: int = 2
    efe_noise_beta: float = 1.5
    efe_elite_keep_frac: float = 0.3
    efe_n_centers: int = 1
    efe_grad_refine_steps: int = 0
    efe_weights: PbnLatentEFEWeights = field(default_factory=PbnLatentEFEWeights)
    # Surprise-gated intermittent action-chunk execution (1 = replan every step)
    plan_commit_steps: int = 1
    replan_surprise_z: float = 2.0
    # Surprise-gated precision damping of System-2 under extreme OOD world-model error
    s2_ood_surprise_z: float = 3.0
    s2_min_trust: float = 0.15
    s2_trust_slope: float = 1.5

    # --- Multi-horizon shortcut forecaster ---
    enable_multihorizon: bool = True
    mh_horizons: Tuple[int, ...] = (2, 4, 8)
    mh_forgetting: float = 0.998

    # --- Amortised System-1 habitual policy ---
    enable_habit: bool = True
    habit_lr: float = 1e-3
    habit_hidden_dim: int = 64
    habit_ema_decay: float = 0.998
    habit_ema_gate_positive: bool = True
    habit_awr_neg_repel: float = 0.0
    efe_distill_weight: float = 0.25
    habit_blend: float = 0.30
    err_pool_shape: Tuple[int, int] = (4, 4)


class PbnAgentState(eqx.Module):
    """Pure functional PyTree holding all mutable online state of a `PbnAgent`."""

    model: PredictiveBrainNetwork
    wm_opt_state: Any
    hier_state: PbnMemoryHierarchyState
    latent_ens: PbnLatentDynamicsEnsemble
    mh_state: Optional[PbnMultiHorizonState]
    discrete_habit: Optional[BayesianHabitualPolicyState]
    continuous_habit: Optional[BayesianContinuousHabitualPolicyState]
    cem_state: Optional[DiscreteCEMState]
    cont_plan_mean: Optional[Array]
    committed_plan: Array
    plan_steps_remaining: Array
    last_surprise_z: Array
    prev_z: Array
    prev_ctrl: Array
    prev_obs_err: Array
    prev_log_prec: Array
    prev_intero: Array
    attention_gains: Optional[Tuple[Array, ...]]
    episode_id: Array
    has_prev: Array
    steps: Array


@dataclass
class PbnAgent:
    """Bundled static configuration, optimisers, and initial state for an online PBN agent."""

    config: PbnAgentConfig
    in_shape: Tuple[int, ...]
    action_dim: int
    latent_dim: int
    belief_dim: int
    pbn_system: PbnSystem
    step_fn: Callable[..., Any]
    habit_optim: Optional[optax.GradientTransformation]
    habit_config: Optional[Union[BayesianHabitualPolicyConfig, BayesianContinuousHabitualPolicyConfig]]
    state: PbnAgentState
    metadata: Dict[str, Any]


@dataclass
class LoadedPbnAgentCheckpoint:
    """Result returned by `load_pbn_agent_checkpoint`."""

    agent: PbnAgent
    state: PbnAgentState
    metadata: Dict[str, Any]


def _resolve_action_dim(cfg: PbnAgentConfig) -> int:
    if cfg.action_mode == "discrete":
        return int(cfg.num_actions)
    if cfg.action_mode == "continuous":
        if len(cfg.action_low) != len(cfg.action_high) or len(cfg.action_low) == 0:
            raise ValueError("action_low and action_high must be non-empty tuples of equal length")
        return len(cfg.action_low)
    raise ValueError(f"action_mode must be 'discrete' or 'continuous', got {cfg.action_mode!r}")


def _encode_action_control(action: Array, cfg: PbnAgentConfig, action_dim: int) -> Array:
    if cfg.action_mode == "discrete":
        a = jnp.asarray(action)
        if a.ndim == 0 or (a.ndim == 1 and a.shape[0] == 1 and a.dtype in (jnp.int32, jnp.int64, jnp.uint32)):
            idx = jnp.reshape(a, ()).astype(jnp.int32)
            return jax.nn.one_hot(idx, action_dim, dtype=jnp.float32)
        return jnp.reshape(a.astype(jnp.float32), (action_dim,))
    return jnp.reshape(jnp.asarray(action, dtype=jnp.float32), (action_dim,))


def _unit_attention_gains(model: PredictiveBrainNetwork) -> Tuple[Array, ...]:
    """Static-shape initial unit attention gain map per PBN level."""
    gains = []
    for spec in model.config.level_specs:
        if len(spec.in_shape) == 3:
            gains.append(jnp.ones((1, spec.in_shape[1], spec.in_shape[2]), dtype=jnp.float32))
        else:
            gains.append(jnp.ones(spec.in_shape, dtype=jnp.float32))
    return tuple(gains)


def build_pbn_agent(
    in_dim_or_shape: Shape,
    *,
    config: PbnAgentConfig = PbnAgentConfig(),
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnAgent:
    """Build a complete, plug-'n-play general-purpose online learning PBN agent.

    Args:
        in_dim_or_shape: Observation dimension `int` / `(D,)` or 3-D `(C, H, W)`.
        config: `PbnAgentConfig` specifying perception, lifelong memory,
            latent-space imagination, EFE weights, and amortised habit settings.
        key: JAX PRNG key.

    Returns:
        `PbnAgent` containing static builders/optimisers and initial `PbnAgentState`.
    """
    is_spatial = isinstance(in_dim_or_shape, tuple) and len(in_dim_or_shape) == 3
    in_shape: Tuple[int, ...] = (
        tuple(int(x) for x in in_dim_or_shape)
        if isinstance(in_dim_or_shape, tuple)
        else (int(in_dim_or_shape),)
    )
    act_dim = _resolve_action_dim(config)
    intero_dim = int(config.intero_dim)

    eff_prec_gran = (
        ("spatial" if is_spatial else "unit")
        if config.precision_granularity == "auto"
        else str(config.precision_granularity)
    )
    eff_mem_scope = (
        ("top_dense" if is_spatial else "all")
        if config.memory_scope == "auto"
        else str(config.memory_scope)
    )

    k_sys, k_ens, k_mh, k_hab = jr.split(key, 4)

    base_hcfg = PbnMemoryHierarchyConfig(
        control_timing=str(config.control_timing),
        memory_scope=eff_mem_scope,
        decode_mode=str(config.decode_mode),
        enable_titans_hope=bool(config.enable_3tier),
        enable_wmcahn=bool(config.enable_3tier),
        enable_dp_pam=bool(config.enable_dp_pam and config.enable_3tier),
        enable_product_key=bool(config.enable_product_key and config.enable_3tier),
        enable_stratified_novelty=bool(config.enable_stratified_novelty),
        enable_continual_anchor=bool(config.enable_continual_anchor),
        continual_anchor_config=PbnContinualAnchorConfig(
            ema_decay=float(config.anchor_ema_decay),
            anchor_strength=float(config.anchor_strength),
        ),
        enable_tier1_replay=bool(config.enable_tier1_replay),
        replay_config=PbnReplayConfig(
            mode=str(config.replay_mode),
            capacity=int(config.replay_capacity),
            replay_every=int(config.replay_every),
            replay_batch_size=int(config.replay_batch_size),
            min_buffer_fill=int(config.replay_min_fill),
        ),
        auto_refresh_every=int(config.auto_refresh_every),
    )

    wm_optim = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(float(config.wm_lr), weight_decay=1e-5),
    )
    pbn_sys = build_pbn_system(
        in_shape,
        widths=config.widths,
        stage_shapes=config.stage_shapes,
        n_levels=int(config.n_levels),
        variant=str(config.variant),
        sigreg_mode=str(config.sigreg_mode),
        sigreg_weight=float(config.sigreg_weight),
        memory_kind=str(config.memory_kind),
        action_dim=act_dim,
        intero_dim=intero_dim,
        enable_precision=bool(config.enable_precision),
        precision_granularity=eff_prec_gran,
        prior_merge=str(config.prior_merge),
        conv_decoder_kind=str(config.conv_decoder_kind),
        coord_conv=bool(config.coord_conv),
        pool_mode=str(config.pool_mode),
        enable_eligibility_traces=bool(config.enable_eligibility_traces),
        highway_alpha=config.highway_alpha,
        highway_grid_size=config.highway_grid_size,
        max_horizon=float(config.max_horizon),
        dropout_rate=float(config.dropout_rate),
        param_optim=wm_optim,
        enable_titans_hope=bool(config.enable_3tier),
        enable_wmcahn=bool(config.enable_3tier),
        enable_dp_pam=bool(config.enable_dp_pam and config.enable_3tier),
        enable_product_key=bool(config.enable_product_key and config.enable_3tier),
        enable_stratified_novelty=bool(config.enable_stratified_novelty),
        enable_continual_anchor=bool(config.enable_continual_anchor),
        enable_tier1_replay=bool(config.enable_tier1_replay),
        memory_scope=eff_mem_scope,
        decode_mode=str(config.decode_mode),
        auto_refresh_every=int(config.auto_refresh_every),
        hier_config=base_hcfg,
        key=k_sys,
    )

    z_dim = int(pbn_sys.hier_state.prev_z.shape[0])
    ens_cfg = PbnLatentEnsembleConfig(
        n_members=int(config.ensemble_members),
        hidden_dim=int(config.ensemble_hidden_dim),
        lr=float(config.ensemble_lr),
        replay_capacity=int(config.ensemble_replay_capacity),
        replay_batch_size=int(config.ensemble_replay_batch_size),
    )
    latent_ens = init_pbn_latent_ensemble(
        z_dim,
        action_dim=act_dim,
        intero_dim=intero_dim,
        config=ens_cfg,
        key=k_ens,
    )

    mh_target_dim = intero_dim if intero_dim > 0 else z_dim
    mh_state = (
        init_pbn_multihorizon(
            pbn_sys.model,
            horizons=tuple(int(h) for h in config.mh_horizons),
            target_shape=(mh_target_dim,),
            latent_levels=pbn_sys.latent_levels,
            forgetting=float(config.mh_forgetting),
            hier_config=pbn_sys.hier_config,
            key=k_mh,
        )
        if config.enable_multihorizon
        else None
    )

    # Probe exact compact latent belief dimension
    zero_z = jnp.zeros((z_dim,), dtype=jnp.float32)
    zero_err = jnp.zeros(in_shape, dtype=jnp.float32)
    zero_lp = jnp.zeros(
        (1, in_shape[1], in_shape[2]) if (is_spatial and eff_prec_gran == "spatial") else in_shape,
        dtype=jnp.float32,
    )
    zero_intero = jnp.zeros((intero_dim,), dtype=jnp.float32)
    sample_belief = extract_pbn_latent_belief(
        zero_z,
        obs_err=zero_err,
        log_prec=zero_lp if config.enable_precision else None,
        intero=zero_intero if intero_dim > 0 else None,
        err_pool_shape=config.err_pool_shape,
    )
    belief_dim = int(sample_belief.shape[0])

    d_hab = c_hab = hab_optim = hab_cfg = None
    if config.enable_habit:
        if config.action_mode == "discrete":
            d_cfg = BayesianHabitualPolicyConfig(
                policy_lr=float(config.habit_lr),
                hidden_dim=int(config.habit_hidden_dim) if int(config.habit_hidden_dim) > 0 else None,
                ema_decay=float(config.habit_ema_decay),
                ema_gate_positive=bool(config.habit_ema_gate_positive),
            )
            d_hab, hab_optim, hab_cfg = init_bayesian_habitual_policy(
                None, int(config.num_actions), feature_dim=belief_dim, config=d_cfg, key=k_hab
            )
        else:
            c_cfg = BayesianContinuousHabitualPolicyConfig(
                action_low=tuple(float(x) for x in config.action_low),
                action_high=tuple(float(x) for x in config.action_high),
                hidden_dim=int(config.habit_hidden_dim) if int(config.habit_hidden_dim) > 0 else None,
                policy_lr=float(config.habit_lr),
                ema_decay=float(config.habit_ema_decay),
                ema_gate_positive=bool(config.habit_ema_gate_positive),
                awr_neg_repel=float(config.habit_awr_neg_repel),
            )
            c_hab, hab_optim, hab_cfg = init_bayesian_continuous_habitual_policy(
                None, act_dim, feature_dim=belief_dim, config=c_cfg, key=k_hab
            )

    cem_state = (
        init_discrete_cem_state(int(config.num_actions), int(config.efe_horizon))
        if config.action_mode == "discrete"
        else None
    )
    cont_plan_mean = (
        jnp.zeros((int(config.efe_horizon), act_dim), dtype=jnp.float32)
        if config.action_mode == "continuous"
        else None
    )
    att_init = _unit_attention_gains(pbn_sys.model) if config.enable_internal_attention else None

    h_int = int(config.efe_horizon)
    committed_init = (
        jnp.zeros((h_int,), dtype=jnp.int32)
        if config.action_mode == "discrete"
        else jnp.zeros((h_int, act_dim), dtype=jnp.float32)
    )
    state = PbnAgentState(
        model=pbn_sys.model,
        wm_opt_state=pbn_sys.opt_state,
        hier_state=pbn_sys.hier_state,
        latent_ens=latent_ens,
        mh_state=mh_state,
        discrete_habit=d_hab,
        continuous_habit=c_hab,
        cem_state=cem_state,
        cont_plan_mean=cont_plan_mean,
        committed_plan=committed_init,
        plan_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
        last_surprise_z=jnp.asarray(0.0, dtype=jnp.float32),
        prev_z=zero_z,
        prev_ctrl=jnp.zeros((act_dim,), dtype=jnp.float32),
        prev_obs_err=zero_err,
        prev_log_prec=zero_lp,
        prev_intero=zero_intero,
        attention_gains=att_init,
        episode_id=jnp.asarray(0, dtype=jnp.int32),
        has_prev=jnp.asarray(False),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )

    meta = {
        "in_shape": list(in_shape),
        "action_mode": str(config.action_mode),
        "action_dim": int(act_dim),
        "latent_dim": int(z_dim),
        "belief_dim": int(belief_dim),
        "agent_config": _json_safe(asdict(config)),
        **pbn_sys.metadata,
    }
    step_fn_with_out = make_pbn_hierarchy_step(
        pbn_sys.param_optim,
        pbn_sys.latent_levels,
        pbn_sys.hier_config,
        return_outputs=True,
    )
    return PbnAgent(
        config=config,
        in_shape=in_shape,
        action_dim=act_dim,
        latent_dim=z_dim,
        belief_dim=belief_dim,
        pbn_system=pbn_sys,
        step_fn=step_fn_with_out,
        habit_optim=hab_optim,
        habit_config=hab_cfg,
        state=state,
        metadata=meta,
    )


def reset_pbn_agent_episode(
    agent: PbnAgent,
    state: PbnAgentState,
    *,
    episode_id: Optional[int] = None,
) -> PbnAgentState:
    """Reset episodic recurrent traces and planning warm-starts while preserving all lifelong memories."""
    hier_reset = reset_pbn_hierarchy_episode(
        state.hier_state,
        state.model,
        agent.pbn_system.latent_levels,
        agent.pbn_system.hier_config,
    )
    next_ep = (
        jnp.asarray(int(episode_id), dtype=jnp.int32)
        if episode_id is not None
        else state.episode_id + jnp.asarray(1, dtype=jnp.int32)
    )
    cem_reset = (
        init_discrete_cem_state(int(agent.config.num_actions), int(agent.config.efe_horizon))
        if agent.config.action_mode == "discrete"
        else None
    )
    cont_reset = (
        jnp.zeros((int(agent.config.efe_horizon), agent.action_dim), dtype=jnp.float32)
        if agent.config.action_mode == "continuous"
        else None
    )
    att_reset = _unit_attention_gains(state.model) if agent.config.enable_internal_attention else None
    return eqx.tree_at(
        lambda s: (
            s.hier_state,
            s.cem_state,
            s.cont_plan_mean,
            s.committed_plan,
            s.plan_steps_remaining,
            s.last_surprise_z,
            s.prev_z,
            s.prev_ctrl,
            s.prev_obs_err,
            s.prev_log_prec,
            s.prev_intero,
            s.attention_gains,
            s.episode_id,
            s.has_prev,
        ),
        state,
        (
            hier_reset,
            cem_reset,
            cont_reset,
            jnp.zeros_like(state.committed_plan),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.zeros_like(state.prev_z),
            jnp.zeros_like(state.prev_ctrl),
            jnp.zeros_like(state.prev_obs_err),
            jnp.zeros_like(state.prev_log_prec),
            jnp.zeros_like(state.prev_intero),
            att_reset,
            next_ep,
            jnp.asarray(False),
        ),
        is_leaf=lambda x: x is None,
    )


def pbn_agent_observe(
    agent: PbnAgent,
    state: PbnAgentState,
    obs: Array,
    *,
    action_taken: Optional[Array] = None,
    intero_target: Optional[Array] = None,
    goal_salience_fn: Optional[Callable[[Array], Array]] = None,
    train: bool = True,
    update_memory: Optional[bool] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[PbnAgentState, Dict[str, Array]]:
    """Run one online ($B=1, T=1$) perception, continual memory, attention, and dynamics-learning step.

    Args:
        agent: Static `PbnAgent` bundle.
        state: Current `PbnAgentState`.
        obs: Current observation matching `agent.in_shape`.
        action_taken: Optional action executed to reach `obs` (defaults to `state.prev_ctrl`).
        intero_target: Optional interoceptive vector `(intero_dim,)`.
        goal_salience_fn: Optional differentiable scalar utility `U(x) -> scalar`
            for top-down goal-gradient sensory attention.
        train: If `True`, updates Tier-1 PBN, continual anchor/replay, Tier-2/2.5/3
            memory, latent dynamics ensemble, and multi-horizon forecaster.
        update_memory: Optional override controlling whether Tier-2/2.5/3 episodic
            and parametric memories (plus replay buffer / EWMAs) are updated on this
            tick. Defaults to `train` (so pure evaluation with `train=False` does not
            mutate memories; pass `train=False, update_memory=True` to opt in to
            test-time episodic adaptation).
        key: JAX PRNG key.

    Returns:
        `(next_state, metrics_dict)`.
    """
    k_step, k_ens = jr.split(key, 2)
    x_t = jnp.asarray(obs, dtype=jnp.float32)
    ctrl = (
        state.prev_ctrl
        if action_taken is None
        else _encode_action_control(action_taken, agent.config, agent.action_dim)
    )
    eff_update_mem = bool(train) if update_memory is None else bool(update_memory)
    ctrl_timing = agent.pbn_system.hier_config.control_timing
    u_trans_ens = ctrl if ctrl_timing == "transition" else state.prev_ctrl
    intero_j = (
        jnp.asarray(intero_target, dtype=jnp.float32)
        if intero_target is not None
        else (jnp.zeros((agent.config.intero_dim,), dtype=jnp.float32) if agent.config.intero_dim > 0 else None)
    )

    # 1. Online Tier-1 PBN + 3-Tier Memory + Continual Anchor + Generative Replay
    model_next, opt_out, hier_next, step_info, out_curr = agent.step_fn(
        state.model,
        state.wm_opt_state if train else None,
        state.hier_state,
        x_t,
        control_input=ctrl,
        attention_gains=state.attention_gains,
        intero_target=intero_j,
        update_memory=eff_update_mem,
        key=k_step,
    )
    wm_opt_next = opt_out if train else state.wm_opt_state
    z_curr = hier_next.prev_z

    # 2. Compute next-step internal surprise + top-down goal attention gains
    if agent.config.enable_internal_attention and out_curr is not None:
        att_dict = compute_pbn_attention_gains(
            out_curr,
            model_next.config.names,
            goal_salience_fn=goal_salience_fn,
            x_curr=x_t,
            surprise_weight=float(agent.config.attention_surprise_weight),
            goal_weight=float(agent.config.attention_goal_weight),
            gain_min=float(agent.config.attention_gain_min),
            gain_max=float(agent.config.attention_gain_max),
            temperature=float(agent.config.attention_temperature),
        )
        next_att = tuple(att_dict[name] for name in model_next.config.names)
    else:
        next_att = state.attention_gains

    # 3. Update online bootstrapped latent dynamics ensemble on (prev_z, u_trans) -> (z_curr, intero_j)
    if train:
        ens_next, ens_metrics = update_pbn_latent_ensemble(
            state.latent_ens,
            state.prev_z,
            z_curr,
            control=u_trans_ens,
            intero_target=intero_j,
            should_update=state.has_prev,
            key=k_ens,
        )
        ens_nll = ens_metrics["ens_loss"]
        ens_mse = ens_metrics["ens_lat_mse"]
    else:
        ens_next = state.latent_ens
        ens_nll = jnp.asarray(0.0, dtype=jnp.float32)
        ens_mse = jnp.asarray(0.0, dtype=jnp.float32)

    # 4. Update explicit multi-horizon Bayesian shortcut forecaster
    mh_next = state.mh_state
    if mh_next is not None and train:
        mh_tgt = intero_j if (intero_j is not None and agent.config.intero_dim > 0) else z_curr
        mh_next = update_pbn_multihorizon(
            mh_next,
            z_curr,
            mh_tgt,
            control_input=ctrl,
            episode_id=state.episode_id,
            control_timing=ctrl_timing,
        )

    obs_err = (
        jax.lax.stop_gradient(out_curr.prediction_errors[0])
        if out_curr is not None
        else (x_t - step_info["y_hat_combined"])
    )
    log_prec = (
        jax.lax.stop_gradient(out_curr.prior_log_precisions[0])
        if (out_curr is not None and out_curr.prior_log_precisions is not None)
        else state.prev_log_prec
    )
    # Match exact static shape of prev_log_prec
    if log_prec.shape != state.prev_log_prec.shape:
        log_prec = jnp.broadcast_to(log_prec, state.prev_log_prec.shape)

    next_state = PbnAgentState(
        model=model_next,
        wm_opt_state=wm_opt_next,
        hier_state=hier_next,
        latent_ens=ens_next,
        mh_state=mh_next,
        discrete_habit=state.discrete_habit,
        continuous_habit=state.continuous_habit,
        cem_state=state.cem_state,
        cont_plan_mean=state.cont_plan_mean,
        committed_plan=state.committed_plan,
        plan_steps_remaining=state.plan_steps_remaining,
        last_surprise_z=jnp.asarray(step_info.get("surprise_z", 0.0), dtype=jnp.float32),
        prev_z=z_curr,
        prev_ctrl=ctrl,
        prev_obs_err=obs_err,
        prev_log_prec=log_prec,
        prev_intero=intero_j if intero_j is not None else state.prev_intero,
        attention_gains=next_att,
        episode_id=state.episode_id,
        has_prev=jnp.asarray(True),
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )

    metrics = {
        **step_info,
        "latent_ens_nll": ens_nll,
        "latent_ens_mse": ens_mse,
    }
    return next_state, metrics


def pbn_agent_act(
    agent: PbnAgent,
    state: PbnAgentState,
    *,
    latent_preference: Optional[Array] = None,
    latent_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    risk_fn: Optional[Callable[[PbnLatentRollout], Array]] = None,
    mh_risk_fn: Optional[Callable[[Dict[int, Any]], Array]] = None,
    deterministic: bool = False,
    distill_habit: bool = True,
    update_habit_norm: bool = True,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[PbnAgentState, Array, Dict[str, Any]]:
    """Select an action via latent-space epistemic EFE + multi-horizon shortcut + amortised habit.

    Args:
        agent: Static `PbnAgent` bundle.
        state: Current `PbnAgentState`.
        latent_preference: Preferred target latent vector `(latent_dim,)`.
        latent_pref_precision: Precision weight on `latent_preference`.
        intero_preference: Preferred interoceptive vector `(intero_dim,)`.
        intero_pref_precision: Precision weight on `intero_preference`.
        risk_fn: Optional custom risk function `rollout -> (H,)` risk per step.
        mh_risk_fn: Optional custom multi-horizon shortcut risk function.
        deterministic: If `True`, select argmax / mean action.
        distill_habit: If `True` and `enable_habit`, distills System-2 EFE into System-1.
        update_habit_norm: Whether to update the System-1 running belief normaliser.
        key: JAX PRNG key.

    Returns:
        `(next_state, action, plan_info_dict)`.
    """
    cfg = agent.config
    commit_n = max(1, int(cfg.plan_commit_steps))

    def _run_replan(st: PbnAgentState) -> Tuple[PbnAgentState, Array, Dict[str, Any]]:
        k_hab, k_plan = jr.split(key, 2)
        z_cur = st.prev_z
        s2_trust = (
            compute_pbn_system2_trust(
                st.last_surprise_z,
                surprise_threshold=float(cfg.s2_ood_surprise_z),
                min_trust=float(cfg.s2_min_trust),
                slope=float(cfg.s2_trust_slope),
            )
            if cfg.enable_habit
            else jnp.asarray(1.0, dtype=jnp.float32)
        )
        belief = extract_pbn_latent_belief(
            z_cur,
            obs_err=st.prev_obs_err,
            log_prec=st.prev_log_prec if cfg.enable_precision else None,
            intero=st.prev_intero if cfg.intero_dim > 0 else None,
            err_pool_shape=cfg.err_pool_shape,
        )

        if cfg.action_mode == "discrete":
            d_hab = st.discrete_habit
            habit_logits = None
            phi = None
            if cfg.enable_habit and d_hab is not None and agent.habit_config is not None:
                d_hab, phi, habit_logits, _, _, _ = act_bayesian_habitual_policy(
                    d_hab,
                    features=belief,
                    config=agent.habit_config,
                    key=k_hab,
                    update_norm=update_habit_norm,
                    greedy=True,
                )

            plan: PbnLatentDiscretePlanResult = plan_pbn_latent_discrete_efe(
                st.latent_ens,
                z_cur,
                num_actions=int(cfg.num_actions),
                horizon=int(cfg.efe_horizon),
                beta=jnp.asarray(float(cfg.efe_beta), dtype=jnp.float32) * s2_trust,
                max_exact_policies=int(cfg.efe_max_exact_policies),
                n_cem_samples=int(cfg.efe_cem_samples),
                n_cem_elites=int(cfg.efe_cem_elites),
                n_cem_iters=int(cfg.efe_cem_iters),
                cem_state=st.cem_state,
                deterministic=deterministic,
                habit_logits=(float(cfg.habit_blend) * habit_logits) if habit_logits is not None else None,
                latent_preference=latent_preference,
                latent_pref_precision=latent_pref_precision,
                intero_preference=intero_preference,
                intero_pref_precision=intero_pref_precision,
                risk_fn=risk_fn,
                multihorizon_state=st.mh_state,
                mh_risk_fn=mh_risk_fn,
                weights=cfg.efe_weights,
                hier_state=st.hier_state if cfg.enable_3tier else None,
                hier_config=agent.pbn_system.hier_config if cfg.enable_3tier else None,
                model_for_key=st.model if cfg.enable_3tier else None,
                key=k_plan,
            )

            distill_loss = jnp.asarray(0.0, dtype=jnp.float32)
            if (
                distill_habit
                and cfg.enable_habit
                and cfg.efe_distill_weight > 0.0
                and d_hab is not None
                and phi is not None
                and agent.habit_optim is not None
                and agent.habit_config is not None
            ):
                d_hab, distill_loss = distill_efe_to_discrete_habit(
                    d_hab,
                    agent.habit_optim,
                    phi,
                    plan.action_probs,
                    config=agent.habit_config,
                    distill_weight=jnp.asarray(float(cfg.efe_distill_weight), dtype=jnp.float32) * s2_trust,
                )

            action = plan.action
            ctrl = _encode_action_control(action, cfg, agent.action_dim)
            rem_after = min(commit_n - 1, max(int(cfg.efe_horizon) - 1, 0))
            next_chunk = jnp.concatenate([plan.best_sequence[1:], plan.best_sequence[-1:]], axis=0)
            next_state = eqx.tree_at(
                lambda s: (s.discrete_habit, s.cem_state, s.committed_plan, s.plan_steps_remaining, s.prev_ctrl),
                st,
                (
                    d_hab,
                    plan.cem_state if plan.cem_state is not None else st.cem_state,
                    next_chunk,
                    jnp.asarray(rem_after, dtype=jnp.int32),
                    ctrl,
                ),
                is_leaf=lambda x: x is None,
            )
            return next_state, action, {
                "action_probs": plan.action_probs,
                "best_efe": plan.best_efe,
                "distill_loss": distill_loss,
                "plan": plan,
                "replan": jnp.asarray(True),
                "s2_trust": s2_trust,
            }

        # --- Continuous action mode ---
        c_hab = st.continuous_habit
        phi = None
        habit_action = None
        if cfg.enable_habit and c_hab is not None and agent.habit_config is not None:
            c_hab, phi, habit_mean_act, _, _, _, _ = act_bayesian_continuous_habitual_policy(
                c_hab,
                features=belief,
                config=agent.habit_config,
                key=k_hab,
                update_norm=update_habit_norm,
                greedy=True,
            )
            habit_action = habit_mean_act

        lo = jnp.asarray(cfg.action_low, dtype=jnp.float32)
        hi = jnp.asarray(cfg.action_high, dtype=jnp.float32)
        h_int = int(cfg.efe_horizon)
        if st.cont_plan_mean is not None:
            tail = habit_action[None, :] if habit_action is not None else jnp.zeros((1, agent.action_dim), dtype=jnp.float32)
            shifted = jnp.concatenate([st.cont_plan_mean[1:], tail], axis=0)
            init_mean = (
                (1.0 - float(cfg.habit_blend)) * shifted
                + float(cfg.habit_blend) * jnp.broadcast_to(tail, (h_int, agent.action_dim))
                if habit_action is not None
                else shifted
            )
        else:
            init_mean = None

        plan_c: PbnLatentContinuousPlanResult = plan_pbn_latent_continuous_efe(
            st.latent_ens,
            z_cur,
            horizon=h_int,
            action_low=lo,
            action_high=hi,
            n_samples=int(cfg.efe_cem_samples),
            n_elites=int(cfg.efe_cem_elites),
            n_iters=int(cfg.efe_cem_iters),
            init_mean=init_mean,
            noise_beta=float(cfg.efe_noise_beta),
            elite_keep_frac=float(cfg.efe_elite_keep_frac),
            n_centers=int(cfg.efe_n_centers),
            grad_refine_steps=int(cfg.efe_grad_refine_steps),
            latent_preference=latent_preference,
            latent_pref_precision=latent_pref_precision,
            intero_preference=intero_preference,
            intero_pref_precision=intero_pref_precision,
            risk_fn=risk_fn,
            multihorizon_state=st.mh_state,
            mh_risk_fn=mh_risk_fn,
            weights=cfg.efe_weights,
            hier_state=st.hier_state if cfg.enable_3tier else None,
            hier_config=agent.pbn_system.hier_config if cfg.enable_3tier else None,
            model_for_key=st.model if cfg.enable_3tier else None,
            key=k_plan,
        )

        distill_loss = jnp.asarray(0.0, dtype=jnp.float32)
        if (
            distill_habit
            and cfg.enable_habit
            and cfg.efe_distill_weight > 0.0
            and c_hab is not None
            and phi is not None
            and agent.habit_optim is not None
            and agent.habit_config is not None
        ):
            c_hab, distill_loss = distill_efe_to_continuous_habit(
                c_hab,
                agent.habit_optim,
                phi,
                plan_c.action,
                config=agent.habit_config,
                distill_weight=jnp.asarray(float(cfg.efe_distill_weight), dtype=jnp.float32) * s2_trust,
            )

        if habit_action is not None:
            base_hab_w = float(cfg.habit_blend) if (not deterministic and float(cfg.habit_blend) > 0.0) else 0.0
            eff_hab_w = jnp.asarray(1.0, dtype=jnp.float32) - (1.0 - base_hab_w) * s2_trust
            action = jnp.clip((1.0 - eff_hab_w) * plan_c.action + eff_hab_w * habit_action, lo, hi)
        else:
            action = plan_c.action
        ctrl = _encode_action_control(action, cfg, agent.action_dim)
        rem_after = min(commit_n - 1, max(int(cfg.efe_horizon) - 1, 0))
        next_chunk = jnp.concatenate([plan_c.best_sequence[1:], plan_c.best_sequence[-1:]], axis=0)
        next_state = eqx.tree_at(
            lambda s: (s.continuous_habit, s.cont_plan_mean, s.committed_plan, s.plan_steps_remaining, s.prev_ctrl),
            st,
            (c_hab, plan_c.plan_mean, next_chunk, jnp.asarray(rem_after, dtype=jnp.int32), ctrl),
            is_leaf=lambda x: x is None,
        )
        return next_state, action, {
            "best_efe": plan_c.best_efe,
            "distill_loss": distill_loss,
            "plan": plan_c,
            "replan": jnp.asarray(True),
            "s2_trust": s2_trust,
        }

    if commit_n <= 1:
        return _run_replan(state)

    # Pure-JAX JIT-safe surprise-gated intermittent action-chunk execution (SmolVLA-Mamba style)
    _, _, info_struct = jax.eval_shape(_run_replan, state)

    def _pop_committed(st: PbnAgentState) -> Tuple[PbnAgentState, Array, Dict[str, Any]]:
        action = st.committed_plan[0]
        shifted_plan = jnp.concatenate([st.committed_plan[1:], st.committed_plan[-1:]], axis=0)
        ctrl = _encode_action_control(action, cfg, agent.action_dim)
        next_state = eqx.tree_at(
            lambda s: (s.committed_plan, s.plan_steps_remaining, s.prev_ctrl),
            st,
            (shifted_plan, st.plan_steps_remaining - jnp.asarray(1, dtype=jnp.int32), ctrl),
        )
        empty_info = jax.tree_util.tree_map(
            lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype) if hasattr(leaf, "shape") else leaf,
            info_struct,
        )
        empty_info["replan"] = jnp.asarray(False)
        empty_info["s2_trust"] = (
            compute_pbn_system2_trust(
                st.last_surprise_z,
                surprise_threshold=float(cfg.s2_ood_surprise_z),
                min_trust=float(cfg.s2_min_trust),
                slope=float(cfg.s2_trust_slope),
            )
            if cfg.enable_habit
            else jnp.asarray(1.0, dtype=jnp.float32)
        )
        return next_state, action, empty_info

    use_committed = (state.plan_steps_remaining > jnp.asarray(0, dtype=jnp.int32)) & (
        state.last_surprise_z <= jnp.asarray(float(cfg.replan_surprise_z), dtype=jnp.float32)
    )
    return jax.lax.cond(use_committed, _pop_committed, _run_replan, state)


def _reconstruct_agent_config(raw: Mapping[str, Any]) -> PbnAgentConfig:
    d = dict(raw)
    if d.get("widths") is not None:
        d["widths"] = tuple(int(x) for x in d["widths"])
    if d.get("stage_shapes") is not None:
        d["stage_shapes"] = tuple(
            tuple(int(y) for y in x) if isinstance(x, (list, tuple)) else int(x)
            for x in d["stage_shapes"]
        )
    for tup_key in ("action_low", "action_high"):
        if tup_key in d and d[tup_key] is not None:
            d[tup_key] = tuple(float(x) for x in d[tup_key])
    for int_tup_key in ("mh_horizons", "err_pool_shape"):
        if int_tup_key in d and d[int_tup_key] is not None:
            d[int_tup_key] = tuple(int(x) for x in d[int_tup_key])
    if "efe_weights" in d and isinstance(d["efe_weights"], Mapping):
        d["efe_weights"] = PbnLatentEFEWeights(**dict(d["efe_weights"]))
    return PbnAgentConfig(**d)


def save_pbn_agent_checkpoint(
    agent: PbnAgent,
    state: PbnAgentState,
    *,
    path: Union[str, Path],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save a complete `PbnAgent` checkpoint (PBN + 3-tier memory + latent ensemble + MH + habit)."""
    ckpt_dir = save_pbn_system_checkpoint(
        state.model,
        state.hier_state,
        agent.pbn_system.latent_levels,
        agent.pbn_system.hier_config,
        path=path,
        metadata={**agent.metadata, **(dict(metadata) if metadata else {})},
        opt_state=state.wm_opt_state,
    )
    agent_meta = {
        "in_shape": list(agent.in_shape),
        "config": _json_safe(asdict(agent.config)),
        **(dict(metadata) if metadata else {}),
    }
    (ckpt_dir / "pbn_agent.json").write_text(json.dumps(agent_meta, indent=4))
    eqx.tree_serialise_leaves(
        ckpt_dir / "pbn_agent_extras.eqx",
        {
            "latent_ens": state.latent_ens,
            "mh_state": state.mh_state,
            "discrete_habit": state.discrete_habit,
            "continuous_habit": state.continuous_habit,
            "cem_state": state.cem_state,
            "cont_plan_mean": state.cont_plan_mean,
            "committed_plan": state.committed_plan,
            "plan_steps_remaining": state.plan_steps_remaining,
            "last_surprise_z": state.last_surprise_z,
            "prev_z": state.prev_z,
            "prev_ctrl": state.prev_ctrl,
            "prev_obs_err": state.prev_obs_err,
            "prev_log_prec": state.prev_log_prec,
            "prev_intero": state.prev_intero,
            "attention_gains": state.attention_gains,
            "episode_id": state.episode_id,
            "has_prev": state.has_prev,
            "steps": state.steps,
        },
    )
    return ckpt_dir


def load_pbn_agent_checkpoint(
    path: Union[str, Path],
    *,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> LoadedPbnAgentCheckpoint:
    """Restore a complete `PbnAgent` checkpoint saved by `save_pbn_agent_checkpoint`."""
    ckpt_dir = Path(path)
    meta = json.loads((ckpt_dir / "pbn_agent.json").read_text())
    in_shape = tuple(int(x) for x in meta["in_shape"])
    cfg = _reconstruct_agent_config(meta["config"])

    agent = build_pbn_agent(in_shape, config=cfg, key=key)
    sys_loaded = load_pbn_system_checkpoint(
        ckpt_dir,
        optim=agent.pbn_system.param_optim,
        key=key,
    )
    skeleton_extras = {
        "latent_ens": agent.state.latent_ens,
        "mh_state": agent.state.mh_state,
        "discrete_habit": agent.state.discrete_habit,
        "continuous_habit": agent.state.continuous_habit,
        "cem_state": agent.state.cem_state,
        "cont_plan_mean": agent.state.cont_plan_mean,
        "committed_plan": agent.state.committed_plan,
        "plan_steps_remaining": agent.state.plan_steps_remaining,
        "last_surprise_z": agent.state.last_surprise_z,
        "prev_z": agent.state.prev_z,
        "prev_ctrl": agent.state.prev_ctrl,
        "prev_obs_err": agent.state.prev_obs_err,
        "prev_log_prec": agent.state.prev_log_prec,
        "prev_intero": agent.state.prev_intero,
        "attention_gains": agent.state.attention_gains,
        "episode_id": agent.state.episode_id,
        "has_prev": agent.state.has_prev,
        "steps": agent.state.steps,
    }
    extras = eqx.tree_deserialise_leaves(ckpt_dir / "pbn_agent_extras.eqx", skeleton_extras)
    restored_state = PbnAgentState(
        model=sys_loaded.model,
        wm_opt_state=sys_loaded.opt_state if sys_loaded.opt_state is not None else agent.state.wm_opt_state,
        hier_state=sys_loaded.hier_state,
        **extras,
    )
    agent.state = restored_state
    return LoadedPbnAgentCheckpoint(agent=agent, state=restored_state, metadata=meta)
