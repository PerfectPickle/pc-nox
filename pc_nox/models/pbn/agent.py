"""Plug-'n-play general-purpose online learning, RL/TD & Active Inference PBN agent.

Composes all pillars of the online Predictive Brain Network stack behind a
clean, JAX/Equinox-idiomatic functional API (`build_pbn_agent`,
`pbn_agent_observe`, `pbn_agent_act`, `pbn_agent_learn_reward`,
`pbn_agent_learn_transition`, `reset_pbn_agent_episode`,
`save_pbn_agent_checkpoint`, `load_pbn_agent_checkpoint`):

1. **Tier-1 Online Local-Gradient PBN**: `mamba3` / `dpc_cgc` / `cgc` / `tpch_memory`
   posterior memory + exact single-pass local e-prop traces + Online SIGReg +
   spatially pooled sensory error highways + learned spatial/unit precision heads +
   precision-weighted forward attention (`kalman_precision` / `precision_error_gate`).
2. **Lifelong Multi-Tier Memory & Consolidation**: Tier-2 Titans/HOPE CMS +
   Tier-2.5 Product-Key Semantic Memory + Tier-3 DP-PAM W-MCAHN operating on
   selectable `planning_levels` (`"auto"`, `"deepest"`, `"mid"`, `"shallow"`,
   `"top_dense"`, `"multi_scale"`, or explicit level indices), protected by a
   slow-EMA continual anchor and closed-loop CLS replay into Tier-1 PBN.
3. **Configurable Multi-Space Active Inference Planning (`planning_space`)**:
   - `"latent"`: fast online bootstrapped latent dynamics ensemble with Vitter
     reservoir replay, disentangling epistemic BALD IG from aleatoric ambiguity
     (Noisy-TV safe) + `PbnMultiHorizonState` long-horizon shortcuts.
   - `"observation"`: full-PBN open-loop imagination directly in observation
     space (1-D vectors or 3-D images) with MC-dropout / precision uncertainty.
   - `"hybrid"`: fast latent-ensemble imagination + top-down observation
     decoding (`decode_pbn_memory_latent`), combining latent epistemic IG with
     observation-space preferences/risk.
   Powered by MPPI-iCEM (colored-noise antithetic sampling + elite memory +
   scale-normalised MPPI weighting), optional multi-center CBO-MPPI (`efe_n_centers > 1`),
   opt-in GradCEM (`efe_grad_refine_steps > 0`), surprise-gated action chunking,
   and surprise-gated OOD System-2 trust damping (`compute_pbn_system2_trust`).
4. **Built-In Online Multi-Horizon RL/TD + Controllable EFE Fusion**:
   Pure-JAX circular $n$-step TD buffer (`PbnOnlineTdBuffer`) training a Pillar-2
   conjugate Bayesian multi-horizon critic + KL-anchored habitual policy
   (`awr_pos` / `awr` / `reinforce`, positive-gated EMA anchor, optional bounded
   crash repulsion), with explicit `efe_blend` (and dynamic per-step `efe_weight`)
   arbitrating System-2 EFE vs System-1 RL plus automatic critic terminal
   bootstrapping inside System-2 planning.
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

from pc_nox.models.graph.bayesian_heads import predict_bayesian_linear_head
from pc_nox.models.graph.policy import (
    BayesianContinuousHabitualPolicyConfig,
    BayesianContinuousHabitualPolicyState,
    BayesianHabitualPolicyConfig,
    BayesianHabitualPolicyState,
    DiscreteCEMState,
    act_bayesian_continuous_habitual_policy,
    act_bayesian_habitual_policy,
    apply_running_feature_norm,
    init_bayesian_continuous_habitual_policy,
    init_bayesian_habitual_policy,
    init_discrete_cem_state,
    update_bayesian_continuous_habitual_policy,
    update_bayesian_habitual_policy,
)
from pc_nox.models.graph import pool_spatial_target

from .agentic import (
    PbnEFEWeights,
    PbnMultiHorizonState,
    compute_pbn_system2_trust,
    extract_pbn_belief,
    init_pbn_multihorizon,
    plan_pbn_continuous_efe,
    plan_pbn_discrete_efe,
    predict_pbn_multihorizon,
    update_pbn_multihorizon,
)
from .calibration import auto_pbn_rl_horizons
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
    decode_pbn_memory_latent,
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
    """Configuration for a general-purpose online learning, RL/TD & Active Inference PBN agent."""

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
    anchor_warmup_steps: int = 200
    enable_tier1_replay: bool = True
    replay_mode: str = "generative_latent"  # "generative_latent" | "keyframe"
    replay_capacity: int = 64
    replay_every: int = 8
    replay_batch_size: int = 2
    replay_min_fill: int = 4
    replay_lr_scale: float = 0.25
    auto_refresh_every: int = 200
    control_timing: str = "transition"

    # --- Action space & interoception ---
    action_mode: str = "discrete"  # "discrete" | "continuous"
    num_actions: int = 4
    action_low: Tuple[float, ...] = (-1.0,)
    action_high: Tuple[float, ...] = (1.0,)
    intero_dim: int = 0

    # --- Planning space, level selection & EFE imagination ---
    planning_space: str = "latent"  # "latent" | "observation" | "hybrid"
    planning_levels: Union[str, Tuple[int, ...]] = "auto"
    rollout_dtype: str = "float32"  # "float32" | "bfloat16" (read-only imagination forward precision)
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
    efe_init_std: Any = 0.5
    efe_particles: int = 1
    efe_mc_dropout: bool = False
    efe_noise_beta: float = 1.5
    efe_elite_keep_frac: float = 0.3
    efe_n_centers: int = 1
    efe_grad_refine_steps: int = 0
    efe_weights: PbnLatentEFEWeights = field(default_factory=PbnLatentEFEWeights)
    obs_efe_weights: PbnEFEWeights = field(default_factory=PbnEFEWeights)
    # Explicit System-2 EFE strength in [0, 1] vs System-1 RL/habit (None = legacy 1 - habit_blend)
    efe_blend: Optional[float] = None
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
    mh_cov_mode: str = "auto"  # "auto" | "sherman_morrison" | "low_rank_diag" | "diagonal"
    mh_cov_rank: int = 16
    mh_target_mode: str = "auto"  # "auto" | "intero" | "latent" | "obs_and_intero"
    mh_obs_pool_shape: Tuple[int, int] = (7, 7)

    # --- System-1 Habitual Policy & Built-In Online Multi-Horizon RL/TD ---
    enable_habit: bool = True
    enable_rl: bool = True
    belief_mode: str = "latent"  # "latent" | "hybrid"
    rgb_pool_shape: Tuple[int, int] = (14, 14)
    err_pool_shape: Tuple[int, int] = (4, 4)
    habit_lr: float = 1e-3
    habit_hidden_dim: int = 64
    habit_ema_decay: float = 0.995
    habit_ema_gate_positive: bool = False
    habit_kl_ema_coef: float = 0.15
    habit_kl_prior_coef: float = 0.02
    habit_entropy_coef: float = 0.005
    habit_init_mean_bias: Optional[Tuple[float, ...]] = None
    habit_prior_raw_u: Optional[Tuple[float, ...]] = None
    habit_init_log_std: float = -0.45
    habit_log_std_min: float = -1.1
    habit_log_std_max: float = 0.0
    habit_awr_temperature: float = 0.7
    habit_awr_max_weight: float = 10.0
    habit_awr_neg_repel: float = 0.0
    rl_gamma: float = 0.99
    rl_value_horizons: Optional[Tuple[int, ...]] = None  # None -> auto_pbn_rl_horizons(max_horizon)
    rl_update_mode: str = "awr_pos"  # "awr_pos" | "awr" | "reinforce"
    rl_grad_accum: int = 4
    rl_critic_bootstrap_weight: float = 0.25
    rl_target_clip: Optional[Tuple[float, float]] = (-20.0, 40.0)
    efe_distill_weight: float = 0.25
    habit_blend: float = 0.30


class PbnOnlineTdBuffer(eqx.Module):
    """Pure-JAX circular $n$-step TD transition buffer for online multi-horizon RL."""

    phis: Array        # (cap, belief_dim)
    actions: Array     # (cap,) int32 [discrete] or (cap, act_dim) float32 [continuous raw_u]
    values: Array      # (cap, n_horizons) float32
    beh_mus: Array     # (cap, act_dim) float32
    beh_stds: Array    # (cap, act_dim) float32
    rewards: Array     # (cap,) float32
    write_idx: Array   # () int32
    count: Array       # () int32
    capacity: int = eqx.field(static=True)
    max_horizon: int = eqx.field(static=True)


def _init_td_buffer(
    belief_dim: int,
    action_mode: str,
    action_dim: int,
    value_horizons: Tuple[int, ...],
) -> PbnOnlineTdBuffer:
    max_h = max(int(h) for h in value_horizons)
    cap = max_h + 2
    n_h = len(value_horizons)
    acts = (
        jnp.zeros((cap,), dtype=jnp.int32)
        if action_mode == "discrete"
        else jnp.zeros((cap, action_dim), dtype=jnp.float32)
    )
    return PbnOnlineTdBuffer(
        phis=jnp.zeros((cap, belief_dim), dtype=jnp.float32),
        actions=acts,
        values=jnp.zeros((cap, n_h), dtype=jnp.float32),
        beh_mus=jnp.zeros((cap, action_dim), dtype=jnp.float32),
        beh_stds=jnp.ones((cap, action_dim), dtype=jnp.float32),
        rewards=jnp.zeros((cap,), dtype=jnp.float32),
        write_idx=jnp.asarray(0, dtype=jnp.int32),
        count=jnp.asarray(0, dtype=jnp.int32),
        capacity=cap,
        max_horizon=max_h,
    )


class PbnAgentState(eqx.Module):
    """Pure functional PyTree holding all mutable online state of a `PbnAgent`."""

    model: PredictiveBrainNetwork
    wm_opt_state: Any
    hier_state: PbnMemoryHierarchyState
    latent_ens: PbnLatentDynamicsEnsemble
    mh_state: Optional[PbnMultiHorizonState]
    discrete_habit: Optional[BayesianHabitualPolicyState]
    continuous_habit: Optional[BayesianContinuousHabitualPolicyState]
    td_buffer: Optional[PbnOnlineTdBuffer]
    cem_state: Optional[DiscreteCEMState]
    cont_plan_mean: Optional[Array]
    committed_plan: Array
    plan_steps_remaining: Array
    last_surprise_z: Array
    last_obs: Array
    last_y_hat_after: Array
    last_y_hat_combined: Array
    last_phi: Array
    last_act_for_rl: Array
    last_v_pred: Array
    last_beh_mu: Array
    last_beh_std: Array
    prev_z: Array
    prev_ctrl: Array
    prev_obs_err: Array
    prev_log_prec: Array
    prev_intero: Array
    attention_gains: Optional[Tuple[Array, ...]]
    episode_id: Array
    has_prev: Array
    steps: Array
    cont_plan_centers: Optional[Array] = None
    cont_plan_centers_valid: Optional[Array] = None


@dataclass
class PbnAgent:
    """Bundled static configuration, optimisers, and initial state for an online PBN agent."""

    config: PbnAgentConfig
    in_shape: Tuple[int, ...]
    action_dim: int
    latent_dim: int
    belief_dim: int
    rl_horizons: Tuple[int, ...]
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


def _continuous_action_to_raw_u(action: Array, lo: Array, hi: Array) -> Array:
    """Inverse tanh mapping from bounded continuous action to unconstrained `raw_u`."""
    center = 0.5 * (hi + lo)
    half = jnp.maximum(0.5 * (hi - lo), 1e-5)
    norm_a = jnp.clip((jnp.asarray(action, dtype=jnp.float32) - center) / half, -0.96, 0.96)
    return jnp.arctanh(norm_a)


def _unit_attention_gains(model: PredictiveBrainNetwork) -> Tuple[Array, ...]:
    """Static-shape initial unit attention gain map per PBN level."""
    gains = []
    for spec in model.config.level_specs:
        if len(spec.in_shape) == 3:
            gains.append(jnp.ones((1, spec.in_shape[1], spec.in_shape[2]), dtype=jnp.float32))
        else:
            gains.append(jnp.ones(spec.in_shape, dtype=jnp.float32))
    return tuple(gains)


def _extract_agent_belief(
    cfg: PbnAgentConfig,
    *,
    z_cur: Array,
    obs: Array,
    y_after: Array,
    y_prior: Array,
    obs_err: Array,
    log_prec: Optional[Array],
    intero: Optional[Array],
) -> Array:
    """Extract either compact latent belief or observation+latent hybrid belief."""
    if cfg.belief_mode == "hybrid":
        return extract_pbn_belief(
            obs,
            y_after,
            y_prior,
            intero=intero,
            pbn_latent=z_cur,
            rgb_pool_shape=cfg.rgb_pool_shape,
            err_pool_shape=cfg.err_pool_shape,
            latent_scale=0.5,
        )
    return extract_pbn_latent_belief(
        z_cur,
        obs_err=obs_err,
        log_prec=log_prec if cfg.enable_precision else None,
        intero=intero,
        err_pool_shape=cfg.err_pool_shape,
    )


def _build_mh_target(cfg: PbnAgentConfig, x_t: Array, intero_j: Optional[Array], z_curr: Array) -> Array:
    """Build multi-horizon forecast target according to `cfg.mh_target_mode`."""
    mode = str(cfg.mh_target_mode)
    if mode == "obs_and_intero":
        obs_part = (
            pool_spatial_target(x_t, cfg.mh_obs_pool_shape).reshape(-1)
            if x_t.ndim == 3
            else x_t.reshape(-1)
        )
        if intero_j is not None and cfg.intero_dim > 0:
            return jnp.concatenate([obs_part, intero_j.reshape(-1)], axis=0)
        return obs_part
    if mode == "intero":
        if intero_j is not None and cfg.intero_dim > 0:
            return intero_j.reshape(-1)
        return z_curr
    if mode == "latent":
        return z_curr
    # "auto" (backwards-compatible default)
    if intero_j is not None and cfg.intero_dim > 0:
        return intero_j.reshape(-1)
    return z_curr


def build_pbn_agent(
    in_dim_or_shape: Shape,
    *,
    config: PbnAgentConfig = PbnAgentConfig(),
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnAgent:
    """Build a complete, plug-'n-play general-purpose online learning, RL/TD & Active Inference PBN agent.

    Args:
        in_dim_or_shape: Observation dimension `int` / `(D,)` or 3-D `(C, H, W)`.
        config: `PbnAgentConfig` specifying perception, lifelong memory,
            planning space & levels, EFE weights, and online RL/TD habit settings.
        key: JAX PRNG key.

    Returns:
        `PbnAgent` containing static builders/optimisers and initial `PbnAgentState`.
    """
    if config.planning_space not in ("latent", "observation", "hybrid"):
        raise ValueError(
            f"planning_space must be 'latent', 'observation', or 'hybrid', got {config.planning_space!r}"
        )
    if config.belief_mode not in ("latent", "hybrid"):
        raise ValueError(f"belief_mode must be 'latent' or 'hybrid', got {config.belief_mode!r}")
    if str(config.rollout_dtype).lower() not in ("float32", "fp32", "bfloat16", "bf16"):
        raise ValueError(f"rollout_dtype must be 'float32' or 'bfloat16', got {config.rollout_dtype!r}")
    if str(config.mh_cov_mode) not in ("auto", "sherman_morrison", "low_rank_diag", "diagonal"):
        raise ValueError(
            f"mh_cov_mode must be 'auto', 'sherman_morrison', 'low_rank_diag', or 'diagonal', "
            f"got {config.mh_cov_mode!r}"
        )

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
    rl_horizons = (
        auto_pbn_rl_horizons(config.max_horizon)
        if config.rl_value_horizons is None
        else tuple(sorted(set(int(h) for h in config.rl_value_horizons)))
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
            warmup_steps=int(config.anchor_warmup_steps),
        ),
        enable_tier1_replay=bool(config.enable_tier1_replay),
        replay_config=PbnReplayConfig(
            mode=str(config.replay_mode),
            capacity=int(config.replay_capacity),
            replay_every=int(config.replay_every),
            replay_batch_size=int(config.replay_batch_size),
            min_buffer_fill=int(config.replay_min_fill),
            replay_lr_scale=float(config.replay_lr_scale),
        ),
        auto_refresh_every=int(config.auto_refresh_every),
        prequery_next_priors=(str(config.control_timing) != "transition"),
    )

    wm_optim = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(float(config.wm_lr), weight_decay=1e-5),
    )
    lat_levels_arg = None if config.planning_levels == "auto" else config.planning_levels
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
        latent_levels=lat_levels_arg,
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

    zero_z = jnp.zeros((z_dim,), dtype=jnp.float32)
    zero_obs = jnp.zeros(in_shape, dtype=jnp.float32)
    zero_lp = jnp.zeros(
        (1, in_shape[1], in_shape[2]) if (is_spatial and eff_prec_gran == "spatial") else in_shape,
        dtype=jnp.float32,
    )
    zero_intero = jnp.zeros((intero_dim,), dtype=jnp.float32)

    sample_mh_tgt = _build_mh_target(
        config, zero_obs, zero_intero if intero_dim > 0 else None, zero_z
    )
    mh_state = (
        init_pbn_multihorizon(
            pbn_sys.model,
            horizons=tuple(int(h) for h in config.mh_horizons),
            target_shape=tuple(int(x) for x in sample_mh_tgt.shape),
            latent_levels=pbn_sys.latent_levels,
            forgetting=float(config.mh_forgetting),
            cov_mode=str(config.mh_cov_mode),
            cov_rank=int(config.mh_cov_rank),
            hier_config=pbn_sys.hier_config,
            key=k_mh,
        )
        if config.enable_multihorizon
        else None
    )

    sample_belief = _extract_agent_belief(
        config,
        z_cur=zero_z,
        obs=zero_obs,
        y_after=zero_obs,
        y_prior=zero_obs,
        obs_err=zero_obs,
        log_prec=zero_lp if config.enable_precision else None,
        intero=zero_intero if intero_dim > 0 else None,
    )
    belief_dim = int(sample_belief.shape[0])

    d_hab = c_hab = hab_optim = hab_cfg = None
    if config.enable_habit:
        if config.action_mode == "discrete":
            d_cfg = BayesianHabitualPolicyConfig(
                horizons=rl_horizons,
                policy_lr=float(config.habit_lr),
                hidden_dim=int(config.habit_hidden_dim) if int(config.habit_hidden_dim) > 0 else None,
                grad_accum=int(config.rl_grad_accum),
                ema_decay=float(config.habit_ema_decay),
                ema_gate_positive=bool(config.habit_ema_gate_positive),
                kl_ema_coef=float(config.habit_kl_ema_coef),
                entropy_coef=float(config.habit_entropy_coef),
                target_clip=config.rl_target_clip,
            )
            d_hab, hab_optim, hab_cfg = init_bayesian_habitual_policy(
                None, int(config.num_actions), feature_dim=belief_dim, config=d_cfg, key=k_hab
            )
        else:
            c_cfg = BayesianContinuousHabitualPolicyConfig(
                horizons=rl_horizons,
                action_low=tuple(float(x) for x in config.action_low),
                action_high=tuple(float(x) for x in config.action_high),
                hidden_dim=int(config.habit_hidden_dim) if int(config.habit_hidden_dim) > 0 else None,
                init_mean_bias=config.habit_init_mean_bias,
                init_log_std=float(config.habit_init_log_std),
                log_std_min=float(config.habit_log_std_min),
                log_std_max=float(config.habit_log_std_max),
                policy_lr=float(config.habit_lr),
                grad_accum=int(config.rl_grad_accum),
                ema_decay=float(config.habit_ema_decay),
                ema_gate_positive=bool(config.habit_ema_gate_positive),
                kl_ema_coef=float(config.habit_kl_ema_coef),
                kl_prior_coef=float(config.habit_kl_prior_coef),
                prior_raw_u=config.habit_prior_raw_u,
                entropy_coef=float(config.habit_entropy_coef),
                update_mode=str(config.rl_update_mode),
                awr_temperature=float(config.habit_awr_temperature),
                awr_max_weight=float(config.habit_awr_max_weight),
                awr_neg_repel=float(config.habit_awr_neg_repel),
                target_clip=config.rl_target_clip,
            )
            c_hab, hab_optim, hab_cfg = init_bayesian_continuous_habitual_policy(
                None, act_dim, feature_dim=belief_dim, config=c_cfg, key=k_hab
            )

    td_buf = (
        _init_td_buffer(belief_dim, config.action_mode, act_dim, rl_horizons)
        if (config.enable_habit and config.enable_rl)
        else None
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
    use_cbo_centers = (config.action_mode == "continuous") and (int(config.efe_n_centers) > 1)
    cont_plan_centers = (
        jnp.zeros((int(config.efe_n_centers), int(config.efe_horizon), act_dim), dtype=jnp.float32)
        if use_cbo_centers
        else None
    )
    cont_plan_centers_valid = jnp.asarray(False, dtype=jnp.bool_) if use_cbo_centers else None
    att_init = _unit_attention_gains(pbn_sys.model) if config.enable_internal_attention else None

    h_int = int(config.efe_horizon)
    committed_init = (
        jnp.zeros((h_int,), dtype=jnp.int32)
        if config.action_mode == "discrete"
        else jnp.zeros((h_int, act_dim), dtype=jnp.float32)
    )
    last_act_rl_init = (
        jnp.asarray(0, dtype=jnp.int32)
        if config.action_mode == "discrete"
        else jnp.zeros((act_dim,), dtype=jnp.float32)
    )
    state = PbnAgentState(
        model=pbn_sys.model,
        wm_opt_state=pbn_sys.opt_state,
        hier_state=pbn_sys.hier_state,
        latent_ens=latent_ens,
        mh_state=mh_state,
        discrete_habit=d_hab,
        continuous_habit=c_hab,
        td_buffer=td_buf,
        cem_state=cem_state,
        cont_plan_mean=cont_plan_mean,
        committed_plan=committed_init,
        plan_steps_remaining=jnp.asarray(0, dtype=jnp.int32),
        last_surprise_z=jnp.asarray(0.0, dtype=jnp.float32),
        last_obs=zero_obs,
        last_y_hat_after=zero_obs,
        last_y_hat_combined=zero_obs,
        last_phi=jnp.zeros((belief_dim,), dtype=jnp.float32),
        last_act_for_rl=last_act_rl_init,
        last_v_pred=jnp.zeros((len(rl_horizons),), dtype=jnp.float32),
        last_beh_mu=jnp.zeros((act_dim,), dtype=jnp.float32),
        last_beh_std=jnp.ones((act_dim,), dtype=jnp.float32),
        prev_z=zero_z,
        prev_ctrl=jnp.zeros((act_dim,), dtype=jnp.float32),
        prev_obs_err=zero_obs,
        prev_log_prec=zero_lp,
        prev_intero=zero_intero,
        attention_gains=att_init,
        episode_id=jnp.asarray(0, dtype=jnp.int32),
        has_prev=jnp.asarray(False),
        steps=jnp.asarray(0, dtype=jnp.int32),
        cont_plan_centers=cont_plan_centers,
        cont_plan_centers_valid=cont_plan_centers_valid,
    )

    meta = {
        "in_shape": list(in_shape),
        "action_mode": str(config.action_mode),
        "action_dim": int(act_dim),
        "latent_dim": int(z_dim),
        "belief_dim": int(belief_dim),
        "planning_space": str(config.planning_space),
        "rl_horizons": list(rl_horizons),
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
        rl_horizons=rl_horizons,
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
    """Reset episodic recurrent traces, TD buffer, and planning warm-starts while preserving lifelong memories."""
    hier_reset = reset_pbn_hierarchy_episode(
        state.hier_state,
        state.model,
        agent.pbn_system.latent_levels,
        agent.pbn_system.hier_config,
    )
    next_ep = (
        jnp.asarray(episode_id, dtype=jnp.int32)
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
    use_cbo_centers = (agent.config.action_mode == "continuous") and (int(agent.config.efe_n_centers) > 1)
    centers_reset = (
        jnp.zeros((int(agent.config.efe_n_centers), int(agent.config.efe_horizon), agent.action_dim), dtype=jnp.float32)
        if use_cbo_centers
        else None
    )
    centers_valid_reset = jnp.asarray(False, dtype=jnp.bool_) if use_cbo_centers else None
    td_reset = (
        _init_td_buffer(agent.belief_dim, agent.config.action_mode, agent.action_dim, agent.rl_horizons)
        if state.td_buffer is not None
        else None
    )
    att_reset = _unit_attention_gains(state.model) if agent.config.enable_internal_attention else None
    return eqx.tree_at(
        lambda s: (
            s.hier_state,
            s.td_buffer,
            s.cem_state,
            s.cont_plan_mean,
            s.cont_plan_centers,
            s.cont_plan_centers_valid,
            s.committed_plan,
            s.plan_steps_remaining,
            s.last_surprise_z,
            s.last_obs,
            s.last_y_hat_after,
            s.last_y_hat_combined,
            s.last_phi,
            s.last_act_for_rl,
            s.last_v_pred,
            s.last_beh_mu,
            s.last_beh_std,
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
            td_reset,
            cem_reset,
            cont_reset,
            centers_reset,
            centers_valid_reset,
            jnp.zeros_like(state.committed_plan),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.zeros_like(state.last_obs),
            jnp.zeros_like(state.last_y_hat_after),
            jnp.zeros_like(state.last_y_hat_combined),
            jnp.zeros_like(state.last_phi),
            jnp.zeros_like(state.last_act_for_rl),
            jnp.zeros_like(state.last_v_pred),
            jnp.zeros_like(state.last_beh_mu),
            jnp.ones_like(state.last_beh_std),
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
    """Run one online ($B=1, T=1$) perception, continual memory, attention, and dynamics-learning step."""
    k_step, k_ens = jr.split(key, 2)
    x_t = jnp.asarray(obs, dtype=jnp.float32)
    ctrl = (
        state.prev_ctrl
        if action_taken is None
        else _encode_action_control(action_taken, agent.config, agent.action_dim)
    )
    ctrl_timing = str(agent.pbn_system.hier_config.control_timing)
    u_trans_ens = ctrl if ctrl_timing == "transition" else state.prev_ctrl
    intero_j = (
        jnp.reshape(jnp.asarray(intero_target, dtype=jnp.float32), (agent.config.intero_dim,))
        if (intero_target is not None and agent.config.intero_dim > 0)
        else (jnp.zeros((agent.config.intero_dim,), dtype=jnp.float32) if agent.config.intero_dim > 0 else None)
    )
    eff_update_mem = bool(train if update_memory is None else update_memory)

    # 1. Online Tier-1 PBN + 3-Tier Memory + Continual Anchor + CLS Replay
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
    if train and agent.config.planning_space in ("latent", "hybrid"):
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
        mh_tgt = _build_mh_target(agent.config, x_t, intero_j, z_curr)
        mh_next = update_pbn_multihorizon(
            mh_next,
            z_curr,
            mh_tgt,
            control_input=ctrl,
            episode_id=state.episode_id,
            control_timing=ctrl_timing,
        )

    y_after = step_info["y_hat_after"]
    y_comb = step_info["y_hat_combined"]
    obs_err = (
        jax.lax.stop_gradient(out_curr.prediction_errors[0])
        if out_curr is not None
        else (x_t - y_comb)
    )
    log_prec = (
        jax.lax.stop_gradient(out_curr.prior_log_precisions[0])
        if (out_curr is not None and out_curr.prior_log_precisions is not None)
        else state.prev_log_prec
    )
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
        td_buffer=state.td_buffer,
        cem_state=state.cem_state,
        cont_plan_mean=state.cont_plan_mean,
        committed_plan=state.committed_plan,
        plan_steps_remaining=state.plan_steps_remaining,
        last_surprise_z=jnp.asarray(step_info.get("surprise_z", 0.0), dtype=jnp.float32),
        last_obs=x_t,
        last_y_hat_after=y_after,
        last_y_hat_combined=y_comb,
        last_phi=state.last_phi,
        last_act_for_rl=state.last_act_for_rl,
        last_v_pred=state.last_v_pred,
        last_beh_mu=state.last_beh_mu,
        last_beh_std=state.last_beh_std,
        prev_z=z_curr,
        prev_ctrl=ctrl,
        prev_obs_err=obs_err,
        prev_log_prec=log_prec,
        prev_intero=intero_j if intero_j is not None else state.prev_intero,
        attention_gains=next_att,
        episode_id=state.episode_id,
        has_prev=jnp.asarray(True),
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
        cont_plan_centers=state.cont_plan_centers,
        cont_plan_centers_valid=state.cont_plan_centers_valid,
    )

    metrics = {
        **step_info,
        "latent_ens_nll": ens_nll,
        "latent_ens_mse": ens_mse,
    }
    return next_state, metrics


def pbn_agent_predict_value(agent: PbnAgent, state: PbnAgentState) -> Array:
    """Predict the multi-horizon Bayesian RL critic value vector `(len(rl_horizons),)` at `state`."""
    cfg = agent.config
    if not cfg.enable_habit or agent.habit_config is None:
        return jnp.zeros((len(agent.rl_horizons),), dtype=jnp.float32)
    belief = _extract_agent_belief(
        cfg,
        z_cur=state.prev_z,
        obs=state.last_obs,
        y_after=state.last_y_hat_after,
        y_prior=state.last_y_hat_combined,
        obs_err=state.prev_obs_err,
        log_prec=state.prev_log_prec if cfg.enable_precision else None,
        intero=state.prev_intero if cfg.intero_dim > 0 else None,
    )
    hab = state.discrete_habit if cfg.action_mode == "discrete" else state.continuous_habit
    if hab is None:
        return jnp.zeros((len(agent.rl_horizons),), dtype=jnp.float32)
    _, phi = apply_running_feature_norm(
        hab.norm, belief, update=False, decay=agent.habit_config.norm_decay, eps=agent.habit_config.norm_eps
    )
    return predict_bayesian_linear_head(hab.critic, phi, hab.critic_config).mean


def pbn_agent_act(
    agent: PbnAgent,
    state: PbnAgentState,
    *,
    latent_preference: Optional[Array] = None,
    latent_pref_precision: float = 1.0,
    obs_preference: Optional[Array] = None,
    obs_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    risk_fn: Optional[Callable[[Any], Array]] = None,
    terminal_value_fn: Optional[Callable[[Any], Array]] = None,
    mh_risk_fn: Optional[Callable[[Dict[int, Any]], Array]] = None,
    mh_shortcut_weight: Optional[Any] = None,
    efe_weight: Optional[Any] = None,
    explore_eps: Any = 0.0,
    explore_noise_scale: Any = 1.0,
    prior_probs: Optional[Array] = None,
    eval_temperature: Optional[float] = None,
    deterministic: bool = False,
    distill_habit: bool = True,
    update_habit_norm: bool = True,
    use_critic_bootstrap: bool = True,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[PbnAgentState, Array, Dict[str, Any]]:
    """Select an action via configurable multi-space EFE planning + online RL/habitual arbitration.

    Supports all three `planning_space` modes (`"latent"`, `"observation"`,
    `"hybrid"`), explicit `efe_blend` / dynamic `efe_weight` control over System-2
    vs System-1 RL strength, automatic multi-horizon RL critic terminal
    bootstrapping, surprise-gated OOD System-2 trust damping, and JIT-safe
    surprise-gated intermittent action-chunk execution.
    """
    cfg = agent.config
    commit_n = max(1, int(cfg.plan_commit_steps))
    explicit_efe_ctrl = (cfg.efe_blend is not None) or (efe_weight is not None)
    static_pure_rl = (cfg.efe_blend is not None and float(cfg.efe_blend) <= 0.0 and efe_weight is None and cfg.enable_habit)

    def _compute_s2_trust(st: PbnAgentState) -> Array:
        if not cfg.enable_habit:
            return jnp.asarray(1.0, dtype=jnp.float32)
        return compute_pbn_system2_trust(
            st.last_surprise_z,
            surprise_threshold=float(cfg.s2_ood_surprise_z),
            min_trust=float(cfg.s2_min_trust),
            slope=float(cfg.s2_trust_slope),
        )

    def _build_obs_decoder_fn(st: PbnAgentState) -> Callable[[Array], Array]:
        hcfg_dec = agent.pbn_system.hier_config
        if (hcfg_dec.decode_mode != "native_decoder") and (not st.hier_state.obs_readout.enabled):
            hcfg_dec = replace(hcfg_dec, decode_mode="native_decoder")
        use_bf16_dec = (
            str(cfg.rollout_dtype).lower() in ("bfloat16", "bf16")
            and (hcfg_dec.decode_mode == "native_decoder" or not st.hier_state.obs_readout.enabled)
        )
        dec_model = (
            jax.tree_util.tree_map(
                lambda x: x.astype(jnp.bfloat16) if (eqx.is_inexact_array(x) and x.dtype != jnp.bfloat16) else x,
                st.model,
            )
            if use_bf16_dec
            else st.model
        )

        def _dec(z_v: Array) -> Array:
            z_in = z_v.astype(jnp.bfloat16) if use_bf16_dec else z_v
            y_hat, _ = decode_pbn_memory_latent(
                dec_model,
                st.hier_state.obs_readout,
                z_in,
                agent.pbn_system.latent_levels,
                hcfg_dec,
            )
            return y_hat.astype(jnp.float32) if use_bf16_dec else y_hat

        return _dec

    def _build_terminal_fn(st: PbnAgentState, hab: Any) -> Optional[Callable[[Any], Array]]:
        if terminal_value_fn is not None:
            return terminal_value_fn
        do_crit = (
            use_critic_bootstrap
            and cfg.enable_habit
            and cfg.enable_rl
            and float(cfg.rl_critic_bootstrap_weight) > 0.0
            and hab is not None
            and agent.habit_config is not None
        )
        do_obs_mh = (
            cfg.planning_space == "observation"
            and st.mh_state is not None
            and mh_risk_fn is not None
            and mh_shortcut_weight is not None
        )
        if not do_crit and not do_obs_mh:
            return None

        def _term_fn(ro: Any) -> Array:
            cost = jnp.asarray(0.0, dtype=jnp.float32)
            if cfg.planning_space == "observation":
                z_end = ro.terminal_packed_latent if ro.terminal_packed_latent is not None else st.prev_z
                o_end = ro.obs_mean[-1]
                o_prev = ro.obs_mean[-2] if ro.obs_mean.shape[0] >= 2 else st.last_obs
                i_end = ro.intero_mean[-1] if (ro.intero_mean is not None and cfg.intero_dim > 0) else None
                obs_err_end = o_end - o_prev
            else:
                z_end = ro.latent_mean[-1]
                o_end = ro.obs_mean[-1] if ro.obs_mean is not None else st.last_obs
                o_prev = o_end
                i_end = ro.intero_mean[-1] if (ro.intero_mean is not None and cfg.intero_dim > 0) else None
                obs_err_end = jnp.zeros_like(st.prev_obs_err)

            if do_crit:
                belief_end = _extract_agent_belief(
                    cfg,
                    z_cur=z_end,
                    obs=o_end,
                    y_after=o_end,
                    y_prior=o_prev,
                    obs_err=obs_err_end,
                    log_prec=st.prev_log_prec if cfg.enable_precision else None,
                    intero=i_end,
                )
                _, phi_end = apply_running_feature_norm(
                    hab.norm,
                    belief_end,
                    update=False,
                    decay=agent.habit_config.norm_decay,
                    eps=agent.habit_config.norm_eps,
                )
                v_end = predict_bayesian_linear_head(hab.critic, phi_end, hab.critic_config).mean
                hw = jnp.asarray(hab.horizon_weights, dtype=v_end.dtype)
                cost = cost - float(cfg.rl_critic_bootstrap_weight) * jnp.sum(hw * v_end)

            if do_obs_mh:
                fc_mh = predict_pbn_multihorizon(st.mh_state, z_end)
                mh_w = jnp.asarray(mh_shortcut_weight, dtype=jnp.float32)
                cost = cost + mh_w * jnp.asarray(mh_risk_fn(fc_mh), dtype=jnp.float32)
            return cost

        return _term_fn

    def _run_replan(st: PbnAgentState) -> Tuple[PbnAgentState, Array, Dict[str, Any]]:
        k_hab, k_plan, k_mix = jr.split(key, 3)
        z_cur = st.prev_z
        s2_trust = _compute_s2_trust(st)
        base_efe_w = (1.0 - float(cfg.habit_blend)) if cfg.efe_blend is None else float(cfg.efe_blend)
        req_efe_w = jnp.clip(
            jnp.asarray(base_efe_w if efe_weight is None else efe_weight, dtype=jnp.float32),
            0.0,
            1.0,
        )
        eff_s2_w = req_efe_w * s2_trust

        belief = _extract_agent_belief(
            cfg,
            z_cur=z_cur,
            obs=st.last_obs,
            y_after=st.last_y_hat_after,
            y_prior=st.last_y_hat_combined,
            obs_err=st.prev_obs_err,
            log_prec=st.prev_log_prec if cfg.enable_precision else None,
            intero=st.prev_intero if cfg.intero_dim > 0 else None,
        )
        h_int = int(cfg.efe_horizon)

        # ==================== DISCRETE ACTION MODE ====================
        if cfg.action_mode == "discrete":
            d_hab = st.discrete_habit
            habit_logits = None
            phi = st.last_phi
            v_cur = st.last_v_pred
            s1_act = jnp.asarray(0, dtype=jnp.int32)
            s1_probs = jnp.full((int(cfg.num_actions),), 1.0 / float(cfg.num_actions), dtype=jnp.float32)
            if cfg.enable_habit and d_hab is not None and agent.habit_config is not None:
                d_hab, phi, habit_logits, s1_probs, v_cur, s1_act = act_bayesian_habitual_policy(
                    d_hab,
                    features=belief,
                    config=agent.habit_config,
                    key=k_hab,
                    explore_eps=jnp.asarray(0.0 if deterministic else explore_eps, dtype=jnp.float32),
                    prior_probs=prior_probs,
                    update_norm=update_habit_norm,
                    greedy=deterministic,
                )
                if deterministic and eval_temperature is not None and float(eval_temperature) > 0.0:
                    sharp = habit_logits / max(float(eval_temperature), 1e-3)
                    s1_act = jr.categorical(k_mix, sharp).astype(jnp.int32)
                    s1_probs = jax.nn.softmax(sharp)

            if static_pure_rl:
                action = s1_act
                ctrl = _encode_action_control(action, cfg, agent.action_dim)
                next_state = eqx.tree_at(
                    lambda s: (
                        s.discrete_habit,
                        s.last_phi,
                        s.last_act_for_rl,
                        s.last_v_pred,
                        s.prev_ctrl,
                    ),
                    st,
                    (d_hab, phi, action, v_cur, ctrl),
                    is_leaf=lambda x: x is None,
                )
                return next_state, action, {
                    "action_probs": s1_probs,
                    "best_efe": None,
                    "distill_loss": jnp.asarray(0.0, dtype=jnp.float32),
                    "plan": None,
                    "replan": jnp.asarray(False),
                    "s2_trust": s2_trust,
                    "v_pred": v_cur,
                }

            hab_logit_scale = (
                (1.0 - eff_s2_w) if explicit_efe_ctrl else jnp.asarray(float(cfg.habit_blend), dtype=jnp.float32)
            )
            beta_eff = jnp.asarray(float(cfg.efe_beta), dtype=jnp.float32) * (
                eff_s2_w if explicit_efe_ctrl else s2_trust
            )
            term_fn = _build_terminal_fn(st, d_hab)
            obs_dec_fn = _build_obs_decoder_fn(st) if cfg.planning_space == "hybrid" else None

            def _do_disc_plan(_):
                if cfg.planning_space == "observation":
                    return plan_pbn_discrete_efe(
                        st.model,
                        st.hier_state.tick_state.pbn_state,
                        num_actions=int(cfg.num_actions),
                        horizon=h_int,
                        x_init=st.last_obs,
                        n_particles=int(cfg.efe_particles),
                        mc_dropout=bool(cfg.efe_mc_dropout),
                        beta=beta_eff,
                        max_exact_policies=int(cfg.efe_max_exact_policies),
                        n_cem_samples=int(cfg.efe_cem_samples),
                        n_cem_elites=int(cfg.efe_cem_elites),
                        n_cem_iters=int(cfg.efe_cem_iters),
                        cem_state=st.cem_state,
                        deterministic=deterministic,
                        habit_logits=(hab_logit_scale * habit_logits) if habit_logits is not None else None,
                        obs_preference=obs_preference,
                        obs_pref_precision=obs_pref_precision,
                        intero_preference=intero_preference,
                        intero_pref_precision=intero_pref_precision,
                        risk_fn=risk_fn,
                        terminal_value_fn=term_fn,
                        weights=cfg.obs_efe_weights,
                        hier_state=st.hier_state if cfg.enable_3tier else None,
                        hier_config=agent.pbn_system.hier_config if cfg.enable_3tier else None,
                        latent_levels=agent.pbn_system.latent_levels if cfg.enable_3tier else None,
                        rollout_dtype=str(cfg.rollout_dtype),
                        key=k_plan,
                    )
                return plan_pbn_latent_discrete_efe(
                    st.latent_ens,
                    z_cur,
                    num_actions=int(cfg.num_actions),
                    horizon=h_int,
                    beta=beta_eff,
                    max_exact_policies=int(cfg.efe_max_exact_policies),
                    n_cem_samples=int(cfg.efe_cem_samples),
                    n_cem_elites=int(cfg.efe_cem_elites),
                    n_cem_iters=int(cfg.efe_cem_iters),
                    cem_state=st.cem_state,
                    deterministic=deterministic,
                    habit_logits=(hab_logit_scale * habit_logits) if habit_logits is not None else None,
                    latent_preference=latent_preference,
                    latent_pref_precision=latent_pref_precision,
                    obs_preference=obs_preference,
                    obs_pref_precision=obs_pref_precision,
                    intero_preference=intero_preference,
                    intero_pref_precision=intero_pref_precision,
                    risk_fn=risk_fn,
                    terminal_value_fn=term_fn,
                    multihorizon_state=st.mh_state,
                    mh_risk_fn=mh_risk_fn,
                    weights=cfg.efe_weights,
                    hier_state=st.hier_state if cfg.enable_3tier else None,
                    hier_config=agent.pbn_system.hier_config if cfg.enable_3tier else None,
                    model_for_key=st.model if cfg.enable_3tier else None,
                    obs_decoder_fn=obs_dec_fn,
                    key=k_plan,
                )

            if efe_weight is not None and cfg.enable_habit and d_hab is not None:
                plan_struct = jax.eval_shape(_do_disc_plan, None)

                def _skip_disc_plan(_):
                    zeros_plan = jax.tree_util.tree_map(
                        lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype) if hasattr(leaf, "shape") else leaf,
                        plan_struct,
                    )
                    hab_seq = jnp.broadcast_to(s1_act[None], (h_int,))
                    repl = {"action": s1_act, "action_probs": s1_probs, "best_sequence": hab_seq}
                    if zeros_plan.cem_state is not None and st.cem_state is not None:
                        repl["cem_state"] = st.cem_state
                    return zeros_plan._replace(**repl)

                ran_s2 = eff_s2_w > 1e-3
                plan = jax.lax.cond(ran_s2, _do_disc_plan, _skip_disc_plan, None)
            else:
                ran_s2 = jnp.asarray(True)
                plan = _do_disc_plan(None)

            distill_loss = jnp.asarray(0.0, dtype=jnp.float32)
            if (
                distill_habit
                and cfg.enable_habit
                and cfg.efe_distill_weight > 0.0
                and d_hab is not None
                and agent.habit_optim is not None
                and agent.habit_config is not None
            ):
                eff_dw = jnp.where(
                    ran_s2,
                    jnp.asarray(float(cfg.efe_distill_weight), dtype=jnp.float32) * s2_trust,
                    jnp.asarray(0.0, dtype=jnp.float32),
                )
                d_hab, distill_loss = distill_efe_to_discrete_habit(
                    d_hab,
                    agent.habit_optim,
                    phi,
                    plan.action_probs,
                    config=agent.habit_config,
                    distill_weight=eff_dw,
                )

            eps_j = jnp.asarray(0.0 if deterministic else explore_eps, dtype=jnp.float32)
            if (not deterministic) and (prior_probs is not None):
                mixed_p = (1.0 - eps_j) * plan.action_probs + eps_j * jnp.asarray(prior_probs, dtype=jnp.float32)
                action = jr.categorical(k_mix, jnp.log(jnp.maximum(mixed_p, 1e-8))).astype(jnp.int32)
            elif deterministic and eval_temperature is not None and float(eval_temperature) > 0.0:
                sharp = jnp.log(jnp.maximum(plan.action_probs, 1e-8)) / max(float(eval_temperature), 1e-3)
                action = jr.categorical(k_mix, sharp).astype(jnp.int32)
            else:
                action = plan.action

            ctrl = _encode_action_control(action, cfg, agent.action_dim)
            rem_after = min(commit_n - 1, max(h_int - 1, 0))
            next_chunk = jnp.concatenate([plan.best_sequence[1:], plan.best_sequence[-1:]], axis=0)
            next_state = eqx.tree_at(
                lambda s: (
                    s.discrete_habit,
                    s.cem_state,
                    s.committed_plan,
                    s.plan_steps_remaining,
                    s.last_phi,
                    s.last_act_for_rl,
                    s.last_v_pred,
                    s.prev_ctrl,
                ),
                st,
                (
                    d_hab,
                    plan.cem_state if plan.cem_state is not None else st.cem_state,
                    next_chunk,
                    jnp.where(ran_s2, jnp.asarray(rem_after, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
                    phi,
                    action,
                    v_cur,
                    ctrl,
                ),
                is_leaf=lambda x: x is None,
            )
            return next_state, action, {
                "action_probs": plan.action_probs,
                "best_efe": plan.best_efe,
                "distill_loss": distill_loss,
                "plan": plan,
                "replan": ran_s2,
                "s2_trust": s2_trust,
                "v_pred": v_cur,
            }

        # ==================== CONTINUOUS ACTION MODE ====================
        lo = jnp.asarray(cfg.action_low, dtype=jnp.float32)
        hi = jnp.asarray(cfg.action_high, dtype=jnp.float32)
        c_hab = st.continuous_habit
        phi = st.last_phi
        v_cur = st.last_v_pred
        habit_mean_act = None
        habit_exec_act = None
        raw_u_s1 = jnp.zeros((agent.action_dim,), dtype=jnp.float32)
        beh_mu_s1 = jnp.zeros((agent.action_dim,), dtype=jnp.float32)
        beh_std_s1 = jnp.ones((agent.action_dim,), dtype=jnp.float32)
        ns_j = jnp.asarray(0.0 if deterministic else explore_noise_scale, dtype=jnp.float32)

        if cfg.enable_habit and c_hab is not None and agent.habit_config is not None:
            c_hab, phi, habit_mean_act, raw_u_s1, pol_std, v_cur, habit_exec_act = (
                act_bayesian_continuous_habitual_policy(
                    c_hab,
                    features=belief,
                    config=agent.habit_config,
                    key=k_hab,
                    explore_noise_scale=ns_j,
                    update_norm=update_habit_norm,
                    greedy=deterministic,
                )
            )
            beh_mu_s1 = _continuous_action_to_raw_u(habit_mean_act, lo, hi)
            beh_std_s1 = jnp.maximum(pol_std * jnp.maximum(ns_j, 1e-2), 1e-3)

        if static_pure_rl and habit_exec_act is not None:
            action = habit_exec_act
            ctrl = _encode_action_control(action, cfg, agent.action_dim)
            next_state = eqx.tree_at(
                lambda s: (
                    s.continuous_habit,
                    s.last_phi,
                    s.last_act_for_rl,
                    s.last_v_pred,
                    s.last_beh_mu,
                    s.last_beh_std,
                    s.prev_ctrl,
                ),
                st,
                (c_hab, phi, raw_u_s1, v_cur, beh_mu_s1, beh_std_s1, ctrl),
                is_leaf=lambda x: x is None,
            )
            return next_state, action, {
                "best_efe": None,
                "distill_loss": jnp.asarray(0.0, dtype=jnp.float32),
                "plan": None,
                "replan": jnp.asarray(False),
                "s2_trust": s2_trust,
                "v_pred": v_cur,
            }

        term_fn = _build_terminal_fn(st, c_hab)
        obs_dec_fn = _build_obs_decoder_fn(st) if cfg.planning_space == "hybrid" else None

        def _do_cont_plan(_):
            if st.cont_plan_mean is not None:
                tail = (
                    habit_mean_act[None, :]
                    if habit_mean_act is not None
                    else jnp.zeros((1, agent.action_dim), dtype=jnp.float32)
                )
                shifted = jnp.concatenate([st.cont_plan_mean[1:], tail], axis=0)
                if habit_mean_act is not None:
                    hab_tile = jnp.broadcast_to(tail, (h_int, agent.action_dim))
                    init_m = jnp.where(
                        st.has_prev,
                        0.5 * shifted + 0.5 * hab_tile,
                        hab_tile,
                    )
                else:
                    init_m = shifted
            else:
                init_m = None

            if st.cont_plan_centers is not None and int(cfg.efe_n_centers) > 1:
                c_tail = st.cont_plan_centers[:, -1:, :]
                shifted_c = jnp.concatenate([st.cont_plan_centers[:, 1:, :], c_tail], axis=1)
                if init_m is not None:
                    # Anchor slot 0 (winning basin) to habit-blended mean while keeping alternative
                    # modes (slots 1..C-1) temporally coherent and un-averaged!
                    init_c = shifted_c.at[0].set(init_m)
                else:
                    init_c = shifted_c
                init_c_valid = (
                    st.has_prev & st.cont_plan_centers_valid
                    if st.cont_plan_centers_valid is not None
                    else st.has_prev
                )
            else:
                init_c = None
                init_c_valid = None

            if cfg.planning_space == "observation":
                return plan_pbn_continuous_efe(
                    st.model,
                    st.hier_state.tick_state.pbn_state,
                    horizon=h_int,
                    x_init=st.last_obs,
                    action_low=lo,
                    action_high=hi,
                    n_particles=int(cfg.efe_particles),
                    mc_dropout=bool(cfg.efe_mc_dropout),
                    n_samples=int(cfg.efe_cem_samples),
                    n_elites=int(cfg.efe_cem_elites),
                    n_iters=int(cfg.efe_cem_iters),
                    init_mean=init_m,
                    init_std=cfg.efe_init_std,
                    noise_beta=float(cfg.efe_noise_beta),
                    elite_keep_frac=float(cfg.efe_elite_keep_frac),
                    n_centers=int(cfg.efe_n_centers),
                    init_centers=init_c,
                    init_centers_valid=init_c_valid,
                    obs_preference=obs_preference,
                    obs_pref_precision=obs_pref_precision,
                    intero_preference=intero_preference,
                    intero_pref_precision=intero_pref_precision,
                    risk_fn=risk_fn,
                    terminal_value_fn=term_fn,
                    weights=cfg.obs_efe_weights,
                    hier_state=st.hier_state if cfg.enable_3tier else None,
                    hier_config=agent.pbn_system.hier_config if cfg.enable_3tier else None,
                    latent_levels=agent.pbn_system.latent_levels if cfg.enable_3tier else None,
                    rollout_dtype=str(cfg.rollout_dtype),
                    key=k_plan,
                )
            return plan_pbn_latent_continuous_efe(
                st.latent_ens,
                z_cur,
                horizon=h_int,
                action_low=lo,
                action_high=hi,
                n_samples=int(cfg.efe_cem_samples),
                n_elites=int(cfg.efe_cem_elites),
                n_iters=int(cfg.efe_cem_iters),
                init_mean=init_m,
                init_std=cfg.efe_init_std,
                noise_beta=float(cfg.efe_noise_beta),
                elite_keep_frac=float(cfg.efe_elite_keep_frac),
                n_centers=int(cfg.efe_n_centers),
                init_centers=init_c,
                init_centers_valid=init_c_valid,
                grad_refine_steps=int(cfg.efe_grad_refine_steps),
                latent_preference=latent_preference,
                latent_pref_precision=latent_pref_precision,
                obs_preference=obs_preference,
                obs_pref_precision=obs_pref_precision,
                intero_preference=intero_preference,
                intero_pref_precision=intero_pref_precision,
                risk_fn=risk_fn,
                terminal_value_fn=term_fn,
                multihorizon_state=st.mh_state,
                mh_risk_fn=mh_risk_fn,
                weights=cfg.efe_weights,
                hier_state=st.hier_state if cfg.enable_3tier else None,
                hier_config=agent.pbn_system.hier_config if cfg.enable_3tier else None,
                model_for_key=st.model if cfg.enable_3tier else None,
                obs_decoder_fn=obs_dec_fn,
                key=k_plan,
            )

        if efe_weight is not None and habit_exec_act is not None:
            # Skip System-2 rollouts entirely when dynamic efe_weight == 0 (e.g. early warmup)
            plan_struct = jax.eval_shape(_do_cont_plan, None)

            def _skip_cont_plan(_):
                zeros_plan = jax.tree_util.tree_map(
                    lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype) if hasattr(leaf, "shape") else leaf,
                    plan_struct,
                )
                hab_seq = jnp.broadcast_to(habit_exec_act[None, :], (h_int, agent.action_dim))
                return zeros_plan._replace(action=habit_exec_act, plan_mean=hab_seq, best_sequence=hab_seq)

            ran_s2 = eff_s2_w > 1e-3
            plan_c = jax.lax.cond(ran_s2, _do_cont_plan, _skip_cont_plan, None)
        else:
            ran_s2 = jnp.asarray(True)
            plan_c = _do_cont_plan(None)

        distill_loss = jnp.asarray(0.0, dtype=jnp.float32)
        if (
            distill_habit
            and cfg.enable_habit
            and cfg.efe_distill_weight > 0.0
            and c_hab is not None
            and agent.habit_optim is not None
            and agent.habit_config is not None
        ):
            eff_dw = jnp.where(
                ran_s2,
                jnp.asarray(float(cfg.efe_distill_weight), dtype=jnp.float32) * s2_trust,
                jnp.asarray(0.0, dtype=jnp.float32),
            )
            c_hab, distill_loss = distill_efe_to_continuous_habit(
                c_hab,
                agent.habit_optim,
                phi,
                plan_c.action,
                config=agent.habit_config,
                distill_weight=eff_dw,
            )

        if habit_exec_act is not None and habit_mean_act is not None:
            if explicit_efe_ctrl:
                w_s2_act = jnp.where(ran_s2, eff_s2_w, jnp.asarray(0.0, dtype=jnp.float32))
                action = jnp.clip((1.0 - w_s2_act) * habit_exec_act + w_s2_act * plan_c.action, lo, hi)
                raw_u_exec = jnp.where(ran_s2, _continuous_action_to_raw_u(action, lo, hi), raw_u_s1)
                beh_mu = jnp.where(
                    ran_s2,
                    _continuous_action_to_raw_u(
                        jnp.clip((1.0 - w_s2_act) * habit_mean_act + w_s2_act * plan_c.action, lo, hi),
                        lo,
                        hi,
                    ),
                    beh_mu_s1,
                )
            else:
                base_hab_w = float(cfg.habit_blend) if (not deterministic and float(cfg.habit_blend) > 0.0) else 0.0
                eff_hab_w = jnp.asarray(1.0, dtype=jnp.float32) - (1.0 - base_hab_w) * s2_trust
                action = jnp.clip((1.0 - eff_hab_w) * plan_c.action + eff_hab_w * habit_mean_act, lo, hi)
                raw_u_exec = _continuous_action_to_raw_u(action, lo, hi)
                beh_mu = raw_u_exec
        else:
            action = plan_c.action
            raw_u_exec = _continuous_action_to_raw_u(action, lo, hi)
            beh_mu = raw_u_exec

        ctrl = _encode_action_control(action, cfg, agent.action_dim)
        rem_after = min(commit_n - 1, max(h_int - 1, 0))
        next_chunk = jnp.concatenate([plan_c.plan_mean[1:], plan_c.plan_mean[-1:]], axis=0)
        next_centers = (
            plan_c.plan_centers
            if (st.cont_plan_centers is not None and plan_c.plan_centers is not None)
            else st.cont_plan_centers
        )
        next_centers_valid = (
            jnp.asarray(ran_s2, dtype=jnp.bool_)
            if st.cont_plan_centers_valid is not None
            else None
        )
        next_state = eqx.tree_at(
            lambda s: (
                s.continuous_habit,
                s.cont_plan_mean,
                s.cont_plan_centers,
                s.cont_plan_centers_valid,
                s.committed_plan,
                s.plan_steps_remaining,
                s.last_phi,
                s.last_act_for_rl,
                s.last_v_pred,
                s.last_beh_mu,
                s.last_beh_std,
                s.prev_ctrl,
            ),
            st,
            (
                c_hab,
                plan_c.plan_mean,
                next_centers,
                next_centers_valid,
                next_chunk,
                jnp.where(ran_s2, jnp.asarray(rem_after, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
                phi,
                raw_u_exec,
                v_cur,
                beh_mu,
                beh_std_s1,
                ctrl,
            ),
            is_leaf=lambda x: x is None,
        )
        return next_state, action, {
            "best_efe": plan_c.best_efe,
            "distill_loss": distill_loss,
            "plan": plan_c,
            "replan": ran_s2,
            "s2_trust": s2_trust,
            "v_pred": v_cur,
        }

    if commit_n <= 1 or static_pure_rl:
        return _run_replan(state)

    # Pure-JAX JIT-safe surprise-gated intermittent action-chunk execution (SmolVLA-Mamba style)
    _, _, info_struct = jax.eval_shape(_run_replan, state)

    def _pop_committed(st: PbnAgentState) -> Tuple[PbnAgentState, Array, Dict[str, Any]]:
        k_hab, _ = jr.split(key, 2)
        s2_trust = _compute_s2_trust(st)
        belief = _extract_agent_belief(
            cfg,
            z_cur=st.prev_z,
            obs=st.last_obs,
            y_after=st.last_y_hat_after,
            y_prior=st.last_y_hat_combined,
            obs_err=st.prev_obs_err,
            log_prec=st.prev_log_prec if cfg.enable_precision else None,
            intero=st.prev_intero if cfg.intero_dim > 0 else None,
        )
        committed_a = st.committed_plan[0]
        shifted_plan = jnp.concatenate([st.committed_plan[1:], st.committed_plan[-1:]], axis=0)
        rem_next = st.plan_steps_remaining - jnp.asarray(1, dtype=jnp.int32)

        if cfg.action_mode == "discrete":
            d_hab = st.discrete_habit
            phi, v_cur = st.last_phi, st.last_v_pred
            if cfg.enable_habit and d_hab is not None and agent.habit_config is not None:
                d_hab, phi, _, _, v_cur, _ = act_bayesian_habitual_policy(
                    d_hab, features=belief, config=agent.habit_config, key=k_hab,
                    update_norm=update_habit_norm, greedy=True,
                )
            action = committed_a
            ctrl = _encode_action_control(action, cfg, agent.action_dim)
            next_state = eqx.tree_at(
                lambda s: (
                    s.discrete_habit, s.committed_plan, s.plan_steps_remaining,
                    s.last_phi, s.last_act_for_rl, s.last_v_pred, s.prev_ctrl,
                ),
                st,
                (d_hab, shifted_plan, rem_next, phi, action, v_cur, ctrl),
                is_leaf=lambda x: x is None,
            )
        else:
            lo = jnp.asarray(cfg.action_low, dtype=jnp.float32)
            hi = jnp.asarray(cfg.action_high, dtype=jnp.float32)
            c_hab = st.continuous_habit
            phi, v_cur = st.last_phi, st.last_v_pred
            beh_mu, beh_std = st.last_beh_mu, st.last_beh_std
            ns_j = jnp.asarray(0.0 if deterministic else explore_noise_scale, dtype=jnp.float32)
            if cfg.enable_habit and c_hab is not None and agent.habit_config is not None:
                c_hab, phi, hab_mean, _, pol_std, v_cur, hab_exec = (
                    act_bayesian_continuous_habitual_policy(
                        c_hab, features=belief, config=agent.habit_config, key=k_hab,
                        explore_noise_scale=ns_j, update_norm=update_habit_norm, greedy=deterministic,
                    )
                )
                base_efe_w = (1.0 - float(cfg.habit_blend)) if cfg.efe_blend is None else float(cfg.efe_blend)
                req_efe_w = jnp.clip(
                    jnp.asarray(base_efe_w if efe_weight is None else efe_weight, dtype=jnp.float32), 0.0, 1.0
                )
                w_s2 = req_efe_w * s2_trust
                if explicit_efe_ctrl:
                    action = jnp.clip((1.0 - w_s2) * hab_exec + w_s2 * committed_a, lo, hi)
                    beh_mu = _continuous_action_to_raw_u(
                        jnp.clip((1.0 - w_s2) * hab_mean + w_s2 * committed_a, lo, hi), lo, hi
                    )
                else:
                    action = committed_a
                    beh_mu = _continuous_action_to_raw_u(action, lo, hi)
                beh_std = jnp.maximum(pol_std * jnp.maximum(ns_j, 1e-2), 1e-3)
            else:
                action = committed_a
                beh_mu = _continuous_action_to_raw_u(action, lo, hi)
            raw_u_exec = _continuous_action_to_raw_u(action, lo, hi)
            ctrl = _encode_action_control(action, cfg, agent.action_dim)
            shifted_centers_pop = (
                jnp.concatenate([st.cont_plan_centers[:, 1:, :], st.cont_plan_centers[:, -1:, :]], axis=1)
                if st.cont_plan_centers is not None
                else None
            )
            next_state = eqx.tree_at(
                lambda s: (
                    s.continuous_habit, s.cont_plan_centers, s.committed_plan, s.plan_steps_remaining,
                    s.last_phi, s.last_act_for_rl, s.last_v_pred, s.last_beh_mu, s.last_beh_std, s.prev_ctrl,
                ),
                st,
                (c_hab, shifted_centers_pop, shifted_plan, rem_next, phi, raw_u_exec, v_cur, beh_mu, beh_std, ctrl),
                is_leaf=lambda x: x is None,
            )

        empty_info = jax.tree_util.tree_map(
            lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype) if hasattr(leaf, "shape") else leaf,
            info_struct,
        )
        empty_info["replan"] = jnp.asarray(False)
        empty_info["s2_trust"] = s2_trust
        empty_info["v_pred"] = v_cur
        return next_state, action, empty_info

    use_committed = (state.plan_steps_remaining > jnp.asarray(0, dtype=jnp.int32)) & (
        state.last_surprise_z <= jnp.asarray(float(cfg.replan_surprise_z), dtype=jnp.float32)
    )
    return jax.lax.cond(use_committed, _pop_committed, _run_replan, state)


# --------------------------------------------------------------------------- #
# Built-In Online Multi-Horizon RL/TD Habit Learning
# --------------------------------------------------------------------------- #

def pbn_agent_learn_transition(
    agent: PbnAgent,
    state: PbnAgentState,
    phi: Array,
    action_or_raw_u: Array,
    value_targets: Array,
    *,
    value_preds_at_t: Optional[Array] = None,
    behavior_mu: Optional[Array] = None,
    behavior_std: Optional[Array] = None,
    kl_prior_coef: Optional[Array] = None,
    prior_raw_u: Optional[Array] = None,
    valid: Any = True,
) -> PbnAgentState:
    """Apply one pure-JAX online RL/TD update to the agent's Bayesian critic and habitual policy."""
    cfg = agent.config
    if not cfg.enable_habit or agent.habit_optim is None or agent.habit_config is None:
        return state
    val_j = jnp.asarray(valid, dtype=jnp.bool_)
    if cfg.action_mode == "discrete":
        if state.discrete_habit is None:
            return state
        d_next = update_bayesian_habitual_policy(
            state.discrete_habit,
            agent.habit_optim,
            phi,
            action_or_raw_u,
            value_targets,
            config=agent.habit_config,
            value_preds_at_t=value_preds_at_t,
            valid=val_j,
        )
        return eqx.tree_at(lambda s: s.discrete_habit, state, d_next)
    if state.continuous_habit is None:
        return state
    c_next = update_bayesian_continuous_habitual_policy(
        state.continuous_habit,
        agent.habit_optim,
        phi,
        action_or_raw_u,
        value_targets,
        config=agent.habit_config,
        value_preds_at_t=value_preds_at_t,
        behavior_mu=behavior_mu,
        behavior_std=behavior_std,
        kl_prior_coef=kl_prior_coef,
        prior_raw_u=prior_raw_u,
        valid=val_j,
    )
    return eqx.tree_at(lambda s: s.continuous_habit, state, c_next)


def pbn_agent_learn_reward(
    agent: PbnAgent,
    state: PbnAgentState,
    reward: Any,
    *,
    done: Any = False,
    truncated: Any = False,
    terminal_v: Optional[Array] = None,
    kl_prior_coef: Optional[Array] = None,
    prior_raw_u: Optional[Array] = None,
) -> Tuple[PbnAgentState, Dict[str, Array]]:
    """Record scalar `reward` for the most recent `pbn_agent_act` step and run exact delayed
    multi-horizon $n$-step TD RL updates (100% pure-JAX & JIT-safe).

    When `done=True` or `truncated=True`, flushes all pending transitions in the
    circular TD buffer using exact terminal bootstrapping (`0.0` if terminated,
    `terminal_v` or `pbn_agent_predict_value(agent, state)` if truncated).
    """
    cfg = agent.config
    if not (cfg.enable_habit and cfg.enable_rl) or state.td_buffer is None:
        return state, {
            "rl_updated": jnp.asarray(0.0, dtype=jnp.float32),
            "rl_buffer_count": jnp.asarray(0, dtype=jnp.int32),
        }

    buf = state.td_buffer
    cap = buf.capacity
    max_h = buf.max_horizon
    hs = agent.rl_horizons
    n_h = len(hs)
    gamma = float(cfg.rl_gamma)

    r_raw = jnp.asarray(reward, dtype=jnp.float32)
    r_finite = jnp.isfinite(r_raw)
    r_safe = jnp.where(r_finite, r_raw, jnp.asarray(0.0, dtype=jnp.float32))

    # 1. Push latest (phi, action/raw_u, v_pred, beh_mu, beh_std, reward) into circular buffer
    w = buf.write_idx
    phis_n = buf.phis.at[w].set(state.last_phi)
    acts_n = buf.actions.at[w].set(state.last_act_for_rl)
    vals_n = buf.values.at[w].set(state.last_v_pred)
    bmus_n = buf.beh_mus.at[w].set(state.last_beh_mu)
    bstds_n = buf.beh_stds.at[w].set(state.last_beh_std)
    rews_n = buf.rewards.at[w].set(r_safe)
    w_next = (w + jnp.asarray(1, dtype=jnp.int32)) % cap
    cnt_next = jnp.minimum(buf.count + jnp.asarray(1, dtype=jnp.int32), jnp.asarray(cap, dtype=jnp.int32))

    buf_pushed = PbnOnlineTdBuffer(
        phis=phis_n,
        actions=acts_n,
        values=vals_n,
        beh_mus=bmus_n,
        beh_stds=bstds_n,
        rewards=rews_n,
        write_idx=w_next,
        count=cnt_next,
        capacity=cap,
        max_horizon=max_h,
    )
    st_pushed = eqx.tree_at(lambda s: s.td_buffer, state, buf_pushed)

    done_j = jnp.asarray(done, dtype=jnp.bool_)
    trunc_j = jnp.asarray(truncated, dtype=jnp.bool_)
    ep_end = done_j | trunc_j

    v_term_val = (
        jnp.reshape(jnp.asarray(terminal_v, dtype=jnp.float32), (n_h,))
        if terminal_v is not None
        else pbn_agent_predict_value(agent, st_pushed)
    )
    v_term = jnp.where(trunc_j & (~done_j), v_term_val, jnp.zeros((n_h,), dtype=jnp.float32))

    def _compute_targets(b: PbnOnlineTdBuffer, s_slot: Array, rem_steps: Array, is_ep_end: Array) -> Array:
        tgs = []
        for hi, h in enumerate(hs):
            h_i = int(h)
            n_s = jnp.where(is_ep_end, jnp.minimum(jnp.asarray(h_i, dtype=jnp.int32), rem_steps), jnp.asarray(h_i, dtype=jnp.int32))
            js = jnp.arange(h_i, dtype=jnp.int32)
            r_slice = b.rewards[(s_slot + js) % cap]
            g_pows = jnp.asarray([gamma ** j for j in range(h_i)], dtype=jnp.float32)
            disc_r = jnp.sum(jnp.where(js < n_s, g_pows * r_slice, jnp.asarray(0.0, dtype=jnp.float32)))
            use_in_ep = (~is_ep_end) | (jnp.asarray(h_i, dtype=jnp.int32) < rem_steps)
            v_in_ep = b.values[(s_slot + h_i) % cap, hi]
            v_boot = jnp.where(use_in_ep, v_in_ep, v_term[hi])
            tgs.append(disc_r + (jnp.asarray(gamma, dtype=jnp.float32) ** n_s.astype(jnp.float32)) * v_boot)
        return jnp.stack(tgs)

    def _step_online(st_in: PbnAgentState) -> Tuple[PbnAgentState, Array]:
        b = st_in.td_buffer
        ready = (b.count >= jnp.asarray(max_h + 1, dtype=jnp.int32)) & r_finite
        s_old = (b.write_idx - b.count) % cap
        tgs = _compute_targets(b, s_old, b.count, jnp.asarray(False))
        st_upd = pbn_agent_learn_transition(
            agent,
            st_in,
            b.phis[s_old],
            b.actions[s_old],
            tgs,
            value_preds_at_t=b.values[s_old],
            behavior_mu=b.beh_mus[s_old],
            behavior_std=b.beh_stds[s_old],
            kl_prior_coef=kl_prior_coef,
            prior_raw_u=prior_raw_u,
            valid=ready,
        )
        new_cnt = jnp.where(ready, b.count - jnp.asarray(1, dtype=jnp.int32), b.count)
        b_out = eqx.tree_at(lambda x: x.count, st_upd.td_buffer, new_cnt)
        return eqx.tree_at(lambda s: s.td_buffer, st_upd, b_out), ready.astype(jnp.float32)

    def _flush_episode(st_in: PbnAgentState) -> Tuple[PbnAgentState, Array]:
        b = st_in.td_buffer
        # First pop oldest if buffer just reached max_h + 1, then flush all remaining slots cleanly
        def scan_flush(carry_st: PbnAgentState, k_idx: Array):
            rem = b.count - k_idx
            is_val = (rem > jnp.asarray(0, dtype=jnp.int32)) & r_finite
            s_k = (b.write_idx - b.count + k_idx) % cap
            tgs = _compute_targets(b, s_k, jnp.maximum(rem, 1), jnp.asarray(True))
            nxt_st = pbn_agent_learn_transition(
                agent,
                carry_st,
                b.phis[s_k],
                b.actions[s_k],
                tgs,
                value_preds_at_t=b.values[s_k],
                behavior_mu=b.beh_mus[s_k],
                behavior_std=b.beh_stds[s_k],
                kl_prior_coef=kl_prior_coef,
                prior_raw_u=prior_raw_u,
                valid=is_val,
            )
            return nxt_st, is_val.astype(jnp.float32)

        st_flushed, upd_mask = jax.lax.scan(
            scan_flush, st_in, jnp.arange(cap, dtype=jnp.int32)
        )
        b_empty = eqx.tree_at(
            lambda x: (x.write_idx, x.count),
            st_flushed.td_buffer,
            (jnp.asarray(0, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
        )
        return eqx.tree_at(lambda s: s.td_buffer, st_flushed, b_empty), jnp.sum(upd_mask)

    st_out, n_upd = jax.lax.cond(ep_end, _flush_episode, _step_online, st_pushed)
    return st_out, {
        "rl_updated": n_upd,
        "rl_buffer_count": st_out.td_buffer.count,
    }


# --------------------------------------------------------------------------- #
# Full Agent Checkpointing
# --------------------------------------------------------------------------- #

def _reconstruct_agent_config(raw: Mapping[str, Any]) -> PbnAgentConfig:
    d = dict(raw)
    if d.get("widths") is not None:
        d["widths"] = tuple(int(x) for x in d["widths"])
    if d.get("stage_shapes") is not None:
        d["stage_shapes"] = tuple(
            tuple(int(y) for y in x) if isinstance(x, (list, tuple)) else int(x)
            for x in d["stage_shapes"]
        )
    if isinstance(d.get("planning_levels"), list):
        d["planning_levels"] = tuple(int(x) for x in d["planning_levels"])
    for tup_key in (
        "action_low", "action_high", "habit_init_mean_bias", "habit_prior_raw_u", "rl_target_clip"
    ):
        if tup_key in d and d[tup_key] is not None:
            d[tup_key] = tuple(float(x) for x in d[tup_key])
    if isinstance(d.get("efe_init_std"), list):
        d["efe_init_std"] = tuple(float(x) for x in d["efe_init_std"])
    for int_tup_key in ("mh_horizons", "err_pool_shape", "rgb_pool_shape", "mh_obs_pool_shape", "rl_value_horizons"):
        if int_tup_key in d and d[int_tup_key] is not None:
            d[int_tup_key] = tuple(int(x) for x in d[int_tup_key])
    if "efe_weights" in d and isinstance(d["efe_weights"], Mapping):
        d["efe_weights"] = PbnLatentEFEWeights(**dict(d["efe_weights"]))
    if "obs_efe_weights" in d and isinstance(d["obs_efe_weights"], Mapping):
        d["obs_efe_weights"] = PbnEFEWeights(**dict(d["obs_efe_weights"]))
    return PbnAgentConfig(**d)


def _agent_extras_dict(state: PbnAgentState) -> Dict[str, Any]:
    return {
        "latent_ens": state.latent_ens,
        "mh_state": state.mh_state,
        "discrete_habit": state.discrete_habit,
        "continuous_habit": state.continuous_habit,
        "td_buffer": state.td_buffer,
        "cem_state": state.cem_state,
        "cont_plan_mean": state.cont_plan_mean,
        "committed_plan": state.committed_plan,
        "plan_steps_remaining": state.plan_steps_remaining,
        "last_surprise_z": state.last_surprise_z,
        "last_obs": state.last_obs,
        "last_y_hat_after": state.last_y_hat_after,
        "last_y_hat_combined": state.last_y_hat_combined,
        "last_phi": state.last_phi,
        "last_act_for_rl": state.last_act_for_rl,
        "last_v_pred": state.last_v_pred,
        "last_beh_mu": state.last_beh_mu,
        "last_beh_std": state.last_beh_std,
        "prev_z": state.prev_z,
        "prev_ctrl": state.prev_ctrl,
        "prev_obs_err": state.prev_obs_err,
        "prev_log_prec": state.prev_log_prec,
        "prev_intero": state.prev_intero,
        "attention_gains": state.attention_gains,
        "episode_id": state.episode_id,
        "has_prev": state.has_prev,
        "steps": state.steps,
        "cont_plan_centers": state.cont_plan_centers,
        "cont_plan_centers_valid": state.cont_plan_centers_valid,
    }


def save_pbn_agent_checkpoint(
    agent: PbnAgent,
    state: PbnAgentState,
    *,
    path: Union[str, Path],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save a complete `PbnAgent` checkpoint (PBN + 3-tier memory + latent ensemble + MH + RL/habit)."""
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
    eqx.tree_serialise_leaves(ckpt_dir / "pbn_agent_extras.eqx", _agent_extras_dict(state))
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
    extras_template = _agent_extras_dict(agent.state)
    try:
        extras = eqx.tree_deserialise_leaves(ckpt_dir / "pbn_agent_extras.eqx", extras_template)
    except (ValueError, RuntimeError):
        # Backwards-compatible load for legacy checkpoints saved before `cont_plan_centers`
        legacy_template = {
            k: v for k, v in extras_template.items() if k not in ("cont_plan_centers", "cont_plan_centers_valid")
        }
        extras = eqx.tree_deserialise_leaves(ckpt_dir / "pbn_agent_extras.eqx", legacy_template)
        extras["cont_plan_centers"] = agent.state.cont_plan_centers
        extras["cont_plan_centers_valid"] = agent.state.cont_plan_centers_valid
    restored_state = PbnAgentState(
        model=sys_loaded.model,
        wm_opt_state=sys_loaded.opt_state if sys_loaded.opt_state is not None else agent.state.wm_opt_state,
        hier_state=sys_loaded.hier_state,
        **extras,
    )
    agent.state = restored_state
    return LoadedPbnAgentCheckpoint(agent=agent, state=restored_state, metadata=meta)
