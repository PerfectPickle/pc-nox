"""Shared environment, dense (non-convolutional) `tPC-H` defaults, training runner,
and structured logging for the dense `DVDBounceEnv` difficult-bounce alternatives
and ablation sweep.

Uses only dense `TpchControlNode` + `TpchHiddenNode` + `TpchObservationNode` layers
(zero convolutional nodes) while keeping the full 3-tier memory hierarchy and the
three perception-relevant uncertainty pillars (no action/EFE on pure perception).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from chronopix.engine import run_discrete

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*os.fork.*")

# Guard against JAX 0.6.0 XLA GPU Triton GEMM miscompilation / NaNs on multi-run
# graph compilations (must be set before importing jax).
_existing_xla = os.environ.get("XLA_FLAGS", "")
_safe_xla_flags = ["--xla_gpu_autotune_level=0", "--xla_gpu_enable_triton_gemm=false"]
_missing_flags = [f for f in _safe_xla_flags if f.split("=")[0] not in _existing_xla]
if _missing_flags:
    os.environ["XLA_FLAGS"] = (_existing_xla + " " + " ".join(_missing_flags)).strip()

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from difficult_bounce_common import (
    BAYESIAN_HEAD_FORGETTING,
    ENV_HEIGHT,
    ENV_WIDTH,
    EPISTEMIC_WRITE_THRESHOLD,
    LAPLACE_N_PROBES,
    PRECISION_GRANULARITY,
    PRECISION_HIDDEN,
    PRECISION_MAX,
    PRECISION_MIN,
    PRECISION_MOD_DIM,
    PRECISION_MOD_KIND,
    ROLLOUT_HORIZON,
    ROLLOUT_LATENT_NOISE,
    ROLLOUT_PARTICLES_K,
    UNCERTAINTY_EVAL_INTERVAL,
    _masked_mse,
    _nanmean_safe,
    make_difficult_bounce_env,
)
from pc_nox.memory import (
    HierarchyStateHistory,
    MemoryHierarchyConfig,
    TitansHopeConfig,
    WhitenedSequenceMemoryConfig,
    build_temporal_system,
    refresh_memory_hierarchy,
    save_hierarchy_checkpoint,
)
from pc_nox.models.graph import (
    BayesianHeadConfig,
    epistemic_write_gate,
    estimate_state_uncertainty,
    extract_graph_features,
    init_bayesian_head_for_graph,
    predict_bayesian_linear_head,
    rollout_particles,
    update_bayesian_linear_head,
)
from pc_nox.models.graph.future_runners import HorizonRecorders, replay_all_horizons
from pc_nox.utils.node_specs import auto_n_infer_steps
from pc_nox.utils.visualisation import (
    PredictionRecorder,
    compile_videos_from_frames,
    replay_recordings,
)

# ---- Environment geometry ---------------------------------------------------
OBS_WIDTH = ENV_WIDTH * ENV_HEIGHT  # 736 flattened grayscale pixels

# ---- Default Dense 32-layer tPC-H & Training Hyperparameters ----------------
# 1 global core (tpch_control, 64) + 30 dense tpch_hidden (h0..h29, 64) + obs (736)
NUM_HIDDEN = 30
HIDDEN_WIDTH = 64
WIDTH_PROFILE = "constant"
NUM_INFERENCE_STEPS = 40
FAST_BOTTOM_LAYERS = 2
MAX_DELAY_TOP = 30
MAX_DELAY_BOTTOM = 4
HIGHWAY_EVERY = 4
HIGHWAY_ALPHA = 0.1
SKIP_SPAN = 5
ORTHOGONAL_PENALTY = 0.05
BU_PRECISION = 0.001
PARAM_LR = 1e-3
ACTIVITY_LR = 1e-2
MODULATOR_LR_SCALE = 2.0
REFRESH_INTERVAL = 1000


def generate_dense_bounce_frames(n_steps: int, seed: int = 0) -> np.ndarray:
    """Generate `(n_steps, OBS_WIDTH)` float32 grayscale frames in `[0, 1]`."""
    env = make_difficult_bounce_env(seed=seed)
    raw_frames = run_discrete(env, n_steps=n_steps)
    frames = np.stack(raw_frames[:n_steps])
    if frames.ndim == 4 and frames.shape[-1] in (3, 4):
        frames = np.mean(frames[..., :3], axis=-1)
    frames = (frames.astype(np.float32) / 255.0).reshape(n_steps, OBS_WIDTH)
    return frames


def parse_dense_bounce_cli(description: str, default_steps: int) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--steps", type=int, default=default_steps, help=f"Training steps (default: {default_steps})")
    parser.add_argument("--seed", type=int, default=0, help="Environment & model PRNG seed (default: 0)")
    parser.add_argument("--no-visuals", action="store_true", help="Disable saving visual prediction frames/videos")
    parser.add_argument("--checkpoint-interval", type=int, default=None, help="Override checkpoint save interval (0=off)")
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs/difficult_bounce_dense",
        help="Root directory for outputs (default: outputs/difficult_bounce_dense)",
    )
    # Dense architecture overrides
    parser.add_argument("--num-hidden", type=int, default=NUM_HIDDEN, help=f"Number of dense hidden layers (default: {NUM_HIDDEN})")
    parser.add_argument("--hidden-width", type=int, default=HIDDEN_WIDTH, help=f"Dense hidden width (default: {HIDDEN_WIDTH})")
    parser.add_argument(
        "--n-infer-steps",
        type=int,
        default=None,
        help=f"Override PC settling steps (default: {NUM_INFERENCE_STEPS} at depth {NUM_HIDDEN}, else auto)",
    )
    # Perception-relevant uncertainty pillars (no action/EFE on pure-perception bounce)
    parser.add_argument("--no-precision-mod", action="store_true", help="Disable Pillar 1 orthogonal precision modulator")
    parser.add_argument(
        "--precision-kind",
        choices=("pcn", "tpch_control", "dpc_modulator"),
        default=PRECISION_MOD_KIND,
        help=f"Node kind for Pillar 1 precision modulator (default: {PRECISION_MOD_KIND})",
    )
    parser.add_argument(
        "--precision-granularity",
        choices=("unit", "scalar"),
        default=PRECISION_GRANULARITY,
        help=f"Granularity for Pillar 1 precision head (default: {PRECISION_GRANULARITY})",
    )
    parser.add_argument("--no-bayesian-head", action="store_true", help="Disable Pillar 2 Bayesian epistemic latent head")
    parser.add_argument("--no-laplace", action="store_true", help="Disable Pillar 3 periodic Laplace & particle rollouts")
    return parser.parse_args()


def run_dense_bounce_experiment(
    run_name: str,
    *,
    frames_np: Optional[np.ndarray] = None,
    n_train_iters: int = 8000,
    seed: int = 0,
    # Dense tPC-H architecture toggles (defaults = proven 32-layer dense stack)
    num_hidden: int = NUM_HIDDEN,
    hidden_width: int = HIDDEN_WIDTH,
    width_profile: str = WIDTH_PROFILE,
    fast_bottom_layers: Optional[int] = FAST_BOTTOM_LAYERS,
    leaky_top_layers: Optional[int] = None,
    max_delay_top: Optional[float] = MAX_DELAY_TOP,
    max_delay_bottom: Optional[float] = MAX_DELAY_BOTTOM,
    highway_every: Optional[int] = HIGHWAY_EVERY,
    core_highway: bool = True,
    highway_alpha: float = HIGHWAY_ALPHA,
    skip_span: Optional[int] = SKIP_SPAN,
    orthogonal_penalty: float = ORTHOGONAL_PENALTY,
    bidirectional: bool = False,
    td_precision: float = 1.0,
    bu_precision: float = BU_PRECISION,
    # 3-Tier Memory Hierarchy toggles
    enable_dpc_modulator: bool = True,
    mod_mode: str = "gain",
    dynamics_mode: str = "adaptive",
    enable_titans_hope: bool = True,
    enable_wmcahn: bool = True,
    wmcahn_capacity: int = 512,
    wmcahn_surprise_gated: bool = False,
    # Perception-relevant Uncertainty Pillars (1-3; pure perception, no action/EFE)
    enable_precision_modulator: bool = True,
    precision_mod_kind: str = PRECISION_MOD_KIND,
    precision_mod_dim: int = PRECISION_MOD_DIM,
    precision_targets: Sequence[str] = ("obs",),
    precision_granularity: str = PRECISION_GRANULARITY,
    precision_min: float = PRECISION_MIN,
    precision_max: float = PRECISION_MAX,
    precision_hidden: Optional[int] = PRECISION_HIDDEN,
    enable_bayesian_head: bool = True,
    bayesian_forgetting: float = BAYESIAN_HEAD_FORGETTING,
    enable_laplace_uncertainty: bool = True,
    uncertainty_eval_interval: int = UNCERTAINTY_EVAL_INTERVAL,
    laplace_n_probes: int = LAPLACE_N_PROBES,
    rollout_particles_k: int = ROLLOUT_PARTICLES_K,
    rollout_horizon: int = ROLLOUT_HORIZON,
    # Future forecasting objective
    future_horizons: Sequence[int] = (),
    pc_weight: float = 1.0,
    future_weight: float = 1.0,
    # Inference / Optimisers
    n_infer_steps: Optional[int] = None,
    param_lr: float = PARAM_LR,
    activity_lr: float = ACTIVITY_LR,
    modulator_lr_scale: float = MODULATOR_LR_SCALE,
    refresh_interval: int = REFRESH_INTERVAL,
    # IO / Logging
    output_root: str | Path = "outputs/difficult_bounce_dense",
    flat_log_dir: bool = False,
    save_visuals: bool = True,
    save_videos: bool = True,
    checkpoint_interval: int = 1000,
    log_interval: int = 500,
) -> Dict[str, Any]:
    """Run one complete dense (non-convolutional) difficult-bounce experiment.

    Saves the exact same `summary.json` / `metrics.npz` schema as the convolutional
    runner so `analyze_difficult_bounce_ablations.py` analyses both seamlessly.
    """
    if frames_np is None:
        frames_np = generate_dense_bounce_frames(n_steps=n_train_iters, seed=seed)
    else:
        frames_np = np.asarray(frames_np[:n_train_iters], dtype=np.float32)
        if frames_np.ndim > 2:
            frames_np = frames_np.reshape(frames_np.shape[0], OBS_WIDTH)
    n_steps = int(frames_np.shape[0])

    # Guard depth-dependent defaults when user overrides --num-hidden to a shallower stack
    eff_fast_bottom = (
        min(fast_bottom_layers, max(0, num_hidden - 1))
        if fast_bottom_layers is not None
        else None
    )
    eff_skip_span = (
        skip_span if (skip_span is not None and skip_span < num_hidden) else None
    )
    eff_highway_every = (
        highway_every if (highway_every is not None and highway_every <= num_hidden) else None
    )
    eff_highway_alpha = highway_alpha if eff_highway_every is not None else 0.0
    eff_infer_steps = (
        int(n_infer_steps)
        if n_infer_steps is not None
        else (NUM_INFERENCE_STEPS if num_hidden == NUM_HIDDEN else int(auto_n_infer_steps(num_hidden)))
    )

    out_base = Path(output_root) / run_name
    log_dir = out_base if flat_log_dir else (out_base / "logs")
    ckpt_root = out_base / "checkpoints"
    vis_raw_dir = out_base / "visual_predictions_raw"
    vis_dir = out_base / "visual_predictions"
    log_dir.mkdir(parents=True, exist_ok=True)

    param_optim = optax.adamw(learning_rate=param_lr)
    hier_cfg = MemoryHierarchyConfig(
        enable_titans_hope=enable_titans_hope,
        enable_wmcahn=enable_wmcahn,
        titans_config=TitansHopeConfig(
            hidden_dim=None,  # auto-sized from resolved latent dim
            num_layers=2,
            chunk_periods=(1, 4, 16),
            agg_mode="precision_weighted",
            base_lr=0.15,
            forget_base=0.015,
            prior_precision=0.35,
            warmup_steps=5,
        ),
        wmcahn_config=WhitenedSequenceMemoryConfig(
            capacity=wmcahn_capacity,
            beta=25.0,
            similarity="whitened_cosine",
            whiten_mode="auto",
            whiten_rank=None,
            whiten_ridge=1e-2,
            recall_mode="branch_aware",
            branch_entropy_threshold=0.5,
            similarity_threshold=0.80,
            dedup_threshold=0.97,
            min_write_surprise=0.005,
            surprise_gated_writes=wmcahn_surprise_gated,
            write_z_threshold=0.75,
            ttl_base=60.0,
            ttl_surprise_scale=120.0,
            ttl_decay_rate=0.997,
            ttl_recall_boost=50.0,
            prior_precision=0.35,
        ),
        cache_obs_anchors=True,
    )

    system = build_temporal_system(
        obs_dim=OBS_WIDTH,
        num_hidden=num_hidden,
        min_width=hidden_width,
        width_profile=width_profile,
        leaky_top_layers=leaky_top_layers,
        fast_bottom_layers=eff_fast_bottom,
        max_delay=max_delay_top,
        max_delay_bottom=max_delay_bottom,
        enable_dpc_modulator=enable_dpc_modulator,
        enable_titans_hope=enable_titans_hope,
        enable_wmcahn=enable_wmcahn,
        mod_mode=mod_mode,
        dynamics_mode=dynamics_mode,
        bidirectional=bidirectional,
        td_precision=td_precision,
        bu_precision=bu_precision,
        skip_span=eff_skip_span,
        highway_every=eff_highway_every,
        core_highway=core_highway and (eff_highway_every is not None),
        highway_alpha=eff_highway_alpha,
        orthogonal_penalty=orthogonal_penalty,
        enable_precision_modulator=enable_precision_modulator,
        precision_mod_kind=precision_mod_kind,
        precision_mod_dim=precision_mod_dim,
        precision_targets=precision_targets,
        precision_granularity=precision_granularity,
        precision_min=precision_min,
        precision_max=precision_max,
        precision_hidden=precision_hidden,
        param_optim=param_optim,
        activity_optim_fn=optax.adam,
        n_infer_steps=eff_infer_steps,
        activity_lr=activity_lr,
        modulator_lr_scale=modulator_lr_scale,
        future_horizons=future_horizons,
        pc_weight=pc_weight,
        future_weight=future_weight,
        hier_config=hier_cfg,
        key=jr.PRNGKey(seed),
    )

    model = system.model
    assert not any(
        s.kind in ("pcn_conv", "tpch_conv") for s in model.config.node_specs
    ), "Dense difficult-bounce runner must not contain convolutional nodes."

    hier = system.hier_state
    opt_state = param_optim.init(eqx.filter(model, eqx.is_array))
    horizons = tuple(sorted({int(h) for h in future_horizons}))
    history = HierarchyStateHistory(model, horizons) if horizons else None

    # Pillar 2: online conjugate Bayesian epistemic head on settled core/latent transitions
    epi_nodes: Tuple[str, ...] = ("core",) if "core" in model.config.names else tuple(system.latent_nodes)
    epi_head = None
    epi_cfg = None
    epi_step_fn = None
    if enable_bayesian_head:
        epi_dim = sum(int(np.prod(model.config.spec(n).shape)) for n in epi_nodes)
        epi_head, epi_cfg = init_bayesian_head_for_graph(
            model,
            epi_nodes,
            out_dim=epi_dim,
            config=BayesianHeadConfig(
                cov_mode="auto",
                forgetting=bayesian_forgetting,
                use_bias=True,
            ),
        )

        @eqx.filter_jit
        def _epi_step(head, z_prev, z_curr):
            pred = predict_bayesian_linear_head(head, z_prev, epi_cfg)
            ratio, write_flag = epistemic_write_gate(pred, threshold=EPISTEMIC_WRITE_THRESHOLD)
            new_head = update_bayesian_linear_head(head, z_prev, z_curr, epi_cfg)
            return (
                new_head,
                pred.param_ig,
                ratio,
                write_flag,
                jnp.mean(pred.epistemic_var),
                jnp.mean(pred.aleatoric_var),
            )

        epi_step_fn = _epi_step

    # Pillar 3: periodic post-settle Hutchinson GGN Laplace + open-loop particle rollouts
    closed_gates = {
        s.name: jnp.asarray(0.0, dtype=jnp.float32)
        for s in model.config.node_specs
        if model.nodes[s.name].supports_adaptive_gate
    } or None
    has_core_node = "core" in model.config.names
    has_h0_node = "h0" in model.config.names
    eval_uncertainty_fn = None
    if enable_laplace_uncertainty and uncertainty_eval_interval > 0:
        @eqx.filter_jit
        def _eval_uncertainty(m, st_prev, st_curr, obs_t, mod_gates, rng_key):
            k1, k2 = jr.split(rng_key)
            unc = estimate_state_uncertainty(
                m,
                st_prev,
                st_curr,
                obs_t,
                method="hutchinson_ggn",
                n_probes=laplace_n_probes,
                modulator_gates=mod_gates,
                key=k1,
            )
            roll = rollout_particles(
                m,
                st_curr,
                horizon=rollout_horizon,
                control_seq=None,
                key=k2,
                n_particles=rollout_particles_k,
                state_uncertainty=unc,
                latent_noise_scale=ROLLOUT_LATENT_NOISE,
                modulator_gates=closed_gates,
            )
            core_ent = unc.entropy["core"] if has_core_node else jnp.asarray(jnp.nan, dtype=jnp.float32)
            h0_ent = unc.entropy["h0"] if has_h0_node else jnp.asarray(jnp.nan, dtype=jnp.float32)
            std_vals = [jnp.mean(v) for v in unc.std.values()]
            mean_std = jnp.mean(jnp.stack(std_vals)) if std_vals else jnp.asarray(jnp.nan, dtype=jnp.float32)
            obs_mean = jnp.mean(roll.obs_preds["obs"], axis=0)
            obs_var_epi = jnp.var(roll.obs_preds["obs"], axis=0)
            obs_var_alea = jnp.mean(1.0 / jnp.maximum(roll.obs_precisions["obs"], 1e-6), axis=0)
            obs_var_total = obs_var_epi + obs_var_alea
            return core_ent, h0_ent, mean_std, obs_mean, obs_var_total

        eval_uncertainty_fn = _eval_uncertainty

    param_count = sum(int(x.size) for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
    print(
        f"\n[{run_name}] DENSE {len(model.config.node_specs)} nodes ({param_count:,} params) | "
        f"core({hidden_width}) -> {num_hidden}x dense({hidden_width}, {width_profile}) -> obs({OBS_WIDTH}) | infer={eff_infer_steps}\n"
        f"  fast_bottom={eff_fast_bottom}, leaky_top={leaky_top_layers}, bidir={bidirectional}(bu_p={bu_precision}), "
        f"orth={orthogonal_penalty}, skips={eff_skip_span}, hep={eff_highway_every}, horizons={horizons}\n"
        f"  DPC={enable_dpc_modulator}({mod_mode}/{dynamics_mode}), TitansHOPE={enable_titans_hope}, "
        f"W-MCAHN={enable_wmcahn} (latent={system.latent_nodes}, dim={system.metadata['latent_dim']})\n"
        f"  Uncertainty: P1_prec={enable_precision_modulator}({precision_mod_kind}/{precision_granularity}), "
        f"P2_bayes={enable_bayesian_head}(nodes={epi_nodes}), "
        f"P3_laplace={enable_laplace_uncertainty}(every={uncertainty_eval_interval}, K={rollout_particles_k}, H={rollout_horizon})"
    )

    # Visual recorders
    pred_recorder = None
    horizon_recorders = None
    if save_visuals:
        if horizons:
            horizon_recorders = HorizonRecorders(horizons, str(vis_raw_dir), eff_infer_steps)
        else:
            pred_recorder = PredictionRecorder(output_dir=str(vis_raw_dir))

    # Metric buffers
    m_tier1 = np.zeros(n_steps, dtype=np.float32)
    m_tier2 = np.zeros(n_steps, dtype=np.float32)
    m_tier3 = np.zeros(n_steps, dtype=np.float32)
    m_comb = np.zeros(n_steps, dtype=np.float32)
    m_post = np.zeros(n_steps, dtype=np.float32)
    m_box_prior = np.full(n_steps, np.nan, dtype=np.float32)
    m_box_post = np.full(n_steps, np.nan, dtype=np.float32)
    m_sweep_prior = np.full(n_steps, np.nan, dtype=np.float32)
    m_occ_prior = np.full(n_steps, np.nan, dtype=np.float32)
    m_pers = np.zeros(n_steps, dtype=np.float32)
    m_ebef = np.zeros(n_steps, dtype=np.float32)
    m_eaft = np.zeros(n_steps, dtype=np.float32)
    m_tier = np.zeros(n_steps, dtype=np.int32)
    m_hit = np.zeros(n_steps, dtype=np.bool_)
    m_conf = np.zeros(n_steps, dtype=np.float32)
    m_slots = np.zeros(n_steps, dtype=np.int32)
    m_gate = np.zeros(n_steps, dtype=np.float32)
    m_ms = np.zeros(n_steps, dtype=np.float32)
    # Pillar 1 precision / ambiguity diagnostics
    m_obs_ambig = np.zeros(n_steps, dtype=np.float32)
    m_prec_mean = np.zeros(n_steps, dtype=np.float32)
    m_prec_box = np.full(n_steps, np.nan, dtype=np.float32)
    m_prec_bg = np.full(n_steps, np.nan, dtype=np.float32)
    m_prec_occ = np.full(n_steps, np.nan, dtype=np.float32)
    # Pillar 2 Bayesian epistemic head diagnostics
    m_param_ig = np.full(n_steps, np.nan, dtype=np.float32)
    m_epi_ratio = np.full(n_steps, np.nan, dtype=np.float32)
    m_epi_write = np.zeros(n_steps, dtype=np.bool_)
    m_epi_var = np.full(n_steps, np.nan, dtype=np.float32)
    m_alea_var = np.full(n_steps, np.nan, dtype=np.float32)
    # Pillar 3 periodic Laplace + particle rollout calibration diagnostics
    laplace_steps_list = []
    laplace_core_ent_list = []
    laplace_h0_ent_list = []
    laplace_std_list = []
    rollout_obs_std_list = []
    rollout_nll_list = []
    rollout_mse_list = []
    fut_mses: Dict[int, np.ndarray] = {h: np.zeros(n_steps, dtype=np.float32) for h in horizons}
    fut_pers: Dict[int, np.ndarray] = {h: np.zeros(n_steps, dtype=np.float32) for h in horizons}

    frames_jnp = jnp.asarray(frames_np)
    t_start = time.perf_counter()

    for i in range(n_steps):
        t0 = time.perf_counter()
        obs_t = {"obs": frames_jnp[i]}
        step_key = jr.fold_in(jr.PRNGKey(seed), i)
        prev_states_for_unc = hier.states

        if history is not None:
            anchors, valid = history.anchors()
            model, opt_state, hier, info = system.step_fn(
                model, hier, obs_t,
                param_opt_state=opt_state,
                key=step_key,
                anchors=anchors,
                valid=valid,
            )
            history.push(hier.states)
        else:
            model, opt_state, hier, info = system.step_fn(
                model, hier, obs_t,
                param_opt_state=opt_state,
                key=step_key,
            )

        # Pillar 2 online epistemic update on settled transition (z_{t-1} -> z_t)
        if epi_step_fn is not None and i >= 1:
            z_prev_epi = extract_graph_features(prev_states_for_unc, epi_nodes)
            z_curr_epi = extract_graph_features(hier.states, epi_nodes)
            epi_head, pig, eratio, ewrite, evar, avar = epi_step_fn(epi_head, z_prev_epi, z_curr_epi)
            m_param_ig[i] = float(pig)
            m_epi_ratio[i] = float(eratio)
            m_epi_write[i] = bool(ewrite)
            m_epi_var[i] = float(evar)
            m_alea_var[i] = float(avar)

        # Pillar 3 periodic Laplace state uncertainty + particle rollout calibration
        if (
            eval_uncertainty_fn is not None
            and i > 0
            and ((i % uncertainty_eval_interval == 0) or (i == n_steps - 1))
        ):
            mod_gates_eval = (
                {n: info["max_gate"] for n in closed_gates}
                if closed_gates is not None
                else None
            )
            core_ent, h0_ent, mean_std, obs_mean_kh, obs_var_kh = eval_uncertainty_fn(
                model,
                prev_states_for_unc,
                hier.states,
                obs_t,
                mod_gates_eval,
                jr.fold_in(step_key, 991),
            )
            laplace_steps_list.append(i)
            laplace_core_ent_list.append(float(core_ent))
            laplace_h0_ent_list.append(float(h0_ent))
            laplace_std_list.append(float(mean_std))
            obs_var_np = np.maximum(np.asarray(obs_var_kh), 1e-6)
            obs_mean_np = np.asarray(obs_mean_kh)
            rollout_obs_std_list.append(float(np.mean(np.sqrt(obs_var_np))))
            if i + rollout_horizon < n_steps:
                gt_fut = frames_np[i + 1 : i + 1 + rollout_horizon]
                nll = 0.5 * float(np.mean(np.log(2.0 * np.pi * obs_var_np) + ((gt_fut - obs_mean_np) ** 2) / obs_var_np))
                r_mse = float(np.mean((gt_fut - obs_mean_np) ** 2))
            else:
                nll = float("nan")
                r_mse = float("nan")
            rollout_nll_list.append(nll)
            rollout_mse_list.append(r_mse)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        gt = frames_np[i]
        yp = np.asarray(info["y_hat_combined"])
        ya = np.asarray(info["y_hat_after"])

        m_tier1[i] = float(info["tier1_mse"])
        m_tier2[i] = float(info["tier2_mse"])
        m_tier3[i] = float(info["tier3_mse"])
        m_comb[i] = float(info["combined_mse"])
        m_post[i] = float(np.mean((ya - gt) ** 2))
        m_pers[i] = float(np.mean((gt - frames_np[max(0, i - 1)]) ** 2))
        m_ebef[i] = float(info["energy_before"])
        m_eaft[i] = float(info["energy_after"])
        m_tier[i] = int(info["active_tier"])
        m_hit[i] = bool(info["tier3_hit"])
        m_conf[i] = float(info["tier3_confidence"])
        m_slots[i] = int(jnp.sum(hier.wmcahn.valid))
        m_gate[i] = float(info["max_gate"])
        m_ms[i] = float(dt_ms)

        # Per-object pixel breakdown (boxes=1.0, sweep=0.67, occluders=0.33, bg<=0.1)
        box_m = gt > 0.8
        swp_m = (gt > 0.5) & (gt <= 0.8)
        occ_m = (gt > 0.1) & (gt <= 0.5)
        bg_m = gt <= 0.1
        m_box_prior[i] = _masked_mse(yp, gt, box_m)
        m_box_post[i] = _masked_mse(ya, gt, box_m)
        m_sweep_prior[i] = _masked_mse(yp, gt, swp_m)
        m_occ_prior[i] = _masked_mse(yp, gt, occ_m)

        # Pillar 1 precision & expected ambiguity breakdown (broadcast supports scalar & unit)
        prec_map = np.broadcast_to(np.asarray(info["obs_precision"]), gt.shape)
        m_obs_ambig[i] = float(info["obs_expected_ambiguity"])
        m_prec_mean[i] = float(np.mean(prec_map))
        m_prec_box[i] = float(np.mean(prec_map[box_m])) if np.any(box_m) else float("nan")
        m_prec_bg[i] = float(np.mean(prec_map[bg_m])) if np.any(bg_m) else float("nan")
        m_prec_occ[i] = float(np.mean(prec_map[occ_m])) if np.any(occ_m) else float("nan")

        for h in horizons:
            if i >= h:
                pred_h = np.asarray(info["forecasts"][h]["obs"])
                fut_mses[h][i] = float(np.mean((gt - pred_h) ** 2))
                fut_pers[h][i] = float(np.mean((gt - frames_np[i - h]) ** 2))

        if pred_recorder is not None:
            pred_recorder.append(
                y=gt,
                prior_pred=yp,
                posterior_pred=ya,
                inference_steps_made=eff_infer_steps,
                frame_number=i,
            )
        elif horizon_recorders is not None:
            horizon_recorders.append(
                frame_number=i,
                y=gt,
                forecasts=info["forecasts"],
                posterior=ya,
            )

        # Periodic W-MCAHN observation-anchor refresh to prevent representational drift
        if enable_wmcahn and refresh_interval > 0 and i > 0 and (i % refresh_interval == 0):
            hier = refresh_memory_hierarchy(
                model, hier, system.latent_nodes, system.hier_config,
                activity_optim=system.activity_optim, n_infer_steps=eff_infer_steps,
            )

        if log_interval > 0 and (i % log_interval == 0 or i == n_steps - 1):
            w = slice(0, 1) if i == 0 else slice(max(1, i - 199), i + 1)
            msg = (
                f"  step {i:4d}/{n_steps} | comb={np.mean(m_comb[w]):.5f} "
                f"(T1={np.mean(m_tier1[w]):.5f}, pers={np.mean(m_pers[w]):.5f}) | "
                f"box={_nanmean_safe(m_box_prior[w]):.3f}/{_nanmean_safe(m_box_post[w]):.4f} | "
                f"hits={int(np.sum(m_hit[w]))}/{len(m_hit[w])} slots={m_slots[i]} | "
                f"VFE {m_ebef[i]:.1f}->{m_eaft[i]:.1f} | {dt_ms:.1f}ms"
            )
            if enable_precision_modulator:
                msg += f" | amb={np.mean(m_obs_ambig[w]):.1f} p(b/bg/o)={_nanmean_safe(m_prec_box[w]):.2f}/{_nanmean_safe(m_prec_bg[w]):.2f}/{_nanmean_safe(m_prec_occ[w]):.2f}"
            if enable_bayesian_head and i >= 1:
                msg += f" | pIG={_nanmean_safe(m_param_ig[w]):.2f}"
            for h in horizons:
                if i >= h:
                    hw = slice(max(h, i - 199), i + 1)
                    msg += f" | t+{h}={np.mean(fut_mses[h][hw]):.5f} (p={np.mean(fut_pers[h][hw]):.5f})"
            print(msg)

        if checkpoint_interval > 0 and ((i > 0 and i % checkpoint_interval == 0) or i == n_steps - 1):
            save_hierarchy_checkpoint(
                model,
                hier,
                system.latent_nodes,
                system.hier_config,
                root=ckpt_root,
                opt_state=opt_state,
                metadata={**system.metadata, "run_name": run_name, "last_frame_processed": i},
            )
        if pred_recorder is not None and ((checkpoint_interval > 0 and i % checkpoint_interval == 0) or i == n_steps - 1):
            pred_recorder.flush()
        if horizon_recorders is not None and ((checkpoint_interval > 0 and i % checkpoint_interval == 0) or i == n_steps - 1):
            horizon_recorders.flush()

    m_laplace_steps = np.asarray(laplace_steps_list, dtype=np.int32)
    m_laplace_core_ent = np.asarray(laplace_core_ent_list, dtype=np.float32)
    m_laplace_h0_ent = np.asarray(laplace_h0_ent_list, dtype=np.float32)
    m_laplace_std = np.asarray(laplace_std_list, dtype=np.float32)
    m_rollout_obs_std = np.asarray(rollout_obs_std_list, dtype=np.float32)
    m_rollout_nll = np.asarray(rollout_nll_list, dtype=np.float32)
    m_rollout_mse = np.asarray(rollout_mse_list, dtype=np.float32)

    elapsed = time.perf_counter() - t_start
    valid_slice = slice(1, n_steps) if n_steps > 1 else slice(0, n_steps)
    q = max(1, (n_steps - 1) // 4)
    tail_n = min(500, max(1, n_steps - 1))

    t_arr = m_tier[valid_slice]
    total_valid = max(1, len(t_arr))
    summary: Dict[str, Any] = {
        "run_name": run_name,
        "n_steps": n_steps,
        "seed": seed,
        "param_count": param_count,
        "elapsed_sec": float(elapsed),
        "ms_per_frame_avg": float((elapsed / max(1, n_steps)) * 1000.0),
        "ms_per_frame_steady": float(np.mean(m_ms[min(2, n_steps - 1):])),
        "fps": float(n_steps / max(elapsed, 1e-6)),
        "mean_mse": float(np.mean(m_comb[valid_slice])),
        "mean_post_mse": float(np.mean(m_post[valid_slice])),
        "mean_tier1_mse": float(np.mean(m_tier1[valid_slice])),
        "mean_tier2_mse": float(np.mean(m_tier2[valid_slice])),
        "mean_persistence_mse": float(np.mean(m_pers[valid_slice])),
        "q1_mse": float(np.mean(m_comb[1 : 1 + q])),
        "q2_mse": float(np.mean(m_comb[1 + q : 1 + 2 * q])),
        "q3_mse": float(np.mean(m_comb[1 + 2 * q : 1 + 3 * q])),
        "q4_mse": float(np.mean(m_comb[1 + 3 * q :])),
        "q4_persistence_mse": float(np.mean(m_pers[1 + 3 * q :])),
        "final500_mse": float(np.mean(m_comb[-tail_n:])),
        "final500_post_mse": float(np.mean(m_post[-tail_n:])),
        "final500_box_prior_mse": _nanmean_safe(m_box_prior[-tail_n:]),
        "final500_box_post_mse": _nanmean_safe(m_box_post[-tail_n:]),
        "final500_sweep_prior_mse": _nanmean_safe(m_sweep_prior[-tail_n:]),
        "final500_occ_prior_mse": _nanmean_safe(m_occ_prior[-tail_n:]),
        "final500_tier1_mse": float(np.mean(m_tier1[-tail_n:])),
        "final500_persistence_mse": float(np.mean(m_pers[-tail_n:])),
        "final500_vfe_before": float(np.mean(m_ebef[-tail_n:])),
        "final500_vfe_after": float(np.mean(m_eaft[-tail_n:])),
        "tier1_frac": float(np.sum(t_arr == 0) / total_valid),
        "tier2_frac": float(np.sum(t_arr == 1) / total_valid),
        "tier3_frac": float(np.sum(t_arr == 2) / total_valid),
        "wmcahn_hit_rate": float(np.mean(m_hit[valid_slice])),
        "wmcahn_final_slots": int(m_slots[-1]) if n_steps else 0,
        "mean_gate": float(np.mean(m_gate[valid_slice])),
        "future_horizons": list(horizons),
        "future_summary": {
            str(h): {
                "mean_mse": float(np.mean(fut_mses[h][h:])) if n_steps > h else 0.0,
                "q4_mse": float(np.mean(fut_mses[h][max(h, 1 + 3 * q):])) if n_steps > h else 0.0,
                "final500_mse": float(np.mean(fut_mses[h][max(h, n_steps - tail_n):])) if n_steps > h else 0.0,
                "final500_persistence_mse": float(np.mean(fut_pers[h][max(h, n_steps - tail_n):])) if n_steps > h else 0.0,
            }
            for h in horizons
        },
        "uncertainty_summary": {
            "obs_expected_ambiguity_final500": float(np.mean(m_obs_ambig[-tail_n:])),
            "obs_precision_mean_final500": float(np.mean(m_prec_mean[-tail_n:])),
            "obs_precision_box_final500": _nanmean_safe(m_prec_box[-tail_n:]),
            "obs_precision_bg_final500": _nanmean_safe(m_prec_bg[-tail_n:]),
            "obs_precision_occ_final500": _nanmean_safe(m_prec_occ[-tail_n:]),
            "param_ig_mean": _nanmean_safe(m_param_ig[valid_slice]),
            "param_ig_final500": _nanmean_safe(m_param_ig[-tail_n:]),
            "epi_ratio_final500": _nanmean_safe(m_epi_ratio[-tail_n:]),
            "epi_write_rate": float(np.mean(m_epi_write[valid_slice])) if enable_bayesian_head else float("nan"),
            "epi_var_final500": _nanmean_safe(m_epi_var[-tail_n:]),
            "alea_var_final500": _nanmean_safe(m_alea_var[-tail_n:]),
            "laplace_n_evals": int(m_laplace_steps.size),
            "laplace_core_entropy_final": float(m_laplace_core_ent[-1]) if m_laplace_core_ent.size else float("nan"),
            "laplace_h0_entropy_final": float(m_laplace_h0_ent[-1]) if m_laplace_h0_ent.size else float("nan"),
            "laplace_state_std_final": float(m_laplace_std[-1]) if m_laplace_std.size else float("nan"),
            "rollout_obs_std_final": float(m_rollout_obs_std[-1]) if m_rollout_obs_std.size else float("nan"),
            "rollout_nll_mean": _nanmean_safe(m_rollout_nll),
            "rollout_mse_mean": _nanmean_safe(m_rollout_mse),
        },
        "config_toggles": {
            "architecture": "dense",
            "num_hidden": int(num_hidden),
            "hidden_width": int(hidden_width),
            "width_profile": width_profile,
            "n_infer_steps": int(eff_infer_steps),
            "fast_bottom_layers": eff_fast_bottom,
            "leaky_top_layers": leaky_top_layers,
            "highway_every": eff_highway_every,
            "skip_span": eff_skip_span,
            "orthogonal_penalty": orthogonal_penalty,
            "bidirectional": bidirectional,
            "bu_precision": bu_precision,
            "enable_dpc_modulator": enable_dpc_modulator,
            "mod_mode": mod_mode,
            "dynamics_mode": dynamics_mode,
            "enable_titans_hope": enable_titans_hope,
            "enable_wmcahn": enable_wmcahn,
            "enable_precision_modulator": enable_precision_modulator,
            "precision_mod_kind": precision_mod_kind if enable_precision_modulator else None,
            "precision_granularity": precision_granularity if enable_precision_modulator else None,
            "enable_bayesian_head": enable_bayesian_head,
            "enable_laplace_uncertainty": enable_laplace_uncertainty,
            "future_horizons": list(horizons),
        },
        "metadata": system.metadata,
    }

    npz_payload: Dict[str, Any] = {
        "tier1_mse": m_tier1,
        "tier2_mse": m_tier2,
        "tier3_mse": m_tier3,
        "combined_mse": m_comb,
        "post_mse": m_post,
        "box_prior_mse": m_box_prior,
        "box_post_mse": m_box_post,
        "sweep_prior_mse": m_sweep_prior,
        "occ_prior_mse": m_occ_prior,
        "persistence_mse": m_pers,
        "energy_before": m_ebef,
        "energy_after": m_eaft,
        "active_tier": m_tier,
        "tier3_hit": m_hit,
        "tier3_confidence": m_conf,
        "tier3_slots": m_slots,
        "max_gate": m_gate,
        "step_ms": m_ms,
        "obs_expected_ambiguity": m_obs_ambig,
        "obs_precision_mean": m_prec_mean,
        "obs_precision_box": m_prec_box,
        "obs_precision_bg": m_prec_bg,
        "obs_precision_occ": m_prec_occ,
        "param_ig": m_param_ig,
        "epi_ratio": m_epi_ratio,
        "epi_write": m_epi_write,
        "epi_var": m_epi_var,
        "alea_var": m_alea_var,
        "laplace_steps": m_laplace_steps,
        "laplace_core_entropy": m_laplace_core_ent,
        "laplace_h0_entropy": m_laplace_h0_ent,
        "laplace_state_std": m_laplace_std,
        "rollout_obs_std": m_rollout_obs_std,
        "rollout_nll": m_rollout_nll,
        "rollout_mse": m_rollout_mse,
    }
    for h in horizons:
        npz_payload[f"future_{h}_mse"] = fut_mses[h]
        npz_payload[f"future_{h}_persistence_mse"] = fut_pers[h]

    np.savez_compressed(log_dir / "metrics.npz", **npz_payload)
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[{run_name}] DONE in {elapsed:.1f}s ({summary['fps']:.2f} FPS) | "
        f"final500={summary['final500_mse']:.5f} (pers={summary['final500_persistence_mse']:.5f}) | "
        f"box={summary['final500_box_prior_mse']:.3f}/{summary['final500_box_post_mse']:.4f}"
    )

    if save_visuals:
        print(f"[{run_name}] Replaying visual predictions -> {vis_dir}")
        if horizons:
            replay_all_horizons(
                raw_root=str(vis_raw_dir),
                out_root=str(vis_dir),
                horizons=horizons,
                output_shape=(ENV_HEIGHT, ENV_WIDTH),
                total_frames=n_steps,
                save_separate=False,
                make_videos=save_videos,
            )
        else:
            replay_recordings(
                recordings_dir=str(vis_raw_dir),
                output_shape=(ENV_HEIGHT, ENV_WIDTH),
                output_dir=str(vis_dir),
                total_frames=n_steps,
                save_separate=False,
            )
            if save_videos:
                compile_videos_from_frames(output_dir=str(vis_dir))

    return summary
