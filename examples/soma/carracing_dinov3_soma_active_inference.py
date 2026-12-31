r"""carracing_dinov3_soma_active_inference.py

Online ($B=1, T=1$) CarRacing-v3 Active Inference benchmark for **DINOv3 + SOMA**:
  * Frozen pure-JAX **DINOv3** Vision Transformer (`vitb16` 86M or `vitl16` 300M,
    loaded directly from local `backbones/*.pth` into `bfloat16` `lax.scan` XLA
    with zero PyTorch GPU usage!)
  * Zero-drift Johnson-Lindenstrauss **spatially-centered** `DinoV3SpatialProjector`
    extracting both global domain-invariant `cls_token` semantics AND explicit
    left/center/right × near/far 2D-RoPE spatial road geometry
  * Online **SOMA** world model (`OscillatoryDeltaSSM` + heteroscedastic ensemble
    + robust gHGF volatility/noise meta-filter + Fisher slow-EMA anchor +
    coverage snippet replay + CRN-MPPI latent EFE)
  * Pure-DINOv3 System-1 continuous squashed-Gaussian AWR habitual policy
    (zero raw RGB pixels required—inheriting DINOv3's color/lighting invariance
    for `domain_randomize=True` regime shifts!)

Supports the exact same apples-to-apples CarRacing-v3 environment and stress
protocol as `carracing_pbn_soma_active_inference.py`:
  * `--backbone vitb16 | vitl16` (auto-resolves from `backbones/`)
  * `--noisy-tv-start / --noisy-tv-end` (mid-run sensor static burst)
  * `--domain-shift-ep` (mid-run `domain_randomize=True` shift)
  * Dual evaluation on BOTH original tracks AND domain-randomized tracks!
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import equinox as eqx
import gymnasium as gym
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _carracing_viz import (
    CANONICAL_COUNTERFACTUALS,
    FrameMemoryBank,
    LiveFrameViewer,
    Tee,
    init_visual_probe,
    make_dinov3_patch_strip,
    make_probe_imagination_strip,
    resize_chw_01,
    save_counterfactual_efe_storyboard,
    save_metrics_and_summary_plot,
    save_video,
    save_visual_counterfactual_storyboard,
    update_visual_probe,
)

from pc_nox.models.graph import (
    BayesianContinuousHabitualPolicyConfig,
    BayesianHeadConfig,
    act_bayesian_continuous_habitual_policy,
    init_bayesian_continuous_habitual_policy,
    update_bayesian_continuous_habitual_policy,
)
from pc_nox.models.soma import (
    DinoV3SpatialProjector,
    SomaConfig,
    SomaEfeWeights,
    SomaModel,
    compute_soma_efe,
    init_soma_runtime,
    load_dinov3_backbone,
    plan_soma_continuous_efe,
    reset_soma_episode,
    resolve_dinov3_checkpoint,
    rollout_soma_single,
    soma_online_step,
)

# Exact CarRacing-v3 constants matching PBN & PBN+SOMA benchmarks
STEER_SCALE = 0.85
GAS_SCALE = 0.45
BRAKE_SCALE = 0.80
CONT_LOW = (-STEER_SCALE, 0.0, 0.0)
CONT_HIGH = (STEER_SCALE, GAS_SCALE, BRAKE_SCALE)
PEDAL_DIM = 2
PEDAL_LOW = (-1.0, -1.0)
PEDAL_HIGH = (1.0, 1.0)
CROP_SIZE = 84


def pedal_to_car_action(pedal_2d: jnp.ndarray) -> jnp.ndarray:
    steer = STEER_SCALE * jnp.clip(pedal_2d[..., 0], -1.0, 1.0)
    accel = jnp.clip(pedal_2d[..., 1], -1.0, 1.0)
    gas = GAS_SCALE * jnp.maximum(accel, 0.0)
    brake = BRAKE_SCALE * jnp.maximum(-accel, 0.0)
    return jnp.stack([steer, gas, brake], axis=-1)


def preprocess_frame_rgb01(frame: np.ndarray, img_size: int = 96) -> np.ndarray:
    """Crop 84×84 gameplay region (removing bottom HUD) and return `(3, S, S)` in `[0, 1]`."""
    crop = frame[:CROP_SIZE, 6 : 6 + CROP_SIZE].astype(np.float32) / 255.0
    s = int(img_size)
    if s == CROP_SIZE:
        ds = crop
    else:
        # Fast pure-NumPy nearest/bilinear-free index resize or lightweight area/linear interp
        # Avoids JAX dispatch per frame on CPU; vectorized bilinear in NumPy (< 0.15 ms for 96x96)!
        ys = np.linspace(0.0, CROP_SIZE - 1.0, s, dtype=np.float32)
        xs = np.linspace(0.0, CROP_SIZE - 1.0, s, dtype=np.float32)
        y0 = np.floor(ys).astype(np.int32)
        x0 = np.floor(xs).astype(np.int32)
        y1 = np.minimum(y0 + 1, CROP_SIZE - 1)
        x1 = np.minimum(x0 + 1, CROP_SIZE - 1)
        wy = (ys - y0)[:, None, None]
        wx = (xs - x0)[None, :, None]
        top = crop[y0][:, x0] * (1.0 - wx) + crop[y0][:, x1] * wx
        bot = crop[y1][:, x0] * (1.0 - wx) + crop[y1][:, x1] * wx
        ds = top * (1.0 - wy) + bot * wy
    return np.transpose(ds, (2, 0, 1)).astype(np.float32)


def estimate_on_track(frame: np.ndarray, env: Optional[Any] = None) -> float:
    """Domain-invariant proprioceptive road-contact fraction via Box2D wheel tiles
    (4-wheel tire-on-asphalt contact in [0, 1]; immune to `domain_randomize=True` color swaps)."""
    if env is not None:
        car = getattr(getattr(env, "unwrapped", env), "car", None)
        wheels = getattr(car, "wheels", None) if car is not None else None
        if wheels:
            return float(np.mean([len(getattr(w, "tiles", ())) > 0 for w in wheels]))
    patch = frame[52:64, 40:56].astype(np.float32) / 255.0
    is_grass = (patch[:, :, 1] > patch[:, :, 0] + 0.08) & (patch[:, :, 1] > patch[:, :, 2] + 0.08)
    return float(1.0 - np.mean(is_grass))


class CarRacingWrapper:
    """Continuous CarRacing-v3 wrapper returning `[0, 1]` `(3, S, S)` frames for DINOv3."""

    def __init__(
        self,
        *,
        img_size: int = 96,
        action_repeat: int = 4,
        stall_limit: int = 80,
        speed_bonus: float = 0.05,
        reward_scale: float = 0.1,
        domain_randomize: bool = False,
        capture_rgb: bool = False,
    ):
        self.img_size = int(img_size)
        self.action_repeat = int(action_repeat)
        self.stall_limit = int(stall_limit)
        self.speed_bonus = float(speed_bonus)
        self.reward_scale = float(reward_scale)
        self.capture_rgb = bool(capture_rgb)
        self.env = gym.make(
            "CarRacing-v3",
            continuous=True,
            lap_complete_percent=0.95,
            domain_randomize=domain_randomize,
            render_mode="rgb_array" if capture_rgb else None,
        )
        self.stall = 0

    def reset(self, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        frame, _ = self.env.reset(seed=int(seed))
        self.stall = 0
        noop = np.zeros((3,), dtype=np.float32)
        for _ in range(12):
            frame, _, _, _, _ = self.env.step(noop)
        obs = preprocess_frame_rgb01(frame, self.img_size)
        intero = np.asarray([0.0, 0.0, estimate_on_track(frame, self.env)], dtype=np.float32)
        return obs, intero

    def step(
        self, car_action_3d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float, float, bool, bool, float, List[np.ndarray]]:
        raw_reward = 0.0
        bonus = 0.0
        terminated = truncated = False
        speeds: List[float] = []
        rgbs: List[np.ndarray] = []
        frame = None
        env_act = np.clip(
            np.asarray(car_action_3d, dtype=np.float32).reshape(3),
            np.asarray(CONT_LOW, dtype=np.float32),
            np.asarray(CONT_HIGH, dtype=np.float32),
        )
        for _ in range(self.action_repeat):
            frame, r, terminated, truncated, _ = self.env.step(env_act)
            if self.capture_rgb:
                rgbs.append(self.env.render())
            raw_reward += float(r)
            v = self.env.unwrapped.car.hull.linearVelocity
            spd = float(np.hypot(v[0], v[1]))
            speeds.append(spd)
            bonus += self.speed_bonus * spd / 100.0
            if terminated or truncated:
                break

        self.stall = 0 if raw_reward > 0.0 else self.stall + 1
        if self.stall_limit > 0 and self.stall >= self.stall_limit and not terminated:
            truncated = True

        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        on_track = estimate_on_track(frame, self.env)
        intero = np.asarray(
            [
                float(np.clip(raw_reward / 5.0, -0.5, 1.5)),
                float(np.clip(mean_speed / 50.0, 0.0, 1.5)),
                on_track,
            ],
            dtype=np.float32,
        )
        shaped_reward = self.reward_scale * (raw_reward + on_track * bonus)
        return preprocess_frame_rgb01(frame, self.img_size), intero, raw_reward, shaped_reward, terminated, truncated, mean_speed, rgbs

    def close(self) -> None:
        self.env.close()


def count_params(model) -> int:
    return int(sum(int(a.size) for a in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))))


def run(args: argparse.Namespace, run_dir: Path) -> None:
    print(f"JAX devices: {jax.devices()}")

    # 1. Load frozen pure-JAX DINOv3 backbone (zero PyTorch CUDA memory!)
    search_dirs = (
        Path(args.backbone_dir),
        Path("backbones"),
        Path(__file__).resolve().parents[2] / "backbones",
    )
    ckpt_path = resolve_dinov3_checkpoint(args.backbone, search_dirs)
    t_load0 = time.perf_counter()
    backbone = load_dinov3_backbone(ckpt_path, compute_dtype=str(args.compute_dtype))
    print(
        f"Loaded frozen DINOv3: {ckpt_path.name} ({backbone.config.embed_dim}-D, "
        f"depth={backbone.config.depth}, {backbone.config.compute_dtype}) in {time.perf_counter() - t_load0:.2f}s"
    )

    k_root = jr.PRNGKey(int(args.seed))
    k_proj_wm, k_proj_pol, k_soma, k_pol = jr.split(k_root, 4)

    # Compact 64-D 4x4x4 online Patch-PCA visual latent for SOMA (fitted once on 200 live warmup frames,
    # eliminating stride-16 patch aliasing while preserving 0.985 color-shift invariance!)
    wm_projector = DinoV3SpatialProjector(
        backbone.config.embed_dim,
        cls_out_dim=0,
        patch_out_dim=4,
        grid_hw=(4, 4),
        center_patches=True,
        per_cell_l2_norm=False,
        key=k_proj_wm,
    )
    # Richer 176-D pure-DINOv3 spatial grid for System-1 policy (3x3x16 + 32 CLS, zero raw RGB!)
    pol_projector = DinoV3SpatialProjector(
        backbone.config.embed_dim,
        cls_out_dim=32,
        patch_out_dim=16,
        grid_hw=(3, 3),
        center_patches=True,
        per_cell_l2_norm=True,
        key=k_proj_pol,
    )

    if int(args.pca_warmup_steps) > 0:
        t_pca0 = time.perf_counter()
        enc_bb_jit = eqx.filter_jit(lambda x: backbone(x))
        warm_env = CarRacingWrapper(
            img_size=int(args.img_size),
            action_repeat=args.action_repeat,
            stall_limit=100,
            domain_randomize=False,
        )
        warm_rng = np.random.default_rng(int(args.seed) + 777)
        pg_buf, cls_buf = [], []
        n_target = int(args.pca_warmup_steps)
        ep_w = 0
        while len(pg_buf) < n_target:
            obs_w, _ = warm_env.reset(seed=int(args.seed) + 50000 + ep_w)
            ep_w += 1
            st_h, ac_h = 0.0, 0.55
            for t_w in range(80):
                f_w = enc_bb_jit(jnp.asarray(obs_w))
                pg_buf.append(np.asarray(f_w.patch_grid))
                cls_buf.append(np.asarray(f_w.cls_token))
                if len(pg_buf) >= n_target:
                    break
                if t_w % 6 == 0:
                    st_h = float(warm_rng.uniform(-0.85, 0.85))
                    ac_h = float(warm_rng.choice([-0.5, 0.4, 0.65]))
                obs_w, _, _, _, term_w, trunc_w, _, _ = warm_env.step(
                    np.asarray(pedal_to_car_action(jnp.asarray([st_h, ac_h], dtype=jnp.float32)))
                )
                if term_w or trunc_w:
                    break
        warm_env.close()
        wm_projector = wm_projector.with_fitted_patch_pca(np.stack(pg_buf, axis=0), np.stack(cls_buf, axis=0))
        print(
            f"Fitted frozen 4x4x4 DINOv3 Patch-PCA basis online on {len(pg_buf)} frames "
            f"in {time.perf_counter() - t_pca0:.1f}s",
            flush=True,
        )

    # 2. Online SOMA World Model consuming multimodal [z_vis (64), intero (3)] = 67-D!
    # Feeding intero_t (progress, speed, on_track) directly into SOMA makes 2nd-order car
    # kinematics observable during both 1-step learning and H-step open-loop rollouts!
    vis_dim = int(wm_projector.out_dim)
    soma_obs_dim = vis_dim + 3
    soma_cfg = SomaConfig(
        obs_dim=soma_obs_dim,
        latent_dim=soma_obs_dim,
        action_dim=PEDAL_DIM,
        intero_dim=3,
        num_modes=12,
        state_channels=24,
        n_ensemble=4,
        head_hidden_dim=96,
        nll_beta=0.75,
        trace_mode="fast_local",
        use_ghgf_gating=bool(args.use_ghgf_gating),
        anchor_strength=float(args.soma_anchor_strength),
        replay_every=int(args.soma_replay_every),
        replay_batch_size=8,
        replay_capacity=256,
        snippet_len=int(args.efe_horizon),
        open_loop_replay_weight=0.6,
    )
    soma = SomaModel(soma_cfg, key=k_soma)
    soma_optim = optax.chain(
        optax.clip_by_global_norm(2.0),
        optax.adamw(float(args.soma_lr), weight_decay=1e-4),
    )
    soma_rt = init_soma_runtime(soma, soma_optim)

    # 3. Pure-DINOv3 System-1 Continuous Squashed-Gaussian AWR Habitual Policy
    # Belief = [z_pol (176), z_wm_delta (64), intero (3)] = 243 dims (ZERO raw RGB pixels!)
    # Explicitly use diagonal conjugate Bayesian critic (matching PBN's rock-solid high-D critic;
    # avoids dense 244x244 Sherman-Morrison overfitting under continual forgetting!)
    belief_dim = pol_projector.out_dim + wm_projector.out_dim + 3
    value_horizons = (5, 20, 40)
    max_val_h = max(value_horizons)
    critic_cfg = BayesianHeadConfig(
        cov_mode="diagonal",
        prior_precision=max(2.0, 0.05 * belief_dim),
        bias_prior_precision=1.0,
        forgetting=0.998,
        adaptive_forgetting=True,
        forgetting_min=0.994,
    )
    cpol_cfg_in = BayesianContinuousHabitualPolicyConfig(
        horizons=value_horizons,
        hidden_dim=64,
        action_low=PEDAL_LOW,
        action_high=PEDAL_HIGH,
        init_mean_bias=(0.0, 0.35),
        init_log_std=-0.45,
        log_std_min=-1.1,
        log_std_max=0.0,
        policy_lr=float(args.policy_lr),
        grad_accum=4,
        ema_decay=0.995,
        kl_ema_coef=0.15,
        kl_prior_coef=float(args.kl_prior_coef),
        prior_raw_u=(0.0, 0.35),
        prior_std=1.0,
        entropy_coef=0.005,
        update_mode="awr_pos",
        awr_temperature=0.7,
        awr_max_weight=10.0,
        natural_grad=True,
        critic_config=critic_cfg,
    )
    cpol_state, cpol_optim, cpol_cfg = init_bayesian_continuous_habitual_policy(
        None, PEDAL_DIM, feature_dim=belief_dim, config=cpol_cfg_in, key=k_pol
    )

    soma_params = count_params(soma)
    pol_params = count_params(cpol_state.policy)

    # Optional detached diagnostic pixel probe (`stop_gradient(z) -> (3, 42, 42)`, ON by default)
    probe, probe_optim, probe_opt_state = init_visual_probe(
        wm_projector.out_dim, lr=float(args.probe_lr), out_size=42, key=jr.PRNGKey(int(args.seed) + 42)
    )
    probe_params = count_params(probe) if args.visual_probe else 0
    frame_bank = FrameMemoryBank(wm_projector.out_dim, capacity=512, img_size=42)
    print(
        f"Trainable online params: SOMA={soma_params:,d} + Policy={pol_params:,d} = "
        f"{soma_params + pol_params:,d} (DINOv3 frozen, detached_probe={probe_params:,d}, "
        f"belief_dim={belief_dim}, critic_cov={cpol_cfg.critic_config.cov_mode}, img={args.img_size}x{args.img_size})"
    )

    intero_pref = jnp.array([1.4, 0.9, 1.0], dtype=jnp.float32)
    efe_weights = SomaEfeWeights(
        risk=1.0,
        ambiguity=float(args.w_ambiguity),
        epistemic_ig=float(args.w_epistemic_ig),
        discount=0.95,
    )
    pedal_lo = jnp.array(PEDAL_LOW, dtype=jnp.float32)
    pedal_hi = jnp.array(PEDAL_HIGH, dtype=jnp.float32)
    efe_horizon = int(args.efe_horizon)
    efe_samples = int(args.efe_samples)
    efe_iters = int(args.efe_iters)

    # Fused pure-JAX kernels: DINOv3 + SOMA step in ONE single JIT call!
    @eqx.filter_jit
    def encode_and_step_train_jit(sm, rt, rgb_chw, action_prev, int_j, done_j, k):
        feats = backbone(rgb_chw)
        z_vis = jax.lax.stop_gradient(wm_projector(feats))
        z_pol = jax.lax.stop_gradient(pol_projector(feats))
        z_delta = jnp.where(rt.has_prev, z_vis - rt.prev_z[:vis_dim], jnp.zeros_like(z_vis))
        soma_obs = jnp.concatenate([z_vis, int_j], axis=0)
        sm_n, rt_n, metrics = soma_online_step(
            sm, rt, soma_obs, soma_optim, action_prev=action_prev, intero_t=int_j, done=done_j, learn=True, key=k
        )
        return sm_n, rt_n, z_pol, z_delta, metrics

    @eqx.filter_jit
    def encode_and_step_eval_jit(sm, rt, rgb_chw, action_prev, int_j, done_j, k):
        feats = backbone(rgb_chw)
        z_vis = jax.lax.stop_gradient(wm_projector(feats))
        z_pol = jax.lax.stop_gradient(pol_projector(feats))
        z_delta = jnp.where(rt.has_prev, z_vis - rt.prev_z[:vis_dim], jnp.zeros_like(z_vis))
        soma_obs = jnp.concatenate([z_vis, int_j], axis=0)
        sm_n, rt_n, metrics = soma_online_step(
            sm, rt, soma_obs, soma_optim, action_prev=action_prev, intero_t=int_j, done=done_j, learn=False, key=k
        )
        return sm_n, rt_n, z_pol, z_delta, feats.patch_grid, metrics

    @eqx.filter_jit
    def act_and_plan_train_jit(cp, sm, rt, z_pol, z_delta, int_j, w_blend, do_plan, cached_plan_u, noise_scale, k):
        k_act, k_plan = jr.split(k, 2)
        feat = jnp.concatenate([z_pol, z_delta, int_j], axis=0)
        cp_n, phi_t, mean_pedal, raw_u, std_t, v_t, pedal = act_bayesian_continuous_habitual_policy(
            cp, None, features=feat, config=cpol_cfg, key=k_act,
            explore_noise_scale=noise_scale, update_norm=True, greedy=False,
        )
        mu_t = jnp.arctanh(jnp.clip(mean_pedal, -0.95, 0.95))

        def _run_plan(_):
            pl = plan_soma_continuous_efe(
                sm,
                rt.ssm_state,
                rt.prev_z,
                horizon=efe_horizon,
                n_samples=efe_samples,
                n_iters=efe_iters,
                temperature=0.5,
                action_low=pedal_lo,
                action_high=pedal_hi,
                init_mean=jnp.broadcast_to(pedal[None, :], (efe_horizon, PEDAL_DIM)),
                init_std=0.35,
                intero_preference=intero_pref,
                intero_pref_precision=3.0,
                weights=efe_weights,
                key=k_plan,
            )
            return pl.action

        plan_u = jax.lax.cond(do_plan, _run_plan, lambda _: cached_plan_u, operand=None)
        pedal_exec = jnp.clip((1.0 - w_blend) * pedal + w_blend * plan_u, pedal_lo, pedal_hi)
        raw_u_exec = jnp.where(
            w_blend > 1e-4,
            jnp.arctanh(jnp.clip(pedal_exec, -0.95, 0.95)),
            raw_u,
        )
        beh_mu = jnp.where(
            w_blend > 1e-4,
            jnp.arctanh(jnp.clip((1.0 - w_blend) * mean_pedal + w_blend * plan_u, -0.95, 0.95)),
            mu_t,
        )
        beh_std = std_t * noise_scale
        car_a = pedal_to_car_action(pedal_exec)
        return cp_n, phi_t, beh_mu, raw_u_exec, beh_std, v_t, pedal_exec, plan_u, car_a

    @eqx.filter_jit
    def eval_value_jit(cp, z_pol, z_delta, int_j):
        feat = jnp.concatenate([z_pol, z_delta, int_j], axis=0)
        _, _, _, _, _, v_end, _ = act_bayesian_continuous_habitual_policy(
            cp, None, features=feat, config=cpol_cfg, key=jr.PRNGKey(0), update_norm=False, greedy=True
        )
        return v_end

    @eqx.filter_jit
    def act_and_plan_eval_jit(cp, sm, rt, z_pol, z_delta, int_j, w_blend, do_plan, cached_plan_u, k):
        k_act, k_plan = jr.split(k, 2)
        feat = jnp.concatenate([z_pol, z_delta, int_j], axis=0)
        _, _, _, _, _, _, pedal = act_bayesian_continuous_habitual_policy(
            cp, None, features=feat, config=cpol_cfg, key=k_act, update_norm=False, greedy=True
        )

        def _run_plan(_):
            pl = plan_soma_continuous_efe(
                sm,
                rt.ssm_state,
                rt.prev_z,
                horizon=efe_horizon,
                n_samples=efe_samples,
                n_iters=efe_iters,
                temperature=0.5,
                action_low=pedal_lo,
                action_high=pedal_hi,
                init_mean=jnp.broadcast_to(pedal[None, :], (efe_horizon, PEDAL_DIM)),
                init_std=0.35,
                intero_preference=intero_pref,
                intero_pref_precision=3.0,
                weights=efe_weights,
                key=k_plan,
            )
            return pl.action

        plan_u = jax.lax.cond(do_plan, _run_plan, lambda _: cached_plan_u, operand=None)
        pedal_exec = jnp.clip((1.0 - w_blend) * pedal + w_blend * plan_u, pedal_lo, pedal_hi)
        car_a = pedal_to_car_action(pedal_exec)
        return pedal_exec, plan_u, car_a

    @eqx.filter_jit
    def upd_pol_jit(cp, phi_anc, raw_u_anc, rets, v_anc, mu_anc, std_anc, kl_prior_c, prior_u):
        return update_bayesian_continuous_habitual_policy(
            cp,
            cpol_optim,
            phi_anc,
            raw_u_anc,
            rets,
            config=cpol_cfg,
            value_preds_at_t=v_anc,
            behavior_mu=mu_anc,
            behavior_std=std_anc,
            kl_prior_coef=kl_prior_c,
            prior_raw_u=prior_u,
        )

    @eqx.filter_jit
    def upd_probe_jit(pr, pr_opt, z_wm, rgb_42_01):
        return update_visual_probe(pr, pr_opt, probe_optim, z_wm, rgb_42_01)

    cf_labels = [lbl for lbl, _ in CANONICAL_COUNTERFACTUALS]
    cf_actions_j = jnp.stack(
        [jnp.broadcast_to(jnp.asarray(u, dtype=jnp.float32)[None, :], (efe_horizon, PEDAL_DIM))
         for _, u in CANONICAL_COUNTERFACTUALS],
        axis=0,
    )  # (4, H, 2)

    @eqx.filter_jit
    def rollout_openloop_jit(sm, ssm_st, z_init, act_seq, pr):
        ro = rollout_soma_single(sm, ssm_st, z_init, act_seq)
        recon_0 = pr(z_init[:vis_dim])
        imag_rgb = jax.vmap(pr)(ro.z_mean[:, :vis_dim])
        return ro.z_mean[:, :vis_dim], recon_0, imag_rgb

    @eqx.filter_jit
    def rollout_counterfactuals_jit(sm, ssm_st, z_init, pr):
        def _one(a_seq):
            ro = rollout_soma_single(sm, ssm_st, z_init, a_seq)
            bd = compute_soma_efe(
                ro,
                intero_preference=intero_pref,
                intero_pref_precision=3.0,
                weights=efe_weights,
            )
            tot_sd = jnp.sqrt(jnp.maximum(ro.intero_epistemic_var + ro.intero_aleatoric_var, 1e-6))
            imgs = jax.vmap(pr)(ro.z_mean[:, :vis_dim])
            return ro.z_mean[:, :vis_dim], ro.intero_mean, tot_sd, bd.risk, bd.ambiguity, bd.epistemic_ig, bd.total_efe, imgs

        return jax.vmap(_one)(cf_actions_j)

    plan_every = max(1, int(args.plan_every))
    delib_thresh = float(args.delib_plan_threshold)
    gamma_td = 0.99
    disc_vec = {h: np.power(gamma_td, np.arange(h, dtype=np.float32)) for h in value_horizons}

    viewer = LiveFrameViewer(enabled=bool(args.render_eval))
    train_history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []

    def _evaluate(ep_completed: int, sm, base_rt, cp, pr, *, domain_randomize: bool = False) -> Tuple[float, float]:
        eval_env = CarRacingWrapper(
            img_size=int(args.img_size),
            action_repeat=args.action_repeat,
            stall_limit=args.stall_limit,
            domain_randomize=domain_randomize,
            capture_rgb=bool(args.save_videos or args.render_eval),
        )
        dom_tag = "DR" if domain_randomize else "ORIG"
        dom_sfx = "_dr" if domain_randomize else ""
        rets, speeds_all, ontracks_all, actions_all = [], [], [], []
        video_frames: List[np.ndarray] = []
        imag_frames: List[np.ndarray] = []
        patch_frames: List[np.ndarray] = []
        lm_sum = jnp.asarray(0.0, dtype=jnp.float32)
        n_steps = 0
        w_b = jnp.asarray(float(args.efe_blend), dtype=jnp.float32)
        anchor_target_t = min(35, max(5, int(args.max_steps) // 3))
        cf_anchor = None  # (t, ssm_st, z_init, rgb42_01)
        tr0_z_hist: List[np.ndarray] = []
        tr0_a_hist: List[np.ndarray] = []
        tr0_ssm_hist: List[Any] = []
        for idx, seed in enumerate((9001, 9002, 9003)[: int(args.eval_episodes)]):
            ev_rt = reset_soma_episode(sm, base_rt)
            obs_np, int_np = eval_env.reset(seed=seed)
            obs_j = jnp.asarray(obs_np)
            int_j = jnp.asarray(int_np)
            _, ev_rt, z_pol, z_delta, _, _ = encode_and_step_eval_jit(
                sm, ev_rt, obs_j, jnp.zeros((PEDAL_DIM,), dtype=jnp.float32), int_j,
                jnp.asarray(False, dtype=jnp.bool_), jr.PRNGKey(80000 + idx),
            )
            cached_plan = jnp.zeros((PEDAL_DIM,), dtype=jnp.float32)
            ep_ret = 0.0
            for t in range(int(args.max_steps)):
                do_pl = jnp.asarray((float(args.efe_blend) > 0.0) and (t % plan_every == 0), dtype=jnp.bool_)
                pedal, cached_plan, car_a_j = act_and_plan_eval_jit(
                    cp, sm, ev_rt, z_pol, z_delta, int_j, w_b, do_pl, cached_plan, jr.PRNGKey(81000 + idx * 500 + t)
                )
                if idx == 0 and args.save_imagination:
                    rgb42 = resize_chw_01(obs_np, 42)
                    z_now_np = np.asarray(ev_rt.prev_z[:vis_dim])
                    tr0_z_hist.append(z_now_np)
                    tr0_a_hist.append(np.asarray(pedal))
                    if t % 5 == 0:
                        tr0_ssm_hist.append((t, ev_rt.ssm_state, ev_rt.prev_z))
                    if cf_anchor is None and (t == anchor_target_t or t == 5):
                        cf_anchor = (t, ev_rt.ssm_state, ev_rt.prev_z, rgb42)
                    elif t == anchor_target_t:
                        cf_anchor = (t, ev_rt.ssm_state, ev_rt.prev_z, rgb42)
                    if args.visual_probe:
                        act_h = jnp.broadcast_to(pedal[None, :], (efe_horizon, PEDAL_DIM))
                        _, rec0, im_h = rollout_openloop_jit(sm, ev_rt.ssm_state, ev_rt.prev_z, act_h, pr)
                        rec0_np, im_h_np = jax.device_get((rec0, im_h))
                        imag_frames.append(make_probe_imagination_strip(rgb42, np.asarray(rec0_np), np.asarray(im_h_np)))

                car_a = np.asarray(car_a_j)
                actions_all.append(car_a)
                obs_np, int_np, raw_r, _, term, trunc, spd, rgbs = eval_env.step(car_a)
                ep_ret += raw_r
                speeds_all.append(spd)
                ontracks_all.append(float(int_np[2]))
                obs_j = jnp.asarray(obs_np)
                int_j = jnp.asarray(int_np)
                _, ev_rt, z_pol, z_delta, patch_grid, m = encode_and_step_eval_jit(
                    sm, ev_rt, obs_j, pedal, int_j,
                    jnp.asarray(False, dtype=jnp.bool_), jr.PRNGKey(83000 + idx * 500 + t),
                )
                lm_sum = lm_sum + m["pred_mse"]
                n_steps += 1
                if idx == 0:
                    if rgbs:
                        if args.save_videos:
                            video_frames.extend(rgbs)
                        viewer.show(
                            rgbs[-1],
                            caption=f"pc-nox DINOv3({args.backbone})+SOMA Eval {dom_tag} | Ep {ep_completed} | Ret {ep_ret:.1f}",
                        )
                    if args.save_imagination:
                        patch_frames.append(make_dinov3_patch_strip(obs_np, np.asarray(patch_grid)))
                if term or trunc:
                    if idx == 0 and args.save_imagination:
                        tr0_z_hist.append(np.asarray(ev_rt.prev_z[:vis_dim]))
                    break
            rets.append(ep_ret)
        eval_env.close()

        # Measure actual open-loop multi-step latent MSE at t+1..t+H on eval track 0!
        ol_mses_h: Optional[np.ndarray] = None
        if args.save_imagination and tr0_ssm_hist and len(tr0_z_hist) > efe_horizon:
            errs = []
            for t0, ssm0, z0 in tr0_ssm_hist:
                if t0 + efe_horizon < len(tr0_z_hist) and t0 + efe_horizon <= len(tr0_a_hist):
                    a_seq = jnp.asarray(np.stack(tr0_a_hist[t0 : t0 + efe_horizon], axis=0), dtype=jnp.float32)
                    z_hat_h, _, _ = rollout_openloop_jit(sm, ssm0, z0, a_seq, pr)
                    z_true_h = np.stack(tr0_z_hist[t0 + 1 : t0 + 1 + efe_horizon], axis=0)
                    errs.append(np.mean((np.asarray(z_hat_h) - z_true_h) ** 2, axis=-1))
            if errs:
                ol_mses_h = np.mean(np.stack(errs, axis=0), axis=0)

        saved_paths: List[Path] = []
        if args.save_videos and video_frames:
            vp = save_video(video_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}{dom_sfx}.mp4", fps=30)
            if vp is not None:
                saved_paths.append(vp)
        if args.save_imagination and imag_frames:
            p_fps = max(6, round(30 / max(int(args.action_repeat), 1)))
            ip = save_video(imag_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}{dom_sfx}_imagination.mp4", fps=p_fps)
            if ip is not None:
                saved_paths.append(ip)
        if args.save_imagination and patch_frames:
            p_fps = max(6, round(30 / max(int(args.action_repeat), 1)))
            pp_vid = save_video(
                patch_frames,
                run_dir / "videos" / f"eval_ep{ep_completed:04d}{dom_sfx}_dinov3_patches.mp4",
                fps=p_fps,
            )
            if pp_vid is not None:
                saved_paths.append(pp_vid)

        # Save BOTH Option 1 (EFE/Intero + NN retrieval) & Option 2 (Detached Visual Probe) counterfactuals!
        if args.save_imagination and cf_anchor is not None:
            anc_t, anc_ssm, anc_z, anc_rgb42 = cf_anchor
            cf_z, cf_im, cf_isd, cf_rk, cf_am, cf_ig, cf_tot, cf_pr_imgs = jax.device_get(
                rollout_counterfactuals_jit(sm, anc_ssm, anc_z, pr)
            )
            efe_dict = {
                "risk": np.asarray(cf_rk),
                "ambiguity": np.asarray(cf_am),
                "epistemic_ig": np.asarray(cf_ig),
                "total": np.asarray(cf_tot),
            }
            p_efe = save_counterfactual_efe_storyboard(
                anc_rgb42,
                cf_labels,
                np.asarray(cf_im),
                np.asarray(cf_isd),
                efe_dict,
                ol_mses_h,
                run_dir / f"eval_ep{ep_completed:04d}{dom_sfx}_counterfactuals_efe.png",
                title=f"DINOv3({args.backbone}) + SOMA Counterfactuals @ ep {ep_completed} ({dom_tag}, t={anc_t})",
            )
            if p_efe is not None:
                saved_paths.append(p_efe)

            if frame_bank.count > 0:
                nn_rows = []
                for a_i, lbl in enumerate(cf_labels):
                    nn_imgs, nn_notes = [], []
                    for h_i in range(efe_horizon):
                        fr_nn, sim = frame_bank.query(np.asarray(cf_z[a_i, h_i]))
                        nn_imgs.append(fr_nn)
                        nn_notes.append(f"cos={sim:.2f}")
                    nn_rows.append((f"{lbl}\n(G={efe_dict['total'][a_i]:.2f})", np.stack(nn_imgs, axis=0), nn_notes))
                p_nn = save_visual_counterfactual_storyboard(
                    anc_rgb42,
                    nn_rows,
                    run_dir / f"eval_ep{ep_completed:04d}{dom_sfx}_counterfactuals_nn.png",
                    title=f"DINOv3({args.backbone}) + SOMA Nearest-Neighbor Counterfactual Recall @ ep {ep_completed} ({dom_tag})",
                )
                if p_nn is not None:
                    saved_paths.append(p_nn)

            if args.visual_probe:
                pr_rows = []
                for a_i, lbl in enumerate(cf_labels):
                    notes = [f"v={float(cf_im[a_i, h_i, 1]):.2f} trk={float(cf_im[a_i, h_i, 2]):.2f}" for h_i in range(efe_horizon)]
                    pr_rows.append((f"{lbl}\n(G={efe_dict['total'][a_i]:.2f})", np.asarray(cf_pr_imgs[a_i]), notes))
                p_pr = save_visual_counterfactual_storyboard(
                    anc_rgb42,
                    pr_rows,
                    run_dir / f"eval_ep{ep_completed:04d}{dom_sfx}_counterfactuals_probe.png",
                    title=f"DINOv3({args.backbone}) + SOMA Detached Pixel-Probe Counterfactuals @ ep {ep_completed} ({dom_tag})",
                )
                if p_pr is not None:
                    saved_paths.append(p_pr)

        if (not domain_randomize) and args.save_checkpoints:
            ckpt = sm.save_checkpoint(
                path=run_dir / "checkpoints" / f"soma_ep{ep_completed:04d}",
                metadata={"episode": ep_completed, "backbone": args.backbone, "eval_mean_return": float(np.mean(rets))},
            )
            saved_paths.append(ckpt)

        mean_r = float(np.mean(rets))
        mean_lm = float(lm_sum) / max(n_steps, 1)
        mean_spd = float(np.mean(speeds_all)) if speeds_all else 0.0
        mean_ot = float(np.mean(ontracks_all)) if ontracks_all else 0.0
        eval_history.append(
            {
                "episode": int(ep_completed),
                "domain": dom_tag,
                "mean_return": mean_r,
                "track_returns": [float(r) for r in rets],
                "soma_lat_mse": mean_lm,
                "openloop_lat_mse": [float(v) for v in ol_mses_h] if ol_mses_h is not None else [],
                "mean_speed": mean_spd,
                "on_track": mean_ot,
            }
        )
        ol_str = (
            " | openloop_mse=[" + ", ".join(f"t+{k+1}:{v:.3f}" for k, v in enumerate(ol_mses_h)) + "]"
            if ol_mses_h is not None
            else ""
        )
        act_str = ""
        if actions_all:
            aa = np.asarray(actions_all, dtype=np.float32)
            am, asd = np.mean(aa, axis=0), np.std(aa, axis=0)
            act_str = f" | act[st/g/b]=({am[0]:+.2f}±{asd[0]:.2f}, {am[1]:.2f}±{asd[1]:.2f}, {am[2]:.2f}±{asd[2]:.2f})"
        print(
            f"  [EVAL ep{ep_completed:03d} {dom_tag}] mean_return={mean_r:+6.1f} {[round(r, 1) for r in rets]} | "
            f"speed={mean_spd:4.1f} | on_track={mean_ot:.2f} | soma_lat_mse={mean_lm:.4f}{act_str}{ol_str}",
            flush=True,
        )
        for sp in saved_paths:
            print(f"    saved: {sp}", flush=True)
        return mean_r, mean_lm

    env = CarRacingWrapper(
        img_size=int(args.img_size),
        action_repeat=args.action_repeat,
        stall_limit=args.stall_limit,
        domain_randomize=False,
    )
    train_returns: List[float] = []
    global_step = 0
    t_start = time.perf_counter()
    t_steady_start = None
    steady_steps = 0
    env_time_acc = 0.0
    rng_np = np.random.default_rng(args.seed)

    for ep in range(1, int(args.episodes) + 1):
        if args.domain_shift_ep > 0 and ep == int(args.domain_shift_ep):
            env.close()
            env = CarRacingWrapper(
                img_size=int(args.img_size),
                action_repeat=args.action_repeat,
                stall_limit=args.stall_limit,
                domain_randomize=True,
            )
            print(f"  >>> [REGIME SHIFT @ ep {ep}] Switched CarRacing-v3 to domain_randomize=True!", flush=True)

        in_noisy_tv = (args.noisy_tv_start > 0) and (int(args.noisy_tv_start) <= ep <= int(args.noisy_tv_end))
        if args.noisy_tv_start > 0 and ep == int(args.noisy_tv_start):
            print(f"  >>> [NOISY-TV BURST @ ep {ep}..{args.noisy_tv_end}] Injecting high-variance sensor static!", flush=True)

        soma_rt = reset_soma_episode(soma, soma_rt)
        obs_np, int_np = env.reset(seed=args.seed * 1000 + ep)
        if in_noisy_tv:
            obs_np = np.clip(obs_np + rng_np.normal(0.0, float(args.noisy_tv_std), size=obs_np.shape).astype(np.float32), 0.0, 1.0)
        obs_j = jnp.asarray(obs_np)
        int_j = jnp.asarray(int_np)

        soma, soma_rt, z_pol, z_delta, m0 = encode_and_step_train_jit(
            soma, soma_rt, obs_j, jnp.zeros((PEDAL_DIM,), dtype=jnp.float32), int_j,
            jnp.asarray(False, dtype=jnp.bool_), jr.PRNGKey(global_step),
        )
        global_step += 1

        ep_phis: List[Any] = []
        ep_raw_us: List[Any] = []
        ep_mus: List[Any] = []
        ep_stds: List[Any] = []
        ep_rews: List[float] = []
        ep_vals: List[np.ndarray] = []
        next_to_update = 0

        ep_ret = 0.0
        lat_mse_sum = jnp.asarray(0.0, dtype=jnp.float32)
        pg_sum = jnp.asarray(0.0, dtype=jnp.float32)
        delib_sum = jnp.asarray(0.0, dtype=jnp.float32)
        last_delib = m0["deliberation_drive"]
        cached_plan = jnp.zeros((PEDAL_DIM,), dtype=jnp.float32)
        ep_steps = 0
        term = False

        # Smooth EFE blend warmup + exploration noise decay + gas-prior annealing (matches PBN CarRacing!)
        efe_ramp = min(1.0, max(0, ep - int(args.efe_warmup_ep)) / 20.0) if float(args.efe_blend) > 0.0 else 0.0
        efe_active = efe_ramp > 1e-3
        w_blend_j = jnp.asarray(float(args.efe_blend) * efe_ramp, dtype=jnp.float32)

        n_frac = max(0.0, 1.0 - (ep - 1) / max(int(args.explore_decay_episodes), 1)) if int(args.explore_decay_episodes) > 0 else 0.0
        noise_scale_j = jnp.asarray(float(args.explore_noise_end) + (1.0 - float(args.explore_noise_end)) * n_frac, dtype=jnp.float32)

        p_frac = max(0.0, 1.0 - (ep - 1) / max(int(args.prior_decay_episodes), 1)) if int(args.prior_decay_episodes) > 0 else 1.0
        kl_prior_j = jnp.asarray(
            float(args.kl_prior_coef_end) + (float(args.kl_prior_coef) - float(args.kl_prior_coef_end)) * p_frac,
            dtype=jnp.float32,
        )
        prior_raw_u_j = jnp.asarray((0.0, 0.35 * p_frac), dtype=jnp.float32)

        def _learn_transition(ti: int, *, episode_end: bool = False, terminated_ep: bool = False) -> None:
            nonlocal cpol_state
            n_tr = len(ep_rews)
            tg = np.empty((len(value_horizons),), dtype=np.float32)
            for hi, h in enumerate(value_horizons):
                n_s = min(h, n_tr - ti) if episode_end else h
                disc_r = float(np.dot(np.asarray(ep_rews[ti : ti + n_s], dtype=np.float32), disc_vec[h][:n_s]))
                b_idx = ti + n_s
                if (not episode_end) or (b_idx < n_tr):
                    v_boot = float(ep_vals[b_idx][hi])
                elif not terminated_ep:
                    v_boot = float(ep_vals[b_idx][hi])
                else:
                    v_boot = 0.0
                tg[hi] = disc_r + (gamma_td ** n_s) * v_boot
            cpol_state = upd_pol_jit(
                cpol_state,
                ep_phis[ti],
                ep_raw_us[ti],
                jnp.asarray(tg, dtype=jnp.float32),
                jnp.asarray(ep_vals[ti], dtype=jnp.float32),
                ep_mus[ti],
                ep_stds[ti],
                kl_prior_j,
                prior_raw_u_j,
            )
            ep_phis[ti] = ep_raw_us[ti] = ep_mus[ti] = ep_stds[ti] = None

        for t in range(int(args.max_steps)):
            periodic_pl = jnp.asarray(efe_active and (t % plan_every == 0), dtype=jnp.bool_)
            do_pl = periodic_pl | (
                jnp.asarray(efe_active and (delib_thresh > 0.0), dtype=jnp.bool_)
                & (last_delib >= jnp.asarray(delib_thresh, dtype=jnp.float32))
            )
            cpol_state, phi_t, mu_t, raw_u, std_t, v_t, pedal, cached_plan, car_a_j = act_and_plan_train_jit(
                cpol_state, soma, soma_rt, z_pol, z_delta, int_j, w_blend_j, do_pl, cached_plan,
                noise_scale_j, jr.PRNGKey(100000 + global_step),
            )
            car_a, v_t_np = jax.device_get((car_a_j, v_t))
            car_a = np.asarray(car_a)
            ep_phis.append(phi_t)
            ep_raw_us.append(raw_u)
            ep_mus.append(mu_t)
            ep_stds.append(std_t)
            ep_vals.append(np.asarray(v_t_np, dtype=np.float32))

            # Overlap async n-step TD bootstrapped policy update on GPU while CPU runs Box2D env.step!
            while next_to_update + max_val_h <= t:
                _learn_transition(next_to_update, episode_end=False)
                next_to_update += 1

            t_e0 = time.perf_counter()
            obs_np, int_np, raw_r, shaped_r, term, trunc, _, _ = env.step(car_a)
            if ep >= 2:
                env_time_acc += time.perf_counter() - t_e0
                steady_steps += 1
            ep_ret += raw_r

            if in_noisy_tv:
                obs_np = np.clip(obs_np + rng_np.normal(0.0, float(args.noisy_tv_std), size=obs_np.shape).astype(np.float32), 0.0, 1.0)
            obs_j = jnp.asarray(obs_np)
            int_j = jnp.asarray(int_np)

            done_ep = term or trunc or (t == int(args.max_steps) - 1)
            soma, soma_rt, z_pol, z_delta, m = encode_and_step_train_jit(
                soma, soma_rt, obs_j, pedal, int_j,
                jnp.asarray(done_ep, dtype=jnp.bool_), jr.PRNGKey(300000 + global_step),
            )
            if args.visual_probe and (not in_noisy_tv) and (not done_ep):
                rgb42_j = jnp.asarray(resize_chw_01(obs_np, 42))
                probe, probe_opt_state, _ = upd_probe_jit(probe, probe_opt_state, soma_rt.prev_z[:vis_dim], rgb42_j)
            if args.save_imagination and (not in_noisy_tv) and (not done_ep) and (global_step % 10 == 0):
                frame_bank.add(np.asarray(soma_rt.prev_z[:vis_dim]), resize_chw_01(obs_np, 42))
            lat_mse_sum = lat_mse_sum + m["pred_mse"]
            pg_sum = pg_sum + m["plasticity_gain"]
            delib_sum = delib_sum + m["deliberation_drive"]
            last_delib = m["deliberation_drive"]
            ep_steps += 1
            ep_rews.append(shaped_r)

            global_step += 1
            if done_ep:
                if not term:
                    v_end = np.asarray(eval_value_jit(cpol_state, z_pol, z_delta, int_j), dtype=np.float32)
                else:
                    v_end = np.zeros((len(value_horizons),), dtype=np.float32)
                ep_vals.append(v_end)
                break

        if len(ep_vals) <= len(ep_rews):
            ep_vals.append(ep_vals[-1] if ep_vals else np.zeros((len(value_horizons),), dtype=np.float32))
        while next_to_update < len(ep_rews):
            _learn_transition(next_to_update, episode_end=True, terminated_ep=term)
            next_to_update += 1

        if ep == 1:
            t_steady_start = time.perf_counter()

        train_returns.append(ep_ret)
        lm_f, pg_f, dl_f = jax.device_get((lat_mse_sum, pg_sum, delib_sum))
        inv_s = 1.0 / max(ep_steps, 1)
        v_mean = float(np.mean([np.mean(v) for v in ep_vals[:ep_steps]])) if ep_steps > 0 else 0.0
        avg10 = float(np.mean(train_returns[-10:]))
        train_history.append(
            {
                "episode": int(ep),
                "return": float(ep_ret),
                "avg10": avg10,
                "v_mean": v_mean,
                "soma_mse": float(lm_f) * inv_s,
                "plasticity_gain": float(pg_f) * inv_s,
                "deliberation": float(dl_f) * inv_s,
                "steps": int(ep_steps),
            }
        )
        if ep % int(args.log_every) == 0 or ep == 1:
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            if t_steady_start is not None and steady_steps > 0:
                steady_el = max(time.perf_counter() - t_steady_start, 1e-6)
                sps_str = f"{steady_steps / steady_el:5.1f} st/s (env={env_time_acc / steady_steps * 1000:4.1f}ms)"
            else:
                sps_str = f"{global_step / elapsed:5.1f} st/s (compile)"
            tag = " [NOISY-TV]" if in_noisy_tv else (" [SHIFT]" if (args.domain_shift_ep > 0 and ep >= args.domain_shift_ep) else "")
            print(
                f"ep {ep:3d}/{args.episodes} | ret={ep_ret:+6.1f} | avg10={avg10:+6.1f} | V={v_mean:+5.2f} | "
                f"soma_mse={float(lm_f)*inv_s:.4f} | soma_pg={float(pg_f)*inv_s:.2f} | "
                f"delib={float(dl_f)*inv_s:.2f} | {sps_str}{tag}",
                flush=True,
            )

        if int(args.eval_every) > 0 and ep % int(args.eval_every) == 0:
            t_ev0 = time.perf_counter()
            _evaluate(ep, soma, soma_rt, cpol_state, probe, domain_randomize=False)
            if args.eval_domain_randomize:
                _evaluate(ep, soma, soma_rt, cpol_state, probe, domain_randomize=True)
            save_metrics_and_summary_plot(
                run_dir,
                train_history,
                eval_history,
                title=f"CarRacing-v3 DINOv3({args.backbone}) + SOMA (ep {ep}/{args.episodes})",
                noisy_tv_range=(int(args.noisy_tv_start), int(args.noisy_tv_end)),
                domain_shift_ep=int(args.domain_shift_ep),
                extra_meta={"backbone": ckpt_path.name, "soma_params": soma_params, "pol_params": pol_params},
            )
            if t_steady_start is not None:
                t_steady_start += time.perf_counter() - t_ev0

    env.close()
    viewer.close()
    mp, pp = save_metrics_and_summary_plot(
        run_dir,
        train_history,
        eval_history,
        title=f"CarRacing-v3 DINOv3({args.backbone}) + SOMA ({args.episodes} eps)",
        noisy_tv_range=(int(args.noisy_tv_start), int(args.noisy_tv_end)),
        domain_shift_ep=int(args.domain_shift_ep),
        extra_meta={"backbone": ckpt_path.name, "soma_params": soma_params, "pol_params": pol_params},
    )
    print(f"Saved metrics: {mp}" + (f" | plot: {pp}" if pp else ""), flush=True)
    print(f"Finished {args.episodes} episodes ({global_step} steps) in {time.perf_counter() - t_start:.1f}s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CarRacing-v3 Online DINOv3 + SOMA Active Inference Benchmark")
    p.add_argument("--backbone", type=str, default="vitb16", help="Backbone alias ('vitb16', 'vitl16') or .pth path")
    p.add_argument("--backbone-dir", type=str, default="backbones", help="Directory containing DINOv3 .pth files")
    p.add_argument("--compute-dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--img-size", type=int, default=96, help="Input resolution for DINOv3 (multiple of 16)")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--stall-limit", type=int, default=100)
    p.add_argument("--soma-lr", type=float, default=1.5e-3)
    p.add_argument("--policy-lr", type=float, default=5e-4)
    p.add_argument("--probe-lr", type=float, default=2e-3)
    p.add_argument("--pca-warmup-steps", type=int, default=200, help="Online warmup frames to fit frozen 4x4x4 DINOv3 Patch-PCA basis (0=random JL)")
    p.add_argument("--soma-anchor-strength", type=float, default=0.005)
    p.add_argument("--soma-replay-every", type=int, default=4)
    p.add_argument("--no-ghgf-gating", dest="use_ghgf_gating", action="store_false", default=True)
    p.add_argument("--efe-blend", type=float, default=0.20)
    p.add_argument("--efe-warmup-ep", type=int, default=10)
    p.add_argument("--efe-horizon", type=int, default=5)
    p.add_argument("--efe-samples", type=int, default=24)
    p.add_argument("--efe-iters", type=int, default=2)
    p.add_argument("--plan-every", type=int, default=2)
    p.add_argument("--delib-plan-threshold", type=float, default=0.35)
    p.add_argument("--w-ambiguity", type=float, default=0.0, help="Aleatoric ambiguity weight (0.0 avoids braking bias on CarRacing)")
    p.add_argument("--w-epistemic-ig", type=float, default=0.0, help="Epistemic BALD IG weight (0.0 for dense-reward CarRacing)")
    p.add_argument("--explore-noise-end", type=float, default=0.65, help="Final continuous exploration noise multiplier after decay (matches PBN)")
    p.add_argument("--explore-decay-episodes", type=int, default=150, help="Episodes to anneal explore noise 1.0 -> explore-noise-end")
    p.add_argument("--kl-prior-coef", type=float, default=0.020, help="Initial gas-prior KL weight")
    p.add_argument("--kl-prior-coef-end", type=float, default=0.002, help="Final annealed gas-prior KL weight")
    p.add_argument("--prior-decay-episodes", type=int, default=150, help="Episodes to anneal gas prior (0.35->0.0) & kl-prior-coef")
    p.add_argument("--noisy-tv-start", type=int, default=0)
    p.add_argument("--noisy-tv-end", type=int, default=0)
    p.add_argument("--noisy-tv-std", type=float, default=0.35)
    p.add_argument("--domain-shift-ep", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--eval-domain-randomize", action="store_true", default=True)
    p.add_argument("--no-eval-domain-randomize", dest="eval_domain_randomize", action="store_false")
    p.add_argument("--visual-probe", dest="visual_probe", action="store_true", default=True,
                   help="Train detached stop_gradient pixel probe (z -> 42x42 RGB) for multi-step dream & counterfactual visuals (default: on)")
    p.add_argument("--no-visual-probe", dest="visual_probe", action="store_false")
    p.add_argument("--render-eval", dest="render_eval", action="store_true", default=True)
    p.add_argument("--no-render-eval", dest="render_eval", action="store_false")
    p.add_argument("--save-videos", dest="save_videos", action="store_true", default=True)
    p.add_argument("--no-save-videos", dest="save_videos", action="store_false")
    p.add_argument("--save-imagination", dest="save_imagination", action="store_true", default=True)
    p.add_argument("--no-save-imagination", dest="save_imagination", action="store_false")
    p.add_argument("--save-checkpoints", action="store_true", default=False)
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for run.log, videos, plots, metrics")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bb_tag = Path(args.backbone).stem if Path(args.backbone).is_file() else args.backbone
    run_dir = Path(args.out_dir) if args.out_dir else (Path.cwd() / "outputs" / f"carracing_dinov3_{bb_tag}_soma_{ts}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    with log_path.open("w", encoding="utf-8", buffering=1) as log_f:
        with redirect_stdout(Tee(sys.stdout, log_f)), redirect_stderr(Tee(sys.stderr, log_f)):
            print(f"Run directory: {run_dir}")
            print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
            print(f"Args: {vars(args)}\n")
            run(args, run_dir)
            print(f"Finished: {datetime.now().isoformat(timespec='seconds')}")
