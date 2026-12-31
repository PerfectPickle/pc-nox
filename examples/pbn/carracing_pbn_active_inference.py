r"""carracing_pbn_active_inference.py

Plug-and-play CarRacing-v3 counterpart to `examples/graph/carracing_tpch_active_inference.py`
for apples-to-apples comparison of 100% online ($B=1, T=1$) temporal world modelling
and Active Inference control between `PredictiveBrainNetwork` (PBN) and `GraphModel`.

Architecture overview
---------------------
1. **Online Local-Gradient HD Conv + Deep Dense PBN + 3-Tier Memory Hierarchy
   (`build_pbn_system`)**
   - **Tier 1 (Single-Pass Local-Gradient PBN + Online SIGReg):**
     Mirrors `GraphModel`'s HD spatial pyramid (`(3, 42, 42) -> (24, 21, 21) ->
     (32, 11, 11) -> (32, 6, 6) -> (48,) -> (64,)`) with **strictly local spatial
     and 1-tick temporal gradients**, Online SIGReg (`--sigreg-mode hybrid|ema|reservoir`),
     **BIBO-stable multi-timescale `dpc_cgc`** posterior memory cells with
     action-conditioned DPC transition modulation, direct action efference, and
     exact single-pass **local e-prop eligibility traces** (also supports swapping
     to `--memory-kind mamba3 | cgc | tpch_memory`, `--coord-conv`, and
     `--pool-mode spatial_softmax | gap_and_softmax`), **stop-gradiented
     Sensory Error Highways** (`highway_alpha=0.1`), sibling **interoceptive
     readout** (`intero(3)`: `[progress, speed_norm, on_track]`), and optional
     heteroscedastic `PrecisionHead` (`--enable-precision`).
   - **Zero iterative VFE settling:** Runs in a single $\mathcal{O}(1)$ bottom-up /
     top-down pass per observation frame.
   - **Expanded Continual Memory Hierarchy (Tier 2 + Tier 2.5 + Tier 3):**
     * **Tier 2 (`Titans/HOPE` CMS):** Multi-frequency parametric continuum neural
       memory compressing de-aliased `(z_{t-1}, h_{t-1}, u_{t-1}) -> z_t` transitions.
     * **Tier 2.5 ($\mathcal{O}(\sqrt{N})$ Sparse Product-Key Semantic Memory+):**
       Semantically factorised `(latent_state, action)` sub-keys (`--no-product-key`
       to disable).
     * **Tier 3 (DP-PAM Upgraded Self-Healing `W-MCAHN`):** Online-SIGReg-calibrated
       whitening ridge (`0.5`), unit-variance auto-$\beta$, raw RGB anchor recall,
       DP-Cache novelty gating + PAM co-occurrence + CLS replay into Tier 2, and
       causal online `adaptive_tier3_trust=True`.
   - **Layer-Stratified Hierarchical Novelty & ART Vigilance Guard:**
     Tracks bottom-vs-top PBN local losses and scales down slow Tier-1 updates
     during abrupt crashes / track-switch OOD spikes (`--no-stratified-novelty`
     to disable).

2. **Continual Active Inference Controller (`--controller efe | policy | bank`)**
   Uses the exact same System-1 habitual policies & canonical drift-free PC
   sensory belief as `carracing_tpch_active_inference.py` for an apples-to-apples
   comparison:
   - **`--continuous` (default):** System-1 `BayesianContinuousHabitualPolicyState`
     (Squashed-Gaussian + Pillar-2 Bayesian critic) blended with System-2
     warm-started `plan_pbn_continuous_efe` over PBN MC-dropout imagination rollouts.
   - **`--discrete`:** System-1 `BayesianHabitualPolicyState` + System-2
     `plan_pbn_discrete_efe` (exact enumeration or warm-started `DiscreteCEMState`,
     with optional `--enable-cognitive-control` 4-tier `MetaControlState` +
     `IntermittentPlanState`), or `--controller bank` (`PbnBayesianActionController`).

3. **Explicit Multi-Horizon Visual + Interoceptive Forecaster (`PbnMultiHorizonState`)**
   - Zero-leakage `PbnHorizonBuffer` + conjugate Normal–Gamma Random-Feature heads
     predicting pooled `(3, 7, 7)` RGB + `intero(3)` (150-D) at log-spaced lags.

Usage
-----
Requires: `pip install "gymnasium[box2d]"` (and `imageio[ffmpeg]` for `.mp4` saving).

    # Default 1000-episode continuous online PBN run (matches GraphModel script):
    python examples/pbn/carracing_pbn_active_inference.py

    # Headless / server run (saves .mp4 videos & counterfactuals without opening a window):
    python examples/pbn/carracing_pbn_active_inference.py --no-render-eval

    # Discrete mode with 4-tier MetaControl + Intermittent Active Inference:
    python examples/pbn/carracing_pbn_active_inference.py --discrete --controller efe --enable-cognitive-control

    # Compare alternative PBN memory cells, CoordConv/SpatialSoftArgmax, or heteroscedastic precision:
    python examples/pbn/carracing_pbn_active_inference.py --memory-kind mamba3 --coord-conv --pool-mode gap_and_softmax --no-render-eval
    python examples/pbn/carracing_pbn_active_inference.py --domain-randomize --enable-precision --prior-merge kalman_precision --wmcahn-similarity whitened_l1
"""

from __future__ import annotations

import os

# Prevent known JAX/XLA GPU Triton GEMM issues & leave cuDNN/cuFFT scratch headroom
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import List, Optional, Tuple

import equinox as eqx
import gymnasium as gym
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from pc_nox.models.graph import (
    BayesianContinuousHabitualPolicyConfig,
    BayesianHabitualPolicyConfig,
    IntermittentPlanConfig,
    MetaControlConfig,
    act_bayesian_continuous_habitual_policy,
    act_bayesian_habitual_policy,
    advance_intermittent_plan,
    check_intermittent_replan_trigger,
    commit_intermittent_plan,
    decide_meta_control,
    encode_discrete_action,
    extract_pc_sensory_belief,
    init_bayesian_continuous_habitual_policy,
    init_bayesian_habitual_policy,
    init_discrete_cem_state,
    init_intermittent_plan_state,
    init_meta_control,
    log_spaced_horizons,
    pool_spatial_target,
    update_bayesian_continuous_habitual_policy,
    update_bayesian_habitual_policy,
)
from pc_nox.models.graph.bayesian_heads import predict_bayesian_linear_head
from pc_nox.models.graph.policy import apply_running_feature_norm, sequences_to_control
from pc_nox.models.pbn import (
    PbnContinualAnchorConfig,
    PbnEFEWeights,
    PbnLatentEFEWeights,
    PbnLatentEnsembleConfig,
    PbnMemoryHierarchyConfig,
    PbnReplayConfig,
    build_pbn_system,
    compute_pbn_attention_gains,
    compute_pbn_latent_efe,
    distill_efe_to_continuous_habit,
    distill_efe_to_discrete_habit,
    extract_pbn_belief,
    extract_pbn_latent_belief,
    init_pbn_bayesian_controller,
    init_pbn_latent_ensemble,
    init_pbn_multihorizon,
    make_pbn_hierarchy_step,
    plan_pbn_continuous_efe,
    plan_pbn_discrete_efe,
    plan_pbn_latent_continuous_efe,
    plan_pbn_latent_discrete_efe,
    predict_pbn_multihorizon,
    reset_pbn_hierarchy_episode,
    rollout_pbn_imagination,
    rollout_pbn_latent_imagination,
    save_pbn_system_checkpoint,
    select_pbn_bayesian_action,
    update_pbn_bayesian_controller,
    update_pbn_latent_ensemble,
    update_pbn_multihorizon,
)

# Identical CarRacing-v3 action & crop constants as carracing_tpch_active_inference.py
NUM_ACTIONS = 5
CONT_ACTION_DIM = 3
STEER_SCALE = 0.85
GAS_SCALE = 0.45
BRAKE_SCALE = 0.80
CONT_LOW = (-STEER_SCALE, 0.0, 0.0)
CONT_HIGH = (STEER_SCALE, GAS_SCALE, BRAKE_SCALE)
PEDAL_DIM = 2
PEDAL_LOW = (-1.0, -1.0)
PEDAL_HIGH = (1.0, 1.0)
ACTION_NAMES = "[noop, right, left, gas, brake]"
CROP_SIZE = 84  # frame[:84, 6:90] drops bottom dashboard indicator bar


def pedal_to_car_action(pedal_2d: jnp.ndarray) -> jnp.ndarray:
    """Map continuous 2-D `[steer, accel] in [-1, 1]^2` to Box2D `[steer, gas, brake]`."""
    steer = STEER_SCALE * jnp.clip(pedal_2d[..., 0], -1.0, 1.0)
    accel = jnp.clip(pedal_2d[..., 1], -1.0, 1.0)
    gas = GAS_SCALE * jnp.maximum(accel, 0.0)
    brake = BRAKE_SCALE * jnp.maximum(-accel, 0.0)
    return jnp.stack([steer, gas, brake], axis=-1)


def car_action_to_pedal(car_3d: jnp.ndarray) -> jnp.ndarray:
    """Inverse projection from 3-D `[steer, gas, brake]` back to 2-D `[steer, accel]`."""
    steer = jnp.clip(car_3d[..., 0] / STEER_SCALE, -1.0, 1.0)
    accel = jnp.clip(car_3d[..., 1] / GAS_SCALE - car_3d[..., 2] / BRAKE_SCALE, -1.0, 1.0)
    return jnp.stack([steer, accel], axis=-1)


# --------------------------------------------------------------------------- #
# 1. Environment Wrapper (Identical to carracing_tpch_active_inference.py)
# --------------------------------------------------------------------------- #

def preprocess_frame(frame: np.ndarray, obs_size: int = 42) -> np.ndarray:
    """Crop 96x96x3 uint8 -> `(3, obs_size, obs_size)` float32 CHW in `[-0.5, 0.5]`."""
    crop = frame[:CROP_SIZE, 6 : 6 + CROP_SIZE].astype(np.float32) / 255.0
    s = int(obs_size)
    if CROP_SIZE % s == 0:
        f = CROP_SIZE // s
        ds = crop.reshape(s, f, s, f, 3).mean(axis=(1, 3))
    else:
        ds = np.asarray(jax.image.resize(crop, (s, s, 3), method="bilinear"), dtype=np.float32)
    return np.transpose(ds - 0.5, (2, 0, 1)).astype(np.float32)


def estimate_on_track(frame: np.ndarray) -> float:
    """Pure visual/proprioceptive road fraction just ahead of the car hood."""
    patch = frame[52:64, 40:56].astype(np.float32) / 255.0
    is_grass = (patch[:, :, 1] > patch[:, :, 0] + 0.08) & (patch[:, :, 1] > patch[:, :, 2] + 0.08)
    return float(1.0 - np.mean(is_grass))


def downsample_mh_target(obs_chw: jnp.ndarray, intero_3: jnp.ndarray) -> jnp.ndarray:
    """Pool `(3, H, W)` RGB -> `(3, 7, 7)` (147-D) + intero (3-D) = 150-D forecast target."""
    pooled = pool_spatial_target(obs_chw, (7, 7)).reshape(-1)
    return jnp.concatenate([pooled, intero_3])


class CarRacingWrapper:
    """Clean continuous or discrete CarRacing-v3 wrapper returning RGB obs + 3-D interoception."""

    def __init__(
        self,
        *,
        continuous: bool = True,
        obs_size: int = 42,
        action_repeat: int = 4,
        stall_limit: int = 100,
        speed_bonus: float = 0.05,
        reward_scale: float = 0.1,
        lap_complete_percent: float = 0.95,
        domain_randomize: bool = False,
        capture_rgb: bool = False,
    ):
        self.continuous = bool(continuous)
        self.obs_size = int(obs_size)
        self.action_repeat = int(action_repeat)
        self.stall_limit = int(stall_limit)
        self.speed_bonus = float(speed_bonus)
        self.reward_scale = float(reward_scale)
        self.capture_rgb = bool(capture_rgb)
        self.env = gym.make(
            "CarRacing-v3",
            continuous=self.continuous,
            lap_complete_percent=lap_complete_percent,
            domain_randomize=domain_randomize,
            render_mode="rgb_array" if capture_rgb else None,
        )
        self.stall = 0

    def reset(self, seed: int) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        frame, _ = self.env.reset(seed=int(seed))
        self.stall = 0
        noop = np.zeros((3,), dtype=np.float32) if self.continuous else 0
        for _ in range(12):
            frame, _, _, _, _ = self.env.step(noop)
        obs = preprocess_frame(frame, self.obs_size)
        intero = np.asarray([0.0, 0.0, estimate_on_track(frame)], dtype=np.float32)
        rgb = self.env.render() if self.capture_rgb else None
        return obs, intero, rgb

    def step(
        self, action
    ) -> Tuple[np.ndarray, np.ndarray, float, float, bool, bool, float, List[np.ndarray]]:
        raw_reward = 0.0
        bonus = 0.0
        terminated = truncated = False
        speeds: List[float] = []
        rgb_frames: List[np.ndarray] = []
        frame = None
        if self.continuous:
            env_act = np.clip(
                np.asarray(action, dtype=np.float32).reshape(3),
                np.asarray(CONT_LOW, dtype=np.float32),
                np.asarray(CONT_HIGH, dtype=np.float32),
            )
        else:
            env_act = int(action)

        for _ in range(self.action_repeat):
            frame, r, terminated, truncated, _ = self.env.step(env_act)
            raw_reward += float(r)
            v = self.env.unwrapped.car.hull.linearVelocity
            spd = float(np.hypot(v[0], v[1]))
            speeds.append(spd)
            bonus += self.speed_bonus * spd / 100.0
            if self.capture_rgb:
                rgb_frames.append(self.env.render())
            if terminated or truncated:
                break

        self.stall = 0 if raw_reward > 0.0 else self.stall + 1
        if self.stall_limit > 0 and self.stall >= self.stall_limit and not terminated:
            truncated = True

        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        on_track = estimate_on_track(frame)
        intero = np.asarray(
            [
                float(np.clip(raw_reward / 5.0, -0.5, 1.5)),
                float(np.clip(mean_speed / 50.0, 0.0, 1.5)),
                on_track,
            ],
            dtype=np.float32,
        )
        shaped_reward = self.reward_scale * (raw_reward + on_track * bonus)
        return (
            preprocess_frame(frame, self.obs_size),
            intero,
            raw_reward,
            shaped_reward,
            terminated,
            truncated,
            mean_speed,
            rgb_frames,
        )

    def close(self) -> None:
        self.env.close()


# --------------------------------------------------------------------------- #
# 2. Live Preview Window & Video / Imagination Saving Helpers
# --------------------------------------------------------------------------- #

class LiveFrameViewer:
    """Lightweight pygame preview window displaying `rgb_array` frames live."""

    def __init__(self, enabled: bool):
        self.enabled = False
        self._pygame = None
        self._screen = None
        if not enabled:
            return
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            print("  [render] No DISPLAY/WAYLAND_DISPLAY detected; running headless (videos still saved).", flush=True)
            return
        try:
            import pygame
            pygame.init()
            self._pygame = pygame
            self.enabled = True
        except Exception as exc:
            print(f"  [render] Could not initialise live preview ({exc}); continuing headless.", flush=True)

    def show(self, frame: np.ndarray, caption: str = "") -> None:
        if not self.enabled or frame is None:
            return
        pg = self._pygame
        h, w = frame.shape[:2]
        if self._screen is None:
            self._screen = pg.display.set_mode((w, h))
        if caption:
            pg.display.set_caption(caption)
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.close()
                return
        surf = pg.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        self._screen.blit(surf, (0, 0))
        pg.display.flip()

    def close(self) -> None:
        if self._pygame is not None and self.enabled:
            try:
                self._pygame.display.quit()
            except Exception:
                pass
        self.enabled = False
        self._screen = None


def save_video(frames: List[np.ndarray], path: Path, fps: int = 30) -> Optional[Path]:
    """Write rendered RGB frames to `.mp4` via `imageio` (falls back to `.gif`)."""
    if not frames:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as iio
        with iio.get_writer(str(path), fps=fps, macro_block_size=1) as writer:
            for fr in frames:
                writer.append_data(fr)
        return path
    except Exception:
        try:
            import imageio.v2 as iio
            gif_path = path.with_suffix(".gif")
            iio.mimsave(str(gif_path), frames[::2], fps=max(fps // 2, 10))
            return gif_path
        except Exception as exc:
            print(f"  [video] Could not save video ({exc})", flush=True)
            return None


def chw_to_uint8_tile(img_chw: np.ndarray, tile_size: int = 126) -> np.ndarray:
    """Convert `(3, H, W)` float image in `[-0.5, 0.5]` to a crisp `(tile, tile, 3)` uint8 tile."""
    rgb = np.clip((np.asarray(img_chw, dtype=np.float32) + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    hwc = np.transpose(rgb, (1, 2, 0))
    h, w = hwc.shape[:2]
    if tile_size % h == 0 and tile_size % w == 0:
        return np.repeat(np.repeat(hwc, tile_size // h, axis=0), tile_size // w, axis=1)
    y_idx = np.clip((np.arange(tile_size) * h) // tile_size, 0, h - 1)
    x_idx = np.clip((np.arange(tile_size) * w) // tile_size, 0, w - 1)
    return hwc[np.ix_(y_idx, x_idx)]


def make_imagination_strip(
    actual_chw: np.ndarray,
    wm_pred_chw: np.ndarray,
    imagined_h_chw: np.ndarray,
    mh_far_chw: np.ndarray,
    *,
    tile_size: int = 126,
    border: int = 4,
) -> np.ndarray:
    """Assemble horizontal strip `[Actual | PBN 1-step | Imag t+1 .. t+H | Explicit MH t+H_max]`."""
    tiles = [
        chw_to_uint8_tile(actual_chw, tile_size),
        chw_to_uint8_tile(wm_pred_chw, tile_size),
    ]
    for h_i in range(imagined_h_chw.shape[0]):
        tiles.append(chw_to_uint8_tile(imagined_h_chw[h_i], tile_size))
    tiles.append(chw_to_uint8_tile(mh_far_chw, tile_size))

    sep = np.full((tile_size, border, 3), 30, dtype=np.uint8)
    parts: List[np.ndarray] = []
    for i, tile in enumerate(tiles):
        if i > 0:
            parts.append(sep)
        parts.append(tile)
    return np.concatenate(parts, axis=1)


def save_counterfactual_storyboard(
    actual_chw: np.ndarray,
    counterfactuals: List[Tuple[str, np.ndarray]],
    path: Path,
    *,
    title: str = "",
) -> Optional[Path]:
    """Save a labelled PNG grid comparing multi-step imagined frames across candidate actions."""
    if not counterfactuals:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_rows = len(counterfactuals)
        n_h = counterfactuals[0][1].shape[0]
        fig, axes = plt.subplots(n_rows, n_h + 1, figsize=(2.1 * (n_h + 1), 2.2 * n_rows), squeeze=False)
        actual_tile = chw_to_uint8_tile(actual_chw, 126)
        for r_idx, (act_label, roll_chw) in enumerate(counterfactuals):
            axes[r_idx, 0].imshow(actual_tile)
            axes[r_idx, 0].set_ylabel(act_label, fontsize=10, fontweight="bold")
            if r_idx == 0:
                axes[r_idx, 0].set_title("Actual t", fontsize=10)
            axes[r_idx, 0].set_xticks([])
            axes[r_idx, 0].set_yticks([])
            for h_i in range(n_h):
                axes[r_idx, h_i + 1].imshow(chw_to_uint8_tile(roll_chw[h_i], 126))
                if r_idx == 0:
                    axes[r_idx, h_i + 1].set_title(f"Imag t+{h_i + 1}", fontsize=10)
                axes[r_idx, h_i + 1].set_xticks([])
                axes[r_idx, h_i + 1].set_yticks([])
        if title:
            fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(str(path), dpi=130)
        plt.close(fig)
        return path
    except Exception as exc:
        print(f"  [imagination] Could not save storyboard ({exc})", flush=True)
        return None


def make_gas_prior(prior_gas: float = 0.50) -> jnp.ndarray:
    """Gas-heavy exploration prior over [noop, right, left, gas, brake]."""
    side = (1.0 - prior_gas - 0.10) / 2.0
    return jnp.asarray([0.05, side, side, prior_gas, 0.05], dtype=jnp.float32)


def build_pbn_stage_shapes(
    obs_size: int,
    channels_bottom_to_top: Tuple[int, ...],
    dense_widths: Tuple[int, ...],
    core_dim: int,
    top_spatial: int,
) -> Tuple[Tuple[int, ...], ...]:
    """Construct PBN bottom-to-top stage shapes mirroring `GraphModel`'s HD spatial pyramid.

    Example (`obs_size=42`, `channels=(24, 32, 32)`, `dense_widths=(48,)`, `core_dim=64`):
      `((24, 21, 21), (32, 11, 11), (32, 6, 6), (48,), (64,))`
    """
    n_conv = len(channels_bottom_to_top)
    spatial_sizes: List[int] = []
    cur = int(obs_size)
    for i in range(n_conv):
        if i == n_conv - 1:
            nxt = max(2, int(top_spatial))
        else:
            nxt = max(int(top_spatial), (cur + 1) // 2)
        spatial_sizes.append(nxt)
        cur = nxt
    stages: List[Tuple[int, ...]] = [
        (int(c), int(hw), int(hw)) for c, hw in zip(channels_bottom_to_top, spatial_sizes)
    ]
    for w in dense_widths:
        if int(w) > 0:
            stages.append((int(w),))
    stages.append((int(core_dim),))
    return tuple(stages)


# --------------------------------------------------------------------------- #
# 3. Main Online Training & Evaluation Loop
# --------------------------------------------------------------------------- #

def run(args: argparse.Namespace, run_dir: Path) -> None:
    key = jr.PRNGKey(args.seed)
    key, k_sys, k_ctrl, k_mh, k_ens = jr.split(key, 5)

    obs_size = int(args.obs_size)
    # Match GraphModel's channels CLI convention (top-to-bottom e.g. 32 32 24 -> PBN bottom-to-top 24 32 32)
    channels_bt = tuple(reversed([int(c) for c in args.channels]))
    dense_widths = tuple(int(w) for w in args.dense_widths if int(w) > 0)
    stage_shapes = build_pbn_stage_shapes(
        obs_size, channels_bt, dense_widths, int(args.core_dim), int(args.top_spatial)
    )
    ctrl_dim = CONT_ACTION_DIM if args.continuous else (2 * NUM_ACTIONS)
    wm_optim = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(float(args.wm_lr), weight_decay=1e-5),
    )

    eff_mem_scope = "all" if args.memory_scope == "auto" else str(args.memory_scope)
    base_hcfg = PbnMemoryHierarchyConfig()
    custom_hcfg = replace(
        base_hcfg,
        wmcahn_config=replace(
            base_hcfg.wmcahn_config,
            beta=None,  # analytically derived unit-variance c * sqrt(D)
            similarity=args.wmcahn_similarity,
        ),
        pam_replay_every=int(args.pam_replay_every),
        control_timing="transition",  # RL convention: control_input=u_{t-1} caused x_{t-1} -> x_t
        memory_scope=eff_mem_scope,
        decode_mode=str(args.decode_mode),
        enable_continual_anchor=bool(args.use_continual_anchor),
        continual_anchor_config=PbnContinualAnchorConfig(
            ema_decay=0.998,
            anchor_strength=float(args.anchor_strength),
            warmup_steps=int(args.anchor_warmup),
        ),
        enable_tier1_replay=bool(args.use_tier1_replay),
        replay_config=PbnReplayConfig(
            mode=str(args.replay_mode),
            replay_every=int(args.replay_every),
            replay_lr_scale=float(args.replay_lr_scale),
        ),
        auto_refresh_every=int(args.auto_refresh_every),
    )

    use_traces = bool(args.enable_eligibility_traces and args.memory_kind in ("mamba3", "dpc_cgc", "cgc"))
    sys_obj = build_pbn_system(
        (3, obs_size, obs_size),
        stage_shapes=stage_shapes,
        variant="online_local",
        sigreg_mode=args.sigreg_mode,
        sigreg_weight=float(args.sigreg_weight),
        memory_kind=args.memory_kind,
        action_dim=ctrl_dim,
        intero_dim=3,
        enable_precision=bool(args.enable_precision),
        precision_granularity=args.precision_granularity,
        prior_merge=str(args.prior_merge),
        conv_decoder_kind=args.conv_decoder,
        coord_conv=bool(args.coord_conv),
        pool_mode=str(args.pool_mode),
        enable_eligibility_traces=use_traces,
        highway_alpha=0.1 if args.use_highways else 0.0,
        max_horizon=30.0,
        dropout_rate=float(args.dropout_rate),
        param_optim=wm_optim,
        enable_titans_hope=args.use_3tier,
        enable_wmcahn=args.use_3tier,
        enable_dp_pam=args.use_dp_pam and args.use_3tier,
        enable_product_key=args.use_product_key and args.use_3tier,
        enable_stratified_novelty=args.use_stratified_novelty,
        enable_continual_anchor=bool(args.use_continual_anchor),
        enable_tier1_replay=bool(args.use_tier1_replay),
        memory_scope=eff_mem_scope,
        decode_mode=str(args.decode_mode),
        auto_refresh_every=int(args.auto_refresh_every),
        hier_config=custom_hcfg,
        key=k_sys,
    )
    model, wm_opt_state, hier = sys_obj.model, sys_obj.opt_state, sys_obj.hier_state
    hcfg = sys_obj.hier_config
    latent_levels = sys_obj.latent_levels
    pbn_step_fn = (
        make_pbn_hierarchy_step(sys_obj.param_optim, latent_levels, hcfg, return_outputs=True)
        if args.enable_internal_attention
        else sys_obj.step_fn
    )

    # Fast online bootstrapped latent-space dynamics ensemble (used when --imagination-mode latent)
    latent_ens = init_pbn_latent_ensemble(
        int(hier.prev_z.shape[0]),
        action_dim=ctrl_dim,
        intero_dim=3,
        config=PbnLatentEnsembleConfig(
            n_members=int(args.ensemble_members),
            hidden_dim=int(args.ensemble_hidden_dim),
            lr=float(args.ensemble_lr),
            replay_capacity=int(args.ensemble_replay_capacity),
        ),
        key=k_ens,
    ) if args.imagination_mode == "latent" else None

    def _unit_att_gains(m):
        if not args.enable_internal_attention:
            return None
        return tuple(
            jnp.ones((1, s.in_shape[1], s.in_shape[2]), dtype=jnp.float32)
            if len(s.in_shape) == 3
            else jnp.ones(s.in_shape, dtype=jnp.float32)
            for s in m.config.level_specs
        )

    # Rich PBN sensory + multi-timescale Online-SIGReg latent belief (hybrid or pure latent)
    rgb_belief_hw = (14, 14)
    err_belief_hw = (7, 7)
    z_belief_dim = int(hier.prev_z.shape[0]) if args.use_latent_belief else 0
    if args.belief_mode == "latent":
        pc_belief_dim = int(hier.prev_z.shape[0]) + err_belief_hw[0] * err_belief_hw[1] + 3
    else:
        pc_belief_dim = 3 * rgb_belief_hw[0] * rgb_belief_hw[1] + err_belief_hw[0] * err_belief_hw[1] + 3 + z_belief_dim

    # 2. Continual Active Inference Controller (Continuous Squashed-Gaussian AWR + System-2 CEM, or Discrete)
    value_horizons = (5, 20, 40)
    max_val_h = max(value_horizons)
    pol_state = pol_optim = pol_cfg = None
    cpol_state = cpol_optim = cpol_cfg = None
    pbn_bank = None

    if args.continuous:
        cpol_cfg_in = BayesianContinuousHabitualPolicyConfig(
            horizons=value_horizons,
            hidden_dim=int(args.policy_hidden_dim) if int(args.policy_hidden_dim) > 0 else None,
            action_low=PEDAL_LOW,
            action_high=PEDAL_HIGH,
            init_mean_bias=(0.0, 0.35),
            init_log_std=-0.45,
            log_std_min=-1.1,
            log_std_max=0.0,
            policy_lr=args.policy_lr,
            grad_accum=int(args.policy_grad_accum),
            ema_decay=0.995,
            kl_ema_coef=max(float(args.kl_ema_coef), 0.15),
            kl_prior_coef=float(args.kl_prior_coef),
            prior_raw_u=(0.0, 0.35),
            prior_std=1.0,
            entropy_coef=float(args.cont_entropy_coef),
            update_mode=args.update_mode,
            awr_temperature=float(args.awr_temperature),
            awr_max_weight=10.0,
            natural_grad=True,
        )
        cpol_state, cpol_optim, cpol_cfg = init_bayesian_continuous_habitual_policy(
            None, PEDAL_DIM, feature_dim=pc_belief_dim, config=cpol_cfg_in, key=k_ctrl,
        )
    else:
        pol_cfg_in = BayesianHabitualPolicyConfig(
            horizons=value_horizons,
            policy_lr=args.policy_lr,
            kl_ema_coef=args.kl_ema_coef,
            entropy_coef=args.entropy_coef,
        )
        pol_state, pol_optim, pol_cfg = init_bayesian_habitual_policy(
            None, NUM_ACTIONS, feature_dim=pc_belief_dim, config=pol_cfg_in, key=k_ctrl,
        )
        if args.controller == "bank":
            pbn_bank = init_pbn_bayesian_controller(
                int(hier.prev_z.shape[0]),
                num_actions=NUM_ACTIONS,
                horizons=value_horizons,
                outcome_dim=1,
                use_random_features=True,
                forgetting=0.998,
                key=k_ctrl,
            )

    # 3. Explicit Multi-Horizon Visual + Interoceptive Forecaster (`PbnMultiHorizonState`)
    mh_horizons = tuple(int(h) for h in log_spaced_horizons(args.max_horizon, 4))
    max_mh = mh_horizons[-1]
    mh_state = init_pbn_multihorizon(
        model,
        horizons=mh_horizons,
        target_shape=(150,),  # pooled (3, 7, 7) RGB + intero (3)
        latent_levels=latent_levels,
        forgetting=0.998,
        hier_config=hcfg,
        key=k_mh,
    )

    # 2b. Optional 4-Tier Cognitive Control (`MetaControlState`) + Intermittent Planning (discrete mode)
    meta_cfg = MetaControlConfig(
        gamma_init=1.0,
        gamma_min=0.5,
        gamma_max=1.35,
        surprise_trigger_z=float(args.cognitive_surprise_z),
        conflict_override_kl=0.60,
        habit_weight_m2=1.0,
        habit_weight_m1=0.75,
        effort_cost_m2=0.05,
        effort_cost_m1=0.25,
    )
    meta_state = init_meta_control(meta_cfg)
    inter_cfg = IntermittentPlanConfig(
        horizon=max(int(args.efe_horizon), 1),
        min_replan_interval=min(2, max(int(args.efe_horizon), 1)),
        max_replan_interval=max(int(args.efe_horizon), 1),
        efe_error_margin=0.05,
        enable_efe_trigger=True,
        enable_div_trigger=False,
    )

    n_wm_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
    active_pol_cfg = cpol_cfg if args.continuous else pol_cfg
    print("Auto-resolved Online Local-Gradient PBN & 3-tier memory hierarchy calibration:")
    print(
        f"  action_mode          = {'CONTINUOUS [steer, gas, brake]' if args.continuous else 'DISCRETE (5 actions)'} | "
        f"obs=(3, {obs_size}, {obs_size}) | stages={stage_shapes} | params={n_wm_params:,}"
    )
    print(
        f"  PBN core             = variant=online_local (100% local grads, single-pass O(1)) | "
        f"sigreg={args.sigreg_mode} (w={args.sigreg_weight}) | memory={args.memory_kind} | "
        f"e-prop_traces={use_traces} | coord_conv={args.coord_conv} | pool={args.pool_mode} | dropout={args.dropout_rate}"
    )
    print(
        f"  highways / precision = highway_alpha={model.config.highway_alpha:.2f} (grid={model.config.highway_grid_size}) | "
        f"enable_precision={model.config.enable_precision} ({model.config.precision_granularity}) | "
        f"prior_merge={model.config.prior_merge} | internal_att={args.enable_internal_attention} | "
        f"intero_prec={model.config.intero_precision:.2f} | latent_levels={latent_levels} (z_dim={hier.prev_z.shape[0]})"
    )
    print(
        f"  lifelong memory      = scope={hcfg.memory_scope} | decode={hcfg.decode_mode} | "
        f"anchor={hcfg.enable_continual_anchor} (lam={hcfg.continual_anchor_config.anchor_strength:.2f}) | "
        f"t1_replay={hcfg.enable_tier1_replay} ({hcfg.replay_config.mode}, every={hcfg.replay_config.replay_every}) | "
        f"auto_refresh={hcfg.auto_refresh_every}"
    )
    print(
        f"  W-MCAHN (Tier 3)     = sim={hcfg.wmcahn_config.similarity} | auto_beta={hcfg.wmcahn_config.beta:.2f} | "
        f"sim_th={hcfg.wmcahn_config.similarity_threshold:.3f} | ridge={hcfg.wmcahn_config.whiten_ridge:.2f} | "
        f"act_scale={hcfg.action_key_scale:.3f}"
    )
    if hcfg.enable_product_key and hcfg.product_key_config is not None:
        pkc = hcfg.product_key_config
        print(
            f"  Product-Key (T2.5)   = ON (slots={pkc.num_subkeys**2}, top_k={pkc.top_k}, "
            f"split_idx={pkc.split_idx}, beta={pkc.beta:.2f})"
        )
    else:
        print("  Product-Key (T2.5)   = OFF")
    print(f"  Stratified Novelty   = {'ON (ART vigilance slow-weight guard)' if hcfg.enable_stratified_novelty else 'OFF'}")
    if hcfg.enable_dp_pam and hcfg.dp_config is not None and hcfg.pam_config is not None:
        print(
            f"  DP-Cache + PAM       = ON (novelty_th={hcfg.dp_config.novelty_threshold:.3f}, "
            f"base_budget={hcfg.dp_config.base_budget}, assoc_beta={hcfg.pam_config.assoc_beta:.2f}, "
            f"cls_replay_every={hcfg.pam_replay_every})"
        )
    else:
        print("  DP-Cache + PAM       = OFF")
    print(
        f"  pc_belief_dim        = {pc_belief_dim} (RGB {rgb_belief_hw} + err {err_belief_hw} + intero(3) + z({z_belief_dim}); "
        f"critic cov={active_pol_cfg.critic_config.cov_mode}, pol_hidden={args.policy_hidden_dim if args.continuous else None}, "
        f"mode={args.update_mode if args.continuous else 'discrete'}, grad_accum={args.policy_grad_accum})"
    )
    if args.continuous:
        eff_p_str = int(args.efe_particles) if (args.dropout_rate > 0.0 and args.efe_particles > 1 and args.w_mc_ig > 0.0) else 1
        ctrl_desc = (
            f"continuous-pbn-efe (imag={args.imagination_mode}, H={args.efe_horizon}, K={eff_p_str}, "
            f"CEM(iters={args.efe_cem_iters}, cand={args.efe_cem_candidates}), "
            f"blend={args.cont_efe_blend:.2f}, mh_sc={args.w_mh_shortcut_pixel:.2f}, "
            f"prior_kl={args.kl_prior_coef:.3f}->{args.kl_prior_coef_end:.3f}/{args.prior_decay_episodes}ep)"
            if args.controller == "efe"
            else f"continuous-policy (prior_kl={args.kl_prior_coef:.3f}->{args.kl_prior_coef_end:.3f}/{args.prior_decay_episodes}ep)"
        )
    else:
        efe_mode = "exact" if (NUM_ACTIONS ** args.efe_horizon <= 64) else f"warm-CEM(iters={args.efe_cem_iters}, cand={args.efe_cem_candidates})"
        cc_str = f" + MetaControl(z={args.cognitive_surprise_z:.1f}) + Intermittent" if args.use_cognitive_control else " (every-step)"
        ctrl_desc = args.controller + (
            f" (imag={args.imagination_mode}, H={args.efe_horizon}, {efe_mode}{cc_str}, distill={args.efe_distill_weight:.2f})"
            if args.controller == "efe"
            else ""
        )
    print(f"  controller           = {ctrl_desc} | value_horizons = {value_horizons} | mh_horizons = {mh_horizons}")
    print("=" * 88, flush=True)

    # ---- JIT-compiled per-step helpers (static shapes -> compile once!) ---- #
    gas_prior = make_gas_prior(args.prior_gas)
    cont_low_j = jnp.asarray(CONT_LOW, dtype=jnp.float32)
    cont_high_j = jnp.asarray(CONT_HIGH, dtype=jnp.float32)
    cont_cem_std_j = jnp.asarray((0.30, 0.18, 0.30), dtype=jnp.float32)
    use_mc_roll = bool(args.dropout_rate > 0.0 and args.efe_particles > 1 and args.w_mc_ig > 0.0)
    eff_efe_particles = int(args.efe_particles) if use_mc_roll else 1
    efe_weights_cont = PbnEFEWeights(
        risk=1.0, ambiguity=float(args.w_ambiguity), mc_epistemic_ig=float(args.w_mc_ig), param_ig=0.0, discount=0.95
    )
    efe_weights_disc = PbnEFEWeights(
        risk=1.0, ambiguity=float(args.w_ambiguity), mc_epistemic_ig=float(args.w_mc_ig), param_ig=0.0, discount=0.95
    )
    latent_efe_weights = PbnLatentEFEWeights(
        risk=1.0,
        ambiguity=float(args.w_ambiguity),
        epistemic_ig=float(args.w_epistemic_ig),
        param_ig=float(args.w_latent_param_ig),
        mh_shortcut_weight=float(args.w_mh_shortcut),
        discount=0.95,
    )

    def _compact_belief(o_j, y_after, y_prior, i_j, z_vec=None):
        if args.belief_mode == "latent":
            z_in = z_vec if z_vec is not None else jnp.zeros((int(hier.prev_z.shape[0]),), dtype=jnp.float32)
            return extract_pbn_latent_belief(
                z_in,
                obs_err=o_j - y_prior,
                intero=i_j,
                err_pool_shape=err_belief_hw,
            )
        return extract_pbn_belief(
            o_j,
            y_after,
            y_prior,
            i_j,
            z_vec if args.use_latent_belief else None,
            rgb_pool_shape=rgb_belief_hw,
            err_pool_shape=err_belief_hw,
            latent_scale=0.5,
        )

    @eqx.filter_jit
    def step_update_latent_ens(ens, z_prev, z_curr, u_prev, i_curr, do_upd, k_e):
        return update_pbn_latent_ensemble(
            ens, z_prev, z_curr, control=u_prev, intero_target=i_curr, should_update=do_upd, key=k_e
        )

    @eqx.filter_jit
    def step_distill_cont_habit(cp_st, phi, tgt_pedal, efe_adv):
        return distill_efe_to_continuous_habit(
            cp_st, cpol_optim, phi, tgt_pedal, config=cpol_cfg,
            distill_weight=float(args.efe_distill_weight),
            efe_advantage=efe_adv,
        )

    @eqx.filter_jit
    def step_distill_disc_habit(p_st, phi, tgt_probs, efe_adv):
        return distill_efe_to_discrete_habit(
            p_st, pol_optim, phi, tgt_probs, config=pol_cfg,
            distill_weight=float(args.efe_distill_weight),
            efe_advantage=efe_adv,
        )

    @eqx.filter_jit
    def step_act_cont_policy(cp_st, o_j, y_after, y_prior, i_j, z_vec, rng_k, noise_scale, update_norm: bool, eval_mode: bool):
        belief = _compact_belief(o_j, y_after, y_prior, i_j, z_vec)
        return act_bayesian_continuous_habitual_policy(
            cp_st,
            features=belief,
            config=cpol_cfg,
            key=rng_k,
            explore_eps=jnp.asarray(0.0, dtype=jnp.float32),
            prior_raw_u=None,
            explore_noise_scale=noise_scale,
            update_norm=update_norm,
            greedy=eval_mode,
        )

    @eqx.filter_jit
    def step_update_cont_policy(cp_st, phi, raw_u, tgs_m, v_ref, beh_mu, beh_std, kl_prior_c, prior_u):
        return update_bayesian_continuous_habitual_policy(
            cp_st,
            cpol_optim,
            phi,
            raw_u,
            tgs_m,
            config=cpol_cfg,
            value_preds_at_t=v_ref,
            behavior_mu=beh_mu,
            behavior_std=beh_std,
            kl_prior_coef=kl_prior_c,
            prior_raw_u=prior_u,
        )

    # Differentiable Active Inference visual road-ahead patches (hood, mid, and top-of-windshield sightline)
    hood_y0, hood_y1 = int(round(obs_size * 52 / 84)), int(round(obs_size * 64 / 84))
    hood_x0, hood_x1 = int(round(obs_size * 34 / 84)), int(round(obs_size * 50 / 84))
    far_y0, far_y1 = int(round(obs_size * 28 / 84)), int(round(obs_size * 50 / 84))
    ahead_y0, ahead_y1 = int(round(obs_size * 8 / 84)), int(round(obs_size * 28 / 84))
    ahead_x0, ahead_x1 = int(round(obs_size * 32 / 84)), int(round(obs_size * 52 / 84))

    def _road_goal_salience(obs_chw):
        rgb = obs_chw + 0.5
        hood = rgb[:, hood_y0:hood_y1, hood_x0:hood_x1]
        far = rgb[:, far_y0:far_y1, hood_x0:hood_x1]
        hood_g = jax.nn.sigmoid(14.0 * (hood[1] - jnp.maximum(hood[0], hood[2]) - 0.06))
        far_g = jax.nn.sigmoid(14.0 * (far[1] - jnp.maximum(far[0], far[2]) - 0.06))
        return 0.65 * (1.0 - jnp.mean(hood_g)) + 0.35 * (1.0 - jnp.mean(far_g))

    @eqx.filter_jit
    def compute_next_att_gains(out_curr, o_j):
        att_d = compute_pbn_attention_gains(
            out_curr,
            model.config.names,
            goal_salience_fn=_road_goal_salience,
            x_curr=o_j,
        )
        return tuple(att_d[n] for n in model.config.names)

    def _mh_intero_risk(fc_dict):
        # Score BOTH predicted (3, 7, 7) visual road-ahead corridor AND interoception across MH heads!
        costs = []
        for fc in fc_dict.values():
            rgb7 = jnp.reshape(fc.mean[: 3 * 7 * 7], (3, 7, 7)) + 0.5
            hood7 = rgb7[:, 4:6, 2:5]
            far7 = rgb7[:, 2:4, 2:5]
            hood_g = jax.nn.sigmoid(14.0 * (hood7[1] - jnp.maximum(hood7[0], hood7[2]) - 0.06))
            far_g = jax.nn.sigmoid(14.0 * (far7[1] - jnp.maximum(far7[0], far7[2]) - 0.06))
            vis_on_t = 0.65 * (1.0 - jnp.mean(hood_g)) + 0.35 * (1.0 - jnp.mean(far_g))
            i_mh = fc.mean[-3:]  # last 3 dims of 150-D target are intero [progress, speed, on_track]
            on_t = 0.50 * jnp.clip(i_mh[2], 0.0, 1.0) + 0.50 * vis_on_t
            spd_n = jnp.clip(i_mh[1], 0.0, 1.2)
            costs.append(-(1.0 * i_mh[0] + 0.85 * spd_n * on_t + 0.35 * on_t))
        return jnp.mean(jnp.stack(costs))

    @eqx.filter_jit
    def step_act_cont_latent_efe(m, h_st, cp_st, ens, mh, o_j, prev_cem_mean, habit_mean_act, has_prev, rng_k):
        """Fast latent-space System-2 continuous Active Inference planner fusing
        latent interoception, explicit (3, 7, 7) visual road-ahead MH shortcut,
        and Bayesian multi-horizon critic terminal bootstrapping."""
        def risk_latent_intero(ro):
            i = ro.intero_mean  # (H, 3)
            on_trk = jnp.clip(i[:, 2], 0.0, 1.0)
            speed_norm = jnp.clip(i[:, 1], 0.0, 1.2)
            return -(1.00 * i[:, 0] + 0.85 * speed_norm * on_trk + 0.35 * on_trk)

        def term_latent_critic_cost(ro):
            z_end = ro.latent_mean[-1]
            i_end = ro.intero_mean[-1]
            if args.belief_mode == "latent":
                belief_end = extract_pbn_latent_belief(
                    z_end, obs_err=jnp.zeros_like(o_j), intero=i_end, err_pool_shape=err_belief_hw
                )
            else:
                # Reconstruct terminal 14x14 RGB cheaply from MH h=1 head (zero conv decoder pass!)
                fc_h = predict_pbn_multihorizon(mh, z_end)
                first_h = mh.horizons[0]
                rgb7 = jnp.reshape(fc_h[first_h].mean[: 3 * 7 * 7], (3, 7, 7))
                rgb14 = jnp.repeat(jnp.repeat(rgb7, 2, axis=1), 2, axis=2)  # (3, 14, 14)
                belief_end = _compact_belief(rgb14, rgb14, rgb14, i_end, z_end)
            _, phi_end = apply_running_feature_norm(
                cp_st.norm, belief_end, update=False, decay=cpol_cfg.norm_decay, eps=cpol_cfg.norm_eps,
            )
            v_end = predict_bayesian_linear_head(cp_st.critic, phi_end, cp_st.critic_config).mean
            hw = jnp.asarray(cp_st.horizon_weights, dtype=v_end.dtype)
            return -0.25 * jnp.sum(hw * v_end)

        hab_tile = jnp.broadcast_to(habit_mean_act[None, :], (args.efe_horizon, CONT_ACTION_DIM))
        shifted = jnp.concatenate([prev_cem_mean[1:], habit_mean_act[None, :]], axis=0)
        init_mean = jnp.where(has_prev, 0.5 * shifted + 0.5 * hab_tile, hab_tile)
        plan = plan_pbn_latent_continuous_efe(
            ens,
            h_st.prev_z,
            horizon=args.efe_horizon,
            action_low=cont_low_j,
            action_high=cont_high_j,
            n_samples=args.efe_cem_candidates,
            n_elites=max(4, args.efe_cem_candidates // 4),
            n_iters=args.efe_cem_iters,
            init_mean=init_mean,
            init_std=cont_cem_std_j,
            risk_fn=risk_latent_intero,
            terminal_value_fn=term_latent_critic_cost,
            multihorizon_state=mh,
            mh_risk_fn=_mh_intero_risk,
            weights=latent_efe_weights,
            hier_state=h_st if args.use_3tier else None,
            hier_config=hcfg if args.use_3tier else None,
            model_for_key=m if args.use_3tier else None,
            key=rng_k,
        )
        # Baseline EFE of the System-1 habitual action for advantage-gated distillation
        hab_ro = rollout_pbn_latent_imagination(
            ens,
            h_st.prev_z,
            horizon=args.efe_horizon,
            control_seq=hab_tile,
            hier_state=h_st if args.use_3tier else None,
            hier_config=hcfg if args.use_3tier else None,
            model_for_key=m if args.use_3tier else None,
        )
        hab_efe = compute_pbn_latent_efe(
            hab_ro,
            risk_fn=risk_latent_intero,
            terminal_value_fn=term_latent_critic_cost,
            multihorizon_state=mh,
            mh_risk_fn=_mh_intero_risk,
            mh_action_summary=habit_mean_act,
            weights=latent_efe_weights,
        )
        efe_adv = jax.nn.relu(hab_efe.total_efe - plan.best_efe.total_efe)
        return plan.plan_mean, plan.best_sequence, efe_adv

    @eqx.filter_jit
    def step_act_cont_efe(m, h_st, cp_st, mh, o_j, prev_cem_mean, habit_mean_act, has_prev, mh_w, rng_k):
        """Warm-started System-2 continuous `plan_pbn_continuous_efe` fusing PBN's multi-scale
        imagined interoception, full-windshield visual road-ahead & hairpin sightline braking,
        Bayesian critic bootstrap, and optional far-horizon `PbnMultiHorizonState` shortcut."""
        def risk_visual_and_intero(ro):
            # Sightline-gated forward-progress Active Inference preference:
            # - Straightaway (on_trk=1, sightline=1): rewards full speed (+0.85 * speed_norm).
            # - Hairpin / tight corner ahead (ahead_top turns grass -> sightline drops):
            #   penalises excess speed^2 so CEM brakes BEFORE turn-in instead of spinning out!
            i = ro.intero_mean  # (H, 3) = [reward/5, speed/50, on_track]
            obs_rgb = ro.obs_mean + 0.5  # (H, 3, S, S) in [0, 1]
            hood = obs_rgb[:, :, hood_y0:hood_y1, hood_x0:hood_x1]
            far = obs_rgb[:, :, far_y0:far_y1, hood_x0:hood_x1]
            ahead = obs_rgb[:, :, ahead_y0:ahead_y1, ahead_x0:ahead_x1]
            hood_grass = jax.nn.sigmoid(14.0 * (hood[:, 1] - jnp.maximum(hood[:, 0], hood[:, 2]) - 0.06))
            far_grass = jax.nn.sigmoid(14.0 * (far[:, 1] - jnp.maximum(far[:, 0], far[:, 2]) - 0.06))
            ahead_grass = jax.nn.sigmoid(14.0 * (ahead[:, 1] - jnp.maximum(ahead[:, 0], ahead[:, 2]) - 0.06))
            vis_on_track = 0.65 * (1.0 - jnp.mean(hood_grass, axis=(1, 2))) + 0.35 * (1.0 - jnp.mean(far_grass, axis=(1, 2)))
            sightline = 1.0 - jnp.mean(ahead_grass, axis=(1, 2))
            on_trk = 0.50 * jnp.clip(i[:, 2], 0.0, 1.0) + 0.50 * vis_on_track
            speed_norm = jnp.clip(i[:, 1], 0.0, 1.5)
            clear_ahead = on_trk * sightline
            safe_speed = 0.85 * speed_norm * on_trk * (0.35 + 0.65 * sightline) - 0.50 * (speed_norm ** 2) * (1.0 - clear_ahead)
            util = 1.00 * i[:, 0] + safe_speed + 0.35 * on_trk
            return -util

        def term_critic_cost(ro):
            # Evaluate Bayesian multi-horizon critic + far-horizon MH shortcut at terminal imagined frame!
            o_end = ro.obs_mean[-1]
            o_prev = ro.obs_mean[-2] if ro.obs_mean.shape[0] >= 2 else o_j
            i_end = ro.intero_mean[-1]
            z_end = ro.terminal_packed_latent if ro.terminal_packed_latent is not None else h_st.prev_z
            belief_end = _compact_belief(o_end, o_end, o_prev, i_end, z_end)
            _, phi_end = apply_running_feature_norm(
                cp_st.norm, belief_end, update=False, decay=cpol_cfg.norm_decay, eps=cpol_cfg.norm_eps,
            )
            v_end = predict_bayesian_linear_head(cp_st.critic, phi_end, cp_st.critic_config).mean
            hw = jnp.asarray(cp_st.horizon_weights, dtype=v_end.dtype)
            cost = -0.25 * jnp.sum(hw * v_end)
            # Far-horizon (+h=6, +h=16) visual+interoception shortcut beyond the H-step conv rollout
            fc_mh = predict_pbn_multihorizon(mh, z_end)
            far_hs = {h: fc_mh[h] for h in mh.horizons[-2:]}
            cost = cost + mh_w * _mh_intero_risk(far_hs)
            return cost

        hab_tile = jnp.broadcast_to(habit_mean_act[None, :], (args.efe_horizon, CONT_ACTION_DIM))
        shifted = jnp.concatenate([prev_cem_mean[1:], habit_mean_act[None, :]], axis=0)
        init_mean = jnp.where(has_prev, 0.5 * shifted + 0.5 * hab_tile, hab_tile)
        plan = plan_pbn_continuous_efe(
            m,
            h_st.tick_state.pbn_state,
            horizon=args.efe_horizon,
            x_init=o_j,
            action_low=cont_low_j,
            action_high=cont_high_j,
            n_particles=eff_efe_particles,
            mc_dropout=use_mc_roll,
            n_samples=args.efe_cem_candidates,
            n_elites=max(4, args.efe_cem_candidates // 4),
            n_iters=args.efe_cem_iters,
            init_mean=init_mean,
            init_std=cont_cem_std_j,
            risk_fn=risk_visual_and_intero,
            terminal_value_fn=term_critic_cost,
            weights=efe_weights_cont,
            hier_state=h_st if args.use_3tier else None,
            hier_config=hcfg if args.use_3tier else None,
            latent_levels=latent_levels if args.use_3tier else None,
            key=rng_k,
        )
        return plan.plan_mean, plan.best_sequence

    @eqx.filter_jit
    def imagine_cont_sequence_frames(m, h_st, o_j, ctrl_seq, rng_k):
        """Open-loop PBN MC-dropout imagination rollout for `(H, 3)` controls -> `(H, 3, obs_size, obs_size)`."""
        roll = rollout_pbn_imagination(
            m,
            h_st.tick_state.pbn_state,
            horizon=ctrl_seq.shape[0],
            control_seq=ctrl_seq,
            x_init=o_j,
            n_particles=args.efe_particles,
            mc_dropout=use_mc_roll,
            hier_state=h_st if args.use_3tier else None,
            hier_config=hcfg if args.use_3tier else None,
            latent_levels=latent_levels if args.use_3tier else None,
            key=rng_k,
        )
        return roll.obs_mean

    @eqx.filter_jit
    def step_act_policy(p_st, o_j, y_after, y_prior, i_j, z_vec, rng_k, eps, update_norm: bool, eval_mode: bool):
        belief = _compact_belief(o_j, y_after, y_prior, i_j, z_vec)
        p_out, phi, logits, probs, vals, act_train = act_bayesian_habitual_policy(
            p_st,
            features=belief,
            config=pol_cfg,
            key=rng_k,
            explore_eps=eps,
            prior_probs=gas_prior,
            update_norm=update_norm,
            greedy=args.greedy_eval if eval_mode else False,
        )
        if eval_mode and not args.greedy_eval:
            sharp_logits = logits / max(float(args.eval_temperature), 1e-3)
            act_eval = jr.categorical(rng_k, sharp_logits)
            return p_out, phi, logits, jax.nn.softmax(sharp_logits), vals, act_eval
        return p_out, phi, logits, probs, vals, act_train

    @eqx.filter_jit
    def step_update_policy(p_st, phi, a_idx, tgs_m, v_ref):
        return update_bayesian_habitual_policy(
            p_st,
            pol_optim,
            phi,
            a_idx,
            tgs_m,
            config=pol_cfg,
            value_preds_at_t=v_ref,
        )

    @eqx.filter_jit
    def step_act_habit_and_gate(
        p_st, meta_st, inter_st, o_j, y_after, y_prior, intero_j, z_vec,
        surp_z, curr_realised_efe, rng_k, eps, efe_weight, update_norm: bool, eval_mode: bool,
    ):
        belief = _compact_belief(o_j, y_after, y_prior, intero_j, z_vec)
        p_st, phi, habit_logits, _, v_cur, _ = act_bayesian_habitual_policy(
            p_st, features=belief, config=pol_cfg, key=rng_k, update_norm=update_norm, greedy=True,
        )
        habit_probs = jax.nn.softmax(habit_logits)
        meta_m3, dec_m3 = decide_meta_control(
            meta_st, habit_probs, surprise_z=surp_z, delib_efe_per_action=None, config=meta_cfg,
        )
        inter_trig = check_intermittent_replan_trigger(
            inter_st, inter_cfg, curr_suffix_mean_efe=curr_realised_efe,
        )
        habit_confident = (jnp.max(habit_probs) - (1.0 / NUM_ACTIONS)) > 0.50
        wm_ready = efe_weight > 0.05
        if args.use_cognitive_control:
            need_replan = (
                ((~inter_trig.in_refractory) & ((dec_m3.mode > 0) | inter_trig.efe_triggered))
                | (inter_trig.should_replan & (~habit_confident))
            )
            should_delib = wm_ready & need_replan
        else:
            should_delib = wm_ready

        _, inter_adv = advance_intermittent_plan(inter_st)
        if eval_mode:
            if args.greedy_eval:
                fast_act = jnp.argmax(habit_logits).astype(jnp.int32)
                fast_probs = habit_probs
            else:
                sharp = habit_logits / max(float(args.eval_temperature), 1e-3)
                fast_act = jr.categorical(jr.fold_in(rng_k, 1), sharp).astype(jnp.int32)
                fast_probs = jax.nn.softmax(sharp)
        else:
            mixed = (1.0 - eps) * habit_probs + eps * gas_prior
            fast_act = jr.categorical(jr.fold_in(rng_k, 1), jnp.log(jnp.maximum(mixed, 1e-8))).astype(jnp.int32)
            fast_probs = habit_probs

        fast_seq = jnp.full((args.efe_horizon,), fast_act, dtype=jnp.int32)
        return (
            p_st, meta_m3, inter_adv, phi, habit_logits, habit_probs, v_cur,
            should_delib, fast_act, fast_probs, fast_seq,
        )

    @eqx.filter_jit
    def step_act_efe_delib(
        m, h_st, ens, mh, o_j, cem_state, meta_st, inter_st,
        habit_logits, habit_probs, surp_z, rng_k, eps, efe_weight, eval_mode: bool,
    ):
        def risk_intero_disc(ro):
            i = ro.intero_mean  # (H, 3)
            return -(0.55 * i[:, 0] + 0.15 * i[:, 1] + 0.25 * i[:, 2])

        if args.imagination_mode == "latent" and ens is not None:
            plan = plan_pbn_latent_discrete_efe(
                ens,
                h_st.prev_z,
                num_actions=NUM_ACTIONS,
                horizon=args.efe_horizon,
                extra_control=jnp.full((NUM_ACTIONS,), 1.0 / NUM_ACTIONS, dtype=jnp.float32),
                beta=args.efe_beta,
                max_exact_policies=64,
                n_cem_samples=args.efe_cem_candidates,
                n_cem_elites=max(4, args.efe_cem_candidates // 4),
                n_cem_iters=args.efe_cem_iters,
                cem_state=cem_state,
                habit_logits=habit_logits,
                risk_fn=risk_intero_disc,
                multihorizon_state=mh,
                mh_risk_fn=_mh_intero_risk,
                weights=latent_efe_weights,
                hier_state=h_st if args.use_3tier else None,
                hier_config=hcfg if args.use_3tier else None,
                model_for_key=m if args.use_3tier else None,
                key=rng_k,
            )
        else:
            plan = plan_pbn_discrete_efe(
                m,
                h_st.tick_state.pbn_state,
                num_actions=NUM_ACTIONS,
                horizon=args.efe_horizon,
                x_init=o_j,
                n_particles=args.efe_particles,
                mc_dropout=use_mc_roll,
                extra_control=jnp.full((NUM_ACTIONS,), 1.0 / NUM_ACTIONS, dtype=jnp.float32),
                beta=args.efe_beta,
                max_exact_policies=64,
                n_cem_samples=args.efe_cem_candidates,
                n_cem_elites=max(4, args.efe_cem_candidates // 4),
                n_cem_iters=args.efe_cem_iters,
                cem_state=cem_state,
                habit_logits=habit_logits,
                risk_fn=risk_intero_disc,
                weights=efe_weights_disc,
                hier_state=h_st if args.use_3tier else None,
                hier_config=hcfg if args.use_3tier else None,
                latent_levels=latent_levels if args.use_3tier else None,
                key=rng_k,
            )
        next_cem = cem_state if plan.cem_state is None else plan.cem_state
        efe_centered = plan.action_efe - jnp.mean(plan.action_efe)

        if args.use_cognitive_control:
            meta_next, dec = decide_meta_control(
                meta_st,
                habit_probs,
                surprise_z=surp_z,
                delib_efe_per_action=(efe_weight * float(args.efe_beta)) * efe_centered,
                config=meta_cfg,
            )
            combined_logits = jnp.log(jnp.maximum(dec.action_probs, 1e-8))
            probs = dec.action_probs
            mode = dec.mode
        else:
            meta_next = meta_st
            combined_logits = jax.nn.log_softmax(habit_logits) - (efe_weight * float(args.efe_beta)) * efe_centered
            probs = jax.nn.softmax(combined_logits)
            mode = jnp.asarray(1, dtype=jnp.int32)

        exp_step_efe = jnp.sum(probs * plan.action_efe) / float(max(args.efe_horizon, 1))
        step_efes = jnp.full((args.efe_horizon,), exp_step_efe, dtype=jnp.float32)
        _, inter_next = commit_intermittent_plan(inter_st, plan.best_sequence.astype(jnp.int32), step_efes)

        if eval_mode:
            if args.greedy_eval:
                act = jnp.argmax(combined_logits)
                return next_cem, meta_next, inter_next, probs, act, plan.best_sequence, mode
            sharp_logits = combined_logits / max(float(args.eval_temperature), 1e-3)
            act = jr.categorical(jr.fold_in(rng_k, 1), sharp_logits)
            return next_cem, meta_next, inter_next, jax.nn.softmax(sharp_logits), act, plan.best_sequence, mode
        mixed = (1.0 - eps) * probs + eps * gas_prior
        act = jr.categorical(jr.fold_in(rng_k, 1), jnp.log(jnp.maximum(mixed, 1e-8)))
        return next_cem, meta_next, inter_next, probs, act, plan.best_sequence, mode

    @eqx.filter_jit
    def step_act_pbn_bank(bk, z_vec, rng_k, eps, greedy: bool):
        act, probs, _, igs = select_pbn_bayesian_action(
            bk,
            z_vec,
            epistemic_weight=0.0 if greedy else float(args.w_param_ig),
            beta=float(args.bank_beta),
            deterministic=greedy,
            key=rng_k,
        )
        if greedy:
            return act, probs, jnp.mean(igs)
        mixed = (1.0 - eps) * probs + eps * gas_prior
        return jr.categorical(rng_k, jnp.log(jnp.maximum(mixed, 1e-8))), probs, jnp.mean(igs)

    @eqx.filter_jit
    def step_update_pbn_bank(bk, z_vec, a_idx, outcome_1, ep_id):
        return update_pbn_bayesian_controller(bk, z_vec, a_idx, outcome_1, episode_id=ep_id)

    @eqx.filter_jit
    def imagine_disc_sequence_frames(m, h_st, o_j, seq_ints, rng_k):
        """Open-loop PBN imagination rollout for discrete sequence -> `(H, 3, obs_size, obs_size)`."""
        ctrl_seq = sequences_to_control(
            seq_ints[None, :],
            NUM_ACTIONS,
            extra_control=jnp.full((NUM_ACTIONS,), 1.0 / NUM_ACTIONS, dtype=jnp.float32),
        )[0]
        roll = rollout_pbn_imagination(
            m,
            h_st.tick_state.pbn_state,
            horizon=ctrl_seq.shape[0],
            control_seq=ctrl_seq,
            x_init=o_j,
            n_particles=args.efe_particles,
            mc_dropout=use_mc_roll,
            hier_state=h_st if args.use_3tier else None,
            hier_config=hcfg if args.use_3tier else None,
            latent_levels=latent_levels if args.use_3tier else None,
            key=rng_k,
        )
        return roll.obs_mean

    @eqx.filter_jit
    def predict_mh_far_rgb(mh, z_vec, ctrl_next):
        """Explicit non-rollout multi-horizon `(3, 7, 7)` RGB forecast at `max_mh` steps ahead."""
        fc = predict_pbn_multihorizon(mh, z_vec, action_summaries={max_mh: ctrl_next})
        return jnp.reshape(fc[max_mh].mean[: 3 * 7 * 7], (3, 7, 7))

    @eqx.filter_jit
    def step_mh_forecaster(mh, z_vec, ctrl_next, o_t, i_t, ep_id, do_update: bool):
        tgt = downsample_mh_target(o_t, i_t)
        buf = mh.buffer
        cap = buf.capacity
        mses = []
        for idx, h in enumerate(mh.horizons):
            anc_slot = (buf.write_idx - h) % cap
            valid = (buf.count >= h) & (buf.episode_ids[anc_slot] == ep_id)
            z_anc = buf.latents[anc_slot]
            offsets = (buf.write_idx - h + jnp.arange(h)) % cap
            u_avg = jnp.mean(buf.controls[offsets, : mh.action_dim], axis=0) if mh.action_dim > 0 else None
            fc_h = predict_pbn_multihorizon(mh, z_anc, action_summaries={h: u_avg} if u_avg is not None else None)[h]
            mses.append(jnp.where(valid, jnp.mean((tgt - fc_h.mean) ** 2), 0.0))
        if do_update:
            mh = update_pbn_multihorizon(mh, z_vec, tgt, control_input=ctrl_next, episode_id=ep_id)
        else:
            # Push buffer only during eval without mutating Bayesian head weights
            w_idx = buf.write_idx
            ctrl_pad = jnp.reshape(ctrl_next, (mh.action_dim,)) if mh.action_dim > 0 else jnp.zeros((1,), dtype=z_vec.dtype)
            buf_next = eqx.tree_at(
                lambda b: (b.latents, b.controls, b.episode_ids, b.write_idx, b.count),
                buf,
                (
                    buf.latents.at[w_idx].set(z_vec),
                    buf.controls.at[w_idx].set(ctrl_pad),
                    buf.episode_ids.at[w_idx].set(ep_id),
                    (w_idx + jnp.asarray(1, dtype=jnp.int32)) % cap,
                    jnp.minimum(buf.count + jnp.asarray(1, dtype=jnp.int32), jnp.asarray(cap, dtype=jnp.int32)),
                ),
            )
            mh = eqx.tree_at(lambda m_: m_.buffer, mh, buf_next)
        return mh, jnp.stack(mses)

    # ---- Evaluation helper (renders live AND saves .mp4 & counterfactual .png!) ---- #
    def evaluate(ep_completed: int, viewer: LiveFrameViewer, eval_env: CarRacingWrapper):
        eval_key = jr.PRNGKey(int(args.seed) + 999_999 + int(ep_completed))
        eval_rets, eval_speeds, eval_ontrack = [], [], []
        eval_t1, eval_comb, eval_t2, eval_t3, eval_trust = [], [], [], [], []
        eval_t25, eval_vig, eval_delib, eval_m1, eval_dp_budgets = [], [], [], [], []
        eval_mh_list, action_counts = [], np.zeros(NUM_ACTIONS, dtype=np.int64)
        cont_actions_log: List[np.ndarray] = []
        saved_paths: List[Path] = []
        imag_h = args.efe_horizon if args.controller == "efe" else args.imagination_horizon
        lat_dim_inter = int(hier.wmcahn.values.shape[1])

        for idx in range(args.eval_episodes):
            track_seed = 10_000 + idx  # identical fixed unseen tracks as GraphModel script!
            o_np, i_np, rgb0 = eval_env.reset(track_seed)
            h_eval = reset_pbn_hierarchy_episode(hier, model, latent_levels, hcfg)
            att_eval = _unit_att_gains(model)
            mh_eval = mh_state
            cem_eval = init_discrete_cem_state(NUM_ACTIONS, args.efe_horizon)
            cont_cem_eval = jnp.zeros((args.efe_horizon, CONT_ACTION_DIM), dtype=jnp.float32)
            meta_eval = meta_state
            inter_eval = init_intermittent_plan_state(
                args.efe_horizon, (), lat_dim_inter, action_dtype=jnp.int32,
            )
            ctrl = jnp.zeros((ctrl_dim,), dtype=jnp.float32)
            ep_id = jnp.asarray(10_000 + idx, dtype=jnp.int32)
            video_frames: List[np.ndarray] = [rgb0] if (rgb0 is not None and idx == 0) else []
            imag_frames: List[np.ndarray] = []
            cf_saved_path: Optional[Path] = None
            if idx == 0 and rgb0 is not None:
                viewer.show(rgb0, caption=f"pc-nox PBN CarRacing Eval | Ep {ep_completed} | Track {idx + 1}")

            ep_ret = 0.0
            speeds, ontracks = [], []
            for st_i in range(args.max_steps):
                eval_key, ks, ka, ki = jr.split(eval_key, 4)
                o_j, i_j = jnp.asarray(o_np), jnp.asarray(i_np)
                _, _, h_eval, info, out_eval = pbn_step_fn(
                    model, None, h_eval, o_j,
                    control_input=ctrl, attention_gains=att_eval, intero_target=i_j,
                    update_memory=False, key=ks,
                )
                if args.enable_internal_attention and out_eval is not None:
                    att_eval = compute_next_att_gains(out_eval, o_j)
                if args.continuous:
                    _, _, mean_pedal, _, _, _, act_pedal = step_act_cont_policy(
                        cpol_state, o_j, info["y_hat_after"], info["y_hat_combined"], i_j, h_eval.prev_z,
                        ka, jnp.asarray(0.0, dtype=jnp.float32), False, True,
                    )
                    mean_car = pedal_to_car_action(mean_pedal)
                    efe_w_eval = min(1.0, max(0, ep_completed - 8) / 20.0)
                    w_blend = efe_w_eval * float(args.cont_efe_blend)
                    if args.controller == "efe" and w_blend > 1e-3:
                        if args.imagination_mode == "latent" and latent_ens is not None:
                            cont_cem_eval, best_cont_seq, _ = step_act_cont_latent_efe(
                                model, h_eval, cpol_state, latent_ens, mh_eval, o_j, cont_cem_eval, mean_car,
                                jnp.asarray(st_i > 0), ka,
                            )
                        else:
                            mh_w_eval = jnp.asarray(
                                float(args.w_mh_shortcut_pixel) * min(1.0, max(0, ep_completed - 15) / 25.0),
                                dtype=jnp.float32,
                            )
                            cont_cem_eval, best_cont_seq = step_act_cont_efe(
                                model, h_eval, cpol_state, mh_eval, o_j, cont_cem_eval, mean_car,
                                jnp.asarray(st_i > 0), mh_w_eval, ka,
                            )
                        cem_pedal0 = car_action_to_pedal(best_cont_seq[0])
                        pedal_exec = jnp.clip((1.0 - w_blend) * act_pedal + w_blend * cem_pedal0, -1.0, 1.0)
                        act_j = pedal_to_car_action(pedal_exec)
                        eval_delib.append(1.0)
                    else:
                        act_j = pedal_to_car_action(act_pedal)
                        best_cont_seq = jnp.broadcast_to(act_j[None, :], (imag_h, CONT_ACTION_DIM))
                        eval_delib.append(0.0)
                    env_action = np.asarray(act_j, dtype=np.float32)
                    cont_actions_log.append(env_action)
                    next_ctrl = act_j
                else:
                    if args.controller == "efe":
                        efe_w_eval = jnp.asarray(min(1.0, ep_completed / 20.0), dtype=jnp.float32)
                        realised_efe = -(0.55 * i_j[0] + 0.15 * i_j[1] + 0.25 * i_j[2])
                        (
                            _, meta_m3, inter_adv, _, hab_l, hab_p, _,
                            do_delib, fast_a, fast_p, fast_seq,
                        ) = step_act_habit_and_gate(
                            pol_state, meta_eval, inter_eval,
                            o_j, info["y_hat_after"], info["y_hat_combined"], i_j, h_eval.prev_z,
                            info["surprise_z"], realised_efe,
                            ka, jnp.asarray(0.0), efe_w_eval, False, True,
                        )
                        if bool(do_delib):
                            cem_eval, meta_eval, inter_eval, probs, a_j, best_seq, mode_j = step_act_efe_delib(
                                model, h_eval, latent_ens, mh_eval, o_j, cem_eval, meta_eval, inter_eval,
                                hab_l, hab_p, info["surprise_z"], ka, jnp.asarray(0.0), efe_w_eval, True,
                            )
                            eval_delib.append(1.0)
                            eval_m1.append(1.0 if int(mode_j) == 2 else 0.0)
                        else:
                            meta_eval, inter_eval = meta_m3, inter_adv
                            a_j, probs, best_seq = fast_a, fast_p, fast_seq
                            eval_delib.append(0.0)
                            eval_m1.append(0.0)
                    elif args.controller == "bank":
                        a_j, probs, _ = step_act_pbn_bank(pbn_bank, h_eval.prev_z, ka, jnp.asarray(0.0), True)
                        best_seq = jnp.full((imag_h,), a_j, dtype=jnp.int32)
                    else:
                        _, _, _, probs, _, a_j = step_act_policy(
                            pol_state, o_j, info["y_hat_after"], info["y_hat_combined"], i_j, h_eval.prev_z,
                            ka, jnp.asarray(0.0), False, True,
                        )
                        best_seq = jnp.full((imag_h,), a_j, dtype=jnp.int32)
                    a = int(a_j)
                    action_counts[a] += 1
                    env_action = a
                    next_ctrl = encode_discrete_action(a, NUM_ACTIONS, extra_features=probs)

                mh_eval, mh_mse = step_mh_forecaster(mh_eval, h_eval.prev_z, next_ctrl, o_j, i_j, ep_id, False)

                # Capture visual imagination strip & counterfactual storyboard on track 0
                if idx == 0 and args.save_imagination:
                    if args.continuous:
                        imag_rgb = np.asarray(imagine_cont_sequence_frames(model, h_eval, o_j, best_cont_seq, ki))
                    else:
                        imag_rgb = np.asarray(imagine_disc_sequence_frames(model, h_eval, o_j, best_seq, ki))
                    mh_far_rgb = np.asarray(predict_mh_far_rgb(mh_eval, h_eval.prev_z, next_ctrl))
                    imag_frames.append(
                        make_imagination_strip(o_np, np.asarray(info["y_hat_combined"]), imag_rgb, mh_far_rgb)
                    )
                    is_good_cf_frame = (st_i >= 14 and float(i_np[2]) >= 0.55 and float(i_np[1]) >= 0.30)
                    is_fallback_cf_frame = (st_i == min(30, max(args.max_steps // 2, 1)))
                    if cf_saved_path is None and (is_good_cf_frame or is_fallback_cf_frame):
                        cf_h = max(imag_h, args.imagination_horizon)
                        cf_rows = []
                        if args.continuous:
                            cf_specs = (
                                ("Left+Gas", (-0.75, 0.25, 0.0)),
                                ("Straight Gas", (0.0, 0.35, 0.0)),
                                ("Right+Gas", (0.75, 0.25, 0.0)),
                                ("Hard Brake", (0.0, 0.0, 0.80)),
                            )
                            for ci, (cf_name, cf_vec) in enumerate(cf_specs):
                                cf_seq = jnp.broadcast_to(
                                    jnp.asarray(cf_vec, dtype=jnp.float32)[None, :], (cf_h, CONT_ACTION_DIM)
                                )
                                cf_roll = np.asarray(
                                    imagine_cont_sequence_frames(model, h_eval, o_j, cf_seq, jr.fold_in(ki, ci + 1))
                                )
                                cf_rows.append((cf_name, cf_roll))
                        else:
                            for cf_name, cf_a in (("Left (a=2)", 2), ("Gas (a=3)", 3), ("Right (a=1)", 1)):
                                cf_seq = jnp.full((cf_h,), cf_a, dtype=jnp.int32)
                                cf_roll = np.asarray(
                                    imagine_disc_sequence_frames(model, h_eval, o_j, cf_seq, jr.fold_in(ki, cf_a))
                                )
                                cf_rows.append((cf_name, cf_roll))
                        cf_saved_path = save_counterfactual_storyboard(
                            o_np,
                            cf_rows,
                            run_dir / "videos" / f"eval_ep{ep_completed:04d}_counterfactual.png",
                            title=f"pc-nox PBN Counterfactual Imagination ({obs_size}x{obs_size}) | Ep {ep_completed}, Step {st_i}",
                        )
                        if cf_saved_path is not None:
                            saved_paths.append(cf_saved_path)

                if st_i >= 1:
                    eval_t1.append(float(info["tier1_mse"]))
                    eval_comb.append(float(info["combined_mse"]))
                    eval_t2.append(1.0 if int(info["active_tier"]) == 1 else 0.0)
                    eval_t3.append(1.0 if int(info["active_tier"]) == 2 else 0.0)
                    eval_trust.append(float(info["tier3_trust"]))
                    if "tier25_mse" in info:
                        eval_t25.append(float(info["tier25_mse"]))
                    if "vigilance_scale" in info:
                        eval_vig.append(float(info["vigilance_scale"]))
                    if "dp_active_budget" in info:
                        eval_dp_budgets.append(float(info["dp_active_budget"]))
                if st_i >= max_mh:
                    eval_mh_list.append(np.asarray(mh_mse))

                o_np, i_np, raw_r, _, term, trunc, spd, rgbs = eval_env.step(env_action)
                ctrl = next_ctrl
                ep_ret += raw_r
                speeds.append(spd)
                ontracks.append(float(i_np[2]))
                if idx == 0 and rgbs:
                    if args.save_videos:
                        video_frames.extend(rgbs)
                    viewer.show(rgbs[-1], caption=f"pc-nox PBN CarRacing Eval | Ep {ep_completed} | Ret {ep_ret:.1f}")
                if term or trunc:
                    break

            eval_rets.append(ep_ret)
            eval_speeds.append(float(np.mean(speeds)) if speeds else 0.0)
            eval_ontrack.append(float(np.mean(ontracks)) if ontracks else 0.0)

            if idx == 0 and args.save_videos and video_frames:
                vid_out = save_video(video_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}.mp4", fps=30)
                if vid_out is not None:
                    saved_paths.append(vid_out)
            if idx == 0 and args.save_imagination and imag_frames:
                imag_fps = max(6, round(30 / max(args.action_repeat, 1)))
                imag_out = save_video(imag_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}_imagination.mp4", fps=imag_fps)
                if imag_out is not None:
                    saved_paths.append(imag_out)

        act_dist = np.round(action_counts / max(action_counts.sum(), 1), 2).tolist()
        mh_mean = np.mean(np.asarray(eval_mh_list), axis=0) if eval_mh_list else np.zeros(len(mh_horizons))
        mh_str = ", ".join(f"h={h}:{v:.4f}" for h, v in zip(mh_horizons, mh_mean))
        print(
            f"\n  [EVAL @ ep {ep_completed:4d}] mean return {np.mean(eval_rets):+6.1f} "
            f"| tracks {[round(r, 1) for r in eval_rets]} "
            f"| speed {np.mean(eval_speeds):4.1f} | on_track {np.mean(eval_ontrack):.2f}",
            flush=True,
        )
        extra_diag = []
        if eval_t25:
            extra_diag.append(f"T2.5={np.mean(eval_t25):.4f}")
        if eval_vig:
            extra_diag.append(f"vig={np.mean(eval_vig):.2f}")
        if eval_delib:
            if eval_m1:
                extra_diag.append(f"delib={100.0 * np.mean(eval_delib):.0f}%(M1={100.0 * np.mean(eval_m1):.0f}%)")
            else:
                extra_diag.append(f"cem={100.0 * np.mean(eval_delib):.0f}%")
        if eval_dp_budgets:
            extra_diag.append(f"dpB={int(round(np.mean(eval_dp_budgets)))}")
        extra_str = (" | " + " ".join(extra_diag)) if extra_diag else ""
        print(
            f"    PBN val_mse(T1/Comb)=({np.mean(eval_t1):.4f}/{np.mean(eval_comb):.4f}) "
            f"| T2/T3=({np.mean(eval_t2):.2f}/{np.mean(eval_t3):.2f}) trust3={np.mean(eval_trust):.2f}"
            f"{extra_str} | MH[{mh_str}]",
            flush=True,
        )
        if args.continuous and cont_actions_log:
            ca = np.asarray(cont_actions_log, dtype=np.float32)
            cm, cs = np.mean(ca, axis=0), np.std(ca, axis=0)
            print(
                f"    cont actions [steer, gas, brake] mean=({cm[0]:+.2f}, {cm[1]:.2f}, {cm[2]:.2f}) "
                f"std=({cs[0]:.2f}, {cs[1]:.2f}, {cs[2]:.2f})",
                flush=True,
            )
        else:
            print(f"    actions {ACTION_NAMES} = {act_dist}", flush=True)
        for sp in saved_paths:
            print(f"    saved visual: {sp}", flush=True)
        if args.save_checkpoints:
            ckpt_dir = save_pbn_system_checkpoint(
                model, hier, latent_levels, hcfg,
                path=run_dir / "checkpoints" / f"ep{ep_completed:04d}",
                metadata={**sys_obj.metadata, "episode": ep_completed, "eval_mean_return": float(np.mean(eval_rets))},
                opt_state=wm_opt_state,
            )
            print(f"    saved 3-tier PBN checkpoint: {ckpt_dir}", flush=True)
        print("", flush=True)

    # ---- Online Training Loop (100% online B=1, T=1 PBN!) ---- #
    train_env = CarRacingWrapper(
        continuous=args.continuous,
        obs_size=obs_size,
        action_repeat=args.action_repeat,
        stall_limit=args.stall_limit,
        domain_randomize=args.domain_randomize,
        capture_rgb=False,
    )
    eval_env = CarRacingWrapper(
        continuous=args.continuous,
        obs_size=obs_size,
        action_repeat=args.action_repeat,
        stall_limit=args.stall_limit,
        domain_randomize=args.domain_randomize,
        capture_rgb=(args.save_videos or args.render_eval),
    ) if args.eval_every > 0 else None
    viewer = LiveFrameViewer(enabled=args.render_eval)

    recent_returns: List[float] = []
    gamma_td = float(args.gamma)

    try:
        for ep in range(args.episodes):
            o_np, i_np, _ = train_env.reset(args.seed + ep)
            hier = reset_pbn_hierarchy_episode(hier, model, latent_levels, hcfg)
            att_gains = _unit_att_gains(model)
            prev_z_ep = jnp.zeros_like(hier.prev_z)
            cem_state = init_discrete_cem_state(NUM_ACTIONS, args.efe_horizon)
            cont_cem_mean = jnp.zeros((args.efe_horizon, CONT_ACTION_DIM), dtype=jnp.float32)
            inter_state = init_intermittent_plan_state(
                args.efe_horizon, (), int(hier.wmcahn.values.shape[1]), action_dtype=jnp.int32,
            )
            ctrl = jnp.zeros((ctrl_dim,), dtype=jnp.float32)
            ep_id = jnp.asarray(ep, dtype=jnp.int32)

            if args.explore_decay_episodes > 0:
                frac = max(0.0, 1.0 - ep / args.explore_decay_episodes)
                explore_eps = args.explore_eps_end + (args.explore_eps - args.explore_eps_end) * frac
            else:
                frac = 0.0
                explore_eps = args.explore_eps
            explore_eps_j = jnp.asarray(explore_eps, dtype=jnp.float32)
            cont_noise_j = jnp.asarray(0.65 + 0.35 * frac, dtype=jnp.float32)
            if args.prior_decay_episodes > 0:
                p_frac = max(0.0, 1.0 - ep / args.prior_decay_episodes)
            else:
                p_frac = 1.0
            kl_prior_cur = float(args.kl_prior_coef_end) + (float(args.kl_prior_coef) - float(args.kl_prior_coef_end)) * p_frac
            kl_prior_j = jnp.asarray(kl_prior_cur, dtype=jnp.float32)
            prior_raw_u_j = jnp.asarray((0.0, 0.35 * p_frac), dtype=jnp.float32)
            mh_w_pixel_j = jnp.asarray(
                float(args.w_mh_shortcut_pixel) * min(1.0, max(0, ep - 15) / 25.0),
                dtype=jnp.float32,
            )
            wm_active = (args.freeze_wm_after < 0) or (ep < args.freeze_wm_after)

            t_ep = time.perf_counter()
            ep_phis: List[Optional[jnp.ndarray]] = []
            ep_zs: List[Optional[jnp.ndarray]] = []
            ep_actions: List[int] = []
            ep_raw_us: List[Optional[jnp.ndarray]] = []
            ep_beh_mus: List[Optional[jnp.ndarray]] = []
            ep_beh_stds: List[Optional[jnp.ndarray]] = []
            ep_rews: List[float] = []
            ep_vals: List[np.ndarray] = []
            next_to_update = 0

            ep_ret, speeds, ontracks, t1_list, comb_list = 0.0, [], [], [], []
            ep_delib_cnt, ep_m1_cnt, ep_vig_list = 0, 0, []
            last_info = None
            terminated = truncated = False

            def learn_transition(ti: int, episode_end: bool = False) -> None:
                nonlocal pol_state, cpol_state, pbn_bank
                n_tr = len(ep_rews)
                tg = np.zeros((len(value_horizons),), dtype=np.float32)
                for hi, h in enumerate(value_horizons):
                    n_s = min(h, n_tr - ti) if episode_end else h
                    disc_r = sum((gamma_td ** j) * ep_rews[ti + j] for j in range(n_s))
                    b_idx = ti + n_s
                    if (not episode_end) or (b_idx < n_tr):
                        v_boot = float(ep_vals[b_idx][hi])
                    elif truncated:
                        v_boot = float(ep_vals[b_idx][hi])
                    else:
                        v_boot = 0.0
                    tg[hi] = disc_r + (gamma_td ** n_s) * v_boot

                if args.continuous:
                    cpol_state = step_update_cont_policy(
                        cpol_state,
                        ep_phis[ti],
                        ep_raw_us[ti],
                        jnp.asarray(tg),
                        jnp.asarray(ep_vals[ti]),
                        ep_beh_mus[ti],
                        ep_beh_stds[ti],
                        kl_prior_j,
                        prior_raw_u_j,
                    )
                    ep_phis[ti] = None
                    ep_raw_us[ti] = None
                    ep_beh_mus[ti] = None
                    ep_beh_stds[ti] = None
                elif args.controller == "bank":
                    pbn_bank = step_update_pbn_bank(
                        pbn_bank,
                        ep_zs[ti],
                        jnp.asarray(ep_actions[ti], dtype=jnp.int32),
                        jnp.asarray([float(np.mean(tg))], dtype=jnp.float32),
                        ep_id,
                    )
                    ep_zs[ti] = None
                else:
                    pol_state = step_update_policy(
                        pol_state,
                        ep_phis[ti],
                        jnp.asarray(ep_actions[ti], dtype=jnp.int32),
                        jnp.asarray(tg),
                        jnp.asarray(ep_vals[ti]),
                    )
                    ep_phis[ti] = None

            for st_i in range(args.max_steps):
                key, ks, ka, ke = jr.split(key, 4)
                o_j, i_j = jnp.asarray(o_np), jnp.asarray(i_np)

                # Step 1: Online B=1, T=1 PBN local-gradient perception + 3-tier memory step
                model, opt_out, hier, info, out_step = pbn_step_fn(
                    model,
                    wm_opt_state if wm_active else None,
                    hier,
                    o_j,
                    control_input=ctrl,
                    attention_gains=att_gains,
                    intero_target=i_j,
                    key=ks,
                )
                if args.enable_internal_attention and out_step is not None:
                    att_gains = compute_next_att_gains(out_step, o_j)
                if wm_active:
                    wm_opt_state = opt_out
                if latent_ens is not None and wm_active:
                    latent_ens, _ = step_update_latent_ens(
                        latent_ens, prev_z_ep, hier.prev_z, ctrl, i_j, jnp.asarray(st_i > 0), ke
                    )
                prev_z_ep = hier.prev_z
                last_info = info
                if st_i > 0:
                    t1_list.append(float(info["tier1_mse"]))
                    comb_list.append(float(info["combined_mse"]))
                    if "vigilance_scale" in info:
                        ep_vig_list.append(float(info["vigilance_scale"]))

                # Step 2: Action selection (Continuous Squashed-Gaussian + CEM, or Discrete EFE/Policy/Bank)
                if args.continuous:
                    cpol_state, phi, mean_pedal, raw_u, pol_std, v_cur, act_pedal = step_act_cont_policy(
                        cpol_state, o_j, info["y_hat_after"], info["y_hat_combined"], i_j, hier.prev_z,
                        ka, cont_noise_j, True, False,
                    )
                    mean_car = pedal_to_car_action(mean_pedal)
                    mean_raw_u = jnp.arctanh(jnp.clip(mean_pedal, -0.95, 0.95))
                    efe_w = min(1.0, max(0, ep - 8) / 20.0)
                    w_blend = efe_w * float(args.cont_efe_blend)
                    if args.controller == "efe" and w_blend > 1e-3:
                        if args.imagination_mode == "latent" and latent_ens is not None:
                            cont_cem_mean, best_cont_seq, efe_adv = step_act_cont_latent_efe(
                                model, hier, cpol_state, latent_ens, mh_state, o_j, cont_cem_mean, mean_car,
                                jnp.asarray(st_i > 0), ka,
                            )
                        else:
                            cont_cem_mean, best_cont_seq = step_act_cont_efe(
                                model, hier, cpol_state, mh_state, o_j, cont_cem_mean, mean_car,
                                jnp.asarray(st_i > 0), mh_w_pixel_j, ka,
                            )
                            efe_adv = jnp.asarray(0.5, dtype=jnp.float32)
                        cem_pedal0 = car_action_to_pedal(best_cont_seq[0])
                        if float(args.efe_distill_weight) > 0.0 and ep >= 25:
                            cpol_state, _ = step_distill_cont_habit(cpol_state, phi, cem_pedal0, efe_adv)
                        pedal_exec = jnp.clip((1.0 - w_blend) * act_pedal + w_blend * cem_pedal0, -1.0, 1.0)
                        act_j = pedal_to_car_action(pedal_exec)
                        raw_u_exec = jnp.arctanh(jnp.clip(pedal_exec, -0.95, 0.95))
                        beh_mu = jnp.arctanh(
                            jnp.clip((1.0 - w_blend) * mean_pedal + w_blend * cem_pedal0, -0.95, 0.95)
                        )
                        ep_delib_cnt += 1
                    else:
                        act_j = pedal_to_car_action(act_pedal)
                        raw_u_exec = raw_u
                        beh_mu = mean_raw_u
                    ep_phis.append(phi)
                    ep_zs.append(None)
                    ep_raw_us.append(raw_u_exec)
                    ep_beh_mus.append(beh_mu)
                    ep_beh_stds.append(pol_std * cont_noise_j)
                    ep_vals.append(np.asarray(v_cur))
                    env_action = np.asarray(act_j, dtype=np.float32)
                    next_ctrl = act_j
                else:
                    if args.controller == "efe":
                        efe_w = jnp.asarray(min(1.0, ep / 20.0), dtype=jnp.float32)
                        realised_efe = -(0.55 * i_j[0] + 0.15 * i_j[1] + 0.25 * i_j[2])
                        (
                            pol_state, meta_m3, inter_adv, phi, hab_l, hab_p, v_cur,
                            do_delib, fast_a, fast_p, _,
                        ) = step_act_habit_and_gate(
                            pol_state, meta_state, inter_state,
                            o_j, info["y_hat_after"], info["y_hat_combined"], i_j, hier.prev_z,
                            info["surprise_z"], realised_efe,
                            ka, explore_eps_j, efe_w, True, False,
                        )
                        if bool(do_delib):
                            cem_state, meta_state, inter_state, probs, a_j, _, mode_j = step_act_efe_delib(
                                model, hier, latent_ens, mh_state, o_j, cem_state, meta_state, inter_state,
                                hab_l, hab_p, info["surprise_z"], ka, explore_eps_j, efe_w, False,
                            )
                            if float(args.efe_distill_weight) > 0.0 and ep >= 25:
                                pol_state, _ = step_distill_disc_habit(
                                    pol_state, phi, probs, jnp.asarray(1.0, dtype=jnp.float32)
                                )
                            ep_delib_cnt += 1
                            if int(mode_j) == 2:
                                ep_m1_cnt += 1
                        else:
                            meta_state, inter_state = meta_m3, inter_adv
                            a_j, probs = fast_a, fast_p
                        a = int(a_j)
                        ep_phis.append(phi)
                        ep_zs.append(None)
                        ep_vals.append(np.asarray(v_cur))
                    elif args.controller == "bank":
                        a_j, probs, _ = step_act_pbn_bank(pbn_bank, hier.prev_z, ka, explore_eps_j, False)
                        a = int(a_j)
                        ep_phis.append(None)
                        ep_zs.append(hier.prev_z)
                        ep_vals.append(np.zeros((len(value_horizons),), dtype=jnp.float32))
                    else:
                        pol_state, phi, _, probs, v_cur, a_j = step_act_policy(
                            pol_state, o_j, info["y_hat_after"], info["y_hat_combined"], i_j, hier.prev_z,
                            ka, explore_eps_j, True, False,
                        )
                        a = int(a_j)
                        ep_phis.append(phi)
                        ep_zs.append(None)
                        ep_vals.append(np.asarray(v_cur))
                    ep_actions.append(a)
                    ep_raw_us.append(None)
                    env_action = a
                    next_ctrl = encode_discrete_action(a, NUM_ACTIONS, extra_features=probs)

                # Step 3: Online delayed explicit multi-horizon visual+intero forecast update
                mh_state, _ = step_mh_forecaster(
                    mh_state, hier.prev_z, next_ctrl, o_j, i_j, ep_id, True,
                )

                # Step 4: Step environment
                o_np, i_np, raw_r, shaped_r, terminated, truncated, spd, _ = train_env.step(env_action)
                ctrl = next_ctrl
                ep_ret += raw_r
                speeds.append(spd)
                ontracks.append(float(i_np[2]))
                ep_rews.append(shaped_r)

                # Step 5: Delayed online controller update once `max_val_h` future rewards are available
                while next_to_update + max_val_h <= st_i:
                    learn_transition(next_to_update, episode_end=False)
                    next_to_update += 1

                if terminated or truncated:
                    model, opt_end, hier, info_end, _ = pbn_step_fn(
                        model,
                        wm_opt_state if wm_active else None,
                        hier,
                        jnp.asarray(o_np),
                        control_input=ctrl,
                        attention_gains=att_gains,
                        intero_target=jnp.asarray(i_np),
                        key=ks,
                    )
                    if wm_active:
                        wm_opt_state = opt_end
                    last_info = info_end
                    if truncated and args.continuous:
                        _, _, _, _, _, v_end, _ = step_act_cont_policy(
                            cpol_state,
                            jnp.asarray(o_np), info_end["y_hat_after"], info_end["y_hat_combined"], jnp.asarray(i_np), hier.prev_z,
                            ka, jnp.asarray(0.0, dtype=jnp.float32), False, True,
                        )
                        ep_vals.append(np.asarray(v_end))
                    elif truncated and args.controller != "bank":
                        _, _, _, _, v_end, _ = step_act_policy(
                            pol_state,
                            jnp.asarray(o_np), info_end["y_hat_after"], info_end["y_hat_combined"], jnp.asarray(i_np), hier.prev_z,
                            ka, jnp.asarray(0.0), False, True,
                        )
                        ep_vals.append(np.asarray(v_end))
                    else:
                        ep_vals.append(np.zeros((len(value_horizons),), dtype=jnp.float32))
                    break

            if len(ep_vals) <= len(ep_rews):
                ep_vals.append(ep_vals[-1] if ep_vals else np.zeros((len(value_horizons),), dtype=jnp.float32))

            while next_to_update < len(ep_rews):
                learn_transition(next_to_update, episode_end=True)
                next_to_update += 1

            T = len(ep_rews)
            recent_returns.append(ep_ret)
            if len(recent_returns) > 20:
                recent_returns.pop(0)

            completed = ep + 1
            if completed % args.log_every == 0 or completed == 1:
                ep_fps = T / max(time.perf_counter() - t_ep, 1e-6)
                v_mean = float(np.mean([np.mean(v) for v in ep_vals[:T]])) if T else 0.0
                ext_bits = []
                if args.controller == "efe" and T > 0:
                    if args.continuous:
                        ext_bits.append(f"cem {100.0 * ep_delib_cnt / T:2.0f}%")
                    else:
                        ext_bits.append(f"delib {100.0 * ep_delib_cnt / T:2.0f}%(M1:{100.0 * ep_m1_cnt / T:2.0f}%)")
                if ep_vig_list:
                    ext_bits.append(f"vig {np.mean(ep_vig_list):.2f}")
                if last_info is not None:
                    if "tier25_mse" in last_info:
                        ext_bits.append(f"t25 {float(last_info['tier25_mse']):.4f}")
                    if "dp_active_budget" in last_info:
                        ext_bits.append(f"dpB {int(last_info['dp_active_budget'])}")
                ext_str = (" | " + " ".join(ext_bits)) if ext_bits else ""
                print(
                    f"ep {completed:4d}/{args.episodes} | steps {T:3d} ({ep_fps:5.1f} st/s) "
                    f"| ret {ep_ret:+6.1f} (avg20 {np.mean(recent_returns):+6.1f}) "
                    f"| V {v_mean:+.2f} | spd {np.mean(speeds):4.1f} | trk {np.mean(ontracks):.2f} "
                    f"| pbn(T1/C) {np.mean(t1_list):.4f}/{np.mean(comb_list):.4f} | eps {explore_eps:.2f}{ext_str}",
                    flush=True,
                )

            if eval_env is not None and completed % args.eval_every == 0:
                evaluate(completed, viewer, eval_env)

        if eval_env is not None and args.episodes % args.eval_every != 0:
            evaluate(args.episodes, viewer, eval_env)
    finally:
        viewer.close()
        train_env.close()
        if eval_env is not None:
            eval_env.close()


# --------------------------------------------------------------------------- #
# 4. Clean, Apples-to-Apples CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CarRacing-v3 with pc-nox 3-Tier Online PredictiveBrainNetwork (PBN) + Continual Active Inference"
    )
    p.add_argument("--episodes", type=int, default=1000, help="Total training episodes (default: 1000)")
    p.add_argument("--continuous", dest="continuous", action="store_true", default=True,
                   help="Use native CarRacing-v3 continuous actions [steer, gas, brake] (default: True)")
    p.add_argument("--discrete", dest="continuous", action="store_false",
                   help="Fallback to 5-action discrete CarRacing-v3 mode")
    p.add_argument("--obs-size", type=int, default=42,
                   help="Square observation resolution (default: 42 -> exact 2x2 pool of 84x84)")
    p.add_argument("--channels", type=int, nargs="+", default=[32, 32, 24],
                   help="Top-to-bottom conv channel pyramid (default: 32 32 24, matching GraphModel script)")
    p.add_argument("--top-spatial", type=int, default=6,
                   help="Top conv feature map spatial size before dense stack (default: 6 for 42x42)")
    p.add_argument("--core-dim", type=int, default=64,
                   help="Top-level PBN latent bottleneck width (default: 64)")
    p.add_argument("--dense-widths", type=int, nargs="*", default=[48],
                   help="Intermediate dense PBN widths between conv pyramid and top core (default: 48)")
    p.add_argument("--sigreg-mode", choices=("hybrid", "ema", "reservoir", "none"), default="hybrid",
                   help="Online SIGReg mode (default: hybrid for 3-D conv frames; ema for minimal memory)")
    p.add_argument("--sigreg-weight", type=float, default=0.05,
                   help="Online SIGReg regularisation weight per PBN level (default: 0.05)")
    p.add_argument("--memory-kind", choices=("mamba3", "dpc_cgc", "cgc", "gru", "tpch_memory", "none"),
                   default="dpc_cgc",
                   help="PBN posterior-slot memory cell (default: dpc_cgc)")
    p.add_argument("--no-eligibility-traces", dest="enable_eligibility_traces", action="store_false",
                   help="Disable exact local e-prop eligibility traces on mamba3/dpc_cgc/cgc")
    p.add_argument("--coord-conv", action="store_true",
                   help="Append normalised (y, x) coordinate channels to 3-D conv encoder inputs")
    p.add_argument("--pool-mode", choices=("gap", "spatial_softmax", "gap_and_softmax"), default="gap",
                   help="Spatial-to-dense pooling bridge in conv stages (default: gap; use gap_and_softmax for explicit spatial coordinates)")
    p.add_argument("--dropout-rate", type=float, default=0.05,
                   help="PBN Monte Carlo dropout rate for epistemic imagination uncertainty (default: 0.05)")
    p.add_argument("--enable-precision", action="store_true",
                   help="Enable heteroscedastic PrecisionHead/SpatialPrecisionHead on PBN levels")
    p.add_argument("--precision-granularity", choices=("auto", "spatial", "spatial_channel", "channel", "unit", "scalar"), default="auto",
                   help="PrecisionHead granularity (default: auto; use 'spatial' for 2-D spatial attention maps)")
    p.add_argument("--prior-merge", choices=("pass_through", "kalman_precision", "precision_error_gate"), default="pass_through",
                   help="Prior/observation merge rule (default: pass_through; use kalman_precision or precision_error_gate with --enable-precision)")
    p.add_argument("--enable-internal-attention", action="store_true",
                   help="Enable internal surprise + top-down road-ahead goal-gradient forward attention gains")
    p.add_argument("--imagination-mode", choices=("pixel", "latent"), default="pixel",
                   help="System-2 EFE imagination space: 'pixel' (42x42 visual road-ahead MC rollout, default for CarRacing) or 'latent' (fast bootstrapped ensemble + MH shortcut)")
    p.add_argument("--belief-mode", choices=("hybrid", "latent"), default="hybrid",
                   help="Policy belief features: 'hybrid' (RGB+err+intero+z, default) or 'latent' (compact resolution-invariant PBN latent belief)")
    p.add_argument("--ensemble-members", type=int, default=4, help="Latent dynamics ensemble size E (default: 4)")
    p.add_argument("--ensemble-hidden-dim", type=int, default=96, help="Latent dynamics ensemble hidden width (default: 96)")
    p.add_argument("--ensemble-lr", type=float, default=1e-3, help="Latent dynamics ensemble online AdamW lr (default: 1e-3)")
    p.add_argument("--ensemble-replay-capacity", type=int, default=256,
                   help="Vitter reservoir replay capacity inside PbnLatentDynamicsEnsemble (0 disables replay, default: 256)")
    p.add_argument("--w-ambiguity", type=float, default=0.0, help="Aleatoric ambiguity weight in EFE (default: 0.0 for CarRacing; >0 avoids noisy TVs)")
    p.add_argument("--w-epistemic-ig", type=float, default=0.0, help="Epistemic ensemble BALD IG weight in latent EFE (default: 0.0 for CarRacing; >0 for sparse exploration)")
    p.add_argument("--w-latent-param-ig", type=float, default=0.0, help="Multi-horizon Bayesian parameter IG weight in latent EFE (default: 0.0 for CarRacing)")
    p.add_argument("--w-mh-shortcut", type=float, default=0.25, help="Explicit PbnMultiHorizonState shortcut weight in latent EFE (default: 0.25)")
    p.add_argument("--w-mh-shortcut-pixel", type=float, default=0.15, help="Far-horizon (h=6,16) PbnMultiHorizonState terminal shortcut weight in pixel EFE (default: 0.15)")
    p.add_argument("--kl-prior-coef", type=float, default=0.020, help="Initial continuous Active Inference gas-prior KL weight (default: 0.020)")
    p.add_argument("--kl-prior-coef-end", type=float, default=0.002, help="Final annealed continuous prior KL weight after prior decay (default: 0.002)")
    p.add_argument("--prior-decay-episodes", type=int, default=150, help="Episodes to anneal gas prior mean (0.35->0.0) and kl_prior_coef (0=no decay, default: 150)")
    p.add_argument("--efe-distill-weight", type=float, default=0.0,
                   help="Opt-in advantage-gated amortised System-2 EFE -> System-1 habit distillation weight (default: 0.0 for continuous AWR)")
    p.add_argument("--memory-scope", choices=("auto", "all", "top_dense"), default="auto",
                   help="Levels stored in Tier-2/2.5/3 memory (default: auto -> 'all' multi-scale (0,2,4) for CarRacing)")
    p.add_argument("--decode-mode", choices=("rls", "auto", "native_decoder"), default="rls",
                   help="Tier-2/2.5/3 sensory decode path (default: rls; use 'auto'/'native_decoder' for top-down visual recall)")
    p.add_argument("--enable-continual-anchor", dest="use_continual_anchor", action="store_true", default=False,
                   help="Enable Tier-1 slow-EMA synaptic importance continual anchor (recommended with --domain-randomize / continual tasks)")
    p.add_argument("--no-continual-anchor", dest="use_continual_anchor", action="store_false",
                   help="Disable Tier-1 slow-EMA continual anchor (default)")
    p.add_argument("--anchor-strength", type=float, default=0.015, help="Tier-1 continual anchor pull strength lambda (default: 0.015)")
    p.add_argument("--anchor-warmup", type=int, default=4000, help="Steps before continual anchor activates (default: 4000)")
    p.add_argument("--enable-tier1-replay", dest="use_tier1_replay", action="store_true", default=False,
                   help="Enable closed-loop CLS replay into Tier-1 PBN (recommended for continual regime-switching tasks)")
    p.add_argument("--no-tier1-replay", dest="use_tier1_replay", action="store_false",
                   help="Disable closed-loop CLS replay into Tier-1 PBN (default)")
    p.add_argument("--replay-mode", choices=("keyframe", "generative_latent"), default="keyframe",
                   help="Tier-1 CLS replay mode (default: keyframe for crisp U-Net visual rehearsal)")
    p.add_argument("--replay-every", type=int, default=24, help="Tier-1 CLS replay period in steps (default: 24)")
    p.add_argument("--replay-lr-scale", type=float, default=0.25, help="Tier-1 CLS replay gradient scale (default: 0.25)")
    p.add_argument("--auto-refresh-every", type=int, default=0, help="Periodic Tier-3 drift refresh interval in steps (0=off, default: 0)")
    p.add_argument("--conv-decoder", choices=("conv_upsample", "conv_transpose"), default="conv_upsample",
                   help="Spatial conv decoder block (default: conv_upsample for checkerboard-free visual predictions)")
    p.add_argument("--no-highways", dest="use_highways", action="store_false",
                   help="Disable stop-gradiented sensory error highways (highway_alpha=0.1)")
    p.add_argument("--w-mc-ig", type=float, default=0.0,
                   help="MC-dropout epistemic BALD IG weight during System-2 EFE imagination (default: 0.0)")
    p.add_argument("--policy-hidden-dim", type=int, default=64,
                   help="Residual RMSNorm+SiLU MLP hidden width for continuous Squashed-Gaussian policy head (default: 64)")
    p.add_argument("--no-latent-belief", dest="use_latent_belief", action="store_false",
                   help="Omit RMS-normalised PBN Online-SIGReg latent z_t from policy belief")
    p.add_argument("--update-mode", choices=("awr_pos", "awr", "reinforce"), default="awr_pos",
                   help="Online continuous policy update rule: 'awr_pos' (positive-advantage Self-Imitation AWR, default), 'awr', or 'reinforce'")
    p.add_argument("--awr-temperature", type=float, default=0.7,
                   help="Temperature tau for Advantage-Weighted Regression (default: 0.7)")
    p.add_argument("--policy-grad-accum", type=int, default=4,
                   help="Online micro-accumulation steps for continuous policy updates (default: 4, zero replay buffer)")
    p.add_argument("--cont-efe-blend", type=float, default=0.25,
                   help="System-2 continuous plan_pbn_continuous_efe action blend weight (default: 0.25)")
    p.add_argument("--cont-entropy-coef", type=float, default=0.005,
                   help="Differential Gaussian entropy bonus for continuous policy (default: 0.005)")
    p.add_argument("--eval-every", type=int, default=100, help="Evaluate & render/save video every N episodes (0=off)")
    p.add_argument("--eval-episodes", type=int, default=3, help="Fixed unseen tracks per evaluation")
    p.add_argument("--controller", choices=("efe", "policy", "bank"), default="efe",
                   help="'efe' = System-2 PBN EFE imagination + System-1 habitual policy; 'policy' = System-1 only; 'bank' = PbnBayesianActionController")
    p.add_argument("--efe-horizon", type=int, default=6, help="Rollout horizon H when --controller efe (default: 6 -> 0.48 s visual lookahead)")
    p.add_argument("--efe-particles", type=int, default=2, help="MC-dropout particles per candidate policy when --w-mc-ig > 0 (default: 2; 1 deterministic particle when w_mc_ig=0)")
    p.add_argument("--efe-cem-iters", type=int, default=1, help="Warm-started CEM iterations per step (default: 1)")
    p.add_argument("--efe-cem-candidates", type=int, default=24, help="CEM candidate sequences per step (default: 24)")
    p.add_argument("--efe-beta", type=float, default=0.35, help="System-2 EFE precision relative to habitual prior")
    p.add_argument("--enable-cognitive-control", dest="use_cognitive_control", action="store_true",
                   help="Opt into 4-tier MetaControl (M3/M2/M1) + Intermittent Active Inference (discrete mode)")
    p.add_argument("--cognitive-surprise-z", type=float, default=1.2,
                   help="Surprise z-score threshold waking M3 habit -> M2 deliberation (default: 1.2)")
    p.add_argument("--no-stratified-novelty", dest="use_stratified_novelty", action="store_false",
                   help="Disable layer-stratified novelty & ART vigilance slow-weight guard")
    p.add_argument("--no-product-key", dest="use_product_key", action="store_false",
                   help="Disable Tier-2.5 O(sqrt(N)) sparse Product-Key Semantic Memory+")
    p.add_argument("--wmcahn-similarity", choices=("whitened_cosine", "whitened_l1", "cosine", "l1"),
                   default="whitened_cosine",
                   help="Tier-3 W-MCAHN similarity metric")
    p.add_argument("--no-dp-pam", dest="use_dp_pam", action="store_false",
                   help="Disable DP-Cache novelty gating, PAM co-occurrence graph, and CLS replay")
    p.add_argument("--pam-replay-every", type=int, default=8,
                   help="Interleaved PAM->Titans/HOPE CLS replay period in steps (default: 8)")
    p.add_argument("--eval-temperature", type=float, default=0.25,
                   help="Active Inference posterior sampling temperature during discrete eval")
    p.add_argument("--greedy-eval", action="store_true",
                   help="Use deterministic argmax during discrete eval")
    p.add_argument("--bank-beta", type=float, default=8.0, help="Boltzmann precision when --controller bank")
    p.add_argument("--w-param-ig", type=float, default=0.05, help="Bayesian Parameter IG weight when --controller bank")
    p.add_argument("--max-horizon", type=int, default=16, help="Longest explicit visual multi-horizon forecast lag")
    p.add_argument("--wm-lr", type=float, default=5.0e-4, help="Online PBN world-model AdamW learning rate (default: 5e-4)")
    p.add_argument("--policy-lr", type=float, default=5.0e-4, help="Habitual policy AdamW learning rate (default: 5e-4)")
    p.add_argument("--kl-ema-coef", type=float, default=0.10, help="Active Inference KL-to-EMA trust-region weight")
    p.add_argument("--entropy-coef", type=float, default=0.015, help="Shannon entropy bonus for discrete policy")
    p.add_argument("--freeze-wm-after", type=int, default=-1, help="Optionally freeze PBN weights after N eps (-1=never)")
    p.add_argument("--no-3tier", dest="use_3tier", action="store_false", help="Disable Tier-2 Titans/HOPE & Tier-3 W-MCAHN")
    p.add_argument("--gamma", type=float, default=0.99, help="Discount factor for multi-horizon value targets")
    p.add_argument("--explore-eps", type=float, default=0.30, help="Initial gas-prior mixing weight (discrete)")
    p.add_argument("--explore-eps-end", type=float, default=0.05, help="Final gas-prior mixing weight (discrete)")
    p.add_argument("--explore-decay-episodes", type=int, default=150, help="Episodes to anneal explore-eps")
    p.add_argument("--prior-gas", type=float, default=0.50, help="Gas probability in discrete exploration prior")
    p.add_argument("--action-repeat", type=int, default=4, help="Environment frames per agent step")
    p.add_argument("--stall-limit", type=int, default=100, help="Truncate after N steps without positive reward")
    p.add_argument("--max-steps", type=int, default=250, help="Max agent steps per episode")
    p.add_argument("--domain-randomize", action="store_true", help="Randomise CarRacing track colours")
    p.add_argument("--render-eval", dest="render_eval", action="store_true", default=True,
                   help="Display eval episodes live in a window (default: on when DISPLAY is set)")
    p.add_argument("--no-render-eval", dest="render_eval", action="store_false", help="Disable live preview window")
    p.add_argument("--save-videos", dest="save_videos", action="store_true", default=True,
                   help="Save rendered eval episodes as .mp4 videos (default: on)")
    p.add_argument("--no-save-videos", dest="save_videos", action="store_false", help="Disable saving eval videos")
    p.add_argument("--save-imagination", dest="save_imagination", action="store_true", default=True,
                   help="Save side-by-side imagination rollout .mp4 and counterfactual .png (default: on)")
    p.add_argument("--no-save-imagination", dest="save_imagination", action="store_false",
                   help="Disable saving imagination videos and counterfactual storyboards")
    p.add_argument("--imagination-horizon", type=int, default=4,
                   help="Number of imagined rollout frames to render when --controller policy/bank")
    p.add_argument("--save-checkpoints", action="store_true", help="Save full 3-tier PBN checkpoints every eval")
    p.add_argument("--log-every", type=int, default=10, help="Print training summary every N episodes")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for logs/videos/checkpoints")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    return p.parse_args(argv)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


if __name__ == "__main__":
    args = parse_args()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir) if args.out_dir else (Path.cwd() / "outputs" / f"carracing_pbn_ai_{ts}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"

    with log_path.open("w", encoding="utf-8", buffering=1) as log_f:
        with redirect_stdout(Tee(sys.stdout, log_f)), redirect_stderr(Tee(sys.stderr, log_f)):
            print(f"Run directory: {run_dir}")
            print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
            print(f"Args: {vars(args)}\n")
            run(args, run_dir)
            print(f"Finished: {datetime.now().isoformat(timespec='seconds')}")
