r"""carracing_tpch_active_inference.py

Plug-and-play CarRacing-v3 example showcasing `pc-nox` v0.4's optimal temporal
`GraphModel` + Expanded 3-Tier/Tier-2.5 Memory Hierarchy + Cognitive Control &
Intermittent Active Inference + Explicit Multi-Horizon Forecasting — with a
100% online world model (never frozen!).

Architecture overview
---------------------
1. **Optimal v0.4 HD Conv + Deep Hierarchical Traced Dense World Model
   (`build_conv_temporal_system`)**
   - **Tier 1 (Neocortex):** Bidirectional `TpchConvNode` HD pyramid
     (`32 -> 32 -> 24`, spatial `6x6 -> 11x11 -> 21x21 -> 42x42`,
     `rec_kernel_size=(3, 5, 5)` for fast 3–5 px/step optical flow advection,
     synchronised spatial skip `skip_span=2` from `c0 -> c2`) with **fused
     $K$-basis spatial conv modulation** (`conv_mod_mode="basis"`,
     `conv_num_bases=5`) feeding a **3-layer deep traced dense stack above
     the conv pyramid** (`core(64) -> d0(48) -> d1(48)`,
     `dense_fast_bottom_layers=0`, hierarchical log-spaced timescales
     `max_delay=30.0 -> max_delay_bottom=6.0`, `tPC-E` eligibility traces
     enabled across ALL three dense layers `('core', 'd0', 'd1')`), **Error
     Highways** (`highway_every=2`, `core_highway=True`, `highway_alpha=0.1`),
     and spectral-norm clipping (`weight_norm="spectral_clip"`).
   - **Action-Conditioned Delayed Multi-Step Rollout Training
     (`HierarchyStateHistory`, `future_horizons=(2, 4)`, `future_weight=0.25`):**
     Records `(states_t, u_t)` in an online ring buffer and directly backpropagates
     exact multi-step open-loop rollouts `s_{t-h} --[u_{t-h}..u_{t-1}]--> obs_t`
     through the live world model on every step, keeping `t+2..t+4` counterfactuals
     and imaginations sharp without any replay buffer or offline phase.
   - **Layer-Stratified Hierarchical Novelty & ART Vigilance Guard
     (`enable_stratified_novelty=True`):** Separately tracks Winsorised online
     sensory ($E_{\text{low}}$) vs. semantic ($E_{\text{high}}$) energies and
     smoothly scales down slow Tier-1 weight updates (`vigilance_plasticity_scale`)
     during abrupt off-track crashes / procedural track-switch OOD spikes while
     still letting fast episodic memory absorb novel events.
   - **Dual Orthogonal Modulators:** Adaptive surprise-gated `dpc_mod` (tracks
     track/surface regime) + static `action_mod(use_control_input=True)` (injects
     instantaneous continuous/discrete action modulation into every conv layer) +
     `core` low-rank `control_input` modulation.
   - **Native Continuous Control (`--continuous`, default) or Discrete (`--discrete`):**
     Continuous mode feeds `[steer ∈ [-1, 1], gas ∈ [0, 1], brake ∈ [0, 1]]` (3-D)
     directly into the world model and pairs `BayesianContinuousHabitualPolicyState`
     (Squashed-Gaussian + Pillar-2 Bayesian critic) with warm-started per-dim
     bounded `plan_cem_efe`! Discrete mode feeds 10-D efference copy
     `[one_hot(a_{t-1}), probs(pi_{t-1})]` into `plan_discrete_efe`.
   - **Sibling Interoceptive Tail (`intero(3)`):** `[progress, speed_norm, on_track]`
     attached directly to flat-layout `core` with analytically auto-calibrated
     `intero_precision` (avoids 3-D/1-D spatial child conflicts under `bPC`).
   - **Expanded Continual Memory Hierarchy (Tier 2 + Tier 2.5 + Tier 3):**
     * **Tier 2 (`Titans/HOPE` CMS):** Multi-frequency parametric continuum
       memory with Titans surprise-momentum and adaptive forgetting.
     * **Tier 2.5 ($\mathcal{O}(\sqrt{N})$ Sparse Product-Key Semantic Memory+,
       `enable_product_key=True`):** Semantically factorised `(latent_state,
       efference_action)` sub-keys ($32^2 = 1024$ slots, sparse top-8 Titans
       updates touching $<1\%$ of rows per step across procedural tracks).
     * **Tier 3 (DP-PAM Upgraded Self-Healing `W-MCAHN`):** Analytically
       unit-variance auto-$\beta$ (`beta=None` via `auto_hopfield_beta`),
       optional outlier-robust `"whitened_l1"` similarity, auto-calibrated
       DP-Cache novelty gating & adaptive slot budget, PAM temporal co-occurrence
       graph + periodic low-surprise CLS replay (`enable_dp_pam=True`), and
       causal online `adaptive_tier3_trust=True`.
   - **Plug-and-Play Opt-In Extensions (1 CLI flag each):**
     `--enable-precision-modulator` (Pillar-1 heteroscedastic precision on `obs`,
     recommended with `--domain-randomize`), `--enable-rnn-successor` (flexible-
     horizon single-matrix `RNN-S`), `--enable-path-vector` (Non-Hebbian HD path
     vectors + BTSP windows), `--enable-hybrid-rslds` (online piecewise-affine
     rSLDS + Semi-MDP wakeups), `--enable-discrete-aif` (`ExpandingRegimeState`
     + `MacroSRState` + BMR), and `--enable-object-slots` (`ObjectSlotState` +
     `ObjectIdentityState`).

2. **Continual Active Inference Controller (`--controller efe | policy | bank`)**
   - **`efe` (default, recommended — System-2 Warm-CEM Imagination + System-1
     Habitual Prior, with optional `--enable-cognitive-control`):**
     Pairs System-1 `BayesianHabitualPolicyState` (reading `GraphModel`'s
     canonical drift-free 983-D PC Sensory Belief) with every-step System-2
     `plan_discrete_efe` using **AXIOM Alg. 3 persistent warm-started 1-iter
     structured CEM** (`DiscreteCEMState`, automatically engaged when `A^H > 64`).
     Pass `--enable-cognitive-control` to opt into 4-tier `MetaControlState`
     (M3/M2/M1) + Intermittent Active Inference gating when running deeper
     horizons (`H >= 4`) or larger candidate budgets.
   - **`policy` (fast System-1 only):** `BayesianHabitualPolicyState` with
     Pillar-2 conjugate Normal–Gamma multi-horizon state-value critic
     (`horizons=(5, 20, 40)`), EMA acting copy, and KL-to-EMA trust region.
   - **`bank` (optional pure-conjugate controller):**
     Zero-rollout `BayesianActionHorizonBank(..., dueling_baseline=True)` over
     `recommended_policy_nodes(model)`.

3. **Explicit Multi-Horizon Visual + Interoceptive Forecaster (`multihorizon.py`)**
   - Decoupled two-pass `HorizonRingBuffer` + `BayesianRandomFeatureHorizonHead`
     predicting pooled `(3, 7, 7)` RGB + `intero(3)` (150-D) at log-spaced lags
     with zero future leakage into the live recurrent state.

Usage
-----
Requires: `pip install "gymnasium[box2d]"` (and `imageio[ffmpeg]` for `.mp4` saving).

    # Recommended v0.4 1000-episode run (live eval rendering + saved .mp4 & imaginations):
    python examples/graph/carracing_tpch_active_inference.py

    # Headless / server run (saves .mp4 videos every 100 eps without opening a window):
    python examples/graph/carracing_tpch_active_inference.py --no-render-eval

    # Opt-in 4-tier MetaControl + Intermittent gating (useful for deeper H>=4 / larger CEM budgets):
    python examples/graph/carracing_tpch_active_inference.py --controller efe --enable-cognitive-control

    # Domain-randomised robust stack (heteroscedastic precision + whitened_l1 W-MCAHN):
    python examples/graph/carracing_tpch_active_inference.py --domain-randomize --enable-precision-modulator --wmcahn-similarity whitened_l1
"""

from __future__ import annotations

import os

# Prevent known JAX/XLA GPU Triton GEMM issues & leave cuDNN/cuFFT scratch headroom
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
from dataclasses import replace
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import equinox as eqx
import gymnasium as gym
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from pc_nox.memory import (
    HierarchyStateHistory,
    MemoryHierarchyConfig,
    build_conv_temporal_system,
    reset_hierarchy_trajectory,
    save_hierarchy_checkpoint,
)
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
    get_anchor,
    init_bayesian_action_horizon_bank,
    init_bayesian_continuous_habitual_policy,
    init_bayesian_habitual_policy,
    init_bayesian_rf_horizon_head,
    init_discrete_cem_state,
    init_horizon_buffer,
    init_intermittent_plan_state,
    init_meta_control,
    log_spaced_horizons,
    plan_cem_efe,
    plan_discrete_efe,
    pool_spatial_target,
    predict_bayesian_rf_horizon_head,
    push_horizon_buffer,
    recommended_policy_nodes,
    rollout_particles,
    score_actions_from_bank,
    update_action_horizon_bank,
    update_bayesian_continuous_habitual_policy,
    update_bayesian_habitual_policy,
    update_bayesian_rf_horizon_head,
)
from pc_nox.models.graph.policy import sequences_to_control

# CarRacing-v3 discrete actions: 0=noop, 1=right, 2=left, 3=gas, 4=brake
# Note: Gymnasium CarRacing discrete physics uses steer=±0.60, gas=0.20, brake=0.80!
# Continuous actions: [steer in [-1, 1], gas in [0, 1], brake in [0, 1]].
# Policy outputs 2-D [steer, accel] in [-1, 1]^2 mapped to controllable Box2D physics
# [0.85*steer, 0.45*max(accel,0), 0.80*max(-accel,0)] so gas and brake never fight
# and ep-1 cruises on-track at controllable speed instead of spinning out at gas=0.7!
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
CROP_SIZE = 84  # frame[:84, 6:90] drops the bottom dashboard indicator bar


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
# 1. Environment Wrapper (RGB 3xHxW + 3-D Interoception + Frame Capture)
# --------------------------------------------------------------------------- #

def preprocess_frame(frame: np.ndarray, obs_size: int = 42) -> np.ndarray:
    """Crop 96x96x3 uint8 -> `(3, obs_size, obs_size)` float32 CHW in `[-0.5, 0.5]`.

    Uses exact zero-aliasing integer average pooling when `obs_size` divides 84
    (e.g. `42` = 2x2 pool, `28` = 3x3 pool, `84` = native), and smooth bilinear
    resampling otherwise.
    """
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
    """Clean continuous or discrete CarRacing-v3 wrapper returning RGB obs + 3-D interoception.

    Uses `render_mode="rgb_array"` during evaluation so the exact same crisp
    400x600 rendered frames can be BOTH displayed live in a window AND saved
    directly to `.mp4` video files.
    """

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
        # Skip initial camera zoom-in (12 noop frames) so the temporal conv WM sees steady driving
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
        # Compact bounded 3-D interoceptive state: [progress, speed_norm, on_track]
        intero = np.asarray(
            [
                float(np.clip(raw_reward / 5.0, -0.5, 1.5)),
                float(np.clip(mean_speed / 50.0, 0.0, 1.5)),
                on_track,
            ],
            dtype=np.float32,
        )
        shaped_reward = self.reward_scale * (raw_reward + bonus)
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
    """Convert a `(3, H, W)` float image in `[-0.5, 0.5]` to a crisp nearest-upscaled `(tile, tile, 3)` uint8 RGB tile."""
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
    """Assemble horizontal strip `[Actual | WM 1-step | Imag t+1 .. t+H | Explicit MH t+H_max]`."""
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
            axes[r_idx, 0].set_xticks([]); axes[r_idx, 0].set_yticks([])
            for h_i in range(n_h):
                axes[r_idx, h_i + 1].imshow(chw_to_uint8_tile(roll_chw[h_i], 126))
                if r_idx == 0:
                    axes[r_idx, h_i + 1].set_title(f"Imag t+{h_i + 1}", fontsize=10)
                axes[r_idx, h_i + 1].set_xticks([]); axes[r_idx, h_i + 1].set_yticks([])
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


# --------------------------------------------------------------------------- #
# 3. Main Online Training & Evaluation Loop
# --------------------------------------------------------------------------- #

def run(args: argparse.Namespace, run_dir: Path) -> None:
    key = jr.PRNGKey(args.seed)
    key, k_sys, k_ctrl, k_mh = jr.split(key, 4)

    # 1. Optimal v0.4 HD Conv + Deep Traced Dense World Model + Action-Conditioned Multi-Step Rollouts
    obs_size = int(args.obs_size)
    channels = tuple(int(c) for c in args.channels)
    rec_ks = (
        tuple(int(k) for k in args.rec_kernel_size)
        if len(args.rec_kernel_size) == len(channels)
        else int(args.rec_kernel_size[0])
    )
    future_horizons = tuple(sorted({int(h) for h in args.future_horizons if int(h) > 0}))
    future_weights = {h: 1.0 / (1.0 + 0.25 * (h - 1)) for h in future_horizons}
    ctrl_dim = CONT_ACTION_DIM if args.continuous else (2 * NUM_ACTIONS)
    dense_widths = tuple(int(w) for w in args.dense_widths if int(w) > 0)
    dense_skip_span = 2 if len(dense_widths) >= 3 else None
    wm_optim = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.wm_lr))
    base_hcfg = MemoryHierarchyConfig()
    custom_hcfg = replace(
        base_hcfg,
        wmcahn_config=replace(
            base_hcfg.wmcahn_config,
            beta=None,  # analytically derive unit-variance sqrt(D) inverse temperature
            similarity=args.wmcahn_similarity,
        ),
    )
    sys_obj = build_conv_temporal_system(
        obs_shape=(3, obs_size, obs_size),
        channels=channels,
        core_dim=int(args.core_dim),
        core_alpha="log_spaced",
        dense_widths=dense_widths,
        dense_fast_bottom_layers=0,        # hierarchical log-spaced tPC-E traces on ALL dense layers (core + d0..d{K-1})
        max_delay=30.0,
        max_delay_bottom=6.0,
        dense_skip_span=dense_skip_span,
        rec_kernel_size=rec_ks,
        top_spatial=int(args.top_spatial),
        skip_span=int(args.skip_span) if (args.skip_span is not None and int(args.skip_span) >= 2) else None,
        action_dim=ctrl_dim,              # 3-D continuous [steer, gas, brake] or 10-D discrete efference copy
        intero_dim=3,                     # [progress, speed_norm, on_track]
        bidirectional=True,
        bu_precision=0.05,
        highway_every=2 if args.use_highways else None,
        core_highway=args.use_highways,
        highway_alpha=0.1 if args.use_highways else 0.0,
        prox_l1=float(args.prox_l1),
        alm_alpha=float(args.alm_alpha),
        alm_decay=float(args.alm_decay),
        lookahead_kappa=float(args.lookahead_kappa),
        channel_kwta_ratio=args.channel_kwta_ratio,
        enable_dpc_modulator=True,
        conv_mod_temperature=float(args.conv_mod_temperature),
        enable_precision_modulator=args.enable_precision_modulator,
        enable_titans_hope=args.use_3tier,
        enable_wmcahn=args.use_3tier,
        enable_dp_pam=args.use_dp_pam and args.use_3tier,
        pam_replay_every=args.pam_replay_every,
        enable_stratified_novelty=args.use_stratified_novelty,
        enable_product_key=args.use_product_key and args.use_3tier,
        enable_rnn_successor=args.enable_rnn_successor,
        enable_path_vector=args.enable_path_vector,
        enable_hybrid_rslds=args.enable_hybrid_rslds,
        enable_discrete_aif=args.enable_discrete_aif,
        bmr_every=args.bmr_every,
        enable_object_slots=args.enable_object_slots,
        hier_config=custom_hcfg,
        param_optim=wm_optim,
        activity_optim_fn=optax.adam,
        activity_lr=1.5e-2,
        n_infer_steps=args.n_infer_steps,
        future_horizons=future_horizons,
        future_weight=float(args.future_weight),
        future_weights=future_weights,
        prior_align_weight=1.0,           # crisp action-conditioned K-basis open-loop rollouts!
        key=k_sys,
    )
    model, hier = sys_obj.model, sys_obj.hier_state
    wm_opt_state = wm_optim.init(eqx.filter(model, eqx.is_array))
    rollout_hist = HierarchyStateHistory(model, horizons=future_horizons) if future_horizons else None

    # Canonical drift-free PC Sensory Belief: keep policy/critic compact (~544-D at 42x42 via
    # exact 2x2 pool to 21x21 + 10x10 err, or 983-D at 28x28) so online linear spatial control
    # converges in 20-50 eps even while the world model sees full 42x42 HD frames!
    belief_hw = (obs_size // 2, obs_size // 2) if obs_size > 28 else (obs_size, obs_size)
    belief_err_hw = (belief_hw[0] // 2, belief_hw[1] // 2)
    pc_belief_dim = belief_hw[0] * belief_hw[1] + belief_err_hw[0] * belief_err_hw[1] + 3
    policy_nodes = recommended_policy_nodes(model)  # used by optional discrete --controller bank
    mh_feat_nodes = ("core", "d0", "c0") if "d0" in model.nodes else ("core", "c0")

    # 2. Continual Active Inference Controller (Continuous Squashed-Gaussian + CEM, or Discrete)
    value_horizons = (5, 20, 40)
    max_val_h = max(value_horizons)
    pol_state = pol_optim = pol_cfg = None
    cpol_state = cpol_optim = cpol_cfg = None
    bank = None
    bank_h_weights = None

    if args.continuous:
        cpol_cfg_in = BayesianContinuousHabitualPolicyConfig(
            horizons=value_horizons,
            hidden_dim=int(args.policy_hidden_dim) if int(args.policy_hidden_dim) > 0 else None,
            action_low=PEDAL_LOW,
            action_high=PEDAL_HIGH,
            init_mean_bias=(0.0, 0.25),  # ep-1 cruises gently on-road (gas~0.11, brake=0.0, matching discrete ep-1 speed!)
            init_log_std=-0.50,          # rich proportional steering & throttle exploration from ep 1
            log_std_min=-1.0,
            log_std_max=0.0,
            policy_lr=args.policy_lr,
            kl_ema_coef=max(float(args.kl_ema_coef), 0.15),
            kl_prior_coef=0.020,         # Active Inference Gaussian prior KL prevents dead-corner collapse
            prior_raw_u=(0.0, 0.25),
            prior_std=1.0,
            entropy_coef=float(args.cont_entropy_coef),
            update_mode="reinforce",
            natural_grad=True,           # Fisher-Natural PG eliminates 1/std^2 late-training oscillations!
        )
        cpol_state, cpol_optim, cpol_cfg = init_bayesian_continuous_habitual_policy(
            model, PEDAL_DIM, feature_dim=pc_belief_dim, config=cpol_cfg_in, key=k_ctrl,
        )
    else:
        pol_cfg_in = BayesianHabitualPolicyConfig(
            horizons=value_horizons,
            policy_lr=args.policy_lr,
            kl_ema_coef=args.kl_ema_coef,
            entropy_coef=args.entropy_coef,
        )
        pol_state, pol_optim, pol_cfg = init_bayesian_habitual_policy(
            model, NUM_ACTIONS, feature_dim=pc_belief_dim, config=pol_cfg_in, key=k_ctrl,
        )
        if args.controller == "bank":
            bank = init_bayesian_action_horizon_bank(
                model,
                policy_nodes,
                num_actions=NUM_ACTIONS,
                horizons=value_horizons,
                out_dim=1,
                dueling_baseline=True,
                key=k_ctrl,
            )
            bank_h_weights = jnp.full((len(value_horizons),), 1.0 / len(value_horizons), dtype=jnp.float32)

    # 3. Explicit Multi-Horizon Visual + Interoceptive Forecaster (`multihorizon.py`)
    mh_horizons = log_spaced_horizons(args.max_horizon, 4)
    max_mh = mh_horizons[-1]
    mh_head = init_bayesian_rf_horizon_head(
        model,
        mh_feat_nodes,
        target_shape=(150,),              # pooled (3, 7, 7) RGB + intero (3)
        max_horizon=max_mh,
        action_dim=ctrl_dim,
        key=k_mh,
    )

    # 2b. Optional v0.4 4-Tier Cognitive Control (`MetaControlState`) + Intermittent Planning
    # Note: we feed beta-scaled `efe_weight * efe_beta * efe_centered` into `decide_meta_control`
    # so `gamma_init=1.0` matches standard `-efe_beta * efe_centered` without CEM `1/beta` inflation.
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
        efe_error_margin=0.05,            # small margin over Box2D per-step reward quantisation
        enable_efe_trigger=True,
        enable_div_trigger=False,
    )

    traced_nodes = tuple(s.name for s in model.config.node_specs if model.nodes[s.name].supports_trace)
    hw_nodes = tuple(s.name for s in model.config.node_specs if s.highway_from_td)
    hcfg = sys_obj.hier_config
    n_wm_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
    active_pol_cfg = cpol_cfg if args.continuous else pol_cfg
    print("Auto-resolved v0.4 temporal GraphModel & memory hierarchy calibration:")
    print(f"  action_mode          = {'CONTINUOUS [steer, gas, brake]' if args.continuous else 'DISCRETE (5 actions)'} | "
          f"obs=(3, {obs_size}, {obs_size}) | channels={channels} | rec_ks={rec_ks} | skip_span={args.skip_span} | params={n_wm_params:,}")
    print(f"  traced dense stack   = core({args.core_dim}) -> dense{dense_widths} | traced_nodes = {traced_nodes} | latent_nodes = {sys_obj.latent_nodes}")
    print(f"  rollout training     = future_horizons={future_horizons} (weight={args.future_weight:.2f}, action-conditioned) | prior_align=1.0")
    print(f"  settling v0.4        = highways={hw_nodes} (alpha={model.config.highway_alpha:.2f}) | "
          f"PC-ALM(alpha={args.alm_alpha:.2f}, decay={args.alm_decay:.2f}) | "
          f"lookahead_kappa={args.lookahead_kappa:.2f} | prox_l1={args.prox_l1:.4f} | "
          f"chan_kwta={args.channel_kwta_ratio} | n_infer={args.n_infer_steps}")
    print(f"  obs / intero prec    = obs_td={model.config.spec('obs').td_precision:.2f} | intero={model.config.spec('intero').td_precision:.2f}")
    print(f"  W-MCAHN (Tier 3)     = sim={hcfg.wmcahn_config.similarity} | auto_beta={hcfg.wmcahn_config.beta:.2f} | "
          f"sim_th={hcfg.wmcahn_config.similarity_threshold:.3f} | act_scale={hcfg.action_key_scale:.3f} | prior_prec={hcfg.wmcahn_config.prior_precision:.3f}")
    if hcfg.enable_product_key and hcfg.product_key_config is not None:
        pkc = hcfg.product_key_config
        print(f"  Product-Key (T2.5)   = ON (slots={pkc.num_subkeys**2}, top_k={pkc.top_k}, split_idx={pkc.split_idx}, beta={pkc.beta:.2f})")
    else:
        print("  Product-Key (T2.5)   = OFF")
    print(f"  Stratified Novelty   = {'ON (ART vigilance slow-weight guard)' if hcfg.enable_stratified_novelty else 'OFF'}")
    if hcfg.enable_dp_pam and hcfg.dp_config is not None and hcfg.pam_config is not None:
        print(f"  DP-Cache + PAM       = ON (novelty_th={hcfg.dp_config.novelty_threshold:.3f}, "
              f"base_budget={hcfg.dp_config.base_budget}, assoc_beta={hcfg.pam_config.assoc_beta:.2f}, "
              f"cls_replay_every={hcfg.pam_replay_every})")
    else:
        print("  DP-Cache + PAM       = OFF")
    print(f"  opt-in extensions    = prec_mod={args.enable_precision_modulator} | "
          f"rnn_sr={hcfg.enable_rnn_successor} | path_vec={hcfg.enable_path_vector} | "
          f"hybrid_rslds={hcfg.enable_hybrid_rslds} | discrete_aif={hcfg.enable_discrete_aif} | "
          f"object_slots={hcfg.enable_object_slots}"
          + (f" ({hcfg.object_slot_node})" if hcfg.enable_object_slots else ""))
    print(f"  conv_mod_mode        = {sys_obj.metadata['model_defaults']['mod_mode']} "
          f"(num_bases={sys_obj.metadata['model_defaults']['conv_num_bases']})")
    print(f"  pc_belief_dim        = {pc_belief_dim} (critic cov={active_pol_cfg.critic_config.cov_mode}, "
          f"lam_w={active_pol_cfg.critic_config.prior_precision:.1f}, lam_b={active_pol_cfg.critic_config.bias_prior_precision}, "
          f"pol_hidden={args.policy_hidden_dim if args.continuous else None})")
    if args.continuous:
        ctrl_desc = (
            f"continuous-efe (H={args.efe_horizon}, CEM(iters={args.efe_cem_iters}, cand={args.efe_cem_candidates}), blend={args.cont_efe_blend:.2f})"
            if args.controller == "efe"
            else "continuous-policy"
        )
    else:
        efe_mode = "exact" if (NUM_ACTIONS ** args.efe_horizon <= 64) else f"warm-CEM(iters={args.efe_cem_iters}, cand={args.efe_cem_candidates})"
        cc_str = f" + MetaControl(M3/M2/M1, z={args.cognitive_surprise_z:.1f}) + Intermittent" if args.use_cognitive_control else " (every-step)"
        ctrl_desc = args.controller + (f" (H={args.efe_horizon}, {efe_mode}{cc_str})" if args.controller == "efe" else "")
    print(f"  controller           = {ctrl_desc} | value_horizons = {value_horizons} | mh_horizons = {mh_horizons} ({mh_feat_nodes})")
    print("=" * 88, flush=True)

    # ---- JIT-compiled per-step helpers (static shapes -> compile once!) ---- #
    gas_prior = make_gas_prior(args.prior_gas)
    closed_gates = {"dpc_mod": jnp.asarray(0.0, dtype=jnp.float32)}
    wm_cfg = sys_obj.hier_config.wmcahn_config
    wm_act_scale = float(sys_obj.hier_config.action_key_scale or 1.0)
    latent_nodes = sys_obj.latent_nodes
    cont_low_j = jnp.asarray(CONT_LOW, dtype=jnp.float32)
    cont_high_j = jnp.asarray(CONT_HIGH, dtype=jnp.float32)
    cont_cem_std_j = jnp.asarray((0.30, 0.15, 0.15), dtype=jnp.float32)

    def _compact_belief(o_j, y_after, y_prior, i_j):
        if belief_hw != (obs_size, obs_size):
            o_b = pool_spatial_target(o_j, belief_hw)
            ya_b = pool_spatial_target(y_after, belief_hw)
            yp_b = pool_spatial_target(y_prior, belief_hw)
        else:
            o_b, ya_b, yp_b = o_j, y_after, y_prior
        return extract_pc_sensory_belief(o_b, ya_b, yp_b, i_j, err_pool_shape=belief_err_hw)

    @eqx.filter_jit
    def step_act_cont_policy(cp_st, o_j, y_after, y_prior, i_j, rng_k, noise_scale, update_norm: bool, eval_mode: bool):
        belief = _compact_belief(o_j, y_after, y_prior, i_j)
        # Strictly zero-mean on-policy sampling (no off-policy mean shift -> zero anti-gas pump!)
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
    def step_update_cont_policy(cp_st, phi, raw_u, tgs_m, v_ref, beh_mu, beh_std):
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
        )

    @eqx.filter_jit
    def step_act_cont_efe(m, wm_state, states, prev_cem_mean, habit_mean_act, has_prev, rng_k):
        """Warm-started System-2 continuous `plan_cem_efe` around the habitual mean action."""
        def pref_intero_cont(obs_tau, _st_tau, _hs_tau):
            i = obs_tau["intero"]
            return 0.55 * i[:, 0] + 0.05 * i[:, 1] + 0.40 * i[:, 2]

        hab_tile = jnp.broadcast_to(habit_mean_act[None, :], (args.efe_horizon, CONT_ACTION_DIM))
        shifted = jnp.concatenate([prev_cem_mean[1:], habit_mean_act[None, :]], axis=0)
        init_mean = jnp.where(has_prev, 0.5 * shifted + 0.5 * hab_tile, hab_tile)
        wm_arg = (wm_state, wm_cfg, latent_nodes) if args.use_3tier else None
        plan = plan_cem_efe(
            m,
            states,
            horizon=args.efe_horizon,
            action_dim=CONT_ACTION_DIM,
            key=rng_k,
            n_candidates=args.efe_cem_candidates,
            n_elites=max(4, args.efe_cem_candidates // 4),
            n_iters=args.efe_cem_iters,
            n_particles=args.efe_particles,
            action_low=cont_low_j,
            action_high=cont_high_j,
            init_mean=init_mean,
            init_std=cont_cem_std_j,
            min_std=0.05,
            include_mean_candidate=True,
            wmcahn_memory=wm_arg,
            wmcahn_action_scale=wm_act_scale,
            modulator_gates=closed_gates,
            efe_kwargs={"preference_fn": pref_intero_cont, "w_pragmatic": 1.0, "w_state_ig": 0.0, "w_param_ig": 0.0},
        )
        return plan.mean_actions, plan.best_actions

    @eqx.filter_jit
    def imagine_cont_sequence_frames(m, wm_state, states, ctrl_seq, rng_k):
        """Open-loop imagination rollout for continuous `(H, 3)` controls -> `(H, 3, obs_size, obs_size)`."""
        wm_arg = (wm_state, wm_cfg, latent_nodes) if args.use_3tier else None
        roll = rollout_particles(
            m,
            states,
            control_seq=ctrl_seq,
            key=rng_k,
            n_particles=args.efe_particles,
            wmcahn_memory=wm_arg,
            wmcahn_action_scale=wm_act_scale,
            modulator_gates=closed_gates,
        )
        return jnp.mean(roll.obs_preds["obs"], axis=0)

    @eqx.filter_jit
    def step_act_policy(p_st, o_j, y_after, y_prior, i_j, rng_k, eps, update_norm: bool, eval_mode: bool):
        belief = _compact_belief(o_j, y_after, y_prior, i_j)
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
            # Precision-sharpened Active Inference posterior sampling (breaks stationary
            # speed=0.0 argmax tie deadlocks while staying crisp on clear steering choices!)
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
        p_st, meta_st, inter_st, o_j, y_after, y_prior, intero_j,
        surp_z, curr_realised_efe, rng_k, eps, efe_weight, update_norm: bool, eval_mode: bool,
    ):
        """Stage-1 (~0.2 ms) System-1 habitual policy + v0.4 M3/M2/M1 MetaControl &
        calibration-free Intermittent Active Inference gate."""
        belief = _compact_belief(o_j, y_after, y_prior, intero_j)
        p_st, phi, habit_logits, _, v_cur, _ = act_bayesian_habitual_policy(
            p_st, features=belief, config=pol_cfg, key=rng_k, update_norm=update_norm, greedy=True,
        )
        habit_probs = jax.nn.softmax(habit_logits)

        # Evaluate calibration-free intermittent trigger & M3->M2 surprise/VoC wakeup
        meta_m3, dec_m3 = decide_meta_control(
            meta_st, habit_probs, surprise_z=surp_z, delib_efe_per_action=None, config=meta_cfg,
        )
        inter_trig = check_intermittent_replan_trigger(
            inter_st, inter_cfg, curr_suffix_mean_efe=curr_realised_efe,
        )
        # Skip redundant System-2 conv rollouts when WM is still warming up (efe_weight < 0.05)
        # or when cognitive control stays in M3 habit / valid cached plan
        habit_confident = (jnp.max(habit_probs) - (1.0 / NUM_ACTIONS)) > 0.50
        wm_ready = efe_weight > 0.05
        if args.use_cognitive_control:
            # Respect intermittent refractory/trigger logic and M3->M2 surprise/VoC wakeup
            need_replan = (
                ((~inter_trig.in_refractory) & ((dec_m3.mode > 0) | inter_trig.efe_triggered))
                | (inter_trig.should_replan & (~habit_confident))
            )
            should_delib = wm_ready & need_replan
        else:
            should_delib = wm_ready

        # Fast M3 reactive action path (ALWAYS reacts to live camera frame via System-1 `habit_logits`
        # instead of executing stale blind open-loop cached actions on fast 80ms driving steps!)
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
        m, wm_state, states, cem_state, meta_st, inter_st,
        habit_logits, habit_probs, surp_z, rng_k, eps, efe_weight, eval_mode: bool,
    ):
        """Stage-2 System-2 `plan_discrete_efe` with AXIOM Alg. 3 warm-started CEM,
        4-Tier M2/M1 cognitive-conflict arbitration, and intermittent plan commit."""
        def pref_intero(obs_tau, _st_tau, _hs_tau):
            i = obs_tau["intero"]
            return 0.55 * i[:, 0] + 0.15 * i[:, 1] + 0.25 * i[:, 2]

        wm_arg = (wm_state, wm_cfg, latent_nodes) if args.use_3tier else None
        plan = plan_discrete_efe(
            m,
            states,
            num_actions=NUM_ACTIONS,
            horizon=args.efe_horizon,
            key=rng_k,
            method="auto",
            n_particles=args.efe_particles,
            n_candidates=args.efe_cem_candidates,
            n_elites=max(4, args.efe_cem_candidates // 4),
            n_iters=args.efe_cem_iters,
            cem_state=cem_state,
            beta=args.efe_beta,
            habit_logits=habit_logits,
            habit_weight=1.0,
            extra_control=jnp.full((NUM_ACTIONS,), 1.0 / NUM_ACTIONS, dtype=jnp.float32),
            wmcahn_memory=wm_arg,
            wmcahn_action_scale=wm_act_scale,
            modulator_gates=closed_gates,
            efe_kwargs={"preference_fn": pref_intero, "w_pragmatic": 1.0, "w_state_ig": 0.0, "w_param_ig": 0.0},
        )
        next_cem = cem_state if plan.cem_state is None else plan.cem_state
        efe_centered = plan.action_efe - jnp.mean(plan.action_efe)

        if args.use_cognitive_control:
            # 4-tier MetaControl arbitrates M2 deliberation vs. gentle M1 moderation using
            # beta-scaled EFE so CEM's 1/beta normalisation never inflates fictive_gain.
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
    def step_act_bank(bk, st_with_i, rng_k, eps, greedy: bool):
        probs, efe_a, _, ig_a = score_actions_from_bank(
            bk,
            st_with_i,
            risk_fn=lambda m: -m[..., 0],
            horizon_weights=bank_h_weights,
            w_pragmatic=1.0,
            w_param_ig=0.0 if greedy else args.w_param_ig,
            beta=args.bank_beta,
        )
        if greedy:
            return jnp.argmin(efe_a), probs, jnp.mean(ig_a)
        mixed = (1.0 - eps) * probs + eps * gas_prior
        return jr.categorical(rng_k, jnp.log(jnp.maximum(mixed, 1e-8))), probs, jnp.mean(ig_a)

    @eqx.filter_jit
    def step_update_bank(bk, anc_states, a_idx, targets_m):
        for hi in range(len(value_horizons)):
            bk = update_action_horizon_bank(bk, anc_states, a_idx, hi, targets_m[hi : hi + 1], jnp.asarray(True))
        return bk

    @eqx.filter_jit
    def imagine_sequence_frames(m, wm_state, states, seq_ints, rng_k):
        """Open-loop imagination rollout returning mean predicted RGB frames `(H, 3, 28, 28)`."""
        ctrl_seq = sequences_to_control(
            seq_ints[None, :],
            NUM_ACTIONS,
            extra_control=jnp.full((NUM_ACTIONS,), 1.0 / NUM_ACTIONS, dtype=jnp.float32),
        )[0]
        wm_arg = (wm_state, wm_cfg, latent_nodes) if args.use_3tier else None
        roll = rollout_particles(
            m,
            states,
            control_seq=ctrl_seq,
            key=rng_k,
            n_particles=args.efe_particles,
            wmcahn_memory=wm_arg,
            wmcahn_action_scale=wm_act_scale,
            modulator_gates=closed_gates,
        )
        return jnp.mean(roll.obs_preds["obs"], axis=0)  # (H, 3, 28, 28)

    @eqx.filter_jit
    def predict_mh_far_rgb(hd, states, ctrl_next):
        """Explicit non-rollout multi-horizon `(3, 7, 7)` RGB forecast at `max_mh` steps ahead."""
        pred, _ = predict_bayesian_rf_horizon_head(hd, states, max_mh, action_cond=ctrl_next)
        return jnp.reshape(pred.mean[: 3 * 7 * 7], (3, 7, 7))

    @eqx.filter_jit
    def step_mh_forecaster(hd, bf, sc, ctrl_next, o_t, i_t, ep_id, do_update: bool):
        tgt = downsample_mh_target(o_t, i_t)
        mses = []
        for h in mh_horizons:
            anc = get_anchor(bf, h, current_episode_id=ep_id)
            pred, _ = predict_bayesian_rf_horizon_head(hd, anc.states_curr, h, action_cond=anc.first_control)
            mses.append(jnp.where(anc.valid, jnp.mean((tgt - pred.mean) ** 2), 0.0))
            if do_update:
                hd = update_bayesian_rf_horizon_head(
                    hd, anc.states_curr, h, tgt, action_cond=anc.first_control, valid=anc.valid,
                )
        bf = push_horizon_buffer(bf, sc, control=ctrl_next, episode_id=ep_id)
        return hd, bf, jnp.stack(mses)

    # ---- Evaluation helper (renders live AND saves .mp4 & counterfactual .png!) ---- #
    def evaluate(ep_completed: int, viewer: LiveFrameViewer, eval_env: CarRacingWrapper):
        eval_key = jr.PRNGKey(int(args.seed) + 999_999 + int(ep_completed))
        eval_rets, eval_speeds, eval_ontrack = [], [], []
        eval_t1, eval_comb, eval_t2, eval_t3, eval_trust = [], [], [], [], []
        eval_t25, eval_vig, eval_delib, eval_m1 = [], [], [], []
        eval_dp_budgets, eval_regimes, eval_slots, eval_rslds = [], [], [], []
        eval_mh_list, action_counts = [], np.zeros(NUM_ACTIONS, dtype=np.int64)
        cont_actions_log: List[np.ndarray] = []
        saved_paths: List[Path] = []
        imag_h = args.efe_horizon if args.controller == "efe" else args.imagination_horizon
        lat_dim_inter = int(hier.wmcahn.values.shape[1])

        for idx in range(args.eval_episodes):
            track_seed = 10_000 + idx  # fixed unseen tracks for apples-to-apples comparisons!
            o_np, i_np, rgb0 = eval_env.reset(track_seed)
            h_eval = reset_hierarchy_trajectory(hier, model)
            cem_eval = init_discrete_cem_state(NUM_ACTIONS, args.efe_horizon)
            cont_cem_eval = jnp.zeros((args.efe_horizon, CONT_ACTION_DIM), dtype=jnp.float32)
            meta_eval = meta_state
            inter_eval = init_intermittent_plan_state(
                args.efe_horizon, (), lat_dim_inter, action_dtype=jnp.int32,
            )
            buf = init_horizon_buffer(model, max_mh, state_nodes=mh_feat_nodes, action_dim=ctrl_dim)
            ctrl = jnp.zeros((ctrl_dim,), dtype=jnp.float32)
            ep_id = jnp.asarray(idx, dtype=jnp.int32)
            video_frames: List[np.ndarray] = [rgb0] if (rgb0 is not None and idx == 0) else []
            imag_frames: List[np.ndarray] = []
            cf_saved_path: Optional[Path] = None
            if idx == 0 and rgb0 is not None:
                viewer.show(rgb0, caption=f"pc-nox CarRacing Eval | Ep {ep_completed} | Track {idx + 1}")

            ep_ret = 0.0
            speeds, ontracks = [], []
            for st_i in range(args.max_steps):
                eval_key, ks, ka, ki = jr.split(eval_key, 4)
                o_j, i_j = jnp.asarray(o_np), jnp.asarray(i_np)
                _, _, h_eval, info = sys_obj.step_fn(
                    model, h_eval, {"obs": o_j, "intero": i_j},
                    param_opt_state=None, control_input=ctrl, key=ks,
                )
                st_with_i = {**h_eval.states, "intero": i_j}
                if args.continuous:
                    _, _, mean_pedal, _, _, _, act_pedal = step_act_cont_policy(
                        cpol_state, o_j, info["y_hat_after"], info["y_hat_combined"], i_j,
                        ka, jnp.asarray(0.0, dtype=jnp.float32), False, True,
                    )
                    mean_car = pedal_to_car_action(mean_pedal)
                    efe_w_eval = min(1.0, max(0, ep_completed - 8) / 20.0)
                    w_blend = efe_w_eval * float(args.cont_efe_blend)
                    if args.controller == "efe" and w_blend > 1e-3:
                        cont_cem_eval, best_cont_seq = step_act_cont_efe(
                            model, h_eval.wmcahn, h_eval.states, cont_cem_eval, mean_car,
                            jnp.asarray(st_i > 0), ka,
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
                            o_j, info["y_hat_after"], info["y_hat_combined"], i_j,
                            info["surprise_z"], realised_efe,
                            ka, jnp.asarray(0.0), efe_w_eval, False, True,
                        )
                        if bool(do_delib):
                            cem_eval, meta_eval, inter_eval, probs, a_j, best_seq, mode_j = step_act_efe_delib(
                                model, h_eval.wmcahn, h_eval.states, cem_eval, meta_eval, inter_eval,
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
                        a_j, probs, _ = step_act_bank(bank, st_with_i, ka, jnp.asarray(0.0), True)
                        best_seq = jnp.full((imag_h,), a_j, dtype=jnp.int32)
                    else:
                        _, _, _, probs, _, a_j = step_act_policy(
                            pol_state, o_j, info["y_hat_after"], info["y_hat_combined"], i_j,
                            ka, jnp.asarray(0.0), False, True,
                        )
                        best_seq = jnp.full((imag_h,), a_j, dtype=jnp.int32)
                    a = int(a_j)
                    action_counts[a] += 1
                    env_action = a
                    next_ctrl = encode_discrete_action(a, NUM_ACTIONS, extra_features=probs)
                _, buf, mh_mse = step_mh_forecaster(mh_head, buf, h_eval.states, next_ctrl, o_j, i_j, ep_id, False)

                # Capture visual imagination strip & on-track counterfactuals on track 0
                if idx == 0 and args.save_imagination:
                    if args.continuous:
                        imag_rgb = np.asarray(
                            imagine_cont_sequence_frames(model, h_eval.wmcahn, h_eval.states, best_cont_seq, ki)
                        )
                    else:
                        imag_rgb = np.asarray(imagine_sequence_frames(model, h_eval.wmcahn, h_eval.states, best_seq, ki))
                    mh_far_rgb = np.asarray(predict_mh_far_rgb(mh_head, h_eval.states, next_ctrl))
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
                                    imagine_cont_sequence_frames(
                                        model, h_eval.wmcahn, h_eval.states, cf_seq, jr.fold_in(ki, ci + 1)
                                    )
                                )
                                cf_rows.append((cf_name, cf_roll))
                        else:
                            for cf_name, cf_a in (("Left (a=2)", 2), ("Gas (a=3)", 3), ("Right (a=1)", 1)):
                                cf_seq = jnp.full((cf_h,), cf_a, dtype=jnp.int32)
                                cf_roll = np.asarray(
                                    imagine_sequence_frames(model, h_eval.wmcahn, h_eval.states, cf_seq, jr.fold_in(ki, cf_a))
                                )
                                cf_rows.append((cf_name, cf_roll))
                        cf_saved_path = save_counterfactual_storyboard(
                            o_np,
                            cf_rows,
                            run_dir / "videos" / f"eval_ep{ep_completed:04d}_counterfactual.png",
                            title=f"pc-nox Counterfactual Imagination ({obs_size}x{obs_size}) | Ep {ep_completed}, Step {st_i}",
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
                    if "vigilance_plasticity_scale" in info:
                        eval_vig.append(float(info["vigilance_plasticity_scale"]))
                    if "dp_active_budget" in info:
                        eval_dp_budgets.append(float(info["dp_active_budget"]))
                    if "regime_active_count" in info:
                        eval_regimes.append(float(info["regime_active_count"]))
                    if "object_active_slots" in info:
                        eval_slots.append(float(info["object_active_slots"]))
                    if "rslds_active_modes" in info:
                        eval_rslds.append(float(info["rslds_active_modes"]))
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
                    viewer.show(rgbs[-1], caption=f"pc-nox CarRacing Eval | Ep {ep_completed} | Ret {ep_ret:.1f}")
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
        if eval_regimes:
            extra_diag.append(f"reg={int(round(np.mean(eval_regimes)))}")
        if eval_slots:
            extra_diag.append(f"slots={np.mean(eval_slots):.1f}")
        if eval_rslds:
            extra_diag.append(f"rslds={int(round(np.mean(eval_rslds)))}")
        extra_str = (" | " + " ".join(extra_diag)) if extra_diag else ""
        print(
            f"    WM val_mse(T1/Comb)=({np.mean(eval_t1):.4f}/{np.mean(eval_comb):.4f}) "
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
            ckpt_dir = save_hierarchy_checkpoint(
                model, hier, sys_obj.latent_nodes, sys_obj.hier_config,
                path=run_dir / "checkpoints" / f"ep{ep_completed:04d}",
                metadata={**sys_obj.metadata, "episode": ep_completed, "eval_mean_return": float(np.mean(eval_rets))},
                opt_state=wm_opt_state,
            )
            print(f"    saved 3-tier checkpoint: {ckpt_dir}", flush=True)
        print("", flush=True)

    # ---- Online Training Loop (1000 episodes by default, 100% online WM!) ---- #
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
            hier = reset_hierarchy_trajectory(hier, model)
            if rollout_hist is not None:
                rollout_hist.reset()
            cem_state = init_discrete_cem_state(NUM_ACTIONS, args.efe_horizon)
            cont_cem_mean = jnp.zeros((args.efe_horizon, CONT_ACTION_DIM), dtype=jnp.float32)
            inter_state = init_intermittent_plan_state(
                args.efe_horizon, (), int(hier.wmcahn.values.shape[1]), action_dtype=jnp.int32,
            )
            buf = init_horizon_buffer(model, max_mh, state_nodes=mh_feat_nodes, action_dim=ctrl_dim)
            ctrl = jnp.zeros((ctrl_dim,), dtype=jnp.float32)
            ep_id = jnp.asarray(ep, dtype=jnp.int32)
            prev_utility = 0.0

            if args.explore_decay_episodes > 0:
                frac = max(0.0, 1.0 - ep / args.explore_decay_episodes)
                explore_eps = args.explore_eps_end + (args.explore_eps - args.explore_eps_end) * frac
            else:
                frac = 0.0
                explore_eps = args.explore_eps
            explore_eps_j = jnp.asarray(explore_eps, dtype=jnp.float32)
            cont_noise_j = jnp.asarray(0.65 + 0.35 * frac, dtype=jnp.float32)
            wm_active = (args.freeze_wm_after < 0) or (ep < args.freeze_wm_after)

            t_ep = time.perf_counter()
            ep_phis: List[Optional[jnp.ndarray]] = []
            ep_bank_states: List[Optional[dict]] = []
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
                nonlocal pol_state, cpol_state, bank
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
                    )
                    ep_phis[ti] = None
                    ep_raw_us[ti] = None
                    ep_beh_mus[ti] = None
                    ep_beh_stds[ti] = None
                elif args.controller == "bank":
                    bank = step_update_bank(
                        bank, ep_bank_states[ti], jnp.asarray(ep_actions[ti], dtype=jnp.int32), jnp.asarray(tg),
                    )
                    ep_bank_states[ti] = None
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
                key, ks, ka = jr.split(key, 3)
                o_j, i_j = jnp.asarray(o_np), jnp.asarray(i_np)

                # Step 1: Online 3-tier perception + Tier-1/2/3 + action-conditioned rollout training
                if rollout_hist is not None:
                    r_anc, r_val, r_cseqs = rollout_hist.anchors_with_controls()
                else:
                    r_anc = r_val = r_cseqs = None
                model, wm_opt_state, hier, info = sys_obj.step_fn(
                    model,
                    hier,
                    {"obs": o_j, "intero": i_j},
                    param_opt_state=wm_opt_state if wm_active else None,
                    control_input=ctrl,
                    anchors=r_anc,
                    valid=r_val,
                    control_seqs=r_cseqs,
                    key=ks,
                    utility=jnp.asarray(prev_utility, dtype=jnp.float32),
                    done=jnp.asarray(False),
                )
                last_info = info
                if st_i > 0:
                    t1_list.append(float(info["tier1_mse"]))
                    comb_list.append(float(info["combined_mse"]))
                    if "vigilance_plasticity_scale" in info:
                        ep_vig_list.append(float(info["vigilance_plasticity_scale"]))

                st_with_i = {**hier.states, "intero": i_j}

                # Step 2: Action selection (Continuous Squashed-Gaussian + CEM, or Discrete EFE/Policy/Bank)
                if args.continuous:
                    cpol_state, phi, mean_pedal, raw_u, pol_std, v_cur, act_pedal = step_act_cont_policy(
                        cpol_state, o_j, info["y_hat_after"], info["y_hat_combined"], i_j,
                        ka, cont_noise_j, True, False,
                    )
                    mean_car = pedal_to_car_action(mean_pedal)
                    mean_raw_u = jnp.arctanh(jnp.clip(mean_pedal, -0.95, 0.95))
                    efe_w = min(1.0, max(0, ep - 8) / 20.0)
                    w_blend = efe_w * float(args.cont_efe_blend)
                    if args.controller == "efe" and w_blend > 1e-3:
                        cont_cem_mean, best_cont_seq = step_act_cont_efe(
                            model, hier.wmcahn, hier.states, cont_cem_mean, mean_car,
                            jnp.asarray(st_i > 0), ka,
                        )
                        cem_pedal0 = car_action_to_pedal(best_cont_seq[0])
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
                    ep_raw_us.append(raw_u_exec)
                    ep_beh_mus.append(beh_mu)
                    ep_beh_stds.append(pol_std * cont_noise_j)
                    ep_bank_states.append(None)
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
                            o_j, info["y_hat_after"], info["y_hat_combined"], i_j,
                            info["surprise_z"], realised_efe,
                            ka, explore_eps_j, efe_w, True, False,
                        )
                        if bool(do_delib):
                            cem_state, meta_state, inter_state, probs, a_j, _, mode_j = step_act_efe_delib(
                                model, hier.wmcahn, hier.states, cem_state, meta_state, inter_state,
                                hab_l, hab_p, info["surprise_z"], ka, explore_eps_j, efe_w, False,
                            )
                            ep_delib_cnt += 1
                            if int(mode_j) == 2:
                                ep_m1_cnt += 1
                        else:
                            meta_state, inter_state = meta_m3, inter_adv
                            a_j, probs = fast_a, fast_p
                        a = int(a_j)
                        ep_phis.append(phi)
                        ep_bank_states.append(None)
                        ep_vals.append(np.asarray(v_cur))
                    elif args.controller == "bank":
                        a_j, probs, _ = step_act_bank(bank, st_with_i, ka, explore_eps_j, False)
                        a = int(a_j)
                        ep_phis.append(None)
                        ep_bank_states.append(st_with_i)
                        ep_vals.append(np.zeros((len(value_horizons),), dtype=np.float32))
                    else:
                        pol_state, phi, _, probs, v_cur, a_j = step_act_policy(
                            pol_state, o_j, info["y_hat_after"], info["y_hat_combined"], i_j,
                            ka, explore_eps_j, True, False,
                        )
                        a = int(a_j)
                        ep_phis.append(phi)
                        ep_bank_states.append(None)
                        ep_vals.append(np.asarray(v_cur))
                    ep_actions.append(a)
                    ep_raw_us.append(None)
                    env_action = a
                    next_ctrl = encode_discrete_action(a, NUM_ACTIONS, extra_features=probs)

                # Record (s_t, u_t) for action-conditioned multi-step rollout training at t+h
                if rollout_hist is not None:
                    rollout_hist.push(hier.states, control_input=next_ctrl)

                # Step 3: Online delayed explicit multi-horizon visual+intero forecast update
                mh_head, buf, _ = step_mh_forecaster(
                    mh_head, buf, hier.states, next_ctrl, o_j, i_j, ep_id, True,
                )

                # Step 4: Step environment
                o_np, i_np, raw_r, shaped_r, terminated, truncated, spd, _ = train_env.step(env_action)
                prev_utility = shaped_r
                ctrl = next_ctrl
                ep_ret += raw_r
                speeds.append(spd)
                ontracks.append(float(i_np[2]))
                ep_rews.append(shaped_r)

                # Step 5: Delayed online controller update once `max_val_h` future rewards are available!
                while next_to_update + max_val_h <= st_i:
                    learn_transition(next_to_update, episode_end=False)
                    next_to_update += 1

                if terminated or truncated:
                    if rollout_hist is not None:
                        r_anc, r_val, r_cseqs = rollout_hist.anchors_with_controls()
                    else:
                        r_anc = r_val = r_cseqs = None
                    model, wm_opt_state, hier, info_end = sys_obj.step_fn(
                        model, hier, {"obs": jnp.asarray(o_np), "intero": jnp.asarray(i_np)},
                        param_opt_state=wm_opt_state if wm_active else None, control_input=ctrl,
                        anchors=r_anc, valid=r_val, control_seqs=r_cseqs, key=ks,
                        utility=jnp.asarray(shaped_r, dtype=jnp.float32),
                        done=jnp.asarray(True),
                    )
                    last_info = info_end
                    if truncated and args.continuous:
                        _, _, _, _, _, v_end, _ = step_act_cont_policy(
                            cpol_state,
                            jnp.asarray(o_np), info_end["y_hat_after"], info_end["y_hat_combined"], jnp.asarray(i_np),
                            ka, jnp.asarray(0.0, dtype=jnp.float32), False, True,
                        )
                        ep_vals.append(np.asarray(v_end))
                    elif truncated and args.controller != "bank":
                        _, _, _, _, v_end, _ = step_act_policy(
                            pol_state,
                            jnp.asarray(o_np), info_end["y_hat_after"], info_end["y_hat_combined"], jnp.asarray(i_np),
                            ka, jnp.asarray(0.0), False, True,
                        )
                        ep_vals.append(np.asarray(v_end))
                    else:
                        ep_vals.append(np.zeros((len(value_horizons),), dtype=np.float32))
                    break

            # Ensure final bootstrap entry exists if episode hit max_steps without terminating
            if len(ep_vals) <= len(ep_rews):
                ep_vals.append(ep_vals[-1] if ep_vals else np.zeros((len(value_horizons),), dtype=np.float32))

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
                    if "regime_active_count" in last_info:
                        ext_bits.append(f"reg {int(last_info['regime_active_count'])}")
                    if "object_active_slots" in last_info:
                        ext_bits.append(f"obj {int(last_info['object_active_slots'])}/{int(last_info['object_active_types'])}")
                    if "rslds_active_modes" in last_info:
                        ext_bits.append(f"rslds {int(last_info['rslds_active_modes'])}")
                ext_str = (" | " + " ".join(ext_bits)) if ext_bits else ""
                print(
                    f"ep {completed:4d}/{args.episodes} | steps {T:3d} ({ep_fps:5.1f} st/s) "
                    f"| ret {ep_ret:+6.1f} (avg20 {np.mean(recent_returns):+6.1f}) "
                    f"| V {v_mean:+.2f} | spd {np.mean(speeds):4.1f} | trk {np.mean(ontracks):.2f} "
                    f"| wm(T1/C) {np.mean(t1_list):.4f}/{np.mean(comb_list):.4f} | eps {explore_eps:.2f}{ext_str}",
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
# 4. Clean, Minimal CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CarRacing-v3 with pc-nox 3-Tier Temporal GraphModel + Continual Active Inference"
    )
    p.add_argument("--episodes", type=int, default=1000, help="Total training episodes (default: 1000)")
    p.add_argument("--continuous", dest="continuous", action="store_true", default=True,
                   help="Use native CarRacing-v3 continuous actions [steer, gas, brake] (default: True)")
    p.add_argument("--discrete", dest="continuous", action="store_false",
                   help="Fallback to legacy 5-action discrete CarRacing-v3 mode")
    p.add_argument("--obs-size", type=int, default=42,
                   help="Square observation resolution (default: 42 -> exact 2x2 pool of 84x84; legacy: 28)")
    p.add_argument("--channels", type=int, nargs=3, default=[32, 32, 24],
                   help="Top-to-bottom conv channel pyramid (default: 32 32 24; legacy: 16 16 16)")
    p.add_argument("--rec-kernel-size", type=int, nargs="+", default=[3, 5, 5],
                   help="Temporal recurrent conv kernel sizes (default: 3 5 5 for crisp 3-5 px/step optical flow)")
    p.add_argument("--top-spatial", type=int, default=6,
                   help="Top conv feature map spatial size before dense stack (default: 6 for 42x42; 4 for 28x28)")
    p.add_argument("--skip-span", type=int, default=2,
                   help="Synchronised spatial skip span across conv pyramid (default: 2 -> c0->c2; 0=off)")
    p.add_argument("--future-horizons", type=int, nargs="*", default=[2, 4],
                   help="Action-conditioned delayed multi-step rollout horizons trained online via HierarchyStateHistory (default: 2 4; pass 0 to disable)")
    p.add_argument("--future-weight", type=float, default=0.25,
                   help="Weight of action-conditioned multi-step rollout loss in Tier-1 WM update (default: 0.25)")
    p.add_argument("--policy-hidden-dim", type=int, default=0,
                   help="Optional residual MLP hidden width for continuous Squashed-Gaussian policy head (default: 0 -> fast spatial linear template)")
    p.add_argument("--cont-efe-blend", type=float, default=0.20,
                   help="System-2 continuous plan_cem_efe action blend weight over System-1 habitual policy (default: 0.20)")
    p.add_argument("--cont-entropy-coef", type=float, default=0.005,
                   help="Differential Gaussian entropy bonus for continuous policy (default: 0.005)")
    p.add_argument("--conv-mod-temperature", type=float, default=0.25,
                   help="Softmax temperature for K-basis conv action modulation HyperNet (default: 0.25 for crisp counterfactual routing)")
    p.add_argument("--eval-every", type=int, default=100, help="Evaluate & render/save video every N episodes (0=off)")
    p.add_argument("--eval-episodes", type=int, default=3, help="Fixed unseen tracks per evaluation")
    p.add_argument("--controller", choices=("efe", "policy", "bank"), default="efe",
                   help="'efe' = System-2 plan_discrete_efe with W-MCAHN + System-1 BayesianHabitualPolicy prior (recommended); "
                        "'policy' = System-1 BayesianHabitualPolicy (Pillar-2 Bayesian critic + KL-anchored policy); "
                        "'bank' = zero-rollout Dueling BayesianActionHorizonBank")
    p.add_argument("--efe-horizon", type=int, default=3,
                   help="Rollout horizon H when --controller efe (default: 3 -> AXIOM warm-started CEM; 2 -> exact)")
    p.add_argument("--efe-particles", type=int, default=2, help="Particles per candidate policy when --controller efe")
    p.add_argument("--efe-cem-iters", type=int, default=1,
                   help="Warm-started AXIOM CEM iterations per step when A^H > 64 (default: 1)")
    p.add_argument("--efe-cem-candidates", type=int, default=24,
                   help="Structured CEM candidate sequences per step when A^H > 64 (default: 24)")
    p.add_argument("--efe-beta", type=float, default=0.35, help="System-2 EFE precision relative to habitual prior")
    p.add_argument("--enable-cognitive-control", dest="use_cognitive_control", action="store_true",
                   help="Opt into v0.4 4-tier MetaControl (M3/M2/M1) + Intermittent Active Inference (useful for H>=4 / large CEM budgets)")
    p.add_argument("--cognitive-surprise-z", type=float, default=1.2,
                   help="Surprise z-score threshold waking M3 habit -> M2 System-2 deliberation when --enable-cognitive-control (default: 1.2)")
    p.add_argument("--core-dim", type=int, default=64,
                   help="Top-level traced tpch_control core width above dense layers (default: 64)")
    p.add_argument("--dense-widths", type=int, nargs="*", default=[48, 48],
                   help="Traced dense tpch_hidden widths between core and c0 (default: 48 48; pass 0 for conv+core only)")
    p.add_argument("--alm-alpha", type=float, default=0.0,
                   help="Optional damped PC-ALM dual ascent rate (excels on unidirectional SGD-settled chains without HEP; keep 0.0 with Adam+HEP+bPC)")
    p.add_argument("--alm-decay", type=float, default=0.08,
                   help="PC-ALM dual damping preventing long-T ringing when --alm-alpha > 0 (default: 0.08)")
    p.add_argument("--lookahead-kappa", type=float, default=0.0,
                   help="Optional Discrete Latent Equilibrium prospective velocity lookahead (for low n_infer_steps=1..3; default: 0.0)")
    p.add_argument("--prox-l1", type=float, default=0.0,
                   help="Optional exact proximal L1 activity sparsity soft-thresholding (scale <= 0.05*activity_lr, e.g. 5e-4 for Adam 1.5e-2; default: 0.0)")
    p.add_argument("--channel-kwta-ratio", type=float, default=None,
                   help="Optional filter-level conv channel k-WTA keep ratio in (0, 1] (best on wide >=32-ch conv stacks; default: None)")
    p.add_argument("--no-stratified-novelty", dest="use_stratified_novelty", action="store_false",
                   help="Disable layer-stratified novelty & ART vigilance slow-weight guard")
    p.add_argument("--no-product-key", dest="use_product_key", action="store_false",
                   help="Disable Tier-2.5 O(sqrt(N)) sparse Product-Key Semantic Memory+")
    p.add_argument("--wmcahn-similarity", choices=("whitened_cosine", "whitened_l1", "cosine", "l1"),
                   default="whitened_cosine",
                   help="Tier-3 W-MCAHN similarity metric (use whitened_l1 for extra outlier robustness)")
    p.add_argument("--no-highways", dest="use_highways", action="store_false",
                   help="Disable Error Highways (HEP) from obs to upper conv/dense layers")
    p.add_argument("--no-dp-pam", dest="use_dp_pam", action="store_false",
                   help="Disable DP-Cache novelty gating, PAM co-occurrence graph, and CLS replay")
    p.add_argument("--pam-replay-every", type=int, default=8,
                   help="Interleaved PAM->Titans/HOPE CLS replay period in steps (default: 8)")
    p.add_argument("--enable-precision-modulator", action="store_true",
                   help="Enable Pillar-1 heteroscedastic precision modulator on obs (recommended with --domain-randomize)")
    p.add_argument("--enable-rnn-successor", action="store_true",
                   help="Enable single-matrix flexible-horizon RNN-S successor operator")
    p.add_argument("--enable-path-vector", action="store_true",
                   help="Enable Non-Hebbian HD Path Vector familiarity policy & rotating BTSP windows")
    p.add_argument("--enable-hybrid-rslds", action="store_true",
                   help="Enable online B=1 Nonparametric Hybrid rSLDS + first-exit Semi-MDP wakeups")
    p.add_argument("--enable-discrete-aif", action="store_true",
                   help="Enable orthogonal ExpandingRegimeState + MacroSRState + periodic BMR")
    p.add_argument("--bmr-every", type=int, default=250,
                   help="Steps between replay-free regime BMR consolidation sweeps when --enable-discrete-aif")
    p.add_argument("--enable-object-slots", action="store_true",
                   help="Enable topology-agnostic salience-gated ObjectSlotState + ObjectIdentityState (auto-attached to finest conv map)")
    p.add_argument("--eval-temperature", type=float, default=0.25,
                   help="Active Inference posterior sampling temperature during eval (breaks speed=0 argmax tie deadlocks)")
    p.add_argument("--greedy-eval", action="store_true",
                   help="Use deterministic argmax during eval instead of sharpened posterior sampling")
    p.add_argument("--bank-beta", type=float, default=8.0, help="Boltzmann precision when --controller bank")
    p.add_argument("--w-param-ig", type=float, default=0.05, help="Bayesian Parameter IG weight when --controller bank")
    p.add_argument("--max-horizon", type=int, default=16, help="Longest explicit visual multi-horizon forecast lag")
    p.add_argument("--wm-lr", type=float, default=3.0e-4, help="Online world-model Adam learning rate (default: 3e-4)")
    p.add_argument("--policy-lr", type=float, default=3.0e-4, help="Habitual policy AdamW learning rate")
    p.add_argument("--kl-ema-coef", type=float, default=0.10, help="Active Inference KL-to-EMA habitual trust-region weight")
    p.add_argument("--entropy-coef", type=float, default=0.015, help="Shannon entropy bonus preventing action collapse")
    p.add_argument("--n-infer-steps", type=int, default=10, help="PC settling steps per frame (default: 10 for 6-layer conv+dense stack)")
    p.add_argument("--freeze-wm-after", type=int, default=-1, help="Optionally freeze WM weights after N eps (-1=never, 100%% online)")
    p.add_argument("--no-3tier", dest="use_3tier", action="store_false", help="Disable Tier-2 Titans/HOPE & Tier-3 W-MCAHN")
    p.add_argument("--gamma", type=float, default=0.99, help="Discount factor for multi-horizon value targets")
    p.add_argument("--explore-eps", type=float, default=0.30, help="Initial gas-prior mixing weight")
    p.add_argument("--explore-eps-end", type=float, default=0.05, help="Final gas-prior mixing weight")
    p.add_argument("--explore-decay-episodes", type=int, default=150, help="Episodes to anneal explore-eps")
    p.add_argument("--prior-gas", type=float, default=0.50, help="Gas probability in exploration prior")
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
                   help="Save side-by-side imagination rollout .mp4 and Left/Gas/Right counterfactual .png (default: on)")
    p.add_argument("--no-save-imagination", dest="save_imagination", action="store_false",
                   help="Disable saving imagination videos and counterfactual storyboards")
    p.add_argument("--imagination-horizon", type=int, default=4,
                   help="Number of imagined rollout frames to render when --controller policy/bank (EFE uses --efe-horizon)")
    p.add_argument("--save-checkpoints", action="store_true", help="Save full 3-tier checkpoints every eval")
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
    run_dir = Path(args.out_dir) if args.out_dir else (Path.cwd() / "outputs" / f"carracing_ai_{ts}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"

    with log_path.open("w", encoding="utf-8", buffering=1) as log_f:
        with redirect_stdout(Tee(sys.stdout, log_f)), redirect_stderr(Tee(sys.stderr, log_f)):
            print(f"Run directory: {run_dir}")
            print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
            print(f"Args: {vars(args)}\n")
            run(args, run_dir)
            print(f"Finished: {datetime.now().isoformat(timespec='seconds')}")
