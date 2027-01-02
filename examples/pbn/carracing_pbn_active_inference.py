r"""carracing_pbn_active_inference.py

CarRacing-v3 online ($B=1, T=1$) world-modelling, RL/TD, and Active Inference
benchmark powered directly by the general-purpose `PbnAgent` (`pc_nox.models.pbn`).

All general agent machinery lives inside `pc_nox.models.pbn`:
  * Tier-1 Online Local-Gradient PBN (`mamba3` / `dpc_cgc` / `cgc` / `tpch_memory`,
    Online SIGReg, CoordConv + SpatialSoftArgmax, Spatial KalmanPrecisionMerge,
    Sensory Error Highways, exact local e-prop traces),
  * Lifelong 3-Tier Memory (Titans/HOPE + Product-Key + DP-PAM W-MCAHN) +
    Slow-EMA Continual Anchor + Tier-1 Keyframe/Generative CLS Replay,
  * Multi-Space Active Inference Planner (`--planning-space observation|latent|hybrid`,
    selectable `--planning-levels`, MPPI-iCEM colored-noise antithetic planner,
    optional multi-center CBO-MPPI `--efe-n-centers`, opt-in GradCEM,
    surprise-gated action chunking, and surprise-gated System-2 OOD damping),
  * Built-in Online Multi-Horizon RL/TD (`pbn_agent_learn_reward` with
    positive-gated policy EMA, bounded crash repulsion, and critic terminal
    bootstrapping) arbitrated smoothly against System-2 EFE via `--efe-blend`.

This script contains ONLY CarRacing-v3 environment specifics (42x42 crop,
2-D pedal `[steer, accel] -> 3-D [steer, gas, brake]` wrapper, windshield
sightline preference, annealed gas-prior schedule, and live/video/counterfactual
visualisation).

Usage
-----
    # Default 1000-episode continuous online PbnAgent (fast warmup + ~55 st/s with autotune):
    python examples/pbn/carracing_pbn_active_inference.py --xla-autotune --jax-cache-dir ~/.cache/pc_nox_xla

    # Exact 1-step-replan CBO-MPPI (N=32x2, C=2, commit=1):
    python examples/pbn/carracing_pbn_active_inference.py --efe-cem-candidates 32 --efe-cem-iters 2 --efe-n-centers 2 --plan-commit-steps 1 --no-render-eval

    # Fast latent or hybrid planning spaces (or pure RL with --efe-blend 0):
    python examples/pbn/carracing_pbn_active_inference.py --planning-space hybrid --rollout-dtype bfloat16 --no-render-eval
    python examples/pbn/carracing_pbn_active_inference.py --planning-space latent --xla-autotune --no-render-eval
    python examples/pbn/carracing_pbn_active_inference.py --discrete --no-render-eval
"""

from __future__ import annotations

import math
import os
import sys

# Pre-JAX bootstrap: configure XLA autotuning & persistent compilation cache before importing JAX
_want_autotune = "--xla-autotune" in sys.argv
_want_bf16 = ("--rollout-dtype=bfloat16" in sys.argv) or (
    "--rollout-dtype" in sys.argv
    and sys.argv.index("--rollout-dtype") + 1 < len(sys.argv)
    and sys.argv[sys.argv.index("--rollout-dtype") + 1] == "bfloat16"
)
_want_obs_space = ("--planning-space" not in sys.argv and "--planning-space=latent" not in sys.argv and "--planning-space=hybrid" not in sys.argv) or (
    "--planning-space=observation" in sys.argv
) or (
    "--planning-space" in sys.argv
    and sys.argv.index("--planning-space") + 1 < len(sys.argv)
    and sys.argv[sys.argv.index("--planning-space") + 1] == "observation"
)
if _want_autotune and not (_want_bf16 and _want_obs_space):
    os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false")
else:
    if _want_autotune and _want_bf16 and _want_obs_space:
        print(
            "  [xla] Note: disabling conv autotuning for observation-space BF16 rollouts "
            "(avoids cuDNN 9 CUDNN_STATUS_EXECUTION_FAILED on odd-channel 2-D convs).",
            file=sys.stderr,
        )
    os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

_pre_cache_dir = None
for _ai, _arg in enumerate(sys.argv):
    if _arg == "--jax-cache-dir" and _ai + 1 < len(sys.argv):
        _pre_cache_dir = sys.argv[_ai + 1]
    elif _arg.startswith("--jax-cache-dir="):
        _pre_cache_dir = _arg.split("=", 1)[1]

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
import time
from typing import List, Optional, Tuple

import equinox as eqx
import gymnasium as gym
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

if _pre_cache_dir:
    Path(_pre_cache_dir).mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(Path(_pre_cache_dir).resolve()))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

from pc_nox.models.graph import log_spaced_horizons
from pc_nox.models.pbn import (
    PbnAgentConfig,
    PbnEFEWeights,
    PbnLatentEFEWeights,
    PbnPackedAgentState,
    build_pbn_agent,
    make_packed_pbn_agent_kernels,
    predict_pbn_multihorizon,
    rollout_pbn_imagination,
    save_pbn_agent_checkpoint,
    unpack_pbn_agent_state,
)

# CarRacing-v3 action & crop constants
NUM_ACTIONS = 5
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


def pedal_to_car_action(pedal_2d: np.ndarray) -> np.ndarray:
    """Map continuous 2-D `[steer, accel] in [-1, 1]^2` to Box2D `[steer, gas, brake]`."""
    p = np.asarray(pedal_2d, dtype=np.float32).reshape(2)
    steer = float(STEER_SCALE * np.clip(p[0], -1.0, 1.0))
    accel = float(np.clip(p[1], -1.0, 1.0))
    gas = float(GAS_SCALE * max(accel, 0.0))
    brake = float(BRAKE_SCALE * max(-accel, 0.0))
    return np.asarray([steer, gas, brake], dtype=np.float32)


# --------------------------------------------------------------------------- #
# 1. CarRacing-v3 Environment Wrapper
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
    """Visual road fraction just ahead of the car hood."""
    patch = frame[52:64, 40:56].astype(np.float32) / 255.0
    is_grass = (patch[:, :, 1] > patch[:, :, 0] + 0.08) & (patch[:, :, 1] > patch[:, :, 2] + 0.08)
    return float(1.0 - np.mean(is_grass))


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
        fast_render: bool = True,
    ):
        self.continuous = bool(continuous)
        self.obs_size = int(obs_size)
        self.action_repeat = int(action_repeat)
        self.stall_limit = int(stall_limit)
        self.speed_bonus = float(speed_bonus)
        self.reward_scale = float(reward_scale)
        self.capture_rgb = bool(capture_rgb)
        self.fast_render = bool(fast_render) and (not self.capture_rgb)
        self.env = gym.make(
            "CarRacing-v3",
            continuous=self.continuous,
            lap_complete_percent=lap_complete_percent,
            domain_randomize=domain_randomize,
            render_mode="rgb_array" if capture_rgb else None,
            disable_env_checker=True,
        )
        self.stall = 0
        self._orig_render = getattr(self.env.unwrapped, "_render", None)
        self._fast_render_fn = None
        self._fast_surf = None
        self._grass_arr = None
        self._field_arr = None

    def _build_fast_render(self):
        """Build a vectorized frustum-culled HUD-free state_pixels renderer (~2.2x faster, cropped-obs parity)."""
        if not self.fast_render or self._orig_render is None:
            return self._orig_render
        try:
            import pygame
            from pygame import gfxdraw
            from gymnasium.envs.box2d.car_racing import (
                GRASS_DIM,
                PLAYFIELD,
                SCALE,
                STATE_H,
                STATE_W,
                WINDOW_H,
                WINDOW_W,
                ZOOM,
            )
        except Exception:
            return self._orig_render

        u = self.env.unwrapped
        if self._fast_surf is None:
            self._fast_surf = pygame.Surface((WINDOW_W, WINDOW_H))
        if self._grass_arr is None:
            grass_polys = [
                [
                    (GRASS_DIM * x + GRASS_DIM, GRASS_DIM * y),
                    (GRASS_DIM * x, GRASS_DIM * y),
                    (GRASS_DIM * x, GRASS_DIM * y + GRASS_DIM),
                    (GRASS_DIM * x + GRASS_DIM, GRASS_DIM * y + GRASS_DIM),
                ]
                for x in range(-20, 20, 2)
                for y in range(-20, 20, 2)
            ]
            self._grass_arr = np.asarray(grass_polys, dtype=np.float64)
            self._field_arr = np.asarray(
                [
                    [PLAYFIELD, PLAYFIELD],
                    [PLAYFIELD, -PLAYFIELD],
                    [-PLAYFIELD, -PLAYFIELD],
                    [-PLAYFIELD, PLAYFIELD],
                ],
                dtype=np.float64,
            )

        road_arr = np.asarray([[(p[0], p[1]) for p in poly] for poly, _ in u.road_poly], dtype=np.float64)
        road_cols = [tuple(int(c) for c in col) for _, col in u.road_poly]
        grass_col = tuple(int(c) for c in u.grass_color)
        bg_col = tuple(int(c) for c in u.bg_color)
        surf = self._fast_surf
        grass_arr = self._grass_arr
        field_arr = self._field_arr
        orig_render = self._orig_render

        def _render_fast(mode: str):
            if mode != "state_pixels":
                return orig_render(mode)
            if "t" not in u.__dict__:
                return None
            u.surf = surf
            angle = -u.car.hull.angle
            zoom = 0.1 * SCALE * max(1.0 - u.t, 0.0) + ZOOM * SCALE * min(u.t, 1.0)
            scroll_x = -(u.car.hull.position[0]) * zoom
            scroll_y = -(u.car.hull.position[1]) * zoom
            ca, sa = math.cos(angle), math.sin(angle)
            tx = WINDOW_W / 2.0 + (scroll_x * ca - scroll_y * sa)
            ty = WINDOW_H / 4.0 + (scroll_x * sa + scroll_y * ca)
            rot = np.array([[ca * zoom, sa * zoom], [-sa * zoom, ca * zoom]], dtype=np.float64)
            tvec = np.array([tx, ty], dtype=np.float64)
            if u.t < 1.0:
                surf.fill((0, 0, 0))
                fp = (field_arr @ rot + tvec).tolist()
                gfxdraw.aapolygon(surf, fp, bg_col)
                gfxdraw.filled_polygon(surf, fp, bg_col)
            else:
                surf.fill(bg_col)
            for arr, cols in ((grass_arr, None), (road_arr, road_cols)):
                pts = arr @ rot + tvec
                in_x = (pts[:, :, 0].max(axis=1) >= -4.0) & (pts[:, :, 0].min(axis=1) <= WINDOW_W + 4.0)
                in_y = (pts[:, :, 1].max(axis=1) >= -4.0) & (pts[:, :, 1].min(axis=1) <= WINDOW_H + 4.0)
                vis = np.flatnonzero(in_x & in_y)
                pts_vis = pts[vis]
                if cols is None:
                    for p in pts_vis.tolist():
                        gfxdraw.aapolygon(surf, p, grass_col)
                        gfxdraw.filled_polygon(surf, p, grass_col)
                else:
                    for idx, p in zip(vis, pts_vis.tolist()):
                        c = cols[idx]
                        gfxdraw.aapolygon(surf, p, c)
                        gfxdraw.filled_polygon(surf, p, c)
            u.car.draw(surf, zoom, (tx, ty), angle, False)
            flipped = pygame.transform.flip(surf, False, True)
            return u._create_image_array(flipped, (STATE_W, STATE_H))

        return _render_fast

    def reset(self, seed: int) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        unwrapped = self.env.unwrapped
        if self._orig_render is not None:
            unwrapped._render = self._orig_render
        frame, _ = self.env.reset(seed=int(seed))
        self.stall = 0
        self._fast_render_fn = self._build_fast_render()
        if self._fast_render_fn is not None:
            unwrapped._render = self._fast_render_fn
        noop = np.zeros((3,), dtype=np.float32) if self.continuous else 0
        skip_intermediate_render = (not self.capture_rgb) and hasattr(unwrapped, "_render")
        if skip_intermediate_render:
            base_render = unwrapped._render
            try:
                unwrapped._render = lambda _mode: unwrapped.state
                for _ in range(11):
                    _, _, _, _, _ = self.env.step(noop)
            finally:
                unwrapped._render = base_render
            frame, _, _, _, _ = self.env.step(noop)
        else:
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

        unwrapped = self.env.unwrapped
        skip_intermediate_render = (
            (not self.capture_rgb) and (self.action_repeat > 1) and hasattr(unwrapped, "_render")
        )
        if skip_intermediate_render:
            # Skip discarded intermediate pygame state_pixels renders (~6.4 ms each) while
            # executing exact bit-identical Box2D physics, rewards, and TimeLimit accounting.
            orig_render = unwrapped._render
            rendered_final = False
            try:
                for rep_i in range(self.action_repeat):
                    if rep_i < self.action_repeat - 1:
                        unwrapped._render = lambda _mode: unwrapped.state
                    else:
                        unwrapped._render = orig_render
                        rendered_final = True
                    frame, r, terminated, truncated, _ = self.env.step(env_act)
                    raw_reward += float(r)
                    v = unwrapped.car.hull.linearVelocity
                    spd = float(np.hypot(v[0], v[1]))
                    speeds.append(spd)
                    bonus += self.speed_bonus * spd / 100.0
                    if terminated or truncated:
                        break
            finally:
                unwrapped._render = orig_render
            if not rendered_final:
                frame = unwrapped._render("state_pixels")
        else:
            for _ in range(self.action_repeat):
                frame, r, terminated, truncated, _ = self.env.step(env_act)
                raw_reward += float(r)
                v = unwrapped.car.hull.linearVelocity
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
# 2. Live Preview Window & Video / Counterfactual Storyboard Helpers
# --------------------------------------------------------------------------- #

class LiveFrameViewer:
    """Lightweight pygame preview window displaying `rgb_array` frames live.

    Lazily initialises only `pygame.display` on the first `show()` call and
    guards SDL event polling so display/Wayland/pygame quirks (such as pygame
    2.6's `KeyError: 0` in `event.get()`) never abort long training or eval runs.
    """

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
            self._pygame = pygame
            self.enabled = True
        except Exception as exc:
            print(f"  [render] Could not initialise live preview ({exc}); continuing headless.", flush=True)

    def show(self, frame: np.ndarray, caption: str = "") -> None:
        if not self.enabled or frame is None:
            return
        pg = self._pygame
        try:
            h, w = frame.shape[:2]
            if self._screen is None:
                if not pg.display.get_init():
                    pg.display.init()
                self._screen = pg.display.set_mode((w, h))
            if caption:
                pg.display.set_caption(caption)
            pg.event.pump()
            try:
                if pg.event.peek(pg.QUIT):
                    self.close()
                    return
            except Exception:
                pass
            surf = pg.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
            self._screen.blit(surf, (0, 0))
            pg.display.flip()
        except Exception as exc:
            print(f"  [render] Live preview disabled after display error ({exc}); continuing headless.", flush=True)
            self.close()

    def close(self) -> None:
        if self._pygame is not None and self.enabled:
            try:
                if self._pygame.display.get_init():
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
    """Convert `(3, H, W)` float image in `[-0.5, 0.5]` to `(tile, tile, 3)` uint8."""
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
    """Construct PBN bottom-to-top stage shapes for CarRacing's visual pyramid."""
    n_conv = len(channels_bottom_to_top)
    spatial_sizes: List[int] = []
    cur = int(obs_size)
    for i in range(n_conv):
        nxt = max(2, int(top_spatial)) if i == n_conv - 1 else max(int(top_spatial), (cur + 1) // 2)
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
# 3. Main Online Training & Evaluation Loop Powered Directly by `PbnAgent`
# --------------------------------------------------------------------------- #

def run(args: argparse.Namespace, run_dir: Path) -> None:
    key = jr.PRNGKey(args.seed)
    key, k_agent = jr.split(key, 2)

    obs_size = int(args.obs_size)
    channels_bt = tuple(reversed([int(c) for c in args.channels]))
    dense_widths = tuple(int(w) for w in args.dense_widths if int(w) > 0)
    stage_shapes = build_pbn_stage_shapes(
        obs_size, channels_bt, dense_widths, int(args.core_dim), int(args.top_spatial)
    )

    # Resolve backwards-compatible --imagination-mode alias onto --planning-space
    if args.imagination_mode is not None:
        planning_space = "observation" if args.imagination_mode == "pixel" else str(args.imagination_mode)
    else:
        planning_space = str(args.planning_space)

    mh_horizons = tuple(int(h) for h in log_spaced_horizons(args.max_horizon, 4))
    max_mh = mh_horizons[-1]
    use_traces = bool(args.enable_eligibility_traces and args.memory_kind in ("mamba3", "dpc_cgc", "cgc"))
    use_mc = bool(args.dropout_rate > 0.0 and args.efe_particles > 1 and args.w_mc_ig > 0.0)
    eff_efe_particles = int(args.efe_particles) if use_mc else 1

    eff_efe_blend = float(args.efe_blend) if args.controller == "efe" else 0.0
    eff_mem_scope = "all" if args.memory_scope == "auto" else str(args.memory_scope)

    agent_cfg = PbnAgentConfig(
        stage_shapes=stage_shapes,
        variant="online_local",
        sigreg_mode=str(args.sigreg_mode),
        sigreg_weight=float(args.sigreg_weight),
        memory_kind=str(args.memory_kind),
        enable_eligibility_traces=use_traces,
        enable_precision=bool(args.enable_precision),
        precision_granularity=str(args.precision_granularity),
        prior_merge=str(args.prior_merge),
        conv_decoder_kind=str(args.conv_decoder),
        coord_conv=bool(args.coord_conv),
        pool_mode=str(args.pool_mode),
        highway_alpha=0.1 if args.use_highways else 0.0,
        max_horizon=32.0,
        dropout_rate=float(args.dropout_rate),
        wm_lr=float(args.wm_lr),
        enable_internal_attention=bool(args.enable_internal_attention),
        enable_3tier=bool(args.use_3tier),
        enable_dp_pam=bool(args.use_dp_pam and args.use_3tier),
        enable_product_key=bool(args.use_product_key and args.use_3tier),
        enable_stratified_novelty=bool(args.use_stratified_novelty),
        memory_scope=eff_mem_scope,
        decode_mode=str(args.decode_mode),
        enable_continual_anchor=bool(args.use_continual_anchor),
        anchor_strength=float(args.anchor_strength),
        anchor_ema_decay=0.998,
        anchor_warmup_steps=int(args.anchor_warmup),
        enable_tier1_replay=bool(args.use_tier1_replay),
        replay_mode=str(args.replay_mode),
        replay_every=int(args.replay_every),
        replay_min_fill=int(args.replay_min_fill),
        replay_lr_scale=float(args.replay_lr_scale),
        auto_refresh_every=int(args.auto_refresh_every),
        control_timing="transition",
        action_mode="continuous" if args.continuous else "discrete",
        num_actions=NUM_ACTIONS,
        action_low=PEDAL_LOW,
        action_high=PEDAL_HIGH,
        intero_dim=3,
        planning_space=planning_space,
        planning_levels=str(args.planning_levels),
        rollout_dtype=str(args.rollout_dtype),
        ensemble_members=int(args.ensemble_members),
        ensemble_hidden_dim=int(args.ensemble_hidden_dim),
        ensemble_lr=float(args.ensemble_lr),
        ensemble_replay_capacity=int(args.ensemble_replay_capacity),
        efe_horizon=int(args.efe_horizon),
        efe_beta=float(args.efe_beta),
        efe_max_exact_policies=64,
        efe_cem_samples=int(args.efe_cem_candidates),
        efe_cem_elites=max(4, int(args.efe_cem_candidates) // 4),
        efe_cem_iters=int(args.efe_cem_iters),
        efe_init_std=(0.45, float(args.efe_accel_std)) if args.continuous else 0.5,
        efe_particles=eff_efe_particles,
        efe_mc_dropout=use_mc,
        efe_noise_beta=float(args.efe_noise_beta),
        efe_elite_keep_frac=float(args.efe_elite_keep_frac),
        efe_n_centers=int(args.efe_n_centers),
        efe_grad_refine_steps=int(args.efe_grad_refine_steps),
        efe_weights=PbnLatentEFEWeights(
            risk=1.0,
            ambiguity=float(args.w_ambiguity),
            epistemic_ig=float(args.w_epistemic_ig),
            param_ig=float(args.w_latent_param_ig),
            mh_shortcut_weight=float(args.w_mh_shortcut),
            discount=0.95,
        ),
        obs_efe_weights=PbnEFEWeights(
            risk=1.0,
            ambiguity=float(args.w_ambiguity),
            mc_epistemic_ig=float(args.w_mc_ig),
            param_ig=0.0,
            discount=0.95,
        ),
        efe_blend=eff_efe_blend,
        plan_commit_steps=int(args.plan_commit_steps),
        replan_surprise_z=float(args.replan_surprise_z),
        s2_ood_surprise_z=float(args.s2_ood_surprise_z),
        s2_min_trust=float(args.s2_min_trust),
        enable_multihorizon=True,
        mh_horizons=mh_horizons,
        mh_cov_mode=str(args.mh_cov_mode),
        mh_cov_rank=int(args.mh_cov_rank),
        mh_target_mode="obs_and_intero",
        mh_obs_pool_shape=(7, 7),
        enable_habit=True,
        enable_rl=True,
        belief_mode=str(args.belief_mode),
        rgb_pool_shape=(14, 14),
        err_pool_shape=(7, 7),
        habit_lr=float(args.policy_lr),
        habit_hidden_dim=int(args.policy_hidden_dim),
        habit_ema_decay=float(args.ema_decay),
        habit_ema_gate_positive=bool(args.ema_gate_positive),
        habit_kl_ema_coef=float(args.kl_ema_coef),
        habit_kl_prior_coef=float(args.kl_prior_coef),
        habit_entropy_coef=float(args.cont_entropy_coef if args.continuous else args.entropy_coef),
        habit_init_mean_bias=(0.0, 0.35) if args.continuous else None,
        habit_prior_raw_u=(0.0, 0.35) if args.continuous else None,
        habit_awr_temperature=float(args.awr_temperature),
        habit_awr_max_weight=10.0,
        habit_awr_neg_repel=float(args.awr_neg_repel),
        rl_gamma=float(args.gamma),
        rl_value_horizons=(5, 20, 40),
        rl_update_mode=str(args.update_mode),
        rl_grad_accum=int(args.policy_grad_accum),
        rl_critic_bootstrap_weight=0.25,
        rl_target_clip=(-20.0, 40.0),
        efe_distill_weight=float(args.efe_distill_weight),
    )

    agent = build_pbn_agent((3, obs_size, obs_size), config=agent_cfg, key=k_agent)
    state = agent.state
    hcfg = agent.pbn_system.hier_config
    n_wm_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(eqx.filter(state.model, eqx.is_array)))

    print("Unified PbnAgent CarRacing-v3 Calibration:")
    print(
        f"  action_mode          = {'CONTINUOUS pedal[steer,accel]->[steer,gas,brake]' if args.continuous else 'DISCRETE (5 actions)'} "
        f"| obs=(3, {obs_size}, {obs_size}) | stages={stage_shapes} | PBN params={n_wm_params:,}"
    )
    print(
        f"  PBN core             = memory={args.memory_kind} (e-prop={use_traces}) | sigreg={args.sigreg_mode} | "
        f"coord_conv={args.coord_conv} | pool={args.pool_mode} | precision={agent_cfg.enable_precision}({state.model.config.precision_granularity}) "
        f"| merge={state.model.config.prior_merge}"
    )
    print(
        f"  planning / EFE       = space={planning_space} (dtype={args.rollout_dtype}) | levels={agent.pbn_system.latent_levels} (z_dim={agent.latent_dim}) "
        f"| H={args.efe_horizon} | N={args.efe_cem_candidates}x{args.efe_cem_iters} | centers={args.efe_n_centers} "
        f"| noise_beta={args.efe_noise_beta} | commit={args.plan_commit_steps} | s2_ood_z={args.s2_ood_surprise_z}"
    )
    print(
        f"  RL / continual       = efe_blend={eff_efe_blend:.2f} | rl_horizons={agent.rl_horizons} | mode={args.update_mode} "
        f"| ema={args.ema_decay} (pos_gate={args.ema_gate_positive}, neg_repel={args.awr_neg_repel}) "
        f"| anchor={hcfg.enable_continual_anchor} (lam={hcfg.continual_anchor_config.anchor_strength}) "
        f"| t1_replay={hcfg.enable_tier1_replay} ({hcfg.replay_config.mode}/{hcfg.replay_config.replay_every})"
    )
    print(
        f"  belief / MH          = belief_mode={args.belief_mode} (dim={agent.belief_dim}) "
        f"| mh_horizons={mh_horizons} (cov={state.mh_state.head_config.cov_mode}) | fast_render={args.fast_render}"
    )
    print("=" * 88, flush=True)

    # --- CarRacing-Specific Differentiable Windshield Sightline Preferences --- #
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

    def _mh_intero_risk(fc_dict):
        costs = []
        for fc in fc_dict.values():
            rgb7 = jnp.reshape(fc.mean[: 3 * 7 * 7], (3, 7, 7)) + 0.5
            hood7 = rgb7[:, 4:6, 2:5]
            far7 = rgb7[:, 2:4, 2:5]
            ahead7 = rgb7[:, 0:2, 2:5]
            hood_g = jax.nn.sigmoid(14.0 * (hood7[1] - jnp.maximum(hood7[0], hood7[2]) - 0.06))
            far_g = jax.nn.sigmoid(14.0 * (far7[1] - jnp.maximum(far7[0], far7[2]) - 0.06))
            ahead_g = jax.nn.sigmoid(14.0 * (ahead7[1] - jnp.maximum(ahead7[0], ahead7[2]) - 0.06))
            vis_on_t = 0.65 * (1.0 - jnp.mean(hood_g)) + 0.35 * (1.0 - jnp.mean(far_g))
            sight7 = 1.0 - jnp.mean(ahead_g)
            i_mh = fc.mean[-3:]
            on_t = 0.50 * jnp.clip(i_mh[2], 0.0, 1.0) + 0.50 * vis_on_t
            spd_n = jnp.clip(i_mh[1], 0.0, 1.5)
            mov7 = jnp.clip(spd_n / 0.25, 0.0, 1.0)
            stall7 = 0.50 * jax.nn.relu(0.20 - spd_n)
            clr7 = on_t * sight7
            safe_spd7 = 0.85 * spd_n * on_t * (0.35 + 0.65 * sight7) - 0.50 * (spd_n ** 2) * (1.0 - clr7)
            costs.append(-(1.0 * i_mh[0] + safe_spd7 + 0.35 * on_t * mov7 - stall7))
        return jnp.mean(jnp.stack(costs))

    def _carracing_risk_fn(ro):
        i = ro.intero_mean  # (H, 3) = [reward/5, speed/50, on_track]
        if getattr(ro, "obs_mean", None) is not None and args.continuous:
            obs_rgb = ro.obs_mean + 0.5  # (H, 3, S, S)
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
            moving = jnp.clip(speed_norm / 0.25, 0.0, 1.0)
            stall_pen = 0.50 * jax.nn.relu(0.20 - speed_norm)
            clear_ahead = on_trk * sightline
            safe_speed = 0.85 * speed_norm * on_trk * (0.35 + 0.65 * sightline) - 0.50 * (speed_norm ** 2) * (1.0 - clear_ahead)
            return -(1.00 * i[:, 0] + safe_speed + 0.35 * on_trk * moving - stall_pen)
        on_trk = jnp.clip(i[:, 2], 0.0, 1.0)
        speed_norm = jnp.clip(i[:, 1], 0.0, 1.5)
        if args.continuous:
            moving = jnp.clip(speed_norm / 0.25, 0.0, 1.0)
            stall_pen = 0.50 * jax.nn.relu(0.20 - speed_norm)
            safe_speed = 0.85 * speed_norm * on_trk - 0.50 * (speed_norm ** 2) * (1.0 - on_trk)
            return -(1.00 * i[:, 0] + safe_speed + 0.35 * on_trk * moving - stall_pen)
        return -(0.55 * i[:, 0] + 0.15 * speed_norm + 0.25 * on_trk)

    gas_prior = make_gas_prior(args.prior_gas)

    # --- Packed Buffer-Donated Fused `PbnAgent` Kernels (0.1 ms Dispatch!) --- #
    kernels, packed_state = make_packed_pbn_agent_kernels(
        agent,
        state,
        risk_fn=_carracing_risk_fn,
        mh_risk_fn=_mh_intero_risk,
        goal_salience_fn=_road_goal_salience if args.enable_internal_attention else None,
        prior_probs=None if args.continuous else gas_prior,
        eval_temperature=None if (args.continuous or args.greedy_eval) else float(args.eval_temperature),
        distill_habit=(float(args.efe_distill_weight) > 0.0),
    )
    spec = kernels.spec
    imag_h = int(args.efe_horizon) if eff_efe_blend > 0.0 else int(args.imagination_horizon)

    @jax.jit
    def imagine_strip_packed_jit(wm_b, hier_b, mh_b, ep_b, o_j, act_j, k):
        model_s, _ = spec.wm.unpack(wm_b)
        hier_s = spec.hier.unpack(hier_b)
        mh_s = spec.mh.unpack(mh_b)
        ep_t = spec.ep.unpack(ep_b)
        cont_plan_m, committed_p = ep_t[1], ep_t[2]
        last_y_comb, prev_z_s, prev_ctrl_s = ep_t[7], ep_t[13], ep_t[14]
        if args.continuous:
            if cont_plan_m is not None:
                best_seq = cont_plan_m[:imag_h]
            else:
                best_seq = jnp.broadcast_to(act_j[None, :], (imag_h, PEDAL_DIM))
        else:
            if committed_p is not None and committed_p.ndim == 1:
                seq_int = committed_p[:imag_h].astype(jnp.int32)
            else:
                seq_int = jnp.full((imag_h,), act_j.astype(jnp.int32), dtype=jnp.int32)
            best_seq = jax.nn.one_hot(seq_int, NUM_ACTIONS, dtype=jnp.float32)
        roll = rollout_pbn_imagination(
            model_s,
            hier_s.tick_state.pbn_state,
            horizon=best_seq.shape[0],
            control_seq=best_seq,
            x_init=o_j,
            n_particles=eff_efe_particles,
            mc_dropout=use_mc,
            hier_state=hier_s if args.use_3tier else None,
            hier_config=hcfg if args.use_3tier else None,
            latent_levels=agent.pbn_system.latent_levels if args.use_3tier else None,
            key=k,
        )
        fc = predict_pbn_multihorizon(mh_s, prev_z_s, action_summaries={max_mh: prev_ctrl_s})
        mh_far_rgb = jnp.reshape(fc[max_mh].mean[: 3 * 7 * 7], (3, 7, 7))
        return last_y_comb, roll.obs_mean, mh_far_rgb

    @jax.jit
    def imagine_frames_packed_jit(wm_b, hier_b, o_j, ctrl_seq, k):
        model_s, _ = spec.wm.unpack(wm_b)
        hier_s = spec.hier.unpack(hier_b)
        roll = rollout_pbn_imagination(
            model_s,
            hier_s.tick_state.pbn_state,
            horizon=ctrl_seq.shape[0],
            control_seq=ctrl_seq,
            x_init=o_j,
            n_particles=eff_efe_particles,
            mc_dropout=use_mc,
            hier_state=hier_s if args.use_3tier else None,
            hier_config=hcfg if args.use_3tier else None,
            latent_levels=agent.pbn_system.latent_levels if args.use_3tier else None,
            key=k,
        )
        return roll.obs_mean

    def _scheduled_efe_weight(ep_idx: int) -> float:
        if eff_efe_blend <= 0.0:
            return 0.0
        early_w = eff_efe_blend if args.efe_blend_early is None else float(args.efe_blend_early)
        if early_w <= eff_efe_blend:
            return eff_efe_blend * min(1.0, max(0, ep_idx - 8) / 20.0)
        if ep_idx <= 8:
            return 0.0
        if ep_idx < 20:
            return early_w * ((ep_idx - 8) / 12.0)
        dec_end = max(int(args.efe_blend_decay_episodes), 21)
        t = min(1.0, max(0.0, (ep_idx - 20) / float(dec_end - 20)))
        return early_w + (eff_efe_blend - early_w) * t

    # --- Evaluation Helper (Frozen Memory + Videos & Counterfactuals) --- #
    def evaluate(ep_completed: int, viewer: LiveFrameViewer, eval_env: CarRacingWrapper, cur_packed: PbnPackedAgentState):
        eval_key = jr.PRNGKey(int(args.seed) + 999_999 + int(ep_completed))
        eval_rets, eval_speeds, eval_ontrack = [], [], []
        eval_t1, eval_comb, eval_t2, eval_t3, eval_trust, eval_replan, eval_s2t = [], [], [], [], [], [], []
        action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)
        cont_actions_log: List[np.ndarray] = []
        saved_paths: List[Path] = []

        efe_w_ev = jnp.asarray(_scheduled_efe_weight(ep_completed), dtype=jnp.float32)
        mh_w_ev = jnp.asarray(float(args.w_mh_shortcut_pixel) * min(1.0, max(0, ep_completed - 15) / 25.0), dtype=jnp.float32)

        for idx in range(args.eval_episodes):
            track_seed = 10_000 + idx
            o_np, i_np, rgb0 = eval_env.reset(track_seed)
            # Clone packed buffers so donated eval kernels never mutate live training state
            ev_packed = cur_packed.clone()
            ev_packed = kernels.reset_episode(ev_packed, episode_id=10_000 + idx)
            prev_act = jnp.zeros((PEDAL_DIM,), dtype=jnp.float32) if args.continuous else jnp.asarray(0, dtype=jnp.int32)
            video_frames: List[np.ndarray] = [rgb0] if (rgb0 is not None and idx == 0) else []
            imag_frames: List[np.ndarray] = []
            cf_saved_path: Optional[Path] = None
            if idx == 0 and rgb0 is not None:
                viewer.show(rgb0, caption=f"pc-nox PbnAgent CarRacing Eval | Ep {ep_completed} | Track {idx + 1}")

            ep_ret = 0.0
            speeds, ontracks = [], []
            for st_i in range(args.max_steps):
                eval_key, ks, ki = jr.split(eval_key, 3)
                o_j = jnp.asarray(o_np)
                ev_packed, act_j, ev_m = kernels.step_eval(
                    ev_packed,
                    o_j,
                    action_taken=prev_act,
                    intero_target=i_np,
                    efe_weight=efe_w_ev,
                    mh_shortcut_weight=mh_w_ev,
                    key=ks,
                )
                act_np = np.asarray(act_j)
                ev_m_np = np.asarray(ev_m)
                eval_replan.append(float(ev_m_np[4]))
                eval_s2t.append(float(ev_m_np[5]))
                if args.continuous:
                    car_act = pedal_to_car_action(act_np)
                    cont_actions_log.append(car_act)
                    env_action = car_act
                else:
                    a = int(act_np)
                    action_counts[a] += 1
                    env_action = a

                if idx == 0 and args.save_imagination:
                    y_comb_j, imag_rgb_j, mh_far_j = imagine_strip_packed_jit(
                        ev_packed.wm, ev_packed.hier, ev_packed.mh, ev_packed.ep, o_j, act_j, ki
                    )
                    imag_frames.append(
                        make_imagination_strip(o_np, np.asarray(y_comb_j), np.asarray(imag_rgb_j), np.asarray(mh_far_j))
                    )
                    is_good_cf = (st_i >= 14 and float(i_np[2]) >= 0.55 and float(i_np[1]) >= 0.30)
                    is_fallback_cf = (st_i == min(30, max(args.max_steps // 2, 1)))
                    if cf_saved_path is None and (is_good_cf or is_fallback_cf):
                        cf_h = max(imag_h, int(args.imagination_horizon))
                        cf_rows = []
                        if args.continuous:
                            cf_specs = (
                                ("Left+Gas", (-0.85, 0.55)),
                                ("Straight Gas", (0.0, 0.75)),
                                ("Right+Gas", (0.85, 0.55)),
                                ("Hard Brake", (0.0, -1.0)),
                            )
                            for ci, (cf_name, cf_vec) in enumerate(cf_specs):
                                cf_seq = jnp.broadcast_to(jnp.asarray(cf_vec, dtype=jnp.float32)[None, :], (cf_h, PEDAL_DIM))
                                cf_rows.append((cf_name, np.asarray(imagine_frames_packed_jit(ev_packed.wm, ev_packed.hier, o_j, cf_seq, jr.fold_in(ki, ci + 1)))))
                        else:
                            for cf_name, cf_a in (("Left (a=2)", 2), ("Gas (a=3)", 3), ("Right (a=1)", 1)):
                                cf_seq = jax.nn.one_hot(jnp.full((cf_h,), cf_a, dtype=jnp.int32), NUM_ACTIONS, dtype=jnp.float32)
                                cf_rows.append((cf_name, np.asarray(imagine_frames_packed_jit(ev_packed.wm, ev_packed.hier, o_j, cf_seq, jr.fold_in(ki, cf_a)))))
                        cf_saved_path = save_counterfactual_storyboard(
                            o_np,
                            cf_rows,
                            run_dir / "videos" / f"eval_ep{ep_completed:04d}_counterfactual.png",
                            title=f"pc-nox PbnAgent Counterfactual ({obs_size}x{obs_size}) | Ep {ep_completed}, Step {st_i}",
                        )
                        if cf_saved_path is not None:
                            saved_paths.append(cf_saved_path)

                if st_i >= 1:
                    eval_t1.append(float(ev_m_np[0]))
                    eval_comb.append(float(ev_m_np[1]))
                    eval_t2.append(1.0 if int(round(float(ev_m_np[2]))) == 1 else 0.0)
                    eval_t3.append(1.0 if int(round(float(ev_m_np[2]))) == 2 else 0.0)
                    eval_trust.append(float(ev_m_np[3]))

                o_np, i_np, raw_r, _, term, trunc, spd, rgbs = eval_env.step(env_action)
                prev_act = act_j
                ep_ret += raw_r
                speeds.append(spd)
                ontracks.append(float(i_np[2]))
                if idx == 0 and rgbs:
                    if args.save_videos:
                        video_frames.extend(rgbs)
                    viewer.show(rgbs[-1], caption=f"pc-nox PbnAgent Eval | Ep {ep_completed} | Ret {ep_ret:.1f}")
                if term or trunc:
                    break

            eval_rets.append(ep_ret)
            eval_speeds.append(float(np.mean(speeds)) if speeds else 0.0)
            eval_ontrack.append(float(np.mean(ontracks)) if ontracks else 0.0)
            if idx == 0 and args.save_videos and video_frames:
                v_p = save_video(video_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}.mp4", fps=30)
                if v_p is not None:
                    saved_paths.append(v_p)
            if idx == 0 and args.save_imagination and imag_frames:
                i_p = save_video(
                    imag_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}_imagination.mp4",
                    fps=max(6, round(30 / max(args.action_repeat, 1))),
                )
                if i_p is not None:
                    saved_paths.append(i_p)

        print(
            f"\n  [EVAL @ ep {ep_completed:4d}] mean return {np.mean(eval_rets):+6.1f} "
            f"| tracks {[round(r, 1) for r in eval_rets]} "
            f"| speed {np.mean(eval_speeds):4.1f} | on_track {np.mean(eval_ontrack):.2f}",
            flush=True,
        )
        print(
            f"    PBN val_mse(T1/Comb)=({np.mean(eval_t1):.4f}/{np.mean(eval_comb):.4f}) "
            f"| T2/T3=({np.mean(eval_t2):.2f}/{np.mean(eval_t3):.2f}) trust3={np.mean(eval_trust):.2f} "
            f"| replan={100.0 * np.mean(eval_replan):.0f}% s2_trust={np.mean(eval_s2t):.2f}",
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
            act_dist = np.round(action_counts / max(action_counts.sum(), 1), 2).tolist()
            print(f"    actions {ACTION_NAMES} = {act_dist}", flush=True)
        for sp in saved_paths:
            print(f"    saved visual: {sp}", flush=True)
        if args.save_checkpoints:
            st_ckpt = unpack_pbn_agent_state(cur_packed)
            ckpt = save_pbn_agent_checkpoint(
                agent, st_ckpt, path=run_dir / "checkpoints" / f"ep{ep_completed:04d}",
                metadata={"episode": ep_completed, "eval_mean_return": float(np.mean(eval_rets))},
            )
            print(f"    saved PbnAgent checkpoint: {ckpt}", flush=True)
        print("", flush=True)

    # --- Online Training Loop --- #
    train_env = CarRacingWrapper(
        continuous=args.continuous, obs_size=obs_size, action_repeat=args.action_repeat,
        stall_limit=args.stall_limit, domain_randomize=args.domain_randomize,
        capture_rgb=False, fast_render=bool(args.fast_render),
    )
    eval_env = CarRacingWrapper(
        continuous=args.continuous, obs_size=obs_size, action_repeat=args.action_repeat,
        stall_limit=args.stall_limit, domain_randomize=args.domain_randomize,
        capture_rgb=(args.save_videos or args.render_eval), fast_render=bool(args.fast_render),
    ) if args.eval_every > 0 else None
    viewer = LiveFrameViewer(enabled=args.render_eval)
    recent_returns: List[float] = []

    try:
        for ep in range(args.episodes):
            o_np, i_np, _ = train_env.reset(args.seed + ep)
            packed_state = kernels.reset_episode(packed_state, episode_id=ep)
            prev_act = jnp.zeros((PEDAL_DIM,), dtype=jnp.float32) if args.continuous else jnp.asarray(0, dtype=jnp.int32)

            frac = max(0.0, 1.0 - ep / args.explore_decay_episodes) if args.explore_decay_episodes > 0 else 0.0
            explore_eps = args.explore_eps_end + (args.explore_eps - args.explore_eps_end) * frac
            explore_eps_j = jnp.asarray(explore_eps, dtype=jnp.float32)
            cont_noise_j = jnp.asarray(0.65 + 0.35 * frac, dtype=jnp.float32)

            p_frac = max(0.0, 1.0 - ep / args.prior_decay_episodes) if args.prior_decay_episodes > 0 else 1.0
            kl_prior_j = jnp.asarray(
                float(args.kl_prior_coef_end) + (float(args.kl_prior_coef) - float(args.kl_prior_coef_end)) * p_frac,
                dtype=jnp.float32,
            )
            prior_raw_u_j = jnp.asarray((0.0, 0.35 * p_frac), dtype=jnp.float32)
            efe_w_j = jnp.asarray(_scheduled_efe_weight(ep), dtype=jnp.float32)
            mh_w_j = jnp.asarray(float(args.w_mh_shortcut_pixel) * min(1.0, max(0, ep - 15) / 25.0), dtype=jnp.float32)
            wm_active = (args.freeze_wm_after < 0) or (ep < args.freeze_wm_after)

            t_ep = time.perf_counter()
            ep_ret, speeds, ontracks, t1_list, comb_list, v_list, replan_list, s2t_list = (
                0.0, [], [], [], [], [], [], []
            )
            steps_done = 0
            prev_shaped_r = 0.0
            has_prev_r = False
            ended_early = False

            for st_i in range(args.max_steps):
                key, ks, kt = jr.split(key, 3)

                packed_state, act_j, m_vec = kernels.step_online(
                    packed_state,
                    o_np,
                    action_taken=prev_act,
                    intero_target=i_np,
                    prev_reward=prev_shaped_r,
                    has_prev_reward=has_prev_r,
                    efe_weight=efe_w_j,
                    mh_shortcut_weight=mh_w_j,
                    explore_eps=explore_eps_j,
                    explore_noise_scale=cont_noise_j,
                    kl_prior_coef=kl_prior_j,
                    prior_raw_u=prior_raw_u_j,
                    train_wm=wm_active,
                    key=ks,
                )
                act_np = np.asarray(act_j)
                m_np = np.asarray(m_vec)
                if st_i > 0:
                    t1_list.append(float(m_np[0]))
                    comb_list.append(float(m_np[1]))
                v_list.append(float(m_np[2]))
                replan_list.append(float(m_np[3]))
                s2t_list.append(float(m_np[4]))

                env_action = pedal_to_car_action(act_np) if args.continuous else int(act_np)
                o_np, i_np, raw_r, shaped_r, terminated, truncated, spd, _ = train_env.step(env_action)
                prev_act = act_j
                ep_ret += raw_r
                speeds.append(spd)
                ontracks.append(float(i_np[2]))
                steps_done += 1

                if terminated or truncated:
                    # Fused terminal observe + exact truncated critic bootstrap + TD buffer flush
                    packed_state, _ = kernels.finish_episode_step(
                        packed_state,
                        o_np,
                        action_taken=prev_act,
                        intero_target=i_np,
                        reward=shaped_r,
                        done=terminated,
                        truncated=truncated,
                        kl_prior_coef=kl_prior_j,
                        prior_raw_u=prior_raw_u_j,
                        train_wm=wm_active,
                        key=kt,
                    )
                    ended_early = True
                    break
                else:
                    prev_shaped_r = shaped_r
                    has_prev_r = True

            if (not ended_early) and has_prev_r:
                packed_state, _ = kernels.learn_reward(
                    packed_state,
                    prev_shaped_r,
                    done=False,
                    truncated=False,
                    kl_prior_coef=kl_prior_j,
                    prior_raw_u=prior_raw_u_j,
                )

            recent_returns.append(ep_ret)
            if len(recent_returns) > 20:
                recent_returns.pop(0)
            completed = ep + 1
            if completed % args.log_every == 0 or completed == 1:
                ep_fps = steps_done / max(time.perf_counter() - t_ep, 1e-6)
                t1_m = float(np.mean(t1_list)) if t1_list else 0.0
                c_m = float(np.mean(comb_list)) if comb_list else 0.0
                print(
                    f"ep {completed:4d}/{args.episodes} | steps {steps_done:3d} ({ep_fps:5.1f} st/s) "
                    f"| ret {ep_ret:+6.1f} (avg20 {np.mean(recent_returns):+6.1f}) "
                    f"| V {np.mean(v_list):+.2f} | spd {np.mean(speeds):4.1f} | trk {np.mean(ontracks):.2f} "
                    f"| pbn(T1/C) {t1_m:.4f}/{c_m:.4f} | plan {100.0 * np.mean(replan_list):2.0f}% "
                    f"s2t {np.mean(s2t_list):.2f}",
                    flush=True,
                )
            if eval_env is not None and completed % args.eval_every == 0:
                evaluate(completed, viewer, eval_env, packed_state)

        if eval_env is not None and args.episodes % args.eval_every != 0:
            evaluate(args.episodes, viewer, eval_env, packed_state)
    finally:
        viewer.close()
        train_env.close()
        if eval_env is not None:
            eval_env.close()


# --------------------------------------------------------------------------- #
# 4. Clean CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CarRacing-v3 powered directly by pc-nox unified PbnAgent (v3/v4 stack)"
    )
    p.add_argument("--episodes", type=int, default=1000, help="Total training episodes (default: 1000)")
    p.add_argument("--continuous", dest="continuous", action="store_true", default=True,
                   help="Use continuous pedal actions [steer, accel] -> [steer, gas, brake] (default: True)")
    p.add_argument("--discrete", dest="continuous", action="store_false",
                   help="Use 5-action discrete CarRacing-v3 mode")
    p.add_argument("--obs-size", type=int, default=42, help="Square observation resolution (default: 42)")
    p.add_argument("--channels", type=int, nargs="+", default=[32, 32, 24], help="Top-to-bottom conv channel pyramid")
    p.add_argument("--top-spatial", type=int, default=6, help="Top conv feature map spatial size")
    p.add_argument("--core-dim", type=int, default=64, help="Top-level PBN latent width")
    p.add_argument("--dense-widths", type=int, nargs="*", default=[48], help="Intermediate dense PBN widths")
    p.add_argument("--sigreg-mode", choices=("hybrid", "ema", "reservoir", "none"), default="hybrid")
    p.add_argument("--sigreg-weight", type=float, default=0.05)
    p.add_argument("--memory-kind", choices=("mamba3", "dpc_cgc", "cgc", "gru", "tpch_memory", "none"), default="mamba3")
    p.add_argument("--no-eligibility-traces", dest="enable_eligibility_traces", action="store_false", default=True)
    p.add_argument("--coord-conv", dest="coord_conv", action="store_true", default=True,
                   help="Append normalised (y, x) coordinate channels to 3-D conv encoders (default: True)")
    p.add_argument("--no-coord-conv", dest="coord_conv", action="store_false")
    p.add_argument("--pool-mode", choices=("gap", "spatial_softmax", "gap_and_softmax"), default="gap_and_softmax")
    p.add_argument("--dropout-rate", type=float, default=0.05)
    p.add_argument("--enable-precision", dest="enable_precision", action="store_true", default=True)
    p.add_argument("--no-precision", dest="enable_precision", action="store_false")
    p.add_argument("--precision-granularity", choices=("auto", "spatial", "spatial_channel", "channel", "unit", "scalar"), default="channel")
    p.add_argument("--prior-merge", choices=("pass_through", "kalman_precision", "precision_error_gate"), default="kalman_precision")
    p.add_argument("--enable-internal-attention", action="store_true", default=False)
    p.add_argument("--planning-space", choices=("observation", "latent", "hybrid"), default="observation",
                   help="PbnAgent planning space: 'observation', 'latent', or 'hybrid' (default: observation)")
    p.add_argument("--imagination-mode", choices=("pixel", "observation", "latent", "hybrid"), default=None,
                   help="Backwards-compatible alias for --planning-space ('pixel' -> 'observation')")
    p.add_argument("--planning-levels", choices=("auto", "deepest", "mid", "shallow", "top_dense", "multi_scale"), default="auto",
                   help="PBN hierarchy levels used for latent/hybrid planning & memory (default: auto)")
    p.add_argument("--rollout-dtype", choices=("float32", "bfloat16"), default="float32",
                   help="Read-only imagination rollout precision (default: float32; 'bfloat16' uses TensorCores)")
    p.add_argument("--mh-cov-mode", choices=("auto", "sherman_morrison", "low_rank_diag", "diagonal"), default="low_rank_diag",
                   help="Multi-horizon Bayesian head covariance mode (default: low_rank_diag)")
    p.add_argument("--mh-cov-rank", type=int, default=16,
                   help="Low-rank Woodbury covariance rank when --mh-cov-mode low_rank_diag (default: 16)")
    p.add_argument("--xla-autotune", action="store_true", default=False,
                   help="Enable XLA GPU kernel autotuning (pairs best with --rollout-dtype bfloat16 & --jax-cache-dir)")
    p.add_argument("--jax-cache-dir", type=str, default=None,
                   help="Directory for JAX persistent XLA compilation cache (near-instant repeat startups)")
    p.add_argument("--fast-render", dest="fast_render", action="store_true", default=True,
                   help="Use vectorized frustum-culled HUD-free CarRacing state_pixels renderer (default: True)")
    p.add_argument("--no-fast-render", dest="fast_render", action="store_false")
    p.add_argument("--belief-mode", choices=("hybrid", "latent"), default="hybrid")
    p.add_argument("--ensemble-members", type=int, default=4)
    p.add_argument("--ensemble-hidden-dim", type=int, default=96)
    p.add_argument("--ensemble-lr", type=float, default=1e-3)
    p.add_argument("--ensemble-replay-capacity", type=int, default=256)
    p.add_argument("--w-ambiguity", type=float, default=0.0)
    p.add_argument("--w-epistemic-ig", type=float, default=0.0)
    p.add_argument("--w-latent-param-ig", type=float, default=0.0)
    p.add_argument("--w-mh-shortcut", type=float, default=0.25)
    p.add_argument("--w-mh-shortcut-pixel", type=float, default=0.15)
    p.add_argument("--kl-prior-coef", type=float, default=0.020)
    p.add_argument("--kl-prior-coef-end", type=float, default=0.002)
    p.add_argument("--prior-decay-episodes", type=int, default=150)
    p.add_argument("--efe-distill-weight", type=float, default=0.0)
    p.add_argument("--memory-scope", choices=("auto", "all", "top_dense"), default="auto")
    p.add_argument("--decode-mode", choices=("auto", "rls", "native_decoder"), default="auto",
                   help="Latent-to-observation decode mode ('auto' uses native_decoder for high-D images, default: auto)")
    p.add_argument("--enable-continual-anchor", dest="use_continual_anchor", action="store_true", default=False,
                   help="Opt-in: protect Tier-1 weights with slow-EMA continual anchor (default: False)")
    p.add_argument("--no-continual-anchor", dest="use_continual_anchor", action="store_false")
    p.add_argument("--anchor-strength", type=float, default=0.01)
    p.add_argument("--anchor-warmup", type=int, default=4000)
    p.add_argument("--enable-tier1-replay", dest="use_tier1_replay", action="store_true", default=True,
                   help="Interleave Tier-1 keyframe CLS replay to prevent off-track overwriting (default: True)")
    p.add_argument("--no-tier1-replay", dest="use_tier1_replay", action="store_false")
    p.add_argument("--replay-mode", choices=("keyframe", "generative_latent"), default="keyframe")
    p.add_argument("--replay-every", type=int, default=16)
    p.add_argument("--replay-min-fill", type=int, default=4,
                   help="Minimum replay buffer entries before Tier-1 CLS replay activates (default: 4)")
    p.add_argument("--replay-lr-scale", type=float, default=0.25)
    p.add_argument("--auto-refresh-every", type=int, default=0)
    p.add_argument("--conv-decoder", choices=("conv_upsample", "conv_transpose"), default="conv_upsample")
    p.add_argument("--no-highways", dest="use_highways", action="store_false", default=True)
    p.add_argument("--w-mc-ig", type=float, default=0.0)
    p.add_argument("--policy-hidden-dim", type=int, default=64)
    p.add_argument("--update-mode", choices=("awr_pos", "awr", "reinforce"), default="awr_pos")
    p.add_argument("--awr-temperature", type=float, default=0.7)
    p.add_argument("--awr-neg-repel", type=float, default=0.0,
                   help="Opt-in bounded proximity-masked crash repulsion in awr_pos (default: 0.0)")
    p.add_argument("--ema-decay", type=float, default=0.995, help="Policy EMA trust anchor decay (default: 0.995)")
    p.add_argument("--ema-gate-positive", dest="ema_gate_positive", action="store_true", default=False,
                   help="Opt-in: freeze policy EMA trust anchor on negative-advantage steps (default: False)")
    p.add_argument("--no-ema-gate-positive", dest="ema_gate_positive", action="store_false")
    p.add_argument("--policy-grad-accum", type=int, default=4)
    p.add_argument("--efe-blend", "--cont-efe-blend", dest="efe_blend", type=float, default=0.25,
                   help="System-2 EFE strength in [0, 1] vs System-1 RL (0=pure RL, 1=pure EFE, default: 0.25)")
    p.add_argument("--efe-blend-early", type=float, default=None,
                   help="Optional higher early System-2 EFE strength (ep 20 -> decay_episodes) to accelerate early on-track learning")
    p.add_argument("--efe-blend-decay-episodes", type=int, default=120,
                   help="Episode by which --efe-blend-early anneals down to --efe-blend (default: 120)")
    p.add_argument("--efe-accel-std", type=float, default=0.45,
                   help="Initial MPPI/CEM std on the continuous accel pedal axis (default: 0.45)")
    p.add_argument("--cont-entropy-coef", type=float, default=0.005)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--controller", choices=("efe", "policy"), default="efe")
    p.add_argument("--efe-horizon", type=int, default=6)
    p.add_argument("--efe-particles", type=int, default=2)
    p.add_argument("--efe-cem-iters", type=int, default=1)
    p.add_argument("--efe-cem-candidates", type=int, default=24)
    p.add_argument("--efe-beta", type=float, default=0.35)
    p.add_argument("--efe-noise-beta", type=float, default=1.5, help="Colored-noise exponent for MPPI-iCEM (default: 1.5)")
    p.add_argument("--efe-elite-keep-frac", type=float, default=0.3)
    p.add_argument("--efe-n-centers", type=int, default=1, help="Number of CBO-MPPI centers (1=MPPI-iCEM, >1=CBO-MPPI)")
    p.add_argument("--efe-grad-refine-steps", type=int, default=0, help="Opt-in GradCEM elite gradient steps (latent/hybrid)")
    p.add_argument("--plan-commit-steps", type=int, default=2,
                   help="Open-loop action chunk commitment steps before replanning (1=every step, default: 2)")
    p.add_argument("--replan-surprise-z", type=float, default=2.0)
    p.add_argument("--s2-ood-surprise-z", type=float, default=3.0)
    p.add_argument("--s2-min-trust", type=float, default=0.15)
    p.add_argument("--no-stratified-novelty", dest="use_stratified_novelty", action="store_false", default=True)
    p.add_argument("--no-product-key", dest="use_product_key", action="store_false", default=True)
    p.add_argument("--no-dp-pam", dest="use_dp_pam", action="store_false", default=True)
    p.add_argument("--eval-temperature", type=float, default=0.25)
    p.add_argument("--greedy-eval", action="store_true")
    p.add_argument("--max-horizon", type=int, default=16)
    p.add_argument("--wm-lr", type=float, default=5.0e-4)
    p.add_argument("--policy-lr", type=float, default=5.0e-4)
    p.add_argument("--kl-ema-coef", type=float, default=0.15)
    p.add_argument("--entropy-coef", type=float, default=0.015)
    p.add_argument("--freeze-wm-after", type=int, default=-1)
    p.add_argument("--no-3tier", dest="use_3tier", action="store_false", default=True)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--explore-eps", type=float, default=0.30)
    p.add_argument("--explore-eps-end", type=float, default=0.05)
    p.add_argument("--explore-decay-episodes", type=int, default=150)
    p.add_argument("--prior-gas", type=float, default=0.50)
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--stall-limit", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--domain-randomize", action="store_true")
    p.add_argument("--render-eval", dest="render_eval", action="store_true", default=True)
    p.add_argument("--no-render-eval", dest="render_eval", action="store_false")
    p.add_argument("--save-videos", dest="save_videos", action="store_true", default=True)
    p.add_argument("--no-save-videos", dest="save_videos", action="store_false")
    p.add_argument("--save-imagination", dest="save_imagination", action="store_true", default=True)
    p.add_argument("--no-save-imagination", dest="save_imagination", action="store_false")
    p.add_argument("--imagination-horizon", type=int, default=4)
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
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
