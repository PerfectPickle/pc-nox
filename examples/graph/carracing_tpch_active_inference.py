"""carracing_tpch_active_inference.py

Plug-and-play CarRacing-v3 example showcasing `pc-nox`'s unified temporal
`GraphModel` + 3-Tier Memory Hierarchy + Explicit Multi-Horizon Forecasting +
Continual Discrete Active Inference Control — with ZERO REINFORCE / actor-critic
boilerplate.

Architecture overview
---------------------
1. **3-Tier Convolutional Temporal World Model (`build_conv_temporal_system`)**
   - **Tier 1 (Neocortex):** Bidirectional `TpchConvNode` pyramid (`16 -> 16 -> 16`)
     under a leaky log-spaced `TpchControlNode` (`core(48)`, `tPC-E` eligibility
     traces), spectral-norm clipped (`weight_norm="spectral_clip"`).
   - **Dual Orthogonal Modulators:** Adaptive surprise-gated `dpc_mod` (tracks
     track/surface regime) + static `action_mod(use_control_input=True)` (injects
     instantaneous discrete action modulation into every conv layer) + `core`
     low-rank `control_input` modulation.
   - **Efference-Copy `control_input` (10-D):** `[one_hot(a_{t-1}), probs(pi_{t-1})]`
     via `encode_discrete_action(a, 5, extra_features=probs)`.
   - **Sibling Interoceptive Tail (`intero(3)`):** `[progress, speed_norm, on_track]`
     attached directly to flat-layout `core` with analytically auto-calibrated
     `intero_precision` (avoids 3-D/1-D spatial child conflicts under `bPC`).
   - **Tier 2 (`Titans/HOPE` CMS) + Tier 3 (Action-Conditioned Self-Healing `W-MCAHN`):**
     Action-conditioned keys `(z_{t-1}, s_a * u_{t-1}) -> z_t`, interoceptive
     surprise monitoring, `ttl_mismatch_decay=0.5` stale-slot pruning, causal
     online `adaptive_tier3_trust=True`, and auto-calibrated `similarity_threshold`,
     `obs_td_precision`, `prior_precision` cap, and `prior_align_weight=0.5`.

2. **Continual Discrete Action Controller (`--controller bank | efe`)**
   - **`bank` (default, fastest & continually resilient):** Zero-rollout
     `BayesianActionHorizonBank` over `("core", "c0")` with fixed nonlinear
     random features (`rf_dim="auto"`, exact Sherman-Morrison Normal-Gamma RLS).
     Predicts discounted multi-horizon homeostatic/interoceptive outcomes across
     log-spaced lags `h in (1, 3, 6, 16)` and acts via Boltzmann precision `beta`
     + exact Bayesian epistemic Parameter Information Gain (`w_param_ig`).
     Avoids the "Visual Dark Room" trap automatically by excluding raw pixel
     exteroceptive VFE from the pragmatic control objective.
   - **`efe` (optional multi-step imagination):** Runs `plan_discrete_efe`
     (discrete multi-particle rollouts with action-conditioned W-MCAHN branching)
     bootstrapped at the terminal horizon by the `BayesianActionHorizonBank`.

3. **Explicit Multi-Horizon Visual + Interoceptive Forecaster (`multihorizon.py`)**
   - Decoupled two-pass `HorizonRingBuffer` + `BayesianRandomFeatureHorizonHead`
     predicting pooled `(3, 7, 7)` RGB + `intero(3)` (150-D) at `h = (1, 3, 6, 16)`
     steps ahead with zero future leakage into the live recurrent state.

Usage
-----
Requires: `pip install "gymnasium[box2d]"` (and `imageio[ffmpeg]` for `.mp4` saving).

    # Recommended 1000-episode run (live eval rendering + saved .mp4 every 100 eps):
    python examples/graph/carracing_tpch_active_inference.py

    # Headless / server run (saves .mp4 videos every 100 eps without opening a window):
    python examples/graph/carracing_tpch_active_inference.py --no-render-eval

    # Full multi-step Active Inference EFE rollouts bootstrapped by the Bayesian bank:
    python examples/graph/carracing_tpch_active_inference.py --controller efe --efe-horizon 2
"""

from __future__ import annotations

import os

# Prevent known JAX/XLA GPU Triton GEMM issues & leave cuDNN/cuFFT scratch headroom
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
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
    build_conv_temporal_system,
    reset_hierarchy_trajectory,
    save_hierarchy_checkpoint,
)
from pc_nox.models.graph import (
    encode_discrete_action,
    get_anchor,
    init_bayesian_action_horizon_bank,
    init_bayesian_rf_horizon_head,
    init_horizon_buffer,
    log_spaced_horizons,
    plan_discrete_efe,
    pool_spatial_target,
    predict_bayesian_rf_horizon_head,
    push_horizon_buffer,
    rollout_particles,
    score_actions_from_bank,
    update_action_horizon_bank,
    update_bayesian_rf_horizon_head,
)
from pc_nox.models.graph.policy import sequences_to_control

# CarRacing-v3 discrete actions: 0=noop, 1=right, 2=left, 3=gas, 4=brake
NUM_ACTIONS = 5
ACTION_NAMES = "[noop, right, left, gas, brake]"
CROP_SIZE = 84  # frame[:84, 6:90] drops the bottom dashboard indicator bar


# --------------------------------------------------------------------------- #
# 1. Environment Wrapper (RGB 3x28x28 + 3-D Interoception + Frame Capture)
# --------------------------------------------------------------------------- #

def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Crop 96x96x3 uint8 -> (3, 28, 28) float32 CHW in [-0.5, 0.5]."""
    crop = frame[:CROP_SIZE, 6 : 6 + CROP_SIZE].astype(np.float32) / 255.0
    ds = crop.reshape(28, 3, 28, 3, 3).mean(axis=(1, 3))
    return np.transpose(ds - 0.5, (2, 0, 1)).astype(np.float32)


def estimate_on_track(frame: np.ndarray) -> float:
    """Pure visual/proprioceptive road fraction just ahead of the car hood."""
    patch = frame[52:64, 40:56].astype(np.float32) / 255.0
    is_grass = (patch[:, :, 1] > patch[:, :, 0] + 0.08) & (patch[:, :, 1] > patch[:, :, 2] + 0.08)
    return float(1.0 - np.mean(is_grass))


def downsample_mh_target(obs_3x28x28: jnp.ndarray, intero_3: jnp.ndarray) -> jnp.ndarray:
    """Pool (3, 28, 28) RGB -> (3, 7, 7) (147-D) + intero (3-D) = 150-D forecast target."""
    pooled = pool_spatial_target(obs_3x28x28, (7, 7)).reshape(-1)
    return jnp.concatenate([pooled, intero_3])


class CarRacingWrapper:
    """Clean discrete CarRacing-v3 wrapper returning RGB obs + 3-D interoception.

    Uses `render_mode="rgb_array"` during evaluation so the exact same crisp
    400x600 rendered frames can be BOTH displayed live in a window AND saved
    directly to `.mp4` video files.
    """

    def __init__(
        self,
        *,
        action_repeat: int = 4,
        stall_limit: int = 60,
        lap_complete_percent: float = 0.95,
        domain_randomize: bool = False,
        capture_rgb: bool = False,
    ):
        self.action_repeat = int(action_repeat)
        self.stall_limit = int(stall_limit)
        self.capture_rgb = bool(capture_rgb)
        self.env = gym.make(
            "CarRacing-v3",
            continuous=False,
            lap_complete_percent=lap_complete_percent,
            domain_randomize=domain_randomize,
            render_mode="rgb_array" if capture_rgb else None,
        )
        self.stall = 0

    def reset(self, seed: int) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        frame, _ = self.env.reset(seed=int(seed))
        self.stall = 0
        # Skip initial camera zoom-in (12 noop frames) so driving begins at track view
        for _ in range(12):
            frame, _, _, _, _ = self.env.step(0)
        obs = preprocess_frame(frame)
        intero = np.asarray([0.0, 0.0, estimate_on_track(frame)], dtype=np.float32)
        rgb = self.env.render() if self.capture_rgb else None
        return obs, intero, rgb

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, np.ndarray, float, bool, bool, float, List[np.ndarray]]:
        raw_reward = 0.0
        terminated = truncated = False
        speeds: List[float] = []
        rgb_frames: List[np.ndarray] = []
        frame = None

        for _ in range(self.action_repeat):
            frame, r, terminated, truncated, _ = self.env.step(int(action))
            raw_reward += float(r)
            v = self.env.unwrapped.car.hull.linearVelocity
            speeds.append(float(np.hypot(v[0], v[1])))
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
        return preprocess_frame(frame), intero, raw_reward, terminated, truncated, mean_speed, rgb_frames

    def close(self) -> None:
        self.env.close()


# --------------------------------------------------------------------------- #
# 2. Live Preview Window & Video Saving Helpers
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


def chw_to_uint8_tile(img_chw: np.ndarray, tile_size: int = 112) -> np.ndarray:
    """Convert a `(3, H, W)` float image in `[-0.5, 0.5]` to a crisp nearest-upscaled `(tile, tile, 3)` uint8 RGB tile."""
    rgb = np.clip((np.asarray(img_chw, dtype=np.float32) + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    hwc = np.transpose(rgb, (1, 2, 0))
    scale = max(1, tile_size // hwc.shape[0])
    up = np.repeat(np.repeat(hwc, scale, axis=0), scale, axis=1)
    return up[:tile_size, :tile_size]


def make_imagination_strip(
    actual_chw: np.ndarray,
    wm_pred_chw: np.ndarray,
    imagined_h_chw: np.ndarray,
    mh_far_chw: np.ndarray,
    *,
    tile_size: int = 112,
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
        actual_tile = chw_to_uint8_tile(actual_chw, 112)
        for r_idx, (act_label, roll_chw) in enumerate(counterfactuals):
            axes[r_idx, 0].imshow(actual_tile)
            axes[r_idx, 0].set_ylabel(act_label, fontsize=10, fontweight="bold")
            if r_idx == 0:
                axes[r_idx, 0].set_title("Actual t", fontsize=10)
            axes[r_idx, 0].set_xticks([]); axes[r_idx, 0].set_yticks([])
            for h_i in range(n_h):
                axes[r_idx, h_i + 1].imshow(chw_to_uint8_tile(roll_chw[h_i], 112))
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


# --------------------------------------------------------------------------- #
# 3. Homeostatic Signal & Exploration Prior
# --------------------------------------------------------------------------- #

def homeostatic_utility(intero: np.ndarray, terminated: bool) -> float:
    """Pure homeostatic / interoceptive utility (no raw pixel VFE -> avoids Visual Dark Room!).

    Closely tracks CarRacing's true tile-progress reward plus a gentle on-track
    speed bonus and mild grass penalty — strong enough to prefer asphalt over grass,
    mild enough never to scare an early exploratory agent into braking/parking.
    """
    if terminated:
        return -1.0
    prog, spd_n, on_track = float(intero[0]), float(intero[1]), float(intero[2])
    return 1.25 * prog + 0.15 * min(spd_n, 0.8) * on_track - 0.08 * (1.0 - on_track)


def make_gas_prior(prior_gas: float = 0.55) -> jnp.ndarray:
    """Gas-heavy exploration prior over [noop, right, left, gas, brake]."""
    side = (1.0 - prior_gas - 0.10) / 2.0
    return jnp.asarray([0.05, side, side, prior_gas, 0.05], dtype=jnp.float32)


# --------------------------------------------------------------------------- #
# 4. Main Training & Evaluation Loop
# --------------------------------------------------------------------------- #

def run(args: argparse.Namespace, run_dir: Path) -> None:
    key = jr.PRNGKey(args.seed)
    key, k_sys, k_bank, k_mh = jr.split(key, 4)

    # 1. Plug-and-play 3-tier convolutional temporal system (auto-calibrated!)
    #    - Auto wires static `action_mod` + `core` control_mod for 10-D efference copy
    #    - Auto attaches `intero(3)` to flat `core` with calibrated `intero_precision`
    #    - Auto calibrates `obs_td_precision`, `similarity_threshold`, `action_key_scale`,
    #      `prior_align_weight=0.5`, `ttl_mismatch_decay=0.5`, and `adaptive_tier3_trust=True`
    wm_optim = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.wm_lr))
    sys_obj = build_conv_temporal_system(
        obs_shape=(3, 28, 28),
        channels=(16, 16, 16),
        core_dim=48,
        core_alpha="log_spaced",
        max_delay=24.0,
        top_spatial=4,
        action_dim=2 * NUM_ACTIONS,       # 10-D efference copy: [one_hot(5), probs(5)]
        intero_dim=3,                     # [progress, speed_norm, on_track]
        bidirectional=True,
        bu_precision=0.05,
        enable_dpc_modulator=True,
        enable_titans_hope=args.use_3tier,
        enable_wmcahn=args.use_3tier,
        param_optim=wm_optim,
        activity_optim_fn=optax.adam,
        activity_lr=1.5e-2,
        n_infer_steps=args.n_infer_steps,
        prior_align_weight=1.0,           # sharper action-conditioned open-loop rollouts
        key=k_sys,
    )
    model, hier = sys_obj.model, sys_obj.hier_state
    wm_opt_state = wm_optim.init(eqx.filter(model, eqx.is_array))
    feat_nodes = ("core", "c0")
    bank_nodes = ("core", "c0", "intero")  # include current intero(3) [prog, speed, on_track]

    # 2. Continual Nonlinear Bayesian Action-Horizon Bank
    #    - head_config=None uses `auto_bayesian_head_config` with innovation-gated
    #      `adaptive_forgetting=True`, automatically tracking online WM drift!
    horizons = log_spaced_horizons(args.max_horizon, 4)   # default: (1, 3, 6, 16)
    max_h = horizons[-1]
    h_weights = jnp.asarray([0.15, 0.25, 0.30, 0.30][: len(horizons)], dtype=jnp.float32)
    h_weights = h_weights / jnp.sum(h_weights)

    bank = init_bayesian_action_horizon_bank(
        model,
        bank_nodes,
        num_actions=NUM_ACTIONS,
        horizons=horizons,
        out_dim=1,
        rf_dim="auto",
        key=k_bank,
    )

    # 3. Explicit Multi-Horizon Visual + Interoceptive Forecaster (`multihorizon.py`)
    mh_head = init_bayesian_rf_horizon_head(
        model,
        feat_nodes,
        target_shape=(150,),              # pooled (3, 7, 7) RGB + intero (3)
        max_horizon=max_h,
        action_dim=2 * NUM_ACTIONS,
        key=k_mh,
    )

    print("Auto-resolved 3-tier system calibration:")
    print(f"  obs_td_precision     = {model.config.spec('obs').td_precision:.2f}")
    print(f"  intero_precision     = {model.config.spec('intero').td_precision:.2f}")
    print(f"  similarity_threshold = {sys_obj.hier_config.wmcahn_config.similarity_threshold:.3f}")
    print(f"  action_key_scale     = {sys_obj.hier_config.action_key_scale:.3f}")
    print(f"  memory prior_prec    = {sys_obj.hier_config.wmcahn_config.prior_precision:.3f}")
    print(f"  horizons             = {horizons} | controller = {args.controller} | rf_dim = {bank.rf_weight.shape[0]}")
    print("=" * 88, flush=True)

    # ---- JIT-compiled per-step helpers (static shapes -> compile once!) ---- #
    gas_prior = make_gas_prior(args.prior_gas)
    closed_gates = {"dpc_mod": jnp.asarray(0.0, dtype=jnp.float32)}
    wm_cfg = sys_obj.hier_config.wmcahn_config
    wm_act_scale = float(sys_obj.hier_config.action_key_scale or 1.0)
    latent_nodes = sys_obj.latent_nodes

    @eqx.filter_jit
    def select_action_bank(bk, states, rng_k, explore_eps, greedy: bool):
        probs, efe_a, _, ig_a = score_actions_from_bank(
            bk,
            states,
            risk_fn=lambda m: -m[..., 0],
            horizon_weights=h_weights,
            w_pragmatic=1.0,
            w_param_ig=0.0 if greedy else args.w_param_ig,
            beta=args.beta,
        )
        if greedy:
            act = jnp.argmin(efe_a)
            return act, probs, jnp.mean(ig_a)
        mixed = (1.0 - explore_eps) * probs + explore_eps * gas_prior
        act = jr.categorical(rng_k, jnp.log(jnp.maximum(mixed, 1e-8)))
        return act, probs, jnp.mean(ig_a)

    @eqx.filter_jit
    def select_action_efe(m, wm_state, bk, states, intero_j, rng_k, explore_eps, greedy: bool):
        def terminal_bootstrap(z_end):
            # Predict terminal intero from z_end for bank bootstrap
            _, yh_end = m.predict(z_end, z_end, jnp.zeros((2 * NUM_ACTIONS,), dtype=jnp.float32), None, modulator_gates=closed_gates)
            z_with_i = {**z_end, "intero": yh_end["intero"]}
            _, efe_end, _, _ = score_actions_from_bank(
                bk, z_with_i, risk_fn=lambda mu: -mu[..., 0],
                horizon_weights=h_weights, w_pragmatic=1.0, w_param_ig=0.0, beta=args.beta,
            )
            return jnp.min(efe_end)

        def pref_intero(obs_tau, _st_tau, _hs_tau):
            i = obs_tau["intero"]
            on_trk = i[:, 2]
            spd_cap = jnp.minimum(i[:, 1], 0.8)
            return 1.25 * i[:, 0] + 0.15 * spd_cap * on_trk - 0.08 * (1.0 - on_trk)

        wm_arg = (wm_state, wm_cfg, latent_nodes) if args.use_3tier else None
        plan = plan_discrete_efe(
            m,
            states,
            num_actions=NUM_ACTIONS,
            horizon=args.efe_horizon,
            key=rng_k,
            method="auto",
            n_particles=args.efe_particles,
            beta=args.beta,
            extra_control=jnp.full((NUM_ACTIONS,), 1.0 / NUM_ACTIONS, dtype=jnp.float32),
            wmcahn_memory=wm_arg,
            wmcahn_action_scale=wm_act_scale,
            modulator_gates=closed_gates,
            efe_kwargs={"preference_fn": pref_intero, "w_pragmatic": 1.0, "w_state_ig": 0.0, "w_param_ig": 0.0},
            terminal_efe_fn=terminal_bootstrap,
        )
        if greedy:
            return plan.best_action, plan.action_probs, jnp.asarray(0.0, dtype=jnp.float32), plan.best_sequence
        mixed = (1.0 - explore_eps) * plan.action_probs + explore_eps * gas_prior
        act = jr.categorical(jr.fold_in(rng_k, 1), jnp.log(jnp.maximum(mixed, 1e-8)))
        return act, plan.action_probs, jnp.asarray(0.0, dtype=jnp.float32), plan.best_sequence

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
        """Explicit non-rollout multi-horizon `(3, 7, 7)` RGB forecast at `max_h` steps ahead."""
        pred, _ = predict_bayesian_rf_horizon_head(hd, states, max_h, action_cond=ctrl_next)
        return jnp.reshape(pred.mean[: 3 * 7 * 7], (3, 7, 7))

    @eqx.filter_jit
    def update_bank_one(bk, anc_states, a_idx, targets_m):
        for hi in range(len(horizons)):
            bk = update_action_horizon_bank(bk, anc_states, a_idx, hi, targets_m[hi], jnp.asarray(True))
        return bk

    @eqx.filter_jit
    def step_mh_forecaster(hd, bf, sc, ctrl_next, o_t, i_t, ep_id, do_update: bool):
        tgt = downsample_mh_target(o_t, i_t)
        mses = []
        for h in horizons:
            anc = get_anchor(bf, h, current_episode_id=ep_id)
            pred, _ = predict_bayesian_rf_horizon_head(hd, anc.states_curr, h, action_cond=anc.first_control)
            mses.append(jnp.where(anc.valid, jnp.mean((tgt - pred.mean) ** 2), 0.0))
            if do_update:
                hd = update_bayesian_rf_horizon_head(
                    hd, anc.states_curr, h, tgt, action_cond=anc.first_control, valid=anc.valid,
                )
        bf = push_horizon_buffer(bf, sc, control=ctrl_next, episode_id=ep_id)
        return hd, bf, jnp.stack(mses)

    # ---- Evaluation helper (renders live AND saves .mp4 videos!) ---- #
    def evaluate(ep_completed: int, viewer: LiveFrameViewer, eval_env: CarRacingWrapper):
        nonlocal key
        eval_rets, eval_speeds, eval_ontrack = [], [], []
        eval_t1, eval_comb, eval_t2, eval_t3, eval_trust = [], [], [], [], []
        eval_mh_list, action_counts = [], np.zeros(NUM_ACTIONS, dtype=np.int64)
        saved_paths: List[Path] = []
        imag_h = args.efe_horizon if args.controller == "efe" else args.imagination_horizon

        for idx in range(args.eval_episodes):
            track_seed = 10_000 + idx  # fixed unseen tracks for apples-to-apples comparisons!
            o_np, i_np, rgb0 = eval_env.reset(track_seed)
            h_eval = reset_hierarchy_trajectory(hier, model)
            buf = init_horizon_buffer(model, max_h, state_nodes=feat_nodes, action_dim=2 * NUM_ACTIONS)
            ctrl = jnp.zeros((2 * NUM_ACTIONS,), dtype=jnp.float32)
            ep_id = jnp.asarray(idx, dtype=jnp.int32)
            video_frames: List[np.ndarray] = [rgb0] if (rgb0 is not None and idx == 0) else []
            imag_frames: List[np.ndarray] = []
            cf_saved_path: Optional[Path] = None
            if idx == 0 and rgb0 is not None:
                viewer.show(rgb0, caption=f"pc-nox CarRacing Eval | Ep {ep_completed} | Track {idx + 1}")

            ep_ret = 0.0
            speeds, ontracks = [], []
            for st_i in range(args.max_steps):
                key, ks, ka, ki = jr.split(key, 4)
                o_j, i_j = jnp.asarray(o_np), jnp.asarray(i_np)
                _, _, h_eval, info = sys_obj.step_fn(
                    model, h_eval, {"obs": o_j, "intero": i_j},
                    param_opt_state=None, control_input=ctrl, key=ks,
                )
                st_bank = {**h_eval.states, "intero": i_j}
                if args.controller == "efe":
                    a_j, probs, _, best_seq = select_action_efe(
                        model, h_eval.wmcahn, bank, h_eval.states, i_j, ka, jnp.asarray(0.0), True
                    )
                else:
                    a_j, probs, _ = select_action_bank(bank, st_bank, ka, jnp.asarray(0.0), True)
                    best_seq = jnp.full((imag_h,), a_j, dtype=jnp.int32)
                a = int(a_j)
                action_counts[a] += 1
                next_ctrl = encode_discrete_action(a, NUM_ACTIONS, extra_features=probs)
                _, buf, mh_mse = step_mh_forecaster(mh_head, buf, h_eval.states, next_ctrl, o_j, i_j, ep_id, False)

                # Capture visual imagination strip & on-track Left/Gas/Right counterfactuals on track 0
                if idx == 0 and args.save_imagination:
                    imag_rgb = np.asarray(imagine_sequence_frames(model, h_eval.wmcahn, h_eval.states, best_seq, ki))
                    mh_far_rgb = np.asarray(predict_mh_far_rgb(mh_head, h_eval.states, next_ctrl))
                    imag_frames.append(
                        make_imagination_strip(o_np, np.asarray(info["y_hat_combined"]), imag_rgb, mh_far_rgb)
                    )
                    is_good_cf_frame = (st_i >= 10 and float(i_np[2]) >= 0.6 and float(i_np[1]) >= 0.16)
                    is_fallback_cf_frame = (st_i == min(25, max(args.max_steps // 2, 1)))
                    if cf_saved_path is None and (is_good_cf_frame or is_fallback_cf_frame):
                        cf_rows = []
                        for cf_name, cf_a in (("Left (a=2)", 2), ("Gas (a=3)", 3), ("Right (a=1)", 1)):
                            cf_seq = jnp.full((imag_h,), cf_a, dtype=jnp.int32)
                            cf_roll = np.asarray(
                                imagine_sequence_frames(model, h_eval.wmcahn, h_eval.states, cf_seq, jr.fold_in(ki, cf_a))
                            )
                            cf_rows.append((cf_name, cf_roll))
                        cf_saved_path = save_counterfactual_storyboard(
                            o_np,
                            cf_rows,
                            run_dir / "videos" / f"eval_ep{ep_completed:04d}_counterfactual.png",
                            title=f"pc-nox Counterfactual Imagination | Ep {ep_completed}, Step {st_i}",
                        )
                        if cf_saved_path is not None:
                            saved_paths.append(cf_saved_path)

                if st_i >= 1:
                    eval_t1.append(float(info["tier1_mse"]))
                    eval_comb.append(float(info["combined_mse"]))
                    eval_t2.append(1.0 if int(info["active_tier"]) == 1 else 0.0)
                    eval_t3.append(1.0 if int(info["active_tier"]) == 2 else 0.0)
                    eval_trust.append(float(info["tier3_trust"]))
                if st_i >= max_h:
                    eval_mh_list.append(np.asarray(mh_mse))

                o_np, i_np, raw_r, term, trunc, spd, rgbs = eval_env.step(a)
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
                # 1 agent step = action_repeat frames -> ~8-10 FPS matches real-time playback speed
                imag_fps = max(6, round(30 / max(args.action_repeat, 1)))
                imag_out = save_video(imag_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}_imagination.mp4", fps=imag_fps)
                if imag_out is not None:
                    saved_paths.append(imag_out)

        act_dist = np.round(action_counts / max(action_counts.sum(), 1), 2).tolist()
        mh_mean = np.mean(np.asarray(eval_mh_list), axis=0) if eval_mh_list else np.zeros(len(horizons))
        mh_str = ", ".join(f"h={h}:{v:.4f}" for h, v in zip(horizons, mh_mean))
        print(
            f"\n  [EVAL @ ep {ep_completed:4d}] mean return {np.mean(eval_rets):+6.1f} "
            f"| tracks {[round(r, 1) for r in eval_rets]} "
            f"| speed {np.mean(eval_speeds):4.1f} | on_track {np.mean(eval_ontrack):.2f}",
            flush=True,
        )
        print(
            f"    WM val_mse(T1/Comb)=({np.mean(eval_t1):.4f}/{np.mean(eval_comb):.4f}) "
            f"| T2/T3=({np.mean(eval_t2):.2f}/{np.mean(eval_t3):.2f}) trust3={np.mean(eval_trust):.2f} "
            f"| MH[{mh_str}]",
            flush=True,
        )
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

    # ---- Training loop (1000 episodes by default) ---- #
    train_env = CarRacingWrapper(
        action_repeat=args.action_repeat,
        stall_limit=args.stall_limit,
        domain_randomize=args.domain_randomize,
        capture_rgb=False,
    )
    eval_env = CarRacingWrapper(
        action_repeat=args.action_repeat,
        stall_limit=args.stall_limit,
        domain_randomize=args.domain_randomize,
        capture_rgb=(args.save_videos or args.render_eval),
    ) if args.eval_every > 0 else None
    viewer = LiveFrameViewer(enabled=args.render_eval)

    rng_np = np.random.default_rng(args.seed)
    gas_prior_np = np.asarray(gas_prior, dtype=np.float64)
    gas_prior_np /= gas_prior_np.sum()
    t_start = time.perf_counter()
    total_steps = 0
    recent_returns: List[float] = []

    try:
        for ep in range(args.episodes):
            o_np, i_np, _ = train_env.reset(args.seed + ep)
            hier = reset_hierarchy_trajectory(hier, model)
            buf = init_horizon_buffer(model, max_h, state_nodes=feat_nodes, action_dim=2 * NUM_ACTIONS)
            ctrl = jnp.zeros((2 * NUM_ACTIONS,), dtype=jnp.float32)
            ep_id = jnp.asarray(ep, dtype=jnp.int32)

            # Linearly anneal gas-heavy exploration prior over early episodes
            if args.explore_decay_episodes > 0:
                frac = max(0.0, 1.0 - ep / args.explore_decay_episodes)
                explore_eps = args.explore_eps_end + (args.explore_eps - args.explore_eps_end) * frac
            else:
                explore_eps = args.explore_eps
            explore_eps_j = jnp.asarray(explore_eps, dtype=jnp.float32)
            wm_active = (args.freeze_wm_after < 0) or (ep < args.freeze_wm_after)

            t_ep = time.perf_counter()
            ep_states, ep_actions, ep_utils = [], [], []
            ep_ret, speeds, ontracks, t1_list, comb_list, ig_list = 0.0, [], [], [], [], []
            terminated = truncated = False
            gamma_td = float(args.gamma)
            # Precompute discounted normalisation weights per horizon h: sum_{j=0}^{h-1} gamma^j
            disc_pows = [gamma_td ** j for j in range(max_h)]
            disc_norms = [sum(disc_pows[:h]) for h in horizons]

            for st_i in range(args.max_steps):
                key, ks, ka = jr.split(key, 3)
                o_j, i_j = jnp.asarray(o_np), jnp.asarray(i_np)

                # Step 1: Online 3-tier perception + Tier-1/2/3 memory updates (always online!)
                model, wm_opt_state, hier, info = sys_obj.step_fn(
                    model,
                    hier,
                    {"obs": o_j, "intero": i_j},
                    param_opt_state=wm_opt_state if wm_active else None,
                    control_input=ctrl,
                    key=ks,
                )
                if st_i > 0:
                    t1_list.append(float(info["tier1_mse"]))
                    comb_list.append(float(info["combined_mse"]))

                st_bank = {**hier.states, "intero": i_j}

                # Step 2: Action selection (pretrain prior -> continual Bayesian bank or EFE planner)
                if ep < args.wm_pretrain_episodes:
                    a = int(rng_np.choice(NUM_ACTIONS, p=gas_prior_np))
                    probs = gas_prior
                    ig_val = 0.0
                elif args.controller == "efe":
                    a_j, probs, ig_j, _ = select_action_efe(model, hier.wmcahn, bank, hier.states, i_j, ka, explore_eps_j, False)
                    a, ig_val = int(a_j), float(ig_j)
                else:
                    a_j, probs, ig_j = select_action_bank(bank, st_bank, ka, explore_eps_j, False)
                    a, ig_val = int(a_j), float(ig_j)

                next_ctrl = encode_discrete_action(a, NUM_ACTIONS, extra_features=probs)

                # Step 3: Online delayed explicit multi-horizon visual+intero forecast update
                mh_head, buf, _ = step_mh_forecaster(
                    mh_head, buf, hier.states, next_ctrl, o_j, i_j, ep_id, True,
                )

                # Step 4: Step environment & compute homeostatic utility (no pixel VFE!)
                ep_states.append(st_bank)
                ep_actions.append(a)
                o_np, i_np, raw_r, terminated, truncated, spd, _ = train_env.step(a)
                ctrl = next_ctrl
                ep_ret += raw_r
                speeds.append(spd)
                ontracks.append(float(i_np[2]))
                ig_list.append(ig_val)
                ep_utils.append(homeostatic_utility(i_np, terminated))
                total_steps += 1

                # Step 5: Online delayed multi-horizon discounted utility update into bank
                # Full ground-truth discounted return (no stale bootstrap echo!)
                ready_idx = len(ep_utils) - max_h
                if ready_idx >= 0:
                    tg = np.zeros((len(horizons), 1), dtype=np.float32)
                    for hi, h in enumerate(horizons):
                        disc_u = sum(disc_pows[j] * ep_utils[ready_idx + j] for j in range(h))
                        tg[hi, 0] = disc_u / disc_norms[hi]
                    bank = update_bank_one(
                        bank, ep_states[ready_idx], jnp.asarray(ep_actions[ready_idx], dtype=jnp.int32), jnp.asarray(tg)
                    )
                    ep_states[ready_idx] = None  # free state reference immediately

                if terminated or truncated:
                    # Final observation update for terminal transition
                    model, wm_opt_state, hier, _ = sys_obj.step_fn(
                        model, hier, {"obs": jnp.asarray(o_np), "intero": jnp.asarray(i_np)},
                        param_opt_state=wm_opt_state if wm_active else None, control_input=ctrl, key=ks,
                    )
                    break

            # Flush remaining tail transitions into Bayesian bank
            T = len(ep_utils)
            tail_start = max(0, T - max_h + 1)
            term_pad = -1.0 if terminated else (ep_utils[-1] if ep_utils else 0.0)
            for ti in range(tail_start, T):
                if ep_states[ti] is None:
                    continue
                tg = np.zeros((len(horizons), 1), dtype=np.float32)
                for hi, h in enumerate(horizons):
                    disc_u = sum(
                        disc_pows[j] * (ep_utils[ti + j] if (ti + j) < T else term_pad)
                        for j in range(h)
                    )
                    tg[hi, 0] = disc_u / disc_norms[hi]
                bank = update_bank_one(
                    bank, ep_states[ti], jnp.asarray(ep_actions[ti], dtype=jnp.int32), jnp.asarray(tg)
                )

            recent_returns.append(ep_ret)
            if len(recent_returns) > 20:
                recent_returns.pop(0)

            completed = ep + 1
            if completed % args.log_every == 0 or completed == 1:
                ep_fps = T / max(time.perf_counter() - t_ep, 1e-6)
                print(
                    f"ep {completed:4d}/{args.episodes} | steps {T:3d} ({ep_fps:5.1f} st/s) "
                    f"| ret {ep_ret:+6.1f} (avg20 {np.mean(recent_returns):+6.1f}) "
                    f"| spd {np.mean(speeds):4.1f} | trk {np.mean(ontracks):.2f} "
                    f"| wm(T1/C) {np.mean(t1_list):.4f}/{np.mean(comb_list):.4f} "
                    f"| eps {explore_eps:.2f} | ig {np.mean(ig_list):.3f}",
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
# 5. Clean, Minimal CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CarRacing-v3 with pc-nox 3-Tier Temporal GraphModel + Continual Active Inference"
    )
    p.add_argument("--episodes", type=int, default=1000, help="Total training episodes (default: 1000)")
    p.add_argument("--eval-every", type=int, default=100, help="Evaluate & render/save video every N episodes (0=off)")
    p.add_argument("--eval-episodes", type=int, default=3, help="Fixed unseen tracks per evaluation")
    p.add_argument("--controller", choices=("bank", "efe"), default="bank",
                   help="'bank' = zero-rollout continual RF BayesianActionHorizonBank (recommended); "
                        "'efe' = multi-step plan_discrete_efe with W-MCAHN + bank terminal bootstrap")
    p.add_argument("--efe-horizon", type=int, default=2, help="Rollout horizon H when --controller efe")
    p.add_argument("--efe-particles", type=int, default=2, help="Particles per candidate policy when --controller efe")
    p.add_argument("--max-horizon", type=int, default=16, help="Longest explicit multi-horizon lag")
    p.add_argument("--wm-lr", type=float, default=1.0e-3, help="World-model Adam learning rate")
    p.add_argument("--n-infer-steps", type=int, default=8, help="PC settling steps per frame")
    p.add_argument("--wm-pretrain-episodes", type=int, default=10, help="Initial gas-prior episodes to seed WM")
    p.add_argument("--freeze-wm-after", type=int, default=-1, help="Optionally freeze WM weights after N eps (-1=never)")
    p.add_argument("--no-3tier", dest="use_3tier", action="store_false", help="Disable Tier-2 Titans/HOPE & Tier-3 W-MCAHN")
    p.add_argument("--beta", type=float, default=12.0, help="Active Inference policy precision (inverse temperature)")
    p.add_argument("--gamma", type=float, default=0.95, help="Discount factor for recursive multi-horizon EFE backups")
    p.add_argument("--w-param-ig", type=float, default=0.15, help="Bayesian epistemic Parameter IG exploration weight")
    p.add_argument("--explore-eps", type=float, default=0.35, help="Initial gas-prior mixing weight")
    p.add_argument("--explore-eps-end", type=float, default=0.05, help="Final gas-prior mixing weight")
    p.add_argument("--explore-decay-episodes", type=int, default=200, help="Episodes to anneal explore-eps")
    p.add_argument("--prior-gas", type=float, default=0.50, help="Gas probability in exploration prior")
    p.add_argument("--action-repeat", type=int, default=4, help="Environment frames per agent step")
    p.add_argument("--stall-limit", type=int, default=30, help="Truncate after N steps without positive reward")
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
                   help="Number of imagined rollout frames to render when --controller bank (EFE uses --efe-horizon)")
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
