"""carracing_tpch_active_inference.py

Plug-and-play CarRacing-v3 example showcasing `pc-nox`'s unified temporal
`GraphModel` + 3-Tier Memory Hierarchy + Explicit Multi-Horizon Forecasting +
Continual Active Inference Control — with a 100% online world model (never frozen!).

Architecture overview
---------------------
1. **3-Tier Hybrid Conv + Deep Traced Dense World Model (`build_conv_temporal_system`)**
   - **Tier 1 (Neocortex):** Bidirectional `TpchConvNode` pyramid (`16 -> 16 -> 16`,
     spatial `4x4 -> 7x7 -> 14x14 -> 28x28`) with **fused $K$-basis spatial conv
     modulation** (`conv_mod_mode="basis"`, `conv_num_bases=5` — auto-selected
     when `action_dim > 0`) feeding a **deep traced dense stack**
     (`core(48) -> d0(48) -> d1(48)`, `dense_fast_bottom_layers=0`, hierarchical
     log-spaced timescales `max_delay=24.0 -> max_delay_bottom=6.0`, `tPC-E`
     eligibility traces enabled throughout all dense layers), **Error Highways**
     (`highway_every=2`, `core_highway=True`, `highway_alpha=0.1`) so `obs`
     errors reach `c1`, `d1`, and `core` on settling step 1, and spectral-norm
     clipping (`weight_norm="spectral_clip"`).
   - **Dual Orthogonal Modulators:** Adaptive surprise-gated `dpc_mod` (tracks
     track/surface regime) + static `action_mod(use_control_input=True)` (injects
     instantaneous discrete action modulation into every conv layer) + `core`
     low-rank `control_input` modulation.
   - **Efference-Copy `control_input` (10-D):** `[one_hot(a_{t-1}), probs(pi_{t-1})]`
     via `encode_discrete_action(a, 5, extra_features=probs)`.
   - **Sibling Interoceptive Tail (`intero(3)`):** `[progress, speed_norm, on_track]`
     attached directly to flat-layout `core` with analytically auto-calibrated
     `intero_precision` (avoids 3-D/1-D spatial child conflicts under `bPC`).
   - **Tier 2 (`Titans/HOPE` CMS) + Tier 3 (DP-PAM Upgraded Self-Healing `W-MCAHN`):**
     Action-conditioned keys `(z_{t-1}, s_a * u_{t-1}) -> z_t` over the full
     traced dense stack `("core", "d0", "d1")`, **auto-calibrated DP-Cache
     novelty gating & surprise-driven adaptive slot budget**, **PAM temporal
     co-occurrence associative graph**, and **periodic low-surprise CLS replay**
     into Tier-2 `Titans/HOPE` (`enable_dp_pam=True`, `pam_replay_every=8`),
     plus interoceptive surprise monitoring, `ttl_mismatch_decay=0.5`, and causal
     online `adaptive_tier3_trust=True`.
   - **Plug-and-Play Opt-In Extensions (1 CLI flag each):**
     `--enable-precision-modulator` (Pillar-1 heteroscedastic precision on `obs`,
     recommended with `--domain-randomize`), `--enable-discrete-aif` (orthogonal
     `ExpandingRegimeState` + `MacroSRState` + periodic replay-free BMR), and
     `--enable-object-slots` (topology-agnostic salience-gated `ObjectSlotState`
     + `ObjectIdentityState`, auto-attached to the finest spatial conv map).

2. **Continual Active Inference Controller (`--controller efe | policy | bank`)**
   - **`efe` (default, recommended — System-2 Imagination + System-1 Habitual Prior):**
     Runs `plan_discrete_efe` (multi-particle open-loop rollouts with
     K-basis `TpchConvNode` + action-conditioned `W-MCAHN` branching) with
     **AXIOM Alg. 3 persistent warm-started 1-iter structured CEM**
     (`DiscreteCEMState`, automatically engaged whenever `A^H > 64`, e.g.
     default `--efe-horizon 3`, while `--efe-horizon 2` uses exact enumeration),
     combining the System-1 `BayesianHabitualPolicyState` habitual prior
     `habit_logits` with world-model-maturity-gated interoceptive preference.
   - **`policy` (fast System-1 only):** `BayesianHabitualPolicyState` reading
     `GraphModel`'s **canonical, rotation-drift-free PC Sensory Belief** via
     `extract_pc_sensory_belief(obs, y_hat_after, y_hat_combined, intero)`
     (`784`-D settled top-down reconstruction + `196`-D pooled 1-step temporal
     prediction error / optical flow + `3`-D interoception = `983`-D). Because
     the sensory belief lives in canonical image coordinates, the 3-tier conv
     world model can train 100% online at `wm_lr=3e-4` (producing sharp rotating
     Left/Gas/Right counterfactual imaginations) with ZERO latent basis drift
     into the policy! Pairs:
       * Pure-JAX `RunningFeatureNormState`,
       * Pillar-2 contractive conjugate Normal–Gamma multi-horizon state-value
         critic $V_h(z)$ (`horizons=(5, 20, 40)`, `gamma=0.99`, exact prior-anchored
         mean shrinkage, unpenalised `bias_prior_precision=1.0`, innovation-gated
         `adaptive_forgetting=True`),
       * `DiscretePolicyHead` with EMA acting copy, Active Inference KL-to-EMA
         habitual trust region (`kl_ema_coef=0.10`), and Shannon entropy bonus
         (`entropy_coef=0.015`).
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

    # Recommended 1000-episode run (live eval rendering + saved .mp4 & imaginations every 100 eps):
    python examples/graph/carracing_tpch_active_inference.py

    # Headless / server run (saves .mp4 videos every 100 eps without opening a window):
    python examples/graph/carracing_tpch_active_inference.py --no-render-eval

    # Full System-2 Active Inference EFE with AXIOM warm-started CEM (H=3 default; H=2 for exact):
    python examples/graph/carracing_tpch_active_inference.py --controller efe --efe-horizon 3
    python examples/graph/carracing_tpch_active_inference.py --controller efe --efe-horizon 2

    # Opt-in full experimental stack (precision modulation + discrete AIF regimes + object slots):
    python examples/graph/carracing_tpch_active_inference.py --enable-precision-modulator --enable-discrete-aif --enable-object-slots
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
    BayesianHabitualPolicyConfig,
    act_bayesian_habitual_policy,
    encode_discrete_action,
    extract_pc_sensory_belief,
    get_anchor,
    init_bayesian_action_horizon_bank,
    init_bayesian_habitual_policy,
    init_bayesian_rf_horizon_head,
    init_discrete_cem_state,
    init_horizon_buffer,
    log_spaced_horizons,
    plan_discrete_efe,
    pool_spatial_target,
    predict_bayesian_rf_horizon_head,
    push_horizon_buffer,
    recommended_policy_nodes,
    rollout_particles,
    score_actions_from_bank,
    update_action_horizon_bank,
    update_bayesian_habitual_policy,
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
        stall_limit: int = 100,
        speed_bonus: float = 0.05,
        reward_scale: float = 0.1,
        lap_complete_percent: float = 0.95,
        domain_randomize: bool = False,
        capture_rgb: bool = False,
    ):
        self.action_repeat = int(action_repeat)
        self.stall_limit = int(stall_limit)
        self.speed_bonus = float(speed_bonus)
        self.reward_scale = float(reward_scale)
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
        # Skip initial camera zoom-in (12 noop frames) so the temporal conv WM sees steady driving
        for _ in range(12):
            frame, _, _, _, _ = self.env.step(0)
        obs = preprocess_frame(frame)
        intero = np.asarray([0.0, 0.0, estimate_on_track(frame)], dtype=np.float32)
        rgb = self.env.render() if self.capture_rgb else None
        return obs, intero, rgb

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, np.ndarray, float, float, bool, bool, float, List[np.ndarray]]:
        raw_reward = 0.0
        bonus = 0.0
        terminated = truncated = False
        speeds: List[float] = []
        rgb_frames: List[np.ndarray] = []
        frame = None

        for _ in range(self.action_repeat):
            frame, r, terminated, truncated, _ = self.env.step(int(action))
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
            preprocess_frame(frame),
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

    # 1. Plug-and-play 3-tier hybrid conv + deep traced dense world model (100% online, never frozen!)
    dense_widths = tuple(int(w) for w in args.dense_widths if int(w) > 0)
    dense_skip_span = 2 if len(dense_widths) >= 3 else None
    wm_optim = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.wm_lr))
    sys_obj = build_conv_temporal_system(
        obs_shape=(3, 28, 28),
        channels=(16, 16, 16),
        core_dim=48,
        core_alpha="log_spaced",
        dense_widths=dense_widths,
        dense_fast_bottom_layers=0,        # hierarchical log-spaced tPC-E traces on ALL dense layers (core + d0..d{K-1})
        max_delay=24.0,
        max_delay_bottom=6.0,
        dense_skip_span=dense_skip_span,
        top_spatial=4,
        action_dim=2 * NUM_ACTIONS,       # 10-D efference copy: [one_hot(5), probs(5)]
        intero_dim=3,                     # [progress, speed_norm, on_track]
        bidirectional=True,
        bu_precision=0.05,
        highway_every=2 if args.use_highways else None,
        core_highway=args.use_highways,
        highway_alpha=0.1 if args.use_highways else 0.0,
        enable_dpc_modulator=True,
        enable_precision_modulator=args.enable_precision_modulator,
        enable_titans_hope=args.use_3tier,
        enable_wmcahn=args.use_3tier,
        enable_dp_pam=args.use_dp_pam and args.use_3tier,
        pam_replay_every=args.pam_replay_every,
        enable_discrete_aif=args.enable_discrete_aif,
        bmr_every=args.bmr_every,
        enable_object_slots=args.enable_object_slots,
        param_optim=wm_optim,
        activity_optim_fn=optax.adam,
        activity_lr=1.5e-2,
        n_infer_steps=args.n_infer_steps,
        prior_align_weight=1.0,           # crisp action-conditioned K-basis open-loop rollouts!
        key=k_sys,
    )
    model, hier = sys_obj.model, sys_obj.hier_state
    wm_opt_state = wm_optim.init(eqx.filter(model, eqx.is_array))

    # Canonical drift-free PC Sensory Belief dim: 28x28 recon + 14x14 pred_err + 3 intero = 983
    pc_belief_dim = 28 * 28 + 14 * 14 + 3
    policy_nodes = recommended_policy_nodes(model)  # used by optional --controller bank
    mh_feat_nodes = ("core", "d0", "c0") if "d0" in model.nodes else ("core", "c0")

    # 2. Continual Active Inference Controller (`efe`, `policy`, or `bank`)
    value_horizons = (5, 20, 40)
    max_val_h = max(value_horizons)
    pol_cfg_in = BayesianHabitualPolicyConfig(
        horizons=value_horizons,
        policy_lr=args.policy_lr,
        kl_ema_coef=args.kl_ema_coef,
        entropy_coef=args.entropy_coef,
    )
    pol_state, pol_optim, pol_cfg = init_bayesian_habitual_policy(
        model, NUM_ACTIONS, feature_dim=pc_belief_dim, config=pol_cfg_in, key=k_ctrl,
    )

    bank = None
    bank_h_weights = None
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
        action_dim=2 * NUM_ACTIONS,
        key=k_mh,
    )

    traced_nodes = tuple(s.name for s in model.config.node_specs if model.nodes[s.name].supports_trace)
    hw_nodes = tuple(s.name for s in model.config.node_specs if s.highway_from_td)
    hcfg = sys_obj.hier_config
    print("Auto-resolved 3-tier system calibration:")
    print(f"  dense_widths         = {dense_widths} | traced_nodes = {traced_nodes} | latent_nodes = {sys_obj.latent_nodes}")
    print(f"  highways             = {hw_nodes} (alpha={model.config.highway_alpha:.2f}) | n_infer_steps = {args.n_infer_steps}")
    print(f"  obs_td_precision     = {model.config.spec('obs').td_precision:.2f}")
    print(f"  intero_precision     = {model.config.spec('intero').td_precision:.2f}")
    print(f"  similarity_threshold = {hcfg.wmcahn_config.similarity_threshold:.3f}")
    print(f"  action_key_scale     = {hcfg.action_key_scale:.3f}")
    print(f"  memory prior_prec    = {hcfg.wmcahn_config.prior_precision:.3f}")
    if hcfg.enable_dp_pam and hcfg.dp_config is not None and hcfg.pam_config is not None:
        print(f"  DP-Cache + PAM       = ON (novelty_th={hcfg.dp_config.novelty_threshold:.3f}, "
              f"base_budget={hcfg.dp_config.base_budget}, assoc_beta={hcfg.pam_config.assoc_beta:.2f}, "
              f"cls_replay_every={hcfg.pam_replay_every})")
    else:
        print("  DP-Cache + PAM       = OFF")
    print(f"  opt-in extensions    = prec_mod={args.enable_precision_modulator} | "
          f"discrete_aif={hcfg.enable_discrete_aif} | "
          f"object_slots={hcfg.enable_object_slots}"
          + (f" ({hcfg.object_slot_node})" if hcfg.enable_object_slots else ""))
    print(f"  conv_mod_mode        = {sys_obj.metadata['model_defaults']['mod_mode']} "
          f"(num_bases={sys_obj.metadata['model_defaults']['conv_num_bases']})")
    print(f"  pc_belief_dim        = {pc_belief_dim} (critic cov={pol_cfg.critic_config.cov_mode}, "
          f"lam_w={pol_cfg.critic_config.prior_precision:.1f}, lam_b={pol_cfg.critic_config.bias_prior_precision})")
    efe_mode = "exact" if (NUM_ACTIONS ** args.efe_horizon <= 64) else f"warm-CEM(iters={args.efe_cem_iters}, cand={args.efe_cem_candidates})"
    print(f"  controller           = {args.controller}"
          + (f" (H={args.efe_horizon}, {efe_mode})" if args.controller == "efe" else "")
          + f" | value_horizons = {value_horizons} | mh_horizons = {mh_horizons} ({mh_feat_nodes})")
    print("=" * 88, flush=True)

    # ---- JIT-compiled per-step helpers (static shapes -> compile once!) ---- #
    gas_prior = make_gas_prior(args.prior_gas)
    closed_gates = {"dpc_mod": jnp.asarray(0.0, dtype=jnp.float32)}
    wm_cfg = sys_obj.hier_config.wmcahn_config
    wm_act_scale = float(sys_obj.hier_config.action_key_scale or 1.0)
    latent_nodes = sys_obj.latent_nodes

    @eqx.filter_jit
    def step_act_policy(p_st, o_j, y_after, y_prior, i_j, rng_k, eps, update_norm: bool, eval_mode: bool):
        belief = extract_pc_sensory_belief(o_j, y_after, y_prior, i_j)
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
    def step_act_efe(
        m, wm_state, p_st, states, cem_state, o_j, y_after, y_prior, intero_j,
        rng_k, eps, efe_weight, update_norm: bool, eval_mode: bool,
    ):
        """System-2 `plan_discrete_efe` with AXIOM Alg. 3 persistent warm-started CEM
        guided by System-1 Bayesian habitual prior + interoceptive preference."""
        belief = extract_pc_sensory_belief(o_j, y_after, y_prior, intero_j)
        p_st, phi, habit_logits, _, v_cur, _ = act_bayesian_habitual_policy(
            p_st, features=belief, config=pol_cfg, key=rng_k, update_norm=update_norm, greedy=True,
        )

        def pref_intero(obs_tau, _st_tau, _hs_tau):
            i = obs_tau["intero"]
            return 0.5 * i[:, 0] + 0.15 * i[:, 1]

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
        # Keep static PyTree return structure whether `exact` (plan.cem_state is None) or `cem` ran
        next_cem = cem_state if plan.cem_state is None else plan.cem_state
        # Precision-gate System-2 EFE by world-model maturity (`efe_weight in [0, 1]`) so
        # untrained episode-1 random interoceptive biases never hijack early exploration!
        efe_centered = plan.action_efe - jnp.mean(plan.action_efe)
        combined_logits = jax.nn.log_softmax(habit_logits) - (efe_weight * float(args.efe_beta)) * efe_centered
        probs = jax.nn.softmax(combined_logits)
        if eval_mode:
            if args.greedy_eval:
                act = jnp.argmax(combined_logits)
                return p_st, next_cem, phi, probs, v_cur, act, plan.best_sequence
            sharp_logits = combined_logits / max(float(args.eval_temperature), 1e-3)
            act = jr.categorical(jr.fold_in(rng_k, 1), sharp_logits)
            return p_st, next_cem, phi, jax.nn.softmax(sharp_logits), v_cur, act, plan.best_sequence
        mixed = (1.0 - eps) * probs + eps * gas_prior
        act = jr.categorical(jr.fold_in(rng_k, 1), jnp.log(jnp.maximum(mixed, 1e-8)))
        return p_st, next_cem, phi, probs, v_cur, act, plan.best_sequence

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
        nonlocal key
        eval_rets, eval_speeds, eval_ontrack = [], [], []
        eval_t1, eval_comb, eval_t2, eval_t3, eval_trust = [], [], [], [], []
        eval_dp_budgets, eval_regimes, eval_slots = [], [], []
        eval_mh_list, action_counts = [], np.zeros(NUM_ACTIONS, dtype=np.int64)
        saved_paths: List[Path] = []
        imag_h = args.efe_horizon if args.controller == "efe" else args.imagination_horizon

        for idx in range(args.eval_episodes):
            track_seed = 10_000 + idx  # fixed unseen tracks for apples-to-apples comparisons!
            o_np, i_np, rgb0 = eval_env.reset(track_seed)
            h_eval = reset_hierarchy_trajectory(hier, model)
            cem_eval = init_discrete_cem_state(NUM_ACTIONS, args.efe_horizon)
            buf = init_horizon_buffer(model, max_mh, state_nodes=mh_feat_nodes, action_dim=2 * NUM_ACTIONS)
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
                st_with_i = {**h_eval.states, "intero": i_j}
                if args.controller == "efe":
                    efe_w_eval = jnp.asarray(min(1.0, ep_completed / 20.0), dtype=jnp.float32)
                    _, cem_eval, _, probs, _, a_j, best_seq = step_act_efe(
                        model, h_eval.wmcahn, pol_state, h_eval.states, cem_eval,
                        o_j, info["y_hat_after"], info["y_hat_combined"], i_j,
                        ka, jnp.asarray(0.0), efe_w_eval, False, True,
                    )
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
                next_ctrl = encode_discrete_action(a, NUM_ACTIONS, extra_features=probs)
                _, buf, mh_mse = step_mh_forecaster(mh_head, buf, h_eval.states, next_ctrl, o_j, i_j, ep_id, False)

                # Capture visual imagination strip & on-track Left/Gas/Right counterfactuals on track 0
                if idx == 0 and args.save_imagination:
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
                    if "dp_active_budget" in info:
                        eval_dp_budgets.append(float(info["dp_active_budget"]))
                    if "regime_active_count" in info:
                        eval_regimes.append(float(info["regime_active_count"]))
                    if "object_active_slots" in info:
                        eval_slots.append(float(info["object_active_slots"]))
                if st_i >= max_mh:
                    eval_mh_list.append(np.asarray(mh_mse))

                o_np, i_np, raw_r, _, term, trunc, spd, rgbs = eval_env.step(a)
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
        if eval_dp_budgets:
            extra_diag.append(f"dp_budget={int(round(np.mean(eval_dp_budgets)))}")
        if eval_regimes:
            extra_diag.append(f"regimes={int(round(np.mean(eval_regimes)))}")
        if eval_slots:
            extra_diag.append(f"slots={np.mean(eval_slots):.1f}")
        extra_str = (" | " + " ".join(extra_diag)) if extra_diag else ""
        print(
            f"    WM val_mse(T1/Comb)=({np.mean(eval_t1):.4f}/{np.mean(eval_comb):.4f}) "
            f"| T2/T3=({np.mean(eval_t2):.2f}/{np.mean(eval_t3):.2f}) trust3={np.mean(eval_trust):.2f}"
            f"{extra_str} | MH[{mh_str}]",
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

    # ---- Online Training Loop (1000 episodes by default, 100% online WM!) ---- #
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

    recent_returns: List[float] = []
    gamma_td = float(args.gamma)

    try:
        for ep in range(args.episodes):
            o_np, i_np, _ = train_env.reset(args.seed + ep)
            hier = reset_hierarchy_trajectory(hier, model)
            cem_state = init_discrete_cem_state(NUM_ACTIONS, args.efe_horizon)
            buf = init_horizon_buffer(model, max_mh, state_nodes=mh_feat_nodes, action_dim=2 * NUM_ACTIONS)
            ctrl = jnp.zeros((2 * NUM_ACTIONS,), dtype=jnp.float32)
            ep_id = jnp.asarray(ep, dtype=jnp.int32)
            prev_utility = 0.0

            if args.explore_decay_episodes > 0:
                frac = max(0.0, 1.0 - ep / args.explore_decay_episodes)
                explore_eps = args.explore_eps_end + (args.explore_eps - args.explore_eps_end) * frac
            else:
                explore_eps = args.explore_eps
            explore_eps_j = jnp.asarray(explore_eps, dtype=jnp.float32)
            wm_active = (args.freeze_wm_after < 0) or (ep < args.freeze_wm_after)

            t_ep = time.perf_counter()
            ep_phis: List[Optional[jnp.ndarray]] = []
            ep_bank_states: List[Optional[dict]] = []
            ep_actions: List[int] = []
            ep_rews: List[float] = []
            ep_vals: List[np.ndarray] = []
            next_to_update = 0

            ep_ret, speeds, ontracks, t1_list, comb_list = 0.0, [], [], [], []
            last_info = None
            terminated = truncated = False

            def learn_transition(ti: int, episode_end: bool = False) -> None:
                nonlocal pol_state, bank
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

                if args.controller == "bank":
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

                # Step 1: Online 3-tier perception + Tier-1/2/3 + DP-PAM memory updates (always online!)
                model, wm_opt_state, hier, info = sys_obj.step_fn(
                    model,
                    hier,
                    {"obs": o_j, "intero": i_j},
                    param_opt_state=wm_opt_state if wm_active else None,
                    control_input=ctrl,
                    key=ks,
                    utility=jnp.asarray(prev_utility, dtype=jnp.float32),
                    done=jnp.asarray(False),
                )
                last_info = info
                if st_i > 0:
                    t1_list.append(float(info["tier1_mse"]))
                    comb_list.append(float(info["combined_mse"]))

                st_with_i = {**hier.states, "intero": i_j}

                # Step 2: Action selection (`efe`, `policy`, or `bank`)
                if args.controller == "efe":
                    efe_w = jnp.asarray(min(1.0, ep / 20.0), dtype=jnp.float32)
                    pol_state, cem_state, phi, probs, v_cur, a_j, _ = step_act_efe(
                        model, hier.wmcahn, pol_state, hier.states, cem_state,
                        o_j, info["y_hat_after"], info["y_hat_combined"], i_j,
                        ka, explore_eps_j, efe_w, True, False,
                    )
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

                next_ctrl = encode_discrete_action(a, NUM_ACTIONS, extra_features=probs)

                # Step 3: Online delayed explicit multi-horizon visual+intero forecast update
                mh_head, buf, _ = step_mh_forecaster(
                    mh_head, buf, hier.states, next_ctrl, o_j, i_j, ep_id, True,
                )

                # Step 4: Step environment
                ep_actions.append(a)
                o_np, i_np, raw_r, shaped_r, terminated, truncated, spd, _ = train_env.step(a)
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
                    model, wm_opt_state, hier, info_end = sys_obj.step_fn(
                        model, hier, {"obs": jnp.asarray(o_np), "intero": jnp.asarray(i_np)},
                        param_opt_state=wm_opt_state if wm_active else None, control_input=ctrl, key=ks,
                        utility=jnp.asarray(shaped_r, dtype=jnp.float32),
                        done=jnp.asarray(True),
                    )
                    last_info = info_end
                    if truncated and args.controller != "bank":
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
                if last_info is not None:
                    if "dp_active_budget" in last_info:
                        ext_bits.append(f"dpB {int(last_info['dp_active_budget'])}")
                    if "regime_active_count" in last_info:
                        ext_bits.append(f"reg {int(last_info['regime_active_count'])}")
                    if "object_active_slots" in last_info:
                        ext_bits.append(f"obj {int(last_info['object_active_slots'])}/{int(last_info['object_active_types'])}")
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
    p.add_argument("--dense-widths", type=int, nargs="*", default=[48, 48],
                   help="Traced dense tpch_hidden widths between core and c0 (default: 48 48; pass 0 for conv+core only)")
    p.add_argument("--no-highways", dest="use_highways", action="store_false",
                   help="Disable Error Highways (HEP) from obs to upper conv/dense layers")
    p.add_argument("--no-dp-pam", dest="use_dp_pam", action="store_false",
                   help="Disable DP-Cache novelty gating, PAM co-occurrence graph, and CLS replay")
    p.add_argument("--pam-replay-every", type=int, default=8,
                   help="Interleaved PAM->Titans/HOPE CLS replay period in steps (default: 8)")
    p.add_argument("--enable-precision-modulator", action="store_true",
                   help="Enable Pillar-1 heteroscedastic precision modulator on obs (recommended with --domain-randomize)")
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
