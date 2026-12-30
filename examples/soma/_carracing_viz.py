"""Shared live-preview, video, detached pixel probe, counterfactual storyboards,
nearest-neighbor visual recall, and metrics/plot helpers for SOMA CarRacing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

# Four canonical continuous pedal counterfactuals `[steer, accel]` in `[-1, 1]^2`
CANONICAL_COUNTERFACTUALS: Tuple[Tuple[str, Tuple[float, float]], ...] = (
    ("Left + Gas", (-0.85, 0.65)),
    ("Straight + Gas", (0.00, 0.80)),
    ("Right + Gas", (0.85, 0.65)),
    ("Hard Brake", (0.00, -0.85)),
)


# --------------------------------------------------------------------------- #
# 1. Detached Lightweight Visual Pixel Probe (`stop_gradient(z) -> (3, 42, 42)`)
# --------------------------------------------------------------------------- #

class DetachedVisualProbe(eqx.Module):
    """Lightweight diagnostic decoder `z -> (3, 42, 42)` RGB in `[0, 1]`.

    Trained strictly with `jax.lax.stop_gradient(z)` so gradients NEVER flow
    into SOMA, DINOv3, or PBN. Uses bilinear upsampling + 3×3 convolutions
    (zero transpose-conv checkerboards) and runs in < 0.5 ms/step on GPU.
    """

    fc: eqx.nn.Linear
    conv1: eqx.nn.Conv2d
    conv2: eqx.nn.Conv2d
    conv3: eqx.nn.Conv2d
    latent_dim: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)

    def __init__(self, latent_dim: int, *, out_size: int = 42, key: jax.Array = jr.PRNGKey(0)):
        k0, k1, k2, k3 = jr.split(key, 4)
        self.latent_dim = int(latent_dim)
        self.out_size = int(out_size)
        self.fc = eqx.nn.Linear(self.latent_dim, 24 * 7 * 7, key=k0)
        self.conv1 = eqx.nn.Conv2d(24, 24, kernel_size=3, padding=1, key=k1)
        self.conv2 = eqx.nn.Conv2d(24, 16, kernel_size=3, padding=1, key=k2)
        self.conv3 = eqx.nn.Conv2d(16, 3, kernel_size=3, padding=1, key=k3)

    def __call__(self, z: jax.Array) -> jax.Array:
        z_sg = jax.lax.stop_gradient(jnp.reshape(jnp.asarray(z, dtype=jnp.float32), (self.latent_dim,)))
        h = jax.nn.silu(self.fc(z_sg)).reshape((24, 7, 7))
        h = jax.image.resize(h, (24, 14, 14), method="bilinear")
        h = jax.nn.silu(self.conv1(h))
        h = jax.image.resize(h, (24, 28, 28), method="bilinear")
        h = jax.nn.silu(self.conv2(h))
        h = jax.image.resize(h, (16, self.out_size, self.out_size), method="bilinear")
        return jax.nn.sigmoid(self.conv3(h))


def init_visual_probe(
    latent_dim: int,
    *,
    lr: float = 2e-3,
    out_size: int = 42,
    key: jax.Array = jr.PRNGKey(123),
) -> Tuple[DetachedVisualProbe, optax.GradientTransformation, Any]:
    probe = DetachedVisualProbe(latent_dim, out_size=out_size, key=key)
    optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(float(lr), weight_decay=1e-4))
    opt_state = optim.init(eqx.filter(probe, eqx.is_inexact_array))
    return probe, optim, opt_state


def update_visual_probe(
    probe: DetachedVisualProbe,
    opt_state: Any,
    optim: optax.GradientTransformation,
    z: jax.Array,
    rgb_01_chw: jax.Array,
) -> Tuple[DetachedVisualProbe, Any, jax.Array]:
    """Single online `B=1` update of the detached visual probe (`stop_gradient(z)` enforced)."""
    z_sg = jax.lax.stop_gradient(jnp.asarray(z, dtype=jnp.float32))
    tgt = jax.lax.stop_gradient(jnp.clip(jnp.asarray(rgb_01_chw, dtype=jnp.float32), 0.0, 1.0))

    def _loss(m: DetachedVisualProbe) -> jax.Array:
        pred = m(z_sg)
        return jnp.mean((pred - tgt) ** 2)

    loss, grads = eqx.filter_value_and_grad(_loss)(probe)
    updates, opt_next = optim.update(grads, opt_state, eqx.filter(probe, eqx.is_inexact_array))
    probe_next = eqx.apply_updates(probe, updates)
    return probe_next, opt_next, loss


# --------------------------------------------------------------------------- #
# 2. Non-Parametric Nearest-Neighbor Visual Retrieval Bank (Zero Decoder!)
# --------------------------------------------------------------------------- #

class FrameMemoryBank:
    """Compact NumPy ring buffer of `(z_unit, rgb_42_01)` for decoder-free NN visual recall."""

    def __init__(self, latent_dim: int, capacity: int = 512, img_size: int = 42):
        self.capacity = int(capacity)
        self.latent_dim = int(latent_dim)
        self.img_size = int(img_size)
        self.keys = np.zeros((self.capacity, self.latent_dim), dtype=np.float32)
        self.frames = np.zeros((self.capacity, 3, self.img_size, self.img_size), dtype=np.float32)
        self.count = 0
        self.ptr = 0

    def add(self, z: np.ndarray, rgb_01_chw: np.ndarray) -> None:
        zv = np.asarray(z, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(zv))
        if norm < 1e-6 or not np.all(np.isfinite(zv)):
            return
        self.keys[self.ptr] = zv / norm
        self.frames[self.ptr] = np.clip(np.asarray(rgb_01_chw, dtype=np.float32), 0.0, 1.0)
        self.ptr = (self.ptr + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def query(self, z: np.ndarray) -> Tuple[np.ndarray, float]:
        if self.count == 0:
            return np.zeros((3, self.img_size, self.img_size), dtype=np.float32), 0.0
        zv = np.asarray(z, dtype=np.float32).reshape(-1)
        zn = zv / max(float(np.linalg.norm(zv)), 1e-6)
        sims = self.keys[: self.count] @ zn
        idx = int(np.argmax(sims))
        return self.frames[idx], float(sims[idx])


def resize_chw_01(rgb_01_chw: np.ndarray, out_size: int = 42) -> np.ndarray:
    """Fast NumPy resize of `(3, H, W)` in `[0, 1]` -> `(3, out_size, out_size)`."""
    arr = np.asarray(rgb_01_chw, dtype=np.float32)
    _, h, w = arr.shape
    s = int(out_size)
    if h == s and w == s:
        return arr
    if h % s == 0 and w % s == 0:
        return arr.reshape(3, s, h // s, s, w // s).mean(axis=(2, 4)).astype(np.float32)
    ys = np.clip((np.arange(s) * h) // s, 0, h - 1)
    xs = np.clip((np.arange(s) * w) // s, 0, w - 1)
    return arr[:, ys][:, :, xs].astype(np.float32)


# --------------------------------------------------------------------------- #
# 3. Logging, Live Viewer, Video & Tile Assembly
# --------------------------------------------------------------------------- #

class Tee:
    """Mirror stdout/stderr to both terminal and `run.log`."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


class LiveFrameViewer:
    """Lightweight pygame preview window displaying `rgb_array` frames live during eval."""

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

    def show(self, frame: Optional[np.ndarray], caption: str = "") -> None:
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
    """Write rendered RGB uint8 frames to `.mp4` via `imageio` (falls back to `.gif`)."""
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


def _resize_nn_uint8(hwc: np.ndarray, tile_size: int) -> np.ndarray:
    h, w = hwc.shape[:2]
    if h == tile_size and w == tile_size:
        return hwc
    if tile_size % h == 0 and tile_size % w == 0:
        return np.repeat(np.repeat(hwc, tile_size // h, axis=0), tile_size // w, axis=1)
    y_idx = np.clip((np.arange(tile_size) * h) // tile_size, 0, h - 1)
    x_idx = np.clip((np.arange(tile_size) * w) // tile_size, 0, w - 1)
    return hwc[np.ix_(y_idx, x_idx)]


def chw_to_uint8_tile(img_chw: np.ndarray, tile_size: int = 126, *, offset: float = 0.5) -> np.ndarray:
    """Convert `(3, H, W)` float image (`[-0.5, 0.5]` with `offset=0.5` or `[0, 1]` with `offset=0.0`) to uint8."""
    rgb = np.clip((np.asarray(img_chw, dtype=np.float32) + float(offset)) * 255.0, 0.0, 255.0).astype(np.uint8)
    hwc = np.transpose(rgb, (1, 2, 0))
    return _resize_nn_uint8(hwc, tile_size)


def make_pbn_pred_strip(
    actual_chw: np.ndarray,
    pred_chw: np.ndarray,
    err_chw: np.ndarray,
    *,
    tile_size: int = 126,
    border: int = 4,
) -> np.ndarray:
    """Assemble `[Actual | PBN 1-step Pred | Amplified |Err|]` horizontal strip."""
    t_act = chw_to_uint8_tile(actual_chw, tile_size, offset=0.5)
    t_prd = chw_to_uint8_tile(pred_chw, tile_size, offset=0.5)
    err_mag = np.sqrt(np.mean(np.asarray(err_chw, dtype=np.float32) ** 2, axis=0))
    err_norm = np.clip(err_mag * 4.0, 0.0, 1.0)
    r = np.clip(err_norm * 2.0, 0.0, 1.0)
    g = np.clip(err_norm * 2.0 - 0.7, 0.0, 1.0)
    b = np.clip(err_norm * 2.0 - 1.4, 0.0, 1.0)
    err_rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    t_err = _resize_nn_uint8(err_rgb, tile_size)
    sep = np.full((tile_size, border, 3), 30, dtype=np.uint8)
    return np.concatenate([t_act, sep, t_prd, sep, t_err], axis=1)


def make_probe_imagination_strip(
    actual_01_chw: np.ndarray,
    recon_01_chw: np.ndarray,
    imag_h_01_chw: np.ndarray,
    *,
    tile_size: int = 126,
    border: int = 4,
) -> np.ndarray:
    """Assemble `[Actual t | Probe(z_t) | Imag t+1 .. t+H]` horizontal strip."""
    tiles = [
        chw_to_uint8_tile(actual_01_chw, tile_size, offset=0.0),
        chw_to_uint8_tile(recon_01_chw, tile_size, offset=0.0),
    ]
    for h_i in range(imag_h_01_chw.shape[0]):
        tiles.append(chw_to_uint8_tile(imag_h_01_chw[h_i], tile_size, offset=0.0))
    sep = np.full((tile_size, border, 3), 30, dtype=np.uint8)
    parts: List[np.ndarray] = []
    for i, tile in enumerate(tiles):
        if i > 0:
            parts.append(sep)
        parts.append(tile)
    return np.concatenate(parts, axis=1)


def make_dinov3_patch_strip(
    actual_chw_01: np.ndarray,
    patch_grid_hwd: np.ndarray,
    *,
    tile_size: int = 144,
    border: int = 4,
) -> np.ndarray:
    """Assemble `[Actual | DINOv3 Centered Patch Energy | DINOv3 Top-3 Spatial PCA RGB]`."""
    t_act = chw_to_uint8_tile(actual_chw_01, tile_size, offset=0.0)
    pg = np.asarray(patch_grid_hwd, dtype=np.float32)
    hp, wp, d = pg.shape
    pg_c = pg - np.mean(pg, axis=(0, 1), keepdims=True)

    en = np.linalg.norm(pg_c, axis=-1)
    en = (en - en.min()) / max(float(en.max() - en.min()), 1e-6)
    en_rgb = (np.stack([en, np.clip(en * 1.4 - 0.2, 0.0, 1.0), 1.0 - 0.6 * en], axis=-1) * 255.0).astype(np.uint8)
    t_en = _resize_nn_uint8(en_rgb, tile_size)

    flat = pg_c.reshape((hp * wp, d))
    try:
        u, s, _ = np.linalg.svd(flat, full_matrices=False)
        k = min(3, u.shape[1])
        pcs = u[:, :k] * s[None, :k]
        if k < 3:
            pcs = np.pad(pcs, ((0, 0), (0, 3 - k)))
        lo = pcs.min(axis=0, keepdims=True)
        hi = pcs.max(axis=0, keepdims=True)
        pcs_01 = (pcs - lo) / np.maximum(hi - lo, 1e-6)
        pca_rgb = (pcs_01.reshape((hp, wp, 3)) * 255.0).astype(np.uint8)
    except Exception:
        pca_rgb = en_rgb
    t_pca = _resize_nn_uint8(pca_rgb, tile_size)

    sep = np.full((tile_size, border, 3), 30, dtype=np.uint8)
    return np.concatenate([t_act, sep, t_en, sep, t_pca], axis=1)


# --------------------------------------------------------------------------- #
# 4. Multi-Step Counterfactual Storyboards (Probe, NN Retrieval, & EFE/Intero)
# --------------------------------------------------------------------------- #

def save_visual_counterfactual_storyboard(
    actual_01_chw: np.ndarray,
    rows: Sequence[Tuple[str, np.ndarray, Optional[Sequence[str]]]],
    path: Path,
    *,
    title: str = "",
) -> Optional[Path]:
    """Save an `N_actions × (H + 1)` pixel grid comparing imagined `t+1..t+H` frames across counterfactuals.

    Each element of `rows` is `(row_label, frames_h_chw_01, optional_per_step_subtitles)`.
    Used for both `DetachedVisualProbe` pixel dreams and decoder-free NN visual retrieval!
    """
    if not rows:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_rows = len(rows)
        n_h = int(rows[0][1].shape[0])
        fig, axes = plt.subplots(n_rows, n_h + 1, figsize=(2.15 * (n_h + 1), 2.3 * n_rows), squeeze=False)
        actual_tile = chw_to_uint8_tile(actual_01_chw, 126, offset=0.0)
        for r_idx, (act_label, roll_chw, step_notes) in enumerate(rows):
            axes[r_idx, 0].imshow(actual_tile)
            axes[r_idx, 0].set_ylabel(act_label, fontsize=9, fontweight="bold")
            if r_idx == 0:
                axes[r_idx, 0].set_title("Actual t", fontsize=10)
            axes[r_idx, 0].set_xticks([])
            axes[r_idx, 0].set_yticks([])
            for h_i in range(n_h):
                axes[r_idx, h_i + 1].imshow(chw_to_uint8_tile(roll_chw[h_i], 126, offset=0.0))
                if r_idx == 0:
                    axes[r_idx, h_i + 1].set_title(f"Imag t+{h_i + 1}", fontsize=10)
                if step_notes is not None and h_i < len(step_notes):
                    axes[r_idx, h_i + 1].set_xlabel(step_notes[h_i], fontsize=8)
                axes[r_idx, h_i + 1].set_xticks([])
                axes[r_idx, h_i + 1].set_yticks([])
        if title:
            fig.suptitle(title, fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(str(path), dpi=130)
        plt.close(fig)
        return path
    except Exception as exc:
        print(f"  [counterfactual] Could not save visual storyboard ({exc})", flush=True)
        return None


def save_counterfactual_efe_storyboard(
    actual_01_chw: np.ndarray,
    action_labels: Sequence[str],
    intero_mean: np.ndarray,        # (A, H, 3) [progress, speed, on_track]
    intero_std: np.ndarray,         # (A, H, 3) total std = sqrt(ep + alea)
    efe_terms: Dict[str, np.ndarray],  # keys: risk, ambiguity, epistemic_ig, total -> (A,)
    multistep_lat_mse: Optional[np.ndarray],  # (H,) open-loop rollout MSE at t+1..t+H
    path: Path,
    *,
    title: str = "",
) -> Optional[Path]:
    """Save quantitative counterfactual `t+1..t+H` interoception + uncertainty + EFE + open-loop rollout plot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_a, n_h, _ = intero_mean.shape
        hs = np.arange(1, n_h + 1)
        colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]

        fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8))

        # Top-Left: Anchor frame at t
        ax = axes[0, 0]
        ax.imshow(chw_to_uint8_tile(actual_01_chw, 168, offset=0.0))
        ax.set_title("Anchor Frame at t", fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

        # Top-Right: Counterfactual predicted progress & on-track trajectories (t+1..t+H) with ±1σ bands
        ax = axes[0, 1]
        for a_i in range(n_a):
            c = colors[a_i % len(colors)]
            mu_p = intero_mean[a_i, :, 0]
            sd_p = intero_std[a_i, :, 0]
            ax.plot(hs, mu_p, "o-", color=c, linewidth=1.8, label=f"{action_labels[a_i]} (G={efe_terms['total'][a_i]:.2f})")
            ax.fill_between(hs, mu_p - sd_p, mu_p + sd_p, color=c, alpha=0.14)
        ax.set_title("Counterfactual Progress Forecast (t+1..t+H, ±1σ)", fontsize=10)
        ax.set_xlabel("Imagination Horizon k")
        ax.set_ylabel("Predicted Progress (Intero[0])")
        ax.set_xticks(hs)
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.25)

        # Bottom-Left: EFE Decomposition across counterfactuals
        ax = axes[1, 0]
        x = np.arange(n_a)
        w = 0.22
        ax.bar(x - w, efe_terms["risk"], width=w, color="#d62728", label="Risk")
        ax.bar(x, efe_terms["ambiguity"], width=w, color="#ff7f0e", label="Ambiguity")
        ax.bar(x + w, -efe_terms["epistemic_ig"], width=w, color="#1f77b4", label="-Epistemic IG")
        ax.plot(x, efe_terms["total"], "ko--", linewidth=1.6, markersize=6, label="Total EFE (lower=better)")
        ax.set_xticks(x)
        ax.set_xticklabels(action_labels, fontsize=8, rotation=10)
        ax.set_title("Expected Free Energy (EFE) Breakdown", fontsize=10)
        ax.set_ylabel("EFE Contribution")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)

        # Bottom-Right: Multi-step Open-Loop Latent MSE (t+1..t+H) vs Actual Future (or On-Track forecast)
        ax = axes[1, 1]
        if multistep_lat_mse is not None and len(multistep_lat_mse) == n_h:
            ax.plot(hs, multistep_lat_mse, "s-", color="#9467bd", linewidth=2.2, markersize=6, label="Open-Loop Latent MSE")
            ax.set_title("Actual Open-Loop Multi-Step Rollout Error (t+1..t+H)", fontsize=10)
            ax.set_xlabel("Rollout Horizon k")
            ax.set_ylabel("Latent MSE ||z_hat(t+k) - z(t+k)||²")
            ax.set_xticks(hs)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
        else:
            for a_i in range(n_a):
                c = colors[a_i % len(colors)]
                ax.plot(hs, intero_mean[a_i, :, 2], "o-", color=c, linewidth=1.8, label=action_labels[a_i])
            ax.set_title("Counterfactual On-Track Forecast (t+1..t+H)", fontsize=10)
            ax.set_xlabel("Imagination Horizon k")
            ax.set_ylabel("Predicted On-Track (Intero[2])")
            ax.set_xticks(hs)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)

        if title:
            fig.suptitle(title, fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(str(path), dpi=130)
        plt.close(fig)
        return path
    except Exception as exc:
        print(f"  [counterfactual] Could not save EFE storyboard ({exc})", flush=True)
        return None


# --------------------------------------------------------------------------- #
# 5. Structured Metrics JSON & Multi-Panel Summary Plot
# --------------------------------------------------------------------------- #

def save_metrics_and_summary_plot(
    run_dir: Path,
    train_history: List[Dict[str, Any]],
    eval_history: List[Dict[str, Any]],
    *,
    title: str,
    noisy_tv_range: Tuple[int, int] = (0, 0),
    domain_shift_ep: int = 0,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Optional[Path]]:
    """Persist structured `metrics.json` and a multi-panel `summary.png` plot."""
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    payload = {
        "title": title,
        "meta": extra_meta or {},
        "train": train_history,
        "eval": eval_history,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    plot_path: Optional[Path] = None
    if not train_history:
        return metrics_path, None

    try:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        eps = [int(r["episode"]) for r in train_history]
        rets = [float(r["return"]) for r in train_history]
        avg10 = [float(r["avg10"]) for r in train_history]
        soma_mse = [float(r["soma_mse"]) for r in train_history]
        pg = [float(r["plasticity_gain"]) for r in train_history]
        delib = [float(r["deliberation"]) for r in train_history]
        has_rgb = "rgb_mse" in train_history[0]

        fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.2), sharex=True)

        def _shade(ax):
            if noisy_tv_range[0] > 0 and noisy_tv_range[1] >= noisy_tv_range[0]:
                ax.axvspan(noisy_tv_range[0], noisy_tv_range[1], color="#ff7f0e", alpha=0.14, label="Noisy-TV")
            if domain_shift_ep > 0:
                ax.axvline(domain_shift_ep, color="#9467bd", linestyle="--", linewidth=1.3, label="Domain Shift")

        ax = axes[0]
        _shade(ax)
        ax.plot(eps, rets, color="#1f77b4", alpha=0.35, linewidth=1.0, label="Train Return")
        ax.plot(eps, avg10, color="#1f77b4", linewidth=2.0, label="Train Avg10")
        ev_orig = [e for e in eval_history if e.get("domain", "ORIG") == "ORIG"]
        ev_dr = [e for e in eval_history if e.get("domain") == "DR"]
        if ev_orig:
            ax.plot(
                [e["episode"] for e in ev_orig],
                [e["mean_return"] for e in ev_orig],
                "o-", color="#2ca02c", linewidth=2.0, markersize=6, label="Eval Unseen (ORIG)",
            )
        if ev_dr:
            ax.plot(
                [e["episode"] for e in ev_dr],
                [e["mean_return"] for e in ev_dr],
                "s--", color="#d62728", linewidth=1.8, markersize=5, label="Eval Unseen (DR)",
            )
        ax.axhline(0.0, color="#888888", linewidth=0.8, linestyle=":")
        ax.set_ylabel("Return")
        ax.legend(loc="upper left", fontsize=8, ncol=3)
        ax.grid(alpha=0.25)

        ax = axes[1]
        _shade(ax)
        ax.plot(eps, soma_mse, color="#17becf", linewidth=1.8, label="SOMA Latent MSE")
        if has_rgb:
            ax.plot(eps, [float(r["rgb_mse"]) for r in train_history], color="#e377c2", linewidth=1.8, label="PBN RGB MSE")
        ax.set_ylabel("Pred MSE")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)

        ax = axes[2]
        _shade(ax)
        ax.plot(eps, pg, color="#2ca02c", linewidth=1.8, label="gHGF Plasticity Gain")
        ax.plot(eps, delib, color="#d62728", linewidth=1.4, linestyle="--", label="Deliberation Drive")
        ax.set_ylabel("gHGF Meta")
        ax.set_xlabel("Episode")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)

        fig.suptitle(title, fontsize=12, fontweight="bold")
        fig.tight_layout()
        plot_path = run_dir / "summary.png"
        fig.savefig(str(plot_path), dpi=130)
        plt.close(fig)
    except Exception as exc:
        print(f"  [plot] Could not save summary plot ({exc})", flush=True)
        plot_path = None

    return metrics_path, plot_path
