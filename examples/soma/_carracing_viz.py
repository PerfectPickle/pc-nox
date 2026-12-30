"""Shared live-preview, video, visual diagnostic, and metrics/plot helpers for SOMA CarRacing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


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
    # Warm red-yellow-white heatmap for prediction residual
    r = np.clip(err_norm * 2.0, 0.0, 1.0)
    g = np.clip(err_norm * 2.0 - 0.7, 0.0, 1.0)
    b = np.clip(err_norm * 2.0 - 1.4, 0.0, 1.0)
    err_rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    t_err = _resize_nn_uint8(err_rgb, tile_size)
    sep = np.full((tile_size, border, 3), 30, dtype=np.uint8)
    return np.concatenate([t_act, sep, t_prd, sep, t_err], axis=1)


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

    # 1. Centered spatial L2 energy (highlights salient road/curb/car structure)
    en = np.linalg.norm(pg_c, axis=-1)
    en = (en - en.min()) / max(float(en.max() - en.min()), 1e-6)
    en_rgb = (np.stack([en, np.clip(en * 1.4 - 0.2, 0.0, 1.0), 1.0 - 0.6 * en], axis=-1) * 255.0).astype(np.uint8)
    t_en = _resize_nn_uint8(en_rgb, tile_size)

    # 2. Per-frame top-3 SVD spatial PCA mapped to RGB (classic DINOv2/v3 patch visualization!)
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

        # Panel 1: Online Returns + Unseen Eval markers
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

        # Panel 2: World-Model Prediction MSE
        ax = axes[1]
        _shade(ax)
        ax.plot(eps, soma_mse, color="#17becf", linewidth=1.8, label="SOMA Latent MSE")
        if has_rgb:
            ax.plot(eps, [float(r["rgb_mse"]) for r in train_history], color="#e377c2", linewidth=1.8, label="PBN RGB MSE")
        ax.set_ylabel("Pred MSE")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)

        # Panel 3: gHGF Plasticity Gain & Deliberation Drive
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
