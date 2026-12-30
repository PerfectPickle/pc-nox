r"""dinov3.py — Pure-JAX / Equinox Frozen DINOv3 Vision Backbone for SOMA.

Loads official Meta `facebookresearch/dinov3` PyTorch `.pth` checkpoints
(e.g. `dinov3_vitb16_pretrain_lvd1689m-*.pth`, `dinov3_vitl16_pretrain_lvd1689m-*.pth`)
directly into a static, `jit`-compiled, `jax.lax.scan`-rolled Equinox module
with zero PyTorch CUDA usage or CPU–GPU transfer overhead during online execution.

Architectural details matched verbatim to official DINOv3:
  * Patch embedding conv `(patch_size=16, stride=16)` with ImageNet mean/std normalization
  * Prepended `[CLS]` token + `n_storage_tokens` (register/storage tokens)
  * 2D axial Rotary Position Embeddings (`RopePositionEmbedding`) using the
    checkpoint's `rope_embed.periods` buffer and half-pixel-centered normalized
    coordinates in `[-1, +1]`, applied strictly to spatial patch tokens
  * Pre-norm Transformer blocks with LayerScale (`ls1.gamma`, `ls2.gamma`),
    `qkv.bias * qkv.bias_mask` masked-K bias, fp32 softmax attention, and GELU MLP
  * Final LayerNorm producing both `cls_token (D,)` and dense spatial
    `patch_grid (H_p, W_p, D)`

Also provides `DinoV3SpatialProjector`: a zero-drift, Johnson-Lindenstrauss
semi-orthogonal spatial-semantic projector mapping L2-normalized
`[cls_token, pooled_spatial_grid]` into a compact latent vector suitable for
online $B=1, T=1$ `SomaModel` world modeling & Active Inference.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoV3Config(NamedTuple):
    """Static architecture metadata inferred from a DINOv3 checkpoint."""

    embed_dim: int
    depth: int
    num_heads: int
    head_dim: int
    mlp_dim: int
    patch_size: int
    n_storage_tokens: int
    norm_eps: float = 1e-5
    compute_dtype: str = "bfloat16"


class DinoV3Features(NamedTuple):
    """Structured output of a single-frame DINOv3 forward pass."""

    cls_token: Array       # (D,) float32
    patch_grid: Array      # (H_p, W_p, D) float32
    storage_tokens: Array  # (S, D) float32


class _StackedBlocks(eqx.Module):
    """All `depth` DINOv3 Transformer blocks stacked along axis 0 for `lax.scan`."""

    norm1_w: Array       # (L, D)
    norm1_b: Array       # (L, D)
    qkv_w: Array         # (L, 3D, D)
    qkv_b: Array         # (L, 3D)
    proj_w: Array        # (L, D, D)
    proj_b: Array        # (L, D)
    ls1_gamma: Array     # (L, D)
    norm2_w: Array       # (L, D)
    norm2_b: Array       # (L, D)
    fc1_w: Array         # (L, M, D)
    fc1_b: Array         # (L, M)
    fc2_w: Array         # (L, D, M)
    fc2_b: Array         # (L, D)
    ls2_gamma: Array     # (L, D)


def _layer_norm_fp32(x: Array, weight: Array, bias: Array, eps: float) -> Array:
    """Numerically stable fp32 LayerNorm casting back to `x.dtype`."""
    x32 = x.astype(jnp.float32)
    mean = jnp.mean(x32, axis=-1, keepdims=True)
    var = jnp.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    y = (x32 - mean) * jax.lax.rsqrt(var + float(eps))
    y = y * weight.astype(jnp.float32) + bias.astype(jnp.float32)
    return y.astype(x.dtype)


def _rotate_half(x: Array) -> Array:
    """Official DINOv3 half-rotation: `[x0, x1] -> [-x1, x0]`."""
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def compute_dinov3_rope_2d(
    h_patches: int,
    w_patches: int,
    periods: Array,
) -> Tuple[Array, Array]:
    """Compute official DINOv3 2D axial RoPE `(sin, cos)` of shape `(HW, head_dim)`."""
    hp = int(h_patches)
    wp = int(w_patches)
    coords_h = (jnp.arange(hp, dtype=jnp.float32) + 0.5) / float(hp) * 2.0 - 1.0
    coords_w = (jnp.arange(wp, dtype=jnp.float32) + 0.5) / float(wp) * 2.0 - 1.0
    gh, gw = jnp.meshgrid(coords_h, coords_w, indexing="ij")
    coords = jnp.stack([gh, gw], axis=-1).reshape((hp * wp, 2))  # (HW, 2)
    per = periods.astype(jnp.float32)  # (head_dim // 4,)
    angles = (2.0 * math.pi) * coords[:, :, None] / per[None, None, :]  # (HW, 2, head_dim // 4)
    angles = angles.reshape((hp * wp, -1))  # (HW, head_dim // 2)
    angles = jnp.concatenate([angles, angles], axis=-1)  # (HW, head_dim)
    return jnp.sin(angles), jnp.cos(angles)


class DinoV3Backbone(eqx.Module):
    """Pure-JAX frozen DINOv3 Vision Transformer (`ViT-B/16`, `ViT-L/16`, etc.).

    Accepts a single RGB image of shape `(3, H, W)` in `[0, 1]` where `H` and `W`
    are multiples of `patch_size` (16), and returns `(cls_token, patch_grid, storage_tokens)`.
    """

    config: DinoV3Config = eqx.field(static=True)
    cls_token: Array        # (1, D)
    storage_tokens: Array   # (S, D)
    patch_weight: Array     # (D, 3, P, P)
    patch_bias: Array       # (D,)
    rope_periods: Array     # (head_dim // 4,) float32
    blocks: _StackedBlocks
    norm_w: Array           # (D,)
    norm_b: Array           # (D,)

    def _compute_dtype(self):
        if self.config.compute_dtype == "bfloat16":
            return jnp.bfloat16
        if self.config.compute_dtype == "float16":
            return jnp.float16
        return jnp.float32

    def __call__(
        self,
        rgb_chw_01: Array,
        *,
        already_normalized: bool = False,
    ) -> DinoV3Features:
        """Encode a single `(3, H, W)` RGB frame into DINOv3 CLS + spatial patch tokens."""
        cfg = self.config
        dtype = self._compute_dtype()
        x = jnp.asarray(rgb_chw_01, dtype=jnp.float32)
        if x.ndim != 3 or x.shape[0] != 3:
            raise ValueError(f"Expected RGB image of shape (3, H, W), got {x.shape}")
        h_in, w_in = int(x.shape[1]), int(x.shape[2])
        p = int(cfg.patch_size)
        if h_in % p != 0 or w_in % p != 0:
            raise ValueError(f"Image size {(h_in, w_in)} must be divisible by patch_size={p}")
        h_p, w_p = h_in // p, w_in // p

        if not already_normalized:
            mean = jnp.asarray(IMAGENET_MEAN, dtype=jnp.float32)[:, None, None]
            std = jnp.asarray(IMAGENET_STD, dtype=jnp.float32)[:, None, None]
            x = (x - mean) / std

        # Exact patch embedding via reshape + GEMM (equivalent to VALID stride-P conv,
        # avoiding cuDNN bf16 conv bugs on newer GPUs while staying fully fused in XLA).
        # x: (3, H_p*P, W_p*P) -> (H_p, W_p, 3, P, P) -> (H_p*W_p, 3*P*P)
        x_p = x.reshape((3, h_p, p, w_p, p))
        x_p = jnp.transpose(x_p, (1, 3, 0, 2, 4)).reshape((h_p * w_p, 3 * p * p))
        w_p_mat = self.patch_weight.reshape((cfg.embed_dim, 3 * p * p))
        patches = jnp.matmul(x_p.astype(dtype), w_p_mat.astype(dtype).T) + self.patch_bias.astype(dtype)

        tokens = jnp.concatenate(
            [
                self.cls_token.astype(dtype),
                self.storage_tokens.astype(dtype),
                patches,
            ],
            axis=0,
        )  # (1 + S + HW, D)

        sin, cos = compute_dinov3_rope_2d(h_p, w_p, self.rope_periods)
        sin_c = sin.astype(dtype)[:, None, :]  # (HW, 1, head_dim)
        cos_c = cos.astype(dtype)[:, None, :]  # (HW, 1, head_dim)

        prefix = 1 + int(cfg.n_storage_tokens)
        n_heads = int(cfg.num_heads)
        head_dim = int(cfg.head_dim)
        scale = jnp.asarray(1.0 / math.sqrt(float(head_dim)), dtype=jnp.float32)
        eps = float(cfg.norm_eps)

        def _block_step(tok: Array, blk: _StackedBlocks) -> Tuple[Array, None]:
            # 1. Pre-norm Self-Attention with 2D axial RoPE on patch tokens
            h = _layer_norm_fp32(tok, blk.norm1_w, blk.norm1_b, eps)
            qkv = jnp.matmul(h, blk.qkv_w.T) + blk.qkv_b  # (N, 3D)
            q, k, v = jnp.split(qkv, 3, axis=-1)
            q = q.reshape((-1, n_heads, head_dim))
            k = k.reshape((-1, n_heads, head_dim))
            v = v.reshape((-1, n_heads, head_dim))

            q_pre, q_pat = q[:prefix], q[prefix:]
            k_pre, k_pat = k[:prefix], k[prefix:]
            q_pat = q_pat * cos_c + _rotate_half(q_pat) * sin_c
            k_pat = k_pat * cos_c + _rotate_half(k_pat) * sin_c
            q = jnp.concatenate([q_pre, q_pat], axis=0)
            k = jnp.concatenate([k_pre, k_pat], axis=0)

            # Attention logits in fp32 for full precision stability
            attn_logits = jnp.einsum("nhd,mhd->hnm", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
            attn_weights = jax.nn.softmax(attn_logits, axis=-1).astype(dtype)
            attn_out = jnp.einsum("hnm,mhd->nhd", attn_weights, v).reshape((-1, cfg.embed_dim))
            attn_out = jnp.matmul(attn_out, blk.proj_w.T) + blk.proj_b
            tok = tok + attn_out * blk.ls1_gamma

            # 2. Pre-norm GELU MLP with LayerScale
            h2 = _layer_norm_fp32(tok, blk.norm2_w, blk.norm2_b, eps)
            mlp_h = jax.nn.gelu(jnp.matmul(h2, blk.fc1_w.T) + blk.fc1_b, approximate=False)
            mlp_out = jnp.matmul(mlp_h, blk.fc2_w.T) + blk.fc2_b
            tok = tok + mlp_out * blk.ls2_gamma
            return tok, None

        tokens_out, _ = jax.lax.scan(_block_step, tokens, self.blocks)
        tokens_norm = _layer_norm_fp32(tokens_out, self.norm_w, self.norm_b, eps).astype(jnp.float32)

        cls_out = tokens_norm[0]
        stor_out = tokens_norm[1:prefix]
        patch_out = tokens_norm[prefix:].reshape((h_p, w_p, cfg.embed_dim))
        return DinoV3Features(cls_token=cls_out, patch_grid=patch_out, storage_tokens=stor_out)


def resolve_dinov3_checkpoint(
    spec: Union[str, Path],
    search_dirs: Tuple[Union[str, Path], ...] = ("backbones",),
) -> Path:
    """Resolve a backbone alias (`'vitb16'`, `'vitl16'`) or explicit `.pth` path."""
    p = Path(spec)
    if p.is_file():
        return p
    key = str(spec).lower().replace("-", "").replace("_", "")
    alias_tokens = {
        "vitb16": "dinov3_vitb16",
        "vitb": "dinov3_vitb16",
        "base": "dinov3_vitb16",
        "vitl16": "dinov3_vitl16",
        "vitl": "dinov3_vitl16",
        "large": "dinov3_vitl16",
    }
    needle = alias_tokens.get(key, str(spec))
    for d in search_dirs:
        dp = Path(d)
        if not dp.is_dir():
            continue
        matches = sorted(dp.glob(f"*{needle}*.pth"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not find DINOv3 checkpoint matching {spec!r} in {[str(d) for d in search_dirs]}"
    )


def load_dinov3_backbone(
    checkpoint_path: Union[str, Path],
    *,
    compute_dtype: str = "bfloat16",
    norm_eps: float = 1e-5,
) -> DinoV3Backbone:
    """Load an official DINOv3 `.pth` state dict into a pure-JAX `DinoV3Backbone`.

    PyTorch is used only on CPU to deserialize the `.pth` archive into NumPy arrays;
    all model weights live strictly on JAX's device with zero PyTorch GPU allocation.
    """
    import torch

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"DINOv3 checkpoint not found: {path}")

    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]

    def _np(k: str) -> np.ndarray:
        return sd[k].detach().float().cpu().numpy()

    cls_tok = _np("cls_token")[0]           # (1, D)
    stor_tok = _np("storage_tokens")[0]     # (S, D)
    patch_w = _np("patch_embed.proj.weight")  # (D, 3, P, P)
    patch_b = _np("patch_embed.proj.bias")    # (D,)
    periods = _np("rope_embed.periods")       # (head_dim // 4,)

    embed_dim = int(cls_tok.shape[-1])
    n_storage = int(stor_tok.shape[0])
    patch_size = int(patch_w.shape[-1])
    head_dim = int(periods.shape[0]) * 4
    if embed_dim % head_dim != 0:
        raise ValueError(f"embed_dim={embed_dim} not divisible by inferred head_dim={head_dim}")
    num_heads = embed_dim // head_dim
    depth = max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")) + 1
    mlp_dim = int(sd["blocks.0.mlp.fc1.weight"].shape[0])

    if compute_dtype == "bfloat16":
        dt = jnp.bfloat16
    elif compute_dtype == "float16":
        dt = jnp.float16
    else:
        dt = jnp.float32

    def _stack(suffix: str, mask_suffix: Optional[str] = None) -> Array:
        arrs = []
        for i in range(depth):
            v = _np(f"blocks.{i}.{suffix}")
            if mask_suffix is not None and f"blocks.{i}.{mask_suffix}" in sd:
                v = v * _np(f"blocks.{i}.{mask_suffix}")
            arrs.append(v)
        return jnp.asarray(np.stack(arrs, axis=0), dtype=dt)

    blocks = _StackedBlocks(
        norm1_w=_stack("norm1.weight"),
        norm1_b=_stack("norm1.bias"),
        qkv_w=_stack("attn.qkv.weight"),
        qkv_b=_stack("attn.qkv.bias", mask_suffix="attn.qkv.bias_mask"),
        proj_w=_stack("attn.proj.weight"),
        proj_b=_stack("attn.proj.bias"),
        ls1_gamma=_stack("ls1.gamma"),
        norm2_w=_stack("norm2.weight"),
        norm2_b=_stack("norm2.bias"),
        fc1_w=_stack("mlp.fc1.weight"),
        fc1_b=_stack("mlp.fc1.bias"),
        fc2_w=_stack("mlp.fc2.weight"),
        fc2_b=_stack("mlp.fc2.bias"),
        ls2_gamma=_stack("ls2.gamma"),
    )

    cfg = DinoV3Config(
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        head_dim=head_dim,
        mlp_dim=mlp_dim,
        patch_size=patch_size,
        n_storage_tokens=n_storage,
        norm_eps=float(norm_eps),
        compute_dtype=str(compute_dtype),
    )

    model = DinoV3Backbone(
        config=cfg,
        cls_token=jnp.asarray(cls_tok, dtype=dt),
        storage_tokens=jnp.asarray(stor_tok, dtype=dt),
        patch_weight=jnp.asarray(patch_w, dtype=dt),
        patch_bias=jnp.asarray(patch_b, dtype=dt),
        rope_periods=jnp.asarray(periods, dtype=jnp.float32),
        blocks=blocks,
        norm_w=jnp.asarray(_np("norm.weight"), dtype=dt),
        norm_b=jnp.asarray(_np("norm.bias"), dtype=dt),
    )
    del sd
    return model


def _orthogonal_projection(in_dim: int, out_dim: int, key: PRNGKeyArray) -> Array:
    """Create a column-orthonormal Johnson-Lindenstrauss matrix `(in_dim, out_dim)`."""
    mat = jr.normal(key, (int(in_dim), int(out_dim)), dtype=jnp.float32)
    q, _ = jnp.linalg.qr(mat, mode="reduced")
    # Scale so expected squared norm matches unit variance per output channel
    return q * math.sqrt(float(in_dim) / float(max(out_dim, 1)))


class DinoV3SpatialProjector(eqx.Module):
    """Zero-drift, distance-preserving spatial-semantic projector for SOMA.

    Compresses DINOv3's `(cls_token, patch_grid)` into a compact RMS-normalized
    vector `[proj(cls), proj(pooled_grid[r, c]) for r, c]` that preserves BOTH:
      * Global domain-invariant semantics (`cls_token`, when `cls_out_dim > 0`), AND
      * Explicit spatial contrast (`grid_hw`, e.g. 4×4 or 2×3) critical for
        directional control (steering, navigation, manipulation).

    Supports both zero-shot Johnson-Lindenstrauss random orthogonal projections
    and unsupervised top-k Patch-PCA bases (`with_fitted_patch_pca`) fitted once
    online from a short warmup stream to eliminate high-frequency stride-16
    patch aliasing while preserving >0.98 color-shift invariance.
    """

    proj_cls: Array                      # (D, cls_out_dim)
    proj_patch: Array                    # (D, patch_out_dim)
    patch_mean: Array                    # (D,)
    cls_mean: Array                      # (D,)
    grid_hw: Tuple[int, int] = eqx.field(static=True)
    cls_out_dim: int = eqx.field(static=True)
    patch_out_dim: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    center_patches: bool = eqx.field(static=True)
    per_cell_l2_norm: bool = eqx.field(static=True)

    def __init__(
        self,
        embed_dim: int,
        *,
        cls_out_dim: int = 16,
        patch_out_dim: int = 8,
        grid_hw: Tuple[int, int] = (2, 3),
        center_patches: bool = True,
        per_cell_l2_norm: bool = True,
        key: PRNGKeyArray = jr.PRNGKey(0),
    ):
        k1, k2 = jr.split(key, 2)
        d = int(embed_dim)
        c_out = int(cls_out_dim)
        p_out = int(patch_out_dim)
        self.proj_cls = (
            _orthogonal_projection(d, c_out, k1)
            if c_out > 0
            else jnp.zeros((d, 0), dtype=jnp.float32)
        )
        self.proj_patch = _orthogonal_projection(d, p_out, k2)
        self.patch_mean = jnp.zeros((d,), dtype=jnp.float32)
        self.cls_mean = jnp.zeros((d,), dtype=jnp.float32)
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.cls_out_dim = c_out
        self.patch_out_dim = p_out
        self.out_dim = c_out + int(grid_hw[0]) * int(grid_hw[1]) * p_out
        self.center_patches = bool(center_patches)
        self.per_cell_l2_norm = bool(per_cell_l2_norm)

    def with_fitted_patch_pca(
        self,
        patch_grids_nhwd: np.ndarray,
        cls_tokens_nd: Optional[np.ndarray] = None,
    ) -> "DinoV3SpatialProjector":
        """Return a new frozen projector whose basis is the exact top-k PCA of `patch_grids_nhwd`."""
        pg = np.asarray(patch_grids_nhwd, dtype=np.float32)
        if self.center_patches:
            pg = pg - pg.mean(axis=(1, 2), keepdims=True)
        flat = pg.reshape(-1, pg.shape[-1])
        mu_p = flat.mean(axis=0)
        xc = flat - mu_p
        cov_p = (xc.T @ xc) / max(len(xc), 1)
        _, evecs_p = np.linalg.eigh(cov_p)
        q_p = evecs_p[:, -self.patch_out_dim :][:, ::-1].astype(np.float32)

        mu_c = np.asarray(self.cls_mean, dtype=np.float32)
        q_c = np.asarray(self.proj_cls, dtype=np.float32)
        if self.cls_out_dim > 0 and cls_tokens_nd is not None:
            ct = np.asarray(cls_tokens_nd, dtype=np.float32)
            mu_c = ct.mean(axis=0)
            cc = ct - mu_c
            cov_c = (cc.T @ cc) / max(len(cc), 1)
            _, evecs_c = np.linalg.eigh(cov_c)
            q_c = evecs_c[:, -self.cls_out_dim :][:, ::-1].astype(np.float32)

        return eqx.tree_at(
            lambda m: (m.proj_patch, m.patch_mean, m.proj_cls, m.cls_mean),
            self,
            (
                jnp.asarray(q_p, dtype=jnp.float32),
                jnp.asarray(mu_p, dtype=jnp.float32),
                jnp.asarray(q_c, dtype=jnp.float32),
                jnp.asarray(mu_c, dtype=jnp.float32),
            ),
        )

    def __call__(self, feats: DinoV3Features) -> Array:
        """Project `DinoV3Features` -> compact RMS-normalized `(out_dim,)` float32 latent."""
        gh, gw = self.grid_hw
        pg = feats.patch_grid
        if self.center_patches:
            pg = pg - jnp.mean(pg, axis=(0, 1), keepdims=True)
        pg = pg - self.patch_mean[None, None, :]

        # Project patch embeddings first when per_cell_l2_norm=False (faster & cleaner bilinear resize!)
        if not self.per_cell_l2_norm:
            p_proj = jnp.matmul(pg, self.proj_patch)  # (H_p, W_p, patch_out_dim)
            hp, wp, c = p_proj.shape
            if hp == gh and wp == gw:
                pooled = p_proj
            elif hp % gh == 0 and wp % gw == 0:
                pooled = p_proj.reshape((gh, hp // gh, gw, wp // gw, c)).mean(axis=(1, 3))
            else:
                pooled = jax.image.resize(p_proj, (gh, gw, c), method="bilinear")
            z_pat = pooled.reshape((-1,))
        else:
            hp, wp, d = pg.shape
            if hp % gh == 0 and wp % gw == 0:
                pooled = pg.reshape((gh, hp // gh, gw, wp // gw, d)).mean(axis=(1, 3))
            else:
                pooled = jax.image.resize(pg, (gh, gw, d), method="bilinear")
            pooled_flat = pooled.reshape((gh * gw, d))
            pooled_n = pooled_flat / jnp.maximum(jnp.linalg.norm(pooled_flat, axis=-1, keepdims=True), 1e-6)
            z_pat = (pooled_n @ self.proj_patch).reshape((-1,))

        if self.cls_out_dim > 0:
            cls = feats.cls_token - self.cls_mean
            if self.per_cell_l2_norm:
                cls = cls / jnp.maximum(jnp.linalg.norm(cls), 1e-6)
            z_cls = cls @ self.proj_cls
            z = jnp.concatenate([z_cls, z_pat], axis=0)
        else:
            z = z_pat

        rms = jnp.sqrt(jnp.mean(z * z) + 1e-4)
        return z / rms
