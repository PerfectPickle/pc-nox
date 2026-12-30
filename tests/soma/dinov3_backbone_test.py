"""Tests for pure-JAX frozen DINOv3 backbone and SOMA spatial-semantic projector."""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.models.soma.dinov3 import (
    DinoV3Backbone,
    DinoV3Config,
    DinoV3SpatialProjector,
    _StackedBlocks,
    compute_dinov3_rope_2d,
    load_dinov3_backbone,
    resolve_dinov3_checkpoint,
)
from pc_nox.models.soma.world_model import (
    SomaConfig,
    SomaModel,
    init_soma_runtime,
    plan_soma_continuous_efe,
    soma_online_step,
)


def _make_synthetic_dinov3(
    *,
    embed_dim: int = 32,
    depth: int = 2,
    num_heads: int = 4,
    patch_size: int = 16,
    n_storage: int = 2,
    compute_dtype: str = "float32",
    key=jr.PRNGKey(0),
) -> DinoV3Backbone:
    head_dim = embed_dim // num_heads
    mlp_dim = embed_dim * 2
    dt = jnp.bfloat16 if compute_dtype == "bfloat16" else jnp.float32
    keys = jr.split(key, 12)
    cfg = DinoV3Config(
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        head_dim=head_dim,
        mlp_dim=mlp_dim,
        patch_size=patch_size,
        n_storage_tokens=n_storage,
        compute_dtype=compute_dtype,
    )
    periods = jnp.geomspace(1.0, 20.0, head_dim // 4, dtype=jnp.float32)
    blocks = _StackedBlocks(
        norm1_w=jnp.ones((depth, embed_dim), dtype=dt),
        norm1_b=jnp.zeros((depth, embed_dim), dtype=dt),
        qkv_w=(jr.normal(keys[0], (depth, 3 * embed_dim, embed_dim)) * 0.05).astype(dt),
        qkv_b=jnp.zeros((depth, 3 * embed_dim), dtype=dt),
        proj_w=(jr.normal(keys[1], (depth, embed_dim, embed_dim)) * 0.05).astype(dt),
        proj_b=jnp.zeros((depth, embed_dim), dtype=dt),
        ls1_gamma=jnp.full((depth, embed_dim), 0.1, dtype=dt),
        norm2_w=jnp.ones((depth, embed_dim), dtype=dt),
        norm2_b=jnp.zeros((depth, embed_dim), dtype=dt),
        fc1_w=(jr.normal(keys[2], (depth, mlp_dim, embed_dim)) * 0.05).astype(dt),
        fc1_b=jnp.zeros((depth, mlp_dim), dtype=dt),
        fc2_w=(jr.normal(keys[3], (depth, embed_dim, mlp_dim)) * 0.05).astype(dt),
        fc2_b=jnp.zeros((depth, embed_dim), dtype=dt),
        ls2_gamma=jnp.full((depth, embed_dim), 0.1, dtype=dt),
    )
    return DinoV3Backbone(
        config=cfg,
        cls_token=(jr.normal(keys[4], (1, embed_dim)) * 0.02).astype(dt),
        storage_tokens=(jr.normal(keys[5], (n_storage, embed_dim)) * 0.02).astype(dt),
        patch_weight=(jr.normal(keys[6], (embed_dim, 3, patch_size, patch_size)) * 0.05).astype(dt),
        patch_bias=jnp.zeros((embed_dim,), dtype=dt),
        rope_periods=periods,
        blocks=blocks,
        norm_w=jnp.ones((embed_dim,), dtype=dt),
        norm_b=jnp.zeros((embed_dim,), dtype=dt),
    )


def test_dinov3_rope_2d_unit_norm_and_spatial_uniqueness():
    periods = jnp.geomspace(1.0, 50.0, 8, dtype=jnp.float32)  # head_dim = 32
    sin, cos = compute_dinov3_rope_2d(6, 6, periods)
    assert sin.shape == (36, 32)
    assert cos.shape == (36, 32)
    assert jnp.allclose(sin ** 2 + cos ** 2, 1.0, atol=1e-5)
    # Distinct grid locations must have distinct rotary angles
    assert float(jnp.max(jnp.abs(sin[0] - sin[-1]))) > 0.2


def test_synthetic_dinov3_forward_bf16_matches_fp32_and_soma_step():
    bb32 = _make_synthetic_dinov3(compute_dtype="float32", key=jr.PRNGKey(1))
    bb16 = _make_synthetic_dinov3(compute_dtype="bfloat16", key=jr.PRNGKey(1))
    img = jnp.zeros((3, 64, 64), dtype=jnp.float32).at[0, :, :32].set(0.9).at[2, :, 32:].set(0.7)
    img_flip = img[:, :, ::-1]

    enc = eqx.filter_jit(lambda m, x: m(x))
    f32 = enc(bb32, img)
    f16 = enc(bb16, img)
    f16_flip = enc(bb16, img_flip)

    assert f32.cls_token.shape == (32,)
    assert f32.patch_grid.shape == (4, 4, 32)
    assert f32.storage_tokens.shape == (2, 32)

    cos_cls = float(
        jnp.dot(f32.cls_token, f16.cls_token)
        / (jnp.linalg.norm(f32.cls_token) * jnp.linalg.norm(f16.cls_token) + 1e-8)
    )
    assert cos_cls > 0.995, f"bf16 diverged from fp32: cos={cos_cls}"

    proj = DinoV3SpatialProjector(32, cls_out_dim=8, patch_out_dim=4, grid_hw=(2, 2), center_patches=True)
    z0 = proj(f16)
    zf = proj(f16_flip)
    assert z0.shape == (24,)
    assert abs(float(jnp.sqrt(jnp.mean(z0 ** 2))) - 1.0) < 0.05
    # Spatially centered projection must distinguish left/right flipped image
    cos_flip = float(jnp.dot(z0, zf) / (jnp.linalg.norm(z0) * jnp.linalg.norm(zf) + 1e-8))
    assert cos_flip < 0.95

    # Clean end-to-end step into SomaModel + continuous CRN-MPPI
    scfg = SomaConfig(obs_dim=24, latent_dim=24, action_dim=2, intero_dim=2, num_modes=4, state_channels=8)
    soma = SomaModel(scfg, key=jr.PRNGKey(2))
    optim = optax.adamw(1e-3)
    rt = init_soma_runtime(soma, optim)
    soma, rt, _ = soma_online_step(soma, rt, z0, optim, action_prev=jnp.zeros((2,)), intero_t=jnp.zeros((2,)), key=jr.PRNGKey(3))
    soma, rt, metrics = soma_online_step(soma, rt, zf, optim, action_prev=jnp.array([0.2, 0.3]), intero_t=jnp.array([0.5, 1.0]), key=jr.PRNGKey(4))
    assert jnp.isfinite(metrics["pred_mse"])
    plan = plan_soma_continuous_efe(
        soma, rt.ssm_state, rt.prev_z, horizon=3, n_samples=8, n_iters=1,
        intero_preference=jnp.array([1.0, 1.0]), key=jr.PRNGKey(5),
    )
    assert plan.action.shape == (2,)
    assert jnp.all(jnp.isfinite(plan.action))


def test_dinov3_spatial_projector_patch_pca_fitting_and_shapes():
    """Verify `with_fitted_patch_pca` fits top-k spatial components with unit-RMS output."""
    rng = jr.PRNGKey(11)
    # Synthetic patch grids with 4 dominant low-rank spatial modes + small high-dim noise
    k1, k2, k3 = jr.split(rng, 3)
    basis = jr.normal(k1, (4, 32))
    coeffs = jr.normal(k2, (40, 6, 6, 4))
    pgs = jnp.einsum("nhwk,kd->nhwd", coeffs, basis) + 0.05 * jr.normal(k3, (40, 6, 6, 32))

    proj = DinoV3SpatialProjector(
        32, cls_out_dim=0, patch_out_dim=4, grid_hw=(4, 4), center_patches=True, per_cell_l2_norm=False
    )
    proj_pca = proj.with_fitted_patch_pca(pgs)
    assert proj_pca.out_dim == 64
    from pc_nox.models.soma.dinov3 import DinoV3Features

    f = DinoV3Features(cls_token=jnp.zeros((32,)), patch_grid=pgs[0], storage_tokens=jnp.zeros((2, 32)))
    z = proj_pca(f)
    assert z.shape == (64,)
    assert jnp.all(jnp.isfinite(z))
    assert abs(float(jnp.sqrt(jnp.mean(z ** 2))) - 1.0) < 0.05


def _find_local_vitb16() -> Path | None:
    for d in (Path("backbones"), Path(__file__).resolve().parents[2] / "backbones"):
        try:
            return resolve_dinov3_checkpoint("vitb16", (d,))
        except FileNotFoundError:
            continue
    return None


@pytest.mark.skipif(_find_local_vitb16() is None, reason="Local DINOv3 ViT-B/16 checkpoint not present")
def test_real_dinov3_vitb16_checkpoint_bf16_matches_fp32():
    ckpt = _find_local_vitb16()
    assert ckpt is not None
    bb32 = load_dinov3_backbone(ckpt, compute_dtype="float32")
    bb16 = load_dinov3_backbone(ckpt, compute_dtype="bfloat16")
    assert bb32.config.embed_dim == 768
    assert bb32.config.depth == 12
    assert bb32.config.num_heads == 12
    assert bb32.config.patch_size == 16

    img = jnp.zeros((3, 96, 96), dtype=jnp.float32).at[0, :, :48].set(0.9).at[2, :, 48:].set(0.8)
    enc = eqx.filter_jit(lambda m, x: m(x))
    f32 = enc(bb32, img)
    f16 = enc(bb16, img)
    cos_cls = float(
        jnp.dot(f32.cls_token, f16.cls_token)
        / (jnp.linalg.norm(f32.cls_token) * jnp.linalg.norm(f16.cls_token) + 1e-8)
    )
    cos_pat = float(
        jnp.dot(f32.patch_grid.ravel(), f16.patch_grid.ravel())
        / (jnp.linalg.norm(f32.patch_grid) * jnp.linalg.norm(f16.patch_grid) + 1e-8)
    )
    assert cos_cls > 0.999
    assert cos_pat > 0.998
