"""pbn_config_and_components_test.py

Unit tests for PBN configs, JSON round-tripping, all built-in registries
(norms, merge layers, memory cells, encoders, decoders, losses, encoder
regularisers), spec builders, and user extensibility via `@register_*`.
"""

from dataclasses import asdict
import json
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from pc_nox.models.pbn import (
    BlockBase,
    DECODER_REGISTRY,
    ENCODER_REGISTRY,
    ENC_REG_REGISTRY,
    LOSS_REGISTRY,
    MEMORY_REGISTRY,
    MERGE_REGISTRY,
    MemoryCellBase,
    MergeBase,
    NORM_REGISTRY,
    NormBase,
    PbnConfig,
    PbnLevelSpec,
    PredictiveBrainNetwork,
    build_decoder,
    build_encoder,
    build_memory,
    build_merge,
    build_norm,
    compute_encoder_reg,
    compute_pair_loss,
    memory_state_shape,
    register_decoder,
    register_encoder,
    register_encoder_reg,
    register_loss,
    register_memory,
    register_merge,
    register_norm,
)
from pc_nox.utils.pbn_specs import (
    PBN_VARIANTS,
    apply_pbn_variant,
    make_conv_pbn_config,
    make_mlp_pbn_config,
    make_vision_pbn_config,
    replace_level_specs,
)


# --------------------------------------------------------------------------- #
# Config validation & JSON round-trip
# --------------------------------------------------------------------------- #

class TestPbnConfig:
    def test_valid_config_hashable_and_json_roundtrip(self):
        cfg = make_vision_pbn_config("local_gradients", scale="tiny")
        assert isinstance(hash(cfg), int)
        payload = json.loads(json.dumps(asdict(cfg)))
        rebuilt = PbnConfig(**payload)
        assert rebuilt == cfg
        assert hash(rebuilt) == hash(cfg)
        assert rebuilt.n_levels == 5
        assert rebuilt.input_shape == (3, 16, 16)
        assert rebuilt.top_shape == (16,)

    def test_shape_mismatch_rejected(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            PbnConfig(
                level_specs=(
                    PbnLevelSpec("l0", 16, 8),
                    PbnLevelSpec("l1", 10, 4),
                )
            )

    def test_duplicate_names_and_bad_identifiers_rejected(self):
        with pytest.raises(ValueError, match="valid Python identifier"):
            PbnLevelSpec("0bad", 8, 4)
        with pytest.raises(ValueError, match="duplicate level names"):
            PbnConfig(level_specs=(PbnLevelSpec("dup", 8, 8), PbnLevelSpec("dup", 8, 4)))

    def test_invalid_hyperparameters_rejected(self):
        with pytest.raises(ValueError, match="dropout_rate"):
            PbnLevelSpec("l0", 8, 4, dropout_rate=1.0)
        with pytest.raises(ValueError, match="prior_loss_weight"):
            PbnLevelSpec("l0", 8, 4, prior_loss_weight=-0.1)
        with pytest.raises(ValueError, match="top_td_source"):
            PbnConfig(level_specs=(PbnLevelSpec("l0", 8, 4),), top_td_source="invalid")

    def test_spec_builders_and_transforms(self):
        cfg = make_mlp_pbn_config([12, 8, 4], variant="local_gradients", hidden_dims=[10])
        assert cfg.names == ("level_0", "level_1")
        assert cfg.spec("level_0").prior_loss == "mse"
        assert cfg.spec("level_1").prior_loss == "cpc"

        updated = replace_level_specs(cfg.level_specs, "level_1", prior_merge="gated")
        assert updated[1].prior_merge == "gated"
        assert updated[0].prior_merge is None

        for v in PBN_VARIANTS:
            v_cfg = apply_pbn_variant(cfg.level_specs, variant=v)
            assert v_cfg.n_levels == 2

        conv_cfg = make_conv_pbn_config(
            (3, 16, 16), [(8, 8, 8), (16, 4, 4), 12], variant="local_gradients_subtract"
        )
        assert conv_cfg.n_levels == 3
        assert conv_cfg.prior_merge == "subtract"


# --------------------------------------------------------------------------- #
# Normalisation layers
# --------------------------------------------------------------------------- #

class TestNorms:
    @pytest.mark.parametrize("norm_name", sorted(NORM_REGISTRY))
    @pytest.mark.parametrize("shape", [(16,), (8, 4, 4)])
    def test_all_norms_unbatched_and_batched(self, norm_name, shape):
        norm = build_norm(norm_name, shape)
        x = jr.normal(jr.PRNGKey(0), shape) * 3.0 + 2.0
        y = norm(x, batch_axis_name=None)
        assert y.shape == shape
        assert jnp.all(jnp.isfinite(y))

        xb = jr.normal(jr.PRNGKey(1), (6, *shape)) * 3.0 + 2.0
        yb = jax.vmap(lambda z: norm(z, batch_axis_name="batch"), axis_name="batch")(xb)
        assert yb.shape == (6, *shape)
        assert jnp.all(jnp.isfinite(yb))

    def test_batch_norm_normalises_across_batch(self):
        norm = build_norm("batch", (8,))
        xb = jr.normal(jr.PRNGKey(42), (32, 8)) * 5.0 + 10.0
        yb = jax.vmap(lambda z: norm(z, batch_axis_name="batch"), axis_name="batch")(xb)
        assert jnp.allclose(jnp.mean(yb, axis=0), 0.0, atol=1e-5)
        assert jnp.allclose(jnp.var(yb, axis=0), 1.0, atol=1e-4)


# --------------------------------------------------------------------------- #
# Merge layers
# --------------------------------------------------------------------------- #

class TestMerges:
    @pytest.mark.parametrize("merge_name", sorted(MERGE_REGISTRY))
    @pytest.mark.parametrize("shape", [(12,), (6, 4, 4)])
    def test_all_merges_preserve_shape(self, merge_name, shape):
        merge = build_merge(merge_name, shape, key=jr.PRNGKey(0))
        a = jr.normal(jr.PRNGKey(1), shape)
        b = jr.normal(jr.PRNGKey(2), shape)
        out = merge(a, b)
        assert out.shape == shape
        assert jnp.all(jnp.isfinite(out))

    def test_canonical_merge_identities(self):
        a = jnp.array([1.0, 2.0, 3.0])
        b = jnp.array([0.5, -1.0, 4.0])
        k = jr.PRNGKey(0)
        assert jnp.allclose(build_merge("pass_through", (3,), key=k)(a, b), a)
        assert jnp.allclose(build_merge("subtract", (3,), key=k)(a, b), a - b)
        assert jnp.allclose(build_merge("add", (3,), key=k)(a, b), a + b)

        pw = build_merge("precision_weighted", (3,), key=k, options={"mode": "weighted_residual"})
        out = pw(a, b)
        assert out.shape == (3,)
        assert jnp.all(jnp.isfinite(out))


# --------------------------------------------------------------------------- #
# Memory cells
# --------------------------------------------------------------------------- #

class TestMemoryCells:
    @pytest.mark.parametrize("mem_name", sorted(MEMORY_REGISTRY))
    @pytest.mark.parametrize("shape", [(12,), (8, 4, 4)])
    def test_all_memories_and_state_shapes(self, mem_name, shape):
        opts = {"mem_dim": 6}
        cell = build_memory(mem_name, shape, key=jr.PRNGKey(0), options=opts)
        h_shape = memory_state_shape(mem_name, shape, options=opts)
        h0 = jnp.zeros(h_shape, dtype=jnp.float32)
        x = jr.normal(jr.PRNGKey(1), shape)
        out, h1 = cell(x, h0)
        assert out.shape == shape
        assert h1.shape == h_shape
        assert jnp.all(jnp.isfinite(out))
        assert jnp.all(jnp.isfinite(h1))

    def test_cgc_state_updates_over_time(self):
        cell = build_memory("cgc", (10,), key=jr.PRNGKey(0), options={"mem_dim": 4})
        h0 = jnp.zeros((4,))
        x = jnp.ones((10,))
        out1, h1 = cell(x, h0)
        out2, h2 = cell(x, h1)
        assert not jnp.allclose(h1, h0)
        assert not jnp.allclose(h2, h1)
        assert not jnp.allclose(out2, out1)


# --------------------------------------------------------------------------- #
# Encoders & Decoders
# --------------------------------------------------------------------------- #

class TestEncodersAndDecoders:
    @pytest.mark.parametrize(
        "enc_kind,dec_kind,in_shape,out_shape",
        [
            ("linear", "linear", (12,), (6,)),
            ("mlp", "mlp", (12,), (6,)),
            ("fc", "fc", (3, 4, 4), (8,)),
            ("conv_res", "conv_transpose", (3, 16, 16), (8, 4, 4)),
            ("conv_res", "conv_transpose", (8, 4, 4), (16, 4, 4)),
            ("conv_res", "conv_transpose", (16, 4, 4), (12,)),
            ("conv_simple", "conv_upsample", (3, 12, 12), (8, 6, 6)),
            ("conv_simple", "conv_upsample", (8, 6, 6), (10,)),
        ],
    )
    def test_encoder_decoder_pairs_and_mc_dropout(self, enc_kind, dec_kind, in_shape, out_shape):
        enc = build_encoder(
            enc_kind, in_shape, out_shape,
            act_fn_name="gelu", norm_name="layer", dropout_rate=0.25,
            options={"num_blocks": 1} if enc_kind == "conv_res" else {},
            key=jr.PRNGKey(0),
        )
        dec = build_decoder(
            dec_kind, out_shape, in_shape,
            act_fn_name="gelu", norm_name="layer", dropout_rate=0.25,
            key=jr.PRNGKey(1),
        )
        x = jr.normal(jr.PRNGKey(2), in_shape)
        z_det1 = enc(x, key=jr.PRNGKey(10), inference=True)
        z_det2 = enc(x, key=jr.PRNGKey(11), inference=True)
        assert z_det1.shape == out_shape
        assert jnp.allclose(z_det1, z_det2)

        x_hat = dec(z_det1, key=jr.PRNGKey(12), inference=True)
        assert x_hat.shape == in_shape
        assert jnp.all(jnp.isfinite(x_hat))


# --------------------------------------------------------------------------- #
# Losses & Encoder Regularisers
# --------------------------------------------------------------------------- #

class TestLossesAndRegularisers:
    @pytest.mark.parametrize("loss_name", sorted(LOSS_REGISTRY))
    def test_all_pair_losses_finite(self, loss_name):
        pred = jr.normal(jr.PRNGKey(0), (4, 5, 8))
        target = jr.normal(jr.PRNGKey(1), (4, 5, 8))
        val = compute_pair_loss(loss_name, pred, target)
        assert val.shape == ()
        assert jnp.isfinite(val)

    @pytest.mark.parametrize("negatives", ["batch_and_time", "batch", "time"])
    @pytest.mark.parametrize("similarity", ["cosine", "scaled_dot", "dot"])
    def test_cpc_prefers_aligned_pairs(self, negatives, similarity):
        z = jr.normal(jr.PRNGKey(0), (6, 5, 16))
        z_shuffled = jnp.roll(z, shift=1, axis=0)
        z_shuffled = jnp.roll(z_shuffled, shift=1, axis=1)
        opts = {"temperature": 0.2, "similarity": similarity, "negatives": negatives, "symmetric": True}
        loss_aligned = compute_pair_loss("cpc", z, z, opts)
        loss_mismatched = compute_pair_loss("cpc", z, z_shuffled, opts)
        assert float(loss_aligned) < float(loss_mismatched)

    def test_cpc_constant_equals_log_n(self):
        # When all vectors are identical, cosine similarity is 1 everywhere -> InfoNCE = log(B*T).
        z = jnp.ones((4, 3, 8))
        val = compute_pair_loss("cpc", z, z, {"temperature": 0.1, "similarity": "cosine", "negatives": "batch_and_time"})
        assert jnp.allclose(val, math.log(12), atol=1e-5)

    @pytest.mark.parametrize("reg_name", sorted(ENC_REG_REGISTRY))
    def test_all_encoder_regularisers_finite(self, reg_name):
        z = jr.normal(jr.PRNGKey(0), (4, 5, 8))
        val = compute_encoder_reg(reg_name, z)
        assert val.shape == ()
        assert jnp.isfinite(val)


# --------------------------------------------------------------------------- #
# Extensibility: custom registered components plug into PredictiveBrainNetwork
# --------------------------------------------------------------------------- #

class TestExtensibility:
    def test_custom_registered_components_end_to_end(self):
        class CustomNorm(NormBase):
            def __call__(self, x, *, batch_axis_name=None):
                return x

        class CustomMerge(MergeBase):
            scale: float = eqx.field(static=True)
            def __init__(self, scale=0.5):
                self.scale = scale
            def __call__(self, primary, secondary, *, key=None, inference=False):
                return primary + self.scale * secondary

        class CustomMemory(MemoryCellBase):
            decay: float = eqx.field(static=True)
            def __init__(self, decay=0.9):
                self.decay = decay
            def __call__(self, x, h_prev, *, key=None, inference=False):
                h_next = self.decay * h_prev + (1.0 - self.decay) * x
                return x + 0.1 * h_next, h_next

        class CustomBlock(BlockBase):
            lin: eqx.nn.Linear
            def __init__(self, in_d, out_d, key):
                self.lin = eqx.nn.Linear(in_d, out_d, key=key)
            def __call__(self, x, *, key=None, inference=False, batch_axis_name=None):
                return jnp.tanh(self.lin(x))

        tag = "_test_custom_pbn_ext"
        try:
            register_norm(tag)(lambda shape: CustomNorm())
            register_merge(tag)(lambda shape, key, opts: CustomMerge(opts.get("scale", 0.5)))
            register_memory(tag, state_shape=lambda shp, opts: shp)(
                lambda shp, key, opts: CustomMemory(opts.get("decay", 0.9))
            )
            register_encoder(tag)(lambda ctx: CustomBlock(ctx.in_shape[0], ctx.out_shape[0], ctx.key))
            register_decoder(tag)(lambda ctx: CustomBlock(ctx.in_shape[0], ctx.out_shape[0], ctx.key))
            register_loss(tag)(lambda pred, target, **opts: jnp.mean((pred - target) ** 4))
            register_encoder_reg(tag)(lambda z, **opts: jnp.mean(jnp.abs(z)))

            cfg = PbnConfig(
                level_specs=(
                    PbnLevelSpec(
                        "custom_0", 8, 4,
                        encoder_kind=tag, decoder_kind=tag,
                        memory_kind=tag, prior_merge=tag, posterior_merge=tag,
                        prior_loss=tag, encoder_reg=tag, encoder_reg_weight=0.01,
                    ),
                ),
                norm=tag,
            )
            model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
            x_seq = jr.normal(jr.PRNGKey(1), (4, 8))
            state, outs = model.forward_sequence(x_seq, key=jr.PRNGKey(2))
            loss, metrics = model.compute_losses(outs)
            assert state.memories[0].shape == (4,)
            assert jnp.isfinite(loss)
            assert float(metrics["custom_0/enc_reg"]) > 0.0
        finally:
            for reg in (
                NORM_REGISTRY, MERGE_REGISTRY, MEMORY_REGISTRY,
                ENCODER_REGISTRY, DECODER_REGISTRY, LOSS_REGISTRY, ENC_REG_REGISTRY,
            ):
                reg.pop(tag, None)
