"""pbn_spatial_precision_and_attention_test.py

Rigorous GPU tests for Branch 2:
  1. `SpatialPrecisionHead` (`"spatial"`, `"spatial_channel"`) on 3-D conv maps
     and automatic fallback to `"unit"` on 1-D dense levels.
  2. Spatial noise discrimination: `SpatialPrecisionHead` learns higher precision
     on clean image quadrants than noisy image quadrants online at B=1, T=1.
  3. Forward-pass precision & attentional merges (`"kalman_precision"` and
     `"precision_error_gate"`) wired directly to `PrecisionHead` and `attention_gains`
     (supporting both Mapping and Sequence formats) with exact zero cross-level
     gradient leakage.
  4. Internal `compute_pbn_attention_gains` (surprise-precision + goal gradient
     salience) focusing gain on goal-relevant spatial patches, plus checkpoint
     round-trip.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.core.model_base import ModelBase
from pc_nox.models.pbn import (
    KalmanPrecisionMerge,
    PrecisionErrorGateMerge,
    PredictiveBrainNetwork,
    SpatialPrecisionHead,
    compute_pbn_attention_gains,
    init_online_tick_state,
    make_online_tick,
    resolve_level_attention,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config


def _max_abs_grad(tree) -> float:
    leaves = [a for a in jax.tree_util.tree_leaves(tree) if a is not None]
    if not leaves:
        return 0.0
    return float(max(jnp.max(jnp.abs(a)) for a in leaves))


class TestSpatialPrecisionHead:
    @pytest.mark.parametrize("granularity", ["spatial", "spatial_channel"])
    def test_spatial_precision_shapes_bounds_and_checkpoint_roundtrip(self, granularity, tmp_path: Path):
        cfg = make_agentic_pbn_config(
            (3, 8, 8),
            stage_shapes=((8, 4, 4), (10,)),
            memory_kind="dpc_cgc",
            enable_precision=True,
            precision_granularity=granularity,
            prior_merge="kalman_precision",
            dropout_rate=0.0,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        assert isinstance(m.levels[0].precision_head, SpatialPrecisionHead)
        assert isinstance(m.levels[0].prior_merge, KalmanPrecisionMerge)

        st0 = m.init_state()
        x = jr.normal(jr.PRNGKey(1), (3, 8, 8))
        st1, out1 = m.step(x, st0, inference=True)
        expected_shape = (1, 8, 8) if granularity == "spatial" else (3, 8, 8)
        assert out1.log_precisions[0].shape == expected_shape
        assert out1.log_precisions[1].shape == expected_shape or out1.log_precisions[1].ndim == 3
        p0 = jnp.exp(out1.log_precisions[0])
        assert float(jnp.min(p0)) > cfg.precision_min - 1e-5
        assert float(jnp.max(p0)) < cfg.precision_max + 1e-5

        ckpt = m.save_checkpoint(path=tmp_path / f"sp_prec_{granularity}", activities=st1)
        loaded = ModelBase.load_checkpoint(ckpt)
        _, out2 = loaded.model.step(x, st0, inference=True)
        assert jnp.allclose(out1.log_precisions[0], out2.log_precisions[0], atol=1e-5)

    def test_spatial_precision_learns_clean_vs_noisy_half_online(self):
        """Online B=1 PBN with SpatialPrecisionHead must assign higher precision to
        the predictable left image half than the noisy right image half."""
        cfg = make_agentic_pbn_config(
            (2, 8, 8),
            stage_shapes=((8, 4, 4), (8,)),
            memory_kind="dpc_cgc",
            enable_precision=True,
            precision_granularity="spatial",
            dropout_rate=0.0,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(10))
        opt = optax.adam(1e-2)
        os_ = opt.init(eqx.filter(m, eqx.is_array))
        tick = make_online_tick(opt, return_outputs=True)
        ts = init_online_tick_state(m)

        out = None
        for t in range(45):
            clean_val = jnp.sin(0.25 * t)
            left = jnp.full((2, 8, 4), clean_val, dtype=jnp.float32)
            right = jr.normal(jr.PRNGKey(100 + t), (2, 8, 4)) * 1.5
            frame = jnp.concatenate([left, right], axis=2)
            m, os_, ts, met, out = tick(m, os_, frame, ts, key=jr.PRNGKey(200 + t))
            assert jnp.isfinite(met["total"])

        prec_map = jnp.exp(out.log_precisions[0])[0]  # (8, 8)
        left_prec = float(jnp.mean(prec_map[:, :4]))
        right_prec = float(jnp.mean(prec_map[:, 4:]))
        assert left_prec > right_prec * 1.15, f"Expected clean left ({left_prec}) > noisy right ({right_prec})"


class TestForwardPrecisionAndAttention:
    @pytest.mark.parametrize("prior_merge", ["kalman_precision", "precision_error_gate"])
    def test_forward_attention_modulates_perception_and_preserves_locality(self, prior_merge):
        """attention_gains (dict or tuple) must causally modulate forward prior_merged
        activations under precision-aware merges while keeping exact zero cross-level grad leak."""
        cfg = make_agentic_pbn_config(
            8,
            widths=[8, 10, 6],
            memory_kind="dpc_cgc",
            enable_precision=True,
            precision_granularity="unit",
            prior_merge=prior_merge,
            dropout_rate=0.0,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(20))
        if prior_merge == "precision_error_gate":
            assert isinstance(m.levels[0].prior_merge, PrecisionErrorGateMerge)

        st0 = m.init_state()
        x0 = jr.normal(jr.PRNGKey(21), (8,))
        x1 = jr.normal(jr.PRNGKey(22), (8,))
        st1, _ = m.step(x0, st0, inference=True)

        attn_lo = {"level_0": jnp.full((8,), 0.25)}
        attn_hi = {"level_0": jnp.full((8,), 4.0)}
        attn_tuple = (jnp.full((8,), 4.0), None)
        assert resolve_level_attention(attn_tuple, 0, "level_0") is not None

        _, out_lo = m.step(x1, st1, attention_gains=attn_lo, inference=True)
        _, out_hi = m.step(x1, st1, attention_gains=attn_hi, inference=True)
        _, out_tup = m.step(x1, st1, attention_gains=attn_tuple, inference=True)

        assert not jnp.allclose(out_lo.prior_merged[0], out_hi.prior_merged[0])
        assert jnp.allclose(out_hi.prior_merged[0], out_tup.prior_merged[0], atol=1e-6)

        # Verify exact cross-level gradient locality with forward precision + attention
        def l1_loss(model):
            s_m, o_p = model.step(x0, jax.lax.stop_gradient(st1), attention_gains=attn_hi, inference=False, key=jr.PRNGKey(23))
            _, o_c = model.step(x1, s_m, attention_gains=attn_hi, inference=True)
            comb = o_c._replace(
                encoder_outputs=o_p.encoder_outputs,
                memory_outputs=o_p.memory_outputs,
                td_inputs=o_p.td_inputs,
                posteriors=o_p.posteriors,
                online_reg_losses=o_p.online_reg_losses,
                memory_aux_losses=o_p.memory_aux_losses,
            )
            _, met = model.compute_losses(comb, score_initial_step=True, attention_gains=attn_hi)
            return met["level_1/total"]

        grads = eqx.filter_grad(l1_loss)(m)
        assert _max_abs_grad(grads.levels[0]) == 0.0
        assert _max_abs_grad(grads.levels[1]) > 0.0

    def test_internal_attention_generator_focuses_on_goal_relevant_patch(self):
        """compute_pbn_attention_gains must assign higher spatial gain to goal-relevant
        pixels when goal_salience_fn depends strongly on a specific region."""
        cfg = make_agentic_pbn_config(
            (3, 8, 8),
            stage_shapes=((8, 4, 4), (8,)),
            enable_precision=True,
            precision_granularity="spatial",
            prior_merge="kalman_precision",
            dropout_rate=0.0,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(30))
        st0 = m.init_state()
        x = jnp.zeros((3, 8, 8))
        st1, out1 = m.step(x, st0, inference=True)

        # Goal utility depends purely on center-bottom road patch [:, 4:8, 2:6]
        def road_goal(frame):
            return jnp.sum(frame[:, 4:8, 2:6] ** 2 + 2.0 * frame[:, 4:8, 2:6])

        gains = compute_pbn_attention_gains(
            out1,
            cfg.names,
            goal_salience_fn=road_goal,
            x_curr=x,
            surprise_weight=0.0,
            goal_weight=1.0,
            gain_min=0.5,
            gain_max=2.0,
        )
        g0 = gains["level_0"]
        assert g0.shape == (1, 8, 8)
        assert float(jnp.min(g0)) >= 0.5 - 1e-5
        assert float(jnp.max(g0)) <= 2.0 + 1e-5
        road_gain = float(jnp.mean(g0[0, 4:8, 2:6]))
        bg_gain = float(jnp.mean(g0[0, :4, :]))
        assert road_gain > bg_gain * 1.4
