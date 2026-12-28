"""pbn_online_sigreg_test.py

Comprehensive tests for batched SIGReg and the three $B=1$ online SIGReg
formulations (`online_sigreg_ema`, `online_sigreg_reservoir`,
`online_sigreg_hybrid`), true $B=1, T=1$ `make_online_tick`, online-first
defaults, optional batched builders, novelty gating, anti-collapse recovery,
and `SigRegState` checkpoint round-tripping.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.core.model_base import ModelBase
from pc_nox.models.pbn import (
    ONLINE_SIGREG_MODES,
    PbnConfig,
    PbnLevelSpec,
    PbnState,
    PredictiveBrainNetwork,
    SigRegState,
    batched_sigreg,
    init_online_tick_state,
    make_online_tick,
    make_train_step,
    online_sigreg_ema_step,
    online_sigreg_hybrid_step,
    online_sigreg_reservoir_step,
    online_sigreg_step,
    zero_sigreg_state,
)
from pc_nox.utils.pbn_specs import (
    make_batched_conv_pbn_config,
    make_batched_mlp_pbn_config,
    make_conv_pbn_config,
    make_mlp_pbn_config,
    make_vision_pbn_config,
)


def _max_abs_grad(tree) -> float:
    leaves = [a for a in jax.tree_util.tree_leaves(tree) if a is not None]
    if not leaves:
        return 0.0
    return float(max(jnp.max(jnp.abs(a)) for a in leaves))


# --------------------------------------------------------------------------- #
# 1. Core SIGReg mathematical & behavioural properties
# --------------------------------------------------------------------------- #

class TestSigRegCore:
    @pytest.mark.parametrize("reg_name", sorted(ONLINE_SIGREG_MODES))
    @pytest.mark.parametrize("shape", [(8,), (6, 4, 4)])
    def test_online_sigreg_shapes_and_finite_updates(self, reg_name, shape):
        state = zero_sigreg_state(reg_name, shape, {"num_slices": 32, "buffer_size": 16})
        z1 = jr.normal(jr.PRNGKey(0), shape)
        z2 = jr.normal(jr.PRNGKey(1), shape)
        l1, st1 = online_sigreg_step(
            reg_name, z1, state, key=jr.PRNGKey(2), level_name="l0",
            options={"num_slices": 32, "buffer_size": 16},
        )
        l2, st2 = online_sigreg_step(
            reg_name, z2, st1, key=jr.PRNGKey(3), level_name="l0",
            options={"num_slices": 32, "buffer_size": 16},
        )
        assert l1.shape == () and l2.shape == ()
        assert jnp.isfinite(l1) and jnp.isfinite(l2)
        assert float(st2.count) >= float(st1.count)
        # On 1-D tick 0 (count == 0), Epps-Pulley part is zeroed to prevent 1-sample collapse.
        if len(shape) == 1:
            assert float(l1) == 0.0
            assert float(l2) > 0.0
        elif reg_name == "online_sigreg_hybrid":
            # Spatial hybrid produces non-zero Epps-Pulley signal immediately on tick 0.
            assert float(l1) > 0.0

    def test_batched_sigreg_lower_for_isotropic_gaussian_than_collapsed(self):
        z_iso = jr.normal(jr.PRNGKey(0), (16, 4, 8))
        z_col = z_iso * 0.05
        z_aniso = z_iso * jnp.array([0.05, 0.05, 0.1, 0.1, 3.0, 3.0, 4.0, 4.0])
        ep_iso = float(batched_sigreg(z_iso, num_slices=128, key=jr.PRNGKey(1), scale_by_n=False))
        ep_col = float(batched_sigreg(z_col, num_slices=128, key=jr.PRNGKey(1), scale_by_n=False))
        ep_aniso = float(batched_sigreg(z_aniso, num_slices=128, key=jr.PRNGKey(1), scale_by_n=False))
        assert ep_iso < ep_col
        assert ep_iso < ep_aniso

    def test_tail_barrier_restores_large_runaway_vectors(self):
        """When projections escape past tail_radius (where Epps-Pulley vanishes),
        online SIGReg still produces a strong restoring gradient pointing inward."""
        state = zero_sigreg_state("online_sigreg_ema", (4,), {"num_slices": 32})
        z_init = jnp.array([0.5, -0.5, 0.3, -0.3])
        _, st1 = online_sigreg_ema_step(z_init, state, level_name="l0", num_slices=32)

        z_huge = jnp.array([20.0, -20.0, 15.0, -15.0])
        grad_huge = jax.grad(
            lambda z: online_sigreg_ema_step(z, st1, level_name="l0", num_slices=32, update_state=False)[0]
        )(z_huge)
        # Gradient must align positively with z_huge (so descent pulls z_huge back toward 0).
        assert float(jnp.vdot(grad_huge, z_huge)) > 0.0

    def test_novelty_gating_protects_state_during_stationary_plateau(self):
        """Under a long stationary plateau, novelty-gated EMA drifts far less than
        ungated EMA, and novelty-gated reservoir stops overwriting its buffer."""
        d = 8
        rng_keys = jr.split(jr.PRNGKey(0), 60)

        # Warm up both gated & ungated states on diverse N(0, I) samples
        st_ema_g = zero_sigreg_state("online_sigreg_ema", (d,), {"num_slices": 32})
        st_ema_u = zero_sigreg_state("online_sigreg_ema", (d,), {"num_slices": 32})
        st_res_g = zero_sigreg_state("online_sigreg_reservoir", (d,), {"buffer_size": 32, "num_slices": 32})
        for k in rng_keys:
            z = jr.normal(k, (d,))
            _, st_ema_g = online_sigreg_ema_step(z, st_ema_g, level_name="l0", num_slices=32, novelty_gate=True)
            _, st_ema_u = online_sigreg_ema_step(z, st_ema_u, level_name="l0", num_slices=32, novelty_gate=False)
            _, st_res_g = online_sigreg_reservoir_step(
                z, st_res_g, key=k, level_name="l0", buffer_size=32, num_slices=32, novelty_gate=True
            )

        pre_cos_g = st_ema_g.ecf_cos
        pre_cos_u = st_ema_u.ecf_cos
        pre_res_count = float(st_res_g.count)

        # Feed 40 identical stationary frames (constant z_const)
        z_const = jnp.ones((d,)) * 1.5
        for i in range(40):
            _, st_ema_g = online_sigreg_ema_step(z_const, st_ema_g, level_name="l0", num_slices=32, novelty_gate=True)
            _, st_ema_u = online_sigreg_ema_step(z_const, st_ema_u, level_name="l0", num_slices=32, novelty_gate=False)
            _, st_res_g = online_sigreg_reservoir_step(
                z_const, st_res_g, key=jr.PRNGKey(100 + i), level_name="l0", buffer_size=32, num_slices=32, novelty_gate=True
            )

        drift_gated = float(jnp.mean(jnp.abs(st_ema_g.ecf_cos - pre_cos_g)))
        drift_ungated = float(jnp.mean(jnp.abs(st_ema_u.ecf_cos - pre_cos_u)))
        assert drift_gated < 0.25 * drift_ungated
        # Reservoir admits at most 1 transition into z_const, then refuses the 39 duplicates!
        assert float(st_res_g.count) <= pre_res_count + 1.0

    @pytest.mark.parametrize("reg_name", ["online_sigreg_ema", "online_sigreg_reservoir"])
    def test_online_sigreg_recovers_isotropy_from_anisotropic_stream(self, reg_name):
        """Pure B=1, T=1 stream through a linear encoder recovers isotropic N(0, I)
        from a severely anisotropic input distribution."""
        d = 6
        scales = jnp.array([0.08, 0.1, 0.2, 1.5, 2.5, 3.5], dtype=jnp.float32)
        xs = jr.normal(jr.PRNGKey(0), (900, d)) * scales[None, :]

        w = jnp.eye(d)
        b = jnp.zeros(d)
        ep_before = float(batched_sigreg((xs[-100:] @ w.T + b)[None, :, :], num_slices=128, seed=7, scale_by_n=False))

        opt = optax.adam(1e-2)
        opt_st = opt.init((w, b))
        sr = zero_sigreg_state(reg_name, (d,), {"num_slices": 64, "buffer_size": 64})

        @jax.jit
        def step(params, os, sr_s, xt, k):
            def lf(p):
                ww, bb = p
                z = ww @ xt + bb
                return online_sigreg_step(
                    reg_name, z, sr_s, key=k, level_name="l0",
                    options={"num_slices": 64, "buffer_size": 64, "novelty_gate": False},
                )
            (loss, sr_n), g = jax.value_and_grad(lf, has_aux=True)(params)
            u, os = opt.update(g, os, params)
            return optax.apply_updates(params, u), os, sr_n

        for i in range(800):
            (w, b), opt_st, sr = step((w, b), opt_st, sr, xs[i], jr.PRNGKey(i))

        ep_after = float(batched_sigreg((xs[-100:] @ w.T + b)[None, :, :], num_slices=128, seed=7, scale_by_n=False))
        assert ep_after < 0.35 * ep_before


# --------------------------------------------------------------------------- #
# 2. Online-first defaults, B=1 T=1 `make_online_tick`, and optional batched builders
# --------------------------------------------------------------------------- #

class TestOnlineDefaultsAndTickRunner:
    def test_online_first_defaults_and_optional_batched_builders(self):
        cfg_mlp = make_mlp_pbn_config([12, 8, 4])
        assert cfg_mlp.prior_loss == "mse"
        assert cfg_mlp.encoder_reg == "online_sigreg_ema"
        assert cfg_mlp.encoder_reg_weight == pytest.approx(0.1)
        assert cfg_mlp.norm == "rms"
        assert cfg_mlp.stop_grad_bu_in is True
        assert cfg_mlp.stop_grad_td_in is True
        assert cfg_mlp.stop_grad_loss_target is True
        assert cfg_mlp.stop_grad_prior_time is True
        assert cfg_mlp.stop_grad_memory_time is True

        cfg_vis_online = make_vision_pbn_config(scale="tiny")
        assert cfg_vis_online.encoder_reg == "online_sigreg_ema"
        assert cfg_vis_online.norm == "rms"

        cfg_vis_paper = make_vision_pbn_config(scale="tiny", mode="paper_batched")
        assert cfg_vis_paper.norm == "batch"
        assert cfg_vis_paper.spec("level_0").prior_loss == "mse"
        assert cfg_vis_paper.spec("level_1").prior_loss == "cpc"
        assert cfg_vis_paper.encoder_reg == "none"

        cfg_batch_mlp = make_batched_mlp_pbn_config([12, 8, 4])
        assert cfg_batch_mlp.encoder_reg == "sigreg"
        assert cfg_batch_mlp.stop_grad_prior_time is False

        cfg_batch_conv = make_batched_conv_pbn_config((3, 16, 16), [(8, 8, 8), 6], blocks_per_stage=[1, 0])
        assert cfg_batch_conv.encoder_reg == "sigreg"

    @pytest.mark.parametrize("sigreg_mode", ["ema", "reservoir", "hybrid"])
    def test_online_tick_updates_and_reduces_error_at_b1_t1(self, sigreg_mode):
        cfg = make_mlp_pbn_config([8, 6, 4], sigreg_mode=sigreg_mode, mem_dim=4)
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        optim = optax.adamw(5e-3, weight_decay=1e-4)
        opt_state = optim.init(eqx.filter(model, eqx.is_array))
        tick = make_online_tick(optim, return_outputs=True)
        tstate = init_online_tick_state(model)

        # Repeating smooth 16-step periodic orbit streamed strictly 1 tick at a time (B=1, T=1)
        angles = (2.0 * jnp.pi * jnp.arange(260) / 16.0)[:, None]
        phases = jnp.linspace(0.0, jnp.pi, 8)[None, :]
        stream = jnp.sin(angles + phases)

        # Tick 0: has_prev=False -> no weight update, zero gated loss, has_prev becomes True
        model_0, opt_0, tstate, m0, _ = tick(model, opt_state, stream[0], tstate, key=jr.PRNGKey(0))
        assert bool(tstate.has_prev) is True
        assert float(m0["total"]) == 0.0
        assert jnp.allclose(model_0.levels[0].encoder.layers[0].weight, model.levels[0].encoder.layers[0].weight)

        # Subsequent ticks train online and strongly reduce next-step prediction MSE
        model, opt_state = model_0, opt_0
        early_mses = []
        late_mses = []
        for t in range(1, len(stream)):
            model, opt_state, tstate, metrics, _ = tick(model, opt_state, stream[t], tstate, key=jr.PRNGKey(t))
            val = float(metrics["level_0/prior"])
            assert jnp.isfinite(metrics["total"])
            if 2 <= t < 22:
                early_mses.append(val)
            elif t >= 230:
                late_mses.append(val)

        assert float(np.mean(late_mses)) < 0.35 * float(np.mean(early_mses))

    def test_online_tick_preserves_strict_cross_level_gradient_isolation(self):
        """Even under make_online_tick (with live prev_x -> x_t transition),
        each level's loss must send ZERO gradient to every other level."""
        cfg = make_mlp_pbn_config(
            [8, 6, 4], sigreg_mode="ema", mem_dim=4, config_kwargs={"dropout_rate": 0.0}
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        s0 = model.init_state()
        x_prev = jr.normal(jr.PRNGKey(1), (8,))
        x_curr = jr.normal(jr.PRNGKey(2), (8,))

        # Warm up sigreg state by 1 tick so online SIGReg loss is active
        s1, _ = model.step(x_prev, s0, key=jr.PRNGKey(3), inference=False)

        for l_idx in range(cfg.n_levels):
            lname = cfg.level_specs[l_idx].name

            def single_level_tick_loss(m):
                _, out_p = m.step(x_prev, jax.lax.stop_gradient(s1), key=jr.PRNGKey(4), inference=False)
                _, out_c = m.step(x_curr, out_p.decoder_outputs and PbnState(out_p.decoder_outputs, s1.memories, s1.sigreg_states), key=jr.PRNGKey(5), inference=True)
                comb = out_c._replace(
                    encoder_outputs=out_p.encoder_outputs,
                    memory_outputs=out_p.memory_outputs,
                    td_inputs=out_p.td_inputs,
                    posteriors=out_p.posteriors,
                    online_reg_losses=out_p.online_reg_losses,
                )
                _, met = m.compute_losses(comb, score_initial_step=True)
                return met[f"{lname}/total"]

            grads = eqx.filter_grad(single_level_tick_loss)(model)
            for k_idx in range(cfg.n_levels):
                g_norm = _max_abs_grad(grads.levels[k_idx])
                if k_idx == l_idx:
                    assert g_norm > 0.0
                else:
                    assert g_norm == 0.0

    def test_online_tick_conv_and_batched_sigreg_runner(self):
        # Online B=1, T=1 conv with hybrid SIGReg
        cfg_conv = make_conv_pbn_config(
            (3, 16, 16), [(8, 8, 8), (12,)], sigreg_mode="hybrid", blocks_per_stage=[1, 1], mem_dim=6
        )
        m_conv = PredictiveBrainNetwork(cfg_conv, key=jr.PRNGKey(0))
        opt = optax.adam(2e-3)
        os = opt.init(eqx.filter(m_conv, eqx.is_array))
        tick = make_online_tick(opt)
        ts = init_online_tick_state(m_conv)
        for t in range(4):
            frame = jr.normal(jr.PRNGKey(10 + t), (3, 16, 16))
            m_conv, os, ts, met, _ = tick(m_conv, os, frame, ts, key=jr.PRNGKey(20 + t))
            assert jnp.isfinite(met["total"])

        # Optional batched SIGReg runner
        cfg_b = make_batched_mlp_pbn_config([8, 6, 4], mem_dim=4)
        m_b = PredictiveBrainNetwork(cfg_b, key=jr.PRNGKey(0))
        os_b = opt.init(eqx.filter(m_b, eqx.is_array))
        xb = jr.normal(jr.PRNGKey(5), (6, 5, 8))
        m_b, os_b, _, met_b, _ = make_train_step(opt)(m_b, os_b, xb, key=jr.PRNGKey(6))
        assert jnp.isfinite(met_b["total"])
        assert float(met_b["level_0/enc_reg"]) > 0.0

    @pytest.mark.parametrize("sigreg_mode", ["ema", "reservoir", "hybrid"])
    def test_sigreg_state_checkpoint_roundtrip(self, sigreg_mode, tmp_path: Path):
        cfg = make_mlp_pbn_config([8, 6, 4], sigreg_mode=sigreg_mode, mem_dim=4)
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        optim = optax.adam(1e-3)
        opt_state = optim.init(eqx.filter(model, eqx.is_array))
        tick = make_online_tick(optim)
        ts = init_online_tick_state(model)

        for t in range(5):
            model, opt_state, ts, _, _ = tick(
                model, opt_state, jr.normal(jr.PRNGKey(t), (8,)), ts, key=jr.PRNGKey(100 + t)
            )

        assert float(ts.pbn_state.sigreg_states[0].count) > 0.0
        ckpt = model.save_checkpoint(
            path=tmp_path / f"pbn_{sigreg_mode}",
            opt_state=opt_state,
            activities=ts.pbn_state,
            metadata={"sigreg_mode": sigreg_mode},
        )
        loaded = ModelBase.load_checkpoint(ckpt, optim=optim)
        assert isinstance(loaded.activities, PbnState)
        assert isinstance(loaded.activities.sigreg_states[0], SigRegState)
        for a, b in zip(loaded.activities.sigreg_states, ts.pbn_state.sigreg_states):
            for leaf_a, leaf_b in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
                assert jnp.allclose(leaf_a, leaf_b)
