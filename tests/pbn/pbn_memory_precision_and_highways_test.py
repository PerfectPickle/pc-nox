"""pbn_memory_precision_and_highways_test.py

Rigorous unit & property tests for Phase 1–2 online/agentic PBN extensions:
  1. Analytical calibration utilities (`pc_nox.models.pbn.calibration`).
  2. Memory cells:
     - `DpcGatedCell` (`"dpc_cgc"`): log-spaced timescales, `"gain"` / `"low_rank"` /
       `"basis"` DPC modulation, action efference (`ctrl_out`), 1-D & 3-D spatial
       inputs, and strict BIBO stability.
     - `TpchGraphMemoryCell` (`"tpch_memory"`): embedded compact temporal
       `GraphModel` inside PBN's posterior slot, local VFE `aux_loss`, action drive.
     - `TitansHopeMemoryCell` (`"titans_slot"`): test-time fast-weight adaptation
       with zero outer backprop.
  3. Exact local e-prop / tPC-E eligibility traces in `make_online_tick` and strict
     cross-level gradient locality preservation across all new features.
  4. Heteroscedastic `PrecisionHead` (unit/channel/scalar), attentional precision
     gains, interoceptive readout head, and stop-gradiented sensory error highways.
  5. `ModelBase` checkpoint round-trip across all new memory cells & heads.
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
    DpcGatedCell,
    PredictiveBrainNetwork,
    TitansHopeMemoryCell,
    TpchGraphMemoryCell,
    auto_cgc_gate_biases,
    auto_highway_sigma,
    auto_mem_dim,
    auto_mod_rank,
    auto_pbn_intero_precision,
    auto_pbn_level_widths,
    auto_pbn_memory_blend,
    auto_pbn_obs_precision,
    auto_pbn_similarity_threshold,
    auto_sigreg_buffer_size,
    auto_sigreg_eta,
    auto_sigreg_slices,
    auto_sigreg_tail_radius,
    extract_representations,
    grouped_pbn_optimiser,
    init_online_tick_state,
    make_online_tick,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config


def _max_abs_grad(pytree) -> float:
    leaves = [a for a in jax.tree_util.tree_leaves(pytree) if a is not None]
    if not leaves:
        return 0.0
    return float(max(jnp.max(jnp.abs(a)) for a in leaves))


class TestAnalyticalCalibration:
    def test_calibration_formulas_monotonic_and_bounded(self):
        assert 8 <= auto_mem_dim(4) <= 64
        assert auto_mem_dim(32) == 32
        assert auto_mod_rank(32) == 8
        assert auto_mod_rank(4) <= 4

        biases = auto_cgc_gate_biases(16, max_horizon=32.0)
        assert biases.shape == (16,)
        alphas = jax.nn.sigmoid(biases)
        # Geometrically increasing from ~1/32 to ~0.95
        assert jnp.all(jnp.diff(alphas) > 0.0)
        assert float(alphas[0]) == pytest.approx(1.0 / 32.0, abs=1e-3)
        assert float(alphas[-1]) == pytest.approx(0.95, abs=1e-3)

        assert auto_sigreg_slices(16) == 64
        assert 0.01 <= auto_sigreg_eta(32.0) <= 0.10
        assert auto_sigreg_buffer_size(16) == 64
        r64 = auto_sigreg_tail_radius(64)
        assert 3.5 < r64 < 4.5
        assert auto_highway_sigma(16) == pytest.approx(0.25)
        assert auto_pbn_obs_precision(4, 16) == pytest.approx(4.0)
        assert auto_pbn_intero_precision(1, 4, 4.0, 16) >= 2.0
        assert 0.25 <= auto_pbn_memory_blend(32) <= 0.75
        assert 0.40 <= auto_pbn_similarity_threshold(32) <= 0.62
        assert auto_pbn_level_widths(16, n_levels=3) == (16, 13, 10, 8)


class TestAgenticMemoryCells:
    @pytest.mark.parametrize("mod_mode", ["gain", "low_rank", "basis"])
    def test_dpc_cgc_modes_action_and_bibo_stability(self, mod_mode):
        cfg = make_agentic_pbn_config(
            8,
            widths=[8, 10, 6],
            memory_kind="dpc_cgc",
            memory_options={"mod_mode": mod_mode},
            action_dim=3,
            enable_eligibility_traces=True,
            dropout_rate=0.0,
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        assert isinstance(model.levels[0].memory, DpcGatedCell)
        assert model.levels[0].memory.supports_trace is True

        # BIBO stability over 60 steps under large inputs & actions
        st = model.init_state()
        for t in range(60):
            x = jr.normal(jr.PRNGKey(10 + t), (8,)) * 3.0
            u = jr.normal(jr.PRNGKey(100 + t), (3,)) * 2.0
            st, out = model.step(x, st, control_input=u, inference=True)
            assert jnp.all(jnp.isfinite(out.decoder_outputs[0]))
            assert float(jnp.max(jnp.abs(st.memories[0]))) < 1e3

        # Action counterfactual sensitivity (non-zero because ctrl_bias is non-zero)
        st0 = model.init_state()
        x0 = jnp.ones((8,))
        _, out_a = model.step(x0, st0, control_input=jnp.array([1.0, 0.0, 0.0]), inference=True)
        _, out_b = model.step(x0, st0, control_input=jnp.array([0.0, 0.0, 1.0]), inference=True)
        assert not jnp.allclose(out_a.memory_outputs[0], out_b.memory_outputs[0])

    def test_dpc_cgc_3d_spatial_conv_compatibility(self):
        cfg = make_agentic_pbn_config(
            (3, 8, 8),
            stage_shapes=((8, 4, 4), (12,)),
            memory_kind="dpc_cgc",
            action_dim=2,
            enable_eligibility_traces=True,
            dropout_rate=0.0,
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(1))
        opt = optax.adam(1e-3)
        os_ = opt.init(eqx.filter(model, eqx.is_array))
        tick_fn = make_online_tick(opt, return_outputs=True)
        ts = init_online_tick_state(model)
        for t in range(4):
            x = jr.normal(jr.PRNGKey(20 + t), (3, 8, 8))
            u = jnp.array([1.0, -1.0])
            model, os_, ts, met, out = tick_fn(model, os_, x, ts, control_input=u, key=jr.PRNGKey(30 + t))
            assert out.decoder_outputs[0].shape == (3, 8, 8)
            assert jnp.isfinite(met["total"])

    def test_tpch_memory_slot_embeds_graph_model_and_trains_locally(self):
        cfg = make_agentic_pbn_config(
            6,
            widths=[6, 8],
            memory_kind="tpch_memory",
            action_dim=2,
            enable_eligibility_traces=False,
            dropout_rate=0.0,
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(2))
        assert isinstance(model.levels[0].memory, TpchGraphMemoryCell)

        opt = optax.adam(2e-3)
        os_ = opt.init(eqx.filter(model, eqx.is_array))
        tick_fn = make_online_tick(opt, return_outputs=True)
        ts = init_online_tick_state(model)

        aux_seen = []
        for t in range(6):
            x = jnp.sin(jnp.arange(6, dtype=jnp.float32) + 0.3 * t)
            u = jnp.array([1.0, 0.0])
            model, os_, ts, met, out = tick_fn(model, os_, x, ts, control_input=u, key=jr.PRNGKey(40 + t))
            assert jnp.isfinite(met["total"])
            if t >= 1:
                aux_seen.append(float(met["level_0/mem_aux"]))
        assert max(aux_seen) > 0.0, "TpchGraphMemoryCell should emit positive local PC VFE aux_loss"

    def test_titans_slot_adapts_at_test_time_without_outer_backprop(self):
        cfg = make_agentic_pbn_config(
            6,
            widths=[6, 8],
            memory_kind="titans_slot",
            action_dim=2,
            enable_eligibility_traces=False,
            dropout_rate=0.0,
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(3))
        assert isinstance(model.levels[0].memory, TitansHopeMemoryCell)

        st0 = model.init_state()
        x1 = jnp.ones((6,))
        x2 = -jnp.ones((6,))
        st1, _ = model.step(x1, st0, control_input=jnp.array([1.0, 0.0]), inference=True)
        st2, out2 = model.step(x2, st1, control_input=jnp.array([0.0, 1.0]), inference=True)
        assert jnp.all(jnp.isfinite(out2.decoder_outputs[0]))
        # Fast-weight memory state updated online strictly during inference!
        assert not jnp.allclose(st0.memories[0], st2.memories[0])


class TestPrecisionHighwaysInteroAndLocality:
    def test_strict_cross_level_gradient_locality_with_all_agentic_features(self):
        """Even with dpc_cgc, PrecisionHead, intero_head, and highway_alpha > 0,
        each level's local loss must produce EXACT zero gradient on every other level."""
        cfg = make_agentic_pbn_config(
            8,
            widths=[8, 10, 6, 4],
            memory_kind="dpc_cgc",
            action_dim=2,
            intero_dim=2,
            enable_precision=True,
            highway_alpha=0.15,
            enable_eligibility_traces=True,
            dropout_rate=0.0,
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(4))
        s0 = model.init_state()
        x_prev = jr.normal(jr.PRNGKey(5), (8,))
        x_curr = jr.normal(jr.PRNGKey(6), (8,))
        u = jnp.array([1.0, -0.5])

        # Warm up online SIGReg by 1 step
        s1, _ = model.step(x_prev, s0, control_input=u, key=jr.PRNGKey(7), inference=False)

        for l_idx in range(cfg.n_levels):
            lname = cfg.level_specs[l_idx].name

            def single_level_loss(m):
                st_mid, out_p = m.step(x_prev, jax.lax.stop_gradient(s1), control_input=u, key=jr.PRNGKey(8), inference=False)
                _, out_c = m.step(x_curr, st_mid, control_input=u, key=jr.PRNGKey(9), inference=True)
                comb = out_c._replace(
                    encoder_outputs=out_p.encoder_outputs,
                    memory_outputs=out_p.memory_outputs,
                    td_inputs=out_p.td_inputs,
                    posteriors=out_p.posteriors,
                    online_reg_losses=out_p.online_reg_losses,
                    memory_aux_losses=out_p.memory_aux_losses,
                    intero_pred=out_p.intero_pred,
                )
                _, met = m.compute_losses(comb, score_initial_step=True)
                return met[f"{lname}/total"]

            grads = eqx.filter_grad(single_level_loss)(model)
            for k_idx in range(cfg.n_levels):
                g_norm = _max_abs_grad(grads.levels[k_idx])
                if k_idx == l_idx:
                    assert g_norm > 0.0
                else:
                    assert g_norm == 0.0, f"Level {l_idx} leaked gradient {g_norm} into level {k_idx}"

    def test_precision_head_interoception_attention_and_grouped_optimiser(self):
        cfg = make_agentic_pbn_config(
            8,
            widths=[8, 10, 6],
            memory_kind="dpc_cgc",
            intero_dim=2,
            enable_precision=True,
            precision_granularity="unit",
            highway_alpha=0.1,
            dropout_rate=0.0,
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(10))
        opt = grouped_pbn_optimiser(
            cfg,
            optax.adam,
            base_lr=3e-3,
            lr_scales={"component:precision_head": 0.5, "component:memory": 1.0},
        )
        os_ = opt.init(eqx.filter(model, eqx.is_array))
        tick_fn = make_online_tick(opt, return_outputs=True)
        ts = init_online_tick_state(model)

        # Feed clean channels 0..3 and noisy channels 4..7 + interoceptive target
        attn = (jnp.array([2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5]), None)
        for t in range(40):
            x_clean = jnp.sin(jnp.arange(4, dtype=jnp.float32) + 0.25 * t)
            x_noisy = jr.normal(jr.PRNGKey(500 + t), (4,)) * 0.9
            x = jnp.concatenate([x_clean, x_noisy])
            intero_t = jnp.array([float(jnp.mean(x_clean)), -0.5])
            model, os_, ts, met, out = tick_fn(
                model, os_, x, ts, attention_gains=attn, intero_target=intero_t, key=jr.PRNGKey(600 + t)
            )
            assert jnp.isfinite(met["total"])
            assert out.intero_pred is not None and out.intero_pred.shape == (2,)
            assert out.log_precisions[0].shape == (8,)

        amb = model.expected_ambiguity(out)
        assert len(amb) == cfg.n_levels and jnp.isfinite(amb["level_0"])

        reps = extract_representations(model, jr.normal(jr.PRNGKey(700), (2, 3, 8)))
        assert "log_precision" in reps

    def test_eligibility_traces_accumulate_and_update_weights(self):
        cfg = make_agentic_pbn_config(
            6, widths=[6, 8], memory_kind="dpc_cgc", enable_eligibility_traces=True, dropout_rate=0.0
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(12))
        opt = optax.adam(2e-3)
        os_ = opt.init(eqx.filter(model, eqx.is_array))
        tick_fn = make_online_tick(opt)
        ts = init_online_tick_state(model)
        assert ts.eligibility_traces is not None
        assert float(jnp.max(jnp.abs(ts.eligibility_traces[0][0]))) == 0.0

        w_in_before = model.levels[0].memory.w_in
        for t in range(5):
            x = jr.normal(jr.PRNGKey(800 + t), (6,))
            model, os_, ts, met, _ = tick_fn(model, os_, x, ts, key=jr.PRNGKey(900 + t))
            assert jnp.isfinite(met["total"])
        assert float(jnp.max(jnp.abs(ts.eligibility_traces[0][0]))) > 0.0
        assert not jnp.allclose(model.levels[0].memory.w_in, w_in_before)

    @pytest.mark.parametrize("memory_kind", ["dpc_cgc", "tpch_memory", "titans_slot"])
    def test_checkpoint_roundtrip_all_new_memory_cells(self, memory_kind, tmp_path: Path):
        cfg = make_agentic_pbn_config(
            6,
            widths=[6, 8],
            memory_kind=memory_kind,
            action_dim=2,
            intero_dim=2,
            enable_precision=True,
            highway_alpha=0.1,
            enable_eligibility_traces=(memory_kind == "dpc_cgc"),
            dropout_rate=0.0,
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(21))
        st = model.init_state()
        x = jr.normal(jr.PRNGKey(22), (6,))
        u = jnp.array([0.5, -0.5])
        st_after, out_before = model.step(x, st, control_input=u, inference=True)

        ckpt = model.save_checkpoint(path=tmp_path / f"ckpt_{memory_kind}", activities=st_after)
        loaded = ModelBase.load_checkpoint(ckpt)
        assert isinstance(loaded.model, PredictiveBrainNetwork)
        _, out_after = loaded.model.step(x, st, control_input=u, inference=True)
        assert jnp.allclose(out_before.decoder_outputs[0], out_after.decoder_outputs[0], atol=1e-5)
        assert jnp.allclose(out_before.intero_pred, out_after.intero_pred, atol=1e-5)
        assert jnp.allclose(out_before.log_precisions[0], out_after.log_precisions[0], atol=1e-5)

    def test_multi_scale_intero_head_preserves_gradient_locality(self):
        """Multi-scale intero_head reads detached posteriors from all levels so
        interoceptive loss updates ONLY intero_head (zero cross-level gradient leakage)."""
        cfg = make_agentic_pbn_config(
            (3, 12, 12),
            stage_shapes=((8, 6, 6), (8,), (6,)),
            memory_kind="dpc_cgc",
            intero_dim=3,
            intero_source="multi_scale",
            dropout_rate=0.0,
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(31))
        st = model.init_state()
        x = jr.normal(jr.PRNGKey(32), (3, 12, 12))
        intero_tgt = jnp.array([0.4, 0.8, 1.0], dtype=jnp.float32)

        def intero_only_loss(m):
            _, out = m.step(x, st, inference=True)
            assert out.intero_pred is not None and out.intero_pred.shape == (3,)
            return jnp.mean((out.intero_pred - intero_tgt) ** 2)

        grads = eqx.filter_grad(intero_only_loss)(model)
        # intero_head must receive nonzero gradient
        ih_grad_norm = sum(
            float(jnp.linalg.norm(g))
            for g in jax.tree_util.tree_leaves(eqx.filter(grads.intero_head, eqx.is_array))
        )
        assert ih_grad_norm > 0.0
        # Lower levels (0, 1) are strictly detached -> EXACT zero gradient!
        for lvl_idx in range(cfg.n_levels - 1):
            lvl_grad_norm = sum(
                float(jnp.linalg.norm(g))
                for g in jax.tree_util.tree_leaves(eqx.filter(grads.levels[lvl_idx], eqx.is_array))
            )
            assert lvl_grad_norm == pytest.approx(0.0, abs=1e-7)

    def test_online_tick_transition_control_timing(self):
        """Under control_timing='transition', control_input=u_{t-1} passed alongside x_t
        must directly drive the prev_x -> x_t transition prediction at step t (zero lag)."""
        cfg = make_agentic_pbn_config(
            6, widths=[6, 8], memory_kind="dpc_cgc", action_dim=2, dropout_rate=0.0
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(41))
        opt = optax.sgd(0.0)
        os_ = opt.init(eqx.filter(model, eqx.is_array))
        tick_fn = make_online_tick(opt, return_outputs=True, return_prev_outputs=True, control_timing="transition")
        ts = init_online_tick_state(model)

        x0 = jr.normal(jr.PRNGKey(42), (6,))
        x1 = jr.normal(jr.PRNGKey(43), (6,))
        model, os_, ts, _, _ = tick_fn(model, os_, x0, ts, control_input=jnp.zeros(2), key=jr.PRNGKey(44))

        _, _, _, _, (_, out_prev_a) = tick_fn(
            model, os_, x1, ts, control_input=jnp.array([1.0, -1.0]), key=jr.PRNGKey(45)
        )
        _, _, _, _, (_, out_prev_b) = tick_fn(
            model, os_, x1, ts, control_input=jnp.array([-1.0, 1.0]), key=jr.PRNGKey(45)
        )
        diff = float(jnp.max(jnp.abs(out_prev_a.decoder_outputs[0] - out_prev_b.decoder_outputs[0])))
        assert diff > 1e-4, "control_input=u_{t-1} must immediately modulate prev_x -> x_t prediction"

    def test_dpc_eprop_uses_eff_keep_and_preserves_3d_spatial_grads(self):
        """1) DpcGatedCell trace_info carries 3-tuple (eff_keep, gate, x) honouring mod_gain.
        2) On 3-D conv maps, tick 1 (zero prior trace) with e-prop enabled must match exact
           live spatial autograd gradients of w_in/b_in rather than rank-1 mean-field overwrite."""
        cfg = make_agentic_pbn_config(
            (3, 8, 8),
            stage_shapes=((8, 4, 4), (10,)),
            memory_kind="dpc_cgc",
            action_dim=2,
            enable_eligibility_traces=True,
            dropout_rate=0.0,
        )
        m_tr = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(51))
        cfg_no_tr = make_agentic_pbn_config(
            (3, 8, 8),
            stage_shapes=((8, 4, 4), (10,)),
            memory_kind="dpc_cgc",
            action_dim=2,
            enable_eligibility_traces=False,
            dropout_rate=0.0,
        )
        m_no = PredictiveBrainNetwork(cfg_no_tr, key=jr.PRNGKey(51))

        # Check 3-tuple trace_info on DpcGatedCell
        st0 = m_tr.init_state()
        x0 = jr.normal(jr.PRNGKey(52), (3, 8, 8))
        x1 = jr.normal(jr.PRNGKey(53), (3, 8, 8))
        u0 = jnp.array([1.0, -0.5])
        _, _, trace_infos = m_tr._step_internal(x0, st0, control_input=u0, inference=True)
        assert len(trace_infos[0]) == 3

        # On tick 1 (prior trace is 0), traced and untraced 3-D conv updates must match EXACTLY!
        opt = optax.sgd(1e-2)
        os_tr = opt.init(eqx.filter(m_tr, eqx.is_array))
        os_no = opt.init(eqx.filter(m_no, eqx.is_array))
        tick_tr = make_online_tick(opt)
        tick_no = make_online_tick(opt)
        ts_tr = init_online_tick_state(m_tr)
        ts_no = init_online_tick_state(m_no)

        m_tr, os_tr, ts_tr, _, _ = tick_tr(m_tr, os_tr, x0, ts_tr, control_input=u0, key=jr.PRNGKey(54))
        m_no, os_no, ts_no, _, _ = tick_no(m_no, os_no, x0, ts_no, control_input=u0, key=jr.PRNGKey(54))
        m_tr, os_tr, ts_tr, _, _ = tick_tr(m_tr, os_tr, x1, ts_tr, control_input=u0, key=jr.PRNGKey(55))
        m_no, os_no, ts_no, _, _ = tick_no(m_no, os_no, x1, ts_no, control_input=u0, key=jr.PRNGKey(55))
        assert jnp.allclose(m_tr.levels[0].memory.w_in, m_no.levels[0].memory.w_in, atol=1e-5)

        # On tick 2 (prior trace is non-zero), e-prop adds strictly historical temporal credit
        x2 = jr.normal(jr.PRNGKey(56), (3, 8, 8))
        m_tr, os_tr, ts_tr, _, _ = tick_tr(m_tr, os_tr, x2, ts_tr, control_input=u0, key=jr.PRNGKey(57))
        m_no, os_no, ts_no, _, _ = tick_no(m_no, os_no, x2, ts_no, control_input=u0, key=jr.PRNGKey(57))
        diff_w = float(jnp.max(jnp.abs(m_tr.levels[0].memory.w_in - m_no.levels[0].memory.w_in)))
        assert diff_w > 1e-6

    def test_spatial_highway_grid_distinguishes_left_vs_right_error_with_zero_grad_leak(self):
        """highway_grid_size=4 must distinguish spatially opposite sensory errors with identical
        global RGB mean, while preserving exact zero cross-level gradient leakage."""
        cfg = make_agentic_pbn_config(
            (3, 8, 8),
            stage_shapes=((8, 4, 4), (10,)),
            memory_kind="dpc_cgc",
            highway_alpha=0.2,
            highway_grid_size=4,
            dropout_rate=0.0,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(61))
        st0 = m.init_state()
        # Construct two images with identical global RGB mean (0.0) but opposite left/right spatial error
        left_err = jnp.zeros((3, 8, 8)).at[:, :, :4].set(1.0).at[:, :, 4:].set(-1.0)
        right_err = -left_err
        nudge_l = m._compute_highway_nudge(1, left_err, (10,), jnp.float32)
        nudge_r = m._compute_highway_nudge(1, right_err, (10,), jnp.float32)
        assert float(jnp.max(jnp.abs(nudge_l - nudge_r))) > 1e-3

        # Zero cross-level gradient leakage from level 1 loss into level 0
        def l1_loss(model):
            s1, _ = model.step(left_err, st0, inference=True)
            _, out2 = model.step(right_err, s1, inference=True)
            _, met = model.compute_losses(out2, score_initial_step=True)
            return met["level_1/total"]

        grads = eqx.filter_grad(l1_loss)(m)
        assert _max_abs_grad(grads.levels[0]) == 0.0
        assert _max_abs_grad(grads.levels[1]) > 0.0
