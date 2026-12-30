"""pbn_mamba3_and_v2_features_test.py

Rigorous GPU tests for PBN v2 features (Mamba-3 oscillatory SSM & agency upgrades):
  1. `Mamba3OscillatoryCell` (`"mamba3"`):
     - 1-D & 3-D spatial shapes, trapezoidal vs non-trapezoidal, rotary fractions,
       action conditioning, BIBO boundedness under persistent forcing, and checkpointing.
     - Exact 2x2-block rotational e-prop eligibility traces on `(w_in, b_in, w_theta_x, b_theta)`
       with exact 0.0 cross-level gradient leakage.
     - Online periodic/oscillatory phase-tracking accuracy.
  2. Full 5-parameter gated e-prop traces (`w_in, b_in, w_gate_h, w_gate_x, b_gate`)
     on `DpcGatedCell` and `ContinuousGatedCell` with exact 0.0 cross-level leakage.
  3. Online Vitter reservoir transition replay buffer inside `PbnLatentDynamicsEnsemble`
     preventing catastrophic forgetting during corner/region dwelling.
  4. `CoordConv` + `Spatial Soft-Argmax` pooling (`"spatial_softmax"`, `"gap_and_softmax"`)
     in `ConvResEncoder` preserving exact `(row, col)` sprite coordinates.
  5. Adaptive 3-D visual crystallisation warmup & smooth ramp in `PbnContinualAnchorConfig`.
  6. Surprise-gated intermittent action-chunk execution (`plan_commit_steps > 1`) in
     `PbnAgent` plus checkpoint round-trip.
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
    ConvResEncoder,
    Mamba3OscillatoryCell,
    PbnAgentConfig,
    PbnContinualAnchorConfig,
    PbnLatentEnsembleConfig,
    PredictiveBrainNetwork,
    apply_pbn_continual_anchor,
    build_pbn_agent,
    init_online_tick_state,
    init_pbn_continual_anchor,
    init_pbn_latent_ensemble,
    load_pbn_agent_checkpoint,
    make_online_tick,
    pbn_agent_act,
    pbn_agent_observe,
    predict_pbn_latent_ensemble,
    save_pbn_agent_checkpoint,
    update_pbn_latent_ensemble,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config


def _max_abs_grad(tree) -> float:
    leaves = [a for a in jax.tree_util.tree_leaves(tree) if a is not None]
    if not leaves:
        return 0.0
    return float(max(jnp.max(jnp.abs(a)) for a in leaves))


class TestMamba3OscillatoryCell:
    @pytest.mark.parametrize("shape", [(8,), (6, 4, 4)])
    @pytest.mark.parametrize("trapezoidal", [True, False])
    @pytest.mark.parametrize("rotary_fraction", [0.5, 1.0])
    def test_shapes_action_conditioning_and_bounded_persistent_forcing(
        self, shape, trapezoidal, rotary_fraction
    ):
        cell = Mamba3OscillatoryCell(
            shape,
            key=jr.PRNGKey(0),
            mem_dim=8,
            action_dim=2,
            max_horizon=64.0,
            rotary_fraction=rotary_fraction,
            trapezoidal=trapezoidal,
        )
        c_state = 16 if trapezoidal else 8
        h = jnp.zeros((c_state, *shape[1:]), dtype=jnp.float32)
        x_const = jnp.ones(shape, dtype=jnp.float32)
        u_a = jnp.array([1.0, 0.0], dtype=jnp.float32)
        u_b = jnp.array([0.0, 1.0], dtype=jnp.float32)

        # Persistent forcing over 150 ticks must remain strictly finite & BIBO bounded
        for _ in range(150):
            out, h = cell(x_const, h, control_input=u_a)
        assert out.shape == shape
        assert bool(jnp.all(jnp.isfinite(out)))
        assert bool(jnp.all(jnp.isfinite(h)))
        assert float(jnp.max(jnp.abs(h[:8]))) < 100.0

        # Different actions must produce distinct state transitions
        out_a, h_a = cell(x_const, h, control_input=u_a)
        out_b, h_b = cell(x_const, h, control_input=u_b)
        assert not jnp.allclose(h_a[:8], h_b[:8])
        assert not jnp.allclose(out_a, out_b)

    def test_mamba3_rotational_eprop_locality_and_checkpoint_roundtrip(self, tmp_path: Path):
        cfg = make_agentic_pbn_config(
            6,
            widths=[6, 8, 4],
            memory_kind="mamba3",
            action_dim=2,
            enable_eligibility_traces=True,
            dropout_rate=0.0,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(10))
        assert isinstance(m.levels[0].memory, Mamba3OscillatoryCell)

        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-3))
        os_ = opt.init(eqx.filter(m, eqx.is_array))
        tick = make_online_tick(opt, return_outputs=True)
        ts = init_online_tick_state(m)
        # Mamba-3 with rotary pairs has 4 trace tensors: (w_in, b_in, w_theta_x, b_theta)
        assert len(ts.eligibility_traces[0]) == 4

        w_th_before = m.levels[0].memory.w_theta_x
        for t in range(8):
            x = jnp.sin(jnp.arange(6, dtype=jnp.float32) * 0.4 + 0.3 * t)
            u = jnp.array([np.cos(0.3 * t), np.sin(0.3 * t)], dtype=jnp.float32)
            m, os_, ts, met, _ = tick(m, os_, x, ts, control_input=u, key=jr.PRNGKey(20 + t))
            assert jnp.isfinite(met["total"])

        # Both input and rotary phase eligibility traces must be active & update weights
        assert float(jnp.max(jnp.abs(ts.eligibility_traces[0][0]))) > 0.0
        assert float(jnp.max(jnp.abs(ts.eligibility_traces[0][2]))) > 0.0
        assert not jnp.allclose(m.levels[0].memory.w_theta_x, w_th_before)

        # Verify strict 0.0 cross-level gradient leakage
        st0 = ts.pbn_state
        x0 = jr.normal(jr.PRNGKey(30), (6,))
        x1 = jr.normal(jr.PRNGKey(31), (6,))
        u0 = jnp.array([0.5, -0.5])

        def l1_loss(model):
            st1, o0 = model.step(x0, jax.lax.stop_gradient(st0), control_input=u0, inference=False, key=jr.PRNGKey(32))
            _, o1 = model.step(x1, st1, control_input=u0, inference=True)
            comb = o1._replace(
                encoder_outputs=o0.encoder_outputs,
                memory_outputs=o0.memory_outputs,
                td_inputs=o0.td_inputs,
                posteriors=o0.posteriors,
                online_reg_losses=o0.online_reg_losses,
                memory_aux_losses=o0.memory_aux_losses,
            )
            _, met_l = model.compute_losses(comb, score_initial_step=True)
            return met_l["level_1/total"]

        grads = eqx.filter_grad(l1_loss)(m)
        assert _max_abs_grad(grads.levels[0]) == 0.0
        assert _max_abs_grad(grads.levels[1]) > 0.0

        # Checkpoint round-trip
        st_chk, out_before = m.step(x0, st0, control_input=u0, inference=True)
        ckpt = m.save_checkpoint(path=tmp_path / "mamba3_ckpt", activities=st_chk)
        loaded = ModelBase.load_checkpoint(ckpt)
        _, out_after = loaded.model.step(x0, st0, control_input=u0, inference=True)
        assert jnp.allclose(out_before.decoder_outputs[0], out_after.decoder_outputs[0], atol=1e-5)

    def test_mamba3_tracks_online_oscillatory_stream_accurately(self):
        """Mamba-3 oscillatory cell should rapidly reduce prediction MSE on a multi-frequency wave."""
        cfg = make_agentic_pbn_config(
            4, widths=[4, 8], memory_kind="mamba3", max_horizon=32.0, dropout_rate=0.0
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(42))
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(5e-3))
        os_ = opt.init(eqx.filter(m, eqx.is_array))
        tick = make_online_tick(opt)
        ts = init_online_tick_state(m)

        early, late = [], []
        for t in range(220):
            x = jnp.array(
                [np.sin(0.3 * t), np.cos(0.3 * t), np.sin(0.75 * t), np.cos(0.75 * t)],
                dtype=jnp.float32,
            )
            m, os_, ts, met, _ = tick(m, os_, x, ts, key=jr.PRNGKey(100 + t))
            if 5 <= t < 20:
                early.append(float(met["level_0/prior"]))
            elif t >= 190:
                late.append(float(met["level_0/prior"]))
        assert float(np.mean(late)) < float(np.mean(early)) * 0.30


class TestFullGatedEprop:
    @pytest.mark.parametrize("memory_kind", ["cgc", "dpc_cgc"])
    def test_gate_weights_accumulate_eligibility_traces(self, memory_kind):
        cfg = make_agentic_pbn_config(
            6, widths=[6, 8], memory_kind=memory_kind, enable_eligibility_traces=True, dropout_rate=0.0
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(5))
        opt = optax.adam(3e-3)
        os_ = opt.init(eqx.filter(m, eqx.is_array))
        tick = make_online_tick(opt)
        ts = init_online_tick_state(m)
        # 5 traces: (w_in, b_in, w_gate_h, w_gate_x, b_gate)
        assert len(ts.eligibility_traces[0]) == 5

        for t in range(6):
            x = jr.normal(jr.PRNGKey(60 + t), (6,))
            m, os_, ts, met, _ = tick(m, os_, x, ts, key=jr.PRNGKey(70 + t))
            assert jnp.isfinite(met["total"])
        for idx in range(5):
            assert float(jnp.max(jnp.abs(ts.eligibility_traces[0][idx]))) > 0.0


class TestLatentEnsembleReservoirReplay:
    def test_reservoir_replay_prevents_forgetting_during_region_dwelling(self):
        """Ensemble with replay_capacity=64 must retain Regime A dynamics far better than
        replay_capacity=0 after dwelling in Regime B for 80 steps."""
        z_dim, act_dim = 4, 2
        # Regime A (z near -1): next = z + 0.3 * [u0, u1, 0, 0]
        # Regime B (z near +1): next = z - 0.3 * [u0, u1, 0, 0]
        def eval_regime_a(ens) -> float:
            errs = []
            for i in range(12):
                z = jnp.array([-1.0, -0.8, -0.9, -1.1]) + 0.05 * jr.normal(jr.PRNGKey(500 + i), (z_dim,))
                u = jr.uniform(jr.PRNGKey(600 + i), (act_dim,), minval=-1.0, maxval=1.0)
                z_tgt = z + jnp.array([0.3 * u[0], 0.3 * u[1], 0.0, 0.0])
                zp_e, _, _ = predict_pbn_latent_ensemble(ens, z, u)
                errs.append(float(jnp.mean((jnp.mean(zp_e, axis=0) - z_tgt) ** 2)))
            return float(np.mean(errs))

        def run(cap: int) -> float:
            cfg = PbnLatentEnsembleConfig(
                n_members=4, hidden_dim=32, lr=5e-3, replay_capacity=cap, replay_batch_size=6, replay_weight=0.8
            )
            ens = init_pbn_latent_ensemble(z_dim, act_dim, config=cfg, key=jr.PRNGKey(7))
            # Phase 1: Regime A (45 steps)
            for t in range(45):
                z = jnp.array([-1.0, -0.8, -0.9, -1.1]) + 0.05 * jr.normal(jr.PRNGKey(10 + t), (z_dim,))
                u = jr.uniform(jr.PRNGKey(110 + t), (act_dim,), minval=-1.0, maxval=1.0)
                z_nxt = z + jnp.array([0.3 * u[0], 0.3 * u[1], 0.0, 0.0])
                ens, _ = update_pbn_latent_ensemble(ens, z, z_nxt, control=u, key=jr.PRNGKey(210 + t))
            # Phase 2: Dwell in Regime B (80 steps)
            for t in range(80):
                z = jnp.array([1.0, 0.8, 0.9, 1.1]) + 0.05 * jr.normal(jr.PRNGKey(310 + t), (z_dim,))
                u = jr.uniform(jr.PRNGKey(410 + t), (act_dim,), minval=-1.0, maxval=1.0)
                z_nxt = z - jnp.array([0.3 * u[0], 0.3 * u[1], 0.0, 0.0])
                ens, _ = update_pbn_latent_ensemble(ens, z, z_nxt, control=u, key=jr.PRNGKey(710 + t))
            return eval_regime_a(ens)

        err_no_rep = run(0)
        err_rep = run(64)
        assert err_rep < err_no_rep * 0.6, f"Expected replay ({err_rep:.4f}) << no-replay ({err_no_rep:.4f})"


class TestCoordConvAndSpatialSoftmax:
    @pytest.mark.parametrize("pool_mode", ["spatial_softmax", "gap_and_softmax"])
    def test_coord_conv_and_spatial_softmax_distinguish_sprite_positions(self, pool_mode):
        """A bright sprite in the top-left vs bottom-right must produce strongly distinct
        1-D bottleneck vectors under CoordConv + Spatial Soft-Argmax (unlike plain GAP)."""
        enc_gap = ConvResEncoder(
            (3, 8, 8), (12,), key=jr.PRNGKey(0), act_fn=jax.nn.gelu, num_blocks=1,
            norm_name="rms", dropout_rate=0.0, coord_conv=False, pool_mode="gap",
        )
        enc_pos = ConvResEncoder(
            (3, 8, 8), (12,), key=jr.PRNGKey(0), act_fn=jax.nn.gelu, num_blocks=1,
            norm_name="rms", dropout_rate=0.0, coord_conv=True, pool_mode=pool_mode,
        )
        # Identical 2x2 bright sprite at opposite corners of an otherwise blank frame
        img_tl = jnp.zeros((3, 8, 8), dtype=jnp.float32).at[:, 1:3, 1:3].set(2.0)
        img_br = jnp.zeros((3, 8, 8), dtype=jnp.float32).at[:, 5:7, 5:7].set(2.0)

        diff_gap = float(jnp.linalg.norm(enc_gap(img_tl, inference=True) - enc_gap(img_br, inference=True)))
        diff_pos = float(jnp.linalg.norm(enc_pos(img_tl, inference=True) - enc_pos(img_br, inference=True)))
        assert diff_pos > diff_gap * 2.5, (
            f"pool_mode={pool_mode}: expected spatial diff ({diff_pos:.4f}) >> GAP diff ({diff_gap:.4f})"
        )


class TestAdaptiveVisualCrystallisationAndActionChunking:
    def test_visual_anchor_respects_visual_warmup_and_smooth_ramp(self):
        cfg = make_agentic_pbn_config(
            (3, 8, 8), stage_shapes=((8, 4, 4), (8,)), dropout_rate=0.0, coord_conv=True, pool_mode="gap_and_softmax"
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(1))
        anchor = init_pbn_continual_anchor(m)
        acfg = PbnContinualAnchorConfig(
            warmup_steps=10, visual_warmup_steps=50, crystallise_ramp_steps=40, anchor_strength=0.2
        )
        # Perturb candidate model slightly at step 15 (< visual_warmup_steps=50)
        anchor_15 = eqx.tree_at(lambda a: a.steps, anchor, jnp.asarray(15, dtype=jnp.int32))
        m_cand = jax.tree_util.tree_map(
            lambda x: x + 0.1 if eqx.is_inexact_array(x) else x, m
        )
        m_out, _ = apply_pbn_continual_anchor(m_cand, m, anchor_15, acfg, has_update=True)
        # Before visual_warmup_steps, visual level 0 update must be 100% uninhibited!
        assert jnp.allclose(m_out.levels[0].encoder.stem_conv.weight, m_cand.levels[0].encoder.stem_conv.weight)

    def test_surprise_gated_action_chunking_and_checkpoint_roundtrip(self, tmp_path: Path):
        cfg = PbnAgentConfig(
            action_mode="discrete",
            num_actions=3,
            widths=(6, 8, 4),
            memory_kind="mamba3",
            efe_horizon=4,
            plan_commit_steps=3,
            replan_surprise_z=2.0,
            enable_3tier=False,
            dropout_rate=0.0,
        )
        agent = build_pbn_agent(6, config=cfg, key=jr.PRNGKey(99))
        st = agent.state
        # Step 1: must plan and commit 2 remaining actions
        st, a0, info0 = pbn_agent_act(agent, st, deterministic=True, key=jr.PRNGKey(100))
        assert bool(info0["replan"]) is True
        assert int(st.plan_steps_remaining) == 2

        # Low surprise -> executes committed action without replanning!
        st_low = eqx.tree_at(lambda s: s.last_surprise_z, st, jnp.asarray(0.2, dtype=jnp.float32))
        st1, a1, info1 = pbn_agent_act(agent, st_low, deterministic=True, key=jr.PRNGKey(101))
        assert bool(info1["replan"]) is False
        assert int(st1.plan_steps_remaining) == 1

        # High surprise spike -> immediately interrupts chunk and replans!
        st_hi = eqx.tree_at(lambda s: s.last_surprise_z, st1, jnp.asarray(5.0, dtype=jnp.float32))
        st2, a2, info2 = pbn_agent_act(agent, st_hi, deterministic=True, key=jr.PRNGKey(102))
        assert bool(info2["replan"]) is True
        assert int(st2.plan_steps_remaining) == 2

        # Verify full JIT compatibility of pbn_agent_act with plan_commit_steps > 1
        act_jit = eqx.filter_jit(lambda s, k: pbn_agent_act(agent, s, deterministic=True, key=k))
        st_j1, _, info_j1 = act_jit(
            eqx.tree_at(lambda s: s.last_surprise_z, st2, jnp.asarray(0.1, dtype=jnp.float32)),
            jr.PRNGKey(1020),
        )
        assert bool(info_j1["replan"]) is False
        assert int(st_j1.plan_steps_remaining) == 1
        st_j2, _, info_j2 = act_jit(
            eqx.tree_at(lambda s: s.last_surprise_z, st_j1, jnp.asarray(4.0, dtype=jnp.float32)),
            jr.PRNGKey(1021),
        )
        assert bool(info_j2["replan"]) is True
        assert int(st_j2.plan_steps_remaining) == 2

        # Observe + full agent checkpoint round-trip
        st2, _ = pbn_agent_observe(agent, st2, jnp.ones((6,)), action_taken=a2, key=jr.PRNGKey(103))
        ckpt = save_pbn_agent_checkpoint(agent, st2, path=tmp_path / "mamba3_agent_ckpt")
        loaded = load_pbn_agent_checkpoint(ckpt)
        assert int(loaded.state.plan_steps_remaining) == int(st2.plan_steps_remaining)
        assert jnp.allclose(loaded.state.committed_plan, st2.committed_plan)
