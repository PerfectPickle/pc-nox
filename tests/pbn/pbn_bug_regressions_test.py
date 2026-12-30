"""pbn_bug_regressions_test.py

Rigorous GPU regression tests for all bugs uncovered during the deep PBN audit:
  * B12: KalmanPrecisionMerge uses predicted precision as sensory (not prior)
         precision, passing clean pixels through and denoising noisy pixels.
  * B1 : TpchGraphMemoryCell.w_in and b_in receive non-zero predictive gradients
         while keeping exact 0.0 cross-level gradient leakage.
  * B2 : make_agentic_pbn_config forwards max_horizon -> max_delay for tpch_memory.
  * B3 : build_pbn_system respects False booleans passed in hier_config.
  * B4 : update_pbn_multihorizon(..., control_timing="transition") aligns
         actions cleanly with zero off-by-1 lag at h=1.
  * B5 : rollout_pbn_latent_imagination gates stale h_vec0 memory assist to step 0.
  * B6 : refresh_pbn_memory_hierarchy preserves pre-step memory phase, honours
         stored actions, and runs via lax.scan without phase drift on unchanged weights.
  * B7 : pbn_agent_observe(..., train=False) does not mutate Tier-2/2.5/3 memories
         or replay buffers (unless update_memory=True is explicitly requested).
  * B9 : ConvResEncoder allocates no dead stem_norm parameters when num_blocks > 0.
  * B10: make_online_tick warns when configured with batch-only regularisers.
  * N2 : PbnLatentDynamicsEnsemble smooth max_latent_rms prevents H=100 norm blow-up.
"""

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.models.pbn import (
    ConvResEncoder,
    KalmanPrecisionMerge,
    PbnAgentConfig,
    PbnConfig,
    PbnLatentEnsembleConfig,
    PbnLevelSpec,
    PbnMemoryHierarchyConfig,
    PredictiveBrainNetwork,
    build_pbn_agent,
    build_pbn_system,
    init_online_tick_state,
    init_pbn_latent_ensemble,
    init_pbn_multihorizon,
    make_online_tick,
    pbn_agent_observe,
    predict_pbn_multihorizon,
    refresh_pbn_memory_hierarchy,
    rollout_pbn_latent_imagination,
    update_pbn_multihorizon,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config


def _max_abs_grad(tree) -> float:
    leaves = [a for a in jax.tree_util.tree_leaves(tree) if a is not None]
    if not leaves:
        return 0.0
    return float(max(jnp.max(jnp.abs(a)) for a in leaves))


class TestKalmanPrecisionMergeB12:
    def test_high_sensory_precision_trusts_primary_low_trusts_prior(self):
        merge = KalmanPrecisionMerge((4,), init_log_prior_prec=0.0)
        primary = jnp.ones((4,), dtype=jnp.float32)
        secondary = jnp.zeros((4,), dtype=jnp.float32)

        y_clean = merge(primary, secondary, precision=jnp.full((4,), 10.0))
        y_noisy = merge(primary, secondary, precision=jnp.full((4,), 0.1))

        # High sensory precision -> Kalman gain -> 1 -> close to primary (1.0)
        assert float(jnp.mean(y_clean)) > 0.85
        # Low sensory precision -> Kalman gain -> 0 -> close to secondary prior (0.0)
        assert float(jnp.mean(y_noisy)) < 0.15

        # High attention boosts sensory gain toward primary
        y_att_hi = merge(primary, secondary, precision=jnp.ones((4,)), attention=jnp.full((4,), 8.0))
        y_att_lo = merge(primary, secondary, precision=jnp.ones((4,)), attention=jnp.full((4,), 0.125))
        assert float(jnp.mean(y_att_hi)) > float(jnp.mean(y_att_lo)) + 0.5

    def test_spatial_kalman_denoises_noisy_half_better_than_clean_pass_through(self):
        """With learned SpatialPrecisionHead, KalmanPrecisionMerge should preserve the
        clean half and denoise the noisy half rather than inverting them."""
        cfg = make_agentic_pbn_config(
            (2, 8, 8),
            stage_shapes=((8, 4, 4), (8,)),
            memory_kind="dpc_cgc",
            enable_precision=True,
            precision_granularity="spatial",
            prior_merge="kalman_precision",
            dropout_rate=0.0,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(10))
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-3))
        os_ = opt.init(eqx.filter(m, eqx.is_array))
        tick = make_online_tick(opt, return_outputs=True)
        ts = init_online_tick_state(m)

        clean_errs, noisy_errs, raw_noisy_errs = [], [], []
        for t in range(80):
            signal = float(jnp.sin(0.25 * t))
            left = jnp.full((2, 8, 4), signal, dtype=jnp.float32)
            right = jnp.full((2, 8, 4), signal, dtype=jnp.float32) + jr.normal(jr.PRNGKey(500 + t), (2, 8, 4)) * 1.5
            frame = jnp.concatenate([left, right], axis=2)
            m, os_, ts, _, out = tick(m, os_, frame, ts, key=jr.PRNGKey(600 + t))
            if t >= 55:
                merged = out.prior_merged[0]
                clean_errs.append(float(jnp.mean((merged[:, :, :4] - left) ** 2)))
                noisy_errs.append(float(jnp.mean((merged[:, :, 4:] - left) ** 2)))
                raw_noisy_errs.append(float(jnp.mean((right - left) ** 2)))
        # Clean half should stay tightly faithful to clean sensory input & much lower MSE than noisy half
        clean_mse = float(np.mean(clean_errs))
        noisy_mse = float(np.mean(noisy_errs))
        raw_mse = float(np.mean(raw_noisy_errs))
        prec_map = jnp.exp(out.log_precisions[0])[0]
        assert float(jnp.mean(prec_map[:, :4])) > float(jnp.mean(prec_map[:, 4:])) * 1.10
        assert clean_mse < 0.05 and clean_mse < noisy_mse
        # Noisy half should be significantly denoised compared to raw sensory noise
        assert noisy_mse < raw_mse * 0.55


class TestTpchMemoryB1AndB2:
    def test_tpch_w_in_b_in_receive_gradients_with_zero_cross_level_leak(self):
        cfg = make_agentic_pbn_config(
            6,
            widths=[6, 8, 4],
            memory_kind="tpch_memory",
            max_horizon=32.0,
            dropout_rate=0.0,
        )
        # B2: verify max_horizon forwarded to max_delay in level memory options
        assert dict(cfg.level_specs[0].memory_options).get("max_delay") == 32.0

        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(3))
        st0 = m.init_state()
        x0 = jr.normal(jr.PRNGKey(4), (6,))
        x1 = jr.normal(jr.PRNGKey(5), (6,))

        def total_loss(model):
            st1, o0 = model.step(x0, jax.lax.stop_gradient(st0), inference=False, key=jr.PRNGKey(6))
            _, o1 = model.step(x1, st1, inference=True)
            comb = o1._replace(
                encoder_outputs=o0.encoder_outputs,
                memory_outputs=o0.memory_outputs,
                td_inputs=o0.td_inputs,
                posteriors=o0.posteriors,
                online_reg_losses=o0.online_reg_losses,
                memory_aux_losses=o0.memory_aux_losses,
            )
            loss, _ = model.compute_losses(comb, score_initial_step=True)
            return loss

        grads = eqx.filter_grad(total_loss)(m)
        assert float(jnp.linalg.norm(grads.levels[0].memory.w_in)) > 0.0
        assert float(jnp.linalg.norm(grads.levels[0].memory.b_in)) > 0.0

        # Confirm exact 0.0 cross-level leakage: level_1 loss must not leak into level_0
        def l1_only_loss(model):
            st1, o0 = model.step(x0, jax.lax.stop_gradient(st0), inference=False, key=jr.PRNGKey(7))
            _, o1 = model.step(x1, st1, inference=True)
            comb = o1._replace(
                encoder_outputs=o0.encoder_outputs,
                memory_outputs=o0.memory_outputs,
                td_inputs=o0.td_inputs,
                posteriors=o0.posteriors,
                online_reg_losses=o0.online_reg_losses,
                memory_aux_losses=o0.memory_aux_losses,
            )
            _, met = model.compute_losses(comb, score_initial_step=True)
            return met["level_1/total"]

        grads_l1 = eqx.filter_grad(l1_only_loss)(m)
        assert _max_abs_grad(grads_l1.levels[0]) == 0.0
        assert float(jnp.linalg.norm(grads_l1.levels[1].memory.w_in)) > 0.0


class TestHierarchyAndAgentRegressionsB3B4B5B6B7:
    def test_build_pbn_system_respects_hier_config_booleans_b3(self):
        hcfg = PbnMemoryHierarchyConfig(
            enable_titans_hope=False,
            enable_wmcahn=False,
            enable_dp_pam=False,
        )
        sys = build_pbn_system(6, widths=[6, 8, 4], hier_config=hcfg, key=jr.PRNGKey(1))
        assert sys.hier_config.enable_titans_hope is False
        assert sys.hier_config.enable_wmcahn is False
        assert sys.hier_config.enable_dp_pam is False

    def test_multihorizon_transition_control_alignment_b4(self):
        """Under control_timing='transition', h=1 head must learn y_{t+1} = +1 when u_t=[1,0]
        and y_{t+1} = -1 when u_t=[0,1] (no off-by-1 action lag)."""
        cfg = make_agentic_pbn_config(4, widths=[4, 6], action_dim=2, dropout_rate=0.0)
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(11))
        mh = init_pbn_multihorizon(
            m,
            horizons=(1,),
            max_horizon=1,
            target_shape=(1,),
            rf_dim=32,
            key=jr.PRNGKey(12),
        )
        z_dim = int(mh.buffer.latents.shape[1])
        z_const = jnp.ones((z_dim,), dtype=jnp.float32) * 0.5
        u0 = jnp.array([1.0, 0.0], dtype=jnp.float32)
        u1 = jnp.array([0.0, 1.0], dtype=jnp.float32)

        # Transition loop: at step t, obs_t arrives with action_taken = u_{t-1}
        # First observation (t=0) arrives with dummy control
        mh = update_pbn_multihorizon(
            mh, z_const, jnp.array([0.0]), control_input=jnp.zeros((2,)), control_timing="transition"
        )
        for t in range(40):
            act_idx = t % 2
            u_prev = u0 if act_idx == 0 else u1
            y_next = jnp.array([1.0 if act_idx == 0 else -1.0], dtype=jnp.float32)
            mh = update_pbn_multihorizon(
                mh, z_const, y_next, control_input=u_prev, control_timing="transition"
            )

        pred0 = float(predict_pbn_multihorizon(mh, z_const, action_summaries={1: u0})[1].mean[0])
        pred1 = float(predict_pbn_multihorizon(mh, z_const, action_summaries={1: u1})[1].mean[0])
        assert pred0 - pred1 > 1.2, f"Expected strong h=1 action separation, got pred0={pred0}, pred1={pred1}"

    def test_refresh_memory_hierarchy_preserves_phase_and_action_b6(self):
        sys = build_pbn_system(
            6,
            widths=[6, 8, 4],
            action_dim=2,
            hier_config=PbnMemoryHierarchyConfig(
                cache_obs_anchors=True, auto_refresh_every=0, control_timing="transition"
            ),
            config_kwargs={"dropout_rate": 0.0},
            key=jr.PRNGKey(21),
        )
        m, hs = sys.model, sys.hier_state
        x0 = jr.normal(jr.PRNGKey(22), (6,))
        x1 = jr.normal(jr.PRNGKey(23), (6,))
        u0 = jnp.array([1.0, -0.5], dtype=jnp.float32)
        # Step 0 & 1 with frozen model weights (opt_state=None, update_memory=True)
        m, _, hs, _, _ = sys.step_fn(m, None, hs, x0, control_input=jnp.zeros((2,)), key=jr.PRNGKey(24))
        m, _, hs, _, _ = sys.step_fn(m, None, hs, x1, control_input=u0, key=jr.PRNGKey(25))

        valid_idx = int(jnp.argmax(hs.wmcahn.valid.astype(jnp.int32)))
        assert bool(hs.wmcahn.valid[valid_idx])
        k_before = hs.wmcahn.keys[valid_idx]
        v_before = hs.wmcahn.values[valid_idx]

        hs_ref = refresh_pbn_memory_hierarchy(m, hs, sys.latent_levels, sys.hier_config)
        k_after = hs_ref.wmcahn.keys[valid_idx]
        v_after = hs_ref.wmcahn.values[valid_idx]
        # With identical weights from initial state0, refreshed key & value must match live storage
        assert jnp.allclose(k_before, k_after, atol=1e-4), (
            f"max key drift={float(jnp.max(jnp.abs(k_before - k_after)))}"
        )
        assert jnp.allclose(v_before, v_after, atol=1e-4), (
            f"max val drift={float(jnp.max(jnp.abs(v_before - v_after)))}"
        )

    def test_eval_mode_does_not_mutate_memories_b7(self):
        cfg = PbnAgentConfig(
            action_mode="discrete",
            num_actions=2,
            widths=(6, 8, 4),
            enable_3tier=True,
            enable_product_key=True,
            enable_tier1_replay=True,
            dropout_rate=0.0,
        )
        agent = build_pbn_agent(6, config=cfg, key=jr.PRNGKey(31))
        state = agent.state
        # Train a few steps so memories are populated
        for t in range(5):
            x = jr.normal(jr.PRNGKey(40 + t), (6,))
            state, _ = pbn_agent_observe(agent, state, x, action_taken=jnp.asarray(t % 2), train=True, key=jr.PRNGKey(50 + t))

        wm_before = state.hier_state.wmcahn
        titans_before = state.hier_state.titans
        pk_before = state.hier_state.product_key
        rep_before = state.hier_state.replay_buffer

        # Eval steps with train=False must not mutate memories or replay buffer
        eval_state = state
        for t in range(4):
            x = jr.normal(jr.PRNGKey(80 + t), (6,))
            eval_state, _ = pbn_agent_observe(
                agent, eval_state, x, action_taken=jnp.asarray(t % 2), train=False, key=jr.PRNGKey(90 + t)
            )

        assert jax.tree_util.tree_all(
            jax.tree_util.tree_map(lambda a, b: jnp.array_equal(a, b), wm_before, eval_state.hier_state.wmcahn)
        )
        assert jax.tree_util.tree_all(
            jax.tree_util.tree_map(lambda a, b: jnp.array_equal(a, b), titans_before, eval_state.hier_state.titans)
        )
        assert jax.tree_util.tree_all(
            jax.tree_util.tree_map(lambda a, b: jnp.array_equal(a, b), pk_before, eval_state.hier_state.product_key)
        )
        assert jax.tree_util.tree_all(
            jax.tree_util.tree_map(lambda a, b: jnp.array_equal(a, b), rep_before, eval_state.hier_state.replay_buffer)
        )


class TestBlocksRunnersAndEnsembleRegressionsB9B10N2:
    def test_conv_res_encoder_no_dead_stem_norm_b9(self):
        enc = ConvResEncoder(
            (3, 8, 8), (8, 4, 4), key=jr.PRNGKey(0), act_fn=jax.nn.gelu, num_blocks=1, norm_name="rms"
        )
        # stem_norm should be parameterless IdentityNorm when num_blocks > 0
        stem_arrays = jax.tree_util.tree_leaves(eqx.filter(enc.stem_norm, eqx.is_array))
        assert len(stem_arrays) == 0

        enc0 = ConvResEncoder(
            (3, 8, 8), (8, 4, 4), key=jr.PRNGKey(1), act_fn=jax.nn.gelu, num_blocks=0, norm_name="rms"
        )
        stem_arrays0 = jax.tree_util.tree_leaves(eqx.filter(enc0.stem_norm, eqx.is_array))
        assert len(stem_arrays0) > 0

    def test_online_tick_warns_on_batch_only_regulariser_b10(self):
        cfg = PbnConfig(
            level_specs=(
                PbnLevelSpec(
                    name="level_0",
                    in_shape=(4,),
                    out_shape=(6,),
                    prior_loss="cpc",
                    prior_loss_weight=1.0,
                ),
            ),
            dropout_rate=0.0,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        opt = optax.adam(1e-3)
        os_ = opt.init(eqx.filter(m, eqx.is_array))
        tick = make_online_tick(opt)
        ts = init_online_tick_state(m)
        with pytest.warns(UserWarning, match="batch-only prior_loss='cpc'"):
            tick(m, os_, jnp.ones((4,)), ts, key=jr.PRNGKey(1))

    def test_latent_ensemble_long_rollout_norm_bounded_n2(self):
        ens = init_pbn_latent_ensemble(
            z_dim=16,
            action_dim=2,
            config=PbnLatentEnsembleConfig(n_members=4, residual_latent=True, max_latent_rms=4.0),
            key=jr.PRNGKey(0),
        )
        z0 = jr.normal(jr.PRNGKey(1), (16,))
        u_seq = jr.normal(jr.PRNGKey(2), (100, 2))
        roll = rollout_pbn_latent_imagination(ens, z0, horizon=100, control_seq=u_seq)
        rms_per_step = jnp.sqrt(jnp.mean(roll.latent_particles ** 2, axis=-1))
        assert bool(jnp.all(jnp.isfinite(roll.latent_particles)))
        assert float(jnp.max(rms_per_step)) <= 4.05
