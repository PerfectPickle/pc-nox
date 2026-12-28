"""pbn_hierarchy_and_agentic_test.py

Rigorous tests for Phase 3–4 PBN 3-Tier Memory Hierarchy, Multi-Horizon
Continual Bayesian Forecasting, MC-Dropout Imagination Rollouts, Active
Inference Expected Free Energy (EFE), and Continual Bayesian Action Control.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.models.graph.bayesian_heads import (
    BayesianHeadConfig,
    init_bayesian_linear_head,
    update_bayesian_linear_head,
)
from pc_nox.models.pbn import (
    PbnEFEWeights,
    PbnMemoryHierarchyConfig,
    PredictiveBrainNetwork,
    build_pbn_system,
    compute_pbn_efe,
    extract_pbn_belief,
    init_pbn_bayesian_controller,
    init_pbn_multihorizon,
    load_pbn_system_checkpoint,
    pack_pbn_context,
    plan_pbn_continuous_efe,
    plan_pbn_discrete_efe,
    predict_pbn_multihorizon,
    refresh_pbn_memory_hierarchy,
    reset_pbn_hierarchy_episode,
    rollout_pbn_imagination,
    save_pbn_system_checkpoint,
    select_pbn_bayesian_action,
    update_pbn_bayesian_controller,
    update_pbn_multihorizon,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config


class TestPbnThreeTierMemoryHierarchy:
    def test_one_shot_aliased_sequence_recall_beats_tier1(self):
        """3-tier PBN hierarchy (with de-aliased keys + SIGReg-matched ridge) must
        recall an aliased sequence `A -> B -> C -> B -> D -> E` far better than Tier 1."""
        pats = jr.normal(jr.PRNGKey(101), (5, 8))
        pats = pats / jnp.linalg.norm(pats, axis=-1, keepdims=True) * jnp.sqrt(8.0)
        seq = jnp.stack([pats[i] for i in ([0, 1, 2, 1, 3, 4] * 4)], axis=0)

        sys = build_pbn_system(
            8,
            widths=[8, 12, 8],
            memory_kind="dpc_cgc",
            enable_eligibility_traces=True,
            max_horizon=16.0,
            learning_rate=3e-3,
            config_kwargs={"dropout_rate": 0.0},
            key=jr.PRNGKey(1),
        )
        m, os_, hs = sys.model, sys.opt_state, sys.hier_state
        t1_pass2, comb_pass2 = [], []
        for t in range(seq.shape[0]):
            m, os_, hs, met, _ = sys.step_fn(m, os_, hs, seq[t], key=jr.PRNGKey(100 + t))
            if 6 <= t < 18:
                t1_pass2.append(float(met["tier1_mse"]))
                comb_pass2.append(float(met["combined_mse"]))
        assert np.mean(comb_pass2) < np.mean(t1_pass2) * 0.75
        assert float(met["tier3_valid_slots"]) >= 4.0

    def test_spatial_conv_system_and_all_optional_extensions(self):
        """3-tier PBN works on 3-D RGB inputs with DP-PAM, Product-Key, and StratifiedNovelty."""
        sys = build_pbn_system(
            (3, 8, 8),
            n_levels=2,
            action_dim=2,
            intero_dim=1,
            enable_precision=True,
            enable_dp_pam=True,
            enable_product_key=True,
            enable_stratified_novelty=True,
            key=jr.PRNGKey(2),
        )
        m, os_, hs = sys.model, sys.opt_state, sys.hier_state
        for t in range(4):
            x = jr.normal(jr.PRNGKey(200 + t), (3, 8, 8))
            u = jnp.array([1.0, -0.5])
            m, os_, hs, met, _ = sys.step_fn(
                m, os_, hs, x, control_input=u, intero_target=jnp.array([0.2]), key=jr.PRNGKey(300 + t)
            )
            assert jnp.isfinite(met["combined_mse"])
            assert jnp.isfinite(met["vigilance_scale"])

    def test_episode_reset_drift_refresh_and_checkpoint_roundtrip(self, tmp_path: Path):
        sys = build_pbn_system(
            8,
            widths=[8, 10, 6],
            action_dim=2,
            enable_dp_pam=True,
            enable_product_key=True,
            enable_stratified_novelty=True,
            key=jr.PRNGKey(3),
        )
        m, os_, hs = sys.model, sys.opt_state, sys.hier_state
        for t in range(5):
            x = jr.normal(jr.PRNGKey(400 + t), (8,))
            u = jax.nn.one_hot(t % 2, 2)
            m, os_, hs, _, _ = sys.step_fn(m, os_, hs, x, control_input=u, key=jr.PRNGKey(500 + t))

        slots_before = int(jnp.sum(hs.wmcahn.valid))
        assert slots_before >= 2

        # Episode reset clears transient tick_state but preserves Tier-3 slots
        hs_ep = reset_pbn_hierarchy_episode(hs, m, sys.latent_levels, sys.hier_config)
        assert not bool(hs_ep.tick_state.has_prev)
        assert int(jnp.sum(hs_ep.wmcahn.valid)) == slots_before

        # Drift refresh re-encodes valid anchors cleanly
        hs_ref = refresh_pbn_memory_hierarchy(m, hs, sys.latent_levels, sys.hier_config)
        assert int(jnp.sum(hs_ref.wmcahn.valid)) == slots_before
        assert jnp.all(jnp.isfinite(hs_ref.wmcahn.keys))

        # Full checkpoint round-trip
        ckpt = save_pbn_system_checkpoint(
            m, hs_ref, sys.latent_levels, sys.hier_config,
            path=tmp_path / "pbn_sys_ckpt",
            metadata={"tag": "unit_test"},
            opt_state=os_,
        )
        loaded = load_pbn_system_checkpoint(ckpt, optim=sys.param_optim)
        assert loaded.latent_levels == sys.latent_levels
        assert loaded.metadata["tag"] == "unit_test"
        assert jnp.allclose(loaded.hier_state.wmcahn.keys, hs_ref.wmcahn.keys)
        assert jnp.allclose(loaded.hier_state.prev_z, hs_ref.prev_z)


class TestMultiHorizonAndActiveInference:
    def test_multihorizon_zero_leakage_accuracy_and_ood_ig(self):
        cfg = make_agentic_pbn_config(4, widths=[4, 8, 4], memory_kind="dpc_cgc", dropout_rate=0.0)
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(10))
        mh = init_pbn_multihorizon(m, horizons=(1, 2, 4), forgetting=1.0, key=jr.PRNGKey(11))

        # Push 1 tick in episode 0, then switch to episode 1 -> horizon-1 update must be skipped on ep boundary!
        st = m.init_state()
        x0 = jnp.array([1.0, 0.0, -1.0, 0.5])
        st, out0 = m.step(x0, st, inference=True)
        z0 = pack_pbn_context(out0, m, mh.latent_levels, mh.hier_config)
        mh1 = update_pbn_multihorizon(mh, z0, x0, episode_id=jnp.asarray(0))
        mh2 = update_pbn_multihorizon(mh1, z0, x0 * 5.0, episode_id=jnp.asarray(1))
        # Count of head[0] should still be 0 because episode changed!
        assert float(mh2.bayes_heads[0].count) == 0.0

        # Train on periodic signal in episode 2
        t_arr = np.arange(80, dtype=np.float32)
        seq = jnp.asarray(
            np.stack([np.sin(0.3 * t_arr + 0.5 * j) for j in range(4)], axis=-1).astype(np.float32)
        )
        st = m.init_state()
        for t in range(80):
            st, out = m.step(seq[t], st, inference=True)
            z = pack_pbn_context(out, m, mh.latent_levels, mh.hier_config)
            mh = update_pbn_multihorizon(mh, z, seq[t], episode_id=jnp.asarray(2))

        # Evaluate h=4 against persistence & check OOD param_ig > in-dist param_ig
        fc_in = predict_pbn_multihorizon(mh, z)
        fc_ood = predict_pbn_multihorizon(mh, jnp.ones_like(z) * 5.0)
        assert float(fc_ood[4].param_ig) > float(fc_in[4].param_ig)
        # Check forecast accuracy at h=4 on test pass
        errs, pers = [], []
        st = m.init_state()
        for t in range(70):
            st, out = m.step(seq[t], st, inference=True)
            z = pack_pbn_context(out, m, mh.latent_levels, mh.hier_config)
            if t >= 15:
                fc = predict_pbn_multihorizon(mh, z)
                errs.append(float(jnp.mean((fc[4].mean - seq[t + 4]) ** 2)))
                pers.append(float(jnp.mean((seq[t] - seq[t + 4]) ** 2)))
        assert np.mean(errs) < np.mean(pers) * 0.25

    def test_imagination_rollout_efe_and_planners(self):
        cfg = make_agentic_pbn_config(
            6,
            widths=[6, 8, 4],
            memory_kind="dpc_cgc",
            action_dim=3,
            intero_dim=2,
            enable_precision=True,
            dropout_rate=0.15,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(20))
        st = m.init_state()
        x0 = jr.normal(jr.PRNGKey(21), (6,))
        st, _ = m.step(x0, st, control_input=jnp.zeros(3), inference=True)

        # Deterministic rollout -> exact zero MC variance & mc_epistemic_ig
        ro_det = rollout_pbn_imagination(
            m, st, horizon=3, control_seq=jnp.zeros((3, 3)), x_init=x0, n_particles=4, mc_dropout=False, key=jr.PRNGKey(22)
        )
        assert float(jnp.max(ro_det.obs_mc_var)) == 0.0
        efe_det = compute_pbn_efe(ro_det, obs_preference=jnp.zeros(6), intero_preference=jnp.zeros(2))
        assert float(efe_det.mc_epistemic_ig) == pytest.approx(0.0, abs=1e-7)

        # Stochastic MC-dropout rollout + Bayesian reward head -> positive mc_epistemic_ig & param_ig
        ro_mc = rollout_pbn_imagination(
            m, st, horizon=3, control_seq=jnp.zeros((3, 3)), x_init=x0, n_particles=8, mc_dropout=True, key=jr.PRNGKey(23)
        )
        assert float(jnp.mean(ro_mc.obs_mc_var)) > 0.0
        b_head, b_cfg = init_bayesian_linear_head(4, 1, BayesianHeadConfig())
        efe_mc = compute_pbn_efe(
            ro_mc,
            obs_preference=jnp.zeros(6),
            intero_preference=jnp.zeros(2),
            bayesian_reward_head=(b_head, b_cfg),
        )
        assert float(efe_mc.mc_epistemic_ig) > 0.0
        assert float(efe_mc.param_ig) > 0.0
        assert jnp.isfinite(efe_mc.total_efe)

        # Discrete planner: exact enumeration (3^2 = 9 <= 64)
        res_exact = plan_pbn_discrete_efe(
            m, st, num_actions=3, horizon=2, x_init=x0, n_particles=4,
            obs_preference=jnp.ones(6), key=jr.PRNGKey(24),
        )
        assert 0 <= int(res_exact.action) < 3
        assert jnp.isclose(jnp.sum(res_exact.action_probs), 1.0, atol=1e-5)

        # Discrete planner: warm-started CEM path (max_exact_policies=4 forces CEM)
        res_cem1 = plan_pbn_discrete_efe(
            m, st, num_actions=3, horizon=2, x_init=x0, n_particles=3,
            max_exact_policies=4, n_cem_samples=8, n_cem_elites=3, n_cem_iters=2,
            obs_preference=jnp.ones(6), key=jr.PRNGKey(25),
        )
        assert res_cem1.cem_state is not None and bool(res_cem1.cem_state.initialized)
        res_cem2 = plan_pbn_discrete_efe(
            m, st, num_actions=3, horizon=2, x_init=x0, n_particles=3,
            max_exact_policies=4, n_cem_samples=8, n_cem_elites=3, n_cem_iters=1,
            cem_state=res_cem1.cem_state, obs_preference=jnp.ones(6), key=jr.PRNGKey(26),
        )
        assert 0 <= int(res_cem2.action) < 3

        # Continuous CEM planner respects bounds [-0.5, 0.5]
        res_cont = plan_pbn_continuous_efe(
            m, st, horizon=2, x_init=x0, action_low=-0.5, action_high=0.5,
            n_particles=3, n_samples=8, n_elites=3, n_iters=2,
            obs_preference=jnp.ones(6), key=jr.PRNGKey(27),
        )
        assert res_cont.action.shape == (3,)
        assert float(jnp.max(jnp.abs(res_cont.action))) <= 0.5 + 1e-6

    def test_bayesian_action_controller_escapes_dark_room(self):
        """Epistemic parameter IG must drive `PbnBayesianActionController` to discover
        an unexplored high-reward action instead of staying trapped on a familiar low-reward action."""
        rewards = jnp.array([0.1, -0.5, 1.0])
        z0 = jnp.ones((6,)) * 0.5

        def run(w_ig: float) -> int:
            ctrl = init_pbn_bayesian_controller(6, num_actions=3, horizons=(1,), use_random_features=False, key=jr.PRNGKey(30))
            for _ in range(8):
                ctrl = update_pbn_bayesian_controller(ctrl, z0, jnp.asarray(0), jnp.array([0.1]), episode_id=jnp.asarray(0))
                ctrl = update_pbn_bayesian_controller(ctrl, z0, jnp.asarray(0), jnp.array([0.1]), episode_id=jnp.asarray(0))
            treasure_picks = 0
            for _ in range(15):
                a, _, _, _ = select_pbn_bayesian_action(ctrl, z0, epistemic_weight=w_ig, deterministic=True)
                ai = int(a)
                if ai == 2:
                    treasure_picks += 1
                r = rewards[ai]
                ctrl = update_pbn_bayesian_controller(ctrl, z0, a, jnp.array([r]), episode_id=jnp.asarray(0))
                ctrl = update_pbn_bayesian_controller(ctrl, z0, a, jnp.array([r]), episode_id=jnp.asarray(0))
            return treasure_picks

        assert run(0.0) == 0, "Greedy pragmatic controller should remain stuck in Dark Room"
        assert run(1.5) >= 12, "Active Inference controller with epistemic IG must escape Dark Room"

    def test_extract_pbn_belief_shapes_and_finiteness(self):
        img = jr.normal(jr.PRNGKey(51), (3, 42, 42))
        y_prior = jr.normal(jr.PRNGKey(52), (3, 42, 42))
        intero = jnp.array([0.2, 0.5, 0.9], dtype=jnp.float32)
        z = jr.normal(jr.PRNGKey(53), (32,))

        b_3d = extract_pbn_belief(
            img, img, y_prior, intero, z, rgb_pool_shape=(14, 14), err_pool_shape=(7, 7)
        )
        assert b_3d.shape == (3 * 14 * 14 + 7 * 7 + 3 + 32,)
        assert bool(jnp.all(jnp.isfinite(b_3d)))

        v = jr.normal(jr.PRNGKey(54), (8,))
        v_p = jr.normal(jr.PRNGKey(55), (8,))
        b_1d = extract_pbn_belief(v, v, v_p, intero=intero, pbn_latent=z)
        assert b_1d.shape == (8 + 8 + 3 + 32,)
        assert bool(jnp.all(jnp.isfinite(b_1d)))

    def test_hierarchy_train_eval_state_parity_under_transition_timing(self):
        """Train (zero-LR opt_state) and eval (opt_state=None) paths in make_pbn_hierarchy_step
        must produce bit-identical pbn_state, tier1_mse, y_hat_combined, and prev_z."""
        sys = build_pbn_system(
            6,
            widths=[6, 8],
            memory_kind="dpc_cgc",
            action_dim=2,
            intero_dim=2,
            param_optim=optax.sgd(0.0),
            hier_config=PbnMemoryHierarchyConfig(control_timing="transition"),
            config_kwargs={"dropout_rate": 0.0},
            key=jr.PRNGKey(61),
        )
        m_tr, opt_tr, h_tr = sys.model, sys.opt_state, sys.hier_state
        m_ev, h_ev = sys.model, sys.hier_state

        for t in range(6):
            x_t = jr.normal(jr.PRNGKey(70 + t), (6,))
            u_prev = jr.uniform(jr.PRNGKey(80 + t), (2,), minval=-1.0, maxval=1.0)
            i_t = jr.normal(jr.PRNGKey(90 + t), (2,))
            k_t = jr.PRNGKey(100 + t)
            m_tr, opt_tr, h_tr, info_tr, _ = sys.step_fn(
                m_tr, opt_tr, h_tr, x_t, control_input=u_prev, intero_target=i_t, key=k_t
            )
            m_ev, _, h_ev, info_ev, _ = sys.step_fn(
                m_ev, None, h_ev, x_t, control_input=u_prev, intero_target=i_t, key=k_t
            )
            assert float(info_tr["tier1_mse"]) == pytest.approx(float(info_ev["tier1_mse"]), abs=1e-5)
            assert jnp.allclose(info_tr["y_hat_combined"], info_ev["y_hat_combined"], atol=1e-5)
            assert jnp.allclose(h_tr.prev_z, h_ev.prev_z, atol=1e-5)
            for m_a, m_b in zip(h_tr.tick_state.pbn_state.memories, h_ev.tick_state.pbn_state.memories):
                assert jnp.allclose(m_a, m_b, atol=1e-5)

    def test_awr_pos_ignores_negative_advantage_and_amplifies_positive(self):
        """Online B=1 Self-Imitation AWR ('awr_pos') must NOT clone negative-advantage
        actions while smoothly shifting the continuous policy mean toward positive surprises."""
        from pc_nox.models.graph.policy import (
            BayesianContinuousHabitualPolicyConfig,
            init_bayesian_continuous_habitual_policy,
            update_bayesian_continuous_habitual_policy,
        )

        cfg = BayesianContinuousHabitualPolicyConfig(
            horizons=(5,),
            hidden_dim=16,
            policy_lr=1e-2,
            grad_accum=1,
            kl_ema_coef=0.0,
            kl_prior_coef=0.0,
            entropy_coef=0.0,
            update_mode="awr_pos",
            awr_temperature=0.7,
        )
        st, opt, rcfg = init_bayesian_continuous_habitual_policy(
            None, 2, feature_dim=8, config=cfg, key=jr.PRNGKey(111)
        )
        phi = jnp.ones((8,), dtype=jnp.float32) * 0.5
        mu0, _ = st.policy.mean_and_std(phi)

        # Negative raw advantage: policy mean must NOT move toward the bad action [-1.0, -1.0]
        st_neg = update_bayesian_continuous_habitual_policy(
            st, opt, phi, jnp.array([-1.0, -1.0]), jnp.array([-2.0]),
            config=rcfg, value_preds_at_t=jnp.array([0.0]),
        )
        mu_neg, _ = st_neg.policy.mean_and_std(phi)
        assert jnp.allclose(mu_neg, mu0, atol=1e-6)

        # Positive raw advantage: policy mean MUST move toward the rewarding action [+1.0, +1.0]
        st_pos = update_bayesian_continuous_habitual_policy(
            st, opt, phi, jnp.array([1.0, 1.0]), jnp.array([2.0]),
            config=rcfg, value_preds_at_t=jnp.array([0.0]),
        )
        mu_pos, _ = st_pos.policy.mean_and_std(phi)
        assert float(jnp.mean(mu_pos - mu0)) > 1e-3

    def test_untrusted_tier3_suppresses_posterior_injection_and_product_key_routes(self):
        """1) Untrusted Tier-3 must suppress memory_priors blend instead of corrupting PBN posterior.
        2) Product-Key (Tier 2.5) tracks its own EWMA and participates in routing/imagination.
        3) rollout_pbn_imagination populates terminal_packed_latent distinct from initial prev_z."""
        sys = build_pbn_system(
            8,
            widths=[8, 10, 6],
            action_dim=2,
            enable_product_key=True,
            hier_config=PbnMemoryHierarchyConfig(control_timing="transition", adaptive_tier3_trust=True),
            config_kwargs={"dropout_rate": 0.0},
            key=jr.PRNGKey(121),
        )
        m, os_, hs = sys.model, sys.opt_state, sys.hier_state
        for t in range(6):
            x = jr.normal(jr.PRNGKey(130 + t), (8,))
            u = jnp.array([1.0, -0.5]) if (t % 2 == 0) else jnp.array([-0.5, 1.0])
            m, os_, hs, met, _ = sys.step_fn(m, os_, hs, x, control_input=u, key=jr.PRNGKey(140 + t))
            assert jnp.isfinite(met["tier25_mse"])

        # Simulate untrusted Tier-3 (tier3_hit_err_ewma >> tier1_on_t3_err_ewma) and untrusted Tier-2/2.5
        import equinox as eqx
        hs_bad = eqx.tree_at(
            lambda h: (
                h.tier3_hit_count,
                h.tier3_hit_err_ewma,
                h.tier1_on_t3_err_ewma,
                h.tier2_lat_err_ewma,
                h.tier25_lat_err_ewma,
                h.tier1_lat_err_ewma,
            ),
            hs,
            (
                jnp.asarray(10, dtype=jnp.int32),
                jnp.asarray(10.0, dtype=jnp.float32),
                jnp.asarray(0.1, dtype=jnp.float32),
                jnp.asarray(10.0, dtype=jnp.float32),
                jnp.asarray(10.0, dtype=jnp.float32),
                jnp.asarray(0.1, dtype=jnp.float32),
            ),
        )
        x_next = jr.normal(jr.PRNGKey(150), (8,))
        _, _, hs_after, _, _ = sys.step_fn(m, None, hs_bad, x_next, control_input=jnp.zeros(2), key=jr.PRNGKey(151))
        # When all external tiers are untrusted, cached prior blend must be suppressed to 0.0!
        for pr in hs_after.next_memory_priors:
            if pr is not None:
                assert float(pr[1]) == pytest.approx(0.0, abs=1e-6)

        # Imagination rollout must populate terminal_packed_latent matching prev_z shape & evolving away from prev_z
        ro = rollout_pbn_imagination(
            m,
            hs.tick_state.pbn_state,
            horizon=3,
            control_seq=jnp.ones((3, 2)),
            x_init=x_next,
            n_particles=2,
            mc_dropout=False,
            hier_state=hs,
            hier_config=sys.hier_config,
            latent_levels=sys.latent_levels,
            key=jr.PRNGKey(152),
        )
        assert ro.terminal_packed_latent is not None
        assert ro.terminal_packed_latent.shape == hs.prev_z.shape
        assert not jnp.allclose(ro.terminal_packed_latent, hs.prev_z)
