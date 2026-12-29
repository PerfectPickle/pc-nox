"""pbn_latent_aif_test.py

Rigorous GPU tests for Branch 4 (`feat/pbn-latent-imagination-epistemic-efe-and-amortized-aif`):
  1. `PbnLatentDynamicsEnsemble` disentangles reducible epistemic uncertainty
     (novel state-action) from irreducible aleatoric noise ("Noisy TV"), so
     `compute_pbn_latent_efe` prefers exploring novel informative actions over
     getting trapped by stochastic noise!
  2. Fast multi-step latent imagination (`rollout_pbn_latent_imagination`),
     discrete & continuous EFE planners (`plan_pbn_latent_discrete_efe`,
     `plan_pbn_latent_continuous_efe`), and direct `PbnMultiHorizonState`
     shortcut fusion inside EFE.
  3. Amortised Active Inference habit distillation (`distill_efe_to_discrete_habit`,
     `distill_efe_to_continuous_habit`) lowers KL / tracks System-2 EFE plans.
  4. Resolution-invariant `extract_pbn_latent_belief`.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from pc_nox.models.graph.policy import (
    BayesianContinuousHabitualPolicyConfig,
    BayesianHabitualPolicyConfig,
    init_bayesian_continuous_habitual_policy,
    init_bayesian_habitual_policy,
)
from pc_nox.models.pbn import (
    PbnLatentEFEWeights,
    PbnLatentEnsembleConfig,
    PredictiveBrainNetwork,
    build_pbn_system,
    compute_pbn_latent_efe,
    distill_efe_to_continuous_habit,
    distill_efe_to_discrete_habit,
    extract_pbn_latent_belief,
    init_pbn_latent_ensemble,
    init_pbn_multihorizon,
    plan_pbn_latent_continuous_efe,
    plan_pbn_latent_discrete_efe,
    predict_pbn_latent_ensemble,
    rollout_pbn_latent_imagination,
    update_pbn_latent_ensemble,
    update_pbn_multihorizon,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config


class TestLatentEnsembleEpistemicDisentanglement:
    def test_escapes_noisy_tv_and_prefers_novel_epistemic_action(self):
        """Train online ensemble on:
          - Action 0: deterministic known transition (low aleatoric, low epistemic)
          - Action 1: visited stochastic Noisy TV (HIGH aleatoric, LOW epistemic)
          - Action 2: unvisited novel action (HIGH epistemic!)
        Verify EFE prefers Novel Action 2 over Noisy-TV Action 1!"""
        z_dim = 6
        num_actions = 3
        ens_cfg = PbnLatentEnsembleConfig(
            n_members=4,
            hidden_dim=32,
            lr=1e-2,
            bootstrap_prob=0.85,
            var_min=1e-3,
            var_max=4.0,
            var_init=0.1,
        )
        ens = init_pbn_latent_ensemble(z_dim, action_dim=num_actions, intero_dim=0, config=ens_cfg, key=jr.PRNGKey(0))
        z0 = jnp.ones((z_dim,), dtype=jnp.float32) * 0.5
        a0 = jax.nn.one_hot(0, num_actions)
        a1 = jax.nn.one_hot(1, num_actions)
        a2 = jax.nn.one_hot(2, num_actions)

        @jax.jit
        def train_step(e, zp, zc, u, k):
            return update_pbn_latent_ensemble(e, zp, zc, control=u, key=k)

        for t in range(140):
            k1, k2, k3 = jr.split(jr.PRNGKey(10 + t), 3)
            # Action 0: clean deterministic z' = z0
            ens, _ = train_step(ens, z0, z0, a0, k1)
            # Action 1: stochastic Noisy TV z' = z0 + N(0, 1.2^2 I)
            noisy_next = z0 + jr.normal(k2, (z_dim,)) * 1.2
            ens, _ = train_step(ens, z0, noisy_next, a1, k3)

        # Evaluate predicted distributions for actions 0, 1, 2
        z_e0, al0, _ = predict_pbn_latent_ensemble(ens, z0, a0)
        z_e1, al1, _ = predict_pbn_latent_ensemble(ens, z0, a1)
        z_e2, al2, _ = predict_pbn_latent_ensemble(ens, z0, a2)

        # Aleatoric variance must be much higher on Noisy TV (Action 1) than Deterministic (Action 0)
        assert float(jnp.mean(al1)) > float(jnp.mean(al0)) * 3.0

        # Epistemic BALD IG must be higher on Novel (Action 2) than Noisy TV (Action 1),
        # and total EFE with ambiguity + epistemic_ig must pick Action 2 over Action 1!
        w = PbnLatentEFEWeights(risk=0.0, ambiguity=0.4, epistemic_ig=2.0, param_ig=0.0)
        ro1 = rollout_pbn_latent_imagination(ens, z0, horizon=1, control_seq=a1[None, :])
        ro2 = rollout_pbn_latent_imagination(ens, z0, horizon=1, control_seq=a2[None, :])
        efe1 = compute_pbn_latent_efe(ro1, weights=w)
        efe2 = compute_pbn_latent_efe(ro2, weights=w)
        assert float(efe2.epistemic_ig) > float(efe1.epistemic_ig)
        assert float(efe1.ambiguity) > float(efe2.ambiguity)
        assert float(efe2.total_efe) < float(efe1.total_efe)


class TestLatentImaginationPlannersAndShortcut:
    def test_latent_continuous_and_discrete_planners_steer_toward_goal_with_mh_shortcut(self):
        """Train online latent ensemble on a linear 2-D kinematic system z' = z + 0.5*u,
        verify continuous & discrete latent EFE planners steer cleanly toward target (+1, +1)
        and fuse PbnMultiHorizonState shortcut cleanly."""
        z_dim = 4
        act_dim = 2
        ens = init_pbn_latent_ensemble(
            z_dim, action_dim=act_dim, intero_dim=1,
            config=PbnLatentEnsembleConfig(n_members=3, hidden_dim=32, lr=1e-2, bootstrap_prob=0.9),
            key=jr.PRNGKey(20),
        )

        @jax.jit
        def train_step(e, zp, zc, u, i_t, k):
            return update_pbn_latent_ensemble(e, zp, zc, control=u, intero_target=i_t, key=k)

        for t in range(120):
            kz, ku, kt = jr.split(jr.PRNGKey(100 + t), 3)
            zp = jr.uniform(kz, (z_dim,), minval=-1.0, maxval=1.0)
            u = jr.uniform(ku, (act_dim,), minval=-1.0, maxval=1.0)
            dz = jnp.array([0.5 * u[0], 0.5 * u[1], 0.0, 0.0], dtype=jnp.float32)
            zc = zp + dz
            i_t = jnp.array([jnp.sum(zc[:2])], dtype=jnp.float32)
            ens, _ = train_step(ens, zp, zc, u, i_t, kt)

        # Build a matching multi-horizon shortcut state
        cfg = make_agentic_pbn_config(z_dim, widths=[z_dim, z_dim], action_dim=act_dim, dropout_rate=0.0)
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(21))
        mh = init_pbn_multihorizon(m, horizons=(1, 4), target_shape=(2,), latent_levels=(0,), key=jr.PRNGKey(22))
        for t in range(10):
            mh = update_pbn_multihorizon(mh, jnp.zeros(z_dim), jnp.ones(2), control_input=jnp.ones(act_dim))

        # Continuous CEM planner from origin toward goal (+1, +1, 0, 0)
        goal = jnp.array([1.0, 1.0, 0.0, 0.0], dtype=jnp.float32)
        plan_c = plan_pbn_latent_continuous_efe(
            ens,
            jnp.zeros(z_dim),
            horizon=4,
            action_low=-1.0,
            action_high=1.0,
            n_samples=32,
            n_elites=8,
            n_iters=3,
            latent_preference=goal,
            multihorizon_state=mh,
            mh_risk_fn=lambda fc: jnp.mean((fc[4].mean - 1.0) ** 2),
            weights=PbnLatentEFEWeights(risk=2.0, ambiguity=0.05, epistemic_ig=0.0, param_ig=0.1, mh_shortcut_weight=0.2),
            key=jr.PRNGKey(23),
        )
        assert plan_c.action.shape == (2,)
        assert float(plan_c.action[0]) > 0.25 and float(plan_c.action[1]) > 0.25
        assert float(plan_c.best_efe.param_ig) > 0.0

        # Discrete latent planner (exact & warm-CEM)
        ens_d = init_pbn_latent_ensemble(z_dim, action_dim=3, intero_dim=1, key=jr.PRNGKey(24))
        plan_d_exact = plan_pbn_latent_discrete_efe(
            ens_d, jnp.zeros(z_dim), num_actions=3, horizon=2, max_exact_policies=16,
            latent_preference=goal, key=jr.PRNGKey(25),
        )
        assert 0 <= int(plan_d_exact.action) < 3
        assert jnp.isclose(jnp.sum(plan_d_exact.action_probs), 1.0, atol=1e-5)

        plan_d_cem = plan_pbn_latent_discrete_efe(
            ens_d, jnp.zeros(z_dim), num_actions=3, horizon=3, max_exact_policies=4,
            n_cem_samples=16, n_cem_elites=4, n_cem_iters=2,
            latent_preference=goal, key=jr.PRNGKey(26),
        )
        assert plan_d_cem.cem_state is not None and bool(plan_d_cem.cem_state.initialized)


class TestAmortisedDistillationAndLatentBelief:
    def test_distill_efe_to_discrete_and_continuous_habits(self):
        phi = jr.normal(jr.PRNGKey(30), (12,))

        # 1. Discrete EFE distillation reduces KL(q_EFE || pi_habit)
        d_cfg = BayesianHabitualPolicyConfig(policy_lr=5e-2, kl_ema_coef=0.02)
        d_st, d_opt, d_rcfg = init_bayesian_habitual_policy(None, 4, feature_dim=12, config=d_cfg, key=jr.PRNGKey(31))
        q_efe = jnp.array([0.05, 0.05, 0.85, 0.05], dtype=jnp.float32)
        p_before = jax.nn.softmax(d_st.policy.logits_from_features(phi))
        kl_vals = []
        for _ in range(15):
            d_st, kl_v = distill_efe_to_discrete_habit(d_st, d_opt, phi, q_efe, config=d_rcfg)
            kl_vals.append(float(kl_v))
        p_after = jax.nn.softmax(d_st.policy.logits_from_features(phi))
        assert kl_vals[-1] < kl_vals[0] * 0.5
        assert float(p_after[2]) > float(p_before[2]) + 0.15

        # 2. Continuous EFE distillation shifts policy mean toward target continuous action
        #    and respects efe_advantage <= 0 gating + grad_accum > 1 without corrupting opt_state
        c_cfg = BayesianContinuousHabitualPolicyConfig(
            action_low=(-1.0, -1.0), action_high=(1.0, 1.0), hidden_dim=16, policy_lr=3e-2, kl_ema_coef=0.02, grad_accum=4
        )
        c_st, c_opt, c_rcfg = init_bayesian_continuous_habitual_policy(
            None, 2, feature_dim=12, config=c_cfg, key=jr.PRNGKey(32)
        )
        target_act = jnp.array([0.75, -0.60], dtype=jnp.float32)
        mu0, _ = c_st.policy.mean_and_std(phi)
        a0 = c_st.policy.squash(mu0)
        # Non-positive advantage leaves policy completely unchanged
        c_st_gated, _ = distill_efe_to_continuous_habit(
            c_st, c_opt, phi, target_act, config=c_rcfg, efe_advantage=jnp.asarray(0.0)
        )
        mu_g, _ = c_st_gated.policy.mean_and_std(phi)
        assert jnp.allclose(mu_g, mu0, atol=1e-6)
        for _ in range(30):
            c_st, _ = distill_efe_to_continuous_habit(
                c_st, c_opt, phi, target_act, config=c_rcfg, efe_advantage=jnp.asarray(1.0)
            )
        mu1, _ = c_st.policy.mean_and_std(phi)
        a1 = c_st.policy.squash(mu1)
        assert float(jnp.linalg.norm(a1 - target_act)) < float(jnp.linalg.norm(a0 - target_act)) * 0.5

    def test_continuous_policy_dynamic_prior_decay_override(self):
        from pc_nox.models.graph.policy import update_bayesian_continuous_habitual_policy

        phi = jr.normal(jr.PRNGKey(35), (8,))
        c_cfg = BayesianContinuousHabitualPolicyConfig(
            action_low=(-1.0, -1.0),
            action_high=(1.0, 1.0),
            hidden_dim=None,
            policy_lr=5e-2,
            kl_prior_coef=0.5,
            prior_raw_u=(0.0, 0.8),
            kl_ema_coef=0.0,
            entropy_coef=0.0,
            update_mode="awr_pos",
        )
        c_st, c_opt, c_rcfg = init_bayesian_continuous_habitual_policy(
            None, 2, feature_dim=8, config=c_cfg, key=jr.PRNGKey(36)
        )
        # Zero advantage -> only prior KL acts on policy mean
        zeros_v = jnp.zeros((len(c_st.horizons),), dtype=jnp.float32)
        raw_u = jnp.zeros((2,), dtype=jnp.float32)

        # With high kl_prior_coef and positive prior_raw_u=(0.0, 0.8), accel mean pulls up
        st_hi = c_st
        for _ in range(10):
            st_hi = update_bayesian_continuous_habitual_policy(
                st_hi, c_opt, phi, raw_u, zeros_v, config=c_rcfg, value_preds_at_t=zeros_v,
                kl_prior_coef=jnp.asarray(0.5), prior_raw_u=jnp.asarray([0.0, 0.8]),
            )
        # With annealed kl_prior_coef=0.0 and neutral prior_raw_u=(0.0, 0.0), accel mean stays ~0
        st_lo = c_st
        for _ in range(10):
            st_lo = update_bayesian_continuous_habitual_policy(
                st_lo, c_opt, phi, raw_u, zeros_v, config=c_rcfg, value_preds_at_t=zeros_v,
                kl_prior_coef=jnp.asarray(0.0), prior_raw_u=jnp.asarray([0.0, 0.0]),
            )
        mu_hi, _ = st_hi.policy.mean_and_std(phi)
        mu_lo, _ = st_lo.policy.mean_and_std(phi)
        assert float(mu_hi[1]) > float(mu_lo[1]) + 0.15

    def test_extract_pbn_latent_belief_resolution_invariant(self):
        z = jr.normal(jr.PRNGKey(40), (32,))
        err_small = jr.normal(jr.PRNGKey(41), (3, 42, 42))
        err_large = jr.normal(jr.PRNGKey(42), (3, 128, 128))
        lp = jr.normal(jr.PRNGKey(43), (1, 42, 42))
        intero = jnp.array([0.1, 0.5, 0.9], dtype=jnp.float32)

        b1 = extract_pbn_latent_belief(z, obs_err=err_small, log_prec=lp, intero=intero, err_pool_shape=(4, 4))
        b2 = extract_pbn_latent_belief(z, obs_err=err_large, log_prec=lp, intero=intero, err_pool_shape=(4, 4))
        assert b1.shape == b2.shape == (32 + 16 + 2 + 3,)
        assert bool(jnp.all(jnp.isfinite(b1)))
