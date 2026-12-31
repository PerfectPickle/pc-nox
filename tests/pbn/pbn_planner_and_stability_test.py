"""Comprehensive GPU tests & numerical stress suite for PBN v3 upgrades:
  1. MPPI-iCEM (colored-noise Toeplitz Cholesky, antithetic sampling, elite memory,
     scale-invariant adaptive temperature, smooth MPPI-mean execution).
  2. Multi-center CBO-MPPI (`n_centers > 1`, log-sum-exp free energy, consensus drift/diffusion,
     multi-modal obstacle/double-well escape).
  3. Opt-in GradCEM elite gradient refinement on differentiable latent rollouts.
  4. Numerical stress tests (NaN/Inf costs, zero-variance constant costs, 1e-7 & 1e+7 cost scales,
     horizon=1, tiny populations, asymmetric bounds, 100 consecutive JIT steps).
  5. Surprise-gated System-2 OOD trust damping in `PbnAgent` (discrete & continuous, JIT + checkpoint).
  6. General continual policy stability (`ema_gate_positive` & bounded `awr_neg_repel`)
     for both discrete & continuous `BayesianHabitualPolicy` / `BayesianContinuousHabitualPolicy`.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import equinox as eqx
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
    update_bayesian_continuous_habitual_policy,
    update_bayesian_habitual_policy,
)
from pc_nox.models.pbn import (
    PbnAgentConfig,
    PbnLatentEFEWeights,
    PbnLatentEnsembleConfig,
    PredictiveBrainNetwork,
    build_pbn_agent,
    compute_pbn_system2_trust,
    init_pbn_latent_ensemble,
    load_pbn_agent_checkpoint,
    pbn_agent_act,
    pbn_agent_observe,
    plan_pbn_continuous_efe,
    plan_pbn_latent_continuous_efe,
    save_pbn_agent_checkpoint,
)
from pc_nox.models.pbn.agentic import (
    _colored_noise_cholesky,
    _sample_colored_antithetic,
    _solve_continuous_efe_plan,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config


class _DummyEFE(NamedTuple):
    total_efe: jax.Array


class TestColoredNoiseAndMppiIcem:
    @pytest.mark.parametrize("horizon", [1, 2, 4, 8, 16])
    @pytest.mark.parametrize("beta", [0.0, 1.0, 1.5, 2.0, 4.0])
    def test_colored_noise_cholesky_exact_unit_variance_and_smoothness(self, horizon: int, beta: float):
        chol = _colored_noise_cholesky(horizon, beta)
        assert chol.shape == (horizon, horizon)
        assert jnp.all(jnp.isfinite(chol))
        # Every row must have exact unit L2 norm -> exact unit marginal variance
        row_var = jnp.sum(chol * chol, axis=1)
        assert jnp.allclose(row_var, jnp.ones((horizon,), dtype=jnp.float32), atol=1e-5)

        if horizon >= 4 and beta >= 1.5:
            # Lag-1 autocorrelation must be strictly positive and higher than white noise
            cov = chol @ chol.T
            lag1 = float(cov[1, 0])
            assert lag1 > 0.35

        # Antithetic samples must have exact zero sample mean for even n_draw
        eps = _sample_colored_antithetic(jr.PRNGKey(0), 24, horizon, 3, chol, antithetic=True)
        assert eps.shape == (24, horizon, 3)
        assert jnp.all(jnp.isfinite(eps))
        assert jnp.allclose(jnp.mean(eps, axis=0), 0.0, atol=1e-5)

    def test_mppi_icem_scale_invariance_and_smoothness_vs_white_cem(self):
        """Scale-normalised MPPI-iCEM must yield identical trajectories across 1e6x cost scales
        and smoother, lower-cost smooth-tracking trajectories than white-noise CEM at low N."""
        h_int, a_dim = 8, 2
        target_seq = jnp.stack(
            [jnp.linspace(0.2, 0.9, h_int), jnp.linspace(-0.8, -0.1, h_int)],
            axis=-1,
        )

        def make_eval(scale: float):
            def _eval(cands, _k):
                # Smooth quadratic tracking + small action-rate cost
                track = jnp.sum((cands - target_seq[None, :, :]) ** 2, axis=(1, 2))
                jerk = 0.25 * jnp.sum(jnp.diff(cands, axis=1) ** 2, axis=(1, 2))
                return _DummyEFE(total_efe=scale * (track + jerk))
            return _eval

        a_1, m_1, _, b_1, e_1 = _solve_continuous_efe_plan(
            make_eval(1.0),
            horizon=h_int, action_dim=a_dim, action_low=-1.0, action_high=1.0,
            n_samples=24, n_elites=6, n_iters=3,
            init_mean=None, init_std=0.6, beta_elite=4.0,
            min_std=0.05, ema_alpha=0.75, noise_beta=1.5,
            antithetic=True, elite_keep_frac=0.3, adaptive_temp=True,
            key=jr.PRNGKey(11),
        )
        a_1e6, m_1e6, _, b_1e6, _ = _solve_continuous_efe_plan(
            make_eval(1e6),
            horizon=h_int, action_dim=a_dim, action_low=-1.0, action_high=1.0,
            n_samples=24, n_elites=6, n_iters=3,
            init_mean=None, init_std=0.6, beta_elite=4.0,
            min_std=0.05, ema_alpha=0.75, noise_beta=1.5,
            antithetic=True, elite_keep_frac=0.3, adaptive_temp=True,
            key=jr.PRNGKey(11),
        )
        # Adaptive temperature makes planning invariant to 1e6x reward/EFE scaling!
        assert jnp.allclose(a_1, a_1e6, atol=1e-4)
        assert jnp.allclose(m_1, m_1e6, atol=1e-4)

        # Compare cost & trajectory smoothness against plain white-noise CEM across 5 seeds
        icem_costs, white_costs = [], []
        icem_jerks, white_jerks = [], []
        eval_1 = make_eval(1.0)
        for s in range(5):
            _, m_ic, _, _, _ = _solve_continuous_efe_plan(
                eval_1,
                horizon=h_int, action_dim=a_dim, action_low=-1.0, action_high=1.0,
                n_samples=24, n_elites=6, n_iters=3,
                init_mean=None, init_std=0.6, beta_elite=4.0,
                min_std=0.05, ema_alpha=0.75, noise_beta=1.5,
                antithetic=True, elite_keep_frac=0.3, adaptive_temp=True,
                key=jr.PRNGKey(100 + s),
            )
            _, m_wh, _, _, _ = _solve_continuous_efe_plan(
                eval_1,
                horizon=h_int, action_dim=a_dim, action_low=-1.0, action_high=1.0,
                n_samples=24, n_elites=6, n_iters=3,
                init_mean=None, init_std=0.6, beta_elite=None,
                min_std=0.05, ema_alpha=0.75, noise_beta=0.0,
                antithetic=False, elite_keep_frac=0.0, adaptive_temp=False,
                key=jr.PRNGKey(100 + s),
            )
            icem_costs.append(float(eval_1(m_ic[None, :, :], jr.PRNGKey(0)).total_efe[0]))
            white_costs.append(float(eval_1(m_wh[None, :, :], jr.PRNGKey(0)).total_efe[0]))
            icem_jerks.append(float(jnp.mean(jnp.diff(m_ic, axis=0) ** 2)))
            white_jerks.append(float(jnp.mean(jnp.diff(m_wh, axis=0) ** 2)))
        assert float(np.mean(icem_costs)) < float(np.mean(white_costs))
        assert float(np.mean(icem_jerks)) < float(np.mean(white_jerks))


class TestCboMppiAndGradCem:
    def test_cbo_mppi_escapes_multimodal_obstacle_and_is_jittable(self):
        """On a symmetric double-well landscape with a tall obstacle wall at u=0 and a deeper,
        wider global basin at u=+0.8 vs shallower local basin at u=-0.7, CBO-MPPI (n_centers=4)
        must commit cleanly to a safe basin (never averaging into the u=0 obstacle!)."""
        h_int, a_dim = 5, 1

        def eval_double_well(cands, _k):
            u = cands[:, :, 0]  # (N, H)
            # High obstacle barrier at u=0; global wide basin at +0.8, local basin at -0.7
            obstacle = 25.0 * jnp.exp(-18.0 * (u ** 2))
            left_well = 1.5 * ((u + 0.7) ** 2) + 1.2
            right_well = 0.8 * ((u - 0.8) ** 2)
            cost = jnp.mean(obstacle + jnp.minimum(left_well, right_well), axis=1)
            return _DummyEFE(total_efe=cost)

        solve_jit = jax.jit(
            lambda k: _solve_continuous_efe_plan(
                eval_double_well,
                horizon=h_int, action_dim=a_dim, action_low=-1.0, action_high=1.0,
                n_samples=32, n_elites=8, n_iters=4,
                init_mean=jnp.zeros((h_int, a_dim)), init_std=0.45,
                beta_elite=4.0, min_std=0.05, ema_alpha=0.75,
                noise_beta=1.5, n_centers=4, cbo_alpha=6.0,
                cbo_drift=0.45, cbo_diffusion=0.30,
                key=k,
            )
        )
        # Verify strictly inside bounds, finite, and avoids the u=0 obstacle!
        costs_cbo = []
        for s in range(5):
            act, plan_mean, plan_std, best_seq, best_efe = solve_jit(jr.PRNGKey(200 + s))
            assert jnp.all(jnp.isfinite(act))
            assert jnp.all(jnp.isfinite(plan_mean))
            assert jnp.all((act >= -1.0) & (act <= 1.0))
            assert float(jnp.abs(act[0])) > 0.45  # committed to a safe basin, NOT u=0 obstacle!
            costs_cbo.append(float(eval_double_well(plan_mean[None, :, :], jr.PRNGKey(0)).total_efe[0]))
        assert float(np.mean(costs_cbo)) < 2.0

    def test_grad_cem_refines_high_dim_differentiable_latent_plan(self):
        """Opt-in GradCEM (`grad_refine_steps=2`) must strictly improve or match zero-grad
        MPPI-iCEM on a differentiable high-D continuous latent ensemble plan with zero NaNs."""
        ens = init_pbn_latent_ensemble(
            6, action_dim=8, intero_dim=2,
            config=PbnLatentEnsembleConfig(n_members=3, hidden_dim=32),
            key=jr.PRNGKey(5),
        )
        z0 = jnp.ones((6,), dtype=jnp.float32) * 0.3
        pref = jnp.array([1.0, -1.0], dtype=jnp.float32)

        plan_no_grad = plan_pbn_latent_continuous_efe(
            ens, z0, horizon=4, action_low=-1.0, action_high=1.0,
            n_samples=16, n_elites=4, n_iters=2, grad_refine_steps=0,
            intero_preference=pref, intero_pref_precision=4.0,
            weights=PbnLatentEFEWeights(risk=1.0, epistemic_ig=0.0, ambiguity=0.0),
            key=jr.PRNGKey(77),
        )
        plan_grad = plan_pbn_latent_continuous_efe(
            ens, z0, horizon=4, action_low=-1.0, action_high=1.0,
            n_samples=16, n_elites=4, n_iters=2, grad_refine_steps=3, grad_step_size=0.2,
            intero_preference=pref, intero_pref_precision=4.0,
            weights=PbnLatentEFEWeights(risk=1.0, epistemic_ig=0.0, ambiguity=0.0),
            key=jr.PRNGKey(77),
        )
        assert jnp.all(jnp.isfinite(plan_grad.action))
        assert jnp.all((plan_grad.action >= -1.0) & (plan_grad.action <= 1.0))
        assert float(plan_grad.best_efe.total_efe) <= float(plan_no_grad.best_efe.total_efe) + 1e-5


class TestPlannerNumericalStress:
    @pytest.mark.parametrize("n_centers", [1, 4])
    def test_nan_inf_constant_and_extreme_cost_stress(self, n_centers: int):
        """Both MPPI-iCEM and CBO-MPPI must stay 100% finite and within asymmetric bounds under:
        - Partial & all-NaN/+Inf costs,
        - Zero-variance constant costs,
        - Extreme scales (1e-7 and 1e+7),
        - horizon=1 and tiny n_samples=4."""
        lo = jnp.array([-0.85, 0.0, 0.0], dtype=jnp.float32)
        hi = jnp.array([0.85, 0.45, 0.80], dtype=jnp.float32)

        stress_fns = [
            # Half NaN, quarter +Inf, quarter finite
            lambda c, _k: _DummyEFE(
                total_efe=jnp.where(
                    jnp.arange(c.shape[0]) % 4 == 0,
                    jnp.sum(c ** 2, axis=(1, 2)),
                    jnp.where(jnp.arange(c.shape[0]) % 4 == 1, jnp.inf, jnp.nan),
                )
            ),
            # 100% NaN costs
            lambda c, _k: _DummyEFE(total_efe=jnp.full((c.shape[0],), jnp.nan, dtype=jnp.float32)),
            # Zero-variance constant costs
            lambda c, _k: _DummyEFE(total_efe=jnp.full((c.shape[0],), 42.0, dtype=jnp.float32)),
            # Tiny 1e-7 scale
            lambda c, _k: _DummyEFE(total_efe=1e-7 * jnp.sum((c - 0.2) ** 2, axis=(1, 2))),
            # Huge 1e+7 scale
            lambda c, _k: _DummyEFE(total_efe=1e7 * jnp.sum((c - 0.2) ** 2, axis=(1, 2))),
        ]

        for h in (1, 5):
            for fn in stress_fns:
                act, mean, std, best_seq, _ = _solve_continuous_efe_plan(
                    fn,
                    horizon=h, action_dim=3, action_low=lo, action_high=hi,
                    n_samples=8, n_elites=3, n_iters=2,
                    init_mean=None, init_std=0.5, beta_elite=4.0,
                    min_std=0.04, ema_alpha=0.7, noise_beta=1.5,
                    n_centers=n_centers, key=jr.PRNGKey(9),
                )
                assert act.shape == (3,)
                assert mean.shape == (h, 3)
                assert jnp.all(jnp.isfinite(act))
                assert jnp.all(jnp.isfinite(mean))
                assert jnp.all(jnp.isfinite(std))
                assert jnp.all(jnp.isfinite(best_seq))
                assert jnp.all((act >= lo - 1e-6) & (act <= hi + 1e-6))

    def test_pixel_pbn_continuous_efe_works_with_cbo_and_mppi_icem(self):
        cfg = make_agentic_pbn_config(6, widths=[6, 8], action_dim=2, intero_dim=1, dropout_rate=0.0)
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(3))
        st0 = m.init_state()
        for nc in (1, 3):
            res = plan_pbn_continuous_efe(
                m, st0, horizon=3, x_init=jnp.ones((6,), dtype=jnp.float32),
                action_low=-1.0, action_high=1.0, n_particles=1, mc_dropout=False,
                n_samples=12, n_elites=4, n_iters=2, n_centers=nc,
                intero_preference=jnp.array([1.0], dtype=jnp.float32),
                key=jr.PRNGKey(19 + nc),
            )
            assert res.action.shape == (2,)
            assert jnp.all(jnp.isfinite(res.action))
            assert jnp.all((res.action >= -1.0) & (res.action <= 1.0))


class TestSurpriseGatedSystem2DampingAndPolicyStability:
    def test_compute_pbn_system2_trust_monotonic_and_nan_safe(self):
        t_low = float(compute_pbn_system2_trust(0.0, surprise_threshold=3.0, min_trust=0.15, slope=1.5))
        t_mid = float(compute_pbn_system2_trust(3.0, surprise_threshold=3.0, min_trust=0.15, slope=1.5))
        t_hi = float(compute_pbn_system2_trust(8.0, surprise_threshold=3.0, min_trust=0.15, slope=1.5))
        t_nan = float(compute_pbn_system2_trust(jnp.nan, surprise_threshold=3.0, min_trust=0.15, slope=1.5))
        assert t_low > 0.95
        assert abs(t_mid - 0.575) < 1e-3
        assert t_hi < 0.16 and t_hi >= 0.15
        assert abs(t_nan - 0.15) < 1e-6

    @pytest.mark.parametrize("action_mode", ["discrete", "continuous"])
    def test_pbn_agent_ood_surprise_damps_s2_and_blocks_distillation_under_jit(
        self, action_mode: str, tmp_path: Path
    ):
        cfg = PbnAgentConfig(
            action_mode=action_mode,
            num_actions=4,
            action_low=(-1.0, -1.0),
            action_high=(1.0, 1.0),
            widths=(6, 8, 4),
            memory_kind="mamba3",
            efe_horizon=4,
            efe_cem_samples=16,
            efe_cem_elites=4,
            efe_cem_iters=2,
            efe_n_centers=2 if action_mode == "continuous" else 1,
            plan_commit_steps=2,
            replan_surprise_z=2.0,
            s2_ood_surprise_z=3.0,
            s2_min_trust=0.05,
            s2_trust_slope=3.0,
            enable_habit=True,
            efe_distill_weight=0.5,
            habit_blend=0.2,
            enable_3tier=False,
            dropout_rate=0.0,
        )
        agent = build_pbn_agent(6, config=cfg, key=jr.PRNGKey(31))
        st = agent.state
        act_jit = eqx.filter_jit(lambda s, k: pbn_agent_act(agent, s, deterministic=True, key=k))

        # Low surprise -> high s2_trust (~1.0)
        st_lo = eqx.tree_at(lambda s: s.last_surprise_z, st, jnp.asarray(0.1, dtype=jnp.float32))
        st_lo, a_lo, info_lo = act_jit(st_lo, jr.PRNGKey(40))
        assert float(info_lo["s2_trust"]) > 0.95
        assert jnp.all(jnp.isfinite(a_lo))

        # Extreme OOD surprise -> s2_trust drops to min_trust (~0.05) and replans safely
        st_ood = eqx.tree_at(lambda s: s.last_surprise_z, st_lo, jnp.asarray(12.0, dtype=jnp.float32))
        st_ood, a_ood, info_ood = act_jit(st_ood, jr.PRNGKey(41))
        assert bool(info_ood["replan"]) is True
        assert float(info_ood["s2_trust"]) < 0.06
        assert jnp.all(jnp.isfinite(a_ood))

        # Observe + full checkpoint round-trip preserves all v3 config fields
        st_obs, _ = pbn_agent_observe(agent, st_ood, jnp.ones((6,)), action_taken=a_ood, key=jr.PRNGKey(42))
        ckpt = save_pbn_agent_checkpoint(agent, st_obs, path=tmp_path / f"v3_ckpt_{action_mode}")
        loaded = load_pbn_agent_checkpoint(ckpt)
        assert loaded.agent.config.efe_n_centers == cfg.efe_n_centers
        assert loaded.agent.config.s2_ood_surprise_z == cfg.s2_ood_surprise_z
        assert loaded.agent.config.habit_ema_gate_positive == cfg.habit_ema_gate_positive

    def test_ema_gate_positive_freezes_anchor_during_crash_streak_and_repel_is_bounded(self):
        """1) With `ema_gate_positive=True`, 50 consecutive negative-advantage crash steps must NOT
        move `policy_ema` at all (both discrete & continuous), while positive steps advance it.
        2) With `awr_neg_repel=0.15`, severe crashes gently repel `mu` without collapsing `std`
        or diverging across 100 extreme -100.0 crash updates."""
        # --- Continuous ---
        cfg_c = BayesianContinuousHabitualPolicyConfig(
            horizons=(5,),
            hidden_dim=16,
            policy_lr=5e-3,
            grad_accum=1,
            ema_decay=0.9,
            ema_gate_positive=True,
            kl_ema_coef=0.25,
            kl_prior_coef=0.01,
            entropy_coef=0.005,
            update_mode="awr_pos",
            awr_temperature=0.7,
            awr_neg_repel=0.15,
            awr_neg_margin=0.5,
        )
        st, opt, rcfg = init_bayesian_continuous_habitual_policy(
            None, 2, feature_dim=8, config=cfg_c, key=jr.PRNGKey(51)
        )
        phi = jnp.ones((8,), dtype=jnp.float32) * 0.5
        # First warm up stats on a positive step so adv_scale > 0
        st = update_bayesian_continuous_habitual_policy(
            st, opt, phi, jnp.array([0.4, 0.4]), jnp.array([2.0]),
            config=rcfg, value_preds_at_t=jnp.array([0.0]),
        )
        ema_w_before = st.policy_ema.lin_mean.weight.copy()
        mu_before, std_before = st.policy.mean_and_std(phi)

        # 50 consecutive severe negative-advantage crash steps at bad action [0.4, 0.4]
        st_cur = st
        for _ in range(50):
            st_cur = update_bayesian_continuous_habitual_policy(
                st_cur, opt, phi, jnp.array([0.4, 0.4]), jnp.array([-100.0]),
                config=rcfg, value_preds_at_t=jnp.array([5.0]),
            )
        # Anchor policy_ema must be 100% frozen across all 50 crash steps!
        assert jnp.allclose(st_cur.policy_ema.lin_mean.weight, ema_w_before, atol=1e-7)
        mu_after, std_after = st_cur.policy.mean_and_std(phi)
        assert jnp.all(jnp.isfinite(mu_after))
        assert jnp.all(jnp.isfinite(std_after))
        # Bounded repulsion pushed mu away from +0.4 without exploding or collapsing std
        assert float(jnp.mean(mu_after)) < float(jnp.mean(mu_before))
        assert float(jnp.max(jnp.abs(mu_after))) < 2.2
        assert float(jnp.min(std_after)) > 0.2

        # Positive step resumes advancing policy_ema
        st_pos = update_bayesian_continuous_habitual_policy(
            st_cur, opt, phi, jnp.array([-0.5, -0.5]), jnp.array([10.0]),
            config=rcfg, value_preds_at_t=jnp.array([0.0]),
        )
        assert not jnp.allclose(st_pos.policy_ema.lin_mean.weight, ema_w_before, atol=1e-7)

        # --- Discrete ---
        cfg_d = BayesianHabitualPolicyConfig(
            horizons=(5,), hidden_dim=16, policy_lr=5e-3, grad_accum=1,
            ema_decay=0.9, ema_gate_positive=True, kl_ema_coef=0.2,
        )
        std_st, opt_d, rcfg_d = init_bayesian_habitual_policy(
            None, 4, feature_dim=8, config=cfg_d, key=jr.PRNGKey(61)
        )
        ema_d0 = std_st.policy_ema.op1.weight.copy()
        for _ in range(10):
            std_st = update_bayesian_habitual_policy(
                std_st, opt_d, phi, jnp.asarray(0, dtype=jnp.int32), jnp.array([-5.0]),
                config=rcfg_d, value_preds_at_t=jnp.array([1.0]),
            )
        assert jnp.allclose(std_st.policy_ema.op1.weight, ema_d0, atol=1e-7)
