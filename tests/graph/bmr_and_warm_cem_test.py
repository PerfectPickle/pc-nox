"""Rigorous tests for Phase 1:
- Closed-form Dirichlet BMR & Model EIG (Friston et al., 2025, Eqs. 7-13)
- Exact conjugate Normal-Gamma BMR & Model EIG across all 3 covariance modes
- Model EIG integration in `compute_efe` / `plan_discrete_efe` (including entropy coupling)
- AXIOM Alg. 3 warm-started 1-iter structured CEM (`DiscreteCEMState`)
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from pc_nox.models.graph import (
    BayesianHeadConfig,
    DirichletSwitchConfig,
    GraphModel,
    compute_efe,
    dirichlet_bmr_posterior,
    dirichlet_model_ig,
    gaussian_bmr_feature_masks,
    gaussian_bmr_posterior,
    gaussian_model_ig,
    init_bayesian_linear_head,
    init_dirichlet_switch,
    init_discrete_cem_state,
    plan_discrete_efe,
    rollout_particles,
    shift_discrete_cem_state,
    update_bayesian_linear_head,
    update_dirichlet_switch,
)
from pc_nox.models.graph.bayesian_heads import _log_mvbeta
from pc_nox.utils.node_specs import make_tpch_config


# --------------------------------------------------------------------------- #
# 1. Exact Closed-Form Dirichlet BMR & Model EIG (Active Reasoning)
# --------------------------------------------------------------------------- #

def test_dirichlet_bmr_exact_marginal_likelihood_identity():
    """Verify Dirichlet BMR log Bayes factor matches exact Dirichlet-Multinomial marginal likelihood ratio."""
    # Two competing sparse hypotheses over 3 outcomes
    a_m = jnp.array([
        [4.0, 0.25, 0.25],   # Model 0: outcome 0 dominant
        [0.25, 4.0, 0.25],   # Model 1: outcome 1 dominant
        [1.5, 1.5, 1.5],     # Model 2: diffuse
    ], dtype=jnp.float32)
    bar_a = jnp.mean(a_m, axis=0)
    obs_counts = jnp.array([12.0, 1.0, 0.0], dtype=jnp.float32)
    full_post = bar_a + obs_counts

    res = dirichlet_bmr_posterior(full_post, a_m, full_prior=bar_a)

    # Exact marginal likelihood ratio: [B(a_m + n)/B(a_m)] / [B(bar_a + n)/B(bar_a)]
    exact_delta = (
        _log_mvbeta(a_m + obs_counts[None, :]) - _log_mvbeta(a_m)
        - (_log_mvbeta(bar_a + obs_counts) - _log_mvbeta(bar_a))
    )
    assert jnp.allclose(res.log_evidence_delta, exact_delta, atol=1e-5)
    assert int(res.best_model_idx) == 0
    assert float(res.model_probs[0]) > 0.94
    assert float(res.occam_log_odds) > 2.5
    assert float(res.entropy) >= 0.0
    assert res.bma_counts.shape == full_post.shape


def test_dirichlet_model_ig_selects_surgical_discriminating_experiment():
    """Core Active Reasoning property (Friston et al., 2025):
    When two surviving rules agree in Context 0 but disagree in Context 1,
    `dirichlet_model_ig` must strictly prefer querying Context 1!"""
    # 2 contexts x 2 outcomes; 2 candidate rules:
    # Rule 0: ctx0 -> out0, ctx1 -> out0
    # Rule 1: ctx0 -> out0, ctx1 -> out1
    a_m = jnp.array([
        [[5.0, 0.1], [5.0, 0.1]],
        [[5.0, 0.1], [0.1, 5.0]],
    ], dtype=jnp.float32)
    bar_a = jnp.mean(a_m, axis=0)

    ig_ctx0 = dirichlet_model_ig(bar_a, a_m, full_prior=bar_a, context_idx=0)
    ig_ctx1 = dirichlet_model_ig(bar_a, a_m, full_prior=bar_a, context_idx=1)

    assert float(ig_ctx0) >= 0.0
    assert float(ig_ctx1) > float(ig_ctx0) + 0.25

    # Soft context weights interpolate cleanly and are JIT-compatible
    jit_ig = jax.jit(lambda cw: dirichlet_model_ig(bar_a, a_m, full_prior=bar_a, context_weights=cw))
    ig_soft = jit_ig(jnp.array([0.0, 1.0]))
    assert jnp.allclose(ig_soft, ig_ctx1, atol=1e-5)

    # Once decisive evidence in ctx1 arrives, model entropy and Model IG both collapse
    post_after = bar_a.at[1].add(jnp.array([0.0, 15.0]))
    ig_ctx1_after = dirichlet_model_ig(post_after, a_m, full_prior=bar_a, context_idx=1)
    assert float(ig_ctx1_after) < 0.05 * float(ig_ctx1)


def test_dirichlet_bmr_reversible_under_forgetting_rule_shift():
    """Verify soft BMA + prior-anchored forgetting adapts when the environment rule flips
    (fixing Friston et al.'s irreversible hard-snap trap)."""
    cfg = DirichletSwitchConfig(num_branches=2, num_contexts=1, prior_alpha=1.0, forgetting=0.85)
    st = init_dirichlet_switch(cfg)
    a_m = jnp.array([
        [[4.0, 0.2]],
        [[0.2, 4.0]],
    ], dtype=jnp.float32)
    bar_a = jnp.mean(a_m, axis=0)

    # Regime A: branch 0 dominates
    for _ in range(25):
        st = update_dirichlet_switch(st, jnp.array([1.0, 0.0]), cfg, context_idx=0)
    res_a = dirichlet_bmr_posterior(st.counts, a_m, full_prior=bar_a)
    assert int(res_a.best_model_idx) == 0
    assert float(res_a.model_probs[0]) > 0.95

    # Regime B: rule flips to branch 1 -> forgetting allows smooth reversal
    for _ in range(30):
        st = update_dirichlet_switch(st, jnp.array([0.0, 1.0]), cfg, context_idx=0)
    res_b = dirichlet_bmr_posterior(st.counts, a_m, full_prior=bar_a)
    assert int(res_b.best_model_idx) == 1
    assert float(res_b.model_probs[1]) > 0.95


# --------------------------------------------------------------------------- #
# 2. Exact Conjugate Normal-Gamma BMR & Model EIG (All 3 Covariance Modes)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("cov_mode", ["sherman_morrison", "low_rank_diag", "diagonal"])
def test_gaussian_bmr_recovers_true_causal_parent_subset(cov_mode):
    """Exact Normal-Gamma BMR must identify the true sparse causal feature subset
    over both denser (Occam penalty) and wrong-feature hypotheses across all 3 cov modes."""
    in_dim = 6
    cfg = BayesianHeadConfig(cov_mode=cov_mode, rank=4, prior_precision=1.0, alpha0=2.0, beta0=0.5, use_bias=True)
    st, cfg = init_bayesian_linear_head(in_dim, 1, cfg)

    # True sparse weight uses ONLY features 0 and 1
    true_w = jnp.array([2.5, -2.0, 0.0, 0.0, 0.0, 0.0])
    key = jr.PRNGKey(42)
    for t in range(80):
        k1, k2, key = jr.split(key, 3)
        x = jr.normal(k1, (in_dim,))
        y = jnp.dot(true_w, x) + 0.1 * jr.normal(k2, ())
        st = update_bayesian_linear_head(st, x, jnp.array([y]), cfg)

    # Candidate hypotheses:
    # M0: full dense (all 6 features)  -> equals full prior P0, log BF == 0
    # M1: true sparse {0, 1}           -> highest evidence (Occam reward, tiny accuracy loss)
    # M2: wrong sparse {2, 3}          -> heavily penalized
    # M3: incomplete sparse {0}        -> heavily penalized
    masks = jnp.array([
        [1, 1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [1, 0, 0, 0, 0, 0],
    ], dtype=jnp.float32)
    red_precs = gaussian_bmr_feature_masks(masks, active_precision=1.0, inactive_precision=1e4, use_bias=True)

    res = jax.jit(lambda s: gaussian_bmr_posterior(s, cfg, red_precs))(st)
    assert jnp.allclose(res.log_evidence_delta[0], 0.0, atol=1e-4)
    assert int(res.best_model_idx) == 1
    assert float(res.model_probs[1]) > 0.90
    assert float(res.log_evidence_delta[1]) > float(res.log_evidence_delta[0])
    assert float(res.log_evidence_delta[1]) > float(res.log_evidence_delta[2]) + 10.0
    assert res.bma_mean.shape == st.mean.shape
    # Soft-BMA mean should suppress inactive coordinates toward 0 while retaining true weights
    assert float(jnp.max(jnp.abs(res.bma_mean[0, 2:6]))) < 0.1


def test_gaussian_model_ig_prefers_disambiguating_query():
    """Querying a feature direction where competing structural hypotheses disagree
    must yield strictly higher `gaussian_model_ig` than querying an uninformative zero direction."""
    in_dim = 4
    cfg = BayesianHeadConfig(cov_mode="sherman_morrison", prior_precision=1.0, alpha0=2.0, beta0=0.25, use_bias=False)
    st, cfg = init_bayesian_linear_head(in_dim, 1, cfg)

    # Observe only x0 == x1 so Model {0} and Model {1} are currently ambiguous!
    key = jr.PRNGKey(7)
    for _ in range(15):
        k1, k2, key = jr.split(key, 3)
        v = jr.normal(k1, ())
        x = jnp.array([v, v, 0.0, 0.0])
        y = 2.0 * v + 0.1 * jr.normal(k2, ())
        st = update_bayesian_linear_head(st, x, jnp.array([y]), cfg)

    masks = jnp.array([
        [1, 0, 0, 0],  # Only feature 0 is causal
        [0, 1, 0, 0],  # Only feature 1 is causal
    ], dtype=jnp.float32)
    red_precs = gaussian_bmr_feature_masks(masks, active_precision=1.0, inactive_precision=1e4, use_bias=False)

    # Disambiguating experiment: set x0 = +2, x1 = -2 (models predict opposite signs!)
    x_discrim = jnp.array([2.0, -2.0, 0.0, 0.0])
    # Non-discriminating query: x0 = x1 = 0, x2 = 2 (both models predict 0)
    x_uninform = jnp.array([0.0, 0.0, 2.0, 0.0])

    jit_mig = jax.jit(lambda x: gaussian_model_ig(st, cfg, x, red_precs))
    ig_discrim = jit_mig(x_discrim)
    ig_uninform = jit_mig(x_uninform)

    assert float(ig_uninform) >= 0.0
    assert float(ig_discrim) > float(ig_uninform) + 0.15


# --------------------------------------------------------------------------- #
# 3. Model EIG in `compute_efe` + AXIOM Alg. 3 Warm-Started Structured CEM
# --------------------------------------------------------------------------- #

def test_compute_efe_with_model_ig_and_entropy_coupling():
    """Verify `compute_efe` integrates Dirichlet & Gaussian Model EIG and entropy coupling cleanly."""
    cfg = make_tpch_config(obs_dim=4, num_hidden=2, min_width=8, leaky_top_layers=1, input_size=3, control_mod=True)
    model = GraphModel(cfg, key=jr.PRNGKey(0))
    st0 = GraphModel.zero_activities(cfg)
    ctrl_seq = jnp.zeros((3, 3))
    roll = rollout_particles(model, st0, control_seq=ctrl_seq, key=jr.PRNGKey(1), n_particles=4)

    a_m = jnp.array([[5.0, 0.1], [0.1, 5.0]], dtype=jnp.float32)
    bar_a = jnp.mean(a_m, axis=0)

    bd_no_mig = compute_efe(roll, w_model_ig=0.0)
    bd_with_mig = compute_efe(
        roll,
        dirichlet_bmr=(bar_a, a_m, bar_a, None),
        w_model_ig=1.0,
        entropy_coupled_model_ig=True,
    )
    assert bd_with_mig.model_ig is not None
    assert float(bd_with_mig.model_ig) > 0.0
    assert float(bd_with_mig.total) < float(bd_no_mig.total)
    assert "model_ig" in bd_with_mig.per_step

    # With converged counts (near-zero model entropy), entropy-coupled Model EIG collapses
    converged_counts = bar_a + jnp.array([30.0, 0.0])
    bd_conv = compute_efe(
        roll,
        dirichlet_bmr=(converged_counts, a_m, bar_a, None),
        w_model_ig=1.0,
        entropy_coupled_model_ig=True,
    )
    assert float(bd_conv.model_ig) < 0.01 * float(bd_with_mig.model_ig)


def test_warm_started_structured_cem_plan_discrete_efe():
    """Verify AXIOM Alg. 3 persistent warm-started 1-iter structured CEM inside `plan_discrete_efe`."""
    # Deep dense traced tPC-H network (3 hidden layers, leaky top 2 layers with eligibility traces)
    num_actions = 4
    horizon = 4
    cfg = make_tpch_config(
        obs_dim=4,
        num_hidden=3,
        min_width=10,
        leaky_top_layers=2,
        max_delay=12,
        input_size=num_actions,
        control_mod=True,
    )
    model = GraphModel(cfg, key=jr.PRNGKey(11))
    st0 = GraphModel.zero_activities(cfg)

    cem0 = init_discrete_cem_state(num_actions, horizon)
    assert cem0.proposal_probs.shape == (horizon, num_actions)
    assert not bool(cem0.initialized)

    # Shift check
    cem_custom = cem0._replace if hasattr(cem0, "_replace") else None
    shifted = shift_discrete_cem_state(cem0)
    assert shifted.proposal_probs.shape == (horizon, num_actions)
    assert jnp.allclose(shifted.proposal_probs[-1], jnp.full((num_actions,), 1.0 / num_actions))

    # JIT-compiled 1-iter warm-started CEM across 3 sequential steps
    target = {"obs": jnp.array([1.0, -1.0, 0.5, 0.0])}

    @jax.jit
    def _plan_step(cem_st, key):
        return plan_discrete_efe(
            model,
            st0,
            num_actions=num_actions,
            horizon=horizon,
            key=key,
            method="cem",
            n_candidates=16,
            n_elites=4,
            n_iters=1,
            n_particles=2,
            cem_state=cem_st,
            random_walk_frac=0.25,
            efe_kwargs={"target_obs": target, "w_pragmatic": 1.0, "w_state_ig": 0.1},
        )

    plan1 = _plan_step(cem0, jr.PRNGKey(1))
    assert plan1.cem_state is not None
    assert bool(plan1.cem_state.initialized)
    assert plan1.best_sequence.shape == (horizon,)
    assert jnp.all(jnp.isfinite(plan1.action_probs))
    assert jnp.isclose(jnp.sum(plan1.action_probs), 1.0, atol=1e-5)

    plan2 = _plan_step(plan1.cem_state, jr.PRNGKey(2))
    assert plan2.cem_state is not None
    assert jnp.all(jnp.isfinite(plan2.cem_state.proposal_probs))
    assert jnp.allclose(jnp.sum(plan2.cem_state.proposal_probs, axis=-1), 1.0, atol=1e-5)
    # Warm-started plan2 should match or beat cold-start quality without blowing up
    assert jnp.isfinite(plan2.best_efe)
