"""Tests for Pillar 3: Post-Settle Laplace State Uncertainty & Multi-Particle EFE Rollouts."""

import math
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.memory import (
    WhitenedSequenceMemoryConfig,
    context_dim,
    init_whitened_sequence_memory,
    pack_context,
    write_whitened_sequence_memory,
)
from pc_nox.models.graph import (
    BayesianHeadConfig,
    DirichletSwitchConfig,
    GraphModel,
    GraphModelConfig,
    NodeSpec,
    compute_efe,
    estimate_state_uncertainty,
    evaluate_action_sequences,
    extract_graph_features,
    init_bayesian_head_for_graph,
    init_dirichlet_switch,
    plan_cem_efe,
    rollout_particles,
    sample_state_posterior,
    update_bayesian_linear_head,
)
from pc_nox.utils.node_specs import (
    add_precision_modulator,
    make_config,
    make_tpch_config,
    make_tpch_conv_specs,
    make_tpch_specs,
)


# --------------------------------------------------------------------------- #
# 1. Exact Kalman / Bayesian Posterior Precision Equivalence
# --------------------------------------------------------------------------- #

def test_exact_ggn_and_hessian_match_analytical_kalman_precision():
    """For a linear-Gaussian model (z ~ N(prior, pi_z^-1), y = C z + eps with pi_y,
    plus external prior & L2 activity decay), exact_ggn and exact_hessian must
    match analytical diag(pi_z + C^T pi_y C + pi_ext + lambda_act) identically."""
    pi_z, pi_y, pi_ext, act_decay = 1.5, 4.0, 2.5, 0.3
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("z", "pcn", 5, td_act_fn="identity", td_precision=pi_z, activity_decay=act_decay),
            NodeSpec("obs", "tpch_obs", 4, parents=("z",), clamped=True, td_precision=pi_y),
        ),
        activity_reg_type="l2",
    )
    model = GraphModel(cfg, key=jr.PRNGKey(0))
    obs = {"obs": jr.normal(jr.PRNGKey(1), (4,))}
    ext_priors = {"z": (jnp.zeros((5,)), jnp.asarray(pi_ext))}
    states = model.settle_scan(optax.sgd(0.05), {}, obs, n_steps=10, external_priors=ext_priors)

    unc_ggn = estimate_state_uncertainty(model, {}, states, obs, method="exact_ggn", external_priors=ext_priors)
    unc_hess = estimate_state_uncertainty(model, {}, states, obs, method="exact_hessian", external_priors=ext_priors)

    C = model.nodes["obs"].op_parents_curr.weight
    expected_diag = pi_z + pi_ext + act_decay + pi_y * jnp.sum(C * C, axis=0)

    assert jnp.allclose(unc_ggn.precision["z"], expected_diag, atol=1e-5, rtol=1e-5)
    assert jnp.allclose(unc_hess.precision["z"], expected_diag, atol=1e-5, rtol=1e-5)
    assert jnp.allclose(unc_ggn.variance["z"], 1.0 / expected_diag, atol=1e-5)
    expected_ent = 0.5 * jnp.sum(jnp.log(2.0 * jnp.pi * jnp.e / expected_diag))
    assert jnp.allclose(unc_ggn.entropy["z"], expected_ent, atol=1e-5)


def test_exact_ggn_matches_hessian_on_cross_entropy_leaf():
    """For a linear logit head with energy='ce', exact_ggn Fisher curvature matches exact Hessian."""
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("z", "pcn", 4, td_act_fn="identity", td_precision=1.0),
            NodeSpec("y", "tpch_obs", 3, parents=("z",), clamped=True, energy="ce", td_precision=2.0),
        )
    )
    model = GraphModel(cfg, key=jr.PRNGKey(3))
    obs = {"y": jnp.array([1.0, 0.0, 0.0])}
    states = {"z": jr.normal(jr.PRNGKey(4), (4,))}

    unc_ggn = estimate_state_uncertainty(model, {}, states, obs, method="exact_ggn")
    unc_hess = estimate_state_uncertainty(model, {}, states, obs, method="exact_hessian")
    assert jnp.allclose(unc_ggn.precision["z"], unc_hess.precision["z"], atol=1e-5, rtol=1e-5)


def test_hutchinson_ggn_unbiased_and_scales_to_conv_and_full_graph():
    """Hutchinson Rademacher GGN approximates exact_ggn closely and runs cleanly
    on spatial TpchConvNode stacks and heterogeneous DPC+bPC+Pillar-1 graphs."""
    specs = make_tpch_specs(obs_dim=6, num_hidden=2, min_width=8, leaky_top_layers=1, dpc_modulator=True, dpc_dynamics_mode="sticky")
    specs = add_precision_modulator(specs, ["obs"], name="prec_mod", kind="pcn", dim=4)
    cfg = make_config(specs, bidirectional=True, td_precision=1.0, bu_precision=1e-2, trace_mode="accumulate")
    model = GraphModel(cfg, key=jr.PRNGKey(5))
    s_prev = GraphModel.zero_activities(cfg)
    obs = {"obs": jr.normal(jr.PRNGKey(6), (6,))}
    s_curr = model.settle_scan(optax.sgd(0.1), s_prev, obs, n_steps=5)

    unc_exact = estimate_state_uncertainty(model, s_prev, s_curr, obs, method="exact_ggn")
    unc_hutch = estimate_state_uncertainty(
        model, s_prev, s_curr, obs, method="hutchinson_ggn", n_probes=512, key=jr.PRNGKey(7),
    )
    for name in unc_exact.precision:
        assert jnp.all(unc_hutch.precision[name] > 0.0)
        # Relative error with 512 probes should be modest
        rel = jnp.mean(jnp.abs(unc_hutch.precision[name] - unc_exact.precision[name]) / unc_exact.precision[name])
        assert float(rel) < 0.2

    # Spatial TpchConvNode graph (auto picks hutchinson_ggn when dim > threshold)
    conv_specs = make_tpch_conv_specs(obs_shape=(2, 8, 8), channels=[4, 4], core_dim=8)
    conv_cfg = make_config(conv_specs)
    conv_model = GraphModel(conv_cfg, key=jr.PRNGKey(8))
    cs0 = GraphModel.zero_activities(conv_cfg)
    c_obs = {"obs": jnp.ones((2, 8, 8))}
    cs1 = conv_model.settle_scan(optax.sgd(0.05), cs0, c_obs, n_steps=2)
    c_unc = estimate_state_uncertainty(conv_model, cs0, cs1, c_obs, method="auto", n_probes=16, key=jr.PRNGKey(9))
    assert all(bool(jnp.all(jnp.isfinite(v) & (v > 0.0))) for v in c_unc.variance.values())


# --------------------------------------------------------------------------- #
# 2. End-to-End 3-Pillar Rollouts + W-MCAHN + EFE Decomposition
# --------------------------------------------------------------------------- #

def test_three_pillar_rollouts_and_efe_decomposition():
    """Combine Pillar 1 (precision) + Pillar 2 (Bayesian head + Dirichlet) +
    Pillar 3 (Laplace uncertainty + rollouts) + Tier-3 W-MCAHN branches and
    verify every EFE component's sign, monotonicity, and sensitivity."""
    specs = make_tpch_specs(obs_dim=4, num_hidden=2, min_width=8, leaky_top_layers=1)
    specs = add_precision_modulator(specs, ["obs"], name="prec_mod", kind="pcn", dim=4)
    cfg = make_config(specs, input_size=2, trace_mode="accumulate")
    model = GraphModel(cfg, key=jr.PRNGKey(10))

    s0 = GraphModel.zero_activities(cfg)
    obs = {"obs": jnp.array([1.0, -0.5, 0.5, 0.0])}
    ctrl0 = jnp.array([0.2, -0.3])
    s1 = model.settle_scan(optax.sgd(0.1), s0, obs, control_input=ctrl0, n_steps=5)
    unc = estimate_state_uncertainty(model, s0, s1, obs, control_input=ctrl0, method="exact_ggn")

    # Pillar 2 Bayesian reward head + Dirichlet head
    r_head, r_cfg = init_bayesian_head_for_graph(model, ("h1", "core"), out_dim=1, config=BayesianHeadConfig(cov_mode="sherman_morrison"))
    d_state = init_dirichlet_switch(DirichletSwitchConfig(num_branches=3))

    # Tier-3 W-MCAHN with two stored branches from s1
    wm_nodes = ("h0", "h1", "core")
    wm_cfg = WhitenedSequenceMemoryConfig(capacity=16, similarity_threshold=0.5, whiten_mode="sherman_morrison")
    wm = init_whitened_sequence_memory(context_dim(model, wm_nodes), wm_cfg)
    q1 = pack_context(s1, wm_nodes)
    wm = write_whitened_sequence_memory(wm, q1, q1 + 0.5, jnp.asarray(1.0), wm_cfg)
    wm = write_whitened_sequence_memory(wm, q1 * 0.99, q1 - 0.5, jnp.asarray(1.0), wm_cfg)

    ctrl_seq = jnp.zeros((4, 2))
    roll = rollout_particles(
        model, s1, control_seq=ctrl_seq, key=jr.PRNGKey(11), n_particles=12,
        state_uncertainty=unc, latent_noise_scale=0.1,
        bayesian_heads={"reward": (r_head, r_cfg, ("h1", "core"))},
        wmcahn_memory=(wm, wm_cfg, wm_nodes), wmcahn_branch_k=2,
    )
    assert roll.obs_preds["obs"].shape == (12, 4, 4)
    assert roll.obs_precisions["obs"].shape == (12, 4, 4)
    assert roll.head_samples["reward"].shape == (12, 4, 1)
    assert roll.head_param_ig["reward"].shape == (12, 4)

    efe = compute_efe(
        roll,
        target_obs={"obs": jnp.zeros((4,))},
        dirichlet_head=(d_state, None),
        w_pragmatic=1.0, w_state_ig=1.0, w_param_ig=1.0,
    )
    assert bool(jnp.isfinite(efe.total))
    assert float(efe.pragmatic_risk) >= 0.0
    assert float(efe.state_ig) >= 0.0
    assert float(efe.param_ig) > 0.0

    # Updating r_head repeatedly on the visited trajectory reduces param_ig
    r_head_trained = r_head
    for t in range(4):
        feat_t = extract_graph_features({k: v[0, t] for k, v in roll.states.items()}, ("h1", "core"))
        for _ in range(10):
            r_head_trained = update_bayesian_linear_head(r_head_trained, feat_t, jnp.array([1.0]), r_cfg)

    roll_trained = rollout_particles(
        model, s1, control_seq=ctrl_seq, key=jr.PRNGKey(11), n_particles=12,
        state_uncertainty=unc, latent_noise_scale=0.1,
        bayesian_heads={"reward": (r_head_trained, r_cfg, ("h1", "core"))},
    )
    efe_before = compute_efe(roll, target_obs={"obs": jnp.zeros((4,))})
    efe_after = compute_efe(roll_trained, target_obs={"obs": jnp.zeros((4,))})
    assert float(efe_after.param_ig) < float(efe_before.param_ig)


# --------------------------------------------------------------------------- #
# 3. Pure-JAX Active Inference CEM Planning (Pragmatic + Epistemic Exploration)
# --------------------------------------------------------------------------- #

def test_plan_cem_efe_optimises_pragmatic_goal_and_epistemic_exploration():
    """Verify CEM EFE planner:
      1. Minimises pragmatic goal distance cleanly below zero-action baseline.
      2. Under pure epistemic objective (w_pragmatic=0, w_param_ig=1), steers
         actions away from a visited region toward an unseen novel region!"""
    # Construct a clean controllable linear-like temporal graph:
    # core_{t} = tanh(W_in @ a_t), obs_t = C @ core_t with W_in = I, C = I
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 2, td_act_fn="identity"),
            NodeSpec("obs", "tpch_obs", 2, parents=("core",), clamped=True),
        ),
        input_size=2,
    )
    model = GraphModel(cfg, key=jr.PRNGKey(0))
    # Set W_rec = 0, W_in = I, b_in = 0 (if present), C = I so obs_t == a_t exactly!
    model = eqx.tree_at(
        lambda m: (
            m.nodes["core"].op_rec.weight,
            m.nodes["core"].op_in.weight,
            m.nodes["obs"].op_parents_curr.weight,
        ),
        model,
        (jnp.zeros((2, 2)), jnp.eye(2), jnp.eye(2)),
    )
    if model.nodes["core"].op_in.bias is not None:
        model = eqx.tree_at(lambda m: m.nodes["core"].op_in.bias, model, jnp.zeros((2,)))
    s0 = GraphModel.zero_activities(cfg)

    # 1. Pragmatic goal reaching: goal = [0.8, -0.6]
    goal = jnp.array([0.8, -0.6])
    plan_goal = plan_cem_efe(
        model, s0, horizon=3, action_dim=2, key=jr.PRNGKey(1),
        n_candidates=64, n_elites=8, n_iters=6, n_particles=4,
        efe_kwargs={"target_obs": {"obs": goal}, "w_pragmatic": 1.0, "w_state_ig": 0.0, "w_param_ig": 0.0},
    )
    zero_efe, _ = evaluate_action_sequences(
        model, s0, jnp.zeros((1, 3, 2)), key=jr.PRNGKey(2), n_particles=4,
        efe_kwargs={"target_obs": {"obs": goal}, "w_pragmatic": 1.0, "w_state_ig": 0.0, "w_param_ig": 0.0},
    )
    assert float(plan_goal.best_efe) < 0.05 * float(zero_efe[0])
    assert jnp.allclose(plan_goal.best_actions[0], goal, atol=0.15)

    # 2. Pure Epistemic Exploration (Novelty): train head exclusively along axis 0 ([a0, 0]),
    # so axis 1 ([0, +-1]) has much higher param_ig!
    head, h_cfg = init_bayesian_head_for_graph(
        model, ("core",), out_dim=1, config=BayesianHeadConfig(cov_mode="sherman_morrison", use_bias=False),
    )
    for x0 in jnp.linspace(-1.0, 1.0, 40):
        head = update_bayesian_linear_head(head, jnp.array([x0, 0.0]), jnp.array([0.0]), h_cfg)

    plan_epi = plan_cem_efe(
        model, s0, horizon=2, action_dim=2, key=jr.PRNGKey(3),
        n_candidates=64, n_elites=8, n_iters=3, n_particles=4,
        bayesian_heads={"novelty": (head, h_cfg, ("core",))},
        efe_kwargs={"w_pragmatic": 0.0, "w_state_ig": 0.0, "w_param_ig": 1.0},
    )
    # Planner must strongly prefer exploring the unseen axis 1 (|a1| > |a0|)!
    mean_abs = jnp.mean(jnp.abs(plan_epi.best_actions), axis=0)
    assert float(mean_abs[1]) > 2.0 * float(mean_abs[0])
    assert float(plan_epi.breakdown.param_ig) > 0.2
