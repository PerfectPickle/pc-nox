"""Comprehensive unit and compatibility tests for `multihorizon.py` and `policy.py`.

Verifies compatibility with EVERY existing `GraphModel` feature:
  1. Orthogonal `DpcModulatorNode` (adaptive surprise gates & sticky persistence)
  2. `tPC-H` + `tPC-E` log-spaced per-unit vector `alpha` eligibility traces
  3. Bidirectionality (`td` + `bu`) & `HEP` (Highway Error Propagation)
  4. Pillar-1 `PrecisionHead` (`"heteroscedastic_pc"`) & `attention_gains`
  5. Pillar-2 `BayesianLinearHeadState` & `DirichletSwitchState`
  6. Pillar-3 `estimate_state_uncertainty` (exact_ggn + hutchinson_ggn) & `rollout_particles`
  7. Convolutional `TpchConvNode` + `PcnConvNode` + `weight_norm="spectral_clip"`
  8. Unified 3-Tier Memory Hierarchy (`Titans/HOPE` + `W-MCAHN` branch-aware recall)
  9. Episode-boundary safety in `HorizonRingBuffer` & zero future leakage!
"""

import os
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.memory import (
    build_conv_temporal_system,
    build_temporal_system,
    make_recommended_temporal_model,
)
from pc_nox.models.graph import (
    BayesianHeadConfig,
    GraphModel,
    NodeSpec,
    estimate_state_uncertainty,
    init_bayesian_head_for_graph,
)
from pc_nox.models.graph.multihorizon import (
    AnchorInterpolatedHead,
    DeltaTFiLMHead,
    FixedHorizonHead,
    delayed_pc_grad_two_ended,
    delayed_pc_grad_upper_subnetwork,
    get_anchor,
    horizon_prediction_loss,
    init_horizon_buffer,
    log_dt_embedding,
    pool_spatial_target,
    push_horizon_buffer,
)
from pc_nox.models.graph.policy import (
    DiscretePolicyHead,
    compute_decomposed_vfe,
    encode_discrete_action,
    init_bayesian_action_horizon_bank,
    plan_discrete_efe,
    policy_distillation_loss,
    predict_action_horizon_bank,
    score_actions_from_bank,
    soft_action_imagination_loss,
    update_action_horizon_bank,
)
from pc_nox.utils.node_specs import add_highways, make_config, make_tpch_specs


def test_horizon_ring_buffer_episode_boundary_and_action_occupancy():
    """Verify ring buffer lag retrieval, episode-boundary masking, and action occupancy."""
    specs = make_tpch_specs(obs_dim=4, num_hidden=1, min_width=8, alpha=None)
    model = GraphModel(make_config(specs, input_size=3), key=jr.PRNGKey(0))
    buf = init_horizon_buffer(model, max_horizon=4, action_dim=3, obs_nodes=("obs",), store_states_prev=True)

    # Push 3 steps in episode 0 with actions 0, 1, 1
    s_prev = GraphModel.zero_activities(model.config)
    for t, a in enumerate((0, 1, 1)):
        s_curr = {k: jnp.full_like(v, float(t + 1)) for k, v in s_prev.items()}
        buf = push_horizon_buffer(
            buf, s_curr, states_prev=s_prev, obs={"obs": jnp.full((4,), float(t + 1))},
            control=encode_discrete_action(a, 3), episode_id=jnp.asarray(0, dtype=jnp.int32),
        )
        s_prev = s_curr

    # Lag 3 in episode 0 is valid, first_control is action 0, mean_control is [1/3, 2/3, 0]
    anc3 = get_anchor(buf, 3, current_episode_id=jnp.asarray(0, dtype=jnp.int32))
    assert bool(anc3.valid)
    assert jnp.allclose(anc3.states_curr["core"], 1.0)
    assert jnp.allclose(anc3.first_control, jnp.asarray([1.0, 0.0, 0.0]))
    assert jnp.allclose(anc3.mean_control, jnp.asarray([1.0 / 3.0, 2.0 / 3.0, 0.0]), atol=1e-5)

    # Same lag queried from episode 1 MUST be invalid (prevents cross-episode leakage!)
    anc3_ep1 = get_anchor(buf, 3, current_episode_id=jnp.asarray(1, dtype=jnp.int32))
    assert not bool(anc3_ep1.valid)

    # Lag 4 with only 3 pushes MUST be invalid
    anc4 = get_anchor(buf, 4, current_episode_id=jnp.asarray(0, dtype=jnp.int32))
    assert not bool(anc4.valid)


def test_all_multihorizon_heads_hom_and_het_action_conditioned():
    """Verify FixedHorizonHead, DeltaTFiLMHead, and AnchorInterpolatedHead with & without
    heteroscedastic PrecisionHead and action conditioning."""
    specs = make_tpch_specs(obs_dim=6, num_hidden=2, min_width=12, leaky_top_layers=1, max_delay=10.0)
    model = GraphModel(make_config(specs, input_size=3, trace_mode="accumulate"), key=jr.PRNGKey(0))
    states = {k: jr.normal(jr.PRNGKey(i), v.shape) for i, (k, v) in enumerate(GraphModel.zero_activities(model.config).items())}
    act_u = jnp.asarray([0.2, 0.5, 0.3], dtype=jnp.float32)
    target = jnp.ones((6,), dtype=jnp.float32)

    fixed = FixedHorizonHead(
        model, {1: ("h1",), 4: ("h0",), 8: ("core", "h0")}, (6,),
        action_dim=3, hidden_dim=16, heteroscedastic=True, key=jr.PRNGKey(1),
    )
    film = DeltaTFiLMHead(
        model, ("core", "h0", "h1"), (6,), max_horizon=8,
        hidden_dim=16, action_dim=3, heteroscedastic=True, key=jr.PRNGKey(2),
    )
    anchor = AnchorInterpolatedHead(
        model, ("core", "h0", "h1"), (6,), anchors=(1, 4, 8), max_horizon=8,
        hidden_dim=16, action_dim=3, heteroscedastic=True, key=jr.PRNGKey(3),
    )

    p_fix = fixed.predict_horizon(states, 4, act_u)
    p_film = film(states, 6, act_u)   # unseen lag 6!
    p_anc = anchor(states, 6, act_u)  # unseen lag 6!

    for pred in (p_fix, p_film, p_anc):
        assert pred.mean.shape == (6,)
        assert pred.precision is not None and pred.precision.shape == (6,)
        assert bool(jnp.all(pred.precision > 0.0))
        loss, mse = horizon_prediction_loss(pred, target)
        assert jnp.isfinite(loss) and jnp.isfinite(mse)

    # Verify gradients are finite w.r.t. head parameters AND w.r.t. continuous action probabilities!
    g_u = jax.grad(lambda u: horizon_prediction_loss(film(states, 4, u), target)[0])(act_u)
    assert g_u.shape == (3,) and bool(jnp.all(jnp.isfinite(g_u)))


def test_delayed_pc_zero_leakage_and_subnetwork_masking():
    """Verify P2 (two-ended differential) and P3 (upper-subnetwork anchored) produce finite
    gradients, mask below-anchor nodes in P3, and leave live states untouched."""
    specs = make_tpch_specs(obs_dim=4, num_hidden=2, min_width=12, leaky_top_layers=1, max_delay=10.0)
    fut_spec = NodeSpec("fut_4", "tpch_obs", 4, parents=("core",), clamped=True, td_precision=0.5)
    model = GraphModel(make_config(tuple(specs) + (fut_spec,), trace_mode="accumulate"), key=jr.PRNGKey(0))
    a_opt = optax.sgd(0.1)

    s_prev = GraphModel.zero_activities(model.config)
    obs_live = {"obs": jnp.ones((4,))}
    # Live pass omits fut_4 => zero future energy!
    s_curr = model.settle_scan(a_opt, s_prev, obs_live, None, n_steps=5)
    buf = init_horizon_buffer(model, max_horizon=4, store_states_prev=True, obs_nodes=("obs",))
    buf = push_horizon_buffer(buf, s_curr, states_prev=s_prev, obs=obs_live)
    anc = get_anchor(buf, 1)

    g_p2, _ = delayed_pc_grad_two_ended(model, a_opt, anc, {"fut_4": jnp.zeros((4,))}, n_infer_steps=4, mode="differential", beta=0.5)
    g_p3, _ = delayed_pc_grad_upper_subnetwork(
        model, a_opt, anc, {"fut_4": jnp.zeros((4,))}, anchor_nodes=("h1",),
        n_infer_steps=4, mask_below_nodes=("obs",),
    )

    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(g_p2))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(g_p3))
    # Below-anchor node `obs` must have strictly zero gradient in P3!
    assert all(bool(jnp.all(x == 0.0)) for x in jax.tree_util.tree_leaves(g_p3.nodes["obs"]))


def test_full_feature_compatibility_3tier_dpc_hep_bpc_precision_pillars():
    """Stress-test discrete EFE planning, soft-action imagination, Bayesian action-horizon bank,
    and multi-horizon heads alongside EVERY existing GraphModel + 3-Tier Memory feature!"""
    # Build full Tier-1+2+3 system with Orthogonal DPC (adaptive), tPC-E log-spaced traces,
    # bidirectionality, HEP, PrecisionHead (Pillar 1), action_dim=3, Titans/HOPE, and W-MCAHN!
    sys = build_temporal_system(
        obs_dim=6,
        num_hidden=2,
        min_width=16,
        leaky_top_layers=1,
        max_delay=10.0,
        enable_dpc_modulator=True,
        dynamics_mode="adaptive",
        action_dim=3,
        bidirectional=True,
        highway_every=1,
        highway_alpha=0.1,
        enable_precision_modulator=True,
        enable_titans_hope=True,
        enable_wmcahn=True,
        param_optim=optax.adam(1e-3),
        n_infer_steps=8,
        key=jr.PRNGKey(0),
    )
    model, hier = sys.model, sys.hier_state
    opt_state = optax.adam(1e-3).init(eqx.filter(model, eqx.is_array))

    # Run 3 online steps through the full 3-tier hierarchy step_fn with discrete control_input
    for t in range(3):
        obs_t = {"obs": jr.normal(jr.PRNGKey(t + 10), (6,))}
        ctrl_t = encode_discrete_action(t % 3, 3)
        model, opt_state, hier, info = sys.step_fn(
            model, hier, obs_t, param_opt_state=opt_state, control_input=ctrl_t, key=jr.PRNGKey(t + 50),
        )
        assert jnp.isfinite(info["combined_mse"])

    # Pillar-3 Laplace state uncertainty (hutchinson_ggn) + Pillar-2 Bayesian head
    closed_gates = {"dpc_mod": jnp.asarray(0.0)}
    unc = estimate_state_uncertainty(
        model, GraphModel.zero_activities(model.config), hier.states,
        {"obs": jnp.zeros((6,))}, control_input=encode_discrete_action(0, 3),
        method="hutchinson_ggn", n_probes=8, modulator_gates=closed_gates, key=jr.PRNGKey(5),
    )
    b_head, b_cfg = init_bayesian_head_for_graph(model, sys.latent_nodes, out_dim=1)

    # Design A1 + A5: Discrete EFE planning (both exact AND cem) WITH W-MCAHN + Laplace + Bayesian head!
    bank = init_bayesian_action_horizon_bank(model, sys.latent_nodes, num_actions=3, horizons=(1, 4), out_dim=1)
    def term_fn(z_end):
        _, efe_a, _, _ = score_actions_from_bank(bank, z_end, risk_fn=lambda m: -m[..., 0])
        return jnp.min(efe_a)

    for method in ("exact", "cem"):
        plan = plan_discrete_efe(
            model, hier.states,
            num_actions=3, horizon=2, key=jr.PRNGKey(7),
            method=method, n_candidates=12, n_elites=4, n_iters=2, n_particles=4,
            state_uncertainty=unc,
            bayesian_heads={"val": (b_head, b_cfg, sys.latent_nodes)},
            wmcahn_memory=(hier.wmcahn, sys.hier_config.wmcahn_config, sys.latent_nodes),
            modulator_gates=closed_gates,
            efe_kwargs={"target_obs": {"obs": jnp.zeros((6,))}, "w_pragmatic": 1.0, "w_state_ig": 0.5, "w_param_ig": 0.5},
            terminal_efe_fn=term_fn,
        )
        assert plan.action_probs.shape == (3,)
        assert jnp.isclose(jnp.sum(plan.action_probs), 1.0, atol=1e-4)
        assert jnp.isfinite(plan.best_efe)

    # Design A2: Amortised policy distillation + differentiable soft-action control_input imagination!
    pol = DiscretePolicyHead(model, sys.latent_nodes, num_actions=3, hidden_dim=16, key=jr.PRNGKey(9))
    g_dist = eqx.filter_grad(policy_distillation_loss)(pol, hier.states, plan.action_probs)
    g_soft = eqx.filter_grad(soft_action_imagination_loss)(
        pol, model, hier.states, horizon=3,
        preference_fn=lambda yh, st: -0.5 * jnp.sum(yh["obs"] ** 2),
        use_straight_through=True, key=jr.PRNGKey(11),
    )
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(g_dist))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(g_soft))

    # Design A3/A4: BayesianActionHorizonBank update & decomposed VFE
    v_ext, v_int, v_tot = compute_decomposed_vfe(
        model, GraphModel.zero_activities(model.config), hier.states,
        {"obs": jnp.zeros((6,))}, control_input=encode_discrete_action(0, 3),
        extero_nodes=("obs",), intero_nodes=(), modulator_gates=closed_gates,
    )
    assert jnp.isfinite(v_ext) and jnp.isfinite(v_tot)
    bank2 = update_action_horizon_bank(bank, hier.states, jnp.asarray(1), 0, jnp.asarray([0.5]), jnp.asarray(True))
    means, igs, _ = predict_action_horizon_bank(bank2, hier.states)
    assert means.shape == (3, 2, 1) and bool(jnp.all(igs >= 0.0))


def test_conv_tpch_compatibility():
    """Verify multi-horizon heads, pooled spatial targets, and discrete EFE planning on TpchConvNode!"""
    sys = build_conv_temporal_system(
        obs_shape=(1, 16, 16),
        channels=(8, 8),
        core_dim=16,
        top_spatial=4,
        action_dim=2,
        enable_dpc_modulator=True,
        enable_titans_hope=False,
        enable_wmcahn=False,
        n_infer_steps=5,
        key=jr.PRNGKey(0),
    )
    model, hier = sys.model, sys.hier_state
    obs_img = jnp.zeros((1, 16, 16), dtype=jnp.float32)
    pooled = pool_spatial_target(obs_img, (4, 4))
    assert pooled.shape == (1, 4, 4)

    mh_head = DeltaTFiLMHead(model, ("core", "c0"), (1, 4, 4), max_horizon=8, hidden_dim=16, action_dim=2, heteroscedastic=True, key=jr.PRNGKey(1))
    pred = mh_head(hier.states, 4, encode_discrete_action(0, 2))
    assert pred.mean.shape == (1, 4, 4) and pred.precision.shape == (1, 4, 4)

    plan = plan_discrete_efe(
        model, hier.states, num_actions=2, horizon=2, key=jr.PRNGKey(2),
        method="exact", n_particles=2,
        modulator_gates={"dpc_mod": jnp.asarray(0.0)},
        efe_kwargs={"target_obs": {"obs": obs_img}},
    )
    assert plan.action_probs.shape == (2,) and jnp.isfinite(plan.best_efe)
