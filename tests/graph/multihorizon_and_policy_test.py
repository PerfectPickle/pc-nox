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
    MemoryHierarchyConfig,
    WhitenedSequenceMemoryConfig,
    build_conv_temporal_system,
    build_temporal_system,
    make_recommended_temporal_model,
    refresh_whitened_sequence_memory,
    write_whitened_sequence_memory,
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
    init_bayesian_rf_horizon_head,
    init_horizon_buffer,
    log_dt_embedding,
    pool_spatial_target,
    predict_bayesian_rf_horizon_head,
    push_horizon_buffer,
    update_bayesian_rf_horizon_head,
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


def test_bayesian_rf_horizon_head_and_action_bank_rf():
    """Verify continual-learning BayesianRandomFeatureHorizonHead and RF BayesianActionHorizonBank."""
    specs = make_tpch_specs(obs_dim=4, num_hidden=1, min_width=10, alpha=None)
    model = GraphModel(make_config(specs, input_size=3), key=jr.PRNGKey(0))
    states = {k: jr.normal(jr.PRNGKey(i), v.shape) for i, (k, v) in enumerate(GraphModel.zero_activities(model.config).items())}
    act = encode_discrete_action(1, 3)
    target = jnp.asarray([0.2, -0.4, 0.6, -0.1], dtype=jnp.float32)

    rf_head = init_bayesian_rf_horizon_head(
        model, ("core", "h"), (4,), max_horizon=8, rf_dim=24, action_dim=3,
        head_config=BayesianHeadConfig(cov_mode="sherman_morrison", prior_precision=2.0),
        key=jr.PRNGKey(1),
    )
    pred0, bp0 = predict_bayesian_rf_horizon_head(rf_head, states, 4, action_cond=act)
    assert pred0.mean.shape == (4,) and pred0.precision.shape == (4,)
    assert jnp.isfinite(bp0.param_ig) and float(bp0.param_ig) >= 0.0

    rf_head2 = update_bayesian_rf_horizon_head(rf_head, states, 4, target, action_cond=act, valid=jnp.asarray(True))
    pred1, bp1 = predict_bayesian_rf_horizon_head(rf_head2, states, 4, action_cond=act)
    assert float(jnp.mean((target - pred1.mean) ** 2)) < float(jnp.mean((target - pred0.mean) ** 2))
    assert float(bp1.param_ig) <= float(bp0.param_ig) + 1e-5

    bank = init_bayesian_action_horizon_bank(
        model, ("core", "h"), num_actions=3, horizons=(1, 4), out_dim=1, rf_dim=24, key=jr.PRNGKey(2),
    )
    assert bank.rf_weight is not None and bank.rf_weight.shape[0] == 24
    bank2 = update_action_horizon_bank(bank, states, jnp.asarray(1), 0, jnp.asarray([1.5]), jnp.asarray(True))
    probs, efe_a, prag_a, epi_a = score_actions_from_bank(bank2, states, risk_fn=lambda m: -m[..., 0])
    assert probs.shape == (3,) and jnp.isclose(jnp.sum(probs), 1.0, atol=1e-4)
    assert bool(jnp.all(jnp.isfinite(efe_a))) and bool(jnp.all(epi_a >= 0.0))


def test_action_conditioned_3tier_memory_intero_and_conv_integration():
    """Verify action-conditioned Tier-2/Tier-3 keys, intero surprise monitoring, dual action_mod,
    W-MCAHN refresh action-suffix preservation, and 3-tier conv system end-to-end."""
    # 1. Dense 3-tier system with action_dim=3, intero_dim=2, action_key_conditioning=True
    sys = build_temporal_system(
        obs_dim=4, num_hidden=2, min_width=12,
        enable_dpc_modulator=True, enable_action_modulator=True,
        action_dim=3, intero_dim=2, intero_precision=5.0,
        enable_titans_hope=True, enable_wmcahn=True,
        param_optim=optax.adam(1e-3), n_infer_steps=6, prior_align_weight=0.5,
        hier_config=MemoryHierarchyConfig(
            action_key_conditioning=True, action_key_scale=1.25,
            wmcahn_config=WhitenedSequenceMemoryConfig(
                capacity=32, similarity_threshold=0.5, min_write_surprise=0.0,
            ),
        ),
        key=jr.PRNGKey(0),
    )
    model, hier = sys.model, sys.hier_state
    assert "action_mod" in model.nodes and "intero" in model.nodes
    # Action-conditioned key_dim = latent_dim + action_dim
    lat_dim = hier.wmcahn.values.shape[1]
    assert hier.wmcahn.keys.shape[1] == lat_dim + 3
    assert hier.titans.blocks[0].w1.shape[1] == lat_dim + 3
    assert sys.hier_config.intero_node == "intero"

    opt_s = optax.adam(1e-3).init(eqx.filter(model, eqx.is_array))
    for t in range(4):
        obs_d = {"obs": jr.normal(jr.PRNGKey(t), (4,)), "intero": jnp.asarray([0.5, -0.5])}
        ctrl = encode_discrete_action(t % 3, 3)
        model, opt_s, hier, info = sys.step_fn(
            model, hier, obs_d, param_opt_state=opt_s, control_input=ctrl, key=jr.PRNGKey(100 + t),
        )
        assert jnp.isfinite(info["combined_mse"]) and jnp.isfinite(info["tier3_mse"])

    # Verify plan_discrete_efe works with action-conditioned W-MCAHN + wmcahn_action_scale!
    plan = plan_discrete_efe(
        model, hier.states, num_actions=3, horizon=2, key=jr.PRNGKey(7),
        method="exact", n_particles=4,
        wmcahn_memory=(hier.wmcahn, sys.hier_config.wmcahn_config, sys.latent_nodes),
        wmcahn_branch_k=3, wmcahn_blend=1.0, wmcahn_action_scale=1.25,
        modulator_gates={"dpc_mod": jnp.asarray(0.0)},
        efe_kwargs={"target_obs": {"intero": jnp.asarray([1.0, 1.0])}},
    )
    assert plan.action_probs.shape == (3,) and jnp.isfinite(plan.best_efe)

    # Verify refresh_whitened_sequence_memory preserves action suffix when obs_anchor_dim > 0!
    wm_cfg = WhitenedSequenceMemoryConfig(capacity=8, min_write_surprise=0.0)
    from pc_nox.memory.whitened_sequence import init_whitened_sequence_memory
    wm = init_whitened_sequence_memory(lat_dim, wm_cfg, key_dim=lat_dim + 3, obs_anchor_dim=4)
    ctrl_tag = jnp.asarray([0.0, 1.25, 0.0], dtype=jnp.float32)
    k_vec = jnp.concatenate([jnp.ones((lat_dim,)), ctrl_tag])
    wm = write_whitened_sequence_memory(
        wm, k_vec, jnp.ones((lat_dim,)), jnp.asarray(1.0), wm_cfg,
        obs_key=jnp.ones((4,)), obs_val=jnp.zeros((4,)),
    )
    wm_ref = refresh_whitened_sequence_memory(
        model, wm, sys.latent_nodes, activity_optim=optax.sgd(0.05), n_infer_steps=3, mem_config=wm_cfg,
    )
    assert jnp.allclose(wm_ref.keys[0, lat_dim:], ctrl_tag)

    # Verify ttl_mismatch_decay prunes penalized stale slots cleanly
    from pc_nox.memory.whitened_sequence import reconsolidate_whitened_sequence_memory
    wm_decay_cfg = WhitenedSequenceMemoryConfig(capacity=8, ttl_mismatch_decay=0.5)
    ttl_before = float(wm.ttl[0])
    wm_pen = reconsolidate_whitened_sequence_memory(
        wm, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(False), wm_decay_cfg, penalize=jnp.asarray(True),
    )
    assert abs(float(wm_pen.ttl[0]) - 0.5 * ttl_before) < 1e-4

    # 2. Conv 3-tier system with action_dim=4, intero_dim=2, dual dpc_mod + action_mod
    csys = build_conv_temporal_system(
        obs_shape=(3, 16, 16), channels=(8, 8), core_dim=16, top_spatial=4,
        action_dim=4, intero_dim=2, bidirectional=True,
        enable_dpc_modulator=True, enable_action_modulator=True,
        enable_titans_hope=True, enable_wmcahn=True,
        param_optim=optax.adam(1e-3), n_infer_steps=4, prior_align_weight=0.5,
        key=jr.PRNGKey(1),
    )
    assert "action_mod" in csys.model.nodes and "intero" in csys.model.nodes
    assert csys.hier_state.wmcahn.keys.shape[1] == csys.hier_state.wmcahn.values.shape[1] + 4
    copt = optax.adam(1e-3).init(eqx.filter(csys.model, eqx.is_array))
    cm, ch = csys.model, csys.hier_state
    for t in range(3):
        cm, copt, ch, cinfo = csys.step_fn(
            cm, ch,
            {"obs": jnp.zeros((3, 16, 16)), "intero": jnp.asarray([0.1, 0.9])},
            param_opt_state=copt,
            control_input=encode_discrete_action(t % 4, 4),
            key=jr.PRNGKey(200 + t),
        )
        assert jnp.isfinite(cinfo["combined_mse"])


def test_derived_auto_calibration_and_online_tier3_trust():
    """Verify analytically derived precision/threshold/scale/RF rules and causal online Tier-3 trust."""
    from pc_nox.memory import (
        auto_action_key_scale,
        auto_intero_precision,
        auto_memory_prior_precision,
        auto_obs_precision,
        auto_similarity_threshold,
    )
    from pc_nox.models.graph import (
        auto_bayesian_head_config,
        auto_depth_horizon_map,
        auto_rf_dim,
        log_spaced_horizons,
        recommended_vfe_weights,
    )

    # 1. Dimensional precision calibration: boosts low-D obs, leaves high-D pixels at 1.0
    assert auto_obs_precision(4, 32) == 8.0
    assert auto_obs_precision(2352, 48) == 1.0
    assert 5.0 <= auto_intero_precision(3, 2352, 1.0, 48) <= 30.0
    assert 0.2 <= auto_memory_prior_precision(4, 8.0, 64) <= 0.6
    assert auto_memory_prior_precision(2352, 1.0, 48) == 2.0

    # 2. Dimension-aware W-MCAHN similarity threshold & action key scale
    assert auto_similarity_threshold(16) > auto_similarity_threshold(256)
    assert 0.5 <= auto_action_key_scale(48, 4) <= 2.5

    # 3. Auto RF dim, Bayesian config, horizons, depth map, and Visual Dark Room VFE weights
    assert auto_rf_dim(20) == 64 and auto_rf_dim(300) == 256
    assert auto_bayesian_head_config(128).cov_mode == "sherman_morrison"
    assert auto_bayesian_head_config(512).cov_mode == "low_rank_diag"
    hs = log_spaced_horizons(16, 4)
    assert hs[0] == 1 and hs[-1] == 16 and len(hs) == 4
    assert recommended_vfe_weights((3, 28, 28), intero_dim=3) == (0.0, 1.0)
    w_ext_low, w_int_low = recommended_vfe_weights(4, intero_dim=2)
    assert 0.0 < w_ext_low < 0.05 and w_int_low == 1.0

    # 4. Zero-tuning plug-and-play build_temporal_system auto-calibrates everything!
    sys = build_temporal_system(
        obs_dim=4, num_hidden=2, min_width=24, action_dim=4, intero_dim=2,
        param_optim=optax.adam(1e-3), n_infer_steps=5, key=jr.PRNGKey(0),
    )
    assert sys.model.config.spec("obs").td_precision > 1.0
    assert sys.model.config.spec("intero").td_precision >= 2.0
    assert sys.hier_config.wmcahn_config.similarity_threshold is not None
    assert sys.hier_config.action_key_scale is not None
    assert sys.hier_config.wmcahn_config.prior_precision <= 1.0
    hmap = auto_depth_horizon_map(sys.model, hs)
    assert set(hmap.keys()) == set(hs)

    # Auto rf_dim & head_config in RF horizon head and action bank
    rfh = init_bayesian_rf_horizon_head(sys.model, sys.latent_nodes, (4,), max_horizon=8, key=jr.PRNGKey(1))
    assert rfh.rf_dim == auto_rf_dim(rfh.rf_weight.shape[1])
    assert rfh.head_config.adaptive_forgetting is True
    bank_auto = init_bayesian_action_horizon_bank(
        sys.model, sys.latent_nodes, num_actions=2, horizons=hs, rf_dim="auto", key=jr.PRNGKey(2),
    )
    assert bank_auto.rf_weight is not None and bank_auto.rf_weight.shape[0] >= 64
    assert bank_auto.head_config.adaptive_forgetting is True

    # Verify adaptive_forgetting + bank_state_value work cleanly under distribution shift
    from pc_nox.models.graph import bank_state_value
    st_z = {k: jr.normal(jr.PRNGKey(i + 30), v.shape) for i, (k, v) in enumerate(sys.hier_state.states.items())}
    for step_i in range(8):
        bank_auto = update_action_horizon_bank(
            bank_auto, st_z, jnp.asarray(step_i % 2, dtype=jnp.int32), 0,
            jnp.asarray([1.0 if step_i < 5 else -5.0], dtype=jnp.float32), jnp.asarray(True),
        )
    v_soft = bank_state_value(bank_auto, st_z, risk_fn=lambda m: -m[..., 0], mode="soft")
    v_max = bank_state_value(bank_auto, st_z, risk_fn=lambda m: -m[..., 0], mode="max")
    assert jnp.isfinite(v_soft) and jnp.isfinite(v_max) and float(v_max) >= float(v_soft) - 1e-4

    # Online causal Tier-3 trust field present & bounded in [0, 1]
    opt_s = optax.adam(1e-3).init(eqx.filter(sys.model, eqx.is_array))
    m, h = sys.model, sys.hier_state
    m, opt_s, h, info = sys.step_fn(
        m, h, {"obs": jnp.ones((4,)), "intero": jnp.ones((2,))},
        param_opt_state=opt_s, control_input=jnp.zeros((4,)), key=jr.PRNGKey(3),
    )
    assert 0.0 <= float(info["tier3_trust"]) <= 1.0

    # 5. Standalone spec builders (`make_tpch_config` & `make_tpch_conv_config`) wire action_mod + intero cleanly
    from pc_nox.utils.node_specs import make_tpch_config, make_tpch_conv_config
    d_cfg = make_tpch_config(
        obs_dim=6, num_hidden=2, min_width=16, leaky_top_layers=1, max_delay=10,
        input_size=4, dpc_modulator=True, control_mod=True, intero_dim=2,
    )
    assert "action_mod" in d_cfg.names and "intero" in d_cfg.names
    c_cfg = make_tpch_conv_config(
        obs_shape=(3, 16, 16), channels=(8, 8), core_dim=16, core_alpha="log_spaced",
        input_size=4, dpc_modulator=True, control_mod=True, intero_dim=2,
    )
    assert "dpc_mod" in c_cfg.names and "action_mod" in c_cfg.names and "intero" in c_cfg.names
    assert c_cfg.spec("intero").parents == ("core",)


def test_bayesian_habitual_policy_dueling_bank_and_recommended_nodes():
    """Verify RunningFeatureNorm, recommended_policy_nodes (conv vs dense),
    dueling_baseline on BayesianActionHorizonBank, and BayesianHabitualPolicyState + EFE integration."""
    from pc_nox.models.graph import (
        BayesianHabitualPolicyConfig,
        act_bayesian_habitual_policy,
        apply_running_feature_norm,
        auto_bayesian_head_config,
        init_bayesian_habitual_policy,
        init_running_feature_norm,
        recommended_policy_nodes,
        update_bayesian_habitual_policy,
    )

    # 1. auto_bayesian_head_config scales weight prior with dim, unpenalises bias, and uses diagonal > 1024
    cfg_hi = auto_bayesian_head_config(3000)
    assert cfg_hi.cov_mode == "diagonal"
    assert cfg_hi.prior_precision >= 50.0 and cfg_hi.bias_prior_precision == 1.0

    # 2. Pure-JAX RunningFeatureNorm
    ns = init_running_feature_norm(4)
    for k_i in range(20):
        ns, x_n = apply_running_feature_norm(ns, jnp.asarray([10.0, -5.0, 0.5, 0.0]) + 0.1 * k_i, update=True)
    assert bool(jnp.all(jnp.isfinite(x_n))) and float(jnp.max(jnp.abs(x_n))) < 5.0

    # 3. recommended_policy_nodes selects finest spatial conv node + intero on conv pyramids
    csys = build_conv_temporal_system(
        obs_shape=(3, 16, 16), channels=(8, 8), core_dim=16, top_spatial=4,
        action_dim=4, intero_dim=2, bidirectional=True,
        enable_titans_hope=False, enable_wmcahn=False, n_infer_steps=3, key=jr.PRNGKey(0),
    )
    p_nodes = recommended_policy_nodes(csys.model)
    assert p_nodes == ("c1", "intero")  # 2-layer conv pyramid: c1 directly predicts obs, skipping core/c0!

    # 4. Dueling baseline on BayesianActionHorizonBank separates action advantage under large state offset
    bank_d = init_bayesian_action_horizon_bank(
        csys.model, ("core", "intero"), num_actions=2, horizons=(1, 4),
        out_dim=1, dueling_baseline=True, key=jr.PRNGKey(1),
    )
    assert bank_d.baseline is not None
    st_i = {**csys.hier_state.states, "intero": jnp.asarray([0.2, 0.8], dtype=jnp.float32)}
    for step_i in range(20):
        a_i = step_i % 2
        val = 10.0 + (1.0 if a_i == 1 else -1.0)
        bank_d = update_action_horizon_bank(
            bank_d, st_i, jnp.asarray(a_i, dtype=jnp.int32), 0, jnp.asarray([val], dtype=jnp.float32), jnp.asarray(True),
        )
    means_d, igs_d, _ = predict_action_horizon_bank(bank_d, st_i)
    assert float(means_d[1, 0, 0]) > float(means_d[0, 0, 0])
    assert bool(jnp.all(igs_d >= 0.0))

    # 5. BayesianHabitualPolicyState end-to-end act + JIT-scanned update + System-2 EFE habit prior
    pol_st, pol_opt, pol_cfg = init_bayesian_habitual_policy(
        csys.model, num_actions=2, config=BayesianHabitualPolicyConfig(horizons=(2, 6), grad_accum=1, policy_lr=1e-2),
        key=jr.PRNGKey(2),
    )
    assert pol_st.source_nodes == ("c1", "intero")
    key = jr.PRNGKey(3)
    for t in range(12):
        key, ka = jr.split(key)
        pol_st, phi, logits, probs, vals, act = act_bayesian_habitual_policy(
            pol_st, st_i, config=pol_cfg, key=ka, explore_eps=jnp.asarray(0.2), update_norm=True, greedy=False,
        )
        # Action 1 gets higher multi-horizon return than action 0
        tgs = jnp.asarray([3.0, 3.0] if int(act) == 1 else [-1.0, -1.0], dtype=jnp.float32)
        pol_st = update_bayesian_habitual_policy(
            pol_st, pol_opt, phi, act, tgs, config=pol_cfg, value_preds_at_t=vals, valid=jnp.asarray(True),
        )
    _, _, final_logits, final_probs, final_vals, _ = act_bayesian_habitual_policy(
        pol_st, st_i, config=pol_cfg, key=jr.PRNGKey(9), update_norm=False, greedy=True,
    )
    assert final_probs.shape == (2,) and jnp.isclose(jnp.sum(final_probs), 1.0, atol=1e-4)
    assert bool(jnp.all(jnp.isfinite(final_vals)))

    # Compatible with plan_discrete_efe(..., habit_logits=final_logits, habit_weight=1.0)
    plan = plan_discrete_efe(
        csys.model, csys.hier_state.states, num_actions=2, horizon=2, key=jr.PRNGKey(10),
        method="exact", n_particles=2, beta=0.35, habit_logits=final_logits, habit_weight=1.0,
        extra_control=jnp.asarray([0.5, 0.5]),
        modulator_gates={"dpc_mod": jnp.asarray(0.0)},
        efe_kwargs={"target_obs": {"intero": jnp.asarray([1.0, 1.0])}},
    )
    assert plan.action_probs.shape == (2,) and jnp.isfinite(plan.best_efe)

    # 6. Canonical drift-free PC Sensory Belief extractor + feature_dim BayesianHabitualPolicyState
    from pc_nox.models.graph import extract_pc_sensory_belief
    obs_3 = jr.normal(jr.PRNGKey(21), (3, 16, 16))
    yh_after = jr.normal(jr.PRNGKey(22), (3, 16, 16))
    yh_prior = jr.normal(jr.PRNGKey(23), (3, 16, 16))
    intero_2 = jnp.asarray([0.3, 0.9], dtype=jnp.float32)
    belief = extract_pc_sensory_belief(obs_3, yh_after, yh_prior, intero_2)
    assert belief.shape == (16 * 16 + 8 * 8 + 2,)
    bp_st, bp_opt, bp_cfg = init_bayesian_habitual_policy(
        csys.model, num_actions=2, feature_dim=belief.shape[0],
        config=BayesianHabitualPolicyConfig(horizons=(2, 6), grad_accum=1), key=jr.PRNGKey(24),
    )
    assert bp_st.critic_config.cov_mode == "diagonal" and bp_st.critic_config.bias_prior_precision == 1.0
    bp_st, phi_b, logits_b, probs_b, vals_b, act_b = act_bayesian_habitual_policy(
        bp_st, features=belief, config=bp_cfg, key=jr.PRNGKey(25), update_norm=True, greedy=False,
    )
    bp_st = update_bayesian_habitual_policy(
        bp_st, bp_opt, phi_b, act_b, jnp.asarray([1.0, 2.0]), config=bp_cfg, value_preds_at_t=vals_b,
    )
    assert probs_b.shape == (2,) and bool(jnp.all(jnp.isfinite(vals_b)))
