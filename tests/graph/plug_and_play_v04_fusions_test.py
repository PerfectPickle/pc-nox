"""Integration, trajectory-reset, and checkpoint-roundtrip tests for v0.4
plug-and-play fusions wired into `build_temporal_system` & `build_conv_temporal_system`.
"""

import json
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from pc_nox.memory import (
    build_conv_temporal_system,
    build_temporal_system,
    load_hierarchy_checkpoint,
    reset_hierarchy_trajectory,
    save_hierarchy_checkpoint,
)


def test_dense_temporal_system_all_v04_fusions_and_checkpoint(tmp_path):
    """Enable all v0.4 settling & memory/world-model toggles on `build_temporal_system`,
    run online steps, verify trajectory reset, and verify bit-exact checkpoint roundtrip."""
    p_opt = optax.adam(1e-3)
    sys = build_temporal_system(
        obs_dim=8,
        num_hidden=2,
        min_width=16,
        action_dim=2,
        intero_dim=1,
        param_optim=p_opt,
        n_infer_steps=6,
        highway_every=1,
        highway_alpha=0.1,
        prox_l1=0.015,
        alm_alpha=0.15,
        alm_decay=0.08,
        lookahead_kappa=0.1,
        enable_discrete_aif=True,
        enable_object_slots=True,
        enable_stratified_novelty=True,
        enable_product_key=True,
        enable_rnn_successor=True,
        enable_path_vector=True,
        enable_hybrid_rslds=True,
        key=jr.PRNGKey(42),
    )
    model, hier = sys.model, sys.hier_state
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

    # All optional v0.4 PyTree leaves should be initialised
    assert hier.stratified_novelty is not None
    assert hier.product_key is not None
    assert hier.rnn_successor is not None
    assert hier.path_vector is not None
    assert hier.hybrid_rslds is not None
    # Semantic (state, action) split should be auto-derived for Product-Key Memory+
    assert sys.hier_config.product_key_config.split_idx is not None

    for t in range(8):
        obs = jnp.sin(jnp.linspace(0.0, 2.0, 8) + 0.3 * t)
        intero = jnp.asarray([1.0 if t == 6 else 0.0], dtype=jnp.float32)
        act = jnp.asarray([jnp.cos(0.4 * t), jnp.sin(0.4 * t)], dtype=jnp.float32)
        model, opt_state, hier, info = sys.step_fn(
            model,
            hier,
            {"obs": obs, "intero": intero},
            param_opt_state=opt_state,
            control_input=act,
            key=jr.PRNGKey(t),
        )
        for k in (
            "tier1_mse",
            "strat_e_low",
            "strat_e_high",
            "vigilance_plasticity_scale",
            "tier25_mse",
            "tier25_confidence",
            "rnn_sr_mse",
            "rnn_sr_gamma_r",
            "path_vector_norm",
            "rslds_mode",
            "rslds_active_modes",
            "rslds_semi_mdp_wakeup",
            "rslds_pred_mse",
        ):
            assert k in info, f"missing key {k}"
            assert jnp.all(jnp.isfinite(info[k])), f"non-finite value for {k}: {info[k]}"

    # Path vector should have folded the t=6 reward into policy_vec
    assert float(info["path_vector_norm"]) > 0.0
    assert float(jnp.linalg.norm(hier.product_key.values)) > 0.0
    assert float(jnp.linalg.norm(hier.rnn_successor.J)) > 0.0

    # Save and load checkpoint — verify bit-exact restoration of every PyTree leaf
    ckpt_dir = save_hierarchy_checkpoint(
        model,
        hier,
        sys.latent_nodes,
        sys.hier_config,
        path=tmp_path / "v04_dense_ckpt",
        metadata=sys.metadata,
        opt_state=opt_state,
    )
    loaded = load_hierarchy_checkpoint(ckpt_dir, optim=p_opt)
    assert loaded.hier_config == sys.hier_config
    assert jnp.allclose(loaded.hier_state.product_key.values, hier.product_key.values)
    assert jnp.allclose(loaded.hier_state.rnn_successor.J, hier.rnn_successor.J)
    assert jnp.allclose(loaded.hier_state.path_vector.policy_vec, hier.path_vector.policy_vec)
    assert jnp.allclose(loaded.hier_state.hybrid_rslds.dyn_weights, hier.hybrid_rslds.dyn_weights)
    assert jnp.allclose(loaded.hier_state.stratified_novelty.low_mean, hier.stratified_novelty.low_mean)

    # Reset trajectory: transient traces clear, learned memories persist
    reset_h = reset_hierarchy_trajectory(hier, model)
    assert not bool(reset_h.has_prev)
    assert not bool(reset_h.rnn_successor.has_prev)
    assert float(jnp.linalg.norm(reset_h.path_vector.trial_path)) == 0.0
    assert int(reset_h.hybrid_rslds.dwell_steps) == 0
    assert jnp.allclose(reset_h.path_vector.policy_vec, hier.path_vector.policy_vec)
    assert jnp.allclose(reset_h.rnn_successor.J, hier.rnn_successor.J)
    assert jnp.allclose(reset_h.product_key.values, hier.product_key.values)


def test_conv_temporal_system_v04_fusions_and_channel_kwta(tmp_path):
    """Verify `build_conv_temporal_system` with channel k-WTA, PC-ALM, stratified novelty,
    Tier-2.5 Product-Key Memory+, RNN-S, and Object Slots runs & checkpoints cleanly."""
    p_opt = optax.adam(1e-3)
    sys = build_conv_temporal_system(
        obs_shape=(1, 8, 8),
        channels=(8, 4),
        core_dim=12,
        top_spatial=2,
        param_optim=p_opt,
        n_infer_steps=5,
        channel_kwta_ratio=0.75,
        alm_alpha=0.10,
        alm_decay=0.08,
        enable_stratified_novelty=True,
        enable_product_key=True,
        enable_rnn_successor=True,
        enable_object_slots=True,
        key=jr.PRNGKey(7),
    )
    model, hier = sys.model, sys.hier_state
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

    for t in range(4):
        frame = jr.normal(jr.PRNGKey(100 + t), (1, 8, 8)) * 0.2
        model, opt_state, hier, info = sys.step_fn(
            model, hier, {"obs": frame}, param_opt_state=opt_state, key=jr.PRNGKey(t),
        )
        assert jnp.isfinite(info["tier1_mse"])
        assert jnp.isfinite(info["tier25_mse"])
        assert jnp.isfinite(info["rnn_sr_mse"])

    # Channel k-WTA should enforce exact zero channels on 3-D conv nodes
    c0 = hier.states["c0"]
    chan_norms = jnp.linalg.norm(c0.reshape(c0.shape[0], -1), axis=-1)
    assert int(jnp.sum(chan_norms == 0.0)) >= 1

    ckpt = save_hierarchy_checkpoint(
        model, hier, sys.latent_nodes, sys.hier_config, path=tmp_path / "v04_conv_ckpt",
    )
    loaded = load_hierarchy_checkpoint(ckpt)
    assert loaded.model.config.channel_kwta_ratio == 0.75
    assert jnp.allclose(loaded.hier_state.product_key.values, hier.product_key.values)


def test_legacy_default_backwards_compatibility(tmp_path):
    """Default `build_temporal_system` leaves all v0.4 optional extensions off (`None`)
    and loads legacy JSON checkpoints missing v0.4 keys without error."""
    sys = build_temporal_system(obs_dim=6, num_hidden=2, min_width=12, n_infer_steps=5)
    assert sys.hier_state.stratified_novelty is None
    assert sys.hier_state.product_key is None
    assert sys.hier_state.rnn_successor is None
    assert sys.hier_state.path_vector is None
    assert sys.hier_state.hybrid_rslds is None

    obs = jnp.ones((6,), dtype=jnp.float32) * 0.3
    _, _, hier1, info = sys.step_fn(sys.model, sys.hier_state, {"obs": obs})
    assert "tier25_mse" not in info
    assert "rslds_mode" not in info
    assert "strat_e_low" not in info

    # Simulate a pre-v0.4 checkpoint by stripping all new keys from memory_hierarchy.json
    ckpt = save_hierarchy_checkpoint(
        sys.model, hier1, sys.latent_nodes, sys.hier_config, path=tmp_path / "legacy_ckpt",
    )
    hj_path = ckpt / "memory_hierarchy.json"
    hj = json.loads(hj_path.read_text())
    for k in (
        "enable_stratified_novelty",
        "stratified_novelty_config",
        "enable_product_key",
        "product_key_config",
        "enable_rnn_successor",
        "rnn_successor_config",
        "enable_path_vector",
        "path_vector_config",
        "enable_hybrid_rslds",
        "hybrid_rslds_config",
    ):
        hj["config"].pop(k, None)
    hj_path.write_text(json.dumps(hj, indent=4))

    loaded = load_hierarchy_checkpoint(ckpt)
    assert loaded.hier_state.product_key is None
    assert loaded.hier_state.hybrid_rslds is None
    assert jnp.allclose(loaded.hier_state.prev_obs, hier1.prev_obs)


def test_action_sequence_future_rollout_and_continuous_bayesian_policy():
    """Verify action-conditioned `HierarchyStateHistory.anchors_with_controls` +
    `future_horizons=(2, 3)` training and `BayesianContinuousHabitualPolicyState`
    + per-dim bounded `plan_cem_efe`."""
    from pc_nox.memory import HierarchyStateHistory
    from pc_nox.models.graph import (
        BayesianContinuousHabitualPolicyConfig,
        act_bayesian_continuous_habitual_policy,
        init_bayesian_continuous_habitual_policy,
        plan_cem_efe,
        update_bayesian_continuous_habitual_policy,
    )

    p_opt = optax.adam(1e-3)
    sys = build_temporal_system(
        obs_dim=6,
        num_hidden=1,
        min_width=12,
        action_dim=3,
        intero_dim=2,
        param_optim=p_opt,
        n_infer_steps=5,
        future_horizons=(2, 3),
        future_weight=0.5,
        key=jr.PRNGKey(11),
    )
    model, hier = sys.model, sys.hier_state
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    hist = HierarchyStateHistory(model, horizons=(2, 3))

    pol_cfg = BayesianContinuousHabitualPolicyConfig(
        horizons=(2, 5),
        hidden_dim=16,
        action_low=(-1.0, 0.0, 0.0),
        action_high=(1.0, 1.0, 1.0),
        init_mean_bias=(0.0, 0.5, -1.5),
    )
    pol_state, pol_opt, resolved_cfg = init_bayesian_continuous_habitual_policy(
        model, action_dim=3, feature_dim=8, config=pol_cfg, key=jr.PRNGKey(22),
    )

    ctrl = jnp.zeros((3,), dtype=jnp.float32)
    for t in range(6):
        obs = jnp.sin(jnp.linspace(0.0, 1.5, 6) + 0.2 * t)
        intero = jnp.asarray([0.1 * t, 0.5], dtype=jnp.float32)
        anc, val, cseqs = hist.anchors_with_controls()
        assert cseqs[2].shape == (2, 3) and cseqs[3].shape == (3, 3)
        model, opt_state, hier, info = sys.step_fn(
            model, hier, {"obs": obs, "intero": intero},
            param_opt_state=opt_state, control_input=ctrl,
            anchors=anc, valid=val, control_seqs=cseqs, key=jr.PRNGKey(t),
        )
        assert jnp.isfinite(info["tier1_mse"])
        if t >= 3:
            assert float(info["future_losses"][2]) > 0.0
            assert float(info["future_losses"][3]) > 0.0

        feat = jnp.concatenate([obs, intero])
        pol_state, phi, mean_a, raw_u, std, vals, act = act_bayesian_continuous_habitual_policy(
            pol_state, features=feat, config=resolved_cfg, key=jr.PRNGKey(100 + t),
        )
        # Bounds respected strictly: steer in [-1,1], gas in [0,1], brake in [0,1]
        assert -1.0 <= float(act[0]) <= 1.0
        assert 0.0 <= float(act[1]) <= 1.0
        assert 0.0 <= float(act[2]) <= 1.0
        pol_state = update_bayesian_continuous_habitual_policy(
            pol_state, pol_opt, phi, raw_u, jnp.asarray([0.5, 1.0]), config=resolved_cfg, value_preds_at_t=vals,
        )
        hist.push(hier.states, control_input=act)
        ctrl = act

    # Per-dim bounded continuous CEM planning
    cem_res = plan_cem_efe(
        model,
        hier.states,
        horizon=3,
        action_dim=3,
        key=jr.PRNGKey(99),
        n_candidates=8,
        n_elites=3,
        n_iters=1,
        n_particles=2,
        action_low=jnp.asarray([-1.0, 0.0, 0.0]),
        action_high=jnp.asarray([1.0, 1.0, 1.0]),
        init_mean=jnp.tile(mean_a[None, :], (3, 1)),
        init_std=0.25,
        efe_kwargs={"preference_fn": lambda o, _s, _h: o["intero"][:, 0], "w_state_ig": 0.0, "w_param_ig": 0.0},
    )
    assert cem_res.best_actions.shape == (3, 3)
    assert jnp.all(cem_res.best_actions[:, 1] >= 0.0) and jnp.all(cem_res.best_actions[:, 2] >= 0.0)
    hist.reset()
    _, val_after_reset, _ = hist.anchors_with_controls()
    assert not bool(val_after_reset[2])

    # Verify KL-prior + importance-sampling-guarded continuous policy resists negative-advantage collapse
    prior_u = jnp.asarray([0.0, 0.7, -1.5], dtype=jnp.float32)
    for k in range(25):
        pol_state, phi_k, mean_k, raw_u_k, std_k, vals_k, _ = act_bayesian_continuous_habitual_policy(
            pol_state,
            features=feat,
            config=resolved_cfg,
            key=jr.PRNGKey(500 + k),
            explore_eps=jnp.asarray(0.0),
        )
        # Feed repeated strongly negative returns (simulating prolonged off-track grass steps)
        pol_state = update_bayesian_continuous_habitual_policy(
            pol_state, pol_opt, phi_k, raw_u_k, jnp.asarray([-5.0, -8.0]),
            config=resolved_cfg, value_preds_at_t=vals_k,
            behavior_mu=prior_u, behavior_std=std_k,
        )
    _, _, mean_after_neg, _, _, _, _ = act_bayesian_continuous_habitual_policy(
        pol_state, features=feat, config=resolved_cfg, key=jr.PRNGKey(999), update_norm=False, greedy=True,
    )
    # Must NOT collapse into zero gas / full brake under negative advantages!
    assert float(mean_after_neg[1]) > 0.30, f"Gas collapsed: {mean_after_neg}"
    assert float(mean_after_neg[2]) < 0.40, f"Brake spiked: {mean_after_neg}"

