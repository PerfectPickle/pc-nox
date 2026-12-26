"""Rigorous tests for analytically derived auto-calibration & plug-and-play
builder integration of DP-PAM, Orthogonal Discrete AIF, and Object Slots in
`build_temporal_system` and `build_conv_temporal_system`."""

import json

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import optax

from pc_nox.memory import (
    MemoryHierarchyConfig,
    auto_dp_budget_config,
    auto_pam_config,
    build_conv_temporal_system,
    build_temporal_system,
    load_hierarchy_checkpoint,
    reset_hierarchy_trajectory,
    save_hierarchy_checkpoint,
)
from pc_nox.memory.hierarchy import _reconstruct_hierarchy_config
from pc_nox.models.graph import (
    auto_expanding_regime_config,
    auto_gaussian_spawn_threshold,
    auto_macro_sr_config,
    auto_object_identity_config,
    auto_object_slot_config,
    plan_macro_subgoal,
    select_default_object_slot_node,
)


def test_analytical_auto_calibration_helpers():
    """Verify every auto-calibration helper scales monotonically & analytically with dimensions."""
    dp_lo = auto_dp_budget_config(key_dim=16, capacity=64)
    dp_hi = auto_dp_budget_config(key_dim=256, capacity=512)
    assert 0.35 <= dp_lo.novelty_threshold <= dp_hi.novelty_threshold <= 0.60
    assert dp_lo.base_budget < dp_hi.base_budget
    assert dp_lo.base_budget + dp_lo.budget_temp_scale == 64

    pam_short = auto_pam_config(capacity=64, max_delay=8.0)
    pam_long = auto_pam_config(capacity=512, max_delay=40.0)
    assert pam_short.trace_decay < pam_long.trace_decay
    assert pam_short.assoc_beta < pam_long.assoc_beta

    th_tight = auto_gaussian_spawn_threshold(0.5, z_sigma=1.5)
    th_wide = auto_gaussian_spawn_threshold(0.5, z_sigma=3.0)
    assert th_wide < th_tight

    reg_cfg = auto_expanding_regime_config(feat_dim=64, num_actions=4, num_outcomes=3, max_delay=25.0)
    assert 32 <= reg_cfg.max_clusters <= 128
    assert reg_cfg.spawn_ll_threshold < -2.0
    sr_cfg = auto_macro_sr_config(reg_cfg.max_clusters, max_delay=25.0)
    assert 0.75 <= sr_cfg.gamma_macro <= 0.96
    assert 0.05 <= sr_cfg.min_transition_prob <= 0.15

    # Spatial grid spacing scales init_coord_var inversely with resolution
    slot_coarse = auto_object_slot_config(feat_dim=8, spatial_shape=(4, 4), coord_dim=2)
    slot_fine = auto_object_slot_config(feat_dim=8, spatial_shape=(28, 28), coord_dim=2)
    assert slot_fine.init_coord_var < slot_coarse.init_coord_var
    assert slot_fine.active_mass_threshold > slot_coarse.active_mass_threshold

    id_cfg = auto_object_identity_config(feat_dim=8, max_types=12)
    assert id_cfg.max_types == 12
    assert id_cfg.spawn_ll_threshold < -2.0


def test_build_temporal_system_plug_and_play_all_extensions_and_ckpt(tmp_path):
    """End-to-end test of `build_temporal_system` on a deep dense traced tPC-H stack
    with DP-PAM (default on), Discrete AIF (`ExpandingRegimeState` + `MacroSRState` + `Retry`),
    and coordinate-free Object Slots, including trajectory reset and full checkpoint roundtrip."""
    p_opt = optax.adam(1e-3)
    sys = build_temporal_system(
        obs_dim=8,
        num_hidden=3,
        min_width=16,
        leaky_top_layers=2,
        max_delay=16,
        action_dim=4,
        intero_dim=2,
        enable_discrete_aif=True,
        enable_object_slots=True,
        num_retry_variants=3,
        bmr_every=4,
        pam_replay_every=3,
        param_optim=p_opt,
        n_infer_steps=8,
        key=jr.PRNGKey(0),
    )

    # DP-PAM enabled by default whenever Tier-3 W-MCAHN is active
    assert sys.hier_config.enable_dp_pam is True
    assert sys.hier_config.dp_config is not None
    assert sys.hier_config.pam_config is not None
    assert sys.hier_state.dp_pam is not None
    assert sys.hier_state.discrete_aif is not None
    assert sys.hier_state.discrete_aif.retry is not None
    assert sys.hier_state.object_slots is not None
    # Pure dense stack auto-selects coord_dim=0 for object slots
    assert sys.hier_state.object_slots.slots.coord_mean.shape[1] == 0
    json.dumps(sys.metadata)  # strictly JSON-serialisable

    model, hier = sys.model, sys.hier_state
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    key = jr.PRNGKey(1)
    for t in range(8):
        k1, k2, key = jr.split(key, 3)
        obs = {
            "obs": jr.normal(k1, (8,)) * 0.5,
            "intero": jnp.array([0.5 if t % 2 == 0 else -0.5, 1.0]),
        }
        ctrl = jnp.array([1.0, 0.0, 0.5, 0.5]) if t % 2 == 0 else jnp.array([0.0, 1.0, 0.5, 0.5])
        model, opt_state, hier, info = sys.step_fn(
            model, hier, obs, param_opt_state=opt_state, control_input=ctrl, key=k2,
        )
        assert jnp.isfinite(info["combined_mse"])
        assert "dp_active_budget" in info
        assert "regime_active_count" in info
        assert "object_active_slots" in info

    assert int(info["regime_active_count"]) >= 1
    # Verify Macro-SR subgoal planning works directly on hier.discrete_aif!
    macro_plan = plan_macro_subgoal(
        hier.discrete_aif.macro_sr,
        hier.discrete_aif.prev_belief,
        hier.discrete_aif.regime.active_mask,
        sys.hier_config.macro_sr_config,
    )
    assert jnp.all(jnp.isfinite(macro_plan.macro_values))

    # Trajectory reset clears transient episode traces while preserving learned clusters & memories
    hier_reset = reset_hierarchy_trajectory(hier, model)
    assert float(jnp.sum(jnp.abs(hier_reset.dp_pam.pam.elig_trace))) == 0.0
    assert float(jnp.sum(jnp.abs(hier_reset.discrete_aif.prev_belief))) == 0.0
    assert int(jnp.sum(hier_reset.discrete_aif.regime.active_mask)) == int(jnp.sum(hier.discrete_aif.regime.active_mask))

    # Full checkpoint roundtrip preserves ALL extensions cleanly
    ckpt = save_hierarchy_checkpoint(
        model, hier, sys.latent_nodes, sys.hier_config,
        path=tmp_path / "full_daif_ckpt", opt_state=opt_state,
    )
    loaded = load_hierarchy_checkpoint(ckpt, optim=p_opt)
    assert loaded.hier_config == sys.hier_config
    assert loaded.hier_state.dp_pam is not None
    assert loaded.hier_state.discrete_aif is not None
    assert loaded.hier_state.object_slots is not None
    assert jnp.allclose(loaded.hier_state.dp_pam.pam.cooc, hier.dp_pam.pam.cooc)
    assert jnp.allclose(loaded.hier_state.discrete_aif.regime.mean, hier.discrete_aif.regime.mean)
    assert jnp.allclose(loaded.hier_state.object_slots.slots.feat_mean, hier.object_slots.slots.feat_mean)


def test_build_conv_plus_deep_dense_traced_system_with_object_slots_and_discrete_aif(tmp_path):
    """Verify `build_conv_temporal_system` with a deep dense traced stack (`dense_widths=(16, 16)`,
    `dense_leaky_top_layers=2`) above `TpchConvNode`, plus DP-PAM, Discrete AIF, and spatial Object Slots."""
    p_opt = optax.adam(1e-3)
    sys = build_conv_temporal_system(
        obs_shape=(3, 12, 12),
        channels=(8, 6),
        core_dim=16,
        dense_widths=(16, 16),
        dense_leaky_top_layers=3,  # core + d0 + d1 all leaky/traced throughout the dense stack!
        top_spatial=3,
        max_delay=12,
        action_dim=4,
        intero_dim=2,
        enable_discrete_aif=True,
        enable_object_slots=True,
        param_optim=p_opt,
        n_infer_steps=6,
        key=jr.PRNGKey(3),
    )

    # Verify deep dense traced stack above conv layers has eligibility traces enabled throughout
    assert sys.model.nodes["core"].supports_trace is True
    assert sys.model.nodes["d0"].supports_trace is True
    assert sys.model.nodes["d1"].supports_trace is True
    # Auto-selected finest spatial conv node (c1) with coord_dim=2
    slot_node, cdim = select_default_object_slot_node(sys.model)
    assert cdim == 2
    assert sys.hier_config.object_slot_node == slot_node
    assert sys.hier_state.object_slots.slots.coord_mean.shape[1] == 2

    model, hier = sys.model, sys.hier_state
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    for t in range(4):
        obs = {
            "obs": jr.normal(jr.PRNGKey(10 + t), (3, 12, 12)) * 0.3,
            "intero": jnp.array([0.2, 1.0]),
        }
        ctrl = jnp.array([1.0, 0.0, 0.5, 0.5])
        model, opt_state, hier, info = sys.step_fn(
            model, hier, obs, param_opt_state=opt_state, control_input=ctrl, key=jr.PRNGKey(20 + t),
        )
        assert jnp.isfinite(info["combined_mse"])
        assert "object_scene_summary" in info
        assert jnp.all(jnp.isfinite(info["object_scene_summary"]))

    ckpt = save_hierarchy_checkpoint(
        model, hier, sys.latent_nodes, sys.hier_config,
        path=tmp_path / "hybrid_conv_dense_ckpt", opt_state=opt_state,
    )
    loaded = load_hierarchy_checkpoint(ckpt, optim=p_opt)
    assert loaded.hier_config == sys.hier_config
    assert jnp.allclose(
        loaded.hier_state.object_slots.slots.coord_mean,
        hier.object_slots.slots.coord_mean,
    )


def test_reconstruct_legacy_hierarchy_json_backwards_compatible():
    """Old JSON checkpoints saved before DP-PAM / Discrete AIF / Object Slots must still load cleanly."""
    legacy_raw = {
        "enable_titans_hope": True,
        "enable_wmcahn": True,
        "titans_config": {"hidden_dim": 64, "chunk_periods": [1, 4, 16]},
        "wmcahn_config": {"capacity": 128, "whiten_mode": "sherman_morrison"},
    }
    cfg = _reconstruct_hierarchy_config(legacy_raw)
    assert isinstance(cfg, MemoryHierarchyConfig)
    assert cfg.enable_dp_pam is False
    assert cfg.enable_discrete_aif is False
    assert cfg.enable_object_slots is False
