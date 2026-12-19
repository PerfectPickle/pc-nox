"""Unit and integration tests for `pc_nox.memory.titans_hope` and `pc_nox.memory.hierarchy`."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.memory import (
    HierarchyStateHistory,
    MemoryHierarchyConfig,
    TitansHopeConfig,
    WhitenedSequenceMemoryConfig,
    build_conv_temporal_system,
    build_temporal_system,
    default_latent_nodes,
    init_memory_hierarchy,
    init_titans_hope_memory,
    load_hierarchy_checkpoint,
    make_memory_hierarchy_step,
    make_recommended_temporal_model,
    query_titans_hope_memory,
    refresh_memory_hierarchy,
    reset_hierarchy_trajectory,
    save_hierarchy_checkpoint,
    update_titans_hope_memory,
)
from pc_nox.models.graph import GraphModel
from pc_nox.utils.node_specs import layer_widths, make_tpch_config


# --------------------------------------------------------------------------- #
# 1. Titans + HOPE CMS Primitives
# --------------------------------------------------------------------------- #

def test_titans_hope_config_validation():
    with pytest.raises(ValueError, match="num_layers"):
        TitansHopeConfig(num_layers=3)
    with pytest.raises(ValueError, match="chunk_periods"):
        TitansHopeConfig(chunk_periods=())
    with pytest.raises(ValueError, match="agg_mode"):
        TitansHopeConfig(agg_mode="invalid")
    with pytest.raises(ValueError, match="momentum_base"):
        TitansHopeConfig(momentum_base=1.0)
    with pytest.raises(ValueError, match="forget_base"):
        TitansHopeConfig(forget_base=-0.1)


@pytest.mark.parametrize("num_layers,agg_mode", [(1, "mean"), (2, "precision_weighted"), (2, "sequential")])
def test_titans_hope_online_learning_reduces_error(num_layers, agg_mode):
    rng = np.random.default_rng(0)
    D = 12
    W = rng.normal(0.0, 0.35, (D, D)).astype(np.float32)
    X = rng.normal(0.0, 1.0, (48, D)).astype(np.float32)
    X = X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-6)
    Y = X + np.tanh(X @ W)

    cfg = TitansHopeConfig(
        hidden_dim=32, num_layers=num_layers, chunk_periods=(1, 4, 8),
        agg_mode=agg_mode, base_lr=0.25, forget_base=0.01,
    )
    mem = init_titans_hope_memory(D, cfg, key=jr.PRNGKey(0))

    # Measure initial MSE before online updates
    init_preds = jax.vmap(lambda x: query_titans_hope_memory(mem, x, cfg).value)(jnp.asarray(X))
    init_mse = float(jnp.mean((init_preds - jnp.asarray(Y)) ** 2))

    # Run 3 passes online inside jit/scan
    @eqx.filter_jit
    def run_pass(m, xs, ys):
        def body(mc, xy):
            x, y = xy
            mn, mse = update_titans_hope_memory(mc, x, y, cfg, surprise_gate=jnp.asarray(0.5))
            return mn, mse
        return jax.lax.scan(body, m, (xs, ys))

    for _ in range(3):
        mem, mses = run_pass(mem, jnp.asarray(X), jnp.asarray(Y))
        assert jnp.all(jnp.isfinite(mses))

    final_preds = jax.vmap(lambda x: query_titans_hope_memory(mem, x, cfg).value)(jnp.asarray(X))
    final_mse = float(jnp.mean((final_preds - jnp.asarray(Y)) ** 2))
    assert final_mse < init_mse * 0.65


def test_hope_cms_reduces_forgetting_vs_single_level_titans():
    """Slow HOPE CMS blocks (C=4, 16) must retain Task A much better than single-level C=1 Titans."""
    rng = np.random.default_rng(1)
    D = 16
    W_a = rng.normal(0.0, 0.45, (D, D)).astype(np.float32)
    W_b = rng.normal(0.0, 0.45, (D, D)).astype(np.float32)
    sa = np.concatenate([np.ones(D // 2), np.zeros(D // 2)]).astype(np.float32) * 0.8
    sb = np.concatenate([np.zeros(D // 2), np.ones(D // 2)]).astype(np.float32) * 0.8

    def mk(W, s, n, seed):
        r = np.random.default_rng(seed)
        X = r.normal(0.0, 0.5, (n, D)).astype(np.float32) + s
        X = X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-6)
        return jnp.asarray(X), jnp.asarray(X + np.tanh(X @ W))

    Xa, Ya = mk(W_a, sa, 96, 10)
    Xb, Yb = mk(W_b, sb, 96, 11)
    Xa_te, Ya_te = mk(W_a, sa, 32, 12)

    cfg_1 = TitansHopeConfig(hidden_dim=48, num_layers=2, chunk_periods=(1,), base_lr=0.3, forget_base=0.025)
    cfg_cms = TitansHopeConfig(hidden_dim=48, num_layers=2, chunk_periods=(1, 4, 16), agg_mode="precision_weighted", base_lr=0.3, forget_base=0.025)

    def run(cfg):
        m = init_titans_hope_memory(D, cfg, key=jr.PRNGKey(0))
        @eqx.filter_jit
        def phase(m0, xs, ys):
            return jax.lax.scan(lambda mc, xy: update_titans_hope_memory(mc, xy[0], xy[1], cfg, surprise_gate=jnp.asarray(0.5)), m0, (xs, ys))[0]
        m = phase(m, Xa, Ya)
        m = phase(m, Xb, Yb)
        preds = jax.vmap(lambda x: query_titans_hope_memory(m, x, cfg).value)(Xa_te)
        return float(jnp.mean((preds - Ya_te) ** 2))

    err_single = run(cfg_1)
    err_cms = run(cfg_cms)
    assert err_cms < err_single * 0.75


def test_hope_chunk_schedule_respects_periods():
    """Slower CMS blocks must stay unchanged between their scheduled chunk boundaries."""
    D = 6
    cfg = TitansHopeConfig(hidden_dim=8, num_layers=2, chunk_periods=(1, 4), base_lr=0.2, forget_base=0.01)
    m = init_titans_hope_memory(D, cfg, key=jr.PRNGKey(0))
    w2_slow_init = m.blocks[1].w2

    x = jnp.ones((D,))
    y = jnp.full((D,), 2.0)
    # Steps 1, 2, 3: slow block (period=4) must NOT update yet; fast block (period=1) must update
    for _ in range(3):
        m, _ = update_titans_hope_memory(m, x, y, cfg)
    assert jnp.allclose(m.blocks[1].w2, w2_slow_init)
    assert not jnp.allclose(m.blocks[0].w2, init_titans_hope_memory(D, cfg, key=jr.PRNGKey(0)).blocks[0].w2)

    # Step 4: slow block fires and updates!
    m, _ = update_titans_hope_memory(m, x, y, cfg)
    assert not jnp.allclose(m.blocks[1].w2, w2_slow_init)


# --------------------------------------------------------------------------- #
# 2. Unified 3-Tier Memory Hierarchy & Recommended Model Builder
# --------------------------------------------------------------------------- #

def test_make_recommended_temporal_model_with_and_without_actions():
    m, a_opt = make_recommended_temporal_model(obs_dim=10, num_hidden=2, min_width=16)
    assert "dpc_mod" in m.nodes
    assert m.nodes["dpc_mod"].supports_adaptive_gate
    # core must remain unmodulated by dpc_mod
    assert "dpc_mod" not in m.config.spec("core").modulator_parents
    assert "dpc_mod" in m.config.spec("h0").modulator_parents

    # With action_dim > 0, core gets control_input K-basis modulation
    m_act, _ = make_recommended_temporal_model(obs_dim=10, num_hidden=2, min_width=16, action_dim=4)
    assert m_act.config.input_size == 4
    assert dict(m_act.config.spec("core").options)["mod_source"] == "control_input"


def test_memory_hierarchy_auto_low_rank_and_full_online_lifecycle(tmp_path):
    """Verify auto low_rank_diag selection, zero missing-gate warnings, all 3 tiers active,
    drift refresh, online Tier-1 param learning, and Equinox checkpoint roundtrip."""
    import warnings

    # 1. Auto low_rank_diag when packed latent dim > auto_low_rank_dim_threshold
    m_big, _ = make_recommended_temporal_model(obs_dim=8, num_hidden=2, min_width=16)
    hier_big, nodes_big, cfg_big = init_memory_hierarchy(
        m_big, config=MemoryHierarchyConfig(auto_low_rank_dim_threshold=16),
    )
    assert cfg_big.wmcahn_config.whiten_mode == "low_rank_diag"
    assert hier_big.wmcahn.precision.shape == (1, 1)

    # 2. Full 3-tier online lifecycle with adaptive DPC modulator (zero warnings!)
    model, a_opt = make_recommended_temporal_model(obs_dim=8, num_hidden=2, min_width=12, key=jr.PRNGKey(2))
    p_opt = optax.adam(1e-3)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

    cfg = MemoryHierarchyConfig(
        enable_titans_hope=True,
        enable_wmcahn=True,
        titans_config=TitansHopeConfig(hidden_dim=24, chunk_periods=(1, 4), warmup_steps=2),
        wmcahn_config=WhitenedSequenceMemoryConfig(
            capacity=32, beta=25.0, similarity="whitened_cosine",
            recall_mode="branch_aware", similarity_threshold=0.7,
            min_write_surprise=0.0, surprise_gated_writes=False,
        ),
        cache_obs_anchors=True,
    )
    hier, nodes, res_cfg = init_memory_hierarchy(model, config=cfg, key=jr.PRNGKey(0))
    step = make_memory_hierarchy_step(a_opt, nodes, res_cfg, param_optim=p_opt, n_infer_steps=6)

    rng = np.random.default_rng(5)
    seq = jnp.asarray(np.tanh(rng.normal(0.0, 0.7, (6, 8)).astype(np.float32)))

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        # Pass 1: memorise + online weight updates
        for t in range(len(seq)):
            model, opt_state, hier, info = step(
                model, hier, {"obs": seq[t]}, param_opt_state=opt_state, key=jr.PRNGKey(t),
            )
            assert jnp.isfinite(info["combined_mse"])
        # Pass 2: reset transient trajectory, verify Tier 3 recall fires
        hier = reset_hierarchy_trajectory(hier, model)
        hits = 0
        for t in range(len(seq)):
            model, opt_state, hier, info = step(
                model, hier, {"obs": seq[t]}, param_opt_state=opt_state, key=jr.PRNGKey(100 + t),
            )
            hits += int(bool(info["tier3_hit"]))

    # Must emit zero adaptive modulator_gates warnings!
    gate_warns = [w for w in rec if issubclass(w.category, UserWarning) and "modulator_gates" in str(w.message)]
    assert not gate_warns
    assert int(jnp.sum(hier.wmcahn.valid)) >= 4
    assert hits >= 1

    # 3. Drift refresh preserves valid slots cleanly
    hier_ref = refresh_memory_hierarchy(model, hier, nodes, res_cfg, activity_optim=a_opt, n_infer_steps=6)
    assert jnp.array_equal(hier_ref.wmcahn.valid, hier.wmcahn.valid)

    # 4. Equinox leaf serialisation roundtrip for MemoryHierarchyState
    ckpt = tmp_path / "hier.eqx"
    eqx.tree_serialise_leaves(ckpt, hier_ref)
    template, _, _ = init_memory_hierarchy(model, config=res_cfg, key=jr.PRNGKey(0))
    hier_loaded = eqx.tree_deserialise_leaves(ckpt, template)
    assert jnp.allclose(hier_loaded.wmcahn.keys, hier_ref.wmcahn.keys)
    assert jnp.allclose(hier_loaded.titans.blocks[0].w2, hier_ref.titans.blocks[0].w2)


def test_make_tpch_config_one_flag_dpc_and_control_toggles():
    cfg = make_tpch_config(
        obs_dim=16, num_hidden=2, min_width=64,
        leaky_top_layers=1, max_delay=12,
        input_size=4, dpc_modulator=True, control_mod=True,
    )
    assert "dpc_mod" in [s.name for s in cfg.node_specs]
    # auto_mod_dim(64) == 16
    assert cfg.spec("dpc_mod").shape == (16,)
    assert "dpc_mod" not in cfg.spec("core").modulator_parents
    assert "dpc_mod" in cfg.spec("h0").modulator_parents
    assert dict(cfg.spec("core").options)["mod_source"] == "control_input"


def test_build_temporal_system_auto_defaults_and_checkpoint_roundtrip(tmp_path):
    import json

    p_opt = optax.adam(1e-3)
    # Minimal 1-call plug-'n-play setup: only obs_dim (and size) needed!
    sys = build_temporal_system(
        obs_dim=10, num_hidden=2, min_width=32, param_optim=p_opt, key=jr.PRNGKey(4),
    )
    # Verify shape-aware auto-defaults were resolved and recorded in JSON-safe metadata
    assert sys.model.config.spec("dpc_mod").shape == (8,)            # auto_mod_dim(32) == 8
    assert sys.hier_config.titans_config.hidden_dim is not None      # auto-sized from latent_dim
    assert sys.hier_config.wmcahn_config.whiten_mode == "sherman_morrison"
    assert sys.hier_config.wmcahn_config.whiten_rank is not None
    assert sys.metadata["recommended_n_infer_steps"] == 15
    json.dumps(sys.metadata)  # must be strictly JSON-serialisable

    # Check depth-scaled n_infer_steps on deeper network (num_hidden=12 -> 18)
    sys_deep = build_temporal_system(obs_dim=8, num_hidden=12, min_width=16, enable_wmcahn=False)
    assert sys_deep.metadata["recommended_n_infer_steps"] == 18

    # Run a few online steps, save complete hierarchy checkpoint, and restore
    opt_state = p_opt.init(eqx.filter(sys.model, eqx.is_array))
    model, hier = sys.model, sys.hier_state
    rng = np.random.default_rng(9)
    for t in range(5):
        obs = {"obs": jnp.asarray(rng.normal(0.0, 0.5, (10,)).astype(np.float32))}
        model, opt_state, hier, _ = sys.step_fn(
            model, hier, obs, param_opt_state=opt_state, key=jr.PRNGKey(t),
        )

    ckpt_dir = save_hierarchy_checkpoint(
        model, hier, sys.latent_nodes, sys.hier_config,
        path=tmp_path / "full_hier_ckpt",
        metadata={**sys.metadata, "run_tag": "unit_test"},
        opt_state=opt_state,
    )

    # 1. Restores cleanly via load_hierarchy_checkpoint
    loaded = load_hierarchy_checkpoint(ckpt_dir, optim=p_opt)
    assert loaded.latent_nodes == sys.latent_nodes
    assert loaded.hier_config == sys.hier_config
    assert loaded.metadata["run_tag"] == "unit_test"
    assert loaded.metadata["recommended_n_infer_steps"] == 15
    assert jnp.allclose(loaded.hier_state.titans.blocks[0].w2, hier.titans.blocks[0].w2)
    assert jnp.allclose(loaded.hier_state.wmcahn.keys, hier.wmcahn.keys)
    assert jnp.array_equal(loaded.hier_state.wmcahn.valid, hier.wmcahn.valid)
    assert loaded.opt_state is not None

    # 2. Same checkpoint directory remains 100% readable by plain GraphModel.load_checkpoint!
    plain = GraphModel.load_checkpoint(ckpt_dir, optim=p_opt)
    assert plain.model.config == model.config
    assert plain.metadata["run_tag"] == "unit_test"


def test_constant_width_profile_and_deep_default_latent_nodes():
    widths = layer_widths(12, 48, 6, profile="constant")
    assert widths == (12, 12, 12, 12, 12, 48)

    sys = build_temporal_system(
        obs_dim=20,
        num_hidden=8,
        min_width=12,
        width_profile="constant",
        fast_bottom_layers=2,
        max_delay=20,
        max_delay_bottom=4,
        highway_every=2,
        skip_span=3,
        enable_titans_hope=False,
        enable_wmcahn=False,
    )
    assert sys.model.config.spec("h0").shape == (12,)
    assert sys.model.config.spec("h7").shape == (12,)
    assert sys.model.config.spec("obs").shape == (20,)
    # Deep stack selects (core, mid, bottom) by default
    nodes = default_latent_nodes(sys.model)
    assert nodes == ("core", "h3", "h7")
    assert sys.latent_nodes == ("core", "h3", "h7")
    # fast_bottom_layers=2 leaves h6, h7 non-leaky and upper layers log-spaced traced
    assert sys.model.config.spec("h7").alpha is None
    assert sys.model.config.spec("h6").alpha is None
    assert isinstance(sys.model.config.spec("core").alpha, tuple)
    assert sys.model.config.trace_mode == "accumulate"


def test_hierarchy_fast_bottom_traced_future_horizons_and_ckpt(tmp_path):
    p_opt = optax.adamw(1e-3)
    sys = build_temporal_system(
        obs_dim=10,
        num_hidden=4,
        min_width=12,
        width_profile="constant",
        fast_bottom_layers=2,
        max_delay=12,
        max_delay_bottom=4,
        highway_every=2,
        skip_span=2,
        enable_dpc_modulator=True,
        enable_titans_hope=True,
        enable_wmcahn=True,
        param_optim=p_opt,
        activity_optim_fn=optax.adam,
        activity_lr=1e-2,
        future_horizons=(3,),
        pc_weight=1.0,
        future_weight=1.0,
        n_infer_steps=10,
        key=jr.PRNGKey(7),
    )
    assert sys.metadata["future_horizons"] == [3]
    opt_state = p_opt.init(eqx.filter(sys.model, eqx.is_array))
    model, hier = sys.model, sys.hier_state
    hist = HierarchyStateHistory(model, horizons=(3,))

    rng = np.random.default_rng(11)
    infos = []
    for t in range(6):
        anchors, valid = hist.anchors()
        obs = {"obs": jnp.asarray(rng.normal(0.0, 0.5, (10,)).astype(np.float32))}
        model, opt_state, hier, info = sys.step_fn(
            model, hier, obs, param_opt_state=opt_state, anchors=anchors, valid=valid, key=jr.PRNGKey(t),
        )
        hist.push(hier.states)
        infos.append(info)
        assert jnp.isfinite(info["energy_before"])
        assert jnp.isfinite(info["energy_after"])
        assert info["y_hat_after"].shape == (10,)
        assert 3 in info["forecasts"]
        assert jnp.isfinite(info["future_losses"][3])

    # Before horizon fills (<3), future_losses[3] == 0; at step >=3 it is > 0
    assert float(infos[0]["future_losses"][3]) == 0.0
    assert float(infos[4]["future_losses"][3]) > 0.0

    ckpt = save_hierarchy_checkpoint(
        model, hier, sys.latent_nodes, sys.hier_config,
        path=tmp_path / "traced_fut_ckpt", opt_state=opt_state,
    )
    loaded = load_hierarchy_checkpoint(ckpt, optim=p_opt)
    for k_tr in hier.eligibility["core"]:
        assert jnp.allclose(loaded.hier_state.eligibility["core"][k_tr], hier.eligibility["core"][k_tr])


def test_barebones_tpch_toggle():
    p_opt = optax.adamw(1e-3)
    sys = build_temporal_system(
        obs_dim=8,
        num_hidden=4,
        min_width=8,
        width_profile="constant",
        leaky_top_layers=0,
        fast_bottom_layers=None,
        enable_dpc_modulator=False,
        enable_titans_hope=False,
        enable_wmcahn=False,
        highway_every=None,
        skip_span=None,
        orthogonal_penalty=0.0,
        param_optim=p_opt,
        n_infer_steps=8,
    )
    assert "dpc_mod" not in sys.model.nodes
    assert sys.model.config.orthogonal_penalty == 0.0
    assert sys.model.config.trace_mode == "readout"
    assert all(s.alpha is None for s in sys.model.config.node_specs if not s.clamped)

    opt_state = p_opt.init(eqx.filter(sys.model, eqx.is_array))
    obs = {"obs": jnp.ones((8,), dtype=jnp.float32)}
    m2, o2, h2, info = sys.step_fn(sys.model, sys.hier_state, obs, param_opt_state=opt_state)
    assert int(info["active_tier"]) == 0
    assert jnp.isfinite(info["combined_mse"])


def test_build_conv_temporal_system_full_3tier_and_ckpt(tmp_path):
    """Plug-'n-play conv 3-tier system on odd-sided (1, 23, 32) frames with auto strides,
    bidirectional convs, leaky core traces, Orthogonal DPC FiLM, Titans/HOPE, W-MCAHN,
    future horizons, anchor refresh, and checkpoint round-trip."""
    p_opt = optax.adamw(1e-3)
    sys = build_conv_temporal_system(
        obs_shape=(1, 23, 32),
        channels=(8, 6, 4),
        core_dim=16,
        core_alpha="log_spaced",
        top_spatial=6,
        bidirectional=True,
        bu_precision=0.05,
        skip_span=2,
        highway_every=2,
        orthogonal_penalty=0.005,
        enable_dpc_modulator=True,
        enable_titans_hope=True,
        enable_wmcahn=True,
        param_optim=p_opt,
        n_infer_steps=6,
        future_horizons=(2,),
        key=jr.PRNGKey(7),
    )
    assert sys.latent_nodes == ("core",)
    assert sys.model.nodes["core"].supports_trace is True
    assert sys.model.nodes["c0"].has_modulator is True
    assert sys.metadata["model_defaults"]["strides"] == "auto"

    model = sys.model
    hier = sys.hier_state
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    hist = HierarchyStateHistory(model, (2,))
    for t in range(4):
        obs = {"obs": jr.normal(jr.PRNGKey(100 + t), (1, 23, 32))}
        anchors, valid = hist.anchors()
        model, opt_state, hier, info = sys.step_fn(
            model, hier, obs,
            param_opt_state=opt_state,
            key=jr.PRNGKey(200 + t),
            anchors=anchors,
            valid=valid,
        )
        hist.push(hier.states)
        assert info["y_hat_combined"].shape == (1, 23, 32)
        assert info["y_hat_after"].shape == (1, 23, 32)
        assert jnp.isfinite(info["combined_mse"])
        assert jnp.isfinite(info["energy_after"])

    # Refresh obs anchors (3-D reshape round-trip)
    hier_ref = refresh_memory_hierarchy(
        model, hier, sys.latent_nodes, sys.hier_config,
        activity_optim=sys.activity_optim, n_infer_steps=4,
    )
    assert jnp.all(jnp.isfinite(hier_ref.wmcahn.keys))

    # Full checkpoint save/load round-trip
    ckpt_dir = save_hierarchy_checkpoint(
        model, hier_ref, sys.latent_nodes, sys.hier_config,
        path=tmp_path / "conv_hier_ckpt", opt_state=opt_state, metadata=sys.metadata,
    )
    loaded = load_hierarchy_checkpoint(ckpt_dir, optim=p_opt)
    assert loaded.latent_nodes == ("core",)
    assert jnp.allclose(loaded.hier_state.wmcahn.keys, hier_ref.wmcahn.keys)
    assert loaded.metadata["model_defaults"]["obs_shape"] == [1, 23, 32]


def test_build_temporal_system_with_precision_modulator():
    """Verify dense `build_temporal_system` wires Pillar-1 `prec_mod` cleanly without conv nodes."""
    p_opt = optax.adamw(1e-3)
    p_min, p_max = 0.2, 5.0
    sys = build_temporal_system(
        obs_dim=8,
        num_hidden=3,
        min_width=12,
        enable_precision_modulator=True,
        precision_mod_kind="tpch_control",
        precision_mod_dim=6,
        precision_targets=("obs",),
        precision_granularity="unit",
        precision_min=p_min,
        precision_max=p_max,
        precision_hidden=12,
        param_optim=p_opt,
        n_infer_steps=6,
        key=jr.PRNGKey(13),
    )
    assert all(s.kind not in ("pcn_conv", "tpch_conv") for s in sys.model.config.node_specs)
    assert "prec_mod" in sys.model.config.names
    assert "prec_mod" not in sys.latent_nodes
    assert sys.model.config.spec("obs").energy == "heteroscedastic_pc"
    assert sys.metadata["model_defaults"]["enable_precision_modulator"] is True
    assert sys.metadata["model_defaults"]["precision_mod_kind"] == "tpch_control"

    opt_state = p_opt.init(eqx.filter(sys.model, eqx.is_array))
    model, hier = sys.model, sys.hier_state
    for t in range(3):
        obs = {"obs": jr.normal(jr.PRNGKey(300 + t), (8,))}
        model, opt_state, hier, info = sys.step_fn(
            model, hier, obs, param_opt_state=opt_state, key=jr.PRNGKey(400 + t),
        )
        prec = info["obs_precision"]
        assert prec.shape == (8,)
        assert jnp.all(jnp.isfinite(prec))
        assert float(jnp.min(prec)) >= p_min - 1e-5
        assert float(jnp.max(prec)) <= p_max + 1e-5
        assert jnp.isfinite(info["obs_expected_ambiguity"])



