"""Unit and integration tests for `pc_nox.memory.titans_hope` and `pc_nox.memory.hierarchy`."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.memory import (
    MemoryHierarchyConfig,
    TitansHopeConfig,
    WhitenedSequenceMemoryConfig,
    init_memory_hierarchy,
    init_titans_hope_memory,
    make_memory_hierarchy_step,
    make_recommended_temporal_model,
    query_titans_hope_memory,
    refresh_memory_hierarchy,
    reset_hierarchy_trajectory,
    update_titans_hope_memory,
)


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
