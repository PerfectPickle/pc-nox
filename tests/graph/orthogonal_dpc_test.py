"""Tests for orthogonal `DpcModulatorNode`, `NodeSpec.modulator_parents`,
adaptive online surprise-gated leakiness & precision (`adaptive_dpc.py`),
single-global and per-layer orthogonal DPC builders, eligibility traces,
depth-scaling compatibility, and checkpointing.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec
from pc_nox.models.graph.adaptive_dpc import (
    adaptive_modulator_names,
    compute_surprise_gates,
    init_surprise_state,
    make_eval_run_adaptive,
    make_train_run_adaptive,
    make_train_run_traced_adaptive,
    update_surprise_state,
)
from pc_nox.models.graph.future_runners import rollout_forecast
from pc_nox.models.graph.nodes.base import NodeInputs
from pc_nox.models.graph.nodes.dpc import DpcModulatorNode
from pc_nox.models.graph.optim_utils import grouped_optimiser
from pc_nox.models.graph.runners import make_train_run, make_train_run_traced
from pc_nox.utils.node_specs import (
    add_dpc_modulator,
    add_highways,
    add_per_layer_dpc_modulators,
    make_config,
    make_tpch_specs,
)

KEY = jr.PRNGKey(0)


def allclose(a, b, rtol=1e-5, atol=1e-5):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


# =========================================================================== #
# 1. DpcModulatorNode unit tests
# =========================================================================== #

def test_dpc_modulator_static_sticky_adaptive_math():
    prev = jnp.array([1.0, -0.5, 0.25, 0.8])

    # Static mode: zero prior
    m_stat = DpcModulatorNode(own_size=4, dynamics_mode="static", key=KEY)
    assert not m_stat.needs_own_prev and not m_stat.supports_adaptive_gate
    out_stat = m_stat.predict(NodeInputs())
    assert allclose(out_stat.predictions["td"], jnp.zeros((4,)))

    # Sticky mode: (1 - alpha) * own_prev (since target = 0)
    m_stky = DpcModulatorNode(own_size=4, dynamics_mode="sticky", stickiness_alpha=0.1, key=KEY)
    assert m_stky.needs_own_prev and not m_stky.supports_adaptive_gate
    out_stky = m_stky.predict(NodeInputs(own_prev=prev))
    assert allclose(out_stky.predictions["td"], 0.9 * prev)

    # Adaptive mode: interpolates alpha_min -> alpha_max and relaxes precision
    m_adap = DpcModulatorNode(
        own_size=4, dynamics_mode="adaptive",
        alpha_min=0.05, alpha_max=0.85, min_precision_scale=0.1, key=KEY,
    )
    assert m_adap.needs_own_prev and m_adap.supports_adaptive_gate
    out_g0 = m_adap.predict(NodeInputs(own_prev=prev, surprise_gate=jnp.asarray(0.0)))
    out_g1 = m_adap.predict(NodeInputs(own_prev=prev, surprise_gate=jnp.asarray(1.0)))
    assert allclose(out_g0.predictions["td"], 0.95 * prev)
    assert allclose(out_g1.predictions["td"], 0.15 * prev)
    assert allclose(m_adap.effective_td_precision_scale(jnp.asarray(0.0)), 1.0)
    assert allclose(m_adap.effective_td_precision_scale(jnp.asarray(1.0)), 0.1)


def test_dpc_modulator_recurrent_parent_control_and_bidirectional():
    node = DpcModulatorNode(
        own_size=4, parent_size=3, child_size=5, input_size=2,
        bidirectional=True, dynamics_mode="sticky", stickiness_alpha=0.2,
        use_recurrent=True, use_learned_prior=True, use_control_input=True,
        key=KEY,
    )
    assert node.needs_own_prev and node.needs_parents_curr and node.needs_children and node.needs_control_input
    assert node.prediction_keys == ("td", "bu")

    inp = NodeInputs(
        own_prev=jr.normal(jr.PRNGKey(1), (4,)),
        parents_curr=jr.normal(jr.PRNGKey(2), (3,)),
        children_curr=jr.normal(jr.PRNGKey(3), (5,)),
        control_input=jr.normal(jr.PRNGKey(4), (2,)),
    )
    out = node.predict(inp)
    assert out.predictions["td"].shape == (4,)
    assert out.predictions["bu"].shape == (4,)
    assert jnp.all(jnp.isfinite(out.predictions["td"]))
    assert jnp.all(jnp.isfinite(out.predictions["bu"]))

    tags = {e.name: e.tag for e in node.weight_entries()}
    assert tags["op_rec.weight"] == "rec"
    assert tags["op_td.weight"] == "ff"
    assert tags["op_in.weight"] == "ff"
    assert tags["op_bu.weight"] == "ff"


def test_dpc_modulator_validation_errors():
    with pytest.raises(ValueError, match="dynamics_mode"):
        DpcModulatorNode(own_size=4, dynamics_mode="bad", key=KEY)
    with pytest.raises(ValueError, match="alpha_min"):
        DpcModulatorNode(own_size=4, alpha_min=0.8, alpha_max=0.2, key=KEY)
    with pytest.raises(ValueError, match="min_precision_scale"):
        DpcModulatorNode(own_size=4, min_precision_scale=0.0, key=KEY)
    with pytest.raises(ValueError, match="use_control_input"):
        DpcModulatorNode(own_size=4, input_size=0, use_control_input=True, key=KEY)


# =========================================================================== #
# 2. Config & Wiring validation for modulator_parents
# =========================================================================== #

def test_modulator_parents_level_resolution_and_validation():
    specs = make_tpch_specs(obs_dim=4, num_hidden=2, min_width=6)
    specs_mod = add_dpc_modulator(specs, ["core", "h0", "h1"], name="mod", dim=5, num_bases=3)
    cfg = make_config(specs_mod, td_act_fn="tanh")

    # mod is level 0; core is pushed to level 1; h0 -> 2, h1 -> 3, obs -> 4
    assert cfg.spec("mod").level == 0
    assert cfg.spec("core").level == 1
    assert cfg.spec("h0").level == 2
    assert cfg.spec("h1").level == 3
    assert cfg.spec("obs").level == 4
    # modulator_parents must NOT appear in regular children()
    assert cfg.children()["mod"] == ()
    assert cfg.modulated_targets()["mod"] == ("core", "h0", "h1")

    # Validation rejects overlap between parents and modulator_parents
    with pytest.raises(ValueError, match="modulator_parents overlaps"):
        NodeSpec("x", "tpch_hidden", 4, parents=("a",), modulator_parents=("a",))

    # Validation rejects non-modulatable node listing modulator_parents
    with pytest.raises(ValueError, match="ignores modulator inputs"):
        GraphModel(GraphModelConfig(node_specs=(
            NodeSpec("mod", "dpc_modulator", 4),
            NodeSpec("p", "pcn", 4, modulator_parents=("mod",)),
        )), key=KEY)


def test_per_layer_and_hierarchical_dpc_modulators():
    specs = make_tpch_specs(obs_dim=4, num_hidden=2, min_width=6, leaky_top_layers=1, max_delay=10)
    # Per-layer modulators
    specs_pl = add_per_layer_dpc_modulators(specs, ["h0", "h1"], dim=5, num_bases=3, mod_mode="low_rank", mod_rank=2)
    cfg_pl = make_config(specs_pl, td_act_fn="tanh", trace_mode="accumulate")
    m_pl = GraphModel(cfg_pl, key=KEY)
    assert set(adaptive_modulator_names(m_pl)) == {"dpc_mod_h0", "dpc_mod_h1"}
    assert cfg_pl.modulated_targets()["dpc_mod_h0"] == ("h0",)
    assert cfg_pl.modulated_targets()["dpc_mod_h1"] == ("h1",)

    # 2-level hierarchical DPC modulator: dpc_top -> dpc_mid -> (h0, h1)
    top_mod = NodeSpec("dpc_top", "dpc_modulator", 4, options={"dynamics_mode": "sticky", "stickiness_alpha": 0.02})
    specs_hier = add_dpc_modulator(
        (top_mod,) + specs, ["h0", "h1"], name="dpc_mid", dim=6, parents=("dpc_top",), num_bases=3,
    )
    cfg_hier = make_config(specs_hier, td_act_fn="tanh", trace_mode="accumulate")
    assert cfg_hier.spec("dpc_top").level == 0
    assert cfg_hier.spec("dpc_mid").level == 1
    m_hier = GraphModel(cfg_hier, key=KEY)
    sp = GraphModel.zero_activities(cfg_hier)
    s_set = m_hier.settle_scan(optax.sgd(0.1), sp, {"obs": jr.normal(KEY, (4,))}, n_steps=4)
    assert all(jnp.all(jnp.isfinite(v)) for v in s_set.values())


# =========================================================================== #
# 3. Online normalized surprise gate & adaptive runners
# =========================================================================== #

def test_surprise_gate_responds_to_spike_and_resists_variance_blowup():
    specs = make_tpch_specs(obs_dim=4, num_hidden=1, min_width=6)
    specs = add_dpc_modulator(specs, "h", name="mod", dim=4, num_bases=3, dynamics_mode="adaptive")
    cfg = make_config(specs, td_act_fn="tanh")
    m = GraphModel(cfg, key=KEY)

    surp = init_surprise_state(m)
    y_hat = {"obs": jnp.zeros((4,))}

    # Feed 15 low-error steady frames
    for t in range(15):
        obs_low = {"obs": jnp.full((4,), 0.05 + 0.005 * (t % 2))}
        gates, raw = compute_surprise_gates(m, surp, obs_low, y_hat, z_threshold=1.5, z_temp=0.4, warmup_steps=5)
        surp = update_surprise_state(surp, raw, gates, ewma_decay=0.1)
    steady_gate = float(gates["mod"])
    assert steady_gate < 0.25

    # Sudden regime switch spike
    obs_spike = {"obs": jnp.ones((4,))}
    gates_sp, raw_sp = compute_surprise_gates(m, surp, obs_spike, y_hat, z_threshold=1.5, z_temp=0.4, warmup_steps=5)
    assert float(gates_sp["mod"]) > 0.9

    # After one huge spike, Winsorisation prevents variance from blinding the NEXT spike
    surp_after = update_surprise_state(surp, raw_sp, gates_sp, ewma_decay=0.1)
    gates_sp2, _ = compute_surprise_gates(m, surp_after, obs_spike, y_hat, z_threshold=1.5, z_temp=0.4, warmup_steps=5)
    assert float(gates_sp2["mod"]) > 0.85


def test_adaptive_runners_and_traced_grad_equivalence():
    # Exact traced grad equivalence at alpha = 1 with orthogonal modulator
    specs = make_tpch_specs(obs_dim=4, num_hidden=2, min_width=5, alpha=1.0)
    specs = add_dpc_modulator(specs, ["core", "h0", "h1"], name="mod", dim=4, num_bases=3, mod_mode="low_rank", mod_rank=2)
    cfg = make_config(specs, td_act_fn="tanh", trace_mode="accumulate", orthogonal_penalty=0.05)
    m = GraphModel(cfg, key=KEY)

    sp = {k: jr.normal(jr.fold_in(KEY, i + 1), v.shape) for i, (k, v) in enumerate(GraphModel.zero_activities(cfg).items())}
    sc = {k: jr.normal(jr.fold_in(KEY, i + 20), v.shape) for i, (k, v) in enumerate(GraphModel.zero_activities(cfg).items())}
    obs = {"obs": jr.normal(jr.PRNGKey(99), (4,))}
    gates = {"mod": jnp.asarray(0.7)}

    g_exact = m.param_grad(sp, sc, obs, modulator_gates=gates)
    elig = m.update_eligibility_state(m.zero_eligibility_state(), sp, sc, observation=obs)
    g_traced = m.param_grad_traced(elig, sp, sc, obs, modulator_gates=gates)
    for le, lt in zip(
        jax.tree_util.tree_leaves(eqx.filter(g_exact, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(g_traced, eqx.is_array)),
    ):
        assert allclose(le, lt, rtol=1e-4, atol=1e-5)

    # Adaptive runners (eval, train, traced train)
    p_opt = optax.adam(1e-3)
    a_opt = grouped_optimiser(cfg, optax.sgd, 0.1, {"kind:dpc_modulator": 2.0}, target="states")
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))
    obs_seq = {"obs": jr.normal(jr.PRNGKey(5), (6, 2, 4))}

    ev = make_eval_run_adaptive(a_opt, n_infer_steps=4, run_length=6)
    st_e, surp_e, yb_e, ya_e, eb_e, ea_e, _, g_hist = ev(m, obs_seq)
    assert jnp.all(jnp.isfinite(ea_e))
    assert g_hist["mod"].shape == (6, 2)
    assert bool(jnp.all((g_hist["mod"] >= 0.0) & (g_hist["mod"] <= 1.0)))

    tr = make_train_run_adaptive(p_opt, a_opt, n_infer_steps=4, run_length=6)
    m2, opt2, surp2, st2, *_, g_hist2 = tr(m, opt_state, obs_seq)
    assert jnp.all(jnp.isfinite(g_hist2["mod"]))

    tr_t = make_train_run_traced_adaptive(p_opt, a_opt, n_infer_steps=4, run_length=6)
    m3, opt3, elig3, surp3, st3, *_, g_hist3 = tr_t(m, opt_state, obs_seq)
    assert jnp.all(jnp.isfinite(g_hist3["mod"]))


# =========================================================================== #
# 4. Depth scaling, HEP, Meta-PCN, Diffrax, Rollout & Checkpointing
# =========================================================================== #

def test_orthogonal_dpc_full_compatibility_and_checkpoint(tmp_path):
    specs = make_tpch_specs(
        obs_dim=6, num_hidden=3, min_width=6,
        bidirectional=True, highway_every=2,
        skip_span=2, skip_placement="inner",
        leaky_top_layers=1, max_delay=10,
    )
    specs = add_dpc_modulator(
        specs, ["h0", "h1", "h2"], name="mod", dim=5, num_bases=3,
        mod_mode="basis", mod_norm="tanh", dynamics_mode="adaptive", use_recurrent=True,
    )
    # Also attach a HEP highway onto the orthogonal modulator itself
    specs = add_highways(specs, ["mod"], sources="obs")
    cfg = make_config(
        specs, bidirectional=True, highway_alpha=0.05,
        weight_norm="variance", orthogonal_penalty=0.02, trace_mode="accumulate",
    )
    m = GraphModel(cfg, key=KEY)

    p_opt, a_opt = optax.adam(1e-3), optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))
    tr = make_train_run_traced_adaptive(p_opt, a_opt, n_infer_steps=4, run_length=4)
    m, opt_state, *_ = tr(m, opt_state, {"obs": jr.normal(jr.PRNGKey(11), (4, 2, 6))})

    # Open-loop rollout forecast
    sp = GraphModel.zero_activities(cfg)
    y_fut = rollout_forecast(m, sp, None, horizon=4)["obs"]
    assert y_fut.shape == (6,) and jnp.all(jnp.isfinite(y_fut))

    # Diffrax continuous settling (passing modulator_gates avoids missing-gate warning)
    s_ode = m.settle_diffrax(
        sp, {"obs": jr.normal(jr.PRNGKey(12), (6,))},
        max_t1=1.5, n_save=4, modulator_gates={"mod": jnp.asarray(0.5)},
    )
    assert all(jnp.all(jnp.isfinite(v)) for v in s_ode.values())

    # Checkpoint roundtrip
    ckpt = m.save_checkpoint(path=str(tmp_path / "orth_dpc_ckpt"), opt_state=opt_state)
    m_loaded, *_ = GraphModel.load_checkpoint(ckpt, optim=p_opt)
    assert m_loaded.config == m.config
    s1 = m.init_activities(sp, None, {"obs": jnp.ones((6,))})
    s2 = m_loaded.init_activities(sp, None, {"obs": jnp.ones((6,))})
    for k in s1:
        assert allclose(s1[k], s2[k], atol=1e-6)


def test_adaptive_modulator_warns_when_gates_omitted():
    import warnings

    # 1. Adaptive modulator without modulator_gates emits actionable UserWarning
    specs_ad = make_tpch_specs(obs_dim=4, num_hidden=1, min_width=6)
    specs_ad = add_dpc_modulator(specs_ad, "h", name="mod", dim=4, num_bases=2, dynamics_mode="adaptive")
    m_ad = GraphModel(make_config(specs_ad, td_act_fn="tanh"), key=KEY)
    sp = GraphModel.zero_activities(m_ad.config)
    obs = {"obs": jnp.ones((4,))}
    a_opt = optax.sgd(0.1)

    with pytest.warns(UserWarning, match="modulator_gates"):
        m_ad.settle_scan(a_opt, sp, obs, n_steps=3)

    # 2. Passing modulator_gates suppresses the warning cleanly
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m_ad.settle_scan(a_opt, sp, obs, n_steps=3, modulator_gates={"mod": jnp.asarray(0.5)})
    assert not [w for w in rec if issubclass(w.category, UserWarning) and "modulator_gates" in str(w.message)]

    # 3. Sticky modulator does not warn when modulator_gates=None
    specs_st = make_tpch_specs(obs_dim=4, num_hidden=1, min_width=6)
    specs_st = add_dpc_modulator(specs_st, "h", name="mod", dim=4, num_bases=2, dynamics_mode="sticky")
    m_st = GraphModel(make_config(specs_st, td_act_fn="tanh"), key=KEY)
    sp_st = GraphModel.zero_activities(m_st.config)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m_st.settle_scan(a_opt, sp_st, obs, n_steps=3)
    assert not [w for w in rec if issubclass(w.category, UserWarning) and "modulator_gates" in str(w.message)]
