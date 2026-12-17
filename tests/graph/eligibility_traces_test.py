"""Comprehensive pytest suite for `GraphModel` tPC-E eligibility traces,
Stage 1 multi-timescale fixed per-unit alpha vectors, hierarchical separation,
batched/temporal traced runners, spec builders, and short-delay credit assignment.
"""

import json
from dataclasses import asdict

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.core import eligibility as elig
from pc_nox.engine import runners_temporal
from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec, log_spaced_alphas
from pc_nox.models.graph.energies import ENERGY_REGISTRY
from pc_nox.models.graph.nodes.base import NodeBase, NodePrediction
from pc_nox.models.graph.runners import (
    make_eval_run,
    make_train_run,
    make_train_run_traced,
    make_train_step,
    make_train_step_traced,
    zero_eligibility,
    zero_states,
)
from pc_nox.models.graph.validation import validate_pairings
from pc_nox.models.tpch.model import TpchModel
from pc_nox.utils.node_specs import (
    make_tpch_config,
    make_tpch_specs,
    set_hierarchical_log_spaced_alphas,
    set_log_spaced_alphas,
)

KEY = jr.PRNGKey(0)


def allclose(a, b, rtol=1e-4, atol=1e-5):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


def array_leaves(pytree):
    return jax.tree_util.tree_leaves(eqx.filter(pytree, eqx.is_array))


def trees_close(a, b, rtol=1e-4, atol=1e-5):
    la, lb = array_leaves(a), array_leaves(b)
    return len(la) == len(lb) and all(allclose(x, y, rtol=rtol, atol=atol) for x, y in zip(la, lb))


# =========================================================================== #
# Helpers for GraphModel == TpchModel equivalence
# =========================================================================== #

def make_tpch_graph_pair(
    control_alpha=0.5,
    hidden_alphas=(0.3, None),
    trace_mode="readout",
    loss="mse",
    **reg,
):
    """Build a TpchModel and a matching chain GraphModel with identical weights
    (and zeroed GraphModel biases, since TpchModel is bias-free)."""
    tpch = TpchModel(
        6, (5, 4), 3, key=jr.PRNGKey(1), input_size=2, loss=loss,
        control_alpha=control_alpha, hidden_alphas=hidden_alphas,
        trace_mode=trace_mode, **reg,
    )
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 6, alpha=control_alpha),
            NodeSpec("h1", "tpch_hidden", 5, parents=("core",), alpha=hidden_alphas[0]),
            NodeSpec("h2", "tpch_hidden", 4, parents=("h1",), alpha=hidden_alphas[1]),
            NodeSpec("y", "tpch_obs", 3, parents=("h2",), clamped=True, energy="ce" if loss == "ce" else None),
        ),
        input_size=2,
        trace_mode=trace_mode,
        **reg,
    )
    graph = GraphModel(cfg, key=jr.PRNGKey(2))

    weight_copies = [
        (lambda m: m.nodes["core"].op_rec.weight, tpch.control_layer.op_rec.weight),
        (lambda m: m.nodes["core"].op_in.weight, tpch.control_layer.op_in.weight),
        (lambda m: m.nodes["h1"].op_rec.weight, tpch.hidden_layers[0].op_rec.weight),
        (lambda m: m.nodes["h1"].op_parents_prev.weight, tpch.hidden_layers[0].op_parents_prev.weight),
        (lambda m: m.nodes["h1"].op_parents_curr.weight, tpch.hidden_layers[0].op_parents_curr.weight),
        (lambda m: m.nodes["h2"].op_rec.weight, tpch.hidden_layers[1].op_rec.weight),
        (lambda m: m.nodes["h2"].op_parents_prev.weight, tpch.hidden_layers[1].op_parents_prev.weight),
        (lambda m: m.nodes["h2"].op_parents_curr.weight, tpch.hidden_layers[1].op_parents_curr.weight),
        (lambda m: m.nodes["y"].op_parents_curr.weight, tpch.observation_layer.op_parents_curr.weight),
    ]
    for getter, src in weight_copies:
        graph = eqx.tree_at(getter, graph, src)

    for get_bias in (
        lambda m: m.nodes["core"].op_in.bias,
        lambda m: m.nodes["h1"].op_parents_curr.bias,
        lambda m: m.nodes["h2"].op_parents_curr.bias,
    ):
        graph = eqx.tree_at(get_bias, graph, jnp.zeros_like(get_bias(graph)))

    return tpch, graph


def matching_weight_pairs(graph_or_grads, tpch_or_grads):
    g, t = graph_or_grads.nodes, tpch_or_grads
    return [
        ("core.op_rec", g["core"].op_rec.weight, t.control_layer.op_rec.weight),
        ("core.op_in", g["core"].op_in.weight, t.control_layer.op_in.weight),
        ("h1.op_rec", g["h1"].op_rec.weight, t.hidden_layers[0].op_rec.weight),
        ("h1.op_parents_prev", g["h1"].op_parents_prev.weight, t.hidden_layers[0].op_parents_prev.weight),
        ("h1.op_parents_curr", g["h1"].op_parents_curr.weight, t.hidden_layers[0].op_parents_curr.weight),
        ("h2.op_rec", g["h2"].op_rec.weight, t.hidden_layers[1].op_rec.weight),
        ("h2.op_parents_prev", g["h2"].op_parents_prev.weight, t.hidden_layers[1].op_parents_prev.weight),
        ("h2.op_parents_curr", g["h2"].op_parents_curr.weight, t.hidden_layers[1].op_parents_curr.weight),
        ("y.op_parents_curr", g["y"].op_parents_curr.weight, t.observation_layer.op_parents_curr.weight),
    ]


# =========================================================================== #
# 1. Exact equivalence: chain GraphModel == TpchModel for eligibility traces
# =========================================================================== #

@pytest.mark.parametrize(
    "control_alpha, hidden_alphas, trace_mode, extra",
    [
        (0.5, (0.3, None), "readout", {}),
        (0.5, (0.3, None), "accumulate", {}),
        (log_spaced_alphas(6, max_delay=20), (None, None), "accumulate", {}),
        (log_spaced_alphas(6, max_delay=20), (log_spaced_alphas(5, max_delay=10), None), "accumulate", {}),
        (
            log_spaced_alphas(6, max_delay=20),
            (None, None),
            "accumulate",
            dict(weight_decay=0.05, weight_decay_scope="ff", orthogonal_penalty=0.1, orthogonal_scope="rec"),
        ),
        (log_spaced_alphas(6, max_delay=20), (None, None), "accumulate", dict(loss="ce")),
    ],
    ids=[
        "scalar-readout",
        "scalar-accumulate",
        "stage1-core-only-accumulate",
        "stage1-top2-accumulate",
        "stage1-with-reg",
        "stage1-ce-obs",
    ],
)
def test_chain_graph_eligibility_traces_match_tpch_model(control_alpha, hidden_alphas, trace_mode, extra):
    tpch, graph = make_tpch_graph_pair(
        control_alpha=control_alpha, hidden_alphas=hidden_alphas, trace_mode=trace_mode, **extra
    )

    # 3 consecutive frames so multi-step trace accumulation is genuinely exercised
    k = jr.split(jr.PRNGKey(42), 12)
    s_prev_l = [jr.normal(k[0], (6,)), jr.normal(k[1], (5,)), jr.normal(k[2], (4,))]
    s_prev_d = dict(zip(("core", "h1", "h2"), s_prev_l))
    cs = [jr.normal(k[3 + i], (2,)) for i in range(3)]
    if extra.get("loss") == "ce":
        ys = [jax.nn.one_hot(i % 3, 3) for i in range(3)]
    else:
        ys = [jr.normal(k[6 + i], (3,)) for i in range(3)]

    e_t = tpch.zero_eligibility_state(control_input_example=cs[0])
    e_g = graph.zero_eligibility_state(control_input_example=cs[0])

    # Non-leaky nodes must NOT appear in GraphModel's eligibility dict
    assert "y" not in e_g
    if hidden_alphas[0] is None:
        assert "h1" not in e_g
    if hidden_alphas[1] is None:
        assert "h2" not in e_g

    act_opt = optax.sgd(0.1)
    for t in range(3):
        s_curr_l = tpch.settle_scan(act_opt, s_prev_l, ys[t], cs[t], n_steps=6)
        s_curr_d = graph.settle_scan(act_opt, s_prev_d, {"y": ys[t]}, cs[t], n_steps=6)
        for name, sl in zip(("core", "h1", "h2"), s_curr_l):
            assert allclose(s_curr_d[name], sl)

        e_t = tpch.update_eligibility_state(e_t, s_prev_l, s_curr_l, cs[t])
        e_g = graph.update_eligibility_state(e_g, s_prev_d, s_curr_d, cs[t], {"y": ys[t]})

        assert allclose(e_g["core"]["op_rec.weight"], e_t.e_A)
        assert allclose(e_g["core"]["op_in.weight"], e_t.e_B)
        if hidden_alphas[0] is not None:
            e_P, e_Q, e_R = e_t.e_hidden[0]
            assert allclose(e_g["h1"]["op_rec.weight"], e_P)
            assert allclose(e_g["h1"]["op_parents_prev.weight"], e_Q)
            assert allclose(e_g["h1"]["op_parents_curr.weight"], e_R)

        g_t = tpch.param_grad_traced(e_t, s_prev_l, s_curr_l, ys[t], cs[t])
        g_g = graph.param_grad_traced(e_g, s_prev_d, s_curr_d, {"y": ys[t]}, cs[t])
        for label, wg, wt in matching_weight_pairs(g_g, g_t):
            assert allclose(wg, wt, rtol=1e-4, atol=1e-5), f"mismatch on {label} at step {t}"

        s_prev_l, s_prev_d = s_curr_l, s_curr_d


# =========================================================================== #
# 2. alpha = 1 exact collapse to param_grad across ALL GraphModel features
# =========================================================================== #

@pytest.mark.parametrize(
    "alpha_core, alpha_h0, trace_mode",
    [
        (1.0, 1.0, "readout"),
        (1.0, 1.0, "accumulate"),
        ((1.0,) * 6, (1.0,) * 5, "accumulate"),
        ((1.0,) * 6, None, "accumulate"),
    ],
    ids=["scalar-readout", "scalar-accumulate", "vector-all-accumulate", "vector-core-only"],
)
def test_alpha_1_collapses_to_exact_param_grad_including_biases_precision_bi_skips_norm_reg(
    alpha_core, alpha_h0, trace_mode
):
    """At alpha = 1 (scalar or per-unit vector of 1s), param_grad_traced must
    equal param_grad on EVERY parameter -- including non-zero biases, non-unit
    td_precision, bidirectional bottom-up weights, outer skips, activity norm,
    and weight regularisation."""
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 6, alpha=alpha_core, td_precision=2.5),
            NodeSpec("h0", "tpch_hidden", 5, parents=("core",), alpha=alpha_h0, td_precision=1.7),
            NodeSpec(
                "h1", "tpch_hidden", 4, parents=("h0",),
                skip_parents=("core",), options={"skip_td": "linear"},
            ),
            NodeSpec("obs", "tpch_obs", 3, parents=("h1",), clamped=True),
        ),
        input_size=2,
        bidirectional=True,
        bu_precision=0.4,
        activity_norm="rms",
        activity_norm_inputs=("own_prev", "parents_prev", "parents_curr", "children_curr"),
        weight_decay=0.05,
        orthogonal_penalty=0.08,
        trace_mode=trace_mode,
    )
    m = GraphModel(cfg, key=jr.PRNGKey(7))
    # Give biases deliberately non-zero values so bias tracing is thoroughly checked
    m = eqx.tree_at(lambda x: x.nodes["core"].op_in.bias, m, jnp.linspace(-0.5, 0.5, 6))
    m = eqx.tree_at(lambda x: x.nodes["h0"].op_parents_curr.bias, m, jnp.linspace(0.3, -0.4, 5))

    k = jr.split(jr.PRNGKey(8), 5)
    sp = {"core": jr.normal(k[0], (6,)), "h0": jr.normal(k[1], (5,)), "h1": jr.normal(k[2], (4,))}
    ci = jr.normal(k[3], (2,))
    obs = {"obs": jr.normal(k[4], (3,))}

    sc = m.settle_scan(optax.sgd(0.05), sp, obs, ci, n_steps=5)
    e0 = m.zero_eligibility_state()
    e1 = m.update_eligibility_state(e0, sp, sc, ci, obs)

    g_traced = m.param_grad_traced(e1, sp, sc, obs, ci)
    g_plain = m.param_grad(sp, sc, obs, ci)

    assert trees_close(g_traced, g_plain, rtol=1e-4, atol=1e-5)


def test_alpha_1_collapses_on_multi_tail_multi_parent_and_heterogeneous_conv_graph():
    """Verify exact param_grad equivalence at alpha=1 on:
    (a) a multi-tail, multi-parent pure tPC graph, and
    (b) a heterogeneous Stage 1 graph (leaky tpch_control -> static pcn_conv)."""
    # (a) Multi-tail + multi-parent fusion
    cfg_fuse = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 6, alpha=(1.0,) * 6),
            NodeSpec("a", "tpch_hidden", 5, parents=("core",), alpha=(1.0,) * 5),
            NodeSpec("b", "tpch_hidden", 4, parents=("core",)),
            NodeSpec("fuse", "tpch_hidden", 5, parents=("a", "b"), alpha=(1.0,) * 5),
            NodeSpec("obs", "tpch_obs", 3, parents=("fuse",), clamped=True),
        ),
        trace_mode="accumulate",
    )
    m_fuse = GraphModel(cfg_fuse, key=KEY)
    sp = {n: jr.normal(jr.fold_in(KEY, i), s.shape) for i, (n, s) in enumerate((s.name, s) for s in cfg_fuse.unclamped)}
    obs = {"obs": jr.normal(jr.PRNGKey(99), (3,))}
    sc = m_fuse.settle_scan(optax.sgd(0.05), sp, obs, n_steps=4)
    e1 = m_fuse.update_eligibility_state(m_fuse.zero_eligibility_state(), sp, sc, None, obs)
    assert trees_close(m_fuse.param_grad_traced(e1, sp, sc, obs), m_fuse.param_grad(sp, sc, obs))

    # (b) Heterogeneous graph: leaky tpch_control -> static pcn_conv decoder
    cfg_het = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 16, alpha=(1.0,) * 16),
            NodeSpec("feat", "pcn_conv", (2, 4, 4), parents=("core",)),
            NodeSpec("img", "pcn_conv", (1, 8, 8), parents=("feat",), clamped=True, td_act_fn="identity",
                     options={"td_output_padding": 1}),
        ),
        trace_mode="accumulate",
    )
    m_het = GraphModel(cfg_het, key=KEY)
    sp_h = {"core": jr.normal(jr.PRNGKey(1), (16,)), "feat": jr.normal(jr.PRNGKey(2), (2, 4, 4))}
    obs_h = {"img": jr.normal(jr.PRNGKey(3), (1, 8, 8))}
    sc_h = m_het.settle_scan(optax.sgd(0.05), sp_h, obs_h, n_steps=4)
    e1_h = m_het.update_eligibility_state(m_het.zero_eligibility_state(), sp_h, sc_h, None, obs_h)
    assert set(e1_h.keys()) == {"core"}  # static conv nodes are not traced
    assert trees_close(m_het.param_grad_traced(e1_h, sp_h, sc_h, obs_h), m_het.param_grad(sp_h, sc_h, obs_h))


# =========================================================================== #
# 3. Hand-derived multi-step checks, multi-timescale memory, zero extra params
# =========================================================================== #

def test_multistep_per_unit_alpha_hand_derivation_and_timescale_separation():
    """Verify multi-step accumulate-mode gradients against a hand-written
    derivation, and confirm fast units (alpha=1) reset immediately while slow
    units (alpha=0.05) retain traces across silent steps."""
    alphas = (0.05, 0.3, 1.0)
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 3, alpha=alphas, td_precision=2.0),
            NodeSpec("h0", "tpch_hidden", 4, parents=("core",)),  # Stage 1: fast lower layer
            NodeSpec("obs", "tpch_obs", 2, parents=("h0",), clamped=True),
        ),
        input_size=2,
        trace_mode="accumulate",
    )
    m = GraphModel(cfg, key=jr.PRNGKey(12))
    m = eqx.tree_at(lambda x: x.nodes["core"].op_in.bias, m, jnp.array([0.2, -0.3, 0.1]))

    # Zero new trainable parameters compared to non-leaky twin
    cfg_plain = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 3),
            NodeSpec("h0", "tpch_hidden", 4, parents=("core",)),
            NodeSpec("obs", "tpch_obs", 2, parents=("h0",), clamped=True),
        ),
        input_size=2,
    )
    m_plain = GraphModel(cfg_plain, key=jr.PRNGKey(12))
    assert sum(l.size for l in array_leaves(m)) == sum(l.size for l in array_leaves(m_plain))

    # Spike at t=0, silent control input at t=1, 2, 3
    c_seq = [jnp.array([3.0, -2.0]), jnp.zeros(2), jnp.zeros(2), jnp.zeros(2)]
    s_seq = [
        {"core": jnp.array([0.5, -0.4, 0.2]), "h0": jnp.zeros(4)},
        {"core": jnp.array([0.2, 0.1, -0.3]), "h0": jnp.zeros(4)},
        {"core": jnp.array([-0.1, 0.3, 0.4]), "h0": jnp.zeros(4)},
        {"core": jnp.array([0.0, 0.2, -0.1]), "h0": jnp.zeros(4)},
        {"core": jnp.array([0.1, -0.2, 0.3]), "h0": jnp.zeros(4)},
    ]

    e = m.zero_eligibility_state()
    assert set(e.keys()) == {"core"}
    assert set(e["core"].keys()) == {"op_rec.weight", "op_in.weight", "op_in.bias"}

    alpha_vec = jnp.array(alphas)
    e_rec_man = jnp.zeros((3, 3))
    e_in_man = jnp.zeros((3, 2))
    e_b_man = jnp.zeros((3,))

    for t in range(4):
        e = m.update_eligibility_state(e, s_seq[t], s_seq[t + 1], c_seq[t])
        pre = m.nodes["core"].pre_activation(s_seq[t]["core"], c_seq[t])
        deriv = 1.0 - jnp.tanh(pre) ** 2
        e_rec_man = (1.0 - alpha_vec[:, None]) * e_rec_man + alpha_vec[:, None] * jnp.outer(deriv, s_seq[t]["core"])
        e_in_man = (1.0 - alpha_vec[:, None]) * e_in_man + alpha_vec[:, None] * jnp.outer(deriv, c_seq[t])
        e_b_man = (1.0 - alpha_vec) * e_b_man + alpha_vec * deriv

        assert allclose(e["core"]["op_rec.weight"], e_rec_man)
        assert allclose(e["core"]["op_in.weight"], e_in_man)
        assert allclose(e["core"]["op_in.bias"], e_b_man)

    # After 3 silent steps (t=1,2,3): fast unit (row 2, alpha=1) has zero op_in trace,
    # while slow unit (row 0, alpha=0.05) still carries strong memory of the t=0 spike!
    assert allclose(e["core"]["op_in.weight"][2], jnp.zeros(2))
    assert float(jnp.linalg.norm(e["core"]["op_in.weight"][0])) > 1e-2

    # Check param_grad_traced against manual formula (including td_precision=2.0!)
    obs = {"obs": jnp.array([0.4, -0.6])}
    g = m.param_grad_traced(e, s_seq[3], s_seq[4], obs, c_seq[3])
    preds, _ = m.predict(s_seq[3], s_seq[4], c_seq[3], obs)
    eps = 2.0 * (s_seq[4]["core"] - preds["core"].predictions["td"])

    assert allclose(g.nodes["core"].op_rec.weight, -(eps[:, None] * e_rec_man))
    assert allclose(g.nodes["core"].op_in.weight, -(eps[:, None] * e_in_man))
    assert allclose(g.nodes["core"].op_in.bias, -(eps * e_b_man))

    # Non-leaky lower layers keep exact param_grad
    g_plain = m.param_grad(s_seq[3], s_seq[4], obs, c_seq[3])
    assert trees_close(g.nodes["h0"], g_plain.nodes["h0"])
    assert trees_close(g.nodes["obs"], g_plain.nodes["obs"])


def test_readout_vs_accumulate_diverge_multistep_but_share_predictions_and_diffrax():
    specs = (
        NodeSpec("core", "tpch_control", 4, alpha=0.35),
        NodeSpec("h0", "tpch_hidden", 5, parents=("core",)),
        NodeSpec("obs", "tpch_obs", 3, parents=("h0",), clamped=True),
    )
    m_r = GraphModel(GraphModelConfig(node_specs=specs, input_size=2, trace_mode="readout"), key=KEY)
    m_a = GraphModel(GraphModelConfig(node_specs=specs, input_size=2, trace_mode="accumulate"), key=KEY)

    k = jr.split(jr.PRNGKey(21), 8)
    s_seq = [{"core": jr.normal(k[i], (4,)), "h0": jr.normal(k[i + 4], (5,))} for i in range(4)]
    c_seq = [jr.normal(jr.PRNGKey(30 + i), (2,)) for i in range(3)]
    obs = {"obs": jr.normal(jr.PRNGKey(40), (3,))}

    # Settling (scan and diffrax) is identical regardless of trace_mode
    sc_r = m_r.settle_scan(optax.sgd(0.05), s_seq[0], obs, c_seq[0], n_steps=5)
    sc_a = m_a.settle_scan(optax.sgd(0.05), s_seq[0], obs, c_seq[0], n_steps=5)
    assert trees_close(sc_r, sc_a)

    sc_diff = m_a.settle_diffrax(s_seq[0], obs, c_seq[0], max_t1=2.0, steady_state_tol=None)
    assert all(jnp.all(jnp.isfinite(v)) for v in sc_diff.values())

    er, ea = m_r.zero_eligibility_state(), m_a.zero_eligibility_state()
    for t in range(3):
        er = m_r.update_eligibility_state(er, s_seq[t], s_seq[t + 1], c_seq[t])
        ea = m_a.update_eligibility_state(ea, s_seq[t], s_seq[t + 1], c_seq[t])

    gr = m_r.param_grad_traced(er, s_seq[2], s_seq[3], obs, c_seq[2])
    ga = m_a.param_grad_traced(ea, s_seq[2], s_seq[3], obs, c_seq[2])
    assert float(jnp.max(jnp.abs(gr.nodes["core"].op_rec.weight - ga.nodes["core"].op_rec.weight))) > 1e-4


# =========================================================================== #
# 4. Validation & enforcement checks
# =========================================================================== #

def test_vector_alpha_validation_and_enforcement():
    # Vector alpha with readout trace_mode rejected at config construction
    with pytest.raises(ValueError, match="trace_mode='accumulate'"):
        GraphModelConfig(
            node_specs=(
                NodeSpec("core", "tpch_control", 4, alpha=log_spaced_alphas(4)),
                NodeSpec("obs", "tpch_obs", 2, parents=("core",), clamped=True),
            ),
            trace_mode="readout",
        )

    # Wrong length vector alpha rejected by NodeSpec
    with pytest.raises(ValueError, match="length"):
        NodeSpec("core", "tpch_control", 4, alpha=(0.1, 0.5, 1.0))

    # Per-unit vector alpha on 3-D conv shape rejected
    with pytest.raises(ValueError, match="1-D shape"):
        NodeSpec("c", "pcn_conv", (2, 4, 4), alpha=(0.5, 1.0))

    # Out-of-range value inside vector alpha rejected
    with pytest.raises(ValueError, match="alpha must be in"):
        NodeSpec("core", "tpch_control", 3, alpha=(0.1, 1.2, 0.5))

    # Clamped node cannot have vector alpha
    with pytest.raises(ValueError, match="clamped node cannot be leaky"):
        NodeSpec("obs", "tpch_obs", 3, parents=("core",), clamped=True, alpha=(0.1, 0.5, 1.0))

    # Non-tPC nodes reject alpha at build time
    for kind, extra in [
        ("pcn", {}),
        ("pcn_conv", dict(shape=(2, 4, 4), parents=("x",))),
        ("tpch_obs", dict(parents=("core",))),
        ("aux", dict(skip_parents=("core",))),
    ]:
        specs = (
            NodeSpec("x", "input", (2, 4, 4), clamped=True),
            NodeSpec("core", "tpch_control", 4),
            NodeSpec("bad", kind, extra.get("shape", 4),
                     parents=extra.get("parents", ()),
                     skip_parents=extra.get("skip_parents", ()),
                     alpha=0.5),
        )
        with pytest.raises(ValueError, match="alpha"):
            GraphModel(GraphModelConfig(node_specs=specs), key=KEY)


def test_custom_untraceable_node_with_alpha_rejected_by_validate_pairings():
    class _UntraceableNode(NodeBase):
        @property
        def state_shape(self):
            return (4,)

        @property
        def needs_parents_curr(self):
            return False

        def predict(self, inp):
            return NodePrediction({"td": jnp.zeros(4)})

        def weight_entries(self):
            return []

    cfg = GraphModelConfig(node_specs=(NodeSpec("n", "custom", 4, alpha=0.5),))
    with pytest.raises(ValueError, match="does not support leaky integration / eligibility traces"):
        validate_pairings(cfg, {"n": _UntraceableNode()}, ENERGY_REGISTRY)


def test_meta_energy_rejected_by_eligibility_trace_methods():
    """Meta-PCN requires frozen linearisation contexts and is incompatible with
    live-settled tPC-E eligibility traces -- must raise a clear ValueError."""
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 4, alpha=log_spaced_alphas(4)),
            NodeSpec("obs", "tpch_obs", 3, parents=("core",), clamped=True),
        ),
        energy="meta",
        trace_mode="accumulate",
    )
    m = GraphModel(cfg, key=KEY)
    # Plain Meta-PCN settling / param_grad still works (alpha_as_array handles vector alpha in meta_init_frozen!)
    sp = GraphModel.zero_activities(cfg)
    obs = {"obs": jnp.ones(3)}
    sc = m.settle_scan(optax.sgd(0.05), sp, obs, n_steps=3)
    assert jnp.all(jnp.isfinite(sc["core"]))

    # Eligibility-traced methods reject Meta-PCN cleanly
    with pytest.raises(ValueError, match="incompatible with eligibility traces"):
        m.zero_eligibility_state()
    with pytest.raises(ValueError, match="incompatible with eligibility traces"):
        m.update_eligibility_state({}, sp, sc)
    with pytest.raises(ValueError, match="incompatible with eligibility traces"):
        m.param_grad_traced({}, sp, sc, obs)


def test_mismatched_eligibility_state_keys_raise_clear_error():
    cfg = make_tpch_config(obs_dim=4, num_hidden=1, min_width=4, leaky_top_layers=1)
    m = GraphModel(cfg, key=KEY)
    sp = GraphModel.zero_activities(cfg)
    obs = {"obs": jnp.ones(4)}
    with pytest.raises(ValueError, match="eligibility_state keys"):
        m.update_eligibility_state({}, sp, sp)
    with pytest.raises(ValueError, match="traced parameters"):
        m.param_grad_traced({"core": {}}, sp, sp, obs)


# =========================================================================== #
# 5. Batched & temporal traced runners (graph/runners.py + runners_temporal.py)
# =========================================================================== #

def test_batched_traced_step_b1_matches_runners_temporal_and_batch_mean():
    cfg = make_tpch_config(obs_dim=4, num_hidden=2, min_width=5, leaky_top_layers=1, input_size=2, max_delay=20)
    m = GraphModel(cfg, key=KEY)
    p_opt = optax.sgd(0.05)
    a_opt = optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))

    # B=1 matches runners_temporal.make_train_step_traced identically
    k = jr.split(jr.PRNGKey(5), 5)
    sp = {
        s.name: jr.normal(k[i], s.shape)
        for i, s in enumerate(cfg.unclamped)
    }
    obs = {"obs": jr.normal(k[3], (4,))}
    ci = jr.normal(k[4], (2,))
    e0 = m.zero_eligibility_state()

    step_ref = runners_temporal.make_train_step_traced(p_opt, a_opt, n_infer_steps=5)
    m_ref, _, e_ref, s_ref, _, _, eb_ref, ea_ref, _ = step_ref(m, opt_state, e0, sp, obs, control_input=ci)

    add_b = lambda tree: jax.tree_util.tree_map(lambda a: a[None], tree)
    step_g = make_train_step_traced(p_opt, a_opt, n_infer_steps=5)
    m_g, _, e_g, s_g, _, _, eb_g, ea_g, _ = step_g(
        m, opt_state, add_b(e0), add_b(obs), states_prev=add_b(sp), control_input=ci[None]
    )

    assert trees_close(m_g, m_ref)
    assert allclose(eb_g[0], eb_ref) and allclose(ea_g[0], ea_ref)
    assert all(allclose(s_g[n][0], s_ref[n]) for n in s_ref)
    assert allclose(e_g["core"]["op_rec.weight"][0], e_ref["core"]["op_rec.weight"])

    # B=3 batch gradient is exact mean of per-example traced gradients
    B = 3
    obs_b = {"obs": jr.normal(jr.PRNGKey(60), (B, 4))}
    ci_b = jr.normal(jr.PRNGKey(61), (B, 2))
    sp_b = zero_states(m, B)
    e_b = zero_eligibility(m, B)
    m_batched, *_ = step_g(m, opt_state, e_b, obs_b, states_prev=sp_b, control_input=ci_b)

    per_ex_grads = []
    for b in range(B):
        o_i = {"obs": obs_b["obs"][b]}
        s_i = jax.tree_util.tree_map(lambda a: a[b], sp_b)
        e_i = jax.tree_util.tree_map(lambda a: a[b], e_b)
        sc_i = m.settle_scan(a_opt, s_i, o_i, ci_b[b], n_steps=5)
        e_i = m.update_eligibility_state(e_i, s_i, sc_i, ci_b[b], o_i)
        per_ex_grads.append(m.param_grad_traced(e_i, s_i, sc_i, o_i, ci_b[b]))
    mean_g = jax.tree_util.tree_map(lambda *gs: sum(gs) / B, *per_ex_grads)
    expected_m = eqx.apply_updates(m, jax.tree_util.tree_map(lambda g: -0.05 * g, mean_g))
    assert trees_close(m_batched, expected_m)


def test_train_run_traced_equals_sequential_steps_and_handles_weight_norm():
    cfg = make_tpch_config(
        obs_dim=4, num_hidden=2, min_width=5, leaky_top_layers=2, input_size=2, max_delay=15,
        config_kwargs={"weight_norm": "variance"},
    )
    m = GraphModel(cfg, key=KEY)
    T, B = 4, 2
    obs_seq = {"obs": jr.normal(jr.PRNGKey(70), (T, B, 4))}
    ci_seq = jr.normal(jr.PRNGKey(71), (T, B, 2))

    p_opt, a_opt = optax.sgd(0.02), optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))

    run = make_train_run_traced(p_opt, a_opt, n_infer_steps=4, run_length=T)
    m_run, _, e_run, s_run, _, _, _, ea_run, tr_run = run(
        m, opt_state, obs_seq, control_inputs=ci_seq, return_layerwise=True
    )
    assert tr_run.shape == (T, B, 4, len(cfg.names))

    step = make_train_step_traced(p_opt, a_opt, n_infer_steps=4)
    m_seq, st_seq = m, opt_state
    sp, elig_s = zero_states(m, B), zero_eligibility(m, B)
    ea_seq = []
    for t in range(T):
        m_seq, st_seq, elig_s, sp, _, _, _, ea_t, _ = step(
            m_seq, st_seq, elig_s, {"obs": obs_seq["obs"][t]}, states_prev=sp, control_input=ci_seq[t]
        )
        ea_seq.append(ea_t)

    assert trees_close(m_run, m_seq)
    assert allclose(ea_run, jnp.stack(ea_seq))
    assert trees_close(s_run, sp)
    assert trees_close(e_run, elig_s)


def test_train_run_traced_on_nonleaky_graph_matches_plain_train_run():
    cfg = make_tpch_config(obs_dim=4, num_hidden=1, min_width=4, input_size=2)
    m = GraphModel(cfg, key=KEY)
    assert zero_eligibility(m, batch_size=2) == {}

    obs_seq = {"obs": jr.normal(jr.PRNGKey(80), (3, 2, 4))}
    ci_seq = jr.normal(jr.PRNGKey(81), (3, 2, 2))
    p_opt, a_opt = optax.adam(1e-2), optax.sgd(0.1)
    st0 = p_opt.init(eqx.filter(m, eqx.is_array))

    m_tr, _, e_tr, s_tr, _, _, _, ea_tr, _ = make_train_run_traced(p_opt, a_opt, 4, 3)(
        m, st0, obs_seq, control_inputs=ci_seq
    )
    m_pl, _, s_pl, _, _, _, ea_pl, _ = make_train_run(p_opt, a_opt, 4, 3)(
        m, st0, obs_seq, control_inputs=ci_seq
    )
    assert e_tr == {}
    assert trees_close(m_tr, m_pl)
    assert trees_close(s_tr, s_pl)
    assert allclose(ea_tr, ea_pl)


# =========================================================================== #
# 6. Spec builders (Stage 1 hierarchical separation) & checkpoint round-trip
# =========================================================================== #

def test_stage1_spec_builders_and_set_log_spaced_alphas():
    # leaky_top_layers=1 -> only core is leaky (log-spaced), all hidden layers fast (alpha=None), trace_mode auto-accumulate
    cfg1 = make_tpch_config(obs_dim=12, num_hidden=3, min_width=8, leaky_top_layers=1, max_delay=20, input_size=2)
    assert cfg1.trace_mode == "accumulate"
    assert cfg1.spec("core").alpha == log_spaced_alphas(8, max_delay=20)
    assert cfg1.spec("h0").alpha is None and cfg1.spec("h1").alpha is None and cfg1.spec("h2").alpha is None
    assert cfg1.spec("obs").alpha is None

    # leaky_top_layers=2 -> core and h0 get length-matched log-spaced vectors; h1, h2 stay fast
    cfg2 = make_tpch_config(
        obs_dim=16, num_hidden=3, min_width=6, leaky_top_layers=2, alpha_min=0.04, alpha_max=1.0,
        highway_every=2, skip_span=2,
        config_kwargs={"bidirectional": True, "highway_alpha": 0.1, "activity_norm": "rms"},
    )
    assert cfg2.trace_mode == "accumulate"
    assert len(cfg2.spec("core").alpha) == cfg2.spec("core").shape[0]
    assert len(cfg2.spec("h0").alpha) == cfg2.spec("h0").shape[0]
    assert cfg2.spec("core").alpha[0] == pytest.approx(0.04) and cfg2.spec("core").alpha[-1] == pytest.approx(1.0)
    assert cfg2.spec("h1").alpha is None and cfg2.spec("h2").alpha is None
    m2 = GraphModel(cfg2, key=KEY)
    e2 = m2.zero_eligibility_state()
    assert set(e2.keys()) == {"core", "h0"}

    # Explicit control_alpha + hidden_alphas
    cfg3 = make_tpch_config(
        obs_dim=8, num_hidden=2, min_width=6,
        control_alpha="log_spaced", hidden_alphas=(0.5, None), max_delay=25,
    )
    assert cfg3.trace_mode == "accumulate"
    assert cfg3.spec("core").alpha == log_spaced_alphas(6, max_delay=25)
    assert cfg3.spec("h0").alpha == 0.5 and cfg3.spec("h1").alpha is None

    # Explicit trace_mode='readout' with vector alpha still raises
    with pytest.raises(ValueError, match="trace_mode='accumulate'"):
        make_tpch_config(obs_dim=8, num_hidden=2, min_width=6, leaky_top_layers=1,
                         config_kwargs={"trace_mode": "readout"})

    # Scalar leaky_top_layers keeps default readout mode
    cfg_sc = make_tpch_config(obs_dim=8, num_hidden=2, min_width=6, leaky_top_layers=1, alpha=0.4)
    assert cfg_sc.trace_mode == "readout"
    assert cfg_sc.spec("core").alpha == 0.4 and cfg_sc.spec("h0").alpha is None

    # set_log_spaced_alphas transform on custom specs
    base = make_tpch_specs(obs_dim=10, num_hidden=2, min_width=6)
    mod = set_log_spaced_alphas(base, ["core", "h0"], max_delay=30)
    by = {s.name: s for s in mod}
    assert by["core"].alpha == log_spaced_alphas(by["core"].shape[0], max_delay=30)
    assert by["h0"].alpha == log_spaced_alphas(by["h0"].shape[0], max_delay=30)
    assert by["h1"].alpha is None

    # Validation errors
    with pytest.raises(ValueError, match="clamped"):
        set_log_spaced_alphas(base, "obs")
    with pytest.raises(ValueError, match="cannot combine leaky_top_layers"):
        make_tpch_specs(obs_dim=8, num_hidden=2, leaky_top_layers=1, control_alpha=0.5)
    with pytest.raises(ValueError, match="cannot combine uniform alpha"):
        make_tpch_specs(obs_dim=8, num_hidden=2, alpha=0.5, hidden_alphas=(0.5, None))
    with pytest.raises(ValueError, match="leaky_top_layers"):
        make_tpch_specs(obs_dim=8, num_hidden=2, leaky_top_layers=4)
    with pytest.raises(ValueError, match="hidden_alphas"):
        make_tpch_specs(obs_dim=8, num_hidden=2, hidden_alphas=(0.5,))


def test_hierarchical_log_spaced_alphas_ramp_from_fast_bottom_to_slow_top():
    # fast_bottom_layers=1 -> h3 (+ obs) stay alpha=None; h2..core ramp alpha_min geometrically from 0.5 up to 1/30
    cfg = make_tpch_config(
        obs_dim=8, num_hidden=4, min_width=6,
        fast_bottom_layers=1, max_delay=30, max_delay_bottom=2,
    )
    assert cfg.trace_mode == "accumulate"
    assert cfg.spec("h3").alpha is None
    assert cfg.spec("obs").alpha is None

    leaky_order = ("core", "h0", "h1", "h2")
    layer_mins = [min(cfg.spec(n).alpha) for n in leaky_order]
    layer_maxs = [max(cfg.spec(n).alpha) for n in leaky_order]

    # Top layer (`core`) is most leaky (smallest alpha_min = 1/30); lowest leaky (`h2`) has alpha_min = 0.5
    assert layer_mins[0] == pytest.approx(1.0 / 30.0)
    assert layer_mins[-1] == pytest.approx(0.5)
    # Strictly increasing alpha_min moving top -> bottom (so maximum leakiness increases moving bottom -> top)
    assert all(layer_mins[i] < layer_mins[i + 1] for i in range(len(layer_mins) - 1))
    # Geometric spacing across layers
    ratios = [layer_mins[i + 1] / layer_mins[i] for i in range(len(layer_mins) - 1)]
    assert all(r == pytest.approx(ratios[0], rel=1e-6) for r in ratios)
    # Every leaky layer still spans up to alpha_max = 1.0 and matches its own width
    assert all(mx == pytest.approx(1.0) for mx in layer_maxs)
    assert all(len(cfg.spec(n).alpha) == cfg.spec(n).shape[0] for n in leaky_order)

    # Builds and runs traced forward/grad cleanly
    m = GraphModel(cfg, key=KEY)
    e = m.zero_eligibility_state()
    assert set(e.keys()) == set(leaky_order)

    # Direct transform on custom specs + validation errors
    base = make_tpch_specs(obs_dim=8, num_hidden=2, min_width=6)
    ramped = set_hierarchical_log_spaced_alphas(
        base, ("core", "h0", "h1"), max_delay_top=20, max_delay_bottom=2, fast_bottom_layers=1
    )
    by = {s.name: s for s in ramped}
    assert by["core"].alpha[0] == pytest.approx(0.05) and by["h0"].alpha[0] == pytest.approx(0.5) and by["h1"].alpha is None

    with pytest.raises(ValueError, match="cannot combine fast_bottom_layers"):
        make_tpch_specs(obs_dim=8, num_hidden=2, fast_bottom_layers=1, leaky_top_layers=1)
    with pytest.raises(ValueError, match="bounds must satisfy"):
        set_hierarchical_log_spaced_alphas(base, ("core", "h0"), alpha_min_top=0.8, alpha_min_bottom=0.2)
    with pytest.raises(ValueError, match="fast_bottom_layers"):
        set_hierarchical_log_spaced_alphas(base, ("core", "h0"), fast_bottom_layers=5)


def test_stage1_graph_config_and_checkpoint_round_trip(tmp_path):
    cfg = make_tpch_config(obs_dim=6, num_hidden=2, min_width=8, leaky_top_layers=1, max_delay=20, input_size=2)
    # JSON round-trip preserves exact equality and hash
    raw = json.loads(json.dumps(asdict(cfg)))
    assert isinstance(raw["node_specs"][0]["alpha"], list)
    cfg2 = GraphModelConfig(**raw)
    assert cfg2 == cfg and hash(cfg2) == hash(cfg)

    # Full ModelBase checkpoint round-trip
    m = GraphModel(cfg, key=jr.PRNGKey(13))
    ckpt = m.save_checkpoint(path=tmp_path / "stage1_graph")
    loaded = GraphModel.load_checkpoint(ckpt)
    assert loaded.model.config == cfg
    assert loaded.model.nodes["core"].alpha == cfg.spec("core").alpha
    assert loaded.model.nodes["h0"].alpha is None
    assert trees_close(loaded.model, m)


# =========================================================================== #
# 7. Stage 1 short-delay temporal credit-assignment benchmark
# =========================================================================== #

def test_stage1_short_delay_cue_recall_benchmark():
    """Validate the complete Stage 1 pipeline (hierarchical separation + fixed
    log-spaced per-unit alpha + accumulate mode) on an online delayed-cue
    association benchmark:
      - t = 0: cue x_0 = +1 (batch 0) or -1 (batch 1) is presented.
      - t = 1 .. D-1: silent delay (x_t = 0, target y_t = 0).
      - t = D: target y_D = +1 (batch 0) or -1 (batch 1) must be predicted
        purely from memory carried across the silent gap.
    """
    D = 6
    T = D + 1
    B = 2

    cfg = make_tpch_config(
        obs_dim=1,
        num_hidden=1,
        min_width=12,
        leaky_top_layers=1,      # core gets fixed log-spaced per-unit alpha; h stays fast (alpha=None)
        alpha_min=0.05,
        alpha_max=1.0,
        input_size=1,
        config_kwargs={"td_act_fn": "tanh"},
    )
    m = GraphModel(cfg, key=jr.PRNGKey(42))

    # Build the delayed-cue sequence: shape (T, B, 1)
    cues = jnp.array([1.0, -1.0])
    ctrl_seq = jnp.zeros((T, B, 1)).at[0, :, 0].set(cues)
    obs_seq = {"obs": jnp.zeros((T, B, 1)).at[D, :, 0].set(cues)}

    p_opt = optax.adam(5e-3)
    a_opt = optax.sgd(0.15)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))

    eval_run = make_eval_run(a_opt, n_infer_steps=10, run_length=T)
    train_run = make_train_run_traced(p_opt, a_opt, n_infer_steps=10, run_length=T)

    # Prior prediction at t=D before training
    _, y_before_0, _, _, _, _ = eval_run(m, obs_seq, control_inputs=ctrl_seq)
    err_initial = float(jnp.mean((y_before_0["obs"][D, :, 0] - cues) ** 2))

    # Train online across episodes (resetting states & traces at each episode start)
    last_elig = None
    for _ in range(150):
        m, opt_state, last_elig, *_ = train_run(m, opt_state, obs_seq, control_inputs=ctrl_seq)

    _, y_before_final, _, _, _, _ = eval_run(m, obs_seq, control_inputs=ctrl_seq)
    preds_at_D = y_before_final["obs"][D, :, 0]
    err_final = float(jnp.mean((preds_at_D - cues) ** 2))

    assert jnp.all(jnp.isfinite(preds_at_D))
    # Substantial reduction in delayed-target prior prediction error and correct cue sign separation
    assert err_final < 0.25 * err_initial
    assert float(preds_at_D[0]) > 0.3 and float(preds_at_D[1]) < -0.3

    # Multi-timescale signature: at t=D (after D silent steps), slowest unit's op_in trace
    # retains memory of the t=0 cue whereas fastest unit (alpha=1.0) has zero op_in trace.
    in_trace_b0 = last_elig["core"]["op_in.weight"][0]  # shape (12, 1)
    assert float(jnp.abs(in_trace_b0[0, 0])) > 1e-3
    assert float(jnp.abs(in_trace_b0[-1, 0])) < 1e-6
