"""Tests for tPC-H graph nodes (`nodes/tpch.py`), bidirectional tPC-H graphs,
separate `td_act_fn`/`bu_act_fn`, `ACT_FN_REGISTRY` activations, and
`runners.py`'s `before_init_dir` option.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.core.activations import ACT_FN_REGISTRY
from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec
from pc_nox.models.graph.nodes.base import NodeInputs
from pc_nox.models.graph.nodes.tpch import (
    TpchControlNode,
    TpchHiddenNode,
    TpchObservationNode,
)
from pc_nox.models.graph.runners import (
    make_eval_run,
    make_eval_step,
    make_train_run,
    make_train_step,
    zero_states,
)

KEY = jr.PRNGKey(0)


def allclose(a, b, rtol=1e-5, atol=1e-6):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


# =========================================================================== #
# 1. TpchControlNode, TpchHiddenNode, TpchObservationNode unit tests
# =========================================================================== #

def test_tpch_control_node_bidirectional_leaky_and_validation():
    node = TpchControlNode(
        own_size=5, child_size=4, input_size=3,
        td_act_fn=jnp.tanh, bu_act_fn=jax.nn.relu,
        bidirectional=True, alpha=0.4, key=KEY,
    )
    assert node.state_shape == (5,)
    assert node.prediction_keys == ("td", "bu")
    assert node.needs_own_prev and not node.needs_parents_curr
    assert node.needs_control_input and node.needs_children
    assert node.supports_bottom_up and node.provides_pre_activations

    z_prev = jr.normal(jr.PRNGKey(1), (5,))
    ctrl = jr.normal(jr.PRNGKey(2), (3,))
    child = jr.normal(jr.PRNGKey(3), (4,))
    out = node.predict(NodeInputs(own_prev=z_prev, control_input=ctrl, children_curr=child))

    pre_td = node.op_rec(z_prev) + node.op_in(ctrl)
    pre_bu = node.op_bu(child)
    assert allclose(out.pre_activations["td"], pre_td)
    assert allclose(out.predictions["td"], 0.6 * z_prev + 0.4 * jnp.tanh(pre_td))
    assert allclose(out.pre_activations["bu"], pre_bu)
    assert allclose(out.predictions["bu"], jax.nn.relu(pre_bu))

    entries = {e.name: e for e in node.weight_entries()}
    assert set(entries) == {"op_rec.weight", "op_in.weight", "op_bu.weight"}
    assert entries["op_rec.weight"].tag == "rec"
    assert entries["op_in.weight"].tag == "ff" and entries["op_bu.weight"].tag == "ff"

    with pytest.raises(ValueError, match="own_size"):
        TpchControlNode(own_size=0, key=KEY)
    with pytest.raises(ValueError, match="child_size"):
        TpchControlNode(own_size=4, bidirectional=True, key=KEY)
    with pytest.raises(ValueError, match="bidirectional=True"):
        TpchControlNode(own_size=4, skip_shape_bu=(4,), bidirectional=False, key=KEY)


def test_tpch_hidden_node_bidirectional_leaky_and_validation():
    node = TpchHiddenNode(
        own_size=4, parent_size=6, child_size=3,
        td_act_fn=jax.nn.gelu, bu_act_fn=jax.nn.silu,
        bidirectional=True, alpha=0.5, key=KEY,
    )
    assert node.state_shape == (4,) and node.prediction_keys == ("td", "bu")
    assert node.needs_own_prev and node.needs_parents_prev and node.needs_parents_curr and node.needs_children
    assert node.supports_bottom_up and node.provides_pre_activations

    zp = jr.normal(jr.PRNGKey(1), (4,))
    pp = jr.normal(jr.PRNGKey(2), (6,))
    pc = jr.normal(jr.PRNGKey(3), (6,))
    cc = jr.normal(jr.PRNGKey(4), (3,))
    out = node.predict(NodeInputs(own_prev=zp, parents_prev=pp, parents_curr=pc, children_curr=cc))

    pre_td = node.op_rec(zp) + node.op_parents_prev(pp) + node.op_parents_curr(pc)
    assert allclose(out.pre_activations["td"], pre_td)
    assert allclose(out.predictions["td"], 0.5 * zp + 0.5 * jax.nn.gelu(pre_td))
    assert allclose(out.predictions["bu"], jax.nn.silu(node.op_bu(cc)))

    entries = {e.name: e for e in node.weight_entries()}
    assert set(entries) == {"op_rec.weight", "op_parents_prev.weight", "op_parents_curr.weight", "op_bu.weight"}
    assert entries["op_rec.weight"].tag == "rec"
    assert all(entries[k].tag == "ff" for k in ("op_parents_prev.weight", "op_parents_curr.weight", "op_bu.weight"))

    with pytest.raises(ValueError, match="parent_size"):
        TpchHiddenNode(own_size=4, parent_size=0, key=KEY)
    with pytest.raises(ValueError, match="own_size"):
        TpchHiddenNode(own_size=0, parent_size=4, key=KEY)
    with pytest.raises(ValueError, match="child_size"):
        TpchHiddenNode(own_size=4, parent_size=4, bidirectional=True, key=KEY)


def test_tpch_observation_node_validation():
    node = TpchObservationNode(obs_size=3, parent_size=5, key=KEY)
    assert node.state_shape == (3,) and node.prediction_keys == ("td",)
    assert not node.supports_bottom_up and node.provides_pre_activations
    x = jr.normal(KEY, (5,))
    out = node.predict(NodeInputs(parents_curr=x))
    assert allclose(out.predictions["td"], node.op_parents_curr(x))
    assert jnp.array_equal(out.predictions["td"], out.pre_activations["td"])

    with pytest.raises(ValueError, match="parent_size"):
        TpchObservationNode(obs_size=3, parent_size=0, key=KEY)
    with pytest.raises(ValueError, match="obs_size"):
        TpchObservationNode(obs_size=0, parent_size=3, key=KEY)


# =========================================================================== #
# 2. Bidirectional tPC-H GraphModel: energy, sweeps, settling, learning
# =========================================================================== #

def bi_tpch_config(**kw):
    return GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 6, alpha=0.5),
            NodeSpec("h0", "tpch_hidden", 5, parents=("core",), alpha=0.5),
            NodeSpec("obs", "tpch_obs", 4, parents=("h0",), clamped=True),
        ),
        bidirectional=True,
        td_precision=1.0,
        bu_precision=0.25,
        **kw,
    )


def test_bidirectional_tpch_graph_energy_sweeps_and_training():
    cfg = bi_tpch_config()
    # core and h0 get bidirectional=True; leaf obs has no children -> bidirectional=False
    assert [s.bidirectional for s in cfg.node_specs] == [True, True, False]
    m = GraphModel(cfg, key=KEY)
    prev = {"core": jr.normal(jr.PRNGKey(1), (6,)), "h0": jr.normal(jr.PRNGKey(2), (5,))}
    obs = {"obs": jr.normal(jr.PRNGKey(3), (4,))}

    # td sweep vs bu sweep start at different states (td uses prev; bu uses obs)
    s_td = m.init_activities(prev, None, obs, direction="td")
    s_bu = m.init_activities(prev, None, obs, direction="bu")
    assert allclose(s_bu["h0"], jnp.tanh(m.nodes["h0"].op_bu(obs["obs"])))
    assert allclose(s_bu["core"], jnp.tanh(m.nodes["core"].op_bu(s_bu["h0"])))
    assert not allclose(s_td["h0"], s_bu["h0"])

    # Exact energy check (td_precision=1.0, bu_precision=0.25)
    preds, _ = m.predict(prev, s_td, None, obs)
    sq = lambda a, b: 0.5 * jnp.sum((a - b) ** 2)
    expected_e = (
        sq(s_td["core"], preds["core"].predictions["td"]) + 0.25 * sq(s_td["core"], preds["core"].predictions["bu"])
        + sq(s_td["h0"], preds["h0"].predictions["td"]) + 0.25 * sq(s_td["h0"], preds["h0"].predictions["bu"])
        + sq(obs["obs"], preds["obs"].predictions["td"])
    )
    assert allclose(m.energy_fn(prev, s_td, obs), expected_e)

    # Settling reduces energy and param_grad updates both td and bu weights
    e0 = m.energy_fn(prev, s_td, obs)
    settled = m.settle_scan(optax.sgd(0.05), prev, obs, n_steps=20)
    assert m.energy_fn(prev, settled, obs) < e0
    grads = m.param_grad(prev, settled, obs)
    assert jnp.any(grads.nodes["core"].op_bu.weight != 0)
    assert jnp.any(grads.nodes["h0"].op_bu.weight != 0)

    # Multi-step temporal training run reduces energy
    T, B = 5, 2
    t = jnp.arange(T)[:, None, None]
    seq = {"obs": jnp.sin(0.4 * t + jnp.arange(4)[None, None, :]) * jnp.ones((T, B, 4))}
    p_opt, a_opt = optax.adam(1e-2), optax.sgd(0.05)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))
    run = make_train_run(p_opt, a_opt, n_infer_steps=6, run_length=T)
    e_first = None
    for _ in range(12):
        m, opt_state, _, _, _, _, ea, _ = run(m, opt_state, seq)
        e_first = e_first if e_first is not None else float(jnp.mean(ea))
    assert float(jnp.mean(ea)) < e_first


# =========================================================================== #
# 3. Separate td_act_fn / bu_act_fn and ALL ACT_FN_REGISTRY activations
# =========================================================================== #

@pytest.mark.parametrize("act_name", sorted(ACT_FN_REGISTRY))
def test_every_registered_activation_works_in_td_and_bu_paths(act_name):
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("x", "input", (5,), clamped=True),
            NodeSpec("h", "pcn", 4, parents=("x",)),
            NodeSpec("y", "pcn", 3, parents=("h",), clamped=True, td_act_fn="identity"),
        ),
        bidirectional=True,
        td_act_fn=act_name,
        bu_act_fn=act_name,
    )
    m = GraphModel(cfg, key=KEY)
    obs = {"x": jr.normal(jr.PRNGKey(1), (5,)), "y": jr.normal(jr.PRNGKey(2), (3,))}
    states = m.settle_scan(optax.sgd(0.05), {}, obs, n_steps=4)
    preds, _ = m.predict({}, states, None, obs)
    fn = ACT_FN_REGISTRY[act_name]
    assert allclose(preds["h"].predictions["td"], fn(preds["h"].pre_activations["td"]))
    assert allclose(preds["h"].predictions["bu"], fn(preds["h"].pre_activations["bu"]))
    grads = m.param_grad({}, states, obs)
    assert all(jnp.all(jnp.isfinite(l)) for l in jax.tree_util.tree_leaves(grads))


def test_distinct_td_and_bu_activations_with_per_node_override():
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("x", "input", (5,), clamped=True),
            NodeSpec("h0", "pcn", 4, parents=("x",)),                               # inherits td=silu, bu=elu
            NodeSpec("h1", "pcn", 4, parents=("h0",), td_act_fn="gelu", bu_act_fn="leaky"),
            NodeSpec("y", "pcn", 3, parents=("h1",), clamped=True, td_act_fn="identity"),
        ),
        bidirectional=True,
        td_act_fn="silu",
        bu_act_fn="elu",
    )
    m = GraphModel(cfg, key=KEY)
    obs = {"x": jr.normal(KEY, (5,)), "y": jr.normal(jr.PRNGKey(1), (3,))}
    st = {"h0": jr.normal(jr.PRNGKey(2), (4,)), "h1": jr.normal(jr.PRNGKey(3), (4,))}
    preds, _ = m.predict({}, st, None, obs)
    assert allclose(preds["h0"].predictions["td"], jax.nn.silu(preds["h0"].pre_activations["td"]))
    assert allclose(preds["h0"].predictions["bu"], jax.nn.elu(preds["h0"].pre_activations["bu"]))
    assert allclose(preds["h1"].predictions["td"], jax.nn.gelu(preds["h1"].pre_activations["td"]))
    assert allclose(preds["h1"].predictions["bu"], jax.nn.leaky_relu(preds["h1"].pre_activations["bu"]))


# =========================================================================== #
# 4. runners.py: before_init_dir vs init_direction
# =========================================================================== #

def test_runners_before_init_dir_decouples_y_hat_before_from_settling_init():
    """In a bidirectional temporal model, `init_direction='bu'` settles from the
    bottom-up init, while `before_init_dir='td'` reports purely generative
    (prior) `y_hat_before` and `energy_before`."""
    cfg = bi_tpch_config()
    m = GraphModel(cfg, key=KEY)
    prev = zero_states(m, batch_size=2)
    obs = {"obs": jr.normal(jr.PRNGKey(4), (2, 4))}

    ev = make_eval_step(optax.sgd(0.05), n_infer_steps=5)
    # 1. Both "bu"
    st_bu, yb_bu, ya_bu, eb_bu, ea_bu, _ = ev(m, obs, states_prev=prev, init_direction="bu")
    # 2. Settle from "bu", but report before-metrics from "td"
    st_mix, yb_mix, ya_mix, eb_mix, ea_mix, _ = ev(
        m, obs, states_prev=prev, init_direction="bu", before_init_dir="td"
    )
    # 3. Pure "td" reference for before-metrics
    _, yb_td, _, eb_td, _, _ = ev(m, obs, states_prev=prev, init_direction="td")

    # Settled states and after-metrics match the "bu" settle identically
    assert all(allclose(st_mix[k], st_bu[k]) for k in st_bu)
    assert allclose(ya_mix["obs"], ya_bu["obs"])
    assert allclose(ea_mix, ea_bu)

    # Before-metrics match the "td" init (NOT the "bu" init)
    assert allclose(yb_mix["obs"], yb_td["obs"])
    assert allclose(eb_mix, eb_td)
    assert not allclose(yb_mix["obs"], yb_bu["obs"])

    # Also works in make_eval_run
    seq = {"obs": jr.normal(jr.PRNGKey(5), (3, 2, 4))}
    run_ev = make_eval_run(optax.sgd(0.05), n_infer_steps=3, run_length=3)
    _, yb_r, _, _, _, _ = run_ev(m, seq, init_direction="bu", before_init_dir="td")
    assert yb_r["obs"].shape == (3, 2, 4)
