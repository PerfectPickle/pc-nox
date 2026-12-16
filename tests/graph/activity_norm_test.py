"""Tests for Activity Normalisation (`nodes/activity_norm.py`) and its split
between GraphModel (statistic reduction) and Node (learnable affine gain).

Reference: Mohammadi & Ororbia (2026), Eq. (10):
    mu_{l+1} = phi(W_l @ RMSNorm(z_l)),  RMSNorm(z_l) = gamma * z_l / RMS(z_l)

Covers:
  1. `rms_normalise` & `Gain`: exact Eq. (10) math, scale-invariance, zero-input
     stability, 1-D dense vs 3-D conv (per-channel) broadcasting, learnability
  2. Registry (`ACTIVITY_NORM_REGISTRY`, `register_activity_norm`,
     `resolve_activity_norm`): custom norms with and without affine parameters
     (parameter-free `Identity` placeholder), error handling
  3. `combine_normed` & `GraphModel._inputs`: "joint" vs "per_source" modes on
     multi-parent / multi-child nodes, outer skip inputs ALWAYS "per_source"
  4. `activity_norm_inputs` scoping ("parents_curr", "children_curr", "own_prev",
     "parents_prev", "skip_parents_curr", "skip_children_curr")
  5. Per-node overrides (`NodeSpec.activity_norm`), Stage-1 & Stage-2 validation,
     and JSON round-trip (coercing `activity_norm_inputs` list -> tuple)
  6. Coverage across EVERY node type: PcnNode, PcnConvNode, TpchControlNode,
     TpchHiddenNode, TpchObservationNode, bidirectional InputNode, and AuxNode
  7. Training (Gain parameters update, energy drops) and checkpoint round-trip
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

from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec
from pc_nox.models.graph.builders import combine_normed
from pc_nox.models.graph.nodes.activity_norm import (
    ACTIVITY_NORM_REGISTRY,
    ActivityNorm,
    Gain,
    apply_affine,
    make_activity_norms,
    register_activity_norm,
    resolve_activity_norm,
    rms_normalise,
)
from pc_nox.models.graph.runners import make_train_step

KEY = jr.PRNGKey(0)


def allclose(a, b, rtol=1e-5, atol=1e-6):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


# =========================================================================== #
# 1. Statistic (rms_normalise) & Affine (Gain)
# =========================================================================== #

def test_rms_normalise_formula_scale_invariance_and_zero_safety():
    # Dense 1-D
    x = jnp.array([3.0, -4.0, 0.0, 5.0])
    y = rms_normalise(x, eps=1e-5)
    expected = x / jnp.sqrt(jnp.mean(x ** 2) + 1e-5)
    assert allclose(y, expected)
    # Resulting RMS is ~1
    assert np.isclose(float(jnp.sqrt(jnp.mean(y ** 2))), 1.0, atol=1e-4)

    # Scale invariance: scaling input by large positive constant leaves direction unchanged
    y_scaled = rms_normalise(100.0 * x, eps=1e-5)
    assert allclose(y_scaled, y, rtol=1e-4, atol=1e-4)

    # 3-D conv tensor: reduction is over ALL units (C, H, W)
    c = jr.normal(KEY, (3, 4, 4))
    cy = rms_normalise(c)
    assert cy.shape == (3, 4, 4)
    assert allclose(cy, c / jnp.sqrt(jnp.mean(c ** 2) + 1e-5))

    # All-zeros input produces zeros (no NaN / inf)
    z = jnp.zeros((6,))
    zy = rms_normalise(z)
    assert jnp.all(zy == 0.0) and jnp.all(jnp.isfinite(zy))


def test_gain_initialises_to_ones_and_broadcasts_for_dense_and_conv():
    # Dense: one gain per unit
    gd = Gain((5,))
    assert gd.gain.shape == (5,) and jnp.all(gd.gain == 1.0)
    xd = jr.normal(KEY, (5,))
    assert jnp.array_equal(gd(xd), xd)
    gd2 = eqx.tree_at(lambda g: g.gain, gd, jnp.arange(1.0, 6.0))
    assert allclose(gd2(xd), jnp.arange(1.0, 6.0) * xd)

    # Conv: one gain per channel, broadcast across H and W
    gc = Gain((3, 4, 5))
    assert gc.gain.shape == (3,) and jnp.all(gc.gain == 1.0)
    xc = jr.normal(KEY, (3, 4, 5))
    assert jnp.array_equal(gc(xc), xc)
    scales = jnp.array([2.0, 0.5, -1.0])
    gc2 = eqx.tree_at(lambda g: g.gain, gc, scales)
    assert allclose(gc2(xc), scales[:, None, None] * xc)


# =========================================================================== #
# 2. Registry & make_activity_norms
# =========================================================================== #

def test_resolve_and_register_activity_norm_with_and_without_affine(monkeypatch):
    assert resolve_activity_norm("none") is None
    assert resolve_activity_norm("rms") is ACTIVITY_NORM_REGISTRY["rms"]
    with pytest.raises(KeyError, match="not registered"):
        resolve_activity_norm("no_such_norm")

    # Reserved / duplicate names rejected
    with pytest.raises(ValueError, match="already registered"):
        register_activity_norm("rms", ActivityNorm(stat=rms_normalise))
    with pytest.raises(ValueError, match="already registered"):
        register_activity_norm("none", ActivityNorm(stat=rms_normalise))

    # Parameter-free custom norm (affine=None) registers cleanly and uses Identity placeholder
    monkeypatch.setitem(ACTIVITY_NORM_REGISTRY, "test_unit_l2",
                        ActivityNorm(stat=lambda x: x / (jnp.linalg.norm(x) + 1e-6), affine=None))
    norms = make_activity_norms("test_unit_l2", ("parents_curr",), {"parents_curr": (4,), "children_curr": (3,)})
    assert list(norms) == ["parents_curr"]
    assert isinstance(norms["parents_curr"], eqx.nn.Identity)
    assert jax.tree_util.tree_leaves(eqx.filter(norms, eqx.is_array)) == []
    x = jnp.array([3.0, 4.0, 0.0, 0.0])
    assert jnp.array_equal(apply_affine(norms, "parents_curr", x), x)

    # Works end-to-end inside GraphModel
    cfg = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 3, parents=("x",)),
    ), activity_norm="test_unit_l2")
    m = GraphModel(cfg, key=KEY)
    assert m.nodes["h"].normed_inputs == ("parents_curr",)
    out = m.predict({}, {"h": jnp.zeros(3)}, None, {"x": x})[0]["h"]
    expected = jnp.tanh(m.nodes["h"].op_td(x / (jnp.linalg.norm(x) + 1e-6)))
    assert allclose(out.predictions["td"], expected)


# =========================================================================== #
# 3. combine_normed: "joint" vs "per_source", and outer-skip per_source rule
# =========================================================================== #

def test_combine_normed_joint_vs_per_source_on_mismatched_parent_scales():
    # Two parents with very different scales: a ~ 1, b ~ 100
    a = jnp.array([1.0, -1.0, 1.0])
    b = jnp.array([100.0, -100.0, 100.0])

    # "joint": RMS over [a; b] is ~70.7 -> a shrinks to ~0.014, b becomes ~1.414
    joint = combine_normed([a, b], "flat", rms_normalise, mode="joint")
    assert allclose(joint, rms_normalise(jnp.concatenate([a, b])))
    assert float(jnp.max(jnp.abs(joint[:3]))) < 0.05

    # "per_source": each parent normalised independently -> both have RMS ~ 1
    per_src = combine_normed([a, b], "flat", rms_normalise, mode="per_source")
    assert allclose(per_src, jnp.concatenate([rms_normalise(a), rms_normalise(b)]))
    assert allclose(per_src[:3], per_src[3:], rtol=1e-4, atol=1e-4)

    # Spatial (conv) layout: per_source normalises each (C, H, W) tensor before channel-concat
    ca = jnp.ones((2, 4, 4))
    cb = jnp.full((3, 4, 4), 50.0)
    sp_per = combine_normed([ca, cb], "spatial", rms_normalise, mode="per_source")
    assert sp_per.shape == (5, 4, 4)
    assert allclose(sp_per[:2], rms_normalise(ca)) and allclose(sp_per[2:], rms_normalise(cb))


def test_graph_model_joint_vs_per_source_and_outer_skips_always_per_source():
    specs = (
        NodeSpec("a", "input", (3,), clamped=True),
        NodeSpec("b", "input", (3,), clamped=True),
        NodeSpec("s1", "input", (2,), clamped=True),
        NodeSpec("s2", "input", (2,), clamped=True),
        NodeSpec("h", "pcn", 4, parents=("a", "b"), skip_parents=("s1", "s2")),
    )
    cfg_joint = GraphModelConfig(
        node_specs=specs,
        activity_norm="rms",
        activity_norm_inputs=("parents_curr", "skip_parents_curr"),
        activity_norm_mode="joint",
    )
    cfg_per = GraphModelConfig(
        node_specs=specs,
        activity_norm="rms",
        activity_norm_inputs=("parents_curr", "skip_parents_curr"),
        activity_norm_mode="per_source",
    )
    m_joint, m_per = GraphModel(cfg_joint, key=KEY), GraphModel(cfg_per, key=KEY)

    curr = {
        "a": jnp.array([1.0, -1.0, 2.0]),
        "b": jnp.array([100.0, -100.0, 200.0]),
        "s1": jnp.array([1.0, -2.0]),
        "s2": jnp.array([50.0, -100.0]),
        "h": jnp.zeros(4),
    }
    inp_joint = m_joint._inputs(cfg_joint.spec("h"), m_joint.nodes["h"], {}, curr, None)
    inp_per = m_per._inputs(cfg_per.spec("h"), m_per.nodes["h"], {}, curr, None)

    # parents_curr follows activity_norm_mode
    assert allclose(inp_joint.parents_curr, rms_normalise(jnp.concatenate([curr["a"], curr["b"]])))
    assert allclose(inp_per.parents_curr, jnp.concatenate([rms_normalise(curr["a"]), rms_normalise(curr["b"])]))
    assert not allclose(inp_joint.parents_curr, inp_per.parents_curr)

    # skip_parents_curr is ALWAYS per_source even when activity_norm_mode="joint"!
    expected_skip = jnp.concatenate([rms_normalise(curr["s1"]), rms_normalise(curr["s2"])])
    assert allclose(inp_joint.skip_parents_curr, expected_skip)
    assert allclose(inp_per.skip_parents_curr, expected_skip)


# =========================================================================== #
# 4. Paper Eq. (10) exact prediction match across EVERY node type & scope
# =========================================================================== #

def test_pcn_node_matches_paper_eq10_and_learns_gain():
    cfg = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (6,), clamped=True, release=True, bu_act_fn="identity"),
        NodeSpec("h", "pcn", 5, parents=("x",)),
        NodeSpec("y", "pcn", 4, parents=("h",), clamped=True, release=True, td_act_fn="identity"),
    ), bidirectional=True, activity_norm="rms")
    m = GraphModel(cfg, key=KEY)

    # Set non-trivial gains to verify affine * stat ordering: op(gamma * rms_norm(z))
    g_td = jnp.linspace(0.5, 2.0, 6)
    g_bu = jnp.linspace(0.7, 1.5, 4)
    m = eqx.tree_at(lambda mod: mod.nodes["h"].activity_norms["parents_curr"].gain, m, g_td)
    m = eqx.tree_at(lambda mod: mod.nodes["h"].activity_norms["children_curr"].gain, m, g_bu)

    x = jr.normal(jr.PRNGKey(1), (6,)) * 10.0
    h = jr.normal(jr.PRNGKey(2), (5,))
    y = jr.normal(jr.PRNGKey(3), (4,)) * 0.1
    preds, _ = m.predict({}, {"h": h}, None, {"x": x, "y": y})

    assert allclose(preds["h"].predictions["td"], jnp.tanh(m.nodes["h"].op_td(g_td * rms_normalise(x))))
    assert allclose(preds["h"].predictions["bu"], jnp.tanh(m.nodes["h"].op_bu(g_bu * rms_normalise(y))))
    # Bidirectional dense data root x also has children_curr normalised!
    assert "children_curr" in m.nodes["x"].normed_inputs
    assert allclose(preds["x"].predictions["bu"], m.nodes["x"].op_bu(rms_normalise(h)))


def test_conv_node_rms_norm_matches_eq10_with_per_channel_gain():
    cfg = GraphModelConfig(node_specs=(
        NodeSpec("img", "input", (2, 8, 8), clamped=True),
        NodeSpec("c1", "pcn_conv", (4, 4, 4), parents=("img",)),
    ), activity_norm="rms")
    m = GraphModel(cfg, key=KEY)
    assert m.nodes["c1"].activity_norms["parents_curr"].gain.shape == (2,)

    scales = jnp.array([1.5, 0.5])
    m = eqx.tree_at(lambda mod: mod.nodes["c1"].activity_norms["parents_curr"].gain, m, scales)
    img = jr.normal(jr.PRNGKey(2), (2, 8, 8)) * 5.0
    preds, _ = m.predict({}, {"c1": jnp.zeros((4, 4, 4))}, None, {"img": img})
    expected = jnp.tanh(m.nodes["c1"].op_td(scales[:, None, None] * rms_normalise(img)))
    assert allclose(preds["c1"].predictions["td"], expected)


def test_tpch_nodes_normalise_all_configured_inputs():
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 5),
            NodeSpec("h", "tpch_hidden", 4, parents=("core",)),
            NodeSpec("obs", "tpch_obs", 3, parents=("h",), clamped=True),
        ),
        bidirectional=True,
        activity_norm="rms",
        activity_norm_inputs=("own_prev", "parents_prev", "parents_curr", "children_curr"),
    )
    m = GraphModel(cfg, key=KEY)
    assert set(m.nodes["core"].normed_inputs) == {"own_prev", "children_curr"}
    assert set(m.nodes["h"].normed_inputs) == {"own_prev", "parents_prev", "parents_curr", "children_curr"}
    assert set(m.nodes["obs"].normed_inputs) == {"parents_curr"}

    prev = {"core": jr.normal(jr.PRNGKey(1), (5,)) * 4.0, "h": jr.normal(jr.PRNGKey(2), (4,)) * 0.2}
    curr = {"core": jr.normal(jr.PRNGKey(3), (5,)) * 7.0, "h": jr.normal(jr.PRNGKey(4), (4,)) * 3.0}
    obs = {"obs": jr.normal(jr.PRNGKey(5), (3,)) * 9.0}
    preds, y_hat = m.predict(prev, curr, None, obs)

    # Check exact formulas (gains are all 1 at init)
    c_node, h_node, o_node = m.nodes["core"], m.nodes["h"], m.nodes["obs"]
    assert allclose(preds["core"].predictions["td"], jnp.tanh(c_node.op_rec(rms_normalise(prev["core"]))))
    assert allclose(preds["core"].predictions["bu"], jnp.tanh(c_node.op_bu(rms_normalise(curr["h"]))))
    pre_h = (h_node.op_rec(rms_normalise(prev["h"]))
             + h_node.op_parents_prev(rms_normalise(prev["core"]))
             + h_node.op_parents_curr(rms_normalise(curr["core"])))
    assert allclose(preds["h"].predictions["td"], jnp.tanh(pre_h))
    assert allclose(preds["h"].predictions["bu"], jnp.tanh(h_node.op_bu(rms_normalise(obs["obs"]))))
    assert allclose(y_hat["obs"], o_node.op_parents_curr(rms_normalise(curr["h"])))


def test_per_node_override_and_opt_out():
    cfg = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h0", "pcn", 4, parents=("x",)),                         # inherits "rms"
        NodeSpec("h1", "pcn", 4, parents=("h0",), activity_norm="none"),  # explicitly opts out
    ), activity_norm="rms")
    m = GraphModel(cfg, key=KEY)
    assert m.nodes["h0"].normed_inputs == ("parents_curr",)
    assert m.nodes["h1"].normed_inputs == ()

    # Reverse: model is "none", one node opts in to "rms"
    cfg2 = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h0", "pcn", 4, parents=("x",), activity_norm="rms"),
        NodeSpec("h1", "pcn", 4, parents=("h0",)),
    ), activity_norm="none")
    m2 = GraphModel(cfg2, key=KEY)
    assert m2.nodes["h0"].normed_inputs == ("parents_curr",)
    assert m2.nodes["h1"].normed_inputs == ()


# =========================================================================== #
# 5. Stage-1 & Stage-2 validation + JSON round-trip
# =========================================================================== #

@pytest.mark.parametrize("kwargs, match", [
    (dict(activity_norm_inputs=("parent_curr",)), "activity_norm_inputs"),
    (dict(activity_norm_mode="averaged"), "activity_norm_mode"),
])
def test_invalid_activity_norm_config_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GraphModelConfig(node_specs=(NodeSpec("a", "pcn", 4),), **kwargs)


def test_stage2_rejects_explicit_activity_norm_on_node_with_no_normalisable_inputs():
    # Plain InputNode has no projections -> explicit activity_norm="rms" must fail Stage-2 validation
    cfg_inp = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True, activity_norm="rms"),
        NodeSpec("h", "pcn", 4, parents=("x",)),
    ))
    with pytest.raises(ValueError, match="no normalisable inputs in scope"):
        GraphModel(cfg_inp, key=KEY)

    # AuxNode never normalises -> explicit activity_norm="rms" must fail Stage-2 validation
    cfg_aux = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("ax", "aux", 4, skip_parents=("x",), activity_norm="rms"),
    ))
    with pytest.raises(ValueError, match="no normalisable inputs in scope"):
        GraphModel(cfg_aux, key=KEY)

    # Root PcnNode has only a prior, no parents -> explicit activity_norm="rms" fails
    cfg_root = GraphModelConfig(node_specs=(NodeSpec("r", "pcn", 4, activity_norm="rms"),))
    with pytest.raises(ValueError, match="no normalisable inputs in scope"):
        GraphModel(cfg_root, key=KEY)

    # Model-wide activity_norm="rms" (spec.activity_norm is None) MUST NOT fail on InputNode / AuxNode
    cfg_ok = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 4, parents=("x",)),
        NodeSpec("ax", "aux", 4, skip_parents=("x",)),
    ), activity_norm="rms")
    m = GraphModel(cfg_ok, key=KEY)
    assert m.nodes["x"].normed_inputs == () and m.nodes["ax"].normed_inputs == ()
    assert m.nodes["h"].normed_inputs == ("parents_curr",)


def test_activity_norm_config_json_round_trip_and_gain_training_checkpoint(tmp_path):
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("x", "input", (6,), clamped=True),
            NodeSpec("h0", "pcn", 5, parents=("x",)),
            NodeSpec("y", "pcn", 3, parents=("h0",), clamped=True, energy="ce", td_act_fn="identity"),
        ),
        activity_norm="rms",
        activity_norm_inputs=("parents_curr", "children_curr"),
        activity_norm_mode="per_source",
    )
    # JSON round-trip coerces activity_norm_inputs back to tuple so config stays hashable
    reloaded_cfg = GraphModelConfig(**json.loads(json.dumps(asdict(cfg))))
    assert reloaded_cfg == cfg and isinstance(reloaded_cfg.activity_norm_inputs, tuple)
    assert hash(reloaded_cfg) == hash(cfg)

    # Train: Gain parameters actually update and energy falls
    m0 = GraphModel(cfg, key=KEY)
    m = m0
    p_opt, a_opt = optax.adam(1e-2), optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))
    train = make_train_step(p_opt, a_opt, n_infer_steps=8)
    obs = {"x": jr.normal(jr.PRNGKey(1), (4, 6)), "y": jax.nn.one_hot(jnp.arange(4) % 3, 3)}
    e_first = None
    for _ in range(10):
        m, opt_state, _, _, _, _, e_after, _ = train(m, opt_state, obs)
        e_first = e_first if e_first is not None else float(jnp.mean(e_after))
    assert float(jnp.mean(e_after)) < e_first
    assert not jnp.array_equal(m.nodes["h0"].activity_norms["parents_curr"].gain,
                               m0.nodes["h0"].activity_norms["parents_curr"].gain)

    # Checkpoint round-trip preserves learned gains
    path = m.save_checkpoint(path=tmp_path / "norm_ckpt")
    loaded = GraphModel.load_checkpoint(path).model
    assert jnp.array_equal(m.nodes["h0"].activity_norms["parents_curr"].gain,
                           loaded.nodes["h0"].activity_norms["parents_curr"].gain)
