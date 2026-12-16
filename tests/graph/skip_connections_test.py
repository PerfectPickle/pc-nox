"""Tests for Skip Connections (nodes/skip.py) and Auxiliary Nodes (nodes/aux.py)
across every GraphModel node type.

Reference: Qi et al., "Towards the Training of Deeper Predictive Coding Neural
Networks" (2025), Sec. 4.2 & Fig. 4 (Auxiliary Skip Neurons for temporal
synchronisation of error propagation across residual blocks).

Covers:
  1. `nodes/skip.py`: all modes ("auto", "identity", "gain", "linear", "pad",
     "random"), dense/conv/mixed shapes, odd spatial grids (7->4, 4->7, 15->8),
     asymmetric H/W factors, non-leaf invariance of pad/random, validation errors
  2. `nodes/aux.py` (`AuxNode`) and `_build_aux`: "td" (via_skip=True/False)
     and "bu" pathways, identity & pre-activation semantics, validation
  3. Config & validation: `skip_parents`/`skip_children`, level resolution for
     both td and bu aux chains, `config.children()` isolation (no self-copy
     loop in bidirectional models), Stage-2 pairing checks, JSON round-trip
  4. Outer skip connections on EVERY node type: PcnNode, PcnConvNode,
     TpchControlNode, TpchHiddenNode (incl. leaky alpha unit-gain check),
     TpchObservationNode, and bidirectional InputNode
  5. Scientific paper verification (Qi et al. Fig. 4): exact hop-by-hop error
     arrival synchronisation for top-down and bottom-up aux chains vs early
     arrival with direct skips
  6. Initialisation sweeps ("td"/"bu"), inner skips, Meta-PCN compatibility,
     checkpoint round-trip (incl. frozen random skips), and end-to-end training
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
from pc_nox.models.graph.energies import ENERGY_REGISTRY
from pc_nox.models.graph.nodes.activity_norm import Gain
from pc_nox.models.graph.nodes.aux import AuxNode
from pc_nox.models.graph.nodes.base import NodeBase, NodeInputs, NodePrediction
from pc_nox.models.graph.nodes.conv import PcnConvNode
from pc_nox.models.graph.nodes.pcn import PcnNode
from pc_nox.models.graph.nodes.skip import (
    PadTruncateSkip,
    RandomProjectionSkip,
    apply_skip,
    make_skip_op,
)
from pc_nox.models.graph.nodes.tpch import (
    TpchControlNode,
    TpchHiddenNode,
    TpchObservationNode,
)
from pc_nox.models.graph.runners import make_train_step
from pc_nox.models.graph.validation import validate_pairings
from pc_nox.utils.node_specs import add_skips, make_pcn_classifier_specs

KEY = jr.PRNGKey(0)


def allclose(a, b, rtol=1e-5, atol=1e-6):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


# =========================================================================== #
# 1. nodes/skip.py: skip modes, shapes, resampling, parameter-free guarantees
# =========================================================================== #

def test_skip_mode_auto_and_identity():
    x = jr.normal(KEY, (6,))
    assert make_skip_op((6,), (6,), KEY, mode="auto") is None
    assert make_skip_op((6,), (6,), KEY, mode="identity") is None
    assert jnp.array_equal(apply_skip(None, x, (6,)), x)

    # Auto falls back to linear when shapes differ
    op = make_skip_op((6,), (10,), KEY, mode="auto")
    assert isinstance(op, eqx.nn.Linear) and op.bias is None
    assert apply_skip(op, x, (10,)).shape == (10,)

    # Identity rejects mismatched shapes
    with pytest.raises(ValueError, match="cannot change shape"):
        make_skip_op((6,), (10,), KEY, mode="identity")


def test_skip_mode_gain_starts_as_identity_and_is_learnable():
    # Dense: per-unit gain
    op_d = make_skip_op((5,), (5,), KEY, mode="gain")
    assert isinstance(op_d, Gain) and op_d.gain.shape == (5,)
    x_d = jr.normal(KEY, (5,))
    assert jnp.array_equal(apply_skip(op_d, x_d, (5,)), x_d)
    g_d = eqx.filter_grad(lambda o: jnp.sum(apply_skip(o, x_d, (5,)) ** 2))(op_d)
    assert jnp.all(g_d.gain != 0)

    # Conv: per-channel gain shared across H, W
    op_c = make_skip_op((3, 4, 4), (3, 4, 4), KEY, mode="gain")
    assert isinstance(op_c, Gain) and op_c.gain.shape == (3,)
    x_c = jr.normal(KEY, (3, 4, 4))
    assert jnp.array_equal(apply_skip(op_c, x_c, (3, 4, 4)), x_c)

    with pytest.raises(ValueError, match="cannot change shape"):
        make_skip_op((3, 4, 4), (4, 4, 4), KEY, mode="gain")


@pytest.mark.parametrize("in_shape, out_shape, expected_cls", [
    ((6,), (10,), eqx.nn.Linear),
    ((10,), (6,), eqx.nn.Linear),
    ((2, 4, 4), (10,), eqx.nn.Linear),
    ((10,), (2, 4, 4), eqx.nn.Linear),
    ((4, 8, 8), (8, 8, 8), eqx.nn.Conv2d),            # same H, W
    ((4, 14, 14), (8, 7, 7), eqx.nn.Conv2d),          # even down
    ((4, 7, 7), (8, 4, 4), eqx.nn.Conv2d),            # odd down: ceil(7/2)=4
    ((4, 15, 15), (8, 8, 8), eqx.nn.Conv2d),          # odd down: ceil(15/2)=8
    ((4, 12, 9), (8, 6, 3), eqx.nn.Conv2d),           # asymmetric factors (2, 3)
    ((8, 4, 4), (4, 8, 8), eqx.nn.ConvTranspose2d),   # even up
    ((8, 4, 4), (4, 7, 7), eqx.nn.ConvTranspose2d),   # odd up (trimmed)
    ((8, 8, 8), (4, 15, 15), eqx.nn.ConvTranspose2d), # odd up (trimmed)
    ((8, 3, 6), (4, 9, 12), eqx.nn.ConvTranspose2d),  # asymmetric up (3, 2)
])
def test_skip_mode_linear_covers_all_shape_transitions(in_shape, out_shape, expected_cls):
    op = make_skip_op(in_shape, out_shape, KEY, mode="linear")
    assert isinstance(op, expected_cls) and op.bias is None
    y = eqx.filter_jit(lambda o, arr: apply_skip(o, arr, out_shape))(op, jr.normal(KEY, in_shape))
    assert y.shape == out_shape and jnp.all(jnp.isfinite(y))


@pytest.mark.parametrize("in_shape, out_shape", [
    ((4,), (7,)),
    ((7,), (4,)),
    ((2, 8, 8), (4, 4, 4)),
    ((4, 7, 7), (2, 4, 4)),
    ((4, 4, 4), (6, 7, 7)),
    ((2, 4, 4), (10,)),
    ((10,), (2, 4, 4)),
])
def test_skip_mode_pad_is_parameter_free_and_preserves_values(in_shape, out_shape):
    op = make_skip_op(in_shape, out_shape, KEY, mode="pad")
    assert isinstance(op, PadTruncateSkip)
    assert jax.tree_util.tree_leaves(eqx.filter(op, eqx.is_array)) == []
    x = jr.normal(KEY, in_shape)
    y = apply_skip(op, x, out_shape)
    assert y.shape == out_shape
    if len(in_shape) == 1 and len(out_shape) == 1:
        k = min(in_shape[0], out_shape[0])
        assert jnp.array_equal(y[:k], x[:k])
        if out_shape[0] > in_shape[0]:
            assert jnp.all(y[k:] == 0)


@pytest.mark.parametrize("in_shape, out_shape", [
    ((8,), (12,)),
    ((4, 7, 7), (6, 4, 4)),
    ((6, 4, 4), (4, 7, 7)),
    ((2, 4, 4), (10,)),
])
def test_skip_mode_random_is_parameter_free_deterministic_and_rms_preserving(in_shape, out_shape):
    op1 = make_skip_op(in_shape, out_shape, KEY, mode="random", seed=17)
    op2 = make_skip_op(in_shape, out_shape, jr.PRNGKey(99), mode="random", seed=17)
    op3 = make_skip_op(in_shape, out_shape, KEY, mode="random", seed=18)
    assert isinstance(op1, RandomProjectionSkip)
    assert jax.tree_util.tree_leaves(eqx.filter(op1, eqx.is_array)) == []

    x = jr.normal(KEY, in_shape)
    y1, y2, y3 = apply_skip(op1, x, out_shape), apply_skip(op2, x, out_shape), apply_skip(op3, x, out_shape)
    assert y1.shape == out_shape
    assert jnp.array_equal(y1, y2)               # deterministic from seed, independent of key
    assert not jnp.array_equal(y1, y3)           # different seed -> different projection

    # Large dense projection preserves RMS in expectation
    big = make_skip_op((256,), (256,), KEY, mode="random", seed=5)
    v = jr.normal(jr.PRNGKey(1), (256,))
    out = apply_skip(big, v, (256,))
    rms_in = float(jnp.sqrt(jnp.mean(v ** 2)))
    rms_out = float(jnp.sqrt(jnp.mean(out ** 2)))
    assert 0.7 < rms_out / rms_in < 1.3


def test_skip_mode_validation_rejects_bad_modes_and_impossible_conv_resamples():
    with pytest.raises(ValueError, match="skip mode 'nope'"):
        make_skip_op((4,), (4,), KEY, mode="nope")
    # H shrinks while W grows
    with pytest.raises(ValueError, match="BOTH shrink, or BOTH grow"):
        make_skip_op((2, 8, 4), (2, 4, 8), KEY, mode="linear")
    # Non-integer stride (no f with ceil(7/f) == 5)
    with pytest.raises(ValueError, match="BOTH shrink, or BOTH grow"):
        make_skip_op((2, 7, 7), (2, 5, 5), KEY, mode="pad")


# =========================================================================== #
# 2. nodes/aux.py (AuxNode) and builder validation
# =========================================================================== #

def test_aux_node_td_and_bu_pathways_and_capabilities():
    x = jr.normal(KEY, (2, 4, 4))

    # td via_skip=True (recommended wiring)
    td_skip = AuxNode((2, 4, 4), pathway="td", via_skip=True)
    assert td_skip.state_shape == (2, 4, 4)
    assert td_skip.prediction_keys == ("td",)
    assert td_skip.needs_skip_parents_curr and not td_skip.needs_parents_curr and not td_skip.needs_skip_children_curr
    assert not td_skip.supports_bottom_up and td_skip.provides_pre_activations
    assert td_skip.weight_entries() == [] and jax.tree_util.tree_leaves(eqx.filter(td_skip, eqx.is_array)) == []
    out = td_skip.predict(NodeInputs(skip_parents_curr=x))
    assert jnp.array_equal(out.predictions["td"], x) and jnp.array_equal(out.pre_activations["td"], x)

    # td via_skip=False ("parents" wiring)
    td_par = AuxNode((2, 4, 4), pathway="td", via_skip=False)
    assert td_par.needs_parents_curr and not td_par.needs_skip_parents_curr
    out_p = td_par.predict(NodeInputs(parents_curr=x))
    assert jnp.array_equal(out_p.predictions["td"], x)

    # bu pathway
    bu = AuxNode((2, 4, 4), pathway="bu", via_skip=True)  # via_skip forced False for bu
    assert bu.prediction_keys == ("bu",) and bu.via_skip is False
    assert bu.needs_skip_children_curr and bu.supports_bottom_up
    assert not bu.needs_parents_curr and not bu.needs_skip_parents_curr
    out_b = bu.predict(NodeInputs(skip_children_curr=x))
    assert jnp.array_equal(out_b.predictions["bu"], x) and jnp.array_equal(out_b.pre_activations["bu"], x)

    # Missing required input raises clearly
    with pytest.raises(ValueError, match="skip_children_curr"):
        bu.predict(NodeInputs())
    with pytest.raises(ValueError, match="positive ints"):
        AuxNode((0, 4))
    with pytest.raises(ValueError, match="pathway"):
        AuxNode((4,), pathway="sideways")


@pytest.mark.parametrize("specs, match", [
    ((NodeSpec("a", "pcn", 4), NodeSpec("ax", "aux", 4, skip_parents=("a",), clamped=True)), "clamped=False"),
    ((NodeSpec("a", "pcn", 4), NodeSpec("ax", "aux", 4, skip_parents=("a",), alpha=0.5)), "alpha must be None"),
    ((NodeSpec("a", "pcn", 4), NodeSpec("ax", "aux", 4, skip_parents=("a",), options={"bad": 1})), "no options other than"),
    ((NodeSpec("a", "pcn", 4), NodeSpec("ax", "aux", 4, skip_parents=("a",), options={"pathway": "xx"})), "pathway must be"),
    ((NodeSpec("a", "pcn", 4), NodeSpec("ax", "aux", 4, skip_parents=("a",), bidirectional=True)), "bidirectional=False"),
    ((NodeSpec("a", "pcn", 4), NodeSpec("b", "pcn", 4),
      NodeSpec("ax", "aux", 4, skip_parents=("a", "b"))), "copies exactly one source"),
    ((NodeSpec("a", "pcn", 4), NodeSpec("ax", "aux", 6, skip_parents=("a",))), "must equal the aux shape"),
    ((NodeSpec("a", "pcn", 4, skip_children=("ax",), bidirectional=True),
      NodeSpec("b", "pcn", 4, parents=("a",)),
      NodeSpec("ax", "aux", 4, skip_children=("b",), options={"pathway": "bu"})),
     "bidirectional must not be False"),
    ((NodeSpec("a", "pcn", 4),
      NodeSpec("b", "pcn", 4, parents=("a",)),
      NodeSpec("ax", "aux", 4, parents=("a",), skip_children=("b",), bidirectional=True, options={"pathway": "bu"})),
     "lists no parents or skip_parents"),
    ((NodeSpec("a", "pcn", 4, skip_children=("ax",), bidirectional=True),
      NodeSpec("b", "pcn", 6, parents=("a",)),
      NodeSpec("ax", "aux", 4, skip_children=("b",), bidirectional=True, options={"pathway": "bu"})),
     "must equal the aux shape"),
])
def test_aux_builder_rejects_invalid_wiring(specs, match):
    with pytest.raises(ValueError, match=match):
        GraphModel(GraphModelConfig(node_specs=specs), key=KEY)


# =========================================================================== #
# 3. Config, level resolution, children() isolation, Stage-2 validation
# =========================================================================== #

@pytest.mark.parametrize("kwargs, match", [
    (dict(parents=("p",), skip_parents=("p",)), "skip_parents overlaps with parents"),
    (dict(skip_parents=("a",)), "lists the node itself"),
    (dict(skip_children=("a",)), "lists the node itself"),
    (dict(skip_children=("c", "c")), "duplicate skip_children"),
    (dict(skip_children=("c",), bidirectional=False), "bidirectional must not be False"),
    (dict(skip_parents=(1,)), "must be node names"),
    (dict(skip_children=(1,)), "must be node names"),
])
def test_node_spec_skip_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        NodeSpec("a", "pcn", 4, **kwargs)


def test_skip_level_resolution_children_isolation_and_json_round_trip():
    # x(0) -> h0(1) -> h1(2) -> h2(3) -> y(4)
    # td aux: h0 -> h2_aux1 -> h2  => h2_aux1 gets level 2 (aligned with h1!)
    # bu aux: h0 <- h0_bu_aux1 <- h2 => h0_bu_aux1 gets level 2 (strictly between h0=1 and h2=3!)
    specs = make_pcn_classifier_specs(6, 3, [5, 5, 5], skip_span=2, bu_skip_via="aux")
    cfg = GraphModelConfig(node_specs=specs, bidirectional=True)
    levels = {s.name: s.level for s in cfg.node_specs}
    assert levels["h0"] == 1
    assert levels["h1"] == 2
    assert levels["h2_aux1"] == 2
    assert levels["h0_bu_aux1"] == 2
    assert levels["h2"] == 3

    # CRITICAL: config.children() excludes skip edges!
    # h0's regular children are ONLY ("h1",), NOT h2_aux1 and NOT h0_bu_aux1.
    children = cfg.children()
    assert children["h0"] == ("h1",)
    assert children["h2_aux1"] == ()
    assert children["h0_bu_aux1"] == ()

    # JSON round-trip preserves skip_parents, skip_children, levels, hash
    reloaded = GraphModelConfig(**json.loads(json.dumps(asdict(cfg))))
    assert reloaded == cfg and hash(reloaded) == hash(cfg)


def test_skip_cycle_and_unknown_skip_child_rejected():
    with pytest.raises(ValueError, match="unknown skip child 'ghost'"):
        GraphModelConfig(node_specs=(NodeSpec("a", "pcn", 4, skip_children=("ghost",), bidirectional=True),))
    with pytest.raises(ValueError, match="cycle through node"):
        GraphModelConfig(node_specs=(
            NodeSpec("a", "pcn", 4, skip_parents=("b",)),
            NodeSpec("b", "pcn", 4, skip_parents=("a",)),
        ))


def test_stage2_validation_catches_skip_capability_mismatch():
    class _NoSkip(NodeBase):
        @property
        def state_shape(self): return (4,)
        @property
        def needs_parents_curr(self): return False
        def predict(self, inp): return NodePrediction({"td": jnp.zeros(4)})
        def weight_entries(self): return []

    cfg = GraphModelConfig(node_specs=(
        NodeSpec("a", "s", 4),
        NodeSpec("b", "s", 4, skip_parents=("a",)),
    ))
    with pytest.raises(ValueError, match="no top-down skip path"):
        validate_pairings(cfg, {"a": _NoSkip(), "b": _NoSkip()}, ENERGY_REGISTRY)


# =========================================================================== #
# 4. Outer skip connections on EVERY node type
# =========================================================================== #

def test_pcn_node_outer_td_and_bu_skips_bypass_activation_and_weight_entries():
    # Using tanh activation + large skip value verifies skip is added OUTSIDE tanh (|pred| > 1)
    node = PcnNode(
        own_size=4, parent_size=4, child_size=4,
        td_act_fn=jnp.tanh, bu_act_fn=jnp.tanh, bidirectional=True,
        skip_shape_td=(4,), skip_shape_bu=(4,),
        skip_mode_td="identity", skip_mode_bu="identity",
        key=KEY,
    )
    x, c = jr.normal(KEY, (4,)), jr.normal(jr.PRNGKey(1), (4,))
    s_td, s_bu = jnp.full((4,), 5.0), jnp.full((4,), -5.0)
    out = node.predict(NodeInputs(parents_curr=x, children_curr=c, skip_parents_curr=s_td, skip_children_curr=s_bu))

    assert allclose(out.predictions["td"], jnp.tanh(node.op_td(x)) + s_td)
    assert allclose(out.predictions["bu"], jnp.tanh(node.op_bu(c)) + s_bu)
    assert jnp.all(out.predictions["td"] > 3.0) and jnp.all(out.predictions["bu"] < -3.0)
    # Identity skips add NO weight_entries
    assert {e.name for e in node.weight_entries()} == {"op_td.weight", "op_bu.weight"}

    # Linear skips DO appear in weight_entries as "ff"
    node_lin = PcnNode(
        own_size=4, parent_size=4, child_size=4, bidirectional=True,
        skip_shape_td=(6,), skip_shape_bu=(3,),
        skip_mode_td="linear", skip_mode_bu="linear", key=KEY,
    )
    entries = {e.name: e for e in node_lin.weight_entries()}
    assert set(entries) == {"op_td.weight", "op_bu.weight", "op_skip_td.weight", "op_skip_bu.weight"}
    assert entries["op_skip_td.weight"].tag == "ff" and entries["op_skip_td.weight"].matrix.shape == (4, 6)
    assert entries["op_skip_bu.weight"].tag == "ff" and entries["op_skip_bu.weight"].matrix.shape == (4, 3)

    # Gain / pad / random do NOT appear in weight_entries
    for mode in ("gain", "pad", "random"):
        n_m = PcnNode(own_size=4, parent_size=4, skip_shape_td=(4,), skip_mode_td=mode, key=KEY)
        assert {e.name for e in n_m.weight_entries()} == {"op_td.weight"}


def test_conv_node_outer_td_and_bu_skips_with_odd_spatial_resampling():
    # Top-down skip shrinks (3, 7, 7) -> (5, 4, 4); bottom-up skip grows (6, 2, 2) -> (5, 4, 4)
    node = PcnConvNode(
        parent_shape=(3, 7, 7), own_shape=(5, 4, 4), child_shape=(6, 2, 2),
        td_kernel_size=3, td_stride=2, td_padding=1,
        bu_kernel_size=3, bu_stride=2, bu_padding=1, bu_output_padding=1,
        bidirectional=True,
        skip_shape_td=(3, 7, 7), skip_shape_bu=(6, 2, 2),
        skip_mode_td="linear", skip_mode_bu="linear",
        key=KEY,
    )
    p = jr.normal(KEY, (3, 7, 7))
    c = jr.normal(jr.PRNGKey(1), (6, 2, 2))
    s_td = jr.normal(jr.PRNGKey(2), (3, 7, 7))
    s_bu = jr.normal(jr.PRNGKey(3), (6, 2, 2))
    out = node.predict(NodeInputs(parents_curr=p, children_curr=c, skip_parents_curr=s_td, skip_children_curr=s_bu))

    assert allclose(out.predictions["td"], jnp.tanh(node.op_td(p)) + node.op_skip_td(s_td))
    assert allclose(out.predictions["bu"], jnp.tanh(node.op_bu(c)) + node.op_skip_bu(s_bu))

    entries = {e.name: e for e in node.weight_entries()}
    assert set(entries) == {"op_td.weight", "op_bu.weight", "op_skip_td.weight", "op_skip_bu.weight"}
    assert entries["op_skip_td.weight"].matrix.shape == (5, 3 * 1 * 1)
    assert entries["op_skip_bu.weight"].matrix.shape[0] == 5


def test_tpch_nodes_outer_skips_and_leaky_unit_gain():
    """In leaky tPC-H nodes, skip is added AFTER (1-alpha)*z_prev + alpha*act(pre),
    so it preserves unit gain regardless of alpha."""
    alpha = 0.25
    z_prev = jr.normal(KEY, (4,))
    p_prev = jr.normal(jr.PRNGKey(1), (5,))
    p_curr = jr.normal(jr.PRNGKey(2), (5,))
    c_curr = jr.normal(jr.PRNGKey(3), (3,))
    s_td = jnp.full((4,), 2.0)
    s_bu = jnp.full((4,), -3.0)

    # TpchControlNode
    ctrl = TpchControlNode(
        own_size=4, child_size=3, bidirectional=True, alpha=alpha,
        skip_shape_td=(4,), skip_shape_bu=(4,), skip_mode_td="identity", skip_mode_bu="identity",
        key=KEY,
    )
    out_c = ctrl.predict(NodeInputs(own_prev=z_prev, children_curr=c_curr, skip_parents_curr=s_td, skip_children_curr=s_bu))
    expected_c_td = (1.0 - alpha) * z_prev + alpha * jnp.tanh(ctrl.op_rec(z_prev)) + s_td
    expected_c_bu = jnp.tanh(ctrl.op_bu(c_curr)) + s_bu
    assert allclose(out_c.predictions["td"], expected_c_td)
    assert allclose(out_c.predictions["bu"], expected_c_bu)

    # TpchHiddenNode
    hid = TpchHiddenNode(
        own_size=4, parent_size=5, child_size=3, bidirectional=True, alpha=alpha,
        skip_shape_td=(4,), skip_shape_bu=(4,), skip_mode_td="identity", skip_mode_bu="identity",
        key=KEY,
    )
    out_h = hid.predict(NodeInputs(
        own_prev=z_prev, parents_prev=p_prev, parents_curr=p_curr,
        children_curr=c_curr, skip_parents_curr=s_td, skip_children_curr=s_bu,
    ))
    pre_h = hid.op_rec(z_prev) + hid.op_parents_prev(p_prev) + hid.op_parents_curr(p_curr)
    assert allclose(out_h.predictions["td"], (1.0 - alpha) * z_prev + alpha * jnp.tanh(pre_h) + s_td)
    assert allclose(out_h.predictions["bu"], jnp.tanh(hid.op_bu(c_curr)) + s_bu)

    # TpchObservationNode: linear readout + outer skip (pre-activation == prediction)
    obs = TpchObservationNode(obs_size=4, parent_size=5, skip_shape_td=(6,), skip_mode_td="linear", key=KEY)
    s_obs = jr.normal(jr.PRNGKey(4), (6,))
    out_o = obs.predict(NodeInputs(parents_curr=p_curr, skip_parents_curr=s_obs))
    expected_o = obs.op_parents_curr(p_curr) + obs.op_skip_td(s_obs)
    assert allclose(out_o.predictions["td"], expected_o)
    assert jnp.array_equal(out_o.pre_activations["td"], out_o.predictions["td"])
    assert {e.name for e in obs.weight_entries()} == {"op_parents_curr.weight", "op_skip_td.weight"}


def test_bidirectional_dense_input_node_supports_bu_skip():
    # Data root x receives a bottom-up outer skip from h1 via a bu aux node
    cfg = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True, release=True, bidirectional=True, skip_children=("x_bu_aux1",)),
        NodeSpec("h0", "pcn", 4, parents=("x",)),
        NodeSpec("h1", "pcn", 4, parents=("h0",)),
        NodeSpec("x_bu_aux1", "aux", 4, bidirectional=True, skip_children=("h1",), options={"pathway": "bu"}),
    ), bidirectional=True)
    m = GraphModel(cfg, key=KEY)
    assert m.nodes["x"].needs_skip_children_curr
    obs = {"x": jr.normal(KEY, (4,))}
    s = m.settle_scan(optax.sgd(0.05), {}, obs, n_steps=4)
    assert all(jnp.all(jnp.isfinite(v)) for v in s.values())


# =========================================================================== #
# 5. Scientific paper verification (Qi et al. 2025): hop-by-hop synchronisation
# =========================================================================== #

def test_td_aux_neurons_synchronise_error_arrival_whereas_direct_skip_arrives_early():
    """Paper Fig. 4: in a residual block h0 -> h1 -> h2 -> h3 (skip h0 -> h3)
    with label clamped at y below h3:
      - Direct skip: error from h3 reaches h0 in 1 extra hop (step 2), BEFORE
        the main-path error reaches h1 (step 3) or h0 (step 4).
      - Aux skip (h0 -> h3_aux1 -> h3_aux2 -> h3): error travels through both
        pathways in lockstep! At step 1 only h3 moves; at step 2 h2 & h3_aux2
        move (h1, h3_aux1, h0 stay at 0); at step 3 h1 & h3_aux1 move (h0 still
        0); at step 4 BOTH main and skip signals arrive at h0 simultaneously!
    """
    x = jr.normal(jr.PRNGKey(1), (6,))
    y = jax.nn.one_hot(1, 3)
    obs = {"x": x, "y": y}

    def step_deltas(cfg, n_steps=4):
        m = GraphModel(cfg, key=KEY)
        s = m.init_activities({}, None, obs)
        deltas = []
        for _ in range(n_steps):
            g = jax.grad(lambda st: m.energy_fn({}, st, obs))(s)
            s_next = {k: s[k] - 0.1 * g[k] for k in s}
            deltas.append({k: float(jnp.linalg.norm(s_next[k] - s[k])) for k in s})
            s = s_next
        return deltas

    # 1. Direct skip: h0 moves ALREADY on step 2 (index 1), while h1 is still 0!
    cfg_direct = GraphModelConfig(
        node_specs=make_pcn_classifier_specs(6, 3, [5, 5, 5, 5], skip_span=3, skip_via="direct")
    )
    d_dir = step_deltas(cfg_direct, n_steps=3)
    assert d_dir[0]["h3"] > 1e-4 and d_dir[0]["h0"] == 0.0
    assert d_dir[1]["h0"] > 1e-4 and d_dir[1]["h1"] == 0.0  # early arrival at h0!

    # 2. Aux skip: exact lockstep arrival on step 4 (index 3)
    cfg_aux = GraphModelConfig(
        node_specs=make_pcn_classifier_specs(6, 3, [5, 5, 5, 5], skip_span=3, skip_via="aux")
    )
    d_aux = step_deltas(cfg_aux, n_steps=4)
    # Step 1: only h3 receives error from y
    assert d_aux[0]["h3"] > 1e-4
    assert all(d_aux[0][n] == 0.0 for n in ("h0", "h1", "h2", "h3_aux1", "h3_aux2"))
    # Step 2: h2 AND h3_aux2 move together; h1, h3_aux1, h0 stay strictly 0
    assert d_aux[1]["h2"] > 1e-4 and d_aux[1]["h3_aux2"] > 1e-4
    assert all(d_aux[1][n] == 0.0 for n in ("h0", "h1", "h3_aux1"))
    # Step 3: h1 AND h3_aux1 move together; h0 still strictly 0
    assert d_aux[2]["h1"] > 1e-4 and d_aux[2]["h3_aux1"] > 1e-4
    assert d_aux[2]["h0"] == 0.0
    # Step 4: h0 finally moves, receiving both main (h1) and skip (h3_aux1) signals together!
    assert d_aux[3]["h0"] > 1e-6


def test_bu_aux_neurons_synchronise_bottom_up_error_arrival():
    """Mirror of the td test for a bottom-up aux chain: in a bidirectional graph
    initialised with direction='bu' (only x clamped at top, y clamped at bottom),
    only x's bottom-up error is nonzero initially. It must propagate down to h3
    in lockstep along h0 -> h1 -> h2 -> h3 AND h0 -> h0_bu_aux1 -> h0_bu_aux2 -> h3."""
    base = (
        NodeSpec("x", "input", (5,), clamped=True, release=True, bu_act_fn="identity"),
        NodeSpec("h0", "pcn", 5, parents=("x",)),
        NodeSpec("h1", "pcn", 5, parents=("h0",)),
        NodeSpec("h2", "pcn", 5, parents=("h1",)),
        NodeSpec("h3", "pcn", 5, parents=("h2",)),
        NodeSpec("y", "pcn", 3, parents=("h3",), clamped=True, release=True, td_act_fn="identity"),
    )
    specs = add_skips(base, ("h0", "h1", "h2", "h3"), span=3, via=None, bu_via="aux")
    # Set td_precision=0 so ONLY the bottom-up pathway carries energy & errors
    cfg = GraphModelConfig(node_specs=specs, bidirectional=True, td_precision=0.0, bu_precision=1.0)
    m = GraphModel(cfg, key=KEY)

    obs = {"x": jr.normal(jr.PRNGKey(1), (5,)), "y": jr.normal(jr.PRNGKey(2), (3,))}
    # At the bu-sweep init, every hidden + bu_aux node has 0 bu error; ONLY x has nonzero bu error
    s = m.init_activities({}, None, obs, direction="bu")
    deltas = []
    for _ in range(4):
        g = jax.grad(lambda st: m.energy_fn({}, st, obs))(s)
        s_next = {k: s[k] - 0.1 * g[k] for k in s}
        deltas.append({k: float(jnp.linalg.norm(s_next[k] - s[k])) for k in s})
        s = s_next

    # Step 1: only h0 moves (from x's bu error)
    assert deltas[0]["h0"] > 1e-4
    assert all(deltas[0][n] == 0.0 for n in ("h1", "h2", "h3", "h0_bu_aux1", "h0_bu_aux2"))
    # Step 2: h1 AND h0_bu_aux1 move together
    assert deltas[1]["h1"] > 1e-4 and deltas[1]["h0_bu_aux1"] > 1e-4
    assert all(deltas[1][n] == 0.0 for n in ("h2", "h3", "h0_bu_aux2"))
    # Step 3: h2 AND h0_bu_aux2 move together; h3 still 0
    assert deltas[2]["h2"] > 1e-4 and deltas[2]["h0_bu_aux2"] > 1e-4
    assert deltas[2]["h3"] == 0.0
    # Step 4: h3 receives both main and bu-skip error on the exact same step!
    assert deltas[3]["h3"] > 1e-6


# =========================================================================== #
# 6. Init sweeps, inner skips, Meta-PCN, checkpoints, end-to-end learning
# =========================================================================== #

def test_init_activities_handles_td_and_bu_aux_chains_in_both_sweep_directions():
    specs = make_pcn_classifier_specs(6, 3, [5, 5, 5], skip_span=2, bu_skip_via="aux")
    cfg = GraphModelConfig(node_specs=specs, bidirectional=True)
    m = GraphModel(cfg, key=KEY)
    x = jr.normal(jr.PRNGKey(1), (6,))
    y = jax.nn.one_hot(0, 3)

    # "td" sweep: h2_aux1 copies h0; bu-only h0_bu_aux1 has no td prediction -> starts at 0
    s_td = m.init_activities({}, None, {"x": x, "y": y}, direction="td")
    assert jnp.array_equal(s_td["h2_aux1"], s_td["h0"])
    assert jnp.all(s_td["h0_bu_aux1"] == 0.0)
    # h2's td prediction includes + h2_aux1 (== h0)
    expected_h2 = jnp.tanh(m.nodes["h2"].op_td(s_td["h1"])) + s_td["h0"]
    assert allclose(s_td["h2"], expected_h2)

    # "bu" sweep: h0_bu_aux1 copies h2; td-only h2_aux1 has no bu prediction -> starts at 0
    s_bu = m.init_activities({}, None, {"x": x, "y": y}, direction="bu")
    assert jnp.array_equal(s_bu["h0_bu_aux1"], s_bu["h2"])
    assert jnp.all(s_bu["h2_aux1"] == 0.0)
    expected_h0 = jnp.tanh(m.nodes["h0"].op_bu(s_bu["h1"])) + s_bu["h2"]
    assert allclose(s_bu["h0"], expected_h0)


def test_inner_skip_concatenates_into_parents_curr_and_goes_through_activation():
    specs = make_pcn_classifier_specs(6, 3, [5, 7, 5], skip_span=2, skip_placement="inner")
    cfg = GraphModelConfig(node_specs=specs)
    m = GraphModel(cfg, key=KEY)
    # h2 has parents ("h1", "h2_aux1") with widths 7 + 5 = 12, and no outer skip op
    assert cfg.spec("h2").parents == ("h1", "h2_aux1")
    assert cfg.spec("h2").skip_parents == ()
    assert m.nodes["h2"].op_td.weight.shape == (5, 12)
    assert not m.nodes["h2"].has_skip_td

    obs = {"x": jr.normal(KEY, (6,)), "y": jax.nn.one_hot(2, 3)}
    s0 = m.init_activities({}, None, obs)
    expected_h2 = jnp.tanh(m.nodes["h2"].op_td(jnp.concatenate([s0["h1"], s0["h0"]])))
    assert allclose(s0["h2"], expected_h2)


def test_aux_nodes_are_compatible_with_meta_pcn_energy():
    specs = make_pcn_classifier_specs(6, 3, [5, 5, 5], skip_span=2)
    # Replace label energy with "meta_ce" and model energy with "meta"
    specs = tuple(
        NodeSpec(**{**asdict(s), "energy": "meta_ce"}) if s.name == "y" else s
        for s in specs
    )
    cfg = GraphModelConfig(node_specs=specs, energy="meta")
    m = GraphModel(cfg, key=KEY)
    obs = {"x": jr.normal(KEY, (6,)), "y": jax.nn.one_hot(1, 3)}
    s0 = m.init_activities({}, None, obs)
    s1 = m.settle_scan(optax.sgd(0.05), {}, obs, n_steps=5, states_init=s0)
    grads = m.param_grad({}, s1, obs, states_init=s0)
    assert all(jnp.all(jnp.isfinite(l)) for l in jax.tree_util.tree_leaves(grads))


@pytest.mark.parametrize("skip_mode", ["auto", "gain", "linear", "pad", "random"])
def test_skip_graph_checkpoint_round_trip_and_training(tmp_path, skip_mode):
    # Use equal widths so all modes including "gain" are valid
    specs = make_pcn_classifier_specs(6, 3, [5, 5, 5, 5], skip_span=2, skip_mode=skip_mode)
    cfg = GraphModelConfig(node_specs=specs)
    m = GraphModel(cfg, key=jr.PRNGKey(3))
    obs = {"x": jr.normal(jr.PRNGKey(1), (4, 6)), "y": jax.nn.one_hot(jnp.arange(4) % 3, 3)}

    p_opt, a_opt = optax.adam(1e-2), optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))
    train = make_train_step(p_opt, a_opt, n_infer_steps=6)
    e0 = None
    for _ in range(10):
        m, opt_state, _, _, _, _, e_after, _ = train(m, opt_state, obs)
        e0 = e0 if e0 is not None else float(jnp.mean(e_after))
    assert float(jnp.mean(e_after)) < e0

    # Save & reload: predictions (including frozen "random" skip) match bit-for-bit
    path = m.save_checkpoint(path=tmp_path / f"skip_{skip_mode}")
    loaded = GraphModel.load_checkpoint(path).model
    ex = {"x": obs["x"][0], "y": obs["y"][0]}
    s1 = m.settle_scan(a_opt, {}, ex, n_steps=5)
    s2 = loaded.settle_scan(a_opt, {}, ex, n_steps=5)
    assert all(allclose(s1[k], s2[k]) for k in s1)
