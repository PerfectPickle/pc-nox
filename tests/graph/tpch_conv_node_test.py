"""Unit and integration tests for `TpchConvNode` (`kind="tpch_conv"`) and
`make_tpch_conv_specs` / `make_tpch_conv_config`.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec
from pc_nox.models.graph.builders import build_nodes
from pc_nox.models.graph.nodes.base import NodeInputs, NodePrediction
from pc_nox.models.graph.nodes.conv import TpchConvNode
from pc_nox.models.graph.runners import (
    make_train_step,
    make_train_step_traced,
    zero_eligibility,
    zero_states,
)
from pc_nox.utils.node_specs import (
    add_dpc_modulator,
    make_config,
    make_tpch_conv_config,
    make_tpch_conv_specs,
)

KEY = jr.PRNGKey(0)

# k=3, s=2, p=1, op=1 doubles H and W
DOUBLE = dict(td_kernel_size=3, td_stride=2, td_padding=1, td_output_padding=1)
# k=4, s=2, p=1 halves H and W
HALVE_BU = dict(bu_kernel_size=4, bu_stride=2, bu_padding=1)
HALVE_TD = dict(td_kernel_size=4, td_stride=2, td_padding=1)


def tpch_conv(**kw) -> TpchConvNode:
    kw.setdefault("key", KEY)
    return TpchConvNode(**kw)


# --------------------------------------------------------------------------- #
# 1. Top-down temporal + hierarchical paths
# --------------------------------------------------------------------------- #

def test_dense_parent_temporal_conv_prediction():
    node = tpch_conv(own_shape=(4, 8, 8), parent_shape=(16,))
    out = node.predict(NodeInputs(
        own_prev=jnp.ones((4, 8, 8)),
        parents_prev=jnp.ones((16,)),
        parents_curr=jnp.ones((16,)),
    ))
    assert isinstance(out, NodePrediction)
    assert set(out.predictions) == {"td"}
    assert out.predictions["td"].shape == (4, 8, 8)
    assert jnp.allclose(out.predictions["td"], jnp.tanh(out.pre_activations["td"]))
    assert node.is_td_dense and node.needs_own_prev and node.needs_parents_prev and node.needs_parents_curr
    assert not node.needs_children and node.supports_bottom_up and node.provides_pre_activations
    assert not node.supports_trace


def test_conv_parent_upsampling_and_downsampling():
    # Upsampling parent (4, 8, 8) -> (2, 16, 16) via ConvTranspose2d
    up = tpch_conv(own_shape=(2, 16, 16), parent_shape=(4, 8, 8), **DOUBLE)
    assert isinstance(up.op_parents_curr, eqx.nn.ConvTranspose2d)
    assert isinstance(up.op_parents_prev, eqx.nn.ConvTranspose2d)
    out = up.predict(NodeInputs(
        own_prev=jnp.zeros((2, 16, 16)),
        parents_prev=jnp.ones((4, 8, 8)),
        parents_curr=jnp.ones((4, 8, 8)),
    ))
    assert out.predictions["td"].shape == (2, 16, 16)

    # Downsampling parent (4, 16, 16) -> (8, 8, 8) via strided Conv2d
    down = tpch_conv(own_shape=(8, 8, 8), parent_shape=(4, 16, 16), **HALVE_TD)
    assert isinstance(down.op_parents_curr, eqx.nn.Conv2d)
    out_d = down.predict(NodeInputs(
        own_prev=jnp.zeros((8, 8, 8)),
        parents_prev=jnp.ones((4, 16, 16)),
        parents_curr=jnp.ones((4, 16, 16)),
    ))
    assert out_d.predictions["td"].shape == (8, 8, 8)


def test_parentless_temporal_conv_root():
    node = tpch_conv(own_shape=(6, 8, 10), parent_shape=None, rec_kernel_size=5)
    assert not node.has_parent and not node.needs_parents_curr and not node.needs_parents_prev
    assert node.needs_own_prev and node.prediction_keys == ("td",)
    assert node.op_rec.use_bias is True
    out = node.predict(NodeInputs(own_prev=jr.normal(KEY, (6, 8, 10))))
    assert out.predictions["td"].shape == (6, 8, 10)
    assert jnp.all(jnp.isfinite(out.predictions["td"]))


def test_use_parents_prev_false_allows_clamped_parent():
    node = tpch_conv(own_shape=(4, 8, 8), parent_shape=(1, 8, 8), td_stride=1, use_parents_prev=False)
    assert node.needs_own_prev and node.needs_parents_curr and not node.needs_parents_prev
    out = node.predict(NodeInputs(own_prev=jnp.zeros((4, 8, 8)), parents_curr=jnp.ones((1, 8, 8))))
    assert out.predictions["td"].shape == (4, 8, 8)


def test_rec_kernel_size_validation_and_non_square():
    node = tpch_conv(own_shape=(3, 7, 11), parent_shape=None, rec_kernel_size=(3, 5))
    out = node.predict(NodeInputs(own_prev=jnp.ones((3, 7, 11))))
    assert out.predictions["td"].shape == (3, 7, 11)

    with pytest.raises(ValueError, match="positive odd int"):
        tpch_conv(own_shape=(3, 8, 8), parent_shape=None, rec_kernel_size=4)


# --------------------------------------------------------------------------- #
# 2. Bidirectional bottom-up path
# --------------------------------------------------------------------------- #

def bidirectional_node() -> TpchConvNode:
    return tpch_conv(
        own_shape=(2, 16, 16),
        parent_shape=(4, 8, 8),
        child_shape=(3, 32, 32),
        bidirectional=True,
        **DOUBLE,
        **HALVE_BU,
    )


def test_bidirectional_with_conv_and_dense_child():
    node = bidirectional_node()
    assert isinstance(node.op_bu, eqx.nn.Conv2d)
    assert node.prediction_keys == ("td", "bu") and node.needs_children
    out = node.predict(NodeInputs(
        own_prev=jnp.ones((2, 16, 16)),
        parents_prev=jnp.ones((4, 8, 8)),
        parents_curr=jnp.ones((4, 8, 8)),
        children_curr=jnp.ones((3, 32, 32)),
    ))
    assert set(out.predictions) == {"td", "bu"} == set(out.pre_activations)
    assert out.predictions["td"].shape == out.predictions["bu"].shape == (2, 16, 16)

    # Dense child
    dense_child = tpch_conv(own_shape=(2, 8, 8), parent_shape=None, child_shape=(12,), bidirectional=True)
    assert dense_child.is_bu_dense
    out_dc = dense_child.predict(NodeInputs(own_prev=jnp.zeros((2, 8, 8)), children_curr=jnp.ones((12,))))
    assert out_dc.predictions["bu"].shape == (2, 8, 8)


def test_bidirectional_error_checks():
    with pytest.raises(ValueError, match="requires child_shape"):
        tpch_conv(own_shape=(4, 8, 8), parent_shape=(16,), bidirectional=True)

    with pytest.raises(ValueError, match="bu op maps"):
        tpch_conv(own_shape=(2, 16, 16), parent_shape=None, child_shape=(3, 40, 40), bidirectional=True, **HALVE_BU)

    node = bidirectional_node()
    with pytest.raises(ValueError, match=r"TpchConvNode declared it needs \['children_curr'\]"):
        node.predict(NodeInputs(
            own_prev=jnp.ones((2, 16, 16)),
            parents_prev=jnp.ones((4, 8, 8)),
            parents_curr=jnp.ones((4, 8, 8)),
        ))


# --------------------------------------------------------------------------- #
# 3. Weight entries, skips, activity norm, and Orthogonal DPC modulation
# --------------------------------------------------------------------------- #

def test_weight_entries_tags_and_live_gradients():
    node = bidirectional_node()
    entries = {e.name: e for e in node.weight_entries()}
    assert set(entries) == {"op_rec.weight", "op_parents_prev.weight", "op_parents_curr.weight", "op_bu.weight"}
    assert entries["op_rec.weight"].tag == "rec"
    assert entries["op_parents_prev.weight"].tag == "ff"
    assert entries["op_parents_curr.weight"].tag == "ff"
    assert entries["op_bu.weight"].tag == "ff"
    assert all(e.matrix.ndim == 2 for e in entries.values())

    loss = lambda n: sum(jnp.sum(e.matrix ** 2) for e in n.weight_entries())
    grads = eqx.filter_grad(loss)(node)
    assert jnp.allclose(grads.op_rec.weight, 2 * node.op_rec.weight)
    assert jnp.allclose(grads.op_parents_prev.weight, 2 * node.op_parents_prev.weight)
    assert jnp.allclose(grads.op_parents_curr.weight, 2 * node.op_parents_curr.weight)
    assert jnp.allclose(grads.op_bu.weight, 2 * node.op_bu.weight)


def test_modulator_channel_film_gain_and_skips():
    node = tpch_conv(
        own_shape=(4, 8, 8),
        parent_shape=None,
        child_shape=(4, 8, 8),
        bidirectional=True,
        bu_stride=1,
        skip_shape_td=(4, 8, 8),
        skip_shape_bu=(4, 8, 8),
        modulator_size=8,
        activity_norm="rms",
        activity_norm_inputs=("own_prev", "children_curr", "modulator_curr"),
    )
    assert node.has_modulator and node.needs_modulator_curr
    assert node.needs_skip_parents_curr and node.needs_skip_children_curr

    inp_m0 = NodeInputs(
        own_prev=jr.normal(KEY, (4, 8, 8)),
        children_curr=jr.normal(jr.PRNGKey(1), (4, 8, 8)),
        skip_parents_curr=jnp.ones((4, 8, 8)),
        skip_children_curr=jnp.ones((4, 8, 8)),
        modulator_curr=jnp.zeros((8,)),
    )
    inp_m1 = inp_m0._replace(modulator_curr=jnp.ones((8,)) * 3.0)
    out0 = node.predict(inp_m0)
    out1 = node.predict(inp_m1)
    assert not jnp.allclose(out0.predictions["td"], out1.predictions["td"])
    assert any(e.name.startswith("mod_gain_net.") for e in node.weight_entries())


# --------------------------------------------------------------------------- #
# 4. Builder ("tpch_conv") & make_tpch_conv_specs / GraphModel integration
# --------------------------------------------------------------------------- #

def test_builder_validation_rejects_bad_configs():
    bad_opt = GraphModelConfig(node_specs=(
        NodeSpec("c0", "tpch_conv", (4, 8, 8), options={"rec_kernal_size": 3}),
    ))
    with pytest.raises(ValueError, match="unknown tpch_conv options"):
        build_nodes(bad_opt, KEY)

    bad_alpha = GraphModelConfig(node_specs=(
        NodeSpec("c0", "tpch_conv", (4, 8, 8), alpha=0.5),
    ))
    with pytest.raises(ValueError, match="not leaky"):
        build_nodes(bad_alpha, KEY)

    bad_clamped = GraphModelConfig(node_specs=(
        NodeSpec("c0", "tpch_conv", (4, 8, 8), clamped=True),
    ))
    with pytest.raises(ValueError, match="cannot be clamped"):
        build_nodes(bad_clamped, KEY)


@pytest.mark.parametrize("obs_shape", [(1, 23, 32), (3, 16, 16)])
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("core_dim", [None, 16])
def test_make_tpch_conv_config_end_to_end_train_and_ckpt(obs_shape, bidirectional, core_dim, tmp_path):
    cfg = make_tpch_conv_config(
        obs_shape=obs_shape,
        channels=[8, 6, 4],
        core_dim=core_dim,
        top_spatial=6,
        config_kwargs={
            "bidirectional": bidirectional,
            "bu_precision": 0.1,
            "orthogonal_penalty": 0.01,
            "orthogonal_scope": "rec",
        },
    )
    model = GraphModel(cfg, key=KEY)
    p_opt = optax.adam(1e-3)
    a_opt = optax.adam(5e-2)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    step = make_train_step(p_opt, a_opt, n_infer_steps=6)

    states = zero_states(model, batch_size=2)
    x0 = jr.normal(jr.PRNGKey(10), (2, *obs_shape))
    x1 = jr.normal(jr.PRNGKey(11), (2, *obs_shape))

    model, opt_state, states, y_hat0, _, e0, *_ = step(model, opt_state, {"obs": x0}, states_prev=states)
    model, opt_state, states, y_hat1, _, e1, *_ = step(model, opt_state, {"obs": x1}, states_prev=states)

    assert y_hat0["obs"].shape == (2, *obs_shape)
    assert y_hat1["obs"].shape == (2, *obs_shape)
    assert jnp.all(jnp.isfinite(y_hat1["obs"]))
    assert jnp.all(jnp.isfinite(e0)) and jnp.all(jnp.isfinite(e1))
    for leaf in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)):
        assert jnp.all(jnp.isfinite(leaf))

    # Checkpoint round-trip on one representative config
    if obs_shape == (1, 23, 32) and bidirectional and core_dim == 16:
        ckpt = tmp_path / "tpch_conv.eqx"
        eqx.tree_serialise_leaves(ckpt, model)
        loaded = eqx.tree_deserialise_leaves(ckpt, GraphModel(cfg, key=jr.PRNGKey(99)))
        s0 = GraphModel.zero_activities(cfg)
        p_orig, _ = model.predict(s0, s0, observation={"obs": x0[0]})
        p_load, _ = loaded.predict(s0, s0, observation={"obs": x0[0]})
        assert jnp.allclose(p_orig["obs"].predictions["td"], p_load["obs"].predictions["td"])


def test_tpch_conv_with_leaky_core_traced_skips_hep_and_dpc_modulator():
    specs = make_tpch_conv_specs(
        obs_shape=(1, 23, 32),
        channels=[8, 6, 4],
        core_dim=16,
        core_alpha="log_spaced",
        max_delay=10.0,
        top_spatial=6,
        highway_every=2,
        skip_span=2,
    )
    specs = add_dpc_modulator(
        specs, targets=("c0", "c1", "c2"), dim=8, mod_mode="gain", dynamics_mode="adaptive",
    )
    cfg = make_config(
        specs,
        bidirectional=True,
        bu_precision=0.05,
        highway_alpha=0.1,
        trace_mode="accumulate",
    )
    model = GraphModel(cfg, key=KEY)
    assert model.nodes["core"].supports_trace is True
    assert model.nodes["c0"].supports_trace is False
    assert model.nodes["c0"].has_modulator is True

    p_opt = optax.adam(1e-3)
    a_opt = optax.adam(2e-2)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    step = make_train_step_traced(p_opt, a_opt, n_infer_steps=6)

    states = zero_states(model, batch_size=2)
    elig = zero_eligibility(model, batch_size=2)
    x = jr.normal(jr.PRNGKey(21), (2, 1, 23, 32))
    model, opt_state, elig, states, y_hat, _, e, *_ = step(
        model, opt_state, elig, {"obs": x}, states_prev=states,
    )
    assert y_hat["obs"].shape == (2, 1, 23, 32)
    assert jnp.all(jnp.isfinite(y_hat["obs"])) and jnp.all(jnp.isfinite(e))
    assert set(elig.keys()) == {"core"}
