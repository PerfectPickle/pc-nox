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


# --------------------------------------------------------------------------- #
# 5. Native 4-D WeightEntry.tensor, exact 2-D conv orthogonality, spectral_clip
# --------------------------------------------------------------------------- #

def test_weight_entry_tensor_exposed_for_conv_only():
    node = tpch_conv(
        own_shape=(4, 8, 8),
        parent_shape=(6,),  # dense Linear parent
        child_shape=(4, 8, 8),
        bu_stride=1,
        bidirectional=True,
        skip_shape_td=(6,),  # dense Linear skip
    )
    entries = {e.name: e for e in node.weight_entries()}
    assert entries["op_rec.weight"].tensor is not None
    assert entries["op_rec.weight"].tensor.shape == node.op_rec.weight.shape
    assert entries["op_rec.weight"].matrix.ndim == 2
    assert entries["op_bu.weight"].tensor is not None
    assert entries["op_bu.weight"].tensor.ndim == 4
    # Dense Linear projections keep tensor=None
    assert entries["op_parents_prev.weight"].tensor is None
    assert entries["op_parents_curr.weight"].tensor is None
    assert entries["op_skip_td.weight"].tensor is None

    # Gradients flow through .tensor
    loss = lambda n: sum(jnp.sum(e.tensor ** 2) for e in n.weight_entries() if e.tensor is not None)
    grads = eqx.filter_grad(loss)(node)
    assert jnp.allclose(grads.op_rec.weight, 2 * node.op_rec.weight)
    assert jnp.allclose(grads.op_bu.weight, 2 * node.op_bu.weight)


def test_exact_2d_conv_orthogonal_reg_properties():
    from pc_nox.core import penalties

    # 1. Matches 2-D matrix orthogonal_reg identically on 1x1 kernels (both aspect ratios)
    for shape in ((4, 6, 1, 1), (6, 4, 1, 1)):
        w4 = jr.normal(jr.PRNGKey(10 + shape[0]), shape)
        w2 = jnp.reshape(w4, (shape[0], shape[1]))
        assert jnp.allclose(penalties.orthogonal_reg([w4], 0.5), penalties.orthogonal_reg([w2], 0.5), atol=1e-5)

    # 2. Vanishes on a delta-centered orthogonal 3x3 kernel
    eye4 = jnp.eye(4, dtype=jnp.float32)
    w_delta = jnp.zeros((4, 4, 3, 3), dtype=jnp.float32).at[:, :, 1, 1].set(eye4)
    assert float(penalties.orthogonal_reg([w_delta], 1.0)) < 1e-6

    # 3. Strictly positive on a phase-aligned 3x3 kernel whose flattened matrix IS orthonormal
    #    (W_flat @ W_flat^T == I), proving exact 2-D conv orth catches DC constructive interference.
    w_phase = jnp.broadcast_to(eye4[:, :, None, None] / 3.0, (4, 4, 3, 3))
    w_flat = jnp.reshape(w_phase, (4, -1))
    assert float(penalties.orthogonal_reg([w_flat], 1.0)) < 1e-6
    assert float(penalties.orthogonal_reg([w_phase], 1.0)) > 0.5

    # 4. Differentiable inside GraphModel._weight_reg_by_node / param_grad
    specs = make_tpch_conv_specs(obs_shape=(1, 8, 8), channels=[4], core_dim=None, top_spatial=8)
    cfg = make_config(specs, orthogonal_penalty=0.1, orthogonal_scope="rec")
    model = GraphModel(cfg, key=KEY)
    reg_fn = lambda m: jnp.sum(m._weight_reg_by_node())
    reg_val, reg_grad = eqx.filter_value_and_grad(reg_fn)(model)
    assert jnp.isfinite(reg_val) and float(reg_val) > 0.0
    assert jnp.all(jnp.isfinite(reg_grad.nodes["c0"].op_rec.weight))
    assert float(jnp.linalg.norm(reg_grad.nodes["c0"].op_rec.weight)) > 0.0


def test_spectral_norm_estimators_match_exact_svd():
    from pc_nox.models.graph.weight_norm import conv_spectral_norm, matrix_spectral_norm

    def exact_conv_sn(w4, grid=8):
        fft_w = jnp.fft.rfft2(w4, s=(max(grid, w4.shape[2]), max(grid, w4.shape[3])), axes=(2, 3))
        mats = jnp.transpose(fft_w, (2, 3, 0, 1))
        svs = jnp.linalg.svd(mats, compute_uv=False)
        return float(jnp.max(svs))

    # Square, wide, tall, m==1, and anti-symmetric (zero-sum) 4-D kernels
    k_anti = jnp.zeros((4, 4, 3, 3), dtype=jnp.float32)
    k_anti = k_anti.at[:, :, 1, 0].set(-1.0).at[:, :, 1, 2].set(1.0)
    conv_kernels = [
        jr.normal(jr.PRNGKey(1), (4, 4, 3, 3)),
        jr.normal(jr.PRNGKey(2), (3, 6, 3, 3)),
        jr.normal(jr.PRNGKey(3), (6, 3, 3, 3)),
        jr.normal(jr.PRNGKey(4), (1, 5, 3, 3)),
        jr.normal(jr.PRNGKey(5), (5, 1, 3, 3)),
        k_anti,
    ]
    for w4 in conv_kernels:
        est = float(conv_spectral_norm(w4))
        exact = exact_conv_sn(w4)
        assert abs(est - exact) / max(exact, 1e-6) < 0.02, f"shape={w4.shape}: est={est}, exact={exact}"

    # 2-D matrices including anti-symmetric / zero-sum
    m_anti = jnp.array([[0.0, 2.0, -2.0], [-2.0, 0.0, 2.0], [2.0, -2.0, 0.0]])
    for w2 in [
        jr.normal(jr.PRNGKey(11), (6, 6)),
        jr.normal(jr.PRNGKey(12), (4, 10)),
        jr.normal(jr.PRNGKey(13), (10, 4)),
        jr.normal(jr.PRNGKey(14), (1, 7)),
        m_anti,
    ]:
        est = float(matrix_spectral_norm(w2))
        exact = float(jnp.max(jnp.linalg.svd(w2, compute_uv=False)))
        assert abs(est - exact) / max(exact, 1e-6) < 0.02, f"shape={w2.shape}: est={est}, exact={exact}"


def test_spectral_clip_normalise_weights_config_and_checkpoint(tmp_path):
    from pc_nox.models.graph.weight_norm import conv_spectral_norm, normalise_weights

    # Validation checks: reject invalid caps, keep rejecting weight_norm="spectral"
    specs = make_tpch_conv_specs(
        obs_shape=(1, 16, 16), channels=[4, 4, 4], core_dim=None, top_spatial=8, skip_span=2, skip_via="aux",
    )
    with pytest.raises(ValueError, match="weight_norm"):
        make_config(specs, weight_norm="spectral")
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="spectral_clip_rec"):
            make_config(specs, weight_norm="spectral_clip", spectral_clip_rec=bad)
        with pytest.raises(ValueError, match="spectral_clip_ff"):
            make_config(specs, weight_norm="spectral_clip", spectral_clip_ff=bad)
        with pytest.raises(ValueError, match="spectral_clip_skip"):
            make_config(specs, weight_norm="spectral_clip", spectral_clip_skip=bad)

    # Normalise weights: inflate rec, ff, skip above caps; shrink one rec below cap
    cfg = make_config(
        specs,
        weight_norm="spectral_clip",
        spectral_clip_rec=0.95,
        spectral_clip_ff=2.0,
        spectral_clip_skip=0.5,
    )
    model = GraphModel(cfg, key=KEY)
    skip_node_name = next(
        s.name for s in cfg.node_specs
        if getattr(model.nodes[s.name], "op_skip_td", None) is not None
        and hasattr(model.nodes[s.name].op_skip_td, "weight")
    )
    model = eqx.tree_at(
        lambda m: (
            m.nodes["c0"].op_rec.weight,
            m.nodes["c1"].op_rec.weight,
            m.nodes["obs"].op_td.weight,
            m.nodes[skip_node_name].op_skip_td.weight,
        ),
        model,
        (
            model.nodes["c0"].op_rec.weight * 0.1,   # contractive: must be untouched
            model.nodes["c1"].op_rec.weight * 10.0,  # inflated: clip to 0.95
            model.nodes["obs"].op_td.weight * 10.0,  # inflated: clip to 2.0
            model.nodes[skip_node_name].op_skip_td.weight * 10.0,  # inflated: clip to 0.5
        ),
    )
    clipped = normalise_weights(model)
    assert jnp.allclose(clipped.nodes["c0"].op_rec.weight, model.nodes["c0"].op_rec.weight)
    assert float(conv_spectral_norm(clipped.nodes["c1"].op_rec.weight)) == pytest.approx(0.95, abs=0.02)
    assert float(conv_spectral_norm(clipped.nodes["obs"].op_td.weight)) == pytest.approx(2.0, abs=0.04)
    assert float(conv_spectral_norm(clipped.nodes[skip_node_name].op_skip_td.weight)) == pytest.approx(0.5, abs=0.02)

    # weight_norm_scope="rec" leaves ff/skip untouched
    cfg_rec = make_config(specs, weight_norm="spectral_clip", weight_norm_scope="rec")
    model_rec = eqx.tree_at(
        lambda m: (m.nodes["c1"].op_rec.weight, m.nodes["obs"].op_td.weight),
        GraphModel(cfg_rec, key=KEY),
        (model.nodes["c1"].op_rec.weight, model.nodes["obs"].op_td.weight),
    )
    clipped_rec = normalise_weights(model_rec)
    assert float(conv_spectral_norm(clipped_rec.nodes["c1"].op_rec.weight)) == pytest.approx(0.95, abs=0.02)
    assert jnp.allclose(clipped_rec.nodes["obs"].op_td.weight, model_rec.nodes["obs"].op_td.weight)

    # Per-node override
    specs_override = [
        NodeSpec(**{**s.__dict__, "weight_norm": "spectral_clip"}) if s.name == "c1" else s
        for s in specs
    ]
    cfg_ov = make_config(specs_override, weight_norm="none")
    model_ov = eqx.tree_at(
        lambda m: (m.nodes["c0"].op_rec.weight, m.nodes["c1"].op_rec.weight),
        GraphModel(cfg_ov, key=KEY),
        (model.nodes["c1"].op_rec.weight, model.nodes["c1"].op_rec.weight),
    )
    clipped_ov = normalise_weights(model_ov)
    assert jnp.allclose(clipped_ov.nodes["c0"].op_rec.weight, model_ov.nodes["c0"].op_rec.weight)
    assert float(conv_spectral_norm(clipped_ov.nodes["c1"].op_rec.weight)) == pytest.approx(0.95, abs=0.02)

    # Checkpoint save/load round-trip + backwards-compatible JSON dict omitting spectral_clip_*
    ckpt_dir = clipped.save_checkpoint(path=tmp_path / "spectral_clip_ckpt")
    loaded = GraphModel.load_checkpoint(ckpt_dir)
    assert loaded.model.config.weight_norm == "spectral_clip"
    assert loaded.model.config.spectral_clip_rec == 0.95
    assert loaded.model.config.spectral_clip_ff == 2.0
    assert loaded.model.config.spectral_clip_skip == 0.5

    import dataclasses
    raw_cfg = dataclasses.asdict(cfg)
    for k in ("spectral_clip_rec", "spectral_clip_ff", "spectral_clip_skip"):
        raw_cfg.pop(k)
    rebuilt = GraphModelConfig(**raw_cfg)
    assert rebuilt.spectral_clip_rec == 0.95
    assert rebuilt.spectral_clip_ff == 2.0
    assert rebuilt.spectral_clip_skip == 0.5


def test_conv_builder_defaults_and_dc_stability():
    from pc_nox.memory import make_recommended_conv_temporal_model
    from pc_nox.models.graph.weight_norm import conv_spectral_norm

    model, a_opt, meta = make_recommended_conv_temporal_model(
        obs_shape=(1, 16, 16),
        channels=(6, 4),
        core_dim=None,
        core_alpha=None,
        top_spatial=8,
        enable_dpc_modulator=False,
        return_metadata=True,
        key=KEY,
    )
    assert model.config.weight_norm == "spectral_clip"
    assert meta["weight_norm"] == "spectral_clip"

    # 150 steps on a DC-heavy sequence (uniform bg + moving bright 2x2 square)
    p_opt = optax.adamw(5e-3)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    step = make_train_step(p_opt, a_opt, n_infer_steps=8)

    def make_frame(t):
        y = (t // 12) % 14
        x = (t * 1) % 14
        f = jnp.zeros((1, 16, 16), dtype=jnp.float32)
        return jax.lax.dynamic_update_slice(f, jnp.ones((1, 2, 2), dtype=jnp.float32), (0, y, x))

    frames = jax.vmap(make_frame)(jnp.arange(150))
    states = zero_states(model, batch_size=1)

    @eqx.filter_jit
    def run_all(m, ost, st, seq):
        def body(carry, frame):
            mod, opst, prev = carry
            mod, opst, nxt, y_hat, *_ = step(mod, opst, {"obs": frame[None]}, states_prev=prev)
            mse = jnp.mean((y_hat["obs"][0] - frame) ** 2)
            return (mod, opst, nxt), mse
        (m, ost, st), mses = jax.lax.scan(body, (m, ost, st), seq)
        return m, st, mses

    model, states, mses = run_all(model, opt_state, states, frames)
    assert jnp.all(jnp.isfinite(mses))
    assert float(jnp.max(mses[20:])) < 0.15
    for name in ("c0", "c1"):
        assert float(conv_spectral_norm(model.nodes[name].op_rec.weight)) <= 0.96
        assert jnp.all(jnp.isfinite(states[name]))
        assert float(jnp.max(jnp.abs(states[name]))) <= 1.05


def test_tpch_conv_dense_stack_hierarchical_alphas_and_traces():
    cfg = make_tpch_conv_config(
        obs_shape=(1, 16, 16),
        channels=(6, 4),
        core_dim=16,
        dense_widths=(12, 10, 8),
        dense_fast_bottom_layers=1,
        max_delay=20.0,
        max_delay_bottom=4.0,
        top_spatial=8,
        config_kwargs={"bidirectional": True},
    )
    assert cfg.trace_mode == "accumulate"

    by_name = {s.name: s for s in cfg.node_specs}
    assert by_name["core"].parents == ()
    assert by_name["d0"].parents == ("core",)
    assert by_name["d1"].parents == ("d0",)
    assert by_name["d2"].parents == ("d1",)
    assert by_name["c0"].parents == ("d2",)
    assert by_name["c1"].parents == ("c0",)
    assert by_name["obs"].parents == ("c1",)

    assert by_name["core"].alpha[0] == pytest.approx(1.0 / 20.0)
    assert by_name["core"].alpha[-1] == pytest.approx(1.0)
    assert by_name["d0"].alpha[0] == pytest.approx((1.0 / 20.0 * 1.0 / 4.0) ** 0.5)
    assert by_name["d0"].alpha[-1] == pytest.approx(1.0)
    assert by_name["d1"].alpha[0] == pytest.approx(1.0 / 4.0)
    assert by_name["d1"].alpha[-1] == pytest.approx(1.0)
    assert by_name["d2"].alpha is None
    assert by_name["c0"].alpha is None
    assert by_name["c1"].alpha is None

    model = GraphModel(cfg, key=KEY)
    elig = model.zero_eligibility_state()
    assert set(elig.keys()) == {"core", "d0", "d1"}

    p_opt = optax.adam(1e-3)
    a_opt = optax.adam(1e-2)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    step = make_train_step_traced(p_opt, a_opt, n_infer_steps=4)

    states = zero_states(model, batch_size=1)
    elig_b = zero_eligibility(model, batch_size=1)
    for t in range(2):
        obs = {"obs": jr.normal(jr.fold_in(KEY, t), (1, 1, 16, 16))}
        model, opt_state, elig_b, states, y_hat, *_ = step(
            model, opt_state, elig_b, obs, states_prev=states
        )
        assert y_hat["obs"].shape == (1, 1, 16, 16)
        assert jnp.all(jnp.isfinite(y_hat["obs"]))
    for name in ("core", "d0", "d1"):
        assert float(jnp.max(jnp.abs(elig_b[name]["op_rec.weight"]))) > 0.0


def test_tpch_conv_dense_stack_leaky_top_and_inner_skips():
    specs = make_tpch_conv_specs(
        obs_shape=(1, 16, 16),
        channels=(6, 4, 4),
        core_dim=12,
        dense_widths=(12, 12, 12),
        dense_leaky_top_layers=2,
        max_delay=10.0,
        alpha_max=0.9,
        dense_skip_span=2,
        skip_span=2,
        top_spatial=8,
        highway_every=2,
    )
    by_name = {s.name: s for s in specs}
    assert by_name["core"].alpha[0] == pytest.approx(0.1)
    assert by_name["core"].alpha[-1] == pytest.approx(0.9)
    assert by_name["d0"].alpha[0] == pytest.approx(0.1)
    assert by_name["d0"].alpha[-1] == pytest.approx(0.9)
    assert by_name["d1"].alpha is None
    assert by_name["d2"].alpha is None
    # Inner aux skip on dense chain: d0 -> d2_aux1 -> d2 (regular parent)
    assert "d2_aux1" in by_name
    assert by_name["d2_aux1"].skip_parents == ("d0",)
    assert "d2_aux1" in by_name["d2"].parents
    # Outer aux skip on conv chain: c0 -> c2_aux1 -> c2 (skip_parents)
    assert "c2_aux1" in by_name
    assert by_name["c2_aux1"].skip_parents == ("c0",)
    assert "c2_aux1" in by_name["c2"].skip_parents
    # Highways count across core, d0..d2, c0..c2
    assert "obs" in by_name["core"].highway_from_td
    assert "obs" in by_name["d1"].highway_from_td
    assert "obs" in by_name["c0"].highway_from_td
    assert "obs" in by_name["c2"].highway_from_td


def test_tpch_conv_dense_stack_validation_errors():
    with pytest.raises(ValueError, match="dense_widths requires core_dim"):
        make_tpch_conv_specs(obs_shape=(1, 8, 8), channels=(4,), core_dim=None, dense_widths=(8,))
    with pytest.raises(ValueError, match="positive ints"):
        make_tpch_conv_specs(obs_shape=(1, 8, 8), channels=(4,), core_dim=8, dense_widths=(0,))
    with pytest.raises(ValueError, match="cannot combine"):
        make_tpch_conv_specs(
            obs_shape=(1, 8, 8),
            channels=(4,),
            core_dim=8,
            dense_widths=(8,),
            dense_leaky_top_layers=1,
            dense_fast_bottom_layers=0,
        )
    with pytest.raises(ValueError, match="core_alpha must be None or 'log_spaced'"):
        make_tpch_conv_specs(
            obs_shape=(1, 8, 8),
            channels=(4,),
            core_dim=8,
            core_alpha=0.5,
            dense_widths=(8,),
            dense_fast_bottom_layers=0,
        )
    with pytest.raises(ValueError, match="dense_skip_span requires dense_widths"):
        make_tpch_conv_specs(obs_shape=(1, 8, 8), channels=(4,), core_dim=8, dense_skip_span=2)


def test_build_conv_temporal_system_with_dense_stack():
    from pc_nox.memory import build_conv_temporal_system

    system = build_conv_temporal_system(
        obs_shape=(1, 16, 16),
        channels=(6, 4),
        core_dim=12,
        dense_widths=(10, 8),
        dense_fast_bottom_layers=0,
        max_delay=20.0,
        max_delay_bottom=4.0,
        top_spatial=8,
        enable_dpc_modulator=True,
        enable_titans_hope=True,
        enable_wmcahn=True,
        param_optim=optax.adamw(1e-3),
        n_infer_steps=5,
        key=KEY,
    )
    pyramid_names = [p["name"] for p in system.metadata["model_defaults"]["conv_pyramid"]]
    assert pyramid_names == ["core", "d0", "d1", "c0", "c1", "obs"]
    assert set(system.hier_state.eligibility.keys()) == {"core", "d0", "d1"}
    assert system.metadata["model_defaults"]["dense_widths"] == [10, 8]
    assert system.metadata["model_defaults"]["dense_fast_bottom_layers"] == 0
    assert system.metadata["model_defaults"]["max_delay_bottom"] == 4.0

    opt_state = optax.adamw(1e-3).init(eqx.filter(system.model, eqx.is_array))
    model, hier = system.model, system.hier_state
    for t in range(2):
        obs = {"obs": jr.normal(jr.fold_in(KEY, t), (1, 16, 16))}
        model, opt_state, hier, info = system.step_fn(
            model, hier, obs, param_opt_state=opt_state, key=jr.fold_in(KEY, 100 + t)
        )
        assert jnp.isfinite(info["combined_mse"])
        assert jnp.isfinite(info["energy_after"])


def test_tpch_conv_k_basis_modulation_and_auto_action_selection():
    """Verify fused K-basis spatial modulation on TpchConvNode, spectral_clip compatibility,
    and automatic selection of mod_mode='basis' when action_dim > 0 in build_conv_temporal_system."""
    from pc_nox.memory import build_conv_temporal_system

    sys_act = build_conv_temporal_system(
        obs_shape=(3, 16, 16),
        channels=(6, 4),
        core_dim=12,
        top_spatial=4,
        action_dim=4,
        intero_dim=2,
        bidirectional=True,
        enable_dpc_modulator=True,
        enable_titans_hope=False,
        enable_wmcahn=False,
        param_optim=optax.adam(1e-3),
        n_infer_steps=4,
        key=KEY,
    )
    assert sys_act.metadata["model_defaults"]["mod_mode"] == "basis"
    assert sys_act.model.nodes["c0"].mod_mode == "basis"
    assert sys_act.model.nodes["c1"].op_rec_bases is not None
    assert len(sys_act.model.nodes["c1"].op_rec_bases) == 4  # K=5 bases total (op_rec + 4 extra)

    # Verify weight_norm="spectral_clip" + step_fn run cleanly with dotted op_rec_bases.{k}.weight paths!
    opt_st = optax.adam(1e-3).init(eqx.filter(sys_act.model, eqx.is_array))
    m, h = sys_act.model, sys_act.hier_state
    for t in range(3):
        obs = {"obs": jr.normal(jr.fold_in(KEY, t), (3, 16, 16)), "intero": jnp.asarray([0.1, 0.5])}
        ctrl = jax.nn.one_hot(t % 4, 4)
        m, opt_st, h, info = sys_act.step_fn(
            m, h, obs, param_opt_state=opt_st, control_input=ctrl, key=jr.fold_in(KEY, 200 + t),
        )
        assert jnp.isfinite(info["combined_mse"])

    # Passive system (action_dim=0) retains default mod_mode='gain' for backwards compatibility
    sys_passive = build_conv_temporal_system(
        obs_shape=(1, 16, 16), channels=(6, 4), core_dim=12, top_spatial=4,
        action_dim=0, enable_titans_hope=False, enable_wmcahn=False, n_infer_steps=3, key=KEY,
    )
    assert sys_passive.metadata["model_defaults"]["mod_mode"] == "gain"
    assert sys_passive.model.nodes["c0"].op_rec_bases is None
