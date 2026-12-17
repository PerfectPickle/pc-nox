"""Tests for DPC-style K-basis, low-rank, and gain-modulated transition operators
(`nodes/modulation.py`) integrated into `TpchControlNode`, `TpchHiddenNode`,
`GraphModel`, tPC-E eligibility traces, depth-scaling features, checkpointing,
and `add_k_bases`.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.core.eligibility import log_spaced_alphas
from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec
from pc_nox.models.graph.future_runners import StateHistory, make_future_train_step_traced
from pc_nox.models.graph.nodes.base import NodeInputs
from pc_nox.models.graph.nodes.modulation import HyperNet, ModulatedLinear
from pc_nox.models.graph.nodes.tpch import TpchControlNode, TpchHiddenNode
from pc_nox.models.graph.runners import (
    make_eval_run,
    make_train_run,
    make_train_run_traced,
    zero_states,
)
from pc_nox.utils.node_specs import (
    add_k_bases,
    make_config,
    make_tpch_specs,
)

KEY = jr.PRNGKey(0)


def allclose(a, b, rtol=1e-5, atol=1e-5):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


# =========================================================================== #
# 1. HyperNet & ModulatedLinear unit tests
# =========================================================================== #

@pytest.mark.parametrize("hidden_dim", [None, 8])
@pytest.mark.parametrize("norm", ["softmax", "none", "tanh", "gain_tanh", "gain_linear"])
def test_hypernet_init_and_forward(hidden_dim, norm):
    K = 4
    net = HyperNet(in_dim=6, out_dim=K, hidden_dim=hidden_dim, norm=norm, key=KEY)
    z0 = jnp.zeros((6,))
    w0 = net(z0)
    assert w0.shape == (K,)
    assert jnp.all(jnp.isfinite(w0))

    if norm == "softmax":
        assert allclose(jnp.sum(w0), 1.0)
        assert allclose(w0, jnp.full((K,), 1.0 / K), atol=1e-2)
    elif norm in ("none", "tanh"):
        assert allclose(w0, jnp.full((K,), 1.0 / K), atol=1e-2)
    else:
        assert allclose(w0, jnp.ones((K,)), atol=1e-2)

    m = jr.normal(jr.PRNGKey(1), (6,))
    wm = net(m)
    assert wm.shape == (K,)
    assert jnp.all(jnp.isfinite(wm))
    if norm == "softmax":
        assert allclose(jnp.sum(wm), 1.0)
    elif norm == "tanh":
        assert bool(jnp.all(jnp.abs(wm) <= 1.0))

    entries = net.weight_entries("mod_net")
    expected_len = 1 if hidden_dim is None else 2
    assert len(entries) == expected_len
    assert all(e.tag == "ff" for e in entries)


def test_hypernet_validation():
    with pytest.raises(ValueError, match="in_dim"):
        HyperNet(0, 4, key=KEY)
    with pytest.raises(ValueError, match="out_dim"):
        HyperNet(4, 0, key=KEY)
    with pytest.raises(ValueError, match="hidden_dim"):
        HyperNet(4, 4, hidden_dim=0, key=KEY)
    with pytest.raises(ValueError, match="norm"):
        HyperNet(4, 4, norm="bad", key=KEY)
    with pytest.raises(ValueError, match="temperature"):
        HyperNet(4, 4, temperature=0.0, key=KEY)


@pytest.mark.parametrize("mode", ["basis", "low_rank", "gain"])
@pytest.mark.parametrize("use_bias", [False, True])
def test_modulated_linear_exact_math(mode, use_bias):
    in_sz, out_sz, K, r = 5, 4, 3, 2
    op = ModulatedLinear(in_sz, out_sz, num_bases=K, mode=mode, rank=r, use_bias=use_bias, key=KEY)
    x = jr.normal(jr.PRNGKey(1), (in_sz,))
    w = jr.normal(jr.PRNGKey(2), (op.mod_dim,))

    y = op(x, w)
    assert y.shape == (out_sz,)

    if mode == "basis":
        expected = sum(w[k] * (op.bases[k] @ x) for k in range(K))
    elif mode == "low_rank":
        expected = op.base @ x + sum(w[k] * (op.factors_a[k] @ (op.factors_b[k] @ x)) for k in range(K))
    else:
        expected = op.base @ (w * x)
    if use_bias:
        expected = expected + op.bias

    assert allclose(y, expected, atol=1e-6)


# =========================================================================== #
# 2. TpchControlNode & TpchHiddenNode modulation unit tests
# =========================================================================== #

def test_unmodulated_default_is_plain_linear():
    ctrl = TpchControlNode(own_size=6, input_size=3, key=KEY)
    hid = TpchHiddenNode(own_size=6, parent_size=4, key=KEY)
    assert not ctrl.is_modulated
    assert not hid.is_modulated
    assert isinstance(ctrl.op_rec, eqx.nn.Linear)
    assert isinstance(ctrl.op_in, eqx.nn.Linear)
    assert isinstance(hid.op_rec, eqx.nn.Linear)
    assert isinstance(hid.op_parents_prev, eqx.nn.Linear)
    assert isinstance(hid.op_parents_curr, eqx.nn.Linear)
    assert ctrl.mod_net is None and hid.mod_net is None


@pytest.mark.parametrize("mod_source", ["parents_curr", "parents_prev", "own_prev"])
@pytest.mark.parametrize("mod_channels", [("rec",), ("rec", "parents_prev"), ("rec", "parents_prev", "parents_curr")])
def test_tpch_hidden_node_sources_and_channels(mod_source, mod_channels):
    node = TpchHiddenNode(
        own_size=5, parent_size=4, num_bases=3,
        mod_source=mod_source, mod_channels=mod_channels, mod_norm="softmax",
        key=KEY,
    )
    assert node.is_modulated
    assert node.mod_source == mod_source
    assert node.mod_channels == mod_channels

    inp = NodeInputs(
        own_prev=jr.normal(jr.PRNGKey(1), (5,)),
        parents_prev=jr.normal(jr.PRNGKey(2), (4,)),
        parents_curr=jr.normal(jr.PRNGKey(3), (4,)),
    )
    out = node.predict(inp)
    assert out.predictions["td"].shape == (5,)
    assert jnp.all(jnp.isfinite(out.predictions["td"]))

    w_map = node.modulation_weights(inp)
    assert set(w_map.keys()) == set(mod_channels)
    for w in w_map.values():
        assert w.shape == (3,)
        assert allclose(jnp.sum(w), 1.0)


@pytest.mark.parametrize("mod_source", ["own_prev", "control_input"])
@pytest.mark.parametrize("mod_mode", ["basis", "low_rank", "gain"])
def test_tpch_control_node_modulation_modes(mod_source, mod_mode):
    node = TpchControlNode(
        own_size=5, input_size=3, num_bases=3,
        mod_mode=mod_mode, mod_rank=2, mod_source=mod_source,
        mod_channels=("rec", "in"), key=KEY,
    )
    assert node.is_modulated
    inp = NodeInputs(
        own_prev=jr.normal(jr.PRNGKey(1), (5,)),
        control_input=jr.normal(jr.PRNGKey(2), (3,)),
    )
    out = node.predict(inp)
    assert out.predictions["td"].shape == (5,)
    assert jnp.all(jnp.isfinite(out.predictions["td"]))


def test_modulation_validation_errors():
    # control_input source without input_size > 0
    with pytest.raises(ValueError, match="mod_source"):
        TpchControlNode(own_size=4, input_size=0, num_bases=3, mod_source="control_input", key=KEY)
    # "in" channel without input_size > 0
    with pytest.raises(ValueError, match="mod_channels"):
        TpchControlNode(own_size=4, input_size=0, num_bases=3, mod_channels=("rec", "in"), key=KEY)
    # invalid norm for gain mode
    with pytest.raises(ValueError, match="mod_norm"):
        TpchHiddenNode(own_size=4, parent_size=4, mod_mode="gain", mod_norm="softmax", key=KEY)
    # invalid norm for basis mode
    with pytest.raises(ValueError, match="mod_norm"):
        TpchHiddenNode(own_size=4, parent_size=4, num_bases=3, mod_norm="gain_tanh", key=KEY)


# =========================================================================== #
# 3. Exact eligibility-trace equivalence at alpha = 1
# =========================================================================== #

@pytest.mark.parametrize("mod_mode", ["basis", "low_rank", "gain"])
@pytest.mark.parametrize("trace_mode", ["readout", "accumulate"])
def test_traced_grad_equals_exact_param_grad_at_alpha_one(mod_mode, trace_mode):
    """At alpha = 1.0, `param_grad_traced` must match `param_grad` identically
    for every modulated mode (`basis`, `low_rank`, `gain`) and both trace modes."""
    specs = make_tpch_specs(obs_dim=4, num_hidden=2, min_width=5, alpha=1.0)
    specs = add_k_bases(
        specs, "core", num_bases=3, mod_mode=mod_mode, mod_rank=2,
        mod_channels=("rec", "in"), mod_source="control_input",
    )
    specs = add_k_bases(
        specs, ["h0", "h1"], num_bases=3, mod_mode=mod_mode, mod_rank=2,
        mod_channels=("rec", "parents_prev", "parents_curr"), mod_source="parents_curr",
    )
    cfg = make_config(
        specs, input_size=3, td_act_fn="tanh",
        orthogonal_penalty=0.05, orthogonal_scope="rec",
        weight_decay=0.01, weight_decay_scope="ff",
        trace_mode=trace_mode,
    )
    m = GraphModel(cfg, key=KEY)

    sp = {k: jr.normal(jr.fold_in(KEY, i + 10), v.shape) for i, (k, v) in enumerate(GraphModel.zero_activities(cfg).items())}
    sc = {k: jr.normal(jr.fold_in(KEY, i + 30), v.shape) for i, (k, v) in enumerate(GraphModel.zero_activities(cfg).items())}
    obs = {"obs": jr.normal(jr.PRNGKey(99), (4,))}
    ci = jr.normal(jr.PRNGKey(100), (3,))

    g_exact = m.param_grad(sp, sc, obs, control_input=ci)
    elig0 = m.zero_eligibility_state()
    elig1 = m.update_eligibility_state(elig0, sp, sc, control_input=ci, observation=obs)
    g_traced = m.param_grad_traced(elig1, sp, sc, obs, control_input=ci)

    leaves_e = jax.tree_util.tree_leaves(eqx.filter(g_exact, eqx.is_array))
    leaves_t = jax.tree_util.tree_leaves(eqx.filter(g_traced, eqx.is_array))
    assert len(leaves_e) == len(leaves_t)
    for le, lt in zip(leaves_e, leaves_t):
        assert allclose(le, lt, rtol=1e-4, atol=1e-5)


def test_per_unit_vector_alpha_with_k_bases():
    """Stage-1 log-spaced per-unit vector alpha + accumulate traces work on modulated nodes."""
    specs = make_tpch_specs(
        obs_dim=4, num_hidden=2, min_width=6,
        leaky_top_layers=2, max_delay=12,
    )
    specs = add_k_bases(specs, ["core", "h0", "h1"], num_bases=3, mod_channels=("rec",))
    cfg = make_config(specs, td_act_fn="tanh", trace_mode="accumulate", orthogonal_penalty=0.05)
    m = GraphModel(cfg, key=KEY)

    p_opt = optax.adam(1e-3)
    a_opt = optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))
    train_run = make_train_run_traced(p_opt, a_opt, n_infer_steps=5, run_length=6)
    obs_seq = {"obs": jr.normal(jr.PRNGKey(7), (6, 2, 4))}
    m2, opt_state2, elig, states, y_b, y_a, e_b, e_a, _ = train_run(m, opt_state, obs_seq)
    assert jnp.all(jnp.isfinite(e_a))


# =========================================================================== #
# 4. GraphModel feature compatibility (bPC, HEP, skips, RMSNorm, weight_norm,
#    Meta-PCN, Diffrax, future_runners, checkpointing)
# =========================================================================== #

@pytest.mark.parametrize("mod_mode", ["basis", "low_rank", "gain"])
def test_full_feature_stack_and_checkpoint_roundtrip(tmp_path, mod_mode):
    specs = make_tpch_specs(
        obs_dim=6, num_hidden=3, min_width=6,
        bidirectional=True,
        highway_every=2,
        skip_span=2, skip_placement="inner",
        leaky_top_layers=1, max_delay=10,
    )
    specs = add_k_bases(
        specs, ["h0", "h1", "h2"], num_bases=3, mod_mode=mod_mode, mod_rank=2,
        mod_hidden=8, mod_channels=("rec",),
    )
    cfg = make_config(
        specs, input_size=2,
        bidirectional=True,
        highway_alpha=0.05,
        activity_norm="none",
        weight_norm="variance",
        orthogonal_penalty=0.02,
        trace_mode="accumulate",
    )
    m = GraphModel(cfg, key=KEY)

    p_opt = optax.adam(1e-3)
    a_opt = optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))

    # Future traced runner step
    horizons = (1, 3)
    step = make_future_train_step_traced(p_opt, a_opt, n_infer_steps=4, horizons=horizons)
    hist = StateHistory(m, horizons, batch_size=2)
    states = zero_states(m, batch_size=2)
    elig = m.zero_eligibility_state()
    elig = jax.tree_util.tree_map(lambda z: jnp.broadcast_to(z, (2,) + z.shape).copy(), elig)
    for t in range(4):
        obs_t = {"obs": jr.normal(jr.PRNGKey(20 + t), (2, 6))}
        ci_t = jr.normal(jr.PRNGKey(40 + t), (2, 2))
        anchors, valid = hist.anchors()
        m, opt_state, elig, states, *_, fut_losses = step(
            m, opt_state, elig, obs_t, anchors, valid, states_prev=states, control_input=ci_t
        )
        hist.push(states)
    assert all(jnp.all(jnp.isfinite(v)) for v in fut_losses.values())

    # RMSNorm compatibility check (single-step settle + param_grad)
    cfg_rms = make_config(specs, input_size=2, bidirectional=True, activity_norm="rms", trace_mode="accumulate")
    m_rms = GraphModel(cfg_rms, key=KEY)
    sp_rms = GraphModel.zero_activities(cfg_rms)
    obs_rms = {"obs": jr.normal(jr.PRNGKey(33), (6,))}
    ci_rms = jr.normal(jr.PRNGKey(34), (2,))
    s_rms = m_rms.settle_scan(a_opt, sp_rms, obs_rms, control_input=ci_rms, n_steps=3)
    g_rms = m_rms.param_grad(sp_rms, s_rms, obs_rms, control_input=ci_rms)
    assert all(jnp.all(jnp.isfinite(v)) for v in s_rms.values())
    assert all(jnp.all(jnp.isfinite(v)) for v in jax.tree_util.tree_leaves(eqx.filter(g_rms, eqx.is_array)))

    # Checkpoint save & reload roundtrip
    ckpt = m.save_checkpoint(path=str(tmp_path / f"ckpt_{mod_mode}"), opt_state=opt_state)
    m_loaded, *_ = GraphModel.load_checkpoint(ckpt, optim=p_opt)
    assert m_loaded.config == m.config

    sp_single = GraphModel.zero_activities(cfg)
    obs_single = {"obs": jr.normal(jr.PRNGKey(55), (6,))}
    ci_single = jr.normal(jr.PRNGKey(56), (2,))
    s1 = m.init_activities(sp_single, ci_single, obs_single)
    s2 = m_loaded.init_activities(sp_single, ci_single, obs_single)
    for k in s1:
        assert allclose(s1[k], s2[k], atol=1e-6)


def test_meta_pcn_and_diffrax_compatibility():
    specs = make_tpch_specs(obs_dim=4, num_hidden=2, min_width=4)
    specs = add_k_bases(specs, ["h0", "h1"], num_bases=3, mod_channels=("rec",))
    cfg = make_config(specs, energy="meta", td_act_fn="tanh")
    m = GraphModel(cfg, key=KEY)

    sp = GraphModel.zero_activities(cfg)
    obs = {"obs": jr.normal(jr.PRNGKey(1), (4,))}
    s_scan = m.settle_scan(optax.sgd(0.1), sp, obs, n_steps=5)
    assert all(jnp.all(jnp.isfinite(v)) for v in s_scan.values())

    # Diffrax settling on plain PC energy with K-bases
    cfg_pc = make_config(specs, energy="pc", td_act_fn="tanh")
    m_pc = GraphModel(cfg_pc, key=KEY)
    s_ode = m_pc.settle_diffrax(sp, obs, max_t1=2.0, n_save=5)
    assert all(jnp.all(jnp.isfinite(v)) for v in s_ode.values())


# =========================================================================== #
# 5. Online learning smoke test on control-modulated switching dynamics
# =========================================================================== #

def test_online_control_modulated_switching_learns():
    """Control-modulated K-basis tPC-H learns 2 opposite shift regimes online."""
    width = 8
    xs = np.arange(width, dtype=np.float32)

    def make_seq(n_steps, seed):
        rng = np.random.default_rng(seed)
        frames = np.zeros((n_steps, width), dtype=np.float32)
        ctrls = np.zeros((n_steps, 2), dtype=np.float32)
        pos = 2.0
        reg = 0
        for t in range(n_steps):
            if t > 0 and t % 10 == 0:
                reg = 1 - reg
            d = np.minimum(np.abs(xs - pos), width - np.abs(xs - pos))
            frames[t] = np.exp(-0.5 * (d / 1.0) ** 2)
            ctrls[t, reg] = 1.0
            pos = (pos + (1.0 if reg == 0 else -1.0)) % width
        return jnp.asarray(frames)[:, None, :], jnp.asarray(ctrls)[:, None, :]

    train_f, train_c = make_seq(300, seed=0)
    test_f, test_c = make_seq(80, seed=1)

    specs = make_tpch_specs(obs_dim=width, num_hidden=1, min_width=12)
    specs = add_k_bases(specs, "core", num_bases=2, mod_source="control_input", mod_channels=("rec",))
    specs = add_k_bases(specs, "h", num_bases=2, mod_source="parents_curr", mod_channels=("rec",))
    cfg = make_config(specs, input_size=2, td_act_fn="tanh", orthogonal_penalty=0.05)

    m = GraphModel(cfg, key=jr.PRNGKey(0))
    p_opt, a_opt = optax.adam(3e-3), optax.sgd(0.15)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))

    eval_run = make_eval_run(a_opt, n_infer_steps=10, run_length=80)
    train_run = make_train_run(p_opt, a_opt, n_infer_steps=10, run_length=50)

    _, yb0, *_ = eval_run(m, {"obs": test_f}, control_inputs=test_c)
    mse0 = float(jnp.mean((yb0["obs"][10:] - test_f[10:]) ** 2))

    states = zero_states(m, batch_size=1)
    for start in range(0, 300, 50):
        m, opt_state, states, *_ = train_run(
            m, opt_state, {"obs": train_f[start:start + 50]},
            states_prev=states, control_inputs=train_c[start:start + 50],
        )

    _, yb1, *_ = eval_run(m, {"obs": test_f}, control_inputs=test_c)
    mse1 = float(jnp.mean((yb1["obs"][10:] - test_f[10:]) ** 2))
    assert jnp.isfinite(mse1)
    assert mse1 < 0.35 * mse0
