"""Tests for Meta-PCN energy strategies (`"meta"`, `"meta_ce"`) and
Variance-Based Weight Normalisation (`weight_norm.py`).

Reference: Ha et al., "Stable and Scalable Deep Predictive Coding Networks with
Meta-Prediction Errors" (ICLR 2026), Sec. 4.1 (meta-PE inference & learning),
Sec. 4.2 (variance-based weight normalisation), Alg. 1, App. D & F.

Covers:
  1. Meta-PCN inference gradient matches exact linearised stationarity map
     F_tilde_l(z) = (z_l - c_l) - W_l^T D(h_{l+1}^(0)) (z_{l+1} - c_{l+1})
     for both "meta" (MSE) and "meta_ce" (cross-entropy) outputs
  2. Meta-PCN parameter gradient (`param_grad(..., states_init=z0)`) matches
     exact paper Eq. (27): plain PC / CE loss against frozen forward pass
     f(z^(0); theta), with no second derivatives through coupling term
  3. Coverage across PcnNode, PcnConvNode, TpchControlNode/TpchHiddenNode
     (including leaky alpha derivative scaling), bidirectional paths with
     per-path precisions, settle_scan, settle_diffrax, and validation
  4. Variance-based weight normalisation (`weight_norm.py`): exact formula
     W <- W / ((sqrt(m) + sqrt(n)) * sigma_w), spectral norm near 1, dense and
     4-D conv kernels, biases/prior/Gain untouched, scopes ("all"/"rec"/"ff"),
     per-node overrides, update_params & runner integration, JSON round-trip
  5. End-to-end training with Meta-PCN + variance weight norm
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
from pc_nox.models.graph.nodes.base import NodeBase, NodeInputs, NodePrediction
from pc_nox.models.graph.runners import make_eval_step, make_train_step
from pc_nox.models.graph.validation import validate_pairings
from pc_nox.models.graph.weight_norm import normalise_weights, variance_norm_scale

KEY = jr.PRNGKey(0)


def allclose(a, b, rtol=1e-5, atol=1e-6):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


def meta_chain_config(output_energy="meta", weight_norm="none", **kw):
    return GraphModelConfig(
        node_specs=(
            NodeSpec("x", "input", (6,), clamped=True),
            NodeSpec("h0", "pcn", 5, parents=("x",), td_act_fn="tanh"),
            NodeSpec("h1", "pcn", 4, parents=("h0",), td_act_fn="tanh"),
            NodeSpec("y", "pcn", 3, parents=("h1",), clamped=True,
                     energy=output_energy, td_act_fn="identity"),
        ),
        energy="meta",
        weight_norm=weight_norm,
        **kw,
    )


# =========================================================================== #
# 1. Meta-PCN inference gradient == exact linearised stationarity map (Sec. 4.1)
# =========================================================================== #

@pytest.mark.parametrize("output_energy", ["meta", "meta_ce"])
def test_meta_inference_gradient_matches_exact_linearised_stationarity_map(output_energy):
    """At any state z, grad_{z_l} E_meta(z; frozen(z^(0))) must equal the paper's
    exact linearised stationarity map F_tilde_l(z)."""
    m = GraphModel(meta_chain_config(output_energy=output_energy), key=KEY)
    x = jr.normal(jr.PRNGKey(1), (6,))
    y = jax.nn.one_hot(2, 3) if output_energy == "meta_ce" else jr.normal(jr.PRNGKey(2), (3,))
    obs = {"x": x, "y": y}

    # Linearisation point z^(0) = feedforward init
    z0 = m.init_activities({}, None, obs)
    frozen = m.frozen_context({}, z0, obs)

    # Evaluate gradient at a DIFFERENT perturbed state z (so c_l != z_l and h_l != h_l^(0))
    z = {
        "h0": z0["h0"] + jr.normal(jr.PRNGKey(3), (5,)) * 0.4,
        "h1": z0["h1"] + jr.normal(jr.PRNGKey(4), (4,)) * 0.4,
    }
    got = jax.grad(lambda s: m.energy_fn({}, s, obs, frozen=frozen))(z)

    # Hand-computed frozen quantities at z^(0)
    n = m.nodes
    h0_pre0 = n["h0"].op_td(x)
    c_h0 = jnp.tanh(h0_pre0)
    h1_pre0 = n["h1"].op_td(z0["h0"])
    c_h1 = jnp.tanh(h1_pre0)
    d_h1 = 1.0 - jnp.tanh(h1_pre0) ** 2        # sech^2(h1^(0))
    c_y = n["y"].op_td(z0["h1"])

    delta_h0 = z["h0"] - c_h0
    delta_h1 = z["h1"] - c_h1

    expected_h0 = delta_h0 - n["h1"].op_td.weight.T @ (d_h1 * delta_h1)
    if output_energy == "meta":
        delta_y = y - c_y                      # linear readout -> phi' = 1
        expected_h1 = delta_h1 - n["y"].op_td.weight.T @ delta_y
    else:
        expected_h1 = delta_h1 + n["y"].op_td.weight.T @ (jax.nn.softmax(c_y) - y)

    assert allclose(got["h0"], expected_h0)
    assert allclose(got["h1"], expected_h1)


def test_meta_inference_gradient_is_strictly_affine_in_states():
    """Because c and D^(0) are frozen, grad_z E_meta is linear in z:
    grad(z_a + z_b) - grad(0) == (grad(z_a) - grad(0)) + (grad(z_b) - grad(0))."""
    m = GraphModel(meta_chain_config("meta"), key=KEY)
    obs = {"x": jr.normal(jr.PRNGKey(1), (6,)), "y": jr.normal(jr.PRNGKey(2), (3,))}
    z0 = m.init_activities({}, None, obs)
    frozen = m.frozen_context({}, z0, obs)
    g = lambda s: jax.grad(lambda st: m.energy_fn({}, st, obs, frozen=frozen))(s)

    zero = {"h0": jnp.zeros(5), "h1": jnp.zeros(4)}
    za = {"h0": jr.normal(jr.PRNGKey(5), (5,)), "h1": jr.normal(jr.PRNGKey(6), (4,))}
    zb = {"h0": jr.normal(jr.PRNGKey(7), (5,)), "h1": jr.normal(jr.PRNGKey(8), (4,))}
    zsum = {k: za[k] + zb[k] for k in za}

    g0, ga, gb, gsum = g(zero), g(za), g(zb), g(zsum)
    for k in za:
        assert allclose(gsum[k] - g0[k], (ga[k] - g0[k]) + (gb[k] - g0[k]), rtol=1e-4, atol=1e-5)


def test_meta_energy_without_frozen_context_raises_clearly():
    m = GraphModel(meta_chain_config("meta"), key=KEY)
    obs = {"x": jnp.ones(6), "y": jnp.ones(3)}
    s0 = m.init_activities({}, None, obs)
    with pytest.raises(ValueError, match="needs a frozen context"):
        m.energy_fn({}, s0, obs)


# =========================================================================== #
# 2. Meta-PCN parameter learning == paper Eq. (27) / App. F
# =========================================================================== #

@pytest.mark.parametrize("output_energy", ["meta", "meta_ce"])
def test_meta_param_grad_matches_frozen_forward_pass_loss_eq27(output_energy):
    """Parameter learning differentiates L(theta) = sum 0.5 ||z^(T) - f(z^(0); theta)||^2
    (with CE on f_y(z_{h1}^(0); theta) for meta_ce), never differentiating through D^(0)."""
    m = GraphModel(meta_chain_config(output_energy=output_energy), key=KEY)
    x = jr.normal(jr.PRNGKey(1), (6,))
    y = jax.nn.one_hot(1, 3) if output_energy == "meta_ce" else jr.normal(jr.PRNGKey(2), (3,))
    obs = {"x": x, "y": y}

    z0 = m.init_activities({}, None, obs)
    zT = m.settle_scan(optax.sgd(0.1), {}, obs, n_steps=8, states_init=z0)
    got = m.param_grad({}, zT, obs, states_init=z0)

    def ref_loss(mod):
        n = mod.nodes
        l_h0 = 0.5 * jnp.sum((zT["h0"] - jnp.tanh(n["h0"].op_td(x))) ** 2)
        l_h1 = 0.5 * jnp.sum((zT["h1"] - jnp.tanh(n["h1"].op_td(z0["h0"]))) ** 2)
        logits = n["y"].op_td(z0["h1"])
        if output_energy == "meta":
            l_y = 0.5 * jnp.sum((y - logits) ** 2)
        else:
            l_y = -jnp.sum(y * jax.nn.log_softmax(logits))
        return l_h0 + l_h1 + l_y

    expected = eqx.filter_grad(ref_loss)(m)
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected)):
        assert allclose(a, b)


# =========================================================================== #
# 3. Meta-PCN across conv, leaky tPC-H, bidirectional, diffrax, validation
# =========================================================================== #

def test_meta_pcn_leaky_tpch_scales_frozen_derivative_by_alpha():
    alpha = 0.3
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 4, alpha=alpha),
            NodeSpec("h", "tpch_hidden", 5, parents=("core",), alpha=alpha),
            NodeSpec("obs", "tpch_obs", 3, parents=("h",), clamped=True),
        ),
        energy="meta",
    )
    m = GraphModel(cfg, key=KEY)
    prev = {"core": jr.normal(jr.PRNGKey(1), (4,)), "h": jr.normal(jr.PRNGKey(2), (5,))}
    obs = {"obs": jr.normal(jr.PRNGKey(3), (3,))}
    z0 = m.init_activities(prev, None, obs)
    frozen = m.frozen_context(prev, z0, obs)

    # Check frozen d0 on leaky hidden node == alpha * (1 - tanh(pre)^2)
    preds0, _ = m.predict(prev, z0, None, obs)
    pre_h0 = preds0["h"].pre_activations["td"]
    assert allclose(frozen["h"]["td"].d0, alpha * (1.0 - jnp.tanh(pre_h0) ** 2))

    # Settle via both scan and diffrax cleanly
    s_scan = m.settle_scan(optax.sgd(0.05), prev, obs, n_steps=6, states_init=z0)
    s_ode = m.settle_diffrax(prev, obs, max_t1=1.0, steady_state_tol=None)
    assert all(jnp.all(jnp.isfinite(v)) for v in s_scan.values())
    assert all(jnp.all(jnp.isfinite(v)) for v in s_ode.values())


def test_meta_pcn_conv_and_bidirectional_with_precisions():
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("img", "input", (1, 8, 8), clamped=True, release=True,
                     bu_act_fn="identity", options={"bu_output_padding": 1}),
            NodeSpec("c1", "pcn_conv", (2, 4, 4), parents=("img",)),
            NodeSpec("y", "pcn", 3, parents=("c1",), clamped=True, release=True, td_act_fn="identity"),
        ),
        bidirectional=True,
        energy="meta",
        td_precision=1.0,
        bu_precision=0.05,
    )
    m = GraphModel(cfg, key=KEY)
    obs = {"img": jr.normal(jr.PRNGKey(1), (1, 8, 8)), "y": jr.normal(jr.PRNGKey(2), (3,))}
    z0 = m.init_activities({}, None, obs)
    frozen = m.frozen_context({}, z0, obs)
    assert set(frozen["img"]) == {"bu"}
    assert set(frozen["c1"]) == {"td", "bu"}
    assert set(frozen["y"]) == {"td"}

    settled, trace = m.settle_scan(optax.sgd(0.05), {}, obs, n_steps=5, return_layerwise=True, states_init=z0)
    assert trace.shape == (5, 3) and jnp.all(jnp.isfinite(trace))
    grads = m.param_grad({}, settled, obs, states_init=z0)
    assert all(jnp.all(jnp.isfinite(l)) for l in jax.tree_util.tree_leaves(grads))


def test_meta_validation_rules():
    # meta_ce with release=True rejected (loss against data)
    cfg_rel = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("y", "pcn", 3, parents=("x",), clamped=True, release=True, energy="meta_ce"),
    ))
    with pytest.raises(ValueError, match="loss against data"):
        GraphModel(cfg_rel, key=KEY)

    # meta_ce on bidirectional node rejected (only "td" allowed)
    cfg_bi = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 4, parents=("x",), energy="meta_ce", bidirectional=True),
        NodeSpec("y", "pcn", 3, parents=("h",), clamped=True),
    ))
    with pytest.raises(ValueError, match="cannot score"):
        GraphModel(cfg_bi, key=KEY)

    # meta on a node without pre-activations rejected
    class _NoPreAct(NodeBase):
        @property
        def state_shape(self): return (4,)
        @property
        def needs_parents_curr(self): return False
        def predict(self, inp): return NodePrediction({"td": jnp.zeros(4)})
        def weight_entries(self): return []

    cfg_np = GraphModelConfig(node_specs=(NodeSpec("n", "np", 4),), energy="meta")
    with pytest.raises(ValueError, match="needs pre-activations"):
        validate_pairings(cfg_np, {"n": _NoPreAct()}, ENERGY_REGISTRY)


# =========================================================================== #
# 4. Variance-based weight normalisation (weight_norm.py, Sec. 4.2)
# =========================================================================== #

def test_variance_norm_scale_formula_spectral_norm_and_zero_safety():
    W = jr.normal(KEY, (64, 128)) * 5.0
    scale = variance_norm_scale(W)
    expected = 1.0 / ((np.sqrt(64) + np.sqrt(128)) * float(jnp.std(W)))
    assert allclose(scale, expected)

    W_norm = W * scale
    # (sqrt(m) + sqrt(n)) * std(W_norm) == 1 identically
    assert np.isclose((np.sqrt(64) + np.sqrt(128)) * float(jnp.std(W_norm)), 1.0, atol=1e-5)
    # Random matrix theory prediction: spectral norm ||W_norm||_2 ≈ 1
    smax = float(jnp.linalg.svd(W_norm, compute_uv=False)[0])
    assert 0.85 < smax < 1.15

    # Constant (zero-std) matrix does not divide by zero
    Z = jnp.zeros((4, 4))
    assert jnp.isfinite(variance_norm_scale(Z))
    assert jnp.all(Z * variance_norm_scale(Z) == 0.0)


def test_normalise_weights_dense_conv_scopes_overrides_and_untouched_params():
    # No-op when weight_norm="none"
    m_off = GraphModel(meta_chain_config(weight_norm="none"), key=KEY)
    assert normalise_weights(m_off) is m_off

    # Mixed dense + conv + tpch (both rec & ff weights) + root prior + Gain
    specs = (
        NodeSpec("core", "tpch_control", 8),
        NodeSpec("h", "tpch_hidden", 6, parents=("core",)),
        NodeSpec("c", "pcn_conv", (4, 4, 4), parents=("h",), weight_norm="none"),  # per-node opt-out
        NodeSpec("c2", "pcn_conv", (2, 2, 2), parents=("c",)),
        NodeSpec("root_p", "pcn", 5),                                              # has prior
    )
    cfg = GraphModelConfig(node_specs=specs, weight_norm="variance", weight_norm_scope="all", activity_norm="rms")
    m = GraphModel(cfg, key=KEY)
    # Perturb bias, prior, and gain away from default so we verify they are untouched
    m = eqx.tree_at(lambda mod: mod.nodes["c2"].op_td.bias, m, jnp.full((2, 1, 1), 3.0))
    m = eqx.tree_at(lambda mod: mod.nodes["root_p"].prior, m, jnp.full((5,), 2.0))
    m = eqx.tree_at(lambda mod: mod.nodes["h"].activity_norms["parents_curr"].gain, m, jnp.full((8,), 4.0))

    m_norm = m.postprocess_params()

    # Check dense & conv weights of opted-in nodes now satisfy (sqrt(m) + sqrt(n)) * std(W) == 1
    for name in ("core", "h", "c2"):
        for entry in m_norm.nodes[name].weight_entries():
            mat = entry.matrix
            rows, cols = mat.shape
            assert np.isclose((np.sqrt(rows) + np.sqrt(cols)) * float(jnp.std(mat)), 1.0, atol=1e-5)

    # 4-D conv kernel keeps its 4-D shape
    assert m_norm.nodes["c2"].op_td.weight.shape == m.nodes["c2"].op_td.weight.shape == (2, 4, 3, 3)

    # Per-node opt-out ("c") is completely untouched
    assert jnp.array_equal(m_norm.nodes["c"].op_td.weight, m.nodes["c"].op_td.weight)

    # Biases, root prior, and activity_norm Gain are untouched
    assert jnp.array_equal(m_norm.nodes["c2"].op_td.bias, m.nodes["c2"].op_td.bias)
    assert jnp.array_equal(m_norm.nodes["root_p"].prior, m.nodes["root_p"].prior)
    assert jnp.array_equal(m_norm.nodes["h"].activity_norms["parents_curr"].gain,
                           m.nodes["h"].activity_norms["parents_curr"].gain)


@pytest.mark.parametrize("scope", ["rec", "ff"])
def test_weight_norm_scope_touches_only_matching_weights(scope):
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 6),
            NodeSpec("h", "tpch_hidden", 5, parents=("core",)),
            NodeSpec("obs", "tpch_obs", 4, parents=("h",), clamped=True),
        ),
        weight_norm="variance",
        weight_norm_scope=scope,
    )
    m = GraphModel(cfg, key=KEY)
    m_norm = m.postprocess_params()

    for name in ("core", "h", "obs"):
        for e_old, e_new in zip(m.nodes[name].weight_entries(), m_norm.nodes[name].weight_entries()):
            in_scope = (e_old.tag == scope)
            if in_scope:
                rows, cols = e_new.matrix.shape
                assert np.isclose((np.sqrt(rows) + np.sqrt(cols)) * float(jnp.std(e_new.matrix)), 1.0, atol=1e-5)
            else:
                assert jnp.array_equal(e_new.matrix, e_old.matrix)


def test_weight_norm_config_validation_json_and_runner_hook():
    with pytest.raises(ValueError, match="weight_norm"):
        GraphModelConfig(node_specs=(NodeSpec("a", "pcn", 4),), weight_norm="spectral")
    with pytest.raises(ValueError, match="weight_norm"):
        NodeSpec("a", "pcn", 4, weight_norm="l2")
    with pytest.raises(ValueError, match="weight_norm_scope"):
        GraphModelConfig(node_specs=(NodeSpec("a", "pcn", 4),), weight_norm_scope="half")

    cfg = meta_chain_config(output_energy="meta_ce", weight_norm="variance")
    assert GraphModelConfig(**json.loads(json.dumps(asdict(cfg)))) == cfg

    # Verify update_params AND runners.make_train_step both invoke postprocess_params
    m = GraphModel(cfg, key=KEY)
    p_opt, a_opt = optax.adam(1e-2), optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))
    obs = {"x": jr.normal(jr.PRNGKey(1), (4, 6)), "y": jax.nn.one_hot(jnp.arange(4) % 3, 3)}
    m_after, *_ = make_train_step(p_opt, a_opt, n_infer_steps=5)(m, opt_state, obs)
    for name in ("h0", "h1", "y"):
        mat = m_after.nodes[name].op_td.weight
        r, c = mat.shape
        assert np.isclose((np.sqrt(r) + np.sqrt(c)) * float(jnp.std(mat)), 1.0, atol=1e-5)


# =========================================================================== #
# 5. End-to-end Meta-PCN + variance weight norm training
# =========================================================================== #

def test_meta_pcn_with_variance_weight_norm_learns_classification():
    rng = np.random.default_rng(0)
    n_per, dim, n_cls = 24, 8, 3
    centers = rng.normal(0.0, 2.0, (n_cls, dim))
    xs, ys = [], []
    for c in range(n_cls):
        xs.append(centers[c] + rng.normal(0.0, 0.3, (n_per, dim)))
        ys.append(np.full(n_per, c))
    X = jnp.array(np.concatenate(xs, axis=0), dtype=jnp.float32)
    L = jnp.array(np.concatenate(ys, axis=0))
    perm = rng.permutation(len(L))
    X, L = X[perm], L[perm]
    Y = jax.nn.one_hot(L, n_cls)

    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("x", "input", (dim,), clamped=True),
            NodeSpec("h0", "pcn", 16, parents=("x",), td_act_fn="tanh"),
            NodeSpec("h1", "pcn", 16, parents=("h0",), td_act_fn="tanh"),
            NodeSpec("y", "pcn", n_cls, parents=("h1",), clamped=True, energy="meta_ce", td_act_fn="identity"),
        ),
        energy="meta",
        weight_norm="variance",
    )
    model = GraphModel(cfg, key=KEY)
    p_opt, a_opt = optax.adam(5e-3), optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    train = make_train_step(p_opt, a_opt, n_infer_steps=10)
    ev = make_eval_step(a_opt, n_infer_steps=5)

    for _ in range(30):
        for i in range(0, len(X), 24):
            model, opt_state, *_ = train(model, opt_state, {"x": X[i:i + 24], "y": Y[i:i + 24]})

    _, _, y_after, *_ = ev(model, {"x": X})
    acc = float(jnp.mean(jnp.argmax(y_after["y"], axis=-1) == L))
    assert acc > 0.85
