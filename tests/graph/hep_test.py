"""Tests for Highway Error Propagation (HEP) in GraphModel.

Reference: Mohammadi & Ororbia, "Error Highways: Scaling Predictive Coding to
Very Deep Networks" (arXiv:2606.22744, 2026), Eqs. (2), (6), (7), (8), (9).

Covers:
  1. NodeSpec & GraphModelConfig Stage-1 validation and JSON round-trip
  2. Stage-2 pairing validation (path existence, energy compatibility)
  3. Fixed random feedback matrices V_{L->i}: determinism, shapes, distribution,
     non-leaf status (untouched by optimisers / weight reg / weight norm),
     and checkpoint regeneration
  4. Source output error eps_L = -dE_src / d(mu_src^path) (Eq. 2) for "pc" and
     "ce" energies, both "td" and "bu" paths, with precision weighting and
     stop-gradient isolation
  5. Augmented free energy (Eq. 7), single-step E-step dynamics (Eq. 8),
     depth-independent 1-hop delivery vs vanilla PC transient decay (Eq. 6),
     and exact invariance of the M-step weight gradient (Eq. 9)
  6. All node types (pcn, pcn_conv, tpch_control, tpch_hidden, released clamped
     nodes), multi-source highways, unobserved sources, diffrax settling, JIT,
     runners, and deep skip-free end-to-end training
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
from pc_nox.models.graph.runners import make_eval_step, make_train_step

KEY = jr.PRNGKey(0)


def allclose(a, b, rtol=1e-5, atol=1e-6):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


def chain_config(
    depth: int = 4,
    width: int = 8,
    *,
    energy: str = "ce",
    td_act_fn: str = "tanh",
    checkpoints=None,
    highway_alpha: float = 0.5,
    highway_sigma: float = 0.2,
    highway_seed: int = 42,
    y_td_precision: float = 1.0,
    activity_norm: str = "none",
):
    """Skip-free dense PCN chain: x -> h0 -> ... -> h{depth-1} -> y."""
    checkpoints = set(checkpoints if checkpoints is not None else range(depth))
    specs = [NodeSpec("x", "input", (6,), clamped=True)]
    prev = "x"
    for i in range(depth):
        name = f"h{i}"
        specs.append(
            NodeSpec(
                name, "pcn", width, parents=(prev,), td_act_fn=td_act_fn,
                highway_from_td=("y",) if i in checkpoints else (),
            )
        )
        prev = name
    specs.append(
        NodeSpec(
            "y", "pcn", 4, parents=(prev,), clamped=True,
            energy=energy, td_act_fn="identity", td_precision=y_td_precision,
        )
    )
    return GraphModelConfig(
        node_specs=tuple(specs),
        highway_alpha=highway_alpha,
        highway_sigma=highway_sigma,
        highway_seed=highway_seed,
        activity_norm=activity_norm,
    )


def bidirectional_hep_config(highway_alpha=0.5, highway_sigma=0.2, highway_seed=7,
                             x_bu_prec=1.0, y_td_prec=1.0):
    """Bidirectional chain where h0 gets y's td error AND h1 gets x's bu error."""
    return GraphModelConfig(
        node_specs=(
            NodeSpec("x", "input", (6,), clamped=True, release=True,
                     bu_act_fn="identity", bu_precision=x_bu_prec),
            NodeSpec("h0", "pcn", 5, parents=("x",), highway_from_td=("y",)),
            NodeSpec("h1", "pcn", 5, parents=("h0",), highway_from_bu=("x",), highway_from_td=("y",)),
            NodeSpec("y", "pcn", 4, parents=("h1",), clamped=True, release=True,
                     td_act_fn="identity", td_precision=y_td_prec),
        ),
        bidirectional=True,
        highway_alpha=highway_alpha,
        highway_sigma=highway_sigma,
        highway_seed=highway_seed,
    )


# =========================================================================== #
# 1. Stage-1 config / spec validation and JSON serialisation
# =========================================================================== #

def test_highway_sources_property_and_json_round_trip():
    cfg = bidirectional_hep_config()
    h1 = cfg.spec("h1")
    assert h1.highway_from_td == ("y",)
    assert h1.highway_from_bu == ("x",)
    assert h1.highway_sources == (("y", "td"), ("x", "bu"))

    # List coercion on NodeSpec
    s = NodeSpec("n", "pcn", 4, highway_from_td=["y"], highway_from_bu=["x"])
    assert s.highway_from_td == ("y",) and s.highway_from_bu == ("x",)

    # JSON round trip preserves equality and hashability
    reloaded = GraphModelConfig(**json.loads(json.dumps(asdict(cfg))))
    assert reloaded == cfg and hash(reloaded) == hash(cfg)
    assert reloaded.spec("h1").highway_sources == (("y", "td"), ("x", "bu"))


@pytest.mark.parametrize("kwargs, match", [
    (dict(highway_from_td=(123,)), "must be node names"),
    (dict(highway_from_bu=(None,)), "must be node names"),
    (dict(highway_from_td=("y", "y")), "duplicate names"),
    (dict(highway_from_bu=("x", "x")), "duplicate names"),
    (dict(highway_from_td=("a",)), "lists the node itself"),
    (dict(highway_from_bu=("a",)), "lists the node itself"),
    (dict(clamped=True, highway_from_td=("y",)), "clamped node without release"),
    (dict(clamped=True, highway_from_bu=("x",)), "clamped node without release"),
])
def test_invalid_node_spec_highway_fields_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        NodeSpec("a", "pcn", 4, **kwargs)


def test_clamped_node_with_release_can_be_a_highway_checkpoint():
    spec = NodeSpec("x", "input", (4,), clamped=True, release=True, highway_from_td=("y",))
    assert spec.highway_sources == (("y", "td"),)


@pytest.mark.parametrize("build, match", [
    (lambda: GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 4, parents=("x",), highway_from_td=("ghost",)),
    )), "unknown node 'ghost'"),
    (lambda: GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h0", "pcn", 4, parents=("x",)),
        NodeSpec("h1", "pcn", 4, parents=("h0",), highway_from_td=("h0",)),
    )), "is not clamped"),
    (lambda: chain_config(highway_alpha=-0.1), "highway_alpha must be >= 0"),
    (lambda: chain_config(highway_sigma=0.0), "highway_sigma must be > 0"),
    (lambda: chain_config(highway_sigma=-1e-3), "highway_sigma must be > 0"),
    (lambda: chain_config(highway_seed=-1), "highway_seed must be a non-negative int"),
    (lambda: chain_config(highway_seed=True), "highway_seed must be a non-negative int"),
])
def test_invalid_config_highway_settings_rejected(build, match):
    with pytest.raises(ValueError, match=match):
        build()


# =========================================================================== #
# 2. Stage-2 pairing validation (validation.py)
# =========================================================================== #

def test_highway_from_missing_source_path_is_rejected():
    # y is a leaf with only a "td" prediction; requesting highway_from_bu=("y",) must fail
    cfg = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 4, parents=("x",), highway_from_bu=("y",)),
        NodeSpec("y", "pcn", 3, parents=("h",), clamped=True, td_act_fn="identity"),
    ))
    with pytest.raises(ValueError, match="highway source 'y'.*not 'bu'"):
        GraphModel(cfg, key=KEY)

    # plain InputNode has no predictions at all -> highway_from_td=("x",) must fail
    cfg2 = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 4, parents=("x",), highway_from_td=("x",)),
    ))
    with pytest.raises(ValueError, match="highway source 'x'.*not 'td'"):
        GraphModel(cfg2, key=KEY)


@pytest.mark.parametrize("bad_energy", ["meta", "meta_ce"])
def test_highway_from_frozen_context_energy_is_rejected(bad_energy):
    cfg = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 4, parents=("x",), highway_from_td=("y",)),
        NodeSpec("y", "pcn", 3, parents=("h",), clamped=True, energy=bad_energy, td_act_fn="identity"),
    ))
    with pytest.raises(ValueError, match="needs a frozen context"):
        GraphModel(cfg, key=KEY)


def test_highway_from_ce_source_bu_path_is_rejected():
    # Even if a clamped node has a "bu" prediction, "ce" only scores "td"
    cfg = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 4, parents=("x",), highway_from_bu=("mid",)),
        NodeSpec("mid", "pcn", 4, parents=("h",), clamped=True, energy="ce", bidirectional=True),
        NodeSpec("leaf", "pcn", 3, parents=("mid",), clamped=True),
    ))
    with pytest.raises(ValueError, match="cannot score path 'bu'|cannot score"):
        GraphModel(cfg, key=KEY)


# =========================================================================== #
# 3. Fixed random feedback matrices V_{L->i}
# =========================================================================== #

def test_highway_matrices_shapes_determinism_and_independence():
    cfg_none = chain_config(checkpoints=())
    assert GraphModel(cfg_none, key=KEY)._highway_matrices() == {}

    cfg1 = bidirectional_hep_config(highway_seed=123, highway_sigma=0.25)
    m1 = GraphModel(cfg1, key=jr.PRNGKey(1))
    m1_diff_model_key = GraphModel(cfg1, key=jr.PRNGKey(999))
    v1 = m1._highway_matrices()
    v1_other = m1_diff_model_key._highway_matrices()

    assert set(v1) == {("h0", "y", "td"), ("h1", "y", "td"), ("h1", "x", "bu")}
    assert v1[("h0", "y", "td")].shape == (5, 4)
    assert v1[("h1", "x", "bu")].shape == (5, 6)
    # Deterministic from highway_seed alone (independent of model weight init key)
    for k in v1:
        assert jnp.array_equal(v1[k], v1_other[k])

    # Different highway_seed -> different matrices
    v2 = GraphModel(bidirectional_hep_config(highway_seed=124), key=jr.PRNGKey(1))._highway_matrices()
    assert not jnp.array_equal(v1[("h0", "y", "td")], v2[("h0", "y", "td")])

    # Same source on both td and bu paths gets two independent matrices
    cfg_both = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 5, parents=("x",), highway_from_td=("mid",), highway_from_bu=("mid",)),
        NodeSpec("mid", "pcn", 4, parents=("h",), clamped=True, bidirectional=True),
        NodeSpec("leaf", "pcn", 3, parents=("mid",), clamped=True),
    ), highway_seed=11, highway_alpha=0.1)
    vb = GraphModel(cfg_both, key=KEY)._highway_matrices()
    assert vb[("h", "mid", "td")].shape == vb[("h", "mid", "bu")].shape == (5, 4)
    assert not jnp.array_equal(vb[("h", "mid", "td")], vb[("h", "mid", "bu")])

    # Adding an unrelated node does NOT change an existing highway's V matrix
    extra_specs = cfg1.node_specs + (NodeSpec("side", "pcn", 7, parents=("h0",)),)
    m_extra = GraphModel(GraphModelConfig(node_specs=extra_specs, bidirectional=True,
                                          highway_alpha=0.5, highway_sigma=0.25, highway_seed=123), key=KEY)
    assert jnp.array_equal(m_extra._highway_matrices()[("h0", "y", "td")], v1[("h0", "y", "td")])


def test_highway_matrix_gaussian_scale():
    # Entries ~ N(0, highway_sigma^2)
    sigma = 0.05
    cfg = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (4,), clamped=True),
        NodeSpec("h", "pcn", 200, parents=("x",), highway_from_td=("y",)),
        NodeSpec("y", "pcn", 100, parents=("h",), clamped=True, td_act_fn="identity"),
    ), highway_sigma=sigma, highway_seed=9, highway_alpha=0.1)
    V = np.asarray(GraphModel(cfg, key=KEY)._highway_matrices()[("h", "y", "td")])
    assert V.shape == (200, 100)
    assert abs(V.mean()) < 0.01
    assert abs(V.std() - sigma) / sigma < 0.05


def test_highway_matrices_are_not_model_leaves_and_survive_checkpoint(tmp_path):
    cfg_no = chain_config(checkpoints=(), highway_alpha=0.0)
    cfg_yes = chain_config(checkpoints=(0, 1, 2), highway_alpha=0.5, highway_seed=77)
    m_no = GraphModel(cfg_no, key=KEY)
    m_yes = GraphModel(cfg_yes, key=KEY)

    leaves_no = jax.tree_util.tree_leaves(eqx.filter(m_no, eqx.is_array))
    leaves_yes = jax.tree_util.tree_leaves(eqx.filter(m_yes, eqx.is_array))
    assert len(leaves_no) == len(leaves_yes)
    assert all(jnp.array_equal(a, b) for a, b in zip(leaves_no, leaves_yes))

    # Weight reg and weight_norm are unaffected by highway matrices
    assert jnp.array_equal(m_no._weight_reg_by_node(), m_yes._weight_reg_by_node())

    # Checkpoint round-trip regenerates identical V matrices and identical settling
    path = m_yes.save_checkpoint(path=tmp_path / "hep_ckpt")
    loaded = GraphModel.load_checkpoint(path).model
    for k, v in m_yes._highway_matrices().items():
        assert jnp.array_equal(v, loaded._highway_matrices()[k])
    obs = {"x": jr.normal(jr.PRNGKey(1), (6,)), "y": jax.nn.one_hot(2, 4)}
    s1 = m_yes.settle_scan(optax.sgd(0.05), {}, obs, n_steps=5)
    s2 = loaded.settle_scan(optax.sgd(0.05), {}, obs, n_steps=5)
    assert all(allclose(s1[k], s2[k]) for k in s1)


# =========================================================================== #
# 4. Source output error eps_L (Eq. 2) & stop-gradient isolation
# =========================================================================== #

@pytest.mark.parametrize("energy, prec", [("pc", 1.0), ("pc", 2.5), ("ce", 1.0), ("ce", 3.0)])
def test_highway_source_error_matches_paper_eq2(energy, prec):
    cfg = chain_config(depth=2, energy=energy, y_td_precision=prec)
    m = GraphModel(cfg, key=KEY)
    x = jr.normal(jr.PRNGKey(2), (6,))
    y = jax.nn.one_hot(1, 4) if energy == "ce" else jr.normal(jr.PRNGKey(3), (4,))
    obs = {"x": x, "y": y}
    states = m.init_activities({}, None, obs)
    preds, _ = m.predict({}, states, None, obs)
    mu = preds["y"].predictions["td"]

    got = m._highway_source_error(cfg.spec("y"), y, preds["y"], {"td": prec, "bu": 1.0}, "td")
    expected = prec * (y - jax.nn.softmax(mu)) if energy == "ce" else prec * (y - mu)
    assert allclose(got, expected)

    # Verify stop_gradient: differentiating through _highway_source_error yields zero
    def f(h1_state):
        p, _ = m.predict({}, {**states, "h1": h1_state}, None, obs)
        eps = m._highway_source_error(cfg.spec("y"), y, p["y"], {"td": prec, "bu": 1.0}, "td")
        return jnp.sum(eps ** 2)

    assert jnp.all(jax.grad(f)(states["h1"]) == 0.0)


def test_highway_source_error_bu_path_uses_bu_precision_only():
    cfg = bidirectional_hep_config(x_bu_prec=0.3, y_td_prec=2.0)
    m = GraphModel(cfg, key=KEY)
    obs = {"x": jr.normal(jr.PRNGKey(1), (6,)), "y": jr.normal(jr.PRNGKey(2), (4,))}
    states = m.init_activities({}, None, obs)
    preds, _ = m.predict({}, states, None, obs)
    got = m._highway_source_error(cfg.spec("x"), obs["x"], preds["x"], {"td": 99.0, "bu": 0.3}, "bu")
    expected = 0.3 * (obs["x"] - preds["x"].predictions["bu"])
    assert allclose(got, expected)


# =========================================================================== #
# 5. Augmented energy (Eq. 7), E-step (Eq. 8), 1-hop delivery, M-step (Eq. 9)
# =========================================================================== #

@pytest.mark.parametrize("energy", ["pc", "ce"])
def test_augmented_energy_and_layerwise_match_paper_eq7(energy):
    alpha = 0.4
    cfg_hep = chain_config(depth=3, energy=energy, checkpoints=(0, 2), highway_alpha=alpha, highway_sigma=0.3)
    cfg_van = chain_config(depth=3, energy=energy, checkpoints=(0, 2), highway_alpha=0.0, highway_sigma=0.3)
    m_hep, m_van = GraphModel(cfg_hep, key=KEY), GraphModel(cfg_van, key=KEY)

    x = jr.normal(jr.PRNGKey(10), (6,))
    y = jax.nn.one_hot(2, 4) if energy == "ce" else jr.normal(jr.PRNGKey(11), (4,))
    obs = {"x": x, "y": y}
    states = {f"h{i}": jr.normal(jr.PRNGKey(20 + i), (8,)) * 0.5 for i in range(3)}

    preds, _ = m_hep.predict({}, states, None, obs)
    mu_y = preds["y"].predictions["td"]
    eps_y = (y - jax.nn.softmax(mu_y)) if energy == "ce" else (y - mu_y)
    V = m_hep._highway_matrices()

    hw_expected = {
        "h0": alpha * jnp.vdot(states["h0"], V[("h0", "y", "td")] @ eps_y),
        "h1": jnp.asarray(0.0),
        "h2": alpha * jnp.vdot(states["h2"], V[("h2", "y", "td")] @ eps_y),
    }

    e_van = m_van.energy_fn({}, states, obs)
    e_hep = m_hep.energy_fn({}, states, obs)
    assert allclose(e_hep, e_van + sum(hw_expected.values()))

    lw_van = m_van.energy_fn({}, states, obs, return_layerwise=True)
    lw_hep = m_hep.energy_fn({}, states, obs, return_layerwise=True)
    assert allclose(jnp.sum(lw_hep), e_hep)
    for name in ("h0", "h1", "h2"):
        idx = cfg_hep.names.index(name)
        assert allclose(lw_hep[idx] - lw_van[idx], hw_expected[name])


@pytest.mark.parametrize("energy", ["pc", "ce"])
def test_single_inference_step_matches_paper_eq8(energy):
    alpha, lam = 0.35, 0.1
    cfg_hep = chain_config(depth=4, energy=energy, checkpoints=(0, 2), highway_alpha=alpha, highway_sigma=0.25)
    cfg_van = chain_config(depth=4, energy=energy, checkpoints=(0, 2), highway_alpha=0.0, highway_sigma=0.25)
    m_hep, m_van = GraphModel(cfg_hep, key=KEY), GraphModel(cfg_van, key=KEY)

    obs = {
        "x": jr.normal(jr.PRNGKey(3), (6,)),
        "y": jax.nn.one_hot(0, 4) if energy == "ce" else jr.normal(jr.PRNGKey(4), (4,)),
    }
    s0 = m_hep.init_activities({}, None, obs)
    preds, _ = m_hep.predict({}, s0, None, obs)
    mu_y = preds["y"].predictions["td"]
    eps_y = (obs["y"] - jax.nn.softmax(mu_y)) if energy == "ce" else (obs["y"] - mu_y)
    V = m_hep._highway_matrices()

    s1_van = m_van.settle_scan(optax.sgd(lam), {}, obs, n_steps=1)
    s1_hep = m_hep.settle_scan(optax.sgd(lam), {}, obs, n_steps=1)

    for name in ("h0", "h1", "h2", "h3"):
        # Eq. 8: z_i^(1) = z_i_vanilla^(1) - lam * alpha * V_{L->i} sg(eps_L) * I[i in S]
        nudge = lam * alpha * (V[(name, "y", "td")] @ eps_y) if name in ("h0", "h2") else jnp.zeros_like(s0[name])
        assert allclose(s1_hep[name], s1_van[name] - nudge)


def test_alpha_zero_equals_vanilla_pc_without_highways():
    cfg_no_hw = chain_config(depth=4, checkpoints=(), highway_alpha=0.0)
    cfg_zero_alpha = chain_config(depth=4, checkpoints=(0, 1, 2, 3), highway_alpha=0.0)
    m1, m2 = GraphModel(cfg_no_hw, key=KEY), GraphModel(cfg_zero_alpha, key=KEY)
    obs = {"x": jr.normal(jr.PRNGKey(1), (6,)), "y": jax.nn.one_hot(3, 4)}
    s1 = m1.settle_scan(optax.adam(0.05), {}, obs, n_steps=10)
    s2 = m2.settle_scan(optax.adam(0.05), {}, obs, n_steps=10)
    assert all(jnp.array_equal(s1[k], s2[k]) for k in s1)


def test_one_hop_depth_independent_delivery_vs_vanilla_transient_decay():
    """Paper Fig. 1 & Eq. 6 vs Eq. 8: after feedforward init, vanilla PC gives
    zero state gradient to early layers on step 1, while HEP nudges h0 in 1 hop
    with magnitude independent of depth."""
    x = jr.normal(jr.PRNGKey(5), (6,))
    y = jax.nn.one_hot(1, 4)
    obs = {"x": x, "y": y}

    # Deep chain (depth=8): at z^(0), vanilla PC gradient at h0 is identically 0
    cfg_van = chain_config(depth=8, checkpoints=(0,), highway_alpha=0.0, highway_sigma=0.2)
    cfg_hep = chain_config(depth=8, checkpoints=(0,), highway_alpha=0.5, highway_sigma=0.2)
    m_van, m_hep = GraphModel(cfg_van, key=KEY), GraphModel(cfg_hep, key=KEY)
    s0 = m_hep.init_activities({}, None, obs)

    g_van = jax.grad(lambda s: m_van.energy_fn({}, s, obs))(s0)
    g_hep = jax.grad(lambda s: m_hep.energy_fn({}, s, obs))(s0)

    # Vanilla PC: only h7 (adjacent to y) has a nonzero gradient on step 1; h0..h6 are strictly 0
    for i in range(7):
        assert jnp.allclose(g_van[f"h{i}"], 0.0, atol=1e-7)
    assert jnp.linalg.norm(g_van["h7"]) > 0.0

    # HEP: h0 receives the exact 1-hop nudge alpha * V_{y->h0} @ eps_y immediately
    preds, _ = m_hep.predict({}, s0, None, obs)
    eps_y = y - jax.nn.softmax(preds["y"].predictions["td"])
    V = m_hep._highway_matrices()[("h0", "y", "td")]
    assert allclose(g_hep["h0"], 0.5 * (V @ eps_y))
    assert jnp.linalg.norm(g_hep["h0"]) > 1e-3


@pytest.mark.parametrize("energy", ["pc", "ce"])
def test_m_step_param_grad_is_completely_unchanged_by_highway_term_eq9(energy):
    """Eq. 9: sg(eps_L) blocks gradients from the highway term into weights,
    so param_grad at fixed states is identical for alpha > 0 vs alpha == 0."""
    cfg_hep = chain_config(depth=3, energy=energy, checkpoints=(0, 1, 2), highway_alpha=1.5, highway_sigma=0.3)
    cfg_van = chain_config(depth=3, energy=energy, checkpoints=(0, 1, 2), highway_alpha=0.0, highway_sigma=0.3)
    m_hep, m_van = GraphModel(cfg_hep, key=KEY), GraphModel(cfg_van, key=KEY)
    obs = {
        "x": jr.normal(jr.PRNGKey(6), (6,)),
        "y": jax.nn.one_hot(2, 4) if energy == "ce" else jr.normal(jr.PRNGKey(7), (4,)),
    }
    settled = m_hep.settle_scan(optax.sgd(0.1), {}, obs, n_steps=5)
    g_hep = m_hep.param_grad({}, settled, obs)
    g_van = m_van.param_grad({}, settled, obs)
    for a, b in zip(jax.tree_util.tree_leaves(g_hep), jax.tree_util.tree_leaves(g_van)):
        assert allclose(a, b)


def test_bidirectional_multi_source_highways_combine_additively_and_preserve_m_step():
    cfg_hep = bidirectional_hep_config(highway_alpha=0.6, highway_sigma=0.3, x_bu_prec=0.5, y_td_prec=2.0)
    cfg_van = bidirectional_hep_config(highway_alpha=0.0, highway_sigma=0.3, x_bu_prec=0.5, y_td_prec=2.0)
    m_hep, m_van = GraphModel(cfg_hep, key=KEY), GraphModel(cfg_van, key=KEY)

    obs = {"x": jr.normal(jr.PRNGKey(1), (6,)), "y": jr.normal(jr.PRNGKey(2), (4,))}
    states = {"h0": jr.normal(jr.PRNGKey(3), (5,)) * 0.4, "h1": jr.normal(jr.PRNGKey(4), (5,)) * 0.4}
    preds, _ = m_hep.predict({}, states, None, obs)
    eps_x_bu = 0.5 * (obs["x"] - preds["x"].predictions["bu"])
    eps_y_td = 2.0 * (obs["y"] - preds["y"].predictions["td"])
    V = m_hep._highway_matrices()

    # h1 receives BOTH y:td and x:bu highways
    g_hep = jax.grad(lambda s: m_hep.energy_fn({}, s, obs))(states)
    g_van = jax.grad(lambda s: m_van.energy_fn({}, s, obs))(states)
    expected_h1_delta = 0.6 * (V[("h1", "y", "td")] @ eps_y_td + V[("h1", "x", "bu")] @ eps_x_bu)
    expected_h0_delta = 0.6 * (V[("h0", "y", "td")] @ eps_y_td)
    assert allclose(g_hep["h1"] - g_van["h1"], expected_h1_delta)
    assert allclose(g_hep["h0"] - g_van["h0"], expected_h0_delta)

    # M-step weight gradients unchanged even with bidirectional bu + td highways
    pg_hep = m_hep.param_grad({}, states, obs)
    pg_van = m_van.param_grad({}, states, obs)
    for a, b in zip(jax.tree_util.tree_leaves(pg_hep), jax.tree_util.tree_leaves(pg_van)):
        assert allclose(a, b)


# =========================================================================== #
# 6. Unobserved sources, released checkpoints, all node types, diffrax, e2e
# =========================================================================== #

def test_unobserved_source_produces_zero_highway_and_none_obs_is_safe():
    cfg_hep = chain_config(depth=3, checkpoints=(0, 1, 2), highway_alpha=1.0)
    cfg_van = chain_config(depth=3, checkpoints=(0, 1, 2), highway_alpha=0.0)
    m_hep, m_van = GraphModel(cfg_hep, key=KEY), GraphModel(cfg_van, key=KEY)

    x = jr.normal(jr.PRNGKey(8), (6,))
    # Test time: label "y" omitted -> no highway nudge
    s_hep = m_hep.settle_scan(optax.sgd(0.1), {}, {"x": x}, n_steps=5)
    s_van = m_van.settle_scan(optax.sgd(0.1), {}, {"x": x}, n_steps=5)
    assert all(jnp.array_equal(s_hep[k], s_van[k]) for k in s_hep)

    # observation=None on a model with root prior and highway source must not crash
    cfg_root = GraphModelConfig(node_specs=(
        NodeSpec("z", "pcn", 4, highway_from_td=("y",)),
        NodeSpec("y", "pcn", 3, parents=("z",), clamped=True, td_act_fn="identity"),
    ), highway_alpha=0.5)
    m_root = GraphModel(cfg_root, key=KEY)
    e = m_root.energy_fn({}, {"z": jnp.ones(4)}, None)
    assert jnp.isfinite(e)


def test_released_clamped_node_can_receive_highway_when_unobserved():
    # x is clamped with release=True and has highway_from_td=("y",); when x is omitted
    # and y is observed (generation), x is inferred and nudged by y's td error.
    cfg_hep = GraphModelConfig(node_specs=(
        NodeSpec("x", "input", (6,), clamped=True, release=True, bu_act_fn="identity", highway_from_td=("y",)),
        NodeSpec("h", "pcn", 5, parents=("x",)),
        NodeSpec("y", "pcn", 4, parents=("h",), clamped=True, release=True, td_act_fn="identity"),
    ), bidirectional=True, highway_alpha=0.5, highway_sigma=0.3)
    cfg_van = GraphModelConfig(node_specs=cfg_hep.node_specs, bidirectional=True, highway_alpha=0.0, highway_sigma=0.3)
    m_hep, m_van = GraphModel(cfg_hep, key=KEY), GraphModel(cfg_van, key=KEY)
    obs = {"y": jr.normal(jr.PRNGKey(1), (4,))}
    s0 = m_hep.init_activities({}, None, obs, direction="bu")
    g_hep = jax.grad(lambda s: m_hep.energy_fn({}, s, obs))(s0)
    g_van = jax.grad(lambda s: m_van.energy_fn({}, s, obs))(s0)
    assert not allclose(g_hep["x"], g_van["x"])


def test_hep_works_on_conv_nodes_with_3d_shapes():
    cfg_hep = GraphModelConfig(node_specs=(
        NodeSpec("img", "input", (1, 8, 8), clamped=True),
        NodeSpec("c1", "pcn_conv", (2, 4, 4), parents=("img",), highway_from_td=("y",)),
        NodeSpec("c2", "pcn_conv", (4, 2, 2), parents=("c1",), highway_from_td=("y",)),
        NodeSpec("y", "pcn", 3, parents=("c2",), clamped=True, energy="ce", td_act_fn="identity"),
    ), highway_alpha=0.5, highway_sigma=0.2)
    cfg_van = GraphModelConfig(node_specs=cfg_hep.node_specs, highway_alpha=0.0, highway_sigma=0.2)
    m_hep, m_van = GraphModel(cfg_hep, key=KEY), GraphModel(cfg_van, key=KEY)
    obs = {"img": jr.normal(jr.PRNGKey(1), (1, 8, 8)), "y": jax.nn.one_hot(0, 3)}

    V = m_hep._highway_matrices()
    assert V[("c1", "y", "td")].shape == (2 * 4 * 4, 3)
    assert V[("c2", "y", "td")].shape == (4 * 2 * 2, 3)

    s0 = m_hep.init_activities({}, None, obs)
    g_hep = jax.grad(lambda s: m_hep.energy_fn({}, s, obs))(s0)
    g_van = jax.grad(lambda s: m_van.energy_fn({}, s, obs))(s0)
    assert jnp.allclose(g_van["c1"], 0.0, atol=1e-7)
    assert g_hep["c1"].shape == (2, 4, 4) and jnp.linalg.norm(g_hep["c1"]) > 1e-3

    # Settling + param_grad under JIT
    settled = eqx.filter_jit(lambda m: m.settle_scan(optax.sgd(0.05), {}, obs, n_steps=5))(m_hep)
    grads = m_hep.param_grad({}, settled, obs)
    assert all(jnp.all(jnp.isfinite(l)) for l in jax.tree_util.tree_leaves(grads))


def test_hep_works_on_tpch_temporal_nodes_and_diffrax():
    cfg_hep = GraphModelConfig(node_specs=(
        NodeSpec("core", "tpch_control", 6, highway_from_td=("obs",)),
        NodeSpec("h0", "tpch_hidden", 5, parents=("core",), highway_from_td=("obs",)),
        NodeSpec("h1", "tpch_hidden", 5, parents=("h0",)),
        NodeSpec("obs", "tpch_obs", 4, parents=("h1",), clamped=True),
    ), input_size=2, highway_alpha=0.4, highway_sigma=0.2)
    cfg_van = GraphModelConfig(node_specs=cfg_hep.node_specs, input_size=2, highway_alpha=0.0, highway_sigma=0.2)
    m_hep, m_van = GraphModel(cfg_hep, key=KEY), GraphModel(cfg_van, key=KEY)

    prev = GraphModel.zero_activities(cfg_hep)
    obs = {"obs": jr.normal(jr.PRNGKey(2), (4,))}
    ctrl = jnp.array([0.5, -0.3])

    s0 = m_hep.init_activities(prev, ctrl, obs)
    g_hep = jax.grad(lambda s: m_hep.energy_fn(prev, s, obs, ctrl))(s0)
    g_van = jax.grad(lambda s: m_van.energy_fn(prev, s, obs, ctrl))(s0)
    assert jnp.allclose(g_van["core"], 0.0, atol=1e-7)
    assert jnp.linalg.norm(g_hep["core"]) > 1e-3

    # settle_diffrax works with HEP and differs from vanilla
    sd_hep = m_hep.settle_diffrax(prev, obs, ctrl, max_t1=1.0, steady_state_tol=None)
    sd_van = m_van.settle_diffrax(prev, obs, ctrl, max_t1=1.0, steady_state_tol=None)
    assert all(jnp.all(jnp.isfinite(v)) for v in sd_hep.values())
    assert not allclose(sd_hep["core"], sd_van["core"])


def test_deep_skip_free_hep_pcn_trains_and_updates_early_layers():
    """End-to-end check on a 10-hidden-layer skip-free PCN with RMSNorm + HEP:
    early layers actually move & learn, and classification accuracy climbs well
    above chance."""
    rng = np.random.default_rng(0)
    n_per, dim, n_cls = 30, 12, 3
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

    depth, width = 8, 24
    specs = [NodeSpec("x", "input", (dim,), clamped=True)]
    prev = "x"
    for i in range(depth):
        specs.append(NodeSpec(
            f"h{i}", "pcn", width, parents=(prev,), td_act_fn="silu",
            highway_from_td=("y",) if i % 2 == 0 else (),
        ))
        prev = f"h{i}"
    specs.append(NodeSpec("y", "pcn", n_cls, parents=(prev,), clamped=True, energy="ce", td_act_fn="identity"))

    cfg = GraphModelConfig(
        node_specs=tuple(specs),
        activity_norm="rms",
        highway_alpha=0.5,
        highway_sigma=0.1,
        highway_seed=0,
    )
    model0 = GraphModel(cfg, key=KEY)
    model = model0
    p_opt = optax.adam(5e-3)
    a_opt = optax.adam(0.05)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    train = make_train_step(p_opt, a_opt, n_infer_steps=15)
    ev = make_eval_step(a_opt, n_infer_steps=5)

    for _ in range(30):
        for i in range(0, len(X), 30):
            model, opt_state, *_ = train(model, opt_state, {"x": X[i:i + 30], "y": Y[i:i + 30]})

    # Early layer weights genuinely moved (no frozen interior layers!)
    w0_diff = float(jnp.linalg.norm(model.nodes["h0"].op_td.weight - model0.nodes["h0"].op_td.weight))
    assert w0_diff > 1e-2

    _, _, y_after, *_ = ev(model, {"x": X})
    acc = float(jnp.mean(jnp.argmax(y_after["y"], axis=-1) == L))
    assert acc > 0.85
