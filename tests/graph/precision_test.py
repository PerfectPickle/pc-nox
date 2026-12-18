"""Tests for Pillar 1: Heteroscedastic & Attentional Precision (`precision.py`)."""

import math
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec, PathPrecision, PrecisionHead
from pc_nox.models.graph.energies import ENERGY_REGISTRY, heteroscedastic_pc_energy
from pc_nox.models.graph.nodes.base import NodePrediction
from pc_nox.models.graph.optim_utils import grouped_optimiser
from pc_nox.models.graph.runners import make_train_step, make_train_step_traced
from pc_nox.utils.node_specs import (
    add_dpc_modulator,
    add_heteroscedastic_precision,
    add_highways,
    add_precision_modulator,
    make_config,
    make_tpch_config,
    make_tpch_conv_specs,
    make_tpch_specs,
)


# --------------------------------------------------------------------------- #
# 1. PrecisionHead & Heteroscedastic VFE mathematical invariants
# --------------------------------------------------------------------------- #

def test_precision_head_init_bounds_and_granularities():
    key = jr.PRNGKey(0)
    # Unit granularity (1-D)
    h_unit = PrecisionHead(4, (6,), granularity="unit", precision_min=0.1, precision_max=10.0, precision_init=1.0, key=key)
    p, lp = h_unit(jnp.zeros((4,)))
    assert p.shape == (6,) and lp.shape == (6,)
    assert jnp.allclose(p, 1.0, atol=1e-5)
    assert jnp.allclose(jnp.log(p), lp, atol=1e-6)

    # Extreme context stays strictly inside (precision_min, precision_max)
    p_hi, _ = h_unit(jnp.full((4,), 1e4))
    p_lo, _ = h_unit(jnp.full((4,), -1e4))
    assert jnp.all((p_hi >= 0.1) & (p_hi <= 10.0))
    assert jnp.all((p_lo >= 0.1) & (p_lo <= 10.0))

    # Channel granularity on 3-D spatial shape (C, H, W)
    h_chan = PrecisionHead(4, (3, 8, 8), granularity="channel", hidden_dim=16, key=key)
    pc, lpc = h_chan(jnp.ones((4,)))
    assert pc.shape == (3, 1, 1) and lpc.shape == (3, 1, 1)

    # Scalar granularity + static mode (in_dim=0)
    h_sc = PrecisionHead(0, (3, 8, 8), granularity="scalar", precision_init=2.0, key=key)
    ps, lps = h_sc(None)
    assert ps.shape == () and lps.shape == ()
    assert jnp.allclose(ps, 2.0, atol=1e-5)


@pytest.mark.parametrize("granularity,shape", [
    ("unit", (6,)),
    ("scalar", (6,)),
    ("channel", (3, 4, 4)),
    ("scalar", (3, 4, 4)),
])
def test_heteroscedastic_vfe_exact_mle_stationary_point(granularity, shape):
    """Verify dE/d(log pi_rel) = 0 at exact 1/MSE for every granularity,
    and invariance of stationary point under external attention_gains."""
    key = jr.PRNGKey(42)
    err = jr.normal(key, shape) * 0.5 + 0.3
    state = err
    pred = NodePrediction({"td": jnp.zeros(shape)}, {"td": jnp.zeros(shape)})

    if granularity == "unit":
        target_prec = 1.0 / (err ** 2)
    elif granularity == "channel":
        target_prec = 1.0 / jnp.mean(err ** 2, axis=(1, 2), keepdims=True)
    else:
        target_prec = 1.0 / jnp.mean(err ** 2)

    attn = jnp.full(shape, 3.5)

    def energy_of_log_rel(log_rel):
        pw = {"td": PathPrecision(base=0.7, rel=jnp.exp(log_rel), log_rel=log_rel, attn=attn)}
        return heteroscedastic_pc_energy(state, pred, None, pw)

    grad_at_opt = jax.grad(energy_of_log_rel)(jnp.log(target_prec))
    assert jnp.allclose(grad_at_opt, 0.0, atol=1e-5)


def test_learned_precision_separates_clean_vs_noisy_channels():
    """Static learned precision recovers higher precision on clean channels than noisy ones."""
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("z", "pcn", 1),
            NodeSpec(
                "obs", "tpch_obs", 4, parents=("z",), clamped=True,
                energy="heteroscedastic_pc",
                precision_paths=("td",),
                precision_min=0.05, precision_max=20.0,
            ),
        ),
    )
    model = GraphModel(cfg, key=jr.PRNGKey(1))
    # 1-D bottleneck cannot absorb 4-D channel noise:
    # dims 0,1 have low noise (std=0.25 -> prec ~ 16), dims 2,3 have high noise (std=2.0 -> prec ~ 0.25)
    stds = jnp.array([0.25, 0.25, 2.0, 2.0])
    opt = optax.adam(5e-2)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))
    a_opt = optax.sgd(0.1)

    key = jr.PRNGKey(2)
    for _ in range(80):
        key, k1 = jr.split(key)
        y = stds * jr.normal(k1, (16, 4))
        states = jax.vmap(lambda obs_i: model.settle_scan(a_opt, {}, {"obs": obs_i}, n_steps=3))(y)
        grads = jax.vmap(lambda s_i, obs_i: model.param_grad({}, s_i, {"obs": obs_i}))(states, y)
        grads = jax.tree_util.tree_map(lambda g: jnp.mean(g, axis=0), grads)
        model, opt_state = model.update_params(grads, opt, opt_state)

    precs = model.predict_precisions({"z": jnp.zeros(1)}, {"obs": jnp.zeros(4)})["obs"]["td"]
    assert float(jnp.mean(precs[:2])) > 10.0 * float(jnp.mean(precs[2:]))


# --------------------------------------------------------------------------- #
# 2. Orthogonal precision sources (PCN, tPC-H, DPC) & intrinsic parents
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("mod_kind", ["pcn", "tpch_control", "dpc_modulator"])
def test_orthogonal_precision_modulator_all_node_kinds(mod_kind):
    """Any node kind (pcn, tpch_control, dpc_modulator) can act as an orthogonal
    precision modulator and receive live settling & learning gradients via VFE."""
    specs = make_tpch_specs(obs_dim=6, num_hidden=2, min_width=8, leaky_top_layers=1, max_delay=10)
    mod_opts = {"dynamics_mode": "sticky"} if mod_kind == "dpc_modulator" else {}
    specs = add_precision_modulator(
        specs, ["obs", "h1"], name="prec_ctx", kind=mod_kind, dim=4,
        precision_hidden=8, options=mod_opts,
    )
    cfg = make_config(specs, trace_mode="accumulate")
    model = GraphModel(cfg, key=jr.PRNGKey(10))

    assert "obs" in model.precision_heads and "h1" in model.precision_heads
    assert "td" in model.precision_heads["obs"]

    states_prev = GraphModel.zero_activities(cfg)
    obs = {"obs": jnp.ones((6,)) * 2.0}
    a_opt = optax.sgd(0.1)

    states_curr = model.settle_scan(a_opt, states_prev, obs, n_steps=8)
    # Orthogonal precision node's state MUST move during settling (live VFE precision inference!)
    assert float(jnp.linalg.norm(states_curr["prec_ctx"])) > 1e-4

    # Parameter gradients flow into both precision_heads and prec_ctx
    grads = model.param_grad(states_prev, states_curr, obs)
    head_grad_norm = float(jnp.linalg.norm(grads.precision_heads["obs"]["td"].op_out.weight))
    assert math.isfinite(head_grad_norm) and head_grad_norm > 0.0

    # Expected ambiguity is finite and matches analytical Gaussian entropy
    amb = model.expected_ambiguity(states_curr, obs)
    precs = model.predict_precisions(states_curr, obs)["obs"]["td"]
    expected = 0.5 * jnp.sum(jnp.log(2.0 * jnp.pi * jnp.e / precs))
    assert jnp.allclose(amb["obs"], expected, atol=1e-5)


def test_intrinsic_parent_driven_heteroscedastic_precision_and_stop_grad():
    """precision_parents may overlap regular parents; stop_grad_to_source blocks
    precision VFE gradients from moving the source state."""
    specs = make_tpch_specs(obs_dim=4, num_hidden=1, min_width=6)
    specs_live = add_heteroscedastic_precision(specs, "obs", sources="parents")
    specs_sg = add_heteroscedastic_precision(specs, "obs", sources="parents", precision_stop_grad_to_source=True)

    m_live = GraphModel(make_config(specs_live), key=jr.PRNGKey(3))
    m_sg = GraphModel(make_config(specs_sg), key=jr.PRNGKey(3))
    s0 = GraphModel.zero_activities(m_live.config)
    s_test = {k: jnp.ones_like(v) * 0.5 for k, v in s0.items()}
    obs = {"obs": jnp.ones((4,)) * 3.0}

    g_live = jax.grad(lambda s: m_live.energy_fn(s0, s, obs))(s_test)
    g_sg = jax.grad(lambda s: m_sg.energy_fn(s0, s, obs))(s_test)
    # Live precision VFE adds extra gradient term onto parent "h"
    assert not jnp.allclose(g_live["h"], g_sg["h"])


# --------------------------------------------------------------------------- #
# 3. Full compatibility: eligibility traces, bPC, HEP, DPC, Conv, checkpoints
# --------------------------------------------------------------------------- #

def test_heteroscedastic_eligibility_traces_exact_at_alpha_one():
    """At alpha=1.0, param_grad_traced must equal param_grad to machine precision
    even with heteroscedastic precision and external attention_gains on leaky nodes."""
    for trace_mode, alpha_val in [("readout", 1.0), ("accumulate", (1.0,) * 6)]:
        specs = (
            NodeSpec("prec_ctx", "pcn", 4, bidirectional=False),
            NodeSpec(
                "core", "tpch_control", 6, alpha=alpha_val,
                energy="heteroscedastic_pc",
                precision_parents=("prec_ctx",),
                precision_paths=("td",),
            ),
            NodeSpec("obs", "tpch_obs", 4, parents=("core",), clamped=True, energy="heteroscedastic_pc", precision_parents=("prec_ctx",)),
        )
        cfg = GraphModelConfig(node_specs=specs, trace_mode=trace_mode)
        model = GraphModel(cfg, key=jr.PRNGKey(7))

        s_prev = {k: jr.normal(jr.PRNGKey(11 + i), s.shape) for i, (k, s) in enumerate([(sp.name, sp) for sp in cfg.unclamped])}
        s_curr = {k: jr.normal(jr.PRNGKey(21 + i), s.shape) for i, (k, s) in enumerate([(sp.name, sp) for sp in cfg.unclamped])}
        obs = {"obs": jr.normal(jr.PRNGKey(31), (4,))}
        attn = {"core": jnp.linspace(0.5, 2.0, 6), "obs": jnp.array([1.0, 0.0, 2.0, 0.5])}

        elig = model.zero_eligibility_state()
        elig = model.update_eligibility_state(elig, s_prev, s_curr, observation=obs)

        g_exact = model.param_grad(s_prev, s_curr, obs, attention_gains=attn)
        g_traced = model.param_grad_traced(elig, s_prev, s_curr, obs, attention_gains=attn)

        for a, b in zip(jax.tree_util.tree_leaves(g_exact), jax.tree_util.tree_leaves(g_traced)):
            assert jnp.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_bpc_hep_dpc_conv_grouped_optim_and_checkpoint_roundtrip(tmp_path):
    """Verify full composition with bPC, HEP, DPC, conv channel precision,
    grouped_optimiser, settle_diffrax, and checkpoint save/load."""
    # 1. Bidirectional + HEP + DPC + Precision Modulator + grouped_optimiser
    specs = make_tpch_specs(obs_dim=6, num_hidden=2, min_width=8, leaky_top_layers=1, max_delay=10)
    specs = add_dpc_modulator(specs, ["h0", "h1"], name="dpc_mod", dim=4, mod_mode="gain", dynamics_mode="sticky")
    specs = add_precision_modulator(specs, ["obs"], name="prec_mod", kind="pcn", dim=4, paths=("td",))
    specs = add_heteroscedastic_precision(specs, ["h1"], sources=("prec_mod",), paths=("td", "bu"))
    specs = add_highways(specs, ["core", "h0", "h1"], sources="obs", every=1)

    cfg = make_config(
        specs,
        bidirectional=True,
        td_precision=1.0,
        bu_precision=1e-2,
        highway_alpha=0.1,
        trace_mode="accumulate",
    )
    model = GraphModel(cfg, key=jr.PRNGKey(5))
    p_opt = grouped_optimiser(cfg, optax.adam, 1e-3, {"name:prec_mod": 0.5, "name:obs": 2.0})
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

    train_step = make_train_step_traced(p_opt, optax.sgd(0.1), n_infer_steps=5)
    obs_b = {"obs": jr.normal(jr.PRNGKey(6), (3, 6))}
    s_prev_b = jax.tree_util.tree_map(lambda a: jnp.zeros((3,) + a.shape), GraphModel.zero_activities(cfg))
    elig_b = jax.tree_util.tree_map(lambda a: jnp.zeros((3,) + a.shape), model.zero_eligibility_state())

    model2, opt_state2, elig2, s_curr_b, *_ = train_step(model, opt_state, elig_b, obs_b, states_prev=s_prev_b)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in jax.tree_util.tree_leaves(s_curr_b))

    # Diffrax settling with attention_gains
    s_ode = model2.settle_diffrax(
        GraphModel.zero_activities(cfg),
        {"obs": obs_b["obs"][0]},
        max_t1=2.0,
        attention_gains={"obs": jnp.array([1.0, 1.0, 0.0, 0.0, 2.0, 2.0])},
    )
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in s_ode.values())

    # Checkpoint roundtrip preserves precision_heads weights identically
    ckpt_dir = tmp_path / "prec_ckpt"
    model2.save_checkpoint(path=ckpt_dir, opt_state=opt_state2)
    loaded = GraphModel.load_checkpoint(ckpt_dir, optim=p_opt)
    p1 = model2.predict_precisions(s_ode, {"obs": obs_b["obs"][0]})["obs"]["td"]
    p2 = loaded.model.predict_precisions(s_ode, {"obs": obs_b["obs"][0]})["obs"]["td"]
    assert jnp.allclose(p1, p2, atol=1e-6)

    # 2. Spatial TpchConvNode with channel-granularity precision
    conv_specs = make_tpch_conv_specs(obs_shape=(2, 8, 8), channels=[4, 4], core_dim=8)
    conv_specs = add_precision_modulator(conv_specs, ["obs", "c1"], name="vis_att", kind="pcn", dim=4, granularity="channel")
    conv_cfg = make_config(conv_specs)
    conv_model = GraphModel(conv_cfg, key=jr.PRNGKey(9))
    assert conv_model.precision_heads["obs"]["td"].out_shape == (2, 1, 1)
    assert conv_model.precision_heads["c1"]["td"].out_shape == (4, 1, 1)
    s_conv = conv_model.settle_scan(
        optax.sgd(0.05),
        GraphModel.zero_activities(conv_cfg),
        {"obs": jnp.ones((2, 8, 8))},
        n_steps=3,
    )
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in s_conv.values())


def test_attention_gains_zero_mask_silences_channel():
    """Setting attention_gains=0 on a masked dimension prevents its error from moving latents."""
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("z", "pcn", 4),
            NodeSpec("obs", "tpch_obs", 4, parents=("z",), clamped=True),
        )
    )
    model = GraphModel(cfg, key=jr.PRNGKey(12))
    obs_a = {"obs": jnp.array([1.0, 2.0, 100.0, -100.0])}
    obs_b = {"obs": jnp.array([1.0, 2.0, 0.0, 0.0])}
    mask = {"obs": jnp.array([1.0, 1.0, 0.0, 0.0])}

    sa = model.settle_scan(optax.sgd(0.1), {}, obs_a, n_steps=5, attention_gains=mask)
    sb = model.settle_scan(optax.sgd(0.1), {}, obs_b, n_steps=5, attention_gains=mask)
    assert jnp.allclose(sa["z"], sb["z"], atol=1e-6)


# --------------------------------------------------------------------------- #
# 4. Validation guardrails
# --------------------------------------------------------------------------- #

def test_validation_rejects_degenerate_precision_configs():
    # Learned precision with plain "pc" energy -> must fail (would collapse precision to min!)
    with pytest.raises(ValueError, match="heteroscedastic_pc"):
        GraphModel(GraphModelConfig(node_specs=(
            NodeSpec("ctx", "pcn", 4),
            NodeSpec("z", "pcn", 4, energy="pc", precision_parents=("ctx",)),
        )), key=jr.PRNGKey(0))

    # Requesting "bu" precision on unidirectional node -> must fail
    with pytest.raises(ValueError, match="precision requested for path"):
        GraphModel(GraphModelConfig(node_specs=(
            NodeSpec("ctx", "pcn", 4),
            NodeSpec("z", "pcn", 4, energy="heteroscedastic_pc", precision_parents=("ctx",), precision_paths=("bu",)),
        )), key=jr.PRNGKey(0))

    # Invalid bounds
    with pytest.raises(ValueError, match="precision_min"):
        GraphModelConfig(node_specs=(NodeSpec("z", "pcn", 4),), precision_min=5.0, precision_max=2.0)

    # Self-loop in precision_parents
    with pytest.raises(ValueError, match="precision_parents lists the node itself"):
        NodeSpec("z", "pcn", 4, precision_parents=("z",))

    # Unused precision_heads stays empty dict for backwards checkpoint compatibility
    plain = GraphModel(GraphModelConfig(node_specs=(NodeSpec("z", "pcn", 4),)), key=jr.PRNGKey(0))
    assert plain.precision_heads == {}
