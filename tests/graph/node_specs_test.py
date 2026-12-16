"""Tests for `pc_nox/utils/node_specs.py`: width profiles, chains, transforms
(`replace_specs`, `add_highways`, `add_skips`), `check_skip_sync`, `make_config`,
`plan_conv_stack`, and end-to-end GraphModel construction from all presets.
"""

import warnings

import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec
from pc_nox.utils.node_specs import (
    add_highways,
    add_skips,
    check_skip_sync,
    layer_widths,
    make_chain,
    make_config,
    make_conv_classifier_config,
    make_conv_classifier_specs,
    make_pcn_classifier_config,
    make_pcn_classifier_specs,
    make_tpch_config,
    make_tpch_specs,
    plan_conv_stack,
    replace_specs,
)

KEY = jr.PRNGKey(0)


# =========================================================================== #
# 1. layer_widths & make_chain & replace_specs
# =========================================================================== #

def test_layer_widths_profiles_floor_and_validation():
    assert layer_widths(8, 32, 1) == (8,)
    assert layer_widths(8, 32, 5, "linear") == (8, 14, 20, 26, 32)
    # Hourglass shrinks middle; ends preserved exactly
    hg = layer_widths(20, 20, 5, "hourglass")
    assert hg[0] == 20 and hg[-1] == 20 and hg[2] == 10
    # Barrel expands middle; ends preserved exactly
    br = layer_widths(20, 20, 5, "barrel")
    assert br[0] == 20 and br[-1] == 20 and br[2] == 40
    # min_width floors interior only (end layers kept)
    floored = layer_widths(2, 2, 5, "hourglass", min_width=6)
    assert floored[0] == 2 and floored[-1] == 2 and all(w >= 6 for w in floored[1:-1])

    with pytest.raises(ValueError, match="profile"):
        layer_widths(4, 4, 3, profile="cone")
    with pytest.raises(ValueError, match="num_layers"):
        layer_widths(4, 4, 0)
    with pytest.raises(ValueError, match="min_width"):
        layer_widths(0, 4, 3)


def test_make_chain_naming_attachment_and_validation():
    single = make_chain("tpch_control", [8], prefix="core")
    assert single.names == ("core",) and single.first == "core" and single.last == "core"
    assert single.specs[0].parents == ()

    multi = make_chain("tpch_hidden", [10, 12, 14], prefix="h", parent="core", alpha=0.5)
    assert multi.names == ("h0", "h1", "h2") and multi.first == "h0" and multi.last == "h2"
    assert [s.parents for s in multi.specs] == [("core",), ("h0",), ("h1",)]
    assert all(s.alpha == 0.5 for s in multi.specs)

    with pytest.raises(ValueError, match="empty"):
        make_chain("pcn", [])
    with pytest.raises(ValueError, match="valid identifiers"):
        make_chain("pcn", [4], prefix="1bad")
    with pytest.raises(TypeError, match="set by make_chain"):
        make_chain("pcn", [4], parents=("x",))


def test_replace_specs_selectors_and_option_merging():
    c = make_chain("pcn_conv", [(4, 8, 8), (8, 4, 4), (8, 4, 4)], prefix="c",
                   options={"td_kernel_size": 3, "td_stride": 2})
    # Single name selector + option merging (keeps td_kernel_size, overrides td_stride, adds td_padding)
    s1 = replace_specs(c.specs, "c1", options={"td_stride": 1, "td_padding": 1})
    assert s1[1].opts == {"td_kernel_size": 3, "td_stride": 1, "td_padding": 1}
    assert s1[0].opts == {"td_kernel_size": 3, "td_stride": 2}

    # Iterable & predicate selectors
    s2 = replace_specs(c.specs, ["c0", "c2"], weight_norm="variance")
    assert [s.weight_norm for s in s2] == ["variance", None, "variance"]
    s3 = replace_specs(c.specs, lambda s: s.shape[0] == 8, td_act_fn="relu")
    assert [s.td_act_fn for s in s3] == [None, "relu", "relu"]

    with pytest.raises(KeyError, match="ghost"):
        replace_specs(c.specs, "ghost", td_act_fn="relu")


# =========================================================================== #
# 2. add_highways
# =========================================================================== #

def test_add_highways_every_offset_paths_and_deduplication():
    specs = make_pcn_classifier_specs(6, 3, [5, 5, 5, 5])
    # Add y (defaults to :td) and x:bu every 2 starting at offset 1 -> h1, h3
    specs = add_highways(specs, ("h0", "h1", "h2", "h3"), sources=("y", "x:bu"), every=2, offset=1)
    by = {s.name: s for s in specs}
    assert by["h0"].highway_sources == ()
    assert by["h1"].highway_sources == (("y", "td"), ("x", "bu"))
    assert by["h2"].highway_sources == ()
    assert by["h3"].highway_sources == (("y", "td"), ("x", "bu"))

    # Calling add_highways again with same source deduplicates cleanly
    specs2 = add_highways(specs, ("h1",), sources="y:td")
    assert {s.name: s for s in specs2}["h1"].highway_from_td == ("y",)


@pytest.mark.parametrize("call, match", [
    (lambda s: add_highways(s, ("h0",), sources=()), "sources must not be empty"),
    (lambda s: add_highways(s, ("h0",), sources="y", every=0), "every must be >= 1"),
    (lambda s: add_highways(s, ("h0",), sources="y:sideways"), "must look like"),
    (lambda s: add_highways(s, ("h0",), sources="y", every=1, offset=5), "no checkpoint selected"),
    (lambda s: add_highways(s, ("ghost",), sources="y"), "not in specs"),
    (lambda s: add_highways(s, ("y",), sources="x:bu"), "is clamped"),
    (lambda s: add_highways(s, ("h0",), sources="h0"), "cannot be a checkpoint of its own"),
    (lambda s: add_highways(s, ("h1",), sources="h0"), "must be a clamped"),
])
def test_add_highways_validation(call, match):
    specs = make_pcn_classifier_specs(6, 3, [5, 5])
    with pytest.raises((ValueError, KeyError), match=match):
        call(specs)


# =========================================================================== #
# 3. add_skips, check_skip_sync, make_config
# =========================================================================== #

def test_add_skips_td_and_bu_aux_overlapping_precision_and_sync():
    base = (
        NodeSpec("x", "input", (6,), clamped=True),
        NodeSpec("h0", "pcn", 5, parents=("x",), td_precision=1.0),
        NodeSpec("h1", "pcn", 5, parents=("h0",), td_precision=2.5, bu_precision=0.3),
        NodeSpec("h2", "pcn", 5, parents=("h1",), td_precision=4.0, bu_precision=0.4),
        NodeSpec("h3", "pcn", 5, parents=("h2",), td_precision=1.0),
        NodeSpec("y", "pcn", 3, parents=("h3",), clamped=True, energy="ce", td_act_fn="identity"),
    )
    # span=3 -> one block h0 -> h3, bypassing h1 and h2
    specs = add_skips(base, ("h0", "h1", "h2", "h3"), span=3, via="aux", bu_via="aux",
                      mode="gain", bu_mode="gain", match_precision=True)
    by = {s.name: s for s in specs}

    # td aux chain: h0 -> h3_aux1 (alongside h1) -> h3_aux2 (alongside h2) -> h3
    assert by["h3_aux1"].skip_parents == ("h0",) and by["h3_aux1"].bidirectional is False
    assert by["h3_aux1"].td_precision == 2.5 and by["h3_aux1"].bu_precision == 0.3
    assert by["h3_aux2"].skip_parents == ("h3_aux1",) and by["h3_aux2"].td_precision == 4.0
    assert by["h3"].skip_parents == ("h3_aux2",) and by["h3"].opts["skip_td"] == "gain"

    # bu aux chain: h0 <- h0_bu_aux1 (alongside h1) <- h0_bu_aux2 (alongside h2) <- h3
    assert by["h0"].skip_children == ("h0_bu_aux1",) and by["h0"].bidirectional is True
    assert by["h0"].opts["skip_bu"] == "gain"
    assert by["h0_bu_aux1"].skip_children == ("h0_bu_aux2",) and by["h0_bu_aux1"].opts["pathway"] == "bu"
    assert by["h0_bu_aux1"].td_precision == 2.5 and by["h0_bu_aux1"].bu_precision == 0.3
    assert by["h0_bu_aux2"].skip_children == ("h3",)

    # Aux chains are perfectly synchronised -> check_skip_sync returns [] and make_config does NOT warn
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = make_config(specs, bidirectional=True)
    assert check_skip_sync(cfg) == []

    # Overlapping skips (span=2, every=1 on 4 nodes -> h0->h2 and h1->h3)
    ov = add_skips(base, ("h0", "h1", "h2", "h3"), span=2, every=1, via="aux")
    ov_names = [s.name for s in ov]
    assert "h2_aux1" in ov_names and "h3_aux1" in ov_names


def test_add_skips_direct_inner_aux_wiring_parents_and_sync_warnings():
    base = make_pcn_classifier_specs(6, 3, [5, 5, 5, 5])
    # Direct outer skips (both td and bu) are unsynchronised -> check_skip_sync reports both & make_config warns
    dir_specs = add_skips(base, ("h0", "h1", "h2", "h3"), span=2, via="direct", bu_via="direct")
    with pytest.warns(UserWarning, match="unsynchronised skips"):
        cfg_dir = make_config(dir_specs, bidirectional=True)
    problems = check_skip_sync(cfg_dir)
    assert len(problems) == 2 and any("top-down" in p for p in problems) and any("bottom-up" in p for p in problems)

    # warn_unsynced=False suppresses warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_config(dir_specs, bidirectional=True, warn_unsynced=False)

    # Inner direct skip: consumer lists source in ordinary `parents`; check_skip_sync(include_parents=True) reports it
    inner_specs = add_skips(base, ("h0", "h1", "h2"), span=2, via="direct", placement="inner")
    cfg_in = make_config(inner_specs, warn_unsynced=False)
    assert cfg_in.spec("h2").parents == ("h1", "h0")
    assert check_skip_sync(cfg_in, include_parents=False) == []
    assert len(check_skip_sync(cfg_in, include_parents=True)) == 1

    # aux_wiring="parents" attaches td aux via ordinary `parents`
    par_specs = add_skips(base, ("h0", "h1", "h2"), span=2, via="aux", aux_wiring="parents")
    by = {s.name: s for s in par_specs}
    assert by["h2_aux1"].parents == ("h0",) and by["h2_aux1"].skip_parents == ()
    assert GraphModel(GraphModelConfig(node_specs=par_specs), key=KEY).nodes["h2_aux1"].via_skip is False


def test_add_skips_validation_errors():
    base = make_pcn_classifier_specs(6, 3, [4, 6, 8])
    with pytest.raises(ValueError, match="both None"):
        add_skips(base, ("h0", "h1", "h2"), via=None, bu_via=None)
    with pytest.raises(ValueError, match="span must be >= 2"):
        add_skips(base, ("h0", "h1", "h2"), span=1)
    with pytest.raises(ValueError, match="no skip block"):
        add_skips(base, ("h0", "h1", "h2"), span=3)
    with pytest.raises(ValueError, match="bu_via='aux' with bu_placement='inner'"):
        add_skips(base, ("h0", "h1", "h2"), via=None, bu_via="aux", bu_placement="inner")
    with pytest.raises(ValueError, match="OUTER skip"):
        add_skips(base, ("h0", "h1", "h2"), placement="inner", mode="linear")
    with pytest.raises(ValueError, match="cannot change shape"):
        add_skips(base, ("h0", "h1", "h2"), span=2, mode="identity")
    with pytest.raises(ValueError, match="connected main path"):
        add_skips(base, ("h0", "h2"), span=2)
    with pytest.raises(ValueError, match="bidirectional=False"):
        no_bi = make_pcn_classifier_specs(6, 3, [4, 4, 4], bidirectional=False)
        add_skips(no_bi, ("h0", "h1", "h2"), span=2, bu_via="aux")

    # Conv inner skip cannot cross a stride (H x W mismatch)
    conv_base = make_conv_classifier_specs((1, 16, 16), 3, [4, 4, 8], strides=[1, 2, 1])
    with pytest.raises(ValueError, match="same H x W"):
        add_skips(conv_base, ("c0", "c1", "c2"), span=2, placement="inner")


# =========================================================================== #
# 4. plan_conv_stack & all three presets built into live GraphModels
# =========================================================================== #

def test_plan_conv_stack_auto_and_explicit_schedules():
    # Odd input size 28x28 -> 28 -> 14 -> 7 -> 4 (from docstring example)
    plan = plan_conv_stack((1, 28, 28), [4, 4, 8, 8], final_spatial=4)
    assert [(p.shape, p.stride, p.padding) for p in plan] == [
        ((4, 28, 28), 1, 1),
        ((4, 14, 14), 2, 1),
        ((8, 7, 7), 2, 1),
        ((8, 4, 4), 2, 1),
    ]

    # Explicit strides & per-layer odd kernels
    plan2 = plan_conv_stack((3, 15, 10), [8, 16], kernel_size=[5, 3], strides=[2, 2])
    assert [(p.shape, p.padding) for p in plan2] == [((8, 8, 5), 2), ((16, 4, 3), 1)]

    # Validation
    with pytest.raises(ValueError, match="odd positive ints"):
        plan_conv_stack((1, 16, 16), [4, 4], kernel_size=4)
    with pytest.raises(ValueError, match="entries"):
        plan_conv_stack((1, 16, 16), [4, 4], kernel_size=[3])
    with pytest.raises(ValueError, match="strides"):
        plan_conv_stack((1, 16, 16), [4, 4], strides=[1])


def test_make_tpch_config_preset_builds_and_runs_with_all_features():
    cfg = make_tpch_config(
        obs_dim=8, num_hidden=4, min_width=4, width_profile="linear",
        alpha=0.5, highway_every=2, skip_span=2, bu_skip_via="aux",
        input_size=2,
        config_kwargs={"bidirectional": True, "highway_alpha": 0.2, "activity_norm": "rms"},
    )
    m = GraphModel(cfg, key=KEY)
    prev = GraphModel.zero_activities(cfg)
    obs = {"obs": jr.normal(KEY, (8,))}
    ctrl = jnp.array([0.5, -0.5])
    settled = m.settle_scan(optax.sgd(0.05), prev, obs, ctrl, n_steps=5)
    grads = m.param_grad(prev, settled, obs, ctrl)
    assert all(jnp.all(jnp.isfinite(l)) for l in jax.tree_util.tree_leaves(grads))


def test_make_pcn_classifier_config_preset_builds_and_runs():
    cfg = make_pcn_classifier_config(
        in_dim=10, num_classes=4, hidden_widths=[8, 8, 8, 8],
        highway_every=2, skip_span=2, bu_skip_via="aux",
        config_kwargs={"bidirectional": True, "highway_alpha": 0.1, "activity_norm": "rms"},
    )
    m = GraphModel(cfg, key=KEY)
    obs = {"x": jr.normal(KEY, (10,)), "y": jax.nn.one_hot(1, 4)}
    settled = m.settle_scan(optax.sgd(0.05), {}, obs, n_steps=5)
    grads = m.param_grad({}, settled, obs)
    assert all(jnp.all(jnp.isfinite(l)) for l in jax.tree_util.tree_leaves(grads))


@pytest.mark.parametrize("in_shape, channels", [
    ((3, 16, 16), [4, 4, 8, 8]),   # even spatial sizes
    ((1, 28, 28), [4, 4, 8, 8]),   # odd intermediate grid (14 -> 7 -> 4)
])
def test_make_conv_classifier_config_preset_builds_and_runs_bidirectional_with_skips_and_hep(in_shape, channels):
    cfg = make_conv_classifier_config(
        in_shape=in_shape, num_classes=3, channels=channels,
        fc_widths=[10], final_spatial=4,
        highway_every=2, skip_span=2, bu_skip_via="aux",
        config_kwargs={"bidirectional": True, "highway_alpha": 0.1, "activity_norm": "rms"},
    )
    m = GraphModel(cfg, key=KEY)
    obs = {"x": jr.normal(KEY, in_shape), "y": jax.nn.one_hot(2, 3)}
    # Both td and bu init sweeps work cleanly (verifying every Conv2d / ConvTranspose2d / skip op shape!)
    s_td = m.init_activities({}, None, obs, direction="td")
    s_bu = m.init_activities({}, None, obs, direction="bu")
    assert s_td["c0"].shape == s_bu["c0"].shape
    settled = m.settle_scan(optax.sgd(0.05), {}, obs, n_steps=4)
    grads = m.param_grad({}, settled, obs)
    assert all(jnp.all(jnp.isfinite(l)) for l in jax.tree_util.tree_leaves(grads))
