"""graph/builders.py

Everything that turns a `GraphModelConfig` into built node modules, kept
OUT of `GraphModel` so the model stays about data flow and so new node
families register here (or in their own module) without touching it:

  * the combine rules (`combined_shape` / `combine`): how several parent
    (or child) states become the single array a node consumes. The shape
    rule (used at build time) and the array rule (used at run time, in the
    model) are deliberately written side by side so they cannot drift.
  * the kind registry (`BUILDERS`, `register_node`): `NodeSpec.kind` ->
    how to build that node and which combine layout it wants.
  * `build_nodes`: the loop `GraphModel.__init__` calls.

Combine layouts (a property of the CONSUMING node kind):

  "flat"    flatten every input and concatenate -> 1-D. For dense nodes.
  "spatial" a single input passes through unchanged (any rank); several
            1-D inputs concatenate; several (C, H, W) inputs with equal
            (H, W) concatenate along channels. Anything else is an error.
            For conv nodes.

Adding a node kind = write the node (a `NodeBase` subclass), then register
a builder for it:

    @register_node("my_kind", input_layout="flat")
    def _build_my_kind(ctx: BuildContext) -> NodeBase: ...

Custom kinds must be registered (i.e. their module imported) before
loading a checkpoint that uses them.
"""

import zlib
from dataclasses import dataclass
from math import prod
from typing import Callable, Dict, NamedTuple, Optional, Sequence, Tuple

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from pc_nox.core.activations import ACT_FN_REGISTRY

from .config import GraphModelConfig, NodeSpec
from .nodes.base import NodeBase
from .nodes.conv import (
    PcnConvNode,
    TpchConvNode,
    CONV_OPTION_KEYS,
    TPCH_CONV_OPTION_KEYS,
    TPCH_CONV_MOD_OPTION_KEYS,
)
from .nodes.dpc import DpcModulatorNode, DPC_OPTION_KEYS
from .nodes.input import InputNode
from .nodes.modulation import MOD_OPTION_KEYS
from .nodes.pcn import PcnNode
from .nodes.aux import AuxNode
# nodes/tpch.py is the ONLY file that imports the tPC-H layers from the tpch package
from .nodes.tpch import (
    TpchControlNode, TpchHiddenNode, TpchObservationNode,
)

LAYOUTS = ("flat", "spatial")


# --------------------------------------------------------------------------- #
# Combine rules
# --------------------------------------------------------------------------- #

def combined_shape(shapes: Sequence[Tuple[int, ...]], layout: str) -> Tuple[int, ...]:
    """Shape of the combined input for these parent (or child) shapes."""
    shapes = [tuple(s) for s in shapes]
    if not shapes:
        raise ValueError("cannot combine an empty list of shapes")
    if layout == "flat":
        return (sum(prod(s) for s in shapes),)
    if layout == "spatial":
        if len(shapes) == 1:
            return shapes[0]
        if all(len(s) == 1 for s in shapes):
            return (sum(s[0] for s in shapes),)
        if all(len(s) == 3 for s in shapes) and len({s[1:] for s in shapes}) == 1:
            return (sum(s[0] for s in shapes), *shapes[0][1:])
        raise ValueError(
            f"cannot combine shapes {shapes} for a spatial consumer: several inputs must be "
            "all 1-D, or all (C, H, W) with identical (H, W)"
        )
    raise ValueError(f"unknown layout {layout!r}; expected one of {LAYOUTS}")


def combine(arrays: Sequence[Array], layout: str) -> Array:
    """Array counterpart of `combined_shape` (same rules, run at trace time)."""
    if layout == "flat":
        return jnp.concatenate([jnp.reshape(a, (-1,)) for a in arrays])
    if layout == "spatial":
        if len(arrays) == 1:
            return arrays[0]
        return jnp.concatenate(list(arrays), axis=0)   # 1-D: concat; (C,H,W): channel-concat
    raise ValueError(f"unknown layout {layout!r}; expected one of {LAYOUTS}")


def combine_normed(arrays: Sequence[Array], layout: str, stat: Optional[Callable] = None,
                   mode: str = "joint") -> Array:
    """`combine`, plus an activity-norm statistic (see nodes/norm.py).

    stat=None   -> plain combine.
    "per_source" -> stat on each parent/child array BEFORE concatenation.
    "joint"      -> stat on the combined array AFTER concatenation.
    The statistic preserves shape, so `combined_shape` needs no counterpart."""
    if stat is None:
        return combine(arrays, layout)
    if mode == "per_source":
        return combine([stat(a) for a in arrays], layout)
    return stat(combine(arrays, layout))

# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

class BuildContext(NamedTuple):
    """Everything a node builder is given.

    Attributes:
        spec: The node's `NodeSpec`.
        parent_shape: Combined parent shape (per the kind's layout), or
            None if the node has no parents.
        skip_parents_shape: Combined shape of the top-down skip sources, or
            None if there are none.
        child_shape: Combined child shape, or None unless the spec is
            `bidirectional`.
        skip_children_shape: Combined shape of the bottom-up skip sources, or
            None unless the spec is `bidirectional` and lists some.
        activity_norm, activity_norm_inputs: Resolved activity-norm name and the
            config's scope (see `nodes/activity_norm.py`).
        td_act_fn: Resolved top-down activation callable (spec override or model default).
        bu_act_fn: Resolved bottom-up activation callable (spec override or model default).
        input_size: The config's control-input width (0 = none).
        key: A PRNG key unique to this node (see `node_key`).
    """
    spec: NodeSpec
    parent_shape: Optional[Tuple[int, ...]]
    skip_parents_shape: Optional[Tuple[int, ...]]
    child_shape: Optional[Tuple[int, ...]]
    skip_children_shape: Optional[Tuple[int, ...]]
    td_act_fn: Callable
    bu_act_fn: Callable
    input_size: int
    activity_norm: str
    activity_norm_inputs: Tuple[str, ...]
    key: PRNGKeyArray
    modulator_parents_shape: Optional[Tuple[int, ...]] = None


@dataclass(frozen=True)
class NodeBuilder:
    build: Callable[[BuildContext], NodeBase]
    input_layout: str = "flat"


BUILDERS: Dict[str, NodeBuilder] = {}


def register_node(kind: str, *, input_layout: str = "flat"):
    """Decorator registering a builder function for `NodeSpec.kind`."""
    if input_layout not in LAYOUTS:
        raise ValueError(f"input_layout must be one of {LAYOUTS}, got {input_layout!r}")

    def decorator(fn: Callable[[BuildContext], NodeBase]):
        if kind in BUILDERS:
            raise ValueError(f"node kind {kind!r} already registered")
        BUILDERS[kind] = NodeBuilder(build=fn, input_layout=input_layout)
        return fn

    return decorator


def get_builder(kind: str) -> NodeBuilder:
    try:
        return BUILDERS[kind]
    except KeyError:
        raise KeyError(
            f"unknown node kind {kind!r}; registered kinds: {sorted(BUILDERS)}. If this is a "
            "custom kind, import the module that registers it (see register_node) before building or loading."
        ) from None


# --------------------------------------------------------------------------- #
# Built-in kinds
# --------------------------------------------------------------------------- #

def _require(cond: bool, spec: NodeSpec, msg: str) -> None:
    if not cond:
        raise ValueError(f"node {spec.name!r} (kind {spec.kind!r}): {msg}")


# Options every skip-capable node accepts: the mode of its top-down / bottom-up skip op (see nodes/skip.py).
SKIP_OPTION_KEYS = frozenset({"skip_td", "skip_bu"})


def _no_options(spec: NodeSpec, allowed=()) -> None:
    unknown = set(spec.opts) - set(allowed)
    _require(not unknown, spec, f"takes no options other than {sorted(allowed) or 'none'}, got {sorted(unknown)}")


def _skip_kwargs(ctx: BuildContext) -> dict:
    """Constructor kwargs for the skip ops: the modes (spec options `skip_td` / `skip_bu`, default "auto") and a seed
    for the frozen "random" mode, derived from the node NAME so a reloaded checkpoint regenerates the same matrix."""
    o = ctx.spec.opts
    return dict(skip_mode_td=o.get("skip_td", "auto"), skip_mode_bu=o.get("skip_bu", "auto"),
                skip_seed=zlib.crc32(f"skip:{ctx.spec.name}".encode()) & 0x7FFFFFFF)


def _mod_kwargs(ctx: BuildContext) -> dict:
    """Extract DPC modulation constructor kwargs from `spec.options`."""
    return {k: v for k, v in ctx.spec.opts.items() if k in MOD_OPTION_KEYS}


@register_node("tpch_control", input_layout="flat")
def _build_tpch_control(ctx: BuildContext) -> NodeBase:
    s = ctx.spec
    _no_options(s, SKIP_OPTION_KEYS | MOD_OPTION_KEYS)
    _require(not s.parents, s, "a control node has no parents")
    _require(len(s.shape) == 1, s, f"shape must be 1-D, got {s.shape}")
    bi = bool(s.bidirectional)
    return TpchControlNode(
        own_size=s.shape[0], 
        child_size=ctx.child_shape[0] if bi else None, 
        bidirectional=s.bidirectional, 
        input_size=ctx.input_size, 
        td_act_fn=ctx.td_act_fn, 
        bu_act_fn=ctx.bu_act_fn, 
        alpha=s.alpha, 
        activity_norm=ctx.activity_norm, activity_norm_inputs=ctx.activity_norm_inputs, key=ctx.key,
        skip_shape_td=ctx.skip_parents_shape,
        skip_shape_bu=ctx.skip_children_shape if bi else None,
        modulator_size=ctx.modulator_parents_shape[0] if ctx.modulator_parents_shape else None,
        **_skip_kwargs(ctx),
        **_mod_kwargs(ctx),
    )


@register_node("tpch_hidden", input_layout="flat")
def _build_tpch_hidden(ctx: BuildContext) -> NodeBase:
    s = ctx.spec
    _no_options(s, SKIP_OPTION_KEYS | MOD_OPTION_KEYS)
    _require(bool(s.parents), s, "a hidden node needs at least one parent")
    _require(len(s.shape) == 1, s, f"shape must be 1-D, got {s.shape}")
    bi = bool(s.bidirectional)
    _require(not bi or ctx.child_shape is not None, s, "bidirectional=True but the node has no children")
    return TpchHiddenNode(
        own_size=s.shape[0], 
        child_size=ctx.child_shape[0] if bi else None, 
        bidirectional=bi, 
        parent_size=ctx.parent_shape[0], 
        td_act_fn=ctx.td_act_fn, 
        bu_act_fn=ctx.bu_act_fn, 
        alpha=s.alpha, 
        activity_norm=ctx.activity_norm, activity_norm_inputs=ctx.activity_norm_inputs, key=ctx.key,
        skip_shape_td=ctx.skip_parents_shape,
        skip_shape_bu=ctx.skip_children_shape if bi else None,
        modulator_size=ctx.modulator_parents_shape[0] if ctx.modulator_parents_shape else None,
        **_skip_kwargs(ctx),
        **_mod_kwargs(ctx),
    )


@register_node("dpc_modulator", input_layout="flat")
def _build_dpc_modulator(ctx: BuildContext) -> NodeBase:
    s = ctx.spec
    _no_options(s, SKIP_OPTION_KEYS | DPC_OPTION_KEYS)
    _require(len(s.shape) == 1, s, f"shape must be 1-D, got {s.shape}")
    _require(s.alpha is None, s, "dpc_modulator uses dynamics_mode / stickiness_alpha / alpha_min / alpha_max options, not NodeSpec.alpha")
    bi = bool(s.bidirectional)
    _require(not bi or ctx.child_shape is not None, s, "bidirectional=True but the node has no regular children")
    dpc_opts = {k: v for k, v in s.opts.items() if k in DPC_OPTION_KEYS}
    return DpcModulatorNode(
        own_size=s.shape[0],
        parent_size=ctx.parent_shape[0] if ctx.parent_shape else None,
        child_size=ctx.child_shape[0] if bi else None,
        input_size=ctx.input_size,
        td_act_fn=ctx.td_act_fn,
        bu_act_fn=ctx.bu_act_fn,
        bidirectional=bi,
        activity_norm=ctx.activity_norm,
        activity_norm_inputs=ctx.activity_norm_inputs,
        skip_shape_td=ctx.skip_parents_shape,
        skip_shape_bu=ctx.skip_children_shape if bi else None,
        key=ctx.key,
        **_skip_kwargs(ctx),
        **dpc_opts,
    )


@register_node("tpch_obs", input_layout="flat")
def _build_tpch_obs(ctx: BuildContext) -> NodeBase:
    s = ctx.spec
    _no_options(s, {"skip_td"})
    _require(bool(s.parents), s, "an observation node needs at least one parent")
    _require(len(s.shape) == 1, s, f"shape must be 1-D, got {s.shape}")
    _require(s.alpha is None, s, "an observation node has no memory, so alpha must be None")
    # loss is chosen by the spec's `energy` ("pc" = squared error, "ce" = cross-entropy), not here
    return TpchObservationNode(
        obs_size=s.shape[0], parent_size=ctx.parent_shape[0], key=ctx.key,
        activity_norm=ctx.activity_norm, activity_norm_inputs=ctx.activity_norm_inputs, 
        skip_shape_td=ctx.skip_parents_shape,
        skip_mode_td=_skip_kwargs(ctx)["skip_mode_td"], skip_seed=_skip_kwargs(ctx)["skip_seed"],
    )


@register_node("input", input_layout="spatial")
def _build_input(ctx: BuildContext) -> NodeBase:
    s = ctx.spec
    _require(not s.parents, s, "an input node has no parents")
    _require(s.clamped, s, "an input node is data, so it must be clamped=True")
    _require(s.alpha is None, s, "an input node has no memory, so alpha must be None")
    if not s.bidirectional:
        # The plain, weightless data node. Conv options (the bottom-up `bu_*` ones) are accepted but unused, so a spec
        # can size this node's bottom-up op without knowing whether the model will be bidirectional.
        _no_options(s, CONV_OPTION_KEYS)
        return InputNode(s.shape)
    # A bidirectional input is a data root that is PREDICTED from its children (the paper's generative term on x1):
    # a bottom-up-only conv or dense node, chosen by the declared shape.
    _require(ctx.child_shape is not None, s, "a bidirectional input node needs at least one child to predict it from")
    if len(s.shape) == 3:
        return _conv_node(ctx, None)
    _require(len(s.shape) == 1, s, f"shape must be (D,) or (C, H, W), got {s.shape}")
    _no_options(s, SKIP_OPTION_KEYS)
    return PcnNode(
        s.shape[0], None, ctx.child_shape[0], ctx.td_act_fn, ctx.bu_act_fn, True, False,
        activity_norm=ctx.activity_norm, activity_norm_inputs=ctx.activity_norm_inputs,
        skip_shape_bu=ctx.skip_children_shape, key=ctx.key, **_skip_kwargs(ctx),
    )


@register_node("pcn", input_layout="flat")
def _build_pcn(ctx: BuildContext) -> NodeBase:
    s, bi = ctx.spec, bool(ctx.spec.bidirectional)
    _require(s.alpha is None, s, "a static PCN node has no memory, so alpha must be None")
    _require(len(s.shape) == 1, s, f"shape must be 1-D, got {s.shape}")
    unknown = set(s.opts) - {"prior"} - SKIP_OPTION_KEYS
    _require(not unknown, s, f"takes no options other than 'prior' and {sorted(SKIP_OPTION_KEYS)}, got {sorted(unknown)}")
    return PcnNode(
        own_size=s.shape[0],
        parent_size=ctx.parent_shape[0] if ctx.parent_shape else None,
        child_size=ctx.child_shape[0] if (bi and ctx.child_shape) else None,
        td_act_fn=ctx.td_act_fn, bu_act_fn=ctx.bu_act_fn, bidirectional=bi,
        has_prior=bool(s.opts.get("prior", True)),
        activity_norm=ctx.activity_norm, activity_norm_inputs=ctx.activity_norm_inputs, 
        skip_shape_td=ctx.skip_parents_shape, skip_shape_bu=ctx.skip_children_shape,
        key=ctx.key, **_skip_kwargs(ctx),
    )

def _conv_node(ctx: BuildContext, parent_shape) -> PcnConvNode:
    s = ctx.spec
    unknown = set(s.opts) - CONV_OPTION_KEYS - SKIP_OPTION_KEYS
    _require(not unknown, s, f"unknown conv options {sorted(unknown)}; allowed: {sorted(CONV_OPTION_KEYS | SKIP_OPTION_KEYS)}")
    conv_opts = {k: v for k, v in s.opts.items() if k in CONV_OPTION_KEYS}
    bi = bool(s.bidirectional)
    return PcnConvNode(
        parent_shape=parent_shape, own_shape=s.shape,
        child_shape=ctx.child_shape if bi else None,
        td_act_fn=ctx.td_act_fn, bu_act_fn=ctx.bu_act_fn, bidirectional=bi,
        activity_norm=ctx.activity_norm, activity_norm_inputs=ctx.activity_norm_inputs, key=ctx.key,
        skip_shape_td=ctx.skip_parents_shape,
        skip_shape_bu=ctx.skip_children_shape if bi else None,
        **conv_opts, **_skip_kwargs(ctx),
    )
@register_node("pcn_conv", input_layout="spatial")
def _build_pcn_conv(ctx: BuildContext) -> NodeBase:
    s = ctx.spec
    _require(bool(s.parents) or s.bidirectional, s, "a conv node needs at least one parent (or bidirectional=True, for a bottom-up-only data root)")
    _require(s.alpha is None, s, "conv nodes are not leaky (no eligibility traces), alpha must be None")
    return _conv_node(ctx, ctx.parent_shape)


@register_node("tpch_conv", input_layout="spatial")
def _build_tpch_conv(ctx: BuildContext) -> NodeBase:
    s = ctx.spec
    _require(not s.clamped, s, "a temporal conv node is recurrent and cannot be clamped=True")
    _require(len(s.shape) == 3, s, f"shape must be (C, H, W), got {s.shape}")
    _require(s.alpha is None, s, "conv nodes are not leaky (no eligibility traces), alpha must be None")
    bi = bool(s.bidirectional)
    _require(not bi or ctx.child_shape is not None, s, "bidirectional=True but the node has no children")
    allowed = TPCH_CONV_OPTION_KEYS | SKIP_OPTION_KEYS | MOD_OPTION_KEYS
    unknown = set(s.opts) - allowed
    _require(not unknown, s, f"unknown tpch_conv options {sorted(unknown)}; allowed: {sorted(allowed)}")
    if ctx.modulator_parents_shape is not None:
        _require(
            len(ctx.modulator_parents_shape) == 1,
            s,
            f"modulator_parents must combine to a 1-D vector, got shape {ctx.modulator_parents_shape}",
        )
        mod_mode = s.opts.get("mod_mode", "gain")
        _require(mod_mode == "gain", s, f"tpch_conv modulation only supports mod_mode='gain' (channel-wise FiLM), got {mod_mode!r}")
        mod_source = s.opts.get("mod_source", "modulator")
        _require(mod_source == "modulator", s, f"tpch_conv modulation only supports mod_source='modulator', got {mod_source!r}")
        mod_channels = s.opts.get("mod_channels", ("rec",))
        chans = (mod_channels,) if isinstance(mod_channels, str) else tuple(mod_channels)
        _require(chans == ("rec",), s, f"tpch_conv modulation only supports mod_channels=('rec',), got {mod_channels!r}")
    conv_opts = {k: v for k, v in s.opts.items() if k in TPCH_CONV_OPTION_KEYS}
    mod_opts = {k: v for k, v in s.opts.items() if k in TPCH_CONV_MOD_OPTION_KEYS}
    return TpchConvNode(
        own_shape=s.shape,
        parent_shape=ctx.parent_shape,
        child_shape=ctx.child_shape if bi else None,
        td_act_fn=ctx.td_act_fn,
        bu_act_fn=ctx.bu_act_fn,
        bidirectional=bi,
        activity_norm=ctx.activity_norm,
        activity_norm_inputs=ctx.activity_norm_inputs,
        skip_shape_td=ctx.skip_parents_shape,
        skip_shape_bu=ctx.skip_children_shape if bi else None,
        modulator_size=ctx.modulator_parents_shape[0] if ctx.modulator_parents_shape else None,
        key=ctx.key,
        **conv_opts,
        **mod_opts,
        **_skip_kwargs(ctx),
    )


@register_node("aux", input_layout="spatial")
def _build_aux(ctx: BuildContext) -> NodeBase:
    """An identity node: a delayed copy of ONE neighbour, so a skip arrives in step with the main path.

    option pathway="td" (default): a copy of a parent, predicted top-down. The source is listed in
        `skip_parents` (recommended wiring) or, in the older "parents" wiring, in `parents`.
        Must be bidirectional=False: a bottom-up path would pull its state toward its consumer.
    option pathway="bu": a copy of a child, predicted bottom-up. The source is listed in
        `skip_children`; the node has no parents and must be bidirectional=True.
    """
    s, shape = ctx.spec, tuple(ctx.spec.shape)
    opts = s.opts
    unknown = set(opts) - {"pathway"}
    _require(not unknown, s, f"takes no options other than 'pathway', got {sorted(unknown)}")
    pathway = opts.get("pathway", "td")
    _require(pathway in ("td", "bu"), s, f"pathway must be 'td' or 'bu', got {pathway!r}")
    _require(not s.clamped, s, "an aux node is an inferred state, so it must be clamped=False")
    _require(s.alpha is None, s, "an aux node has no memory, so alpha must be None")
    if pathway == "td":
        _require(not s.skip_children, s, "a top-down aux node lists no skip_children")
        _require(not s.bidirectional, s, "a top-down aux node is a plain copy of its source and must be "
                 "bidirectional=False (set it explicitly: a model-wide bidirectional=True would otherwise apply)")
        _require(len(s.parents) + len(s.skip_parents) == 1, s,
                 f"a top-down aux node copies exactly one source, listed in skip_parents (or, in 'parents' wiring, "
                 f"parents); got parents={s.parents}, skip_parents={s.skip_parents}")
        via_skip = bool(s.skip_parents)
        source_shape = ctx.skip_parents_shape if via_skip else ctx.parent_shape
    else:
        _require(not s.parents and not s.skip_parents, s, "a bottom-up aux node is predicted only from its skip child, "
                 "so it lists no parents or skip_parents")
        _require(bool(s.bidirectional), s, "a bottom-up aux node has a bottom-up path, so it must be bidirectional=True")
        _require(len(s.skip_children) == 1, s, f"a bottom-up aux node copies exactly one skip child, got {s.skip_children}")
        via_skip = False
        source_shape = ctx.skip_children_shape
    _require(source_shape == shape, s, f"source shape {source_shape} must equal the aux shape {shape} (identity map)")
    return AuxNode(shape=shape, pathway=pathway, via_skip=via_skip)

# --------------------------------------------------------------------------- #
# Building
# --------------------------------------------------------------------------- #

def node_key(key: PRNGKeyArray, name: str) -> PRNGKeyArray:
    """A key unique to the node NAME (not its position), so adding or
    removing other nodes never changes this node's initial weights.
    (crc32, not `hash`, which is salted per Python process.)"""
    return jr.fold_in(key, zlib.crc32(name.encode()))

class InputShapes(NamedTuple):
    parent: Optional[Tuple[int, ...]]
    skip_parents: Optional[Tuple[int, ...]]
    child: Optional[Tuple[int, ...]]
    skip_children: Optional[Tuple[int, ...]]
    modulator_parents: Optional[Tuple[int, ...]] = None

def input_shapes(config: GraphModelConfig, spec: NodeSpec) -> InputShapes:
    """Combined shapes (per the kind's layout) of a node's parents, skip parents,
    children, skip children, and modulator parents. The two child-side shapes
    only exist for bidirectional nodes."""
    layout = get_builder(spec.kind).input_layout

    def comb(names):                       # None if there are no such neighbours
        return combined_shape([config.spec(n).shape for n in names], layout) if names else None

    bi = bool(spec.bidirectional)
    return InputShapes(
        parent=comb(spec.parents),
        skip_parents=comb(spec.skip_parents),
        child=comb(config.children()[spec.name]) if bi else None,
        skip_children=comb(spec.skip_children) if bi else None,
        modulator_parents=comb(spec.modulator_parents),
    )


def resolve_act_fn(name: str) -> Callable:
    try:
        return ACT_FN_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"act_fn={name!r} not in ACT_FN_REGISTRY. If this is a custom activation, "
            f"register it before building or loading: ACT_FN_REGISTRY[{name!r}] = ..."
        ) from None


def build_nodes(config: GraphModelConfig, key: PRNGKeyArray) -> Dict[str, NodeBase]:
    """Build every node in canonical order. Errors are re-raised with the
    node's name and kind attached."""
    nodes: Dict[str, NodeBase] = {}
    for spec in config.node_specs:
        builder = get_builder(spec.kind)
        try:
            shapes = input_shapes(config, spec)
            ctx = BuildContext(
                spec=spec,
                parent_shape=shapes.parent, skip_parents_shape=shapes.skip_parents,
                child_shape=shapes.child,   skip_children_shape=shapes.skip_children,
                td_act_fn=resolve_act_fn(config.get(spec, "td_act_fn")),
                bu_act_fn=resolve_act_fn(config.get(spec, "bu_act_fn")),
                input_size=config.input_size,
                activity_norm=config.get(spec, "activity_norm"),
                activity_norm_inputs=config.activity_norm_inputs,     # model-wide only, see below
                key=node_key(key, spec.name),
                modulator_parents_shape=shapes.modulator_parents,
            )
            nodes[spec.name] = builder.build(ctx)
        except ValueError as e:
            msg = str(e)
            if f"node {spec.name!r}" not in msg:
                msg = f"node {spec.name!r} (kind {spec.kind!r}): {msg}"
            raise ValueError(msg) from e
    return nodes
