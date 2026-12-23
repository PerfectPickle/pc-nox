"""utils/node_specs.py

Helpers that build `NodeSpec` tuples for `GraphModel`, so large networks do not
have to be written out node by node.

DESIGN. Four small layers, each usable on its own, each taking and returning
plain tuples of `NodeSpec` (specs are frozen, so nothing is ever mutated):

  1. `layer_widths`      -> a tuple of ints (the layer sizes).
  2. `make_chain`        -> a linear run of nodes of ONE kind, optionally attached
                            below an existing node (`parent=`). This is the unit
                            for hand-building "a big sequence of hidden layers",
                            and it works equally for a whole network or a piece.
  3. transforms          -> `replace_specs`, `add_highways`, `add_skips`: take
                            specs (and the names of a chain) and return new specs.
                            Orthogonal features are separate functions rather than
                            flags on one giant function.
  4. presets             -> `make_tpch_specs`, `make_pcn_classifier_specs` (whole
                            network types, written purely in terms of 1-3) and
                            `make_config` / `make_*_config`, which also set the
                            MODEL-WIDE settings that a NodeSpec cannot carry
                            (`input_size`, defaults, ...).

There is no "whole network vs partial" mode: a chain with `parent=None` is a root
chain, a chain with `parent="x"` hangs below node "x", and the transforms take
explicit names, so the same functions cover both uses.

CONVENTIONS
  * Names must be valid Python identifiers (NodeSpec enforces this), so layers are
    named "h0", "h1", ... and never "0", "1".
  * `None` for an act_fn / energy / bidirectional means INHERIT the model-wide
    default (the NodeSpec convention), not "off".
  * A chain of one node is named exactly `prefix` ("core", "obs"), not "core0".
  * Pass freshly built specs to the transforms, not `config.node_specs`: the
    latter have their levels resolved and pinned, which stops them re-deriving.

SKIPS (see `add_skips`). A skip block runs from a SOURCE node to a CONSUMER node
`span` hops further down the chain.
  top-down skip     the consumer's td prediction gets "+ skip(source)" outside its
                    activation. Listed in the consumer's `skip_parents`.
  bottom-up skip    the source's bu prediction gets "+ skip(consumer)" outside its
                    activation. Listed in the source's `skip_children`.
Each pathway gets its OWN aux chain: a td aux node is a delayed copy of the source
(predicted only from its skip parent), a bu aux node a delayed copy of the consumer
(predicted only from its skip child). They are never one shared bidirectional node:
a node predicted from both sides settles on the AVERAGE of its neighbours, so a
shared chain would interpolate between source and consumer instead of copying either.

PLACEMENT. An "outer" skip (the default) is added AFTER the receiver's activation, through `skip_parents` /
`skip_children`. An "inner" skip joins the receiver's ordinary inputs instead: the source (or last aux node) becomes a
regular parent, concatenated with the main parent and passed through the receiver's own weights and activation. A regular
edge is two-way, so the same edge also makes the consumer a regular child of the source in a bidirectional model.

REQUIREMENTS ON THE LIBRARY (these helpers only set spec fields):
  * NodeSpec fields `highway_from_td`, `highway_from_bu`, `skip_parents`, `skip_children`.
  * config: `skip_parents` counts as a parent edge for level resolution and unknown-name
    checks, but NOT for `children()`. `X.skip_children` containing `Y` counts as X being a
    LEVEL-parent of Y, so bottom-up aux chains get aligned levels automatically.
  * model: skip edges NEVER feed `parents_curr` / `children_curr` (a td aux node is a
    copy of its source; as a regular child it would let the source's bottom-up path
    predict itself from that copy). They are gathered into `skip_parents_curr` /
    `skip_children_curr`.
  * an "aux" node kind with option pathway="td" (default; reads skip_parents_curr, or
    parents_curr when aux_wiring="parents") or pathway="bu" (bidirectional=True, no td
    prediction, reads skip_children_curr). `validate_pairings` must accept such a
    bu-only inferred node (it currently requires "td"); `init_activities` already
    starts a node with no prediction in the sweep direction at zero.
"""

import math
import warnings
from dataclasses import replace
from typing import Callable, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union

from pc_nox.core.eligibility import is_vector_alpha, log_spaced_alphas
from pc_nox.models.graph.config import GraphModelConfig, NodeSpec

Shape = Union[int, Tuple[int, ...]]
Selector = Union[str, Iterable[str], Callable[[NodeSpec], bool]]

WIDTH_PROFILES = ("linear", "hourglass", "barrel", "constant")
SKIP_VIA = ("aux", "direct")
AUX_WIRING = ("skip", "parents")
PLACEMENTS = ("outer", "inner")
_SPATIAL_KINDS = ("pcn_conv", "tpch_conv")      # node kinds that join several inputs along channels, so they need a shared H x W
_RESERVED = ("name", "kind", "shape", "parents")


# --------------------------------------------------------------------------- #
# 1. Layer widths
# --------------------------------------------------------------------------- #

def layer_widths(first: int, last: int, num_layers: int, profile: str = "linear", min_width: int = 1) -> Tuple[int, ...]:
    """Layer sizes from `first` (the root side, no parents) to `last` (the leaf side).

    (Named first/last rather than highest/lowest: in this library a node's level
    GROWS towards the leaves, so "highest level" is ambiguous.)

    Args:
        first, last: Sizes of the two end layers (kept exactly).
        num_layers: Number of layers INCLUDING both ends.
        profile: How the interior is shaped.
            "linear"    straight-line interpolation from `first` to `last`.
            "hourglass" the linear value, shrunk smoothly to half in the middle.
            "barrel"    the linear value, grown smoothly to double in the middle.
            "constant"  uniform width `first` for every non-leaf layer, keeping `last` exact.
        min_width: Floor applied to INTERIOR layers (end layers are never changed).
    """
    if profile not in WIDTH_PROFILES:
        raise ValueError(f"profile must be one of {WIDTH_PROFILES}, got {profile!r}")
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if first < 1 or last < 1 or min_width < 1:
        raise ValueError("first, last and min_width must be >= 1")
    if num_layers == 1:
        return (first,)
    if profile == "constant":
        return (first,) * (num_layers - 1) + (last,)
    widths: List[int] = []
    for i in range(num_layers):
        t = i / (num_layers - 1)                       # 0 at `first`, 1 at `last`
        w = first + (last - first) * t
        bump = math.sin(math.pi * t)                   # 0 at both ends, 1 in the middle
        if profile == "hourglass":
            w *= 1.0 - 0.5 * bump
        elif profile == "barrel":
            w *= 1.0 + bump
        widths.append(max(min_width, int(round(w))))
    widths[0], widths[-1] = first, last
    return tuple(widths)


# --------------------------------------------------------------------------- #
# 2. Chains
# --------------------------------------------------------------------------- #

class Chain(NamedTuple):
    """A run of connected nodes. `specs` is a tuple of NodeSpec; the properties
    are the main-path names, which the transforms below take as `names`."""
    specs: Tuple[NodeSpec, ...]

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(s.name for s in self.specs)

    @property
    def first(self) -> str:
        return self.specs[0].name

    @property
    def last(self) -> str:
        return self.specs[-1].name


def make_chain(kind: str, widths: Sequence[Shape], prefix: str = "h", parent: Optional[str] = None, **spec_kwargs) -> Chain:
    """A linear chain of nodes of one `kind`: node i has node i-1 as its only parent.

    Args:
        kind: A registered node kind ("pcn", "pcn_conv", "tpch_hidden", ...).
        widths: One shape per node (an int, or a tuple such as (C, H, W)).
        prefix: Name stem: "h" gives h0, h1, ... (a single node is just "h").
        parent: Name of an existing node to attach the first node below
            (None = the first node is a root).
        **spec_kwargs: Any other NodeSpec field, applied to EVERY node
            (clamped=, energy=, td_act_fn=, bidirectional=, alpha=, options=, ...).
            An unknown field raises the dataclass's own TypeError.
    """
    widths = list(widths)
    if not widths:
        raise ValueError("widths must not be empty")
    if not isinstance(prefix, str) or not f"{prefix}0".isidentifier():
        raise ValueError(f"prefix {prefix!r} must make valid identifiers (e.g. 'h' -> 'h0')")
    bad = [k for k in _RESERVED if k in spec_kwargs]
    if bad:
        raise TypeError(f"{bad} are set by make_chain; to choose the first node's parent use parent=")
    names = [prefix] if len(widths) == 1 else [f"{prefix}{i}" for i in range(len(widths))]
    specs = []
    for i, (name, w) in enumerate(zip(names, widths)):
        above = parent if i == 0 else names[i - 1]
        specs.append(NodeSpec(name=name, kind=kind, shape=w, parents=(above,) if above else (), **spec_kwargs))
    return Chain(tuple(specs))


# --------------------------------------------------------------------------- #
# 3. Transforms
# --------------------------------------------------------------------------- #

def _select(specs: Sequence[NodeSpec], where: Selector) -> frozenset:
    if callable(where):
        return frozenset(s.name for s in specs if where(s))
    wanted = frozenset([where] if isinstance(where, str) else where)
    unknown = wanted - {s.name for s in specs}
    if unknown:
        raise KeyError(f"no spec(s) named {sorted(unknown)}; have {[s.name for s in specs]}")
    return wanted


def replace_specs(specs: Sequence[NodeSpec], where: Selector, **changes) -> Tuple[NodeSpec, ...]:
    """Apply `changes` to the selected nodes (a name, names, or a predicate on NodeSpec).

    `options=` is MERGED into each node's existing options rather than replacing
    them. This is the escape hatch for anything the helpers do not cover:
        specs = replace_specs(specs, "h3", energy="meta")
        specs = replace_specs(specs, lambda s: s.kind == "pcn", weight_norm="variance")
    """
    chosen = _select(specs, where)
    new_opts = changes.pop("options", None)
    out = []
    for s in specs:
        if s.name not in chosen:
            out.append(s)
            continue
        kw = dict(changes)
        if new_opts is not None:
            kw["options"] = {**s.opts, **dict(new_opts)}
        out.append(replace(s, **kw))                    # re-runs NodeSpec validation
    return tuple(out)


def set_log_spaced_alphas(
    specs: Sequence[NodeSpec],
    where: Selector,
    alpha_min: Optional[float] = None,
    alpha_max: float = 1.0,
    *,
    max_delay: Optional[float] = None,
) -> Tuple[NodeSpec, ...]:
    """Assign each selected node a fixed, log-spaced per-unit `alpha` vector.

    Stage 1 hierarchical-separation transform: give top temporal node(s) (e.g.
    `"core"` or `["core", "h0"]`) a fixed per-unit leak vector spanning
    `[alpha_min, alpha_max]` (or `[1 / max_delay, alpha_max]`) while leaving
    all other nodes (such as lower hidden feature extractors) untouched.

    Args:
        specs: Sequence of `NodeSpec`s.
        where: Node selector (name, iterable of names, or predicate on `NodeSpec`),
            same convention as `replace_specs`.
        alpha_min: Minimum (slowest) leak rate; defaults to `0.05` if `max_delay`
            is also None. Mutually exclusive with `max_delay`.
        alpha_max: Maximum (fastest) leak rate, default `1.0`.
        max_delay: Optional target delay horizon $T_{\\max} \\ge 1$, setting
            `alpha_min = 1.0 / max_delay`.

    Returns:
        Updated tuple of `NodeSpec`s with fixed per-unit `alpha` tuples on the
        selected nodes.

    Raises:
        KeyError: If `where` names a node not in `specs`.
        ValueError: If any selected node is clamped, has non-1-D shape, or if
            bounds are invalid.
    """
    chosen = _select(specs, where)
    out = []
    for s in specs:
        if s.name not in chosen:
            out.append(s)
            continue
        if s.clamped:
            raise ValueError(f"cannot set log-spaced alpha on clamped node {s.name!r}")
        if len(s.shape) != 1:
            raise ValueError(f"per-unit log-spaced alpha requires 1-D shape on node {s.name!r}, got {s.shape}")
        vec = log_spaced_alphas(s.shape[0], alpha_min=alpha_min, alpha_max=alpha_max, max_delay=max_delay)
        out.append(replace(s, alpha=vec))
    return tuple(out)


def _resolve_alpha_bound(
    alpha_val: Optional[float],
    max_delay: Optional[float],
    default_alpha: float,
    label_alpha: str,
    label_delay: str,
) -> float:
    """Resolve an `(alpha_min, max_delay)` pair into a validated float in `(0, 1]`."""
    if alpha_val is not None and max_delay is not None:
        raise ValueError(f"pass at most one of {label_alpha} and {label_delay}, not both")
    if max_delay is not None:
        if isinstance(max_delay, bool) or not isinstance(max_delay, (int, float)) or not math.isfinite(max_delay) or max_delay < 1.0:
            raise ValueError(f"{label_delay} must be finite and >= 1.0, got {max_delay!r}")
        return 1.0 / float(max_delay)
    if alpha_val is not None:
        if isinstance(alpha_val, bool) or not isinstance(alpha_val, (int, float)) or not math.isfinite(alpha_val):
            raise ValueError(f"{label_alpha} must be a finite float in (0, 1], got {alpha_val!r}")
        return float(alpha_val)
    return float(default_alpha)


def set_hierarchical_log_spaced_alphas(
    specs: Sequence[NodeSpec],
    names: Sequence[str],
    *,
    alpha_min_top: Optional[float] = None,
    alpha_min_bottom: Optional[float] = None,
    alpha_max: float = 1.0,
    max_delay_top: Optional[float] = None,
    max_delay_bottom: Optional[float] = None,
    fast_bottom_layers: int = 0,
) -> Tuple[NodeSpec, ...]:
    """Assign progressively longer per-unit log-spaced timescales moving UP a chain.

    Leaves the last `fast_bottom_layers` nodes in `names` (closest to the
    observation) non-leaky (`alpha=None`), and assigns every remaining upper node
    a fixed per-unit log-spaced `alpha` vector in `[alpha_min_l, alpha_max]`,
    where `alpha_min_l` itself progresses geometrically from `alpha_min_top`
    (most leaky / longest memory at `names[0]`) to `alpha_min_bottom` (least
    leaky / shortest memory at the lowest leaky node).

    Args:
        specs: Sequence of `NodeSpec`s.
        names: Ordered node names from TOP (highest/slowest, e.g. `"core"`) to
            BOTTOM (lowest temporal hidden layer, just above `"obs"`).
        alpha_min_top: Slowest leak rate at the top layer (`names[0]`). Defaults
            to `0.05` if `max_delay_top` is None. Mutually exclusive with
            `max_delay_top`.
        alpha_min_bottom: Slowest leak rate at the lowest leaky layer. Defaults
            to `min(alpha_max, max(0.5, alpha_min_top))` if `max_delay_bottom`
            is None. Mutually exclusive with `max_delay_bottom`.
        alpha_max: Fastest leak rate within every leaky layer (default `1.0`).
        max_delay_top: Optional target delay horizon at the top layer
            (`alpha_min_top = 1.0 / max_delay_top`).
        max_delay_bottom: Optional target delay horizon at the lowest leaky layer
            (`alpha_min_bottom = 1.0 / max_delay_bottom`).
        fast_bottom_layers: Number of layers at the bottom of `names` kept
            completely non-leaky (`alpha=None`). Must be in `[0, len(names)]`.

    Returns:
        Updated tuple of `NodeSpec`s.

    Raises:
        KeyError: If any name in `names` is not in `specs`.
        ValueError: If bounds, `fast_bottom_layers`, or selected node shapes
            are invalid.
    """
    chain = list(names)
    if isinstance(fast_bottom_layers, bool) or not isinstance(fast_bottom_layers, int):
        raise ValueError(f"fast_bottom_layers must be an int, got {fast_bottom_layers!r}")
    if not (0 <= fast_bottom_layers <= len(chain)):
        raise ValueError(f"fast_bottom_layers must be in [0, {len(chain)}], got {fast_bottom_layers}")

    a_max = float(alpha_max)
    a_top = _resolve_alpha_bound(alpha_min_top, max_delay_top, 0.05, "alpha_min_top", "max_delay_top")
    default_bottom = min(a_max, max(0.5, a_top))
    a_bot = _resolve_alpha_bound(alpha_min_bottom, max_delay_bottom, default_bottom, "alpha_min_bottom", "max_delay_bottom")

    if not (0.0 < a_top <= a_bot <= a_max <= 1.0):
        raise ValueError(
            "bounds must satisfy 0 < alpha_min_top <= alpha_min_bottom <= alpha_max <= 1.0, "
            f"got alpha_min_top={a_top!r}, alpha_min_bottom={a_bot!r}, alpha_max={a_max!r}"
        )

    by_name = {s.name: s for s in specs}
    missing = [n for n in chain if n not in by_name]
    if missing:
        raise KeyError(f"names not in specs: {missing}")

    leaky_names = chain[: len(chain) - fast_bottom_layers]
    fast_names = set(chain[len(chain) - fast_bottom_layers :])

    if len(leaky_names) == 0:
        per_layer_min = {}
    elif len(leaky_names) == 1:
        per_layer_min = {leaky_names[0]: a_top}
    else:
        layer_mins = log_spaced_alphas(len(leaky_names), alpha_min=a_top, alpha_max=a_bot)
        per_layer_min = dict(zip(leaky_names, layer_mins))

    out = []
    for s in specs:
        if s.name in fast_names:
            out.append(replace(s, alpha=None))
        elif s.name in per_layer_min:
            if s.clamped:
                raise ValueError(f"cannot set log-spaced alpha on clamped node {s.name!r}")
            if len(s.shape) != 1:
                raise ValueError(f"per-unit log-spaced alpha requires 1-D shape on node {s.name!r}, got {s.shape}")
            vec = log_spaced_alphas(s.shape[0], alpha_min=per_layer_min[s.name], alpha_max=a_max)
            out.append(replace(s, alpha=vec))
        else:
            out.append(s)
    return tuple(out)


def add_k_bases(
    specs: Sequence[NodeSpec],
    where: Selector,
    num_bases: int = 4,
    *,
    mod_mode: str = "basis",
    mod_rank: int = 4,
    mod_channels: Tuple[str, ...] = ("rec",),
    mod_source: Optional[str] = None,
    mod_norm: Optional[str] = None,
    mod_hidden: Optional[int] = None,
    mod_temperature: float = 1.0,
) -> Tuple[NodeSpec, ...]:
    """Attach DPC-style modulated $K$-basis (or low-rank / gain) transitions to
    selected temporal nodes (`tpch_hidden` / `tpch_control`).

    Args:
        specs: Sequence of `NodeSpec`s.
        where: Node selector (name, iterable of names, or predicate on `NodeSpec`).
        num_bases: Number of learnable basis matrices $K \\ge 1$.
        mod_mode: `"basis"` ($K$ full matrices), `"low_rank"` ($V_0 + \\sum w_k A_k B_k$),
            or `"gain"` (per-unit multiplicative gain modulation).
        mod_rank: Factor rank $r$ when `mod_mode="low_rank"`.
        mod_channels: Channels on each node to modulate (default `("rec",)`).
        mod_source: Modulation source (`None` uses the node's default: `"parents_curr"`
            on `tpch_hidden`, `"own_prev"` on `tpch_control`).
        mod_norm: Normalisation on hypernetwork output (`None` uses mode default:
            `"softmax"` for basis/low_rank, `"gain_tanh"` for gain).
        mod_hidden: Optional MLP hidden width for the hypernetwork (`None` = linear).
        mod_temperature: Softmax temperature when `mod_norm="softmax"`.

    Returns:
        Updated tuple of `NodeSpec`s with modulation options merged into selected nodes.
    """
    opts = {
        "num_bases": int(num_bases),
        "mod_mode": mod_mode,
        "mod_rank": int(mod_rank),
        "mod_channels": tuple(mod_channels),
        "mod_temperature": float(mod_temperature),
    }
    if mod_source is not None:
        opts["mod_source"] = mod_source
    if mod_norm is not None:
        opts["mod_norm"] = mod_norm
    if mod_hidden is not None:
        opts["mod_hidden"] = int(mod_hidden)
    return replace_specs(specs, where, options=opts)


def add_dpc_modulator(
    specs: Sequence[NodeSpec],
    targets: Selector,
    *,
    name: str = "dpc_mod",
    dim: int = 8,
    num_bases: int = 4,
    mod_mode: str = "low_rank",
    mod_rank: int = 4,
    mod_channels: Tuple[str, ...] = ("rec",),
    mod_norm: Optional[str] = None,
    mod_hidden: Optional[int] = None,
    mod_temperature: float = 1.0,
    dynamics_mode: str = "adaptive",
    stickiness_alpha: float = 0.05,
    alpha_min: float = 0.02,
    alpha_max: float = 0.85,
    min_precision_scale: float = 0.05,
    use_recurrent: bool = False,
    use_learned_prior: bool = False,
    use_control_input: bool = False,
    td_precision: Optional[float] = None,
    activity_decay: Optional[float] = None,
    parents: Tuple[str, ...] = (),
) -> Tuple[NodeSpec, ...]:
    """Attach an orthogonal `DpcModulatorNode` modulating the selected `targets`.

    The modulator sits orthogonally (at level 0 when parentless) and connects to
    every selected target through `NodeSpec.modulator_parents`, configuring the
    target's modulation options (`num_bases`, `mod_mode`, `mod_source="modulator"`).

    Args:
        specs: Existing sequence of `NodeSpec`s.
        targets: Selector of temporal node(s) to modulate (e.g. `["h0", "h1"]`
            or `["core", "h0", "h1"]`).
        name: Name for the new `dpc_modulator` node.
        dim: Dimensionality $N_h$ of the modulator's regime/context vector.
        num_bases: Number of transition bases $K$ on each modulated target.
        mod_mode: `"low_rank"` (default), `"basis"`, or `"gain"`.
        mod_rank: Factor rank $r$ when `mod_mode="low_rank"`.
        mod_channels: Target channels to modulate (default `("rec",)`).
        mod_norm: Hypernetwork output normalisation (`None` = mode default).
        mod_hidden: Optional hypernetwork MLP hidden width (`None` = linear).
        mod_temperature: Softmax temperature when `mod_norm="softmax"`.
        dynamics_mode: `"adaptive"` (surprise-gated), `"sticky"`, or `"static"`.
        stickiness_alpha: Fixed leak rate for `"sticky"` mode.
        alpha_min, alpha_max, min_precision_scale: Bounds for `"adaptive"` mode.
        use_recurrent: Whether the modulator learns a recurrent meta-transition.
        use_learned_prior: Whether the modulator has a learned target prior.
        use_control_input: Whether the modulator also reads `control_input`.
        td_precision: Optional persistence/prior precision override on the modulator.
        activity_decay: Optional activity regularisation on the modulator state.
        parents: Optional regular parent(s) (e.g. a higher-level `dpc_modulator`).

    Returns:
        New tuple of `NodeSpec`s with the modulator prepended and targets wired.
    """
    specs = tuple(specs)
    existing = {s.name for s in specs}
    if name in existing:
        raise ValueError(f"modulator node name {name!r} is already in use")
    chosen = _select(specs, targets)
    if not chosen:
        raise ValueError("add_dpc_modulator selected no target nodes")

    mod_opts = {
        "dynamics_mode": dynamics_mode,
        "stickiness_alpha": float(stickiness_alpha),
        "alpha_min": float(alpha_min),
        "alpha_max": float(alpha_max),
        "min_precision_scale": float(min_precision_scale),
        "use_recurrent": bool(use_recurrent),
        "use_learned_prior": bool(use_learned_prior),
        "use_control_input": bool(use_control_input),
    }
    mod_spec = NodeSpec(
        name=name,
        kind="dpc_modulator",
        shape=int(dim),
        parents=tuple(parents),
        bidirectional=False,
        td_precision=td_precision,
        activity_decay=activity_decay,
        options=mod_opts,
    )

    target_opts = {
        "num_bases": int(num_bases),
        "mod_mode": mod_mode,
        "mod_rank": int(mod_rank),
        "mod_channels": tuple(mod_channels),
        "mod_source": "modulator",
        "mod_temperature": float(mod_temperature),
    }
    if mod_norm is not None:
        target_opts["mod_norm"] = mod_norm
    if mod_hidden is not None:
        target_opts["mod_hidden"] = int(mod_hidden)

    out = [mod_spec]
    for s in specs:
        if s.name in chosen:
            out.append(replace(
                s,
                modulator_parents=s.modulator_parents + (name,),
                options={**s.opts, **target_opts},
            ))
        else:
            out.append(s)
    return tuple(out)


def add_per_layer_dpc_modulators(
    specs: Sequence[NodeSpec],
    targets: Sequence[str],
    *,
    prefix: str = "dpc_mod",
    dim: int = 8,
    **kwargs,
) -> Tuple[NodeSpec, ...]:
    """Attach one independent `DpcModulatorNode` per target node (`f"{prefix}_{t}"`)."""
    out = tuple(specs)
    for t in targets:
        out = add_dpc_modulator(out, t, name=f"{prefix}_{t}", dim=dim, **kwargs)
    return out


def add_heteroscedastic_precision(
    specs: Sequence[NodeSpec],
    targets: Selector,
    *,
    sources: Union[str, Sequence[str]] = "parents",
    paths: Sequence[str] = ("td",),
    granularity: Optional[str] = None,
    precision_min: Optional[float] = None,
    precision_max: Optional[float] = None,
    precision_hidden: Optional[int] = None,
    precision_stop_grad_to_source: Optional[bool] = None,
) -> Tuple[NodeSpec, ...]:
    """Enable heteroscedastic (or static learned) Gaussian VFE precision on `targets`.

    Sets `energy="heteroscedastic_pc"` and wires `precision_parents` /
    `precision_paths` onto every selected target node.

    Args:
        specs: Existing `NodeSpec` tuple.
        targets: Target node selector (name, iterable of names, or predicate).
        sources: How to choose `precision_parents` for each target:
            - `"parents"`: use each target node's own regular `parents`
              (intrinsic heteroscedastic decoder $p(z | p) = \\mathcal{N}(\\mu(p), \\Pi(p)^{-1})$).
            - `()` (empty tuple/list): static learnable per-unit/channel/scalar
              bounded precision (`in_dim=0`, homoscedastic).
            - A node name string or sequence of node names: drive precision from
              those upstream nodes (which may be an orthogonal `pcn`, `tpch_control`,
              `tpch_hidden`, `dpc_modulator`, or any other lower-level node).
        paths: Prediction paths to equip with learned precision (e.g. `("td",)`
            or `("td", "bu")`).
        granularity: Optional `"unit"`, `"channel"`, or `"scalar"` override.
        precision_min, precision_max: Optional per-node relative precision bounds.
        precision_hidden: Optional hidden width for a 2-layer `PrecisionHead` MLP.
        precision_stop_grad_to_source: Optional flag blocking precision VFE
            gradients from updating the upstream `precision_parents` states.

    Returns:
        Updated tuple of `NodeSpec`s.
    """
    chosen = _select(specs, targets)
    if not chosen:
        raise ValueError("add_heteroscedastic_precision matched no target nodes")
    resolved_paths = tuple(paths)
    if not resolved_paths:
        raise ValueError("paths must be non-empty (e.g. ('td',) or ('td', 'bu'))")

    out = []
    for s in specs:
        if s.name not in chosen:
            out.append(s)
            continue
        if sources == "parents":
            if not s.parents:
                raise ValueError(
                    f"node {s.name!r} has no parents for sources='parents'; pass explicit "
                    "sources=('...',) or sources=() for static learned precision"
                )
            prec_parents = tuple(dict.fromkeys(s.precision_parents + s.parents))
        elif isinstance(sources, str):
            prec_parents = tuple(dict.fromkeys(s.precision_parents + (sources,)))
        else:
            prec_parents = tuple(dict.fromkeys(s.precision_parents + tuple(sources)))

        new_paths = tuple(dict.fromkeys(s.precision_paths + resolved_paths))
        changes = dict(
            energy="heteroscedastic_pc",
            precision_parents=prec_parents,
            precision_paths=new_paths,
        )
        if granularity is not None:
            changes["precision_granularity"] = granularity
        if precision_min is not None:
            changes["precision_min"] = precision_min
        if precision_max is not None:
            changes["precision_max"] = precision_max
        if precision_hidden is not None:
            changes["precision_hidden"] = precision_hidden
        if precision_stop_grad_to_source is not None:
            changes["precision_stop_grad_to_source"] = precision_stop_grad_to_source
        out.append(replace(s, **changes))
    return tuple(out)


def add_action_modulator(
    specs: Sequence[NodeSpec],
    targets: Optional[Selector] = None,
    *,
    name: str = "action_mod",
    dim: Optional[int] = None,
    mod_mode: str = "gain",
    num_bases: int = 4,
    mod_rank: Optional[int] = None,
    td_precision: float = 0.3,
) -> Tuple[NodeSpec, ...]:
    """Attach a static (`dynamics_mode="static"`), action-driven `DpcModulatorNode`
    (`use_control_input=True`) modulating fast lower hidden or convolutional layers.

    Using `"static"` dynamics is essential: unlike slow hidden-regime modulators
    (`"adaptive"`), discrete actions change instantaneously step-to-step and must
    not be lagged by `alpha_min`. When `targets=None`, automatically selects all
    `tpch_conv` layers if present, else all non-leaky (`alpha is None`)
    `tpch_hidden` layers.
    """
    if targets is None:
        conv_t = tuple(s.name for s in specs if s.kind == "tpch_conv")
        if conv_t:
            resolved_targets = conv_t
        else:
            fast_h = tuple(s.name for s in specs if s.kind == "tpch_hidden" and s.alpha is None)
            resolved_targets = fast_h or tuple(s.name for s in specs if s.kind == "tpch_hidden")
        if not resolved_targets:
            return tuple(specs)
    else:
        resolved_targets = targets

    ref_width = next(
        (int(s.shape[0]) for s in specs if s.kind in ("tpch_control", "tpch_hidden", "tpch_conv")),
        16,
    )
    resolved_dim = auto_mod_dim(ref_width) if dim is None else int(dim)
    resolved_rank = auto_mod_rank(ref_width) if mod_rank is None else int(mod_rank)
    return add_dpc_modulator(
        specs,
        targets=resolved_targets,
        name=name,
        dim=resolved_dim,
        mod_mode=mod_mode,
        num_bases=num_bases,
        mod_rank=resolved_rank,
        dynamics_mode="static",
        use_control_input=True,
        td_precision=td_precision,
    )


def add_interoceptive_node(
    specs: Sequence[NodeSpec],
    intero_dim: int,
    *,
    name: str = "intero",
    parents: Optional[Sequence[str]] = None,
    td_precision: Optional[float] = None,
    obs_node: str = "obs",
) -> Tuple[NodeSpec, ...]:
    """Attach a clamped 1-D interoceptive `tpch_obs` tail (homeostatic comfort,
    energy, speed, reward/shock signals) with safe parent wiring and calibrated precision.

    On convolutional stacks, attaches to flat-layout `core` automatically to avoid
    3-D/1-D spatial child conflicts under `bidirectional=True`. On dense stacks,
    attaches to `(lowest_hidden, core)` (or `("core",)`). When `td_precision=None`,
    calibrates precision analytically against parent and exteroceptive stiffness.
    """
    if int(intero_dim) < 1:
        raise ValueError(f"intero_dim must be >= 1, got {intero_dim}")
    by_name = {s.name: s for s in specs}
    if name in by_name:
        raise ValueError(f"node name {name!r} is already in use")

    if parents is None:
        has_conv = any(s.kind in _SPATIAL_KINDS for s in specs)
        if has_conv:
            resolved_parents = ("core",) if "core" in by_name else (specs[0].name,)
        else:
            hidden_all = tuple(s.name for s in specs if s.kind == "tpch_hidden")
            if hidden_all and "core" in by_name:
                resolved_parents = (hidden_all[-1], "core")
            elif hidden_all:
                resolved_parents = (hidden_all[-1],)
            else:
                resolved_parents = ("core",) if "core" in by_name else (specs[0].name,)
    else:
        resolved_parents = tuple(parents)

    if td_precision is None:
        parent_dim = sum(int(math.prod(by_name[p].shape)) for p in resolved_parents if p in by_name)
        obs_spec = by_name.get(obs_node)
        obs_dim = int(math.prod(obs_spec.shape)) if obs_spec is not None else 0
        obs_prec = float(obs_spec.td_precision) if (obs_spec is not None and obs_spec.td_precision is not None) else 1.0
        raw = (0.25 * max(parent_dim, 1) + 0.02 * obs_prec * obs_dim) / float(intero_dim)
        resolved_prec = float(min(30.0, max(2.0, raw)))
    else:
        resolved_prec = float(td_precision)

    return tuple(specs) + (
        NodeSpec(
            name=name,
            kind="tpch_obs",
            shape=int(intero_dim),
            parents=resolved_parents,
            clamped=True,
            td_precision=resolved_prec,
        ),
    )


def add_precision_modulator(
    specs: Sequence[NodeSpec],
    targets: Selector,
    *,
    name: str = "prec_mod",
    kind: str = "pcn",
    dim: int = 8,
    parents: Tuple[str, ...] = (),
    paths: Sequence[str] = ("td",),
    granularity: Optional[str] = None,
    precision_min: Optional[float] = None,
    precision_max: Optional[float] = None,
    precision_hidden: Optional[int] = None,
    precision_stop_grad_to_source: Optional[bool] = None,
    td_precision: float = 0.5,
    activity_decay: Optional[float] = None,
    alpha=None,
    options: Optional[dict] = None,
) -> Tuple[NodeSpec, ...]:
    """Attach an orthogonal precision-modulator node of ANY kind (`"pcn"`,
    `"tpch_control"`, `"tpch_hidden"`, or `"dpc_modulator"`) driving
    heteroscedastic/attentional precision on `targets`.

    Unlike transition-dynamics modulation (which specifically uses
    `DpcModulatorNode`), precision modulation does not require a specialised
    node type:
      * `kind="pcn"` (default): lightweight static Gaussian-prior context node.
      * `kind="tpch_control"` / `"tpch_hidden"`: recurrent temporal precision
        context (supports log-spaced `alpha` and tPC-E eligibility traces).
      * `kind="dpc_modulator"`: sticky/adaptive surprise-gated regime modulator
        (useful when sensory noise regimes switch discontinuously).

    The new node settles and learns directly from the Heteroscedastic Gaussian
    VFE (`energy="heteroscedastic_pc"`) of its target perception nodes.
    """
    existing = {s.name for s in specs}
    if name in existing:
        raise ValueError(f"precision modulator name {name!r} already exists in specs")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    chosen = _select(specs, targets)
    if not chosen:
        raise ValueError("add_precision_modulator matched no target nodes")

    mod_spec = NodeSpec(
        name=name,
        kind=kind,
        shape=int(dim),
        parents=tuple(parents),
        bidirectional=False,
        td_precision=td_precision,
        activity_decay=activity_decay,
        alpha=alpha,
        options=dict(options or {}),
    )
    updated = add_heteroscedastic_precision(
        specs,
        targets,
        sources=(name,),
        paths=paths,
        granularity=granularity,
        precision_min=precision_min,
        precision_max=precision_max,
        precision_hidden=precision_hidden,
        precision_stop_grad_to_source=precision_stop_grad_to_source,
    )
    return (mod_spec,) + updated


def _split_source(src: str) -> Tuple[str, str]:
    name, _, path = src.partition(":")
    path = path or "td"
    if not name or path not in ("td", "bu"):
        raise ValueError(f"highway source {src!r} must look like 'name' or 'name:td' / 'name:bu'")
    return name, path


def add_highways(
    specs: Sequence[NodeSpec],
    names: Sequence[str],
    sources: Union[str, Sequence[str]],
    every: int = 1,
    offset: int = 0,
) -> Tuple[NodeSpec, ...]:
    """Make every `every`-th node of `names` (starting at index `offset`) a highway
    checkpoint (HEP) fed by `sources`.

    Args:
        names: The candidate nodes IN ORDER, normally `chain.names`. Counting
            `every` over this list (not over all specs) is what keeps aux nodes
            and clamped nodes from being counted.
        sources: Clamped node(s) whose error is broadcast to each checkpoint.
            "label" means its top-down error (written to `highway_from_td`);
            "img:bu" its bottom-up error (`highway_from_bu`).
            May name a node that is not in `specs` (a partial network); the
            config validates it when the whole graph is assembled.
        every, offset: Checkpoint density, as in the paper's Table 2.
    """
    sources = (sources,) if isinstance(sources, str) else tuple(sources)
    if not sources:
        raise ValueError("sources must not be empty")
    if every < 1 or offset < 0:
        raise ValueError("every must be >= 1 and offset >= 0")
    parsed = [_split_source(s) for s in sources]
    by_name = {s.name: s for s in specs}
    chosen = list(names)[offset::every]
    if not chosen:
        raise ValueError(f"no checkpoint selected from {len(list(names))} names with every={every}, offset={offset}")
    for n in chosen:
        if n not in by_name:
            raise KeyError(f"checkpoint {n!r} is not in specs")
        if by_name[n].clamped and not by_name[n].release:
            raise ValueError(f"{n!r} is clamped: only inferred nodes can be highway checkpoints")
    for src, _ in parsed:
        if src in chosen:
            raise ValueError(f"{src!r} cannot be a checkpoint of its own highway")
        if src in by_name and not by_name[src].clamped:
            raise ValueError(f"highway source {src!r} must be a clamped (observed) node")
    out = []
    for s in specs:
        if s.name in chosen:
            td = s.highway_from_td + tuple(n for n, path in parsed if path == "td")
            bu = s.highway_from_bu + tuple(n for n, path in parsed if path == "bu")
            s = replace(s, highway_from_td=tuple(dict.fromkeys(td)),         # order-preserving de-duplication
                        highway_from_bu=tuple(dict.fromkeys(bu)))
        out.append(s)
    return tuple(out)


def _fresh(cur: dict, name: str) -> None:
    if name in cur:
        raise ValueError(f"node name {name!r} is already in use")


def _check_concat(kind: str, new_shape, existing_shape, what: str) -> None:
    """A convolutional node joins several inputs along channels, so they must share their H x W grid."""
    if kind not in _SPATIAL_KINDS:
        return
    a, b = tuple(new_shape), tuple(existing_shape)
    if len(a) != len(b) or (len(a) == 3 and a[1:] != b[1:]):
        raise ValueError(f"{what}: {a} can not be joined with {b} at a convolutional node (inputs are concatenated along "
                         "channels and need the same H x W); use the 'outer' placement for a skip that crosses a stride")


def add_skips(
    specs: Sequence[NodeSpec],
    names: Sequence[str],
    span: int = 2,
    every: Optional[int] = None,
    via: Optional[str] = "aux",
    bu_via: Optional[str] = None,
    mode: str = "auto",
    bu_mode: str = "auto",
    aux_kind: str = "aux",
    aux_wiring: str = "skip",
    match_precision: bool = True,
    start: int = 0,
    placement: str = "outer",
    bu_placement: str = "outer",
) -> Tuple[NodeSpec, ...]:
    """Add residual skip blocks along the main path `names`.

    A block starts at `names[i]` (the SOURCE) and ends at `names[i + span]` (the
    CONSUMER), bypassing `span - 1` layers. Blocks start at i = start, start+every, ...
    (`every` defaults to `span`: back-to-back ResNet-style blocks; smaller values
    overlap them). `names` must be ONE connected path: for a network with parallel
    branches, call this once per branch.

    TOP-DOWN skip (`via`; None disables it):
        "aux"    `span - 1` identity nodes, one per bypassed layer:
                     source -> aux1 -> ... -> aux_{span-1} -> consumer
                 Each has the SOURCE's width and runs alongside the main node it
                 parallels, so the skip signal and the main signal reach the
                 consumer in the same number of steps. Names: f"{consumer}_aux{k}".
        "direct" the consumer reads the source itself. The signal arrives early
                 (the failure the aux scheme fixes): a baseline.
    BOTTOM-UP skip (`bu_via`; None disables it): the mirror image.
        "aux"    `span - 1` nodes with the CONSUMER's width, each predicted only
                 from its `skip_children` entry: source <- bu_aux1 <- ... <- consumer.
                 Names: f"{source}_bu_aux{m}". The source is made bidirectional.
        "direct" the source reads the consumer itself.

    PLACEMENT (where the skip enters the receiving node; `placement` for the top-down skip, `bu_placement` for the
    bottom-up one):
        "outer"  (default) added AFTER the receiver's activation, through `skip_parents` / `skip_children`:
                 `pred = f(W x) + skip(source)`. The skip op (`mode`) maps the source onto the receiver's width.
        "inner"  the skip joins the receiver's ORDINARY inputs: the source (or last aux node) becomes a regular
                 parent, concatenated with the main parent and passed through the receiver's own weights and
                 activation: `pred = f(W [x; source])`. There is no separate skip op, so `mode` must stay "auto".
                 A regular edge is two-way: the consumer is then also a regular CHILD of the source, so in a
                 bidirectional model the source reads the consumer inside its bottom-up activation. That bottom-up
                 half therefore comes with the top-down one and cannot be requested alone: `bu_placement="inner"`
                 (direct only) adds the same edge, and so also gives the consumer a top-down input from the source.
                 `bu_via="aux"` with an inner bottom-up skip is rejected: a regular-edge chain of bottom-up copies
                 would hand the consumer a copy of its OWN state through its top-down input.
                 For convolutional receivers the joined inputs must share their H x W, so an inner skip can not
                 cross a stride (use "outer", whose skip op resamples).

    Args:
        mode, bu_mode: The receiving node's skip-op mode for OUTER skips ("auto" = node default;
            otherwise written to options as {"skip_td": mode} on the consumer /
            {"skip_bu": bu_mode} on the source). "identity" / "gain" need source
            and consumer to have the same shape.
        aux_kind: The registered node kind used for aux nodes.
        aux_wiring: How top-down aux nodes are linked to their source. "skip" (recommended) uses
            `skip_parents`, so the aux copy never appears in its source's
            `children_curr`. "parents" uses ordinary `parents`, which needs no
            library change but, in a bidirectional graph, feeds the source a copy of
            itself through its bottom-up path.
        match_precision: Give each aux node the td/bu precision of the main-path
            node it runs alongside, i.e. `names[i + k]` for the k-th aux node of a
            block (the paper sets aux covariance equal to the main layer's). This
            is by POSITION on the path you pass, not by level: with several nodes on
            one level, pass each branch separately.
        start: Index in `names` of the first block's source.
        placement, bu_placement: "outer" or "inner", see PLACEMENT.

    Returns the specs with consumers/sources modified and the aux nodes appended.
    """
    specs = tuple(specs)
    chain = list(names)
    every = span if every is None else every
    for label, v in (("via", via), ("bu_via", bu_via)):
        if v is not None and v not in SKIP_VIA:
            raise ValueError(f"{label} must be None or one of {SKIP_VIA}, got {v!r}")
    if via is None and bu_via is None:
        raise ValueError("nothing to add: via and bu_via are both None")
    if aux_wiring not in AUX_WIRING:
        raise ValueError(f"aux_wiring must be one of {AUX_WIRING}, got {aux_wiring!r}")
    for label, v in (("placement", placement), ("bu_placement", bu_placement)):
        if v not in PLACEMENTS:
            raise ValueError(f"{label} must be one of {PLACEMENTS}, got {v!r}")
    if bu_via == "aux" and bu_placement == "inner":
        raise ValueError("bu_via='aux' with bu_placement='inner' is not available: a regular-edge chain of bottom-up copies "
                         "would hand the consumer a copy of its OWN state through its top-down input. Use bu_placement='outer' "
                         "(an aux chain through skip_children) or bu_via='direct'.")
    if via is not None and placement == "inner" and mode != "auto":
        raise ValueError("`mode` sets the skip op of an OUTER skip; an inner skip goes through the consumer's own weights")
    if bu_via is not None and bu_placement == "inner" and bu_mode != "auto":
        raise ValueError("`bu_mode` sets the skip op of an OUTER skip; an inner skip goes through the source's own weights")
    if span < 2:
        raise ValueError(f"span must be >= 2 (a skip over zero layers is meaningless), got {span}")
    if every < 1 or start < 0:
        raise ValueError("every must be >= 1 and start >= 0")
    cur = {s.name: s for s in specs}
    if len(cur) != len(specs):
        raise ValueError("duplicate node names in specs")
    missing = [n for n in chain if n not in cur]
    if missing:
        raise KeyError(f"names not in specs: {missing}")
    for above, below in zip(chain, chain[1:]):
        if above not in cur[below].parents:
            raise ValueError(f"`names` must be a connected main path, but {above!r} is not a parent of {below!r}")
    blocks = [(i, i + span) for i in range(start, len(chain) - span, every)]
    if not blocks:
        raise ValueError(f"no skip block of span {span} fits in a path of {len(chain)} nodes (start={start})")

    new_aux: List[NodeSpec] = []
    for i, j in blocks:
        src, con = cur[chain[i]], cur[chain[j]]
        same_shape = tuple(src.shape) == tuple(con.shape)
        for active, m, label, p in ((via, mode, "mode", placement), (bu_via, bu_mode, "bu_mode", bu_placement)):
            if active and p == "outer" and m in ("identity", "gain") and not same_shape:
                raise ValueError(f"skip {src.name!r}{src.shape} <-> {con.name!r}{con.shape}: {label}={m!r} cannot change "
                                 "shape; use 'auto', 'linear', 'pad' or 'random'")

        def precision(k: int) -> dict:                           # of the main-path node k hops below the source
            if not match_precision:
                return {}
            alongside = cur[chain[i + k]]
            return dict(td_precision=alongside.td_precision, bu_precision=alongside.bu_precision)

        # ---- top-down skip: source -> consumer
        if via is not None:
            if placement == "inner":
                _check_concat(con.kind, src.shape, cur[chain[j - 1]].shape, f"inner skip {src.name!r} -> {con.name!r}")
            if via == "direct":
                skip_src = src.name
            else:
                prev = src.name
                for k in range(1, span):
                    name = f"{con.name}_aux{k}"
                    _fresh(cur, name)
                    link = {"skip_parents": (prev,)} if aux_wiring == "skip" else {"parents": (prev,)}
                    # bidirectional=False EXPLICITLY: left as None it would inherit a model-wide True (in "parents" wiring the
                    # node has an ordinary child) and settle on the average of its neighbours instead of copying its parent.
                    aux = NodeSpec(name=name, kind=aux_kind, shape=src.shape, bidirectional=False,
                                   options={"pathway": "td"}, **link, **precision(k))
                    cur[name] = aux
                    new_aux.append(aux)
                    prev = name
                skip_src = prev
            if placement == "outer":
                changes = {"skip_parents": con.skip_parents + (skip_src,)}
                if mode != "auto":
                    changes["options"] = {**con.opts, "skip_td": mode}
            else:
                changes = {"parents": con.parents + (skip_src,)}
            cur[con.name] = replace(con, **changes)

        # ---- bottom-up skip: consumer -> source
        if bu_via is not None:
            if cur[src.name].bidirectional is False:
                raise ValueError(f"{src.name!r} has bidirectional=False but a bottom-up skip needs its bottom-up path")
            if bu_placement == "inner":
                # direct only (aux was rejected above). The consumer lists the source as a regular parent, which is also what
                # makes the consumer a regular child of the source.
                s_now, c_now = cur[src.name], cur[con.name]
                _check_concat(c_now.kind, src.shape, cur[chain[j - 1]].shape,
                              f"inner bottom-up skip {con.name!r} -> {src.name!r} (makes {src.name!r} a parent of {con.name!r})")
                _check_concat(s_now.kind, con.shape, cur[chain[i + 1]].shape, f"inner bottom-up skip {con.name!r} -> {src.name!r}")
                if src.name not in c_now.parents:
                    cur[con.name] = replace(c_now, parents=c_now.parents + (src.name,))
                cur[src.name] = replace(s_now, bidirectional=True)
            else:
                if bu_via == "direct":
                    skip_child = con.name
                else:
                    bu_names = [f"{src.name}_bu_aux{m}" for m in range(1, span)]
                    for m, name in enumerate(bu_names, start=1):
                        _fresh(cur, name)
                        nxt = bu_names[m] if m < span - 1 else con.name       # predicted from the next one down, the last from the consumer
                        aux = NodeSpec(name=name, kind=aux_kind, shape=con.shape, bidirectional=True,
                                       skip_children=(nxt,), options={"pathway": "bu"}, **precision(m))
                        cur[name] = aux
                        new_aux.append(aux)
                    skip_child = bu_names[0]
                s_now = cur[src.name]
                changes = {"skip_children": s_now.skip_children + (skip_child,), "bidirectional": True}
                if bu_mode != "auto":
                    changes["options"] = {**s_now.opts, "skip_bu": bu_mode}
                cur[src.name] = replace(s_now, **changes)
    return tuple(cur[s.name] for s in specs) + tuple(new_aux)


def check_skip_sync(config: GraphModelConfig, include_parents: bool = False) -> List[str]:
    """Report skips that are not time-synchronised, as a list of messages (empty = fine).

    The condition is LEVEL equality: a skip's far end must sit at the same level as
    the near end's ordinary neighbours, so the skip and main signals take the same
    number of hops.
      top-down:  each of a consumer's `skip_parents` vs its `parents`.
      bottom-up: each of a node's `skip_children` vs its ordinary children.
    Aux chains built by `add_skips` satisfy it by construction. `via="direct"` skips
    do not, by design, and will be reported. Aux nodes themselves are not checked.

    Args:
        config: A built `GraphModelConfig` (levels resolved).
        include_parents: Also report any node whose ORDINARY parents sit at different levels. That is what an
            "inner" direct skip looks like, but so is an intentional two-branch merge, so it is off by default.
    """
    problems = []
    regular_children = {s.name: [x.name for x in config.node_specs if s.name in x.parents] for s in config.node_specs}
    for s in config.node_specs:
        if s.parents:
            main = sorted({config.spec(p).level for p in s.parents})
            for src in s.skip_parents:
                level = config.spec(src).level
                if main != [level]:
                    problems.append(f"node {s.name!r}: top-down skip source {src!r} is at level {level} but its parents are "
                                    f"at {main}; the two signals will not arrive together")
            if include_parents and len(main) > 1:
                problems.append(f"node {s.name!r}: its parents are at levels {main}, so their signals do not arrive together")
        if regular_children[s.name]:
            main = sorted({config.spec(c).level for c in regular_children[s.name]})
            for src in s.skip_children:
                level = config.spec(src).level
                if main != [level]:
                    problems.append(f"node {s.name!r}: bottom-up skip source {src!r} is at level {level} but its children are "
                                    f"at {main}; the two signals will not arrive together")
    return problems


def make_config(specs: Sequence[NodeSpec], *, warn_unsynced: bool = True, **config_kwargs) -> GraphModelConfig:
    """`GraphModelConfig(node_specs=specs, **config_kwargs)`, plus a warning (not an error)
    for any unsynchronised skip, since `via="direct"` skips are deliberate baselines.

    This is where MODEL-WIDE settings go: `input_size`, `bidirectional`, `td_act_fn`,
    `init_direction`, ... A `NodeSpec` describes one node and has no field for them.
    """
    config = GraphModelConfig(node_specs=tuple(specs), **config_kwargs)
    if warn_unsynced:
        problems = check_skip_sync(config)
        if problems:
            warnings.warn("unsynchronised skips:\n  - " + "\n  - ".join(problems), stacklevel=2)
    return config


# --------------------------------------------------------------------------- #
# 4. Presets
# --------------------------------------------------------------------------- #

def _apply_features(specs, skip_names, highway_names, highway_source, highway_every, highway_offset, skip_span, skip_kwargs):
    """Layer the optional skips and highways onto a preset's specs. Skips run over `skip_names`, highway checkpoints are
    drawn from `highway_names`; both are lists of node names in chain order."""
    if skip_span:
        specs = add_skips(specs, skip_names, span=skip_span, **skip_kwargs)
    if highway_every:
        specs = add_highways(specs, highway_names, sources=highway_source, every=highway_every, offset=highway_offset)
    return specs


def _resolve_layer_alpha(
    spec_val,
    width: int,
    *,
    alpha_min: Optional[float],
    alpha_max: float,
    max_delay: Optional[float],
):
    """Resolve one layer's alpha specification (None, float, sequence, or 'log_spaced')."""
    if spec_val is None:
        return None
    if isinstance(spec_val, str):
        if spec_val == "log_spaced":
            return log_spaced_alphas(width, alpha_min=alpha_min, alpha_max=alpha_max, max_delay=max_delay)
        raise ValueError(
            f"unknown alpha spec {spec_val!r}; expected None, a float, a sequence of floats, or 'log_spaced'"
        )
    return spec_val


def auto_mod_dim(width: int) -> int:
    """Heuristic default orthogonal DPC modulator width scaled to layer width."""
    return max(4, min(32, int(width) // 4))


def auto_mod_rank(width: int) -> int:
    """Heuristic default low-rank modulation factor rank scaled to layer width."""
    return max(4, min(16, int(width) // 4))


def auto_n_infer_steps(num_hidden: int) -> int:
    """Recommended minimum PC settling steps scaled to temporal hierarchy depth.

    Local PC errors travel ~1 hop per settling step (`docs/temporal_design_guidelines.md`),
    so deep hierarchies need `>= num_hidden + 6` steps (floored at 15) so upper
    eligibility traces and modulators receive sensory error signal.
    """
    return max(15, int(num_hidden) + 6)


def make_tpch_specs(
    obs_dim: int,
    num_hidden: int,
    min_width: int = 4,
    width_profile: str = "linear",
    td_act_fn: Optional[str] = None,
    bu_act_fn: Optional[str] = None,
    bidirectional: Optional[bool] = None,
    alpha: Optional[Union[float, str]] = None,
    obs_energy: Optional[str] = None,
    highway_every: Optional[int] = None,
    highway_offset: int = 0,
    skip_span: Optional[int] = None,
    skip_every: Optional[int] = None,
    skip_via: Optional[str] = "aux",
    bu_skip_via: Optional[str] = None,
    skip_mode: str = "auto",
    bu_skip_mode: str = "auto",
    aux_wiring: str = "skip",
    skip_placement: str = "outer",
    bu_skip_placement: str = "outer",
    *,
    control_alpha: Optional[Union[float, Sequence[float], str]] = None,
    hidden_alphas: Optional[Sequence[Optional[Union[float, Sequence[float], str]]]] = None,
    leaky_top_layers: Optional[int] = None,
    fast_bottom_layers: Optional[int] = None,
    alpha_min: Optional[float] = None,
    alpha_min_bottom: Optional[float] = None,
    alpha_max: float = 1.0,
    max_delay: Optional[float] = None,
    max_delay_bottom: Optional[float] = None,
    dpc_modulator: bool = False,
    dpc_mod_dim: Optional[int] = None,
    dpc_mod_mode: str = "gain",
    dpc_dynamics_mode: str = "adaptive",
    dpc_num_bases: int = 4,
    dpc_mod_rank: Optional[int] = None,
    control_mod: bool = False,
    action_modulator: Optional[bool] = None,
    intero_dim: int = 0,
    intero_precision: Optional[float] = None,
) -> Tuple[NodeSpec, ...]:
    """Builds a one-tail tPC-H network: a control core, a chain of hidden nodes, and a clamped observation node.

    The network is a single chain of `num_hidden + 2` nodes:

        core (tpch_control) -> h0 -> h1 -> ... -> h{n-1} (tpch_hidden) -> obs (tpch_obs, clamped)

    Two optional features are layered on top of that chain: Error Highways (`highway_*`) and residual skip
    connections (`skip_*`, `bu_skip_*`, `aux_wiring`).

    Skip vocabulary. A skip block jumps over `skip_span` hops of the hidden chain. Its SOURCE is the earlier hidden
    node and its CONSUMER the node `skip_span` steps later.
      * A top-down (td) skip carries the source's state DOWN to the consumer, whose top-down prediction becomes
        `f(...) + skip(source)`.
      * A bottom-up (bu) skip is the mirror image: it carries the consumer's state back UP to the source, whose
        bottom-up prediction becomes `g(...) + skip(consumer)`.
      * Auxiliary ("aux") nodes are weightless identity copies placed along a skip, one per bypassed layer. They
        delay the skip so that it reaches its destination in the same number of inference steps as the main path.
      * Placement is where a skip enters its receiver. "Outer" adds it after the activation (the lines above). "Inner"
        feeds it into the receiver's ordinary inputs, so it is concatenated with the main parent and goes through the
        receiver's weights and activation: `f(W [parent; source])`.

    This function returns node specs only. Model-wide settings, such as the control input's width (`input_size`)
    or the highway strength (`highway_alpha`), live on `GraphModelConfig`; use `make_tpch_config` to set them in
    the same call.

    Args:
        obs_dim: Width of the observation node `obs`, the clamped leaf that holds the data.
        num_hidden: Number of hidden nodes, `h0` ... `h{num_hidden-1}`. Must be at least 1.
        min_width: Width of the control node `core`, and the smallest width a hidden node may have. Layer widths
            run from this value at `core` to `obs_dim` at `obs`.
        width_profile: Shape of the widths in between. "linear" (default) is a straight line; "hourglass" shrinks
            the linear value smoothly to half in the middle; "barrel" grows it smoothly to double in the middle.
            Interior widths are rounded and floored at `min_width`.
        td_act_fn: Name of the activation (a key of `ACT_FN_REGISTRY`, e.g. "tanh") on the top-down prediction of
            `core` and the hidden nodes. None inherits the model-wide default. Not applied to `obs`, which is a
            linear readout.
        bu_act_fn: Same, for the bottom-up prediction. Only used by bidirectional nodes.
        bidirectional: Whether `core` and the hidden nodes also predict themselves from their children (the
            bottom-up path). None (default) inherits the model-wide default, which a node uses only if it has
            children. True or False forces it on every `core` and hidden node. Never applied to `obs`, which has
            no bottom-up path.
        alpha: Uniform leak rate applied to `core` and every hidden node (unless
            `leaky_top_layers` is set). May be `None` (non-leaky), a scalar float
            in `(0, 1]`, or `"log_spaced"` (assigns each node a fixed per-unit
            log-spaced vector via `log_spaced_alphas`). Never applied to `obs`,
            which has no memory. Mutually exclusive with `control_alpha` /
            `hidden_alphas`.
        control_alpha: Explicit leak rate for `core` alone (`None`, scalar float,
            per-unit sequence of length `min_width`, or `"log_spaced"`). Keyword-only;
            mutually exclusive with `alpha` and `leaky_top_layers`.
        hidden_alphas: Per-hidden-layer leak rates (length `num_hidden`, ordered
            `h0` ... `h{num_hidden-1}`). Each entry may be `None` (fast, non-leaky),
            scalar float, per-unit sequence, or `"log_spaced"`. Keyword-only;
            mutually exclusive with `alpha` and `leaky_top_layers`.
        leaky_top_layers: Hierarchical-separation shorthand: number of layers from
            the top (`core`, then `h0`, `h1`, ...) that share one leaky setting,
            leaving all lower hidden layers fast (`alpha=None`). Keyword-only;
            mutually exclusive with `fast_bottom_layers`, `control_alpha`, and
            `hidden_alphas`.
        fast_bottom_layers: Hierarchical timescale-gradient shorthand: keeps the
            lowest `fast_bottom_layers` hidden layers (right above `obs`)
            non-leaky (`alpha=None`), and gives every layer above them a fixed
            per-unit log-spaced `alpha` vector whose minimum leak rate ramps
            geometrically from `alpha_min` / `1 / max_delay` at `core` (most
            leaky / longest memory) to `alpha_min_bottom` / `1 / max_delay_bottom`
            (default `0.5`, i.e. delay 2) at the lowest leaky layer. Keyword-only;
            mutually exclusive with `leaky_top_layers`, `alpha`, `control_alpha`,
            and `hidden_alphas`.
        alpha_min: Minimum (slowest) leak rate for `"log_spaced"` layers (and for
            `core` when `fast_bottom_layers` is set); defaults to `0.05` when
            `max_delay` is None. Mutually exclusive with `max_delay`.
        alpha_min_bottom: Minimum leak rate for the lowest leaky layer when
            `fast_bottom_layers` is set. Mutually exclusive with `max_delay_bottom`.
        alpha_max: Maximum (fastest) leak rate for `"log_spaced"` layers (default `1.0`).
        max_delay: Target delay horizon $T_{\\max} \\ge 1$ for `"log_spaced"` layers
            (and for `core` when `fast_bottom_layers` is set), setting
            `alpha_min = 1.0 / max_delay`. Mutually exclusive with `alpha_min`.
        max_delay_bottom: Target delay horizon at the lowest leaky layer when
            `fast_bottom_layers` is set (`alpha_min_bottom = 1.0 / max_delay_bottom`).
            Mutually exclusive with `alpha_min_bottom`.
        obs_energy: Registry name of the energy that scores `obs` against the data: "pc" (squared error) or "ce"
            (cross-entropy, treating the prediction as logits; for classification). None inherits the model-wide
            default. If highways are used, `obs` must have a plain energy ("pc" or "ce"): the "meta" energies
            cannot supply highway errors.
        highway_every: Turns on Error Highways. Every `highway_every`-th hidden node (counting from
            `highway_offset`) becomes a checkpoint that is sent `obs`'s top-down error directly at every inference
            step, through a fixed random matrix, instead of waiting for it to travel back through the chain.
            1 means every hidden node, 2 every other node. None (default) disables highways. This only marks the
            checkpoints: their strength is `highway_alpha` on `GraphModelConfig`, which must be above 0 for the
            highways to have any effect.
        highway_offset: Index of the first checkpoint among the hidden nodes (0 is `h0`). With `highway_every=2`,
            offset 0 gives h0, h2, h4, ... and offset 1 gives h1, h3, h5, ... Ignored unless `highway_every` is set.
        skip_span: Turns on skips, and sets how many hops of the hidden chain each one jumps over (at least 2). A
            span of 3 runs a skip from `h0` to `h3`, bypassing `h1` and `h2`. Skips use the hidden chain only, not
            `core` or `obs`. None (default) disables skips, and then every other skip argument (`skip_every`,
            `skip_via`, `bu_skip_via`, `skip_mode`, `bu_skip_mode`, `aux_wiring`, `skip_placement`,
            `bu_skip_placement`) is ignored. In particular, `bu_skip_via` has no effect without `skip_span`.
        skip_every: Spacing between the starts of successive blocks. None (default) means `skip_span`, so blocks
            follow each other and share their end nodes (span 3 gives h0->h3, h3->h6, ...). A smaller value
            overlaps them (span 2 with every 1 gives h0->h2, h1->h3, ...).
        skip_via: Kind of top-down skip. "aux" (default) routes it through `skip_span - 1` auxiliary nodes that
            copy the source, named `{consumer}_aux{k}`, so it arrives in step with the main path. "direct" lets the
            consumer read the source itself; the skip then arrives early, which makes it a useful baseline (and
            `make_config` warns that it is unsynchronised). None turns top-down skips off, e.g. to use only
            `bu_skip_via`.
        bu_skip_via: Kind of bottom-up skip, with the same choices as `skip_via`; None (default) means no
            bottom-up skips. "aux" routes it through `skip_span - 1` auxiliary nodes that copy the consumer, named
            `{source}_bu_aux{m}`, so it too arrives in step with the main path. "direct" lets the source read the
            consumer itself. Needs `skip_span`. It makes each block's source node bidirectional, so combining it
            with `bidirectional=False` raises an error.
        skip_mode: How the consumer maps an OUTER top-down skip onto its own width. "auto" (default) passes it
            through unchanged if the widths match, and otherwise applies a learned linear projection. Other
            choices: "linear" always learns a matrix; "gain" learns a per-unit scale starting at 1; "identity"
            passes it through unchanged; "pad" zero-pads or truncates, with no parameters; "random" uses a frozen
            random projection, with no trained parameters. "identity" and "gain" need the source and consumer to
            have the same width (with the linear `width_profile`, only when `min_width == obs_dim`). Must stay
            "auto" for an inner skip, which has no skip op.
        bu_skip_mode: The same choices, for the source's outer bottom-up skip.
        aux_wiring: How top-down aux nodes are attached to their source. "skip" (default, recommended) uses
            `skip_parents`, so an aux copy is not counted among its source's children. "parents" uses ordinary
            `parents`; in a bidirectional network that feeds the source a copy of its own state through its
            bottom-up path. Only affects `skip_via="aux"`: bottom-up aux nodes always use `skip_children`.
        skip_placement: "outer" (default) or "inner": where the top-down skip enters the consumer, see the skip
            vocabulary above. An inner skip makes the source (or last aux node) a regular parent of the consumer.
            Because a regular edge is two-way, in a bidirectional network the consumer then also becomes a regular
            child of the source.
        bu_skip_placement: "outer" (default) or "inner" for the bottom-up skip. "inner" works with
            `bu_skip_via="direct"` only, and it adds that same two-way edge, so the consumer also receives the
            source as a regular parent (a top-down input). "inner" with `bu_skip_via="aux"` raises an error.

    Returns:
        A tuple of `NodeSpec`: `core`, `h0` ... `h{n-1}`, `obs`, followed by any aux nodes. Pass it to
        `make_config` or `GraphModelConfig`.

    Raises:
        ValueError: If `num_hidden < 1`; if `width_profile`, `skip_via`, `bu_skip_via`, `aux_wiring` or a placement
            is not one of its allowed values; if no skip block of `skip_span` fits in the hidden chain; if
            `skip_span` is set while `skip_via` and `bu_skip_via` are both None; if bottom-up skips are combined
            with `bidirectional=False`; if "identity" or "gain" is requested for an outer skip whose source and
            consumer differ in width; or if a skip mode is set for an inner skip.

    Example:
        >>> specs = make_tpch_specs(
        ...     obs_dim=64, num_hidden=8, min_width=8,
        ...     highway_every=2,                  # h0, h2, h4, h6 receive obs's error
        ...     skip_span=3, bu_skip_via="aux",   # skips h0->h3 and h3->h6, in both directions
        ... )
        >>> [s.name for s in specs]
        ['core', 'h0', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'h7', 'obs',
         'h3_aux1', 'h3_aux2', 'h0_bu_aux1', 'h0_bu_aux2',      # block h0->h3: top-down chain (named by consumer), then bottom-up (by source)
         'h6_aux1', 'h6_aux2', 'h3_bu_aux1', 'h3_bu_aux2']      # block h3->h6
    """
    if num_hidden < 1:
        raise ValueError("num_hidden must be >= 1")
    if fast_bottom_layers is not None and (
        leaky_top_layers is not None or alpha is not None or control_alpha is not None or hidden_alphas is not None
    ):
        raise ValueError(
            "cannot combine fast_bottom_layers with leaky_top_layers, alpha, control_alpha, or hidden_alphas"
        )
    if leaky_top_layers is not None and (control_alpha is not None or hidden_alphas is not None):
        raise ValueError("cannot combine leaky_top_layers with control_alpha or hidden_alphas")
    if alpha is not None and (control_alpha is not None or hidden_alphas is not None):
        raise ValueError("cannot combine uniform alpha with control_alpha or hidden_alphas")

    widths = layer_widths(min_width, obs_dim, num_hidden + 2, width_profile, min_width=min_width)
    temporal_widths = widths[:-1]  # core followed by h0..h{num_hidden-1}

    if fast_bottom_layers is not None:
        resolved_alphas = [None] * len(temporal_widths)
    elif leaky_top_layers is not None:
        if isinstance(leaky_top_layers, bool) or not isinstance(leaky_top_layers, int):
            raise ValueError(f"leaky_top_layers must be an int, got {leaky_top_layers!r}")
        if not (0 <= leaky_top_layers <= len(temporal_widths)):
            raise ValueError(
                f"leaky_top_layers must be in [0, {len(temporal_widths)}], got {leaky_top_layers}"
            )
        top_spec = "log_spaced" if alpha is None else alpha
        raw_alphas = [top_spec if i < leaky_top_layers else None for i in range(len(temporal_widths))]
        resolved_alphas = [
            _resolve_layer_alpha(a, w, alpha_min=alpha_min, alpha_max=alpha_max, max_delay=max_delay)
            for a, w in zip(raw_alphas, temporal_widths)
        ]
    elif control_alpha is not None or hidden_alphas is not None:
        if hidden_alphas is not None:
            h_list = list(hidden_alphas)
            if len(h_list) != num_hidden:
                raise ValueError(
                    f"hidden_alphas must have one entry per hidden layer: got {len(h_list)} for {num_hidden} hidden layers"
                )
        else:
            h_list = [None] * num_hidden
        raw_alphas = [control_alpha] + h_list
        resolved_alphas = [
            _resolve_layer_alpha(a, w, alpha_min=alpha_min, alpha_max=alpha_max, max_delay=max_delay)
            for a, w in zip(raw_alphas, temporal_widths)
        ]
    else:
        raw_alphas = [alpha] * len(temporal_widths)
        resolved_alphas = [
            _resolve_layer_alpha(a, w, alpha_min=alpha_min, alpha_max=alpha_max, max_delay=max_delay)
            for a, w in zip(raw_alphas, temporal_widths)
        ]

    shared = dict(td_act_fn=td_act_fn, bu_act_fn=bu_act_fn, bidirectional=bidirectional)
    core = make_chain("tpch_control", widths[:1], "core", alpha=resolved_alphas[0], **shared)
    hidden_specs = []
    parent_name = core.last
    hidden_names = ["h"] if num_hidden == 1 else [f"h{i}" for i in range(num_hidden)]
    for name, w, h_alpha in zip(hidden_names, widths[1:-1], resolved_alphas[1:]):
        hidden_specs.append(
            NodeSpec(name=name, kind="tpch_hidden", shape=w, parents=(parent_name,), alpha=h_alpha, **shared)
        )
        parent_name = name
    hidden = Chain(tuple(hidden_specs))
    obs = make_chain("tpch_obs", widths[-1:], "obs", parent=hidden.last, clamped=True, energy=obs_energy)
    base_specs = core.specs + hidden.specs + obs.specs
    if fast_bottom_layers is not None:
        base_specs = set_hierarchical_log_spaced_alphas(
            base_specs,
            core.names + hidden.names,
            alpha_min_top=alpha_min,
            alpha_min_bottom=alpha_min_bottom,
            alpha_max=alpha_max,
            max_delay_top=max_delay,
            max_delay_bottom=max_delay_bottom,
            fast_bottom_layers=fast_bottom_layers,
        )
    skip_kwargs = dict(every=skip_every, via=skip_via, bu_via=bu_skip_via, mode=skip_mode, bu_mode=bu_skip_mode,
                       aux_wiring=aux_wiring, placement=skip_placement, bu_placement=bu_skip_placement)
    specs = _apply_features(base_specs, hidden.names, hidden.names, obs.last,
                            highway_every, highway_offset, skip_span, skip_kwargs)
    if dpc_modulator:
        fast_hidden = [s.name for s in specs if s.kind == "tpch_hidden" and s.alpha is None]
        if not fast_hidden:
            fast_hidden = [s.name for s in specs if s.kind == "tpch_hidden"]
        resolved_mod_dim = auto_mod_dim(min_width) if dpc_mod_dim is None else dpc_mod_dim
        resolved_rank = auto_mod_rank(min_width) if dpc_mod_rank is None else dpc_mod_rank
        mod_kw = (
            {"num_bases": 1, "mod_mode": "gain"}
            if dpc_mod_mode == "gain"
            else {"num_bases": dpc_num_bases, "mod_mode": dpc_mod_mode, "mod_rank": resolved_rank}
        )
        specs = add_dpc_modulator(
            specs,
            fast_hidden,
            name="dpc_mod",
            dim=resolved_mod_dim,
            dynamics_mode=dpc_dynamics_mode,
            alpha_min=0.02,
            alpha_max=0.85,
            min_precision_scale=0.05,
            td_precision=0.3,
            **mod_kw,
        )
    if control_mod:
        resolved_rank = auto_mod_rank(min_width) if dpc_mod_rank is None else dpc_mod_rank
        specs = add_k_bases(
            specs,
            list(core.names),
            num_bases=max(2, dpc_num_bases),
            mod_mode="low_rank",
            mod_rank=resolved_rank,
            mod_channels=("rec",),
            mod_source="control_input",
        )
    use_act_mod = bool(control_mod) if action_modulator is None else bool(action_modulator)
    if use_act_mod:
        resolved_mod_dim = auto_mod_dim(min_width) if dpc_mod_dim is None else dpc_mod_dim
        resolved_rank = auto_mod_rank(min_width) if dpc_mod_rank is None else dpc_mod_rank
        specs = add_action_modulator(
            specs,
            dim=resolved_mod_dim,
            mod_mode=dpc_mod_mode,
            num_bases=dpc_num_bases,
            mod_rank=resolved_rank,
        )
    if intero_dim > 0:
        specs = add_interoceptive_node(specs, intero_dim, td_precision=intero_precision)
    return specs


def make_pcn_classifier_specs(
    in_dim: int,
    num_classes: int,
    hidden_widths: Sequence[int],
    td_act_fn: Optional[str] = None,
    bu_act_fn: Optional[str] = None,
    bidirectional: Optional[bool] = None,
    highway_every: Optional[int] = None,
    highway_offset: int = 0,
    skip_span: Optional[int] = None,
    skip_every: Optional[int] = None,
    skip_via: Optional[str] = "aux",
    bu_skip_via: Optional[str] = None,
    skip_mode: str = "auto",
    bu_skip_mode: str = "auto",
    aux_wiring: str = "skip",
    skip_placement: str = "outer",
    bu_skip_placement: str = "outer",
    dpc_modulator: bool = False,
    dpc_mod_dim: Optional[int] = None,
    dpc_dynamics_mode: str = "adaptive",
    control_mod: bool = False,
    action_modulator: Optional[bool] = None,
    intero_dim: int = 0,
    intero_precision: Optional[float] = None,
) -> Tuple[NodeSpec, ...]:
    """Builds a supervised dense PCN classifier: clamped data, a chain of dense hidden nodes, a clamped label.

    The network is a single chain:

        x (input, clamped) -> h0 -> h1 -> ... -> h{n-1} (pcn) -> y (pcn, clamped, cross-entropy)

    This is the setting of the Error Highways and auxiliary-neuron papers. Two optional features are layered on top:
    Error Highways (`highway_*`) and residual skip connections (`skip_*`, `bu_skip_*`, `aux_wiring`).

    Skip vocabulary. A skip block jumps over `skip_span` hops of the hidden chain. Its SOURCE is the earlier hidden
    node and its CONSUMER the node `skip_span` steps later.
      * A top-down (td) skip carries the source's state DOWN to the consumer, whose top-down prediction becomes
        `f(...) + skip(source)`.
      * A bottom-up (bu) skip is the mirror image: it carries the consumer's state back UP to the source, whose
        bottom-up prediction becomes `g(...) + skip(consumer)`.
      * Auxiliary ("aux") nodes are weightless identity copies placed along a skip, one per bypassed layer. They
        delay the skip so that it reaches its destination in the same number of inference steps as the main path.
      * Placement is where a skip enters its receiver. "Outer" adds it after the activation (the lines above). "Inner"
        feeds it into the receiver's ordinary inputs, so it is concatenated with the main parent and goes through the
        receiver's weights and activation: `f(W [parent; source])`.

    The label node `y` is a linear readout (`td_act_fn="identity"`; make sure "identity" is in your
    `ACT_FN_REGISTRY`) feeding a cross-entropy loss. In a bidirectional model, `x` becomes a data root that is
    predicted from `h0`: the generative direction.

    This function returns node specs only. Use `make_pcn_classifier_config` to also set model-wide settings, such as
    the highway strength `highway_alpha`.

    Args:
        in_dim: Width of the (flattened) input `x`.
        num_classes: Width of the label node `y` (a one-hot target).
        hidden_widths: Width of each hidden node, from `h0` (next to the input) to the last one. Its length is the
            number of hidden nodes and must be at least 1. For a tapering stack, build it with `layer_widths`.
        td_act_fn: Name of the activation (a key of `ACT_FN_REGISTRY`, e.g. "tanh") on the top-down prediction of the
            hidden nodes. None inherits the model-wide default. Not applied to `x` or `y`.
        bu_act_fn: Same, for the bottom-up prediction. Only used by bidirectional nodes.
        bidirectional: Whether the hidden nodes also predict themselves from their children (the bottom-up path).
            None (default) inherits the model-wide default, which a node uses only if it has children. True or False
            forces it on every hidden node.
        highway_every: Turns on Error Highways. Every `highway_every`-th hidden node (counting from
            `highway_offset`) becomes a checkpoint that is sent `y`'s top-down error directly at every inference
            step, through a fixed random matrix, instead of waiting for it to travel back through the chain. 1 means
            every hidden node, 2 every other node. None (default) disables highways. This only marks the
            checkpoints: their strength is `highway_alpha` on `GraphModelConfig`, which must be above 0.
        highway_offset: Index of the first checkpoint among the hidden nodes (0 is `h0`). Ignored unless
            `highway_every` is set.
        skip_span: Turns on skips, and sets how many hops of the hidden chain each one jumps over (at least 2). A
            span of 3 runs a skip from `h0` to `h3`. Skips use the hidden chain only. None (default) disables skips,
            and then every other skip argument is ignored; in particular `bu_skip_via` has no effect without it.
        skip_every: Spacing between the starts of successive blocks. None (default) means `skip_span`, so blocks
            follow each other and share their end nodes (span 3 gives h0->h3, h3->h6, ...). A smaller value
            overlaps them.
        skip_via: Kind of top-down skip. "aux" (default) routes it through `skip_span - 1` auxiliary nodes that
            copy the source, named `{consumer}_aux{k}`, so it arrives in step with the main path. "direct" lets the
            consumer read the source itself; the skip then arrives early, a useful baseline (`make_config` warns
            that it is unsynchronised). None turns top-down skips off.
        bu_skip_via: Kind of bottom-up skip, with the same choices as `skip_via`; None (default) means none. "aux"
            uses `skip_span - 1` auxiliary nodes that copy the consumer, named `{source}_bu_aux{m}`. "direct" lets
            the source read the consumer itself. It makes each block's source node bidirectional, so combining it
            with `bidirectional=False` raises an error.
        skip_mode: How the consumer maps an OUTER top-down skip onto its own width: "auto" (default; unchanged if
            the widths match, else a learned linear projection), "linear" (always a learned matrix), "gain" (a learned
            per-unit scale starting at 1), "identity" (unchanged), "pad" (zero-pad or truncate, no parameters) or
            "random" (a frozen random projection). "identity" and "gain" need equal widths. Must stay "auto" for an
            inner skip, which has no skip op.
        bu_skip_mode: The same choices, for the source's outer bottom-up skip.
        aux_wiring: How top-down aux nodes are attached to their source. "skip" (default, recommended) uses
            `skip_parents`, so an aux copy is not counted among its source's children. "parents" uses ordinary
            `parents`; in a bidirectional network that feeds the source a copy of its own state through its
            bottom-up path. Only affects `skip_via="aux"`.
        skip_placement: "outer" (default) or "inner": where the top-down skip enters the consumer. An inner skip
            makes the source (or last aux node) a regular parent of the consumer, joined with its main parent. Because
            a regular edge is two-way, in a bidirectional network the consumer then also becomes a regular child of
            the source.
        bu_skip_placement: "outer" (default) or "inner" for the bottom-up skip. "inner" works with
            `bu_skip_via="direct"` only, and it adds that same two-way edge, so the consumer also receives the
            source as a regular parent. "inner" with `bu_skip_via="aux"` raises an error.

    Returns:
        A tuple of `NodeSpec`: `x`, `h0` ... `h{n-1}`, `y`, followed by any aux nodes.

    Raises:
        ValueError: If `hidden_widths` is empty; if `skip_via`, `bu_skip_via`, `aux_wiring` or a placement is not one of
            its allowed values; if no skip block of `skip_span` fits in the hidden chain; if `skip_span` is set while
            `skip_via` and `bu_skip_via` are both None; if bottom-up skips are combined with `bidirectional=False`; if
            "identity" or "gain" is requested for an outer skip whose source and consumer differ in width; or if a
            skip mode is set for an inner skip.

    Example:
        >>> specs = make_pcn_classifier_specs(784, 10, [256, 256, 256, 256], highway_every=2, skip_span=2)
        >>> [s.name for s in specs]
        ['x', 'h0', 'h1', 'h2', 'h3', 'y', 'h2_aux1']
    """
    hidden_widths = list(hidden_widths)
    if not hidden_widths:
        raise ValueError("hidden_widths must not be empty")
    inp = make_chain("input", [in_dim], "x", clamped=True)
    hidden = make_chain("pcn", hidden_widths, "h", parent=inp.last,
                        td_act_fn=td_act_fn, bu_act_fn=bu_act_fn, bidirectional=bidirectional)
    out = make_chain("pcn", [num_classes], "y", parent=hidden.last, clamped=True, energy="ce", td_act_fn="identity")
    skip_kwargs = dict(every=skip_every, via=skip_via, bu_via=bu_skip_via, mode=skip_mode, bu_mode=bu_skip_mode,
                       aux_wiring=aux_wiring, placement=skip_placement, bu_placement=bu_skip_placement)
    return _apply_features(inp.specs + hidden.specs + out.specs, hidden.names, hidden.names, out.last,
                           highway_every, highway_offset, skip_span, skip_kwargs)


# --------------------------------------------------------------------------- #
# Convolutional classifier: the geometry (strides, padding, bottom-up ops) is derived, not specified
# --------------------------------------------------------------------------- #

class ConvLayerPlan(NamedTuple):
    """What `plan_conv_stack` decided for one conv layer."""
    shape: Tuple[int, int, int]    # (C, H, W) of the layer's state
    kernel: int                    # kernel size of the top-down conv that produces it
    stride: int                    # its stride (1 keeps the grid, 2 halves it)
    padding: int                   # its padding, always (kernel - 1) // 2 ("same")


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def plan_conv_stack(
    in_shape: Tuple[int, int, int],
    channels: Sequence[int],
    kernel_size: Union[int, Sequence[int]] = 3,
    final_spatial: int = 4,
    strides: Optional[Sequence[int]] = None,
) -> Tuple[ConvLayerPlan, ...]:
    """Works out the stride, padding and output size of every layer of a convolutional stack.

    The rules:
      * Padding is `(kernel - 1) // 2` ("same" padding), so a stride-`s` layer gives `ceil(size / s)` on each axis,
        for any size, odd or even. Kernels must therefore be odd.
      * Unless `strides` is given, strides are 1 or 2. The number of halvings is how many it takes to bring the larger
        input side down to `final_spatial` (at most one per layer). The stride-2 layers are spread evenly through the
        stack, so with 6 layers and 3 halvings they are layers 1, 3 and 5 (0-based).

    Args:
        in_shape: `(C, H, W)` of the input image.
        channels: Output channels of each layer. Its length is the depth of the stack.
        kernel_size: One odd kernel size for every layer, or one per layer.
        final_spatial: Target size of the larger spatial side after the last layer. If the input is already that
            small, no layer downsamples. If the depth is too small to reach it, every layer downsamples and the stack
            ends larger than the target.
        strides: One stride per layer, overriding the automatic schedule (and `final_spatial`). Any integer >= 1.

    Returns:
        One `ConvLayerPlan` per layer, in order.

    Raises:
        ValueError: If a shape or channel count is not a positive integer, a kernel size is even, `strides` or a
            per-layer `kernel_size` has the wrong length, or `final_spatial < 1`.

    Example:
        >>> plan = plan_conv_stack((1, 28, 28), [4, 4, 8, 8], final_spatial=4)
        >>> [(p.shape, p.stride) for p in plan]
        [((4, 28, 28), 1), ((4, 14, 14), 2), ((8, 7, 7), 2), ((8, 4, 4), 2)]
    """
    in_shape = tuple(in_shape)
    if len(in_shape) != 3 or not all(isinstance(d, int) and d > 0 for d in in_shape):
        raise ValueError(f"in_shape must be (C, H, W) of positive ints, got {in_shape}")
    channels = list(channels)
    if not channels or not all(isinstance(c, int) and c > 0 for c in channels):
        raise ValueError(f"channels must be a non-empty list of positive ints, got {channels}")
    depth = len(channels)
    kernels = [kernel_size] * depth if isinstance(kernel_size, int) else list(kernel_size)
    if len(kernels) != depth:
        raise ValueError(f"kernel_size has {len(kernels)} entries for {depth} layers")
    if any(not isinstance(k, int) or k < 1 or k % 2 == 0 for k in kernels):
        raise ValueError(f"kernel sizes must be odd positive ints (so 'same' padding is symmetric), got {kernels}")
    if strides is None:
        if final_spatial < 1:
            raise ValueError(f"final_spatial must be >= 1, got {final_spatial}")
        side, halvings = max(in_shape[1:]), 0
        while side > final_spatial and halvings < depth:
            side, halvings = _ceil_div(side, 2), halvings + 1
        # spread `halvings` stride-2 layers evenly over `depth` layers (layer i halves iff the running count steps up)
        strides = [2 if (i + 1) * halvings // depth > i * halvings // depth else 1 for i in range(depth)]
    else:
        strides = list(strides)
        if len(strides) != depth or any(not isinstance(s, int) or s < 1 for s in strides):
            raise ValueError(f"strides must be {depth} positive ints, got {strides}")
    plan, (h, w) = [], in_shape[1:]
    for c, k, s in zip(channels, kernels, strides):
        h, w = _ceil_div(h, s), _ceil_div(w, s)
        plan.append(ConvLayerPlan((c, h, w), k, s, (k - 1) // 2))
    return tuple(plan)


def _conv_options(plan: Sequence[ConvLayerPlan], in_shape: Tuple[int, int, int]):
    """The conv options of every node of a planned stack: `(options of the input node, [options of layer i])`.

    Top-down (parent -> node): a plain strided conv, which lands exactly on the planned size. Bottom-up (child -> node,
    only used by bidirectional nodes): the mirror of the child's own top-down op. A stride-1 child is read through a
    same-size conv. A stride-`s` child is read through a transposed conv whose `output_padding` is solved per axis so the
    result lands exactly on this node's grid: `out = (child - 1) * s + 1 + output_padding`, so the padding is
    `own - (child - 1) * s - 1`, which always falls in `[0, s - 1]` for "same"-padded layers."""
    def bottom_up(own_shape, child: ConvLayerPlan) -> dict:
        s, k, p = child.stride, child.kernel, child.padding
        if s == 1:
            return {"bu_kernel_size": k, "bu_stride": 1, "bu_padding": p, "bu_mode": "conv"}
        (_, ch, cw), (_, nh, nw) = child.shape, own_shape
        return {"bu_kernel_size": k, "bu_stride": s, "bu_padding": p, "bu_mode": "transpose",
                "bu_output_padding": (nh - (ch - 1) * s - 1, nw - (cw - 1) * s - 1)}

    input_opts = bottom_up(tuple(in_shape), plan[0])
    layer_opts = []
    for i, lp in enumerate(plan):
        opts = {"td_kernel_size": lp.kernel, "td_stride": lp.stride, "td_padding": lp.padding, "td_mode": "conv"}
        if i + 1 < len(plan):                         # the last conv layer's child is dense, which needs no conv options
            opts.update(bottom_up(lp.shape, plan[i + 1]))
        layer_opts.append(opts)
    return input_opts, layer_opts


def make_conv_classifier_specs(
    in_shape: Tuple[int, int, int],
    num_classes: int,
    channels: Sequence[int],
    kernel_size: Union[int, Sequence[int]] = 3,
    final_spatial: int = 4,
    strides: Optional[Sequence[int]] = None,
    fc_widths: Sequence[int] = (),
    td_act_fn: Optional[str] = None,
    bu_act_fn: Optional[str] = None,
    bidirectional: Optional[bool] = None,
    highway_every: Optional[int] = None,
    highway_offset: int = 0,
    skip_span: Optional[int] = None,
    skip_every: Optional[int] = None,
    skip_via: Optional[str] = "aux",
    bu_skip_via: Optional[str] = None,
    skip_mode: str = "auto",
    bu_skip_mode: str = "auto",
    aux_wiring: str = "skip",
    skip_placement: str = "outer",
    bu_skip_placement: str = "outer",
    dpc_modulator: bool = False,
    dpc_mod_dim: Optional[int] = None,
    dpc_dynamics_mode: str = "adaptive",
    control_mod: bool = False,
    action_modulator: Optional[bool] = None,
    intero_dim: int = 0,
    intero_precision: Optional[float] = None,
) -> Tuple[NodeSpec, ...]:
    """Builds a supervised convolutional PCN classifier, choosing every stride and padding automatically.

    The network is a single chain:

        x (image, clamped) -> c0 -> ... -> c{L-1} (pcn_conv) -> f0 -> ... (pcn, dense; optional) -> y (pcn, clamped, CE)

    How the convolution geometry is chosen. You give the input shape, the depth (`len(channels)`) and a target
    spatial size, and the builder works out the rest (see `plan_conv_stack`, which returns the plan without building
    anything):
      * Padding is always `(kernel_size - 1) // 2` ("same" padding), so a stride-`s` layer gives `ceil(size / s)` on
        each axis, for odd and even sizes alike.
      * Strides are 1 or 2. The builder counts the halvings needed to bring the larger input side down to
        `final_spatial` (at most one per layer) and spreads that many stride-2 layers evenly through the stack. For a
        32x32 input, 6 layers and `final_spatial=4`, the strides are (1, 2, 1, 2, 1, 2) and the sizes
        32, 16, 16, 8, 8, 4. Pass `strides` to choose them yourself.
      * The bottom-up ops, used when the model is bidirectional, mirror the forward ones: a stride-1 layer is read
        through a same-size conv, and a stride-2 layer through a transposed conv whose `output_padding` is solved so
        it lands exactly on the parent's grid. They are set on every conv node and on the input node, and are
        simply unused by a node that is not bidirectional.

    Skip vocabulary. A skip block jumps over `skip_span` hops of the conv chain. Its SOURCE is the earlier conv node
    and its CONSUMER the node `skip_span` steps later. A top-down (td) skip carries the source's state DOWN to the
    consumer; a bottom-up (bu) skip carries the consumer's state back UP to the source. Auxiliary ("aux") nodes are
    weightless identity copies along a skip, one per bypassed layer, that delay it to arrive in step with the main
    path. "Outer" placement adds a skip after the receiver's activation; "inner" feeds it into the receiver's ordinary
    inputs (concatenated along channels). Where a skip crosses a stride, the outer skip op resamples it onto the
    receiver's grid (a strided 1x1 conv going down, a transposed conv going up).

    This function returns node specs only. Use `make_conv_classifier_config` to also set model-wide settings.

    Args:
        in_shape: `(C, H, W)` of the input image.
        num_classes: Width of the label node `y` (a one-hot target).
        channels: Output channels of each conv layer; its length is the number of conv layers.
        kernel_size: One odd kernel size for every conv layer, or one per layer. Default 3.
        final_spatial: Target size of the larger spatial side after the last conv layer. Default 4. Ignored if
            `strides` is given.
        strides: One stride per conv layer, overriding the automatic schedule. None (default) lets the builder
            choose, as described above.
        fc_widths: Widths of dense hidden layers `f0, f1, ...` between the conv stack and the label (the conv output
            is flattened into the first). Default none: the last conv layer feeds `y` directly.
        td_act_fn: Name of the activation (a key of `ACT_FN_REGISTRY`) on the top-down prediction of the conv and
            dense hidden nodes. None inherits the model-wide default. Not applied to `x` or `y`.
        bu_act_fn: Same, for the bottom-up prediction. Only used by bidirectional nodes.
        bidirectional: Whether the hidden nodes also predict themselves from their children (the bottom-up path).
            None (default) inherits the model-wide default. True or False forces it on every conv and dense hidden
            node.
        highway_every: Turns on Error Highways: every `highway_every`-th hidden node (conv and dense, counting from
            `highway_offset`) is sent `y`'s top-down error directly at every inference step, through a fixed random
            matrix. Costs one `(C*H*W, num_classes)` matrix per conv checkpoint. None (default) disables highways.
            Their strength is `highway_alpha` on `GraphModelConfig`, which must be above 0.
        highway_offset: Index of the first checkpoint among the hidden nodes (conv layers first, then dense ones).
        skip_span: Turns on skips over the conv chain (not the dense layers) and sets how many hops each jumps over
            (at least 2). None (default) disables skips, and then every other skip argument is ignored.
        skip_every: Spacing between the starts of successive blocks. None (default) means `skip_span`.
        skip_via: Kind of top-down skip: "aux" (default), "direct", or None for none. See `make_tpch_specs`.
        bu_skip_via: Kind of bottom-up skip: "aux", "direct", or None (default) for none. It makes each block's source
            node bidirectional.
        skip_mode: How the consumer maps an outer top-down skip onto its own shape: "auto" (default; unchanged if the
            shapes match, else a learned projection), "linear", "gain", "identity", "pad" or "random". "identity" and
            "gain" need equal shapes. Must stay "auto" for an inner skip.
        bu_skip_mode: The same choices, for the source's outer bottom-up skip.
        aux_wiring: "skip" (default, recommended) or "parents": how top-down aux nodes attach to their source. Keep
            "skip" for a skip that crosses a stride: with "parents" the aux copy would have to be concatenated with the
            source's next conv node, whose grid is smaller.
        skip_placement: "outer" (default) or "inner". An inner skip concatenates the source along channels with the
            consumer's main input, so the two must share their H x W: it can not cross a stride (a clear error says so).
        bu_skip_placement: "outer" (default) or "inner" (with `bu_skip_via="direct"` only). See `make_tpch_specs`.

    Returns:
        A tuple of `NodeSpec`: `x`, `c0` ... `c{L-1}`, `f0` ... (if any), `y`, followed by any aux nodes.

    Raises:
        ValueError: If `in_shape` is not `(C, H, W)`; if `channels`, `fc_widths` or `num_classes` are not positive;
            if a kernel size is even or `strides` / `kernel_size` has the wrong length; plus every skip error listed
            for `make_tpch_specs` (no block fits, a mode set for an inner skip, ...).

    Example:
        >>> specs = make_conv_classifier_specs((3, 32, 32), 10, [16, 16, 32, 32, 64, 64], fc_widths=[128])
        >>> [(s.name, s.shape) for s in specs][:4]
        [('x', (3, 32, 32)), ('c0', (16, 32, 32)), ('c1', (16, 16, 16)), ('c2', (32, 16, 16))]
    """
    plan = plan_conv_stack(in_shape, channels, kernel_size, final_spatial, strides)
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    fc_widths = list(fc_widths)
    if not all(isinstance(w, int) and w > 0 for w in fc_widths):
        raise ValueError(f"fc_widths must be positive ints, got {fc_widths}")
    input_opts, layer_opts = _conv_options(plan, in_shape)
    inp = NodeSpec(name="x", kind="input", shape=tuple(in_shape), clamped=True, options=input_opts)
    convs, fcs, prev = [], [], "x"
    for i, (lp, opts) in enumerate(zip(plan, layer_opts)):
        convs.append(NodeSpec(name=f"c{i}", kind="pcn_conv", shape=lp.shape, parents=(prev,), td_act_fn=td_act_fn,
                              bu_act_fn=bu_act_fn, bidirectional=bidirectional, options=opts))
        prev = f"c{i}"
    for i, w in enumerate(fc_widths):
        fcs.append(NodeSpec(name=f"f{i}", kind="pcn", shape=w, parents=(prev,), td_act_fn=td_act_fn,
                            bu_act_fn=bu_act_fn, bidirectional=bidirectional))
        prev = f"f{i}"
    out = NodeSpec(name="y", kind="pcn", shape=num_classes, parents=(prev,), clamped=True, energy="ce", td_act_fn="identity")
    skip_kwargs = dict(every=skip_every, via=skip_via, bu_via=bu_skip_via, mode=skip_mode, bu_mode=bu_skip_mode,
                       aux_wiring=aux_wiring, placement=skip_placement, bu_placement=bu_skip_placement)
    return _apply_features((inp, *convs, *fcs, out), [s.name for s in convs], [s.name for s in convs + fcs], out.name,
                           highway_every, highway_offset, skip_span, skip_kwargs)


def make_tpch_conv_specs(
    obs_shape: Tuple[int, int, int],
    channels: Sequence[int],
    *,
    core_dim: Optional[int] = None,
    core_alpha: Optional[Union[float, Sequence[float], str]] = None,
    dense_widths: Sequence[int] = (),
    dense_leaky_top_layers: Optional[int] = None,
    dense_fast_bottom_layers: Optional[int] = None,
    max_delay: float = 30.0,
    max_delay_bottom: Optional[float] = None,
    alpha_max: float = 1.0,
    dense_skip_span: Optional[int] = None,
    kernel_size: Union[int, Sequence[int]] = 3,
    rec_kernel_size: Union[int, Sequence[int]] = 3,
    top_spatial: int = 4,
    strides: Optional[Sequence[int]] = None,
    td_act_fn: Optional[str] = None,
    bu_act_fn: Optional[str] = None,
    obs_act_fn: str = "identity",
    obs_energy: str = "pc",
    bidirectional: Optional[bool] = None,
    highway_every: Optional[int] = None,
    highway_offset: int = 0,
    skip_span: Optional[int] = None,
    skip_every: Optional[int] = None,
    skip_via: Optional[str] = "aux",
    bu_skip_via: Optional[str] = None,
    skip_mode: str = "auto",
    bu_skip_mode: str = "auto",
    aux_wiring: str = "skip",
    skip_placement: str = "outer",
    bu_skip_placement: str = "outer",
    dpc_modulator: bool = False,
    dpc_mod_dim: Optional[int] = None,
    dpc_dynamics_mode: str = "adaptive",
    control_mod: bool = False,
    action_modulator: Optional[bool] = None,
    intero_dim: int = 0,
    intero_precision: Optional[float] = None,
) -> Tuple[NodeSpec, ...]:
    """Build a generative temporal convolutional tPC-H hierarchy for `(C, H, W)` video/frame streams.

    The network runs top-down from optional global dense layers and coarse spatial features
    to the clamped image observation:

        [core (tpch_control) -> [d0 -> ... -> d{K-1} (tpch_hidden) ->]] c0 -> ... -> c{L-1} (tpch_conv) -> obs (pcn_conv, clamped)

    Geometry is solved automatically for any odd or even `obs_shape = (C, H, W)`:
      * `channels` is specified top-down (coarsest `c0` first, finest `c{L-1}` closest to `obs`),
        matching `make_tpch_specs`.
      * Strides (1 or 2, default computed from `obs_shape` down to `top_spatial`) are planned
        from `obs_shape` upward via `plan_conv_stack`, then inverted so every top-down upsampling
        `ConvTranspose2d` has exact `td_output_padding` landing on the child's grid (including
        odd-sided grids like `(1, 23, 32)`), and every bottom-up `Conv2d` matches when
        `bidirectional=True`.
      * Each `tpch_conv` layer has a same-grid stride-1 recurrent `Conv2d` (`rec_kernel_size`,
        default `3`) providing translation-equivariant local motion dynamics.
      * Passing `core_dim` places a dense `tpch_control` node above `c0` for global context
        (optionally leaky via `core_alpha`, e.g. `"log_spaced"` or a float in `(0, 1]`).
      * Passing `dense_widths` adds a stack of 1-D `tpch_hidden` layers (`d0, d1, ...`) between
        `core` and `c0` for deeper temporal abstraction; use `dense_fast_bottom_layers` (with
        `max_delay` / `max_delay_bottom` / `alpha_max`) for hierarchical log-spaced per-unit
        timescale ramping, or `dense_leaky_top_layers` for uniform log-spaced bounds on the top
        `k` dense layers.

    Args:
        obs_shape: `(C, H, W)` of the clamped image observation `obs`.
        channels: Channel counts from coarsest `c0` to finest `c{L-1}`.
        core_dim: Optional width of a dense `tpch_control` root node above `c0` (or above `d0`).
            When `None`, `c0` is a parentless `tpch_conv` temporal root.
        core_alpha: Optional leak rate for `core` (`None`, float in `(0, 1]`,
            sequence of length `core_dim`, or `"log_spaced"` using `max_delay`).
            When `dense_leaky_top_layers` or `dense_fast_bottom_layers` is set, must be
            `None` or `"log_spaced"`.
        dense_widths: Optional widths of dense `tpch_hidden` layers `d0, d1, ...` placed
            between `core` and `c0` (top-down order). Requires `core_dim` to be set.
        dense_leaky_top_layers: Optional shorthand applying log-spaced per-unit `alpha` in
            `[1 / max_delay, alpha_max]` to the top `k` nodes of `("core", d0, ...)` and
            leaving lower dense layers non-leaky (`alpha=None`). Mutually exclusive with
            `dense_fast_bottom_layers`.
        dense_fast_bottom_layers: Optional hierarchical timescale-ramp shorthand over
            `("core", d0, ...)`: keeps the lowest `dense_fast_bottom_layers` dense layers
            non-leaky (`alpha=None`) and ramps remaining upper dense layers geometrically from
            `1 / max_delay_bottom` up to `1 / max_delay` at `core` via
            `set_hierarchical_log_spaced_alphas`. Mutually exclusive with `dense_leaky_top_layers`.
        max_delay: Maximum timescale used for `"log_spaced"` layers and at `core` under
            `dense_fast_bottom_layers`.
        max_delay_bottom: Optional target delay horizon at the lowest leaky dense layer under
            `dense_fast_bottom_layers`.
        alpha_max: Fastest per-unit leak rate for log-spaced dense layers (default `1.0`).
        dense_skip_span: Optional skip span over `d0..d{K-1}` using inner auxiliary skips
            (recommended for leaky layers). Requires `dense_widths` to be non-empty.
        kernel_size: Odd spatial kernel size for top-down/bottom-up inter-layer convs
            (scalar or per-layer sequence in top-down order `c0..c{L-1}`).
        rec_kernel_size: Odd kernel size for each `tpch_conv`'s recurrent `op_rec`
            (scalar or per-layer sequence in top-down order).
        top_spatial: Target size of the larger spatial side at `c0` when `strides` is None.
        strides: Optional per-layer stride sequence in top-down order (stride applied between
            layer `i` and its child; `strides[-1]` is between `c{L-1}` and `obs`).
        td_act_fn, bu_act_fn: Activation overrides for `core`, `d0..d{K-1}`, and `tpch_conv` layers.
        obs_act_fn: Activation on `obs` (default `"identity"` for linear image readout).
        obs_energy: Energy name on `obs` (default `"pc"`).
        bidirectional: Optional per-node override (`None` inherits model-wide default).
        highway_every, highway_offset: Optional HEP checkpoints targeting `obs`.
        skip_span, skip_every, skip_via, bu_skip_via, skip_mode, bu_skip_mode,
        aux_wiring, skip_placement, bu_skip_placement: Optional skips over the `c0..c{L-1}` chain.

    Returns:
        Tuple of `NodeSpec`: `[core, [d0..d{K-1},]] c0..c{L-1}, obs` plus any skip aux nodes.
    """
    obs_shape = tuple(obs_shape)
    if len(obs_shape) != 3 or not all(isinstance(d, int) and d > 0 for d in obs_shape):
        raise ValueError(f"obs_shape must be (C, H, W) of positive ints, got {obs_shape}")
    channels = list(channels)
    if not channels or not all(isinstance(c, int) and c > 0 for c in channels):
        raise ValueError(f"channels must be a non-empty sequence of positive ints, got {channels}")
    dense_widths = list(dense_widths)
    if any(isinstance(w, bool) or not isinstance(w, int) or w < 1 for w in dense_widths):
        raise ValueError(f"dense_widths must be positive ints, got {dense_widths}")
    if dense_leaky_top_layers is not None and dense_fast_bottom_layers is not None:
        raise ValueError("cannot combine dense_leaky_top_layers and dense_fast_bottom_layers")
    if dense_skip_span is not None and not dense_widths:
        raise ValueError("dense_skip_span requires dense_widths to be non-empty")
    if (dense_leaky_top_layers is not None or dense_fast_bottom_layers is not None) and core_alpha not in (None, "log_spaced"):
        raise ValueError(
            "when dense_leaky_top_layers or dense_fast_bottom_layers is set, "
            "core_alpha must be None or 'log_spaced'"
        )
    depth = len(channels)

    kernels_td = [kernel_size] * depth if isinstance(kernel_size, int) else list(kernel_size)
    if len(kernels_td) != depth:
        raise ValueError(f"kernel_size has {len(kernels_td)} entries for {depth} layers")
    rec_kernels_td = [rec_kernel_size] * depth if isinstance(rec_kernel_size, int) else list(rec_kernel_size)
    if len(rec_kernels_td) != depth:
        raise ValueError(f"rec_kernel_size has {len(rec_kernels_td)} entries for {depth} layers")
    if any(not isinstance(k, int) or k < 1 or k % 2 == 0 for k in rec_kernels_td):
        raise ValueError(f"rec_kernel_size entries must be positive odd ints, got {rec_kernels_td}")

    strides_bu = None if strides is None else list(reversed(strides))
    plan_bu = plan_conv_stack(
        obs_shape,
        list(reversed(channels)),
        kernel_size=list(reversed(kernels_td)),
        final_spatial=top_spatial,
        strides=strides_bu,
    )
    # Reverse to top-down order: plan_td[0] is c0 (coarsest), plan_td[-1] is c{L-1} (finest).
    plan_td = list(reversed(plan_bu))

    def _upsample_td_opts(parent_shape: Tuple[int, int, int], child_shape: Tuple[int, int, int],
                          lp: ConvLayerPlan) -> dict:
        s, k, p = lp.stride, lp.kernel, lp.padding
        if s == 1:
            return {"td_kernel_size": k, "td_stride": 1, "td_padding": p, "td_mode": "conv"}
        (_, ph, pw), (_, ch, cw) = parent_shape, child_shape
        return {
            "td_kernel_size": k,
            "td_stride": s,
            "td_padding": p,
            "td_mode": "transpose",
            "td_output_padding": (ch - (ph - 1) * s - 1, cw - (pw - 1) * s - 1),
        }

    def _downsample_bu_opts(lp: ConvLayerPlan) -> dict:
        return {
            "bu_kernel_size": lp.kernel,
            "bu_stride": lp.stride,
            "bu_padding": lp.padding,
            "bu_mode": "conv",
        }

    specs: List[NodeSpec] = []
    dense_names: List[str] = []
    prev_name: Optional[str] = None
    if core_dim is not None:
        if isinstance(core_dim, bool) or not isinstance(core_dim, int) or core_dim < 1:
            raise ValueError(f"core_dim must be a positive int, got {core_dim!r}")
        if dense_fast_bottom_layers is not None or dense_leaky_top_layers is not None:
            resolved_core_alpha = None
        elif core_alpha == "log_spaced":
            resolved_core_alpha = log_spaced_alphas(core_dim, max_delay=max_delay, alpha_max=alpha_max)
        else:
            resolved_core_alpha = core_alpha
        specs.append(NodeSpec(
            name="core",
            kind="tpch_control",
            shape=core_dim,
            td_act_fn=td_act_fn,
            bu_act_fn=bu_act_fn,
            bidirectional=bidirectional,
            alpha=resolved_core_alpha,
        ))
        prev_name = "core"
        if dense_widths:
            dense_chain = make_chain(
                "tpch_hidden",
                dense_widths,
                prefix="d",
                parent=prev_name,
                td_act_fn=td_act_fn,
                bu_act_fn=bu_act_fn,
                bidirectional=bidirectional,
            )
            specs.extend(dense_chain.specs)
            dense_names = list(dense_chain.names)
            prev_name = dense_chain.last
    else:
        if dense_widths:
            raise ValueError("dense_widths requires core_dim to be set")
        if dense_leaky_top_layers is not None or dense_fast_bottom_layers is not None:
            raise ValueError("dense_leaky_top_layers / dense_fast_bottom_layers require core_dim to be set")
        if core_alpha is not None:
            raise ValueError("core_alpha requires core_dim to be set")

    conv_specs: List[NodeSpec] = []
    for i, lp in enumerate(plan_td):
        opts: dict = {"rec_kernel_size": rec_kernels_td[i]}
        # Top-down op from spatial parent c_{i-1} -> c_i (when i > 0).
        # Note: plan_td[i - 1] holds the stride/kernel/padding that maps c_i -> c_{i-1} bottom-up!
        if i > 0:
            opts.update(_upsample_td_opts(plan_td[i - 1].shape, lp.shape, plan_td[i - 1]))
        # Bottom-up op from spatial child (c_{i+1} or obs) -> c_i.
        opts.update(_downsample_bu_opts(lp))
        parents = () if prev_name is None else (prev_name,)
        conv_specs.append(NodeSpec(
            name=f"c{i}",
            kind="tpch_conv",
            shape=lp.shape,
            parents=parents,
            td_act_fn=td_act_fn,
            bu_act_fn=bu_act_fn,
            bidirectional=bidirectional,
            options=opts,
        ))
        prev_name = f"c{i}"

    # Clamped image observation leaf predicted top-down from c{L-1}
    obs_opts = _upsample_td_opts(plan_td[-1].shape, obs_shape, plan_td[-1])
    obs_spec = NodeSpec(
        name="obs",
        kind="pcn_conv",
        shape=obs_shape,
        parents=(prev_name,),
        clamped=True,
        energy=obs_energy,
        td_act_fn=obs_act_fn,
        options=obs_opts,
    )

    all_base: Tuple[NodeSpec, ...] = tuple(specs + conv_specs + [obs_spec])
    dense_all = [s.name for s in specs]
    if dense_fast_bottom_layers is not None:
        all_base = set_hierarchical_log_spaced_alphas(
            all_base,
            dense_all,
            alpha_max=alpha_max,
            max_delay_top=max_delay,
            max_delay_bottom=max_delay_bottom,
            fast_bottom_layers=dense_fast_bottom_layers,
        )
    elif dense_leaky_top_layers is not None:
        if isinstance(dense_leaky_top_layers, bool) or not isinstance(dense_leaky_top_layers, int):
            raise ValueError(f"dense_leaky_top_layers must be an int, got {dense_leaky_top_layers!r}")
        if not (0 <= dense_leaky_top_layers <= len(dense_all)):
            raise ValueError(
                f"dense_leaky_top_layers must be in [0, {len(dense_all)}], got {dense_leaky_top_layers}"
            )
        if dense_leaky_top_layers > 0:
            all_base = set_log_spaced_alphas(
                all_base,
                dense_all[:dense_leaky_top_layers],
                alpha_max=alpha_max,
                max_delay=max_delay,
            )

    conv_names = [s.name for s in conv_specs]
    highway_pool = dense_all + conv_names
    skip_kwargs = dict(
        every=skip_every, via=skip_via, bu_via=bu_skip_via,
        mode=skip_mode, bu_mode=bu_skip_mode, aux_wiring=aux_wiring,
        placement=skip_placement, bu_placement=bu_skip_placement,
    )
    out = _apply_features(
        all_base, conv_names, highway_pool, obs_spec.name,
        highway_every, highway_offset, skip_span, skip_kwargs,
    )
    if dense_skip_span is not None:
        out = add_skips(
            out,
            dense_names,
            span=dense_skip_span,
            via="aux",
            placement="inner",
        )
    ref_width = int(core_dim) if core_dim is not None else int(channels[0])
    resolved_mod_dim = auto_mod_dim(ref_width) if dpc_mod_dim is None else int(dpc_mod_dim)
    if dpc_modulator:
        out = add_dpc_modulator(
            out,
            targets=tuple(conv_names),
            dim=resolved_mod_dim,
            mod_mode="gain",
            dynamics_mode=dpc_dynamics_mode,
        )
    if control_mod and core_dim is not None:
        out = add_k_bases(
            out,
            "core",
            mod_mode="low_rank",
            num_bases=4,
            mod_rank=auto_mod_rank(core_dim),
            mod_channels=("rec",),
            mod_source="control_input",
        )
    use_act_mod = bool(control_mod) if action_modulator is None else bool(action_modulator)
    if use_act_mod:
        out = add_action_modulator(out, targets=tuple(conv_names), dim=resolved_mod_dim, mod_mode="gain")
    if intero_dim > 0:
        out = add_interoceptive_node(out, intero_dim, td_precision=intero_precision)
    return out


def make_tpch_config(*, input_size: int = 0, config_kwargs: Optional[dict] = None, warn_unsynced: bool = True,
                     **spec_kwargs) -> GraphModelConfig:
    """`make_tpch_specs(**spec_kwargs)` wrapped in a GraphModelConfig with `input_size` set.

    `input_size` is the width of the external control input x_t that drives the core
    node (0 = none). Other model-wide settings go in `config_kwargs`
    (e.g. config_kwargs={"bidirectional": True, "highway_alpha": 0.1}).
    When any node uses a per-unit vector `alpha` (e.g. via `leaky_top_layers=1`
    or `control_alpha="log_spaced"`) and `trace_mode` is not explicitly set in
    `config_kwargs`, `trace_mode` defaults to `"accumulate"` automatically.
    Spec arguments must be passed by keyword: make_tpch_config(obs_dim=128, num_hidden=8, input_size=3).
    """
    specs = make_tpch_specs(**spec_kwargs)
    cfg_kw = dict(config_kwargs or {})
    if "trace_mode" not in cfg_kw and any(is_vector_alpha(s.alpha) for s in specs):
        cfg_kw["trace_mode"] = "accumulate"
    return make_config(specs, warn_unsynced=warn_unsynced, input_size=input_size, **cfg_kw)


def make_tpch_conv_config(*, input_size: int = 0, config_kwargs: Optional[dict] = None, warn_unsynced: bool = True,
                          **spec_kwargs) -> GraphModelConfig:
    """`make_tpch_conv_specs(**spec_kwargs)` wrapped in a GraphModelConfig."""
    specs = make_tpch_conv_specs(**spec_kwargs)
    cfg_kw = dict(config_kwargs or {})
    if "trace_mode" not in cfg_kw and any(is_vector_alpha(s.alpha) for s in specs):
        cfg_kw["trace_mode"] = "accumulate"
    return make_config(specs, warn_unsynced=warn_unsynced, input_size=input_size, **cfg_kw)


def make_pcn_classifier_config(*, config_kwargs: Optional[dict] = None, warn_unsynced: bool = True,
                               **spec_kwargs) -> GraphModelConfig:
    """`make_pcn_classifier_specs(**spec_kwargs)` wrapped in a GraphModelConfig (model-wide settings in `config_kwargs`)."""
    return make_config(make_pcn_classifier_specs(**spec_kwargs), warn_unsynced=warn_unsynced, **(config_kwargs or {}))


def make_conv_classifier_config(*, config_kwargs: Optional[dict] = None, warn_unsynced: bool = True,
                                **spec_kwargs) -> GraphModelConfig:
    """`make_conv_classifier_specs(**spec_kwargs)` wrapped in a GraphModelConfig (model-wide settings in `config_kwargs`).

    Spec arguments must be passed by keyword: make_conv_classifier_config(in_shape=(3, 32, 32), num_classes=10, channels=[16, 32]).
    """
    return make_config(make_conv_classifier_specs(**spec_kwargs), warn_unsynced=warn_unsynced, **(config_kwargs or {}))
