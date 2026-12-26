"""graph/config.py

`NodeSpec` (one named node) and `GraphModelConfig` (the whole graph).
Vocabulary: a NODE is a named vertex holding a vector/tensor state (what
a conventional PC network calls a layer); `level` is its depth index, and
nodes sharing a level sit side by side. Individual neurons are called
UNITS in this package.

The config holds everything that changes what a `GraphModel` COMPUTES, and nothing else
(see `ModelBase`'s "config vs. metadata" note). No arrays, no callables, no
module instances -- only strings, numbers, bools, None, and tuples of
those -- so the config is:

  * hashable (it is a static field of the model, compared by jit),
  * JSON-serialisable (`save_checkpoint` does `json.dumps(asdict(config))`),
  * and rebuildable from its own JSON (`load_checkpoint` does
    `config_cls(**json_dict)`).

The last point is the subtle one: `asdict` turns nested dataclasses into
dicts and JSON turns tuples into lists. Both `NodeSpec` and
`GraphModelConfig` therefore COERCE their fields back in `__post_init__`
(dicts -> NodeSpec, lists -> tuples), so `config_cls(**loaded_dict)` just
works and `ModelBase.load_checkpoint` needs no changes.

What is deliberately NOT here: run state. Weights, optimiser state,
activities (and eligibility traces, for leaky nodes) are saved alongside
the config; epoch / data position / RNG key go in checkpoint `metadata`.

Evolution rule: only ever ADD fields, always with a default that
reproduces the old behaviour; never rename or repurpose one. Old
checkpoints then keep loading.

Stage-1 validation (everything that needs only the specs) runs in
`__post_init__`, so it also runs on every loaded config. Checks that need
the built nodes live in `validation.py`.
"""

from dataclasses import dataclass, replace
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

from pc_nox.core.eligibility import AlphaSpec, canonicalise_alpha, is_vector_alpha
from .precision import PRECISION_GRANULARITIES, PRECISION_PATHS

_SCOPES = ("all", "rec", "ff")
_ACTIVITY_REG_TYPES = ("l1", "l2")
_TRACE_MODES = ("readout", "accumulate")
_WEIGHT_NORMS = ("none", "variance", "spectral_clip")     # see weight_norm.py
# valid activity normalisation constants
# The NodeInputs fields a node may normalise. The two skip fields are the OUTER-skip inputs (added after the activation);
# they are opt-in (not in the default scope) and always normalised per source, whatever `activity_norm_mode` says, because a
# concatenation of independent skip sources has no meaningful joint statistic. An INNER skip is an ordinary parent and
# follows "parents_curr" and the configured mode.
_NORM_INPUTS = (
    "own_prev",
    "parents_prev",
    "parents_curr",
    "children_curr",
    "skip_parents_curr",
    "skip_children_curr",
    "modulator_curr",
)
_NORM_MODES = ("joint", "per_source")

def _freeze(v: Any) -> Any:
    """Recursively turn lists/dicts into tuples (dicts -> sorted pairs)."""
    if isinstance(v, Mapping):
        return tuple(sorted((str(k), _freeze(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    return v


def _is_json_value(v: Any) -> bool:
    if isinstance(v, (int, float, str, bool)) or v is None:
        return True
    return isinstance(v, tuple) and all(_is_json_value(x) for x in v)


@dataclass(frozen=True)
class NodeSpec:
    """Static description of one named node.

    Attributes:
        name: Unique identifier (must be a valid Python identifier). Used
            as the key in the node/state/observation dicts.
        kind: Key into the node-builder registry (e.g. a control, hidden,
            observation or conv node type). Resolved at build time.
        shape: State shape, e.g. `(128,)` or `(C, H, W)`. An int is
            accepted as shorthand for `(n,)`.
        parents: Names of parent nodes. ORDER MATTERS: it is the
            concatenation order, i.e. the weight-column order.
        level: Depth in the hierarchy; parents must have strictly lower
            levels. None = derived (1 + deepest parent) by the config.
        clamped: True if the state is observed data (fed in via
            `observation[name]`) rather than inferred.
        bidirectional: Whether the node also has a bottom-up path from its
            children.
        alpha: tPC-E leak rate: `None` (non-leaky), a scalar float in `(0, 1]`,
            or a fixed per-unit tuple/sequence of floats in `(0, 1]` of length
            `shape[0]` (1-D dense temporal nodes only; requires
            `GraphModelConfig.trace_mode="accumulate"`).
        energy, td_act_fn, bu_act_fn, weight_decay, orthogonal_penalty, activity_decay:
            Per-node overrides; None = inherit the model-wide default.
        options: Node-specific constructor options (kernel size, stride,
            ...) as a hashable tuple of `(key, value)` pairs. A dict is
            accepted and canonicalised (sorted). Values must be
            JSON-compatible scalars or tuples of them.
        bidirectional: Whether the node also has a bottom-up path from its
            children. None = inherit `GraphModelConfig.bidirectional`, which
            the config resolves to an explicit bool (see there).
        td_precision, bu_precision: Per-node override of the weight on this
            node's top-down / bottom-up prediction-error terms (None =
            inherit the model-wide value). The paper's alpha_disc/alpha_gen.
        release: A CLAMPED node that is omitted from `observation` becomes an
            inferred state (initialised by the sweep, updated by settling)
            instead of being dropped. This is how a label is free at test
            time, or an image is generated from a label.
        weight_norm: Per-node override of the model-wide `weight_norm`
            ("none" | "variance" | "spectral_clip"); None = inherit.
        skip_parents: Sources of TOP-DOWN outer skips: this node's td prediction becomes
            `act(W x + b) + skip(source)`. They are LEVEL-parents (strictly lower levels) but not
            `parents`: they never enter `parents_curr`, and this node is not one of the source's
            `children`, so a source's bottom-up path never sees it. A top-down aux node (a delayed
            copy of one source) lists that source here (or, in "parents" wiring, in `parents`).
        skip_children: Sources of BOTTOM-UP outer skips: this node's bu prediction becomes
            `act(W_bu children) + skip(source)`. The mirror image. The source must sit at a strictly
            HIGHER level: `X.skip_children` containing `Y` makes X a level-parent of Y. Needs the
            bottom-up path, so `bidirectional` must not be False. A bottom-up aux node lists the
            single node it copies here.
    """
    name: str
    kind: str
    shape: Tuple[int, ...]
    parents: Tuple[str, ...] = ()
    level: Optional[int] = None
    clamped: bool = False
    bidirectional: Optional[bool] = None
    energy: Optional[str] = None
    td_act_fn: Optional[str] = None
    bu_act_fn: Optional[str] = None
    options: Tuple[Tuple[str, Any], ...] = ()
    td_precision: Optional[float] = None
    bu_precision: Optional[float] = None
    release: bool = False
    activity_norm: Optional[str] = None  # e.g. "rms". None = inherit, "none" = off
    highway_from_td: Tuple[str, ...] = ()   # clamped, observed sources whose TOP-DOWN prediction error nudges this node's state
    highway_from_bu: Tuple[str, ...] = ()   # clamped, observed sources whose BOTTOM-UP prediction error nudges this node's state
    skip_parents: Tuple[str, ...] = ()  # parents used for 'outer' skip connections (where skip lives outside activation function, i.e. y = F(x) + x)
    skip_children: Tuple[str, ...] = () # as above, but for bottom up pathway
    modulator_parents: Tuple[str, ...] = () # orthogonal DPC modulator parent(s) driving multiplicative transition modulation
    weight_norm: Optional[str] = None
    
    weight_decay: Optional[float] = None
    orthogonal_penalty: Optional[float] = None
    activity_decay: Optional[float] = None
    alpha: Optional[AlphaSpec] = None
    precision_parents: Tuple[str, ...] = ()     # upstream node(s) driving heteroscedastic/attentional precision (may overlap `parents` or be orthogonal)
    precision_paths: Tuple[str, ...] = ()       # paths ("td", "bu") with learned/heteroscedastic precision; defaults to ("td",) when precision_parents is non-empty
    precision_granularity: Optional[str] = None # "unit" | "channel" | "scalar"; None = inherit model default
    precision_min: Optional[float] = None       # lower bound on relative precision; None = inherit
    precision_max: Optional[float] = None       # upper bound on relative precision; None = inherit
    precision_hidden: Optional[int] = None      # optional MLP hidden width for PrecisionHead; None = inherit
    precision_stop_grad_to_source: Optional[bool] = None  # block precision VFE gradients into precision_parents; None = inherit
    prox_l1: Optional[float] = None             # exact proximal L1 soft-thresholding step tau >= 0; None = inherit
    channel_kwta_ratio: Optional[float] = None  # filter-level k-WTA active channel ratio in (0, 1] for 3-D conv nodes
    alm_alpha: Optional[float] = None           # Augmented Lagrangian (PC-ALM) dual ascent rate >= 0; None = inherit
    alm_decay: Optional[float] = None           # PC-ALM dual damping in [0, 1) (0 = exact KKT, >0 = Bayesian compromise)
    lookahead_kappa: Optional[float] = None     # Latent Equilibrium prospective lookahead gain >= 0; None = inherit

    def __post_init__(self):
        # --- coerce JSON-round-tripped / convenient forms to canonical ones so the spec stays hashable
        shape = (self.shape,) if isinstance(self.shape, int) else self.shape
        object.__setattr__(self, "shape", tuple(shape))
        object.__setattr__(self, "parents", tuple(self.parents))
        object.__setattr__(self, "skip_parents", tuple(self.skip_parents))
        object.__setattr__(self, "skip_children", tuple(self.skip_children))     # JSON gives a list
        object.__setattr__(self, "modulator_parents", tuple(self.modulator_parents))
        object.__setattr__(self, "precision_parents", tuple(self.precision_parents))
        object.__setattr__(self, "precision_paths", tuple(self.precision_paths))
        object.__setattr__(self, "highway_from_td", tuple(self.highway_from_td))
        object.__setattr__(self, "highway_from_bu", tuple(self.highway_from_bu))

        opts = self.options
        items = opts.items() if isinstance(opts, Mapping) else [tuple(p) for p in opts]
        bad = [p for p in items if len(p) != 2]
        if bad:
            raise ValueError(f"node {self.name!r}: options must be (key, value) pairs, got {bad}")
        object.__setattr__(
            self, "options", tuple(sorted((str(k), _freeze(v)) for k, v in items))
        )

        # --- validate (collect everything, report once)
        errs: List[str] = []
        if not (isinstance(self.name, str) and self.name.isidentifier()):
            errs.append(f"name {self.name!r} must be a valid Python identifier")
        if not isinstance(self.kind, str) or not self.kind:
            errs.append("kind must be a non-empty string")
        if not self.shape or not all(isinstance(d, int) and d > 0 for d in self.shape):
            errs.append(f"shape {self.shape} must be a non-empty tuple of positive ints")
        if len(set(self.all_parents)) != len(self.all_parents):
            errs.append(f"duplicate parents {self.all_parents}")
        # skip edges
        overlap = set(self.parents) & set(self.skip_parents)
        if overlap:
            errs.append(f"skip_parents overlaps with parents: {sorted(overlap)}")
        mod_overlap = set(self.modulator_parents) & (set(self.parents) | set(self.skip_parents))
        if mod_overlap:
            errs.append(f"modulator_parents overlaps with parents/skip_parents: {sorted(mod_overlap)}")
        for field in ("skip_parents", "skip_children", "modulator_parents"):
            srcs = getattr(self, field)
            if not all(isinstance(n, str) for n in srcs):
                errs.append(f"{field} must be node names (strings), got {srcs}")
            if self.name in srcs:
                errs.append(f"{field} lists the node itself ({self.name!r})")
        if len(set(self.modulator_parents)) != len(self.modulator_parents):
            errs.append(f"duplicate modulator_parents {self.modulator_parents}")
        if len(set(self.skip_children)) != len(self.skip_children):
            errs.append(f"duplicate skip_children {self.skip_children}")
        if self.skip_children and self.bidirectional is False:
            errs.append("skip_children feed the bottom-up path, so bidirectional must not be False")
        if self.alpha is not None:
            if is_vector_alpha(self.alpha):
                if len(self.shape) != 1:
                    errs.append(f"per-unit alpha requires a 1-D shape, got {self.shape}")
                else:
                    expected_size = self.shape[0] if (isinstance(self.shape[0], int) and self.shape[0] > 0) else None
                    try:
                        object.__setattr__(
                            self, "alpha", canonicalise_alpha(self.alpha, expected_size=expected_size)
                        )
                    except ValueError as e:
                        errs.append(str(e))
            else:
                try:
                    object.__setattr__(self, "alpha", canonicalise_alpha(self.alpha))
                except ValueError as e:
                    errs.append(str(e))
        if self.alpha is not None and self.clamped:
            errs.append("a clamped node cannot be leaky (alpha)")
        for f in ("weight_decay", "orthogonal_penalty", "activity_decay"):
            v = getattr(self, f)
            if v is not None and v < 0:
                errs.append(f"{f} must be >= 0, got {v}")
        for f in ("td_precision", "bu_precision"):
            v = getattr(self, f)
            if v is not None and v < 0:
                errs.append(f"{f} must be >= 0, got {v}")
        if self.weight_norm is not None and self.weight_norm not in _WEIGHT_NORMS:
            errs.append(f"weight_norm={self.weight_norm!r} not in {_WEIGHT_NORMS}")
        if self.release and not self.clamped:
            errs.append("release only applies to a clamped node (an unclamped node is always inferred)")
        for k, v in self.options:
            if not _is_json_value(v):
                errs.append(f"option {k!r}={v!r} is not a JSON-compatible scalar/tuple")
        # HEP
        for field in ("highway_from_td", "highway_from_bu"):
            srcs = getattr(self, field)
            if not all(isinstance(n, str) for n in srcs):
                errs.append(f"{field} must be node names (strings), got {srcs}")
            if len(set(srcs)) != len(srcs):
                errs.append(f"duplicate names in {field}: {srcs}")
            if self.name in srcs:
                errs.append(f"{field} lists the node itself ({self.name!r})")
        if (self.highway_from_td or self.highway_from_bu) and self.clamped and not self.release:
            errs.append("a clamped node without release is never inferred, so it has no state for a highway to nudge; "
                        "set release=True or remove its highway sources")
        # Heteroscedastic / attentional precision
        if not all(isinstance(n, str) for n in self.precision_parents):
            errs.append(f"precision_parents must be node names (strings), got {self.precision_parents}")
        if self.name in self.precision_parents:
            errs.append(f"precision_parents lists the node itself ({self.name!r})")
        if len(set(self.precision_parents)) != len(self.precision_parents):
            errs.append(f"duplicate precision_parents {self.precision_parents}")
        if not all(isinstance(p, str) and p in PRECISION_PATHS for p in self.precision_paths):
            errs.append(f"precision_paths entries must be in {PRECISION_PATHS}, got {self.precision_paths}")
        if len(set(self.precision_paths)) != len(self.precision_paths):
            errs.append(f"duplicate precision_paths {self.precision_paths}")
        if self.precision_granularity is not None and self.precision_granularity not in PRECISION_GRANULARITIES:
            errs.append(f"precision_granularity={self.precision_granularity!r} not in {PRECISION_GRANULARITIES}")
        if self.precision_min is not None and (not math.isfinite(self.precision_min) or self.precision_min <= 0.0):
            errs.append(f"precision_min must be finite and > 0, got {self.precision_min!r}")
        if self.precision_max is not None and (not math.isfinite(self.precision_max) or self.precision_max <= 0.0):
            errs.append(f"precision_max must be finite and > 0, got {self.precision_max!r}")
        if self.precision_min is not None and self.precision_max is not None and self.precision_min >= self.precision_max:
            errs.append(f"precision_min ({self.precision_min}) must be < precision_max ({self.precision_max})")
        if self.precision_hidden is not None and (
            isinstance(self.precision_hidden, bool) or not isinstance(self.precision_hidden, int) or self.precision_hidden <= 0
        ):
            errs.append(f"precision_hidden must be None or a positive int, got {self.precision_hidden!r}")
        for f in ("prox_l1", "alm_alpha", "lookahead_kappa"):
            v = getattr(self, f)
            if v is not None and (not math.isfinite(v) or v < 0.0):
                errs.append(f"{f} must be finite and >= 0, got {v!r}")
        if self.alm_decay is not None and (not math.isfinite(self.alm_decay) or not (0.0 <= self.alm_decay < 1.0)):
            errs.append(f"alm_decay must be finite and in [0, 1), got {self.alm_decay!r}")
        if self.channel_kwta_ratio is not None:
            if not math.isfinite(self.channel_kwta_ratio) or not (0.0 < self.channel_kwta_ratio <= 1.0):
                errs.append(f"channel_kwta_ratio must be in (0, 1], got {self.channel_kwta_ratio!r}")
            elif len(self.shape) != 3:
                errs.append(f"channel_kwta_ratio requires a 3-D (C, H, W) spatial shape, got {self.shape}")
        if errs:
            raise ValueError(f"invalid NodeSpec {self.name!r}:\n  - " + "\n  - ".join(errs))

    @property
    def opts(self) -> Dict[str, Any]:
        """`options` as a plain dict, for builders."""
        return dict(self.options)

    @property
    def all_parents(self): 
        return self.parents + self.skip_parents + self.modulator_parents 

    @property
    def highway_sources(self) -> Tuple[Tuple[str, str], ...]:
        """Return (source_node_name, pathway) pairs."""
        return (
            *((name, "td") for name in self.highway_from_td),
            *((name, "bu") for name in self.highway_from_bu),
        )


def _resolve_levels(by_name: Mapping[str, NodeSpec]) -> Tuple[Dict[str, int], List[str]]:
    """Resolve every node's level; detect cycles; check strict increase.

    A node with `level=None` gets 1 + the deepest level-parent (0 for a root).
    An explicit level is kept, but must exceed every level-parent's level.

    A node's LEVEL-parents are its `parents`, its `skip_parents`, and every node X
    that lists it in `skip_children` (X must sit above it). The last rule is what
    gives a bottom-up aux chain, whose nodes have no ordinary parents, levels
    strictly between its skip source's and its consumer's.
    """
    resolved: Dict[str, int] = {}
    visiting: set = set()
    errors: List[str] = []
    lists_as_skip_child: Dict[str, List[str]] = {n: [] for n in by_name}
    for x, xs in by_name.items():
        for y in xs.skip_children:
            lists_as_skip_child[y].append(x)

    def level_parents(name: str) -> Tuple[str, ...]:
        s = by_name[name]
        return tuple(dict.fromkeys((*s.all_parents, *s.precision_parents, *lists_as_skip_child[name])))

    def level_of(name: str) -> Optional[int]:
        if name in resolved:
            return resolved[name]
        if name in visiting:
            errors.append(f"cycle through node {name!r}")
            return None
        visiting.add(name)
        spec = by_name[name]
        parent_levels = [level_of(p) for p in level_parents(name)]
        visiting.discard(name)
        if any(pl is None for pl in parent_levels):
            return None
        derived = 1 + max(parent_levels) if parent_levels else 0
        resolved[name] = derived if spec.level is None else spec.level
        return resolved[name]

    for n in by_name:
        level_of(n)
    if not errors:
        for n, spec in by_name.items():
            for p in level_parents(n):
                if resolved[p] >= resolved[n]:
                    errors.append(
                        f"node {n!r} (level {resolved[n]}) has parent {p!r} at level "
                        f"{resolved[p]}; parents, skip parents and nodes listing it as a skip child "
                        "must all have strictly lower levels"
                    )
    return resolved, errors


@dataclass(frozen=True)
class GraphModelConfig:
    """Everything needed to rebuild a `GraphModel` (and to size its
    activities skeleton) from nothing but this object.

    Attributes:
        node_specs: The node specs. Normalised in `__post_init__` to canonical
            order -- sorted by (level, declaration order), with every level
            resolved -- so the layerwise-energy order, execution order and
            saved config are all deterministic.
        input_size: Width of the external control input (0 = none).
        td_act_fn, bu_act_fn, energy, weight_decay, orthogonal_penalty, activity_decay:
            Model-wide defaults that a `NodeSpec` may override.
        weight_decay_scope, orthogonal_scope, activity_reg_type, trace_mode:
            Model-wide settings with the same meaning as in `TpchConfig`.
            (Per-node scopes can be added later the same way as the
            coefficient overrides.)
        bidirectional: Model-wide default for `NodeSpec.bidirectional`: when
            True, every node that has children gets a bottom-up path unless it
            sets `bidirectional=False` itself. (A node kind that cannot be
            bidirectional then fails to build, naming the node.)
        td_precision, bu_precision: Model-wide weights on the top-down /
            bottom-up prediction-error terms (the paper's alpha_disc /
            alpha_gen, in whichever direction your graph makes them). Per-node
            overrides on `NodeSpec`. The paper finds the generative weight must
            be much smaller than the discriminative one (1e-3 .. 1e-8).
        init_direction: Default direction of the initialisation sweep: "td"
            (parents before children; the paper's bottom-up amortised sweep when
            the image is the root) or "bu" (children before parents; the
            generative sweep from a clamped label). Overridable per call.
        weight_norm: Model-wide weight normalisation applied after every
            parameter update: "none" (default), "variance" (Meta-PCN's
            $W \\leftarrow W / ((\\sqrt m + \\sqrt n)\\sigma_w)$), or
            "spectral_clip" (one-sided spectral norm cap; see `weight_norm.py`).
            A `NodeSpec` may override it. Biases are never normalised.
        weight_norm_scope: Which weights `weight_norm` touches: "all" (default),
            "rec" (recurrent only) or "ff" (everything else); same tags as
            `weight_decay_scope`.
        spectral_clip_rec, spectral_clip_ff, spectral_clip_skip:
            Positive finite upper bounds used when `weight_norm="spectral_clip"`
            for recurrent (`"rec"`), feedforward/bottom-up (`"ff"`), and outer
            skip (`"op_skip_*"`) weights respectively.
    """
    node_specs: Tuple[NodeSpec, ...]
    input_size: int = 0
    td_act_fn: str = "tanh"
    bu_act_fn: str = "tanh"
    energy: str = "pc"
    bidirectional: bool = False
    td_precision: float = 1.0
    bu_precision: float = 1.0
    init_direction: str = "td"
    activity_norm: Optional[str] = "none"  # e.g. "rms". "none" = off
    activity_norm_inputs: Tuple[str, ...] = ("parents_curr", "children_curr")  # inputs that when provided to a node, receive normalisation
    activity_norm_mode: str = "joint"        # "joint" | "per_source"
    weight_norm: str = "none"
    weight_norm_scope: str = "all"
    spectral_clip_rec: float = 0.95
    spectral_clip_ff: float = 2.0
    spectral_clip_skip: float = 0.5
    highway_alpha: float = 0.0  # strength of HEP error signal
    highway_sigma: float = 1e-3  # std of normal distribution random fixed HEP weights (V) are initiased from
    highway_seed: int = 0  # seed the V matrices are regenerated from (never stored)
    weight_decay: float = 0.0
    weight_decay_scope: str = "all"
    orthogonal_penalty: float = 0.0
    orthogonal_scope: str = "rec"
    activity_decay: float = 0.0
    activity_reg_type: str = "l1"
    trace_mode: str = "readout"
    precision_granularity: str = "unit"
    precision_min: float = 0.05
    precision_max: float = 20.0
    precision_init: float = 1.0
    precision_hidden: Optional[int] = None
    precision_stop_grad_to_source: bool = False
    prox_l1: float = 0.0
    channel_kwta_ratio: Optional[float] = None
    alm_alpha: float = 0.0
    alm_decay: float = 0.1
    lookahead_kappa: float = 0.0

    def __post_init__(self):
        specs = tuple(s if isinstance(s, NodeSpec) else NodeSpec(**s) for s in self.node_specs)
        errs: List[str] = []

        # --- model-wide settings
        if self.input_size < 0:
            errs.append(f"input_size must be >= 0, got {self.input_size}")
        for field, allowed in (
            ("weight_decay_scope", _SCOPES),
            ("orthogonal_scope", _SCOPES),
            ("activity_reg_type", _ACTIVITY_REG_TYPES),
            ("trace_mode", _TRACE_MODES),
            ("init_direction", ("td", "bu")),
            ("weight_norm", _WEIGHT_NORMS),
            ("weight_norm_scope", _SCOPES),
            ("precision_granularity", PRECISION_GRANULARITIES),
        ):
            if getattr(self, field) not in allowed:
                errs.append(f"{field}={getattr(self, field)!r} not in {allowed}")
        if not (math.isfinite(self.precision_min) and math.isfinite(self.precision_max) and 0.0 < self.precision_min < self.precision_max):
            errs.append(
                f"precision_min ({self.precision_min}) and precision_max ({self.precision_max}) "
                "must be finite with 0 < precision_min < precision_max"
            )
        if not (math.isfinite(self.precision_init) and self.precision_min < self.precision_init < self.precision_max):
            errs.append(
                f"precision_init ({self.precision_init}) must lie strictly inside "
                f"(precision_min={self.precision_min}, precision_max={self.precision_max})"
            )
        if self.precision_hidden is not None and (
            isinstance(self.precision_hidden, bool) or not isinstance(self.precision_hidden, int) or self.precision_hidden <= 0
        ):
            errs.append(f"precision_hidden must be None or a positive int, got {self.precision_hidden!r}")
        for field in ("weight_decay", "orthogonal_penalty", "activity_decay", "td_precision", "bu_precision", "prox_l1", "alm_alpha", "lookahead_kappa"):
            val = getattr(self, field)
            if not math.isfinite(val) or val < 0:
                errs.append(f"{field} must be >= 0 and finite, got {val}")
        if not math.isfinite(self.alm_decay) or not (0.0 <= self.alm_decay < 1.0):
            errs.append(f"alm_decay must be finite and in [0, 1), got {self.alm_decay!r}")
        if self.channel_kwta_ratio is not None and (
            not math.isfinite(self.channel_kwta_ratio) or not (0.0 < self.channel_kwta_ratio <= 1.0)
        ):
            errs.append(f"channel_kwta_ratio must be None or in (0, 1], got {self.channel_kwta_ratio!r}")
        for field in ("spectral_clip_rec", "spectral_clip_ff", "spectral_clip_skip"):
            val = getattr(self, field)
            if not (math.isfinite(val) and val > 0.0):
                errs.append(f"{field} must be finite and > 0, got {val!r}")

        # --- activity normalisation
        # JSON has no tuples: after save_checkpoint -> load_checkpoint this field comes back
        # as a LIST, which is unhashable and would break the config's use as a static jit
        # field. Coerce it back to a tuple first, so everything below sees the canonical form.
        # (object.__setattr__ is needed because the dataclass is frozen.)
        object.__setattr__(self, "activity_norm_inputs", tuple(self.activity_norm_inputs))

        # A typo in the scope (e.g. "parent_curr") would otherwise silently normalise
        # nothing. Check every entry against the fields a node can actually have.
        bad = [f for f in self.activity_norm_inputs if f not in _NORM_INPUTS]
        if bad:
            errs.append(f"activity_norm_inputs {bad} not in {_NORM_INPUTS}")

        # "joint": statistic over the whole concatenation of parents.
        # "per_source": statistic over each parent separately, before concatenating.
        if self.activity_norm_mode not in _NORM_MODES:
            errs.append(f"activity_norm_mode={self.activity_norm_mode!r} not in {_NORM_MODES}")
        # (Deliberately NOT checked here: whether `activity_norm` names a registered norm.
        #  The registry lives in nodes/norm.py and custom norms may be registered after
        #  the config is created, so that check happens at build time instead, like
        #  `resolve_act_fn` does for activation names.)

        # Per-unit vector alpha requires matrix-shaped traces ("accumulate" mode), since each
        # output unit has its own decay rate alpha_i.
        vec_alpha_nodes = [s.name for s in specs if is_vector_alpha(s.alpha)]
        if vec_alpha_nodes and self.trace_mode != "accumulate":
            errs.append(
                f"per-unit vector alpha on node(s) {vec_alpha_nodes} requires "
                f"trace_mode='accumulate' (matrix-shaped traces), got trace_mode={self.trace_mode!r}"
            )

        # --- graph structure
        if not specs:
            errs.append("at least one node is required")
        names = [s.name for s in specs]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            errs.append(f"duplicate node names: {dupes}")
        by_name = {s.name: s for s in specs}
        for s in specs:
            for p in s.all_parents:
                if p == s.name:
                    errs.append(f"node {s.name!r} lists itself as a parent")
                elif p not in by_name:
                    errs.append(f"node {s.name!r} has unknown parent {p!r}")
            for p in s.precision_parents:
                if p == s.name:
                    errs.append(f"node {s.name!r} lists itself as a precision_parent")
                elif p not in by_name:
                    errs.append(f"node {s.name!r} has unknown precision_parent {p!r}")
            p_min = self.precision_min if s.precision_min is None else s.precision_min
            p_max = self.precision_max if s.precision_max is None else s.precision_max
            if p_min >= p_max:
                errs.append(f"node {s.name!r}: resolved precision_min ({p_min}) must be < precision_max ({p_max})")
            elif not (p_min < self.precision_init < p_max):
                errs.append(
                    f"node {s.name!r}: config.precision_init ({self.precision_init}) must lie strictly inside "
                    f"resolved (precision_min={p_min}, precision_max={p_max})"
                )
            for c in s.skip_children:
                if c != s.name and c not in by_name:
                    errs.append(f"node {s.name!r} has unknown skip child {c!r}")
            # HEP
            for field in ("highway_from_td", "highway_from_bu"):
                for src in getattr(s, field):
                    if src not in by_name:
                        errs.append(f"node {s.name!r}: {field} names unknown node {src!r}")
                    elif not by_name[src].clamped:
                        errs.append(f"node {s.name!r}: {field} source {src!r} is not clamped, so it can never be "
                                    "observed and supply an error")
        # HEP
        if self.highway_alpha < 0:
            errs.append(f"highway_alpha must be >= 0, got {self.highway_alpha}")
        if not self.highway_sigma > 0:
            errs.append(f"highway_sigma must be > 0, got {self.highway_sigma}")
        if isinstance(self.highway_seed, bool) or not isinstance(self.highway_seed, int) or self.highway_seed < 0:
            errs.append(f"highway_seed must be a non-negative int, got {self.highway_seed!r}")
        if errs:  # structure is too broken to resolve levels
            raise ValueError("invalid GraphModelConfig:\n  - " + "\n  - ".join(errs))

        levels, level_errs = _resolve_levels(by_name)
        if level_errs:
            raise ValueError("invalid GraphModelConfig:\n  - " + "\n  - ".join(level_errs))

        order = sorted(range(len(specs)), key=lambda i: (levels[specs[i].name], i))
        canonical = tuple(replace(specs[i], level=levels[specs[i].name]) for i in order)
        # Resolve the model-wide `bidirectional` default structurally: a node inherits it if it HAS children, so
        # data roots get a bottom-up-only path and leaves stay top-down-only (the paper's x1 / xL asymmetry).
        n_children = {s.name: 0 for s in canonical}
        for s in canonical:
            for p in s.parents:          # ordinary parents only: skip edges never feed a node's bottom-up input
                n_children[p] += 1
        canonical = tuple(
            replace(s, bidirectional=bool(self.bidirectional and n_children[s.name] > 0)) if s.bidirectional is None else s
            for s in canonical
        )
        object.__setattr__(self, "node_specs", canonical)

        try:  # fail now, with a clear message, rather than inside jit
            hash(self)
        except TypeError as e:
            raise TypeError(f"GraphModelConfig must be hashable (static jit field): {e}") from None

    # ------------------------------------------------------------------ #
    # Derived views (computed on demand; nothing derived is stored, so
    # there is no second source of truth to drift out of sync)
    # ------------------------------------------------------------------ #

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(s.name for s in self.node_specs)

    @property
    def unclamped(self) -> Tuple[NodeSpec, ...]:
        """Nodes whose state is inferred (the keys of `states`)."""
        return tuple(s for s in self.node_specs if not s.clamped)

    @property
    def clamped(self) -> Tuple[NodeSpec, ...]:
        """Nodes whose state is observed data (the keys of `observation`)."""
        return tuple(s for s in self.node_specs if s.clamped)

    def spec(self, name: str) -> NodeSpec:
        for s in self.node_specs:
            if s.name == name:
                return s
        raise KeyError(f"no node named {name!r}; nodes: {self.names}")

    def children(self) -> Dict[str, Tuple[str, ...]]:
        """name -> names of nodes that list it as a PARENT (the inverse of
        `parents`), in canonical order.

        Skip edges and modulator edges are deliberately NOT included. This is what
        the model gathers into a node's `children_curr` (its bottom-up input), and
        a top-down aux node is a copy of its source: as a regular child it would
        let the source's bottom-up path predict itself from that copy. Skip and
        modulator edges are read directly from `skip_parents` / `skip_children` /
        `modulator_parents`, and only matter for level resolution."""
        out: Dict[str, List[str]] = {s.name: [] for s in self.node_specs}
        for s in self.node_specs:
            for p in s.parents:
                out[p].append(s.name)
        return {k: tuple(v) for k, v in out.items()}

    def modulated_targets(self) -> Dict[str, Tuple[str, ...]]:
        """name -> names of nodes that list it in `modulator_parents`, in canonical order."""
        out: Dict[str, List[str]] = {s.name: [] for s in self.node_specs}
        for s in self.node_specs:
            for m in s.modulator_parents:
                out[m].append(s.name)
        return {k: tuple(v) for k, v in out.items()}

    def get(self, spec: NodeSpec, field: str) -> Any:
        """A per-node setting with fallback to the model-wide default.
        Valid for: act_fn, energy, weight_decay, orthogonal_penalty,
        activity_decay, weight_norm, activity_norm.
        """
        v = getattr(spec, field)
        return getattr(self, field) if v is None else v
