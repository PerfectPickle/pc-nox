"""graph/nodes/base.py

The abstract interface every node in a `GraphModel` satisfies,
plus the two small data containers that cross that interface.

Design rules (see the design discussion):

* A node is a pure computation unit: it owns weights and maps the inputs it
  is handed to predictions. It knows nothing about names, levels, parents,
  or other nodes. The model does the gathering (by name, from the spec) and
  hands the result in as a `NodeInputs`.
* A node never owns activities. States live in model-level dicts so that
  state-gradients (inference) and weight-gradients (learning) stay separate
  pytrees.
* A node does NOT own its energy. The energy is a strategy chosen on the
  `NodeSpec` by registry name (e.g. "pc", "meta"), and consumes a
  `NodePrediction`, so any node type can be paired with any energy.
* Everything the model branches on while tracing (`needs_*`,
  `prediction_keys`, `supports_trace`, `state_shape`) must be static and
  hashable -- plain Python values, never arrays -- so that branching
  resolves at trace time and the node stays JIT-compatible.
"""

from abc import abstractmethod
from typing import Dict, List, NamedTuple, Optional, Tuple

import equinox as eqx
from jaxtyping import Array


class NodeInputs(NamedTuple):
    """Everything the model may hand a node for one `predict` call.

    The model fills only the fields a node declares it needs (`needs_*`);
    the rest are `None` (an empty pytree subtree, so JIT-safe). A node reads
    only the fields it uses, so a static decoder can ignore all but
    `parents_curr`, while a recurrent node also reads `own_prev`.

    Multi-parent / multi-child gathers arrive already combined by the model
    (flatten-and-concatenate for dense consumers, channel-concatenate for
    conv consumers); a single parent or child passes through unchanged.

    Attributes:
        own_prev: This node's own state at t-1. Recurrent nodes only.
        parents_prev: Parent state(s) at t-1.
        parents_curr: Parent state(s) at the current time step (the live
            guess during inference, the parents' predictions during the
            feedforward initialisation sweep).
        children_curr: Child state(s) at the current time step. Only nodes
            with a bottom-up (child-driven) path need this.
        control_input: External input x_t. Control-type nodes only.
        skip_parents_curr: State of top-down skip connection source/s at the current time step.
        skip_children_curr: State of bottom-up skip connection source/s at the current time step.
        modulator_curr: Combined current state of orthogonal DPC modulator parent(s).
        surprise_gate: Optional scalar surprise gate $g_t \\in [0, 1]$ supplied to
            adaptive `DpcModulatorNode`s by an online surprise tracker.
    """
    own_prev: Optional[Array] = None
    parents_prev: Optional[Array] = None
    parents_curr: Optional[Array] = None
    children_curr: Optional[Array] = None
    control_input: Optional[Array] = None
    skip_parents_curr: Optional[Array] = None
    skip_children_curr: Optional[Array] = None
    modulator_curr: Optional[Array] = None
    surprise_gate: Optional[Array] = None


class NodePrediction(NamedTuple):
    """What a node's `predict` returns: one prediction per path, plus the
    pre-activations an energy strategy may need.

    Both fields are dicts keyed by PATH NAME. The conventional names are
    "td" (top-down: the node predicted from its PARENTS; REQUIRED for every
    unclamped node, since the initialisation sweep uses it) and "bu"
    (bottom-up: the node predicted from its CHILDREN; bidirectional nodes
    only). These are directions in the graph, not task roles -- see
    `NodeBase.predict`.
    A new path is just a new key.

    The energy strategy decides how to combine paths -- the standard "pc"
    strategy sums 0.5 * ||state - prediction||^2 over every key present --
    so adding a path to a node requires no change to the model or to
    existing strategies.

    Attributes:
        predictions: path name -> predicted state, same shape as the node's
            `state_shape`.
        pre_activations: path name -> the argument to the activation
            function for that path. May be empty (or omit paths) if the
            node has no separable pre-activation; strategies that need one
            (e.g. Meta-PCN's frozen derivative D(h)) must be rejected at
            config validation for such nodes, not discovered mid-trace.
    """
    predictions: Dict[str, Array]
    pre_activations: Dict[str, Array] = {}


class WeightEntry(NamedTuple):
    """One weight tensor, as seen by the regularisers and weight normalisation.

    Attributes:
        name: Field name on the node (e.g. "W_rec"), for per-weight
            breakdowns and for locating the weight in a gradient pytree.
        tag: Scope tag the spec's regulariser scopes select on, e.g. "rec"
            (recurrent, self-to-self) or "ff" (everything else). Matches
            the existing `weight_decay_scope` / `orthogonal_scope` values.
        matrix: A 2-D view of the weight (a conv kernel is reshaped to
            `(out_channels, -1)`), kept for backwards compatibility with
            2-D consumers and variance weight normalisation. Return an empty
            list from `weight_entries` to exclude a node from weight
            regularisation entirely.
        tensor: Optional live native-shape weight tensor (e.g., 4-D
            `(out_c, in_c, kH, kW)` for conv kernels) used by spatial-aware
            regularisers (2-D convolutional orthogonality) and spectral norm
            clipping. Defaults to `None` (consumers fall back to `matrix`).
    """
    name: str
    tag: str
    matrix: Array
    tensor: Optional[Array] = None


class TraceEntry(NamedTuple):
    """One weight or bias parameter eligible for tPC-E tracing on a leaky node.

    Attributes:
        name: Dotted attribute path on the node (e.g. `"op_rec.weight"`,
            `"op_in.bias"`), used as the key in this node's trace dict and
            to locate the corresponding leaf in a gradient pytree.
        input: The 1-D activity vector multiplying this weight at the current
            time step (already through any activity norm statistic + affine
            gain), or `None` for a bias term (whose implicit input is `1`).
        is_bias: True for a 1-D bias vector (shape `(own_size,)`), False for
            a 2-D weight matrix (shape `(own_size, input_size)`).
    """
    name: str
    input: Optional[Array]
    is_bias: bool = False


class NodeBase(eqx.Module):
    """Abstract interface for a node in a `GraphModel`.

    Subclasses implement `state_shape`, `predict` and `weight_entries`, and
    override the capability properties that differ from the defaults. The
    capability properties tell the model WHICH `NodeInputs` fields to
    gather, so a static node never pays for (or needs) recurrent inputs.
    They are properties rather than ClassVars so that an instance-level
    static setting (e.g. a node's `bidirectional` flag) can drive them;
    whatever they read must itself be an `eqx.field(static=True)`.
    """

    # ------------------------------------------------------------------ #
    # Required
    # ------------------------------------------------------------------ #

    @property
    @abstractmethod
    def state_shape(self) -> Tuple[int, ...]:
        """Shape of the state this node predicts, e.g. `(128,)` or
        `(C, H, W)`. The builder checks it against the node's `NodeSpec`
        at construction, so shape mismatches fail early and by name.
        """
        ...

    @abstractmethod
    def predict(self, inp: NodeInputs) -> NodePrediction:
        """Run every prediction path this node has, given `inp`.
        An inferred (unclamped) node must return at least one entry: usually
        "td" -- the TOP-DOWN prediction, i.e. of this node's state from its
        PARENTS. `GraphModel.init_activities` starts every inferred node at
        its own prediction in the sweep direction (a node with none in that
        direction starts at zero), and validation rejects an unclamped node
        that predicts nothing. A bottom-up-only node (a "bu" aux node) is
        allowed. Clamped nodes are data and are never initialised, so they
        may return nothing at all (`InputNode`).

        "td" and "bu" name graph DIRECTIONS (parent -> child, and child ->
        parent), not task roles. In a supervised chain (image -> ... ->
        label) "td" is the DISCRIMINATIVE direction; in a latent-on-top
        graph (latent -> ... -> image) it is the generative one. Both
        initialisation sweeps exist (`config.init_direction`): "td" uses each
        node's "td" prediction, "bu" its "bu" prediction.

        Every returned array must have shape `state_shape`.
        Read only the `inp` fields this node declares it needs; call
        `check_inputs(inp)` first to fail with a clear message if the
        model failed to supply one.

        Must be a pure function of `(self, inp)` -- no hidden state -- so
        it can be traced, vmapped, scanned and differentiated freely.
        """
        ...

    @abstractmethod
    def weight_entries(self) -> List[WeightEntry]:
        """Every weight tensor the regularisers may act on, as 2-D views
        with a scope tag (see `WeightEntry`). Biases are included only if
        you want them regularised.
        """
        ...

    # ------------------------------------------------------------------ #
    # Capabilities (static; override as needed)
    # ------------------------------------------------------------------ #

    @property
    def prediction_keys(self) -> Tuple[str, ...]:
        """Path names `predict` returns. Used by config validation to
        check pairings (e.g. an energy that needs "bu") before tracing.
        """
        return ("td",)

    @property
    def needs_own_prev(self) -> bool:
        """Whether `predict` reads `inp.own_prev` (recurrent nodes)."""
        return False

    @property
    def needs_parents_prev(self) -> bool:
        """Whether `predict` reads `inp.parents_prev`."""
        return False

    @property
    def needs_parents_curr(self) -> bool:
        """Whether `predict` reads `inp.parents_curr`."""
        return True

    @property
    def needs_children(self) -> bool:
        """Whether `predict` reads `inp.children_curr` (bottom-up path)."""
        return False

    @property
    def needs_control_input(self) -> bool:
        """Whether `predict` reads `inp.control_input` (control nodes)."""
        return False

    @property
    def supports_bottom_up(self) -> bool:
        """Whether this node type CAN have a bottom-up (child-driven) path.
        Whether it is switched on is a separate, per-instance setting
        (`NodeSpec.bidirectional`); `validate_pairings` rejects switching
        it on for a node type that cannot support it.
        """
        return False

    @property
    def provides_pre_activations(self) -> bool:
        """Whether `predict` fills `NodePrediction.pre_activations`. Energy
        strategies that need them (e.g. Meta-PCN's D(h)) are rejected at
        validation for nodes that do not.
        """
        return False

    @property
    def normed_inputs(self) -> Tuple[str, ...]:
        """NodeInputs fields whose activity-norm STATISTIC the model applies in `_inputs`
        (this node holds the matching affine module). Default: none."""
        return ()

    @property
    def supports_trace(self) -> bool:
        """Whether this node supports tPC-E eligibility traces. Dense
        recurrent nodes with `alpha` set return True; static and conv nodes
        return False. A traceable node implements `trace_param_shapes`,
        `trace_inputs`, and `td_pre_activation`; `GraphModel` checks this
        flag before calling them.
        """
        return False

    def trace_param_shapes(self) -> List[Tuple[str, Tuple[int, ...], bool]]:
        """Return `(param_path, shape, is_bias)` for every parameter traced
        on this node. Only called when `supports_trace` is True.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement trace_param_shapes")

    def trace_inputs(self, inp: NodeInputs) -> List[TraceEntry]:
        """Return one `TraceEntry` per traced parameter for this step's
        `NodeInputs`. Only called when `supports_trace` is True.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement trace_inputs")

    def td_pre_activation(self, inp: NodeInputs) -> Array:
        """Top-down pre-activation $h_t$ feeding `td_act_fn`, used to compute
        $f'(h_t)$ during accumulate-mode trace updates. Only called when
        `supports_trace` is True.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement td_pre_activation")

    @property
    def needs_skip_parents_curr(self) -> bool:
        """Whether `predict` reads `inp.skip_parents_curr`: the combined state of the
        spec's `skip_parents` (top-down outer-skip sources; see `NodeSpec`)."""
        return False

    @property
    def needs_skip_children_curr(self) -> bool:
        """Whether `predict` reads `inp.skip_children_curr`: the combined state of the
        spec's `skip_children` (bottom-up outer-skip sources; see `NodeSpec`)."""
        return False

    @property
    def needs_modulator_curr(self) -> bool:
        """Whether `predict` reads `inp.modulator_curr`: the combined current state of
        the spec's `modulator_parents` (orthogonal DPC modulators)."""
        return False

    @property
    def supports_adaptive_gate(self) -> bool:
        """Whether this node accepts an online `surprise_gate` $g_t \\in [0, 1]$."""
        return False

    # ------------------------------------------------------------------ #
    # Concrete helpers
    # ------------------------------------------------------------------ #

    def check_inputs(self, inp: NodeInputs) -> None:
        """Raise a clear error if the model omitted an input this node
        declared it needs. Pure Python on static structure (is-None
        checks), so it runs at trace time and costs nothing at run time.
        """
        required = {
            "own_prev": self.needs_own_prev,
            "parents_prev": self.needs_parents_prev,
            "parents_curr": self.needs_parents_curr,
            "children_curr": self.needs_children,
            "control_input": self.needs_control_input,
            "skip_parents_curr": self.needs_skip_parents_curr,
            "skip_children_curr": self.needs_skip_children_curr,
            "modulator_curr": self.needs_modulator_curr,
        }
        missing = [f for f, need in required.items() if need and getattr(inp, f) is None]
        if missing:
            raise ValueError(
                f"{type(self).__name__} declared it needs {missing} but the "
                "model did not supply them"
            )
