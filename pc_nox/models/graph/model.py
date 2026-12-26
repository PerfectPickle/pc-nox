"""graph/model.py

`GraphModel`: a mixed predictive-coding network whose structure is a
graph of named nodes (see `config.py`) instead of a fixed chain, e.g.
control -> hidden -> observation. Branches ("tails"), multi-parent
nodes and mixed dense/conv nodes all fall out of the config; there is no
tail-specific code. Two tails never interact because no node lists a node
from another tail as a parent, and a shared parent simply receives the
SUM of its children's error gradients from `jax.grad`. 
Both temporal and static nodes are supported and can coexist in the same graph.
Bidirectionality is supported.

Responsibilities (the split we designed):

  * nodes (`nodes/`)    own weights and compute predictions, nothing else
  * energies            score a node's state against its predictions
  * builders            turn specs into nodes (`builders.py`)
  * THIS class          data flow: gather each node's inputs by name,
                        call the nodes, sum the energies, settle, and
                        differentiate -- plus the `ModelBase` hooks

State layout (the same calling convention the shared runners use):

  states_prev / states_curr : {name: Array} for every UNCLAMPED node
  (A clamped node with `release=True` that is omitted from `observation`
   becomes an INFERRED state: it appears in `states`, is initialised by the
   sweep, and its energy is scored. Without `release` an omitted clamped
   node is dropped, as below.)
  observation (the runners' `y`) : {name: Array} for CLAMPED nodes. A clamped
                              node may be OMITTED (a missing modality): its
                              energy term is dropped but its prediction is
                              still returned in `y_hat` -- this is how a
                              label tail becomes a classifier at test time.
                              Keys that are not clamped nodes are an error.
  control_input             : Array or None, handed to nodes that need it

Extension points (each is one place, on purpose):

  * a new node kind        -> `builders.register_node`
  * a new energy           -> `energies.ENERGY_REGISTRY`; energies that need
                              a per-settle frozen context (Meta-PCN) declare an
                              `init_frozen` hook; `frozen_context` builds it once
                              per settle and `_node_energies` hands it to them
  * weight normalisation   -> `weight_norm.py`, switched on by the config's
                              `weight_norm`; runs via `postprocess_params`
  * eligibility traces     -> `zero_eligibility_state`, `update_eligibility_state`,
                              and `param_grad_traced` iterate over nodes with
                              `supports_trace == True` (both `"readout"` and
                              `"accumulate"` modes, scalar or per-unit vector `alpha`)
  * post-update transforms -> override `postprocess_params` (inherited
                              no-op from `ModelBase`)
"""

import functools
import math
import warnings
from typing import ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from math import prod

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray, PyTree

from pc_nox.core import eligibility, penalties
from pc_nox.core.model_base import ModelBase
from pc_nox.engine import ode_settling

from .builders import build_nodes, combine, get_builder, combine_normed, node_key
from .config import GraphModelConfig, NodeSpec
from .energies import ENERGY_REGISTRY
from .nodes.base import NodeBase, NodeInputs, NodePrediction, WeightEntry
from .nodes.activity_norm import resolve_activity_norm
from .precision import PathPrecision, PrecisionHead, build_precision_heads
from .validation import validate_pairings
from .weight_norm import normalise_weights, tag_in_scope

States = Dict[str, Array]
EligibilityTraces = Dict[str, Dict[str, Array]]
AttentionGains = Mapping[str, Union[Array, float, Mapping[str, Union[Array, float]]]]


def _get_attr_path(obj, path: str):
    """Resolve a dotted attribute/index/key path such as `'op_rec.weight'`,
    `'op_rec.bases.0'`, or `'mod_gain_nets.rec.op_in.weight'` on `obj`."""
    for part in path.split("."):
        if isinstance(obj, Mapping):
            obj = obj[part]
        elif part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

@functools.lru_cache(maxsize=None)
def _children_of(config: GraphModelConfig) -> Dict[str, Tuple[str, ...]]:
    """Cached `config.children()`: ordinary children only (skip edges are excluded on purpose, see there)."""
    return config.children()


def _get(table: Optional[Mapping[str, Array]], name: str, what: str, needed_by: str) -> Array:
    """Look up `name` in `table` with an error that says what is missing."""
    if table is None or name not in table:
        raise KeyError(f"node {needed_by!r} needs {what} of {name!r}, which was not provided")
    return table[name]


def _check_observation(config: GraphModelConfig, observation: Optional[Mapping[str, Array]]) -> None:
    """Reject observation keys that are not clamped nodes (almost always a typo)."""
    if observation is None:
        return
    clamped = {s.name for s in config.clamped}
    unknown = sorted(set(observation) - clamped)
    if unknown:
        raise ValueError(
            f"observation has keys {unknown} that are not clamped nodes; clamped nodes: {sorted(clamped)}"
        )


def select_weights(entries: Sequence[WeightEntry], scope: str, *, native: bool = False) -> List[Array]:
    """Weight tensors whose tag matches `scope` ('all' | 'rec' | 'ff').

    When `native=True`, returns `entry.tensor` when present (e.g., live 4-D conv
    kernels for exact 2-D convolutional orthogonality); otherwise returns the
    2-D `entry.matrix` view.
    """
    if native:
        return [e.tensor if e.tensor is not None else e.matrix for e in entries if tag_in_scope(e.tag, scope)]
    return [e.matrix for e in entries if tag_in_scope(e.tag, scope)]


def _scopes_overlap(a: str, b: str) -> bool:
    return a == "all" or b == "all" or a == b


def _warn_if_regularisers_conflict(config: GraphModelConfig) -> None:
    """Per node: weight decay pulls singular values to 0, the orthogonal
    penalty to 1; with overlapping scopes and decay >= 2 * orthogonal there
    is no stable nonzero equilibrium (see `TpchModel`'s warning)."""
    if not _scopes_overlap(config.weight_decay_scope, config.orthogonal_scope):
        return
    for spec in config.node_specs:
        wd, orth = config.get(spec, "weight_decay"), config.get(spec, "orthogonal_penalty")
        if wd > 0.0 and orth > 0.0 and wd >= 2 * orth:
            warnings.warn(
                f"node {spec.name!r}: weight_decay ({wd}) >= 2 * orthogonal_penalty ({orth}) on "
                f"overlapping scopes ({config.weight_decay_scope!r}, {config.orthogonal_scope!r}); "
                "the weights will tend to collapse toward zero.",
                stacklevel=3,
            )


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #

class GraphModel(eqx.Module, ModelBase):
    """A graph of named predictive-coding nodes.

    Build from a config:

        config = GraphModelConfig(node_specs=(
            NodeSpec("core", "tpch_control", 64),
            NodeSpec("vis", "tpch_hidden", 128, parents=("core",)),
            NodeSpec("aud", "tpch_hidden", 32,  parents=("core",)),
            NodeSpec("vis_obs", "tpch_obs", 4096, parents=("vis",), clamped=True,),
            NodeSpec("aud_obs", "tpch_obs", 16,   parents=("aud",), clamped=True),
        ))
        model = GraphModel(config, key=jax.random.PRNGKey(0))
        states = GraphModel.zero_activities(config)         # {name: zeros}
        y = {"vis_obs": ..., "aud_obs": ...}                # the runners' `y`

    Attributes:
        config: The static, hashable `GraphModelConfig`.
        nodes: name -> built node module, in canonical (level) order.
    """
    model_type: ClassVar[str] = "graph"
    config_cls: ClassVar[type] = GraphModelConfig
    config: GraphModelConfig = eqx.field(static=True)
    nodes: Dict[str, NodeBase]
    precision_heads: Dict[str, Dict[str, PrecisionHead]]

    def __init__(self, config: GraphModelConfig, *, key: PRNGKeyArray):
        if not isinstance(config, GraphModelConfig):
            raise TypeError(f"config must be a GraphModelConfig, got {type(config).__name__}")
        self.config = config
        self.nodes = build_nodes(config, key)
        validate_pairings(config, self.nodes, ENERGY_REGISTRY)   # before anything is traced
        self.precision_heads = build_precision_heads(config, self.nodes, key)
        _warn_if_regularisers_conflict(config)

    # ------------------------------------------------------------------ #
    # Gathering a node's inputs (the model's core job)
    # ------------------------------------------------------------------ #

    def _inputs(
        self,
        spec: NodeSpec,
        node: NodeBase,
        states_prev: States,
        curr: Mapping[str, Array],
        control_input: Optional[Array],
        zero_fill: Optional[str] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
    ) -> NodeInputs:
        """Build the `NodeInputs` a node declared it needs. `curr` holds the
        current values of every node known so far (inferred states plus
        clamped observations). Multi-parent / multi-child inputs are
        combined per the node kind's layout (see `builders.combine`).

        `zero_fill` ("children" | "parents" | None): during an initialisation
        sweep, the neighbours on the side the sweep has not reached yet are
        replaced by zeros of the right shape. Their paths' results are
        discarded (only the sweep direction's prediction is used), so the
        stand-in is harmless; any OTHER missing neighbour is still an error."""
        layout = get_builder(spec.kind).input_layout
        norm = resolve_activity_norm(self.config.get(spec, "activity_norm"))
        mode = self.config.activity_norm_mode

        def gather(field, arrays, field_mode=None):
            stat = norm.stat if (norm is not None and field in node.normed_inputs) else None
            return combine_normed(arrays, layout, stat, field_mode or mode)

        def cur(p):   # same rule parents_curr already uses
            if p in curr: 
                return curr[p]
            if zero_fill == "parents": 
                return jnp.zeros(self.config.spec(p).shape)
            return _get(curr, p, "the current state (or observation)", spec.name)

        fields = {}
        if node.needs_own_prev:
            x = _get(states_prev, spec.name, "its previous state", spec.name)
            fields["own_prev"] = norm.stat(x) if (norm is not None and "own_prev" in node.normed_inputs) else x
        if node.needs_parents_prev:
            fields["parents_prev"] = gather(
                "parents_prev",
                [_get(states_prev, p, "the previous state", spec.name) for p in spec.parents])
        if node.needs_parents_curr:
            fields["parents_curr"] = gather(
                "parents_curr",
                [curr[p] if p in curr else (jnp.zeros(self.config.spec(p).shape) if zero_fill == "parents" else
                 _get(curr, p, "the current state (or observation)", spec.name)) for p in spec.parents])
        if node.needs_children:
            kids = []
            for c in _children_of(self.config)[spec.name]:
                if c in curr:
                    kids.append(curr[c])
                elif zero_fill == "children" or self.config.spec(c).clamped:
                    kids.append(jnp.zeros(self.config.spec(c).shape))
                else:
                    raise KeyError(f"node {spec.name!r} needs the current state of child {c!r}, which was not provided")
            fields["children_curr"] = gather("children_curr", kids)
        if node.needs_control_input:
            fields["control_input"] = control_input
        # Skip inputs are gathered from the spec's own lists, never from `config.children()`, so a skip
        # edge can not leak into `parents_curr` / `children_curr`.
        if node.needs_skip_parents_curr:
            # outer-skip inputs are always normalised per source (see config._NORM_INPUTS)
            fields["skip_parents_curr"] = gather("skip_parents_curr", [cur(p) for p in spec.skip_parents], "per_source")
        if node.needs_skip_children_curr:
            def kid(c):    # a child-side neighbour: the same rules as the `children_curr` loop above
                if c in curr:
                    return curr[c]
                if zero_fill == "children" or self.config.spec(c).clamped:
                    return jnp.zeros(self.config.spec(c).shape)
                raise KeyError(f"node {spec.name!r} needs the current state of skip child {c!r}, which was not provided")
            fields["skip_children_curr"] = gather("skip_children_curr", [kid(c) for c in spec.skip_children], "per_source")
        if node.needs_modulator_curr:
            fields["modulator_curr"] = gather("modulator_curr", [cur(m) for m in spec.modulator_parents])
        if node.supports_adaptive_gate and modulator_gates is not None and spec.name in modulator_gates:
            fields["surprise_gate"] = modulator_gates[spec.name]
        return NodeInputs(**fields)

    # ------------------------------------------------------------------ #
    # Prediction and initialisation
    # ------------------------------------------------------------------ #

    def predict(
        self,
        states_prev: States,
        states_curr: States,
        control_input: Optional[Array] = None,
        observation: Optional[Mapping[str, Array]] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
    ) -> Tuple[Dict[str, NodePrediction], Dict[str, Array]]:
        """Run every node's `predict` once.

        Returns `(predictions, y_hat)`: `predictions` maps EVERY node name
        to its `NodePrediction`; `y_hat` maps each CLAMPED node that makes a
        prediction to its "td" prediction (the runners' `y_hat`; a pure-data
        `InputNode` has none and is absent).
        """
        _check_observation(self.config, observation)
        curr = {**states_curr, **(observation or {})}
        predictions = {
            spec.name: self.nodes[spec.name].predict(
                self._inputs(
                    spec, self.nodes[spec.name], states_prev, curr, control_input,
                    modulator_gates=modulator_gates,
                ))
            for spec in self.config.node_specs
        }
        y_hat = {s.name: predictions[s.name].predictions["td"] for s in self.config.clamped
                 if "td" in predictions[s.name].predictions}        # pure-data nodes (InputNode) predict nothing
        return predictions, y_hat

    def inferred_specs(self, observation: Optional[Mapping[str, Array]] = None) -> Tuple[NodeSpec, ...]:
        """The nodes whose state is inferred in a call with this `observation`,
        in canonical order: every unclamped node, plus every clamped node that
        is `release`d and omitted from `observation`."""
        obs = observation or {}
        return tuple(s for s in self.config.node_specs if (not s.clamped) or (s.release and s.name not in obs))

    def init_activities(
        self,
        states_prev: States,
        control_input: Optional[Array] = None,
        observation: Optional[Mapping[str, Array]] = None,
        direction: Optional[str] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
    ) -> States:
        """Amortised initialisation sweep: each inferred node starts at its own
        prediction in the sweep direction, so settling begins from a good guess.

        direction="td" (default `config.init_direction`): parents before
            children, each node at its "td" prediction.
        direction="bu": children before parents, each node at its "bu"
            prediction. Every inferred node on the path must be
            bidirectional, and its children must be observed or already swept.

        A node with no prediction in the sweep direction (e.g. a released
        data root in a "td" sweep, or a bottom-up aux node in one) starts at
        zero, as the paper initialises missing pixels. Clamped observations
        are used as given.
        """
        direction = direction or self.config.init_direction
        if direction not in ("td", "bu"):
            raise ValueError(f"direction must be 'td' or 'bu', got {direction!r}")
        _check_observation(self.config, observation)
        known: Dict[str, Array] = dict(observation or {})
        states_curr: States = {}
        inferred = self.inferred_specs(observation)
        for spec in (inferred if direction == "td" else tuple(reversed(inferred))):
            node = self.nodes[spec.name]
            if direction not in node.prediction_keys:
                value = jnp.zeros(spec.shape)
            else:
                inp = self._inputs(
                    spec, node, states_prev, known, control_input,
                    zero_fill="children" if direction == "td" else "parents",
                    modulator_gates=modulator_gates,
                )
                value = node.predict(inp).predictions[direction]
            states_curr[spec.name] = value
            known[spec.name] = value
        return states_curr

    # ------------------------------------------------------------------ #
    # Energy
    # ------------------------------------------------------------------ #

    def frozen_context(
        self,
        states_prev: States,
        states_ref: States,
        observation: Optional[Mapping[str, Array]],
        control_input: Optional[Array] = None,
        learning: bool = False,
    ) -> Dict[str, object]:
        """Build, once per settle, the context that strategies with an
        `init_frozen` hook (currently "meta") keep constant while states move.

        Plain English: evaluate every node's predictions at a REFERENCE set of
        states (`states_ref`, normally the initialisation sweep's output
        $z^{(0)}$) and let each such strategy record what it needs from them
        (for Meta-PCN: the frozen predictions $c$ and derivatives
        $\\phi'(h^{(0)})$). Settling then differentiates energies that use
        this fixed context w.r.t. the states only.

        Args:
            states_prev: Previous-step states (for recurrent nodes).
            states_ref: The linearisation point, e.g. `init_activities(...)`.
            observation: Clamped data, as everywhere.
            control_input: External input, as everywhere.
            learning: Build the LEARNING-mode context instead (Meta-PCN: keep
                the predictions live in the weights and drop the coupling
                term; used inside `param_grad`).

        Returns:
            `{node_name: context}` for every node whose energy strategy has an
            `init_frozen` hook; empty if none does (so it is free to call
            for a plain-PC graph).
        """
        hooked = [s for s in self.config.node_specs
                  if ENERGY_REGISTRY[self.config.get(s, "energy")].init_frozen is not None]
        if not hooked:
            return {}
        predictions, _ = self.predict(states_prev, states_ref, control_input, observation)
        return {
            s.name: ENERGY_REGISTRY[self.config.get(s, "energy")].init_frozen(
                self.nodes[s.name], predictions[s.name], learning)
            for s in hooked
        }


    # ------------------------------------------------------------------ #
    # Precision (Pillar 1: heteroscedastic & attentional precision)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_attention_gain(
        attention_gains: Optional[AttentionGains],
        node_name: str,
        path: str,
    ) -> Union[float, Array]:
        """Look up external top-down attentional gain for `(node_name, path)` (default 1.0)."""
        if attention_gains is None or node_name not in attention_gains:
            return 1.0
        entry = attention_gains[node_name]
        if isinstance(entry, Mapping):
            return entry.get(path, 1.0)
        return entry

    def _node_path_weights(
        self,
        spec: NodeSpec,
        curr: Mapping[str, Array],
        modulator_gates: Optional[Mapping[str, Array]] = None,
        attention_gains: Optional[AttentionGains] = None,
    ) -> Dict[str, PathPrecision]:
        """Resolve per-path `PathPrecision(base, rel, log_rel, attn)` for `spec`."""
        td_base: Union[float, Array] = self.config.get(spec, "td_precision")
        node_obj = self.nodes[spec.name]
        if node_obj.supports_adaptive_gate and modulator_gates is not None and spec.name in modulator_gates:
            td_base = td_base * node_obj.effective_td_precision_scale(modulator_gates[spec.name])
        bu_base: Union[float, Array] = self.config.get(spec, "bu_precision")

        rel_td: Union[float, Array] = 1.0
        log_rel_td: Union[float, Array] = 0.0
        rel_bu: Union[float, Array] = 1.0
        log_rel_bu: Union[float, Array] = 0.0

        node_heads = self.precision_heads.get(spec.name)
        if node_heads:
            if spec.precision_parents:
                ctx = jnp.concatenate([
                    jnp.reshape(_get(curr, p, "the current state (or observation)", spec.name), (-1,))
                    for p in spec.precision_parents
                ])
            else:
                ctx = None
            if "td" in node_heads:
                rel_td, log_rel_td = node_heads["td"](ctx)
            if "bu" in node_heads:
                rel_bu, log_rel_bu = node_heads["bu"](ctx)

        attn_td = self._resolve_attention_gain(attention_gains, spec.name, "td")
        attn_bu = self._resolve_attention_gain(attention_gains, spec.name, "bu")
        return {
            "td": PathPrecision(base=td_base, rel=rel_td, log_rel=log_rel_td, attn=attn_td),
            "bu": PathPrecision(base=bu_base, rel=rel_bu, log_rel=log_rel_bu, attn=attn_bu),
        }

    def predict_precisions(
        self,
        states_curr: States,
        observation: Optional[Mapping[str, Array]] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        attention_gains: Optional[AttentionGains] = None,
    ) -> Dict[str, Dict[str, Array]]:
        """Evaluate effective precision arrays (broadcast to each node's state shape)
        for every node and active prediction path.

        Useful for diagnostics, post-settle Laplace curvature (Pillar 3), and
        Active Inference Expected Ambiguity.
        """
        _check_observation(self.config, observation)
        curr = {**states_curr, **(observation or {})}
        out: Dict[str, Dict[str, Array]] = {}
        for spec in self.config.node_specs:
            keys = self.nodes[spec.name].prediction_keys
            if not keys:
                out[spec.name] = {}
                continue
            # If precision_parents includes an omitted clamped node, skip gracefully.
            if any(p not in curr for p in spec.precision_parents):
                out[spec.name] = {}
                continue
            pw = self._node_path_weights(spec, curr, modulator_gates=modulator_gates, attention_gains=attention_gains)
            out[spec.name] = {
                k: jnp.broadcast_to(jnp.asarray(pw[k].effective, dtype=jnp.float32), spec.shape)
                for k in keys
            }
        return out

    def expected_ambiguity(
        self,
        states_curr: States,
        observation: Optional[Mapping[str, Array]] = None,
        *,
        nodes: Optional[Sequence[str]] = None,
        path: str = "td",
        modulator_gates: Optional[Mapping[str, Array]] = None,
        attention_gains: Optional[AttentionGains] = None,
    ) -> Dict[str, Array]:
        r"""Gaussian expected ambiguity (conditional differential entropy) per node:

        $$H[p(o \mid s)] = \frac{1}{2} \sum_{i=1}^{d} \log\!\left(\frac{2\pi e}{\pi_{\text{eff}, i}}\right)$$

        Defaults to every clamped node that makes a prediction on `path`.
        """
        precs = self.predict_precisions(
            states_curr, observation, modulator_gates=modulator_gates, attention_gains=attention_gains,
        )
        target_names = (
            tuple(nodes)
            if nodes is not None
            else tuple(s.name for s in self.config.clamped if path in self.nodes[s.name].prediction_keys)
        )
        const = math.log(2.0 * math.pi * math.e)
        return {
            name: 0.5 * jnp.sum(const - jnp.log(jnp.maximum(precs[name][path], 1e-12)))
            for name in target_names
            if path in precs.get(name, {})
        }

    def _has_lookahead(self) -> bool:
        return any(self.config.get(s, "lookahead_kappa") > 0.0 for s in self.config.node_specs if not s.clamped or s.release)

    def _has_prox_or_kwta(self) -> bool:
        for s in self.config.node_specs:
            if s.clamped and not s.release:
                continue
            if self.config.get(s, "prox_l1") > 0.0:
                return True
            kwta = self.config.get(s, "channel_kwta_ratio")
            if kwta is not None and kwta < 1.0 and len(s.shape) == 3:
                return True
        return False

    def _has_alm(self) -> bool:
        return any(
            self.config.get(s, "alm_alpha") > 0.0
            for s in self.config.node_specs
            if not s.clamped or s.release
        )

    def prospective_states(self, states_prev: States, states_curr: States) -> States:
        r"""Apply Latent Equilibrium prospective lookahead
        $\breve{z}_v = z_v + \kappa_v (z_v - z_{v, \text{prev}})$ to nodes with
        `lookahead_kappa > 0` (Haider et al., 2021; Senn et al., 2024 App. 4).

        No-op (returns `states_curr` unchanged) when every node has
        `lookahead_kappa == 0`.
        """
        if not self._has_lookahead():
            return states_curr
        out: States = {}
        for name, z in states_curr.items():
            kappa = float(self.config.get(self.config.spec(name), "lookahead_kappa"))
            if kappa > 0.0 and name in states_prev:
                out[name] = (1.0 + kappa) * z - kappa * states_prev[name]
            else:
                out[name] = z
        return out

    def _apply_prox_and_kwta(self, states_curr: States) -> States:
        """Apply exact proximal L1 soft-thresholding (`prox_l1`) and/or
        filter-level channel k-WTA (`channel_kwta_ratio`) to inferred states.

        Unlike subgradient `activity_reg(kind='l1')`, proximal soft-thresholding
        produces exact zeros (`z == 0.0`), yielding true zero-gradient soft
        parameter isolation (Safa, 2024; Sarfraz et al., 2023).
        """
        if not self._has_prox_or_kwta():
            return states_curr
        out: States = {}
        for name, z in states_curr.items():
            spec = self.config.spec(name)
            tau = float(self.config.get(spec, "prox_l1"))
            if tau > 0.0:
                z = jnp.sign(z) * jnp.maximum(jnp.asarray(0.0, dtype=z.dtype), jnp.abs(z) - tau)
            kwta = self.config.get(spec, "channel_kwta_ratio")
            if kwta is not None and kwta < 1.0 and z.ndim == 3:
                c = z.shape[0]
                k = max(1, min(c, int(math.floor(float(kwta) * c))))
                if k < c:
                    scores = jnp.sum(jnp.abs(z), axis=(1, 2))
                    top_vals, _ = jax.lax.top_k(scores, k)
                    thresh = top_vals[-1]
                    mask = (scores >= thresh).astype(z.dtype)[:, None, None]
                    z = z * mask
            out[name] = z
        return out

    def zero_alm_duals(self, states_example: Optional[States] = None) -> States:
        """Build zero-initialised Augmented Lagrangian dual multipliers $\\lambda_v$
        for every inferred node with `alm_alpha > 0`."""
        keys = states_example.keys() if states_example is not None else [s.name for s in self.config.unclamped]
        return {
            name: jnp.zeros(self.config.spec(name).shape, dtype=jnp.float32)
            for name in keys
            if self.config.get(self.config.spec(name), "alm_alpha") > 0.0
        }

    def stratified_energies(
        self,
        states_prev: States,
        states_curr: States,
        observation: Optional[Mapping[str, Array]],
        control_input: Optional[Array] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        attention_gains: Optional[AttentionGains] = None,
    ) -> Tuple[Array, Array, Array, Dict[str, Array]]:
        r"""Compute layer-stratified mean prediction-error energies `(e_low, e_mid, e_high, per_node)`
        (Li, Tang & Bogacz, 2025).

        Separates sensory/instance novelty (`e_low`: clamped observed nodes)
        from intermediate (`e_mid`) and top-level semantic/regime novelty
        (`e_high`: level-0 root/control nodes). Each node's pure prediction-error
        energy (excluding weight/activity regularisation) is normalised by its
        state dimensionality so scales remain comparable across heterogeneous widths.
        """
        node_es = self._node_energies(
            states_prev, states_curr, observation, control_input,
            modulator_gates=modulator_gates, attention_gains=attention_gains,
        )
        obs_map = observation or {}
        per_node: Dict[str, Array] = {}
        low_vals: List[Array] = []
        mid_vals: List[Array] = []
        high_vals: List[Array] = []
        for spec, ne in zip(self.config.node_specs, node_es):
            mean_e = ne / float(max(prod(spec.shape), 1))
            per_node[spec.name] = mean_e
            if spec.clamped:
                if spec.name in obs_map:
                    low_vals.append(mean_e)
            elif spec.level == 0:
                high_vals.append(mean_e)
            else:
                mid_vals.append(mean_e)
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        e_low = sum(low_vals) / float(len(low_vals)) if low_vals else zero
        e_mid = sum(mid_vals) / float(len(mid_vals)) if mid_vals else zero
        e_high = sum(high_vals) / float(len(high_vals)) if high_vals else zero
        return e_low, e_mid, e_high, per_node

    def _node_energies(
        self,
        states_prev: States,
        states_curr: States,
        obs: Optional[Mapping[str, Array]], # observation
        control_input: Optional[Array],
        frozen: Optional[Mapping[str, object]] = None,
        highway_matrices: Optional[Mapping[Tuple[str, str], Array]] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        external_priors: Optional[Mapping[str, Tuple[Array, Array]]] = None,
        attention_gains: Optional[AttentionGains] = None,
        alm_duals: Optional[Mapping[str, Array]] = None,
    ) -> List[Array]:
        """Each node's precision-weighted energy, in canonical order. This
        is the ONE place energy strategies are called. `frozen` is the
        per-settle context from `frozen_context`; it is passed to each node's
        strategy (and required by those that declare an `init_frozen` hook)."""
        eff_states = self.prospective_states(states_prev, states_curr)
        predictions, _ = self.predict(states_prev, eff_states, control_input, obs, modulator_gates=modulator_gates)
        curr = {**eff_states, **(obs or {})}
        energies = []

        # --- Highway Error Propagation: output errors of the observed SOURCE nodes ---
        # Only nodes that some checkpoint lists in `highway_from` are sources, and when
        # `highway_alpha == 0` the highway is switched off completely (static check so
        # alpha=0 is bit-for-bit identical to a vanilla PC graph, even under Adam).
        # each element of highway_sources is a src tuple of the form: ("node_name", "pathway")
        use_hep = (self.config.highway_alpha > 0.0) and (highway_matrices is not None)
        obs_map = obs or {}
        if use_hep:
            highway_sources = sorted({src for s in self.config.node_specs for src in s.highway_sources})
            source_errors = {
                (src_name, path): self._highway_source_error(
                    self.config.spec(src_name),
                    obs_map[src_name],
                    predictions[src_name],
                    self._node_path_weights(
                        self.config.spec(src_name), curr,
                        modulator_gates=modulator_gates, attention_gains=attention_gains,
                    ),
                    path,
                )
                for src_name, path in highway_sources if src_name in obs_map and path in predictions[src_name].predictions
            }
        else:
            source_errors = {}

        for spec in self.config.node_specs:
            if spec.clamped and spec.name not in curr:        # unobserved (missing modality): no energy term
                energies.append(jnp.asarray(0.0))
                continue
            strategy = ENERGY_REGISTRY[self.config.get(spec, "energy")]
            weights = self._node_path_weights(
                spec, curr, modulator_gates=modulator_gates, attention_gains=attention_gains,
            )

            node_frozen = None if frozen is None else frozen.get(spec.name)
            if strategy.init_frozen is not None and node_frozen is None:
                raise ValueError(
                    f"node {spec.name!r} uses energy {self.config.get(spec, 'energy')!r}, which needs a frozen "
                    "context: pass `frozen=model.frozen_context(states_prev, states_init, observation, control_input)` "
                    "(settle_scan and the runners already do this)")
            
            # ---------------------------------------------------------------------------
            #    per node in the loop: this node's highway term, a SCALAR.
            #    Implements  z_i^T  V_{L->i}  sg(eps_L), summed over this node's sources.
            # ---------------------------------------------------------------------------
            node_e = strategy.fn(curr[spec.name], predictions[spec.name], node_frozen, weights)
            if use_hep and spec.name in states_curr:          # only inferred nodes have a state to nudge
                hw = jnp.asarray(0.0)
                z = states_curr[spec.name].ravel()
                for src, path in spec.highway_sources:
                    if (src, path) in source_errors:          # observed => has an error
                        # V @ err : matrix-vector product, shape (n_node,). This is the
                        #           "nudge direction" delivered to the node in one hop.
                        # vdot(z, .) : dot product of the state with that nudge -> a scalar.
                        # Taking jax.grad of this scalar w.r.t. z gives exactly  V @ err, so
                        # each inference step moves z by (alpha * V @ eps), i.e. Eq. 8.
                        hw = hw + jnp.vdot(z, highway_matrices[(spec.name, src, path)] @ source_errors[(src, path)].ravel())
                node_e = node_e + self.config.highway_alpha * hw

            # Optional external episodic / memory prior: 0.5 * precision * ||z - target||^2
            if external_priors is not None and spec.name in external_priors and spec.name in eff_states:
                prior_target, prior_prec = external_priors[spec.name]
                node_e = node_e + 0.5 * prior_prec * jnp.sum((eff_states[spec.name] - prior_target) ** 2)

            # Optional Augmented Lagrangian (PC-ALM) linear dual term: <sg(lambda_v), z_v - mu_v^td>
            if alm_duals is not None and spec.name in alm_duals and "td" in predictions[spec.name].predictions:
                lam_v = jax.lax.stop_gradient(alm_duals[spec.name])
                node_e = node_e + jnp.vdot(lam_v, curr[spec.name] - predictions[spec.name].predictions["td"])

            energies.append(node_e)
        return energies


    def _weight_reg_by_node(self) -> Array:
        """Weight decay + orthogonal penalty per node (canonical order),
        using each node's resolved coefficients and the model-wide scopes."""
        cfg = self.config
        terms = []
        for spec in cfg.node_specs:
            entries = list(self.nodes[spec.name].weight_entries())
            for path, head in self.precision_heads.get(spec.name, {}).items():
                entries.extend(head.weight_entries(f"precision_heads.{spec.name}.{path}"))
            l2 = penalties.l2_reg(select_weights(entries, cfg.weight_decay_scope), cfg.get(spec, "weight_decay"))
            orth = penalties.orthogonal_reg(
                select_weights(entries, cfg.orthogonal_scope, native=True), cfg.get(spec, "orthogonal_penalty"))
            terms.append(l2 + orth)
        return jnp.stack(terms)

    def _activity_reg_by_node(self, states_curr: States) -> Array:
        """Activity penalty per node (canonical order); nodes that are not inferred states get 0."""
        cfg = self.config
        terms = []
        for spec in cfg.node_specs:
            if spec.name not in states_curr:                  # clamped (or dropped): not an inferred state
                terms.append(jnp.asarray(0.0))
            else:
                terms.append(penalties.activity_reg(
                    [states_curr[spec.name]], cfg.get(spec, "activity_decay"), cfg.activity_reg_type))
        return jnp.stack(terms)


    def _highway_matrices(self):
        r"""Build the fixed random Highway Error Propagation (HEP) matrices $V_{src \to i}$.

        One matrix per highway edge, i.e. per (checkpoint node, source node,
        source path) triple listed in the specs' `highway_from_td` /
        `highway_from_bu`. Each matrix projects the source's output error
        $\epsilon$ (see `_highway_source_error`) onto the checkpoint's state, so
        the checkpoint's energy gets the term $z_i^\top V\,\mathrm{sg}(\epsilon)$
        (Eq. 7 of the HEP paper).

        The matrices are never trained and never stored. Each is a pure function of
        `config.highway_seed` and the node names, so the same matrices are
        regenerated after a checkpoint reload, and adding or removing other nodes
        does not change an existing edge's matrix. Because they are not model
        leaves, the optimiser, weight decay and `weight_norm` cannot touch them.

        Call once per settle (see `_energy_closures`), not per inference step:
        they are constants while the states settle.

        Returns:
            A dict mapping `(checkpoint_name, source_name, path)` to a matrix `V`,
            where:

            * `checkpoint_name`: the node whose STATE is nudged (the spec that
              lists the source).
            * `source_name`: the clamped, observed node that supplies the error.
            * `path`: "td" or "bu", which of the source's prediction errors is
              used. A source listed under both paths gets two independent matrices.
            * `V` has shape `(n_checkpoint, n_source)`: rows are the checkpoint's
              units, columns are the source's units, with `(C, H, W)` shapes
              flattened to `C*H*W`. `V @ eps.ravel()` is the nudge direction
              delivered to the checkpoint's flattened state.

            Entries are i.i.d. $\mathcal{N}(0, \sigma_v^2)$ with
            $\sigma_v$ = `config.highway_sigma`. The dict is empty if no node lists
            any highway source.
        """
        cfg = self.config
        # One base PRNG key, derived from an integer seed stored in the config.
        # Because the seed lives in the config, the same V is regenerated after a
        # checkpoint reload. V never needs to be saved or trained.
        base = jr.PRNGKey(cfg.highway_seed)

        # Dict comprehension: one matrix for every (checkpoint node, source node) pair.
        #   key   = (checkpoint name, source name), e.g. ("vis", "label_obs")
        #   value = V, a random matrix of shape (n_checkpoint, n_source)
        return {
            (s.name, src, path): cfg.highway_sigma * jr.normal(          # sigma_v * N(0, 1) entries
                # A key unique to this pair, derived from the NAMES (via crc32 in
                # node_key), so adding or removing other nodes never changes this V.
                node_key(base, f"{s.name}<-{src}:{path}"),
                # Rows = number of units in the checkpoint's state.
                # Columns = number of units in the source node's error vector.
                # prod() flattens a shape like (C, H, W) to C*H*W, so conv states work too.
                (prod(s.shape), prod(cfg.spec(src).shape)),
            )
            for s in cfg.node_specs          # every node is a potential checkpoint...
            for src, path in s.highway_sources        # ...for each source, path it lists (empty tuple = none)
        }


    # ---------------------------------------------------------------------------
    #    The output error eps = -dE_src/d(mu_src^path) for ONE source node and ONE
    #    of its prediction paths ("td" or "bu").
    #    This is the paper's eps_L: how the source's loss would change if that
    #    prediction moved, with the sign flipped, so it points "toward the target".
    #    It includes the source's precision weight for that path.
    # ---------------------------------------------------------------------------
    def _highway_source_error(self, spec, state, pred, weights, path):
        r"""Output error of one source node on one prediction path, for a highway.

        Computes the paper's $\epsilon_L = -\partial E_{src} / \partial \mu_{src}^{path}$
        (Eq. 2 of the HEP paper): how the source's own energy would change if its
        prediction on `path` moved, with the sign flipped so the result points toward
        the target. Differentiating the source's own energy, not a second hand-written
        formula, means the highway always uses the same loss the source is trained
        with. The result includes the source's precision weight for `path`.

        The error is returned stop-gradiented, so the highway term is strictly
        one-way: no gradient flows back through it into the source's prediction, and
        so none into the weights (the "sg" in Eq. 7). The local weight update (Eq. 9)
        is therefore unchanged.

        Worked examples (the data is the clamped `state`, written y):
            "pc":  energy = sum_k w_k * 0.5 * ||y - mu_k||^2
                   -> eps = w_path * (y - mu_path). The other paths' terms are
                   constant in `mu`, so they drop out.
            "ce":  energy = w_td * CE(y, softmax(mu_td))
                   -> eps = w_td * (y - softmax(mu_td)).

        Args:
            spec: `NodeSpec` of the SOURCE node (e.g. the label node, or a
                bidirectional data root).
            state: The source's observed data (e.g. the one-hot label). It must be
                an observation: inferred sources are not supported.
            pred: The source's full `NodePrediction`, with every path it returns
                (td and/or bu). Paths other than `path` are held fixed.
            weights: The `{"td": precision, "bu": precision}` dict for the source,
                as built in `_node_energies`.
            path: Which prediction path's error to return, "td" or "bu".

        Returns:
            An array shaped like `pred.predictions[path]`, stop-gradiented.

        Note:
            The "ce" energy never reads the "bu" prediction, so for `path="bu"` the
            gradient is exactly zero and the highway would silently do nothing.
            `validate_pairings` must reject that pairing (and energies that need a
            frozen context, such as "meta", since `None` is passed for it here).
        """
        # Look up whichever energy this source uses ("pc", "ce", ...).
        strat = ENERGY_REGISTRY[self.config.get(spec, "energy")]

        # The source's own energy as a scalar function of ONE path's prediction `mu`:
        # that path is replaced by `mu` and every other path is held fixed, so
        # jax.grad below is the partial derivative with respect to that path only.
        # `state` (the data) is also held fixed.
        def energy_of(mu):
            preds = {**pred.predictions, path: mu}
            return strat.fn(state, NodePrediction(preds, pred.pre_activations), None, weights)

        # stop_gradient freezes eps as a constant, so no gradient flows back through the
        # highway term into the source's prediction (and so into the weights).
        # This is the "sg(eps_L)" of Eq. 7: the highway is strictly one-way.
        return jax.lax.stop_gradient(-jax.grad(energy_of)(pred.predictions[path]))


    def energy_fn(
        self,
        states_prev: States,
        states_curr: States,
        observation: Optional[Mapping[str, Array]],
        control_input: Optional[Array] = None,
        weight_reg_total: Optional[Array] = None,
        return_layerwise: bool = False,
        frozen: Optional[Mapping[str, object]] = None,
        highway_matrices: Optional[Mapping[Tuple[str, str], Array]] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        external_priors: Optional[Mapping[str, Tuple[Array, Array]]] = None,
        attention_gains: Optional[AttentionGains] = None,
        alm_duals: Optional[Mapping[str, Array]] = None,
    ) -> Array:
        """Total free energy: every node's precision-weighted energy, plus
        weight and activity regularisation.

        `frozen`: per-settle context from `frozen_context`; only needed if some
        node's energy has an `init_frozen` hook (Meta-PCN), else leave None.

        `weight_reg_total`: a precomputed weight-regularisation scalar, for
        callers doing repeated inference steps (weights cannot change while
        states settle); `None` recomputes it from `self`.

        `return_layerwise`: if True, an unsummed Array with one entry per
        node in canonical order (matches `layer_labels`), each node's energy
        plus its own regularisation; its sum equals the scalar result. An
        unobserved clamped node contributes 0 to its entry's energy term.
        """
        if highway_matrices is None:
            highway_matrices = self._highway_matrices()
        node_energies = jnp.stack(self._node_energies(
            states_prev, states_curr, observation, control_input, frozen, highway_matrices,
            modulator_gates=modulator_gates, external_priors=external_priors,
            attention_gains=attention_gains, alm_duals=alm_duals,
        ))
        activity = self._activity_reg_by_node(states_curr)
        if return_layerwise:
            return node_energies + self._weight_reg_by_node() + activity
        if weight_reg_total is None:
            weight_reg_total = jnp.sum(self._weight_reg_by_node())
        return jnp.sum(node_energies) + weight_reg_total + jnp.sum(activity)

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    def _energy_closures(
        self, states_prev, observation, control_input, frozen=None,
        modulator_gates=None, external_priors=None, attention_gains=None,
        alm_duals=None,
    ):
        """(energy(s), layerwise_energy(s)) closed over one trajectory, with
        the weight regularisation computed once and frozen, and the per-settle
        `frozen` context (if any) closed over so it is constant while the
        states move."""
        weight_reg_total = jnp.sum(self._weight_reg_by_node())
        highway_matrices = self._highway_matrices()
        energy = lambda s, lam=alm_duals: self.energy_fn(
            states_prev, s, observation, control_input, weight_reg_total=weight_reg_total,
            frozen=frozen, highway_matrices=highway_matrices, modulator_gates=modulator_gates,
            external_priors=external_priors, attention_gains=attention_gains, alm_duals=lam)
        layerwise = lambda s, lam=alm_duals: self.energy_fn(
            states_prev, s, observation, control_input, return_layerwise=True,
            frozen=frozen, highway_matrices=highway_matrices, modulator_gates=modulator_gates,
            external_priors=external_priors, attention_gains=attention_gains, alm_duals=lam)
        return energy, layerwise

    def make_activity_step(
        self,
        activity_optim: optax.GradientTransformation,
        states_prev: States,
        observation: Mapping[str, Array],
        control_input: Optional[Array] = None,
        frozen: Optional[Mapping[str, object]] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        external_priors: Optional[Mapping[str, Tuple[Array, Array]]] = None,
        attention_gains: Optional[AttentionGains] = None,
    ):
        """A scan body running ONE inference update. carry:
        `(states_curr, activity_opt_state)`; output: `states_curr`."""
        energy, _ = self._energy_closures(
            states_prev, observation, control_input, frozen,
            modulator_gates=modulator_gates, external_priors=external_priors,
            attention_gains=attention_gains,
        )

        def activity_step(carry, _):
            states_curr, opt_state = carry
            grads = jax.grad(energy)(states_curr)
            updates, opt_state = activity_optim.update(grads, opt_state, states_curr)
            states_curr = optax.apply_updates(states_curr, updates)
            states_curr = self._apply_prox_and_kwta(states_curr)
            return (states_curr, opt_state), states_curr

        return activity_step

    def _warn_missing_adaptive_gates(
        self,
        observation: Optional[Mapping[str, Array]],
        modulator_gates: Optional[Mapping[str, Array]],
        *,
        stacklevel: int = 3,
    ) -> None:
        """Warn at trace/call time if an adaptive `DpcModulatorNode` settles on
        observed data without `modulator_gates` (which would leave it locked at
        `alpha_min`). Open-loop rollouts (`observation is None`) legitimately use
        `gate=0` and do not warn."""
        if observation is None or len(observation) == 0:
            return
        adaptive_nodes = [
            s.name for s in self.config.node_specs
            if self.nodes[s.name].supports_adaptive_gate
        ]
        if not adaptive_nodes:
            return
        if modulator_gates is None:
            missing = adaptive_nodes
        else:
            missing = [n for n in adaptive_nodes if n not in modulator_gates]
        if missing:
            warnings.warn(
                f"Adaptive DpcModulatorNode(s) {missing} received no `modulator_gates` "
                f"during observed settling and will stay locked at `alpha_min` (gate=0). "
                f"Use `pc_nox.models.graph.adaptive_dpc` runners "
                f"(`make_train_run_adaptive`, `make_train_run_traced_adaptive`, "
                f"`make_eval_run_adaptive`, or `compute_surprise_gates`), pass "
                f"`modulator_gates={{name: gate}}` explicitly, or switch to "
                f"`dynamics_mode='sticky'`.",
                UserWarning,
                stacklevel=stacklevel,
            )

    def settle_scan(
        self,
        activity_optim: optax.GradientTransformation,
        states_prev: States,
        observation: Mapping[str, Array],
        control_input: Optional[Array] = None,
        n_steps: int = 20,
        return_layerwise: bool = False,
        init_direction: Optional[str] = None,
        states_init: Optional[States] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        external_priors: Optional[Mapping[str, Tuple[Array, Array]]] = None,
        attention_gains: Optional[AttentionGains] = None,
        alm_duals_init: Optional[States] = None,
        return_alm_duals: bool = False,
    ):
        """Feedforward init, then `n_steps` of optax-driven relaxation as one
        `jax.lax.scan`. With `return_layerwise`, also returns the
        `(n_steps, n_nodes)` layerwise energy trace.

        When any node enables `alm_alpha > 0` (Augmented Lagrangian Predictive
        Coding, Seely & Gould 2026), interleaves primal state descent with
        (optionally damped) dual ascent $\\lambda_v \\leftarrow (1-\\gamma_\\lambda)\\lambda_v
        + \\alpha_v r_v$ across steps `0..n_steps-2` followed by a final primal
        step. Pass `return_alm_duals=True` to receive settled duals for exact
        KKT `param_grad(..., alm_duals=duals)` or temporal warm-starting."""
        self._warn_missing_adaptive_gates(observation, modulator_gates, stacklevel=3)
        states_curr0 = states_init if states_init is not None else self.init_activities(
            states_prev, control_input, observation, init_direction, modulator_gates=modulator_gates)
        frozen = self.frozen_context(states_prev, states_curr0, observation, control_input)
        opt_state0 = activity_optim.init(states_curr0)

        use_alm = self._has_alm() or (alm_duals_init is not None)
        if not use_alm:
            step = self.make_activity_step(
                activity_optim, states_prev, observation, control_input, frozen,
                modulator_gates=modulator_gates, external_priors=external_priors,
                attention_gains=attention_gains,
            )
            (states_curr, _), states_hist = jax.lax.scan(step, (states_curr0, opt_state0), xs=None, length=n_steps)
            alm_duals_final: States = {}
        else:
            duals0 = alm_duals_init if alm_duals_init is not None else self.zero_alm_duals(states_curr0)
            energy_lam, _ = self._energy_closures(
                states_prev, observation, control_input, frozen,
                modulator_gates=modulator_gates, external_priors=external_priors,
                attention_gains=attention_gains,
            )
            alm_alphas = {
                name: float(self.config.get(self.config.spec(name), "alm_alpha"))
                for name in duals0
            }
            alm_decays = {
                name: float(self.config.get(self.config.spec(name), "alm_decay"))
                for name in duals0
            }

            def alm_step(carry, step_idx):
                states_curr, opt_state, duals = carry
                grads = jax.grad(lambda s: energy_lam(s, duals))(states_curr)
                updates, opt_state = activity_optim.update(grads, opt_state, states_curr)
                states_curr = optax.apply_updates(states_curr, updates)
                states_curr = self._apply_prox_and_kwta(states_curr)

                eff_s = self.prospective_states(states_prev, states_curr)
                preds, _ = self.predict(
                    states_prev, eff_s, control_input, observation, modulator_gates=modulator_gates,
                )
                do_dual = step_idx < (n_steps - 1)
                new_duals = {}
                for name, lam in duals.items():
                    if "td" in preds[name].predictions and alm_alphas[name] > 0.0:
                        resid = eff_s[name] - preds[name].predictions["td"]
                        cand = (1.0 - alm_decays[name]) * lam + alm_alphas[name] * resid
                        new_duals[name] = jnp.where(do_dual, cand, lam)
                    else:
                        new_duals[name] = lam
                return (states_curr, opt_state, new_duals), states_curr

            (states_curr, _, alm_duals_final), states_hist = jax.lax.scan(
                alm_step, (states_curr0, opt_state0, duals0), xs=jnp.arange(n_steps),
            )

        if not return_layerwise and not return_alm_duals:
            return states_curr
        if return_layerwise:
            _, layerwise = self._energy_closures(
                states_prev, observation, control_input, frozen,
                modulator_gates=modulator_gates, external_priors=external_priors,
                attention_gains=attention_gains,
                alm_duals=(alm_duals_final if use_alm else None),
            )
            lw = jax.vmap(layerwise)(states_hist)
            if return_alm_duals:
                return states_curr, lw, alm_duals_final
            return states_curr, lw
        return states_curr, alm_duals_final

    def make_vector_field(
        self,
        states_prev: States,
        observation: Mapping[str, Array],
        control_input: Optional[Array] = None,
        frozen: Optional[Mapping[str, object]] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        attention_gains: Optional[AttentionGains] = None,
    ):
        """The ODE vector field `ds/dt = -dE/ds` for one trajectory."""
        energy, _ = self._energy_closures(
            states_prev, observation, control_input, frozen,
            modulator_gates=modulator_gates, attention_gains=attention_gains,
        )

        def vector_field(t, states_curr, args):
            return jax.tree_util.tree_map(jnp.negative, jax.grad(energy)(states_curr))

        return vector_field

    def make_steady_state_event(
        self,
        states_prev: States,
        observation: Mapping[str, Array],
        control_input: Optional[Array] = None,
        tol: Optional[float] = 1e-3,
        criterion: str = "rms",
        rtol: Optional[float] = None,
        atol: Optional[float] = None,
        frozen: Optional[Mapping[str, object]] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        attention_gains: Optional[AttentionGains] = None,
    ) -> diffrax.Event:
        """Adapter over `ode_settling.make_steady_state_event`."""
        vector_field = self.make_vector_field(
            states_prev, observation, control_input, frozen,
            modulator_gates=modulator_gates, attention_gains=attention_gains,
        )
        energy, _ = self._energy_closures(
            states_prev, observation, control_input, frozen,
            modulator_gates=modulator_gates, attention_gains=attention_gains,
        )
        return ode_settling.make_steady_state_event(
            vector_field, tol=tol, criterion=criterion, rtol=rtol, atol=atol, energy_fn=energy)

    def settle_diffrax(
        self,
        states_prev: States,
        observation: Mapping[str, Array],
        control_input: Optional[Array] = None,
        max_t1: float = 20.0,
        dt0: Optional[float] = None,
        n_save: int = 20,
        solver: Optional[diffrax.AbstractSolver] = None,
        stepsize_controller: Optional[diffrax.AbstractStepSizeController] = None,
        steady_state_tol: Optional[float] = 1e-3,
        steady_state_criterion: str = "rms",
        steady_state_rtol: Optional[float] = None,
        steady_state_atol: Optional[float] = None,
        return_layerwise: bool = False,
        init_direction: Optional[str] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        attention_gains: Optional[AttentionGains] = None,
    ) -> Union[States, Tuple[States, Array, Array]]:
        """Adapter over `ode_settling.settle_diffrax` (see its docstring for
        modes and returns)."""
        self._warn_missing_adaptive_gates(observation, modulator_gates, stacklevel=3)
        states_init = self.init_activities(
            states_prev, control_input, observation, init_direction, modulator_gates=modulator_gates
        )
        frozen = self.frozen_context(states_prev, states_init, observation, control_input)   # Meta-PCN etc.; {} otherwise
        energy, layerwise = self._energy_closures(
            states_prev, observation, control_input, frozen,
            modulator_gates=modulator_gates, attention_gains=attention_gains,
        )
        return ode_settling.settle_diffrax(
            self.make_vector_field(
                states_prev, observation, control_input, frozen,
                modulator_gates=modulator_gates, attention_gains=attention_gains,
            ),
            states_init,
            energy_fn=energy, layerwise_energy_fn=layerwise,
            max_t1=max_t1, dt0=dt0, n_save=n_save, solver=solver, stepsize_controller=stepsize_controller,
            steady_state_tol=steady_state_tol, steady_state_criterion=steady_state_criterion,
            steady_state_rtol=steady_state_rtol, steady_state_atol=steady_state_atol,
            return_layerwise=return_layerwise,
        )

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #

    def param_grad(
        self,
        states_prev: States,
        states_curr: States,
        observation: Mapping[str, Array],
        control_input: Optional[Array] = None,
        states_init: Optional[States] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        attention_gains: Optional[AttentionGains] = None,
        alm_duals: Optional[Mapping[str, Array]] = None,
    ) -> PyTree:
        """dE/d(weights) at the settled states. `eqx.filter_grad` ignores
        the static, non-array node metadata.

        `states_init`: the initialisation states $z^{(0)}$ that settling started
        from. Only needed when some node's energy has a frozen context
        (Meta-PCN): its learning rule is plain PC against the frozen forward
        pass, $\\tfrac12\\lVert z^{(T)} - f(z^{(0)};\\theta)\\rVert^2$ (paper Eq. 27),
        so the context is rebuilt INSIDE the differentiated function, in
        learning mode, letting the weight gradient flow through the frozen
        prediction $c(\\theta)$."""
        def energy_of_weights(m):
            frozen = None
            if states_init is not None:
                frozen = m.frozen_context(states_prev, states_init, observation, control_input, learning=True)
            return m.energy_fn(
                states_prev, states_curr, observation, control_input,
                frozen=frozen, modulator_gates=modulator_gates, attention_gains=attention_gains,
                alm_duals=alm_duals,
            )
        return eqx.filter_grad(energy_of_weights)(self)

    def update_params(self, grads: PyTree, optim: optax.GradientTransformation, opt_state: optax.OptState):
        """Optax-driven weight update; `opt_state` is carried by the caller."""
        updates, opt_state = optim.update(grads, opt_state, self)
        return eqx.apply_updates(self, updates).postprocess_params(), opt_state

    # ------------------------------------------------------------------ #
    # Eligibility traces (tPC-E)
    # ------------------------------------------------------------------ #

    def _validate_traceable(self) -> None:
        r"""Verify that this graph's config and nodes are valid for tPC-E
        eligibility-traced learning.

        Checks:
          * Every leaky (`supports_trace`) node uses squared-error `"pc"`
            energy, so $-\partial E_{\text{td}}/\partial \hat{z}_t =
            w_{\text{td}}(z_t - \hat{z}_t)$.
          * No node uses a frozen-context energy (`init_frozen is not None`,
            such as `"meta"` / `"meta_ce"`), which is incompatible with
            live-settled eligibility-trace weight updates.
          * Per-unit vector `alpha` uses `trace_mode="accumulate"`.

        Raises:
            ValueError: If any incompatibility is found.
        """
        errs: List[str] = []
        for spec in self.config.node_specs:
            node = self.nodes[spec.name]
            energy_name = self.config.get(spec, "energy")
            strategy = ENERGY_REGISTRY[energy_name]
            if strategy.init_frozen is not None:
                errs.append(
                    f"node {spec.name!r} uses energy {energy_name!r} (requires a frozen context), "
                    "which is incompatible with eligibility-traced training"
                )
            if node.supports_trace:
                if energy_name not in ("pc", "heteroscedastic_pc"):
                    errs.append(
                        f"leaky node {spec.name!r} uses energy {energy_name!r}, but eligibility "
                        "traces require squared-error 'pc' or 'heteroscedastic_pc' energy on leaky nodes"
                    )
                if eligibility.is_vector_alpha(spec.alpha) and self.config.trace_mode != "accumulate":
                    errs.append(
                        f"leaky node {spec.name!r} has per-unit vector alpha, which requires "
                        f"trace_mode='accumulate', got {self.config.trace_mode!r}"
                    )
        if errs:
            raise ValueError("graph is incompatible with eligibility traces:\n  - " + "\n  - ".join(errs))

    def _check_eligibility_state(self, eligibility_state: EligibilityTraces) -> None:
        """Validate static dict keys of `eligibility_state` against traceable nodes."""
        expected_nodes = {spec.name for spec in self.config.node_specs if self.nodes[spec.name].supports_trace}
        got_nodes = set(eligibility_state.keys())
        if got_nodes != expected_nodes:
            raise ValueError(
                f"eligibility_state keys {sorted(got_nodes)} do not match traceable nodes "
                f"{sorted(expected_nodes)}; build one with model.zero_eligibility_state()"
            )
        for name in expected_nodes:
            expected_params = {p for p, _, _ in self.nodes[name].trace_param_shapes()}
            got_params = set(eligibility_state[name].keys())
            if got_params != expected_params:
                raise ValueError(
                    f"eligibility_state[{name!r}] keys {sorted(got_params)} do not match "
                    f"traced parameters {sorted(expected_params)}"
                )

    def zero_eligibility_state(self, control_input_example: Optional[Array] = None) -> EligibilityTraces:
        """Build a zero-initialised eligibility trace dict for every leaky
        (`supports_trace`) node in this graph.

        Trace shapes depend on `self.config.trace_mode`:
          * `"accumulate"`: matrix-shaped `(out_dim, in_dim)` for weights and
            `(out_dim,)` for biases (supports both scalar and per-unit vector `alpha`).
          * `"readout"`: vector-shaped `(in_dim,)` for weights and scalar `()`
            for biases (scalar `alpha` only).

        Non-leaky nodes are omitted; if no node is leaky, returns `{}`.

        Args:
            control_input_example: Optional example control input array (accepted
                for API parity with `TpchModel`; validated against `config.input_size`
                if provided, not required since `GraphModel` already knows weight shapes).

        Returns:
            `{node_name: {param_path: zeros}}` for every traceable node.
        """
        self._validate_traceable()
        if control_input_example is not None and self.config.input_size > 0:
            if control_input_example.shape != (self.config.input_size,):
                raise ValueError(
                    f"control_input_example shape {control_input_example.shape} != ({self.config.input_size},)"
                )

        accumulate = self.config.trace_mode == "accumulate"
        traces: EligibilityTraces = {}
        for spec in self.config.node_specs:
            node = self.nodes[spec.name]
            if not node.supports_trace:
                continue
            node_traces: Dict[str, Array] = {}
            for param_name, shape, is_bias in node.trace_param_shapes():
                if accumulate:
                    node_traces[param_name] = jnp.zeros(shape)
                elif is_bias:
                    node_traces[param_name] = jnp.asarray(0.0)
                else:
                    node_traces[param_name] = jnp.zeros((shape[1],))
            traces[spec.name] = node_traces
        return traces

    def update_eligibility_state(
        self,
        eligibility_state: EligibilityTraces,
        states_prev: States,
        states_curr: States,
        control_input: Optional[Array] = None,
        observation: Optional[Mapping[str, Array]] = None,
    ) -> EligibilityTraces:
        """Advance every traceable node's eligibility traces by one time step.

        Call AFTER settling the current frame so `states_curr` holds the settled
        states needed for `op_parents_curr` traces.

        Args:
            eligibility_state: Previous step's trace dict (from
                `zero_eligibility_state` or the previous `update_eligibility_state`).
            states_prev: Unclamped node states at $t-1$.
            states_curr: Settled unclamped node states at $t$.
            control_input: Optional external control input $x_t$.
            observation: Optional clamped observations at $t$ (threaded by
                `graph/runners.py`; optional for compatibility with
                `runners_temporal.py`).

        Returns:
            Updated `EligibilityTraces` pytree with the same structure and shapes.
        """
        self._validate_traceable()
        self._check_eligibility_state(eligibility_state)
        _check_observation(self.config, observation)

        accumulate = self.config.trace_mode == "accumulate"
        curr = {**states_curr, **(observation or {})}
        updated: EligibilityTraces = {}

        for spec in self.config.node_specs:
            node = self.nodes[spec.name]
            if not node.supports_trace:
                continue
            inp = self._inputs(spec, node, states_prev, curr, control_input, zero_fill="children")
            prev_node_traces = eligibility_state[spec.name]
            new_node_traces: Dict[str, Array] = {}

            if accumulate:
                pre_td = node.td_pre_activation(inp)
                deriv = eligibility.elementwise_deriv(node.td_act_fn, pre_td)
                for entry in node.trace_inputs(inp):
                    prev_tr = prev_node_traces[entry.name]
                    if entry.is_bias:
                        new_node_traces[entry.name] = eligibility.bias_trace_update(prev_tr, deriv, node.alpha)
                    else:
                        new_node_traces[entry.name] = eligibility.matrix_trace_update(
                            prev_tr, deriv, entry.input, node.alpha
                        )
            else:
                for entry in node.trace_inputs(inp):
                    prev_tr = prev_node_traces[entry.name]
                    if entry.is_bias:
                        new_node_traces[entry.name] = eligibility.trace_update(
                            prev_tr, jnp.asarray(1.0, dtype=prev_tr.dtype), node.alpha
                        )
                    else:
                        new_node_traces[entry.name] = eligibility.trace_update(
                            prev_tr, entry.input, node.alpha
                        )

            updated[spec.name] = new_node_traces
        return updated

    def param_grad_traced(
        self,
        eligibility_state: EligibilityTraces,
        states_prev: States,
        states_curr: States,
        observation: Optional[Mapping[str, Array]],
        control_input: Optional[Array] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        attention_gains: Optional[AttentionGains] = None,
        alm_duals: Optional[Mapping[str, Array]] = None,
    ) -> PyTree:
        r"""Weight gradient using eligibility traces for every leaky (`supports_trace`)
        node's top-down parameters, in the same descent sign convention as `param_grad`.

        Every non-leaky parameter -- including non-leaky hidden/observation/static
        nodes, bottom-up weights (`op_bu`), and outer skip ops (`op_skip_*`) --
        keeps its exact `param_grad` correlation gradient unmodified. Weight
        regularisation gradients (`weight_decay`, `orthogonal_penalty`) are added
        exact via autodiff on top for all nodes.

        Reduces to `param_grad` identically when no node is leaky, and (in both
        `"readout"` and `"accumulate"` modes, including for per-unit vector
        $\alpha_i = 1$) when every leaky unit has $\alpha = 1$.

        Args:
            eligibility_state: Current step's updated eligibility traces (after
                `update_eligibility_state` on this frame's settled states).
            states_prev: Unclamped node states at $t-1$.
            states_curr: Settled unclamped node states at $t$.
            observation: Clamped observations at $t$.
            control_input: Optional external control input $x_t$.

        Returns:
            Gradient pytree matching `self` (same structure as `param_grad`).
        """
        self._validate_traceable()
        self._check_eligibility_state(eligibility_state)

        accumulate = self.config.trace_mode == "accumulate"

        # 1. Exact regularisation-only gradient (depends only on weights).
        reg_grad = eqx.filter_grad(lambda m: jnp.sum(m._weight_reg_by_node()))(self)

        # 2. Exact instantaneous correlation gradient for every parameter (with
        # weight regularisation zeroed out so it isn't double-counted).
        correlation_grad = eqx.filter_grad(
            lambda m: m.energy_fn(
                states_prev, states_curr, observation, control_input,
                weight_reg_total=jnp.asarray(0.0),
                modulator_gates=modulator_gates,
                attention_gains=attention_gains,
                alm_duals=alm_duals,
            )
        )(self)

        eff_states = self.prospective_states(states_prev, states_curr)
        predictions, _ = self.predict(
            states_prev, eff_states, control_input, observation, modulator_gates=modulator_gates
        )
        curr = {**eff_states, **(observation or {})}

        where_fns = []
        replacements = []

        for spec in self.config.node_specs:
            node = self.nodes[spec.name]
            if not node.supports_trace:
                continue

            path_w = self._node_path_weights(
                spec, curr, modulator_gates=modulator_gates, attention_gains=attention_gains,
            )
            td_prec = path_w["td"].effective
            pred_td = predictions[spec.name].predictions["td"]
            eps = td_prec * (eff_states[spec.name] - pred_td)
            if alm_duals is not None and spec.name in alm_duals:
                eps = eps + jax.lax.stop_gradient(alm_duals[spec.name])

            if accumulate:
                grad_factor = eps
                weight_grad_fn = eligibility.traced_weight_grad_from_matrix
            else:
                pre_td = predictions[spec.name].pre_activations["td"]
                grad_factor = eligibility.elementwise_deriv(node.td_act_fn, pre_td) * eps
                weight_grad_fn = eligibility.traced_weight_grad

            node_traces = eligibility_state[spec.name]
            for param_name, _, is_bias in node.trace_param_shapes():
                trace = node_traces[param_name]
                if is_bias:
                    traced_g = -eligibility.traced_bias_grad(grad_factor, trace)
                else:
                    traced_g = -weight_grad_fn(grad_factor, trace)
                where_fns.append(lambda g, n=spec.name, p=param_name: _get_attr_path(g.nodes[n], p))
                replacements.append(traced_g)

        if where_fns:
            combined_where = lambda g: tuple(fn(g) for fn in where_fns)
            correlation_grad = eqx.tree_at(combined_where, correlation_grad, replace=tuple(replacements))

        return jax.tree_util.tree_map(lambda a, b: a + b, correlation_grad, reg_grad)

    def postprocess_params(self) -> "GraphModel":
        """Hook run after every optimiser update (see `ModelBase`).

        Applies the configured weight normalisation for every opted-in node
        (see `weight_norm.py`):
          * `"variance"`: Meta-PCN's $W \\leftarrow W / ((\\sqrt m + \\sqrt n)\\sigma_w)$.
          * `"spectral_clip"`: one-sided upper bound on the spectral norm
            (true 2-D FFT spectral norm for 4-D conv kernels, matrix spectral
            norm for 2-D weights) leaving contractive weights untouched.
        A no-op (returns `self`) when nothing opts in.
        """
        return normalise_weights(self)

    # ------------------------------------------------------------------ #
    # ModelBase hooks (saving / loading / labelling)
    # ------------------------------------------------------------------ #

    @classmethod
    def from_config(cls, config: GraphModelConfig, *, key) -> "GraphModel":
        return cls(config, key=key)

    @classmethod
    def zero_activities(cls, config: GraphModelConfig) -> States:
        """Activities skeleton: zeros for every inferred (unclamped) node."""
        return {s.name: jnp.zeros(s.shape) for s in config.unclamped}

    @classmethod
    def layer_labels(cls, config: GraphModelConfig) -> List[str]:
        """One label per node, in the order of `energy_fn(..., return_layerwise=True)`."""
        return list(config.names)
