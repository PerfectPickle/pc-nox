r"""graph/nodes/tpch.py

`NodeBase` versions of Tpch layers. Keeps the weight names (`op_rec`,
`op_parents_prev`, ...) identical to TpchModel so weights can be copied between a
`TpchModel` and a `GraphModel` for equivalence testing.

All three expect FLAT (1-D) inputs, so they are registered with
`input_layout="flat"` (see `builders.py`).

All three support activity normalisation (the affine part; the model applies the statistic) and outer skip
connections (see `nodes/skip.py`). Control and Hidden also support the bottom-up pathway, and so bottom-up skips.

SKIPS. A skip is added to the prediction AFTER the activation and, for a leaky node, AFTER the leaky mix, so it keeps
unit gain whatever `alpha` is:

    td:  pred = (1 - alpha) * z_{t-1} + alpha * f(pre) + skip(skip_parents_curr)
    bu:  pred = g(W_bu @ children)                     + skip(skip_children_curr)

The skip source is read at the CURRENT time step (`skip_*_curr`), never from t-1, so a skip adds no recurrence. Skip
sources arrive flattened (these nodes use the "flat" layout), so `skip_shape_*` is always 1-D. The control node is a
root, so a top-down skip into it can only come from another root. The observation node has a top-down skip only (a
skip into its linear readout; its pre-activation is the prediction, skip included).

Eligibility traces: `TpchControlNode` and `TpchHiddenNode` with `alpha` set
(either a scalar float or a fixed per-unit tuple $\boldsymbol{\alpha}$) report
`supports_trace = True` and implement `trace_param_shapes`, `trace_inputs`,
and `td_pre_activation` so `GraphModel` can run tPC-E eligibility-traced
learning in both `"readout"` (scalar `alpha`) and `"accumulate"` (scalar or
per-unit vector `alpha`) modes.
"""

from typing import List, Tuple, Callable, Optional, Dict, Sequence, Union
from jaxtyping import Array, PRNGKeyArray
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from pc_nox.core.eligibility import AlphaLike, AlphaSpec, canonicalise_alpha, leaky_predict
from .base import NodeBase, NodeInputs, NodePrediction, TraceEntry, WeightEntry
from .activity_norm import apply_affine, make_activity_norms
from .modulation import (
    HyperNet,
    ModulatedLinear,
    MOD_MODES,
    default_mod_norm,
    validate_mod_norm,
)
from .skip import make_skip_op, apply_skip


def _canonicalise_mod_channels(
    mod_channels: Optional[Sequence[str]],
    allowed: Tuple[str, ...],
) -> Tuple[str, ...]:
    """Validate and canonicalise `mod_channels` to a deduplicated tuple."""
    if mod_channels is None:
        return ("rec",)
    if isinstance(mod_channels, str):
        chans = (mod_channels,)
    else:
        chans = tuple(mod_channels)
    if not chans:
        raise ValueError("mod_channels must not be empty when modulation is enabled")
    unknown = [c for c in chans if c not in allowed]
    if unknown:
        raise ValueError(f"unknown mod_channels {unknown}; allowed: {allowed}")
    return tuple(dict.fromkeys(chans))


def _resolve_mod_config(
    *,
    num_bases: int,
    mod_mode: str,
    mod_rank: int,
    mod_channels: Optional[Sequence[str]],
    mod_source: Optional[str],
    mod_norm: Optional[str],
    allowed_channels: Tuple[str, ...],
    allowed_sources: Tuple[str, ...],
    default_source: str,
    force_enable: bool = False,
) -> Tuple[bool, str, Tuple[str, ...], Optional[str], Optional[str]]:
    """Resolve and validate modulation settings for a temporal node.

    Returns `(is_modulated, mod_mode, channels, source, norm)`.
    When `num_bases == 1`, `mod_mode == "basis"`, `mod_source is None`, and
    `force_enable` is False, returns `(False, "basis", (), None, None)` so the
    node stays bit-for-bit identical to a plain unmodulated `Tpch*Node`.
    """
    if isinstance(num_bases, bool) or not isinstance(num_bases, int) or num_bases < 1:
        raise ValueError(f"num_bases must be an int >= 1, got {num_bases!r}")
    if mod_mode not in MOD_MODES:
        raise ValueError(f"mod_mode must be one of {MOD_MODES}, got {mod_mode!r}")

    enabled = force_enable or (num_bases > 1) or (mod_mode != "basis") or (mod_source is not None)
    if not enabled:
        return False, "basis", (), None, None

    channels = _canonicalise_mod_channels(mod_channels, allowed_channels)
    source = default_source if mod_source is None else mod_source
    if source not in allowed_sources:
        raise ValueError(f"mod_source={source!r} must be one of {allowed_sources}")
    norm = default_mod_norm(mod_mode) if mod_norm is None else mod_norm
    validate_mod_norm(mod_mode, norm)
    if mod_mode == "low_rank" and (isinstance(mod_rank, bool) or not isinstance(mod_rank, int) or mod_rank < 1):
        raise ValueError(f"mod_rank must be an int >= 1, got {mod_rank!r}")
    return True, mod_mode, channels, source, norm


class TpchControlNode(NodeBase):
    """Top node: driven by the external control input and its own previous
    state. `s_hat_t = f(op_rec s_{t-1} + op_in x_t)` (optionally leaky and/or
    DPC-modulated with K learnable transition bases, low-rank bases, or gains)."""
    activity_norms: Dict[str, eqx.Module]          # activity normalisation targets (e.g. 'parents_curr') and Modules

    op_rec: Union[eqx.nn.Linear, ModulatedLinear]  # recurrent weight (from self at t-1)
    op_in: Optional[Union[eqx.nn.Linear, ModulatedLinear]] = None  # optional control input
    op_bu: eqx.nn.Linear = None # optional bidirectional bottom up weight
    op_skip_td: Optional[eqx.Module] = None
    op_skip_bu: Optional[eqx.Module] = None
    mod_net: Optional[HyperNet] = None
    mod_gain_nets: Optional[Dict[str, HyperNet]] = None

    # static=True excludes this variable from the pytree, i.e. it's python metadata, not a leaf, and will be ignored during JAX autodifferentiation
    has_input: bool = eqx.field(static=True, default=False)
    td_act_fn: Callable = eqx.field(static=True, default=jnp.tanh) # not truly td because of rec self->self weight
    bu_act_fn: Callable = eqx.field(static=True, default=jnp.tanh)
    own_size: int = eqx.field(static=True, default=1)
    
    bidirectional: bool = eqx.field(static=True, default=False)
    has_skip_td: bool = eqx.field(static=True, default=False) # whether this node receives outer (i.e. external to act_fn) skip connection input in the top-down pathway
    has_skip_bu: bool = eqx.field(static=True, default=False) # same for bu pathway
    alpha: Optional[AlphaSpec] = eqx.field(static=True, default=None)  # tPC-E leak rate (scalar or per-unit tuple); None = disabled
    is_modulated: bool = eqx.field(static=True, default=False)
    has_modulator: bool = eqx.field(static=True, default=False)
    mod_mode: str = eqx.field(static=True, default="basis")
    mod_channels: Tuple[str, ...] = eqx.field(static=True, default=())
    mod_source: Optional[str] = eqx.field(static=True, default=None)

    def __init__(
        self,
        own_size: int,
        child_size: Optional[int] = None,
        input_size: Optional[int] = 0,
        td_act_fn: Callable = jnp.tanh,
        bu_act_fn: Callable = jnp.tanh,
        bidirectional: bool = False,
        alpha: Optional[AlphaLike] = None,
        activity_norm: Optional[str] = None,      # None | "rms": normalise incoming activities 
        activity_norm_inputs: Tuple[str, ...] = ("control_input", "children_curr"),
        skip_shape_td: Optional[Tuple[int, ...]] = None,
        skip_shape_bu: Optional[Tuple[int, ...]] = None,
        skip_mode_td: str = "auto",               # how the skip source is mapped onto this node (see nodes/skip.py)
        skip_mode_bu: str = "auto",
        skip_seed: int = 0,                       # only used by the frozen "random" skip mode
        modulator_size: Optional[int] = None,
        num_bases: int = 1,
        mod_mode: str = "basis",
        mod_rank: int = 4,
        mod_channels: Optional[Sequence[str]] = None,
        mod_source: Optional[str] = None,
        mod_norm: Optional[str] = None,
        mod_hidden: Optional[int] = None,
        mod_temperature: float = 1.0,
        *,
        key: PRNGKeyArray,
    ):
        if own_size <= 0:
            raise ValueError(f"own_size must be positive, got {own_size}")
        if bidirectional and (not child_size or child_size <= 0):
            raise ValueError("bidirectional=True requires child_size")
        if skip_shape_bu and not bidirectional:
            raise ValueError("skip_shape_bu requires bidirectional=True")
        if modulator_size is not None and modulator_size <= 0:
            raise ValueError(f"modulator_size must be positive when set, got {modulator_size}")

        has_input = (input_size is not None and input_size > 0)
        has_modulator = (modulator_size is not None)
        allowed_chans = ("rec", "in") if has_input else ("rec",)
        allowed_srcs = (("modulator",) if has_modulator else ()) + (
            ("own_prev", "control_input") if has_input else ("own_prev",)
        )
        is_mod, resolved_mode, resolved_chans, resolved_src, resolved_norm = _resolve_mod_config(
            num_bases=num_bases,
            mod_mode=mod_mode,
            mod_rank=mod_rank,
            mod_channels=mod_channels,
            mod_source=mod_source,
            mod_norm=mod_norm,
            allowed_channels=allowed_chans,
            allowed_sources=allowed_srcs,
            default_source="modulator" if has_modulator else "own_prev",
            force_enable=has_modulator,
        )

        k_rec, k_in, k_bu = jr.split(key, 3)
        self.own_size = own_size
        self.bidirectional = bidirectional
        self.td_act_fn = td_act_fn
        self.bu_act_fn = bu_act_fn
        self.alpha = canonicalise_alpha(alpha, expected_size=own_size)
        self.has_input = has_input
        self.is_modulated = is_mod
        self.has_modulator = (resolved_src == "modulator")
        self.mod_mode = resolved_mode
        self.mod_channels = resolved_chans
        self.mod_source = resolved_src

        if is_mod and "rec" in resolved_chans:
            self.op_rec = ModulatedLinear(
                own_size, own_size, num_bases=num_bases, mode=resolved_mode,
                rank=mod_rank, use_bias=False, key=k_rec,
            )
        else:
            self.op_rec = eqx.nn.Linear(own_size, own_size, use_bias=False, key=k_rec)

        if self.has_input:
            if is_mod and "in" in resolved_chans:
                self.op_in = ModulatedLinear(
                    input_size, own_size, num_bases=num_bases, mode=resolved_mode,
                    rank=mod_rank, use_bias=True, key=k_in,
                )
            else:
                self.op_in = eqx.nn.Linear(input_size, own_size, use_bias=True, key=k_in)
        else:
            self.op_in = None

        if bidirectional:
            if child_size is None or child_size <= 0:
                raise ValueError("A node without a nonzero child_size cannot be bidirectional")
            self.op_bu = eqx.nn.Linear(child_size, own_size, use_bias=True, key=k_bu)
        else:
            self.op_bu = None

        if is_mod:
            if resolved_src == "modulator":
                src_dim = modulator_size
            elif resolved_src == "own_prev":
                src_dim = own_size
            else:
                src_dim = input_size
            k_mod = jr.fold_in(key, 7)
            if resolved_mode == "gain":
                chan_dims = {"rec": own_size, "in": input_size}
                self.mod_net = None
                self.mod_gain_nets = {
                    c: HyperNet(
                        src_dim, chan_dims[c], hidden_dim=mod_hidden,
                        norm=resolved_norm, temperature=mod_temperature,
                        key=jr.fold_in(k_mod, i),
                    )
                    for i, c in enumerate(resolved_chans)
                }
            else:
                self.mod_net = HyperNet(
                    src_dim, num_bases, hidden_dim=mod_hidden,
                    norm=resolved_norm, temperature=mod_temperature,
                    key=k_mod,
                )
                self.mod_gain_nets = None
        else:
            self.mod_net = None
            self.mod_gain_nets = None
        
        self.has_skip_td = skip_shape_td is not None
        self.op_skip_td = make_skip_op(skip_shape_td, (own_size,), jr.fold_in(key, 2), mode=skip_mode_td, seed=skip_seed) if self.has_skip_td else None
        self.has_skip_bu = skip_shape_bu is not None
        self.op_skip_bu = make_skip_op(skip_shape_bu, (own_size,), jr.fold_in(key, 3), mode=skip_mode_bu, seed=skip_seed + 1) if self.has_skip_bu else None

        # the norm exists exactly when its projection exists
        self.activity_norms = make_activity_norms(activity_norm, activity_norm_inputs, {
            "own_prev":  (own_size,),
            "children_curr": (child_size,)  if self.op_bu is not None else None,
            "skip_parents_curr":  tuple(skip_shape_td) if self.has_skip_td else None,       # outer skips: opt-in via the scope
            "skip_children_curr": tuple(skip_shape_bu) if self.has_skip_bu else None,
            "modulator_curr": (modulator_size,) if self.has_modulator else None,
        })

    @property
    def state_shape(self) -> Tuple[int, ...]:
        return (self.own_size,)
    
    @property
    def prediction_keys(self) -> Tuple[str, ...]:
        keys = ("td",) if (self.op_rec is not None) else ()
        return keys + ("bu",) if self.bidirectional else keys

    @property
    def needs_own_prev(self) -> bool:
        return True

    @property
    def needs_parents_curr(self) -> bool:
        return False

    @property
    def needs_control_input(self) -> bool:
        return self.has_input

    @property
    def provides_pre_activations(self) -> bool:
        return True

    @property
    def needs_children(self) -> bool:
        return self.bidirectional

    @property
    def supports_bottom_up(self) -> bool:
        return True

    @property
    def normed_inputs(self): 
        return tuple(self.activity_norms)

    @property
    def needs_skip_parents_curr(self): 
        return self.has_skip_td

    @property
    def needs_skip_children_curr(self): 
        return self.has_skip_bu

    @property
    def needs_modulator_curr(self) -> bool:
        return self.has_modulator

    @property
    def supports_trace(self) -> bool:
        return self.alpha is not None

    def _mod_source_vec(
        self,
        own_prev: Array,
        control_input: Optional[Array],
        modulator_curr: Optional[Array] = None,
    ) -> Array:
        """Select the 1-D vector feeding this node's modulation hypernetwork."""
        if self.mod_source == "modulator":
            if modulator_curr is None:
                raise ValueError("TpchControlNode mod_source='modulator' requires modulator_curr")
            return apply_affine(self.activity_norms, "modulator_curr", modulator_curr)
        if self.mod_source == "own_prev":
            return apply_affine(self.activity_norms, "own_prev", own_prev)
        if self.mod_source == "control_input":
            if control_input is None:
                raise ValueError("TpchControlNode mod_source='control_input' requires control_input")
            return control_input
        raise ValueError(f"unsupported mod_source {self.mod_source!r} on TpchControlNode")

    def modulation_weights(self, inp: NodeInputs) -> Dict[str, Array]:
        """Compute per-channel modulation weights `{channel: w}` (empty if unmodulated)."""
        if not self.is_modulated:
            return {}
        src = self._mod_source_vec(inp.own_prev, inp.control_input, inp.modulator_curr)
        if self.mod_mode == "gain":
            return {c: self.mod_gain_nets[c](src) for c in self.mod_channels}
        w = self.mod_net(src)
        return {c: w for c in self.mod_channels}

    def trace_param_shapes(self) -> List[Tuple[str, Tuple[int, ...], bool]]:
        specs: List[Tuple[str, Tuple[int, ...], bool]] = []
        if isinstance(self.op_rec, ModulatedLinear):
            specs.extend(self.op_rec.trace_param_shapes("op_rec"))
        else:
            specs.append(("op_rec.weight", self.op_rec.weight.shape, False))
        if self.has_input:
            if isinstance(self.op_in, ModulatedLinear):
                specs.extend(self.op_in.trace_param_shapes("op_in"))
            else:
                specs.append(("op_in.weight", self.op_in.weight.shape, False))
                if self.op_in.bias is not None:
                    specs.append(("op_in.bias", self.op_in.bias.shape, True))
        return specs

    def trace_inputs(self, inp: NodeInputs) -> List[TraceEntry]:
        self.check_inputs(inp)
        x_rec = apply_affine(self.activity_norms, "own_prev", inp.own_prev)
        w_map = self.modulation_weights(inp)
        entries: List[TraceEntry] = []
        if isinstance(self.op_rec, ModulatedLinear):
            entries.extend(self.op_rec.trace_inputs("op_rec", x_rec, w_map["rec"]))
        else:
            entries.append(TraceEntry("op_rec.weight", x_rec, is_bias=False))
        if self.has_input:
            if isinstance(self.op_in, ModulatedLinear):
                entries.extend(self.op_in.trace_inputs("op_in", inp.control_input, w_map["in"]))
            else:
                entries.append(TraceEntry("op_in.weight", inp.control_input, is_bias=False))
                if self.op_in.bias is not None:
                    entries.append(TraceEntry("op_in.bias", None, is_bias=True))
        return entries

    def td_pre_activation(self, inp: NodeInputs) -> Array:
        self.check_inputs(inp)
        return self.pre_activation(inp.own_prev, inp.control_input, inp.modulator_curr)

    # top down only
    def pre_activation(
        self,
        own_prev: Array,
        control_input: Optional[Array] = None,
        modulator_curr: Optional[Array] = None,
    ) -> Array:
        """A @ s_{t-1} + B @ x_t (with optional modulation), i.e. the argument
        to `act_fn` -- exposed separately from `predict` so `f'(pre)` can be
        computed for the traced weight-update rule; see `GraphModel.param_grad_traced`.
        """
        x_rec = apply_affine(self.activity_norms, "own_prev", own_prev)
        w_shared = None
        if self.is_modulated:
            src = self._mod_source_vec(own_prev, control_input, modulator_curr)
            if self.mod_mode != "gain":
                w_shared = self.mod_net(src)

        if isinstance(self.op_rec, ModulatedLinear):
            w_rec = self.mod_gain_nets["rec"](src) if self.mod_mode == "gain" else w_shared
            pre_acts_td = self.op_rec(x_rec, w_rec)
        else:
            pre_acts_td = self.op_rec(x_rec)

        if self.has_input and control_input is not None:
            if isinstance(self.op_in, ModulatedLinear):
                w_in = self.mod_gain_nets["in"](src) if self.mod_mode == "gain" else w_shared
                pre_acts_td = pre_acts_td + self.op_in(control_input, w_in)
            else:
                pre_acts_td = pre_acts_td + self.op_in(control_input)
        return pre_acts_td

    def predict(self, inp: NodeInputs) -> NodePrediction:
        """s_hat_t = f(A @ s_{t-1} + B @ x_t), or its leaky-integrated
        variant (see class docstring) when `alpha` is set."""
        self.check_inputs(inp)
        predictions, pre_activations = {}, {}
        pre_td = self.pre_activation(inp.own_prev, inp.control_input, inp.modulator_curr)
        if pre_td is not None:
            pre_activations["td"] = pre_td
            instantaneous_td = self.td_act_fn(pre_td)
            if self.alpha is None:
                pred_td = instantaneous_td
            else:
                pred_td = leaky_predict(inp.own_prev, instantaneous_td, self.alpha)
            if self.has_skip_td:
                pred_td += apply_skip(self.op_skip_td, apply_affine(self.activity_norms, "skip_parents_curr", inp.skip_parents_curr), self.state_shape)
            predictions["td"] = pred_td

        if self.bidirectional:
            pre_bu = self.op_bu(apply_affine(self.activity_norms, "children_curr", inp.children_curr))
            pre_activations["bu"] = pre_bu
            pred_bu = self.bu_act_fn(pre_bu)
            if self.has_skip_bu:
                pred_bu += apply_skip(self.op_skip_bu, apply_affine(self.activity_norms, "skip_children_curr", inp.skip_children_curr), self.state_shape)
            predictions["bu"] = pred_bu
            
        return NodePrediction(predictions, pre_activations)

    def weight_entries(self) -> List[WeightEntry]:
        if isinstance(self.op_rec, ModulatedLinear):
            entries = self.op_rec.weight_entries("op_rec", "rec")
        else:
            entries = [WeightEntry("op_rec.weight", "rec", self.op_rec.weight)]
        if self.has_input:
            if isinstance(self.op_in, ModulatedLinear):
                entries.extend(self.op_in.weight_entries("op_in", "ff"))
            else:
                entries.append(WeightEntry("op_in.weight", "ff", self.op_in.weight))
        if self.op_bu is not None: # TODO -> consider adding more categories than 'rec' and 'ff'. 'ff' originally stood for feedforward, violted here.
            entries.append(WeightEntry("op_bu.weight", "ff", self.op_bu.weight))
        if self.mod_net is not None:
            entries.extend(self.mod_net.weight_entries("mod_net"))
        if self.mod_gain_nets is not None:
            for c, net in self.mod_gain_nets.items():
                entries.extend(net.weight_entries(f"mod_gain_nets.{c}"))
        for name, op in (("op_skip_td", self.op_skip_td), ("op_skip_bu", self.op_skip_bu)):
            if isinstance(op, eqx.nn.Linear):
                entries.append(WeightEntry(f"{name}.weight", "ff", op.weight))
        return entries


class TpchHiddenNode(NodeBase):
    """Middle node: `z_hat_t = f(P z_{t-1} + Q s_{t-1} + R s_t)` where `s`
    is the (combined) parent state; optionally leaky and/or DPC-modulated."""
    activity_norms: Dict[str, eqx.Module]          # activity normalisation targets (e.g. 'parents_curr') and Modules

    op_rec: Union[eqx.nn.Linear, ModulatedLinear]  # recurrent weight (from self at t-1)
    op_parents_prev: Union[eqx.nn.Linear, ModulatedLinear] # node can have multiple parents, treated as one inside the node
    op_parents_curr: Union[eqx.nn.Linear, ModulatedLinear]
    op_bu: eqx.nn.Linear = None # optional bidirectional bottom up weight
    op_skip_td: Optional[eqx.Module] = None
    op_skip_bu: Optional[eqx.Module] = None
    mod_net: Optional[HyperNet] = None
    mod_gain_nets: Optional[Dict[str, HyperNet]] = None

    td_act_fn: Callable = eqx.field(static=True, default=jnp.tanh) # not truly td because of rec self->self weight
    bu_act_fn: Callable = eqx.field(static=True, default=jnp.tanh)
    own_size: int = eqx.field(static=True, default=1)
    
    bidirectional: bool = eqx.field(static=True, default=False)
    has_skip_td: bool = eqx.field(static=True, default=False) # whether this node receives outer (i.e. external to act_fn) skip connection input in the top-down pathway
    has_skip_bu: bool = eqx.field(static=True, default=False) # same for bu pathway
    alpha: Optional[AlphaSpec] = eqx.field(static=True, default=None)  # tPC-E leak rate (scalar or per-unit tuple); None = disabled
    is_modulated: bool = eqx.field(static=True, default=False)
    has_modulator: bool = eqx.field(static=True, default=False)
    mod_mode: str = eqx.field(static=True, default="basis")
    mod_channels: Tuple[str, ...] = eqx.field(static=True, default=())
    mod_source: Optional[str] = eqx.field(static=True, default=None)
    
    def __init__(
        self,
        own_size: int,
        parent_size: int,
        child_size: Optional[int] = None,
        td_act_fn: Callable = jnp.tanh,
        bu_act_fn: Callable = jnp.tanh,
        bidirectional: bool = False,
        alpha: Optional[AlphaLike] = None,
        activity_norm: Optional[str] = "none",      # "none" | "rms": normalise incoming activities
        activity_norm_inputs: Tuple[str, ...] = ("parents_curr", "children_curr"),
        skip_shape_td: Optional[Tuple[int, ...]] = None,
        skip_shape_bu: Optional[Tuple[int, ...]] = None,
        skip_mode_td: str = "auto",               # how the skip source is mapped onto this node (see nodes/skip.py)
        skip_mode_bu: str = "auto",
        skip_seed: int = 0,                       # only used by the frozen "random" skip mode
        modulator_size: Optional[int] = None,
        num_bases: int = 1,
        mod_mode: str = "basis",
        mod_rank: int = 4,
        mod_channels: Optional[Sequence[str]] = None,
        mod_source: Optional[str] = None,
        mod_norm: Optional[str] = None,
        mod_hidden: Optional[int] = None,
        mod_temperature: float = 1.0,
        *,
        key: PRNGKeyArray,
    ):
        if parent_size <= 0:
            raise ValueError(f"TpchHiddenNode requires positive, nonzero parent_size")
        if own_size <= 0:
            raise ValueError(f"own_size must be positive, got {own_size}")
        if bidirectional and (child_size is None or child_size <= 0):
            raise ValueError("bidirectional=True requires nonzero child_size")
        if skip_shape_bu and not bidirectional:
            raise ValueError("skip_shape_bu requires bidirectional=True")
        if modulator_size is not None and modulator_size <= 0:
            raise ValueError(f"modulator_size must be positive when set, got {modulator_size}")

        has_modulator = (modulator_size is not None)
        allowed_srcs = (("modulator",) if has_modulator else ()) + ("parents_curr", "parents_prev", "own_prev")
        is_mod, resolved_mode, resolved_chans, resolved_src, resolved_norm = _resolve_mod_config(
            num_bases=num_bases,
            mod_mode=mod_mode,
            mod_rank=mod_rank,
            mod_channels=mod_channels,
            mod_source=mod_source,
            mod_norm=mod_norm,
            allowed_channels=("rec", "parents_prev", "parents_curr"),
            allowed_sources=allowed_srcs,
            default_source="modulator" if has_modulator else "parents_curr",
            force_enable=has_modulator,
        )

        k_rec, k_parent_prev, k_parent_curr, k_bu = jr.split(key, 4)
        self.own_size = own_size
        self.bidirectional = bidirectional
        self.td_act_fn = td_act_fn
        self.bu_act_fn = bu_act_fn
        self.alpha = canonicalise_alpha(alpha, expected_size=own_size)
        self.is_modulated = is_mod
        self.has_modulator = (resolved_src == "modulator")
        self.mod_mode = resolved_mode
        self.mod_channels = resolved_chans
        self.mod_source = resolved_src

        def _make_op(chan_name: str, in_sz: int, use_bias: bool, op_key: PRNGKeyArray):
            if is_mod and chan_name in resolved_chans:
                return ModulatedLinear(
                    in_sz, own_size, num_bases=num_bases, mode=resolved_mode,
                    rank=mod_rank, use_bias=use_bias, key=op_key,
                )
            return eqx.nn.Linear(in_sz, own_size, use_bias=use_bias, key=op_key)

        self.op_rec = _make_op("rec", own_size, False, k_rec)
        self.op_parents_prev = _make_op("parents_prev", parent_size, False, k_parent_prev)
        self.op_parents_curr = _make_op("parents_curr", parent_size, True, k_parent_curr)

        if bidirectional:
            self.op_bu = eqx.nn.Linear(child_size, own_size, use_bias=True, key=k_bu)
        else:
            self.op_bu = None

        if is_mod:
            if resolved_src == "modulator":
                src_dim = modulator_size
            elif resolved_src == "own_prev":
                src_dim = own_size
            else:
                src_dim = parent_size
            k_mod = jr.fold_in(key, 7)
            if resolved_mode == "gain":
                chan_dims = {"rec": own_size, "parents_prev": parent_size, "parents_curr": parent_size}
                self.mod_net = None
                self.mod_gain_nets = {
                    c: HyperNet(
                        src_dim, chan_dims[c], hidden_dim=mod_hidden,
                        norm=resolved_norm, temperature=mod_temperature,
                        key=jr.fold_in(k_mod, i),
                    )
                    for i, c in enumerate(resolved_chans)
                }
            else:
                self.mod_net = HyperNet(
                    src_dim, num_bases, hidden_dim=mod_hidden,
                    norm=resolved_norm, temperature=mod_temperature,
                    key=k_mod,
                )
                self.mod_gain_nets = None
        else:
            self.mod_net = None
            self.mod_gain_nets = None
        
        self.has_skip_td = skip_shape_td is not None
        self.op_skip_td = make_skip_op(skip_shape_td, (own_size,), jr.fold_in(key, 2), mode=skip_mode_td, seed=skip_seed) if self.has_skip_td else None
        self.has_skip_bu = skip_shape_bu is not None
        self.op_skip_bu = make_skip_op(skip_shape_bu, (own_size,), jr.fold_in(key, 3), mode=skip_mode_bu, seed=skip_seed + 1) if self.has_skip_bu else None

        # the norm exists exactly when its projection exists
        self.activity_norms = make_activity_norms(activity_norm, activity_norm_inputs, {
            "parents_prev":  (parent_size,),
            "parents_curr":  (parent_size,),
            "own_prev":  (own_size,),
            "children_curr": (child_size,)  if self.op_bu is not None else None,
            "skip_parents_curr":  tuple(skip_shape_td) if self.has_skip_td else None,       # outer skips: opt-in via the scope
            "skip_children_curr": tuple(skip_shape_bu) if self.has_skip_bu else None,
            "modulator_curr": (modulator_size,) if self.has_modulator else None,
        })

    @property
    def state_shape(self) -> Tuple[int, ...]:
        return (self.own_size,)

    @property
    def prediction_keys(self) -> Tuple[str, ...]:
        keys = ("td",) if not None in [self.op_parents_curr, self.op_parents_prev, self.op_rec] else ()
        return keys + ("bu",) if self.bidirectional else keys

    @property
    def needs_own_prev(self) -> bool:
        return True

    @property
    def needs_parents_prev(self) -> bool:
        return True

    @property
    def provides_pre_activations(self) -> bool:
        return True

    @property
    def needs_children(self) -> bool:
        return self.bidirectional

    @property
    def supports_bottom_up(self) -> bool:
        return True

    @property
    def normed_inputs(self): 
        return tuple(self.activity_norms)

    @property
    def needs_skip_parents_curr(self): 
        return self.has_skip_td

    @property
    def needs_skip_children_curr(self): 
        return self.has_skip_bu

    @property
    def needs_modulator_curr(self) -> bool:
        return self.has_modulator

    @property
    def supports_trace(self) -> bool:
        return self.alpha is not None

    def _mod_source_vec(
        self,
        own_prev: Array,
        parents_prev: Array,
        parents_curr: Array,
        modulator_curr: Optional[Array] = None,
    ) -> Array:
        """Select the 1-D vector feeding this node's modulation hypernetwork."""
        if self.mod_source == "modulator":
            if modulator_curr is None:
                raise ValueError("TpchHiddenNode mod_source='modulator' requires modulator_curr")
            return apply_affine(self.activity_norms, "modulator_curr", modulator_curr)
        if self.mod_source == "parents_curr":
            return apply_affine(self.activity_norms, "parents_curr", parents_curr)
        if self.mod_source == "parents_prev":
            return apply_affine(self.activity_norms, "parents_prev", parents_prev)
        if self.mod_source == "own_prev":
            return apply_affine(self.activity_norms, "own_prev", own_prev)
        raise ValueError(f"unsupported mod_source {self.mod_source!r} on TpchHiddenNode")

    def modulation_weights(self, inp: NodeInputs) -> Dict[str, Array]:
        """Compute per-channel modulation weights `{channel: w}` (empty if unmodulated)."""
        if not self.is_modulated:
            return {}
        src = self._mod_source_vec(inp.own_prev, inp.parents_prev, inp.parents_curr, inp.modulator_curr)
        if self.mod_mode == "gain":
            return {c: self.mod_gain_nets[c](src) for c in self.mod_channels}
        w = self.mod_net(src)
        return {c: w for c in self.mod_channels}

    def trace_param_shapes(self) -> List[Tuple[str, Tuple[int, ...], bool]]:
        specs: List[Tuple[str, Tuple[int, ...], bool]] = []
        for attr, op in (
            ("op_rec", self.op_rec),
            ("op_parents_prev", self.op_parents_prev),
            ("op_parents_curr", self.op_parents_curr),
        ):
            if isinstance(op, ModulatedLinear):
                specs.extend(op.trace_param_shapes(attr))
            else:
                specs.append((f"{attr}.weight", op.weight.shape, False))
                if op.bias is not None:
                    specs.append((f"{attr}.bias", op.bias.shape, True))
        return specs

    def trace_inputs(self, inp: NodeInputs) -> List[TraceEntry]:
        self.check_inputs(inp)
        x_rec = apply_affine(self.activity_norms, "own_prev", inp.own_prev)
        x_pp = apply_affine(self.activity_norms, "parents_prev", inp.parents_prev)
        x_pc = apply_affine(self.activity_norms, "parents_curr", inp.parents_curr)
        w_map = self.modulation_weights(inp)
        entries: List[TraceEntry] = []
        for attr, chan, op, x in (
            ("op_rec", "rec", self.op_rec, x_rec),
            ("op_parents_prev", "parents_prev", self.op_parents_prev, x_pp),
            ("op_parents_curr", "parents_curr", self.op_parents_curr, x_pc),
        ):
            if isinstance(op, ModulatedLinear):
                entries.extend(op.trace_inputs(attr, x, w_map[chan]))
            else:
                entries.append(TraceEntry(f"{attr}.weight", x, is_bias=False))
                if op.bias is not None:
                    entries.append(TraceEntry(f"{attr}.bias", None, is_bias=True))
        return entries

    def td_pre_activation(self, inp: NodeInputs) -> Array:
        self.check_inputs(inp)
        return self.pre_activation(inp.own_prev, inp.parents_prev, inp.parents_curr, inp.modulator_curr)

    # top down only
    def pre_activation(
        self,
        own_prev: Array,
        parents_prev: Array,
        parents_curr: Array,
        modulator_curr: Optional[Array] = None,
    ) -> Array:
        """P @ z_{t-1} + Q @ s_{t-1} + R @ s_t (with optional modulation) -- see
        `TpchControlNode.pre_activation` for why this is exposed."""
        x_rec = apply_affine(self.activity_norms, "own_prev", own_prev)
        x_pp = apply_affine(self.activity_norms, "parents_prev", parents_prev)
        x_pc = apply_affine(self.activity_norms, "parents_curr", parents_curr)

        w_shared = None
        if self.is_modulated:
            src = self._mod_source_vec(own_prev, parents_prev, parents_curr, modulator_curr)
            if self.mod_mode != "gain":
                w_shared = self.mod_net(src)

        def _apply(chan: str, op, x: Array) -> Array:
            if isinstance(op, ModulatedLinear):
                w = self.mod_gain_nets[chan](src) if self.mod_mode == "gain" else w_shared
                return op(x, w)
            return op(x)

        pre_acts_td = _apply("rec", self.op_rec, x_rec)
        pre_acts_td = pre_acts_td + _apply("parents_prev", self.op_parents_prev, x_pp)
        pre_acts_td = pre_acts_td + _apply("parents_curr", self.op_parents_curr, x_pc)
        return pre_acts_td

    def predict(self, inp: NodeInputs) -> NodePrediction:
        self.check_inputs(inp)
        predictions, pre_activations = {}, {}
        pre_td = self.pre_activation(inp.own_prev, inp.parents_prev, inp.parents_curr, inp.modulator_curr)
        if pre_td is not None:
            pre_activations["td"] = pre_td
            instantaneous_td = self.td_act_fn(pre_td)
            if self.alpha is None:
                pred_td = instantaneous_td
            else:
                pred_td = leaky_predict(inp.own_prev, instantaneous_td, self.alpha)
            if self.has_skip_td:
                pred_td += apply_skip(self.op_skip_td, apply_affine(self.activity_norms, "skip_parents_curr", inp.skip_parents_curr), self.state_shape)
            predictions["td"] = pred_td
        if self.bidirectional:
            pre_bu = self.op_bu(apply_affine(self.activity_norms, "children_curr", inp.children_curr))
            pre_activations["bu"] = pre_bu
            pred_bu = self.bu_act_fn(pre_bu)
            if self.has_skip_bu:
                pred_bu += apply_skip(self.op_skip_bu, apply_affine(self.activity_norms, "skip_children_curr", inp.skip_children_curr), self.state_shape)
            predictions["bu"] = pred_bu
        return NodePrediction(predictions, pre_activations)

    def weight_entries(self) -> List[WeightEntry]:
        entries: List[WeightEntry] = []
        for attr, tag, op in (
            ("op_rec", "rec", self.op_rec),
            ("op_parents_prev", "ff", self.op_parents_prev),
            ("op_parents_curr", "ff", self.op_parents_curr),
        ):
            if isinstance(op, ModulatedLinear):
                entries.extend(op.weight_entries(attr, tag))
            else:
                entries.append(WeightEntry(f"{attr}.weight", tag, op.weight))
        if self.op_bu is not None: 
            entries.append(WeightEntry("op_bu.weight", "ff", self.op_bu.weight))
        if self.mod_net is not None:
            entries.extend(self.mod_net.weight_entries("mod_net"))
        if self.mod_gain_nets is not None:
            for c, net in self.mod_gain_nets.items():
                entries.extend(net.weight_entries(f"mod_gain_nets.{c}"))

        for name, op in (("op_skip_td", self.op_skip_td), ("op_skip_bu", self.op_skip_bu)):
            if isinstance(op, eqx.nn.Linear):
                entries.append(WeightEntry(f"{name}.weight", "ff", op.weight))
        return entries


class TpchObservationNode(NodeBase):
    """Leaf node: a linear readout `y_hat = C s_t (+ skip)` of its (combined)
    parent's CURRENT state. No memory, no nonlinearity. Normally `clamped`
    (its target is observed data), with its loss chosen by the spec's
    `energy` ("pc" for squared error, "ce" for cross-entropy on logits).

    An optional top-down skip is added to the readout. Being linear, the node's
    pre-activation IS its prediction, skip included.
    """
    activity_norms: Dict[str, eqx.Module]          # activity normalisation targets (e.g. 'parents_curr') and Modules
    op_parents_curr: eqx.nn.Linear
    op_skip_td: Optional[eqx.Module]

    has_skip_td: bool = eqx.field(static=True) # whether this node receives outer (i.e. external to act_fn) skip connection input in the top-down pathway

    def __init__(
        self,
        obs_size: int,
        parent_size: int,
        activity_norm: str = "none",
        activity_norm_inputs: Tuple[str, ...] = ("parents_curr",),
        skip_shape_td: Optional[Tuple[int, ...]] = None,
        skip_mode_td: str = "auto",
        skip_seed: int = 0,
        *,
        key: PRNGKeyArray,
    ):
        if parent_size <= 0:
            raise ValueError("TpchObservationNode requires a positive, nonzero parent_size")
        if obs_size <= 0:
            raise ValueError(f"obs_size must be positive, got {obs_size}")
        self.op_parents_curr = eqx.nn.Linear(parent_size, obs_size, use_bias=False, key=key)     # same key as before: weights stay comparable with TpchModel
        self.has_skip_td = skip_shape_td is not None
        self.op_skip_td = make_skip_op(skip_shape_td, (obs_size,), jr.fold_in(key, 2), mode=skip_mode_td, seed=skip_seed) if self.has_skip_td else None
        self.activity_norms = make_activity_norms(activity_norm, activity_norm_inputs, {
            "parents_curr": (parent_size,),
            "skip_parents_curr": tuple(skip_shape_td) if self.has_skip_td else None,
        })

    @property
    def state_shape(self) -> Tuple[int, ...]:
        return (self.op_parents_curr.weight.shape[0],)

    @property
    def prediction_keys(self) -> Tuple[str, ...]:
        return ("td",)

    @property
    def provides_pre_activations(self) -> bool:
        return True

    @property
    def normed_inputs(self):
        return tuple(self.activity_norms)

    @property
    def needs_skip_parents_curr(self) -> bool:
        return self.has_skip_td

    def predict(self, inp: NodeInputs) -> NodePrediction:
        """y_hat_t = C @ z_t (+ skip)  (no activation function -- pure linear readout)"""
        self.check_inputs(inp)
        x = apply_affine(self.activity_norms, "parents_curr", inp.parents_curr)
        y_hat = self.op_parents_curr(x)
        if self.has_skip_td:
            y_hat = y_hat + apply_skip(self.op_skip_td, apply_affine(self.activity_norms, "skip_parents_curr", inp.skip_parents_curr), self.state_shape)
        return NodePrediction({"td": y_hat}, {"td": y_hat})   # linear: pre-activation == prediction

    def weight_entries(self) -> List[WeightEntry]:
        entries = [WeightEntry("op_parents_curr.weight", "ff", self.op_parents_curr.weight)]
        if isinstance(self.op_skip_td, eqx.nn.Linear):
            entries.append(WeightEntry("op_skip_td.weight", "ff", self.op_skip_td.weight))
        return entries
