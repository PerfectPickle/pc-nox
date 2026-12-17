r"""graph/nodes/dpc.py

`DpcModulatorNode`: an orthogonal Dynamic Predictive Coding (DPC) regime /
context modulator node for `GraphModel` (Jiang & Rao, 2024, extended with
temporal persistence priors, optional recurrent meta-dynamics, and online
surprise-gated adaptive leakiness).

A `DpcModulatorNode` maintains a low-dimensional continuous state
$\mathbf{r}^h_t \in \mathbb{R}^{N_h}$ that sits orthogonal to a `tPC-H` stack
(typically at level 0 alongside `TpchControlNode`, or stacked hierarchically
above another `DpcModulatorNode`). Downstream `TpchHiddenNode` and
`TpchControlNode` layers list it in `NodeSpec.modulator_parents`, receiving
$\mathbf{r}^h_t$ through `NodeInputs.modulator_curr` to multiplicatively
modulate their transition operators ($K$ bases, low-rank perturbations, or
per-unit gains).

Three temporal prior / dynamics modes (`dynamics_mode`):

1. **`"static"` (Vanilla DPC, Eq. 4):**
   Gaussian prior $\bar{\mathbf{r}}^h_t = \mathbf{0}$ (or learned `prior` when
   `use_learned_prior=True`, or parent prediction when `parents` are present).
   No temporal continuity prior across steps.

2. **`"sticky"` (Fixed temporal persistence prior):**
   $$\bar{\mathbf{r}}^h_t = (1 - \alpha_{\text{mod}})\,\mathbf{r}^h_{t-1} + \alpha_{\text{mod}}\,\mu_{\text{target}}$$
   where $\mu_{\text{target}}$ is $\mathbf{0}$ (pure persistence/decay) or
   $\phi(W_{\text{rec}}\mathbf{r}^h_{t-1} [+ W_p p_t] [+ W_{\text{in}} x_t] + b)$
   when `use_recurrent=True`, parents, or control input are active.

3. **`"adaptive"` (Surprise-gated adaptive leak rate & precision):**
   Given a scalar online surprise gate $g_t \in [0, 1]$ from `NodeInputs.surprise_gate`
   (falling back to $g_t = 0$ when omitted, so standard runners work seamlessly):
   $$\alpha_t = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min})\, g_t, \qquad
     \bar{\mathbf{r}}^h_t = (1 - \alpha_t)\,\mathbf{r}^h_{t-1} + \alpha_t\,\mu_{\text{target}}$$
   and `GraphModel` scales this node's top-down persistence precision by
   $1 - (1 - \gamma_{\min})\, g_t$. During steady regimes ($g_t \approx 0$),
   strong persistence rejects noise; on surprise spikes ($g_t \approx 1$),
   persistence relaxes so lower-level prediction errors snap $\mathbf{r}^h_t$
   into the new dynamical regime within 1–2 frames.

Supports all generic `GraphModel` features: HEP (`highway_from_*`), skips
(`skip_parents` / `skip_children`), optional `bidirectional` bottom-up path,
`activity_norm`, `weight_norm`, `Meta-PCN`, and JSON checkpointing.
"""

import math
from typing import Callable, Dict, List, Optional, Tuple

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .activity_norm import apply_affine, make_activity_norms
from .base import NodeBase, NodeInputs, NodePrediction, WeightEntry
from .skip import apply_skip, make_skip_op

DPC_DYNAMICS_MODES = ("static", "sticky", "adaptive")

DPC_OPTION_KEYS = frozenset({
    "dynamics_mode",
    "stickiness_alpha",
    "alpha_min",
    "alpha_max",
    "min_precision_scale",
    "use_recurrent",
    "use_learned_prior",
    "use_control_input",
})


class DpcModulatorNode(NodeBase):
    """Orthogonal DPC regime / context modulator node (`kind="dpc_modulator"`)."""

    activity_norms: Dict[str, eqx.Module]

    op_rec: Optional[eqx.nn.Linear]
    op_td: Optional[eqx.nn.Linear]
    op_in: Optional[eqx.nn.Linear]
    prior: Optional[Array]
    op_bu: Optional[eqx.nn.Linear]
    op_skip_td: Optional[eqx.Module]
    op_skip_bu: Optional[eqx.Module]

    own_size: int = eqx.field(static=True)
    dynamics_mode: str = eqx.field(static=True)
    stickiness_alpha: float = eqx.field(static=True)
    alpha_min: float = eqx.field(static=True)
    alpha_max: float = eqx.field(static=True)
    min_precision_scale: float = eqx.field(static=True)
    use_recurrent: bool = eqx.field(static=True)
    has_parent: bool = eqx.field(static=True)
    has_input: bool = eqx.field(static=True)
    bidirectional: bool = eqx.field(static=True)
    has_skip_td: bool = eqx.field(static=True)
    has_skip_bu: bool = eqx.field(static=True)
    td_act_fn: Callable = eqx.field(static=True)
    bu_act_fn: Callable = eqx.field(static=True)

    def __init__(
        self,
        own_size: int,
        parent_size: Optional[int] = None,
        child_size: Optional[int] = None,
        input_size: int = 0,
        td_act_fn: Callable = jnp.tanh,
        bu_act_fn: Callable = jnp.tanh,
        bidirectional: bool = False,
        dynamics_mode: str = "adaptive",
        stickiness_alpha: float = 0.05,
        alpha_min: float = 0.02,
        alpha_max: float = 0.85,
        min_precision_scale: float = 0.05,
        use_recurrent: bool = False,
        use_learned_prior: bool = False,
        use_control_input: bool = False,
        activity_norm: Optional[str] = "none",
        activity_norm_inputs: Tuple[str, ...] = ("parents_curr", "children_curr"),
        skip_shape_td: Optional[Tuple[int, ...]] = None,
        skip_shape_bu: Optional[Tuple[int, ...]] = None,
        skip_mode_td: str = "auto",
        skip_mode_bu: str = "auto",
        skip_seed: int = 0,
        *,
        key: PRNGKeyArray,
    ):
        if own_size <= 0:
            raise ValueError(f"own_size must be positive, got {own_size}")
        if dynamics_mode not in DPC_DYNAMICS_MODES:
            raise ValueError(f"dynamics_mode must be one of {DPC_DYNAMICS_MODES}, got {dynamics_mode!r}")
        if not (math.isfinite(stickiness_alpha) and 0.0 <= stickiness_alpha <= 1.0):
            raise ValueError(f"stickiness_alpha must be in [0, 1], got {stickiness_alpha!r}")
        if not (math.isfinite(alpha_min) and math.isfinite(alpha_max) and 0.0 <= alpha_min <= alpha_max <= 1.0):
            raise ValueError(f"alpha_min and alpha_max must satisfy 0 <= alpha_min <= alpha_max <= 1, got ({alpha_min}, {alpha_max})")
        if not (math.isfinite(min_precision_scale) and 0.0 < min_precision_scale <= 1.0):
            raise ValueError(f"min_precision_scale must be in (0, 1], got {min_precision_scale!r}")
        if bidirectional and (child_size is None or child_size <= 0):
            raise ValueError("bidirectional=True requires nonzero child_size")
        if skip_shape_bu and not bidirectional:
            raise ValueError("skip_shape_bu requires bidirectional=True")
        if use_control_input and input_size <= 0:
            raise ValueError("use_control_input=True requires config.input_size > 0")

        k_rec, k_td, k_in, k_bu = jr.split(key, 4)

        self.own_size = int(own_size)
        self.dynamics_mode = dynamics_mode
        self.stickiness_alpha = float(stickiness_alpha)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.min_precision_scale = float(min_precision_scale)
        self.use_recurrent = bool(use_recurrent)
        self.has_parent = parent_size is not None and parent_size > 0
        self.has_input = bool(use_control_input and input_size > 0)
        self.bidirectional = bool(bidirectional)
        self.td_act_fn = td_act_fn
        self.bu_act_fn = bu_act_fn

        self.op_rec = eqx.nn.Linear(self.own_size, self.own_size, use_bias=True, key=k_rec) if self.use_recurrent else None
        self.op_td = eqx.nn.Linear(parent_size, self.own_size, use_bias=True, key=k_td) if self.has_parent else None
        self.op_in = eqx.nn.Linear(input_size, self.own_size, use_bias=True, key=k_in) if self.has_input else None
        self.prior = jnp.zeros((self.own_size,)) if use_learned_prior else None
        self.op_bu = eqx.nn.Linear(child_size, self.own_size, use_bias=True, key=k_bu) if self.bidirectional else None

        self.has_skip_td = skip_shape_td is not None
        self.op_skip_td = (
            make_skip_op(skip_shape_td, (self.own_size,), jr.fold_in(key, 2), mode=skip_mode_td, seed=skip_seed)
            if self.has_skip_td else None
        )
        self.has_skip_bu = skip_shape_bu is not None
        self.op_skip_bu = (
            make_skip_op(skip_shape_bu, (self.own_size,), jr.fold_in(key, 3), mode=skip_mode_bu, seed=skip_seed + 1)
            if self.has_skip_bu else None
        )

        self.activity_norms = make_activity_norms(activity_norm, activity_norm_inputs, {
            "own_prev": (self.own_size,) if self.needs_own_prev else None,
            "parents_curr": (parent_size,) if self.has_parent else None,
            "children_curr": (child_size,) if self.op_bu is not None else None,
            "skip_parents_curr": tuple(skip_shape_td) if self.has_skip_td else None,
            "skip_children_curr": tuple(skip_shape_bu) if self.has_skip_bu else None,
        })

    @property
    def state_shape(self) -> Tuple[int, ...]:
        return (self.own_size,)

    @property
    def prediction_keys(self) -> Tuple[str, ...]:
        return ("td", "bu") if self.bidirectional else ("td",)

    @property
    def needs_own_prev(self) -> bool:
        return (self.dynamics_mode in ("sticky", "adaptive")) or self.use_recurrent

    @property
    def needs_parents_curr(self) -> bool:
        return self.has_parent

    @property
    def needs_children(self) -> bool:
        return self.bidirectional

    @property
    def needs_control_input(self) -> bool:
        return self.has_input

    @property
    def supports_bottom_up(self) -> bool:
        return True

    @property
    def provides_pre_activations(self) -> bool:
        return True

    @property
    def normed_inputs(self) -> Tuple[str, ...]:
        return tuple(self.activity_norms)

    @property
    def needs_skip_parents_curr(self) -> bool:
        return self.has_skip_td

    @property
    def needs_skip_children_curr(self) -> bool:
        return self.has_skip_bu

    @property
    def supports_adaptive_gate(self) -> bool:
        return self.dynamics_mode == "adaptive"

    def effective_alpha(self, surprise_gate: Optional[Array] = None) -> Array:
        """Compute effective leak rate $\\alpha_t \\in [0, 1]$ for the current step."""
        if self.dynamics_mode == "static":
            return jnp.asarray(1.0)
        if self.dynamics_mode == "sticky":
            return jnp.asarray(self.stickiness_alpha)
        g = jnp.asarray(0.0) if surprise_gate is None else jnp.clip(jnp.asarray(surprise_gate), 0.0, 1.0)
        return self.alpha_min + (self.alpha_max - self.alpha_min) * g

    def effective_td_precision_scale(self, surprise_gate: Optional[Array] = None) -> Array:
        """Multiplier on `td_precision` in adaptive mode: 1 when steady, relaxing
        toward `min_precision_scale` when surprise gate $g_t \\to 1$."""
        if self.dynamics_mode != "adaptive" or surprise_gate is None:
            return jnp.asarray(1.0)
        g = jnp.clip(jnp.asarray(surprise_gate), 0.0, 1.0)
        return 1.0 - (1.0 - self.min_precision_scale) * g

    def _target_pre_activation(self, inp: NodeInputs) -> Optional[Array]:
        """Pre-activation of the target drive $\\mu_{\\text{target}} = \\phi(h_t)$, or None if zero prior."""
        pre = None
        if self.op_rec is not None:
            x_rec = apply_affine(self.activity_norms, "own_prev", inp.own_prev)
            pre = self.op_rec(x_rec)
        if self.op_td is not None:
            x_p = apply_affine(self.activity_norms, "parents_curr", inp.parents_curr)
            p_term = self.op_td(x_p)
            pre = p_term if pre is None else (pre + p_term)
        if self.op_in is not None and inp.control_input is not None:
            in_term = self.op_in(inp.control_input)
            pre = in_term if pre is None else (pre + in_term)
        if self.prior is not None:
            pre = self.prior if pre is None else (pre + self.prior)
        return pre

    def predict(self, inp: NodeInputs) -> NodePrediction:
        self.check_inputs(inp)
        predictions: Dict[str, Array] = {}
        pre_activations: Dict[str, Array] = {}

        pre_target = self._target_pre_activation(inp)
        if pre_target is None:
            pre_td = jnp.zeros((self.own_size,))
            mu_target = jnp.zeros((self.own_size,))
        else:
            pre_td = pre_target
            mu_target = self.td_act_fn(pre_target)

        if self.dynamics_mode == "static":
            pred_td = mu_target
        else:
            a_t = self.effective_alpha(inp.surprise_gate)
            pred_td = (1.0 - a_t) * inp.own_prev + a_t * mu_target

        if self.has_skip_td:
            pred_td = pred_td + apply_skip(
                self.op_skip_td,
                apply_affine(self.activity_norms, "skip_parents_curr", inp.skip_parents_curr),
                self.state_shape,
            )

        predictions["td"] = pred_td
        pre_activations["td"] = pre_td

        if self.bidirectional:
            pre_bu = self.op_bu(apply_affine(self.activity_norms, "children_curr", inp.children_curr))
            pred_bu = self.bu_act_fn(pre_bu)
            if self.has_skip_bu:
                pred_bu = pred_bu + apply_skip(
                    self.op_skip_bu,
                    apply_affine(self.activity_norms, "skip_children_curr", inp.skip_children_curr),
                    self.state_shape,
                )
            predictions["bu"] = pred_bu
            pre_activations["bu"] = pre_bu

        return NodePrediction(predictions, pre_activations)

    def weight_entries(self) -> List[WeightEntry]:
        entries: List[WeightEntry] = []
        if self.op_rec is not None:
            entries.append(WeightEntry("op_rec.weight", "rec", self.op_rec.weight))
        if self.op_td is not None:
            entries.append(WeightEntry("op_td.weight", "ff", self.op_td.weight))
        if self.op_in is not None:
            entries.append(WeightEntry("op_in.weight", "ff", self.op_in.weight))
        if self.op_bu is not None:
            entries.append(WeightEntry("op_bu.weight", "ff", self.op_bu.weight))
        for name, op in (("op_skip_td", self.op_skip_td), ("op_skip_bu", self.op_skip_bu)):
            if isinstance(op, eqx.nn.Linear):
                entries.append(WeightEntry(f"{name}.weight", "ff", op.weight))
        return entries
