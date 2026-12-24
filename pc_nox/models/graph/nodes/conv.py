"""graph/nodes/conv.py

`PcnConvNode`: a static (non-recurrent) convolutional node with an
independent top-down projection from its parents and an optional
bottom-up projection from its children (td/bu are graph directions, see
`NodeBase.predict`), after
bidirectional PC (Oliviers et al., 2026).

Conventions (see `NodeBase` / `NodeInputs`):

* State shape is `(C, H, W)` and stays shaped -- no flattening at node
  boundaries. A node operates on ONE example; batching is `vmap`'d outside.
* `inp.parents_curr` / `inp.children_curr` arrive already combined by the
  model: a single parent/child passes through unchanged; several are
  channel-concatenated for a conv consumer (so `parent_shape` below is the
  COMBINED shape, which the builder computes from the specs).
* DIRECTION decides the op, not a preference. A node's top-down projection
  maps parent -> own, so:
    - parent spatially SMALLER than own (generative decoder, e.g. latent ->
      image): `ConvTranspose2d`, which upsamples;
    - parent spatially LARGER than (or equal to) own (supervised
      classifier, e.g. image -> feature map): strided `Conv2d`, which
      downsamples. A transposed conv CANNOT downsample, so it is simply the
      wrong tool there, not a weaker one.
  The bottom-up projection (child -> own) is the mirror image. The default
  `"auto"` picks from the shapes; `td_mode` / `bu_mode` ("conv" |
  "transpose") override it. The shape check below catches any mismatch.
* A dense (1-D) parent is supported: a learned `Linear` projects it to
  `prod(own_shape)` and the result is reshaped to `own_shape`. This is the
  usual "dense core -> conv decoder tail" boundary. Likewise a dense child
  for the bottom-up path.
* Both directions are checked at construction: the op's actual output
  shape must equal `own_shape`, otherwise a `ValueError` names the
  mismatch (kernel/stride/padding/output_padding are easy to get wrong).
* Not traceable (`supports_trace` stays False): the eligibility-trace
  update assumes a dense `outer(error, input)` weight gradient.
* For a clamped image node, set `act_fn="identity"` on its `NodeSpec` so
  the readout is linear, as in the dense observation layer.
* Outer skips (see `nodes/skip.py`): `skip_shape_td` / `skip_shape_bu` are the shapes of the combined skip
  source on the top-down / bottom-up path. The skip is added AFTER the activation,
  `pred = act(op(x)) + apply_skip(op_skip, skip_state, own_shape)`, mapped onto this node's `(C, H, W)` by
  `make_skip_op`: an identity when the shapes match, otherwise (by default) a learned 1x1 conv that strides DOWN
  for a top-down skip and a transposed conv that strides UP for a bottom-up one. A dense source is flattened and
  projected by a `Linear`. `skip_mode_td` / `skip_mode_bu` pick another mode ("gain", "pad", "random", ...).
"""

from math import prod
from typing import Callable, List, Optional, Tuple, Union, Dict

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .base import NodeBase, NodeInputs, NodePrediction, WeightEntry
from .activity_norm import apply_affine, make_activity_norms
from .modulation import HyperNet, default_mod_norm, validate_mod_norm
from .skip import make_skip_op, apply_skip

# Keys a NodeSpec.options dict may carry for this node (anything else is
# rejected by `from_spec`, so typos fail loudly instead of being ignored).
CONV_OPTION_KEYS = frozenset({
    "td_kernel_size", "td_stride", "td_padding", "td_output_padding", "td_mode",
    "bu_kernel_size", "bu_stride", "bu_padding", "bu_output_padding", "bu_mode",
})

TPCH_CONV_OPTION_KEYS = CONV_OPTION_KEYS | frozenset({
    "rec_kernel_size", "rec_padding", "use_parents_prev",
})

TPCH_CONV_MOD_OPTION_KEYS = frozenset({
    "mod_mode", "num_bases", "mod_norm", "mod_hidden", "mod_temperature",
})


_MODES = ("auto", "conv", "transpose")


def _conv_weight_entry(name: str, tag: str, weight: Array) -> WeightEntry:
    """Build a `WeightEntry` keeping `matrix` 2-D for backwards compatibility
    and exposing the live native tensor (e.g. 4-D conv kernel) via `tensor`."""
    return WeightEntry(
        name,
        tag,
        jnp.reshape(weight, (weight.shape[0], -1)),
        weight if weight.ndim > 2 else None,
    )


def _resolve_mode(mode: str, src_shape: Tuple[int, ...], own_shape: Tuple[int, ...], which: str) -> str:
    """"transpose" if the op must UPSAMPLE (own is spatially larger than its
    source on either axis), else "conv". Explicit modes pass through."""
    if mode not in _MODES:
        raise ValueError(f"{which}_mode must be one of {_MODES}, got {mode!r}")
    if mode != "auto":
        return mode
    return "transpose" if (own_shape[1] > src_shape[1] or own_shape[2] > src_shape[2]) else "conv"


def _same_padding(kernel_size: Union[int, Tuple[int, int]], which: str = "rec") -> Union[int, Tuple[int, int]]:
    """Compute symmetric 'same' padding for an odd kernel size (int or 2-tuple)."""
    if isinstance(kernel_size, int):
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(
                f"{which}_kernel_size must be a positive odd int for automatic 'same' padding, "
                f"got {kernel_size!r}; pass explicit {which}_padding for even kernels"
            )
        return (kernel_size - 1) // 2
    if isinstance(kernel_size, tuple) and len(kernel_size) == 2 and all(isinstance(k, int) for k in kernel_size):
        if any(k < 1 or k % 2 == 0 for k in kernel_size):
            raise ValueError(
                f"{which}_kernel_size entries must be positive odd ints for automatic 'same' padding, "
                f"got {kernel_size!r}; pass explicit {which}_padding for even kernels"
            )
        return ((kernel_size[0] - 1) // 2, (kernel_size[1] - 1) // 2)
    raise ValueError(f"{which}_kernel_size must be an int or 2-tuple of ints, got {kernel_size!r}")


def _make_spatial_op(
    src_shape: Tuple[int, ...],
    own_shape: Tuple[int, int, int],
    *,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]],
    padding: Union[str, int, Tuple[int, int]],
    output_padding: Union[str, int, Tuple[int, int]],
    mode: str,
    use_bias: bool,
    which: str,
    key: PRNGKeyArray,
) -> Union[eqx.nn.Linear, eqx.nn.Conv2d, eqx.nn.ConvTranspose2d]:
    """Construct a dense or spatial (`Conv2d` / `ConvTranspose2d`) op mapping
    `src_shape` -> `own_shape` and verify its exact output shape."""
    if len(src_shape) == 1:
        return eqx.nn.Linear(src_shape[0], prod(own_shape), use_bias=use_bias, key=key)
    resolved = _resolve_mode(mode, src_shape, own_shape, which)
    if resolved == "transpose":
        op = eqx.nn.ConvTranspose2d(
            in_channels=src_shape[0],
            out_channels=own_shape[0],
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            use_bias=use_bias,
            key=key,
        )
    else:
        if output_padding != 0 and output_padding != (0, 0):
            raise ValueError(
                f"{which}_output_padding only applies to a transposed (upsampling) {which} op"
            )
        op = eqx.nn.Conv2d(
            in_channels=src_shape[0],
            out_channels=own_shape[0],
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            use_bias=use_bias,
            key=key,
        )
    _check_conv_output(op, src_shape, own_shape, which)
    return op


def _check_conv_output(op, in_shape: Tuple[int, ...], expected: Tuple[int, ...], which: str) -> None:
    """Abstractly evaluate `op` on `in_shape` (no compute) and require the
    output shape to equal `expected`."""
    out = eqx.filter_eval_shape(op, jax.ShapeDtypeStruct(in_shape, jnp.float32)).shape
    if tuple(out) != tuple(expected):
        raise ValueError(
            f"PcnConvNode {which} op maps input shape {tuple(in_shape)} to {tuple(out)}, "
            f"which does not match own_shape {tuple(expected)}; adjust kernel_size / stride / "
            "padding / output_padding, or set the op's mode explicitly (mode='conv' downsamples, "
            "mode='transpose' upsamples)"
        )


class PcnConvNode(NodeBase):
    """Static conv node with top-down ("td") and optional bottom-up ("bu")
    projections.

    td = top-down: this node predicted from its parents
    bu = bottom-up: this node predicted from its children (only if `bidirectional`)

    Fields:
        op_td: `Linear` (dense parent), or for a conv parent `ConvTranspose2d`
            (upsampling) / `Conv2d` (downsampling), chosen by direction.
        op_bu: `Linear` (dense child), or for a conv child `Conv2d`
            (child larger) / `ConvTranspose2d` (child smaller); None unless
            `bidirectional`.
        own_shape, is_td_dense, is_bu_dense, bidirectional, td_act_fn,
        bu_act_fn: static metadata (hashable, resolved at trace time).
    """

    activity_norms: Dict[str, eqx.Module]          # activity normalisation targets (e.g. 'parents_curr') and Modules

    op_td: Optional[Union[eqx.nn.Linear, eqx.nn.ConvTranspose2d, eqx.nn.Conv2d]]
    op_bu: Optional[Union[eqx.nn.Conv2d, eqx.nn.ConvTranspose2d, eqx.nn.Linear]]
    op_skip_td: Optional[eqx.Module]
    op_skip_bu: Optional[eqx.Module]

    own_shape: Tuple[int, int, int] = eqx.field(static=True)
    is_td_dense: bool = eqx.field(static=True)
    is_bu_dense: bool = eqx.field(static=True)
    bidirectional: bool = eqx.field(static=True)
    has_skip_td: bool = eqx.field(static=True) # whether this node receives outer (i.e. external to act_fn) skip connection input in the top-down pathway
    has_skip_bu: bool = eqx.field(static=True) # same for bu pathway
    td_act_fn: Callable = eqx.field(static=True)
    bu_act_fn: Callable = eqx.field(static=True)

    def __init__(
        self,
        parent_shape: Tuple[int, ...],
        own_shape: Tuple[int, int, int],
        child_shape: Optional[Tuple[int, ...]] = None,
        # --- Parent (top-down / ConvTranspose) config ---
        td_kernel_size: int = 3,
        td_stride: int = 2,
        td_padding: Union[str, int] = 1,
        td_output_padding: Union[str, int] = 0,    # transpose mode only
        td_mode: str = "auto",                     # "auto" | "conv" | "transpose"
        # --- Child (bottom-up) config ---
        bu_kernel_size: int = 3,
        bu_stride: int = 2,
        bu_padding: Union[str, int] = 1,
        bu_output_padding: Union[str, int] = 0,    # transpose mode only
        bu_mode: str = "auto",
        td_act_fn: Callable = jnp.tanh,
        bu_act_fn: Callable = jnp.tanh,
        bidirectional: bool = False,
        activity_norm: Optional[str] = None,      # None | "rms": normalise incoming activities
        activity_norm_inputs: Optional[Tuple[str, ...]] = None,   #  e.g. 'parents_curr'
        skip_shape_td: Optional[Tuple[int, ...]] = None,
        skip_shape_bu: Optional[Tuple[int, ...]] = None,
        skip_mode_td: str = "auto",               # how the skip source is mapped onto this node (see nodes/skip.py)
        skip_mode_bu: str = "auto",
        skip_seed: int = 0,                       # only used by the frozen "random" skip mode
        *,
        key: PRNGKeyArray,
    ):
        parent_shape = None if parent_shape is None else tuple(parent_shape)
        own_shape = tuple(own_shape)
        if len(own_shape) != 3:
            raise ValueError(f"own_shape must be (C, H, W), got {own_shape}")
        if parent_shape is None and not bidirectional:
            raise ValueError("a node with no parent is predicted only from its children: it needs bidirectional=True")
        if parent_shape is not None and len(parent_shape) not in (1, 3):
            raise ValueError(f"parent_shape must be (D,) or (C, H, W), got {parent_shape}")
        if bidirectional:
            if child_shape is None:
                raise ValueError("bidirectional=True requires child_shape")
            child_shape = tuple(child_shape)
            if len(child_shape) not in (1, 3):
                raise ValueError(f"child_shape must be (D,) or (C, H, W), got {child_shape}")
        if skip_shape_td is not None and parent_shape is None:
            raise ValueError("skip_shape_td is added to the top-down prediction, but this node has no parent")
        if skip_shape_bu is not None and not bidirectional:
            raise ValueError("skip_shape_bu requires bidirectional=True")

        k_td = jr.fold_in(key, 0) 
        k_bu = jr.fold_in(key, 1)
        self.own_shape = own_shape
        self.td_act_fn = td_act_fn
        self.bu_act_fn = bu_act_fn
        self.bidirectional = bidirectional

        # 1. PARENT PROJECTION (top-down)
        self.is_td_dense = parent_shape is not None and len(parent_shape) == 1
        if parent_shape is None:                       # a parentless data root: bottom-up path only
            self.op_td = None
        elif self.is_td_dense:
            self.op_td = eqx.nn.Linear(parent_shape[0], prod(own_shape), use_bias=True, key=k_td)
        else:
            if _resolve_mode(td_mode, parent_shape, own_shape, "td") == "transpose":
                self.op_td = eqx.nn.ConvTranspose2d(
                    in_channels=parent_shape[0],
                    out_channels=own_shape[0],
                    kernel_size=td_kernel_size,
                    stride=td_stride,
                    padding=td_padding,
                    output_padding=td_output_padding,
                    key=k_td,
                )
            else:
                if td_output_padding != 0:
                    raise ValueError("td_output_padding only applies to a transposed (upsampling) top-down op")
                self.op_td = eqx.nn.Conv2d(
                    in_channels=parent_shape[0],
                    out_channels=own_shape[0],
                    kernel_size=td_kernel_size,
                    stride=td_stride,
                    padding=td_padding,
                    key=k_td,
                )
            _check_conv_output(self.op_td, parent_shape, own_shape, "top-down")

        # 2. CHILD PROJECTION (bottom-up)
        self.is_bu_dense = False
        self.op_bu = None
        if bidirectional:
            self.is_bu_dense = len(child_shape) == 1
            if self.is_bu_dense:
                self.op_bu = eqx.nn.Linear(child_shape[0], prod(own_shape), use_bias=True, key=k_bu)
            else:
                if _resolve_mode(bu_mode, child_shape, own_shape, "bu") == "transpose":
                    self.op_bu = eqx.nn.ConvTranspose2d(
                        in_channels=child_shape[0],
                        out_channels=own_shape[0],
                        kernel_size=bu_kernel_size,
                        stride=bu_stride,
                        padding=bu_padding,
                        output_padding=bu_output_padding,
                        key=k_bu,
                    )
                else:
                    if bu_output_padding != 0:
                        raise ValueError("bu_output_padding only applies to a transposed (upsampling) bottom-up op")
                    self.op_bu = eqx.nn.Conv2d(
                        in_channels=child_shape[0],
                        out_channels=own_shape[0],
                        kernel_size=bu_kernel_size,
                        stride=bu_stride,
                        padding=bu_padding,
                        key=k_bu,
                    )
                _check_conv_output(self.op_bu, child_shape, own_shape, "bottom-up")

        self.has_skip_td = skip_shape_td is not None
        self.op_skip_td = make_skip_op(skip_shape_td, own_shape, jr.fold_in(key, 2), mode=skip_mode_td, seed=skip_seed) if self.has_skip_td else None
        self.has_skip_bu = skip_shape_bu is not None
        self.op_skip_bu = make_skip_op(skip_shape_bu, own_shape, jr.fold_in(key, 3), mode=skip_mode_bu, seed=skip_seed + 1) if self.has_skip_bu else None

        # the norm exists exactly when its projection exists
        self.activity_norms = make_activity_norms(activity_norm, activity_norm_inputs, {
            "parents_curr":  parent_shape if self.op_td is not None else None,
            "children_curr": child_shape  if self.op_bu is not None else None,
            "skip_parents_curr":  tuple(skip_shape_td) if self.has_skip_td else None,       # outer skips: opt-in via the scope
            "skip_children_curr": tuple(skip_shape_bu) if self.has_skip_bu else None,
        })


    # ------------------------------------------------------------------ #
    # NodeBase interface
    # ------------------------------------------------------------------ #

    @property
    def state_shape(self) -> Tuple[int, ...]:
        return self.own_shape

    @property
    def prediction_keys(self) -> Tuple[str, ...]:
        keys = () if self.op_td is None else ("td",)
        return keys + ("bu",) if self.bidirectional else keys

    @property
    def needs_parents_curr(self) -> bool:
        return self.op_td is not None

    @property
    def needs_children(self) -> bool:
        return self.bidirectional

    @property
    def supports_bottom_up(self) -> bool:
        return True

    @property
    def provides_pre_activations(self) -> bool:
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

    def _project(self, op, x: Array, is_dense: bool) -> Array:
        """Apply `op` to `x`; a dense op's flat output is reshaped to
        `own_shape`."""
        pre = op(x)
        return jnp.reshape(pre, self.own_shape) if is_dense else pre

    def predict(self, inp: NodeInputs) -> NodePrediction:
        """Top-down prediction from `inp.parents_curr`, plus a bottom-up
        prediction from `inp.children_curr` if `bidirectional`. Each path
        also reports its pre-activation (for energies that need it)."""
        self.check_inputs(inp)

        predictions, pre_activations = {}, {}
        if self.op_td is not None:
            x_td = apply_affine(self.activity_norms, "parents_curr", inp.parents_curr)    # apply activity normalisation if specified
            pre_td = self._project(self.op_td, x_td, self.is_td_dense)
            pre_activations["td"] = pre_td
            pred_td = self.td_act_fn(pre_td)
            if self.has_skip_td:
                pred_td += apply_skip(self.op_skip_td, apply_affine(self.activity_norms, "skip_parents_curr", inp.skip_parents_curr), self.state_shape)
            predictions["td"] = pred_td
        if self.bidirectional:
            x_bu = apply_affine(self.activity_norms, "children_curr", inp.children_curr)
            pre_bu = self._project(self.op_bu, x_bu, self.is_bu_dense)
            pre_activations["bu"] = pre_bu
            pred_bu = self.bu_act_fn(pre_bu)
            if self.has_skip_bu:
                pred_bu += apply_skip(self.op_skip_bu, apply_affine(self.activity_norms, "skip_children_curr", inp.skip_children_curr), self.state_shape)
            predictions["bu"] = pred_bu
        return NodePrediction(predictions, pre_activations)

    def weight_entries(self) -> List[WeightEntry]:
        """Each projection's weight as a 2-D `(out, -1)` view, tagged "ff"
        (nothing here is recurrent), with the live 4-D conv kernel exposed
        via `WeightEntry.tensor` for spatial-aware orthogonality and spectral
        clipping. Biases are not included.
        """
        ops = ([("op_td", self.op_td)] if self.op_td is not None else []) + ([("op_bu", self.op_bu)] if self.op_bu is not None else [])
        entries = [
            _conv_weight_entry(f"{name}.weight", "ff", op.weight)
            for name, op in ops
        ]
        for name, op in (("op_skip_td", self.op_skip_td), ("op_skip_bu", self.op_skip_bu)):
            if isinstance(op, (eqx.nn.Linear, eqx.nn.Conv2d, eqx.nn.ConvTranspose2d)):    # Gain / pad / random: nothing to regularise
                entries.append(_conv_weight_entry(f"{name}.weight", "ff", op.weight))
        return entries


class TpchConvNode(NodeBase):
    """Temporal (recurrent) convolutional tPC-H node with top-down ("td")
    spatial recurrence + hierarchical parent projections, and optional
    bidirectional bottom-up ("bu") projection.

    Top-down prediction (matching `TpchHiddenNode` on 3-D `(C, H, W)` feature maps):

        pre_td = op_rec(own_prev)
                 [+ op_parents_prev(parents_prev)]
                 [+ op_parents_curr(parents_curr)]
        pred_td = td_act_fn(pre_td) [+ skip_td(skip_parents_curr)]

    Bottom-up prediction (only when `bidirectional=True`, matching `PcnConvNode`):

        pre_bu  = op_bu(children_curr)
        pred_bu = bu_act_fn(pre_bu) [+ skip_bu(skip_children_curr)]

    Conventions:
      * State shape is `(C, H, W)` — spatial layout is preserved end-to-end.
      * `op_rec` is a stride-1 `Conv2d` (`rec_kernel_size`, default `3`) mapping
        `(C, H, W) -> (C, H, W)`, providing translation-equivariant local
        spatiotemporal dynamics across the entire feature map.
      * `parent_shape` may be `None` (temporal conv root driven only by `op_rec`),
        1-D `(D,)` (dense parent such as a `tpch_control` core projected via
        `Linear` and reshaped), or 3-D `(C_p, H_p, W_p)` (upsampled via
        `ConvTranspose2d` or kept/downsampled via `Conv2d`, chosen by `td_mode`).
      * `child_shape` (when `bidirectional=True`) may be 3-D `(C_c, H_c, W_c)`
        (downsampled via strided `Conv2d` or upsampled via `ConvTranspose2d`) or
        1-D `(D,)` (dense child via `Linear`).
      * Optional 1-D `modulator_parents` (`modulator_size`) applies translation-
        equivariant per-channel FiLM gain modulation `(C, 1, 1)` to `own_prev`
        before `op_rec`, enabling Orthogonal DPC modulation over spatial dynamics.
      * `use_parents_prev=True` (default) includes the `Q s_{t-1}` term matching
        `TpchHiddenNode`; set `use_parents_prev=False` if attaching directly to a
        clamped parent (which keeps no previous state).
      * Not leaky (`supports_trace` stays False, matching `PcnConvNode`).
    """

    activity_norms: Dict[str, eqx.Module]

    op_rec: eqx.nn.Conv2d
    op_rec_bases: Optional[Tuple[eqx.nn.Conv2d, ...]]
    op_parents_prev: Optional[Union[eqx.nn.Linear, eqx.nn.ConvTranspose2d, eqx.nn.Conv2d]]
    op_parents_curr: Optional[Union[eqx.nn.Linear, eqx.nn.ConvTranspose2d, eqx.nn.Conv2d]]
    op_bu: Optional[Union[eqx.nn.Conv2d, eqx.nn.ConvTranspose2d, eqx.nn.Linear]]
    op_skip_td: Optional[eqx.Module]
    op_skip_bu: Optional[eqx.Module]
    mod_gain_net: Optional[HyperNet]

    own_shape: Tuple[int, int, int] = eqx.field(static=True)
    has_parent: bool = eqx.field(static=True)
    use_parents_prev: bool = eqx.field(static=True)
    is_td_dense: bool = eqx.field(static=True)
    is_bu_dense: bool = eqx.field(static=True)
    bidirectional: bool = eqx.field(static=True)
    has_skip_td: bool = eqx.field(static=True)
    has_skip_bu: bool = eqx.field(static=True)
    has_modulator: bool = eqx.field(static=True)
    mod_mode: str = eqx.field(static=True)
    num_bases: int = eqx.field(static=True)
    td_act_fn: Callable = eqx.field(static=True)
    bu_act_fn: Callable = eqx.field(static=True)

    def __init__(
        self,
        own_shape: Tuple[int, int, int],
        parent_shape: Optional[Tuple[int, ...]] = None,
        child_shape: Optional[Tuple[int, ...]] = None,
        # --- Recurrent (spatial t-1 -> t) config ---
        rec_kernel_size: Union[int, Tuple[int, int]] = 3,
        rec_padding: Optional[Union[str, int, Tuple[int, int]]] = None,
        use_parents_prev: bool = True,
        # --- Parent (top-down) config ---
        td_kernel_size: Union[int, Tuple[int, int]] = 3,
        td_stride: Union[int, Tuple[int, int]] = 2,
        td_padding: Union[str, int, Tuple[int, int]] = 1,
        td_output_padding: Union[str, int, Tuple[int, int]] = 0,
        td_mode: str = "auto",
        # --- Child (bottom-up) config ---
        bu_kernel_size: Union[int, Tuple[int, int]] = 3,
        bu_stride: Union[int, Tuple[int, int]] = 2,
        bu_padding: Union[str, int, Tuple[int, int]] = 1,
        bu_output_padding: Union[str, int, Tuple[int, int]] = 0,
        bu_mode: str = "auto",
        td_act_fn: Callable = jnp.tanh,
        bu_act_fn: Callable = jnp.tanh,
        bidirectional: bool = False,
        activity_norm: Optional[str] = None,
        activity_norm_inputs: Optional[Tuple[str, ...]] = None,
        skip_shape_td: Optional[Tuple[int, ...]] = None,
        skip_shape_bu: Optional[Tuple[int, ...]] = None,
        skip_mode_td: str = "auto",
        skip_mode_bu: str = "auto",
        skip_seed: int = 0,
        modulator_size: Optional[int] = None,
        mod_mode: str = "gain",
        num_bases: int = 4,
        mod_norm: Optional[str] = None,
        mod_hidden: Optional[int] = None,
        mod_temperature: float = 1.0,
        *,
        key: PRNGKeyArray,
    ):
        parent_shape = None if parent_shape is None else tuple(parent_shape)
        own_shape = tuple(own_shape)
        if len(own_shape) != 3 or any(not isinstance(d, int) or d <= 0 for d in own_shape):
            raise ValueError(f"own_shape must be (C, H, W) of positive ints, got {own_shape}")
        if parent_shape is not None and len(parent_shape) not in (1, 3):
            raise ValueError(f"parent_shape must be (D,) or (C, H, W), got {parent_shape}")
        if bidirectional:
            if child_shape is None:
                raise ValueError("bidirectional=True requires child_shape")
            child_shape = tuple(child_shape)
            if len(child_shape) not in (1, 3):
                raise ValueError(f"child_shape must be (D,) or (C, H, W), got {child_shape}")
        if skip_shape_bu is not None and not bidirectional:
            raise ValueError("skip_shape_bu requires bidirectional=True")
        if modulator_size is not None and modulator_size <= 0:
            raise ValueError(f"modulator_size must be positive when set, got {modulator_size}")
        if mod_mode not in ("gain", "basis"):
            raise ValueError(f"TpchConvNode mod_mode must be 'gain' or 'basis', got {mod_mode!r}")
        if num_bases < 1:
            raise ValueError(f"num_bases must be >= 1, got {num_bases!r}")

        k_rec, k_pp, k_pc, k_bu, k_skip_td, k_skip_bu, k_mod, k_bases = jr.split(key, 8)

        self.own_shape = own_shape
        self.has_parent = parent_shape is not None
        self.use_parents_prev = bool(use_parents_prev) and self.has_parent
        self.is_td_dense = self.has_parent and len(parent_shape) == 1
        self.bidirectional = bool(bidirectional)
        self.td_act_fn = td_act_fn
        self.bu_act_fn = bu_act_fn

        # 1. RECURRENT PROJECTION (same-grid spatial Conv2d)
        resolved_rec_pad = _same_padding(rec_kernel_size, "rec") if rec_padding is None else rec_padding
        self.op_rec = eqx.nn.Conv2d(
            in_channels=own_shape[0],
            out_channels=own_shape[0],
            kernel_size=rec_kernel_size,
            stride=1,
            padding=resolved_rec_pad,
            use_bias=not self.has_parent,
            key=k_rec,
        )
        _check_conv_output(self.op_rec, own_shape, own_shape, "recurrent")

        # 2. PARENT PROJECTIONS (top-down: parents_prev + parents_curr)
        if self.has_parent:
            self.op_parents_curr = _make_spatial_op(
                parent_shape,
                own_shape,
                kernel_size=td_kernel_size,
                stride=td_stride,
                padding=td_padding,
                output_padding=td_output_padding,
                mode=td_mode,
                use_bias=True,
                which="td",
                key=k_pc,
            )
            if self.use_parents_prev:
                self.op_parents_prev = _make_spatial_op(
                    parent_shape,
                    own_shape,
                    kernel_size=td_kernel_size,
                    stride=td_stride,
                    padding=td_padding,
                    output_padding=td_output_padding,
                    mode=td_mode,
                    use_bias=False,
                    which="td",
                    key=k_pp,
                )
            else:
                self.op_parents_prev = None
        else:
            self.op_parents_curr = None
            self.op_parents_prev = None

        # 3. CHILD PROJECTION (bottom-up)
        self.is_bu_dense = False
        self.op_bu = None
        if self.bidirectional:
            self.is_bu_dense = len(child_shape) == 1
            self.op_bu = _make_spatial_op(
                child_shape,
                own_shape,
                kernel_size=bu_kernel_size,
                stride=bu_stride,
                padding=bu_padding,
                output_padding=bu_output_padding,
                mode=bu_mode,
                use_bias=True,
                which="bu",
                key=k_bu,
            )

        # 4. OPTIONAL MODULATION: per-channel FiLM gain ("gain") OR fused K-basis spatial kernels ("basis")
        self.has_modulator = modulator_size is not None
        self.mod_mode = str(mod_mode)
        self.num_bases = int(num_bases)
        if self.has_modulator:
            resolved_norm = default_mod_norm(self.mod_mode) if mod_norm is None else mod_norm
            validate_mod_norm(self.mod_mode, resolved_norm)
            net_out = own_shape[0] if self.mod_mode == "gain" else self.num_bases
            self.mod_gain_net = HyperNet(
                modulator_size,
                net_out,
                hidden_dim=mod_hidden,
                norm=resolved_norm,
                temperature=mod_temperature,
                key=k_mod,
            )
            if self.mod_mode == "basis" and self.num_bases > 1:
                b_keys = jr.split(k_bases, self.num_bases - 1)
                self.op_rec_bases = tuple(
                    eqx.nn.Conv2d(
                        in_channels=own_shape[0],
                        out_channels=own_shape[0],
                        kernel_size=rec_kernel_size,
                        stride=1,
                        padding=resolved_rec_pad,
                        use_bias=False,
                        key=bk,
                    )
                    for bk in b_keys
                )
            else:
                self.op_rec_bases = None
        else:
            self.mod_gain_net = None
            self.op_rec_bases = None

        # 5. OUTER SKIP PROJECTIONS
        self.has_skip_td = skip_shape_td is not None
        self.op_skip_td = (
            make_skip_op(skip_shape_td, own_shape, k_skip_td, mode=skip_mode_td, seed=skip_seed)
            if self.has_skip_td else None
        )
        self.has_skip_bu = skip_shape_bu is not None
        self.op_skip_bu = (
            make_skip_op(skip_shape_bu, own_shape, k_skip_bu, mode=skip_mode_bu, seed=skip_seed + 1)
            if self.has_skip_bu else None
        )

        # 6. ACTIVITY NORMALISATION (per-channel Gain on spatial tensors, per-unit on 1-D)
        self.activity_norms = make_activity_norms(activity_norm, activity_norm_inputs, {
            "own_prev":           own_shape,
            "parents_prev":       parent_shape if self.op_parents_prev is not None else None,
            "parents_curr":       parent_shape if self.op_parents_curr is not None else None,
            "children_curr":      child_shape  if self.op_bu is not None else None,
            "skip_parents_curr":  tuple(skip_shape_td) if self.has_skip_td else None,
            "skip_children_curr": tuple(skip_shape_bu) if self.has_skip_bu else None,
            "modulator_curr":     (modulator_size,) if self.has_modulator else None,
        })

    # ------------------------------------------------------------------ #
    # NodeBase interface
    # ------------------------------------------------------------------ #

    @property
    def state_shape(self) -> Tuple[int, ...]:
        return self.own_shape

    @property
    def prediction_keys(self) -> Tuple[str, ...]:
        return ("td", "bu") if self.bidirectional else ("td",)

    @property
    def needs_own_prev(self) -> bool:
        return True

    @property
    def needs_parents_prev(self) -> bool:
        return self.use_parents_prev

    @property
    def needs_parents_curr(self) -> bool:
        return self.has_parent

    @property
    def needs_children(self) -> bool:
        return self.bidirectional

    @property
    def supports_bottom_up(self) -> bool:
        return True

    @property
    def provides_pre_activations(self) -> bool:
        return True

    @property
    def normed_inputs(self):
        return tuple(self.activity_norms)

    @property
    def needs_skip_parents_curr(self) -> bool:
        return self.has_skip_td

    @property
    def needs_skip_children_curr(self) -> bool:
        return self.has_skip_bu

    @property
    def needs_modulator_curr(self) -> bool:
        return self.has_modulator

    def _project(self, op, x: Array, is_dense: bool) -> Array:
        pre = op(x)
        return jnp.reshape(pre, self.own_shape) if is_dense else pre

    def predict(self, inp: NodeInputs) -> NodePrediction:
        """Top-down recurrent + hierarchical prediction, plus bottom-up
        prediction from `inp.children_curr` when `bidirectional=True`."""
        self.check_inputs(inp)

        predictions, pre_activations = {}, {}

        x_rec = apply_affine(self.activity_norms, "own_prev", inp.own_prev)
        if self.has_modulator:
            m = apply_affine(self.activity_norms, "modulator_curr", inp.modulator_curr)
            if self.mod_mode == "basis" and self.op_rec_bases is not None:
                # Convex/linear combination of K spatial kernels (basis 0 = op_rec, bases 1..K-1 = op_rec_bases)
                # fused into ONE Conv2d call; preserves spectral-clip norm bound <= spectral_clip_rec!
                w = self.mod_gain_net(m)  # (K,)
                k_stack = jnp.stack([self.op_rec.weight] + [b.weight for b in self.op_rec_bases], axis=0)
                w_eff = jnp.tensordot(w, k_stack, axes=([0], [0]))  # (C, C, kH, kW)
                eff_conv = eqx.tree_at(lambda c: c.weight, self.op_rec, w_eff)
                pre_td = eff_conv(x_rec)
            else:
                gain = jnp.reshape(self.mod_gain_net(m), (-1, 1, 1))
                pre_td = self.op_rec(gain * x_rec)
        else:
            pre_td = self.op_rec(x_rec)
        if self.op_parents_prev is not None:
            x_pp = apply_affine(self.activity_norms, "parents_prev", inp.parents_prev)
            pre_td = pre_td + self._project(self.op_parents_prev, x_pp, self.is_td_dense)
        if self.op_parents_curr is not None:
            x_pc = apply_affine(self.activity_norms, "parents_curr", inp.parents_curr)
            pre_td = pre_td + self._project(self.op_parents_curr, x_pc, self.is_td_dense)

        pre_activations["td"] = pre_td
        pred_td = self.td_act_fn(pre_td)
        if self.has_skip_td:
            pred_td = pred_td + apply_skip(
                self.op_skip_td,
                apply_affine(self.activity_norms, "skip_parents_curr", inp.skip_parents_curr),
                self.state_shape,
            )
        predictions["td"] = pred_td

        if self.bidirectional:
            x_bu = apply_affine(self.activity_norms, "children_curr", inp.children_curr)
            pre_bu = self._project(self.op_bu, x_bu, self.is_bu_dense)
            pre_activations["bu"] = pre_bu
            pred_bu = self.bu_act_fn(pre_bu)
            if self.has_skip_bu:
                pred_bu = pred_bu + apply_skip(
                    self.op_skip_bu,
                    apply_affine(self.activity_norms, "skip_children_curr", inp.skip_children_curr),
                    self.state_shape,
                )
            predictions["bu"] = pred_bu

        return NodePrediction(predictions, pre_activations)

    def weight_entries(self) -> List[WeightEntry]:
        """Return 2-D `(out, -1)` weight views (with live 4-D conv kernels
        exposed via `WeightEntry.tensor`): `op_rec` tagged `"rec"`,
        feedforward/bottom-up/skip projections tagged `"ff"`, plus any
        channel-wise modulator weights."""
        entries = [
            _conv_weight_entry("op_rec.weight", "rec", self.op_rec.weight),
        ]
        if self.op_rec_bases is not None:
            for k_idx, b_op in enumerate(self.op_rec_bases):
                entries.append(_conv_weight_entry(f"op_rec_bases.{k_idx}.weight", "rec", b_op.weight))
        for name, op in (
            ("op_parents_prev", self.op_parents_prev),
            ("op_parents_curr", self.op_parents_curr),
            ("op_bu", self.op_bu),
        ):
            if op is not None:
                entries.append(_conv_weight_entry(f"{name}.weight", "ff", op.weight))
        if self.mod_gain_net is not None:
            entries.extend(self.mod_gain_net.weight_entries("mod_gain_net"))
        for name, op in (("op_skip_td", self.op_skip_td), ("op_skip_bu", self.op_skip_bu)):
            if isinstance(op, (eqx.nn.Linear, eqx.nn.Conv2d, eqx.nn.ConvTranspose2d)):
                entries.append(_conv_weight_entry(f"{name}.weight", "ff", op.weight))
        return entries
