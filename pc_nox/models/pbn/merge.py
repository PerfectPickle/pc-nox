"""pbn/merge.py

Extensible Merge layers for PBN Prior fill-in and Posterior fill-in (Figure 1).

Both fill-in sites share the exact same signature:
    `merge(primary, secondary, *, key=None, inference=False) -> merged`
where `primary`, `secondary`, and `merged` all share `shape`:
  * At **Prior fill-in**: `primary` is bottom-up input $z_l^{(t)}$ and
    `secondary` is previous top-down prediction $\\hat{z}_l^{(t-1)}$.
  * At **Posterior fill-in**: `primary` is the memory-enriched encoder skip
    $c_l^{(t)}$ and `secondary` is the top-down decoder signal
    $\\hat{z}_{l+1}^{(t)}$ from the level above.

Built-in merge kinds (covering both the paper's variants and the Discussion's
suggested alternatives: precision weighting, gating, scaling):
  * `"pass_through"` / `"identity"`: returns `primary` unchanged (default prior
    fill-in in `PBN local gradients`, `PBN backprop`, `PBN backprop + local loss`).
  * `"subtract"`: `primary - secondary` (classic PC residual propagation in
    `PBN local gradients + subtract` and `PBN classic PC`).
  * `"add"`: `primary + secondary` (default posterior fill-in in all Figure 6
    variants).
  * `"weighted_add"`: learnable per-channel $\\alpha \\odot \\text{primary}
    + \\beta \\odot \\text{secondary}$.
  * `"gated"`: learned channel-wise sigmoid gate
    $g = \\sigma(W_p \\text{primary} + W_s \\text{secondary} + b)$,
    output $g \\odot \\text{primary} + (1 - g) \\odot \\text{secondary}$.
  * `"precision_weighted"`: learned positive precision modulation of the
    prediction error, $\\text{primary} + \\pi(\\text{secondary}) \\odot
    (\\text{secondary} - \\text{primary})$ (or residual scaling).
  * `"concat_proj"`: channel-wise linear projection of `[primary, secondary]`.

Register custom merges via `@register_merge("my_merge")`.
"""

from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray


def _channel_linear(weight: Array, bias: Optional[Array], x: Array) -> Array:
    """Apply a `(C_out, C_in)` linear projection along axis 0 for any tensor rank."""
    y = jnp.tensordot(weight, x, axes=([1], [0]))
    if bias is not None:
        y = y + jnp.reshape(bias, (-1,) + (1,) * (x.ndim - 1))
    return y


def _init_weight(in_c: int, out_c: int, key: PRNGKeyArray, scale: Optional[float] = None) -> Array:
    lim = (1.0 / max(in_c, 1) ** 0.5) if scale is None else float(scale)
    return jr.uniform(key, (out_c, in_c), minval=-lim, maxval=lim)


class MergeBase(eqx.Module):
    """Base interface for all PBN Prior/Posterior fill-in merge layers."""

    def __call__(
        self,
        primary: Array,
        secondary: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Array:
        raise NotImplementedError


class PassThroughMerge(MergeBase):
    """Returns `primary` unchanged (ignoring `secondary`)."""

    def __call__(
        self,
        primary: Array,
        secondary: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Array:
        return primary


class SubtractMerge(MergeBase):
    """Classic predictive-coding subtraction: `primary - secondary`."""

    def __call__(
        self,
        primary: Array,
        secondary: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Array:
        return primary - secondary


class AddMerge(MergeBase):
    """Elementwise addition: `primary + secondary`."""

    def __call__(
        self,
        primary: Array,
        secondary: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Array:
        return primary + secondary


class WeightedAddMerge(MergeBase):
    """Learnable per-channel weighted sum: `alpha * primary + beta * secondary`."""

    alpha: Array
    beta: Array

    def __init__(self, shape: Tuple[int, ...], init_alpha: float = 1.0, init_beta: float = 1.0):
        c = shape[0]
        self.alpha = jnp.full((c,), float(init_alpha), dtype=jnp.float32)
        self.beta = jnp.full((c,), float(init_beta), dtype=jnp.float32)

    def __call__(
        self,
        primary: Array,
        secondary: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Array:
        bshape = (-1,) + (1,) * (primary.ndim - 1)
        return (
            jnp.reshape(self.alpha, bshape) * primary
            + jnp.reshape(self.beta, bshape) * secondary
        )


class GatedMerge(MergeBase):
    """Learned channel-wise sigmoid gating between `primary` and `secondary`.

    Computes $g = \\sigma(W_p x_1 + W_s x_2 + b)$ along axis 0 and returns
    $g \\odot x_1 + (1 - g) \\odot x_2$.
    """

    w_primary: Array
    w_secondary: Array
    bias: Array

    def __init__(self, shape: Tuple[int, ...], *, key: PRNGKeyArray, init_bias: float = 0.0):
        c = shape[0]
        k1, k2 = jr.split(key, 2)
        self.w_primary = _init_weight(c, c, k1, scale=0.05)
        self.w_secondary = _init_weight(c, c, k2, scale=0.05)
        self.bias = jnp.full((c,), float(init_bias), dtype=jnp.float32)

    def __call__(
        self,
        primary: Array,
        secondary: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Array:
        gate_logits = (
            _channel_linear(self.w_primary, None, primary)
            + _channel_linear(self.w_secondary, self.bias, secondary)
        )
        g = jnn.sigmoid(gate_logits)
        return g * primary + (1.0 - g) * secondary


class PrecisionWeightedMerge(MergeBase):
    """Precision-weighted predictive interaction (Discussion, Gütlin et al. 2026).

    Computes a bounded positive per-channel precision gain
    $\\pi = \\sigma(W_p x_1 + W_s x_2 + b)$ and modulates `primary` by the
    precision-weighted prediction residual:
        $y = x_1 + \\pi \\odot (x_2 - x_1)$  (when `mode="interpolate"`)
    or
        $y = \\pi \\odot (x_1 - x_2)$       (when `mode="weighted_residual"`).
    """

    w_primary: Array
    w_secondary: Array
    bias: Array
    mode: str = eqx.field(static=True)

    def __init__(
        self,
        shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        mode: str = "interpolate",
        init_bias: float = -1.0,
    ):
        if mode not in ("interpolate", "weighted_residual"):
            raise ValueError(f"PrecisionWeightedMerge mode must be 'interpolate' or 'weighted_residual', got {mode!r}")
        c = shape[0]
        k1, k2 = jr.split(key, 2)
        self.w_primary = _init_weight(c, c, k1, scale=0.05)
        self.w_secondary = _init_weight(c, c, k2, scale=0.05)
        self.bias = jnp.full((c,), float(init_bias), dtype=jnp.float32)
        self.mode = mode

    def __call__(
        self,
        primary: Array,
        secondary: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Array:
        logits = (
            _channel_linear(self.w_primary, None, primary)
            + _channel_linear(self.w_secondary, self.bias, secondary)
        )
        prec = jnn.sigmoid(logits)
        if self.mode == "weighted_residual":
            return prec * (primary - secondary)
        return primary + prec * (secondary - primary)


class ConcatProjMerge(MergeBase):
    """Concatenates `[primary, secondary]` along channels and projects back to `C`."""

    weight: Array
    bias: Array

    def __init__(self, shape: Tuple[int, ...], *, key: PRNGKeyArray):
        c = shape[0]
        self.weight = _init_weight(2 * c, c, key)
        self.bias = jnp.zeros((c,), dtype=jnp.float32)

    def __call__(
        self,
        primary: Array,
        secondary: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Array:
        cat = jnp.concatenate([primary, secondary], axis=0)
        return _channel_linear(self.weight, self.bias, cat)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

MergeBuilder = Callable[[Tuple[int, ...], PRNGKeyArray, Mapping[str, Any]], MergeBase]
MERGE_REGISTRY: Dict[str, MergeBuilder] = {}


def register_merge(name: str):
    """Decorator registering a merge builder `(shape, key, options) -> MergeBase`."""
    def decorator(fn: MergeBuilder) -> MergeBuilder:
        if name in MERGE_REGISTRY:
            raise ValueError(f"merge {name!r} already registered")
        MERGE_REGISTRY[name] = fn
        return fn
    return decorator


@register_merge("pass_through")
def _build_pass_through(shape, key, opts) -> MergeBase:
    return PassThroughMerge()


@register_merge("identity")
def _build_identity_merge(shape, key, opts) -> MergeBase:
    return PassThroughMerge()


@register_merge("subtract")
def _build_subtract(shape, key, opts) -> MergeBase:
    return SubtractMerge()


@register_merge("add")
def _build_add(shape, key, opts) -> MergeBase:
    return AddMerge()


@register_merge("weighted_add")
def _build_weighted_add(shape, key, opts) -> MergeBase:
    return WeightedAddMerge(
        shape,
        init_alpha=opts.get("init_alpha", 1.0),
        init_beta=opts.get("init_beta", 1.0),
    )


@register_merge("gated")
def _build_gated(shape, key, opts) -> MergeBase:
    return GatedMerge(shape, key=key, init_bias=opts.get("init_bias", 0.0))


@register_merge("precision_weighted")
def _build_precision_weighted(shape, key, opts) -> MergeBase:
    return PrecisionWeightedMerge(
        shape,
        key=key,
        mode=opts.get("mode", "interpolate"),
        init_bias=opts.get("init_bias", -1.0),
    )


@register_merge("concat_proj")
def _build_concat_proj(shape, key, opts) -> MergeBase:
    return ConcatProjMerge(shape, key=key)


def build_merge(
    name: str,
    shape: Tuple[int, ...],
    *,
    key: PRNGKeyArray,
    options: Optional[Mapping[str, Any]] = None,
) -> MergeBase:
    """Instantiate a registered merge layer for `shape`."""
    try:
        builder = MERGE_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown merge {name!r}; registered merges: {sorted(MERGE_REGISTRY)}"
        ) from None
    return builder(shape, key, dict(options or {}))
