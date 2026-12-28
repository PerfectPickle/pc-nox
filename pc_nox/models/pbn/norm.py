"""pbn/norm.py

Extensible normalisation layers for Predictive Brain Networks.

Supports rank-agnostic 1-D `(C,)` and spatial N-D `(C, *spatial)` tensors:
  * `"batch"` : Exact batch normalisation over `batch_axis_name` via
                `jax.lax.pmean` (matching Vision PBN's BatchNorm + CPC setup),
                with an exact spatial/feature fallback when unbatched.
  * `"layer"` : Channel/feature layer normalisation.
  * `"group"` : Group normalisation (clamping group count to a divisor of `C`).
  * `"rms"`   : Channel/feature root-mean-square normalisation.
  * `"none"`  : Identity no-op.

Register custom norms via `@register_norm("my_norm")`.
"""

from typing import Callable, Dict, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array


class NormBase(eqx.Module):
    """Base interface for all PBN normalisation layers."""

    def __call__(self, x: Array, *, batch_axis_name: Optional[str] = None) -> Array:
        raise NotImplementedError


class IdentityNorm(NormBase):
    """No-op normalisation."""

    def __call__(self, x: Array, *, batch_axis_name: Optional[str] = None) -> Array:
        return x


class PbnBatchNorm(NormBase):
    """Stateless-friendly BatchNorm using exact `jax.lax.pmean` batch statistics.

    Operates on channel-first tensors of shape `(C,)` or `(C, *spatial)`:
      * When called inside `jax.vmap(..., axis_name=batch_axis_name)`, computes
        exact mean and variance over the batch and spatial axes via two-pass
        `pmean` (numerically stable, no catastrophic cancellation).
      * When called unbatched (`batch_axis_name=None`), normalises over spatial
        axes for spatial tensors `(C, *spatial)` or across channels for 1-D
        tensors `(C,)` so single-sample evaluation works without mutable state.

    Attributes:
        weight: Learnable per-channel affine scale $\\gamma$ of shape `(C,)`.
        bias: Learnable per-channel affine shift $\\beta$ of shape `(C,)`.
        eps: Numerical stability constant.
    """

    weight: Array
    bias: Array
    eps: float = eqx.field(static=True)

    def __init__(self, channels: int, eps: float = 1e-5):
        self.weight = jnp.ones((channels,), dtype=jnp.float32)
        self.bias = jnp.zeros((channels,), dtype=jnp.float32)
        self.eps = float(eps)

    def __call__(self, x: Array, *, batch_axis_name: Optional[str] = None) -> Array:
        spatial_axes = tuple(range(1, x.ndim))
        if batch_axis_name is not None:
            if spatial_axes:
                local_mean = jnp.mean(x, axis=spatial_axes, keepdims=True)
                mean = jax.lax.pmean(local_mean, axis_name=batch_axis_name)
                local_var = jnp.mean((x - mean) ** 2, axis=spatial_axes, keepdims=True)
                var = jax.lax.pmean(local_var, axis_name=batch_axis_name)
            else:
                mean = jax.lax.pmean(x, axis_name=batch_axis_name)
                var = jax.lax.pmean((x - mean) ** 2, axis_name=batch_axis_name)
        else:
            if spatial_axes:
                mean = jnp.mean(x, axis=spatial_axes, keepdims=True)
                var = jnp.mean((x - mean) ** 2, axis=spatial_axes, keepdims=True)
            else:
                mean = jnp.mean(x, keepdims=True)
                var = jnp.mean((x - mean) ** 2, keepdims=True)

        y = (x - mean) * jax.lax.rsqrt(var + self.eps)
        broadcast_shape = (-1,) + (1,) * (x.ndim - 1)
        return y * jnp.reshape(self.weight, broadcast_shape) + jnp.reshape(self.bias, broadcast_shape)


class PbnLayerNorm(NormBase):
    """Channel/feature LayerNorm over axis 0 (works identically for 1-D and N-D)."""

    weight: Array
    bias: Array
    eps: float = eqx.field(static=True)

    def __init__(self, channels: int, eps: float = 1e-5):
        self.weight = jnp.ones((channels,), dtype=jnp.float32)
        self.bias = jnp.zeros((channels,), dtype=jnp.float32)
        self.eps = float(eps)

    def __call__(self, x: Array, *, batch_axis_name: Optional[str] = None) -> Array:
        mean = jnp.mean(x, axis=0, keepdims=True)
        var = jnp.mean((x - mean) ** 2, axis=0, keepdims=True)
        y = (x - mean) * jax.lax.rsqrt(var + self.eps)
        broadcast_shape = (-1,) + (1,) * (x.ndim - 1)
        return y * jnp.reshape(self.weight, broadcast_shape) + jnp.reshape(self.bias, broadcast_shape)


class PbnGroupNorm(NormBase):
    """GroupNorm over channels (auto-selects largest divisor <= `groups`)."""

    weight: Array
    bias: Array
    groups: int = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(self, channels: int, groups: int = 8, eps: float = 1e-5):
        g = min(max(1, int(groups)), channels)
        while channels % g != 0:
            g -= 1
        self.weight = jnp.ones((channels,), dtype=jnp.float32)
        self.bias = jnp.zeros((channels,), dtype=jnp.float32)
        self.groups = g
        self.eps = float(eps)

    def __call__(self, x: Array, *, batch_axis_name: Optional[str] = None) -> Array:
        c = x.shape[0]
        spatial = x.shape[1:]
        grouped = jnp.reshape(x, (self.groups, c // self.groups, *spatial))
        reduce_axes = tuple(range(1, grouped.ndim))
        mean = jnp.mean(grouped, axis=reduce_axes, keepdims=True)
        var = jnp.mean((grouped - mean) ** 2, axis=reduce_axes, keepdims=True)
        normed = (grouped - mean) * jax.lax.rsqrt(var + self.eps)
        y = jnp.reshape(normed, x.shape)
        broadcast_shape = (-1,) + (1,) * (x.ndim - 1)
        return y * jnp.reshape(self.weight, broadcast_shape) + jnp.reshape(self.bias, broadcast_shape)


class PbnRMSNorm(NormBase):
    """Channel/feature RMSNorm over axis 0."""

    weight: Array
    eps: float = eqx.field(static=True)

    def __init__(self, channels: int, eps: float = 1e-6):
        self.weight = jnp.ones((channels,), dtype=jnp.float32)
        self.eps = float(eps)

    def __call__(self, x: Array, *, batch_axis_name: Optional[str] = None) -> Array:
        rms = jax.lax.rsqrt(jnp.mean(x * x, axis=0, keepdims=True) + self.eps)
        broadcast_shape = (-1,) + (1,) * (x.ndim - 1)
        return x * rms * jnp.reshape(self.weight, broadcast_shape)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

NormBuilder = Callable[[Tuple[int, ...]], NormBase]
NORM_REGISTRY: Dict[str, NormBuilder] = {}


def register_norm(name: str):
    """Decorator registering a normalisation builder `(shape) -> NormBase`."""
    def decorator(fn: NormBuilder) -> NormBuilder:
        if name in NORM_REGISTRY:
            raise ValueError(f"norm {name!r} already registered")
        NORM_REGISTRY[name] = fn
        return fn
    return decorator


@register_norm("none")
def _build_none_norm(shape: Tuple[int, ...]) -> NormBase:
    return IdentityNorm()


@register_norm("batch")
def _build_batch_norm(shape: Tuple[int, ...]) -> NormBase:
    return PbnBatchNorm(shape[0])


@register_norm("layer")
def _build_layer_norm(shape: Tuple[int, ...]) -> NormBase:
    return PbnLayerNorm(shape[0])


@register_norm("group")
def _build_group_norm(shape: Tuple[int, ...]) -> NormBase:
    return PbnGroupNorm(shape[0])


@register_norm("rms")
def _build_rms_norm(shape: Tuple[int, ...]) -> NormBase:
    return PbnRMSNorm(shape[0])


def build_norm(name: str, shape: Tuple[int, ...]) -> NormBase:
    """Instantiate a registered normalisation layer for `shape`."""
    try:
        return NORM_REGISTRY[name](shape)
    except KeyError:
        raise KeyError(
            f"unknown norm {name!r}; registered norms: {sorted(NORM_REGISTRY)}"
        ) from None
