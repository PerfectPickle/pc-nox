"""pbn/memory.py

Extensible recurrent memory cells for PBN's posterior pathway (Figure 1).

Each memory cell implements:
    `cell(x, h_prev, *, key=None, inference=False) -> (out, h_next)`
and pairs with a registered `state_shape(latent_shape, options)` helper so
`PredictiveBrainNetwork.zero_activities(config)` can construct matching zero
state skeletons from `PbnConfig` alone (required for `ModelBase` checkpointing).

Built-in memory kinds:
  * `"cgc"`  : Continuous Gated Cell (Gütlin et al., 2026, Methods p. 16):
               projects `x` along axis 0 into a `mem_dim` (default 32) memory
               state, updates $h_t = (1 - g) \\odot h_{t-1} + g \\odot u_t$
               with a learned sigmoid gate $g = \\sigma(W_g [h_{t-1}, u_t] + b_g)$,
               projects $h_t$ back to the input channel space, and adds
               residually: $y_t = x_t + W_{\\text{out}} h_t + b_{\\text{out}}$.
               Works uniformly for 1-D `(D,)`, 2-D `(C, L)`, and 3-D `(C, H, W)`.
  * `"gru"`  : Channel-wise GRU cell with optional residual connection.
  * `"none"` / `"identity"`: Stateless pass-through (used in `PBN classic PC`).

Register custom memory cells via `@register_memory("my_cell", state_shape=...)`.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import equinox as eqx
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


class MemoryCellBase(eqx.Module):
    """Base interface for all PBN posterior-pathway memory cells."""

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        raise NotImplementedError


class IdentityMemory(MemoryCellBase):
    """Stateless pass-through memory cell (used in `PBN classic PC`)."""

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        return x, h_prev


class ContinuousGatedCell(MemoryCellBase):
    """Continuous Gated Cell (CGC; Gütlin et al., 2026, Methods p. 16).

    Projects the current encoder representation along axis 0 into a compact
    `mem_dim`-dimensional memory state (default 32), updates the state via a
    learned sigmoid gate from `[h_prev, x_proj]`, projects the updated memory
    back into the input channel space, and adds it residually to `x`.

    Works rank-agnostically on `(D,)`, `(C, L)`, and `(C, H, W)` tensors,
    preserving any spatial dimensions in the memory state `(mem_dim, *spatial)`.
    """

    w_in: Array
    b_in: Array
    w_gate_h: Array
    w_gate_x: Array
    b_gate: Array
    w_out: Array
    b_out: Array
    residual: bool = eqx.field(static=True)

    def __init__(
        self,
        latent_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        mem_dim: int = 32,
        residual: bool = True,
        gate_bias_init: float = 0.0,
    ):
        c = latent_shape[0]
        m = int(mem_dim)
        if m <= 0:
            raise ValueError(f"mem_dim must be positive, got {mem_dim!r}")
        k_in, k_gh, k_gx, k_out = jr.split(key, 4)
        self.w_in = _init_weight(c, m, k_in)
        self.b_in = jnp.zeros((m,), dtype=jnp.float32)
        self.w_gate_h = _init_weight(m, m, k_gh)
        self.w_gate_x = _init_weight(m, m, k_gx)
        self.b_gate = jnp.full((m,), float(gate_bias_init), dtype=jnp.float32)
        # Small output init keeps initial residual perturbation gentle.
        self.w_out = _init_weight(m, c, k_out, scale=0.1 / (m ** 0.5))
        self.b_out = jnp.zeros((c,), dtype=jnp.float32)
        self.residual = bool(residual)

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        x_proj = _channel_linear(self.w_in, self.b_in, x)
        gate = jnn.sigmoid(
            _channel_linear(self.w_gate_h, None, h_prev)
            + _channel_linear(self.w_gate_x, self.b_gate, x_proj)
        )
        h_next = (1.0 - gate) * h_prev + gate * x_proj
        delta = _channel_linear(self.w_out, self.b_out, h_next)
        out = (x + delta) if self.residual else delta
        return out, h_next


class ChannelGRUCell(MemoryCellBase):
    """Rank-agnostic channel-wise GRU memory cell with residual output projection."""

    w_in: Array
    b_in: Array
    w_z_x: Array
    w_z_h: Array
    b_z: Array
    w_r_x: Array
    w_r_h: Array
    b_r: Array
    w_n_x: Array
    w_n_h: Array
    b_n: Array
    w_out: Array
    b_out: Array
    residual: bool = eqx.field(static=True)

    def __init__(
        self,
        latent_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        mem_dim: int = 32,
        residual: bool = True,
    ):
        c = latent_shape[0]
        m = int(mem_dim)
        if m <= 0:
            raise ValueError(f"mem_dim must be positive, got {mem_dim!r}")
        keys = jr.split(key, 8)
        self.w_in = _init_weight(c, m, keys[0])
        self.b_in = jnp.zeros((m,), dtype=jnp.float32)
        self.w_z_x = _init_weight(m, m, keys[1])
        self.w_z_h = _init_weight(m, m, keys[2])
        self.b_z = jnp.zeros((m,), dtype=jnp.float32)
        self.w_r_x = _init_weight(m, m, keys[3])
        self.w_r_h = _init_weight(m, m, keys[4])
        self.b_r = jnp.zeros((m,), dtype=jnp.float32)
        self.w_n_x = _init_weight(m, m, keys[5])
        self.w_n_h = _init_weight(m, m, keys[6])
        self.b_n = jnp.zeros((m,), dtype=jnp.float32)
        self.w_out = _init_weight(m, c, keys[7], scale=0.1 / (m ** 0.5))
        self.b_out = jnp.zeros((c,), dtype=jnp.float32)
        self.residual = bool(residual)

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        u = _channel_linear(self.w_in, self.b_in, x)
        z = jnn.sigmoid(_channel_linear(self.w_z_x, None, u) + _channel_linear(self.w_z_h, self.b_z, h_prev))
        r = jnn.sigmoid(_channel_linear(self.w_r_x, None, u) + _channel_linear(self.w_r_h, self.b_r, h_prev))
        n = jnp.tanh(_channel_linear(self.w_n_x, None, u) + _channel_linear(self.w_n_h, self.b_n, r * h_prev))
        h_next = (1.0 - z) * h_prev + z * n
        delta = _channel_linear(self.w_out, self.b_out, h_next)
        out = (x + delta) if self.residual else delta
        return out, h_next


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

MemoryBuilderFn = Callable[[Tuple[int, ...], PRNGKeyArray, Mapping[str, Any]], MemoryCellBase]
MemoryShapeFn = Callable[[Tuple[int, ...], Mapping[str, Any]], Tuple[int, ...]]


@dataclass(frozen=True)
class MemoryEntry:
    """Registered memory cell builder paired with its hidden-state shape rule."""

    build: MemoryBuilderFn
    state_shape: MemoryShapeFn


MEMORY_REGISTRY: Dict[str, MemoryEntry] = {}


def register_memory(name: str, *, state_shape: MemoryShapeFn):
    """Decorator registering a memory cell builder and its hidden-state shape rule."""
    def decorator(fn: MemoryBuilderFn) -> MemoryBuilderFn:
        if name in MEMORY_REGISTRY:
            raise ValueError(f"memory {name!r} already registered")
        MEMORY_REGISTRY[name] = MemoryEntry(build=fn, state_shape=state_shape)
        return fn
    return decorator


def _none_state_shape(latent_shape: Tuple[int, ...], opts: Mapping[str, Any]) -> Tuple[int, ...]:
    return (0,)


def _channel_state_shape(latent_shape: Tuple[int, ...], opts: Mapping[str, Any]) -> Tuple[int, ...]:
    mem_dim = int(opts.get("mem_dim", 32))
    return (mem_dim, *latent_shape[1:])


@register_memory("none", state_shape=_none_state_shape)
def _build_none_memory(latent_shape, key, opts) -> MemoryCellBase:
    return IdentityMemory()


@register_memory("identity", state_shape=_none_state_shape)
def _build_identity_memory(latent_shape, key, opts) -> MemoryCellBase:
    return IdentityMemory()


@register_memory("cgc", state_shape=_channel_state_shape)
def _build_cgc(latent_shape, key, opts) -> MemoryCellBase:
    return ContinuousGatedCell(
        latent_shape,
        key=key,
        mem_dim=opts.get("mem_dim", 32),
        residual=opts.get("residual", True),
        gate_bias_init=opts.get("gate_bias_init", 0.0),
    )


@register_memory("gru", state_shape=_channel_state_shape)
def _build_gru(latent_shape, key, opts) -> MemoryCellBase:
    return ChannelGRUCell(
        latent_shape,
        key=key,
        mem_dim=opts.get("mem_dim", 32),
        residual=opts.get("residual", True),
    )


def memory_state_shape(
    name: str,
    latent_shape: Tuple[int, ...],
    options: Optional[Mapping[str, Any]] = None,
) -> Tuple[int, ...]:
    """Return the hidden-state shape for a registered memory cell."""
    try:
        entry = MEMORY_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown memory {name!r}; registered memories: {sorted(MEMORY_REGISTRY)}"
        ) from None
    return entry.state_shape(latent_shape, dict(options or {}))


def build_memory(
    name: str,
    latent_shape: Tuple[int, ...],
    *,
    key: PRNGKeyArray,
    options: Optional[Mapping[str, Any]] = None,
) -> MemoryCellBase:
    """Instantiate a registered memory cell for `latent_shape`."""
    try:
        entry = MEMORY_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown memory {name!r}; registered memories: {sorted(MEMORY_REGISTRY)}"
        ) from None
    return entry.build(latent_shape, key, dict(options or {}))
