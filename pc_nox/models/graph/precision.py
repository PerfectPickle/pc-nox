r"""graph/precision.py

Heteroscedastic & attentional precision heads for `GraphModel` (Pillar 1).

Provides smoothly bounded, strictly positive precision prediction modules that
map any upstream node state(s) in `GraphModel` — whether an orthogonal static
`PcnNode`, a temporal `TpchControlNode`/`TpchHiddenNode`, a `DpcModulatorNode`,
or a node's own regular `parents` — to per-unit, per-channel, or scalar
prediction-error precisions $\boldsymbol{\pi}_{\ell, p}(c_t) \in (\pi_{\min}, \pi_{\max})$.

Mathematical formulation:
    Let $\rho_{\min} = \log \pi_{\min}$ and $\rho_{\max} = \log \pi_{\max}$.
    Given raw logits $u(c_t)$ produced by a linear projection or 2-layer
    LayerNorm+ELU MLP (or a static parameter vector when `in_dim == 0`),

    $$\rho(c_t) = \rho_{\min} + (\rho_{\max} - \rho_{\min})\,\sigma\big(u(c_t)\big),
      \qquad \pi_{\text{rel}}(c_t) = \exp\!\big(\rho(c_t)\big) \in (\pi_{\min}, \pi_{\max}).$$

    Paired with the Heteroscedastic Gaussian VFE energy (`"heteroscedastic_pc"` in
    `energies.py`):

    $$E_{\ell, p} = \frac{1}{2}\, w_{\ell, p}^{\text{base}} \sum_{i}
      \gamma_{\ell, p, i}^{\text{att}}
      \Big[\pi_{\text{rel}, i}\,(z_{\ell, i} - \mu_{\ell, p, i})^2 - \log \pi_{\text{rel}, i}\Big]$$

    Differentiating $E_{\ell, p}$:
      * w.r.t. $z_{\ell, i}$ yields precision-weighted prediction errors
        $w^{\text{base}} \gamma^{\text{att}}_i \pi_{\text{rel}, i} (z_{\ell, i} - \mu_{\ell, p, i})$.
      * w.r.t. $\rho_i$ yields $\tfrac{1}{2} w^{\text{base}} \gamma^{\text{att}}_i (\pi_{\text{rel}, i}\epsilon_i^2 - 1)$,
        with stationary point $\pi_{\text{rel}, i}^\star = 1 / \mathbb{E}[\epsilon_i^2]$
        smoothly clamped inside $(\pi_{\min}, \pi_{\max})$.
      * w.r.t. upstream precision-source state $c_t$ (when `stop_grad_to_source=False`)
        drives inference-time precision belief updating (Feldman & Friston, 2010).

Owned at the `GraphModel` level (`model.precision_heads`) so every `NodeBase`
subclass inherits heteroscedastic & attentional precision automatically with
zero overhead and full checkpoint backwards compatibility when unused.
"""

import math
import zlib
from math import prod
from typing import Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .nodes.base import NodeBase, WeightEntry

PRECISION_GRANULARITIES = ("unit", "channel", "scalar")
PRECISION_PATHS = ("td", "bu")


class PathPrecision(NamedTuple):
    r"""Decomposed precision bundle for one node and one prediction path.

    Attributes:
        base: Static / adaptive base pathway precision $w_{\ell, p}^{\text{base}}$
            (from `td_precision` / `bu_precision`, including adaptive DPC surprise
            relaxation when active).
        rel: Learned or context-inferred relative precision $\pi_{\text{rel}} \in (\pi_{\min}, \pi_{\max})$
            (scalar `1.0` when the node/path has no `PrecisionHead`).
        log_rel: $\log \pi_{\text{rel}}$, supplied directly by `PrecisionHead` to
            avoid redundant `log(exp(.))` evaluations (`0.0` when static).
        attn: External / top-down task-attentional gain $\gamma_{\text{att}} \ge 0$
            (default `1.0`). Scales the channel's influence on perception and
            learning without biasing $\pi_{\text{rel}}$'s noise variance estimate.
    """
    base: Union[float, Array] = 1.0
    rel: Union[float, Array] = 1.0
    log_rel: Union[float, Array] = 0.0
    attn: Union[float, Array] = 1.0

    @property
    def effective(self) -> Union[float, Array]:
        r"""Effective multiplicative precision $w_{\text{base}} \cdot \gamma_{\text{att}} \cdot \pi_{\text{rel}}$."""
        return self.base * self.attn * self.rel


def resolve_precision_shape(
    target_shape: Tuple[int, ...],
    granularity: str,
) -> Tuple[Tuple[int, ...], int]:
    """Compute `(out_shape, out_dim)` for a `PrecisionHead`.

    Args:
        target_shape: Shape of the target node state, e.g. `(D,)` or `(C, H, W)`.
        granularity: One of `"unit"`, `"channel"`, or `"scalar"`.

    Returns:
        `(out_shape, out_dim)` where `out_shape` broadcasts cleanly against
        `target_shape` and `out_dim` is the number of scalar log-precision outputs.
    """
    if granularity not in PRECISION_GRANULARITIES:
        raise ValueError(
            f"precision_granularity must be one of {PRECISION_GRANULARITIES}, got {granularity!r}"
        )
    if granularity == "scalar":
        return (), 1
    if granularity == "unit":
        return tuple(target_shape), int(prod(target_shape))
    # granularity == "channel"
    if len(target_shape) == 1:
        return (target_shape[0],), int(target_shape[0])
    if len(target_shape) == 3:
        return (target_shape[0], 1, 1), int(target_shape[0])
    raise ValueError(
        f"precision_granularity='channel' requires a 1-D or 3-D (C, H, W) target shape, "
        f"got {target_shape}"
    )


def _init_logit_bias(precision_init: float, precision_min: float, precision_max: float) -> float:
    """Compute sigmoid logit bias so `PrecisionHead` starts at `precision_init`."""
    rho_min = math.log(precision_min)
    rho_max = math.log(precision_max)
    rho_init = math.log(precision_init)
    frac = (rho_init - rho_min) / (rho_max - rho_min)
    frac = min(max(frac, 1e-6), 1.0 - 1e-6)
    return math.log(frac / (1.0 - frac))


def _small_uniform(key: PRNGKeyArray, out_dim: int, in_dim: int) -> Array:
    """Small uniform init so initial precisions stay tightly centered at `precision_init`."""
    lim = 0.05 / math.sqrt(in_dim)
    return jr.uniform(key, (out_dim, in_dim), minval=-lim, maxval=lim)


class PrecisionHead(eqx.Module):
    r"""Smoothly bounded heteroscedastic or static precision predictor.

    Maps a flattened 1-D context vector $c \in \mathbb{R}^{d_{\text{in}}}$ (from
    arbitrary `precision_parents` nodes) to `(precision, log_precision)` bounded
    strictly in $(\pi_{\min}, \pi_{\max})$. When `in_dim == 0`, acts as a
    bounded static (homoscedastic) learnable log-precision parameter.

    Attributes:
        raw_param: Trainable raw logit vector when `in_dim == 0`; else `None`.
        op_in: Input projection when `in_dim > 0`; else `None`.
        layer_norm: LayerNorm in 2-layer MLP mode (`hidden_dim` set); else `None`.
        op_out: Output projection in 2-layer MLP mode; else `None`.
        in_dim: Flattened input context dimension (`0` = static learnable precision).
        out_dim: Number of predicted precision entries.
        out_shape: Broadcastable output shape matching `target_shape`.
        hidden_dim: Optional MLP hidden width (`None` = single linear projection).
        rho_min: $\log \pi_{\min}$.
        rho_max: $\log \pi_{\max}$.
        stop_grad_to_source: If True, blocks settling/learning gradients from
            flowing back into the upstream precision-source state $c_t$.
    """

    raw_param: Optional[Array]
    op_in: Optional[eqx.nn.Linear]
    layer_norm: Optional[eqx.nn.LayerNorm]
    op_out: Optional[eqx.nn.Linear]

    in_dim: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    out_shape: Tuple[int, ...] = eqx.field(static=True)
    hidden_dim: Optional[int] = eqx.field(static=True)
    rho_min: float = eqx.field(static=True)
    rho_max: float = eqx.field(static=True)
    stop_grad_to_source: bool = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        target_shape: Tuple[int, ...],
        *,
        granularity: str = "unit",
        precision_min: float = 0.05,
        precision_max: float = 20.0,
        precision_init: float = 1.0,
        hidden_dim: Optional[int] = None,
        stop_grad_to_source: bool = False,
        key: PRNGKeyArray,
    ):
        if in_dim < 0:
            raise ValueError(f"in_dim must be >= 0, got {in_dim}")
        if not (math.isfinite(precision_min) and math.isfinite(precision_max) and 0.0 < precision_min < precision_max):
            raise ValueError(
                f"precision bounds must satisfy 0 < precision_min < precision_max, "
                f"got ({precision_min}, {precision_max})"
            )
        if not (math.isfinite(precision_init) and precision_min < precision_init < precision_max):
            raise ValueError(
                f"precision_init ({precision_init}) must lie strictly inside "
                f"(precision_min={precision_min}, precision_max={precision_max})"
            )
        if hidden_dim is not None and (isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0):
            raise ValueError(f"precision_hidden must be None or a positive int, got {hidden_dim!r}")

        out_shape, out_dim = resolve_precision_shape(target_shape, granularity)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.out_shape = out_shape
        self.hidden_dim = hidden_dim
        self.rho_min = float(math.log(precision_min))
        self.rho_max = float(math.log(precision_max))
        self.stop_grad_to_source = bool(stop_grad_to_source)

        bias_val = _init_logit_bias(precision_init, precision_min, precision_max)
        init_bias = jnp.full((self.out_dim,), bias_val, dtype=jnp.float32)

        if self.in_dim == 0:
            self.raw_param = init_bias
            self.op_in = None
            self.layer_norm = None
            self.op_out = None
        elif hidden_dim is None:
            k1, k2 = jr.split(key, 2)
            op = eqx.nn.Linear(self.in_dim, self.out_dim, use_bias=True, key=k1)
            small_w = _small_uniform(k2, self.out_dim, self.in_dim)
            self.raw_param = None
            self.op_in = eqx.tree_at(lambda l: (l.weight, l.bias), op, (small_w, init_bias))
            self.layer_norm = None
            self.op_out = None
        else:
            k1, k2, k3 = jr.split(key, 3)
            op1 = eqx.nn.Linear(self.in_dim, hidden_dim, use_bias=True, key=k1)
            self.op_in = eqx.tree_at(lambda l: l.bias, op1, jnp.zeros((hidden_dim,)))
            self.layer_norm = eqx.nn.LayerNorm(hidden_dim)
            op2 = eqx.nn.Linear(hidden_dim, self.out_dim, use_bias=True, key=k2)
            small_w = _small_uniform(k3, self.out_dim, hidden_dim)
            self.op_out = eqx.tree_at(lambda l: (l.weight, l.bias), op2, (small_w, init_bias))
            self.raw_param = None

    def __call__(self, context: Optional[Array] = None) -> Tuple[Array, Array]:
        """Predict `(precision, log_precision)` shaped `self.out_shape`.

        Args:
            context: Flattened 1-D context array of length `in_dim` when
                `in_dim > 0`, or `None` when `in_dim == 0` (static mode).

        Returns:
            Tuple `(precision, log_precision)` with `precision = exp(log_precision)`
            strictly inside `(exp(rho_min), exp(rho_max))`.
        """
        if self.in_dim == 0:
            raw = self.raw_param
        else:
            if context is None:
                raise ValueError("PrecisionHead with in_dim > 0 requires a context array")
            c = jax.lax.stop_gradient(context) if self.stop_grad_to_source else context
            if self.hidden_dim is None:
                raw = self.op_in(c)
            else:
                h = jax.nn.elu(self.layer_norm(self.op_in(c)))
                raw = self.op_out(h)

        log_prec = self.rho_min + (self.rho_max - self.rho_min) * jax.nn.sigmoid(raw)
        if self.out_shape == ():
            log_prec = jnp.squeeze(log_prec, axis=0)
        else:
            log_prec = jnp.reshape(log_prec, self.out_shape)
        return jnp.exp(log_prec), log_prec

    def weight_entries(self, prefix: str) -> List[WeightEntry]:
        """Return 2-D weight matrices (`tag='ff'`) for L2 weight decay."""
        entries: List[WeightEntry] = []
        if self.op_in is not None:
            entries.append(WeightEntry(f"{prefix}.op_in.weight", "ff", self.op_in.weight))
        if self.op_out is not None:
            entries.append(WeightEntry(f"{prefix}.op_out.weight", "ff", self.op_out.weight))
        return entries


def resolved_precision_paths(spec) -> Tuple[str, ...]:
    """Return the active learned-precision paths for `spec`.

    When `spec.precision_paths` is explicitly set, returns it directly.
    When `spec.precision_parents` is non-empty and `spec.precision_paths` is
    empty, defaults to `("td",)`. Otherwise returns `()`.
    """
    if spec.precision_paths:
        return spec.precision_paths
    if spec.precision_parents:
        return ("td",)
    return ()


def build_precision_heads(
    config,
    nodes: Mapping[str, NodeBase],
    key: PRNGKeyArray,
) -> Dict[str, Dict[str, PrecisionHead]]:
    """Build `PrecisionHead` modules for every opted-in node and path.

    Returns `{}` when no node uses heteroscedastic/learned precision, ensuring
    zero extra pytree leaves and exact backwards compatibility with checkpoints.
    """
    heads: Dict[str, Dict[str, PrecisionHead]] = {}
    for spec in config.node_specs:
        paths = resolved_precision_paths(spec)
        if not paths:
            continue
        in_dim = sum(int(prod(config.spec(p).shape)) for p in spec.precision_parents)
        gran = config.get(spec, "precision_granularity")
        p_min = config.get(spec, "precision_min")
        p_max = config.get(spec, "precision_max")
        p_hid = config.get(spec, "precision_hidden")
        p_sg = config.get(spec, "precision_stop_grad_to_source")

        node_heads: Dict[str, PrecisionHead] = {}
        for path in paths:
            h_key = jr.fold_in(key, zlib.crc32(f"prec:{spec.name}:{path}".encode()))
            node_heads[path] = PrecisionHead(
                in_dim=in_dim,
                target_shape=spec.shape,
                granularity=gran,
                precision_min=p_min,
                precision_max=p_max,
                precision_init=config.precision_init,
                hidden_dim=p_hid,
                stop_grad_to_source=p_sg,
                key=h_key,
            )
        heads[spec.name] = node_heads
    return heads
