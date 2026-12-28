r"""pbn/precision.py

Spatial & channel heteroscedastic precision heads and internal top-down
attentional salience generators for `PredictiveBrainNetwork` (PBN).

Extends `pc_nox.models.graph.precision.PrecisionHead` (which operates on 1-D
vectors or spatially pooled channel means) with:
  1. `SpatialPrecisionHead`: Lightweight 1x1 conv precision predictor for 3-D
     `(C, H, W)` feature maps outputting spatially resolved log-precision
     `(1, H_in, W_in)` (`"spatial"`) or `(C_in, H_in, W_in)` (`"spatial_channel"`)
     strictly bounded inside `(\pi_min, \pi_max)`.
  2. `resolve_pbn_precision_shape` / `build_pbn_precision_head`: Unified
     granularity dispatch across `"unit"`, `"channel"`, `"scalar"`, `"spatial"`,
     and `"spatial_channel"`.
  3. `compute_pbn_attention_gains`: Internal pure-JAX attentional precision
     generator combining surprise-precision salience and/or top-down goal /
     interoceptive gradient salience into mean-1 bounded gain maps
     `\gamma_l \in [\gamma_min, \gamma_max]` for forward perception and learning.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from pc_nox.models.graph.precision import PrecisionHead, _init_logit_bias, resolve_precision_shape

PBN_PRECISION_GRANULARITIES = ("unit", "channel", "scalar", "spatial", "spatial_channel")


def resolve_pbn_precision_shape(
    target_shape: Tuple[int, ...],
    granularity: str,
) -> Tuple[Tuple[int, ...], int]:
    """Resolve broadcastable log-precision output shape `(out_shape, out_dim)`.

    For 1-D targets, `"spatial"` and `"spatial_channel"` fall back cleanly to
    `"unit"`. For 3-D `(C, H, W)` targets:
      * `"spatial"`         -> `(1, H, W)` (shared spatial attention/precision map)
      * `"spatial_channel"` -> `(C, H, W)` (full per-channel spatial precision map)
    """
    if granularity not in PBN_PRECISION_GRANULARITIES:
        raise ValueError(
            f"precision_granularity must be one of {PBN_PRECISION_GRANULARITIES}, got {granularity!r}"
        )
    if granularity in ("unit", "channel", "scalar"):
        return resolve_precision_shape(target_shape, granularity)
    if len(target_shape) == 1:
        return resolve_precision_shape(target_shape, "unit")
    if len(target_shape) != 3:
        raise ValueError(
            f"precision_granularity={granularity!r} requires a 1-D or 3-D target_shape, got {target_shape}"
        )
    c_in, h_in, w_in = target_shape
    if granularity == "spatial":
        return (1, h_in, w_in), int(h_in * w_in)
    return (c_in, h_in, w_in), int(c_in * h_in * w_in)


class SpatialPrecisionHead(eqx.Module):
    r"""Lightweight spatially-resolved heteroscedastic precision head for 3-D PBN levels.

    Maps a level's posterior `posterior_l` (3-D `(C_post, H_post, W_post)` or
    1-D `(C_post,)`) to `(precision, log_precision)` of shape `(1, H_in, W_in)`
    (`"spatial"`) or `(C_in, H_in, W_in)` (`"spatial_channel"`) bounded strictly
    in $(\pi_{\min}, \pi_{\max})$ and initialised cleanly at $\pi_{\text{init}}$.
    """

    conv: Optional[eqx.nn.Conv2d]
    fc_grid: Optional[eqx.nn.Linear]
    out_shape: Tuple[int, int, int] = eqx.field(static=True)
    grid_shape: Optional[Tuple[int, int, int]] = eqx.field(static=True)
    rho_min: float = eqx.field(static=True)
    rho_max: float = eqx.field(static=True)
    stop_grad_to_source: bool = eqx.field(static=True)

    def __init__(
        self,
        source_shape: Tuple[int, ...],
        target_shape: Tuple[int, int, int],
        *,
        granularity: str = "spatial",
        precision_min: float = 0.05,
        precision_max: float = 20.0,
        precision_init: float = 1.0,
        stop_grad_to_source: bool = False,
        key: PRNGKeyArray,
    ):
        if len(target_shape) != 3:
            raise ValueError(f"SpatialPrecisionHead requires 3-D target_shape, got {target_shape}")
        if granularity not in ("spatial", "spatial_channel"):
            raise ValueError(f"granularity must be 'spatial' or 'spatial_channel', got {granularity!r}")
        c_in, h_in, w_in = target_shape
        out_c = 1 if granularity == "spatial" else int(c_in)
        self.out_shape = (out_c, int(h_in), int(w_in))
        self.rho_min = float(math.log(precision_min))
        self.rho_max = float(math.log(precision_max))
        self.stop_grad_to_source = bool(stop_grad_to_source)

        bias_val = _init_logit_bias(precision_init, precision_min, precision_max)
        k1, k2 = jr.split(key, 2)

        if len(source_shape) == 3:
            c_src = int(source_shape[0])
            conv = eqx.nn.Conv2d(c_src, out_c, kernel_size=1, use_bias=True, key=k1)
            lim = 0.05 / math.sqrt(max(c_src, 1))
            small_w = jr.uniform(k2, conv.weight.shape, minval=-lim, maxval=lim)
            init_b = jnp.full(conv.bias.shape, bias_val, dtype=jnp.float32)
            self.conv = eqx.tree_at(lambda l: (l.weight, l.bias), conv, (small_w, init_b))
            self.fc_grid = None
            self.grid_shape = None
        elif len(source_shape) == 1:
            c_src = int(source_shape[0])
            gh = min(4, int(h_in))
            gw = min(4, int(w_in))
            fc = eqx.nn.Linear(c_src, out_c * gh * gw, use_bias=True, key=k1)
            lim = 0.05 / math.sqrt(max(c_src, 1))
            small_w = jr.uniform(k2, fc.weight.shape, minval=-lim, maxval=lim)
            init_b = jnp.full(fc.bias.shape, bias_val, dtype=jnp.float32)
            self.conv = None
            self.fc_grid = eqx.tree_at(lambda l: (l.weight, l.bias), fc, (small_w, init_b))
            self.grid_shape = (out_c, gh, gw)
        else:
            raise ValueError(f"source_shape must be 1-D or 3-D, got {source_shape}")

    def __call__(self, posterior: Array) -> Tuple[Array, Array]:
        src = jax.lax.stop_gradient(posterior) if self.stop_grad_to_source else posterior
        if self.conv is not None:
            raw = self.conv(src)
        else:
            raw = jnp.reshape(self.fc_grid(jnp.reshape(src, (-1,))), self.grid_shape)
        if raw.shape[1:] != self.out_shape[1:]:
            raw = jax.image.resize(raw, self.out_shape, method="bilinear")
        log_prec = self.rho_min + (self.rho_max - self.rho_min) * jax.nn.sigmoid(raw)
        return jnp.exp(log_prec), log_prec


def build_pbn_precision_head(
    source_shape: Tuple[int, ...],
    target_shape: Tuple[int, ...],
    *,
    granularity: str = "channel",
    precision_min: float = 0.05,
    precision_max: float = 20.0,
    precision_init: float = 1.0,
    hidden_dim: Optional[int] = None,
    stop_grad_to_source: bool = False,
    key: PRNGKeyArray,
) -> Union[PrecisionHead, SpatialPrecisionHead]:
    """Build either a `SpatialPrecisionHead` (for 3-D spatial granularities) or `PrecisionHead`."""
    if granularity in ("spatial", "spatial_channel") and len(target_shape) == 3:
        return SpatialPrecisionHead(
            source_shape=source_shape,
            target_shape=target_shape,
            granularity=granularity,
            precision_min=precision_min,
            precision_max=precision_max,
            precision_init=precision_init,
            stop_grad_to_source=stop_grad_to_source,
            key=key,
        )
    eff_gran = "unit" if granularity in ("spatial", "spatial_channel") else granularity
    return PrecisionHead(
        in_dim=int(source_shape[0]),
        target_shape=target_shape,
        granularity=eff_gran,
        precision_min=precision_min,
        precision_max=precision_max,
        precision_init=precision_init,
        hidden_dim=hidden_dim,
        stop_grad_to_source=stop_grad_to_source,
        key=key,
    )


def resolve_level_attention(
    attention_gains: Optional[Union[Mapping[str, Union[Array, float]], Sequence[Optional[Union[Array, float]]]]],
    level_idx: int,
    level_name: str,
) -> Optional[Union[Array, float]]:
    """Resolve per-level attention gain from either a `Mapping[name -> gain]` or a `Sequence`."""
    if attention_gains is None:
        return None
    if isinstance(attention_gains, Mapping):
        return attention_gains.get(level_name, None)
    if 0 <= level_idx < len(attention_gains):
        return attention_gains[level_idx]
    return None


def _normalize_attention_map(
    salience: Array,
    *,
    gain_min: float = 0.5,
    gain_max: float = 2.0,
    temperature: float = 1.0,
    eps: float = 1e-6,
) -> Array:
    """Map non-negative salience tensor to a bounded, mean-1.0 attention gain map."""
    s = jnp.maximum(jnp.asarray(salience, dtype=jnp.float32), 0.0)
    mean_s = jnp.mean(s) + jnp.asarray(eps, dtype=jnp.float32)
    z = (s - mean_s) / (jnp.std(s) + jnp.asarray(eps, dtype=jnp.float32))
    # Smoothly map standardised salience into [gain_min, gain_max] centered at 1.0
    lo = float(gain_min)
    hi = float(gain_max)
    raw = lo + (hi - lo) * jax.nn.sigmoid(z / max(float(temperature), 1e-4))
    # Re-normalise gently toward unit mean while staying strictly inside [lo, hi]
    normed = raw / jnp.maximum(jnp.mean(raw), jnp.asarray(eps, dtype=jnp.float32))
    return jnp.clip(normed, lo, hi)


def compute_pbn_attention_gains(
    outputs,
    level_names: Sequence[str],
    *,
    goal_salience_fn: Optional[Callable[[Array], Array]] = None,
    x_curr: Optional[Array] = None,
    surprise_weight: float = 1.0,
    goal_weight: float = 1.0,
    gain_min: float = 0.5,
    gain_max: float = 2.0,
    temperature: float = 1.5,
    spatial_only_for_3d: bool = True,
) -> Dict[str, Array]:
    r"""Compute internal top-down + surprise-salience attentional precision gains.

    Generates a dictionary `{level_name: gain_map}` (all detached, strictly
    positive, mean-anchored near `1.0`, bounded in `[gain_min, gain_max]`) by
    fusing:
      1. **Precision-weighted prediction-error salience** at each level $l$:
         $s_l^{\text{surp}} = \hat{\pi}_l^{1/2} |z_l^{(t)} - \hat{z}_l^{(t-1)}|$.
      2. **Optional top-down goal / utility gradient salience** at sensory level 0
         when `goal_salience_fn(x) -> scalar` and `x_curr` are provided:
         $s_0^{\text{goal}} = |\nabla_{x} U_{\text{goal}}(x_t)|$, focusing
         sensory precision on goal-relevant spatial regions (e.g. road ahead).
    """
    gains: Dict[str, Array] = {}
    for i, name in enumerate(level_names):
        err = jax.lax.stop_gradient(outputs.prediction_errors[i])
        lp = jax.lax.stop_gradient(outputs.prior_log_precisions[i])
        prec_sqrt = jnp.exp(0.5 * lp)
        sal = float(surprise_weight) * (prec_sqrt * jnp.abs(err))

        if i == 0 and goal_salience_fn is not None and x_curr is not None and goal_weight > 0.0:
            x_in = jax.lax.stop_gradient(x_curr)
            g_sal = jnp.abs(jax.grad(goal_salience_fn)(x_in))
            g_scale = jnp.mean(g_sal) + 1e-6
            s_scale = jnp.mean(sal) + 1e-6
            sal = sal / s_scale + float(goal_weight) * (g_sal / g_scale)

        if spatial_only_for_3d and sal.ndim == 3:
            # Collapse channel axis to a clean (1, H, W) spatial attention map
            sal = jnp.mean(sal, axis=0, keepdims=True)
        gains[name] = jax.lax.stop_gradient(
            _normalize_attention_map(
                sal,
                gain_min=gain_min,
                gain_max=gain_max,
                temperature=temperature,
            )
        )
    return gains
