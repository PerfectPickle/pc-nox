"""pbn/losses.py

Extensible predictive loss functions and encoder regularisers for PBNs
(Gütlin, Auksztulewicz, & Doerig, 2026, Methods p. 15).

Pairwise predictive losses (`LOSS_REGISTRY`, `@register_loss`):
    Signature: `loss_fn(pred, target, **options) -> scalar Array`
    Inputs `pred` and `target` have shape `(B, T, *feat_shape)`.
  * `"cpc"`   : Contrastive Predictive Coding / InfoNCE (Oord et al., 2018),
                supporting `similarity` (`"cosine"`, `"scaled_dot"`, `"dot"`),
                `temperature`, `negatives` (`"batch_and_time"`, `"batch"`,
                `"time"`), and optional `symmetric=True`.
  * `"mse"`   : Mean squared error (used at level 0 for pixel prediction and
                at all levels in `PBN classic PC`).
  * `"mae"`   : Mean absolute error.
  * `"huber"` : Smooth L1 / Huber loss (`delta`).
  * `"cosine"`: Mean cosine distance `1 - cos(pred, target)`.
  * `"none"`  : Zero loss (used on intermediate levels of `PBN backprop` and
                all levels of `PBN untrained`).

Encoder regularisers (`ENC_REG_REGISTRY`, `@register_encoder_reg`):
    Signature: `reg_fn(z, **options) -> scalar Array`
    Input `z` has shape `(B, T, *feat_shape)`.
  * `"none"`      : Zero.
  * `"l1"`        : Mean L1 activity sparsity.
  * `"l2"`        : Mean L2 activity magnitude.
  * `"covariance"`: VICReg-style off-diagonal covariance penalty.
  * `"variance"`  : VICReg-style hinge variance floor (`gamma`, `eps`).
"""

from typing import Any, Callable, Dict, Mapping, Optional

import jax
import jax.nn as jnn
import jax.numpy as jnp
import optax
from jaxtyping import Array, PRNGKeyArray

from .sigreg import batched_sigreg

LossFn = Callable[..., Array]
EncoderRegFn = Callable[..., Array]

LOSS_REGISTRY: Dict[str, LossFn] = {}
ENC_REG_REGISTRY: Dict[str, EncoderRegFn] = {}


def register_loss(name: str):
    """Decorator registering a pairwise predictive loss `(pred, target, **opts) -> scalar`."""
    def decorator(fn: LossFn) -> LossFn:
        if name in LOSS_REGISTRY:
            raise ValueError(f"loss {name!r} already registered")
        LOSS_REGISTRY[name] = fn
        return fn
    return decorator


def register_encoder_reg(name: str):
    """Decorator registering an encoder regulariser `(z, **opts) -> scalar`."""
    def decorator(fn: EncoderRegFn) -> EncoderRegFn:
        if name in ENC_REG_REGISTRY:
            raise ValueError(f"encoder regulariser {name!r} already registered")
        ENC_REG_REGISTRY[name] = fn
        return fn
    return decorator


def _flatten_features(x: Array) -> Array:
    """Flatten `(B, T, *feat_shape)` -> `(B, T, D)`."""
    return jnp.reshape(x, (x.shape[0], x.shape[1], -1))


def _infonce_from_pairs(
    p: Array,
    t: Array,
    *,
    temperature: float,
    similarity: str,
    symmetric: bool,
    eps: float,
) -> Array:
    """InfoNCE loss on paired matrices `p, t` of shape `(N, D)`."""
    n, d = p.shape
    if similarity == "cosine":
        p_norm = p * jax.lax.rsqrt(jnp.sum(p * p, axis=-1, keepdims=True) + eps)
        t_norm = t * jax.lax.rsqrt(jnp.sum(t * t, axis=-1, keepdims=True) + eps)
        logits = (p_norm @ t_norm.T) / temperature
    elif similarity == "scaled_dot":
        logits = (p @ t.T) / (jnp.sqrt(jnp.asarray(d, dtype=p.dtype)) * temperature)
    elif similarity == "dot":
        logits = (p @ t.T) / temperature
    else:
        raise ValueError(
            f"cpc similarity must be 'cosine', 'scaled_dot', or 'dot', got {similarity!r}"
        )

    labels = jnp.arange(n)
    loss_fwd = -jnp.mean(jnn.log_softmax(logits, axis=-1)[labels, labels])
    if symmetric:
        loss_rev = -jnp.mean(jnn.log_softmax(logits.T, axis=-1)[labels, labels])
        return 0.5 * (loss_fwd + loss_rev)
    return loss_fwd


# --------------------------------------------------------------------------- #
# Built-in pairwise predictive losses
# --------------------------------------------------------------------------- #

@register_loss("none")
def loss_none(pred: Array, target: Array, **_opts) -> Array:
    """Zero loss (disabled loss site)."""
    return jnp.asarray(0.0, dtype=pred.dtype)


@register_loss("mse")
def loss_mse(pred: Array, target: Array, **_opts) -> Array:
    """Mean squared error between predictions and targets."""
    return jnp.mean((pred - target) ** 2)


@register_loss("heteroscedastic_mse")
def loss_heteroscedastic_mse(pred: Array, target: Array, **_opts) -> Array:
    """Precision-weighted Gaussian NLL fallback (uses learned precision when `enable_precision=True`)."""
    return jnp.mean((pred - target) ** 2)


@register_loss("mae")
def loss_mae(pred: Array, target: Array, **_opts) -> Array:
    """Mean absolute error between predictions and targets."""
    return jnp.mean(jnp.abs(pred - target))


@register_loss("huber")
def loss_huber(pred: Array, target: Array, *, delta: float = 1.0, **_opts) -> Array:
    """Mean Huber (smooth L1) loss."""
    return jnp.mean(optax.huber_loss(pred, target, delta=float(delta)))


@register_loss("cosine")
def loss_cosine(pred: Array, target: Array, *, eps: float = 1e-8, **_opts) -> Array:
    """Mean cosine distance `1 - cos(pred, target)`."""
    p = _flatten_features(pred)
    t = _flatten_features(target)
    p_norm = p * jax.lax.rsqrt(jnp.sum(p * p, axis=-1, keepdims=True) + float(eps))
    t_norm = t * jax.lax.rsqrt(jnp.sum(t * t, axis=-1, keepdims=True) + float(eps))
    return jnp.mean(1.0 - jnp.sum(p_norm * t_norm, axis=-1))


@register_loss("cpc")
def loss_cpc(
    pred: Array,
    target: Array,
    *,
    temperature: float = 0.1,
    similarity: str = "cosine",
    negatives: str = "batch_and_time",
    symmetric: bool = False,
    eps: float = 1e-8,
    **_opts,
) -> Array:
    """Contrastive Predictive Coding (InfoNCE) loss (Oord et al., 2018).

    Pulls matching `(pred[b, t], target[b, t])` pairs together while pushing
    mismatched pairs apart.

    Args:
        pred: Predicted representations of shape `(B, T, *feat_shape)`.
        target: Ground-truth bottom-up representations of shape `(B, T, *feat_shape)`.
        temperature: Softmax temperature $\\tau > 0$ (default `0.1`).
        similarity: `"cosine"` (scale-invariant across conv/dense levels),
            `"scaled_dot"`, or `"dot"`.
        negatives: Negative sampling scope:
            - `"batch_and_time"`: all other `(b', t')` pairs across batch & time.
            - `"batch"`: per-timestep contrast across batch elements only.
            - `"time"`: per-example contrast across time steps only (works with `B=1`).
        symmetric: If True, average forward (`pred -> target`) and reverse
            (`target -> pred`) InfoNCE.
        eps: Numerical stability epsilon.
    """
    tau = float(temperature)
    if tau <= 0.0:
        raise ValueError(f"cpc temperature must be > 0, got {temperature!r}")
    p = _flatten_features(pred)
    t = _flatten_features(target)
    b, steps, d = p.shape

    if negatives == "batch_and_time":
        return _infonce_from_pairs(
            jnp.reshape(p, (b * steps, d)),
            jnp.reshape(t, (b * steps, d)),
            temperature=tau,
            similarity=similarity,
            symmetric=bool(symmetric),
            eps=float(eps),
        )
    if negatives == "batch":
        # vmap over time axis T -> each slice is (B, D)
        per_t = jax.vmap(
            lambda pt, tt: _infonce_from_pairs(
                pt, tt, temperature=tau, similarity=similarity, symmetric=bool(symmetric), eps=float(eps)
            ),
            in_axes=(1, 1),
        )(p, t)
        return jnp.mean(per_t)
    if negatives == "time":
        # vmap over batch axis B -> each slice is (T, D)
        per_b = jax.vmap(
            lambda pb, tb: _infonce_from_pairs(
                pb, tb, temperature=tau, similarity=similarity, symmetric=bool(symmetric), eps=float(eps)
            ),
            in_axes=(0, 0),
        )(p, t)
        return jnp.mean(per_b)
    raise ValueError(
        f"cpc negatives must be 'batch_and_time', 'batch', or 'time', got {negatives!r}"
    )


# --------------------------------------------------------------------------- #
# Built-in encoder regularisers
# --------------------------------------------------------------------------- #

@register_encoder_reg("none")
def enc_reg_none(z: Array, **_opts) -> Array:
    """Zero regulariser."""
    return jnp.asarray(0.0, dtype=z.dtype)


@register_encoder_reg("l1")
def enc_reg_l1(z: Array, **_opts) -> Array:
    """Mean L1 activity sparsity regulariser."""
    return jnp.mean(jnp.abs(z))


@register_encoder_reg("l2")
def enc_reg_l2(z: Array, **_opts) -> Array:
    """Mean L2 activity regulariser."""
    return jnp.mean(z ** 2)


@register_encoder_reg("covariance")
def enc_reg_covariance(z: Array, **_opts) -> Array:
    """VICReg-style off-diagonal covariance penalty encouraging decorrelated latents."""
    flat = jnp.reshape(z, (-1, z.shape[2] if z.ndim == 3 else prod_tail(z.shape[2:])))
    n, d = flat.shape
    centered = flat - jnp.mean(flat, axis=0, keepdims=True)
    denom = jnp.maximum(jnp.asarray(n - 1, dtype=z.dtype), jnp.asarray(1.0, dtype=z.dtype))
    cov = (centered.T @ centered) / denom
    off_diag = cov - jnp.diag(jnp.diag(cov))
    return jnp.sum(off_diag ** 2) / jnp.maximum(jnp.asarray(d, dtype=z.dtype), jnp.asarray(1.0, dtype=z.dtype))


@register_encoder_reg("variance")
def enc_reg_variance(z: Array, *, gamma: float = 1.0, eps: float = 1e-4, **_opts) -> Array:
    """VICReg-style variance floor penalty preventing representational collapse."""
    flat = jnp.reshape(z, (-1, prod_tail(z.shape[2:])))
    std = jnp.sqrt(jnp.var(flat, axis=0) + float(eps))
    return jnp.mean(jnn.relu(float(gamma) - std))


@register_encoder_reg("sigreg")
def enc_reg_sigreg(
    z: Array,
    *,
    num_slices: int = 128,
    n_knots: int = 17,
    t_max: float = 5.0,
    key: Optional[PRNGKeyArray] = None,
    seed: int = 0,
    scale_by_n: bool = True,
    **_opts,
) -> Array:
    """Batched Sketched Isotropic Gaussian Regulariser (LeJEPA Alg. 1 / LeWorldModel Eq. 2)."""
    return batched_sigreg(
        z,
        num_slices=num_slices,
        n_knots=n_knots,
        t_max=t_max,
        key=key,
        seed=seed,
        scale_by_n=scale_by_n,
    )


def _online_sigreg_placeholder(z: Array, **_opts) -> Array:
    """Online SIGReg variants are evaluated step-by-step inside `PredictiveBrainNetwork.step`."""
    return jnp.asarray(0.0, dtype=z.dtype)


register_encoder_reg("online_sigreg_ema")(_online_sigreg_placeholder)
register_encoder_reg("online_sigreg_reservoir")(_online_sigreg_placeholder)
register_encoder_reg("online_sigreg_hybrid")(_online_sigreg_placeholder)


def prod_tail(shape) -> int:
    out = 1
    for s in shape:
        out *= int(s)
    return out


def compute_pair_loss(
    name: str,
    pred: Array,
    target: Array,
    options: Mapping[str, Any] = (),
) -> Array:
    """Evaluate a registered pairwise predictive loss by name."""
    try:
        fn = LOSS_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown loss {name!r}; registered losses: {sorted(LOSS_REGISTRY)}"
        ) from None
    return fn(pred, target, **dict(options))


def compute_encoder_reg(
    name: str,
    z: Array,
    options: Mapping[str, Any] = (),
    *,
    key: Optional[PRNGKeyArray] = None,
) -> Array:
    """Evaluate a registered encoder regulariser by name."""
    try:
        fn = ENC_REG_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown encoder regulariser {name!r}; registered: {sorted(ENC_REG_REGISTRY)}"
        ) from None
    opts = dict(options)
    if key is not None:
        opts.setdefault("key", key)
    return fn(z, **opts)
