r"""core/eligibility.py

Generic (model- and hierarchy-depth-agnostic) leaky-integration and
eligibility-trace machinery for tPC-E-style temporal credit assignment
(Ng-Kee-Kwong et al., eqs. 28-35, generalised to nonlinear internal dynamics
and fixed per-unit multi-timescale leak vectors).

Pure functions on plain arrays -- knows nothing about `TpchModel` or
`GraphModel`. Both model families import from here (and
`pc_nox.models.tpch.eligibility` re-exports everything for backwards
compatibility).

Components:
  - Per-unit timescale helpers: `canonicalise_alpha`, `is_vector_alpha`,
    `alpha_as_array`, and `log_spaced_alphas` (Stage 1 fixed log-spaced
    per-unit $\alpha_i \in [1/T_{\max}, 1]$ with zero trainable parameters).
  - `leaky_predict`: blends a layer's instantaneous prediction with its own
    previous state (eq. 29), supporting both scalar $\alpha$ and per-unit
    vector $\boldsymbol{\alpha}$.
  - `elementwise_deriv`: $\phi'(\text{pre})$ via a single `jax.jvp`.
  - Two trace-mode conventions:
      * `"readout"` (`trace_update` + `traced_weight_grad`): scalar $\alpha$
        only; vector-shaped trace matching input dimension; $\phi'$ applied
        fresh at read-out.
      * `"accumulate"` (`matrix_trace_update` + `traced_weight_grad_from_matrix`,
        plus `bias_trace_update` + `traced_bias_grad`): supports BOTH scalar
        $\alpha$ and per-unit vector $\boldsymbol{\alpha}$; matrix-shaped
        trace matching weight shape with each timestep's own $\phi'(\text{pre}_t)$
        and per-unit $\alpha_i$ baked into accumulation.
"""

import math
from typing import Callable, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

AlphaSpec = Union[float, Tuple[float, ...]]
AlphaLike = Union[float, Tuple[float, ...], Array]


def is_vector_alpha(alpha: Optional[AlphaLike]) -> bool:
    """Return True if `alpha` specifies a per-unit vector rather than a scalar.

    Args:
        alpha: Leak rate specification (`None`, scalar float, sequence of floats,
            or JAX/NumPy array).

    Returns:
        True when `alpha` is a 1-D sequence or non-scalar array, False for
        `None` or scalar values.
    """
    if alpha is None or isinstance(alpha, (int, float, bool)):
        return False
    if isinstance(alpha, (tuple, list)):
        return True
    if hasattr(alpha, "ndim"):
        return int(alpha.ndim) > 0
    return isinstance(alpha, Sequence) and not isinstance(alpha, (str, bytes))


def canonicalise_alpha(
    alpha: Optional[AlphaLike],
    *,
    expected_size: Optional[int] = None,
) -> Optional[AlphaSpec]:
    """Validate and coerce an `alpha` specification to a hashable canonical form.

    Accepts `None`, a scalar float in `(0, 1]`, or a 1-D sequence / array of
    floats in `(0, 1]` (coerced to a `Tuple[float, ...]`, which is hashable for
    static Equinox/JIT fields and JSON-serialisable for checkpointing).

    Args:
        alpha: Raw leak rate specification.
        expected_size: If given and `alpha` is a per-unit vector, require
            `len(alpha) == expected_size`.

    Returns:
        `None`, a Python `float`, or a `Tuple[float, ...]`.

    Raises:
        ValueError: If `alpha` has an invalid type, dimensionality, length, or
            any entry outside `(0.0, 1.0]`.
    """
    if alpha is None:
        return None
    if isinstance(alpha, bool):
        raise ValueError(f"alpha must be in (0, 1], got bool {alpha!r}")

    # Scalar Python number or 0-D NumPy/JAX scalar
    if isinstance(alpha, (int, float)) or (hasattr(alpha, "ndim") and int(alpha.ndim) == 0):
        val = float(alpha)
        if not math.isfinite(val) or not (0.0 < val <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
        return val

    # 1-D sequence or array of per-unit leak rates
    if hasattr(alpha, "ndim"):
        if int(alpha.ndim) != 1:
            raise ValueError(f"per-unit alpha must be 1-D, got shape {tuple(alpha.shape)}")
        raw_items = np.asarray(alpha).tolist()
    elif isinstance(alpha, Sequence) and not isinstance(alpha, (str, bytes)):
        raw_items = list(alpha)
    else:
        raise ValueError(f"alpha must be a float or 1-D sequence of floats in (0, 1], got {type(alpha).__name__}")

    if not raw_items:
        raise ValueError("per-unit alpha sequence must not be empty")

    vals = []
    for i, item in enumerate(raw_items):
        if isinstance(item, bool) or not isinstance(item, (int, float, np.number)):
            raise ValueError(f"per-unit alpha[{i}] must be a float in (0, 1], got {item!r}")
        v = float(item)
        if not math.isfinite(v) or not (0.0 < v <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {v!r} at index {i}")
        vals.append(v)

    if expected_size is not None and len(vals) != expected_size:
        raise ValueError(
            f"per-unit alpha length ({len(vals)}) must match node width ({expected_size})"
        )

    return tuple(vals)


def alpha_as_array(alpha: AlphaLike, dtype=jnp.float32) -> Union[float, Array]:
    """Convert a static scalar or per-unit tuple `alpha` for JAX arithmetic.

    Scalar Python floats are returned unchanged (zero cast overhead); tuples,
    lists, or arrays become a 1-D JAX array of `dtype` (folded into a
    compile-time constant under `jax.jit` with zero trainable parameters).

    Args:
        alpha: Scalar float, tuple/sequence of floats, or JAX array.
        dtype: Target dtype for vector `alpha` arrays.

    Returns:
        A Python float (for scalar `alpha`) or a JAX `Array` of shape `(D,)`.
    """
    if isinstance(alpha, (int, float)):
        return float(alpha)
    return jnp.asarray(alpha, dtype=dtype)


def log_spaced_alphas(
    size: int,
    alpha_min: Optional[float] = None,
    alpha_max: float = 1.0,
    *,
    max_delay: Optional[float] = None,
) -> Tuple[float, ...]:
    r"""Build a fixed, log-spaced per-unit leak-rate tuple in `[alpha_min, alpha_max]`.

    Implements Stage 1 multi-timescale leaky integration: slow units
    ($\alpha_i \approx 1/T_{\max} \ll 1$) maintain long eligibility traces,
    while fast units ($\alpha_i \approx 1$) handle sharp state updates. Returns
    a plain `Tuple[float, ...]` so it is hashable, JSON-serialisable, and
    introduces zero trainable parameters.

    Args:
        size: Number of units (width of the layer/node). Must be >= 1.
        alpha_min: Minimum (slowest) leak rate in `(0, alpha_max]`. Defaults to
            `0.05` when neither `alpha_min` nor `max_delay` is provided (delays
            up to ~20-40 steps). Mutually exclusive with `max_delay`.
        alpha_max: Maximum (fastest) leak rate in `(0, 1.0]`. Defaults to `1.0`.
        max_delay: Optional target delay horizon $T_{\max} \ge 1$; sets
            `alpha_min = 1.0 / max_delay`. Mutually exclusive with `alpha_min`.

    Returns:
        Tuple of `size` floats log-spaced from `alpha_min` to `alpha_max`.

    Raises:
        ValueError: If `size < 1`, both `alpha_min` and `max_delay` are given,
            `max_delay < 1`, or bounds do not satisfy
            `0 < alpha_min <= alpha_max <= 1`.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"size must be an int >= 1, got {size!r}")
    if alpha_min is not None and max_delay is not None:
        raise ValueError("pass at most one of alpha_min and max_delay, not both")
    if max_delay is not None:
        if isinstance(max_delay, bool) or not isinstance(max_delay, (int, float)) or not math.isfinite(max_delay) or max_delay < 1.0:
            raise ValueError(f"max_delay must be finite and >= 1.0, got {max_delay!r}")
        alpha_min = 1.0 / float(max_delay)
    elif alpha_min is None:
        alpha_min = 0.05

    a_min = float(alpha_min)
    a_max = float(alpha_max)
    if not (math.isfinite(a_min) and math.isfinite(a_max) and 0.0 < a_min <= a_max <= 1.0):
        raise ValueError(
            f"alpha_min and alpha_max must satisfy 0 < alpha_min <= alpha_max <= 1.0, "
            f"got alpha_min={alpha_min!r}, alpha_max={alpha_max!r}"
        )

    if size == 1:
        return (a_min,)

    vals = [float(x) for x in np.geomspace(a_min, a_max, size)]
    # Pin endpoints explicitly to guard against float64 rounding above 1.0 or below alpha_min
    vals[0] = a_min
    vals[-1] = a_max
    return tuple(vals)


def leaky_predict(state_prev: Array, instantaneous_pred: Array, alpha: AlphaLike) -> Array:
    """eq. 29: z_tilde_t = (1 - alpha) * z_{t-1} + alpha * instantaneous_pred.

    Supports both scalar `alpha` and per-unit vector `alpha` of shape matching
    `state_prev` (`(own_size,)`).

    Args:
        state_prev: Layer/node state at t-1, shape `(own_size,)`.
        instantaneous_pred: Post-activation instantaneous prediction, shape `(own_size,)`.
        alpha: Scalar float or per-unit vector of shape `(own_size,)`.

    Returns:
        Leaky-integrated prediction of shape `(own_size,)`.
    """
    a = alpha_as_array(alpha, state_prev.dtype)
    return (1.0 - a) * state_prev + a * instantaneous_pred


def trace_update(trace_prev: Array, input_now: Array, alpha: float) -> Array:
    """eqs. 32-33 ("readout" mode): e_t = (1 - alpha) * e_{t-1} + alpha * input_now.

    Only valid for a SCALAR `alpha`; a per-unit vector `alpha` requires
    matrix-shaped traces (`matrix_trace_update` / `trace_mode="accumulate"`).

    Args:
        trace_prev: Previous vector trace, shape matching `input_now`.
        input_now: Activity feeding the weight at this step.
        alpha: Scalar leak rate.

    Returns:
        Updated vector trace of the same shape as `input_now`.

    Raises:
        ValueError: If `alpha` is a per-unit vector rather than a scalar.
    """
    if is_vector_alpha(alpha):
        raise ValueError(
            "trace_update ('readout' mode) only supports scalar alpha; "
            "per-unit vector alpha requires matrix_trace_update (trace_mode='accumulate')"
        )
    return (1.0 - alpha) * trace_prev + alpha * input_now


def traced_weight_grad(error: Array, trace: Array) -> Array:
    """eqs. 34-35 ("readout" mode): outer(error, trace) in ADDITIVE-ascent sign.

    CAUTION -- sign convention: this is the OPPOSITE sign to a
    `jax.grad(energy)`-style descent gradient. Negate before inserting into a
    descent gradient pytree for optax / `eqx.apply_updates`.

    Args:
        error: Post-synaptic factor `delta = f'(pre) * eps`, shape `(own_size,)`.
        trace: Vector-shaped trace, shape `(input_size,)`.

    Returns:
        Additive weight update factor of shape `(own_size, input_size)`.
    """
    return jnp.outer(error, trace)


def matrix_trace_update(
    trace_prev: Array,
    deriv_now: Array,
    input_now: Array,
    alpha: AlphaLike,
) -> Array:
    r"""Accumulate-mode matrix trace recurrence supporting scalar or per-unit alpha.

    Updates a weight-shaped trace matrix $E_t \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$:

        E_{t, ij} = (1 - alpha_i) * E_{t-1, ij} + alpha_i * deriv_now_i * input_now_j

    When `alpha` is a 1-D per-unit vector of shape `(own_size,)`, it broadcasts
    row-wise (`alpha[:, None]`) so each output unit decays its own row of the
    trace at its own timescale $\alpha_i$.

    Args:
        trace_prev: Previous matrix trace, shape `(own_size, input_size)`.
        deriv_now: Elementwise activation derivative $f'(\text{pre}_t)$, shape `(own_size,)`.
        input_now: Activity feeding this weight at step $t$, shape `(input_size,)`.
        alpha: Scalar leak rate or per-unit leak vector of shape `(own_size,)`.

    Returns:
        Updated matrix trace of shape `(own_size, input_size)`.
    """
    a = alpha_as_array(alpha, trace_prev.dtype)
    if jnp.ndim(a) == 1:
        a = a[:, None]
    return (1.0 - a) * trace_prev + a * jnp.outer(deriv_now, input_now)


def traced_weight_grad_from_matrix(error: Array, trace_matrix: Array) -> Array:
    r"""Accumulate-mode weight read-out: row-broadcast `error[:, None] * trace_matrix`.

    Same ADDITIVE-ascent sign convention as `traced_weight_grad` -- negate
    before inserting into a `jax.grad`-convention descent gradient pytree.

    Args:
        error: Post-synaptic prediction error $\varepsilon_t$ (scaled by any
            precision weight), shape `(own_size,)`.
        trace_matrix: Matrix-shaped trace with $f'$ baked in, shape `(own_size, input_size)`.

    Returns:
        Additive weight update factor of shape `(own_size, input_size)`.
    """
    return error[:, None] * trace_matrix


def bias_trace_update(
    trace_prev: Array,
    deriv_now: Array,
    alpha: AlphaLike,
) -> Array:
    r"""Accumulate-mode eligibility trace recurrence for a 1-D bias vector.

    Equivalent to `matrix_trace_update` with a constant scalar input `1.0`:

        e_{b, t, i} = (1 - alpha_i) * e_{b, t-1, i} + alpha_i * deriv_now_i

    Args:
        trace_prev: Previous bias trace, shape `(own_size,)`.
        deriv_now: Elementwise activation derivative $f'(\text{pre}_t)$, shape `(own_size,)`.
        alpha: Scalar leak rate or per-unit leak vector of shape `(own_size,)`.

    Returns:
        Updated bias trace of shape `(own_size,)`.
    """
    a = alpha_as_array(alpha, trace_prev.dtype)
    return (1.0 - a) * trace_prev + a * deriv_now


def traced_bias_grad(error: Array, bias_trace: Array) -> Array:
    r"""Eligibility-traced bias read-out in ADDITIVE-ascent sign convention.

    Works for both trace modes:
      - `"accumulate"`: `error` is $\varepsilon_t$ `(own_size,)`, `bias_trace` is `(own_size,)`.
      - `"readout"`: `error` is $\delta_t = f'(\text{pre}_t) \odot \varepsilon_t$ `(own_size,)`,
        `bias_trace` is scalar `()`.

    Negate before inserting into a descent gradient pytree.

    Args:
        error: Post-synaptic error or delta vector, shape `(own_size,)`.
        bias_trace: Bias eligibility trace, shape `(own_size,)` or `()`.

    Returns:
        Additive bias update factor of shape `(own_size,)`.
    """
    return error * bias_trace


def zero_matrix_trace_like(own_size: int, input_size: int) -> Array:
    """Zero-initialised matrix trace for `"accumulate"` mode, shape `(own_size, input_size)`."""
    return jnp.zeros((own_size, input_size))


def zero_trace_like(input_example: Array) -> Array:
    """Zero-initialised vector trace matching one leaky-integrated input's shape."""
    return jnp.zeros_like(input_example)


def elementwise_deriv(act_fn: Callable, pre: Array) -> Array:
    r"""Compute $f'(\text{pre})$ for an elementwise activation via a single `jax.jvp`.

    Valid specifically for elementwise activations (diagonal Jacobian); do not
    use for non-elementwise functions such as softmax.

    Args:
        act_fn: Elementwise activation callable.
        pre: Pre-activation array.

    Returns:
        Elementwise derivative array of the same shape as `pre`.
    """
    _, deriv = jax.jvp(act_fn, (pre,), (jnp.ones_like(pre),))
    return deriv
