"""tpch/eligibility.py

Backwards-compatible re-export of the generic tPC-E leaky-integration and
eligibility-trace primitives, which now live in `pc_nox.core.eligibility` so
both `TpchModel` and `GraphModel` share one implementation without cross-model
imports.
"""

from pc_nox.core.eligibility import (
    AlphaLike,
    AlphaSpec,
    alpha_as_array,
    bias_trace_update,
    canonicalise_alpha,
    elementwise_deriv,
    is_vector_alpha,
    leaky_predict,
    log_spaced_alphas,
    matrix_trace_update,
    trace_update,
    traced_bias_grad,
    traced_weight_grad,
    traced_weight_grad_from_matrix,
    zero_matrix_trace_like,
    zero_trace_like,
)

__all__ = [
    "AlphaLike",
    "AlphaSpec",
    "alpha_as_array",
    "bias_trace_update",
    "canonicalise_alpha",
    "elementwise_deriv",
    "is_vector_alpha",
    "leaky_predict",
    "log_spaced_alphas",
    "matrix_trace_update",
    "trace_update",
    "traced_bias_grad",
    "traced_weight_grad",
    "traced_weight_grad_from_matrix",
    "zero_matrix_trace_like",
    "zero_trace_like",
]
