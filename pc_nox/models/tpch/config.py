"""tpch/config.py

`TpchConfig` -- everything that changes what a `TpchModel` computes (see
`ModelBase`'s "config vs. metadata" note). Kept in its own module, separate
from `layers.py`/`model.py`, so other variants (e.g. bidirectional tPC-H)
can import and extend it -- or define their own sibling config -- without
pulling in the layer/model classes too.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from pc_nox.core.eligibility import AlphaSpec, canonicalise_alpha, is_vector_alpha


# frozen to ensure hashable for JAX compilation
@dataclass(frozen=True)
class TpchConfig:
    control_layer_size: int  # Control layer width
    hidden_sizes: Tuple[int, ...]  # Ordered from top (just below control) to bottom (just above obs). Tuple is hashable, unlike List
    obs_size: int  # Observation / sensory layer width
    input_size: int = 0  # Control input (optional)
    act_fn: str = "tanh"  # Activation function name, used as lookup key in ACT_FN_REGISTRY
    loss: str = "mse"  # Observation-layer loss ('mse' | 'ce'); only changes the y_hat term, not the state-prediction terms
    weight_decay: float = 0.0  # Coefficient for L2 penalty on weights (0 = disabled)
    weight_decay_scope: str = "all"  # Which weights weight_decay applies to: 'all', 'rec' (recurrent, i.e. W_rec only), or 'ff' (everything except W_rec)
    orthogonal_penalty: float = 0.0  # Coefficient for orthogonality penalty ||I - W^T W||^2 on weights (0 = disabled)
    orthogonal_scope: str = "rec"  # Which weights orthogonal_penalty applies to: 'rec' (default, only weights guaranteed square), 'all', or 'ff'
    activity_decay: float = 0.0  # Coefficient for L1/L2 penalty on current states/activities (0 = disabled)
    activity_reg_type: str = "l1"  # Norm used by activity_decay ('l1' | 'l2')
    control_alpha: Optional[AlphaSpec] = None  # tPC-E leak rate for the control layer (scalar float or per-unit tuple of length control_layer_size); None = disabled
    hidden_alphas: Optional[Tuple[Optional[AlphaSpec], ...]] = None  # tPC-E leak rate per hidden layer (scalar float, per-unit tuple, or None per entry, same order as hidden_sizes); None = disabled for all
    observation_groups: Optional[Tuple[Tuple[str, int, str], ...]] = None  # (name, size, loss) per node group for a heterogeneous observation layer (see TpchHeterogeneousObservationLayer); None = plain homogeneous TpchObservationLayer (default, unchanged)
    trace_mode: str = "readout"  # Which convention places f' in the eligibility-trace weight update, for leaky layers. 'readout' (default, scalar alpha only): vector-shaped trace. 'accumulate' (required for per-unit vector alpha): matrix-shaped trace with each step's own f' baked into accumulation.

    def __post_init__(self):
        # Coerce JSON-loaded lists back to hashable tuples
        hidden_sizes = tuple(self.hidden_sizes)
        object.__setattr__(self, "hidden_sizes", hidden_sizes)

        if self.observation_groups is not None:
            object.__setattr__(
                self, "observation_groups", tuple(tuple(g) for g in self.observation_groups)
            )

        if self.trace_mode not in ("readout", "accumulate"):
            raise ValueError(f"trace_mode must be 'readout' or 'accumulate', got {self.trace_mode!r}")

        ctrl_alpha = canonicalise_alpha(self.control_alpha, expected_size=self.control_layer_size)
        object.__setattr__(self, "control_alpha", ctrl_alpha)

        if self.hidden_alphas is not None:
            if len(self.hidden_alphas) != len(hidden_sizes):
                raise ValueError(
                    f"hidden_alphas must have one entry per hidden layer: "
                    f"got {len(self.hidden_alphas)} for {len(hidden_sizes)} hidden layers"
                )
            h_alphas = tuple(
                canonicalise_alpha(a, expected_size=size)
                for a, size in zip(self.hidden_alphas, hidden_sizes)
            )
            object.__setattr__(self, "hidden_alphas", h_alphas)
        else:
            h_alphas = None

        has_vector_alpha = is_vector_alpha(ctrl_alpha) or (
            h_alphas is not None and any(is_vector_alpha(a) for a in h_alphas)
        )
        if has_vector_alpha and self.trace_mode != "accumulate":
            raise ValueError(
                "per-unit vector alpha requires trace_mode='accumulate' "
                f"(matrix-shaped traces), got trace_mode={self.trace_mode!r}"
            )


def scopes_overlap(scope_a: str, scope_b: str) -> bool:
    """Whether two weight scopes ('all' | 'rec' | 'ff') can refer to any of
    the same weight matrices. Purely symbolic (doesn't need actual weight
    arrays): 'all' is a superset of both 'rec' and 'ff', which are disjoint
    from each other. Used to decide whether weight_decay and
    orthogonal_penalty could compete for the same weights (see the warning
    in TpchModel.__init__).
    """
    if scope_a == "all" or scope_b == "all":
        return True
    return scope_a == scope_b
