"""graph/nodes/aux.py

`AuxNode`: a weightless identity node, a delayed copy of ONE neighbour, 
after "Towards the Training of Deeper Predictive Coding Neural Networks" (Qi et al., 2025). 
It exists to carry a skip connection through the same number of inference steps as the main path 
(the auxiliary neurons of"Towards the Training of Deeper Predictive Coding Neural Networks"), so 
the skip signal and the main signal reach the node that receives them together.

There are two pathways, and each skip uses its own chain of aux nodes. They are never one shared
bidirectional node: a node predicted from both sides settles on the AVERAGE of its two neighbours,
so such a chain would interpolate between source and consumer instead of copying either.

    pathway="td"   a copy of the SOURCE of a top-down skip. State is predicted from its source:

                       td = source                    (identity)

                   The source is read from `skip_parents_curr` (`via_skip=True`, the recommended
                   wiring: the aux copy never enters its source's `children_curr`) or, in the
                   older wiring, from `parents_curr` (`via_skip=False`).

    pathway="bu"   a copy of the CONSUMER of a bottom-up skip. State is predicted from its child:

                       bu = skip child                (identity)

                   The child is read from `skip_children_curr`. There is no second wiring: an
                   ordinary child would have to list this node in its `parents`, which would put
                   the copy into that child's own top-down input.

`via_skip` is therefore a top-down-only setting; for "bu" it is always False and unused.

An aux node has no weights, no memory and no nonlinearity, and it never normalises its input (an
activity norm would make it something other than a copy). Whatever changes the WIDTH of the skip
happens once, in the node that receives it (`nodes/skip.py`), so an aux node always has the shape of
the node it copies.
"""

from typing import List, Tuple

import equinox as eqx

from .base import NodeBase, NodeInputs, NodePrediction, WeightEntry

AUX_PATHWAYS = ("td", "bu")


class AuxNode(NodeBase):
    """An identity copy of one neighbour; see the module docstring."""
    shape: Tuple[int, ...] = eqx.field(static=True)
    pathway: str = eqx.field(static=True)         # "td": copy of a skip (or regular) parent | "bu": copy of a skip chld
    via_skip: bool = eqx.field(static=True)       # "td" only: read skip_parents_curr (True) or parents_curr (False)

    def __init__(self, shape: Tuple[int, ...], pathway: str = "td", via_skip: bool = True):
        shape = tuple(shape)
        if not shape or not all(isinstance(d, int) and d > 0 for d in shape):
            raise ValueError(f"shape must be a non-empty tuple of positive ints, got {shape}")
        if pathway not in AUX_PATHWAYS:
            raise ValueError(f"pathway must be one of {AUX_PATHWAYS}, got {pathway!r}")
        self.shape = shape
        self.pathway = pathway
        self.via_skip = bool(via_skip) if pathway == "td" else False

    # ------------------------------------------------------------------ #
    # NodeBase interface
    # ------------------------------------------------------------------ #

    @property
    def state_shape(self) -> Tuple[int, ...]:
        return self.shape

    @property
    def prediction_keys(self) -> Tuple[str, ...]:
        return (self.pathway,)

    @property
    def needs_parents_curr(self) -> bool:
        return self.pathway == "td" and not self.via_skip

    @property
    def needs_skip_parents_curr(self) -> bool:
        return self.pathway == "td" and self.via_skip

    @property
    def needs_skip_children_curr(self) -> bool:
        return self.pathway == "bu"

    @property
    def supports_bottom_up(self) -> bool:
        return self.pathway == "bu"

    @property
    def provides_pre_activations(self) -> bool:
        return True              # identity: the pre-activation IS the prediction, so Meta-PCN sees phi' = 1

    def predict(self, inp: NodeInputs) -> NodePrediction:
        self.check_inputs(inp)
        if self.pathway == "bu":
            x = inp.skip_children_curr
        else:
            x = inp.skip_parents_curr if self.via_skip else inp.parents_curr
        return NodePrediction({self.pathway: x}, {self.pathway: x})

    def weight_entries(self) -> List[WeightEntry]:
        return []
