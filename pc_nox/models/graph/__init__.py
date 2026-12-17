"""Graph-structured temporal predictive coding: named nodes, partial
connectivity (tails), mixed dense/conv nodes. See `model.py`."""

from pc_nox.core.eligibility import log_spaced_alphas
from .adaptive_dpc import SurpriseState
from .config import GraphModelConfig, NodeSpec
from .model import EligibilityTraces, GraphModel

__all__ = [
    "EligibilityTraces",
    "GraphModel",
    "GraphModelConfig",
    "NodeSpec",
    "SurpriseState",
    "log_spaced_alphas",
]
