"""Graph-structured temporal predictive coding: named nodes, partial
connectivity (tails), mixed dense/conv nodes. See `model.py`."""

from pc_nox.core.eligibility import log_spaced_alphas
from .adaptive_dpc import SurpriseState
from .config import GraphModelConfig, NodeSpec
from .model import AttentionGains, EligibilityTraces, GraphModel
from .precision import PathPrecision, PrecisionHead

__all__ = [
    "AttentionGains",
    "EligibilityTraces",
    "GraphModel",
    "GraphModelConfig",
    "NodeSpec",
    "PathPrecision",
    "PrecisionHead",
    "SurpriseState",
    "log_spaced_alphas",
]
