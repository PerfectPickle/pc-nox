"""Graph-structured temporal predictive coding: named nodes, partial
connectivity (tails), mixed dense/conv nodes. See `model.py`."""

from pc_nox.core.eligibility import log_spaced_alphas
from .adaptive_dpc import SurpriseState
from .bayesian_heads import (
    BayesianHeadConfig,
    BayesianLinearHeadState,
    BayesianPrediction,
    DirichletSwitchConfig,
    DirichletSwitchState,
    apply_sampled_bayesian_weights,
    dirichlet_switch_ig,
    epistemic_write_gate,
    extract_graph_features,
    init_bayesian_head_for_graph,
    init_bayesian_linear_head,
    init_dirichlet_switch,
    predict_bayesian_linear_head,
    sample_bayesian_linear_head_weights,
    update_bayesian_linear_head,
    update_dirichlet_switch,
)
from .config import GraphModelConfig, NodeSpec
from .model import AttentionGains, EligibilityTraces, GraphModel
from .precision import PathPrecision, PrecisionHead

__all__ = [
    "AttentionGains",
    "BayesianHeadConfig",
    "BayesianLinearHeadState",
    "BayesianPrediction",
    "DirichletSwitchConfig",
    "DirichletSwitchState",
    "EligibilityTraces",
    "GraphModel",
    "GraphModelConfig",
    "NodeSpec",
    "PathPrecision",
    "PrecisionHead",
    "SurpriseState",
    "apply_sampled_bayesian_weights",
    "dirichlet_switch_ig",
    "epistemic_write_gate",
    "extract_graph_features",
    "init_bayesian_head_for_graph",
    "init_bayesian_linear_head",
    "init_dirichlet_switch",
    "log_spaced_alphas",
    "predict_bayesian_linear_head",
    "sample_bayesian_linear_head_weights",
    "update_bayesian_linear_head",
    "update_dirichlet_switch",
]
