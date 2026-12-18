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
from .uncertainty import (
    CEMPlanResult,
    EFEBreakdown,
    ParticleRollout,
    StateUncertainty,
    compute_efe,
    estimate_state_uncertainty,
    evaluate_action_sequences,
    plan_cem_efe,
    rollout_particles,
    sample_state_posterior,
)

__all__ = [
    "AttentionGains",
    "BayesianHeadConfig",
    "BayesianLinearHeadState",
    "BayesianPrediction",
    "CEMPlanResult",
    "DirichletSwitchConfig",
    "DirichletSwitchState",
    "EFEBreakdown",
    "EligibilityTraces",
    "GraphModel",
    "GraphModelConfig",
    "NodeSpec",
    "ParticleRollout",
    "PathPrecision",
    "PrecisionHead",
    "StateUncertainty",
    "SurpriseState",
    "apply_sampled_bayesian_weights",
    "compute_efe",
    "dirichlet_switch_ig",
    "epistemic_write_gate",
    "estimate_state_uncertainty",
    "evaluate_action_sequences",
    "extract_graph_features",
    "init_bayesian_head_for_graph",
    "init_bayesian_linear_head",
    "init_dirichlet_switch",
    "log_spaced_alphas",
    "plan_cem_efe",
    "predict_bayesian_linear_head",
    "rollout_particles",
    "sample_bayesian_linear_head_weights",
    "sample_state_posterior",
    "update_bayesian_linear_head",
    "update_dirichlet_switch",
]
