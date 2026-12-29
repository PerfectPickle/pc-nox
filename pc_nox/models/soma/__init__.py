"""pc_nox.models.soma

SOMA (State-space Oscillatory Memory & Agency): a lean, fractal, online-first
(B=1, T=1) continual learning and Active Inference framework designed to scale
cleanly from micro Agentic Neuron Units (D=1..8, vmap-able) to macro multimodal
Generative Belief Networks (D=32..512, compatible with PBN / pretrained backbones).
"""

from .continual import (
    ContinualAnchorConfig,
    SampledSnippets,
    SlowEmaAnchorState,
    SnippetBufferConfig,
    SnippetRecallResult,
    SnippetReplayBuffer,
    apply_anchored_update,
    build_slow_twin,
    functional_anchor_loss,
    init_continual_anchor,
    init_snippet_buffer,
    push_and_maybe_store_snippet,
    query_snippet_memory,
    reset_snippet_staging,
    sample_replay_snippets,
)
from .ghgf import (
    GhgfConfig,
    GhgfState,
    GhgfStepResult,
    init_ghgf_state,
    make_pyhgf_volatility_noise_step,
    pool_residuals_for_ghgf,
    step_ghgf,
)
from .ssm import (
    ExactRtrlTraces,
    FastLocalTraces,
    OscillatoryDeltaSSM,
    OscillatoryDeltaSsmConfig,
    SsmState,
    SsmStepOutput,
    SsmTraces,
)
from .world_model import (
    SomaConfig,
    SomaContinuousPlanResult,
    SomaDiscreteHabit,
    SomaDiscretePlanResult,
    SomaEfeBreakdown,
    SomaEfeWeights,
    SomaModel,
    SomaRollout,
    SomaRuntimeState,
    compute_soma_efe,
    distill_efe_to_habit,
    init_soma_runtime,
    make_soma_configs,
    plan_soma_continuous_efe,
    plan_soma_discrete_efe,
    reset_soma_episode,
    rollout_soma_single,
    soma_online_step,
)

__all__ = [
    # gHGF Meta-Filter
    "GhgfConfig",
    "GhgfState",
    "GhgfStepResult",
    "init_ghgf_state",
    "make_pyhgf_volatility_noise_step",
    "pool_residuals_for_ghgf",
    "step_ghgf",
    # Direct-Rotation Complex-Oscillatory Delta-SSM
    "OscillatoryDeltaSsmConfig",
    "OscillatoryDeltaSSM",
    "SsmState",
    "SsmStepOutput",
    "FastLocalTraces",
    "ExactRtrlTraces",
    "SsmTraces",
    # Continual Learning Primitives
    "ContinualAnchorConfig",
    "SlowEmaAnchorState",
    "init_continual_anchor",
    "build_slow_twin",
    "functional_anchor_loss",
    "apply_anchored_update",
    "SnippetBufferConfig",
    "SnippetReplayBuffer",
    "SnippetRecallResult",
    "SampledSnippets",
    "init_snippet_buffer",
    "reset_snippet_staging",
    "push_and_maybe_store_snippet",
    "sample_replay_snippets",
    "query_snippet_memory",
    # World Model, Latent EFE & Planners
    "SomaConfig",
    "SomaModel",
    "SomaRuntimeState",
    "make_soma_configs",
    "init_soma_runtime",
    "reset_soma_episode",
    "soma_online_step",
    "SomaRollout",
    "SomaEfeWeights",
    "SomaEfeBreakdown",
    "rollout_soma_single",
    "compute_soma_efe",
    "SomaDiscretePlanResult",
    "SomaContinuousPlanResult",
    "plan_soma_discrete_efe",
    "plan_soma_continuous_efe",
    "SomaDiscreteHabit",
    "distill_efe_to_habit",
]
