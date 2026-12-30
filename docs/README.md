# pc-nox Documentation

`pc-nox` is an Equinox / JAX library for deep, bidirectional, and temporal Predictive Coding (PC). Its primary abstraction is the unified **`GraphModel`**, which composes heterogeneous nodes (dense, convolutional, temporal recurrent, and weightless auxiliary/input nodes) into layered graphs with two dominant computational flow directions: **top-down (`td`)** and **bottom-up (`bu`)**.

## Contents

### Core Guides
- [Architecture Selection Guide (Recommended Defaults)](architecture_selection_guide.md) — Task-to-architecture decision matrix, the recommended Complementary Learning Systems stack (`Orthogonal DPC tPC-H` + `W-MCAHN`), and an honest guide to what to use vs. skip.
- [GraphModel Architecture & API](graph_model.md) — `NodeSpec`, `GraphModelConfig`, node kinds, spec builders (`utils/node_specs.py`), runners, grouped optimisers, and checkpointing.
- [Predictive Brain Networks (PBN)](pbn.md) — Modular hierarchical recurrent autoencoders with local CPC/MSE losses, configurable stop-gradient boundaries, Continuous Gated Cells, and Monte Carlo dropout uncertainty (Gütlin, Auksztulewicz, & Doerig, 2026).
- [SOMA: State-space Oscillatory Memory & Agency](soma.md) — Lean, fractal, online-first ($B=1, T=1$) continual-learning & Active Inference framework combining Direct-Rotation Complex-Oscillatory Delta-SSM (zero-BPTT local traces), Robust Closed-Form gHGF Volatility/Noise Meta-Filtering, Fisher Slow-EMA + Functional Anchoring, Coverage Snippet Replay, and CRN Latent-EFE Planning.
- [Bidirectional Predictive Coding (bPC)](bidirectional_pc.md) — Top-down and bottom-up pathways, per-path precisions, `release`d modalities, and dual initialisation sweeps (Oliviers et al., ICLR 2026).
- [Depth Scaling: HEP, RMSNorm & Auxiliary Skip Neurons](depth_scaling.md) — Highway Error Propagation (Mohammadi & Ororbia, 2026), RMS activity normalisation, and synchronised residual skip connections (Qi et al., 2025).
- [Meta-PCN & Variance Weight Normalisation](meta_pcn.md) — Meta-prediction-error inference (`"meta"`, `"meta_ce"`) and variance-based spectral control (Ha et al., ICLR 2026).
- [Temporal Predictive Coding & Forecasting](temporal_pc.md) — tPC-H, tPC-E eligibility traces (Ng-Kee-Kwong et al., 2026), and multi-horizon open-loop forecast training (`future_runners.py`).
- [Practical Design Guidelines for Deep & Temporal PC](temporal_design_guidelines.md) — Empirically verified pitfalls and defaults for temporal networks (`orthogonal_penalty`, why `RMSNorm` hurts sparse temporal memory, `skip_placement="inner"` on leaky layers, fast bottom layers, `tanh` vs `silu`, and settling budget vs depth).

### Experimental Fusions
- [Experimental Fusions Overview](experimental_fusions/README.md)
  - [tPC-H + tPC-E (Nonlinear Hierarchical Eligibility Traces)](experimental_fusions/tpch_tpce.md)
  - [Bidirectional tPC-H, Depth Scaling & Delayed Multi-Horizon Forecasting](experimental_fusions/bidirectional_tpch_and_depth_fusions.md)
  - [DPC-Modulated $K$-Basis Transitions in tPC-H](experimental_fusions/dpc_k_bases.md)
  - [Orthogonal DPC Modulators & Adaptive Surprise-Gated Dynamics](experimental_fusions/orthogonal_dpc.md)
  - [Automatic Modern-Hopfield Episodic Memory for Orthogonal DPC + tPC-H](experimental_fusions/dpc_episodic_memory.md)
  - [1-Shot Arbitrary Sequence Memory for tPC-H (Whitened-MCAHN)](experimental_fusions/whitened_sequence_memory.md)
  - [Titans / HOPE Continuum Neural Memory & Unified 3-Tier Memory Hierarchy](experimental_fusions/titans_hope_hierarchy.md)
  - [Heteroscedastic & Attentional Precision (Pillar 1)](experimental_fusions/heteroscedastic_attentional_precision.md)
  - [Decoupled Bayesian Epistemic Heads (Pillar 2)](experimental_fusions/bayesian_epistemic_heads.md)
  - [Post-Settle Laplace State Uncertainty & Multi-Particle EFE Rollouts (Pillar 3)](experimental_fusions/laplace_and_efe_rollouts.md)
  - [Explicit Multi-Horizon Prediction, Discrete Action / EFE Control & 3-Tier Memory Calibration](experimental_fusions/action_and_multihorizon.md)
  - [Orthogonal Nonparametric Discrete AIF, Active Reasoning (BMR), DP-PAM Memory & Object Slots](experimental_fusions/discrete_aif_and_dp_pam.md)
  - [v0.4 Fusions: Settling Sparsity, Cognitive Control, Tier-2.5 Product-Key Memory, Hybrid rSLDS & Allocentric Object Identity](experimental_fusions/settling_cognitive_control_and_tier25_fusions.md)
  - [Agentic & 3-Tier Memory Fusions for Predictive Brain Networks (PBN)](experimental_fusions/pbn_agentic_fusions.md)
