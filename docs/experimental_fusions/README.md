# Experimental Fusions

`pc-nox` is designed to compose ideas across Predictive Coding papers into unified architectures that do not appear directly in any single reference paper. This directory documents those fusions succinctly with their exact mathematical formulation.

- [tPC-H + tPC-E (Nonlinear Hierarchical Eligibility Traces)](tpch_tpce.md) — Generalising tPC-E's leaky integration and eligibility traces from a single linear layer to deep nonlinear tPC-H hierarchies (`"readout"` vs `"accumulate"` trace modes).
- [Bidirectional tPC-H & Depth-Scaling Fusions](bidirectional_tpch_and_depth_fusions.md) — Combining tPC-H temporal nodes with bPC bottom-up pathways, bidirectional Highway Error Propagation, dual-pathway Auxiliary Skip Neurons, RMSNorm, Meta-PCN, and delayed multi-horizon forecasting.
- [DPC-Modulated $K$-Basis Transitions in tPC-H](dpc_k_bases.md) — Multiplicative $K$-basis, low-rank, and gain-modulated recurrent transitions (`op_rec`) on `TpchHiddenNode` / `TpchControlNode`, compatible with tPC-E eligibility traces and all depth-scaling features.
- [Orthogonal DPC Modulators & Adaptive Surprise-Gated Dynamics](orthogonal_dpc.md) — Single-global and per-layer `DpcModulatorNode`s orthogonal to `tPC-H`, with sticky/recurrent persistence priors and online normalised surprise-gated adaptive leakiness (`adaptive_dpc.py`).
- [Automatic Modern-Hopfield Episodic Memory for Orthogonal DPC + tPC-H](dpc_episodic_memory.md) — Pure-JAX Modern Continuous Hopfield episodic store (`pc_nox/memory/episodic.py`) with surprise-initialised TTL, decay/eviction, recall reconsolidation, precision-weighted `external_priors` settling, cue-triggered sequence recall, and generative replay consolidation.
