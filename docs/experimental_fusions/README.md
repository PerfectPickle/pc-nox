# Experimental Fusions

`pc-nox` is designed to compose ideas across Predictive Coding papers into unified architectures that do not appear directly in any single reference paper. This directory documents those fusions succinctly with their exact mathematical formulation.

- [tPC-H + tPC-E (Nonlinear Hierarchical Eligibility Traces)](tpch_tpce.md) — Generalising tPC-E's leaky integration and eligibility traces from a single linear layer to deep nonlinear tPC-H hierarchies (`"readout"` vs `"accumulate"` trace modes).
- [Bidirectional tPC-H & Depth-Scaling Fusions](bidirectional_tpch_and_depth_fusions.md) — Combining tPC-H temporal nodes with bPC bottom-up pathways, bidirectional Highway Error Propagation, dual-pathway Auxiliary Skip Neurons, RMSNorm, Meta-PCN, and delayed multi-horizon forecasting.
