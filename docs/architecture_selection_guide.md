# Architecture Selection Guide: Recommended General-Purpose Stacks

`pc-nox` supports a wide range of Predictive Coding architectures, depth-scaling mechanisms, temporal modulations, and associative memory modules. Not every feature should be turned on at once — some are clear general-purpose defaults, while others are specialised tools or superseded by stronger fusions.

Use this guide to pick the **cleanest, highest-leverage stack** for your task. For low-level temporal dynamical pitfalls (e.g. `orthogonal_penalty`, why `RMSNorm` hurts blank-gap memory, inner vs outer skips), see [Practical Design Guidelines](temporal_design_guidelines.md).

---

## 1. Task -> Recommended Stack Matrix

| Use Case | Recommended Architecture | Key Defaults | Skip / Avoid |
| :--- | :--- | :--- | :--- |
| **General continual temporal intelligence (Recommended Default)** | **Ultimate 3-Tier Memory Hierarchy (`make_recommended_temporal_model` + `init_memory_hierarchy` + `make_memory_hierarchy_step`)** | Tier 1: Stage-1 `tPC-H` + Global Orthogonal DPC (`Gain`/`adaptive`); Tier 2: HOPE CMS `(1, 4, 16)` + Titans momentum/forgetting; Tier 3: Upgraded W-MCAHN (`branch_aware`, auto `low_rank_diag` when $D > 256$, obs anchor refresh) | Modulating `core`; standalone `parents_curr -> op_rec` $K$-bases; outer skips on leaky layers; `RMSNorm` on sparse/blank streams |
| **Action / control-conditioned temporal world model** | **Above + `action_dim > 0`** | `make_recommended_temporal_model(..., action_dim=d_u)` (attaches multiplicative `control_input -> op_rec` modulation on `core`) | Purely additive `control_input` when actions change transition physics rather than adding a bias |
| **Pure neocortical world model / video forecasting (no external memory)** | **`tPC-H` (Stage-1 leaky `core`) + Single Global Orthogonal `DpcModulatorNode`** | `leaky_top_layers=1`, `trace_mode="accumulate"`, `orthogonal_penalty=0.05`, `td_act_fn="tanh"`, `activity_norm="none"`, global `dpc_mod` on fast lower layers (`h0, h1`) via `Gain` (FiLM) or `LowRank(K=4, r=4)` | Modulating `core`; `adaptive` without `modulator_gates` (use `adaptive_dpc.py` or `"sticky"`) |
| **Recurring-context episodic agent / offline sleep replay** | **Orthogonal DPC `tPC-H` + Automatic Episodic Memory (`episodic.py`)** | `recall_on_surprise_only=True`, store time-invariant `("dpc_mod",)` online or onset-aligned full context for cue-triggered open-loop recall | Storing end-of-segment spatial nodes (`core`/`h0`) for onset recall; using `episodic.py` as a blind default for general sequence modelling |
| **Deep static classification / multimodal generation** | **Deep `PcnNode` / `PcnConvNode` + bPC + HEP + RMSNorm + Outer Skips (+ optional Meta-PCN)** | `td_act_fn="silu"`, `activity_norm="rms"`, `highway_alpha=0.1`, `skip_span=2`, `weight_norm="variance"` (with Meta-PCN) | Mixing temporal `orthogonal_penalty` or `DpcModulatorNode` into purely static problems |

---

## 2. The General-Purpose Temporal Default: Ultimate 3-Tier Memory Hierarchy

If your goal is maximum **temporal intelligence and continual online learning** in a single `pc-nox` setup, the recommended default is the **Unified 3-Tier Memory Hierarchy** ([titans_hope_hierarchy.md](experimental_fusions/titans_hope_hierarchy.md)):

1. **Tier 1 — Slow Neocortex (`tPC-H` + Single Global Orthogonal `DpcModulatorNode`, [orthogonal_dpc.md](experimental_fusions/orthogonal_dpc.md)):**
   - Learns smooth, noise-robust, compositionally generalising physics online via local PC + Stage-1 multi-timescale eligibility traces (`core` leaky/traced, lower `h0, h1` fast).
   - `mod_mode="gain"` (FiLM) for sharpest multi-step rollouts & visual scale, or `mod_mode="low_rank"` (`K=4, r=4`) for discrete regime switching; optional `action_dim > 0` enables multiplicative `control_input -> op_rec` action modulation.
2. **Tier 2 — Mid-Term Continuum Neural Memory (`TitansHopeMemoryState`, [titans_hope_hierarchy.md](experimental_fusions/titans_hope_hierarchy.md)):**
   - Multi-frequency HOPE Continuum Memory System (`chunk_periods=(1, 4, 16)`) updated online via Titans surprise-momentum and adaptive forgetting.
   - Compresses recurring patterns into fixed-size residual MLPs that **generalise/interpolate across noisy or novel similar queries** (−49% MSE on noisy motifs) while resisting catastrophic forgetting across interleaved tasks (2.5× less forgetting than single-level Titans).
3. **Tier 3 — Fast 1-Shot Episodic Tape (Upgraded `WhitenedSequenceMemoryState`, [whitened_sequence_memory.md](experimental_fusions/whitened_sequence_memory.md)):**
   - Non-parametric Whitened-MCAHN in `tPC-H`'s de-aliased hidden space with **branch-aware multimodal recall**, **automatic $\mathcal{O}(D \cdot r)$ Woodbury whitening** when $D > 256$, **residual-error / surprise-gated writes**, and **observation-anchor drift refresh** (`refresh_memory_hierarchy`).
   - Delivers instant 1-shot verbatim & aliased sequence recall (−78% to −95% MSE on unseen aliased sequences) with automatic TTL eviction of one-off distractors.

### Copy-Pasteable Starter Recipe (Recommended Default)

```python
import equinox as eqx
import jax.random as jr
import optax

from pc_nox.memory import (
    init_memory_hierarchy,
    make_memory_hierarchy_step,
    make_recommended_temporal_model,
    refresh_memory_hierarchy,
)

# 1. Build Tier-1 backbone (Stage-1 tPC-H + Global Orthogonal DPC; set action_dim > 0 if actions exist)
model, a_opt = make_recommended_temporal_model(
    obs_dim=16, num_hidden=2, min_width=24,
    leaky_top_layers=1, max_delay=15,
    mod_dim=8, mod_mode="gain", dynamics_mode="adaptive",
)

# 2. Initialise Tier 2 (Titans/HOPE CMS) + Tier 3 (Upgraded W-MCAHN) + adaptive surprise gates
hier, latent_nodes, hier_cfg = init_memory_hierarchy(model)

# 3. Single JIT-compiled online step driving all 3 tiers automatically
p_opt = optax.adam(1.5e-3)
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
step = make_memory_hierarchy_step(a_opt, latent_nodes, hier_cfg, param_optim=p_opt, n_infer_steps=15)

# Online loop (pass key=... for stochastic branch-aware recall on multimodal forks)
model, opt_state, hier, info = step(
    model, hier, {"obs": frame_t}, param_opt_state=opt_state, key=jr.PRNGKey(t),
)

# Periodically refresh Tier-3 observation anchors if Tier-1 weights have drifted significantly:
# hier = refresh_memory_hierarchy(model, hier, latent_nodes, hier_cfg, activity_optim=a_opt)
```

---

## 3. Honest Summary: What to Prefer vs. What to Skip

- **Start with `make_recommended_temporal_model` + `init_memory_hierarchy`:** Automatically wires adaptive surprise gates (no `modulator_gates` discipline needed), selects `low_rank_diag` Woodbury whitening whenever $D > 256$, and arbitrates all three tiers seamlessly.
- **Prefer `Orthogonal DPC` over standalone `K-Bases`:** Standalone `parents_curr -> op_rec` modulation is strictly outperformed by a single global `DpcModulatorNode`. Keep `add_k_bases` for `mod_source="control_input"` (`action_dim > 0`) when actions modulate transition dynamics.
- **Prefer Global over Per-Layer DPC Modulators (start simple):** A single global `DpcModulatorNode` gave better zero-shot compositional generalisation and lower overhead than per-layer modulators on compact stacks.
- **Prefer `Titans/HOPE CMS + Upgraded W-MCAHN` over `episodic.py` for general continual streams:** `episodic.py` remains useful specifically for recurring-landmark regime recall or offline generative sleep replay (`consolidate_replay`), whereas the 3-tier hierarchy covers smooth physics, noisy generalisation, and 1-shot aliased recall out of the box.
