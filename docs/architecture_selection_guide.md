# Architecture Selection Guide: Recommended General-Purpose Stacks

`pc-nox` supports a wide range of Predictive Coding architectures, depth-scaling mechanisms, temporal modulations, and associative memory modules. Not every feature should be turned on at once — some are clear general-purpose defaults, while others are specialised tools or superseded by stronger fusions.

Use this guide to pick the **cleanest, highest-leverage stack** for your task. For low-level temporal dynamical pitfalls (e.g. `orthogonal_penalty`, why `RMSNorm` hurts blank-gap memory, inner vs outer skips), see [Practical Design Guidelines](temporal_design_guidelines.md).

---

## 1. Task -> Recommended Stack Matrix

| Use Case | Recommended Architecture | Key Defaults | Skip / Avoid |
| :--- | :--- | :--- | :--- |
| **General continual temporal intelligence (Recommended Default)** | **Ultimate 3-Tier DP-PAM Memory Hierarchy (`build_temporal_system` / `build_conv_temporal_system`)** | Tier 1: Stage-1 `tPC-H` + Global Orthogonal DPC (`Gain`/`adaptive`) + auto-calibrated `obs_td_precision`; Tier 2: HOPE CMS `(1, 4, 16)` + Titans momentum/forgetting + interleaved CLS replay; Tier 3: Upgraded W-MCAHN (`branch_aware`, auto `similarity_threshold`, `ttl_mismatch_decay=0.5`, online `adaptive_tier3_trust=True`, auto `low_rank_diag` when $D > 256$) + **auto-calibrated DP-Cache novelty gating & PAM co-occurrence (`enable_dp_pam=True` default)** | Modulating `core`; standalone `parents_curr -> op_rec` $K$-bases; outer skips on leaky layers; `RMSNorm` on sparse/blank streams |
| **Action / control-conditioned agent & Active Inference (discrete EFE / VFE)** | **Above + `action_dim > 0`, `intero_dim > 0` + `BayesianActionHorizonBank` / `BayesianHabitualPolicyState` / `plan_discrete_efe(..., cem_state=...)`** | `build_temporal_system` / `build_conv_temporal_system` auto-wires `control_mod` on `core`, static `action_mod(use_control_input=True)` on lower fast/conv layers, action-keyed Tier 2/3, `prior_align_weight=0.5`, and calibrated `intero` precision. Use AXIOM warm-started 1-iter structured CEM (`DiscreteCEMState`) whenever `A^H > exact_max_policies`; use `SuccessorFeatureBank` when goals change zero-shot | Action-blind Tier-2/3 memory; feeding `probs` alone without `one_hot(a)`; `dynamics_mode="adaptive"` on `action_mod`; raw pixel exteroceptive VFE penalties (`w_ext > 0`) in visual driving |
| **Long-horizon, multi-room, multi-object or active-reasoning agent** | **Above + `enable_discrete_aif=True` (+ `enable_object_slots=True`, `enable_hybrid_rslds=True`, `enable_rnn_successor=True`) + Pillar-2/3 BMR + Cognitive Control** | One-flag plug-and-play `ExpandingRegimeState` + `MacroSRState` + periodic BMR (`bmr_every=250`), `OnlineHybridRsldsState` (first-exit Semi-MDP + DARE/LQR), single-matrix flexible-horizon `WhitenedRnnSuccessorState`, closed-loop `plan_reactive_f_active`, 4-tier `MetaControlState` & calibration-free `IntermittentPlanState`, plus allocentric multi-view `AllocentricPoEState` / `ObjectSlotState` / `StructuralParticleEnsemble` | Turning on `enable_object_slots`, `enable_hybrid_rslds`, or `w_model_ig` on simple single-body reactive control (`CartPole`); undamped `alm_decay=0.0` on long settling budgets (use damped `alm_alpha=0.15, alm_decay=0.08`) |
| **High-capacity continual semantic streams / rapid delayed-reward adaptation** | **3-Tier Hierarchy + `enable_product_key=True`, `enable_stratified_novelty=True`, `enable_path_vector=True` (+ `prox_l1` / `channel_kwta_ratio`)** | Tier-2.5 $\mathcal{O}(\sqrt{N})$ sparse `ProductKeyMemoryState` (auto semantic `(state, action)` split), layer-stratified ART vigilance slow-weight protection (`StratifiedNoveltyState`), Non-Hebbian HD `PathVectorPolicyState` + rotating BTSP windows, exact proximal $L_1$ sparsity (`prox_l1`), and exception-only episodic patching (`ExceptionMemoryState`) | Dense unconstrained Tier-1 updates under extreme semantic OOD without ART vigilance gating |
| **Explicit long-horizon / multi-horizon forecasting (non-rollout)** | **Decoupled Two-Pass `HorizonRingBuffer` + `BayesianRandomFeatureHorizonHead` (continual) or `FixedHorizonHead` / `DeltaTFiLMHead` (stationary)** | `init_bayesian_rf_horizon_head` (auto `rf_dim` & `cov_mode`, 3.5× less continual forgetting, closed-form Parameter IG); `log_spaced_horizons` + `auto_depth_horizon_map`; use `pool_spatial_target` on `TpchConvNode` | Two-ended in-graph delayed PC (`P2`, degrades live perception via weight staleness); stop-grad lower-layer latent targets on online `TpchConvNode` (basis drift) |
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

### Copy-Pasteable Starter Recipe (Plug-'n-Play Recommended Default)

```python
import equinox as eqx
import jax.random as jr
import optax

from pc_nox.memory import (
    build_temporal_system,
    load_hierarchy_checkpoint,
    refresh_memory_hierarchy,
    save_hierarchy_checkpoint,
)

# 1. One-call plug-'n-play setup (only obs_dim required; shape-aware defaults auto-computed)
p_opt = optax.adam(1.5e-3)
sys = build_temporal_system(
    obs_dim=16, num_hidden=2, min_width=32,
    param_optim=p_opt,
    # DP-PAM (`enable_dp_pam`) is auto-enabled with Tier-3 W-MCAHN!
    # Opt-in v0.4 settling & continual/AIF fusions with 1 flag each:
    # prox_l1=0.01, alm_alpha=0.15, enable_stratified_novelty=True,
    # enable_product_key=True, enable_rnn_successor=True, enable_path_vector=True,
    # enable_hybrid_rslds=True, enable_discrete_aif=True, enable_object_slots=True
)
model, hier = sys.model, sys.hier_state
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

# 2. Online loop (adaptive surprise gates, Tier 2 CMS & Tier 3 W-MCAHN run automatically)
model, opt_state, hier, info = sys.step_fn(
    model, hier, {"obs": frame_t}, param_opt_state=opt_state, key=jr.PRNGKey(t),
)

# 3. Save & resume complete 3-tier checkpoint (with auto-resolved metadata included!)
ckpt = save_hierarchy_checkpoint(
    model, hier, sys.latent_nodes, sys.hier_config,
    path="checkpoints/my_run", metadata={**sys.metadata, "dataset": "ring"}, opt_state=opt_state,
)
loaded = load_hierarchy_checkpoint(ckpt, optim=p_opt)

# Periodically refresh Tier-3 observation anchors if Tier-1 weights have drifted significantly:
# hier = refresh_memory_hierarchy(model, hier, sys.latent_nodes, sys.hier_config, activity_optim=sys.activity_optim)
```

> **Standalone spec-builder shorthand:** If you build your own `GraphModel` via `make_tpch_config(...)`, you can also toggle Orthogonal DPC and multiplicative action modulation directly with `make_tpch_config(obs_dim=16, num_hidden=2, min_width=32, leaky_top_layers=1, dpc_modulator=True, control_mod=False)`.

---

## 3. Honest Summary: What to Prefer vs. What to Skip

- **Start with `make_recommended_temporal_model` + `init_memory_hierarchy`:** Automatically wires adaptive surprise gates (no `modulator_gates` discipline needed), selects `low_rank_diag` Woodbury whitening whenever $D > 256$, and arbitrates all three tiers seamlessly.
- **Prefer `Orthogonal DPC` over standalone `K-Bases`:** Standalone `parents_curr -> op_rec` modulation is strictly outperformed by a single global `DpcModulatorNode`. Keep `add_k_bases` for `mod_source="control_input"` (`action_dim > 0`) when actions modulate transition dynamics.
- **Prefer Global over Per-Layer DPC Modulators (start simple):** A single global `DpcModulatorNode` gave better zero-shot compositional generalisation and lower overhead than per-layer modulators on compact stacks.
- **Prefer `Titans/HOPE CMS + Upgraded W-MCAHN` over `episodic.py` for general continual streams:** `episodic.py` remains useful specifically for recurring-landmark regime recall or offline generative sleep replay (`consolidate_replay`), whereas the 3-tier hierarchy covers smooth physics, noisy generalisation, and 1-shot aliased recall out of the box.
- **Prefer `BayesianRandomFeatureHorizonHead` / `BayesianActionHorizonBank(rf_dim="auto")` for continual online heads:** Fixed nonlinear random features + conjugate Bayesian RLS resist catastrophic forgetting **3.5×** better than Adam MLPs or shallow PCN heads while exposing exact epistemic Parameter IG at $\approx 0.13\text{ ms/step}$. See [action_and_multihorizon.md](experimental_fusions/action_and_multihorizon.md) for full math, calibration rules, and experimental tables.
- **Prefer damped `PC-ALM` (`alm_alpha=0.15, alm_decay=0.08`) & `prox_l1` on deep unidirectional SGD-settled stacks (without HEP):** Damped dual ascent cuts deep 6-layer backprop gradient mismatch by **3.1×** with zero long-$T$ ringing, while exact proximal $L_1$ (scaled $\lesssim 0.05 \cdot \text{activity\_lr}$) yields exact zero activations and zero outgoing weight drift. On temporal conv+dense stacks already using `optax.adam` activity settling + `HEP` + `bPC`, keep `alm_alpha=0.0` (stacking PC-ALM on top of Adam+HEP+bPC degrades multi-horizon latent smoothness). See [settling_cognitive_control_and_tier25_fusions.md](experimental_fusions/settling_cognitive_control_and_tier25_fusions.md) for all v0.4 settling, cognitive-control, Tier-2.5 Product-Key, Hybrid rSLDS, and allocentric object-identity modules.
