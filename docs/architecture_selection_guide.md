# Architecture Selection Guide: Recommended General-Purpose Stacks

`pc-nox` supports a wide range of Predictive Coding architectures, depth-scaling mechanisms, temporal modulations, and associative memory modules. Not every feature should be turned on at once — some are clear general-purpose defaults, while others are specialised tools or superseded by stronger fusions.

Use this guide to pick the **cleanest, highest-leverage stack** for your task. For low-level temporal dynamical pitfalls (e.g. `orthogonal_penalty`, why `RMSNorm` hurts blank-gap memory, inner vs outer skips), see [Practical Design Guidelines](temporal_design_guidelines.md).

---

## 1. Task -> Recommended Stack Matrix

| Use Case | Recommended Architecture | Key Defaults | Skip / Avoid |
| :--- | :--- | :--- | :--- |
| **General online temporal world model / video / forecasting** | **`tPC-H` (Stage-1 leaky `core`) + Single Global Orthogonal `DpcModulatorNode`** | `leaky_top_layers=1`, `trace_mode="accumulate"`, `orthogonal_penalty=0.05`, `td_act_fn="tanh"`, `activity_norm="none"`, global `dpc_mod` on fast lower layers (`h0, h1`) via `Gain` (FiLM) or `LowRank(K=4, r=4)` | Modulating `core`; standalone `parents_curr -> op_rec` $K$-bases; outer skips on leaky layers; `RMSNorm` on sparse/blank streams |
| **Action / control-conditioned temporal world model** | **Above + Multiplicative Control Modulation** | `add_k_bases(specs, "core", num_bases=4, mod_mode="low_rank", mod_source="control_input")` (with `input_size=action_dim` on `core`) | Purely additive `control_input` when actions change transition physics rather than adding a bias |
| **1-shot arbitrary or aliased sequence memory + continual learning** | **Complementary Learning Systems (CLS): Orthogonal DPC `tPC-H` + Hidden-Space W-MCAHN (`whitened_sequence.py`)** | Attach W-MCAHN to a compact de-aliased latent slice ($D \le 512$, e.g. `("h0", "h1", "core")`), `similarity="whitened_cosine"`, `whiten_mode="sherman_morrison"`, `whiten_ridge=1e-2` | Pixel-space W-MCAHN on aliased sequences; dense $D \times D$ whitening on unpooled $D \gg 1000$ conv tensors |
| **Recurring-context episodic agent / offline sleep replay** | **Orthogonal DPC `tPC-H` + Automatic Episodic Memory (`episodic.py`)** | `recall_on_surprise_only=True`, store time-invariant `("dpc_mod",)` online or onset-aligned full context for cue-triggered open-loop recall | Storing end-of-segment spatial nodes (`core`/`h0`) for onset recall; using `episodic.py` as a blind default for general sequence modelling |
| **Deep static classification / multimodal generation** | **Deep `PcnNode` / `PcnConvNode` + bPC + HEP + RMSNorm + Outer Skips (+ optional Meta-PCN)** | `td_act_fn="silu"`, `activity_norm="rms"`, `highway_alpha=0.1`, `skip_span=2`, `weight_norm="variance"` (with Meta-PCN) | Mixing temporal `orthogonal_penalty` or `DpcModulatorNode` into purely static problems |

---

## 2. The General-Purpose Temporal Champion: Complementary Learning Systems (CLS)

If your goal is maximum **temporal intelligence and continual online learning** in a single `pc-nox` setup, the best general combination is **Orthogonal DPC + `tPC-H`** (neocortical world model) paired with **Hidden-Space W-MCAHN** (hippocampal 1-shot sequence tape):

1. **Neocortex — `tPC-H` + Single Global Orthogonal `DpcModulatorNode`** ([orthogonal_dpc.md](experimental_fusions/orthogonal_dpc.md)):
   - Learns smooth, noise-robust, compositionally generalising dynamics online via local PC + Stage-1 multi-timescale eligibility traces (`core` leaky/traced, lower `h0, h1` fast).
   - **Modulation mode choice:**
     - **`mod_mode="gain"` (FiLM):** Best default for **multi-step open-loop rollouts**, high-dimensional visual/conv stacks, and minimal parameter overhead (−30% 5-step rollout MSE in benchmarks).
     - **`mod_mode="low_rank"` (`K=4, r=4`):** Best for **sharp 1-step regime switching** (−23.5% steady MSE).
   - **Dynamics mode choice:**
     - **`dynamics_mode="adaptive"`:** Best for noisy streams and unseen compositional regime switches; **requires** using `adaptive_dpc.py` runners (or passing `modulator_gates` explicitly — `GraphModel.settle_scan` emits a `UserWarning` if omitted).
     - **`dynamics_mode="sticky"`** (optionally `use_recurrent=True`): Best drop-in choice when you want compatibility with standard runners (`make_train_run_traced`, `make_future_train_step_traced`) with zero gate-plumbing overhead.
   - **Optional action hook:** When your environment supplies actions/ego-motion vectors $u_t \in \mathbb{R}^{d_u}$, pass `input_size=d_u` and add multiplicative `mod_source="control_input"` modulation on `op_rec` ([dpc_k_bases.md](experimental_fusions/dpc_k_bases.md)).

2. **Hippocampus — `tPC-H` Hidden-Space W-MCAHN** ([whitened_sequence_memory.md](experimental_fusions/whitened_sequence_memory.md)):
   - Operates on packed settled hidden states $\hat{\mathbf{z}}_t$ (e.g. `("h0", "h1", "core")`, $D \le 512$) with **zero weight updates** to `tPC-H`.
   - Provides what gradient-based PC cannot: **1-shot memorisation of arbitrary, discontinuous, or aliased sequences** (`A -> B -> C -> B -> D`), resistance to correlated backgrounds and bright-frame attractors (13.8×–83.7× lower MSE than linear tPC), zero catastrophic forgetting, and automatic TTL eviction of one-off distractors.

### Copy-Pasteable Starter Recipe

```python
import equinox as eqx
import jax.random as jr
import optax

from pc_nox.memory import (
    WhitenedSequenceMemoryConfig,
    context_dim,
    init_whitened_sequence_memory,
    memorise_sequence_oneshot,
    recall_arbitrary_sequence,
)
from pc_nox.models.graph import GraphModel
from pc_nox.models.graph.adaptive_dpc import make_train_run_traced_adaptive
from pc_nox.models.graph.optim_utils import grouped_optimiser
from pc_nox.utils.node_specs import add_dpc_modulator, make_config, make_tpch_specs

# 1. Build Stage-1 tPC-H + single global orthogonal DPC modulator (modulating fast layers only!)
specs = make_tpch_specs(
    obs_dim=16, num_hidden=2, min_width=24,
    leaky_top_layers=1, max_delay=15,
)
specs = add_dpc_modulator(
    specs, ["h0", "h1"],               # leave leaky traced `core` unmodulated
    name="dpc_mod", dim=8,
    mod_mode="gain",                   # "gain" (FiLM) for rollouts/scale; "low_rank" (K=4, r=4) for regime switching
    dynamics_mode="adaptive",          # or "sticky" to use standard / future runners without modulator_gates
    alpha_min=0.02, alpha_max=0.85,
    min_precision_scale=0.05, td_precision=0.3,
)
cfg = make_config(
    specs, td_act_fn="tanh",
    orthogonal_penalty=0.05, orthogonal_scope="rec",
    trace_mode="accumulate",
)
model = GraphModel(cfg, key=jr.PRNGKey(0))

p_opt = optax.adam(1.5e-3)
a_opt = grouped_optimiser(cfg, optax.sgd, 0.15, {"kind:dpc_modulator": 2.0}, target="states")
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

# Online neocortical training (passes surprise-driven modulator_gates automatically)
train_run = make_train_run_traced_adaptive(p_opt, a_opt, n_infer_steps=15, run_length=50)

# 2. Attach 1-shot de-aliased sequence memory on compact hidden states (D <= 512)
latent_nodes = ("h0", "h1", "core")
mem_cfg = WhitenedSequenceMemoryConfig(
    capacity=256, beta=30.0,
    similarity="whitened_cosine", whiten_mode="sherman_morrison", whiten_ridge=1e-2,
)
seq_mem = init_whitened_sequence_memory(context_dim(model, latent_nodes), mem_cfg)
```

---

## 3. Honest Summary: What to Prefer vs. What to Skip

- **Prefer `Orthogonal DPC` over standalone `K-Bases`:** Standalone `parents_curr -> op_rec` modulation is strictly outperformed by a single global `DpcModulatorNode`. Keep `add_k_bases` mainly for `mod_source="control_input"` when actions modulate transition dynamics.
- **Prefer Global over Per-Layer DPC Modulators (start simple):** A single global `DpcModulatorNode` gave better zero-shot compositional generalisation and lower overhead than per-layer modulators on compact stacks. Reach for `add_per_layer_dpc_modulators` only on deep multi-timescale visual hierarchies where lower and upper dynamics genuinely switch on separate clocks.
- **Prefer `W-MCAHN` (`whitened_sequence.py`) over `EpisodicMemory` (`episodic.py`) for sequence recall:** `episodic.py` shines when recalling a compact context/regime vector (`dpc_mod` or onset state) at recurring landmarks or running offline generative replay (`consolidate_replay`), but requires more threshold tuning and ~2× online settling compute (for counterfactual reconsolidation checks). `whitened_sequence.py` is far cleaner, sharper, and truly 1-shot for arbitrary/aliased sequences.
- **Keep W-MCAHN latent dimension $D \le 512$:** Online Sherman–Morrison whitening maintains a dense $D \times D$ precision matrix $\mathbf{P}$. For convolutional models, attach W-MCAHN to a compact upper dense/pooled latent node rather than raw spatial feature maps.
