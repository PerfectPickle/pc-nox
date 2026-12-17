# Automatic Modern-Hopfield Episodic Memory for Orthogonal DPC + tPC-H

**Source:** `pc_nox/memory/episodic.py`, `pc_nox/models/graph/model.py` (`external_priors` hook)  
**Tests:** `tests/graph/episodic_memory_test.py`

## Motivation

In Dynamic Predictive Coding (Jiang & Rao, 2024, Eqs. 31–36), episodic sequence memory binds a starting frame to a higher-level dynamics vector $\mathbf{r}^h$ using a manually triggered, offline 1-layer linear PCN. That associative layer suffers from linear capacity limits ($\mathcal{O}(D)$), catastrophic forgetting, and manual write/recall calls.

When paired with an Orthogonal DPC + `tPC-H` `GraphModel`, we obtain a strictly stronger, **automatic, continual, online** episodic memory by replacing the linear PCN with a fixed-capacity, pure-JAX **Modern Continuous Hopfield Network** (Ramsauer et al., 2020) equipped with surprise-initialised time-to-live (TTL) decay, reconsolidation, and generative replay consolidation.

## Mathematical Formulation

### 1. Factorised Episodic Store

The store (`EpisodicMemoryState`) maintains $C$ fixed slots of key–value pairs $(\mathbf{k}_i, \mathbf{v}_i)$ alongside scalar metadata $(\tau_i, m_i, c_i, s_i)$ for TTL, validity mask, recall count, and surprise:

- **Key $\mathbf{k}_i \in \mathbb{R}^{d_k}$:** onset sensory observation (`obs`) or settled lower-layer latent state (e.g. `h0`) captured at the start $t_0$ of a segment.
- **Value $\mathbf{v}_i \in \mathbb{R}^{d_v}$:** packed context/dynamics vector across `context_nodes` — either purely time-invariant dynamics (`("dpc_mod",)`), or full onset context (`("core", "h1", "h0", "dpc_mod")`) when cue-anchored open-loop recall is desired.

### 2. Modern Continuous Hopfield Retrieval

Given a query cue $\mathbf{q} \in \mathbb{R}^{d_k}$:

$$
\sigma_i = \operatorname{sim}(\mathbf{k}_i, \mathbf{q}), \qquad
a_i = \frac{m_i \exp(\beta \sigma_i)}{\sum_{j=1}^C m_j \exp(\beta \sigma_j)}, \qquad
\tilde{\mathbf{v}} = \sum_{i=1}^C a_i \mathbf{v}_i
$$

where $\operatorname{sim}$ is `"cosine"` (default) or `"dot"`. Retrieval fires (`hit = True`) only when $\max_{i: m_i=1} \sigma_i \ge \theta_{\text{sim}}$.

### 3. Precision-Weighted Prior Injection into `GraphModel` Settling

On a confident recall hit, $\tilde{\mathbf{v}}$ is unpacked into per-node targets $\tilde{\mathbf{z}}_n$ and injected into `GraphModel.settle_scan` via `external_priors={n: (target, prec)}`:

$$
E_{\text{total}} = E_{\text{graph}} + \sum_{n \in \text{context}} \frac{\pi_{\text{mem}}}{2} \left\| \mathbf{z}_{n, t} - \tilde{\mathbf{z}}_n \right\|_2^2
$$

where $\pi_{\text{mem}}$ scales with recall confidence. Because this is a soft precision-weighted quadratic prior (not a hard overwrite), sensory prediction errors from the live stream can still override a false or outdated recall during settling.

### 4. Surprise-Initialised TTL, Decay, Eviction & Reconsolidation

1. **Automatic Event-Boundary Write:** Online normalised surprise gates $g_t$ from `adaptive_dpc` detect regime boundaries ($g_t \ge \theta_{\text{write}}$ after `min_segment_len` steps, or at `max_segment_len`). The completed segment is written with initial TTL:
   $$
   \tau_{\text{init}} = \operatorname{clip}\!\left(\tau_{\text{base}} + \tau_{\text{scale}} \cdot s_{\text{peak}},\; 0,\; \tau_{\max}\right)
   $$
   Duplicate keys ($\sigma_{\max} \ge \theta_{\text{dedup}}$) reinforce in-place via exponential blending (`value_blend`) and TTL boost. When full, the lowest-TTL slot is evicted.
2. **Per-Step Decay & Eviction:** $\tau_i \leftarrow \max(\gamma \tau_i - \delta, 0)$; slots with $\tau_i < \tau_{\text{evict}}$ are cleared ($m_i \leftarrow \text{False}$).
3. **Recall Reconsolidation:** On frame $t+1$, `make_episodic_step` compares the recalled trajectory's prior MSE against the counterfactual unassisted trajectory. If recall reduced error ($\text{MSE}_{\text{recalled}} < 0.98\,\text{MSE}_{\text{unassisted}}$), the winning slot's TTL is boosted ($\tau_i \leftarrow \min(\tau_i + \Delta\tau_{\text{boost}}, \tau_{\max})$) and its `recall_count` is incremented.
4. **Generative Replay Consolidation (`consolidate_replay`):** Ranks stored episodes by priority $\tau_i (1 + c_i)$, unrolls top episodes open-loop through `GraphModel` to generate pseudo-observations, and applies local PC parameter updates to consolidate recurring episodic dynamics into neocortical weights.

## Empirical Findings (Switching 4-Regime Ring, `width=16`)

### Part A — 1-Shot Cue-Triggered 5-Step Open-Loop Sequence Recall

Four distinct episodes (`pos=0 -> +1`, `pos=4 -> -1`, `pos=8 -> +2`, `pos=12 -> -2`) are memorised in **1 shot** (zero weight updates) and recalled open-loop for 5 frames from a single starting frame `ep[0]`:

| Backbone (Stage-1 Adaptive Trained) | `NoMem` 5-Step MSE | `Core(t1)+DpcMod(t8)` | `FullOnset (core+h1+h0+dpc_mod)` | Improvement |
| --- | :---: | :---: | :---: | :---: |
| Orthogonal DPC `LowRank(K=4, r=4)` | 0.18981 | 0.21118 | **0.06893** | **−63.7%** |
| Orthogonal DPC `Gain(FiLM)` | 0.13327 | 0.10849 | **0.09303** | **−30.2%** |

> **Design Insight — Onset Alignment vs. Time-Invariant Dynamics:** `dpc_mod` ($\mathbf{r}^h$) is time-invariant across an episode and can be captured at segment end. By contrast, spatial/dynamical hidden states (`core`, `h1`, `h0`) evolve continuously — storing end-of-segment `core` injects stale phase into onset `t=0`, whereas onset-aligned state capture yields sharp 5-step recall. Also, `recall_sequence` must re-settle the cue frame from `zeros` (not `st0`) as `states_prev` so `op_rec` does not interpret the single cue frame as zero-velocity motion.

### Part B — Automatic Online Stream (Recurring Landmarks + Random Distractors)

Over an 18-episode online stream (2 recurring landmarks interspersed with random one-off distractors, capacity 16, `recall_on_surprise_only=True`):

| Backbone | Writes | Hits | Reconsolidations | Active Slots | `NoMem` `sw+1` MSE | `AutoEpisodic` `sw+1` MSE | Reduction |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Orthogonal DPC `LowRank(K=4, r=4)` | 17 | 7 | 5 | 5 / 16 | 0.15251 | **0.12388** | **−18.8%** |
| Orthogonal DPC `Gain(FiLM)` (future-sharpened) | 19 | 9 | 7 | 7 / 16 | 0.11202 | **0.09539** | **−14.8%** |

- One-off distractors automatically decayed and were evicted (`active = 5..7 / 16`), while recurring landmarks survived via reconsolidation (`max_recall_count` up to 5) and cut post-switch `sw+1` error by 15–19%.
- Setting `recall_on_surprise_only=True` restricts recall injection to onset/high-surprise frames so mid-segment steady tracking is never disrupted by spurious matches.

### Part C — Generative Replay Consolidation

Running 3 passes of `consolidate_replay` monotonically lowered mean generative replay energy (`1166.7 -> 1129.1 -> 1093.0` on `LowRank`; `5443.8 -> 5288.8 -> 5139.1` on `Gain`) and further improved recall MSE without any external frames.

## Minimal Usage

```python
from pc_nox.memory import (
    EpisodicMemoryConfig,
    context_dim, cue_dim,
    init_episodic_memory, init_segment_tracker,
    make_episodic_step, recall_sequence, consolidate_replay,
)
from pc_nox.models.graph.adaptive_dpc import init_surprise_state

mem_cfg = EpisodicMemoryConfig(
    capacity=64, beta=20.0, similarity="cosine",
    similarity_threshold=0.88, recall_on_surprise_only=True,
    ttl_base=35.0, ttl_surprise_scale=100.0, ttl_decay_rate=0.985,
)
mem = init_episodic_memory(cue_dim(model, "obs"), context_dim(model, ("dpc_mod",)), mem_cfg)
tracker = init_segment_tracker(model, "obs")
surp = init_surprise_state(model)

step = make_episodic_step(a_opt, "obs", ("dpc_mod",), mem_cfg, param_optim=p_opt)
model, opt_state, mem, tracker, surp, states, info = step(
    model, mem, tracker, surp, states, {"obs": frame_t}, param_opt_state=opt_state,
)
```

## Practical Assessment

- **Situational, not a blind default:** Use `episodic.py` when an agent repeatedly revisits recognisable contexts/landmarks and benefits from instant regime restoration or offline generative sleep-replay (`consolidate_replay`).
- **Trade-offs:** Requires careful threshold tuning (`similarity_threshold`, `write_gate_threshold`, `recall_on_surprise_only=True`) and runs a counterfactual unassisted `settle_scan` per online step for strict reconsolidation verification (~2× settling cost). For general **1-shot arbitrary or aliased sequence memory**, prefer [Whitened-MCAHN](whitened_sequence_memory.md). See the [Architecture Selection Guide](../architecture_selection_guide.md).
