# 1-Shot Arbitrary Sequence Memory for tPC-H (Whitened-MCAHN)

**Source:** `pc_nox/memory/whitened_sequence.py`  
**Tests:** `tests/graph/whitened_sequence_memory_test.py`

## Motivation

Standard `tPC-H` excels at learning smooth dynamical laws online, while [Automatic Modern-Hopfield Episodic Memory](dpc_episodic_memory.md) recalls reusable DPC dynamics vectors $\mathbf{r}^h$. Neither alone can memorise a brand-new, **arbitrary, non-smooth sequence** (including sequences with repeated identical frames) in **1 shot** with zero weight updates.

Conversely, Tang, Barron & Bogacz (*Sequential Memory with Temporal Predictive Coding*, NeurIPS 2023) proved that linear single-layer temporal PC learns the closed-form transition matrix

$$
\mathbf{W}^* = \left(\sum_t \mathbf{x}_{t+1} \mathbf{x}_t^\top\right) \left(\sum_t \mathbf{x}_t \mathbf{x}_t^\top + \lambda \mathbf{I}\right)^{-1}
$$

which acts as an **asymmetric Hopfield network equipped with an implicit inverse-covariance whitening metric** $\mathbf{P} = (\Sigma + \lambda \mathbf{I})^{-1}$, preventing correlated backgrounds and bright-frame distractors from collapsing retrieval into strong attractors. However, linear tPC is still limited to $\mathcal{O}(D)$ linear capacity, requires iterative weight updates, blurs offline rollouts when overloaded, and fails on aliased sequences in observation space.

Our fusion — a **Whitened Modern Continuous Asymmetric Hopfield Network (W-MCAHN)** operating in `tPC-H`'s settled hidden latent space — combines all three strengths in a single pure-JAX module.

## Mathematical Formulation

### 1. De-Aliased `tPC-H` Latent Transitions

Given an arbitrary observation sequence $(\mathbf{x}_0, \dots, \mathbf{x}_{T-1})$, a single forward pass through `GraphModel.settle_scan` (**zero weight updates**) produces settled latent states $\hat{\mathbf{z}}_t = \operatorname{pack}(\{\mathbf{z}_{n, t}\}_{n \in \mathcal{L}}) \in \mathbb{R}^D$ (typically $\mathcal{L} = (\text{h0}, \text{h1}, \text{core})$). Because `tPC-H`'s recurrent layers accumulate temporal context, repeated identical observations ($\mathbf{x}_1 = \mathbf{x}_4 = B$) map to **distinct latent states** ($\hat{\mathbf{z}}_1 \neq \hat{\mathbf{z}}_4$). Each consecutive latent transition $(\mathbf{k}_i, \mathbf{v}_i) = (\hat{\mathbf{z}}_{t-1}, \hat{\mathbf{z}}_t)$ is stored in a fixed-capacity JAX bank of $C$ slots.

### 2. Online $\mathcal{O}(D^2)$ Whitening via Exact Rank-1 Sherman–Morrison

Rather than inverting a $D \times D$ matrix per step ($\mathcal{O}(D^3)$), `whiten_mode="sherman_morrison"` maintains $\mathbf{P}_n = (\lambda \mathbf{I} + \mathbf{S}_n)^{-1}$ incrementally in $\mathcal{O}(D^2)$ per novel write (initialised at $\mathbf{P}_0 = \lambda^{-1}\mathbf{I}$):

- **Uncentered second-moment whitening** (`whiten_center=False`, default — matches tPC's $\sum \mathbf{x}_t \mathbf{x}_t^\top$ with zero centroid blind spot): $\mathbf{u}_n = \mathbf{k}_n$.
- **Centered covariance whitening** (`whiten_center=True`): exact Welford rank-1 increment $\mathbf{u}_n = \sqrt{\frac{n-1}{n}}(\mathbf{k}_n - \boldsymbol{\mu}_{n-1})$, maintaining $\mathbf{P}_n = (\lambda \mathbf{I} + \sum_{j=1}^n (\mathbf{k}_j - \boldsymbol{\mu}_n)(\mathbf{k}_j - \boldsymbol{\mu}_n)^\top)^{-1}$ to machine precision!
- **Rank-1 update:**
  $$
  \mathbf{P}_n = \mathbf{P}_{n-1} - \frac{(\mathbf{P}_{n-1}\mathbf{u}_n)(\mathbf{P}_{n-1}\mathbf{u}_n)^\top}{1 + \mathbf{u}_n^\top \mathbf{P}_{n-1} \mathbf{u}_n}, \qquad \mathbf{P}_n \leftarrow \tfrac{1}{2}(\mathbf{P}_n + \mathbf{P}_n^\top)
  $$
- **EWMA forgetting** (`cov_ewma_decay` $\rho > 0$): tracks non-stationary streams via $\mathbf{C}_t = (1-\rho)\mathbf{C}_{t-1} + \rho \mathbf{d}_t \mathbf{d}_t^\top$.
- **Exact ridge inversion** (`whiten_mode="exact"`): solves $(\lambda \mathbf{I} + \mathbf{S}_{\text{active}})\mathbf{P} = \mathbf{I}$ directly over currently valid slots.

> **Implementation Detail (GPU Precision):** All matrix products involving $\mathbf{P}$ use `jax.lax.Precision.HIGHEST` (full IEEE-754 FP32) to prevent NVIDIA Tensor Core TF32 (10-bit mantissa) catastrophic cancellation on ill-conditioned precision matrices.

### 3. Whitened Modern Hopfield Retrieval & TTL Lifecycle

For query $\mathbf{q} \in \mathbb{R}^D$, with $\tilde{\mathbf{k}}_i = \mathbf{k}_i - \boldsymbol{\mu}$ and $\tilde{\mathbf{q}} = \mathbf{q} - \boldsymbol{\mu}$:

$$
s_i = \frac{\tilde{\mathbf{k}}_i^\top \mathbf{P} \tilde{\mathbf{q}}}{\sqrt{\big(\tilde{\mathbf{k}}_i^\top \mathbf{P} \tilde{\mathbf{k}}_i + \epsilon\big)\big(\tilde{\mathbf{q}}^\top \mathbf{P} \tilde{\mathbf{q}} + \epsilon\big)}} \in [-1, 1], \qquad
\tilde{\mathbf{v}} = \sum_{i=1}^C \frac{m_i \exp(\beta s_i)}{\sum_{j=1}^C m_j \exp(\beta s_j)}\,\mathbf{v}_i
$$

Slot retention follows the same surprise-initialised TTL, multiplicative decay/eviction, deduplication, and recall reconsolidation lifecycle as `pc_nox/memory/episodic.py`. Retrieved latent states $\tilde{\mathbf{z}}_t$ are decoded back to observations via `GraphModel.predict`.

## Empirical Findings

### Experiment 4A — Correlated + $5\times$ Bright-Frame Sequences ($6 \times 10$ frames = 54 transitions $> D=32$, mean pairwise cosine = `0.953`, cue noise $\sigma=0.08$)

| Method | Offline Open-Loop MSE | Online 1-Step MSE |
| --- | :---: | :---: |
| Linear tPC (closed-form, Tang et al. 2023) | 0.05700 | 0.06276 |
| Unwhitened Dot MCAHN | 0.03988 | 0.03988 |
| Unwhitened Cosine MCAHN | 0.03689 | 0.03387 |
| **W-MCAHN (Sherman–Morrison, $\mathcal{O}(D^2)$)** | **0.00412** (**13.8×** better than tPC) | **0.00075** (**83.7×** better than tPC) |
| **W-MCAHN (Exact Ridge)** | **0.00412** (exact match) | **0.00075** (exact match) |
| W-MCAHN (Centered Welford SM) | 0.00418 | **0.00072** |

### Experiment 4B — 1-Shot Aliased Sequence Recall (`tPC_Memory.pdf` Fig. 6A)

Two unseen aliased sequences (`0->1->2->3->1->4->5` and `6->1->7->8->1->9->10`) sharing identical symbol `1` at four distinct junctions are memorised in **1 shot** (zero weight updates to `tPC-H`, which was only pretrained on random-order symbols with static reconstruction MSE `0.0248`):

| Memory Representation | Offline Open-Loop MSE | Symbol Recall Accuracy (12 transitions) |
| --- | :---: | :---: |
| Pixel-space W-MCAHN (`obs`) | 0.12603 | 33.3% (4/12 — collapses at repeated symbol `1`) |
| **`tPC-H` Hidden W-MCAHN (`h0, h1, core`) — Offline** | **0.02952** | **100.0% (12/12 exact)** |
| **`tPC-H` Hidden W-MCAHN (`h0, h1, core`) — Online** | **0.02952** | **100.0% (12/12 exact)** |

### Experiment 4C — Continual Online Stream (`make_sequence_memory_step`, Zero Weight Updates)

Feeding recurring aliased sequences `S0`, `S1` interleaved with 3 one-off distractor sequences `S2`, `S3`, `S4`:
- Immediately upon re-encountering `S0` & `S1`, W-MCAHN achieves **6/6 hits** and drops MSE from `0.2397 -> 0.0321` (**−86.6%**) on `S0` and `0.2128 -> 0.0269` (**−87.4%**) on `S1`.
- All 15 one-off distractor transitions automatically decayed and were evicted, converging to **`active_slots = 12 / 64`** — holding exclusively the 6 transitions of `S0` + 6 transitions of `S1` (reconsolidated with `max_recall_count = 3`) with zero catastrophic interference.

## Minimal Usage

```python
from pc_nox.memory import (
    WhitenedSequenceMemoryConfig,
    context_dim,
    init_whitened_sequence_memory,
    memorise_sequence_oneshot,
    recall_arbitrary_sequence,
)

latent_nodes = ("h0", "h1", "core")
mem_cfg = WhitenedSequenceMemoryConfig(
    capacity=256, beta=30.0,
    similarity="whitened_cosine", whiten_mode="sherman_morrison", whiten_ridge=1e-2,
)
mem = init_whitened_sequence_memory(context_dim(model, latent_nodes), mem_cfg)

# 1-shot memorisation (zero weight updates to GraphModel)
mem, _ = memorise_sequence_oneshot(model, mem, obs_seq, latent_nodes, mem_config=mem_cfg, activity_optim=a_opt)

# Autonomous open-loop recall from the first frame alone
recalled_frames, confidences = recall_arbitrary_sequence(
    model, mem, obs_seq[:1], latent_nodes, horizon=len(obs_seq) - 1,
    mode="offline", mem_config=mem_cfg, activity_optim=a_opt,
)
```

## Capacity, Upgrades & Associative Role

- **Capacity controls:** Physical storage capacity is set directly by `WhitenedSequenceMemoryConfig.capacity` (number of transition slots $C$). Theoretical separation capacity of Modern Hopfield softmax retrieval grows exponentially with latent dimension $D$ and inverse temperature `beta`, while effective working-memory lifetime is governed by `ttl_base`, `ttl_decay_rate`, `ttl_evict_threshold`, and `ttl_recall_boost`.
- **Hetero-associative memory:** W-MCAHN is a whitened **hetero-associative** Modern Continuous Hopfield Network mapping arbitrary key vectors $\mathbf{k}_i$ to value vectors $\mathbf{v}_i$; for sequences, $(\mathbf{k}_i, \mathbf{v}_i) = (\hat{\mathbf{z}}_{t-1}, \hat{\mathbf{z}}_t)$.
- **Four Production Upgrades:**
  1. **Surprise-Gated Keyframe Writes (`surprise_gated_writes=True`, `write_z_threshold`):** Tracks online Winsorised EWMA prediction error (`err_mean`, `err_var`, ignoring cold-start `has_prev=False` frames) and spends memory slots only on transitions that surprise `tPC-H`, multiplying effective capacity on smooth streams.
  2. **Branch-Aware & Top-$k$ Recall (`recall_mode="branch_aware"` / `"sample"` / `"top1"`, `query_top_k_branches`):** Computes attention Shannon entropy $H(\mathbf{a})$; when a cue is ambiguous across competing futures ($H > \theta_H$), avoids blurry softmax averaging by selecting or sampling a discrete branch (and exposes top-$k$ candidate continuations + probabilities for multi-branch rollouts / Active Inference).
  3. **$\mathcal{O}(D \cdot r)$ Low-Rank + Diagonal Whitening (`whiten_mode="low_rank_diag"`, `whiten_rank=r`):** Maintains an online rank-$r$ orthogonal covariance sketch $\mathbf{U} \in \mathbb{R}^{D \times r}$ plus diagonal residual $\mathbf{d} \in \mathbb{R}^D$ via $(r+1)\times(r+1)$ eigendecomposition and applies the Woodbury identity $(\mathbf{D} + \mathbf{U}\mathbf{U}^\top)^{-1}$ without ever allocating a $D \times D$ matrix — scaling cleanly to $D = 1024\text{–}4096+$.
  4. **Drift-Resistant Replay Key Refresh (`obs_anchor_dim > 0`, `refresh_whitened_sequence_memory`):** Optionally caches `(obs_{t-1}, obs_t)` anchors per slot and re-encodes valid slots (preserving consecutive recurrent chains, TTL, and `recall_count`) through updated `GraphModel` weights to eliminate representational drift.
- **Stationarity guidance:** For very long non-stationary streams with frequent slot eviction, use `cov_ewma_decay > 0` or `whiten_mode="exact"` so evicted keys fade out of $\mathbf{P}$. See the [Architecture Selection Guide](../architecture_selection_guide.md).
