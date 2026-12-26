r"""memory/dp_pam.py

Composable, Orthogonal DP-Cache + Predictive Associative Memory (PAM) Extension
for `pc-nox`'s 3-Tier Memory Hierarchy (`WhitenedSequenceMemoryState` +
`TitansHopeMemoryState`).

Fuses complementary mechanisms from two reference papers while resolving both
papers' blind spots natively at online $B = 1$ with static JAX shapes:

1. **DP-Cache (Pal & Rojkova, 2026, Eqs. 1–6):**
   - **Whitened DP-means novelty gating:** $\text{nov}_t = 1 - \max_i \operatorname{sim}_P(k_t, \kappa_i) > \tau_{\text{dp}}$.
     Operating in `W-MCAHN`'s whitened space automatically produces the decorrelated
     geometry where DP-means achieves its wide tuning-free plateau ($\tau \in [0.5, 0.8]$),
     preventing duplicate attractors from crowding Hopfield basins while preserving
     rare-tail items.
   - **Allocation-rate surprise-adaptive working budget:**
     $$T_t = (1 - \eta) T_{t-1} + \eta o_t, \qquad M_t = \operatorname{clip}(M_0 + \beta T_t,\, M_{\min},\, C_{\max})$$
     Dynamically expands active working slots during novel regimes and consolidates/evicts
     lowest-usage/TTL slots when active cardinality exceeds $M_t$.
   - **Drift-resilient centroid updates:** Uses conjugate/EMA blending (`centroid_blend`)
     on repeat merges rather than freezing first-occurrence keys, keeping slots aligned
     when upstream `tPC-H` weights learn online.

2. **Predictive Associative Memory (Dury, 2026, Eqs. 2–6 & §3.10):**
   - **Two-Stage Outward $\to$ Inward Retrieval:**
     * *Stage 1 (Outward W-MCAHN pattern completion):* Snaps noisy or novel-viewpoint
       queries $q_t$ onto clean slot activations $a^{(0)} \in \Delta^{C-1}$ (fixing PAM's
       novel-viewpoint collapse).
     * *Stage 2 (Inward temporal co-occurrence spreading activation):* Maintains a
       static-shape `(C, C)` co-occurrence graph $\mathbf{A}$ updated online at $B = 1$
       via eligibility traces $e_t = \lambda_e e_{t-1} + a_t^{(0)}$ weighted by
       `tPC-H` free-energy salience $s_t$ and density-adaptive decay $\lambda_{\text{decay}}(\bar{\rho}_t)$:
       $$\mathbf{A} \leftarrow (1 - \lambda_{\text{decay}}(\bar{\rho}_t))\,\mathbf{A}
         + \eta_{\text{cooc}}\, s_t\, \big(e_{t-1} a_t^{(0)\top} + a_t^{(0)} e_{t-1}^\top\big)$$
       with **familiarity normalisation** $\mathbf{A}_{\text{norm}}[i,j] = \max(\mathbf{A}_{ij} - \gamma_{\text{fam}}\bar{p}_i\bar{p}_j, 0)$
       so static background co-occurrences never hijack retrieval.
   - **Cross-Episode Creative Bridging ($A \to B \to C$):** DP-deduplicated persistent
     slots act as shared bridge nodes linking separate episodes across multi-hop
     spreading activation $a^{(k)} = \operatorname{softmax}(\beta_{\text{assoc}} \mathbf{A}_{\text{norm}} a^{(k-1)})$.
   - **Episodic Specificity Intersection (PAM §3.10):** Product-of-experts fusion
     $\operatorname{softmax}(\ell_{\text{sim}}(q_t) + \gamma\,\ell_{\text{assoc}}(a^{(0)}))$
     intersects Outward similarity with Inward temporal co-occurrence.

3. **Complementary Learning Systems (CLS) Replay into Tier-2 `Titans/HOPE` CMS:**
   - `replay_pam_to_titans_hope` samples high-$\mathbf{A}_{\text{norm}}$ slot pairs
     $(\kappa_i, \kappa_j)$ during low-surprise ticks and replays them into Tier-2
     `TitansHopeMemoryState`, distilling cross-boundary episodic associations into
     fast generalising neural weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from pc_nox.memory.titans_hope import (
    TitansHopeConfig,
    TitansHopeMemoryState,
    update_titans_hope_memory,
)
from pc_nox.memory.whitened_sequence import (
    WhitenedSequenceMemoryConfig,
    WhitenedSequenceMemoryState,
    _compute_similarities,
    _update_whitener,
    auto_similarity_threshold,
    query_whitened_sequence_memory,
)

_HI = jax.lax.Precision.HIGHEST


# --------------------------------------------------------------------------- #
# 1. DP-Cache Novelty Gating & Allocation-Rate Adaptive Working Budget
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class DpBudgetConfig:
    """Static, hashable configuration for online DP-means novelty gating & adaptive budget.

    Attributes:
        novelty_threshold: DP-means allocation threshold $\\tau_{\\text{dp}} \\in (0, 2)$
            on whitened novelty $\\text{nov}_t = 1 - \\max_i \\operatorname{sim}(k_t, \\kappa_i)$.
            Values in `[0.45, 0.75]` sit inside the wide tuning-free plateau in whitened space.
        centroid_blend: EMA rate for updating an existing slot's key centroid on merge
            (prevents representation drift when upstream `tPC-H` weights learn online).
        value_blend: EMA rate for updating an existing slot's value on merge.
        base_budget: Baseline active working-set ceiling $M_0$ (Approach II, Eq. 5).
        budget_temp_scale: Expansion gain $\\beta$ in $M_t = M_0 + \\beta T_t$.
        temp_ema_decay: EMA rate $\\eta$ for allocation-rate temperature $T_t = (1-\\eta)T_{t-1} + \\eta o_t$.
        min_budget: Minimum allowed active slot budget $M_{\\min}$.
        usage_decay: Multiplicative per-step decay on slot usage counters $u_i$.
        usage_boost: Increment added to $u_i$ on allocation or merge hit.
        enforce_adaptive_budget: If True, evict lowest-usage slot whenever active count exceeds $M_t$.
    """
    novelty_threshold: float = 0.55
    centroid_blend: float = 0.15
    value_blend: float = 0.35
    base_budget: int = 32
    budget_temp_scale: float = 96.0
    temp_ema_decay: float = 0.05
    min_budget: int = 8
    usage_decay: float = 0.995
    usage_boost: float = 1.0
    enforce_adaptive_budget: bool = True

    def __post_init__(self):
        if not (math.isfinite(self.novelty_threshold) and 0.0 < self.novelty_threshold < 2.0):
            raise ValueError(f"novelty_threshold must be in (0, 2), got {self.novelty_threshold!r}")
        if not (0.0 <= self.centroid_blend <= 1.0 and 0.0 <= self.value_blend <= 1.0):
            raise ValueError("centroid_blend and value_blend must be in [0, 1]")
        if self.base_budget < 1 or self.min_budget < 1:
            raise ValueError("base_budget and min_budget must be >= 1")
        if self.budget_temp_scale < 0.0:
            raise ValueError(f"budget_temp_scale must be >= 0, got {self.budget_temp_scale!r}")
        if not (0.0 < self.temp_ema_decay <= 1.0):
            raise ValueError(f"temp_ema_decay must be in (0, 1], got {self.temp_ema_decay!r}")
        if not (0.0 < self.usage_decay <= 1.0):
            raise ValueError(f"usage_decay must be in (0, 1], got {self.usage_decay!r}")


class DpBudgetState(eqx.Module):
    """Orthogonal PyTree tracking DP-Cache allocation temperature, dynamic budget & slot usage."""
    temperature: Array     # () float32 allocation-rate EMA T_t in [0, 1]
    current_budget: Array  # () float32 dynamic working-set ceiling M_t
    usage: Array           # (C,) float32 decayed usage counters u_i
    total_allocs: Array    # () int32 cumulative distinct-item allocations
    total_merges: Array    # () int32 cumulative repeat merges


def auto_dp_budget_config(
    key_dim: int,
    capacity: int = 512,
    *,
    enforce_adaptive_budget: bool = True,
    centroid_blend: float = 0.15,
    value_blend: float = 0.35,
) -> DpBudgetConfig:
    r"""Analytically derive `DpBudgetConfig` from whitened key dimension $D_k$ and capacity $C$.

    - `novelty_threshold`: derived from the $1 / \sqrt{D_k}$ whitened cosine std via
      `auto_similarity_threshold(D_k)`:
      $\tau_{\text{dp}}(D_k) = \operatorname{clip}(1.25 - \tau_{\text{sim}}(D_k),\; 0.35,\; 0.60)$,
      placing the allocation boundary cleanly inside DP-Cache's flat recall plateau.
    - `base_budget` = `max(8, capacity // 4)`, `budget_temp_scale` = `capacity - base_budget`
      (so allocation bursts expand smoothly up to full `capacity`), `min_budget` = `max(4, capacity // 16)`.
    """
    kdim = max(int(key_dim), 1)
    cap = max(int(capacity), 4)
    sim_th = auto_similarity_threshold(kdim)
    nov_th = float(min(0.60, max(0.35, 1.25 - sim_th)))
    base_b = min(cap, max(8, cap // 4))
    min_b = min(base_b, max(4, cap // 16))
    temp_scale = float(max(cap - base_b, 0))
    return DpBudgetConfig(
        novelty_threshold=nov_th,
        centroid_blend=float(centroid_blend),
        value_blend=float(value_blend),
        base_budget=base_b,
        budget_temp_scale=temp_scale,
        min_budget=min_b,
        enforce_adaptive_budget=bool(enforce_adaptive_budget),
    )


def init_dp_budget_state(
    capacity: int,
    config: DpBudgetConfig = DpBudgetConfig(),
    *,
    dtype=jnp.float32,
) -> DpBudgetState:
    """Initialise a `DpBudgetState` matched to a `WhitenedSequenceMemoryState` of size `capacity`."""
    c_int = int(capacity)
    init_m = float(min(c_int, max(config.min_budget, config.base_budget)))
    return DpBudgetState(
        temperature=jnp.asarray(0.0, dtype=dtype),
        current_budget=jnp.asarray(init_m, dtype=dtype),
        usage=jnp.zeros((c_int,), dtype=dtype),
        total_allocs=jnp.asarray(0, dtype=jnp.int32),
        total_merges=jnp.asarray(0, dtype=jnp.int32),
    )


def dp_novelty_write_whitened_sequence_memory(
    mem: WhitenedSequenceMemoryState,
    dp_state: DpBudgetState,
    key_vec: Array,
    val_vec: Array,
    surprise: Array,
    mem_config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    dp_config: DpBudgetConfig = DpBudgetConfig(),
    *,
    should_write: Optional[Array] = None,
    obs_key: Optional[Array] = None,
    obs_val: Optional[Array] = None,
) -> Tuple[WhitenedSequenceMemoryState, DpBudgetState, Array, Array]:
    r"""Online DP-means novelty-gated write with surprise-adaptive working budget.

    Computes whitened novelty $\text{nov}_t = 1 - \max_{i \in \text{valid}} \operatorname{sim}_P(k_t, \kappa_i)$:
      * If $\text{nov}_t > \tau_{\text{dp}}$ (or store empty): allocates a new slot
        (using first free slot, or evicting lowest-usage/TTL slot if at physical capacity),
        records $o_t = 1$, and updates online whitening stats.
      * Otherwise: merges smoothly into $\arg\max_i \operatorname{sim}_P(k_t, \kappa_i)$
        with drift-tracking centroid blend (`centroid_blend`) and boosts usage $u_i$
        ($o_t = 0$), preserving rare-tail items by avoiding redundant duplicates.
      * Updates allocation-rate temperature $T_t = (1-\eta)T_{t-1} + \eta o_t$ and
        dynamic working budget $M_t = \operatorname{clip}(M_0 + \beta T_t, M_{\min}, C_{\max})$.
        When `enforce_adaptive_budget=True` and active slots exceed $M_t$, deactivates
        the single lowest-usage non-current slot (preserving static JAX shapes).

    Returns:
        `(new_mem, new_dp_state, slot_idx, allocated)` where `allocated` is bool $o_t$.
    """
    k = jnp.reshape(key_vec, (-1,))
    v = jnp.reshape(val_vec, (-1,))
    surp = jnp.maximum(jnp.asarray(surprise, dtype=jnp.float32), 0.0)
    gate = surp >= mem_config.min_write_surprise
    if should_write is not None:
        gate = gate & jnp.asarray(should_write, dtype=jnp.bool_)

    has_any = jnp.any(mem.valid)
    sims = _compute_similarities(mem, k, mem_config)
    masked_sims = jnp.where(mem.valid, sims, -1e9)
    best_idx = jnp.argmax(masked_sims).astype(jnp.int32)
    max_sim = jnp.where(has_any, masked_sims[best_idx], jnp.asarray(-1.0, dtype=sims.dtype))
    novelty = 1.0 - max_sim

    is_novel = (~has_any) | (novelty > float(dp_config.novelty_threshold))
    is_merge = ~is_novel

    # Decay usage counters on active slots
    decayed_usage = jnp.where(mem.valid, dp_state.usage * float(dp_config.usage_decay), 0.0)

    # Choose slot: merge target, else free slot, else lowest-usage (tie-broken by TTL)
    has_free = jnp.any(~mem.valid)
    free_idx = jnp.argmax(~mem.valid).astype(jnp.int32)
    evict_score = jnp.where(mem.valid, decayed_usage + 1e-3 * mem.ttl, 1e12)
    evict_idx = jnp.argmin(evict_score).astype(jnp.int32)
    slot = jnp.where(is_merge, best_idx, jnp.where(has_free, free_idx, evict_idx))

    ttl_init = jnp.clip(mem_config.ttl_base + mem_config.ttl_surprise_scale * surp, 0.0, mem_config.ttl_max)
    ttl_merge = jnp.minimum(mem.ttl[slot] + 0.5 * ttl_init, mem_config.ttl_max)
    new_ttl = jnp.where(is_merge, ttl_merge, ttl_init)

    blended_k = (1.0 - float(dp_config.centroid_blend)) * mem.keys[slot] + float(dp_config.centroid_blend) * k
    blended_v = (1.0 - float(dp_config.value_blend)) * mem.values[slot] + float(dp_config.value_blend) * v
    new_k = jnp.where(is_merge, blended_k, k)
    new_v = jnp.where(is_merge, blended_v, v)
    new_rc = jnp.where(is_merge, mem.recall_count[slot] + 1, jnp.asarray(0, dtype=jnp.int32))
    new_surp = jnp.where(is_merge, jnp.maximum(mem.surprise[slot], surp), surp)
    new_slot_usage = jnp.where(
        is_merge,
        decayed_usage[slot] + float(dp_config.usage_boost),
        jnp.asarray(dp_config.usage_boost, dtype=decayed_usage.dtype),
    )

    # Update online whitener only on novel allocations
    new_mean, new_P, new_d, new_U, new_count = _update_whitener(
        mem.mean, mem.precision, mem.lr_diag, mem.lr_factors, mem.count, k, mem_config,
    )
    upd_mean = jnp.where(is_merge, mem.mean, new_mean)
    upd_P = jnp.where(is_merge, mem.precision, new_P)
    upd_d = jnp.where(is_merge, mem.lr_diag, new_d)
    upd_U = jnp.where(is_merge, mem.lr_factors, new_U)
    upd_count = jnp.where(is_merge, mem.count, new_count)

    if mem.obs_keys.shape[1] > 0 and obs_key is not None and obs_val is not None:
        ok = jnp.reshape(obs_key, (-1,))
        ov = jnp.reshape(obs_val, (-1,))
        upd_ok = mem.obs_keys.at[slot].set(jnp.where(is_merge, mem.obs_keys[slot], ok))
        upd_ov = mem.obs_vals.at[slot].set(jnp.where(is_merge, mem.obs_vals[slot], ov))
    else:
        upd_ok = mem.obs_keys
        upd_ov = mem.obs_vals

    # Update allocation-rate temperature T_t and dynamic working ceiling M_t
    o_t = jnp.where(is_novel, 1.0, 0.0).astype(dp_state.temperature.dtype)
    eta = float(dp_config.temp_ema_decay)
    new_temp = (1.0 - eta) * dp_state.temperature + eta * o_t
    c_max = float(mem.keys.shape[0])
    raw_budget = float(dp_config.base_budget) + float(dp_config.budget_temp_scale) * new_temp
    new_budget = jnp.clip(raw_budget, float(min(dp_config.min_budget, mem.keys.shape[0])), c_max)

    valid_after = mem.valid.at[slot].set(True)
    ttl_after = mem.ttl.at[slot].set(new_ttl)
    usage_after = decayed_usage.at[slot].set(new_slot_usage)
    rc_after = mem.recall_count.at[slot].set(new_rc)
    surp_after = mem.surprise.at[slot].set(new_surp)

    # Dynamic budget consolidation: deactivate lowest-usage non-current slot when over M_t
    if dp_config.enforce_adaptive_budget:
        n_active = jnp.sum(valid_after.astype(jnp.float32))
        over_budget = n_active > jnp.ceil(new_budget)
        is_not_curr = jnp.arange(mem.keys.shape[0], dtype=jnp.int32) != slot
        prune_candidates = valid_after & is_not_curr
        prune_score = jnp.where(prune_candidates, usage_after + 1e-3 * ttl_after, 1e12)
        prune_idx = jnp.argmin(prune_score).astype(jnp.int32)
        do_prune = over_budget & jnp.any(prune_candidates)
        valid_after = jnp.where(do_prune, valid_after.at[prune_idx].set(False), valid_after)
        ttl_after = jnp.where(do_prune, ttl_after.at[prune_idx].set(0.0), ttl_after)
        usage_after = jnp.where(do_prune, usage_after.at[prune_idx].set(0.0), usage_after)
        rc_after = jnp.where(do_prune, rc_after.at[prune_idx].set(0), rc_after)
        surp_after = jnp.where(do_prune, surp_after.at[prune_idx].set(0.0), surp_after)

    updated_mem = WhitenedSequenceMemoryState(
        keys=mem.keys.at[slot].set(new_k),
        values=mem.values.at[slot].set(new_v),
        ttl=ttl_after,
        valid=valid_after,
        recall_count=rc_after,
        surprise=surp_after,
        mean=upd_mean,
        precision=upd_P,
        lr_diag=upd_d,
        lr_factors=upd_U,
        count=upd_count,
        err_mean=mem.err_mean,
        err_var=mem.err_var,
        err_steps=mem.err_steps,
        obs_keys=upd_ok,
        obs_vals=upd_ov,
    )
    updated_dp = DpBudgetState(
        temperature=new_temp,
        current_budget=new_budget,
        usage=usage_after,
        total_allocs=dp_state.total_allocs + jnp.where(is_novel, 1, 0).astype(jnp.int32),
        total_merges=dp_state.total_merges + jnp.where(is_merge, 1, 0).astype(jnp.int32),
    )

    final_mem = jax.tree_util.tree_map(lambda a, b: jnp.where(gate, a, b), updated_mem, mem)
    final_dp = jax.tree_util.tree_map(lambda a, b: jnp.where(gate, a, b), updated_dp, dp_state)
    return final_mem, final_dp, slot, gate & is_novel


# --------------------------------------------------------------------------- #
# 2. PAM Familiarity-Normalised Temporal Co-Occurrence & Multi-Hop Retrieval
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PamAssociativeConfig:
    """Static, hashable configuration for online PAM temporal co-occurrence memory.

    Attributes:
        trace_decay: Eligibility-trace decay $\\lambda_e \\in [0, 1)$ defining the
            effective bidirectional temporal co-occurrence window $\\tau \\approx 1 / (1 - \\lambda_e)$.
        cooc_lr: Base learning rate $\\eta_{\\text{cooc}}$ for salience-weighted
            temporal co-occurrence updates.
        base_decay: Baseline per-step forgetting rate on $\\mathbf{A}$.
        density_decay_scale: Adaptive decay multiplier on graph density $\\bar{\\rho}_t$
            (PAM Eq. 6: denser graphs decay faster to maintain retrieval SNR).
        familiarity_weight: Baseline subtraction factor $\\gamma_{\\text{fam}} \\ge 0$
            in $\\mathbf{A}_{\\text{norm}}[i, j] = \\max(\\mathbf{A}_{ij} - \\gamma_{\\text{fam}} \\bar{p}_i \\bar{p}_j, 0)$
            (PAM Eq. 5, suppressing ubiquitous background co-occurrences).
        marginal_ema_decay: EMA rate for tracking per-slot familiarity marginal $\\bar{p}_i$.
        assoc_beta: Softmax inverse temperature $\\beta_{\\text{assoc}}$ for inward
            spreading activation across $\\mathbf{A}_{\\text{norm}}$.
        max_cooc: Elementwise cap preventing unbounded co-occurrence growth.
        symmetric: If True (PAM Eq. 2), writes symmetric bidirectional edges
            $e_{t-1} a_t^\\top + a_t e_{t-1}^\\top$; if False, directed forward edges only.
    """
    trace_decay: float = 0.75
    cooc_lr: float = 0.25
    base_decay: float = 0.002
    density_decay_scale: float = 0.02
    familiarity_weight: float = 1.0
    marginal_ema_decay: float = 0.05
    assoc_beta: float = 10.0
    max_cooc: float = 10.0
    symmetric: bool = True

    def __post_init__(self):
        if not (0.0 <= self.trace_decay < 1.0):
            raise ValueError(f"trace_decay must be in [0, 1), got {self.trace_decay!r}")
        if self.cooc_lr < 0.0 or self.base_decay < 0.0 or self.density_decay_scale < 0.0:
            raise ValueError("cooc_lr, base_decay, and density_decay_scale must be >= 0")
        if self.familiarity_weight < 0.0:
            raise ValueError(f"familiarity_weight must be >= 0, got {self.familiarity_weight!r}")
        if not (0.0 < self.marginal_ema_decay <= 1.0):
            raise ValueError(f"marginal_ema_decay must be in (0, 1], got {self.marginal_ema_decay!r}")
        if self.assoc_beta <= 0.0 or self.max_cooc <= 0.0:
            raise ValueError("assoc_beta and max_cooc must be > 0")


class PamAssociativeState(eqx.Module):
    """Orthogonal PyTree storing the online `(C, C)` PAM temporal co-occurrence graph."""
    cooc: Array            # (C, C) raw salience-weighted temporal co-occurrence weights
    elig_trace: Array      # (C,) decaying slot-activation eligibility trace e_t
    marginal_prob: Array   # (C,) running EMA familiarity marginal p_bar_i
    density_ewma: Array    # () running average off-diagonal graph density rho_bar_t
    steps: Array           # () int32 steps processed


class PamRecallResult(NamedTuple):
    """Output of two-stage Outward (W-MCAHN) -> Inward (PAM) associative retrieval."""
    value: Array           # (D_val,) retrieved vector (fused if specificity_gamma > 0 else inward)
    outward_value: Array   # (D_val,) Stage-1 W-MCAHN pattern-completed value
    inward_value: Array    # (D_val,) Stage-2 PAM co-occurrence retrieved value
    outward_attn: Array    # (C,) Stage-1 Outward slot activation a^(0)
    inward_attn: Array     # (C,) Stage-2 Inward spreading-activation weights a^(k)
    fused_attn: Array      # (C,) Episodic-specificity intersection weights
    confidence: Array      # () Stage-1 whitened similarity confidence
    hit: Array             # () bool whether Stage-1 pattern completion matched a stored slot
    top_idx: Array         # () int32 argmax slot of `fused_attn`


def auto_pam_config(
    capacity: int = 512,
    *,
    max_delay: float = 20.0,
    familiarity_weight: float = 1.0,
    symmetric: bool = True,
) -> PamAssociativeConfig:
    r"""Analytically derive `PamAssociativeConfig` from slot capacity $C$ and temporal scale `max_delay`.

    - `trace_decay`: sets effective temporal co-occurrence window $\tau_{\text{cooc}} =
      \operatorname{clip}(0.25 \cdot \text{max\_delay},\; 2.0,\; 12.0) \implies
      \lambda_e = 1 - 1 / \tau_{\text{cooc}}$.
    - `assoc_beta`: scales logarithmically with slot count $C$ via
      $\operatorname{clip}(4.0 + 1.5 \ln C,\; 8.0,\; 16.0)$ to keep spreading activation sharp.
    """
    cap = max(int(capacity), 2)
    tau_cooc = min(12.0, max(2.0, 0.25 * float(max(max_delay, 1.0))))
    trace_decay = float(1.0 - 1.0 / tau_cooc)
    assoc_beta = float(min(16.0, max(8.0, 4.0 + 1.5 * math.log(float(cap)))))
    return PamAssociativeConfig(
        trace_decay=trace_decay,
        familiarity_weight=float(familiarity_weight),
        assoc_beta=assoc_beta,
        symmetric=bool(symmetric),
    )


def init_pam_associative_state(
    capacity: int,
    *,
    dtype=jnp.float32,
) -> PamAssociativeState:
    """Initialise an empty `PamAssociativeState` aligned to `capacity` memory slots."""
    c_int = int(capacity)
    return PamAssociativeState(
        cooc=jnp.zeros((c_int, c_int), dtype=dtype),
        elig_trace=jnp.zeros((c_int,), dtype=dtype),
        marginal_prob=jnp.zeros((c_int,), dtype=dtype),
        density_ewma=jnp.asarray(0.0, dtype=dtype),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def reset_pam_episode_trace(pam_state: PamAssociativeState) -> PamAssociativeState:
    """Zero only `elig_trace` at episode boundaries while preserving learned `cooc` links."""
    return eqx.tree_at(lambda s: s.elig_trace, pam_state, jnp.zeros_like(pam_state.elig_trace))


def update_pam_cooccurrence(
    pam_state: PamAssociativeState,
    slot_activation: Array,
    valid_mask: Array,
    config: PamAssociativeConfig = PamAssociativeConfig(),
    *,
    salience: Array = jnp.asarray(1.0),
    reset_trace: Optional[Array] = None,
) -> PamAssociativeState:
    r"""Online $B = 1$ update of the temporal co-occurrence graph $\mathbf{A}$ (PAM Eqs. 2–6).

    1. Masks out any evicted/invalid slots (`~valid_mask`) from `cooc`, `elig_trace`,
       and `marginal_prob` so recycled slots never inherit stale associations.
    2. Applies density-adaptive decay $\lambda_{\text{decay}}(\bar{\rho}_t) =
       \operatorname{clip}(\lambda_0 + c_\rho \bar{\rho}_t, 0, 0.5)$ (PAM Eq. 6).
    3. Adds salience-weighted co-occurrence outer product between previous eligibility
       trace $e_{t-1}$ and current slot activation $a_t$ (symmetric when `config.symmetric=True`).
    4. Updates eligibility trace $e_t = \lambda_e e_{t-1} + a_t$ and familiarity marginal $\bar{p}_t$.
    """
    dtype = pam_state.cooc.dtype
    v_mask = jnp.asarray(valid_mask, dtype=jnp.bool_)
    vf = v_mask.astype(dtype)
    pair_mask = vf[:, None] * vf[None, :]
    eye_mask = 1.0 - jnp.eye(pam_state.cooc.shape[0], dtype=dtype)

    a_t = jnp.reshape(jnp.asarray(slot_activation, dtype=dtype), (-1,)) * vf
    prev_trace = pam_state.elig_trace * vf
    if reset_trace is not None:
        prev_trace = jnp.where(jnp.asarray(reset_trace, dtype=jnp.bool_), jnp.zeros_like(prev_trace), prev_trace)

    # Density-adaptive decay (PAM Eq. 6)
    n_valid = jnp.maximum(jnp.sum(vf), 1.0)
    off_diag_mass = jnp.sum(pam_state.cooc * pair_mask * eye_mask)
    curr_density = off_diag_mass / jnp.maximum(n_valid * jnp.maximum(n_valid - 1.0, 1.0), 1.0)
    new_density = 0.95 * pam_state.density_ewma + 0.05 * curr_density
    eff_decay = jnp.clip(
        float(config.base_decay) + float(config.density_decay_scale) * new_density,
        0.0,
        0.5,
    )

    sal = jnp.maximum(jnp.asarray(salience, dtype=dtype), 0.0)
    delta = jnp.outer(prev_trace, a_t)
    if config.symmetric:
        delta = delta + delta.T
    delta = delta * eye_mask * pair_mask

    new_cooc = (1.0 - eff_decay) * (pam_state.cooc * pair_mask) + float(config.cooc_lr) * sal * delta
    new_cooc = jnp.clip(new_cooc * eye_mask * pair_mask, 0.0, float(config.max_cooc))

    new_trace = float(config.trace_decay) * prev_trace + a_t
    m_eta = float(config.marginal_ema_decay)
    new_marg = ((1.0 - m_eta) * pam_state.marginal_prob + m_eta * a_t) * vf

    return PamAssociativeState(
        cooc=new_cooc,
        elig_trace=new_trace,
        marginal_prob=new_marg,
        density_ewma=new_density,
        steps=pam_state.steps + jnp.asarray(1, dtype=jnp.int32),
    )


def normalized_cooccurrence_matrix(
    pam_state: PamAssociativeState,
    valid_mask: Array,
    config: PamAssociativeConfig = PamAssociativeConfig(),
) -> Array:
    r"""Compute familiarity-normalised co-occurrence matrix $\mathbf{A}_{\text{norm}}$ (PAM Eq. 5).

    Subtracts the expected chance co-occurrence baseline $\gamma_{\text{fam}} \bar{p}_i \bar{p}_j$
    (scaled to the mean co-occurrence magnitude) so static background states stop
    forming spurious associations while true temporal bridges stand out sharply.
    """
    dtype = pam_state.cooc.dtype
    vf = jnp.asarray(valid_mask, dtype=dtype)
    pair_mask = vf[:, None] * vf[None, :]
    eye_mask = 1.0 - jnp.eye(pam_state.cooc.shape[0], dtype=dtype)
    raw = pam_state.cooc * pair_mask * eye_mask

    if config.familiarity_weight <= 0.0:
        return raw

    # Scale outer(p_bar, p_bar) to raw's total mass so familiarity subtraction is scale-invariant
    p = pam_state.marginal_prob * vf
    expected = jnp.outer(p, p) * eye_mask
    raw_sum = jnp.sum(raw)
    exp_sum = jnp.sum(expected)
    baseline = jnp.where(
        exp_sum > 1e-12,
        expected * (raw_sum / jnp.maximum(exp_sum, 1e-12)),
        jnp.zeros_like(expected),
    )
    return jnp.maximum(raw - float(config.familiarity_weight) * baseline, 0.0)


def query_pam_associative(
    mem: WhitenedSequenceMemoryState,
    pam_state: PamAssociativeState,
    query_key: Array,
    mem_config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    pam_config: PamAssociativeConfig = PamAssociativeConfig(),
    *,
    n_hops: int = 1,
    specificity_gamma: float = 0.0,
    exclude_self_hops: bool = True,
    retrieve_keys: bool = False,
) -> PamRecallResult:
    r"""Two-stage Outward (W-MCAHN) $\to$ Inward (PAM) associative retrieval & multi-hop bridging.

    1. **Stage 1 — Outward Pattern Completion:** Queries `W-MCAHN` to snap a noisy
       or novel-viewpoint cue `query_key` onto a clean slot activation $a^{(0)}$.
    2. **Stage 2 — Inward Spreading Activation ($k = 1 \dots \text{n\_hops}$):**
       Propagates activation across familiarity-normalised $\mathbf{A}_{\text{norm}}$:
       $$s^{(k)} = \mathbf{A}_{\text{norm}}^\top a^{(k-1)}, \qquad
         a^{(k)} = \operatorname{softmax}\!\big(\beta_{\text{assoc}}\, s^{(k)}\big)$$
       retrieving temporally co-occurring cross-boundary items (and multi-hop
       creative bridges $A \to B \to C$ when `n_hops >= 2`).
    3. **Episodic Specificity Intersection (PAM §3.10):** When `specificity_gamma > 0`,
       combines Outward similarity logits and Inward associative logits via
       product-of-experts $\operatorname{softmax}(\ell_{\text{sim}} + \gamma\,\ell_{\text{assoc}})$.

    Args:
        retrieve_keys: If True, reads out from `mem.keys` (item prototypes);
            if False (default), reads out from `mem.values` (predicted next states).
    """
    if n_hops < 1:
        raise ValueError(f"n_hops must be >= 1, got {n_hops}")

    q = jnp.reshape(query_key, (-1,))
    out_res = query_whitened_sequence_memory(mem, q, mem_config)
    a0 = out_res.attn
    has_any = jnp.any(mem.valid)

    A_norm = normalized_cooccurrence_matrix(pam_state, mem.valid, pam_config)
    # Normalise rows/columns gently for stable multi-hop spreading
    col_max = jnp.maximum(jnp.max(A_norm, axis=0, keepdims=True), 1e-6)
    A_prop = A_norm / col_max

    a_cur = a0
    for _ in range(int(n_hops)):
        scores = jnp.matmul(a_cur, A_prop, precision=_HI)  # (C,)
        if exclude_self_hops:
            # Suppress immediate self-echo on 2+ hops so spreading travels outward
            scores = scores * (1.0 - 0.5 * a0)
        has_edge = jnp.any((scores > 1e-7) & mem.valid)
        logits_in = jnp.where(mem.valid, float(pam_config.assoc_beta) * scores, -1e9)
        a_next = jnp.where(has_edge, jax.nn.softmax(logits_in), a_cur)
        a_cur = a_next

    inward_attn = a_cur

    if float(specificity_gamma) > 0.0:
        # Product-of-experts Episodic Specificity Intersection (PAM §3.10)
        sims = _compute_similarities(mem, q, mem_config)
        l_sim = jnp.where(mem.valid, float(mem_config.beta) * sims, -1e9)
        l_assoc = jnp.where(mem.valid, jnp.log(jnp.maximum(inward_attn, 1e-9)), -1e9)
        fused_attn = jnp.where(
            has_any,
            jax.nn.softmax(l_sim + float(specificity_gamma) * l_assoc),
            jnp.zeros_like(a0),
        )
    else:
        fused_attn = inward_attn

    bank = mem.keys if retrieve_keys else mem.values
    outward_val = jnp.matmul(a0, bank, precision=_HI)
    inward_val = jnp.matmul(inward_attn, bank, precision=_HI)
    fused_val = jnp.matmul(fused_attn, bank, precision=_HI)
    top_idx = jnp.argmax(jnp.where(mem.valid, fused_attn, -1e9)).astype(jnp.int32)

    return PamRecallResult(
        value=fused_val,
        outward_value=outward_val,
        inward_value=inward_val,
        outward_attn=a0,
        inward_attn=inward_attn,
        fused_attn=fused_attn,
        confidence=out_res.confidence,
        hit=out_res.hit,
        top_idx=top_idx,
    )


# --------------------------------------------------------------------------- #
# 3. CLS Hippocampal Replay: Tier-3 PAM Co-Occurrence -> Tier-2 Titans/HOPE
# --------------------------------------------------------------------------- #

def replay_pam_to_titans_hope(
    mem: WhitenedSequenceMemoryState,
    pam_state: PamAssociativeState,
    titans_state: TitansHopeMemoryState,
    titans_config: TitansHopeConfig = TitansHopeConfig(),
    pam_config: PamAssociativeConfig = PamAssociativeConfig(),
    *,
    key: PRNGKeyArray = jr.PRNGKey(0),
    n_pairs: int = 4,
    temperature: float = 0.25,
    replay_surprise: float = 0.2,
) -> Tuple[TitansHopeMemoryState, Array]:
    r"""Complementary Learning Systems (CLS) replay from Tier-3 PAM into Tier-2 `Titans/HOPE`.

    Samples `n_pairs` high-$\mathbf{A}_{\text{norm}}$ slot pairs $(i, j)$ from
    Tier-3 and replays $(\kappa_i \to \nu_j)$ (matching `TitansHopeMemoryState`'s
    `(key_dim -> val_dim)` signature!) into Tier-2 via `update_titans_hope_memory`.
    Because PAM's Table 5 proved neural associative predictors need repeated
    exposure to consolidated pairs, interleaved low-surprise CLS replay distils
    discrete cross-boundary episodic links into fast generalising Tier-2 weights.

    Returns:
        `(updated_titans_state, mean_replay_loss)` (pure JAX, `lax.scan` compatible).
    """
    A_norm = normalized_cooccurrence_matrix(pam_state, mem.valid, pam_config)
    C = mem.keys.shape[0]
    flat_scores = jnp.reshape(A_norm, (C * C,))
    has_edges = jnp.max(flat_scores) > 1e-6

    logits = jnp.where(flat_scores > 1e-7, flat_scores / max(float(temperature), 1e-4), -1e9)
    pair_keys = jr.split(key, int(n_pairs))

    def _replay_one(t_state, k_p):
        flat_idx = jr.categorical(k_p, logits)
        i_idx = (flat_idx // C).astype(jnp.int32)
        j_idx = (flat_idx % C).astype(jnp.int32)
        k_vec = mem.keys[i_idx]
        v_vec = mem.values[j_idx]
        valid_pair = has_edges & mem.valid[i_idx] & mem.valid[j_idx]
        new_t, loss = update_titans_hope_memory(
            t_state,
            k_vec,
            v_vec,
            titans_config,
            surprise_gate=jnp.asarray(replay_surprise, dtype=jnp.float32),
            should_update=valid_pair,
        )
        return new_t, jnp.where(valid_pair, loss, 0.0)

    new_titans, losses = jax.lax.scan(_replay_one, titans_state, pair_keys)
    return new_titans, jnp.mean(losses)
