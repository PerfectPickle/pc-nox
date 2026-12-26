r"""memory/product_key.py

Tier-2.5 Sparse $\mathcal{O}(\sqrt{N})$ Product-Key Semantic Memory & PEER
Rank-1 Dynamic Modulator for `pc-nox` (`GraphModel`).

Bridges `pc-nox`'s dense small Tier-2 neural memory (`TitansHopeMemoryState`)
and linear-scan Tier-3 episodic buffer (`WhitenedSequenceMemoryState`) using
trainable Product-Key Memory+ (Berges, Oğuz, Haziza, Yih, Zettlemoyer & Ghosh,
Meta FAIR, 2024) fused with sparse top-$k$ Titans surprise-momentum updates
and PEER rank-1 expert retrieval (He, 2024):

1. **$\mathcal{O}(\sqrt{N})$ Cartesian Sub-Key Indexing (`ProductKeyMemoryState`):**
   Stores $N = M^2$ semantic value slots indexed by two sub-key tables
   $K_1 \in \mathbb{R}^{M \times d_1}, K_2 \in \mathbb{R}^{M \times d_2}$ with
   QK-normalisation, optional SiLU input gating, and sparse top-$k$ updates
   touching only $k \ll N$ rows per $B=1$ step (virtually eliminating cross-task
   dense overwrite in continual learning).
2. **Semantically Factorised `(Entity/State, Action/Relation)` Keys:**
   Supports arbitrary `split_idx` so $q_1$ can bind directly to object identity
   or latent state while $q_2$ binds to action or relational context — natively
   indexing `(entity, action/relation) -> predicted transition/outcome`.
3. **PEER Sparse Rank-1 Transition Modulator (`PeerRank1ModulatorState`):**
   Retrieves $k$ rank-1 operators $\sum_{i \in I} a_i u_i (v_i^\top x)$ via
   product keys in $\mathcal{O}(\sqrt{N})$ time — a massive-capacity sparse
   generalisation of `DpcModulatorNode`'s $K$-basis modulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

_EPS = 1e-6


# --------------------------------------------------------------------------- #
# 1. Tier-2.5 Product-Key Semantic Memory+ (Meta FAIR, 2024 + Titans Sparse)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ProductKeyMemoryConfig:
    r"""Static, hashable configuration for `ProductKeyMemoryState`.

    Attributes:
        num_subkeys: Size $M$ of each sub-key table ($N = M^2$ total slots).
        top_k: Number of retrieved & sparsely updated slots per query ($k \ll M^2$).
        split_idx: Optional index splitting query `q` into `(q[:split_idx], q[split_idx:])`.
            `None` splits `q` in half (`key_dim // 2`). Set to `latent_dim` for
            semantic `(state/entity, action/relation)` factorisation!
        use_qk_norm: Apply L2 QK-normalisation for stability in small models.
        use_silu_gate: Apply Memory+ SiLU input gating $y \odot \operatorname{silu}(W_g q)$.
        beta: Softmax temperature over top-$k$ product scores.
        lr_base: Base sparse Titans learning rate on retrieved value rows.
        key_lr: Gentle sub-key online adaptation rate (`0.0` keeps sub-keys frozen
            or random-orthogonal, maximising stability at $B=1$).
        momentum: Titans surprise-momentum decay $\eta \in [0, 1)$.
        forgetting: Base adaptive weight decay $\alpha_{\text{base}} \in [0, 0.5)$ on
            touched rows only (untouched rows never decay!).
        surprise_lr_gain: Surprise multiplier $\kappa_\theta$ boosting `lr` on novel shifts.
        prior_precision: Soft `external_priors` injection weight into `GraphModel`.
    """
    num_subkeys: int = 32       # 32^2 = 1,024 slots (64 -> 4,096 slots)
    top_k: int = 8
    split_idx: Optional[int] = None
    use_qk_norm: bool = True
    use_silu_gate: bool = True
    beta: float = 8.0
    lr_base: float = 0.20
    key_lr: float = 0.02
    momentum: float = 0.5
    forgetting: float = 0.002
    surprise_lr_gain: float = 1.0
    prior_precision: float = 1.0

    def __post_init__(self):
        if self.num_subkeys < 2:
            raise ValueError(f"num_subkeys must be >= 2, got {self.num_subkeys}")
        if self.top_k < 1 or self.top_k > self.num_subkeys * self.num_subkeys:
            raise ValueError(f"top_k ({self.top_k}) must be in [1, num_subkeys^2]")
        if self.split_idx is not None and self.split_idx < 1:
            raise ValueError(f"split_idx must be >= 1, got {self.split_idx}")
        if self.beta <= 0.0 or self.lr_base <= 0.0 or self.key_lr < 0.0:
            raise ValueError("beta > 0, lr_base > 0, key_lr >= 0 required")
        if not (0.0 <= self.momentum < 1.0) or not (0.0 <= self.forgetting < 0.5):
            raise ValueError("momentum in [0, 1) and forgetting in [0, 0.5) required")


class ProductKeyMemoryState(eqx.Module):
    """Pure-JAX static-shape Tier-2.5 Product-Key Memory+ state."""
    keys_1: Array               # (M, d1)
    keys_2: Array               # (M, d2)
    values: Array               # (M*M, D_val)
    val_momentum: Array         # (M*M, D_val) sparse Titans momentum buffer
    gate_proj: Array            # (D_val, D_key) SiLU input-gating projection
    slot_usage: Array           # (M*M,) access count EMA
    steps: Array                # () int32


class ProductKeyRecallResult(NamedTuple):
    """Output of `query_product_key_memory`."""
    value: Array                # (D_val,) gated retrieved value
    raw_value: Array            # (D_val,) pre-gate weighted value sum
    indices: Array              # (k,) int32 flat slot indices in [0, M^2)
    weights: Array              # (k,) softmax attention weights
    scores: Array               # (k,) top-k combined product scores
    sub_idx_1: Array            # (k,) int32 selected sub-key 1 indices
    sub_idx_2: Array            # (k,) int32 selected sub-key 2 indices
    confidence: Array           # () scalar max similarity proxy


def auto_product_key_config(
    key_dim: int,
    *,
    action_dim: int = 0,
    target_slots: int = 1024,
) -> ProductKeyMemoryConfig:
    """Analytically calibrate `ProductKeyMemoryConfig` from `(key_dim, action_dim)`.

    When `action_dim > 0` and `key_dim > action_dim`, sets `split_idx = key_dim - action_dim`
    so $K_1$ indexes latent/entity state and $K_2$ indexes action/relational context.
    """
    m = max(8, min(128, int(round(math.sqrt(max(int(target_slots), 64))))))
    k = max(4, min(16, m // 4))
    split = (int(key_dim) - int(action_dim)) if (action_dim > 0 and key_dim > action_dim) else None
    beta = float(min(16.0, max(4.0, 2.0 * math.sqrt(float(max(key_dim, 2)) / 2.0))))
    return ProductKeyMemoryConfig(
        num_subkeys=m,
        top_k=k,
        split_idx=split,
        beta=beta,
    )


def _resolve_split(key_dim: int, config: ProductKeyMemoryConfig) -> Tuple[int, int]:
    d_k = int(key_dim)
    if d_k < 2:
        raise ValueError(f"ProductKeyMemory requires key_dim >= 2, got {d_k}")
    d1 = d_k // 2 if config.split_idx is None else int(config.split_idx)
    if not (1 <= d1 < d_k):
        raise ValueError(f"split_idx ({d1}) must satisfy 1 <= split_idx < key_dim ({d_k})")
    return d1, d_k - d1


def _l2_norm(x: Array, axis: int = -1) -> Array:
    return x / jnp.maximum(jnp.linalg.norm(x, axis=axis, keepdims=True), _EPS)


def init_product_key_memory(
    key_dim: int,
    value_dim: int,
    config: ProductKeyMemoryConfig = ProductKeyMemoryConfig(),
    *,
    key: PRNGKeyArray,
) -> ProductKeyMemoryState:
    """Initialise a `ProductKeyMemoryState` with unit-normalised sub-key tables
    and identity-biased SiLU gating."""
    d1, d2 = _resolve_split(key_dim, config)
    m = config.num_subkeys
    n_slots = m * m
    k1, k2, k3 = jr.split(key, 3)

    keys_1 = _l2_norm(jr.normal(k1, (m, d1), dtype=jnp.float32))
    keys_2 = _l2_norm(jr.normal(k2, (m, d2), dtype=jnp.float32))
    # Small gate projection biased near neutral (silu(1.28) ~ 1.0) via bias-free residual blend
    gate_proj = jr.normal(k3, (int(value_dim), int(key_dim)), dtype=jnp.float32) * (
        0.25 / math.sqrt(float(max(key_dim, 1)))
    )
    return ProductKeyMemoryState(
        keys_1=keys_1,
        keys_2=keys_2,
        values=jnp.zeros((n_slots, int(value_dim)), dtype=jnp.float32),
        val_momentum=jnp.zeros((n_slots, int(value_dim)), dtype=jnp.float32),
        gate_proj=gate_proj,
        slot_usage=jnp.zeros((n_slots,), dtype=jnp.float32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def query_product_key_memory(
    state: ProductKeyMemoryState,
    query: Array,
    config: ProductKeyMemoryConfig = ProductKeyMemoryConfig(),
) -> ProductKeyRecallResult:
    r"""Retrieve top-$k$ slots in $\mathcal{O}(M d_k + k^2)$ via Cartesian sub-key
    sums $s_1[i_1] + s_2[i_2]$ with optional QK-norm and SiLU input gating."""
    q = jnp.reshape(jnp.asarray(query, dtype=jnp.float32), (-1,))
    d1 = state.keys_1.shape[1]
    q1, q2 = q[:d1], q[d1:]
    k1_tab, k2_tab = state.keys_1, state.keys_2
    if config.use_qk_norm:
        q1, q2 = _l2_norm(q1), _l2_norm(q2)
        k1_tab, k2_tab = _l2_norm(k1_tab), _l2_norm(k2_tab)

    m = config.num_subkeys
    k_sub = min(m, max(config.top_k, int(math.ceil(math.sqrt(config.top_k))) + 2))
    s1 = k1_tab @ q1  # (M,)
    s2 = k2_tab @ q2  # (M,)
    top_s1, idx1 = jax.lax.top_k(s1, k_sub)  # (k_sub,)
    top_s2, idx2 = jax.lax.top_k(s2, k_sub)  # (k_sub,)

    # Cartesian sum over k_sub x k_sub candidates
    cand_scores = (top_s1[:, None] + top_s2[None, :]).reshape(-1)  # (k_sub^2,)
    top_scores, flat_cand = jax.lax.top_k(cand_scores, config.top_k)  # (k,)
    c1 = flat_cand // k_sub
    c2 = flat_cand % k_sub
    sel_i1 = idx1[c1]
    sel_i2 = idx2[c2]
    flat_idx = sel_i1 * m + sel_i2  # (k,) in [0, M^2)

    weights = jax.nn.softmax(config.beta * top_scores)
    raw_val = jnp.sum(weights[:, None] * state.values[flat_idx], axis=0)
    if config.use_silu_gate:
        # Smoothly centered around 1.0 so freshly-initialised values pass cleanly
        gate = 1.0 + jax.nn.silu(state.gate_proj @ q) - 0.27846454
        val = raw_val * gate
    else:
        val = raw_val

    # Confidence in [-1, 1] (average sub-key cosine when QK-norm is on)
    conf = 0.5 * top_scores[0]
    return ProductKeyRecallResult(
        value=val,
        raw_value=raw_val,
        indices=flat_idx,
        weights=weights,
        scores=top_scores,
        sub_idx_1=sel_i1,
        sub_idx_2=sel_i2,
        confidence=conf,
    )


def update_product_key_memory(
    state: ProductKeyMemoryState,
    key_vec: Array,
    target_val: Array,
    config: ProductKeyMemoryConfig = ProductKeyMemoryConfig(),
    *,
    surprise_gate: Union[float, Array] = 0.0,
    should_update: Union[bool, Array] = True,
) -> Tuple[ProductKeyMemoryState, Array]:
    r"""Sparse top-$k$ Titans surprise-momentum update touching ONLY the $k$
    retrieved value rows (leaving $>99\%$ of slots completely untouched!)."""
    q = jnp.reshape(jnp.asarray(key_vec, dtype=jnp.float32), (-1,))
    tgt = jnp.reshape(jnp.asarray(target_val, dtype=jnp.float32), (-1,))
    res = query_product_key_memory(state, q, config)
    err = res.value - tgt
    mse = jnp.mean(err ** 2)

    surp = jnp.clip(jnp.asarray(surprise_gate, dtype=jnp.float32), 0.0, 2.0)
    lr = jnp.asarray(config.lr_base, dtype=jnp.float32) * (1.0 + config.surprise_lr_gain * surp)
    decay = jnp.clip(jnp.asarray(config.forgetting, dtype=jnp.float32) * (1.0 + surp), 0.0, 0.45)

    # Sparse gradient w.r.t. retrieved rows V[idx]: grad_i = w_i * (val - tgt)
    if config.use_silu_gate:
        gate = 1.0 + jax.nn.silu(state.gate_proj @ q) - 0.27846454
        eff_err = err * gate
    else:
        eff_err = err
    row_grads = res.weights[:, None] * eff_err[None, :]  # (k, D_val)
    # Scale by 1 / sum(w^2) so sparse step reaches target cleanly on 1-2 shots
    norm_w = jnp.maximum(jnp.sum(res.weights ** 2), 1e-4)
    row_grads = row_grads / norm_w

    old_mom = state.val_momentum[res.indices]
    new_mom = config.momentum * old_mom - lr * row_grads
    old_rows = state.values[res.indices]
    new_rows = (1.0 - decay) * old_rows + new_mom

    vals_cand = state.values.at[res.indices].set(new_rows)
    mom_cand = state.val_momentum.at[res.indices].set(new_mom)
    usage_cand = state.slot_usage.at[res.indices].add(res.weights)

    # Gentle competitive sub-key alignment toward active query halves (keeps slots spread)
    d1 = state.keys_1.shape[1]
    q1, q2 = q[:d1], q[d1:]
    if config.use_qk_norm:
        q1, q2 = _l2_norm(q1), _l2_norm(q2)
    if config.key_lr > 0.0:
        klr = jnp.asarray(config.key_lr, dtype=jnp.float32)
        w1 = res.weights[:, None] * klr
        k1_upd = state.keys_1.at[res.sub_idx_1].add(w1 * (q1[None, :] - state.keys_1[res.sub_idx_1]))
        k2_upd = state.keys_2.at[res.sub_idx_2].add(w1 * (q2[None, :] - state.keys_2[res.sub_idx_2]))
        if config.use_qk_norm:
            k1_upd = _l2_norm(k1_upd)
            k2_upd = _l2_norm(k2_upd)
    else:
        k1_upd, k2_upd = state.keys_1, state.keys_2

    do_upd = jnp.asarray(should_update, dtype=jnp.bool_)
    next_state = ProductKeyMemoryState(
        keys_1=jnp.where(do_upd, k1_upd, state.keys_1),
        keys_2=jnp.where(do_upd, k2_upd, state.keys_2),
        values=jnp.where(do_upd, vals_cand, state.values),
        val_momentum=jnp.where(do_upd, mom_cand, state.val_momentum),
        gate_proj=state.gate_proj,
        slot_usage=jnp.where(do_upd, usage_cand, state.slot_usage),
        steps=state.steps + jnp.where(do_upd, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
    )
    return next_state, mse


# --------------------------------------------------------------------------- #
# 2. PEER Sparse Rank-1 Dynamic Transition Modulator (He, 2024)
# --------------------------------------------------------------------------- #

class PeerRank1ModulatorState(eqx.Module):
    r"""Product-key retrieved pool of $N = M^2$ rank-1 transition experts
    $\Delta \hat{z} = \sum_{i \in I} a_i\, u_i\, \phi(v_i^\top x)$ scaling
    `DpcModulatorNode` to thousands of sparse micro-regimes in $\mathcal{O}(\sqrt{N})$."""
    keys_1: Array       # (M, d1)
    keys_2: Array       # (M, d2)
    u_vecs: Array       # (M*M, D_out)
    v_vecs: Array       # (M*M, D_in)


def init_peer_rank1_modulator(
    context_dim: int,
    in_dim: int,
    out_dim: int,
    *,
    num_subkeys: int = 16,
    split_idx: Optional[int] = None,
    key: PRNGKeyArray,
) -> PeerRank1ModulatorState:
    """Initialise a PEER rank-1 expert pool of size `num_subkeys^2`."""
    d_c = int(context_dim)
    d1 = d_c // 2 if split_idx is None else int(split_idx)
    d2 = d_c - d1
    m = int(num_subkeys)
    n = m * m
    k1, k2, k3, k4 = jr.split(key, 4)
    scale = 0.1 / math.sqrt(float(max(in_dim, 1)))
    return PeerRank1ModulatorState(
        keys_1=_l2_norm(jr.normal(k1, (m, d1), dtype=jnp.float32)),
        keys_2=_l2_norm(jr.normal(k2, (m, d2), dtype=jnp.float32)),
        u_vecs=jr.normal(k3, (n, int(out_dim)), dtype=jnp.float32) * scale,
        v_vecs=jr.normal(k4, (n, int(in_dim)), dtype=jnp.float32) * scale,
    )


def apply_peer_rank1_modulator(
    state: PeerRank1ModulatorState,
    context: Array,
    x: Array,
    *,
    top_k: int = 8,
    beta: float = 8.0,
) -> Tuple[Array, Array, Array]:
    """Retrieve top-$k$ rank-1 experts for `context` and apply them to `x`."""
    c = jnp.reshape(jnp.asarray(context, dtype=jnp.float32), (-1,))
    xv = jnp.reshape(jnp.asarray(x, dtype=jnp.float32), (-1,))
    d1 = state.keys_1.shape[1]
    q1, q2 = _l2_norm(c[:d1]), _l2_norm(c[d1:])
    m = state.keys_1.shape[0]
    k_sub = min(m, max(int(top_k), int(math.ceil(math.sqrt(top_k))) + 2))

    top_s1, idx1 = jax.lax.top_k(_l2_norm(state.keys_1) @ q1, k_sub)
    top_s2, idx2 = jax.lax.top_k(_l2_norm(state.keys_2) @ q2, k_sub)
    cand = (top_s1[:, None] + top_s2[None, :]).reshape(-1)
    top_scores, flat_c = jax.lax.top_k(cand, int(top_k))
    flat_idx = idx1[flat_c // k_sub] * m + idx2[flat_c % k_sub]
    w = jax.nn.softmax(beta * top_scores)

    # Rank-1 expert application: sum_i w_i * u_i * tanh(v_i^T x)
    v_sel = state.v_vecs[flat_idx]        # (k, D_in)
    u_sel = state.u_vecs[flat_idx]        # (k, D_out)
    inner = jnp.tanh(v_sel @ xv)          # (k,)
    delta = jnp.sum((w * inner)[:, None] * u_sel, axis=0)
    return delta, flat_idx, w
