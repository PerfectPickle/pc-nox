r"""memory/whitened_sequence.py

1-Shot Arbitrary Sequence Memory for `tPC-H` (`GraphModel`):
Whitened Modern Continuous Asymmetric Hopfield Network (W-MCAHN).

Fuses complementary mechanisms from `tPC_Memory.pdf` (Tang, Barron & Bogacz,
NeurIPS 2023) and Modern Continuous Hopfield Networks (Ramsauer et al., 2020):

1. **Implicit Whitening (`sherman_morrison`, `exact`, or `low_rank_diag`):**
   Maintains an inverse second-moment/covariance whitening metric
   $\mathbf{P} = (\mathbf{S} + \lambda \mathbf{I})^{-1}$ to eliminate
   correlated-background interference and bright-frame strong-attractor collapse:
   - `"sherman_morrison"`: Exact $\mathcal{O}(D^2)$ rank-1 online updates.
   - `"low_rank_diag"`: $\mathcal{O}(D \cdot r)$ online rank-$r$ + diagonal
     Woodbury whitening (scales to $D = 1024\text{--}4096+$ with zero $D \times D$
     matrices).
   - `"exact"`: Exact ridge solve over currently valid slots.
2. **Modern Continuous Asymmetric Hopfield Separation + Branch-Aware Recall:**
   Whitened cosine/dot similarity with softmax separation delivers 1-shot
   storage, exponential capacity, and zero catastrophic forgetting. Supports
   `"softmax"`, `"top1"`, `"sample"`, and `"branch_aware"` recall (preventing
   blurry averaging across multimodal forks), plus `query_top_k_branches` for
   multi-branch rollouts and Active Inference / EFE.
3. **De-Aliased `tPC-H` Hidden Latent Space, Surprise-Gated Keyframe Writes &
   Drift-Resistant Key Refresh:**
   - Stores settled hidden transitions $(\hat{\mathbf{z}}_{t-1} \to \hat{\mathbf{z}}_t)$
     to disambiguate aliased sequences (`A -> B -> C -> B -> D`).
   - Optional `surprise_gated_writes=True` spends slots only on transitions that
     surprise `tPC-H`, multiplying effective capacity on smooth streams.
   - Optional observation-anchor storage (`obs_anchor_dim > 0`) paired with
     `refresh_whitened_sequence_memory` re-encodes surviving slots through
     updated `GraphModel` weights to eliminate representational drift.
"""

from dataclasses import dataclass
from typing import Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from pc_nox.memory.episodic import (
    RecallResult,
    context_dim,
    pack_context,
    unpack_context,
)
from pc_nox.models.graph.model import GraphModel, States

_HI = jax.lax.Precision.HIGHEST

WHITEN_MODES = ("sherman_morrison", "low_rank_diag", "exact", "none", "auto")
RECALL_MODES = ("softmax", "top1", "sample", "branch_aware")


class BranchRecallResult(NamedTuple):
    """Top-$k$ branch candidates returned by `query_top_k_branches`."""
    values: Array       # (k, D) candidate next latent states
    probs: Array        # (k,) normalised probabilities over the k branches
    indices: Array      # (k,) int32 slot indices
    similarities: Array # (k,) top-k raw similarities
    entropy: Array      # () Shannon entropy of full attention distribution (nats)
    hit: Array          # () bool whether top-1 similarity >= similarity_threshold


@dataclass(frozen=True)
class WhitenedSequenceMemoryConfig:
    """Static, hashable configuration for `WhitenedSequenceMemoryState`."""
    capacity: int = 512
    beta: Optional[float] = 20.0           # None -> auto-derived unit-variance c*sqrt(D) (V-HMN App. A.2)
    similarity: str = "whitened_cosine"    # "whitened_cosine" | "whitened_dot" | "cosine" | "dot" | "l1" | "whitened_l1"
    whiten_mode: str = "sherman_morrison"  # "sherman_morrison" | "low_rank_diag" | "exact" | "none" | "auto"
    whiten_rank: Optional[int] = None      # rank r for "low_rank_diag"; None -> auto-scaled from D
    whiten_ridge: float = 1e-2             # ridge regularisation lambda > 0
    whiten_center: bool = False            # False = tPC second-moment whitening; True = centered covariance
    cov_ewma_decay: float = 0.0            # 0.0 = exact cumulative; >0 = EWMA forgetting
    recall_mode: str = "softmax"           # "softmax" | "top1" | "sample" | "branch_aware"
    branch_entropy_threshold: float = 0.5  # nats above which "branch_aware" avoids blurry averaging
    similarity_threshold: Optional[float] = 0.70  # None -> auto-derived from key_dim via auto_similarity_threshold
    dedup_threshold: float = 0.985         # reinforce in-place if key similarity >= this
    ttl_base: float = 50.0
    ttl_surprise_scale: float = 100.0
    ttl_max: float = 1000.0
    ttl_decay_rate: float = 0.998
    ttl_decay_step: float = 0.0
    ttl_evict_threshold: float = 1.0
    ttl_recall_boost: float = 40.0
    ttl_mismatch_decay: float = 1.0        # multiplier (<1.0 decays stale slots that hurt vs lower tiers)
    min_write_surprise: float = 0.0
    surprise_gated_writes: bool = False    # if True, only write transitions when online z-score >= write_z_threshold
    write_z_threshold: float = 1.0
    surprise_ewma_decay: float = 0.05
    surprise_warmup_steps: int = 5
    value_blend: float = 0.5
    prior_precision: float = 2.0           # soft external prior strength in online step

    def __post_init__(self):
        if self.capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {self.capacity}")
        if self.beta is not None and self.beta <= 0.0:
            raise ValueError(f"beta must be > 0 or None, got {self.beta}")
        if self.similarity not in ("whitened_cosine", "whitened_dot", "cosine", "dot", "l1", "whitened_l1"):
            raise ValueError(
                f"similarity must be one of 'whitened_cosine', 'whitened_dot', 'cosine', 'dot', "
                f"'l1', 'whitened_l1', got {self.similarity!r}"
            )
        if self.whiten_mode not in WHITEN_MODES:
            raise ValueError(f"whiten_mode must be one of {WHITEN_MODES}, got {self.whiten_mode!r}")
        if self.whiten_rank is not None and self.whiten_rank < 1:
            raise ValueError(f"whiten_rank must be >= 1, got {self.whiten_rank}")
        if self.whiten_ridge <= 0.0:
            raise ValueError(f"whiten_ridge must be > 0, got {self.whiten_ridge}")
        if not (0.0 <= self.cov_ewma_decay < 1.0):
            raise ValueError(f"cov_ewma_decay must be in [0, 1), got {self.cov_ewma_decay}")
        if self.recall_mode not in RECALL_MODES:
            raise ValueError(f"recall_mode must be one of {RECALL_MODES}, got {self.recall_mode!r}")
        if not (0.0 < self.ttl_decay_rate <= 1.0):
            raise ValueError(f"ttl_decay_rate must be in (0, 1], got {self.ttl_decay_rate}")
        if not (0.0 < self.ttl_mismatch_decay <= 1.0):
            raise ValueError(f"ttl_mismatch_decay must be in (0, 1], got {self.ttl_mismatch_decay}")
        if not (0.0 < self.surprise_ewma_decay <= 1.0):
            raise ValueError(f"surprise_ewma_decay must be in (0, 1], got {self.surprise_ewma_decay}")


class WhitenedSequenceMemoryState(eqx.Module):
    """Fixed-capacity JAX store of latent transitions $(\\hat{z}_{t-1} \\to \\hat{z}_t)$
    paired with online whitening statistics, surprise-gating stats, and optional
    observation anchors for drift-resistant key refresh."""
    keys: Array          # (C, D)
    values: Array        # (C, D)
    ttl: Array           # (C,)
    valid: Array         # (C,) bool
    recall_count: Array  # (C,) int32
    surprise: Array      # (C,) float32
    mean: Array          # (D,) running empirical mean of keys
    precision: Array     # (D, D) for sherman_morrison; (1, 1) placeholder for low_rank_diag/exact/none
    lr_diag: Array       # (D,) diagonal residual variance for low_rank_diag
    lr_factors: Array    # (D, r) orthogonal scaled low-rank sketch U for low_rank_diag
    count: Array         # () float32 total observations seen by whitener
    err_mean: Array      # () online EWMA prediction error mean (for surprise-gated writes)
    err_var: Array       # () online EWMA prediction error variance
    err_steps: Array     # () int32 steps observed by online surprise tracker
    obs_keys: Array      # (C, obs_anchor_dim) optional raw obs_{t-1} anchor (0-width when disabled)
    obs_vals: Array      # (C, obs_anchor_dim) optional raw obs_t anchor (0-width when disabled)


# --------------------------------------------------------------------------- #
# Online Whitening (Sherman-Morrison, Low-Rank+Diag Woodbury, Exact) & W-MCAHN
# --------------------------------------------------------------------------- #

def auto_whiten_rank(dim: int) -> int:
    """Scale low-rank Woodbury whitening rank `r` to packed latent dimension `dim`."""
    return min(int(dim), max(8, min(32, int(dim) // 16)))


def auto_similarity_threshold(key_dim: int) -> float:
    """Dimension-aware whitened-cosine recall threshold.

    In whitened $\\mathbb{R}^{D_k}$, unrelated unit vectors have cosine std
    $\\sigma = 1/\\sqrt{D_k}$. Scaling $\\tau(D_k) = \\operatorname{clip}(0.68 + 0.9/\\sqrt{D_k},\\; 0.72,\\; 0.88)$
    prevents false-positive collisions in small latent spaces while remaining
    sensitive in high-dimensional latents.
    """
    import math
    d = max(int(key_dim), 1)
    return float(min(0.88, max(0.72, 0.68 + 0.9 / math.sqrt(d))))


def auto_hopfield_beta(key_dim: int, *, scale: float = 3.0) -> float:
    r"""Unit-variance dimension-aware Hopfield inverse temperature $\beta(D) =
    \operatorname{clip}(c\sqrt{D}, 12.0, 64.0)$ (V-HMN App. A.2).

    Since $\operatorname{Var}(\hat{z}^\top \hat{k}_j) = 1/D$ on the unit sphere,
    scaling $\beta \propto \sqrt{D}$ keeps softmax sharpness invariant across
    latent dimensions.
    """
    import math
    d = max(int(key_dim), 1)
    return float(min(64.0, max(12.0, float(scale) * math.sqrt(d))))


def vendi_diversity_score(vectors: Array, valid_mask: Optional[Array] = None, *, eps: float = 1e-8) -> Array:
    r"""Vendi Score $\mathrm{VS} = \exp(-\sum_i \lambda_i \ln \lambda_i)$ measuring
    effective number of distinct prototypes / episodic diversity vs. gist collapse
    (Friedman & Dieng, 2023; GENESIS, D'Alessandro et al., 2025)."""
    X = jnp.asarray(vectors, dtype=jnp.float32)
    norms = jnp.linalg.norm(X, axis=-1, keepdims=True) + eps
    Xn = X / norms
    if valid_mask is not None:
        m = jnp.asarray(valid_mask, dtype=jnp.float32)
        Xn = Xn * m[:, None]
        n_eff = jnp.maximum(jnp.sum(m), 1.0)
    else:
        n_eff = jnp.asarray(float(X.shape[0]), dtype=jnp.float32)
    # Use smaller of (N, N) or (D, D) Gram matrix for speed
    if Xn.shape[0] <= Xn.shape[1]:
        K = jnp.matmul(Xn, Xn.T, precision=_HI) / n_eff
    else:
        K = jnp.matmul(Xn.T, Xn, precision=_HI) / n_eff
    K = 0.5 * (K + K.T)
    eigs = jnp.maximum(jnp.linalg.eigvalsh(K), 0.0)
    eigs = eigs / jnp.maximum(jnp.sum(eigs), eps)
    ent = -jnp.sum(jnp.where(eigs > eps, eigs * jnp.log(jnp.maximum(eigs, eps)), 0.0))
    return jnp.exp(ent)


def resolve_wmcahn_config(
    dim: int,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    *,
    low_rank_threshold: int = 256,
) -> WhitenedSequenceMemoryConfig:
    """Resolve `"auto"` `whiten_mode`, `None` `whiten_rank`, `None` `beta`, and
    `None` `similarity_threshold` from packed key dimension `dim`."""
    from dataclasses import replace
    mode = config.whiten_mode
    if mode == "auto":
        mode = "low_rank_diag" if dim > low_rank_threshold else "sherman_morrison"
    rank = auto_whiten_rank(dim) if config.whiten_rank is None else min(int(config.whiten_rank), dim)
    beta_val = auto_hopfield_beta(dim) if config.beta is None else float(config.beta)
    sim_th = auto_similarity_threshold(dim) if config.similarity_threshold is None else float(config.similarity_threshold)
    if (
        mode == config.whiten_mode
        and rank == config.whiten_rank
        and beta_val == config.beta
        and sim_th == config.similarity_threshold
    ):
        return config
    return replace(config, whiten_mode=mode, whiten_rank=rank, beta=beta_val, similarity_threshold=sim_th)


def init_whitened_sequence_memory(
    dim: int,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    *,
    key_dim: Optional[int] = None,
    obs_anchor_dim: int = 0,
) -> WhitenedSequenceMemoryState:
    """Allocate an empty fixed-capacity `WhitenedSequenceMemoryState`.

    Args:
        dim: Packed value (next-latent) dimension $D_{\\text{val}}$.
        config: Static `WhitenedSequenceMemoryConfig`.
        key_dim: Optional key dimension $D_{\\text{key}}$ (defaults to `dim`).
            Setting `key_dim = dim + action_dim` enables action-conditioned
            `(z_{t-1}, u_{t-1}) -> z_t` episodic sequence recall.
        obs_anchor_dim: Optional flattened observation dimension to cache
            `(obs_{t-1}, obs_t)` per slot for drift-resistant key refresh via
            `refresh_whitened_sequence_memory`. Set `0` (default) to disable.
    """
    kdim = int(dim) if key_dim is None else int(key_dim)
    vdim = int(dim)
    cfg = resolve_wmcahn_config(kdim, config)
    C = cfg.capacity
    inv_ridge = jnp.asarray(1.0 / cfg.whiten_ridge, dtype=jnp.float32)
    # Avoid allocating a D x D matrix when using O(D*r) low_rank_diag or unwhitened modes
    if cfg.whiten_mode == "sherman_morrison":
        precision = jnp.eye(kdim, dtype=jnp.float32) * inv_ridge
    else:
        precision = jnp.ones((1, 1), dtype=jnp.float32)

    r = min(int(cfg.whiten_rank), kdim) if cfg.whiten_mode == "low_rank_diag" else 1
    lr_diag = jnp.full((kdim,), cfg.whiten_ridge, dtype=jnp.float32)
    lr_factors = jnp.zeros((kdim, r), dtype=jnp.float32)

    return WhitenedSequenceMemoryState(
        keys=jnp.zeros((C, kdim), dtype=jnp.float32),
        values=jnp.zeros((C, vdim), dtype=jnp.float32),
        ttl=jnp.zeros((C,), dtype=jnp.float32),
        valid=jnp.zeros((C,), dtype=jnp.bool_),
        recall_count=jnp.zeros((C,), dtype=jnp.int32),
        surprise=jnp.zeros((C,), dtype=jnp.float32),
        mean=jnp.zeros((kdim,), dtype=jnp.float32),
        precision=precision,
        lr_diag=lr_diag,
        lr_factors=lr_factors,
        count=jnp.asarray(0.0, dtype=jnp.float32),
        err_mean=jnp.asarray(0.0, dtype=jnp.float32),
        err_var=jnp.asarray(1.0, dtype=jnp.float32),
        err_steps=jnp.asarray(0, dtype=jnp.int32),
        obs_keys=jnp.zeros((C, obs_anchor_dim), dtype=jnp.float32),
        obs_vals=jnp.zeros((C, obs_anchor_dim), dtype=jnp.float32),
    )


def _update_whitener(
    mean: Array,
    precision: Array,
    lr_diag: Array,
    lr_factors: Array,
    count: Array,
    x: Array,
    config: WhitenedSequenceMemoryConfig,
) -> Tuple[Array, Array, Array, Array, Array]:
    """Update empirical mean and whitening state in $\\mathcal{O}(D^2)$ (Sherman–Morrison)
    or $\\mathcal{O}(D \\cdot r^2)$ (low-rank + diagonal Woodbury sketch).

    All matrix products use `jax.lax.Precision.HIGHEST` (full IEEE-754 FP32) to
    prevent GPU TF32 cancellation on ill-conditioned whitening operators.
    """
    n_new = count + 1.0
    if config.whiten_mode not in ("sherman_morrison", "low_rank_diag"):
        new_mean = jnp.where(config.whiten_center, mean + (x - mean) / n_new, mean)
        return new_mean, precision, lr_diag, lr_factors, n_new

    is_first = count < 0.5

    if config.cov_ewma_decay > 0.0:
        rho = jnp.asarray(config.cov_ewma_decay, dtype=x.dtype)
        if config.whiten_center:
            new_mean = jnp.where(is_first, x, (1.0 - rho) * mean + rho * x)
            diff = jnp.where(is_first, jnp.zeros_like(x), x - mean)
        else:
            new_mean = mean
            diff = x
        u = jnp.sqrt(rho) * diff

        if config.whiten_mode == "sherman_morrison":
            P_scaled = precision / (1.0 - rho)
            Pu = jnp.matmul(P_scaled, u, precision=_HI)
            denom = 1.0 + jnp.dot(u, Pu, precision=_HI)
            P_new = P_scaled - jnp.outer(Pu, Pu) / jnp.maximum(denom, 1e-8)
            P_new = 0.5 * (P_new + P_new.T)
            P_out = jnp.where(is_first & config.whiten_center, precision, P_new)
            return new_mean, P_out, lr_diag, lr_factors, n_new

        # low_rank_diag EWMA: M = [sqrt(1-rho)*U, sqrt(rho)*diff]
        M = jnp.concatenate([jnp.sqrt(1.0 - rho) * lr_factors, u[:, None]], axis=1)
        gram = jnp.matmul(M.T, M, precision=_HI)
        gram = 0.5 * (gram + gram.T)
        _, evecs = jnp.linalg.eigh(gram)
        U_new = jnp.matmul(M, evecs[:, 1:], precision=_HI)
        r_drop = jnp.matmul(M, evecs[:, 0], precision=_HI)
        d_new = (1.0 - rho) * lr_diag + rho * config.whiten_ridge + r_drop * r_drop
        U_out = jnp.where(is_first & config.whiten_center, lr_factors, U_new)
        d_out = jnp.where(is_first & config.whiten_center, lr_diag, d_new)
        return new_mean, precision, d_out, U_out, n_new

    # Exact cumulative Welford increment
    if config.whiten_center:
        delta = x - mean
        new_mean = mean + delta / n_new
        scale = jnp.sqrt(jnp.maximum(count, 0.0) / n_new)
        u = scale * delta
    else:
        new_mean = mean
        u = x

    if config.whiten_mode == "sherman_morrison":
        Pu = jnp.matmul(precision, u, precision=_HI)
        denom = 1.0 + jnp.dot(u, Pu, precision=_HI)
        P_new = precision - jnp.outer(Pu, Pu) / jnp.maximum(denom, 1e-8)
        P_new = 0.5 * (P_new + P_new.T)
        return new_mean, P_new, lr_diag, lr_factors, n_new

    # low_rank_diag cumulative: M = [U, u] -> top-r exact SVD via (r+1)x(r+1) eigh
    M = jnp.concatenate([lr_factors, u[:, None]], axis=1)
    gram = jnp.matmul(M.T, M, precision=_HI)
    gram = 0.5 * (gram + gram.T)
    _, evecs = jnp.linalg.eigh(gram)
    U_new = jnp.matmul(M, evecs[:, 1:], precision=_HI)
    r_drop = jnp.matmul(M, evecs[:, 0], precision=_HI)
    d_new = lr_diag + r_drop * r_drop
    return new_mean, precision, d_new, U_new, n_new


def compute_whitening_stats(
    mem: WhitenedSequenceMemoryState,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
) -> Tuple[Array, Array]:
    """Return dense `(mean, precision)` for `"sherman_morrison"`, `"exact"`, or `"none"`.

    For `"low_rank_diag"`, materialises the equivalent Woodbury precision matrix
    on demand for diagnostics/tests (query paths use the $\\mathcal{O}(D \\cdot r)$
    factored operator directly without forming $D \\times D$).
    """
    D = mem.keys.shape[1]
    if config.whiten_mode == "none":
        return jnp.zeros((D,), dtype=mem.keys.dtype), jnp.eye(D, dtype=mem.keys.dtype)

    if config.whiten_mode == "sherman_morrison":
        use_center = config.whiten_center & (mem.count >= 1.5)
        mu = jnp.where(use_center, mem.mean, jnp.zeros_like(mem.mean))
        return mu, mem.precision

    if config.whiten_mode == "low_rank_diag":
        use_center = config.whiten_center & (mem.count >= 1.5)
        mu = jnp.where(use_center, mem.mean, jnp.zeros_like(mem.mean))
        inv_d = 1.0 / jnp.maximum(mem.lr_diag, 1e-8)
        W = inv_d[:, None] * mem.lr_factors  # (D, r)
        r = mem.lr_factors.shape[1]
        core = jnp.eye(r, dtype=mem.keys.dtype) + jnp.matmul(mem.lr_factors.T, W, precision=_HI)
        C = jnp.linalg.solve(core, jnp.eye(r, dtype=mem.keys.dtype))
        P = jnp.diag(inv_d) - jnp.matmul(jnp.matmul(W, C, precision=_HI), W.T, precision=_HI)
        P = 0.5 * (P + P.T)
        return mu, P

    # "exact": invert (lambda I + active_scatter) directly over currently valid keys
    mask = mem.valid.astype(mem.keys.dtype)
    n_valid = jnp.sum(mask)
    use_center = config.whiten_center & (n_valid >= 1.5)
    mu = jnp.where(
        use_center,
        jnp.sum(mem.keys * mask[:, None], axis=0) / jnp.maximum(n_valid, 1.0),
        jnp.zeros((D,), dtype=mem.keys.dtype),
    )

    centered = (mem.keys - mu[None, :]) * mask[:, None]
    scatter = jnp.matmul(centered.T, centered, precision=_HI) + config.whiten_ridge * jnp.eye(D, dtype=mem.keys.dtype)
    P = jnp.linalg.solve(scatter, jnp.eye(D, dtype=mem.keys.dtype))
    P = 0.5 * (P + P.T)
    return mu, P


def _whitened_similarities_low_rank_diag(
    keys: Array,
    query: Array,
    mean: Array,
    lr_diag: Array,
    lr_factors: Array,
    similarity: str,
    eps: float = 1e-8,
) -> Array:
    """Compute `(C,)` whitened similarities in $\\mathcal{O}(C D r + r^3)$ via Woodbury."""
    if similarity == "l1":
        diff = jnp.abs(keys - query[None, :])
        scale = jnp.mean(jnp.abs(query)) + 1e-4
        return jnp.exp(-jnp.mean(diff, axis=-1) / scale)
    if similarity == "whitened_l1":
        # Diagonal precision weight from Woodbury: diag(P) = D^-1 - sum_j (W C)_{ij} W_{ij}
        inv_d = 1.0 / jnp.maximum(lr_diag, 1e-8)
        W = inv_d[:, None] * lr_factors
        r = lr_factors.shape[1]
        core = jnp.eye(r, dtype=keys.dtype) + jnp.matmul(lr_factors.T, W, precision=_HI)
        C = jnp.linalg.solve(0.5 * (core + core.T), jnp.eye(r, dtype=keys.dtype))
        diag_p = jnp.maximum(inv_d - jnp.sum(jnp.matmul(W, C, precision=_HI) * W, axis=-1), 1e-6)
        w_sqrt = jnp.sqrt(diag_p)
        diff = jnp.abs((keys - query[None, :]) * w_sqrt[None, :])
        scale = jnp.mean(jnp.abs((query - mean) * w_sqrt)) + 1e-4
        return jnp.exp(-jnp.mean(diff, axis=-1) / scale)

    kc = keys - mean[None, :]
    qc = query - mean
    inv_d = 1.0 / jnp.maximum(lr_diag, 1e-8)
    W = inv_d[:, None] * lr_factors  # (D, r)
    r = lr_factors.shape[1]
    core = jnp.eye(r, dtype=keys.dtype) + jnp.matmul(lr_factors.T, W, precision=_HI)
    core = 0.5 * (core + core.T)
    C = jnp.linalg.solve(core, jnp.eye(r, dtype=keys.dtype))
    C = 0.5 * (C + C.T)

    # P q = D^-1 q - W C (W^T q)
    Wt_q = jnp.matmul(W.T, qc, precision=_HI)
    Pq = inv_d * qc - jnp.matmul(W, jnp.matmul(C, Wt_q, precision=_HI), precision=_HI)
    dots = jnp.matmul(kc, Pq, precision=_HI)
    if similarity == "whitened_dot":
        return dots

    # q^T P q and diag(K P K^T) without forming D x D
    q_norm_sq = jnp.maximum(jnp.dot(qc, Pq, precision=_HI), 0.0)
    kW = jnp.matmul(kc, W, precision=_HI)  # (C, r)
    kWC = jnp.matmul(kW, C, precision=_HI)
    k_norm_sq = jnp.maximum(
        jnp.sum((kc * kc) * inv_d[None, :], axis=-1) - jnp.sum(kWC * kW, axis=-1),
        0.0,
    )
    cos = dots / jnp.sqrt((k_norm_sq + eps) * (q_norm_sq + eps))
    return jnp.clip(cos, -1.0, 1.0)


def _whitened_similarities_dense(
    keys: Array,
    query: Array,
    mean: Array,
    precision: Array,
    similarity: str,
    eps: float = 1e-8,
) -> Array:
    """Compute `(C,)` similarities under plain or dense whitened metrics (FP32 exact)."""
    if similarity == "cosine":
        kn = keys / (jnp.linalg.norm(keys, axis=-1, keepdims=True) + eps)
        qn = query / (jnp.linalg.norm(query) + eps)
        return jnp.matmul(kn, qn, precision=_HI)
    if similarity == "dot":
        return jnp.matmul(keys, query, precision=_HI)
    if similarity == "l1":
        diff = jnp.abs(keys - query[None, :])
        scale = jnp.mean(jnp.abs(query)) + 1e-4
        return jnp.exp(-jnp.mean(diff, axis=-1) / scale)
    if similarity == "whitened_l1":
        diag_p = jnp.maximum(jnp.diag(precision), 1e-6)
        w_sqrt = jnp.sqrt(diag_p)
        diff = jnp.abs((keys - query[None, :]) * w_sqrt[None, :])
        scale = jnp.mean(jnp.abs((query - mean) * w_sqrt)) + 1e-4
        return jnp.exp(-jnp.mean(diff, axis=-1) / scale)

    kc = keys - mean[None, :]
    qc = query - mean
    Pq = jnp.matmul(precision, qc, precision=_HI)
    dots = jnp.matmul(kc, Pq, precision=_HI)  # (C,)
    if similarity == "whitened_dot":
        return dots

    q_norm_sq = jnp.maximum(jnp.dot(qc, Pq, precision=_HI), 0.0)
    kP = jnp.matmul(kc, precision, precision=_HI)
    k_norm_sq = jnp.maximum(jnp.sum(kP * kc, axis=-1), 0.0)
    cos = dots / jnp.sqrt((k_norm_sq + eps) * (q_norm_sq + eps))
    return jnp.clip(cos, -1.0, 1.0)


def _compute_similarities(
    mem: WhitenedSequenceMemoryState,
    q: Array,
    config: WhitenedSequenceMemoryConfig,
) -> Array:
    """Dispatch similarity calculation to O(D*r) Woodbury or dense whitening."""
    if config.similarity in ("cosine", "dot"):
        return _whitened_similarities_dense(mem.keys, q, mem.mean, mem.precision, config.similarity)
    if config.whiten_mode == "low_rank_diag":
        use_center = config.whiten_center & (mem.count >= 1.5)
        mu = jnp.where(use_center, mem.mean, jnp.zeros_like(mem.mean))
        return _whitened_similarities_low_rank_diag(
            mem.keys, q, mu, mem.lr_diag, mem.lr_factors, config.similarity
        )
    mu, P = compute_whitening_stats(mem, config)
    return _whitened_similarities_dense(mem.keys, q, mu, P, config.similarity)


class PrecomputedWhitenedQuery(NamedTuple):
    """Frozen W-MCAHN whitening factors precomputed once before batched imagination rollouts.

    Eliminates redundant $\\mathcal{O}(C D r + r^3)$ Woodbury factorisations and
    key-norm evaluations across $N \\times H$ queries against an unchanged memory store.
    """

    mu: Array                # (D,)
    kc: Array                # (C, D) centered keys (or normalized keys for cosine)
    inv_d: Array             # (D,) for low_rank_diag
    W: Array                 # (D, r) for low_rank_diag
    C: Array                 # (r, r) for low_rank_diag
    k_norm_sq: Array         # (C,)
    w_sqrt: Array            # (D,) for whitened_l1
    precision: Array         # (D, D) for dense mode (or empty (0, 0) in low_rank_diag)
    is_low_rank: bool


def precompute_whitened_query(
    mem: WhitenedSequenceMemoryState,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    eps: float = 1e-8,
) -> PrecomputedWhitenedQuery:
    """Precompute invariant key-side whitening quantities for repeated queries on frozen `mem`."""
    d = mem.keys.shape[1]
    c_cap = mem.keys.shape[0]
    dtype = mem.keys.dtype
    empty_d = jnp.zeros((d,), dtype=dtype)
    empty_c = jnp.zeros((c_cap,), dtype=dtype)
    empty_2d = jnp.zeros((0, 0), dtype=dtype)

    if config.similarity in ("cosine", "dot", "l1"):
        kc = (
            mem.keys / (jnp.linalg.norm(mem.keys, axis=-1, keepdims=True) + eps)
            if config.similarity == "cosine"
            else mem.keys
        )
        return PrecomputedWhitenedQuery(
            mu=mem.mean, kc=kc, inv_d=empty_d, W=empty_2d, C=empty_2d,
            k_norm_sq=empty_c, w_sqrt=empty_d, precision=empty_2d, is_low_rank=False,
        )

    if config.whiten_mode == "low_rank_diag":
        use_center = config.whiten_center & (mem.count >= 1.5)
        mu = jnp.where(use_center, mem.mean, jnp.zeros_like(mem.mean))
        inv_d = 1.0 / jnp.maximum(mem.lr_diag, 1e-8)
        W = inv_d[:, None] * mem.lr_factors  # (D, r)
        r = mem.lr_factors.shape[1]
        core = jnp.eye(r, dtype=dtype) + jnp.matmul(mem.lr_factors.T, W, precision=_HI)
        core = 0.5 * (core + core.T)
        c_fac = jax.scipy.linalg.cho_factor(core, lower=True)
        C = jax.scipy.linalg.cho_solve(c_fac, jnp.eye(r, dtype=dtype))
        C = 0.5 * (C + C.T)
        if config.similarity == "whitened_l1":
            diag_p = jnp.maximum(inv_d - jnp.sum(jnp.matmul(W, C, precision=_HI) * W, axis=-1), 1e-6)
            w_sqrt = jnp.sqrt(diag_p)
            return PrecomputedWhitenedQuery(
                mu=mu, kc=mem.keys, inv_d=inv_d, W=W, C=C,
                k_norm_sq=empty_c, w_sqrt=w_sqrt, precision=empty_2d, is_low_rank=True,
            )
        kc = mem.keys - mu[None, :]
        kW = jnp.matmul(kc, W, precision=_HI)  # (C, r)
        kWC = jnp.matmul(kW, C, precision=_HI)
        k_norm_sq = jnp.maximum(
            jnp.sum((kc * kc) * inv_d[None, :], axis=-1) - jnp.sum(kWC * kW, axis=-1),
            0.0,
        )
        return PrecomputedWhitenedQuery(
            mu=mu, kc=kc, inv_d=inv_d, W=W, C=C,
            k_norm_sq=k_norm_sq, w_sqrt=empty_d, precision=empty_2d, is_low_rank=True,
        )

    mu, P = compute_whitening_stats(mem, config)
    if config.similarity == "whitened_l1":
        diag_p = jnp.maximum(jnp.diag(P), 1e-6)
        return PrecomputedWhitenedQuery(
            mu=mu, kc=mem.keys, inv_d=empty_d, W=empty_2d, C=empty_2d,
            k_norm_sq=empty_c, w_sqrt=jnp.sqrt(diag_p), precision=P, is_low_rank=False,
        )
    kc = mem.keys - mu[None, :]
    kP = jnp.matmul(kc, P, precision=_HI)
    k_norm_sq = jnp.maximum(jnp.sum(kP * kc, axis=-1), 0.0)
    return PrecomputedWhitenedQuery(
        mu=mu, kc=kc, inv_d=empty_d, W=empty_2d, C=empty_2d,
        k_norm_sq=k_norm_sq, w_sqrt=empty_d, precision=P, is_low_rank=False,
    )


def _compute_similarities_precomputed(
    mem: WhitenedSequenceMemoryState,
    precomp: PrecomputedWhitenedQuery,
    q: Array,
    config: WhitenedSequenceMemoryConfig,
    eps: float = 1e-8,
) -> Array:
    """Compute `(C,)` similarities reusing precomputed whitening stats & key norms."""
    sim = config.similarity
    if sim == "cosine":
        qn = q / (jnp.linalg.norm(q) + eps)
        return jnp.matmul(precomp.kc, qn, precision=_HI)
    if sim == "dot":
        return jnp.matmul(precomp.kc, q, precision=_HI)
    if sim == "l1":
        diff = jnp.abs(mem.keys - q[None, :])
        scale = jnp.mean(jnp.abs(q)) + 1e-4
        return jnp.exp(-jnp.mean(diff, axis=-1) / scale)
    if sim == "whitened_l1":
        diff = jnp.abs((mem.keys - q[None, :]) * precomp.w_sqrt[None, :])
        scale = jnp.mean(jnp.abs((q - precomp.mu) * precomp.w_sqrt)) + 1e-4
        return jnp.exp(-jnp.mean(diff, axis=-1) / scale)

    qc = q - precomp.mu
    if precomp.is_low_rank:
        Wt_q = jnp.matmul(precomp.W.T, qc, precision=_HI)
        Pq = precomp.inv_d * qc - jnp.matmul(
            precomp.W, jnp.matmul(precomp.C, Wt_q, precision=_HI), precision=_HI
        )
    else:
        Pq = jnp.matmul(precomp.precision, qc, precision=_HI)
    dots = jnp.matmul(precomp.kc, Pq, precision=_HI)
    if sim == "whitened_dot":
        return dots
    q_norm_sq = jnp.maximum(jnp.dot(qc, Pq, precision=_HI), 0.0)
    cos = dots / jnp.sqrt((precomp.k_norm_sq + eps) * (q_norm_sq + eps))
    return jnp.clip(cos, -1.0, 1.0)


def query_whitened_sequence_memory_precomputed(
    mem: WhitenedSequenceMemoryState,
    precomp: PrecomputedWhitenedQuery,
    query_key: Array,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    *,
    key: Optional[PRNGKeyArray] = None,
) -> RecallResult:
    """Fast equivalent of `query_whitened_sequence_memory` reusing `precomp`."""
    q = jnp.reshape(query_key, (-1,))
    sims = _compute_similarities_precomputed(mem, precomp, q, config)
    return _finalize_recall(mem, sims, config, key=key)


def _finalize_recall(
    mem: WhitenedSequenceMemoryState,
    sims: Array,
    config: WhitenedSequenceMemoryConfig,
    *,
    key: Optional[PRNGKeyArray] = None,
) -> RecallResult:
    has_any = jnp.any(mem.valid)

    masked_sims = jnp.where(mem.valid, sims, -1e9)
    top_idx = jnp.argmax(masked_sims).astype(jnp.int32)
    confidence = jnp.where(has_any, masked_sims[top_idx], jnp.asarray(-1.0, dtype=sims.dtype))
    sim_th = auto_similarity_threshold(mem.keys.shape[1]) if config.similarity_threshold is None else float(config.similarity_threshold)
    hit = has_any & (confidence >= sim_th)

    logits = jnp.where(mem.valid, config.beta * sims, -1e9)
    attn = jnp.where(has_any, jax.nn.softmax(logits), jnp.zeros_like(sims))
    soft_val = jnp.matmul(attn, mem.values, precision=_HI)
    top_val = jnp.where(has_any, mem.values[top_idx], jnp.zeros_like(soft_val))

    if config.recall_mode == "softmax":
        value = soft_val
        chosen_idx = top_idx
    elif config.recall_mode == "top1":
        value = top_val
        chosen_idx = top_idx
    elif config.recall_mode == "sample":
        if key is not None:
            s_idx = jr.categorical(key, logits).astype(jnp.int32)
            chosen_idx = jnp.where(has_any, s_idx, top_idx)
            value = jnp.where(has_any, mem.values[chosen_idx], jnp.zeros_like(soft_val))
        else:
            value = top_val
            chosen_idx = top_idx
    else:  # "branch_aware"
        entropy = -jnp.sum(jnp.where(attn > 0.0, attn * jnp.log(jnp.maximum(attn, 1e-12)), 0.0))
        is_branching = has_any & (entropy > config.branch_entropy_threshold)
        if key is not None:
            s_idx = jr.categorical(key, logits).astype(jnp.int32)
            branch_idx = jnp.where(has_any, s_idx, top_idx)
            branch_val = jnp.where(has_any, mem.values[branch_idx], jnp.zeros_like(soft_val))
        else:
            branch_idx = top_idx
            branch_val = top_val
        value = jnp.where(is_branching, branch_val, soft_val)
        chosen_idx = jnp.where(is_branching, branch_idx, top_idx)

    return RecallResult(value=value, confidence=confidence, hit=hit, top_idx=chosen_idx, attn=attn)


def query_whitened_sequence_memory(
    mem: WhitenedSequenceMemoryState,
    query_key: Array,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    *,
    key: Optional[PRNGKeyArray] = None,
) -> RecallResult:
    """Query the W-MCAHN store for the predicted next latent state $\\tilde{z}_t$.

    Supports `config.recall_mode`:
      - `"softmax"`: weighted expectation $\\sum_i a_i v_i$.
      - `"top1"`: crisp argmax slot `values[top_idx]`.
      - `"sample"`: categorical sample from `softmax(beta * sims)` (requires `key`,
        otherwise falls back to `top1`).
      - `"branch_aware"`: returns smooth softmax expectation when attention entropy
        $H(a) \\le \\text{branch\\_entropy\\_threshold}$, and switches to discrete branch
        selection (`sample` if `key` given, else `top1`) when ambiguous/branching.
    """
    q = jnp.reshape(query_key, (-1,))
    sims = _compute_similarities(mem, q, config)
    return _finalize_recall(mem, sims, config, key=key)


def query_top_k_branches(
    mem: WhitenedSequenceMemoryState,
    query_key: Array,
    k: int = 3,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
) -> BranchRecallResult:
    """Return the top-$k$ distinct candidate continuations and their probabilities.

    Useful for multi-branch rollouts, ambiguity detection, and Active Inference /
    Expected Free Energy evaluation over competing hypotheses.
    """
    q = jnp.reshape(query_key, (-1,))
    sims = _compute_similarities(mem, q, config)
    has_any = jnp.any(mem.valid)

    masked_sims = jnp.where(mem.valid, sims, -1e9)
    logits = jnp.where(mem.valid, config.beta * sims, -1e9)
    attn = jnp.where(has_any, jax.nn.softmax(logits), jnp.zeros_like(sims))
    entropy = -jnp.sum(jnp.where(attn > 0.0, attn * jnp.log(jnp.maximum(attn, 1e-12)), 0.0))

    k_eff = min(int(k), mem.keys.shape[0])
    top_sims, top_idx = jax.lax.top_k(masked_sims, k_eff)
    top_vals = mem.values[top_idx]
    top_valid = mem.valid[top_idx]
    top_logits = jnp.where(top_valid, config.beta * top_sims, -1e9)
    branch_probs = jnp.where(jnp.any(top_valid), jax.nn.softmax(top_logits), jnp.zeros((k_eff,), dtype=sims.dtype))
    sim_th = auto_similarity_threshold(mem.keys.shape[1]) if config.similarity_threshold is None else float(config.similarity_threshold)
    hit = has_any & (top_sims[0] >= sim_th)
    return BranchRecallResult(
        values=top_vals,
        probs=branch_probs,
        indices=top_idx.astype(jnp.int32),
        similarities=top_sims,
        entropy=entropy,
        hit=hit,
    )


def write_whitened_sequence_memory(
    mem: WhitenedSequenceMemoryState,
    key: Array,
    value: Array,
    surprise: Array,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    *,
    should_write: Optional[Array] = None,
    obs_key: Optional[Array] = None,
    obs_val: Optional[Array] = None,
) -> WhitenedSequenceMemoryState:
    """Write a single transition `(key -> value)` in 1 shot and update whitener stats.

    Handles duplicate reinforcement (`dedup_threshold`), surprise-initialised
    TTL, lowest-TTL eviction when full, and optional observation-anchor caching.
    """
    k = jnp.reshape(key, (-1,))
    v = jnp.reshape(value, (-1,))
    surp = jnp.maximum(jnp.asarray(surprise, dtype=jnp.float32), 0.0)
    gate = surp >= config.min_write_surprise
    if should_write is not None:
        gate = gate & jnp.asarray(should_write, dtype=jnp.bool_)

    sims = _compute_similarities(mem, k, config)
    masked_sims = jnp.where(mem.valid, sims, -1e9)
    best_idx = jnp.argmax(masked_sims)
    is_dup = jnp.any(mem.valid) & (masked_sims[best_idx] >= config.dedup_threshold)

    has_free = jnp.any(~mem.valid)
    free_idx = jnp.argmax(~mem.valid)
    evict_idx = jnp.argmin(jnp.where(mem.valid, mem.ttl, 1e9))
    slot = jnp.where(is_dup, best_idx, jnp.where(has_free, free_idx, evict_idx))

    ttl_init = jnp.clip(config.ttl_base + config.ttl_surprise_scale * surp, 0.0, config.ttl_max)
    ttl_dup = jnp.minimum(mem.ttl[slot] + 0.5 * ttl_init, config.ttl_max)
    new_ttl = jnp.where(is_dup, ttl_dup, ttl_init)

    blended_v = (1.0 - config.value_blend) * mem.values[slot] + config.value_blend * v
    blended_k = (1.0 - config.value_blend) * mem.keys[slot] + config.value_blend * k
    new_v = jnp.where(is_dup, blended_v, v)
    new_k = jnp.where(is_dup, blended_k, k)
    new_rc = jnp.where(is_dup, mem.recall_count[slot], jnp.asarray(0, dtype=jnp.int32))
    new_surp = jnp.where(is_dup, jnp.maximum(mem.surprise[slot], surp), surp)

    # Update online whitener only on novel writes
    new_mean, new_P, new_d, new_U, new_count = _update_whitener(
        mem.mean, mem.precision, mem.lr_diag, mem.lr_factors, mem.count, k, config,
    )
    upd_mean = jnp.where(is_dup, mem.mean, new_mean)
    upd_P = jnp.where(is_dup, mem.precision, new_P)
    upd_d = jnp.where(is_dup, mem.lr_diag, new_d)
    upd_U = jnp.where(is_dup, mem.lr_factors, new_U)
    upd_count = jnp.where(is_dup, mem.count, new_count)

    # Optional observation anchors for drift-resistant key refresh
    if mem.obs_keys.shape[1] > 0 and obs_key is not None and obs_val is not None:
        ok = jnp.reshape(obs_key, (-1,))
        ov = jnp.reshape(obs_val, (-1,))
        upd_ok = mem.obs_keys.at[slot].set(jnp.where(is_dup, mem.obs_keys[slot], ok))
        upd_ov = mem.obs_vals.at[slot].set(jnp.where(is_dup, mem.obs_vals[slot], ov))
    else:
        upd_ok = mem.obs_keys
        upd_ov = mem.obs_vals

    updated = WhitenedSequenceMemoryState(
        keys=mem.keys.at[slot].set(new_k),
        values=mem.values.at[slot].set(new_v),
        ttl=mem.ttl.at[slot].set(new_ttl),
        valid=mem.valid.at[slot].set(True),
        recall_count=mem.recall_count.at[slot].set(new_rc),
        surprise=mem.surprise.at[slot].set(new_surp),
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
    return jax.tree_util.tree_map(lambda a, b: jnp.where(gate, a, b), updated, mem)


def decay_whitened_sequence_memory(
    mem: WhitenedSequenceMemoryState,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
) -> WhitenedSequenceMemoryState:
    """Decay TTL on all valid slots and evict those below `ttl_evict_threshold`."""
    decayed_ttl = jnp.maximum(mem.ttl * config.ttl_decay_rate - config.ttl_decay_step, 0.0)
    still_valid = mem.valid & (decayed_ttl >= config.ttl_evict_threshold)
    return WhitenedSequenceMemoryState(
        keys=mem.keys,
        values=mem.values,
        ttl=jnp.where(still_valid, decayed_ttl, 0.0),
        valid=still_valid,
        recall_count=jnp.where(still_valid, mem.recall_count, 0),
        surprise=jnp.where(still_valid, mem.surprise, 0.0),
        mean=mem.mean,
        precision=mem.precision,
        lr_diag=mem.lr_diag,
        lr_factors=mem.lr_factors,
        count=mem.count,
        err_mean=mem.err_mean,
        err_var=mem.err_var,
        err_steps=mem.err_steps,
        obs_keys=mem.obs_keys,
        obs_vals=mem.obs_vals,
    )


def reconsolidate_whitened_sequence_memory(
    mem: WhitenedSequenceMemoryState,
    slot_idx: Array,
    improved: Array,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    *,
    penalize: Optional[Array] = None,
) -> WhitenedSequenceMemoryState:
    """Boost TTL and increment `recall_count` of `slot_idx` when recall helped,
    and optionally decay TTL by `config.ttl_mismatch_decay` when a recalled slot
    was stale/misleading (`penalize=True` and `not improved`)."""
    valid_slot = mem.valid[slot_idx]
    do_boost = jnp.asarray(improved, dtype=jnp.bool_) & valid_slot
    boosted_ttl = jnp.minimum(mem.ttl[slot_idx] + config.ttl_recall_boost, config.ttl_max)

    if penalize is not None and config.ttl_mismatch_decay < 1.0:
        do_pen = (~do_boost) & jnp.asarray(penalize, dtype=jnp.bool_) & valid_slot
        decayed_ttl = mem.ttl[slot_idx] * jnp.asarray(config.ttl_mismatch_decay, dtype=mem.ttl.dtype)
        new_slot_ttl = jnp.where(do_boost, boosted_ttl, jnp.where(do_pen, decayed_ttl, mem.ttl[slot_idx]))
        changed = do_boost | do_pen
    else:
        new_slot_ttl = jnp.where(do_boost, boosted_ttl, mem.ttl[slot_idx])
        changed = do_boost

    new_rc = jnp.where(do_boost, mem.recall_count[slot_idx] + 1, mem.recall_count[slot_idx])
    updated = WhitenedSequenceMemoryState(
        keys=mem.keys,
        values=mem.values,
        ttl=mem.ttl.at[slot_idx].set(new_slot_ttl),
        valid=mem.valid,
        recall_count=mem.recall_count.at[slot_idx].set(new_rc),
        surprise=mem.surprise,
        mean=mem.mean,
        precision=mem.precision,
        lr_diag=mem.lr_diag,
        lr_factors=mem.lr_factors,
        count=mem.count,
        err_mean=mem.err_mean,
        err_var=mem.err_var,
        err_steps=mem.err_steps,
        obs_keys=mem.obs_keys,
        obs_vals=mem.obs_vals,
    )
    return jax.tree_util.tree_map(lambda a, b: jnp.where(changed, a, b), updated, mem)


def _update_online_surprise(
    mem: WhitenedSequenceMemoryState,
    error_val: Array,
    config: WhitenedSequenceMemoryConfig,
) -> Tuple[WhitenedSequenceMemoryState, Array, Array]:
    """Compute online normalised surprise z-score & update Winsorised EWMA stats."""
    eps = 1e-6
    std = jnp.sqrt(jnp.maximum(mem.err_var, eps))
    z_score = (error_val - mem.err_mean) / (std + eps)
    in_warmup = mem.err_steps < config.surprise_warmup_steps
    is_surprising = in_warmup | (z_score >= config.write_z_threshold)

    # Winsorised EWMA update so a single massive jump never blinds future surprises
    rho = jnp.asarray(config.surprise_ewma_decay, dtype=jnp.float32)
    is_first = mem.err_steps == 0
    clipped_err = jnp.where(
        in_warmup,
        error_val,
        jnp.minimum(error_val, mem.err_mean + 3.0 * std),
    )
    new_mean = jnp.where(is_first, error_val, (1.0 - rho) * mem.err_mean + rho * clipped_err)
    diff = clipped_err - new_mean
    new_var = jnp.where(
        is_first,
        jnp.asarray(1e-4, dtype=jnp.float32),
        (1.0 - rho) * mem.err_var + rho * diff * diff,
    )

    mem_next = eqx.tree_at(
        lambda m: (m.err_mean, m.err_var, m.err_steps),
        mem,
        (new_mean, new_var, mem.err_steps + jnp.asarray(1, dtype=jnp.int32)),
    )
    return mem_next, z_score, is_surprising


# --------------------------------------------------------------------------- #
# Drift-Resistant Replay Key Refresh
# --------------------------------------------------------------------------- #

def refresh_whitened_sequence_memory(
    model: GraphModel,
    mem: WhitenedSequenceMemoryState,
    latent_nodes: Sequence[str],
    *,
    mem_config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    activity_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: int = 15,
    obs_node: str = "obs",
    modulator_gates: Optional[Mapping[str, Array]] = None,
    action_key_scale: float = 1.0,
) -> WhitenedSequenceMemoryState:
    """Re-encode stored observation anchors through updated `GraphModel` weights
    and rebuild whitening statistics to prevent representational drift.

    Requires `mem` to have been initialised with `obs_anchor_dim > 0` and
    populated with observation anchors (automatic in `memorise_sequence_oneshot`
    and `make_sequence_memory_step` whenever `obs_anchor_dim > 0`). Preserves
    all valid slots' `ttl`, `valid`, `recall_count`, `surprise`, and anchors.
    """
    if mem.obs_keys.shape[1] == 0:
        raise ValueError(
            "refresh_whitened_sequence_memory requires `mem` initialised with `obs_anchor_dim > 0`."
        )
    nodes = tuple(latent_nodes)
    a_opt = optax.sgd(0.15) if activity_optim is None else activity_optim
    obs_shape = model.config.spec(obs_node).shape
    zeros = GraphModel.zero_activities(model.config)
    kdim = mem.keys.shape[1]
    vdim = mem.values.shape[1]
    has_action_suffix = kdim > vdim

    @eqx.filter_jit
    def _refresh(m, mem_in):
        # Re-encode each slot's (obs_prev, obs_curr) pair through current model weights.
        # When consecutive valid slots chain (`obs_keys[i] == obs_vals[i-1]`), carry
        # the settled recurrent state forward so de-aliased history is preserved.
        # If keys carry an action suffix (`kdim > vdim`), preserve that suffix unchanged.
        zero_ctrl = (
            jnp.zeros((m.config.input_size,), dtype=jnp.float32)
            if m.config.input_size > 0
            else None
        )
        inv_scale = 1.0 / max(float(action_key_scale), 1e-6)

        def encode_body(carry, slot_data):
            prev_st1, prev_obs_v, prev_valid = carry
            ok_flat, ov_flat, old_k, is_v = slot_data
            ok = jnp.reshape(ok_flat, obs_shape)
            ov = jnp.reshape(ov_flat, obs_shape)
            raw_suffix = old_k[vdim:] if has_action_suffix else None
            ctrl_i = (
                raw_suffix * inv_scale
                if (has_action_suffix and m.config.input_size == (kdim - vdim))
                else zero_ctrl
            )

            is_chained = prev_valid & is_v & (jnp.max(jnp.abs(ok_flat - prev_obs_v)) < 1e-5)
            st0_fresh = m.settle_scan(
                a_opt, zeros, {obs_node: ok}, control_input=zero_ctrl,
                n_steps=n_infer_steps, modulator_gates=modulator_gates,
            )
            st0 = jax.tree_util.tree_map(lambda a, b: jnp.where(is_chained, a, b), prev_st1, st0_fresh)
            st1 = m.settle_scan(
                a_opt, st0, {obs_node: ov}, control_input=ctrl_i,
                n_steps=n_infer_steps, modulator_gates=modulator_gates,
            )
            k_lat = pack_context(st0, nodes)
            k_vec = jnp.concatenate([k_lat, raw_suffix]) if has_action_suffix else k_lat
            v_vec = pack_context(st1, nodes)
            return (st1, ov_flat, is_v), (k_vec, v_vec)

        init_enc = (zeros, jnp.zeros((mem_in.obs_vals.shape[1],), dtype=jnp.float32), jnp.asarray(False))
        _, (new_k, new_v) = jax.lax.scan(
            encode_body, init_enc, (mem_in.obs_keys, mem_in.obs_vals, mem_in.keys, mem_in.valid)
        )
        keys_out = jnp.where(mem_in.valid[:, None], new_k, mem_in.keys)
        vals_out = jnp.where(mem_in.valid[:, None], new_v, mem_in.values)

        # Rebuild fresh whitening stats cleanly over currently valid refreshed keys
        fresh = init_whitened_sequence_memory(
            vdim, mem_config, key_dim=kdim, obs_anchor_dim=mem_in.obs_keys.shape[1]
        )

        def rebuild_body(carry, slot_data):
            mu_c, P_c, d_c, U_c, cnt_c = carry
            k_i, is_v = slot_data
            mu_n, P_n, d_n, U_n, cnt_n = _update_whitener(mu_c, P_c, d_c, U_c, cnt_c, k_i, mem_config)
            return (
                jnp.where(is_v, mu_n, mu_c),
                jnp.where(is_v, P_n, P_c),
                jnp.where(is_v, d_n, d_c),
                jnp.where(is_v, U_n, U_c),
                jnp.where(is_v, cnt_n, cnt_c),
            ), None

        (mu_f, P_f, d_f, U_f, cnt_f), _ = jax.lax.scan(
            rebuild_body,
            (fresh.mean, fresh.precision, fresh.lr_diag, fresh.lr_factors, fresh.count),
            (keys_out, mem_in.valid),
        )
        return WhitenedSequenceMemoryState(
            keys=keys_out,
            values=vals_out,
            ttl=mem_in.ttl,
            valid=mem_in.valid,
            recall_count=mem_in.recall_count,
            surprise=mem_in.surprise,
            mean=mu_f,
            precision=P_f,
            lr_diag=d_f,
            lr_factors=U_f,
            count=cnt_f,
            err_mean=mem_in.err_mean,
            err_var=mem_in.err_var,
            err_steps=mem_in.err_steps,
            obs_keys=mem_in.obs_keys,
            obs_vals=mem_in.obs_vals,
        )

    return _refresh(model, mem)


# --------------------------------------------------------------------------- #
# GraphModel Integration: 1-Shot Memorisation, Recall & Continual Online Step
# --------------------------------------------------------------------------- #

def _decode_latent_to_obs(
    model: GraphModel,
    states_prev: States,
    latent_vec: Array,
    latent_nodes: Sequence[str],
    *,
    control_input: Optional[Array] = None,
    obs_node: str = "obs",
    return_all_y_hat: bool = False,
):
    """Unpack recalled `latent_vec` into a full `States` dict and decode `obs_node`
    (or full `y_hat` dict when `return_all_y_hat=True`)."""
    recalled = unpack_context(model, latent_vec, latent_nodes)
    latent_set = set(latent_nodes)
    known: Dict[str, Array] = {}
    st_next: Dict[str, Array] = {}
    for spec in model.inferred_specs(None):
        if spec.name in latent_set:
            val = recalled[spec.name]
        else:
            node = model.nodes[spec.name]
            if "td" not in node.prediction_keys:
                val = jnp.zeros(spec.shape)
            else:
                inp = model._inputs(
                    spec, node, states_prev, known, control_input, zero_fill="children",
                )
                val = node.predict(inp).predictions["td"]
        st_next[spec.name] = val
        known[spec.name] = val
    eff_next = model.prospective_states(states_prev, st_next)
    _, y_hat = model.predict(states_prev, eff_next, control_input, None)
    return st_next, (y_hat if return_all_y_hat else y_hat[obs_node])


def memorise_sequence_oneshot(
    model: GraphModel,
    mem: WhitenedSequenceMemoryState,
    obs_sequence: Array,
    latent_nodes: Sequence[str],
    *,
    mem_config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    activity_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: int = 15,
    obs_node: str = "obs",
    states_init: Optional[States] = None,
    control_sequence: Optional[Array] = None,
    surprise_override: Optional[float] = None,
    modulator_gates: Optional[Mapping[str, Array]] = None,
) -> Tuple[WhitenedSequenceMemoryState, States]:
    """Memorise an arbitrary observation sequence in **1 shot** (zero weight updates)."""
    nodes = tuple(latent_nodes)
    a_opt = optax.sgd(0.15) if activity_optim is None else activity_optim
    st0 = GraphModel.zero_activities(model.config) if states_init is None else states_init
    raw_obs_mode = (len(nodes) == 1 and nodes[0] == obs_node)
    cache_obs = mem.obs_keys.shape[1] > 0

    @eqx.filter_jit
    def _run(m, mem_in, obs_seq, s0, ctrl_seq):
        def body(carry, inputs):
            mem_c, st_prev, has_prev, prev_vec, prev_obs = carry
            obs_t, ctrl_t = inputs
            obs_dict = {obs_node: obs_t}

            if raw_obs_mode:
                st_curr = st_prev
                curr_vec = jnp.reshape(obs_t, (-1,))
                surp = jnp.asarray(1.0 if surprise_override is None else surprise_override, dtype=jnp.float32)
            else:
                st_prior = m.init_activities(st_prev, ctrl_t, obs_dict, "td", modulator_gates=modulator_gates)
                _, y_hat = m.predict(st_prev, st_prior, ctrl_t, obs_dict, modulator_gates=modulator_gates)
                prior_mse = jnp.mean((obs_t - y_hat[obs_node]) ** 2)
                st_curr = m.settle_scan(
                    a_opt, st_prev, obs_dict, ctrl_t,
                    n_steps=n_infer_steps, modulator_gates=modulator_gates,
                )
                curr_vec = pack_context(st_curr, nodes)
                surp = prior_mse if surprise_override is None else jnp.asarray(surprise_override, dtype=jnp.float32)

            mem_next = write_whitened_sequence_memory(
                mem_c, prev_vec, curr_vec, surp, mem_config,
                should_write=has_prev,
                obs_key=prev_obs if cache_obs else None,
                obs_val=obs_t if cache_obs else None,
            )
            return (mem_next, st_curr, jnp.asarray(True), curr_vec, obs_t), None

        dim = obs_seq[0].size if raw_obs_mode else context_dim(m, nodes)
        init_carry = (
            mem_in, s0, jnp.asarray(False),
            jnp.zeros((dim,), dtype=jnp.float32),
            jnp.zeros_like(obs_seq[0]),
        )
        (mem_out, st_final, *_), _ = jax.lax.scan(body, init_carry, (obs_seq, ctrl_seq))
        return mem_out, st_final

    return _run(model, mem, obs_sequence, st0, control_sequence)


def recall_arbitrary_sequence(
    model: GraphModel,
    mem: WhitenedSequenceMemoryState,
    cue_sequence: Array,
    latent_nodes: Sequence[str],
    horizon: int,
    *,
    mode: str = "offline",
    mem_config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    activity_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: int = 15,
    obs_node: str = "obs",
    states_init: Optional[States] = None,
    control_input: Optional[Array] = None,
    key: Optional[PRNGKeyArray] = None,
    modulator_gates: Optional[Mapping[str, Array]] = None,
) -> Tuple[Array, Array]:
    """Recall a memorised arbitrary sequence in `"offline"` (open-loop) or `"online"` mode.

    Pass `key` when using `recall_mode="sample"` or `"branch_aware"` for stochastic
    branch selection across multimodal forks.
    """
    if mode not in ("offline", "online"):
        raise ValueError(f"mode must be 'offline' or 'online', got {mode!r}")

    nodes = tuple(latent_nodes)
    a_opt = optax.sgd(0.15) if activity_optim is None else activity_optim
    st0 = GraphModel.zero_activities(model.config) if states_init is None else states_init
    raw_obs_mode = (len(nodes) == 1 and nodes[0] == obs_node)
    obs_shape = cue_sequence.shape[1:]

    @eqx.filter_jit
    def _run_offline(m, mem_in, cues, s0, prng_key):
        if raw_obs_mode:
            st_anchor = s0
            z_anchor = jnp.reshape(cues[-1], (-1,))
        else:
            def cue_body(st_prev, obs_t):
                st_curr = m.settle_scan(
                    a_opt, st_prev, {obs_node: obs_t}, control_input,
                    n_steps=n_infer_steps, modulator_gates=modulator_gates,
                )
                return st_curr, None
            st_anchor, _ = jax.lax.scan(cue_body, s0, cues)
            z_anchor = pack_context(st_anchor, nodes)

        step_keys = jr.split(prng_key, horizon) if prng_key is not None else None

        def rollout_body(carry, step_k):
            st_prev, z_prev = carry
            res = query_whitened_sequence_memory(mem_in, z_prev, mem_config, key=step_k)
            z_next = res.value
            if raw_obs_mode:
                st_next = st_prev
                y_pred = jnp.reshape(z_next, obs_shape)
            else:
                st_next, y_pred = _decode_latent_to_obs(
                    m, st_prev, z_next, nodes, control_input=control_input, obs_node=obs_node,
                )
            return (st_next, z_next), (y_pred, res.confidence)

        _, (frames, confs) = jax.lax.scan(rollout_body, (st_anchor, z_anchor), xs=step_keys, length=horizon)
        return frames, confs

    @eqx.filter_jit
    def _run_online(m, mem_in, seq, s0, prng_key):
        step_keys = jr.split(prng_key, seq.shape[0] - 1) if prng_key is not None else None

        def step_body(st_prev, inputs):
            obs_t, step_k = inputs
            if raw_obs_mode:
                st_curr = st_prev
                z_curr = jnp.reshape(obs_t, (-1,))
                res = query_whitened_sequence_memory(mem_in, z_curr, mem_config, key=step_k)
                y_pred = jnp.reshape(res.value, obs_shape)
            else:
                st_curr = m.settle_scan(
                    a_opt, st_prev, {obs_node: obs_t}, control_input,
                    n_steps=n_infer_steps, modulator_gates=modulator_gates,
                )
                z_curr = pack_context(st_curr, nodes)
                res = query_whitened_sequence_memory(mem_in, z_curr, mem_config, key=step_k)
                _, y_pred = _decode_latent_to_obs(
                    m, st_curr, res.value, nodes, control_input=control_input, obs_node=obs_node,
                )
            return st_curr, (y_pred, res.confidence)

        _, (frames, confs) = jax.lax.scan(step_body, s0, (seq[:-1], step_keys))
        return frames, confs

    if mode == "offline":
        return _run_offline(model, mem, cue_sequence, st0, key)
    return _run_online(model, mem, cue_sequence, st0, key)


# --------------------------------------------------------------------------- #
# Continual Online Step Combining tPC-H + W-MCAHN 1-Shot Sequence Memory
# --------------------------------------------------------------------------- #

def make_sequence_memory_step(
    activity_optim: optax.GradientTransformation,
    latent_nodes: Sequence[str],
    mem_config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    *,
    param_optim: Optional[optax.GradientTransformation] = None,
    n_infer_steps: int = 15,
    obs_node: str = "obs",
):
    """Build a JIT-compiled online stream step combining `tPC-H` with W-MCAHN.

    Supports all four W-MCAHN upgrades seamlessly:
      - `surprise_gated_writes=True`: only consumes slots when online normalised
        surprise z-score exceeds `write_z_threshold`.
      - `recall_mode="branch_aware"` / `"sample"` / `"top1"`: sharp multimodal
        branch selection (pass `key=...` for stochastic draws).
      - `whiten_mode="low_rank_diag"`: $\\mathcal{O}(D \\cdot r)$ Woodbury whitening.
      - `obs_anchor_dim > 0`: caches `(obs_{t-1}, obs_t)` when `prev_obs` is passed,
        enabling `refresh_whitened_sequence_memory`.
    """
    nodes = tuple(latent_nodes)

    @eqx.filter_jit
    def step(
        model: GraphModel,
        mem: WhitenedSequenceMemoryState,
        states_prev: States,
        observation: Mapping[str, Array],
        *,
        has_prev: Array = jnp.asarray(True),
        param_opt_state=None,
        control_input: Optional[Array] = None,
        modulator_gates: Optional[Mapping[str, Array]] = None,
        key: Optional[PRNGKeyArray] = None,
        prev_obs: Optional[Array] = None,
    ):
        # 1. Unassisted tPC-H prior prediction
        st_prior = model.init_activities(
            states_prev, control_input, observation, "td", modulator_gates=modulator_gates,
        )
        _, y_hat_base = model.predict(
            states_prev, st_prior, control_input, observation, modulator_gates=modulator_gates,
        )
        base_mse = jnp.mean((observation[obs_node] - y_hat_base[obs_node]) ** 2)

        # Update online surprise tracker only on valid temporal transitions (has_prev=True)
        # so cold-start t=0 zero-state error never poisons err_mean/err_var.
        has_prev_b = jnp.asarray(has_prev, dtype=jnp.bool_)
        mem_upd_surp, surprise_z, is_surprising = _update_online_surprise(mem, base_mse, mem_config)
        mem = jax.tree_util.tree_map(lambda a, b: jnp.where(has_prev_b, a, b), mem_upd_surp, mem)

        # 2. Query W-MCAHN from previous settled latent state
        z_prev = pack_context(states_prev, nodes)
        recall = query_whitened_sequence_memory(mem, z_prev, mem_config, key=key)
        effective_hit = recall.hit & jnp.asarray(has_prev, dtype=jnp.bool_)
        _, y_hat_mem = _decode_latent_to_obs(
            model, states_prev, recall.value, nodes, control_input=control_input, obs_node=obs_node,
        )
        mem_mse = jnp.mean((observation[obs_node] - y_hat_mem) ** 2)
        y_hat_combined = jnp.where(effective_hit, y_hat_mem, y_hat_base[obs_node])
        combined_mse = jnp.where(effective_hit, mem_mse, base_mse)

        # Reconsolidate if recall helped beat the unassisted tPC-H prior
        improved = effective_hit & (mem_mse < base_mse * 0.98)
        mem = reconsolidate_whitened_sequence_memory(mem, recall.top_idx, improved, mem_config)

        # 3. Settle current state (soft external prior when recall hits)
        recalled_ctx = unpack_context(model, recall.value, nodes)
        conf_scale = jnp.clip(
            (recall.confidence - mem_config.similarity_threshold)
            / jnp.maximum(1.0 - mem_config.similarity_threshold, 1e-4),
            0.0, 1.0,
        )
        eff_prec = jnp.where(effective_hit, mem_config.prior_precision * (0.25 + 0.75 * conf_scale), 0.0)
        ext_priors = {n: (recalled_ctx[n], eff_prec) for n in nodes}

        states_curr = model.settle_scan(
            activity_optim, states_prev, observation, control_input,
            n_steps=n_infer_steps, modulator_gates=modulator_gates, external_priors=ext_priors,
        )
        z_curr = pack_context(states_curr, nodes)

        # 4. Optional online neocortical weight update
        if param_optim is not None and param_opt_state is not None:
            grads = model.param_grad(
                states_prev, states_curr, observation, control_input, modulator_gates=modulator_gates,
            )
            updates, param_opt_state = param_optim.update(grads, param_opt_state, model)
            model = eqx.apply_updates(model, updates).postprocess_params()

        # 5. 1-shot write (optionally surprise-gated) + TTL decay
        write_gate = jnp.asarray(has_prev, dtype=jnp.bool_)
        if mem_config.surprise_gated_writes:
            write_gate = write_gate & is_surprising
        obs_curr = observation[obs_node]
        mem = write_whitened_sequence_memory(
            mem, z_prev, z_curr, base_mse, mem_config,
            should_write=write_gate,
            obs_key=prev_obs,
            obs_val=obs_curr if prev_obs is not None else None,
        )
        mem = decay_whitened_sequence_memory(mem, mem_config)

        info = {
            "base_mse": base_mse,
            "mem_mse": mem_mse,
            "combined_mse": combined_mse,
            "recall_hit": effective_hit,
            "recall_confidence": recall.confidence,
            "recall_improved": improved,
            "wrote_slot": write_gate & (base_mse >= mem_config.min_write_surprise),
            "surprise_z": surprise_z,
            "y_hat_combined": y_hat_combined,
        }
        return model, param_opt_state, mem, states_curr, info

    return step
