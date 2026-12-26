r"""memory/exception_and_rnns.py

Exception-Only Episodic Consolidation, Single-Matrix Flexible-Horizon `RNN-S`,
Anterior Value-Space Maps, Non-Hebbian HD Path Vectors & BTSP Plasticity Windows
for `pc-nox`.

Implements three high-leverage orthogonal memory mechanisms as pure, static-shape
Equinox PyTrees (`jax.jit` / `jax.vmap` / `jax.lax.scan` safe):

1. **Multi-Level Precision-Weighted Exception-Only Coding & Consolidation-
   Verified Eviction (`ExceptionMemoryState`)** (Spens & Burgess, *Nat. Hum. Behav.*
   2024; GENESIS, D'Alessandro et al., 2025):
   Instead of storing dense full vectors, stores compact conceptual pointers
   paired with *only* high precision-weighted prediction-error exceptions
   ($\pi_j |\varepsilon_j| > \theta_{\text{err}}$). At recall, patches exceptions
   onto `GraphModel`'s schematic reconstruction; during consolidation replay,
   graduates & evicts slots once neocortical error falls below `consolidate_tol`.
   Also provides GENESIS constructive episodic recombination.
2. **Woodbury-Whitened Single-Matrix Flexible-Horizon `RNN-S`
   (`WhitenedRnnSuccessorState`)** (Fang, Aronov, Abbott & Mackevicius, *eLife*
   2023; Knudsen & Wallis, *Cell* 2021):
   Learns a single decorrelated transition operator $J^* \to R_{\phi\phi}(-1)
   R_{\phi\phi}(0)^{-1}$ online at $B=1$ via local STDP + anti-Hebbian
   decorrelation with exact local metaplasticity $\eta_j = \min(1/n_j, \eta_{\max})$
   and ACh surprise-gated recurrent gain ($\gamma_B \ll \gamma_R$). Retrieves
   exact Successor Features at **any continuous horizon $\gamma_R \in [0, 1)$**
   with zero relearning — and supports running a parallel **Anterior Value-Space
   Map** over relative option values $[V(o_1), \dots, V(o_K)]$.
3. **Non-Hebbian HD Path Vectors & BTSP Sparse Plasticity Windows
   (`PathVectorPolicyState`, `BtspWindowState`)** (Pang & Recanatesi, *Sci. Adv.* 2025):
   $\mathcal{O}(N)$ random sparse $K$-WTA Bloom-filter path vector decoded via
   world-model rollouts + 1-shot reward-gated familiarity policy
   $p \leftarrow \tanh(p + \alpha(1 - p^\top w_n) w_n)$ + rotating sparse binary
   BTSP plateau windows providing free TCM temporal timestamping and continual
   capacity protection.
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

_HI = jax.lax.Precision.HIGHEST
_EPS = 1e-6


# --------------------------------------------------------------------------- #
# 1. Precision-Weighted Exception-Only Coding & Consolidation Eviction
#    (Spens & Burgess, 2024; GENESIS Constructive Recombination, 2025)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ExceptionMemoryConfig:
    """Static configuration for `ExceptionMemoryState`."""
    capacity: int = 128
    beta: float = 20.0
    similarity_threshold: float = 0.78
    exception_threshold: float = 0.25   # precision-weighted |pi * eps| threshold to store element
    max_exception_frac: float = 0.25    # cap fraction of elements stored per slot (sparse exceptions)
    consolidate_tol: float = 0.10       # post-replay residual threshold marking neocortical mastery
    consolidate_streak_evict: int = 2   # consecutive mastered replays before graduating/evicting slot
    temporal_context_phi: float = 0.0   # GENESIS content (0) vs temporal-context (1) key mix

    def __post_init__(self):
        if self.capacity < 1 or self.beta <= 0.0:
            raise ValueError("capacity >= 1 and beta > 0 required")
        if not (0.0 < self.max_exception_frac <= 1.0):
            raise ValueError("max_exception_frac must be in (0, 1]")
        if not (0.0 <= self.temporal_context_phi <= 1.0):
            raise ValueError("temporal_context_phi must be in [0, 1]")


class ExceptionMemoryState(eqx.Module):
    """Stores conceptual pointers bound to sparse unpredictable sensory/latent exceptions."""
    concept_keys: Array          # (C, D_concept)
    temporal_keys: Array         # (C, D_time) optional decaying-angle / BTSP context code
    exception_vals: Array        # (C, D_obs) masked sparse residuals (0 where predictable)
    exception_mask: Array        # (C, D_obs) float32 {0, 1} mask of stored exception elements
    valid: Array                 # (C,) bool
    mastered_streak: Array       # (C,) int32 consecutive replays below consolidate_tol
    write_ptr: Array             # () int32
    total_graduated: Array       # () int32 count of slots graduated to neocortex


class ExceptionRecallResult(NamedTuple):
    """Output of `recall_with_exception_patch`."""
    patched_pred: Array          # (D_obs,) schematic_pred patched with sparse exceptions
    exception_delta: Array       # (D_obs,) retrieved sparse exception vector
    exception_mask: Array        # (D_obs,) soft coverage mask in [0, 1]
    hit: Array                   # () bool
    top_idx: Array               # () int32
    confidence: Array            # () float32


def init_exception_memory(
    concept_dim: int,
    obs_dim: int,
    config: ExceptionMemoryConfig = ExceptionMemoryConfig(),
    *,
    temporal_dim: int = 8,
) -> ExceptionMemoryState:
    """Allocate an empty `ExceptionMemoryState`."""
    C = config.capacity
    return ExceptionMemoryState(
        concept_keys=jnp.zeros((C, int(concept_dim)), dtype=jnp.float32),
        temporal_keys=jnp.zeros((C, int(temporal_dim)), dtype=jnp.float32),
        exception_vals=jnp.zeros((C, int(obs_dim)), dtype=jnp.float32),
        exception_mask=jnp.zeros((C, int(obs_dim)), dtype=jnp.float32),
        valid=jnp.zeros((C,), dtype=jnp.bool_),
        mastered_streak=jnp.zeros((C,), dtype=jnp.int32),
        write_ptr=jnp.asarray(0, dtype=jnp.int32),
        total_graduated=jnp.asarray(0, dtype=jnp.int32),
    )


def _norm_vec(x: Array) -> Array:
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), _EPS)


def write_exception_memory(
    state: ExceptionMemoryState,
    concept_key: Array,
    residual: Array,
    config: ExceptionMemoryConfig = ExceptionMemoryConfig(),
    *,
    precision: Optional[Array] = None,
    temporal_key: Optional[Array] = None,
    should_write: Union[bool, Array] = True,
) -> Tuple[ExceptionMemoryState, Array, Array]:
    r"""Store ONLY precision-weighted unpredictable exception elements
    $|\pi_j \varepsilon_j| > \theta_{\text{err}}$ (capped at `max_exception_frac`)
    bound to `concept_key` (Spens & Burgess, 2024)."""
    ck = jnp.reshape(jnp.asarray(concept_key, dtype=jnp.float32), (-1,))
    res = jnp.reshape(jnp.asarray(residual, dtype=jnp.float32), (-1,))
    prec = jnp.ones_like(res) if precision is None else jnp.reshape(jnp.asarray(precision, dtype=jnp.float32), (-1,))
    weighted_abs = jnp.abs(prec * res)

    d_obs = res.shape[0]
    k_max = max(1, min(d_obs, int(math.ceil(config.max_exception_frac * d_obs))))
    top_vals, _ = jax.lax.top_k(weighted_abs, k_max)
    k_thresh = jnp.maximum(top_vals[-1], config.exception_threshold)
    exc_mask = (weighted_abs >= k_thresh).astype(jnp.float32)
    exc_vals = res * exc_mask
    has_exception = jnp.sum(exc_mask) > 0.5

    do_write = jnp.asarray(should_write, dtype=jnp.bool_) & has_exception
    # Prefer first invalid slot, otherwise ring-buffer overwrite at write_ptr
    has_empty = jnp.any(~state.valid)
    empty_idx = jnp.argmax(~state.valid).astype(jnp.int32)
    slot = jnp.where(has_empty, empty_idx, state.write_ptr % config.capacity)

    tk = (
        jnp.zeros((state.temporal_keys.shape[1],), dtype=jnp.float32)
        if temporal_key is None
        else jnp.reshape(jnp.asarray(temporal_key, dtype=jnp.float32), (-1,))
    )
    next_st = ExceptionMemoryState(
        concept_keys=jnp.where(do_write, state.concept_keys.at[slot].set(ck), state.concept_keys),
        temporal_keys=jnp.where(do_write, state.temporal_keys.at[slot].set(tk), state.temporal_keys),
        exception_vals=jnp.where(do_write, state.exception_vals.at[slot].set(exc_vals), state.exception_vals),
        exception_mask=jnp.where(do_write, state.exception_mask.at[slot].set(exc_mask), state.exception_mask),
        valid=jnp.where(do_write, state.valid.at[slot].set(True), state.valid),
        mastered_streak=jnp.where(do_write, state.mastered_streak.at[slot].set(0), state.mastered_streak),
        write_ptr=state.write_ptr + jnp.where(do_write, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
        total_graduated=state.total_graduated,
    )
    return next_st, slot, do_write


def recall_with_exception_patch(
    state: ExceptionMemoryState,
    concept_query: Array,
    schematic_pred: Array,
    config: ExceptionMemoryConfig = ExceptionMemoryConfig(),
    *,
    temporal_query: Optional[Array] = None,
    phi_override: Optional[Union[float, Array]] = None,
) -> ExceptionRecallResult:
    """Retrieve matching sparse exceptions (optionally mixing GENESIS content vs.
    temporal context via $\\phi$) and patch them onto `schematic_pred`."""
    cq = _norm_vec(jnp.reshape(jnp.asarray(concept_query, dtype=jnp.float32), (-1,)))
    ck = _norm_vec(state.concept_keys)
    sim_c = ck @ cq  # (C,)

    phi = jnp.asarray(
        config.temporal_context_phi if phi_override is None else phi_override,
        dtype=jnp.float32,
    )
    if temporal_query is not None:
        tq = _norm_vec(jnp.reshape(jnp.asarray(temporal_query, dtype=jnp.float32), (-1,)))
        tk = _norm_vec(state.temporal_keys)
        sim_t = tk @ tq
        sims = (1.0 - phi) * sim_c + phi * sim_t
    else:
        sims = sim_c

    masked_sims = jnp.where(state.valid, sims, jnp.asarray(-1e9, dtype=jnp.float32))
    top_idx = jnp.argmax(masked_sims).astype(jnp.int32)
    top_sim = masked_sims[top_idx]
    hit = jnp.any(state.valid) & (top_sim >= config.similarity_threshold)

    attn = jax.nn.softmax(config.beta * masked_sims)
    attn = jnp.where(state.valid, attn, 0.0)
    attn = attn / jnp.maximum(jnp.sum(attn), _EPS)

    exc_delta = jnp.where(hit, attn @ state.exception_vals, jnp.zeros_like(schematic_pred))
    exc_mask = jnp.where(hit, attn @ state.exception_mask, jnp.zeros_like(schematic_pred))
    patched = jnp.reshape(jnp.asarray(schematic_pred, dtype=jnp.float32), (-1,)) + exc_delta
    return ExceptionRecallResult(
        patched_pred=jnp.reshape(patched, schematic_pred.shape),
        exception_delta=jnp.reshape(exc_delta, schematic_pred.shape),
        exception_mask=jnp.reshape(exc_mask, schematic_pred.shape),
        hit=hit,
        top_idx=top_idx,
        confidence=jnp.where(jnp.any(state.valid), top_sim, jnp.asarray(0.0, dtype=jnp.float32)),
    )


def verify_consolidation_and_evict(
    state: ExceptionMemoryState,
    slot_idx: Array,
    post_replay_error: Array,
    config: ExceptionMemoryConfig = ExceptionMemoryConfig(),
) -> Tuple[ExceptionMemoryState, Array]:
    """Consolidation-completion eviction (Spens & Burgess, 2024): if `GraphModel`'s
    schematic prediction now matches the slot's stored exception channels within
    `consolidate_tol` for `consolidate_streak_evict` replays, graduate & free the slot."""
    idx = jnp.asarray(slot_idx, dtype=jnp.int32)
    err = jnp.abs(jnp.reshape(jnp.asarray(post_replay_error, dtype=jnp.float32), (-1,)))
    mask = state.exception_mask[idx]
    mean_exc_err = jnp.sum(err * mask) / jnp.maximum(jnp.sum(mask), 1.0)
    mastered_now = state.valid[idx] & (mean_exc_err <= config.consolidate_tol)

    new_streak_val = jnp.where(mastered_now, state.mastered_streak[idx] + 1, jnp.asarray(0, dtype=jnp.int32))
    should_evict = mastered_now & (new_streak_val >= config.consolidate_streak_evict)

    next_st = ExceptionMemoryState(
        concept_keys=state.concept_keys,
        temporal_keys=state.temporal_keys,
        exception_vals=jnp.where(should_evict, state.exception_vals.at[idx].set(0.0), state.exception_vals),
        exception_mask=jnp.where(should_evict, state.exception_mask.at[idx].set(0.0), state.exception_mask),
        valid=jnp.where(should_evict, state.valid.at[idx].set(False), state.valid),
        mastered_streak=state.mastered_streak.at[idx].set(jnp.where(should_evict, jnp.asarray(0, dtype=jnp.int32), new_streak_val)),
        write_ptr=state.write_ptr,
        total_graduated=state.total_graduated + jnp.where(should_evict, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)),
    )
    return next_st, should_evict


def recombine_episodic_latents(
    instance_latent_a: Array,
    semantic_factor_b: Array,
    *,
    factor_mask: Optional[Array] = None,
    blend: float = 1.0,
) -> Array:
    """GENESIS constructive episodic recombination (D'Alessandro et al., 2025):
    splices idiosyncratic instance latents from Episode A with semantic/relational
    factors from Episode B (via `factor_mask` or concatenation) for unseen
    compositional imagination & replay."""
    za = jnp.asarray(instance_latent_a, dtype=jnp.float32)
    fb = jnp.asarray(semantic_factor_b, dtype=jnp.float32)
    if factor_mask is None:
        return jnp.concatenate([za, fb], axis=-1)
    m = jnp.asarray(factor_mask, dtype=jnp.float32) * float(blend)
    return (1.0 - m) * za + m * fb


# --------------------------------------------------------------------------- #
# 2. Single-Matrix Flexible-Horizon RNN-S & Anterior Value-Space Map
#    (Fang, Aronov, Abbott & Mackevicius, eLife 2023; Knudsen & Wallis, 2021)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RnnSuccessorConfig:
    """Static configuration for single-matrix local-rule `WhitenedRnnSuccessorState`."""
    metaplasticity_decay: float = 0.995    # lambda < 1 re-inflates eta_j for continual remapping
    lr_max: float = 0.5                    # cap on metaplastic step eta_j = min(1/n_j, lr_max)
    lr_min: float = 0.01
    weight_decay: float = 1e-4
    gamma_encode: float = 0.0              # ACh low-gain encoding mode (guarantees M + M^T > 0)
    gamma_retrieve_default: float = 0.85   # flexible retrieval horizon gamma_R in [0, 1)
    spectral_cap: float = 0.98             # keeps (I - gamma_R J) well-conditioned & stable
    ridge: float = 1e-2                    # diagonal ridge for exact inversion

    def __post_init__(self):
        if not (0.0 < self.metaplasticity_decay <= 1.0):
            raise ValueError("metaplasticity_decay must be in (0, 1]")
        if not (0.0 <= self.gamma_encode < 1.0) or not (0.0 <= self.gamma_retrieve_default < 1.0):
            raise ValueError("gamma_encode and gamma_retrieve_default must be in [0, 1)")


class WhitenedRnnSuccessorState(eqx.Module):
    r"""Single-matrix `RNN-S` transition operator $J \to R_{\phi\phi}(-1) R_{\phi\phi}(0)^{-1}$
    supporting zero-relearning horizon modulation $\gamma_R$ and continual metaplasticity."""
    J: Array                    # (D, D) single transition operator
    activity_trace: Array       # (D,) metaplastic visit counter n_j
    prev_phi: Array             # (D,)
    has_prev: Array             # () bool
    steps: Array                # () int32


def init_rnn_successor(dim: int) -> WhitenedRnnSuccessorState:
    """Initialise an empty `WhitenedRnnSuccessorState` of feature/value dimension `dim`."""
    d = int(dim)
    return WhitenedRnnSuccessorState(
        J=jnp.zeros((d, d), dtype=jnp.float32),
        activity_trace=jnp.zeros((d,), dtype=jnp.float32),
        prev_phi=jnp.zeros((d,), dtype=jnp.float32),
        has_prev=jnp.asarray(False),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def adaptive_horizon_gamma(
    surprise_z: Array,
    *,
    gamma_min: float = 0.25,
    gamma_max: float = 0.92,
    z_midpoint: float = 1.5,
    z_temp: float = 0.6,
) -> Array:
    """Modulate `RNN-S` retrieval horizon $\\gamma_R$ inversely with environmental
    volatility: short horizon under high surprise, long horizon when stable."""
    z = jnp.asarray(surprise_z, dtype=jnp.float32)
    return gamma_min + (gamma_max - gamma_min) * jax.nn.sigmoid((z_midpoint - z) / max(z_temp, 1e-4))


def check_nonnormal_stability(J: Array, gamma: float) -> Tuple[Array, Array]:
    r"""Fang et al. (2023) Appendix 2 stability criterion: returns `(is_stable, min_eig)`
    testing whether symmetric part $\frac{1}{2}(M + M^\top) \succ 0$ for
    $M = (I - \gamma J)^\top$."""
    d = J.shape[0]
    M = (jnp.eye(d, dtype=J.dtype) - float(gamma) * J).T
    sym = 0.5 * (M + M.T)
    min_eig = jnp.min(jnp.linalg.eigvalsh(sym))
    return min_eig > 0.0, min_eig


def update_rnn_successor(
    state: WhitenedRnnSuccessorState,
    phi_curr: Array,
    config: RnnSuccessorConfig = RnnSuccessorConfig(),
    *,
    precision_matrix: Optional[Array] = None,
    done: Union[bool, Array] = False,
) -> Tuple[WhitenedRnnSuccessorState, Array]:
    r"""Online $B=1$ local STDP + anti-Hebbian decorrelation rule (Fang et al., 2023):

    $$\Delta J_{ij} = \eta_j \big(\phi_i(t) - (J \phi(t-1))_i\big) \tilde{\phi}_j(t-1)$$

    with metaplastic step size $\eta_j = \operatorname{clip}(1 / n_j, \eta_{\min}, \eta_{\max})$
    and optional Tier-3 Woodbury precision preconditioning $\tilde{\phi} = P \phi$.
    """
    phi = jnp.reshape(jnp.asarray(phi_curr, dtype=jnp.float32), (-1,))
    prev = state.prev_phi

    # Metaplastic per-unit running activity counter n_j
    n_next = config.metaplasticity_decay * state.activity_trace + jnp.abs(prev) * state.has_prev.astype(jnp.float32)
    eta = jnp.clip(1.0 / jnp.maximum(n_next, 1e-3), config.lr_min, config.lr_max)

    # Anti-Hebbian decorrelation error: phi_t - J phi_{t-1}
    pred = jnp.matmul(state.J, prev, precision=_HI)
    err = phi - pred
    mse = jnp.mean(err ** 2)

    pre_vec = jnp.matmul(precision_matrix, prev, precision=_HI) if precision_matrix is not None else prev
    denom = 1.0 + jnp.dot(prev, pre_vec, precision=_HI)
    dJ = jnp.outer(err, (eta * pre_vec) / denom)
    J_cand = (1.0 - config.weight_decay) * state.J + dJ

    # Keep operator contractive so (I - gamma_R J)^-1 is always finite for gamma_R < 1
    frob = jnp.linalg.norm(J_cand)
    max_frob = math.sqrt(float(J_cand.shape[0])) * config.spectral_cap
    J_cand = jnp.where(frob > max_frob, J_cand * (max_frob / jnp.maximum(frob, _EPS)), J_cand)

    do_upd = state.has_prev
    J_next = jnp.where(do_upd, J_cand, state.J)
    is_done = jnp.asarray(done, dtype=jnp.bool_)

    next_state = WhitenedRnnSuccessorState(
        J=J_next,
        activity_trace=n_next,
        prev_phi=jnp.where(is_done, jnp.zeros_like(phi), phi),
        has_prev=~is_done,
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )
    return next_state, jnp.where(do_upd, mse, jnp.asarray(0.0, dtype=jnp.float32))


def predict_flexible_horizon_sr(
    state: WhitenedRnnSuccessorState,
    phi: Array,
    *,
    gamma_r: Optional[Union[float, Array]] = None,
    config: RnnSuccessorConfig = RnnSuccessorConfig(),
    n_steps_unroll: Optional[int] = None,
) -> Array:
    r"""Retrieve exact Successor Representation / Successor Features at **any**
    continuous horizon $\gamma_R \in [0, 1)$ from the single learned matrix $J$:

    $$\psi_{\gamma_R}(\phi) = (I - \gamma_R J)^{-1}\phi \quad \text{or} \quad
      \sum_{k=0}^{H} \gamma_R^k J^k \phi$$
    """
    pv = jnp.reshape(jnp.asarray(phi, dtype=jnp.float32), (-1,))
    g = jnp.asarray(config.gamma_retrieve_default if gamma_r is None else gamma_r, dtype=jnp.float32)
    g = jnp.clip(g, 0.0, 0.99)
    if n_steps_unroll is not None:
        def body(carry, _):
            acc, cur = carry
            nxt = g * jnp.matmul(state.J, cur, precision=_HI)
            return (acc + nxt, nxt), None
        (acc, _), _ = jax.lax.scan(body, (pv, pv), xs=None, length=int(n_steps_unroll))
        return acc
    d = state.J.shape[0]
    A = jnp.eye(d, dtype=jnp.float32) - g * state.J + config.ridge * jnp.eye(d, dtype=jnp.float32)
    return jnp.linalg.solve(A, pv)


# --------------------------------------------------------------------------- #
# 3. Non-Hebbian HD Path Vector Policy & BTSP Sparse Plasticity Windows
#    (Pang & Recanatesi, Science Advances 2025)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PathVectorConfig:
    """Static configuration for $\\mathcal{O}(N)$ Non-Hebbian HD Path Vectors."""
    code_dim: int = 256                 # sparse Bloom-filter code dimension N
    k_active: int = 12                  # K-WTA active bits (K << N)
    trial_decay: float = 0.92           # temporal discount on trial path vector w_n
    policy_lr: float = 0.6              # 1-shot reward-gated fold rate into p
    familiarity_beta: float = 4.0       # rollout scoring temperature
    btsp_window_len: int = 25           # steps per rotating BTSP plastic readout window
    btsp_active_frac: float = 0.15      # sparse fraction of readouts plastic at once

    def __post_init__(self):
        if self.code_dim < 4 or not (1 <= self.k_active < self.code_dim):
            raise ValueError("Require code_dim >= 4 and 1 <= k_active < code_dim")
        if not (0.0 < self.trial_decay <= 1.0) or self.policy_lr <= 0.0:
            raise ValueError("trial_decay in (0, 1] and policy_lr > 0 required")


class PathVectorPolicyState(eqx.Module):
    """Non-Hebbian Bloom-filter path vector + 1-shot reward-gated familiarity policy."""
    encoder_proj: Array         # (N, D_in) frozen random pattern-separating projection
    encoder_bias: Array         # (N,)
    trial_path: Array           # (N,) discounted presynaptic eligibility path w_n
    policy_vec: Array           # (N,) persistent 1-shot reward-gated familiarity policy p
    btsp_mask: Array            # (N,) rotating sparse binary BTSP plasticity window
    btsp_timer: Array           # () int32 steps remaining in current BTSP window
    steps: Array                # () int32


def init_path_vector_policy(
    in_dim: int,
    config: PathVectorConfig = PathVectorConfig(),
    *,
    key: PRNGKeyArray,
) -> PathVectorPolicyState:
    """Initialise a random sparse $K$-WTA encoder, zeroed path/policy vectors, and BTSP window."""
    k1, k2, k3 = jr.split(key, 3)
    N = config.code_dim
    d = int(in_dim)
    proj = jr.normal(k1, (N, d), dtype=jnp.float32) / math.sqrt(float(max(d, 1)))
    bias = jr.normal(k2, (N,), dtype=jnp.float32) * 0.1
    btsp_mask = _sample_btsp_mask(N, config.btsp_active_frac, k3)
    return PathVectorPolicyState(
        encoder_proj=proj,
        encoder_bias=bias,
        trial_path=jnp.zeros((N,), dtype=jnp.float32),
        policy_vec=jnp.zeros((N,), dtype=jnp.float32),
        btsp_mask=btsp_mask,
        btsp_timer=jnp.asarray(config.btsp_window_len, dtype=jnp.int32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def _sample_btsp_mask(code_dim: int, frac: float, key: PRNGKeyArray) -> Array:
    k_win = max(1, min(int(code_dim), int(math.ceil(frac * code_dim))))
    scores = jr.uniform(key, (int(code_dim),), dtype=jnp.float32)
    top_v, _ = jax.lax.top_k(scores, k_win)
    return (scores >= top_v[-1]).astype(jnp.float32)


def encode_sparse_kwta(
    state: PathVectorPolicyState,
    x: Array,
    config: PathVectorConfig = PathVectorConfig(),
) -> Array:
    """Map continuous latent `x` to a sparse $K$-WTA binary code $r(x) \\in \\{0, 1\\}^N$."""
    xv = jnp.reshape(jnp.asarray(x, dtype=jnp.float32), (-1,))
    h = state.encoder_proj @ xv + state.encoder_bias
    top_v, _ = jax.lax.top_k(h, config.k_active)
    return (h >= top_v[-1]).astype(jnp.float32)


def update_path_vector_policy(
    state: PathVectorPolicyState,
    latent: Array,
    config: PathVectorConfig = PathVectorConfig(),
    *,
    reward: Union[float, Array] = 0.0,
    write_gate: Union[bool, Array] = True,
    done: Union[bool, Array] = False,
    use_btsp_gating: bool = False,
    key: Optional[PRNGKeyArray] = None,
) -> PathVectorPolicyState:
    r"""One-factor presynaptic path accumulation + 1-shot reward-gated familiarity
    policy folding (Pang & Recanatesi, *Sci. Adv.* 2025):

    $$w_n \leftarrow \gamma_w w_n + r(z_t), \qquad
      p \leftarrow \tanh\!\big(p + \alpha\, r_{\text{rew}}(1 - p^\top \hat{w}_n)\,\hat{w}_n\big)$$
    """
    r_code = encode_sparse_kwta(state, latent, config)
    gate = jnp.asarray(write_gate, dtype=jnp.float32)
    w_next = config.trial_decay * state.trial_path + gate * r_code

    rew = jnp.asarray(reward, dtype=jnp.float32)
    w_norm = w_next / jnp.maximum(jnp.linalg.norm(w_next), _EPS)
    path_fam = jnp.dot(state.policy_vec, w_norm)
    btsp_g = state.btsp_mask if use_btsp_gating else jnp.ones_like(state.policy_vec)
    # Positive reward folds the successful path into p in 1 shot; negative reward suppresses it
    delta_p = config.policy_lr * rew * (1.0 - jnp.sign(rew) * path_fam) * w_norm * btsp_g
    p_next = jnp.where(jnp.abs(rew) > 1e-6, jnp.tanh(state.policy_vec + delta_p), state.policy_vec)

    # Rotate BTSP sparse plasticity window every btsp_window_len steps
    timer_dec = state.btsp_timer - jnp.asarray(1, dtype=jnp.int32)
    rotate = timer_dec <= 0
    if key is not None:
        fresh_mask = _sample_btsp_mask(config.code_dim, config.btsp_active_frac, key)
    else:
        fresh_mask = jnp.roll(state.btsp_mask, max(1, config.code_dim // 7))
    btsp_next = jnp.where(rotate, fresh_mask, state.btsp_mask)
    timer_next = jnp.where(rotate, jnp.asarray(config.btsp_window_len, dtype=jnp.int32), timer_dec)

    is_done = jnp.asarray(done, dtype=jnp.bool_)
    return PathVectorPolicyState(
        encoder_proj=state.encoder_proj,
        encoder_bias=state.encoder_bias,
        trial_path=jnp.where(is_done, jnp.zeros_like(w_next), w_next),
        policy_vec=p_next,
        btsp_mask=btsp_next,
        btsp_timer=timer_next,
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )


def score_rollout_familiarity(
    state: PathVectorPolicyState,
    candidate_latents: Array,
    config: PathVectorConfig = PathVectorConfig(),
    *,
    use_trial_path: bool = False,
) -> Tuple[Array, Array]:
    """Score candidate world-model next states `(K, D_in)` by familiarity
    $p^\\top r(\\hat{z}_k)$ (or episodic path vector $w_n^\\top r(\\hat{z}_k)$
    for 'odor-tracking' path recall), returning `(scores, action_probs)`."""
    cands = jnp.asarray(candidate_latents, dtype=jnp.float32)
    codes = jax.vmap(lambda z: encode_sparse_kwta(state, z, config))(cands)  # (K, N)
    ref = state.trial_path if use_trial_path else state.policy_vec
    scores = (codes @ ref) / float(config.k_active)
    probs = jax.nn.softmax(config.familiarity_beta * scores)
    return scores, probs
