r"""soma/continual.py

Lifelong Continual Learning Primitives for SOMA (applicable identically to
macro Generative Belief Networks, Synapse mixers, and micro Agentic Neuron Units):

1. **`SlowEmaAnchorState` (True Fisher Slow-EMA Twin + Regenerative Plasticity):**
   Fixes two core flaws of naive weight decay / displacement anchoring:
     * Estimates synaptic importance from **accumulated squared loss gradients**
       (diagonal online Fisher $\Omega_i \leftarrow \rho_F \Omega_i + (1 - \rho_F) g_i^2$),
       NOT recent parameter displacement.
     * Combines an unconditionally stable proximal anchor toward a truly slow
       semantic twin $\theta_{\text{slow}}$ (modulated by gHGF `anchor_relax`
       during genuine regime shifts!) with gentle **regenerative regularization**
       toward initialization $\theta_0$ (Dohare et al., 2024; Kumar et al., 2023),
       preventing dead-unit / zero-saddle plasticity loss over lifelong streams.
     * Provides `functional_anchor_loss` to pin latent coordinates
       $\|f_{\theta_{\text{fast}}}(x_{\text{old}}) - \mathrm{sg}(f_{\theta_{\text{slow}}}(x_{\text{old}}))\|_2^2$
       on replayed past observations.

2. **`SnippetReplayBuffer` (Coverage-Balanced Episodic Trajectory Snippets):**
   Fixes three structural failures of prior episodic buffers:
     * Stores **short contiguous trajectory snippets** `(obs_seq, act_seq, tgt_seq)`
       of length $L$ so CLS replay preserves temporal context & de-aliasing.
     * **Zero unconditional TTL evaporation:** Memories are never deleted while
       free slots exist, and full-buffer eviction combines unbiased reservoir
       coverage with joint `(key, outcome)` redundancy pruning so rare Task-A
       memories survive 10,000+ steps into Task B.
     * **Joint `(key, outcome)` deduplication:** Never merges distinct outcomes
       sharing the same key, preserving multimodal forks cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray, PyTree

_HI = jax.lax.Precision.HIGHEST


# --------------------------------------------------------------------------- #
# 1. Slow-EMA Semantic Twin (True Fisher) + Regenerative Plasticity
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ContinualAnchorConfig:
    r"""Configuration for `SlowEmaAnchorState`.

    Attributes:
        ema_decay: Slow-EMA decay $\tau \in [0.9, 1.0)$ for consolidated twin
            $\theta_{\text{slow}}$ (default `0.998`, half-life ~346 steps; use
            `0.999–0.9995` for very long horizons).
        fisher_decay: EWMA decay $\rho_F$ for diagonal Fisher importance $\Omega_i$.
        anchor_strength: Proximal restoring gain $\lambda_{\text{anc}} \ge 0$ pulling
            Fisher-important weights toward $\theta_{\text{slow}}$.
        regen_strength: Gentle regenerative regularization $\lambda_{\text{reg}} \ge 0$
            pulling weights slightly toward initialization $\theta_0$ to prevent
            plasticity collapse / dead units over lifelong runs.
        warmup_steps: Initial steps before anchor pull engages (allows fast initial
            learning from random initialization).
        min_relax_keep: Minimum fraction of anchor strength retained even at maximal
            volatility (`anchor_relax == 1.0`), ensuring core structure isn't wiped.
    """

    ema_decay: float = 0.998
    fisher_decay: float = 0.995
    anchor_strength: float = 0.05
    regen_strength: float = 1e-4
    warmup_steps: int = 32
    min_relax_keep: float = 0.15

    def __post_init__(self):
        if not (0.5 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0.5, 1.0), got {self.ema_decay}")
        if not (0.5 <= self.fisher_decay < 1.0):
            raise ValueError(f"fisher_decay must be in [0.5, 1.0), got {self.fisher_decay}")
        if self.anchor_strength < 0.0 or self.regen_strength < 0.0:
            raise ValueError("anchor_strength and regen_strength must be >= 0")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if not (0.0 <= self.min_relax_keep <= 1.0):
            raise ValueError("min_relax_keep must be in [0, 1]")


class SlowEmaAnchorState(eqx.Module):
    """Pure-JAX PyTree holding slow-EMA twin, initialization anchor, and Fisher importance."""

    slow_params: PyTree
    init_params: PyTree
    fisher: PyTree
    steps: Array  # () int32


def init_continual_anchor(model: eqx.Module) -> SlowEmaAnchorState:
    """Initialize a `SlowEmaAnchorState` cloned from `model`'s trainable array leaves."""
    params = eqx.filter(model, eqx.is_inexact_array)
    zero_f = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a), params)
    return SlowEmaAnchorState(
        slow_params=params,
        init_params=params,
        fisher=zero_f,
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def build_slow_twin(model: eqx.Module, anchor: SlowEmaAnchorState) -> eqx.Module:
    """Recombine `anchor.slow_params` with `model`'s static structure."""
    _, static = eqx.partition(model, eqx.is_inexact_array)
    return eqx.combine(anchor.slow_params, static)


def functional_anchor_loss(
    model_fast: eqx.Module,
    anchor: SlowEmaAnchorState,
    representation_fn: Callable[[eqx.Module, Any], Array],
    inputs: Any,
) -> Array:
    r"""Functional representation-anchoring loss pinning the latent coordinate frame:

    $$\mathcal{L}_{\text{func}} = \frac{1}{2}\,\mathrm{mean}\!\left[
      \big(f_{\theta_{\text{fast}}}(x) - \mathrm{sg}(f_{\theta_{\text{slow}}}(x))\big)^2
    \right].$$

    Prevents silent latent basis rotation on previously visited regions of state
    space while leaving orthogonal directions plastic for novel tasks.
    """
    model_slow = build_slow_twin(model_fast, anchor)
    z_fast = representation_fn(model_fast, inputs)
    z_slow = jax.lax.stop_gradient(representation_fn(model_slow, inputs))
    return 0.5 * jnp.mean((z_fast - z_slow) ** 2)


def apply_anchored_update(
    model: eqx.Module,
    grads: eqx.Module,
    opt_state: Any,
    optim: optax.GradientTransformation,
    anchor: SlowEmaAnchorState,
    config: ContinualAnchorConfig = ContinualAnchorConfig(),
    *,
    plasticity_gain: Union[float, Array] = 1.0,
    anchor_relax: Union[float, Array] = 0.0,
    consolidate_slow: Union[bool, Array] = True,
    should_update: Union[bool, Array] = True,
) -> Tuple[eqx.Module, Any, SlowEmaAnchorState]:
    r"""Apply a gHGF-modulated, Fisher-anchored, regenerative online update step.

    1. Scales incoming gradient by bounded `plasticity_gain` (high on regime shift,
       low on noisy-TV observation noise).
    2. Applies Optax update to obtain candidate parameters $\theta_{\text{cand}}$.
    3. Applies unconditionally stable proximal Fisher anchor toward $\theta_{\text{slow}}$
       modulated by `(1 - (1 - min_relax_keep) * anchor_relax)`:
       $$\theta_i' = \theta_{\text{cand}, i} - \frac{\lambda_{\text{eff}} \tilde{\Omega}_i}{1 + \lambda_{\text{eff}} \tilde{\Omega}_i}(\theta_{\text{cand}, i} - \theta_{\text{slow}, i}).$$
    4. Applies gentle regenerative pull toward $\theta_0$ (`regen_strength`) to prevent
       dead-unit plasticity collapse over infinite streams.
    5. Updates online diagonal Fisher $\Omega_i$ from raw squared gradients $g_i^2$
       and advances $\theta_{\text{slow}}$ when `consolidate_slow` is True.
    """
    active = jnp.asarray(should_update, dtype=jnp.bool_)
    warmed = active & (anchor.steps >= jnp.asarray(int(config.warmup_steps), dtype=jnp.int32))
    pg = jnp.asarray(plasticity_gain, dtype=jnp.float32)
    relax = jnp.clip(jnp.asarray(anchor_relax, dtype=jnp.float32), 0.0, 1.0)
    cons = active & jnp.asarray(consolidate_slow, dtype=jnp.bool_)

    params_old, static = eqx.partition(model, eqx.is_inexact_array)
    grads_dyn = eqx.filter(grads, eqx.is_inexact_array)

    # 1. Modulate gradient by gHGF plasticity gain
    scaled_grads = jax.tree_util.tree_map(lambda g: pg * g, grads_dyn)

    # 2. Optax step
    updates, opt_cand = optim.update(scaled_grads, opt_state, params_old)
    params_cand = optax.apply_updates(params_old, updates)

    # 3. Proximal Fisher-weighted pull toward slow twin + gentle regenerative pull toward init
    keep_frac = 1.0 - (1.0 - float(config.min_relax_keep)) * relax
    lam_eff = jnp.asarray(float(config.anchor_strength), dtype=jnp.float32) * keep_frac
    reg = jnp.asarray(float(config.regen_strength), dtype=jnp.float32)

    def _protect(p_c, p_slow, p_init, f_old):
        mean_f = jnp.mean(f_old) + jnp.asarray(1e-12, dtype=p_c.dtype)
        f_norm = f_old / mean_f
        pull_anc = (lam_eff * f_norm) / (1.0 + lam_eff * f_norm)
        p_anc = p_c - pull_anc * (p_c - p_slow)
        # Regenerative pull toward initialization (prevents weight-collapse saddle points)
        p_reg = p_anc - reg * (p_anc - p_init)
        return jnp.where(warmed, p_reg, p_c)

    params_prot = jax.tree_util.tree_map(
        _protect, params_cand, anchor.slow_params, anchor.init_params, anchor.fisher
    )

    # 4. Update online Fisher from actual squared gradients (NOT displacement!)
    fd = jnp.asarray(float(config.fisher_decay), dtype=jnp.float32)
    fisher_next = jax.tree_util.tree_map(
        lambda f, g: jnp.where(active, fd * f + (1.0 - fd) * (g * g), f),
        anchor.fisher,
        grads_dyn,
    )

    # 5. Update slow-EMA twin (fast sync during warmup, slow consolidated EMA after)
    ema_d = jnp.asarray(float(config.ema_decay), dtype=jnp.float32)
    # Slow down consolidation slightly during high volatility so transients don't overwrite the anchor
    eff_ema = jnp.where(warmed, ema_d + (1.0 - ema_d) * 0.5 * relax, jnp.asarray(0.5, dtype=jnp.float32))
    slow_next = jax.tree_util.tree_map(
        lambda ps, pp: jnp.where(cons, eff_ema * ps + (1.0 - eff_ema) * pp, ps),
        anchor.slow_params,
        params_prot,
    )

    params_final = jax.tree_util.tree_map(
        lambda a, b: jnp.where(active, a, b), params_prot, params_old
    )
    opt_final = jax.tree_util.tree_map(
        lambda a, b: jnp.where(active, a, b) if eqx.is_array(a) else a, opt_cand, opt_state
    )
    model_next = eqx.combine(params_final, static)
    anchor_next = SlowEmaAnchorState(
        slow_params=slow_next,
        init_params=anchor.init_params,
        fisher=fisher_next,
        steps=anchor.steps + active.astype(jnp.int32),
    )
    return model_next, opt_final, anchor_next


# --------------------------------------------------------------------------- #
# 2. Coverage-Balanced Episodic Snippet Buffer (No Unconditional TTL!)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SnippetBufferConfig:
    r"""Configuration for `SnippetReplayBuffer`.

    Attributes:
        capacity: Maximum number of stored trajectory snippets $C \ge 2$.
        snippet_len: Contiguous length $L \ge 1$ of each stored trajectory snippet.
        obs_dim: Input/observation vector dimension.
        action_dim: Action/control vector dimension (`0` if uncontrolled).
        target_dim: Prediction target dimension.
        key_dim: Summary key dimension for MemMamba-style associative lookup.
        outcome_dim: Summary outcome dimension for joint `(key, outcome)` deduplication.
        dedup_key_threshold: Minimum cosine similarity on BOTH `key` and `outcome`
            required to treat a snippet as a duplicate (preserves multimodal forks!).
        dedup_outcome_threshold: Outcome cosine threshold paired with `dedup_key_threshold`.
        surprise_admit_prob: Base probability of admitting a high-surprise snippet when full.
        recall_beta: Softmax inverse temperature $\beta$ for associative snippet recall.
        recall_threshold: Minimum cosine similarity to count as an episodic hit.
    """

    capacity: int = 128
    snippet_len: int = 4
    obs_dim: int = 16
    action_dim: int = 0
    target_dim: int = 16
    intero_dim: int = 0
    key_dim: int = 16
    outcome_dim: int = 16
    dedup_key_threshold: float = 0.96
    dedup_outcome_threshold: float = 0.96
    surprise_admit_prob: float = 0.35
    recall_beta: float = 12.0
    recall_threshold: float = 0.70

    def __post_init__(self):
        if self.capacity < 2:
            raise ValueError(f"capacity must be >= 2, got {self.capacity}")
        if self.snippet_len < 1:
            raise ValueError(f"snippet_len must be >= 1, got {self.snippet_len}")
        if self.obs_dim < 1 or self.target_dim < 1 or self.key_dim < 1 or self.outcome_dim < 1:
            raise ValueError("obs_dim, target_dim, key_dim, outcome_dim must be >= 1")
        if self.action_dim < 0 or self.intero_dim < 0:
            raise ValueError("action_dim and intero_dim must be >= 0")


class SnippetReplayBuffer(eqx.Module):
    """Fixed-capacity pure-JAX episodic buffer of contiguous trajectory snippets.

    No unconditional TTL decay: once stored, diverse past-task snippets survive
    indefinitely until replaced by coverage-balanced reservoir + redundancy eviction.
    """

    obs_seqs: Array       # (C, L, obs_dim)
    action_seqs: Array    # (C, L, max(action_dim, 1))
    target_seqs: Array    # (C, L, target_dim)
    intero_seqs: Array    # (C, L, max(intero_dim, 1))
    keys: Array           # (C, key_dim) L2-normalized summary keys
    outcomes: Array       # (C, outcome_dim) L2-normalized outcome summaries
    raw_outcomes: Array   # (C, outcome_dim) unnormalized recalled targets
    surprises: Array      # (C,) positive surprise priority
    valid: Array          # (C,) bool
    total_seen: Array     # () int32
    # Rolling staging window collecting current contiguous snippet of length L
    stage_obs: Array      # (L, obs_dim)
    stage_acts: Array     # (L, max(action_dim, 1))
    stage_tgts: Array     # (L, target_dim)
    stage_interos: Array  # (L, max(intero_dim, 1))
    stage_fill: Array     # () int32 in [0, L]


class SnippetRecallResult(NamedTuple):
    """Result of MemMamba-style associative recall over `SnippetReplayBuffer`."""

    outcome: Array        # (outcome_dim,) recalled target
    max_sim: Array        # () max cosine similarity
    attn_entropy: Array   # () attention entropy (nats)
    hit: Array            # () bool


class SampledSnippets(NamedTuple):
    """Batch of contiguous snippets sampled for forward CLS replay & functional anchoring."""

    obs_seqs: Array       # (B, L, obs_dim)
    action_seqs: Array    # (B, L, max(action_dim, 1))
    target_seqs: Array    # (B, L, target_dim)
    intero_seqs: Array    # (B, L, max(intero_dim, 1))
    valid_mask: Array     # (B,) bool


def _l2_normalize(x: Array, eps: float = 1e-6) -> Array:
    norm = jnp.sqrt(jnp.sum(x * x, axis=-1, keepdims=True) + eps)
    return x / norm


def init_snippet_buffer(
    config: SnippetBufferConfig,
    *,
    dtype=jnp.float32,
) -> SnippetReplayBuffer:
    """Allocate an empty `SnippetReplayBuffer`."""
    c = int(config.capacity)
    l = int(config.snippet_len)
    act_d = max(int(config.action_dim), 1)
    int_d = max(int(config.intero_dim), 1)
    return SnippetReplayBuffer(
        obs_seqs=jnp.zeros((c, l, int(config.obs_dim)), dtype=dtype),
        action_seqs=jnp.zeros((c, l, act_d), dtype=dtype),
        target_seqs=jnp.zeros((c, l, int(config.target_dim)), dtype=dtype),
        intero_seqs=jnp.zeros((c, l, int_d), dtype=dtype),
        keys=jnp.zeros((c, int(config.key_dim)), dtype=dtype),
        outcomes=jnp.zeros((c, int(config.outcome_dim)), dtype=dtype),
        raw_outcomes=jnp.zeros((c, int(config.outcome_dim)), dtype=dtype),
        surprises=jnp.zeros((c,), dtype=dtype),
        valid=jnp.zeros((c,), dtype=jnp.bool_),
        total_seen=jnp.asarray(0, dtype=jnp.int32),
        stage_obs=jnp.zeros((l, int(config.obs_dim)), dtype=dtype),
        stage_acts=jnp.zeros((l, act_d), dtype=dtype),
        stage_tgts=jnp.zeros((l, int(config.target_dim)), dtype=dtype),
        stage_interos=jnp.zeros((l, int_d), dtype=dtype),
        stage_fill=jnp.asarray(0, dtype=jnp.int32),
    )


def reset_snippet_staging(buf: SnippetReplayBuffer) -> SnippetReplayBuffer:
    """Clear the rolling snippet staging window on episode boundary (`done=True`)
    so cross-episode transitions are never stitched into one snippet."""
    return eqx.tree_at(
        lambda b: (b.stage_obs, b.stage_acts, b.stage_tgts, b.stage_interos, b.stage_fill),
        buf,
        (
            jnp.zeros_like(buf.stage_obs),
            jnp.zeros_like(buf.stage_acts),
            jnp.zeros_like(buf.stage_tgts),
            jnp.zeros_like(buf.stage_interos),
            jnp.asarray(0, dtype=jnp.int32),
        ),
    )


def push_and_maybe_store_snippet(
    buf: SnippetReplayBuffer,
    obs: Array,
    target: Array,
    summary_key: Array,
    summary_outcome: Array,
    config: SnippetBufferConfig,
    *,
    action: Optional[Array] = None,
    intero: Optional[Array] = None,
    surprise: Union[float, Array] = 1.0,
    should_store: Union[bool, Array] = True,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> SnippetReplayBuffer:
    """Push one `(obs, action, target[, intero])` frame into the contiguous staging window;
    once `stage_fill >= snippet_len`, consider admitting the complete snippet
    using joint `(key, outcome)` deduplication + coverage-balanced reservoir storage.
    """
    dtype = buf.obs_seqs.dtype
    c = int(config.capacity)
    l = int(config.snippet_len)
    act_d = max(int(config.action_dim), 1)
    int_d = max(int(config.intero_dim), 1)

    o_vec = jax.lax.stop_gradient(jnp.reshape(jnp.asarray(obs, dtype=dtype), (int(config.obs_dim),)))
    t_vec = jax.lax.stop_gradient(jnp.reshape(jnp.asarray(target, dtype=dtype), (int(config.target_dim),)))
    if config.action_dim > 0 and action is not None:
        a_vec = jax.lax.stop_gradient(jnp.reshape(jnp.asarray(action, dtype=dtype), (int(config.action_dim),)))
    else:
        a_vec = jnp.zeros((act_d,), dtype=dtype)
    if config.intero_dim > 0 and intero is not None:
        i_vec = jax.lax.stop_gradient(jnp.reshape(jnp.asarray(intero, dtype=dtype), (int(config.intero_dim),)))
    else:
        i_vec = jnp.zeros((int_d,), dtype=dtype)

    # Shift rolling staging window left by 1 and append newest frame
    if l == 1:
        st_obs = o_vec[None, :]
        st_act = a_vec[None, :]
        st_tgt = t_vec[None, :]
        st_int = i_vec[None, :]
    else:
        st_obs = jnp.concatenate([buf.stage_obs[1:], o_vec[None, :]], axis=0)
        st_act = jnp.concatenate([buf.stage_acts[1:], a_vec[None, :]], axis=0)
        st_tgt = jnp.concatenate([buf.stage_tgts[1:], t_vec[None, :]], axis=0)
        st_int = jnp.concatenate([buf.stage_interos[1:], i_vec[None, :]], axis=0)
    fill_next = jnp.minimum(buf.stage_fill + jnp.asarray(1, dtype=jnp.int32), jnp.asarray(l, dtype=jnp.int32))
    snippet_ready = fill_next >= jnp.asarray(l, dtype=jnp.int32)
    gate = snippet_ready & jnp.asarray(should_store, dtype=jnp.bool_)

    k_raw = jax.lax.stop_gradient(jnp.reshape(jnp.asarray(summary_key, dtype=dtype), (int(config.key_dim),)))
    out_raw = jax.lax.stop_gradient(jnp.reshape(jnp.asarray(summary_outcome, dtype=dtype), (int(config.outcome_dim),)))
    k_norm = _l2_normalize(k_raw)
    out_norm = _l2_normalize(out_raw)
    surp = jnp.maximum(jnp.asarray(surprise, dtype=dtype), jnp.asarray(1e-3, dtype=dtype))

    # Joint (key, outcome) duplicate check -> NEVER collapses multimodal forks!
    k_sims = jnp.matmul(buf.keys, k_norm, precision=_HI)
    o_sims = jnp.matmul(buf.outcomes, out_norm, precision=_HI)
    joint_dup = buf.valid & (k_sims >= float(config.dedup_key_threshold)) & (
        o_sims >= float(config.dedup_outcome_threshold)
    )
    has_dup = jnp.any(joint_dup)
    dup_idx = jnp.argmax(jnp.where(joint_dup, k_sims + o_sims, -1e9)).astype(jnp.int32)

    seen_next = buf.total_seen + (gate & (~has_dup)).astype(jnp.int32)
    n_valid = jnp.sum(buf.valid.astype(jnp.int32))
    has_free = n_valid < jnp.asarray(c, dtype=jnp.int32)
    free_idx = jnp.argmin(buf.valid.astype(jnp.int32)).astype(jnp.int32)

    # Full-buffer coverage-balanced admission: unbiased Vitter reservoir OR surprise burst
    k_res, k_surp = jr.split(key, 2)
    rand_r = jr.randint(k_res, (), 0, jnp.maximum(seen_next, jnp.asarray(1, dtype=jnp.int32)), dtype=jnp.int32)
    res_admit = rand_r < jnp.asarray(c, dtype=jnp.int32)

    mean_surp = jnp.sum(jnp.where(buf.valid, buf.surprises, 0.0)) / jnp.maximum(n_valid.astype(dtype), 1.0)
    high_surp = surp > (1.5 * mean_surp + 1e-4)
    surp_admit = high_surp & (jr.uniform(k_surp, ()) < float(config.surprise_admit_prob))

    # When replacing on surprise (not reservoir), evict lowest-surprise slot to keep coverage high
    low_surp_idx = jnp.argmin(jnp.where(buf.valid, buf.surprises, 1e9)).astype(jnp.int32)
    replace_idx = jnp.where(res_admit, jnp.minimum(rand_r, jnp.asarray(c - 1, dtype=jnp.int32)), low_surp_idx)

    admit_new = gate & (~has_dup) & (has_free | res_admit | surp_admit)
    refresh_dup = gate & has_dup
    do_write = admit_new | refresh_dup
    slot = jnp.where(refresh_dup, dup_idx, jnp.where(has_free, free_idx, replace_idx))

    return SnippetReplayBuffer(
        obs_seqs=jnp.where(do_write, buf.obs_seqs.at[slot].set(st_obs), buf.obs_seqs),
        action_seqs=jnp.where(do_write, buf.action_seqs.at[slot].set(st_act), buf.action_seqs),
        target_seqs=jnp.where(do_write, buf.target_seqs.at[slot].set(st_tgt), buf.target_seqs),
        intero_seqs=jnp.where(do_write, buf.intero_seqs.at[slot].set(st_int), buf.intero_seqs),
        keys=jnp.where(do_write, buf.keys.at[slot].set(k_norm), buf.keys),
        outcomes=jnp.where(do_write, buf.outcomes.at[slot].set(out_norm), buf.outcomes),
        raw_outcomes=jnp.where(do_write, buf.raw_outcomes.at[slot].set(out_raw), buf.raw_outcomes),
        surprises=jnp.where(do_write, buf.surprises.at[slot].set(surp), buf.surprises),
        valid=jnp.where(do_write, buf.valid.at[slot].set(True), buf.valid),
        total_seen=seen_next,
        stage_obs=st_obs,
        stage_acts=st_act,
        stage_tgts=st_tgt,
        stage_interos=st_int,
        stage_fill=fill_next,
    )


def sample_replay_snippets(
    buf: SnippetReplayBuffer,
    batch_size: int,
    *,
    surprise_fraction: float = 0.5,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> SampledSnippets:
    """Sample a balanced batch mixing uniform-coverage snippets (protecting old tasks!)
    and surprise-prioritized snippets for true forward CLS replay."""
    bs = int(batch_size)
    n_surp = int(round(bs * float(surprise_fraction)))
    n_unif = bs - n_surp
    k1, k2 = jr.split(key, 2)

    has_any = jnp.any(buf.valid)
    unif_logits = jnp.where(buf.valid, jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(-1e9, dtype=jnp.float32))
    surp_logits = jnp.where(
        buf.valid,
        jnp.log(jnp.maximum(buf.surprises, 1e-4)),
        jnp.asarray(-1e9, dtype=jnp.float32),
    )

    idx_parts = []
    if n_unif > 0:
        idx_parts.append(jr.categorical(k1, unif_logits, shape=(n_unif,)))
    if n_surp > 0:
        idx_parts.append(jr.categorical(k2, surp_logits, shape=(n_surp,)))
    idxs = jnp.concatenate(idx_parts, axis=0) if len(idx_parts) > 1 else idx_parts[0]

    return SampledSnippets(
        obs_seqs=buf.obs_seqs[idxs],
        action_seqs=buf.action_seqs[idxs],
        target_seqs=buf.target_seqs[idxs],
        intero_seqs=buf.intero_seqs[idxs],
        valid_mask=buf.valid[idxs] & has_any,
    )


def query_snippet_memory(
    buf: SnippetReplayBuffer,
    query_key: Array,
    config: SnippetBufferConfig,
) -> SnippetRecallResult:
    """MemMamba-style cosine cross-attention associative recall over stored snippets."""
    dtype = buf.keys.dtype
    q = _l2_normalize(jnp.reshape(jnp.asarray(query_key, dtype=dtype), (int(config.key_dim),)))
    sims = jnp.matmul(buf.keys, q, precision=_HI)
    masked_sims = jnp.where(buf.valid, sims, jnp.asarray(-1e9, dtype=dtype))
    has_any = jnp.any(buf.valid)
    max_sim = jnp.where(has_any, jnp.max(masked_sims), jnp.asarray(0.0, dtype=dtype))

    attn = jax.nn.softmax(float(config.recall_beta) * masked_sims)
    attn = jnp.where(has_any, attn, jnp.zeros_like(attn))
    entropy = -jnp.sum(jnp.where(attn > 1e-9, attn * jnp.log(jnp.maximum(attn, 1e-9)), 0.0))

    # Branch-aware crisp top-1 when multimodal ambiguity is high (entropy > 0.5 nats)
    top_idx = jnp.argmax(masked_sims)
    soft_out = jnp.matmul(attn, buf.raw_outcomes, precision=_HI)
    top_out = buf.raw_outcomes[top_idx]
    recalled = jnp.where(entropy > 0.5, top_out, soft_out)
    hit = has_any & (max_sim >= float(config.recall_threshold))
    return SnippetRecallResult(
        outcome=jnp.where(hit, recalled, jnp.zeros_like(recalled)),
        max_sim=max_sim,
        attn_entropy=entropy,
        hit=hit,
    )
