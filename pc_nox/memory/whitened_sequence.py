r"""memory/whitened_sequence.py

1-Shot Arbitrary Sequence Memory for `tPC-H` (`GraphModel`):
Whitened Modern Continuous Asymmetric Hopfield Network (W-MCAHN).

Fuses three complementary mechanisms:

1. **Implicit Whitening from Temporal PC (`tPC_Memory.pdf`, Tang, Barron & Bogacz,
   NeurIPS 2023):** Linear temporal predictive coding naturally learns
   $W^* = (\sum_t \mathbf{x}_{t+1}\mathbf{x}_t^\top)(\sum_t \mathbf{x}_t\mathbf{x}_t^\top)^{-1}$,
   which is asymmetric Hopfield retrieval equipped with an inverse-covariance
   whitening metric $\mathbf{P} = (\Sigma + \lambda \mathbf{I})^{-1}$. Whitening
   eliminates the "bright-frame strong-attractor collapse" and correlated-frame
   interference that plague standard Hopfield networks.
2. **Modern Continuous Asymmetric Hopfield Separation (Ramsauer et al., 2020):**
   Replacing linear superposition with softmax-separated whitened similarity
   $$
   s_i = \frac{(\mathbf{k}_i - \boldsymbol{\mu})^\top \mathbf{P} (\mathbf{q} - \boldsymbol{\mu})}
              {\sqrt{\big((\mathbf{k}_i - \boldsymbol{\mu})^\top \mathbf{P} (\mathbf{k}_i - \boldsymbol{\mu}) + \epsilon\big)
                     \big((\mathbf{q} - \boldsymbol{\mu})^\top \mathbf{P} (\mathbf{q} - \boldsymbol{\mu}) + \epsilon\big)}},
   \qquad
   \tilde{\mathbf{v}} = \sum_{i=1}^C \operatorname{softmax}(\beta \mathbf{s})_i\,\mathbf{v}_i
   $$
   delivers **1-shot storage** (zero gradient steps), **exponential capacity**,
   zero catastrophic forgetting, and crisp offline open-loop rollouts without
   linear blurring.
3. **De-Aliased `tPC-H` Hidden Latent Space & Automatic TTL Lifecycle:**
   Operating on packed settled hidden states $\hat{\mathbf{z}}_t$ of a `GraphModel`
   (e.g. `("h0", "h1", "core")`) automatically disambiguates **aliased sequences**
   with repeated identical frames (`A -> B -> C -> B -> D`), while maintaining
   $\mathbf{P}$ online in $\mathcal{O}(D^2)$ via exact Welford + Sherman–Morrison
   rank-1 updates (or exact ridge inversion over active slots) and managing slot
   retention with surprise-initialised TTL, decay/eviction, and reconsolidation.
"""

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array

from pc_nox.memory.episodic import (
    RecallResult,
    context_dim,
    pack_context,
    unpack_context,
)
from pc_nox.models.graph.model import GraphModel, States


@dataclass(frozen=True)
class WhitenedSequenceMemoryConfig:
    """Static, hashable configuration for `WhitenedSequenceMemoryState`."""
    capacity: int = 512
    beta: float = 20.0
    similarity: str = "whitened_cosine"    # "whitened_cosine" | "whitened_dot" | "cosine" | "dot"
    whiten_mode: str = "sherman_morrison"  # "sherman_morrison" | "exact" | "none"
    whiten_ridge: float = 1e-2             # ridge regularisation lambda > 0
    whiten_center: bool = False            # False = tPC second-moment whitening (no centroid blind-spot); True = centered covariance
    cov_ewma_decay: float = 0.0            # 0.0 = exact cumulative Welford; >0 = EWMA forgetting
    similarity_threshold: float = 0.70     # minimum top similarity for a confident hit
    dedup_threshold: float = 0.985         # reinforce in-place if key similarity >= this
    ttl_base: float = 50.0
    ttl_surprise_scale: float = 100.0
    ttl_max: float = 1000.0
    ttl_decay_rate: float = 0.998
    ttl_decay_step: float = 0.0
    ttl_evict_threshold: float = 1.0
    ttl_recall_boost: float = 40.0
    min_write_surprise: float = 0.0
    value_blend: float = 0.5
    prior_precision: float = 2.0           # soft external prior strength in online step

    def __post_init__(self):
        if self.capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {self.capacity}")
        if self.beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if self.similarity not in ("whitened_cosine", "whitened_dot", "cosine", "dot"):
            raise ValueError(
                f"similarity must be one of 'whitened_cosine', 'whitened_dot', 'cosine', 'dot', "
                f"got {self.similarity!r}"
            )
        if self.whiten_mode not in ("sherman_morrison", "exact", "none"):
            raise ValueError(
                f"whiten_mode must be 'sherman_morrison', 'exact', or 'none', got {self.whiten_mode!r}"
            )
        if self.whiten_ridge <= 0.0:
            raise ValueError(f"whiten_ridge must be > 0, got {self.whiten_ridge}")
        if not (0.0 <= self.cov_ewma_decay < 1.0):
            raise ValueError(f"cov_ewma_decay must be in [0, 1), got {self.cov_ewma_decay}")
        if not (0.0 < self.ttl_decay_rate <= 1.0):
            raise ValueError(f"ttl_decay_rate must be in (0, 1], got {self.ttl_decay_rate}")


class WhitenedSequenceMemoryState(eqx.Module):
    """Fixed-capacity JAX store of latent transitions $(\\hat{z}_{t-1} \\to \\hat{z}_t)$
    paired with online empirical mean and precision (whitening) matrix."""
    keys: Array          # (C, D)
    values: Array        # (C, D)
    ttl: Array           # (C,)
    valid: Array         # (C,) bool
    recall_count: Array  # (C,) int32
    surprise: Array      # (C,) float32
    mean: Array          # (D,) running empirical mean of keys
    precision: Array     # (D, D) online inverse scatter/covariance matrix P
    count: Array         # () float32 total observations seen by whitener


# --------------------------------------------------------------------------- #
# Online Whitening & Pure-JAX W-MCAHN Primitives
# --------------------------------------------------------------------------- #

def init_whitened_sequence_memory(
    dim: int,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
) -> WhitenedSequenceMemoryState:
    """Allocate an empty fixed-capacity `WhitenedSequenceMemoryState`."""
    C = config.capacity
    inv_ridge = jnp.asarray(1.0 / config.whiten_ridge, dtype=jnp.float32)
    return WhitenedSequenceMemoryState(
        keys=jnp.zeros((C, dim), dtype=jnp.float32),
        values=jnp.zeros((C, dim), dtype=jnp.float32),
        ttl=jnp.zeros((C,), dtype=jnp.float32),
        valid=jnp.zeros((C,), dtype=jnp.bool_),
        recall_count=jnp.zeros((C,), dtype=jnp.int32),
        surprise=jnp.zeros((C,), dtype=jnp.float32),
        mean=jnp.zeros((dim,), dtype=jnp.float32),
        precision=jnp.eye(dim, dtype=jnp.float32) * inv_ridge,
        count=jnp.asarray(0.0, dtype=jnp.float32),
    )


_HI = jax.lax.Precision.HIGHEST


def _update_whitener(
    mean: Array,
    precision: Array,
    count: Array,
    x: Array,
    config: WhitenedSequenceMemoryConfig,
) -> Tuple[Array, Array, Array]:
    """Update empirical mean and precision matrix $P$ in $\\mathcal{O}(D^2)$ via
    exact Welford + Sherman–Morrison rank-1 update (or EWMA rank-1 update).

    Uses `jax.lax.Precision.HIGHEST` (full IEEE-754 FP32) to prevent GPU TF32
    cancellation on ill-conditioned precision matrices.
    """
    n_new = count + 1.0
    if config.whiten_mode != "sherman_morrison":
        new_mean = jnp.where(
            config.whiten_center,
            mean + (x - mean) / n_new,
            mean,
        )
        return new_mean, precision, n_new

    if config.cov_ewma_decay > 0.0:
        rho = jnp.asarray(config.cov_ewma_decay, dtype=x.dtype)
        is_first = count < 0.5
        if config.whiten_center:
            new_mean = jnp.where(is_first, x, (1.0 - rho) * mean + rho * x)
            diff = jnp.where(is_first, jnp.zeros_like(x), x - mean)
        else:
            new_mean = mean
            diff = x
        u = jnp.sqrt(rho) * diff
        P_scaled = precision / (1.0 - rho)
        Pu = jnp.matmul(P_scaled, u, precision=_HI)
        denom = 1.0 + jnp.dot(u, Pu, precision=_HI)
        P_new = P_scaled - jnp.outer(Pu, Pu) / jnp.maximum(denom, 1e-8)
        P_new = 0.5 * (P_new + P_new.T)
        P_out = jnp.where(is_first & config.whiten_center, precision, P_new)
        return new_mean, P_out, n_new

    # Exact cumulative Welford + Sherman-Morrison
    if config.whiten_center:
        delta = x - mean
        new_mean = mean + delta / n_new
        scale = jnp.sqrt(jnp.maximum(count, 0.0) / n_new)
        u = scale * delta
    else:
        new_mean = mean
        u = x

    Pu = jnp.matmul(precision, u, precision=_HI)
    denom = 1.0 + jnp.dot(u, Pu, precision=_HI)
    P_new = precision - jnp.outer(Pu, Pu) / jnp.maximum(denom, 1e-8)
    P_new = 0.5 * (P_new + P_new.T)
    return new_mean, P_new, n_new


def compute_whitening_stats(
    mem: WhitenedSequenceMemoryState,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
) -> Tuple[Array, Array]:
    """Return `(mean, precision)` for whitening under `config.whiten_mode`."""
    D = mem.keys.shape[1]
    if config.whiten_mode == "none":
        return jnp.zeros((D,), dtype=mem.keys.dtype), jnp.eye(D, dtype=mem.keys.dtype)

    if config.whiten_mode == "sherman_morrison":
        use_center = config.whiten_center & (mem.count >= 1.5)
        mu = jnp.where(use_center, mem.mean, jnp.zeros_like(mem.mean))
        return mu, mem.precision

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


def _whitened_similarities(
    keys: Array,
    query: Array,
    mean: Array,
    precision: Array,
    similarity: str,
    eps: float = 1e-8,
) -> Array:
    """Compute `(C,)` similarities under plain or whitened metrics (FP32 exact)."""
    if similarity == "cosine":
        kn = keys / (jnp.linalg.norm(keys, axis=-1, keepdims=True) + eps)
        qn = query / (jnp.linalg.norm(query) + eps)
        return jnp.matmul(kn, qn, precision=_HI)
    if similarity == "dot":
        return jnp.matmul(keys, query, precision=_HI)

    kc = keys - mean[None, :]
    qc = query - mean
    Pq = jnp.matmul(precision, qc, precision=_HI)
    dots = jnp.matmul(kc, Pq, precision=_HI)  # (C,)
    if similarity == "whitened_dot":
        return dots

    # "whitened_cosine": exact Mahalanobis-whitened cosine in [-1, 1]
    q_norm_sq = jnp.maximum(jnp.dot(qc, Pq, precision=_HI), 0.0)
    kP = jnp.matmul(kc, precision, precision=_HI)
    k_norm_sq = jnp.maximum(jnp.sum(kP * kc, axis=-1), 0.0)
    cos = dots / jnp.sqrt((k_norm_sq + eps) * (q_norm_sq + eps))
    return jnp.clip(cos, -1.0, 1.0)


def query_whitened_sequence_memory(
    mem: WhitenedSequenceMemoryState,
    query_key: Array,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
) -> RecallResult:
    """Query the W-MCAHN store for the predicted next latent state $\\tilde{z}_t$."""
    q = jnp.reshape(query_key, (-1,))
    mu, P = compute_whitening_stats(mem, config)
    sims = _whitened_similarities(mem.keys, q, mu, P, config.similarity)
    has_any = jnp.any(mem.valid)

    masked_sims = jnp.where(mem.valid, sims, -1e9)
    top_idx = jnp.argmax(masked_sims).astype(jnp.int32)
    confidence = jnp.where(has_any, masked_sims[top_idx], jnp.asarray(-1.0, dtype=sims.dtype))
    hit = has_any & (confidence >= config.similarity_threshold)

    logits = jnp.where(mem.valid, config.beta * sims, -1e9)
    attn = jnp.where(has_any, jax.nn.softmax(logits), jnp.zeros_like(sims))
    value = attn @ mem.values
    return RecallResult(value=value, confidence=confidence, hit=hit, top_idx=top_idx, attn=attn)


def write_whitened_sequence_memory(
    mem: WhitenedSequenceMemoryState,
    key: Array,
    value: Array,
    surprise: Array,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
    *,
    should_write: Optional[Array] = None,
) -> WhitenedSequenceMemoryState:
    """Write a single transition `(key -> value)` in 1 shot and update whitener stats.

    Handles duplicate reinforcement (`dedup_threshold`), surprise-initialised
    TTL, and lowest-TTL eviction when full.
    """
    k = jnp.reshape(key, (-1,))
    v = jnp.reshape(value, (-1,))
    surp = jnp.maximum(jnp.asarray(surprise, dtype=jnp.float32), 0.0)
    gate = surp >= config.min_write_surprise
    if should_write is not None:
        gate = gate & jnp.asarray(should_write, dtype=jnp.bool_)

    # Check deduplication using current metric
    mu, P = compute_whitening_stats(mem, config)
    sims = _whitened_similarities(mem.keys, k, mu, P, config.similarity)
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

    # Update online whitener only on novel writes (avoid overweighting repeated duplicates)
    new_mean, new_P, new_count = _update_whitener(mem.mean, mem.precision, mem.count, k, config)
    upd_mean = jnp.where(is_dup, mem.mean, new_mean)
    upd_P = jnp.where(is_dup, mem.precision, new_P)
    upd_count = jnp.where(is_dup, mem.count, new_count)

    updated = WhitenedSequenceMemoryState(
        keys=mem.keys.at[slot].set(new_k),
        values=mem.values.at[slot].set(new_v),
        ttl=mem.ttl.at[slot].set(new_ttl),
        valid=mem.valid.at[slot].set(True),
        recall_count=mem.recall_count.at[slot].set(new_rc),
        surprise=mem.surprise.at[slot].set(new_surp),
        mean=upd_mean,
        precision=upd_P,
        count=upd_count,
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
        count=mem.count,
    )


def reconsolidate_whitened_sequence_memory(
    mem: WhitenedSequenceMemoryState,
    slot_idx: Array,
    improved: Array,
    config: WhitenedSequenceMemoryConfig = WhitenedSequenceMemoryConfig(),
) -> WhitenedSequenceMemoryState:
    """Boost TTL and increment `recall_count` of `slot_idx` when recall helped."""
    do_boost = jnp.asarray(improved, dtype=jnp.bool_) & mem.valid[slot_idx]
    boosted_ttl = jnp.minimum(mem.ttl[slot_idx] + config.ttl_recall_boost, config.ttl_max)
    updated = WhitenedSequenceMemoryState(
        keys=mem.keys,
        values=mem.values,
        ttl=mem.ttl.at[slot_idx].set(boosted_ttl),
        valid=mem.valid,
        recall_count=mem.recall_count.at[slot_idx].set(mem.recall_count[slot_idx] + 1),
        surprise=mem.surprise,
        mean=mem.mean,
        precision=mem.precision,
        count=mem.count,
    )
    return jax.tree_util.tree_map(lambda a, b: jnp.where(do_boost, a, b), updated, mem)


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
) -> Tuple[States, Array]:
    """Unpack recalled `latent_vec` into a full `States` dict and decode `obs_node`.

    Runs top-down initialisation for any non-stored nodes while pinning all
    `latent_nodes` to their recalled values, then evaluates `model.predict` to
    read out the predicted observation.
    """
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
    _, y_hat = model.predict(states_prev, st_next, control_input, None)
    return st_next, y_hat[obs_node]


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
) -> Tuple[WhitenedSequenceMemoryState, States]:
    """Memorise an arbitrary observation sequence in **1 shot** (zero weight updates).

    Passes `obs_sequence` of shape `(T, *obs_shape)` once through `model.settle_scan`
    to obtain de-aliased latent states $\\hat{z}_0, \\dots, \\hat{z}_{T-1}$ and
    stores every consecutive transition $(\\hat{z}_{t-1} \\to \\hat{z}_t)$ in `mem`.

    Note:
        For pixel-space ablations (`latent_nodes=(obs_node,)`), skips settling and
        stores raw observation transitions directly.

    Returns:
        `(updated_mem, final_settled_states)`.
    """
    nodes = tuple(latent_nodes)
    a_opt = optax.sgd(0.15) if activity_optim is None else activity_optim
    st0 = GraphModel.zero_activities(model.config) if states_init is None else states_init
    raw_obs_mode = (len(nodes) == 1 and nodes[0] == obs_node)

    @eqx.filter_jit
    def _run(m, mem_in, obs_seq, s0, ctrl_seq):
        def body(carry, inputs):
            mem_c, st_prev, has_prev, prev_vec = carry
            obs_t, ctrl_t = inputs
            obs_dict = {obs_node: obs_t}

            if raw_obs_mode:
                st_curr = st_prev
                curr_vec = jnp.reshape(obs_t, (-1,))
                surp = jnp.asarray(1.0 if surprise_override is None else surprise_override, dtype=jnp.float32)
            else:
                st_prior = m.init_activities(st_prev, ctrl_t, obs_dict, "td")
                _, y_hat = m.predict(st_prev, st_prior, ctrl_t, obs_dict)
                prior_mse = jnp.mean((obs_t - y_hat[obs_node]) ** 2)
                st_curr = m.settle_scan(a_opt, st_prev, obs_dict, ctrl_t, n_steps=n_infer_steps)
                curr_vec = pack_context(st_curr, nodes)
                surp = prior_mse if surprise_override is None else jnp.asarray(surprise_override, dtype=jnp.float32)

            mem_next = write_whitened_sequence_memory(
                mem_c, prev_vec, curr_vec, surp, mem_config, should_write=has_prev,
            )
            return (mem_next, st_curr, jnp.asarray(True), curr_vec), None

        dim = obs_seq[0].size if raw_obs_mode else context_dim(m, nodes)
        init_carry = (mem_in, s0, jnp.asarray(False), jnp.zeros((dim,), dtype=jnp.float32))
        (mem_out, st_final, _, _), _ = jax.lax.scan(body, init_carry, (obs_seq, ctrl_seq))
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
) -> Tuple[Array, Array]:
    """Recall a memorised arbitrary sequence in `"offline"` (open-loop) or `"online"` mode.

    Args:
        model: `GraphModel` providing de-aliased latent encoding and observation readout.
        mem: Populated `WhitenedSequenceMemoryState`.
        cue_sequence:
            - In `"offline"` mode: initial cue frame(s) of shape `(L_cue, *obs_shape)`
              (typically `L_cue=1`, or a short prefix). The model settles across the
              cue prefix and then autonomously recalls `horizon` subsequent frames
              using repeated W-MCAHN latent queries $\\tilde{z}_{t} = \\text{W-MCAHN}(\\tilde{z}_{t-1})$.
            - In `"online"` mode: full observation sequence `(T, *obs_shape)` (with
              `horizon` ignored, predicting frames $1 \\dots T-1$ one step ahead from
              each settled true frame $\\hat{z}_t$, matching `tPC_Memory.pdf` Fig. 2).
        latent_nodes: Tuple of node names stored in `mem` (or `(obs_node,)` for pixel-space).
        horizon: Number of frames to recall open-loop in `"offline"` mode.
        mode: `"offline"` or `"online"`.

    Returns:
        `(recalled_frames, confidences)` where `recalled_frames` has shape
        `(horizon, *obs_shape)` (offline) or `(T - 1, *obs_shape)` (online), and
        `confidences` has shape `(N,)` containing top whitened similarity per step.
    """
    if mode not in ("offline", "online"):
        raise ValueError(f"mode must be 'offline' or 'online', got {mode!r}")

    nodes = tuple(latent_nodes)
    a_opt = optax.sgd(0.15) if activity_optim is None else activity_optim
    st0 = GraphModel.zero_activities(model.config) if states_init is None else states_init
    raw_obs_mode = (len(nodes) == 1 and nodes[0] == obs_node)
    obs_shape = cue_sequence.shape[1:]

    @eqx.filter_jit
    def _run_offline(m, mem_in, cues, s0):
        # 1. Settle through cue prefix
        if raw_obs_mode:
            st_anchor = s0
            z_anchor = jnp.reshape(cues[-1], (-1,))
        else:
            def cue_body(st_prev, obs_t):
                st_curr = m.settle_scan(a_opt, st_prev, {obs_node: obs_t}, control_input, n_steps=n_infer_steps)
                return st_curr, None
            st_anchor, _ = jax.lax.scan(cue_body, s0, cues)
            z_anchor = pack_context(st_anchor, nodes)

        # 2. Autonomously unroll W-MCAHN transitions in latent space and decode obs
        def rollout_body(carry, _):
            st_prev, z_prev = carry
            res = query_whitened_sequence_memory(mem_in, z_prev, mem_config)
            z_next = res.value
            if raw_obs_mode:
                st_next = st_prev
                y_pred = jnp.reshape(z_next, obs_shape)
            else:
                st_next, y_pred = _decode_latent_to_obs(
                    m, st_prev, z_next, nodes, control_input=control_input, obs_node=obs_node,
                )
            return (st_next, z_next), (y_pred, res.confidence)

        _, (frames, confs) = jax.lax.scan(rollout_body, (st_anchor, z_anchor), xs=None, length=horizon)
        return frames, confs

    @eqx.filter_jit
    def _run_online(m, mem_in, seq, s0):
        def step_body(st_prev, obs_t):
            if raw_obs_mode:
                st_curr = st_prev
                z_curr = jnp.reshape(obs_t, (-1,))
                res = query_whitened_sequence_memory(mem_in, z_curr, mem_config)
                y_pred = jnp.reshape(res.value, obs_shape)
            else:
                st_curr = m.settle_scan(a_opt, st_prev, {obs_node: obs_t}, control_input, n_steps=n_infer_steps)
                z_curr = pack_context(st_curr, nodes)
                res = query_whitened_sequence_memory(mem_in, z_curr, mem_config)
                _, y_pred = _decode_latent_to_obs(
                    m, st_curr, res.value, nodes, control_input=control_input, obs_node=obs_node,
                )
            return st_curr, (y_pred, res.confidence)

        # Query from frames 0..T-2 to predict frames 1..T-1
        _, (frames, confs) = jax.lax.scan(step_body, s0, seq[:-1])
        return frames, confs

    if mode == "offline":
        return _run_offline(model, mem, cue_sequence, st0)
    return _run_online(model, mem, cue_sequence, st0)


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

    On each frame $t$:
      1. Computes unassisted `tPC-H` prior prediction $\\hat{y}_t^{\\text{base}}$ and
         queries W-MCAHN with $\\hat{z}_{t-1}$ to obtain $\\tilde{z}_t$ and decoded
         memory prediction $\\hat{y}_t^{\\text{mem}}$.
      2. If W-MCAHN fires a confident hit and beats the unassisted `tPC-H` prior
         on `obs[t]`, **reconsolidates** the winning transition slot (TTL boost +
         `recall_count += 1`).
      3. Settles $\\hat{z}_t$ with soft `external_priors` toward $\\tilde{z}_t$ on a
         confident hit (allowing live sensory evidence to override stale recalls).
      4. Records the new transition $(\\hat{z}_{t-1} \\to \\hat{z}_t)$ in 1 shot with
         surprise-initialised TTL, decays all TTLs, and optionally updates weights.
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
    ):
        # 1. Unassisted tPC-H prior prediction
        st_prior = model.init_activities(states_prev, control_input, observation, "td")
        _, y_hat_base = model.predict(states_prev, st_prior, control_input, observation)
        base_mse = jnp.mean((observation[obs_node] - y_hat_base[obs_node]) ** 2)

        # 2. Query W-MCAHN from previous settled latent state
        z_prev = pack_context(states_prev, nodes)
        recall = query_whitened_sequence_memory(mem, z_prev, mem_config)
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
            n_steps=n_infer_steps, external_priors=ext_priors,
        )
        z_curr = pack_context(states_curr, nodes)

        # 4. Optional online neocortical weight update
        if param_optim is not None and param_opt_state is not None:
            grads = model.param_grad(states_prev, states_curr, observation, control_input)
            updates, param_opt_state = param_optim.update(grads, param_opt_state, model)
            model = eqx.apply_updates(model, updates).postprocess_params()

        # 5. 1-shot write of observed transition (z_prev -> z_curr) + TTL decay
        mem = write_whitened_sequence_memory(
            mem, z_prev, z_curr, base_mse, mem_config, should_write=has_prev,
        )
        mem = decay_whitened_sequence_memory(mem, mem_config)

        info = {
            "base_mse": base_mse,
            "mem_mse": mem_mse,
            "combined_mse": combined_mse,
            "recall_hit": effective_hit,
            "recall_confidence": recall.confidence,
            "recall_improved": improved,
            "y_hat_combined": y_hat_combined,
        }
        return model, param_opt_state, mem, states_curr, info

    return step
