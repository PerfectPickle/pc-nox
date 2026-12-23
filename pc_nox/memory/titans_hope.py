r"""memory/titans_hope.py

Titans + HOPE Continuum Neural Long-Term Memory for `tPC-H` (`GraphModel`).

Combines the core online neural-memory mechanisms from:

- **Titans** (*Learning to Memorize at Test Time*, Behrouz et al., 2024, Eqs. 9–15):
  Deep residual MLP associative memory $\mathcal{M}_t(\mathbf{q})$ trained online
  at test time on $\ell(\mathcal{M}; \mathbf{k}_t, \mathbf{v}_t) = \tfrac{1}{2}\|\mathcal{M}(\mathbf{k}_t) - \mathbf{v}_t\|_2^2$
  using **surprise-gated momentum** and **adaptive forgetting (weight decay)**:
  $$
  \mathbf{S}_t = \eta_t \mathbf{S}_{t-1} - \theta_t \nabla_{\mathcal{M}}\ell(\mathcal{M}_{t-1}; \mathbf{k}_t, \mathbf{v}_t),
  \qquad
  \mathcal{M}_t = (1 - \alpha_t)\mathcal{M}_{t-1} + \mathbf{S}_t.
  $$
- **HOPE / Nested Learning** (*Continuum Memory System (CMS)*, Behrouz et al.,
  NeurIPS 2025, §7.1 Eqs. 70–74 & §8.1 Eq. 89):
  Replaces a monolithic fast-weight block with a **multi-frequency spectrum** of
  $L$ residual MLP blocks $\mathcal{M}^{(1)}, \dots, \mathcal{M}^{(L)}$ updated
  at geometrically spaced chunk periods $C^{(1)} < C^{(2)} < \dots < C^{(L)}$
  (e.g., `(1, 4, 16)`). Fast blocks adapt within 1–2 frames to sudden shifts,
  while slower blocks accumulate chunk gradients and retain long-term structure
  across interleaved tasks — dramatically reducing catastrophic forgetting in
  compressed, fixed-size parametric memory.

Works **100% online from step 0 with zero offline meta-pretraining**, while
remaining a pure Equinox PyTree (`eqx.Module`) compatible with `jax.jit`,
`jax.lax.scan`, `eqx.tree_serialise_leaves`, and optional outer-loop meta-learning.
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray, PyTree

_HI = jax.lax.Precision.HIGHEST

CMS_AGG_MODES = ("precision_weighted", "mean", "sequential")


@dataclass(frozen=True)
class TitansHopeConfig:
    """Static, hashable configuration for `TitansHopeMemoryState`.

    Args:
        hidden_dim: Hidden width of each 2-layer residual MLP block (ignored if
            `num_layers == 1`).
        num_layers: `2` (default, expressive nonlinear Titans/HOPE residual MLP,
            Eq. 89) or `1` (normalised linear delta-rule residual memory).
        chunk_periods: HOPE CMS update periods `(C_1, ..., C_L)` in frames.
            `(1, 4, 16)` creates a 3-timescale continuum memory; `(1,)` recovers
            single-level Titans neural memory.
        agg_mode: How CMS block outputs are combined:
            - `"precision_weighted"` (default, HOPE Eq. 74 with adaptive online
              inverse-error weighting so fast blocks lead after shifts and slow
              blocks take over when returning to older tasks).
            - `"mean"`: uniform average across blocks.
            - `"sequential"` (HOPE Eq. 70): residual composition across levels.
        base_lr: Base momentary-surprise write rate $\\theta$ for the fastest
            level (`C=1`). Slower levels automatically scale gently with period
            via `lr_level_scale`.
        lr_level_scale: Per-level learning-rate scaling factor (`base_lr * lr_level_scale**l`).
        momentum_base: Base surprise-momentum retention $\\eta \\in [0, 1)$ for the
            fastest level (increases gently toward slower levels).
        forget_base: Base adaptive forgetting (weight decay) $\\alpha \\in [0, 1)$
            for the fastest level (decreases toward slower levels so slow blocks
            retain long-term memory).
        forget_level_scale: Per-level forgetting decay multiplier (`forget_base * forget_level_scale**l`).
        surprise_lr_boost: Multiplicative boost to $\\theta_t$ when surprise $s_t \\to 1$.
        surprise_forget_boost: Multiplicative boost to $\\alpha_t$ when surprise $s_t \\to 1$.
        normalize_keys: L2-normalise keys/queries before MLP layers (Titans §4.4),
            ensuring scale-invariant, bounded delta-rule updates.
        residual_scale: Residual skip weight $\\gamma_{\\text{res}}$ in
            $\\mathcal{M}(q) = \\gamma_{\\text{res}} q + f(q)$.
        grad_clip: Global L2 clip norm on per-block inner-loop gradients.
        agg_temp: Softmax inverse temperature for `"precision_weighted"` CMS aggregation.
        err_ewma_decay: EWMA decay for per-block online error tracking.
        prior_precision: Soft external prior precision when injecting predictions
            into `GraphModel.settle_scan`.
        warmup_steps: Minimum updates before the memory reports `confident=True`.
    """
    hidden_dim: Optional[int] = None
    num_layers: int = 2
    chunk_periods: Tuple[int, ...] = (1, 4, 16)
    agg_mode: str = "precision_weighted"
    base_lr: float = 0.25
    lr_level_scale: float = 0.7
    momentum_base: float = 0.45
    forget_base: float = 0.015
    forget_level_scale: float = 0.35
    surprise_lr_boost: float = 1.5
    surprise_forget_boost: float = 2.0
    normalize_keys: bool = True
    residual_scale: float = 1.0
    grad_clip: float = 5.0
    agg_temp: float = 6.0
    err_ewma_decay: float = 0.1
    prior_precision: float = 1.0
    warmup_steps: int = 3

    def __post_init__(self):
        object.__setattr__(self, "chunk_periods", tuple(int(c) for c in self.chunk_periods))
        if self.num_layers not in (1, 2):
            raise ValueError(f"num_layers must be 1 or 2, got {self.num_layers}")
        if self.hidden_dim is not None and self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        if not self.chunk_periods or any(c < 1 for c in self.chunk_periods):
            raise ValueError(f"chunk_periods must be non-empty positive ints, got {self.chunk_periods}")
        if self.agg_mode not in CMS_AGG_MODES:
            raise ValueError(f"agg_mode must be one of {CMS_AGG_MODES}, got {self.agg_mode!r}")
        if self.base_lr < 0.0:
            raise ValueError(f"base_lr must be >= 0, got {self.base_lr}")
        if not (0.0 <= self.momentum_base < 1.0):
            raise ValueError(f"momentum_base must be in [0, 1), got {self.momentum_base}")
        if not (0.0 <= self.forget_base < 1.0):
            raise ValueError(f"forget_base must be in [0, 1), got {self.forget_base}")


class NeuralMemoryBlock(eqx.Module):
    """Single residual neural memory block (Titans §3.1 / HOPE Eq. 89)."""
    w1: Array                 # (H, D) for 2-layer, or (D, D) for 1-layer
    b1: Array                 # (H,) or (D,)
    w2: Optional[Array]       # (D, H) for 2-layer, else None
    b2: Optional[Array]       # (D,) for 2-layer, else None
    normalize_keys: bool = eqx.field(static=True)
    residual_scale: float = eqx.field(static=True)

    def __call__(self, q: Array) -> Array:
        q_flat = jnp.reshape(q, (-1,))
        if self.normalize_keys:
            q_in = q_flat / (jnp.linalg.norm(q_flat) + 1e-6)
        else:
            q_in = q_flat
        if self.w2 is None:
            delta = jnp.matmul(self.w1, q_in, precision=_HI) + self.b1
        else:
            h = jax.nn.silu(jnp.matmul(self.w1, q_in, precision=_HI) + self.b1)
            delta = jnp.matmul(self.w2, h, precision=_HI) + self.b2
        out_dim = delta.shape[0]
        return self.residual_scale * q_flat[:out_dim] + delta


class TitansRecallResult(NamedTuple):
    """Output of querying a `TitansHopeMemoryState`."""
    value: Array          # (D,) aggregated predicted next latent state
    block_values: Array   # (L, D) individual predictions from each CMS frequency level
    block_weights: Array  # (L,) aggregation weights across CMS levels
    running_mse: Array    # () online EWMA latent MSE of the aggregated memory
    ready: Array          # () bool whether memory has passed warmup_steps


class TitansHopeMemoryState(eqx.Module):
    """Multi-frequency Titans + HOPE Continuum Memory System (CMS) state."""
    blocks: Tuple[NeuralMemoryBlock, ...]
    momentum: Tuple[NeuralMemoryBlock, ...]    # Titans surprise momentum S_t per level
    grad_accum: Tuple[NeuralMemoryBlock, ...]  # HOPE chunk gradient accumulators per level
    block_err_ewma: Array                      # (L,) per-level EWMA latent prediction MSE
    agg_err_ewma: Array                        # () aggregated EWMA latent prediction MSE
    step_count: Array                          # () int32 number of online updates seen


# --------------------------------------------------------------------------- #
# Pure-JAX Titans + HOPE CMS Primitives
# --------------------------------------------------------------------------- #

def auto_titans_hidden_dim(dim: int) -> int:
    """Scale Titans/HOPE MLP hidden width to packed latent dimension `dim`."""
    return max(32, min(256, 2 * int(dim)))


def resolve_titans_config(dim: int, config: TitansHopeConfig = TitansHopeConfig()) -> TitansHopeConfig:
    """Return a concrete `TitansHopeConfig` with `hidden_dim` resolved from `dim`."""
    if config.hidden_dim is not None:
        return config
    from dataclasses import replace
    return replace(config, hidden_dim=auto_titans_hidden_dim(dim))


def _init_block(
    dim: int,
    config: TitansHopeConfig,
    key: PRNGKeyArray,
    *,
    key_dim: Optional[int] = None,
) -> NeuralMemoryBlock:
    in_dim = int(dim) if key_dim is None else int(key_dim)
    out_dim = int(dim)
    k1, k2 = jr.split(key)
    if config.num_layers == 1:
        w1 = jnp.zeros((out_dim, in_dim), dtype=jnp.float32)
        b1 = jnp.zeros((out_dim,), dtype=jnp.float32)
        return NeuralMemoryBlock(
            w1=w1, b1=b1, w2=None, b2=None,
            normalize_keys=config.normalize_keys,
            residual_scale=config.residual_scale,
        )
    H = auto_titans_hidden_dim(max(in_dim, out_dim)) if config.hidden_dim is None else config.hidden_dim
    # Standard Kaiming/He scale on input projection, near-zero output projection so t=0 starts clean
    w1 = jr.normal(k1, (H, in_dim), dtype=jnp.float32) * (1.0 / jnp.sqrt(float(in_dim)))
    b1 = jnp.zeros((H,), dtype=jnp.float32)
    w2 = jr.normal(k2, (out_dim, H), dtype=jnp.float32) * (0.01 / jnp.sqrt(float(H)))
    b2 = jnp.zeros((out_dim,), dtype=jnp.float32)
    return NeuralMemoryBlock(
        w1=w1, b1=b1, w2=w2, b2=b2,
        normalize_keys=config.normalize_keys,
        residual_scale=config.residual_scale,
    )


def _zero_like_block(block: NeuralMemoryBlock) -> NeuralMemoryBlock:
    return jax.tree_util.tree_map(
        lambda x: jnp.zeros_like(x) if eqx.is_array(x) else x, block
    )


def init_titans_hope_memory(
    dim: int,
    config: TitansHopeConfig = TitansHopeConfig(),
    *,
    key_dim: Optional[int] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> TitansHopeMemoryState:
    """Initialise a multi-frequency `TitansHopeMemoryState` mapping `key_dim` -> `dim`.

    When `key_dim` is `None` (default), `key_dim == dim` (pure latent-to-latent memory).
    Setting `key_dim = dim + action_dim` enables action-conditioned `(z_prev, u) -> z_curr`
    associative recall while keeping the residual skip on `z_prev` (`q[:dim]`).
    """
    L = len(config.chunk_periods)
    keys = jr.split(key, L)
    kdim = int(dim) if key_dim is None else int(key_dim)
    if config.agg_mode == "sequential":
        # Block 0 consumes key_dim -> dim; subsequent blocks consume dim -> dim
        blocks = tuple(
            _init_block(dim, config, keys[i], key_dim=kdim if i == 0 else dim)
            for i in range(L)
        )
    else:
        blocks = tuple(_init_block(dim, config, keys[i], key_dim=kdim) for i in range(L))
    momentum = tuple(_zero_like_block(b) for b in blocks)
    grad_accum = tuple(_zero_like_block(b) for b in blocks)
    return TitansHopeMemoryState(
        blocks=blocks,
        momentum=momentum,
        grad_accum=grad_accum,
        block_err_ewma=jnp.ones((L,), dtype=jnp.float32),
        agg_err_ewma=jnp.asarray(1.0, dtype=jnp.float32),
        step_count=jnp.asarray(0, dtype=jnp.int32),
    )


def _cms_weights(block_err_ewma: Array, config: TitansHopeConfig) -> Array:
    """Compute `(L,)` aggregation weights across CMS frequency levels."""
    L = len(config.chunk_periods)
    if config.agg_mode == "mean" or L == 1:
        return jnp.full((L,), 1.0 / float(L), dtype=jnp.float32)
    mean_err = jnp.mean(block_err_ewma) + 1e-6
    logits = -config.agg_temp * (block_err_ewma / mean_err)
    return jax.nn.softmax(logits)


def query_titans_hope_memory(
    mem: TitansHopeMemoryState,
    query_key: Array,
    config: TitansHopeConfig = TitansHopeConfig(),
) -> TitansRecallResult:
    """Retrieve predicted next latent state $\\tilde{z}_t$ from the CMS without
    modifying weights (Titans Eq. 15 / HOPE Eqs. 70 & 74)."""
    q = jnp.reshape(query_key, (-1,))
    L = len(mem.blocks)

    if config.agg_mode == "sequential":
        cur = q
        outs = []
        for blk in mem.blocks:
            cur = blk(cur)
            outs.append(cur)
        block_vals = jnp.stack(outs, axis=0)
        weights = jnp.zeros((L,), dtype=jnp.float32).at[-1].set(1.0)
        agg_val = cur
    else:
        block_vals = jnp.stack([blk(q) for blk in mem.blocks], axis=0)  # (L, D)
        weights = _cms_weights(mem.block_err_ewma, config)
        agg_val = jnp.matmul(weights, block_vals, precision=_HI)

    ready = mem.step_count >= config.warmup_steps
    return TitansRecallResult(
        value=agg_val,
        block_values=block_vals,
        block_weights=weights,
        running_mse=mem.agg_err_ewma,
        ready=ready,
    )


def _clip_block_grads(grads: NeuralMemoryBlock, max_norm: float) -> NeuralMemoryBlock:
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    norm_sq = sum(jnp.sum(x * x) for x in leaves)
    norm = jnp.sqrt(norm_sq + 1e-12)
    scale = jnp.minimum(1.0, max_norm / norm)
    return jax.tree_util.tree_map(lambda x: x * scale if eqx.is_array(x) else x, grads)


def update_titans_hope_memory(
    mem: TitansHopeMemoryState,
    key_vec: Array,
    val_vec: Array,
    config: TitansHopeConfig = TitansHopeConfig(),
    *,
    surprise_gate: Optional[Array] = None,
    should_update: Optional[Array] = None,
) -> Tuple[TitansHopeMemoryState, Array]:
    """Apply one online Titans + HOPE CMS inner-loop update on `(key_vec -> val_vec)`.

    1. Evaluates each CMS level's associative loss $\\frac{1}{2}\\|\\mathcal{M}^{(\\ell)}(k) - v\\|_2^2$
       and updates per-level EWMA error stats (for adaptive precision aggregation).
    2. Accumulates per-level surprise gradients into `grad_accum`.
    3. For every level whose chunk period fires (`(step_count + 1) % C_l == 0`),
       applies the Titans surprise-momentum + adaptive forgetting rule (Eqs. 13–14)
       using the chunk-averaged gradient and resets that level's accumulator.

    Returns:
        `(updated_mem, aggregated_latent_mse)`.
    """
    k = jnp.reshape(key_vec, (-1,))
    v = jnp.reshape(val_vec, (-1,))
    s_gate = jnp.asarray(0.0, dtype=jnp.float32) if surprise_gate is None else jnp.clip(
        jnp.asarray(surprise_gate, dtype=jnp.float32), 0.0, 1.0
    )
    do_upd = jnp.asarray(True) if should_update is None else jnp.asarray(should_update, dtype=jnp.bool_)

    next_step = mem.step_count + jnp.asarray(1, dtype=jnp.int32)
    L = len(mem.blocks)

    # Evaluate pre-update predictions & per-level losses/gradients
    new_blocks = []
    new_mom = []
    new_acc = []
    per_block_mses = []

    if config.agg_mode == "sequential":
        # Sequential chain loss on final output; differentiate wrt all blocks jointly
        def seq_loss(blks):
            cur = k
            for b in blks:
                cur = b(cur)
            return 0.5 * jnp.sum((cur - v) ** 2), cur

        (_, pred_final), grads_all = eqx.filter_value_and_grad(seq_loss, has_aux=True)(mem.blocks)
        agg_mse = jnp.mean((pred_final - v) ** 2)
        block_mses = jnp.full((L,), agg_mse, dtype=jnp.float32)
        grads_list = list(grads_all)
    else:
        grads_list = []
        preds = []
        for idx, blk in enumerate(mem.blocks):
            def blk_loss(b):
                p = b(k)
                return 0.5 * jnp.sum((p - v) ** 2), p
            (_, p_i), g_i = eqx.filter_value_and_grad(blk_loss, has_aux=True)(blk)
            preds.append(p_i)
            per_block_mses.append(jnp.mean((p_i - v) ** 2))
            grads_list.append(g_i)
        block_mses = jnp.stack(per_block_mses, axis=0)
        weights = _cms_weights(mem.block_err_ewma, config)
        pred_agg = jnp.matmul(weights, jnp.stack(preds, axis=0), precision=_HI)
        agg_mse = jnp.mean((pred_agg - v) ** 2)

    # Apply HOPE multi-frequency chunk schedule + Titans momentum & adaptive forgetting
    for idx, (blk, mom, acc, g_raw, period) in enumerate(
        zip(mem.blocks, mem.momentum, mem.grad_accum, grads_list, config.chunk_periods)
    ):
        g_clipped = _clip_block_grads(g_raw, config.grad_clip)
        acc_inc = jax.tree_util.tree_map(
            lambda a, g: a + g if eqx.is_array(a) else a, acc, g_clipped
        )
        fires = (next_step % period) == 0

        # Chunk-averaged gradient (HOPE Eq. 71)
        g_bar = jax.tree_util.tree_map(
            lambda a: a / float(period) if eqx.is_array(a) else a, acc_inc
        )

        # Level-specific Titans hyperparameters (fast levels adapt & forget faster; slow levels persist)
        seq_scale = (1.0 / float(L)) if config.agg_mode == "sequential" else 1.0
        lr_base_l = config.base_lr * seq_scale * (config.lr_level_scale ** idx)
        forget_base_l = config.forget_base * (config.forget_level_scale ** idx)
        # Slower levels get slightly stronger momentum retention (up to 0.9)
        eta_l = min(0.9, config.momentum_base + 0.12 * idx)

        theta_t = lr_base_l * (1.0 + config.surprise_lr_boost * s_gate)
        alpha_t = jnp.clip(forget_base_l * (1.0 + config.surprise_forget_boost * s_gate), 0.0, 0.5)

        # Titans Eqs. 13–14: S_t = eta * S_{t-1} - theta * g_bar ; M_t = (1 - alpha) * M_{t-1} + S_t
        mom_upd = jax.tree_util.tree_map(
            lambda s, g: eta_l * s - theta_t * g if eqx.is_array(s) else s, mom, g_bar
        )
        blk_upd = jax.tree_util.tree_map(
            lambda m, s: (1.0 - alpha_t) * m + s if eqx.is_array(m) else m, blk, mom_upd
        )
        acc_reset = _zero_like_block(acc_inc)

        blk_out = jax.tree_util.tree_map(
            lambda a, b: jnp.where(fires, a, b) if eqx.is_array(a) else a, blk_upd, blk
        )
        mom_out = jax.tree_util.tree_map(
            lambda a, b: jnp.where(fires, a, b) if eqx.is_array(a) else a, mom_upd, mom
        )
        acc_out = jax.tree_util.tree_map(
            lambda a, b: jnp.where(fires, a, b) if eqx.is_array(a) else a, acc_reset, acc_inc
        )
        new_blocks.append(blk_out)
        new_mom.append(mom_out)
        new_acc.append(acc_out)

    # Update per-level and aggregated EWMA error trackers
    rho = jnp.asarray(config.err_ewma_decay, dtype=jnp.float32)
    is_first = mem.step_count == 0
    new_block_err = jnp.where(is_first, block_mses, (1.0 - rho) * mem.block_err_ewma + rho * block_mses)
    new_agg_err = jnp.where(is_first, agg_mse, (1.0 - rho) * mem.agg_err_ewma + rho * agg_mse)

    updated = TitansHopeMemoryState(
        blocks=tuple(new_blocks),
        momentum=tuple(new_mom),
        grad_accum=tuple(new_acc),
        block_err_ewma=new_block_err,
        agg_err_ewma=new_agg_err,
        step_count=next_step,
    )
    out = jax.tree_util.tree_map(
        lambda a, b: jnp.where(do_upd, a, b) if eqx.is_array(a) else a, updated, mem
    )
    return out, agg_mse
