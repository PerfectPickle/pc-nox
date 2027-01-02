r"""pbn/continual.py

PBN-native lifelong continual-learning mechanisms preserving strict cross-level
gradient locality and single-pass $B=1, T=1$ online operation:

1. **Slow-EMA Semantic Anchor & Online Synaptic Importance (`PbnContinualAnchorState`):**
   Combines a slow-EMA semantic twin $\theta^{\text{slow}}$ (Sarfraz et al.,
   AAAI 2023) with online diagonal Fisher / squared-gradient synaptic importance
   $\Omega_i$ into an unconditionally stable closed-form proximal anchor step:
   $$\theta_i \leftarrow \theta_i^{\text{new}} - \frac{\lambda\,\tilde{\Omega}_i}{1 + \lambda\,\tilde{\Omega}_i}
     \big(\theta_i^{\text{new}} - \theta_i^{\text{slow}}\big),$$
   paired with per-level stability crystallisation so early sensory encoders
   stabilise their coordinate system while top-level context stays plastic.

2. **Closed-Loop CLS Replay into Tier-1 PBN (`PbnReplayBufferState`):**
   Pure-JAX fixed-capacity reservoir/novelty buffer storing compact transitions
   (sensory keyframes AND/OR ultra-compact top-level latent keyframes
   `(z_top_prev, z_top_curr, u_prev, intero_curr)`). Supports:
     * **Direct Local Keyframe Replay (`pbn_replay_consolidation_step`):**
       Rehearses stored `(x_prev, x_curr, u_prev, intero_curr)` transitions
       strictly locally inside Tier-1 PBN on low-surprise / periodic ticks.
     * **Top-Down Generative Replay (`pbn_generative_replay_step`):**
       Decodes compact stored top-level latent pairs through the slow-EMA
       semantic anchor's top-down decoders (`decode_from_latents`) to generate
       synthetic sensory transitions, rehearsing Tier-1 without storing full
       high-resolution image frames (Nalagatla & Grandhe, 2025).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray, PyTree

from .model import PredictiveBrainNetwork


# --------------------------------------------------------------------------- #
# 1. Slow-EMA Semantic Anchor + Online Diagonal Synaptic Importance
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PbnContinualAnchorConfig:
    """Configuration for Tier-1 PBN continual weight protection & crystallisation.

    Attributes:
        ema_decay: Decay rate for slow semantic parameter anchor $\\theta^{\\text{slow}}$.
        importance_decay: EWMA decay for online squared-gradient importance $\\Omega_i$.
        anchor_strength: Proximal restoring gain $\\lambda \\ge 0$ pulling fast weights
            toward $\\theta^{\\text{slow}}$ weighted by normalised $\\tilde{\\Omega}_i$.
        crystallise_lower_levels: If True, gently scales down update step size on
            lower sensory levels relative to the top level (`lower_level_min_scale`
            to `1.0`) once warmed up, reducing representational drift for downstream
            memories while keeping top-level context plastic.
        lower_level_min_scale: Minimum relative plasticity scale for level 0 when
            `crystallise_lower_levels=True`.
        warmup_steps: Number of steps before anchor pulling activates (so initial
            learning from random init is uninhibited).
        visual_warmup_steps: Minimum warmup steps automatically applied when the
            PBN input is 3-D visual `(C, H, W)` so conv encoders/decoders are not
            prematurely crystallised while still learning basic spatial features.
            Set `0` to use `warmup_steps` verbatim on visual streams too.
        crystallise_ramp_steps: Number of steps after warmup over which lower-level
            plasticity smoothly ramps from `1.0` down to `lower_level_min_scale`
            (avoids a harsh step-function freeze).
    """

    ema_decay: float = 0.992
    importance_decay: float = 0.98
    anchor_strength: float = 0.08
    crystallise_lower_levels: bool = True
    lower_level_min_scale: float = 0.35
    warmup_steps: int = 20
    visual_warmup_steps: int = 120
    crystallise_ramp_steps: int = 60

    def __post_init__(self):
        if not (0.5 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0.5, 1.0), got {self.ema_decay}")
        if not (0.5 <= self.importance_decay < 1.0):
            raise ValueError(f"importance_decay must be in [0.5, 1.0), got {self.importance_decay}")
        if self.anchor_strength < 0.0:
            raise ValueError(f"anchor_strength must be >= 0, got {self.anchor_strength}")
        if not (0.0 < self.lower_level_min_scale <= 1.0):
            raise ValueError(f"lower_level_min_scale must be in (0, 1], got {self.lower_level_min_scale}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")


class PbnContinualAnchorState(eqx.Module):
    """Pure-JAX PyTree holding PBN slow semantic anchor weights and synaptic importance."""

    slow_params: PyTree
    importance: PyTree
    steps: Array  # () int32


def init_pbn_continual_anchor(model: PredictiveBrainNetwork) -> PbnContinualAnchorState:
    """Initialise a `PbnContinualAnchorState` cloned from `model`'s array parameters."""
    params = eqx.filter(model, eqx.is_inexact_array)
    zero_imp = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a), params)
    return PbnContinualAnchorState(
        slow_params=params,
        importance=zero_imp,
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def build_slow_anchor_model(
    model: PredictiveBrainNetwork,
    anchor: PbnContinualAnchorState,
) -> PredictiveBrainNetwork:
    """Recombine `anchor.slow_params` with `model`'s static structure for drift-free decoding."""
    _, static = eqx.partition(model, eqx.is_inexact_array)
    return eqx.combine(anchor.slow_params, static)


def apply_pbn_continual_anchor(
    model_cand: PredictiveBrainNetwork,
    model_old: PredictiveBrainNetwork,
    anchor: PbnContinualAnchorState,
    config: PbnContinualAnchorConfig = PbnContinualAnchorConfig(),
    *,
    has_update: Union[bool, Array] = True,
) -> Tuple[PredictiveBrainNetwork, PbnContinualAnchorState]:
    r"""Apply unconditionally stable proximal EWC/slow-EMA consolidation + optional
    lower-level crystallisation to a candidate updated Tier-1 `PredictiveBrainNetwork`.

    Estimates online synaptic importance from the realised parameter displacement
    $\Delta \theta_i^2 = (\theta_i^{\text{cand}} - \theta_i^{\text{old}})^2$
    (zero extra backward pass!) and pulls important parameters gently toward
    `anchor.slow_params`:
        $$\theta_i^{\text{next}} = \theta_i^{\text{eff}} - \frac{\lambda \tilde{\Omega}_i}{1 + \lambda \tilde{\Omega}_i}
          (\theta_i^{\text{eff}} - \theta_i^{\text{slow}}).$$
    """
    active = jnp.asarray(has_update, dtype=jnp.bool_)
    is_visual = len(model_old.config.input_shape) == 3
    eff_warmup = max(int(config.warmup_steps), int(config.visual_warmup_steps)) if (is_visual and config.visual_warmup_steps > 0) else int(config.warmup_steps)
    warmed = active & (anchor.steps >= jnp.asarray(eff_warmup, dtype=jnp.int32))
    ramp_den = max(1, int(config.crystallise_ramp_steps))
    ramp_frac = jnp.clip(
        (anchor.steps - jnp.asarray(eff_warmup, dtype=jnp.int32)).astype(jnp.float32) / float(ramp_den),
        0.0,
        1.0,
    )
    lam = jnp.asarray(float(config.anchor_strength), dtype=jnp.float32)
    ema_d = jnp.asarray(float(config.ema_decay), dtype=jnp.float32)
    imp_d = jnp.asarray(float(config.importance_decay), dtype=jnp.float32)

    params_new, static = eqx.partition(model_cand, eqx.is_inexact_array)
    params_old = eqx.filter(model_old, eqx.is_inexact_array)

    # Optional smooth depth-graded lower-level crystallisation once warmed up
    n_levels = model_old.config.n_levels
    if config.crystallise_lower_levels and n_levels > 1:
        def _level_scale_for_path(path) -> float:
            for i, k in enumerate(path):
                if isinstance(k, jax.tree_util.GetAttrKey) and k.name == "levels":
                    if i + 1 < len(path) and isinstance(path[i + 1], jax.tree_util.SequenceKey):
                        lvl_idx = int(path[i + 1].idx)
                        frac = float(lvl_idx) / float(max(n_levels - 1, 1))
                        return float(config.lower_level_min_scale + (1.0 - config.lower_level_min_scale) * frac)
            return 1.0

        def _scale_step(path, p_new, p_old):
            target_sc = jnp.asarray(_level_scale_for_path(path), dtype=p_new.dtype)
            smooth_sc = jnp.asarray(1.0, dtype=p_new.dtype) - ramp_frac.astype(p_new.dtype) * (
                jnp.asarray(1.0, dtype=p_new.dtype) - target_sc
            )
            sc = jnp.where(warmed, smooth_sc, jnp.asarray(1.0, dtype=p_new.dtype))
            return p_old + sc * (p_new - p_old)

        params_eff = jax.tree_util.tree_map_with_path(_scale_step, params_new, params_old)
    else:
        params_eff = params_new

    # Online importance update from squared step delta (normalised per tensor so scale is invariant)
    def _upd_imp(imp_old, p_eff, p_old):
        sq = (p_eff - p_old) ** 2
        upd = imp_d * imp_old + (1.0 - imp_d) * sq
        return jnp.where(active, upd, imp_old)

    imp_next = jax.tree_util.tree_map(_upd_imp, anchor.importance, params_eff, params_old)

    # Unconditionally stable proximal anchor pull: pull_frac = (lam * omega_norm) / (1 + lam * omega_norm)
    def _pull(p_eff, p_slow, imp):
        mean_imp = jnp.mean(imp) + jnp.asarray(1e-12, dtype=p_eff.dtype)
        omega_norm = imp / mean_imp
        pull_frac = (lam * omega_norm) / (1.0 + lam * omega_norm)
        pulled = p_eff - pull_frac * (p_eff - p_slow)
        return jnp.where(warmed, pulled, p_eff)

    params_protected = jax.tree_util.tree_map(_pull, params_eff, anchor.slow_params, imp_next)

    def _upd_slow(p_slow, p_prot):
        # Fast warmup sync during first `warmup_steps`, then smooth slow-EMA consolidation
        eff_decay = jnp.where(warmed, ema_d, jnp.asarray(0.5, dtype=p_slow.dtype))
        upd = eff_decay * p_slow + (1.0 - eff_decay) * p_prot
        return jnp.where(active, upd, p_slow)

    slow_next = jax.tree_util.tree_map(_upd_slow, anchor.slow_params, params_protected)
    steps_next = anchor.steps + active.astype(jnp.int32)

    model_next = eqx.combine(params_protected, static)
    anchor_next = PbnContinualAnchorState(
        slow_params=slow_next,
        importance=imp_next,
        steps=steps_next,
    )
    return model_next, anchor_next


# --------------------------------------------------------------------------- #
# 2. Closed-Loop CLS Keyframe & Top-Down Generative Replay into Tier-1 PBN
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PbnReplayConfig:
    """Configuration for PBN closed-loop CLS keyframe & generative replay.

    Attributes:
        capacity: Maximum stored replay transitions.
        mode: `"generative_latent"` (stores only compact top-level latent pairs
            `(z_top_prev, z_top_curr)` and synthesises sensory frames via the
            slow-EMA anchor's top-down decoders!) or `"keyframe"` (stores raw
            `(x_prev, x_curr)` sensory transitions directly).
        replay_every: Period (in online ticks) between interleaved replay steps.
        replay_batch_size: Number of replayed transitions averaged per replay tick.
        replay_lr_scale: Step-size multiplier on replay updates relative to live updates.
        min_buffer_fill: Minimum valid entries required before replay activates.
        novelty_write_z: Surprise z-score bonus threshold for priority admission.
    """

    capacity: int = 128
    mode: str = "generative_latent"
    replay_every: int = 8
    replay_batch_size: int = 2
    replay_lr_scale: float = 0.5
    min_buffer_fill: int = 8
    novelty_write_z: float = 0.5

    def __post_init__(self):
        if self.capacity < 2:
            raise ValueError(f"capacity must be >= 2, got {self.capacity}")
        if self.mode not in ("generative_latent", "keyframe"):
            raise ValueError(f"mode must be 'generative_latent' or 'keyframe', got {self.mode!r}")
        if self.replay_every < 0:
            raise ValueError(f"replay_every must be >= 0, got {self.replay_every}")
        if self.replay_batch_size < 1:
            raise ValueError(f"replay_batch_size must be >= 1, got {self.replay_batch_size}")
        if not (0.0 < self.replay_lr_scale <= 2.0):
            raise ValueError(f"replay_lr_scale must be in (0, 2], got {self.replay_lr_scale}")


class PbnReplayBufferState(eqx.Module):
    """Fixed-capacity pure-JAX reservoir buffer for Tier-1 PBN CLS replay."""

    prev_items: Array     # (C, *item_shape) — top latent z_top or raw x depending on mode
    curr_items: Array     # (C, *item_shape)
    controls: Array       # (C, max(action_dim, 1))
    interos: Array        # (C, max(intero_dim, 1))
    priorities: Array     # (C,) non-negative surprise priority
    valid: Array          # (C,) bool
    total_seen: Array     # () int32 (for unbiased Vitter reservoir sampling)
    action_dim: int = eqx.field(static=True)
    intero_dim: int = eqx.field(static=True)
    mode: str = eqx.field(static=True)


def init_pbn_replay_buffer(
    model: PredictiveBrainNetwork,
    config: PbnReplayConfig = PbnReplayConfig(),
    *,
    dtype=jnp.float32,
) -> PbnReplayBufferState:
    """Allocate an empty `PbnReplayBufferState` matched to `model`."""
    cap = int(config.capacity)
    item_shape = model.config.top_shape if config.mode == "generative_latent" else model.config.input_shape
    act_d = int(model.config.action_dim)
    int_d = int(model.config.intero_dim)
    return PbnReplayBufferState(
        prev_items=jnp.zeros((cap, *item_shape), dtype=dtype),
        curr_items=jnp.zeros((cap, *item_shape), dtype=dtype),
        controls=jnp.zeros((cap, max(act_d, 1)), dtype=dtype),
        interos=jnp.zeros((cap, max(int_d, 1)), dtype=dtype),
        priorities=jnp.zeros((cap,), dtype=dtype),
        valid=jnp.zeros((cap,), dtype=jnp.bool_),
        total_seen=jnp.asarray(0, dtype=jnp.int32),
        action_dim=act_d,
        intero_dim=int_d,
        mode=config.mode,
    )


def write_pbn_replay_buffer(
    buf: PbnReplayBufferState,
    prev_item: Array,
    curr_item: Array,
    *,
    control: Optional[Array] = None,
    intero: Optional[Array] = None,
    priority: Array = jnp.asarray(1.0, dtype=jnp.float32),
    should_write: Union[bool, Array] = True,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnReplayBufferState:
    """Write a transition using unbiased reservoir sampling (preserving past regimes lifelong!)."""
    cap = buf.prev_items.shape[0]
    gate = jnp.asarray(should_write, dtype=jnp.bool_)
    seen_next = buf.total_seen + gate.astype(jnp.int32)

    filling = buf.total_seen < jnp.asarray(cap, dtype=jnp.int32)
    rand_idx = jr.randint(key, (), 0, jnp.maximum(seen_next, jnp.asarray(1, dtype=jnp.int32)), dtype=jnp.int32)
    admit = gate & (filling | (rand_idx < jnp.asarray(cap, dtype=jnp.int32)))
    slot = jnp.where(filling, buf.total_seen, jnp.minimum(rand_idx, jnp.asarray(cap - 1, dtype=jnp.int32)))

    ctrl_vec = jnp.zeros((max(buf.action_dim, 1),), dtype=buf.controls.dtype)
    if buf.action_dim > 0 and control is not None:
        ctrl_vec = jnp.reshape(jnp.asarray(control, dtype=buf.controls.dtype), (buf.action_dim,))
    int_vec = jnp.zeros((max(buf.intero_dim, 1),), dtype=buf.interos.dtype)
    if buf.intero_dim > 0 and intero is not None:
        int_vec = jnp.reshape(jnp.asarray(intero, dtype=buf.interos.dtype), (buf.intero_dim,))
    prio = jnp.maximum(jnp.asarray(priority, dtype=buf.priorities.dtype), jnp.asarray(1e-3, dtype=buf.priorities.dtype))

    prev_sg = jax.lax.stop_gradient(jnp.asarray(prev_item, dtype=buf.prev_items.dtype))
    curr_sg = jax.lax.stop_gradient(jnp.asarray(curr_item, dtype=buf.curr_items.dtype))

    return PbnReplayBufferState(
        prev_items=jnp.where(admit, buf.prev_items.at[slot].set(prev_sg), buf.prev_items),
        curr_items=jnp.where(admit, buf.curr_items.at[slot].set(curr_sg), buf.curr_items),
        controls=jnp.where(admit, buf.controls.at[slot].set(jax.lax.stop_gradient(ctrl_vec)), buf.controls),
        interos=jnp.where(admit, buf.interos.at[slot].set(jax.lax.stop_gradient(int_vec)), buf.interos),
        priorities=jnp.where(admit, buf.priorities.at[slot].set(prio), buf.priorities),
        valid=jnp.where(admit, buf.valid.at[slot].set(True), buf.valid),
        total_seen=seen_next,
        action_dim=buf.action_dim,
        intero_dim=buf.intero_dim,
        mode=buf.mode,
    )


def pbn_replay_consolidation_step(
    model: PredictiveBrainNetwork,
    opt_state: Any,
    buf: PbnReplayBufferState,
    param_optim: optax.GradientTransformation,
    config: PbnReplayConfig = PbnReplayConfig(),
    *,
    anchor: Optional[PbnContinualAnchorState] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[PredictiveBrainNetwork, Any, Array]:
    r"""Execute one strictly local-gradient CLS replay consolidation step into Tier-1 PBN.

    * In `"keyframe"` mode: rehearses stored `(x_prev, x_curr, u_prev, intero_curr)`
      pairs directly through `model`.
    * In `"generative_latent"` mode: decodes stored compact top-level latent pairs
      `(z_top_prev, z_top_curr)` through the slow semantic anchor (if supplied,
      else detached `model`) via `decode_from_latents` to synthesise sensory
      transitions `(x_prev_gen, x_curr_gen)` and rehearses Tier-1 locally!

    Preserves 100% cross-level gradient locality and never mutates online SIGReg
    statistics during replay (`inference` target + detached generator).
    """
    n_valid = jnp.sum(buf.valid.astype(jnp.int32))
    ready = n_valid >= jnp.asarray(config.min_buffer_fill, dtype=jnp.int32)
    bs = int(config.replay_batch_size)

    k_samp, k_fwd = jr.split(key, 2)
    # Priority-weighted sampling over valid slots
    logits = jnp.where(buf.valid, jnp.log(jnp.maximum(buf.priorities, 1e-4)), -1e9)
    idxs = jr.categorical(k_samp, logits, shape=(bs,))

    prev_sel = buf.prev_items[idxs]
    curr_sel = buf.curr_items[idxs]
    ctrl_sel = buf.controls[idxs]
    int_sel = buf.interos[idxs]

    if buf.mode == "generative_latent":
        gen_model = build_slow_anchor_model(model, anchor) if anchor is not None else model
        n_lvl = model.config.n_levels

        def _decode_top(z_top):
            lat_tuple = (None,) * (n_lvl - 1) + (z_top,)
            return jax.lax.stop_gradient(gen_model.decode_from_latents(lat_tuple))

        x_prev_batch = jax.vmap(_decode_top)(prev_sel)
        x_curr_batch = jax.vmap(_decode_top)(curr_sel)
    else:
        x_prev_batch = jax.lax.stop_gradient(prev_sel)
        x_curr_batch = jax.lax.stop_gradient(curr_sel)

    state0 = model.init_state()
    has_act = model.config.action_dim > 0
    has_int = model.config.intero_dim > 0
    step_keys = jr.split(k_fwd, bs)

    def replay_loss_fn(m: PredictiveBrainNetwork) -> Array:
        def single_pair(xp, xc, u_row, i_row, sk):
            u_in = u_row if has_act else None
            i_tgt = i_row if has_int else None
            st_mid, out_prev = m.step(xp, state0, control_input=u_in, key=sk, inference=False)
            _, out_curr = m.step(
                xc, st_mid, control_input=None, inference=True, compute_online_reg=False
            )
            comb = out_curr._replace(
                encoder_outputs=out_prev.encoder_outputs,
                memory_outputs=out_prev.memory_outputs,
                td_inputs=out_prev.td_inputs,
                posteriors=out_prev.posteriors,
                online_reg_losses=out_prev.online_reg_losses,
                memory_aux_losses=out_prev.memory_aux_losses,
                intero_pred=out_prev.intero_pred,
            )
            loss_i, _ = m.compute_losses(comb, score_initial_step=True, intero_target=i_tgt)
            return loss_i

        losses = jax.vmap(single_pair)(x_prev_batch, x_curr_batch, ctrl_sel, int_sel, step_keys)
        return jnp.mean(losses)

    loss_val, grads = eqx.filter_value_and_grad(replay_loss_fn)(model)
    lr_sc = jnp.asarray(float(config.replay_lr_scale), dtype=jnp.float32)
    scaled_grads = jax.tree_util.tree_map(
        lambda g: (lr_sc * g) if eqx.is_inexact_array(g) else g,
        grads,
    )
    params = eqx.filter(model, eqx.is_array)
    updates, opt_state_cand = param_optim.update(scaled_grads, opt_state, params)
    model_cand = eqx.apply_updates(model, updates).postprocess_params()

    model_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(ready, a, b) if eqx.is_array(a) else a,
        model_cand,
        model,
    )
    opt_state_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(ready, a, b) if eqx.is_array(a) else a,
        opt_state_cand,
        opt_state,
    )
    return model_next, opt_state_next, jnp.where(ready, loss_val, jnp.asarray(0.0, dtype=jnp.float32))
