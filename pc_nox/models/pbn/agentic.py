r"""pbn/agentic.py

Multi-Horizon Continual Forecasting, Action-Conditioned MC-Dropout Imagination,
Active Inference Expected Free Energy (EFE), and Continual Bayesian Control
for `PredictiveBrainNetwork` (PBN).

Composes directly with PBN's Online SIGReg isotropic latents, `dpc_cgc`
action-modulated memory, learned `PrecisionHead` heteroscedastic variance,
interoceptive readout, Gal & Ghahramani MC dropout, and `pc_nox`'s 3-tier
memory hierarchy (`PbnMemoryHierarchyState`):

1. **Zero-Leakage Multi-Horizon Continual Forecasting (`PbnMultiHorizonState`):**
   Pure-JAX ring buffer + conjugate Normal–Gamma Bayesian Random-Feature heads
   (`BayesianLinearHeadState` + `log_dt_embedding`) operating on PBN's isotropic
   SIGReg latents. Delivers calibrated multi-horizon forecasts + exact aleatoric/
   epistemic uncertainty with exact online RLS updates and zero forgetting.
2. **Action-Conditioned MC-Dropout Imagination (`rollout_pbn_imagination`):**
   Parallel $K$-particle open-loop rollouts (`jax.vmap`) feeding PBN's own
   sensory predictions and candidate action sequences forward (with optional
   Tier-2/Tier-3 memory assist), capturing both MC-dropout epistemic variance
   and learned heteroscedastic aleatoric precision.
3. **Expected Free Energy (`compute_pbn_efe`) & Active Inference Planners:**
   Exact decomposition:
   $$G(\pi) = \sum_{h=0}^{H-1} \gamma^h \Big[
     w_{\text{risk}} \operatorname{Risk}_h(\pi)
     + w_{\text{amb}} \operatorname{Ambiguity}_h(\pi)
     - w_{\text{mc}} \operatorname{IG}_{\text{MC}, h}(\pi)
     - w_{\text{param}} \operatorname{IG}_{\text{param}, h}(\pi)
   \Big] + G_{\text{term}}(z_H)$$
   powering both `plan_pbn_discrete_efe` (exact enumeration + warm-started
   `DiscreteCEMState`) and `plan_pbn_continuous_efe` (bounded pure-JAX CEM).
4. **Zero-Rollout Online Bayesian Action Controller (`PbnBayesianActionController`):**
   Action-conditioned multi-horizon conjugate Bayesian head bank directly on
   PBN's isotropic latents for ultra-fast $\mathcal{O}(A \cdot |\mathcal{H}|)$
   Active Inference control that resists catastrophic forgetting and seeks
   epistemic novelty (escaping the Dark Room).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, PRNGKeyArray

from pc_nox.memory.product_key import query_product_key_memory
from pc_nox.memory.titans_hope import query_titans_hope_memory
from pc_nox.memory.whitened_sequence import (
    PrecomputedWhitenedQuery,
    precompute_whitened_query,
    query_whitened_sequence_memory,
    query_whitened_sequence_memory_precomputed,
)
from pc_nox.models.graph.bayesian_heads import (
    BayesianHeadConfig,
    BayesianLinearHeadState,
    BayesianPrediction,
    init_bayesian_linear_head,
    predict_bayesian_linear_head,
    update_bayesian_linear_head,
)
from pc_nox.models.graph.multihorizon import (
    auto_bayesian_head_config,
    auto_rf_dim,
    log_dt_embed_dim,
    log_dt_embedding,
    log_spaced_horizons,
    pool_spatial_target,
)
from pc_nox.models.graph.policy import (
    DiscreteCEMState,
    enumerate_discrete_sequences,
    init_discrete_cem_state,
    sequences_to_control,
    shift_discrete_cem_state,
)

from .memory_hierarchy import (
    PbnMemoryHierarchyConfig,
    PbnMemoryHierarchyState,
    build_pbn_memory_key,
    default_pbn_latent_levels,
    pack_pbn_context,
    pack_pbn_memory_state,
    pbn_context_dim,
    unpack_pbn_context,
)
from .model import PredictiveBrainNetwork
from .state import PbnState, PbnStepOutputs

_HI = jax.lax.Precision.HIGHEST
_TWO_PI_E = 2.0 * math.pi * math.e


def extract_pbn_belief(
    obs: Array,
    y_hat_after: Array,
    y_hat_prior: Array,
    intero: Optional[Array] = None,
    pbn_latent: Optional[Array] = None,
    *,
    rgb_pool_shape: Tuple[int, int] = (14, 14),
    err_pool_shape: Tuple[int, int] = (7, 7),
    latent_scale: float = 0.5,
) -> Array:
    r"""Extract a rich, drift-resistant canonical + multi-timescale PBN belief vector.

    Designed for online continual Active Inference policies & critics on top of
    `PredictiveBrainNetwork`:
      * **3-D `(C, H, W)` visual observations:** Concatenates:
          1. Color-preserving pooled observation / top-down frame at `rgb_pool_shape`
             (retaining full RGB chromatic contrast — e.g. road vs. grass vs. curbs),
          2. Pooled luminance 1-step temporal prediction error $o_t - \hat{o}_{t|t-1}$
             (optical flow / velocity / surprise) at `err_pool_shape`,
          3. Optional homeostatic `intero` vector,
          4. Optional RMS-normalised PBN Online-SIGReg multi-timescale latent
             `pbn_latent` (scaled by `latent_scale` for drift-free temporal context).
      * **1-D `(D,)` observations:** Concatenates `[obs, obs - y_hat_prior, intero, rms(pbn_latent)]`.
    """
    obs_a = jnp.asarray(obs, dtype=jnp.float32)
    prior_a = jnp.asarray(y_hat_prior, dtype=jnp.float32)
    err_a = obs_a - prior_a

    if obs_a.ndim == 3:
        rgb_part = pool_spatial_target(obs_a, rgb_pool_shape).reshape(-1)
        if err_a.shape[0] == 3:
            gw = jnp.asarray([0.299, 0.587, 0.114], dtype=jnp.float32)
            err_lum = jnp.tensordot(gw, err_a, axes=([0], [0]))[None, :, :]
        else:
            err_lum = jnp.mean(err_a, axis=0, keepdims=True)
        err_part = pool_spatial_target(err_lum, err_pool_shape).reshape(-1)
    else:
        rgb_part = obs_a.reshape(-1)
        err_part = err_a.reshape(-1)

    parts = [rgb_part, err_part]
    if intero is not None:
        parts.append(jnp.asarray(intero, dtype=jnp.float32).reshape(-1))
    if pbn_latent is not None:
        z = jnp.asarray(pbn_latent, dtype=jnp.float32).reshape(-1)
        z_rms = jnp.sqrt(jnp.mean(z * z) + jnp.asarray(1e-4, dtype=jnp.float32))
        parts.append(float(latent_scale) * (z / z_rms))
    return jnp.concatenate(parts, axis=0)


# --------------------------------------------------------------------------- #
# 1. Zero-Leakage Multi-Horizon Continual Forecasting
# --------------------------------------------------------------------------- #

class PbnHorizonBuffer(eqx.Module):
    """Pure-JAX fixed-capacity circular buffer of PBN latent vectors, actions, and episode IDs."""

    latents: Array      # (cap, z_dim)
    controls: Array     # (cap, max(action_dim, 1))
    episode_ids: Array  # (cap,) int32
    write_idx: Array    # () int32
    count: Array        # () int32
    capacity: int = eqx.field(static=True)
    max_horizon: int = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)


class PbnMultiHorizonState(eqx.Module):
    """Continual Bayesian Random-Feature multi-horizon forecaster for PBN."""

    buffer: PbnHorizonBuffer
    rf_weight: Array                        # (rf_dim, in_dim) frozen random projection
    rf_bias: Array                          # (rf_dim,) frozen random phase/bias
    bayes_heads: Tuple[BayesianLinearHeadState, ...]
    horizons: Tuple[int, ...] = eqx.field(static=True)
    latent_levels: Tuple[int, ...] = eqx.field(static=True)
    target_shape: Tuple[int, ...] = eqx.field(static=True)
    max_horizon: int = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    n_freqs: int = eqx.field(static=True)
    rf_dim: int = eqx.field(static=True)
    head_config: BayesianHeadConfig = eqx.field(static=True)
    hier_config: PbnMemoryHierarchyConfig = eqx.field(static=True)


class PbnHorizonForecast(NamedTuple):
    """Calibrated prediction returned for a single horizon $h$."""

    mean: Array                # (*target_shape)
    aleatoric_var: Array       # (*target_shape)
    epistemic_var: Array       # (*target_shape)
    total_var: Array           # (*target_shape)
    param_ig: Array            # () scalar Bayesian parameter info gain
    expected_ambiguity: Array  # () scalar Gaussian expected ambiguity


def init_pbn_multihorizon(
    model: PredictiveBrainNetwork,
    *,
    horizons: Optional[Sequence[int]] = None,
    max_horizon: int = 16,
    n_horizons: int = 4,
    target_shape: Optional[Tuple[int, ...]] = None,
    latent_levels: Optional[Sequence[int]] = None,
    rf_dim: Optional[int] = None,
    n_freqs: int = 4,
    forgetting: float = 1.0,
    cov_mode: Optional[str] = None,
    cov_rank: Optional[int] = None,
    head_config: Optional[BayesianHeadConfig] = None,
    hier_config: PbnMemoryHierarchyConfig = PbnMemoryHierarchyConfig(),
    key: PRNGKeyArray = jr.PRNGKey(0),
    dtype=jnp.float32,
) -> PbnMultiHorizonState:
    """Initialise a continual Bayesian multi-horizon forecaster on PBN latents.

    Analytically derives `horizons` (`log_spaced_horizons`), `rf_dim` (`auto_rf_dim`),
    and conjugate covariance mode (`auto_bayesian_head_config`) when omitted.
    """
    hs = (
        tuple(int(h) for h in log_spaced_horizons(int(max_horizon), int(n_horizons)))
        if horizons is None
        else tuple(sorted({int(h) for h in horizons}))
    )
    if not hs or hs[0] < 1:
        raise ValueError(f"horizons must be positive ints, got {hs}")
    h_max = max(int(max_horizon), hs[-1])
    levels = default_pbn_latent_levels(model) if latent_levels is None else tuple(int(i) for i in latent_levels)
    z_dim = pbn_context_dim(model, levels, hier_config)
    act_dim = int(model.config.action_dim)
    t_shape = model.config.input_shape if target_shape is None else (
        (target_shape,) if isinstance(target_shape, int) else tuple(int(d) for d in target_shape)
    )
    out_dim = int(math.prod(t_shape))

    in_dim = z_dim + log_dt_embed_dim(n_freqs) + act_dim
    eff_rf = auto_rf_dim(in_dim) if rf_dim is None else int(rf_dim)
    if head_config is None:
        base_hcfg = auto_bayesian_head_config(eff_rf)
        eff_cov_mode = base_hcfg.cov_mode if (cov_mode is None or str(cov_mode) == "auto") else str(cov_mode)
        eff_cov_rank = base_hcfg.rank if cov_rank is None else int(cov_rank)
        eff_hcfg = BayesianHeadConfig(
            cov_mode=eff_cov_mode,
            rank=eff_cov_rank,
            prior_precision=base_hcfg.prior_precision,
            bias_prior_precision=base_hcfg.bias_prior_precision,
            alpha0=base_hcfg.alpha0,
            beta0=base_hcfg.beta0,
            forgetting=float(forgetting),
            use_bias=base_hcfg.use_bias,
        )
    else:
        eff_hcfg = head_config

    kw, kb = jr.split(key)
    w_rf = jr.normal(kw, (eff_rf, in_dim), dtype=dtype) / math.sqrt(max(in_dim, 1))
    b_rf = jr.uniform(kb, (eff_rf,), minval=-0.5, maxval=0.5, dtype=dtype)

    heads = []
    resolved_cfg = eff_hcfg
    for _ in hs:
        b_state, resolved_cfg = init_bayesian_linear_head(eff_rf, out_dim, eff_hcfg, dtype=dtype)
        heads.append(b_state)

    cap = h_max + 1
    buf = PbnHorizonBuffer(
        latents=jnp.zeros((cap, z_dim), dtype=dtype),
        controls=jnp.zeros((cap, max(act_dim, 1)), dtype=dtype),
        episode_ids=jnp.full((cap,), -1, dtype=jnp.int32),
        write_idx=jnp.asarray(0, dtype=jnp.int32),
        count=jnp.asarray(0, dtype=jnp.int32),
        capacity=cap,
        max_horizon=h_max,
        action_dim=act_dim,
    )
    return PbnMultiHorizonState(
        buffer=buf,
        rf_weight=w_rf,
        rf_bias=b_rf,
        bayes_heads=tuple(heads),
        horizons=hs,
        latent_levels=levels,
        target_shape=t_shape,
        max_horizon=h_max,
        action_dim=act_dim,
        n_freqs=int(n_freqs),
        rf_dim=eff_rf,
        head_config=resolved_cfg,
        hier_config=hier_config,
    )


def _pbn_mh_feature(
    mh: PbnMultiHorizonState,
    z_vec: Array,
    dt: int,
    action_summary: Optional[Array] = None,
) -> Array:
    emb = log_dt_embedding(jnp.asarray(dt, dtype=z_vec.dtype), mh.max_horizon, mh.n_freqs, dtype=z_vec.dtype)
    if mh.action_dim > 0:
        u = (
            jnp.zeros((mh.action_dim,), dtype=z_vec.dtype)
            if action_summary is None
            else jnp.reshape(jnp.asarray(action_summary, dtype=z_vec.dtype), (mh.action_dim,))
        )
        x = jnp.concatenate([z_vec, emb, u], axis=0)
    else:
        x = jnp.concatenate([z_vec, emb], axis=0)
    return jnp.tanh(jnp.matmul(mh.rf_weight, x, precision=_HI) + mh.rf_bias)


def predict_pbn_multihorizon(
    mh: PbnMultiHorizonState,
    z_curr: Array,
    *,
    action_summaries: Optional[Mapping[int, Array]] = None,
) -> Dict[int, PbnHorizonForecast]:
    """Predict calibrated multi-horizon forecasts for every horizon $h \\in \\mathcal{H}$."""
    phis = jnp.stack(
        [
            _pbn_mh_feature(
                mh,
                z_curr,
                h,
                None if action_summaries is None else action_summaries.get(h, None),
            )
            for h in mh.horizons
        ],
        axis=0,
    )
    heads_stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *mh.bayes_heads)
    bps = jax.vmap(lambda hd, ph: predict_bayesian_linear_head(hd, ph, mh.head_config))(
        heads_stacked, phis
    )
    out: Dict[int, PbnHorizonForecast] = {}
    for idx, h in enumerate(mh.horizons):
        out[h] = PbnHorizonForecast(
            mean=jnp.reshape(bps.mean[idx], mh.target_shape),
            aleatoric_var=jnp.reshape(bps.aleatoric_var[idx], mh.target_shape),
            epistemic_var=jnp.reshape(bps.epistemic_var[idx], mh.target_shape),
            total_var=jnp.reshape(bps.total_var[idx], mh.target_shape),
            param_ig=bps.param_ig[idx],
            expected_ambiguity=bps.expected_ambiguity[idx],
        )
    return out


def update_pbn_multihorizon(
    mh: PbnMultiHorizonState,
    z_curr: Array,
    target_curr: Array,
    *,
    control_input: Optional[Array] = None,
    episode_id: Array = jnp.asarray(0, dtype=jnp.int32),
    control_timing: str = "prev_step",
) -> PbnMultiHorizonState:
    """Zero-leakage online delayed update: updates each horizon $h$ head on its
    buffered lag-$h$ anchor (only if from the same `episode_id`), then pushes `z_curr`.

    Args:
        mh: Current `PbnMultiHorizonState`.
        z_curr: Current packed PBN latent $z_t$.
        target_curr: Current target observation/interoception/latent $y_t$.
        control_input: Optional action vector arriving at step $t$.
        episode_id: Current episode identifier (updates are gated to same episode).
        control_timing: Action alignment convention:
            * ``"prev_step"`` (default): ``control_input`` at step $t$ is $u_t$
              taken at $z_t$, so the actions driving $z_{t-h} \\to z_t$ are stored
              at buffer slots ``[t-h, ..., t-1]``.
            * ``"transition"`` (standard RL / Active Inference loop):
              ``control_input`` at step $t$ is $u_{t-1}$ that just caused
              $z_{t-1} \\to z_t$, so the actions driving $z_{t-h} \\to z_t$ are
              stored at ``[t-h+1, ..., t-1]`` plus the current ``control_input``
              at slot ``t``.
    """
    if control_timing not in ("prev_step", "transition"):
        raise ValueError(
            f"control_timing must be 'prev_step' or 'transition', got {control_timing!r}"
        )
    buf = mh.buffer
    cap = buf.capacity
    ep = jnp.asarray(episode_id, dtype=jnp.int32)
    y_flat = jnp.reshape(jnp.asarray(target_curr, dtype=z_curr.dtype), (-1,))

    w_idx = buf.write_idx
    ctrl_pad = jnp.zeros((max(mh.action_dim, 1),), dtype=z_curr.dtype)
    if mh.action_dim > 0 and control_input is not None:
        ctrl_pad = jnp.reshape(jnp.asarray(control_input, dtype=z_curr.dtype), (mh.action_dim,))
    controls_next = buf.controls.at[w_idx].set(jax.lax.stop_gradient(ctrl_pad))

    phi_list = []
    valid_list = []
    for h in mh.horizons:
        # Anchor stored h steps ago sits at (write_idx - h) % cap
        anc_slot = (w_idx - h) % cap
        has_enough = buf.count >= h
        same_ep = buf.episode_ids[anc_slot] == ep
        valid_list.append(has_enough & same_ep)
        z_anc = buf.latents[anc_slot]

        u_avg = None
        if mh.action_dim > 0:
            if control_timing == "transition":
                # Actions driving z_{t-h} -> z_t live at [t-h+1, ..., t] in controls_next
                offsets = (w_idx - h + 1 + jnp.arange(h)) % cap
                u_seq = controls_next[offsets, : mh.action_dim]
            else:
                # Actions driving z_{t-h} -> z_t live at [t-h, ..., t-1] in buf.controls
                offsets = (w_idx - h + jnp.arange(h)) % cap
                u_seq = buf.controls[offsets, : mh.action_dim]
            u_avg = jnp.mean(u_seq, axis=0)

        phi_list.append(_pbn_mh_feature(mh, z_anc, h, u_avg))

    phis = jnp.stack(phi_list, axis=0)
    valids = jnp.stack(valid_list, axis=0)
    heads_stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *mh.bayes_heads)

    def _update_one_head(hd: BayesianLinearHeadState, ph: Array, is_val: Array) -> BayesianLinearHeadState:
        upd = update_bayesian_linear_head(hd, ph, y_flat, mh.head_config)
        return jax.tree_util.tree_map(lambda u, c: jnp.where(is_val, u, c), upd, hd)

    updated_stacked = jax.vmap(_update_one_head)(heads_stacked, phis, valids)
    new_heads = tuple(
        jax.tree_util.tree_map(lambda a, i=idx: a[i], updated_stacked)
        for idx in range(len(mh.horizons))
    )

    # Push current latent & control into circular buffer
    buf_next = PbnHorizonBuffer(
        latents=buf.latents.at[w_idx].set(jax.lax.stop_gradient(z_curr)),
        controls=controls_next,
        episode_ids=buf.episode_ids.at[w_idx].set(ep),
        write_idx=(w_idx + jnp.asarray(1, dtype=jnp.int32)) % cap,
        count=jnp.minimum(buf.count + jnp.asarray(1, dtype=jnp.int32), jnp.asarray(cap, dtype=jnp.int32)),
        capacity=cap,
        max_horizon=buf.max_horizon,
        action_dim=buf.action_dim,
    )
    return eqx.tree_at(lambda m: (m.buffer, m.bayes_heads), mh, (buf_next, tuple(new_heads)))


# --------------------------------------------------------------------------- #
# 2. Action-Conditioned MC-Dropout Imagination Rollouts
# --------------------------------------------------------------------------- #

class PbnImaginationRollout(NamedTuple):
    """Multi-particle open-loop imagination trajectory for one candidate policy."""

    obs_particles: Array           # (K, H, *in_shape) predicted sensory trajectories
    obs_mean: Array                # (H, *in_shape) mean predicted observations
    obs_mc_var: Array              # (H, *in_shape) MC-dropout epistemic variance
    aleatoric_var: Array           # (H, *in_shape) mean aleatoric variance exp(-log_prec)
    top_latent_particles: Array    # (K, H, *top_out_shape) top-level posterior trajectories
    top_latent_mean: Array         # (H, *top_out_shape)
    intero_particles: Optional[Array] = None  # (K, H, intero_dim) if intero_dim > 0
    intero_mean: Optional[Array] = None       # (H, intero_dim)
    intero_mc_var: Optional[Array] = None     # (H, intero_dim)
    terminal_states: Optional[PbnState] = None  # batched (K, ...) terminal PbnState
    terminal_packed_latent: Optional[Array] = None  # (z_dim,) mean terminal packed latent context


def _resolve_rollout_dtype(rollout_dtype: str) -> Any:
    mode = str(rollout_dtype).lower()
    if mode in ("float32", "fp32"):
        return jnp.float32
    if mode in ("bfloat16", "bf16"):
        return jnp.bfloat16
    raise ValueError(f"rollout_dtype must be 'float32' or 'bfloat16', got {rollout_dtype!r}")


def _cast_float_tree(tree: Any, dtype: Any) -> Any:
    """Cast all floating-point array leaves of `tree` to `dtype`, preserving ints/bools/statics."""
    return jax.tree_util.tree_map(
        lambda x: x.astype(dtype) if (eqx.is_inexact_array(x) and x.dtype != dtype) else x,
        tree,
    )


def rollout_pbn_imagination(
    model: PredictiveBrainNetwork,
    state_init: PbnState,
    *,
    horizon: int,
    control_seq: Optional[Array] = None,
    x_init: Optional[Array] = None,
    n_particles: int = 8,
    mc_dropout: bool = True,
    aleatoric_var_floor: float = 0.05,
    hier_state: Optional[PbnMemoryHierarchyState] = None,
    hier_config: Optional[PbnMemoryHierarchyConfig] = None,
    latent_levels: Optional[Sequence[int]] = None,
    wmcahn_precomp: Optional[PrecomputedWhitenedQuery] = None,
    rollout_dtype: str = "float32",
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnImaginationRollout:
    """Open-loop multi-particle MC-dropout imagination rollout from `state_init`.

    Args:
        model: `PredictiveBrainNetwork`.
        state_init: Starting unbatched `PbnState` (after observing current $x_t$).
        horizon: Number of imagined steps $H \\ge 1$.
        control_seq: Optional `(H, action_dim)` candidate control sequence.
        x_init: Initial sensory input fed at imagination step 0. Defaults to
            `state_init.priors[0]` (the model's 1-step-ahead prediction from $x_t$).
        n_particles: Number of MC-dropout particles $K \\ge 1$.
        mc_dropout: If True, keep dropout stochastic during rollout to quantify
            epistemic uncertainty (Gal & Ghahramani, 2016).
        aleatoric_var_floor: Fallback sensory aleatoric variance when
            `enable_precision=False`.
        hier_state / hier_config / latent_levels: Optional 3-tier memory hierarchy
            whose Tier-2/Tier-3 recalls inject soft `memory_priors` during rollout.
        rollout_dtype: Compute precision for read-only imagination forward passes
            (`"float32"` or `"bfloat16"`). 3-tier memory whitening, variance
            reductions, and returned rollout arrays remain full `float32`.
        key: JAX PRNGKey.
    """
    h_int = int(horizon)
    if h_int < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    k_int = max(1, int(n_particles))
    r_dtype = _resolve_rollout_dtype(rollout_dtype)
    use_lowp = r_dtype != jnp.float32
    eff_model = _cast_float_tree(model, r_dtype) if use_lowp else model
    eff_state_init = _cast_float_tree(state_init, r_dtype) if use_lowp else state_init

    x0_raw = state_init.priors[0] if x_init is None else jnp.asarray(x_init, dtype=state_init.priors[0].dtype)
    x0 = x0_raw.astype(r_dtype) if use_lowp else x0_raw

    if control_seq is None:
        ctrl_arr = (
            jnp.zeros((h_int, model.config.action_dim), dtype=r_dtype)
            if model.config.action_dim > 0
            else None
        )
    else:
        ctrl_arr = jnp.asarray(control_seq, dtype=r_dtype)

    use_hier = (hier_state is not None) and (hier_config is not None) and (latent_levels is not None)
    levels = tuple(int(i) for i in latent_levels) if latent_levels is not None else ()
    z_init = hier_state.prev_z if use_hier else jnp.zeros((0,), dtype=jnp.float32)
    h_init = hier_state.prev_h if use_hier else jnp.zeros((0,), dtype=jnp.float32)

    if use_hier:
        t3_warmup = hier_state.tier3_hit_count < jnp.asarray(2, dtype=jnp.int32)
        t3_tr_ratio = jnp.where(
            t3_warmup,
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.clip(
                (hier_state.tier1_on_t3_err_ewma + 1e-6) / (hier_state.tier3_hit_err_ewma + 1e-6),
                0.0,
                1.0,
            ),
        )
        t3_base_trusted = t3_warmup | (hier_state.tier3_hit_err_ewma <= hier_state.tier1_on_t3_err_ewma * 1.05)
        t2_base_trusted = hier_state.tier2_lat_err_ewma <= hier_state.tier1_lat_err_ewma * 1.05
        use_pk_hier = bool(hier_config.enable_product_key and hier_state.product_key is not None)
        t25_base_trusted = (
            (hier_state.product_key.steps >= jnp.asarray(2, dtype=jnp.int32))
            & (hier_state.tier25_lat_err_ewma <= hier_state.tier1_lat_err_ewma * 1.05)
            if use_pk_hier
            else jnp.asarray(False)
        )
        eff_wm_precomp = (
            wmcahn_precomp
            if wmcahn_precomp is not None
            else precompute_whitened_query(hier_state.wmcahn, hier_config.wmcahn_config)
        )
    else:
        t3_tr_ratio = jnp.asarray(1.0, dtype=jnp.float32)
        t3_base_trusted = jnp.asarray(False)
        t2_base_trusted = jnp.asarray(False)
        use_pk_hier = False
        t25_base_trusted = jnp.asarray(False)
        eff_wm_precomp = None

    def single_particle(p_key: PRNGKeyArray):
        step_keys = jr.split(p_key, h_int)

        def scan_body(carry, inp):
            st, x_in, z_prev, h_prev_vec = carry
            k_step, u_step = inp
            mem_priors = None
            if use_hier:
                # Phase-aligned (z_t, h_t, u_t) query in FP32 for exact whitening precision
                u_f32 = None if u_step is None else u_step.astype(jnp.float32)
                mkey = build_pbn_memory_key(z_prev, u_f32, model, hier_config, h_vec=h_prev_vec)
                t3 = query_whitened_sequence_memory_precomputed(
                    hier_state.wmcahn, eff_wm_precomp, mkey, hier_config.wmcahn_config
                )
                t2 = query_titans_hope_memory(hier_state.titans, mkey, hier_config.titans_config)
                pk = (
                    query_product_key_memory(hier_state.product_key, mkey, hier_config.product_key_config)
                    if use_pk_hier
                    else None
                )
                blend_max = float(hier_config.memory_blend or 0.4)
                t3_ok = (
                    t3_base_trusted
                    | (t3.confidence >= jnp.asarray(hier_config.tier3_override_similarity, dtype=jnp.float32))
                    if hier_config.adaptive_tier3_trust
                    else jnp.asarray(True)
                )
                use_t3 = jnp.asarray(hier_config.enable_wmcahn) & t3.hit & t3_ok
                use_t25 = (~use_t3) & t25_base_trusted
                use_t2 = (~use_t3) & (~use_t25) & jnp.asarray(hier_config.enable_titans_hope) & t2.ready & t2_base_trusted
                z_rec = jnp.where(
                    use_t3,
                    t3.value,
                    jnp.where(use_t25, pk.value if pk is not None else t2.value, t2.value),
                )
                b_val = jnp.where(
                    use_t3,
                    blend_max * t3_tr_ratio,
                    jnp.where(use_t25 | use_t2, 0.5 * blend_max, 0.0),
                )
                mem_priors = unpack_pbn_context(z_rec, model, levels, b_val, hier_config)
                if use_lowp:
                    mem_priors = _cast_float_tree(mem_priors, r_dtype)

            st_next, out = eff_model.step(
                x_in,
                st,
                control_input=u_step,
                memory_priors=mem_priors,
                key=k_step,
                inference=not mc_dropout,
                compute_online_reg=False,
            )
            obs_pred = out.decoder_outputs[0]
            if model.config.enable_precision:
                alea_var = jnp.exp(-out.log_precisions[0].astype(jnp.float32))
            else:
                alea_var = jnp.full(obs_pred.shape, float(aleatoric_var_floor), dtype=jnp.float32)
            top_post = out.posteriors[-1]
            intero_p = (
                out.intero_pred
                if out.intero_pred is not None
                else jnp.zeros((0,), dtype=obs_pred.dtype)
            )
            z_next = (
                pack_pbn_context(out, eff_model, levels, hier_config).astype(jnp.float32)
                if use_hier
                else z_prev
            )
            # Match `memory_hierarchy.py`: pair `z_{t+h}` with `st` (the pre-step context `h_{t+h-1}`)
            h_next = (
                pack_pbn_memory_state(st, levels, hier_config).astype(jnp.float32)
                if use_hier
                else h_prev_vec
            )
            return (st_next, obs_pred, z_next, h_next), (obs_pred, alea_var, top_post, intero_p)

        u_scan = ctrl_arr if ctrl_arr is not None else jnp.zeros((h_int, 0), dtype=r_dtype)
        if ctrl_arr is None:
            # Pass None as control_input inside scan_body
            def scan_body_no_ctrl(carry, k_step):
                return scan_body(carry, (k_step, None))

            (st_end, _, z_end, _), traj = jax.lax.scan(
                scan_body_no_ctrl, (eff_state_init, x0, z_init, h_init), step_keys
            )
        else:
            (st_end, _, z_end, _), traj = jax.lax.scan(
                scan_body, (eff_state_init, x0, z_init, h_init), (step_keys, u_scan)
            )
        return st_end, z_end, traj

    p_keys = jr.split(key, k_int)
    term_states, z_end_p, (obs_p, alea_p, top_p, intero_p) = jax.vmap(single_particle)(p_keys)

    if use_lowp:
        obs_p = obs_p.astype(jnp.float32)
        top_p = top_p.astype(jnp.float32)
        intero_p = intero_p.astype(jnp.float32)
        term_states = _cast_float_tree(term_states, jnp.float32)

    obs_mean = jnp.mean(obs_p, axis=0)
    obs_mc_var = jnp.var(obs_p, axis=0) if (mc_dropout and k_int > 1) else jnp.zeros_like(obs_mean)
    alea_mean = jnp.mean(alea_p, axis=0)
    top_mean = jnp.mean(top_p, axis=0)
    term_packed = jnp.mean(z_end_p, axis=0) if use_hier else None

    has_intero = model.config.intero_dim > 0
    intero_particles = intero_p if has_intero else None
    intero_mean = jnp.mean(intero_p, axis=0) if has_intero else None
    intero_mc_var = (
        (jnp.var(intero_p, axis=0) if (mc_dropout and k_int > 1) else jnp.zeros_like(intero_mean))
        if has_intero
        else None
    )
    return PbnImaginationRollout(
        obs_particles=obs_p,
        obs_mean=obs_mean,
        obs_mc_var=obs_mc_var,
        aleatoric_var=alea_mean,
        top_latent_particles=top_p,
        top_latent_mean=top_mean,
        intero_particles=intero_particles,
        intero_mean=intero_mean,
        intero_mc_var=intero_mc_var,
        terminal_states=term_states,
        terminal_packed_latent=term_packed,
    )


# --------------------------------------------------------------------------- #
# 3. Expected Free Energy (EFE) & Discrete / Continuous Planners
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PbnEFEWeights:
    """Weights and discounting for Active Inference EFE decomposition."""

    risk: float = 1.0
    ambiguity: float = 0.25
    mc_epistemic_ig: float = 1.0
    param_ig: float = 1.0
    discount: float = 0.95
    aleatoric_eps: float = 1e-4


class PbnEFEBreakdown(NamedTuple):
    """Interpretable Active Inference Expected Free Energy decomposition."""

    total_efe: Array         # () scalar G(pi) (lower is better)
    risk: Array              # () pragmatic divergence from preferences
    ambiguity: Array         # () expected sensory entropy / ambiguity
    mc_epistemic_ig: Array   # () BALD MC-dropout epistemic info gain (>= 0)
    param_ig: Array          # () conjugate Bayesian parameter info gain (>= 0)
    terminal_cost: Array     # () optional terminal bootstrap critic cost


def compute_pbn_efe(
    rollout: PbnImaginationRollout,
    *,
    obs_preference: Optional[Array] = None,
    obs_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    bayesian_reward_head: Optional[Tuple[BayesianLinearHeadState, BayesianHeadConfig]] = None,
    risk_fn: Optional[Callable[[PbnImaginationRollout], Array]] = None,
    terminal_value_fn: Optional[Callable[[PbnImaginationRollout], Array]] = None,
    weights: PbnEFEWeights = PbnEFEWeights(),
) -> PbnEFEBreakdown:
    r"""Compute decomposed Active Inference Expected Free Energy $G(\pi)$ from a
    `PbnImaginationRollout` (lower $G$ = better policy).

    Decomposes into:
      * **Pragmatic Risk**: quadratic preference mismatch on sensory predictions
        (`obs_preference`), homeostatic interoceptive predictions
        (`intero_preference`), negative expected utility from an optional
        `bayesian_reward_head`, and/or custom `risk_fn(rollout) -> (H,)`.
      * **Expected Ambiguity**: $\frac{1}{2}\sum_i \log(2\pi e \hat{\sigma}_{\text{alea}, i}^2)$.
      * **MC-Dropout Epistemic IG (BALD)**:
        $\frac{1}{2}\sum_i \log\!\left(1 + \frac{\operatorname{Var}_{\text{MC}}[\hat{x}_i]}{\hat{\sigma}_{\text{alea}, i}^2 + \epsilon}\right)$.
      * **Bayesian Parameter IG**: closed-form $\frac{d}{2}\log(1 + \phi^\top V \phi)$
        when `bayesian_reward_head` is supplied.
    """
    h_int = int(rollout.obs_mean.shape[0])
    dtype = rollout.obs_mean.dtype
    gammas = jnp.asarray([float(weights.discount) ** h for h in range(h_int)], dtype=dtype)
    feat_axes = tuple(range(1, rollout.obs_mean.ndim))

    # 1. Pragmatic Risk (per step shape (H,))
    risk_steps = jnp.zeros((h_int,), dtype=dtype)
    if obs_preference is not None:
        pref = jnp.asarray(obs_preference, dtype=dtype)
        sq = (rollout.obs_mean - pref[None, ...]) ** 2 + rollout.obs_mc_var
        risk_steps = risk_steps + 0.5 * float(obs_pref_precision) * jnp.mean(sq, axis=feat_axes)
    if intero_preference is not None and rollout.intero_mean is not None:
        ipref = jnp.asarray(intero_preference, dtype=dtype)
        isq = (rollout.intero_mean - ipref[None, ...]) ** 2 + rollout.intero_mc_var
        risk_steps = risk_steps + 0.5 * float(intero_pref_precision) * jnp.mean(isq, axis=-1)
    if risk_fn is not None:
        risk_steps = risk_steps + jnp.asarray(risk_fn(rollout), dtype=dtype)

    # 2. Expected Ambiguity (normalised per sensory dimension so scale matches risk)
    alea_safe = jnp.maximum(rollout.aleatoric_var, jnp.asarray(weights.aleatoric_eps, dtype=dtype))
    amb_steps = 0.5 * jnp.mean(jnp.log(_TWO_PI_E * alea_safe), axis=feat_axes)

    # 3. MC-Dropout Epistemic Information Gain (BALD)
    mc_ig_steps = 0.5 * jnp.mean(jnp.log1p(rollout.obs_mc_var / alea_safe), axis=feat_axes)

    # 4. Optional Bayesian Reward / Utility Head (Risk -= utility, Param IG += head.param_ig)
    param_ig_steps = jnp.zeros((h_int,), dtype=dtype)
    if bayesian_reward_head is not None:
        b_state, b_cfg = bayesian_reward_head
        flat_lat = jnp.reshape(rollout.top_latent_mean, (h_int, -1))
        preds = jax.vmap(lambda z: predict_bayesian_linear_head(b_state, z, b_cfg))(flat_lat)
        risk_steps = risk_steps - jnp.mean(preds.mean, axis=-1)
        param_ig_steps = param_ig_steps + preds.param_ig

    risk_tot = jnp.sum(gammas * risk_steps)
    amb_tot = jnp.sum(gammas * amb_steps)
    mc_ig_tot = jnp.sum(gammas * mc_ig_steps)
    param_ig_tot = jnp.sum(gammas * param_ig_steps)

    term_cost = (
        jnp.asarray(0.0, dtype=dtype)
        if terminal_value_fn is None
        else (float(weights.discount) ** h_int) * jnp.asarray(terminal_value_fn(rollout), dtype=dtype)
    )
    total = (
        float(weights.risk) * risk_tot
        + float(weights.ambiguity) * amb_tot
        - float(weights.mc_epistemic_ig) * mc_ig_tot
        - float(weights.param_ig) * param_ig_tot
        + term_cost
    )
    return PbnEFEBreakdown(
        total_efe=total,
        risk=risk_tot,
        ambiguity=amb_tot,
        mc_epistemic_ig=mc_ig_tot,
        param_ig=param_ig_tot,
        terminal_cost=term_cost,
    )


def compute_pbn_system2_trust(
    surprise_z: Any,
    *,
    surprise_threshold: float = 3.0,
    min_trust: float = 0.15,
    slope: float = 1.5,
) -> Array:
    r"""Precision-weighted System-2 world-model trust under OOD surprise spikes.

    Computes a smooth $C^\infty$ trust weight in `[min_trust, 1.0]`:
    $$w_{\text{S2}}(z) = w_{\min} + (1 - w_{\min}) \, \sigma\!\big(-k\,(z - z_{\text{th}})\big),$$
    so normal in-distribution surprise ($z \ll z_{\text{th}}$) keeps full System-2
    influence ($w_{\text{S2}} \approx 1$), while extreme OOD world-model error
    ($z > z_{\text{th}}$) smoothly damps System-2 overrides and habit distillation
    back toward the anchored System-1 policy. Non-finite `surprise_z` falls back
    safely to `min_trust`.
    """
    z = jnp.asarray(surprise_z, dtype=jnp.float32)
    lo = float(min(max(min_trust, 0.0), 1.0))
    th = float(surprise_threshold)
    k = max(float(slope), 1e-4)
    logit = jnp.clip(-k * (z - th), -40.0, 40.0)
    raw = lo + (1.0 - lo) * jax.nn.sigmoid(logit)
    return jnp.where(jnp.isfinite(z), raw, jnp.asarray(lo, dtype=jnp.float32))


def _colored_noise_cholesky(horizon: int, beta: float) -> Array:
    r"""Static Wiener–Khinchin Toeplitz Cholesky factor $A_\rho \in \mathbb{R}^{H\times H}$
    for $1/f^\beta$ colored noise (iCEM / dsCEM M1) with exact unit marginal variance."""
    h_int = int(horizon)
    b = max(float(beta), 0.0)
    if h_int <= 1 or b <= 0.0:
        return jnp.eye(max(h_int, 1), dtype=jnp.float32)
    n_fft = max(64, 4 * h_int)
    freqs = np.fft.rfftfreq(n_fft)
    f_safe = np.maximum(freqs, freqs[1])
    psd = 1.0 / (f_safe ** b)
    acf = np.fft.irfft(psd, n=n_fft)[:h_int]
    acf = acf / max(float(acf[0]), 1e-12)
    idx = np.arange(h_int)
    corr = acf[np.abs(idx[:, None] - idx[None, :])]
    # Tiny ridge guarantees strict positive-definiteness for arbitrary beta >= 0
    corr = (1.0 - 1e-4) * corr + 1e-4 * np.eye(h_int, dtype=np.float64)
    chol = np.linalg.cholesky(corr)
    row_norms = np.sqrt(np.maximum(np.sum(chol * chol, axis=1, keepdims=True), 1e-12))
    chol = chol / row_norms
    return jnp.asarray(chol, dtype=jnp.float32)


def _sample_colored_antithetic(
    key: PRNGKeyArray,
    n_draw: int,
    horizon: int,
    act_dim: int,
    a_rho: Array,
    *,
    antithetic: bool = True,
) -> Array:
    """Draw `(n_draw, horizon, act_dim)` unit-variance colored-noise action perturbations."""
    n = int(n_draw)
    if n <= 0:
        return jnp.zeros((0, int(horizon), int(act_dim)), dtype=jnp.float32)
    if antithetic and n >= 2:
        half = n // 2
        z_half = jr.normal(key, (half, int(horizon), int(act_dim)), dtype=jnp.float32)
        if n % 2 == 0:
            z = jnp.concatenate([z_half, -z_half], axis=0)
        else:
            z_ext = jr.normal(jr.fold_in(key, 1), (1, int(horizon), int(act_dim)), dtype=jnp.float32)
            z = jnp.concatenate([z_half, -z_half, z_ext], axis=0)
    else:
        z = jr.normal(key, (n, int(horizon), int(act_dim)), dtype=jnp.float32)
    return jnp.einsum("ht,nta->nha", a_rho, z)


def _sanitize_efe(raw_efe: Array) -> Array:
    """Replace non-finite EFE entries with a large finite penalty before sorting/weighting."""
    g = jnp.asarray(raw_efe, dtype=jnp.float32)
    return jnp.where(jnp.isfinite(g), g, jnp.asarray(1e9, dtype=jnp.float32))


def _solve_discrete_efe_plan(
    eval_sequences: Callable[[Array, PRNGKeyArray], Any],
    *,
    num_actions: int,
    horizon: int,
    beta: Any,
    max_exact_policies: int,
    n_cem_samples: int,
    n_cem_elites: int,
    n_cem_iters: int,
    cem_state: Optional[DiscreteCEMState],
    deterministic: bool,
    habit_logits: Optional[Array],
    key: PRNGKeyArray,
) -> Tuple[Array, Array, Array, Any, Optional[DiscreteCEMState], Array]:
    """Shared exact-enumeration + warm-started Categorical CEM discrete EFE solver."""
    n_act = int(num_actions)
    h_int = int(horizon)
    use_exact = (n_act ** h_int) <= int(max_exact_policies)
    k_plan, k_act = jr.split(key)

    if use_exact:
        seqs = enumerate_discrete_sequences(n_act, h_int)
        efes = eval_sequences(seqs, k_plan)
        next_cem = cem_state
    else:
        st_cem = (
            shift_discrete_cem_state(cem_state)
            if cem_state is not None
            else init_discrete_cem_state(n_act, h_int)
        )
        probs = st_cem.proposal_probs  # (H, A)
        iter_keys = jr.split(k_plan, max(1, int(n_cem_iters)))
        seqs = jnp.zeros((int(n_cem_samples), h_int), dtype=jnp.int32)
        efes = None
        for i in range(max(1, int(n_cem_iters))):
            ks, ke = jr.split(iter_keys[i])
            logits = jnp.log(jnp.maximum(probs, 1e-6))  # (H, A)
            step_keys = jr.split(ks, h_int)
            sampled = jax.vmap(
                lambda k_h, l_h: jr.categorical(k_h, l_h, shape=(int(n_cem_samples),))
            )(step_keys, logits).T  # (N, H)
            seqs = jnp.where(st_cem.initialized, sampled.at[0].set(st_cem.prev_best_seq), sampled)
            efes = eval_sequences(seqs, ke)
            g_safe = _sanitize_efe(efes.total_efe)
            elite_idx = jnp.argsort(g_safe)[: min(int(n_cem_elites), int(n_cem_samples))]
            elites = seqs[elite_idx]  # (E, H)
            elite_oh = jax.nn.one_hot(elites, n_act, dtype=jnp.float32)  # (E, H, A)
            probs = 0.5 * probs + 0.5 * jnp.mean(elite_oh, axis=0)
            probs = jnp.clip(probs, 0.02, 1.0)
            probs = probs / jnp.sum(probs, axis=-1, keepdims=True)
        best_i = jnp.argmin(_sanitize_efe(efes.total_efe))
        next_cem = DiscreteCEMState(
            proposal_probs=probs,
            prev_best_seq=seqs[best_i],
            initialized=jnp.asarray(True),
        )

    g_all = _sanitize_efe(efes.total_efe)
    beta_j = jnp.asarray(beta, dtype=jnp.float32)
    log_q_pi = -beta_j * (g_all - jnp.min(g_all))
    if habit_logits is not None:
        hl = jnp.asarray(habit_logits, dtype=log_q_pi.dtype)
        log_q_pi = log_q_pi + hl[seqs[:, 0]]
    q_pi = jax.nn.softmax(log_q_pi)
    first_oh = jax.nn.one_hot(seqs[:, 0], n_act, dtype=q_pi.dtype)
    q_a0 = jnp.matmul(q_pi, first_oh, precision=_HI)
    q_a0 = q_a0 / jnp.maximum(jnp.sum(q_a0), 1e-8)

    mean_efe = jnp.mean(g_all)
    act_counts = jnp.sum(first_oh, axis=0)
    act_sums = jnp.matmul(g_all, first_oh, precision=_HI)
    action_efe = jnp.where(act_counts > 0.0, act_sums / jnp.maximum(act_counts, 1.0), mean_efe)

    best_idx = jnp.argmin(g_all)
    best_seq = seqs[best_idx]
    best_efe = jax.tree_util.tree_map(lambda a: a[best_idx], efes)
    chosen = (
        jnp.argmax(q_a0).astype(jnp.int32)
        if deterministic
        else jr.categorical(k_act, jnp.log(jnp.maximum(q_a0, 1e-8))).astype(jnp.int32)
    )
    return chosen, q_a0, best_seq, best_efe, next_cem, action_efe


def _solve_continuous_efe_plan(
    eval_batch: Callable[[Array, PRNGKeyArray], Any],
    *,
    horizon: int,
    action_dim: int,
    action_low: Any,
    action_high: Any,
    n_samples: int,
    n_elites: int,
    n_iters: int,
    init_mean: Optional[Array],
    init_std: Any,
    beta_elite: Optional[float],
    min_std: float,
    ema_alpha: float,
    noise_beta: float = 1.5,
    antithetic: bool = True,
    elite_keep_frac: float = 0.3,
    adaptive_temp: bool = True,
    return_mode: str = "mppi_mean",
    init_elites: Optional[Array] = None,
    n_centers: int = 1,
    init_centers: Optional[Array] = None,
    init_centers_valid: Optional[Array] = None,
    cbo_alpha: float = 6.0,
    cbo_drift: float = 0.4,
    cbo_diffusion: float = 0.35,
    grad_refine_steps: int = 0,
    grad_step_size: float = 0.1,
    grad_clip_norm: float = 1.0,
    eval_scalar_fn: Optional[Callable[[Array], Array]] = None,
    return_centers: bool = False,
    key: PRNGKeyArray,
) -> Tuple[Any, ...]:
    r"""Shared pure-JAX MPPI-iCEM / CBO-MPPI / opt-in GradCEM continuous EFE solver.

    Combines:
      1. **Colored-noise temporal correlation** ($1/f^\beta$ Toeplitz Cholesky
         $A_\rho$, iCEM / dsCEM M1) + **antithetic paired sampling** ($\pm \epsilon$)
         for smooth, variance-reduced low-sample exploration.
      2. **Inner-iteration & warm-start elite memory** (`elite_keep_frac`,
         `init_elites`) so strong trajectories are never discarded.
      3. **Scale-normalised MPPI Boltzmann weighting** (`adaptive_temp=True`)
         invariant to task EFE scaling and safe against non-finite rollouts.
      4. **Multi-center CBO-MPPI free-energy optimization** (`n_centers > 1`;
         Inoue, Huang & Kalise, 2026) escaping multi-modal local basins via
         per-center log-sum-exp free energy and consensus drift/diffusion.
      5. **Opt-in GradCEM refinement** (`grad_refine_steps > 0`, Bharadhwaj et al.,
         2020) applying clipped action gradients to the top elites only.
    """
    h_int = max(1, int(horizon))
    act_dim = int(action_dim)
    low = jnp.asarray(action_low, dtype=jnp.float32)
    high = jnp.maximum(jnp.asarray(action_high, dtype=jnp.float32), low)
    mean = (
        jnp.clip(jnp.zeros((h_int, act_dim), dtype=jnp.float32), low, high)
        if init_mean is None
        else jnp.clip(jnp.broadcast_to(jnp.asarray(init_mean, dtype=jnp.float32), (h_int, act_dim)), low, high)
    )
    std = jnp.maximum(
        jnp.broadcast_to(jnp.asarray(init_std, dtype=jnp.float32), (h_int, act_dim)),
        float(min_std),
    )
    a_rho = _colored_noise_cholesky(h_int, noise_beta)
    iters = max(1, int(n_iters))
    n_c = max(1, int(n_centers))

    # --- Path A: Multi-Center Consensus-Based Optimization MPPI (CBO-MPPI) ---
    if n_c > 1:
        l_per_c = max(2, int(n_samples) // n_c)
        k_init, k_loop = jr.split(key)
        c_noise = _sample_colored_antithetic(
            k_init, n_c - 1, h_int, act_dim, a_rho, antithetic=antithetic
        )
        extra_c = jnp.clip(mean[None, :, :] + (1.25 * std[None, :, :]) * c_noise, low, high)
        fresh_centers = jnp.concatenate([mean[None, :, :], extra_c], axis=0)
        if init_centers is not None and init_centers.shape == (n_c, h_int, act_dim):
            warm_centers = jnp.clip(jnp.asarray(init_centers, dtype=jnp.float32), low, high)
            if init_centers_valid is not None:
                centers = jnp.where(
                    jnp.asarray(init_centers_valid, dtype=jnp.bool_),
                    warm_centers,
                    fresh_centers,
                )
            else:
                centers = warm_centers
        else:
            centers = fresh_centers

        beta_eff = float(beta_elite) if (beta_elite is not None and float(beta_elite) > 0.0) else 4.0
        std_norm = jnp.sqrt(jnp.sum(std * std) + 1e-8)
        min_div_dist = 0.35 * std_norm
        iter_keys = jr.split(k_loop, iters)

        def _cbo_step(carry, inp):
            cur_centers, cur_std = carry
            iter_idx, it_key = inp
            ks, ke, kd, kr = jr.split(it_key, 4)
            c_keys = jr.split(ks, n_c)

            def _sample_center(c_m, c_k):
                eps = _sample_colored_antithetic(
                    c_k, l_per_c - 1, h_int, act_dim, a_rho, antithetic=antithetic
                )
                pert = jnp.clip(c_m[None, :, :] + cur_std[None, :, :] * eps, low, high)
                return jnp.concatenate([c_m[None, :, :], pert], axis=0)

            cand_3d = jax.vmap(_sample_center)(cur_centers, c_keys)  # (n_c, L, H, A)
            flat_cand = jnp.reshape(cand_3d, (n_c * l_per_c, h_int, act_dim))
            efes = eval_batch(flat_cand, ke)
            g_flat = _sanitize_efe(efes.total_efe)
            g_2d = jnp.reshape(g_flat, (n_c, l_per_c))

            if adaptive_temp:
                g_scale = jnp.maximum(jnp.std(g_flat), jnp.asarray(1e-4, dtype=jnp.float32))
                tau_eff = g_scale / beta_eff
            else:
                tau_eff = jnp.asarray(1.0 / beta_eff, dtype=jnp.float32)

            # Shifted log-sum-exp free energy per center: F_i = -tau log(1/L sum exp(-S_ij / tau))
            s_min = jnp.min(g_2d, axis=1, keepdims=True)
            z_c = jnp.mean(jnp.exp(jnp.clip(-(g_2d - s_min) / tau_eff, -60.0, 0.0)), axis=1)
            free_e = s_min[:, 0] - tau_eff * jnp.log(jnp.maximum(z_c, 1e-30))

            # Local MPPI weighted mean per center (using local cost scale so losing-basin
            # spikes never over-smooth the winning basin!)
            if adaptive_temp:
                loc_scale = jnp.maximum(jnp.std(g_2d, axis=1, keepdims=True), jnp.asarray(1e-4, dtype=jnp.float32))
                tau_loc = loc_scale / beta_eff
            else:
                tau_loc = jnp.asarray(1.0 / beta_eff, dtype=jnp.float32)
            w_loc = jax.nn.softmax(jnp.clip(-(g_2d - s_min) / tau_loc, -60.0, 0.0), axis=1)
            m_loc = jnp.clip(jnp.sum(w_loc[:, :, None, None] * cand_3d, axis=1), low, high)

            # Consensus center weighted by exp(-alpha * F_i)
            f_shift = free_e - jnp.min(free_e)
            f_scale = (
                jnp.maximum(jnp.std(free_e), jnp.asarray(1e-4, dtype=jnp.float32))
                if adaptive_temp
                else jnp.asarray(1.0, dtype=jnp.float32)
            )
            omega = jax.nn.softmax(jnp.clip(-float(cbo_alpha) * (f_shift / f_scale), -60.0, 0.0))
            m_cons = jnp.sum(omega[:, None, None] * m_loc, axis=0)

            best_flat_i = jnp.argmin(g_flat)
            b_seq = flat_cand[best_flat_i]
            b_efe = jax.tree_util.tree_map(lambda a: a[best_flat_i], efes)

            diff = m_loc - m_cons[None, :, :]
            dist = jnp.sqrt(jnp.sum(diff * diff, axis=(1, 2), keepdims=True) + 1e-8)
            xi = _sample_colored_antithetic(kd, n_c, h_int, act_dim, a_rho, antithetic=False)
            xi = xi / math.sqrt(float(h_int * act_dim))
            cand_centers = jnp.clip(
                m_loc - float(cbo_drift) * diff + float(cbo_diffusion) * dist * xi,
                low,
                high,
            )
            cand_std = jnp.maximum(0.85 * cur_std, float(min_std))
            is_last = iter_idx >= (iters - 1)
            nxt_centers = jnp.where(is_last, cur_centers, cand_centers)
            nxt_std = jnp.where(is_last, cur_std, cand_std)

            # Persistent warm-start centers for next timestep:
            # slot 0 = clean undiffused winning basin; slots 1..C-1 = CBO-updated alternative
            # modes with a diversity floor so centers never degenerate onto slot 0 on unimodal stretches.
            order = jnp.argsort(free_e)
            m_seq = m_loc[order[0]]
            alt_c = cand_centers[order[1:]]
            d_win = jnp.sqrt(jnp.sum((alt_c - m_seq[None, :, :]) ** 2, axis=(1, 2), keepdims=True) + 1e-8)
            re_eps = _sample_colored_antithetic(kr, n_c - 1, h_int, act_dim, a_rho, antithetic=antithetic)
            re_alt = jnp.clip(m_seq[None, :, :] + (0.85 * std[None, :, :]) * re_eps, low, high)
            alt_kept = jnp.where(d_win < min_div_dist, re_alt, alt_c)
            persist_c = jnp.concatenate([m_seq[None, :, :], alt_kept], axis=0)
            return (nxt_centers, nxt_std), (m_seq, b_seq, b_efe, persist_c)

        (_, std), (mppi_all, best_seq_all, best_efe_all, persist_all) = jax.lax.scan(
            _cbo_step, (centers, std), (jnp.arange(iters, dtype=jnp.int32), iter_keys)
        )
        mppi_seq = mppi_all[-1]
        best_seq = best_seq_all[-1]
        best_efe = jax.tree_util.tree_map(lambda a: a[-1], best_efe_all)
        final_centers = persist_all[-1]

        out_act = best_seq[0] if return_mode == "best" else mppi_seq[0]
        if return_centers:
            return out_act, mppi_seq, std, best_seq, best_efe, final_centers
        return out_act, mppi_seq, std, best_seq, best_efe

    # --- Path B: Single-Center MPPI-iCEM (with Colored Noise, Antithetic, Elite Memory & Opt-In GradCEM) ---
    n_tot = max(1, int(n_samples))
    n_el = max(1, min(int(n_elites), n_tot))
    k_keep = min(max(0, int(round(float(elite_keep_frac) * n_el))), max(0, n_tot - 2))
    keep = 1.0 - float(ema_alpha)
    iter_keys = jr.split(key, iters)

    best_seq = mean
    best_efe = None
    e_mean = mean
    prev_elites: Optional[Array] = None
    if init_elites is not None and init_elites.ndim == 3 and init_elites.shape[1:] == (h_int, act_dim):
        n_ie = min(int(init_elites.shape[0]), max(0, n_tot - 1))
        if n_ie > 0:
            prev_elites = jnp.clip(jnp.asarray(init_elites[:n_ie], dtype=jnp.float32), low, high)

    for i in range(iters):
        ks, ke = jr.split(iter_keys[i])
        carry = prev_elites if prev_elites is not None else jnp.zeros((0, h_int, act_dim), dtype=jnp.float32)
        n_carry = int(carry.shape[0])
        n_draw = max(0, n_tot - 1 - n_carry)
        eps = _sample_colored_antithetic(ks, n_draw, h_int, act_dim, a_rho, antithetic=antithetic)
        drawn = jnp.clip(mean[None, :, :] + std[None, :, :] * eps, low, high)
        mean_clamped = jnp.clip(mean, low, high)[None, :, :]
        cand = jnp.concatenate([mean_clamped, carry, drawn], axis=0)[:n_tot]

        efes = eval_batch(cand, ke)
        g_safe = _sanitize_efe(efes.total_efe)
        elite_idx = jnp.argsort(g_safe)[:n_el]
        elites = cand[elite_idx]
        elite_g = g_safe[elite_idx]

        # Opt-in GradCEM refinement on top elites only
        if int(grad_refine_steps) > 0 and eval_scalar_fn is not None:
            grad_fn = jax.vmap(jax.grad(eval_scalar_fn))
            ref_elites = elites
            for _ in range(int(grad_refine_steps)):
                g_act = grad_fn(ref_elites)
                g_act = jnp.where(jnp.isfinite(g_act), g_act, jnp.zeros_like(g_act))
                g_norm = jnp.sqrt(jnp.sum(g_act * g_act, axis=(1, 2), keepdims=True) + 1e-8)
                g_act = g_act * jnp.minimum(1.0, float(grad_clip_norm) / g_norm)
                ref_elites = jnp.clip(ref_elites - float(grad_step_size) * g_act, low, high)
            ref_efes = eval_batch(ref_elites, jr.fold_in(ke, 99))
            ref_g = _sanitize_efe(ref_efes.total_efe)
            improved = ref_g < elite_g
            elites = jnp.where(improved[:, None, None], ref_elites, elites)
            elite_g = jnp.where(improved, ref_g, elite_g)
            # Re-sort refined elites so index 0 is guaranteed best
            r_ord = jnp.argsort(elite_g)
            elites = elites[r_ord]
            elite_g = elite_g[r_ord]
            best_cand_seq = elites[0]
            best_was_ref = improved[r_ord[0]]
            best_orig_efe = jax.tree_util.tree_map(lambda a: a[elite_idx[r_ord[0]]], efes)
            best_ref_efe = jax.tree_util.tree_map(lambda a: a[r_ord[0]], ref_efes)
            best_efe = jax.tree_util.tree_map(
                lambda r, o: jnp.where(best_was_ref, r, o), best_ref_efe, best_orig_efe
            )
            best_seq = best_cand_seq
        else:
            best_i = elite_idx[0]
            best_seq = cand[best_i]
            best_efe = jax.tree_util.tree_map(lambda a: a[best_i], efes)

        if beta_elite is not None:
            g_shift = elite_g - jnp.min(elite_g)
            if adaptive_temp:
                g_scale = jnp.maximum(jnp.std(elite_g), jnp.asarray(1e-4, dtype=jnp.float32))
                logits = -float(beta_elite) * (g_shift / g_scale)
            else:
                logits = -float(beta_elite) * g_shift
            w_el = jax.nn.softmax(jnp.clip(logits, -60.0, 0.0))
            e_mean = jnp.sum(w_el[:, None, None] * elites, axis=0)
            e_std = jnp.sqrt(
                jnp.sum(w_el[:, None, None] * ((elites - e_mean[None, :, :]) ** 2), axis=0) + 1e-6
            )
        else:
            e_mean = jnp.mean(elites, axis=0)
            e_std = jnp.std(elites, axis=0)

        mean = jnp.clip(keep * mean + float(ema_alpha) * e_mean, low, high)
        std = jnp.maximum(keep * std + float(ema_alpha) * e_std, float(min_std))
        prev_elites = elites[:k_keep] if k_keep > 0 else None

    use_mppi_out = (beta_elite is not None) and (return_mode != "best")
    out_act = jnp.clip(e_mean[0], low, high) if use_mppi_out else best_seq[0]
    if return_centers:
        return out_act, mean, std, best_seq, best_efe, None
    return out_act, mean, std, best_seq, best_efe


class PbnDiscretePlanResult(NamedTuple):
    """Output of `plan_pbn_discrete_efe`."""

    action: Array                  # () int32 chosen first action
    action_probs: Array            # (A,) marginal Active Inference posterior q(a_0)
    best_sequence: Array           # (H,) int32 lowest-EFE action sequence
    best_efe: PbnEFEBreakdown      # EFE breakdown of the best sequence
    cem_state: Optional[DiscreteCEMState] = None
    action_efe: Optional[Array] = None  # (A,) per-first-action expected EFE


def plan_pbn_discrete_efe(
    model: PredictiveBrainNetwork,
    state_init: PbnState,
    *,
    num_actions: int,
    horizon: int = 3,
    x_init: Optional[Array] = None,
    n_particles: int = 6,
    mc_dropout: bool = True,
    action_repeat: int = 1,
    extra_control: Optional[Array] = None,
    beta: Any = 4.0,
    max_exact_policies: int = 64,
    n_cem_samples: int = 32,
    n_cem_elites: int = 8,
    n_cem_iters: int = 2,
    cem_state: Optional[DiscreteCEMState] = None,
    deterministic: bool = True,
    habit_logits: Optional[Array] = None,
    obs_preference: Optional[Array] = None,
    obs_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    bayesian_reward_head: Optional[Tuple[BayesianLinearHeadState, BayesianHeadConfig]] = None,
    risk_fn: Optional[Callable[[PbnImaginationRollout], Array]] = None,
    terminal_value_fn: Optional[Callable[[PbnImaginationRollout], Array]] = None,
    weights: PbnEFEWeights = PbnEFEWeights(),
    hier_state: Optional[PbnMemoryHierarchyState] = None,
    hier_config: Optional[PbnMemoryHierarchyConfig] = None,
    latent_levels: Optional[Sequence[int]] = None,
    rollout_dtype: str = "float32",
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnDiscretePlanResult:
    """Discrete-action Active Inference EFE planner over PBN imagination rollouts.

    Uses exact policy enumeration when $A^H \\le$ `max_exact_policies`, and
    warm-started Categorical CEM (`DiscreteCEMState`) for larger horizons/actions.
    """
    n_act = int(num_actions)
    h_int = int(horizon)
    ar = max(1, int(action_repeat))
    wm_precomp = (
        precompute_whitened_query(hier_state.wmcahn, hier_config.wmcahn_config)
        if (hier_state is not None and hier_config is not None and latent_levels is not None)
        else None
    )

    def eval_sequences(action_seqs: Array, eval_key: PRNGKeyArray) -> PbnEFEBreakdown:
        ctrl_seqs = sequences_to_control(
            action_seqs, n_act, action_repeat=ar, extra_control=extra_control
        )
        n_pol = ctrl_seqs.shape[0]
        p_keys = jr.split(eval_key, n_pol)

        def eval_one(c_seq, k_pol):
            ro = rollout_pbn_imagination(
                model,
                state_init,
                horizon=h_int * ar,
                control_seq=c_seq,
                x_init=x_init,
                n_particles=n_particles,
                mc_dropout=mc_dropout,
                hier_state=hier_state,
                hier_config=hier_config,
                latent_levels=latent_levels,
                wmcahn_precomp=wm_precomp,
                rollout_dtype=rollout_dtype,
                key=k_pol,
            )
            return compute_pbn_efe(
                ro,
                obs_preference=obs_preference,
                obs_pref_precision=obs_pref_precision,
                intero_preference=intero_preference,
                intero_pref_precision=intero_pref_precision,
                bayesian_reward_head=bayesian_reward_head,
                risk_fn=risk_fn,
                terminal_value_fn=terminal_value_fn,
                weights=weights,
            )

        return jax.vmap(eval_one)(ctrl_seqs, p_keys)

    chosen, q_a0, best_seq, best_efe, next_cem, action_efe = _solve_discrete_efe_plan(
        eval_sequences,
        num_actions=n_act,
        horizon=h_int,
        beta=beta,
        max_exact_policies=max_exact_policies,
        n_cem_samples=n_cem_samples,
        n_cem_elites=n_cem_elites,
        n_cem_iters=n_cem_iters,
        cem_state=cem_state,
        deterministic=deterministic,
        habit_logits=habit_logits,
        key=key,
    )
    return PbnDiscretePlanResult(
        action=chosen,
        action_probs=q_a0,
        best_sequence=best_seq,
        best_efe=best_efe,
        cem_state=next_cem,
        action_efe=action_efe,
    )


class PbnContinuousPlanResult(NamedTuple):
    """Output of `plan_pbn_continuous_efe`."""

    action: Array                  # (action_dim,) chosen first continuous action
    plan_mean: Array               # (H, action_dim) converged CEM mean plan
    plan_std: Array                # (H, action_dim) converged CEM std
    best_sequence: Array           # (H, action_dim) lowest-EFE continuous sequence
    best_efe: PbnEFEBreakdown
    plan_centers: Optional[Array] = None  # (n_centers, H, action_dim) warm-start CBO centers when n_centers > 1


def plan_pbn_continuous_efe(
    model: PredictiveBrainNetwork,
    state_init: PbnState,
    *,
    horizon: int = 4,
    x_init: Optional[Array] = None,
    action_low: float = -1.0,
    action_high: float = 1.0,
    n_particles: int = 6,
    mc_dropout: bool = True,
    n_samples: int = 32,
    n_elites: int = 8,
    n_iters: int = 3,
    init_mean: Optional[Array] = None,
    init_std: Any = 0.5,
    beta_elite: Optional[float] = 4.0,
    noise_beta: float = 1.5,
    antithetic: bool = True,
    elite_keep_frac: float = 0.3,
    adaptive_temp: bool = True,
    return_mode: str = "mppi_mean",
    init_elites: Optional[Array] = None,
    n_centers: int = 1,
    init_centers: Optional[Array] = None,
    init_centers_valid: Optional[Array] = None,
    cbo_alpha: float = 6.0,
    cbo_drift: float = 0.4,
    cbo_diffusion: float = 0.35,
    obs_preference: Optional[Array] = None,
    obs_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    bayesian_reward_head: Optional[Tuple[BayesianLinearHeadState, BayesianHeadConfig]] = None,
    risk_fn: Optional[Callable[[PbnImaginationRollout], Array]] = None,
    terminal_value_fn: Optional[Callable[[PbnImaginationRollout], Array]] = None,
    weights: PbnEFEWeights = PbnEFEWeights(),
    hier_state: Optional[PbnMemoryHierarchyState] = None,
    hier_config: Optional[PbnMemoryHierarchyConfig] = None,
    latent_levels: Optional[Sequence[int]] = None,
    rollout_dtype: str = "float32",
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnContinuousPlanResult:
    """Bounded pure-JAX MPPI-iCEM / CBO-MPPI planner for continuous PBN control."""
    act_dim = int(model.config.action_dim)
    if act_dim <= 0:
        raise ValueError("plan_pbn_continuous_efe requires model.config.action_dim > 0")
    h_int = int(horizon)
    wm_precomp = (
        precompute_whitened_query(hier_state.wmcahn, hier_config.wmcahn_config)
        if (hier_state is not None and hier_config is not None and latent_levels is not None)
        else None
    )

    def eval_batch(c_seqs: Array, eval_key: PRNGKeyArray) -> PbnEFEBreakdown:
        p_keys = jr.split(eval_key, c_seqs.shape[0])

        def eval_one(c_seq, k_pol):
            ro = rollout_pbn_imagination(
                model,
                state_init,
                horizon=h_int,
                control_seq=c_seq,
                x_init=x_init,
                n_particles=n_particles,
                mc_dropout=mc_dropout,
                hier_state=hier_state,
                hier_config=hier_config,
                latent_levels=latent_levels,
                wmcahn_precomp=wm_precomp,
                rollout_dtype=rollout_dtype,
                key=k_pol,
            )
            return compute_pbn_efe(
                ro,
                obs_preference=obs_preference,
                obs_pref_precision=obs_pref_precision,
                intero_preference=intero_preference,
                intero_pref_precision=intero_pref_precision,
                bayesian_reward_head=bayesian_reward_head,
                risk_fn=risk_fn,
                terminal_value_fn=terminal_value_fn,
                weights=weights,
            )

        return jax.vmap(eval_one)(c_seqs, p_keys)

    action, mean, std, best_seq, best_efe, plan_centers = _solve_continuous_efe_plan(
        eval_batch,
        horizon=h_int,
        action_dim=act_dim,
        action_low=action_low,
        action_high=action_high,
        n_samples=n_samples,
        n_elites=n_elites,
        n_iters=n_iters,
        init_mean=init_mean,
        init_std=init_std,
        beta_elite=beta_elite,
        min_std=0.05,
        ema_alpha=0.7,
        noise_beta=noise_beta,
        antithetic=antithetic,
        elite_keep_frac=elite_keep_frac,
        adaptive_temp=adaptive_temp,
        return_mode=return_mode,
        init_elites=init_elites,
        n_centers=n_centers,
        init_centers=init_centers,
        init_centers_valid=init_centers_valid,
        cbo_alpha=cbo_alpha,
        cbo_drift=cbo_drift,
        cbo_diffusion=cbo_diffusion,
        return_centers=True,
        key=key,
    )
    return PbnContinuousPlanResult(
        action=action,
        plan_mean=mean,
        plan_std=std,
        best_sequence=best_seq,
        best_efe=best_efe,
        plan_centers=plan_centers,
    )


# --------------------------------------------------------------------------- #
# 4. Zero-Rollout Continual Bayesian Action Controller (Dark-Room Escaping!)
# --------------------------------------------------------------------------- #

class PbnBayesianActionController(eqx.Module):
    r"""Direct zero-rollout continual Active Inference controller on PBN latents.

    Maintains an `(A, len(horizons))` bank of conjugate Normal–Gamma
    `BayesianLinearHeadState`s predicting discounted future outcomes (scalar
    utility or multi-dimensional homeostatic/interoceptive targets) directly
    from PBN's Online-SIGReg isotropic latents $z_t$.

    Selects actions by minimising Expected Free Energy in $\mathcal{O}(A \cdot |\mathcal{H}|)$:
      $$G(a \mid z_t) = \sum_{h \in \mathcal{H}} \gamma^h \Big[
        \operatorname{Risk}_h(z_t, a) - w_{\text{ig}} \operatorname{IG}_{\text{param}, h}(z_t, a)
      \Big]$$
    Because `BayesianLinearHeadState` tracks exact closed-form posterior
    covariance $V_{a, h}$, unfamiliar `(state, action)` regions automatically
    receive high $\operatorname{IG}_{\text{param}} = \frac{d}{2}\log(1 + \phi^\top V \phi)$,
    driving principled exploration without catastrophic forgetting!
    """

    heads: Tuple[Tuple[BayesianLinearHeadState, ...], ...]  # [a][h_idx]
    rf_weight: Optional[Array]                              # (rf_dim, z_dim) or None
    rf_bias: Optional[Array]                                # (rf_dim,) or None
    buffer_z: Array                                         # (cap, z_dim)
    buffer_act: Array                                       # (cap,) int32
    buffer_ep: Array                                        # (cap,) int32
    write_idx: Array                                        # () int32
    count: Array                                            # () int32
    num_actions: int = eqx.field(static=True)
    horizons: Tuple[int, ...] = eqx.field(static=True)
    outcome_dim: int = eqx.field(static=True)
    capacity: int = eqx.field(static=True)
    head_config: BayesianHeadConfig = eqx.field(static=True)


def init_pbn_bayesian_controller(
    latent_dim: int,
    num_actions: int,
    *,
    horizons: Sequence[int] = (1, 2, 4),
    outcome_dim: int = 1,
    use_random_features: bool = True,
    rf_dim: Optional[int] = None,
    forgetting: float = 1.0,
    head_config: Optional[BayesianHeadConfig] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
    dtype=jnp.float32,
) -> PbnBayesianActionController:
    """Initialise a zero-rollout `PbnBayesianActionController`."""
    hs = tuple(sorted({int(h) for h in horizons}))
    if not hs or hs[0] < 1:
        raise ValueError(f"horizons must be positive ints, got {horizons}")
    n_act = int(num_actions)
    z_dim = int(latent_dim)
    if use_random_features:
        f_dim = auto_rf_dim(z_dim) if rf_dim is None else int(rf_dim)
        kw, kb = jr.split(key)
        w_rf = jr.normal(kw, (f_dim, z_dim), dtype=dtype) / math.sqrt(max(z_dim, 1))
        b_rf = jr.uniform(kb, (f_dim,), minval=-0.5, maxval=0.5, dtype=dtype)
    else:
        f_dim = z_dim
        w_rf = None
        b_rf = None

    if head_config is None:
        base_cfg = auto_bayesian_head_config(f_dim)
        eff_cfg = BayesianHeadConfig(
            cov_mode=base_cfg.cov_mode,
            rank=base_cfg.rank,
            prior_precision=base_cfg.prior_precision,
            bias_prior_precision=base_cfg.bias_prior_precision,
            alpha0=base_cfg.alpha0,
            beta0=base_cfg.beta0,
            forgetting=float(forgetting),
            use_bias=base_cfg.use_bias,
        )
    else:
        eff_cfg = head_config

    resolved_cfg = eff_cfg
    bank = []
    for _ in range(n_act):
        row = []
        for _ in hs:
            st, resolved_cfg = init_bayesian_linear_head(f_dim, int(outcome_dim), eff_cfg, dtype=dtype)
            row.append(st)
        bank.append(tuple(row))

    cap = hs[-1] + 1
    return PbnBayesianActionController(
        heads=tuple(bank),
        rf_weight=w_rf,
        rf_bias=b_rf,
        buffer_z=jnp.zeros((cap, z_dim), dtype=dtype),
        buffer_act=jnp.zeros((cap,), dtype=jnp.int32),
        buffer_ep=jnp.full((cap,), -1, dtype=jnp.int32),
        write_idx=jnp.asarray(0, dtype=jnp.int32),
        count=jnp.asarray(0, dtype=jnp.int32),
        num_actions=n_act,
        horizons=hs,
        outcome_dim=int(outcome_dim),
        capacity=cap,
        head_config=resolved_cfg,
    )


def _ctrl_feat(ctrl: PbnBayesianActionController, z: Array) -> Array:
    z1 = jnp.reshape(z, (-1,))
    if ctrl.rf_weight is None:
        return z1
    return jnp.tanh(jnp.matmul(ctrl.rf_weight, z1, precision=_HI) + ctrl.rf_bias)


def select_pbn_bayesian_action(
    ctrl: PbnBayesianActionController,
    z_curr: Array,
    *,
    preference: Optional[Array] = None,
    epistemic_weight: float = 1.0,
    discount: float = 0.95,
    beta: float = 4.0,
    deterministic: bool = True,
    key: Optional[PRNGKeyArray] = None,
) -> Tuple[Array, Array, Array, Array]:
    """Select an action via direct multi-horizon Active Inference EFE.

    When `preference=None`, treats predicted `outcome` as scalar utility to
    maximise (Risk = `-mean`). When `preference` is supplied, minimises
    squared preference mismatch `0.5 * mean((mean - pref)^2 + epistemic_var)`.

    Returns:
        `(action, action_probs, efe_per_action, param_ig_per_action)`.
    """
    phi = _ctrl_feat(ctrl, z_curr)
    efes = []
    igs = []
    for a in range(ctrl.num_actions):
        g_a = jnp.asarray(0.0, dtype=phi.dtype)
        ig_a = jnp.asarray(0.0, dtype=phi.dtype)
        for h_idx, h in enumerate(ctrl.horizons):
            w_h = float(discount) ** h
            bp = predict_bayesian_linear_head(ctrl.heads[a][h_idx], phi, ctrl.head_config)
            if preference is None:
                risk_h = -jnp.mean(bp.mean)
            else:
                pref = jnp.reshape(jnp.asarray(preference, dtype=phi.dtype), (-1,))
                risk_h = 0.5 * jnp.mean((bp.mean - pref) ** 2 + bp.epistemic_var)
            g_a = g_a + w_h * (risk_h - float(epistemic_weight) * bp.param_ig)
            ig_a = ig_a + w_h * bp.param_ig
        efes.append(g_a)
        igs.append(ig_a)
    efe_arr = jnp.stack(efes)
    ig_arr = jnp.stack(igs)
    probs = jax.nn.softmax(-float(beta) * efe_arr)
    if deterministic or key is None:
        act = jnp.argmax(probs).astype(jnp.int32)
    else:
        act = jr.categorical(key, jnp.log(jnp.maximum(probs, 1e-8))).astype(jnp.int32)
    return act, probs, efe_arr, ig_arr


def update_pbn_bayesian_controller(
    ctrl: PbnBayesianActionController,
    z_curr: Array,
    action_taken: Array,
    outcome_curr: Array,
    *,
    episode_id: Array = jnp.asarray(0, dtype=jnp.int32),
) -> PbnBayesianActionController:
    """Zero-leakage online delayed conjugate RLS update on `(z_{t-h}, a_{t-h}) -> outcome_t`."""
    cap = ctrl.capacity
    ep = jnp.asarray(episode_id, dtype=jnp.int32)
    y = jnp.reshape(jnp.asarray(outcome_curr, dtype=z_curr.dtype), (ctrl.outcome_dim,))
    act_i = jnp.asarray(action_taken, dtype=jnp.int32)

    new_bank = []
    for a in range(ctrl.num_actions):
        new_row = []
        for h_idx, h in enumerate(ctrl.horizons):
            anc_slot = (ctrl.write_idx - h) % cap
            valid = (ctrl.count >= h) & (ctrl.buffer_ep[anc_slot] == ep) & (ctrl.buffer_act[anc_slot] == a)
            phi_anc = _ctrl_feat(ctrl, ctrl.buffer_z[anc_slot])
            upd = update_bayesian_linear_head(ctrl.heads[a][h_idx], phi_anc, y, ctrl.head_config)
            gated = jax.tree_util.tree_map(lambda u, c: jnp.where(valid, u, c), upd, ctrl.heads[a][h_idx])
            new_row.append(gated)
        new_bank.append(tuple(new_row))

    w_idx = ctrl.write_idx
    return eqx.tree_at(
        lambda c: (c.heads, c.buffer_z, c.buffer_act, c.buffer_ep, c.write_idx, c.count),
        ctrl,
        (
            tuple(new_bank),
            ctrl.buffer_z.at[w_idx].set(jax.lax.stop_gradient(jnp.reshape(z_curr, (-1,)))),
            ctrl.buffer_act.at[w_idx].set(act_i),
            ctrl.buffer_ep.at[w_idx].set(ep),
            (w_idx + jnp.asarray(1, dtype=jnp.int32)) % cap,
            jnp.minimum(ctrl.count + jnp.asarray(1, dtype=jnp.int32), jnp.asarray(cap, dtype=jnp.int32)),
        ),
    )
