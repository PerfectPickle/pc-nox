r"""pbn/latent_aif.py

Latent-Space Ensemble Imagination, Epistemic/Aleatoric Disentangled Expected
Free Energy (EFE), Multi-Horizon Shortcut Fusion, Amortised Active Inference
(EFE -> Habit Distillation), and Latent-First PBN Belief Extraction.

Designed to overcome the key bottlenecks of pixel-space MC-dropout rollouts in
general-purpose online learning agents:
  1. **Zero Pixel-Blur Compounding (`PbnLatentDynamicsEnsemble`):**
     Rolls out candidate policies entirely inside PBN's compact, isotropic
     Online-SIGReg latent space `(z_dim,)` (5--10x faster and sharper over long
     horizons $H = 5\text{--}16$).
  2. **True Epistemic vs. Aleatoric Disentanglement (Escaping the Noisy TV):**
     An online-trained $E$-member bootstrapped residual MLP ensemble predicts
     both next latent $\hat{z}'^{(e)}$, interoception $\hat{\iota}'^{(e)}$, and
     heteroscedastic aleatoric variance $\hat{\sigma}_{\text{alea}}^{2,(e)}$:
       * Unvisited `(z, u)` regions -> high ensemble disagreement $\operatorname{Var}_e[\hat{z}'^{(e)}]$
         -> high BALD epistemic IG.
       * Visited stochastic regions ("noisy TV") -> members agree on the mean
         while inflating $\hat{\sigma}_{\text{alea}}^2$ -> low epistemic IG and
         high ambiguity penalty!
  3. **Multi-Horizon Shortcut Fusion (`PbnMultiHorizonState` inside EFE):**
     Evaluates `predict_pbn_multihorizon` at the terminal imagined latent $z_H$
     to supply compounding-free far-horizon pragmatic risk and Bayesian `param_ig`.
  4. **Amortised Active Inference (`distill_efe_to_discrete_habit` &
     `distill_efe_to_continuous_habit`):**
     Distills System-2 EFE posteriors $q_{\text{EFE}}(a_0)$ directly into
     System-1 habitual policies with an EMA KL trust region.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from pc_nox.memory.product_key import query_product_key_memory
from pc_nox.memory.titans_hope import query_titans_hope_memory
from pc_nox.memory.whitened_sequence import (
    PrecomputedWhitenedQuery,
    precompute_whitened_query,
    query_whitened_sequence_memory_precomputed,
)
from pc_nox.models.graph.bayesian_heads import (
    BayesianHeadConfig,
    BayesianLinearHeadState,
    predict_bayesian_linear_head,
)
from pc_nox.models.graph.multihorizon import pool_spatial_target
from pc_nox.models.graph.policy import (
    BayesianContinuousHabitualPolicyConfig,
    BayesianContinuousHabitualPolicyState,
    BayesianHabitualPolicyConfig,
    BayesianHabitualPolicyState,
    DiscreteCEMState,
    enumerate_discrete_sequences,
    init_discrete_cem_state,
    sequences_to_control,
    shift_discrete_cem_state,
)

from .agentic import (
    PbnMultiHorizonState,
    _solve_continuous_efe_plan,
    _solve_discrete_efe_plan,
    predict_pbn_multihorizon,
)
from .memory_hierarchy import (
    PbnMemoryHierarchyConfig,
    PbnMemoryHierarchyState,
    build_pbn_memory_key,
)

_HI = jax.lax.Precision.HIGHEST
_TWO_PI_E = 2.0 * math.pi * math.e


# --------------------------------------------------------------------------- #
# 1. Latent-First PBN Belief Extraction
# --------------------------------------------------------------------------- #

def extract_pbn_latent_belief(
    pbn_latent: Array,
    *,
    obs_err: Optional[Array] = None,
    log_prec: Optional[Array] = None,
    intero: Optional[Array] = None,
    err_pool_shape: Tuple[int, int] = (4, 4),
    latent_scale: float = 1.0,
) -> Array:
    r"""Extract a compact, resolution-invariant, PBN-native belief vector.

    Unlike `extract_pbn_belief` (which passes large downsampled RGB patches to
    the policy), `extract_pbn_latent_belief` centres the policy on PBN's learned
    multi-timescale Online-SIGReg latents:
      1. RMS-normalised `pbn_latent` (scaled by `latent_scale`),
      2. Optional compact pooled luminance sensory prediction error (`err_pool_shape`,
         default `4x4` = 16-D for 3-D frames, or direct vector for 1-D),
      3. Optional precision/uncertainty summary (`[mean(log_prec), std(log_prec)]`),
      4. Optional homeostatic `intero` vector.
    """
    z = jnp.asarray(pbn_latent, dtype=jnp.float32).reshape(-1)
    z_rms = jnp.sqrt(jnp.mean(z * z) + jnp.asarray(1e-4, dtype=jnp.float32))
    parts = [float(latent_scale) * (z / z_rms)]

    if obs_err is not None:
        e = jnp.asarray(obs_err, dtype=jnp.float32)
        if e.ndim == 3:
            if e.shape[0] == 3:
                gw = jnp.asarray([0.299, 0.587, 0.114], dtype=jnp.float32)
                e_lum = jnp.tensordot(gw, e, axes=([0], [0]))[None, :, :]
            else:
                e_lum = jnp.mean(e, axis=0, keepdims=True)
            e_part = pool_spatial_target(e_lum, err_pool_shape).reshape(-1)
        else:
            e_part = e.reshape(-1)
        parts.append(e_part)

    if log_prec is not None:
        lp = jnp.asarray(log_prec, dtype=jnp.float32).reshape(-1)
        parts.append(jnp.stack([jnp.mean(lp), jnp.std(lp)], axis=0))

    if intero is not None:
        parts.append(jnp.asarray(intero, dtype=jnp.float32).reshape(-1))

    return jnp.concatenate(parts, axis=0)


# --------------------------------------------------------------------------- #
# 2. Online E-Member Latent Dynamics & Interoception Ensemble
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PbnLatentEnsembleConfig:
    """Configuration for `PbnLatentDynamicsEnsemble`.

    Attributes:
        n_members: Number of independent ensemble members $E \\ge 2$ (default 4).
        hidden_dim: Hidden width of each member's residual RMSNorm+SiLU MLP.
        lr: Online AdamW learning rate.
        weight_decay: L2 weight decay for ensemble regularisation.
        grad_clip: Global gradient clip norm per online tick.
        intero_loss_weight: Relative weight on interoceptive prediction MSE.
        var_min: Lower bound on predicted heteroscedastic aleatoric variance.
        var_max: Upper bound on predicted heteroscedastic aleatoric variance.
        var_init: Initial aleatoric variance at step 0.
        bootstrap_prob: Bernoulli bootstrap mask probability per member per tick
            (diversifies members online so epistemic disagreement stays calibrated).
        residual_latent: If True, predicts $\\hat{z}' = z + \\Delta z(z, u)$.
        max_latent_rms: Optional smooth RMS ceiling on predicted `z_next` (default
            `4.0`, matching Online SIGReg's $\\mathcal{N}(0, I)$ shell where typical
            RMS is ~1.0). Prevents unbounded open-loop drift over long rollouts while
            acting as a near-exact identity inside the normal operating range.
            Set `<= 0` to disable.
        replay_capacity: Fixed capacity of the internal Vitter reservoir buffer
            storing past latent transitions `(z_prev, u, z_curr, intero)` to prevent
            catastrophic forgetting when an agent dwells in one region (e.g. corner
            pinning in continuous control). Set `0` to disable.
        replay_batch_size: Number of replayed transitions mixed into each online
            ensemble update when `replay_capacity > 0`.
        replay_weight: Relative loss weight on replayed transitions vs live tick.
    """

    n_members: int = 4
    hidden_dim: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    intero_loss_weight: float = 2.0
    var_min: float = 1e-3
    var_max: float = 4.0
    var_init: float = 0.05
    bootstrap_prob: float = 0.85
    residual_latent: bool = True
    max_latent_rms: float = 4.0
    replay_capacity: int = 256
    replay_batch_size: int = 4
    replay_weight: float = 0.5

    def __post_init__(self):
        if self.n_members < 2:
            raise ValueError(f"n_members must be >= 2 for epistemic disagreement, got {self.n_members}")
        if self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {self.hidden_dim}")
        if not (0.0 < self.var_min < self.var_init < self.var_max):
            raise ValueError(
                f"must satisfy 0 < var_min < var_init < var_max, "
                f"got ({self.var_min}, {self.var_init}, {self.var_max})"
            )
        if not (0.1 <= self.bootstrap_prob <= 1.0):
            raise ValueError(f"bootstrap_prob must be in [0.1, 1.0], got {self.bootstrap_prob}")


class _LatentDynamicsMember(eqx.Module):
    """Single residual MLP ensemble member predicting `(z_next, log_var, intero_next)`."""

    w1: Array
    b1: Array
    w2: Array
    b2: Array
    w_dz: Array
    b_dz: Array
    w_lv: Array
    b_lv: Array
    w_int: Optional[Array]
    b_int: Optional[Array]
    log_var_min: float = eqx.field(static=True)
    log_var_max: float = eqx.field(static=True)
    residual_latent: bool = eqx.field(static=True)
    max_latent_rms: float = eqx.field(static=True)

    def __init__(
        self,
        z_dim: int,
        action_dim: int,
        intero_dim: int,
        hidden_dim: int,
        *,
        var_min: float,
        var_max: float,
        var_init: float,
        residual_latent: bool,
        max_latent_rms: float = 4.0,
        key: PRNGKeyArray,
    ):
        in_d = int(z_dim) + int(action_dim)
        h_d = int(hidden_dim)
        k1, k2, k3, k4, k5 = jr.split(key, 5)
        s1 = 1.0 / math.sqrt(max(in_d, 1))
        s2 = 1.0 / math.sqrt(max(h_d, 1))
        self.w1 = jr.normal(k1, (h_d, in_d), dtype=jnp.float32) * s1
        self.b1 = jnp.zeros((h_d,), dtype=jnp.float32)
        self.w2 = jr.normal(k2, (h_d, h_d), dtype=jnp.float32) * s2
        self.b2 = jnp.zeros((h_d,), dtype=jnp.float32)
        # Small randomised output weights -> diverse prior functions on unvisited states!
        self.w_dz = jr.normal(k3, (z_dim, h_d), dtype=jnp.float32) * (0.25 * s2)
        self.b_dz = jnp.zeros((z_dim,), dtype=jnp.float32)

        lv_min = math.log(var_min)
        lv_max = math.log(var_max)
        lv_init = math.log(var_init)
        frac = min(max((lv_init - lv_min) / (lv_max - lv_min), 1e-5), 1.0 - 1e-5)
        lv_bias = math.log(frac / (1.0 - frac))
        self.w_lv = jr.normal(k4, (z_dim, h_d), dtype=jnp.float32) * (0.05 * s2)
        self.b_lv = jnp.full((z_dim,), lv_bias, dtype=jnp.float32)

        if intero_dim > 0:
            self.w_int = jr.normal(k5, (intero_dim, h_d), dtype=jnp.float32) * (0.15 * s2)
            self.b_int = jnp.zeros((intero_dim,), dtype=jnp.float32)
        else:
            self.w_int = None
            self.b_int = None
        self.log_var_min = float(lv_min)
        self.log_var_max = float(lv_max)
        self.residual_latent = bool(residual_latent)
        self.max_latent_rms = float(max_latent_rms)

    def __call__(self, z: Array, u: Optional[Array]) -> Tuple[Array, Array, Array]:
        inp = jnp.concatenate([z, u], axis=0) if (u is not None and u.size > 0) else z
        h = jnp.matmul(self.w1, inp, precision=_HI) + self.b1
        h = h * jax.lax.rsqrt(jnp.mean(h * h) + jnp.asarray(1e-5, dtype=z.dtype))
        h = jax.nn.silu(h)
        h2 = jnp.matmul(self.w2, h, precision=_HI) + self.b2
        h2 = h2 * jax.lax.rsqrt(jnp.mean(h2 * h2) + jnp.asarray(1e-5, dtype=z.dtype))
        h = h + jax.nn.silu(h2)

        dz = jnp.matmul(self.w_dz, h, precision=_HI) + self.b_dz
        z_next = (z + dz) if self.residual_latent else dz
        if self.max_latent_rms > 0.0:
            cap = jnp.asarray(self.max_latent_rms, dtype=z.dtype)
            rms = jnp.sqrt(jnp.mean(z_next * z_next) + jnp.asarray(1e-8, dtype=z.dtype))
            rms_capped = cap - jax.nn.softplus(4.0 * (cap - rms)) * 0.25
            z_next = z_next * (rms_capped / rms)
        lv_raw = jnp.matmul(self.w_lv, h, precision=_HI) + self.b_lv
        log_var = self.log_var_min + (self.log_var_max - self.log_var_min) * jax.nn.sigmoid(lv_raw)
        if self.w_int is not None and self.b_int is not None:
            intero_pred = jnp.matmul(self.w_int, h, precision=_HI) + self.b_int
        else:
            intero_pred = jnp.zeros((0,), dtype=z.dtype)
        return z_next, log_var, intero_pred


class PbnLatentDynamicsEnsemble(eqx.Module):
    """Vectorised $E$-member online latent dynamics + interoception ensemble (pure JAX PyTree)."""

    members: _LatentDynamicsMember  # batched along axis 0 with leading size E
    opt_state: Any
    steps: Array                    # () int32
    rep_zp: Array                   # (C, z_dim) reservoir prev latents
    rep_u: Array                    # (C, max(action_dim, 1)) reservoir actions
    rep_zc: Array                   # (C, z_dim) reservoir next latents
    rep_int: Array                  # (C, max(intero_dim, 1)) reservoir interos
    rep_has_int: Array              # (C,) bool
    rep_valid: Array                # (C,) bool
    rep_seen: Array                 # () int32 total transitions seen
    z_dim: int = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    intero_dim: int = eqx.field(static=True)
    config: PbnLatentEnsembleConfig = eqx.field(static=True)


def _make_ensemble_optim(config: PbnLatentEnsembleConfig) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(float(config.grad_clip)),
        optax.adamw(float(config.lr), weight_decay=float(config.weight_decay)),
    )


def init_pbn_latent_ensemble(
    z_dim: int,
    action_dim: int = 0,
    intero_dim: int = 0,
    *,
    config: PbnLatentEnsembleConfig = PbnLatentEnsembleConfig(),
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnLatentDynamicsEnsemble:
    """Initialise an $E$-member `PbnLatentDynamicsEnsemble` with diverse random priors."""
    keys = jr.split(key, int(config.n_members))

    def _build_one(k):
        return _LatentDynamicsMember(
            int(z_dim),
            int(action_dim),
            int(intero_dim),
            int(config.hidden_dim),
            var_min=config.var_min,
            var_max=config.var_max,
            var_init=config.var_init,
            residual_latent=config.residual_latent,
            max_latent_rms=config.max_latent_rms,
            key=k,
        )

    members = jax.vmap(_build_one)(keys)
    optim = _make_ensemble_optim(config)
    opt_state = optim.init(eqx.filter(members, eqx.is_array))
    cap = max(0, int(config.replay_capacity))
    u_buf_d = max(int(action_dim), 1)
    i_buf_d = max(int(intero_dim), 1)
    return PbnLatentDynamicsEnsemble(
        members=members,
        opt_state=opt_state,
        steps=jnp.asarray(0, dtype=jnp.int32),
        rep_zp=jnp.zeros((cap, int(z_dim)), dtype=jnp.float32),
        rep_u=jnp.zeros((cap, u_buf_d), dtype=jnp.float32),
        rep_zc=jnp.zeros((cap, int(z_dim)), dtype=jnp.float32),
        rep_int=jnp.zeros((cap, i_buf_d), dtype=jnp.float32),
        rep_has_int=jnp.zeros((cap,), dtype=jnp.bool_),
        rep_valid=jnp.zeros((cap,), dtype=jnp.bool_),
        rep_seen=jnp.asarray(0, dtype=jnp.int32),
        z_dim=int(z_dim),
        action_dim=int(action_dim),
        intero_dim=int(intero_dim),
        config=config,
    )


def predict_pbn_latent_ensemble(
    ens: PbnLatentDynamicsEnsemble,
    z: Array,
    control: Optional[Array] = None,
) -> Tuple[Array, Array, Array]:
    """Evaluate all $E$ members in parallel -> `(z_next_E, alea_var_E, intero_E)`."""
    z_in = jnp.reshape(jnp.asarray(z, dtype=jnp.float32), (ens.z_dim,))
    if ens.action_dim > 0:
        u_in = (
            jnp.zeros((ens.action_dim,), dtype=jnp.float32)
            if control is None
            else jnp.reshape(jnp.asarray(control, dtype=jnp.float32), (ens.action_dim,))
        )
    else:
        u_in = None

    z_e, lv_e, int_e = jax.vmap(lambda mem: mem(z_in, u_in))(ens.members)
    return z_e, jnp.exp(lv_e), int_e


def update_pbn_latent_ensemble(
    ens: PbnLatentDynamicsEnsemble,
    z_prev: Array,
    z_curr: Array,
    *,
    control: Optional[Array] = None,
    intero_target: Optional[Array] = None,
    should_update: Any = True,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[PbnLatentDynamicsEnsemble, Dict[str, Array]]:
    """Online $B=1, T=1$ bootstrapped heteroscedastic NLL update on `(z_prev, u) -> (z_curr, intero)`."""
    zp = jax.lax.stop_gradient(jnp.reshape(jnp.asarray(z_prev, dtype=jnp.float32), (ens.z_dim,)))
    zc = jax.lax.stop_gradient(jnp.reshape(jnp.asarray(z_curr, dtype=jnp.float32), (ens.z_dim,)))
    if ens.action_dim > 0:
        u_in = (
            jnp.zeros((ens.action_dim,), dtype=jnp.float32)
            if control is None
            else jax.lax.stop_gradient(jnp.reshape(jnp.asarray(control, dtype=jnp.float32), (ens.action_dim,)))
        )
    else:
        u_in = None

    has_int = ens.intero_dim > 0 and intero_target is not None
    i_tgt = (
        jax.lax.stop_gradient(jnp.reshape(jnp.asarray(intero_target, dtype=jnp.float32), (ens.intero_dim,)))
        if has_int
        else None
    )

    e_cnt = int(ens.config.n_members)
    k_boot, k_rsamp, k_rwrite = jr.split(key, 3)
    mask_raw = jr.bernoulli(k_boot, float(ens.config.bootstrap_prob), shape=(e_cnt,)).astype(jnp.float32)
    # Guarantee at least one member updates even on rare all-zero draws
    boot_w = jnp.where(jnp.sum(mask_raw) > 0.5, mask_raw, jnp.ones((e_cnt,), dtype=jnp.float32))

    cap = int(ens.config.replay_capacity)
    rb = int(ens.config.replay_batch_size)
    use_replay = (cap > 0) and (rb > 0) and (float(ens.config.replay_weight) > 0.0)
    if use_replay:
        n_valid = jnp.sum(ens.rep_valid.astype(jnp.int32))
        upper = jnp.maximum(n_valid, jnp.asarray(1, dtype=jnp.int32))
        r_idx = jr.randint(k_rsamp, (rb,), 0, upper)
        r_zp = ens.rep_zp[r_idx]                              # (B, z_dim)
        r_u = ens.rep_u[r_idx, : ens.action_dim] if ens.action_dim > 0 else None
        r_zc = ens.rep_zc[r_idx]                              # (B, z_dim)
        r_int = ens.rep_int[r_idx, : ens.intero_dim] if ens.intero_dim > 0 else None
        r_has_int = ens.rep_has_int[r_idx].astype(jnp.float32)  # (B,)
        r_mask = ens.rep_valid[r_idx].astype(jnp.float32)       # (B,)

    def _single_transition_e_loss(members, z_in, u_arg, z_tgt, int_tgt, int_valid_f):
        z_pred, lv_pred, int_pred = jax.vmap(lambda m: m(z_in, u_arg))(members)
        var_pred = jnp.exp(lv_pred)
        sq_err = (z_pred - z_tgt[None, :]) ** 2
        nll_e = 0.5 * jnp.mean(sq_err / var_pred + lv_pred, axis=-1)  # (E,)
        if ens.intero_dim > 0 and int_tgt is not None:
            int_mse_e = jnp.mean((int_pred - int_tgt[None, :]) ** 2, axis=-1) * int_valid_f
            tot_e = nll_e + float(ens.config.intero_loss_weight) * int_mse_e
        else:
            int_mse_e = jnp.zeros((e_cnt,), dtype=jnp.float32)
            tot_e = nll_e
        return tot_e, z_pred, var_pred, int_mse_e

    def loss_fn(members):
        tot_e, z_pred, var_pred, int_mse_e = _single_transition_e_loss(
            members, zp, u_in, zc, i_tgt, jnp.asarray(1.0 if has_int else 0.0, dtype=jnp.float32)
        )
        live_loss = jnp.sum(boot_w * tot_e) / jnp.maximum(jnp.sum(boot_w), 1.0)

        if use_replay:
            def _eval_rep(zp_b, u_b, zc_b, int_b, hi_b):
                te, _, _, _ = _single_transition_e_loss(members, zp_b, u_b, zc_b, int_b, hi_b)
                return jnp.sum(boot_w * te) / jnp.maximum(jnp.sum(boot_w), 1.0)

            rep_losses = jax.vmap(
                _eval_rep,
                in_axes=(0, 0 if r_u is not None else None, 0, 0 if r_int is not None else None, 0),
            )(r_zp, r_u, r_zc, r_int, r_has_int)
            r_denom = jnp.sum(r_mask)
            rep_loss = jnp.where(
                r_denom > 0.5,
                jnp.sum(r_mask * rep_losses) / jnp.maximum(r_denom, 1.0),
                jnp.asarray(0.0, dtype=jnp.float32),
            )
            loss = live_loss + float(ens.config.replay_weight) * rep_loss
        else:
            loss = live_loss

        mean_pred = jnp.mean(z_pred, axis=0)
        ep_var = jnp.mean(jnp.var(z_pred, axis=0))
        al_var = jnp.mean(var_pred)
        return loss, (
            jnp.mean((mean_pred - zc) ** 2),
            jnp.mean(int_mse_e),
            ep_var,
            al_var,
        )

    (loss_val, (lat_mse, int_mse, ep_var, al_var)), grads = eqx.filter_value_and_grad(
        loss_fn, has_aux=True
    )(ens.members)

    optim = _make_ensemble_optim(ens.config)
    params = eqx.filter(ens.members, eqx.is_array)
    updates, opt_cand = optim.update(grads, ens.opt_state, params)
    members_cand = eqx.apply_updates(ens.members, updates)

    gate = jnp.asarray(should_update, dtype=jnp.bool_)
    members_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(gate, a, b) if eqx.is_array(a) else a,
        members_cand,
        ens.members,
    )
    opt_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(gate, a, b) if eqx.is_array(a) else a,
        opt_cand,
        ens.opt_state,
    )

    # Unbiased Vitter reservoir write of current transition
    if cap > 0:
        seen = ens.rep_seen
        is_filling = seen < jnp.asarray(cap, dtype=jnp.int32)
        rand_slot = jr.randint(k_rwrite, (), 0, jnp.maximum(seen + 1, jnp.asarray(1, dtype=jnp.int32)))
        do_write = gate & (is_filling | (rand_slot < jnp.asarray(cap, dtype=jnp.int32)))
        slot = jnp.where(is_filling, seen, jnp.minimum(rand_slot, jnp.asarray(cap - 1, dtype=jnp.int32)))
        u_pad = (
            u_in
            if (ens.action_dim > 0 and u_in is not None)
            else jnp.zeros((1,), dtype=jnp.float32)
        )
        i_pad = (
            i_tgt
            if (has_int and i_tgt is not None)
            else jnp.zeros((max(ens.intero_dim, 1),), dtype=jnp.float32)
        )
        rep_zp_n = jnp.where(do_write, ens.rep_zp.at[slot].set(zp), ens.rep_zp)
        rep_u_n = jnp.where(do_write, ens.rep_u.at[slot].set(u_pad), ens.rep_u)
        rep_zc_n = jnp.where(do_write, ens.rep_zc.at[slot].set(zc), ens.rep_zc)
        rep_int_n = jnp.where(do_write, ens.rep_int.at[slot].set(i_pad), ens.rep_int)
        rep_has_int_n = jnp.where(do_write, ens.rep_has_int.at[slot].set(jnp.asarray(has_int)), ens.rep_has_int)
        rep_valid_n = jnp.where(do_write, ens.rep_valid.at[slot].set(jnp.asarray(True)), ens.rep_valid)
        rep_seen_n = ens.rep_seen + gate.astype(jnp.int32)
    else:
        rep_zp_n, rep_u_n, rep_zc_n = ens.rep_zp, ens.rep_u, ens.rep_zc
        rep_int_n, rep_has_int_n, rep_valid_n, rep_seen_n = (
            ens.rep_int, ens.rep_has_int, ens.rep_valid, ens.rep_seen
        )

    ens_next = PbnLatentDynamicsEnsemble(
        members=members_next,
        opt_state=opt_next,
        steps=ens.steps + gate.astype(jnp.int32),
        rep_zp=rep_zp_n,
        rep_u=rep_u_n,
        rep_zc=rep_zc_n,
        rep_int=rep_int_n,
        rep_has_int=rep_has_int_n,
        rep_valid=rep_valid_n,
        rep_seen=rep_seen_n,
        z_dim=ens.z_dim,
        action_dim=ens.action_dim,
        intero_dim=ens.intero_dim,
        config=ens.config,
    )
    info = {
        "ens_loss": jnp.where(gate, loss_val, jnp.asarray(0.0, dtype=jnp.float32)),
        "ens_lat_mse": jnp.where(gate, lat_mse, jnp.asarray(0.0, dtype=jnp.float32)),
        "ens_intero_mse": jnp.where(gate, int_mse, jnp.asarray(0.0, dtype=jnp.float32)),
        "ens_epistemic_var": ep_var,
        "ens_aleatoric_var": al_var,
    }
    return ens_next, info


# --------------------------------------------------------------------------- #
# 3. Fast Latent-Space Imagination Rollout & Full-Spectrum EFE
# --------------------------------------------------------------------------- #

class PbnLatentRollout(NamedTuple):
    """Multi-member latent-space open-loop imagination rollout (with optional decoded obs)."""

    latent_particles: Array           # (E, H, z_dim)
    latent_mean: Array                # (H, z_dim)
    latent_epistemic_var: Array       # (H, z_dim) ensemble disagreement
    latent_aleatoric_var: Array       # (H, z_dim) mean predicted aleatoric variance
    intero_particles: Optional[Array] = None  # (E, H, intero_dim)
    intero_mean: Optional[Array] = None       # (H, intero_dim)
    intero_epistemic_var: Optional[Array] = None  # (H, intero_dim)
    obs_mean: Optional[Array] = None          # (H, *obs_shape) decoded obs in hybrid space


def rollout_pbn_latent_imagination(
    ens: PbnLatentDynamicsEnsemble,
    z_init: Array,
    *,
    horizon: int,
    control_seq: Optional[Array] = None,
    hier_state: Optional[PbnMemoryHierarchyState] = None,
    hier_config: Optional[PbnMemoryHierarchyConfig] = None,
    model_for_key=None,
    obs_decoder_fn: Optional[Callable[[Array], Array]] = None,
    wmcahn_precomp: Optional[PrecomputedWhitenedQuery] = None,
) -> PbnLatentRollout:
    """Fast $E$-particle open-loop imagination rollout strictly inside PBN's latent space.

    Optionally fuses trusted Tier-2 / Tier-2.5 / Tier-3 memory recalls in latent
    space when `hier_state` + `hier_config` + `model_for_key` are supplied.
    """
    h_int = int(horizon)
    if h_int < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    z0 = jnp.reshape(jnp.asarray(z_init, dtype=jnp.float32), (ens.z_dim,))
    e_cnt = int(ens.config.n_members)
    z_e0 = jnp.broadcast_to(z0[None, :], (e_cnt, ens.z_dim))

    if control_seq is None:
        ctrl_arr = (
            jnp.zeros((h_int, ens.action_dim), dtype=jnp.float32)
            if ens.action_dim > 0
            else jnp.zeros((h_int, 0), dtype=jnp.float32)
        )
    else:
        ctrl_arr = jnp.asarray(control_seq, dtype=jnp.float32)

    use_hier = (
        (hier_state is not None)
        and (hier_config is not None)
        and (model_for_key is not None)
        and (hier_state.prev_z.shape[0] == ens.z_dim)
    )
    if use_hier:
        t3_warmup = hier_state.tier3_hit_count < jnp.asarray(2, dtype=jnp.int32)
        t3_base_ok = t3_warmup | (hier_state.tier3_hit_err_ewma <= hier_state.tier1_on_t3_err_ewma * 1.05)
        t2_ok = jnp.asarray(hier_config.enable_titans_hope) & (
            hier_state.tier2_lat_err_ewma <= hier_state.tier1_lat_err_ewma * 1.05
        )
        use_pk = bool(hier_config.enable_product_key and hier_state.product_key is not None)
        t25_ok = (
            (hier_state.product_key.steps >= jnp.asarray(2, dtype=jnp.int32))
            & (hier_state.tier25_lat_err_ewma <= hier_state.tier1_lat_err_ewma * 1.05)
            if use_pk
            else jnp.asarray(False)
        )
        h_vec0 = hier_state.prev_h
        eff_wm_precomp = (
            wmcahn_precomp
            if wmcahn_precomp is not None
            else precompute_whitened_query(hier_state.wmcahn, hier_config.wmcahn_config)
        )
    else:
        t3_base_ok = jnp.asarray(False)
        t2_ok = jnp.asarray(False)
        use_pk = False
        t25_ok = jnp.asarray(False)
        h_vec0 = None
        eff_wm_precomp = None

    def scan_body(z_e_prev, inp):
        u_step, step_idx = inp
        u_in = u_step if ens.action_dim > 0 else None
        z_next_e, lv_e, int_e = jax.vmap(lambda mem, ze: mem(ze, u_in))(ens.members, z_e_prev)
        alea_e = jnp.exp(lv_e)

        if use_hier:
            # When the memory key includes recurrent state `h_vec`, `h_vec0` is only phase-valid
            # at rollout step 0 (at h > 0, z has advanced while h_vec0 is frozen at t-1).
            has_h_in_key = bool(hier_config.include_memory_state_in_key and h_vec0 is not None and h_vec0.size > 0)
            step_mem_ok = (step_idx == 0) if has_h_in_key else jnp.asarray(True)
            z_mean_prev = jnp.mean(z_e_prev, axis=0)
            mkey = build_pbn_memory_key(z_mean_prev, u_in, model_for_key, hier_config, h_vec=h_vec0)
            t3 = query_whitened_sequence_memory_precomputed(
                hier_state.wmcahn, eff_wm_precomp, mkey, hier_config.wmcahn_config
            )
            t2 = query_titans_hope_memory(hier_state.titans, mkey, hier_config.titans_config)
            pk = (
                query_product_key_memory(hier_state.product_key, mkey, hier_config.product_key_config)
                if use_pk
                else None
            )
            u_t3 = step_mem_ok & jnp.asarray(hier_config.enable_wmcahn) & t3.hit & (
                t3_base_ok if hier_config.adaptive_tier3_trust else jnp.asarray(True)
            )
            u_t25 = step_mem_ok & (~u_t3) & t25_ok
            u_t2 = step_mem_ok & (~u_t3) & (~u_t25) & t2_ok & t2.ready
            z_rec = jnp.where(u_t3, t3.value, jnp.where(u_t25, pk.value if pk is not None else t2.value, t2.value))
            b_val = jnp.where(u_t3, 0.35, jnp.where(u_t25 | u_t2, 0.20, 0.0))
            z_next_e = (1.0 - b_val) * z_next_e + b_val * z_rec[None, :]

        return z_next_e, (z_next_e, alea_e, int_e)

    _, (z_traj, alea_traj, int_traj) = jax.lax.scan(
        scan_body, z_e0, (ctrl_arr, jnp.arange(h_int, dtype=jnp.int32))
    )
    # Transpose (H, E, D) -> (E, H, D)
    z_p = jnp.swapaxes(z_traj, 0, 1)
    alea_p = jnp.swapaxes(alea_traj, 0, 1)
    int_p = jnp.swapaxes(int_traj, 0, 1)

    z_mean = jnp.mean(z_p, axis=0)
    z_ep_var = jnp.var(z_p, axis=0)
    z_al_mean = jnp.mean(alea_p, axis=0)

    has_int = ens.intero_dim > 0
    obs_dec = jax.vmap(obs_decoder_fn)(z_mean) if obs_decoder_fn is not None else None
    return PbnLatentRollout(
        latent_particles=z_p,
        latent_mean=z_mean,
        latent_epistemic_var=z_ep_var,
        latent_aleatoric_var=z_al_mean,
        intero_particles=int_p if has_int else None,
        intero_mean=jnp.mean(int_p, axis=0) if has_int else None,
        intero_epistemic_var=jnp.var(int_p, axis=0) if has_int else None,
        obs_mean=obs_dec,
    )


@dataclass(frozen=True)
class PbnLatentEFEWeights:
    """Weights for full-spectrum latent Active Inference EFE."""

    risk: float = 1.0
    ambiguity: float = 0.25
    epistemic_ig: float = 1.0
    param_ig: float = 1.0
    mh_shortcut_weight: float = 0.5
    discount: float = 0.95
    aleatoric_eps: float = 1e-4


class PbnLatentEFEBreakdown(NamedTuple):
    """Interpretable latent-space Active Inference EFE decomposition."""

    total_efe: Array
    risk: Array
    ambiguity: Array
    epistemic_ig: Array
    param_ig: Array
    mh_cost: Array
    terminal_cost: Array


def compute_pbn_latent_efe(
    rollout: PbnLatentRollout,
    *,
    latent_preference: Optional[Array] = None,
    latent_pref_precision: float = 1.0,
    obs_preference: Optional[Array] = None,
    obs_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    bayesian_reward_head: Optional[Tuple[BayesianLinearHeadState, BayesianHeadConfig]] = None,
    risk_fn: Optional[Callable[[PbnLatentRollout], Array]] = None,
    terminal_value_fn: Optional[Callable[[PbnLatentRollout], Array]] = None,
    multihorizon_state: Optional[PbnMultiHorizonState] = None,
    mh_risk_fn: Optional[Callable[[Dict[int, Any]], Array]] = None,
    mh_action_summary: Optional[Array] = None,
    weights: PbnLatentEFEWeights = PbnLatentEFEWeights(),
) -> PbnLatentEFEBreakdown:
    r"""Compute disentangled latent-space Expected Free Energy $G(\pi)$:

    $$G(\pi) = \sum_{h=0}^{H-1} \gamma^h \Big[
        w_{\text{risk}}\operatorname{Risk}_h
        + w_{\text{amb}}\operatorname{Ambiguity}_h
        - w_{\text{ep}}\operatorname{IG}_{\text{ep}, h}
        - w_{\text{param}}\operatorname{IG}_{\text{param}, h}
      \Big] + w_{\text{mh}} G_{\text{mh}}(z_H) + G_{\text{term}}(z_H).$$

    Crucially, $\operatorname{IG}_{\text{ep}, h} = \frac{1}{2}\operatorname{mean}\!\big[
    \log(1 + \operatorname{Var}_e[\hat{z}_h^{(e)}] / (\hat{\sigma}_{\text{alea}, h}^2 + \epsilon))\big]$
    measures **true reducible epistemic uncertainty** (ensemble disagreement
    normalised by learned aleatoric variance), naturally preferring novel
    informative regions while avoiding stochastic "noisy TV" traps!
    """
    h_int = int(rollout.latent_mean.shape[0])
    dtype = rollout.latent_mean.dtype
    gammas = jnp.asarray([float(weights.discount) ** h for h in range(h_int)], dtype=dtype)

    risk_steps = jnp.zeros((h_int,), dtype=dtype)
    if latent_preference is not None:
        lpref = jnp.asarray(latent_preference, dtype=dtype)
        lsq = (rollout.latent_mean - lpref[None, :]) ** 2 + rollout.latent_epistemic_var
        risk_steps = risk_steps + 0.5 * float(latent_pref_precision) * jnp.mean(lsq, axis=-1)
    if obs_preference is not None and rollout.obs_mean is not None:
        opref = jnp.asarray(obs_preference, dtype=dtype)
        osq = (rollout.obs_mean - opref[None, ...]) ** 2
        reduce_axes = tuple(range(1, osq.ndim))
        risk_steps = risk_steps + 0.5 * float(obs_pref_precision) * jnp.mean(osq, axis=reduce_axes)
    if intero_preference is not None and rollout.intero_mean is not None:
        ipref = jnp.asarray(intero_preference, dtype=dtype)
        isq = (rollout.intero_mean - ipref[None, :]) ** 2 + rollout.intero_epistemic_var
        risk_steps = risk_steps + 0.5 * float(intero_pref_precision) * jnp.mean(isq, axis=-1)
    if risk_fn is not None:
        risk_steps = risk_steps + jnp.asarray(risk_fn(rollout), dtype=dtype)

    alea_safe = jnp.maximum(rollout.latent_aleatoric_var, jnp.asarray(weights.aleatoric_eps, dtype=dtype))
    amb_steps = 0.5 * jnp.mean(jnp.log(_TWO_PI_E * alea_safe), axis=-1)
    ep_ig_steps = 0.5 * jnp.mean(jnp.log1p(rollout.latent_epistemic_var / alea_safe), axis=-1)

    param_ig_steps = jnp.zeros((h_int,), dtype=dtype)
    if bayesian_reward_head is not None:
        b_state, b_cfg = bayesian_reward_head
        preds = jax.vmap(lambda z: predict_bayesian_linear_head(b_state, z, b_cfg))(rollout.latent_mean)
        risk_steps = risk_steps - jnp.mean(preds.mean, axis=-1)
        param_ig_steps = param_ig_steps + preds.param_ig

    # Optional Direct Multi-Horizon Shortcut Fusion at terminal imagined latent z_H
    mh_cost = jnp.asarray(0.0, dtype=dtype)
    mh_param_ig = jnp.asarray(0.0, dtype=dtype)
    if multihorizon_state is not None:
        z_end = rollout.latent_mean[-1]
        act_map = (
            {h: mh_action_summary for h in multihorizon_state.horizons}
            if mh_action_summary is not None
            else None
        )
        fc_dict = predict_pbn_multihorizon(multihorizon_state, z_end, action_summaries=act_map)
        mh_param_ig = jnp.mean(jnp.stack([fc_dict[h].param_ig for h in multihorizon_state.horizons]))
        if mh_risk_fn is not None:
            mh_cost = jnp.asarray(mh_risk_fn(fc_dict), dtype=dtype)

    risk_tot = jnp.sum(gammas * risk_steps)
    amb_tot = jnp.sum(gammas * amb_steps)
    ep_ig_tot = jnp.sum(gammas * ep_ig_steps)
    param_ig_tot = jnp.sum(gammas * param_ig_steps) + (float(weights.discount) ** h_int) * mh_param_ig
    mh_term = (float(weights.discount) ** h_int) * float(weights.mh_shortcut_weight) * mh_cost
    term_cost = (
        jnp.asarray(0.0, dtype=dtype)
        if terminal_value_fn is None
        else (float(weights.discount) ** h_int) * jnp.asarray(terminal_value_fn(rollout), dtype=dtype)
    )

    total = (
        float(weights.risk) * risk_tot
        + float(weights.ambiguity) * amb_tot
        - float(weights.epistemic_ig) * ep_ig_tot
        - float(weights.param_ig) * param_ig_tot
        + mh_term
        + term_cost
    )
    return PbnLatentEFEBreakdown(
        total_efe=total,
        risk=risk_tot,
        ambiguity=amb_tot,
        epistemic_ig=ep_ig_tot,
        param_ig=param_ig_tot,
        mh_cost=mh_term,
        terminal_cost=term_cost,
    )


class PbnLatentDiscretePlanResult(NamedTuple):
    """Output of `plan_pbn_latent_discrete_efe`."""

    action: Array
    action_probs: Array
    best_sequence: Array
    best_efe: PbnLatentEFEBreakdown
    cem_state: Optional[DiscreteCEMState] = None
    action_efe: Optional[Array] = None


def plan_pbn_latent_discrete_efe(
    ens: PbnLatentDynamicsEnsemble,
    z_init: Array,
    *,
    num_actions: int,
    horizon: int = 5,
    action_repeat: int = 1,
    extra_control: Optional[Array] = None,
    beta: Any = 4.0,
    max_exact_policies: int = 64,
    n_cem_samples: int = 48,
    n_cem_elites: int = 10,
    n_cem_iters: int = 2,
    cem_state: Optional[DiscreteCEMState] = None,
    deterministic: bool = True,
    habit_logits: Optional[Array] = None,
    latent_preference: Optional[Array] = None,
    latent_pref_precision: float = 1.0,
    obs_preference: Optional[Array] = None,
    obs_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    bayesian_reward_head: Optional[Tuple[BayesianLinearHeadState, BayesianHeadConfig]] = None,
    risk_fn: Optional[Callable[[PbnLatentRollout], Array]] = None,
    terminal_value_fn: Optional[Callable[[PbnLatentRollout], Array]] = None,
    multihorizon_state: Optional[PbnMultiHorizonState] = None,
    mh_risk_fn: Optional[Callable[[Dict[int, Any]], Array]] = None,
    weights: PbnLatentEFEWeights = PbnLatentEFEWeights(),
    hier_state: Optional[PbnMemoryHierarchyState] = None,
    hier_config: Optional[PbnMemoryHierarchyConfig] = None,
    model_for_key=None,
    obs_decoder_fn: Optional[Callable[[Array], Array]] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnLatentDiscretePlanResult:
    """Fast latent-space discrete Active Inference EFE planner (exact or warm-CEM)."""
    n_act = int(num_actions)
    h_int = int(horizon)
    ar = max(1, int(action_repeat))
    wm_precomp = (
        precompute_whitened_query(hier_state.wmcahn, hier_config.wmcahn_config)
        if (
            hier_state is not None
            and hier_config is not None
            and model_for_key is not None
            and hier_state.prev_z.shape[0] == ens.z_dim
        )
        else None
    )

    def eval_sequences(action_seqs: Array) -> PbnLatentEFEBreakdown:
        ctrl_seqs = sequences_to_control(
            action_seqs, n_act, action_repeat=ar, extra_control=extra_control
        )

        def eval_one(c_seq):
            ro = rollout_pbn_latent_imagination(
                ens,
                z_init,
                horizon=h_int * ar,
                control_seq=c_seq,
                hier_state=hier_state,
                hier_config=hier_config,
                model_for_key=model_for_key,
                obs_decoder_fn=obs_decoder_fn,
                wmcahn_precomp=wm_precomp,
            )
            u_sum = jnp.mean(c_seq, axis=0) if multihorizon_state is not None else None
            return compute_pbn_latent_efe(
                ro,
                latent_preference=latent_preference,
                latent_pref_precision=latent_pref_precision,
                obs_preference=obs_preference,
                obs_pref_precision=obs_pref_precision,
                intero_preference=intero_preference,
                intero_pref_precision=intero_pref_precision,
                bayesian_reward_head=bayesian_reward_head,
                risk_fn=risk_fn,
                terminal_value_fn=terminal_value_fn,
                multihorizon_state=multihorizon_state,
                mh_risk_fn=mh_risk_fn,
                mh_action_summary=u_sum,
                weights=weights,
            )

        return jax.vmap(eval_one)(ctrl_seqs)

    chosen, q_a0, best_seq, best_efe, next_cem, action_efe = _solve_discrete_efe_plan(
        lambda seqs, _k: eval_sequences(seqs),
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
    return PbnLatentDiscretePlanResult(
        action=chosen,
        action_probs=q_a0,
        best_sequence=best_seq,
        best_efe=best_efe,
        cem_state=next_cem,
        action_efe=action_efe,
    )


class PbnLatentContinuousPlanResult(NamedTuple):
    """Output of `plan_pbn_latent_continuous_efe`."""

    action: Array
    plan_mean: Array
    plan_std: Array
    best_sequence: Array
    best_efe: PbnLatentEFEBreakdown
    plan_centers: Optional[Array] = None


def plan_pbn_latent_continuous_efe(
    ens: PbnLatentDynamicsEnsemble,
    z_init: Array,
    *,
    horizon: int = 6,
    action_low: Any = -1.0,
    action_high: Any = 1.0,
    n_samples: int = 64,
    n_elites: int = 12,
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
    grad_refine_steps: int = 0,
    grad_step_size: float = 0.1,
    grad_clip_norm: float = 1.0,
    latent_preference: Optional[Array] = None,
    latent_pref_precision: float = 1.0,
    obs_preference: Optional[Array] = None,
    obs_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    bayesian_reward_head: Optional[Tuple[BayesianLinearHeadState, BayesianHeadConfig]] = None,
    risk_fn: Optional[Callable[[PbnLatentRollout], Array]] = None,
    terminal_value_fn: Optional[Callable[[PbnLatentRollout], Array]] = None,
    multihorizon_state: Optional[PbnMultiHorizonState] = None,
    mh_risk_fn: Optional[Callable[[Dict[int, Any]], Array]] = None,
    weights: PbnLatentEFEWeights = PbnLatentEFEWeights(),
    hier_state: Optional[PbnMemoryHierarchyState] = None,
    hier_config: Optional[PbnMemoryHierarchyConfig] = None,
    model_for_key=None,
    obs_decoder_fn: Optional[Callable[[Array], Array]] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnLatentContinuousPlanResult:
    """Fast latent-space continuous MPPI-iCEM / CBO-MPPI / opt-in GradCEM Active Inference planner."""
    act_dim = int(ens.action_dim)
    if act_dim <= 0:
        raise ValueError("plan_pbn_latent_continuous_efe requires ens.action_dim > 0")
    h_int = int(horizon)
    wm_precomp = (
        precompute_whitened_query(hier_state.wmcahn, hier_config.wmcahn_config)
        if (
            hier_state is not None
            and hier_config is not None
            and model_for_key is not None
            and hier_state.prev_z.shape[0] == ens.z_dim
        )
        else None
    )

    def eval_one(c_seq: Array) -> PbnLatentEFEBreakdown:
        ro = rollout_pbn_latent_imagination(
            ens,
            z_init,
            horizon=h_int,
            control_seq=c_seq,
            hier_state=hier_state,
            hier_config=hier_config,
            model_for_key=model_for_key,
            obs_decoder_fn=obs_decoder_fn,
            wmcahn_precomp=wm_precomp,
        )
        u_sum = jnp.mean(c_seq, axis=0) if multihorizon_state is not None else None
        return compute_pbn_latent_efe(
            ro,
            latent_preference=latent_preference,
            latent_pref_precision=latent_pref_precision,
            obs_preference=obs_preference,
            obs_pref_precision=obs_pref_precision,
            intero_preference=intero_preference,
            intero_pref_precision=intero_pref_precision,
            bayesian_reward_head=bayesian_reward_head,
            risk_fn=risk_fn,
            terminal_value_fn=terminal_value_fn,
            multihorizon_state=multihorizon_state,
            mh_risk_fn=mh_risk_fn,
            mh_action_summary=u_sum,
            weights=weights,
        )

    def eval_batch(c_seqs: Array) -> PbnLatentEFEBreakdown:
        return jax.vmap(eval_one)(c_seqs)

    action, mean, std, best_seq, best_efe, plan_centers = _solve_continuous_efe_plan(
        lambda c_seqs, _k: eval_batch(c_seqs),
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
        min_std=0.04,
        ema_alpha=0.75,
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
        grad_refine_steps=grad_refine_steps,
        grad_step_size=grad_step_size,
        grad_clip_norm=grad_clip_norm,
        eval_scalar_fn=(lambda c_seq: eval_one(c_seq).total_efe) if int(grad_refine_steps) > 0 else None,
        return_centers=True,
        key=key,
    )
    return PbnLatentContinuousPlanResult(
        action=action,
        plan_mean=mean,
        plan_std=std,
        best_sequence=best_seq,
        best_efe=best_efe,
        plan_centers=plan_centers,
    )


# --------------------------------------------------------------------------- #
# 4. Amortised Active Inference: System-2 EFE -> System-1 Habit Distillation
# --------------------------------------------------------------------------- #

def distill_efe_to_discrete_habit(
    pol_state: BayesianHabitualPolicyState,
    pol_optim: optax.GradientTransformation,
    phi: Array,
    target_action_probs: Array,
    *,
    config: BayesianHabitualPolicyConfig = BayesianHabitualPolicyConfig(),
    distill_weight: float = 1.0,
    efe_advantage: Optional[Array] = None,
    step_lr: Optional[float] = None,
) -> Tuple[BayesianHabitualPolicyState, Array]:
    r"""Amortise System-2 discrete EFE posterior $q_{\text{EFE}}(a_0)$ into System-1
    `BayesianHabitualPolicyState` via forward KL + EMA trust region:

    $$\mathcal{L}(\theta) = w_{\text{eff}} \operatorname{KL}\!\big(q_{\text{EFE}} \,\|\, \pi_\theta(\cdot \mid \phi)\big)
      + \lambda_{\text{KL}} \operatorname{KL}\!\big(\pi_{\text{ema}}(\cdot \mid \phi) \,\|\, \pi_\theta(\cdot \mid \phi)\big).$$

    When `efe_advantage` ($\text{EFE}_{\text{habit}} - \text{EFE}_{\text{plan}}$) is
    provided, distillation is gated by $\operatorname{clip}(\operatorname{relu}(\Delta G), 0, 2)$
    so System-2 only amortises plans that strictly improve upon System-1.
    """
    phi_sg = jax.lax.stop_gradient(jnp.asarray(phi, dtype=jnp.float32))
    q_tgt = jax.lax.stop_gradient(jnp.asarray(target_action_probs, dtype=jnp.float32))
    q_tgt = jnp.maximum(q_tgt, 1e-8)
    q_tgt = q_tgt / jnp.sum(q_tgt)
    ema_probs = jax.lax.stop_gradient(jax.nn.softmax(pol_state.policy_ema.logits_from_features(phi_sg)))

    adv_gate = (
        jnp.asarray(1.0, dtype=jnp.float32)
        if efe_advantage is None
        else jnp.clip(jax.nn.relu(jnp.asarray(efe_advantage, dtype=jnp.float32)), 0.0, 2.0)
    )
    eff_w = jnp.asarray(distill_weight, dtype=jnp.float32) * adv_gate

    def loss_fn(pol):
        log_p = jax.nn.log_softmax(pol.logits_from_features(phi_sg))
        kl_efe = jnp.sum(q_tgt * (jnp.log(q_tgt) - log_p))
        kl_ema = jnp.sum(ema_probs * (jnp.log(jnp.maximum(ema_probs, 1e-8)) - log_p))
        return eff_w * kl_efe + float(config.kl_ema_coef) * kl_ema, kl_efe

    (_, kl_val), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(pol_state.policy)
    if step_lr is not None:
        lr = float(step_lr)
        g_norm = jnp.sqrt(
            sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))) + 1e-8
        )
        sc = lr * jnp.minimum(1.0, float(config.grad_clip) / g_norm)
        pol_cand = jax.tree_util.tree_map(
            lambda p, g: (p - sc * g) if (eqx.is_inexact_array(p) and g is not None) else p,
            pol_state.policy,
            grads,
        )
        opt_cand = pol_state.opt_state
    else:
        params = eqx.filter(pol_state.policy, eqx.is_array)
        updates, opt_cand = pol_optim.update(grads, pol_state.opt_state, params)
        pol_cand = eqx.apply_updates(pol_state.policy, updates)

    do_upd = eff_w > 1e-6
    pol_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(do_upd, a, b) if eqx.is_array(a) else a,
        pol_cand,
        pol_state.policy,
    )
    opt_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(do_upd, a, b) if eqx.is_array(a) else a,
        opt_cand,
        pol_state.opt_state,
    )

    d = float(config.ema_decay)
    ema_next = jax.tree_util.tree_map(
        lambda e, p: jnp.where(do_upd, d * e + (1.0 - d) * p, e) if eqx.is_inexact_array(e) else e,
        pol_state.policy_ema,
        pol_next,
    )
    next_state = eqx.tree_at(
        lambda s: (s.policy, s.policy_ema, s.opt_state),
        pol_state,
        (pol_next, ema_next, opt_next),
    )
    return next_state, kl_val


def distill_efe_to_continuous_habit(
    cpol_state: BayesianContinuousHabitualPolicyState,
    cpol_optim: optax.GradientTransformation,
    phi: Array,
    target_action: Array,
    *,
    config: BayesianContinuousHabitualPolicyConfig = BayesianContinuousHabitualPolicyConfig(),
    distill_weight: float = 0.5,
    efe_advantage: Optional[Array] = None,
    step_lr: Optional[float] = None,
) -> Tuple[BayesianContinuousHabitualPolicyState, Array]:
    r"""Amortise System-2 continuous CEM/EFE action into System-1
    `BayesianContinuousHabitualPolicyState` in pre-squash Gaussian space with
    EMA trust-region anchoring.

    When `efe_advantage` ($\text{EFE}_{\text{habit}} - \text{EFE}_{\text{plan}}$) is
    provided, distillation is gated by $\operatorname{clip}(\operatorname{relu}(\Delta G), 0, 2)$.
    When `config.grad_accum > 1` or `step_lr` is provided, applies a decoupled
    clipped update so `optax.MultiSteps` micro-accumulation state is never corrupted.
    """
    phi_sg = jax.lax.stop_gradient(jnp.asarray(phi, dtype=jnp.float32))
    lo = jnp.asarray(cpol_state.policy.action_low, dtype=jnp.float32)
    hi = jnp.asarray(cpol_state.policy.action_high, dtype=jnp.float32)
    center = 0.5 * (hi + lo)
    half = jnp.maximum(0.5 * (hi - lo), 1e-5)
    norm_a = jnp.clip((jnp.asarray(target_action, dtype=jnp.float32) - center) / half, -0.96, 0.96)
    target_raw_u = jax.lax.stop_gradient(jnp.arctanh(norm_a))

    ema_mu, ema_std = cpol_state.policy_ema.mean_and_std(phi_sg)
    ema_mu = jax.lax.stop_gradient(ema_mu)
    ema_std = jax.lax.stop_gradient(ema_std)

    adv_gate = (
        jnp.asarray(1.0, dtype=jnp.float32)
        if efe_advantage is None
        else jnp.clip(jax.nn.relu(jnp.asarray(efe_advantage, dtype=jnp.float32)), 0.0, 2.0)
    )
    eff_w = jnp.asarray(distill_weight, dtype=jnp.float32) * adv_gate

    def loss_fn(pol):
        mu, std = pol.mean_and_std(phi_sg)
        mse_raw = 0.5 * jnp.mean(((mu - target_raw_u) / jnp.maximum(std, 0.1)) ** 2)
        kl_ema = jnp.mean(
            jnp.log(std / ema_std)
            + (ema_std ** 2 + (ema_mu - mu) ** 2) / (2.0 * (std ** 2) + 1e-6)
            - 0.5
        )
        return eff_w * mse_raw + float(config.kl_ema_coef) * kl_ema, mse_raw

    (_, dist_loss), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(cpol_state.policy)
    use_decoupled = (step_lr is not None) or (int(getattr(config, "grad_accum", 1)) > 1)
    if use_decoupled:
        lr = float(config.policy_lr if step_lr is None else step_lr)
        g_norm = jnp.sqrt(
            sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))) + 1e-8
        )
        sc = lr * jnp.minimum(1.0, float(config.grad_clip) / g_norm)
        pol_cand = jax.tree_util.tree_map(
            lambda p, g: (p - sc * g) if (eqx.is_inexact_array(p) and g is not None) else p,
            cpol_state.policy,
            grads,
        )
        opt_cand = cpol_state.opt_state
    else:
        params = eqx.filter(cpol_state.policy, eqx.is_array)
        updates, opt_cand = cpol_optim.update(grads, cpol_state.opt_state, params)
        pol_cand = eqx.apply_updates(cpol_state.policy, updates)

    do_upd = eff_w > 1e-6
    pol_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(do_upd, a, b) if eqx.is_array(a) else a,
        pol_cand,
        cpol_state.policy,
    )
    opt_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(do_upd, a, b) if eqx.is_array(a) else a,
        opt_cand,
        cpol_state.opt_state,
    )

    d = float(config.ema_decay)
    ema_next = jax.tree_util.tree_map(
        lambda e, p: jnp.where(do_upd, d * e + (1.0 - d) * p, e) if eqx.is_inexact_array(e) else e,
        cpol_state.policy_ema,
        pol_next,
    )
    next_state = eqx.tree_at(
        lambda s: (s.policy, s.policy_ema, s.opt_state),
        cpol_state,
        (pol_next, ema_next, opt_next),
    )
    return next_state, dist_loss
