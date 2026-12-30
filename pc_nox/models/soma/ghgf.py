r"""soma/ghgf.py

Robust Closed-Form Generalized Hierarchical Gaussian Filter (gHGF) Volatility
and Observation-Noise Meta-Filter for online continual learning and Active
Inference (Weber et al., eLife 2026; Baskakovs et al., 2026; Mathys et al., 2026).

Why a compact pooled gHGF (and NOT a deep neural gHGF):
  * Deep neural gHGFs suffer 13-order-of-magnitude precision blowup under
    volatility coupling and lack spatial/nonlinear representation learning.
  * Conversely, a compact $K$-channel pooled gHGF ($K \in [1, 32]$) sitting
    alongside a neural encoder/SSM uniquely separates **environmental process
    volatility** ($\Omega_x$, driven by VOPE $\Delta_x$: genuine regime shifts)
    from **observation stochasticity** ($\sigma_u^2$, driven by NOPE $\epsilon_u$:
    sensor corruption / "Noisy TVs") in $O(1)$ closed-form microseconds.

Mandatory numerical guardrails implemented here:
  1. **Guaranteed strictly positive precisions:** Uses a positive-definite
     Fisher-floored volatility precision update so $\pi_v$ can never turn
     negative even when $\gamma_x < 0.5$ and $\Delta_x \gg 0$.
  2. **Bounded log-volatility & log-noise:** Clamps $\log \Omega_x$ and
     $\log \sigma_u^2$ to safe intervals preventing cross-step runaway.
  3. **Bounded normalized meta-control outputs:** Emits `plasticity_gain`,
     `kalman_gain`, `anchor_relax`, and `deliberation_drive` on calibrated
     bounded scales rather than multiplying raw neural gradients by unbounded
     precisions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class GhgfConfig:
    r"""Configuration for `RobustGhgfFilter` ($K$-channel value + volatility + noise HGF).

    Attributes:
        num_channels: Number of parallel tracked channels $K \ge 1$ (e.g., per-level
            or per-modality pooled signals, or $K=1$ for an Agentic Neuron Unit).
        ar_x: Autoregressive persistence $\lambda_x \in [0, 1]$ on value nodes
            ($1.0$ = random walk, $< 1.0$ = mean-reverting AR(1)).
        ar_v: Mean-reversion factor $\lambda_v \in [0, 1]$ on volatility parents
            (gently relaxes volatility back toward tonic baseline after a shift).
        ar_n: Mean-reversion factor $\lambda_n \in [0, 1]$ on observation-noise parents.
        ar_g: Mean-reversion factor $\lambda_g \in [0, 1]$ on optional global volatility.
        tonic_omega_x: Baseline log process volatility $\omega_x$ of value nodes.
        tonic_omega_v: Tonic log volatility $\omega_v$ of volatility parents.
        tonic_omega_n: Tonic log volatility $\omega_n$ of noise parents.
        tonic_omega_g: Tonic log volatility $\omega_g$ of global volatility parent.
        tonic_noise_logvar: Baseline log observation noise variance $\epsilon_u$.
        kappa_v: Coupling strength $\kappa_v \ge 0$ from volatility parent to value log-variance.
        kappa_n: Coupling strength $\kappa_n \ge 0$ from noise parent to observation log-variance.
        use_global_volatility: If True, couples all $K$ volatility parents to a shared
            global volatility node (Weber et al. 2026 Ex. 1), enabling cross-channel
            regime-shift generalization.
        global_coupling: Value-coupling weight $\alpha_{gv}$ from global volatility to each $v_k$.
        omega_min: Lower clamp on value log process volatility $\log \Omega_x$.
        omega_max: Upper clamp on value log process volatility $\log \Omega_x$.
        noise_logvar_min: Lower clamp on observation log-variance $\log \sigma_u^2$.
        noise_logvar_max: Upper clamp on observation log-variance $\log \sigma_u^2$.
        state_bound: Symmetric clamp on volatility / noise parent means $|\mu_v|, |\mu_n|$.
        min_precision: Strict positive floor $\pi_{\min} > 0$ on all node precisions.
        max_precision: Upper ceiling $\pi_{\max}$ preventing precision lockup over long streams.
        plasticity_min: Minimum bounded `plasticity_gain` under extreme sensor noise.
        plasticity_max: Maximum bounded `plasticity_gain` under strong regime shift.
        vol_sensitivity: Logit sensitivity $\beta_v$ of meta-control to volatility shift.
        noise_sensitivity: Logit sensitivity $\beta_n$ of meta-control to noise shift.
    """

    num_channels: int = 1
    ar_x: float = 0.995
    ar_v: float = 0.98
    ar_n: float = 0.98
    ar_g: float = 0.985
    tonic_omega_x: float = -2.2
    tonic_omega_v: float = -2.0
    tonic_omega_n: float = -1.6
    tonic_omega_g: float = -2.5
    tonic_noise_logvar: float = -1.8
    kappa_v: float = 1.0
    kappa_n: float = 1.0
    use_global_volatility: bool = True
    global_coupling: float = 0.5
    omega_min: float = -8.0
    omega_max: float = 4.0
    noise_logvar_min: float = -8.0
    noise_logvar_max: float = 6.0
    state_bound: float = 6.0
    min_precision: float = 1e-2
    max_precision: float = 1e4
    plasticity_min: float = 0.15
    plasticity_max: float = 2.5
    vol_sensitivity: float = 1.25
    noise_sensitivity: float = 1.25
    ac_ewma_alpha: float = 0.12

    def __post_init__(self):
        if self.num_channels < 1:
            raise ValueError(f"num_channels must be >= 1, got {self.num_channels}")
        for name, val in (("ar_x", self.ar_x), ("ar_v", self.ar_v), ("ar_n", self.ar_n), ("ar_g", self.ar_g)):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}")
        if self.kappa_v < 0.0 or self.kappa_n < 0.0:
            raise ValueError("kappa_v and kappa_n must be >= 0")
        if not (0.0 < self.min_precision < self.max_precision):
            raise ValueError("must satisfy 0 < min_precision < max_precision")
        if not (0.0 < self.plasticity_min <= 1.0 <= self.plasticity_max):
            raise ValueError("must satisfy 0 < plasticity_min <= 1.0 <= plasticity_max")
        if not (self.omega_min < self.omega_max and self.noise_logvar_min < self.noise_logvar_max):
            raise ValueError("log-variance clamps must satisfy min < max")


class GhgfState(eqx.Module):
    """Pure-JAX PyTree holding the sufficient statistics of a $K$-channel robust gHGF."""

    mu_x: Array         # (K,) value node posterior mean
    pi_x: Array         # (K,) value node posterior precision
    mu_v: Array         # (K,) process volatility parent posterior mean
    pi_v: Array         # (K,) process volatility parent posterior precision
    mu_n: Array         # (K,) observation noise parent posterior mean
    pi_n: Array         # (K,) observation noise parent posterior precision
    mu_g: Array         # () shared global volatility parent mean
    pi_g: Array         # () shared global volatility parent precision
    u_prev: Array       # (K,) previous observation for lag-1 autocovariance separation
    du_prev: Array      # (K,) previous first difference u_{t-1} - u_{t-2}
    ewma_du2: Array     # (K,) smoothed E[du_t^2] = Omega + 2 * sigma_u^2
    ewma_cross: Array   # (K,) smoothed E[du_t * du_{t-1}] = -sigma_u^2
    has_u_prev: Array   # () bool
    has_du_prev: Array  # () bool
    steps: Array        # () int32 counter


class GhgfStepResult(NamedTuple):
    """Closed-form diagnostic and meta-control outputs from one gHGF tick."""

    state: GhgfState
    pred_mean: Array            # (K,) top-down prior prediction \hat{\mu}_x
    pred_precision: Array       # (K,) predictive precision \hat{\pi}_x
    obs_precision: Array        # (K,) inferred sensory precision \hat{\pi}_u
    kalman_gain: Array          # (K,) Bayes-optimal sensory gain \hat{\pi}_u / (\hat{\pi}_x + \hat{\pi}_u)
    vape: Array                 # (K,) value prediction error \mu_x' - \hat{\mu}_x
    vope: Array                 # (K,) volatility prediction error \Delta_x
    nope: Array                 # (K,) observation noise prediction error \epsilon_u
    surprise: Array             # (K,) Gaussian negative log predictive density -\log p(u)
    plasticity_gain: Array      # (K,) bounded plasticity multiplier (up on volatility, down on noise)
    anchor_relax: Array         # (K,) in (0, 1): relax slow-EMA anchor on regime shifts
    deliberation_drive: Array   # () scalar in (0, 1): trigger System-2 EFE deliberation


def init_ghgf_state(
    config: GhgfConfig = GhgfConfig(),
    *,
    init_mu_x: Optional[Array] = None,
    init_pi_x: float = 2.0,
    init_pi_v: float = 2.0,
    init_pi_n: float = 2.0,
    dtype=jnp.float32,
) -> GhgfState:
    """Initialize a `GhgfState` at neutral baseline volatility and noise."""
    k = int(config.num_channels)
    if init_mu_x is None:
        mu_x = jnp.zeros((k,), dtype=dtype)
    else:
        mu_x = jnp.broadcast_to(jnp.asarray(init_mu_x, dtype=dtype), (k,)).copy()
    p_x = float(min(max(init_pi_x, config.min_precision), config.max_precision))
    p_v = float(min(max(init_pi_v, config.min_precision), config.max_precision))
    p_n = float(min(max(init_pi_n, config.min_precision), config.max_precision))
    return GhgfState(
        mu_x=mu_x,
        pi_x=jnp.full((k,), p_x, dtype=dtype),
        mu_v=jnp.zeros((k,), dtype=dtype),
        pi_v=jnp.full((k,), p_v, dtype=dtype),
        mu_n=jnp.zeros((k,), dtype=dtype),
        pi_n=jnp.full((k,), p_n, dtype=dtype),
        mu_g=jnp.asarray(0.0, dtype=dtype),
        pi_g=jnp.asarray(p_v, dtype=dtype),
        u_prev=mu_x,
        du_prev=jnp.zeros((k,), dtype=dtype),
        ewma_du2=jnp.full((k,), math.exp(config.tonic_omega_x) + 2.0 * math.exp(config.tonic_noise_logvar), dtype=dtype),
        ewma_cross=jnp.full((k,), -math.exp(config.tonic_noise_logvar), dtype=dtype),
        has_u_prev=jnp.asarray(False, dtype=jnp.bool_),
        has_du_prev=jnp.asarray(False, dtype=jnp.bool_),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def _calibrated_sigmoid_gain(
    logit_delta: Array,
    g_min: float,
    g_max: float,
) -> Array:
    """Map `logit_delta` smoothly to `[g_min, g_max]` such that `logit_delta == 0 -> 1.0`."""
    span = max(g_max - g_min, 1e-6)
    frac0 = min(max((1.0 - g_min) / span, 1e-5), 1.0 - 1e-5)
    bias0 = math.log(frac0 / (1.0 - frac0))
    return g_min + span * jax.nn.sigmoid(logit_delta + bias0)


def step_ghgf(
    state: GhgfState,
    observation: Array,
    config: GhgfConfig = GhgfConfig(),
    *,
    dt: Union[float, Array] = 1.0,
    obs_mask: Optional[Array] = None,
) -> GhgfStepResult:
    r"""Run one closed-form 2-phase robust gHGF inference step on `observation`.

    Supports:
      * Irregular time intervals `dt > 0`.
      * Missing modalities / masked channels via boolean `obs_mask` of shape `(K,)`
        (masked channels advance their prior smoothly without updating posteriors).
      * Guaranteed strictly positive precisions and bounded meta-control signals.

    Args:
        state: Previous `GhgfState`.
        observation: Current continuous observation $u^{(t)}$ of shape `(K,)` (or scalar if $K=1$).
        config: Static `GhgfConfig`.
        dt: Positive elapsed time interval $t^{(k)} > 0$.
        obs_mask: Optional boolean array `(K,)`; False holds posterior at prior prediction.

    Returns:
        `GhgfStepResult` containing updated `GhgfState`, precision-weighted errors
        (VAPE, VOPE, NOPE), surprise, and bounded meta-control signals.
    """
    dtype = state.mu_x.dtype
    k = int(config.num_channels)
    u = jnp.reshape(jnp.asarray(observation, dtype=dtype), (k,))
    dt_safe = jnp.maximum(jnp.asarray(dt, dtype=dtype), jnp.asarray(1e-4, dtype=dtype))
    if obs_mask is None:
        mask = jnp.ones((k,), dtype=jnp.bool_)
    else:
        mask = jnp.broadcast_to(jnp.asarray(obs_mask, dtype=jnp.bool_), (k,))

    pi_min = jnp.asarray(float(config.min_precision), dtype=dtype)
    pi_max = jnp.asarray(float(config.max_precision), dtype=dtype)
    s_bound = jnp.asarray(float(config.state_bound), dtype=dtype)

    # ------------------------------------------------------------------ #
    # 1. Top-Down Prediction Pass (Global -> Volatility/Noise -> Value)
    # ------------------------------------------------------------------ #
    mu_g_hat = float(config.ar_g) * state.mu_g
    omega_g = dt_safe * jnp.exp(jnp.asarray(float(config.tonic_omega_g), dtype=dtype))
    pi_g_hat = jnp.clip(
        1.0 / ((float(config.ar_g) ** 2) / jnp.maximum(state.pi_g, pi_min) + omega_g),
        pi_min,
        pi_max,
    )

    global_drive = (
        float(config.global_coupling) * mu_g_hat
        if (config.use_global_volatility and k > 1)
        else jnp.asarray(0.0, dtype=dtype)
    )
    mu_v_hat = float(config.ar_v) * state.mu_v + (1.0 - float(config.ar_v)) * global_drive
    omega_v = dt_safe * jnp.exp(jnp.asarray(float(config.tonic_omega_v), dtype=dtype))
    pi_v_hat = jnp.clip(
        1.0 / ((float(config.ar_v) ** 2) / jnp.maximum(state.pi_v, pi_min) + omega_v),
        pi_min,
        pi_max,
    )

    mu_n_hat = float(config.ar_n) * state.mu_n
    omega_n = dt_safe * jnp.exp(jnp.asarray(float(config.tonic_omega_n), dtype=dtype))
    pi_n_hat = jnp.clip(
        1.0 / ((float(config.ar_n) ** 2) / jnp.maximum(state.pi_n, pi_min) + omega_n),
        pi_min,
        pi_max,
    )

    # Value node prediction with volatility-coupled process noise
    log_omega_x = jnp.clip(
        float(config.tonic_omega_x) + float(config.kappa_v) * mu_v_hat,
        float(config.omega_min),
        float(config.omega_max),
    )
    omega_x = dt_safe * jnp.exp(log_omega_x)
    mu_x_hat = float(config.ar_x) * state.mu_x
    pi_x_hat = jnp.clip(
        1.0 / ((float(config.ar_x) ** 2) / jnp.maximum(state.pi_x, pi_min) + omega_x),
        pi_min,
        pi_max,
    )
    gamma_x = jnp.clip(omega_x * pi_x_hat, 1e-5, 1.0 - 1e-5)

    # Sensory observation precision controlled by noise parent
    log_var_u = jnp.clip(
        float(config.tonic_noise_logvar) + float(config.kappa_n) * mu_n_hat,
        float(config.noise_logvar_min),
        float(config.noise_logvar_max),
    )
    pi_u_hat = jnp.clip(jnp.exp(-log_var_u), pi_min, pi_max)

    # Predictive Gaussian surprise -\log p(u | prior): var_pred = 1/pi_x_hat + 1/pi_u_hat
    pred_obs_var = (1.0 / pi_x_hat) + (1.0 / pi_u_hat)
    delta_u = u - mu_x_hat
    surprise_raw = 0.5 * (jnp.log(_TWO_PI * pred_obs_var) + (delta_u ** 2) / pred_obs_var)
    surprise = jnp.where(mask, surprise_raw, jnp.asarray(0.0, dtype=dtype))

    # ------------------------------------------------------------------ #
    # 2. Phase-1 Posterior Update: Value Node (Exact Kalman Gain)
    # ------------------------------------------------------------------ #
    pi_x_cand = jnp.clip(pi_x_hat + pi_u_hat, pi_min, pi_max)
    kalman_gain = pi_u_hat / pi_x_cand
    mu_x_cand = mu_x_hat + kalman_gain * delta_u

    mu_x_next = jnp.where(mask, mu_x_cand, mu_x_hat)
    pi_x_next = jnp.where(mask, pi_x_cand, pi_x_hat)
    vape = mu_x_next - mu_x_hat  # zero on masked channels

    # ------------------------------------------------------------------ #
    # 3. Phase-2 Posterior Updates: Volatility (VOPE) & Noise (NOPE)
    # ------------------------------------------------------------------ #
    # Exact lag-1 autocovariance separation (Mehra 1970 identity) on smoothed
    # moments (eliminating zero-mean asymmetric clipping bias!):
    #   E[du_t^2]             = Omega + 2 * sigma_u^2
    #   E[du_t * du_{t-1}]    = -sigma_u^2
    # => sigma_u^2_hat = max(0, -ewma_cross),  Omega_hat = max(0, ewma_du2 + 2*ewma_cross).
    du_curr = jnp.where(state.has_u_prev, u - state.u_prev, jnp.zeros_like(u))
    use_ac = state.has_u_prev & state.has_du_prev
    ac_a = jnp.asarray(float(config.ac_ewma_alpha), dtype=dtype)
    ewma_du2_next = jnp.where(
        mask & state.has_u_prev,
        (1.0 - ac_a) * state.ewma_du2 + ac_a * (du_curr * du_curr),
        state.ewma_du2,
    )
    ewma_cross_next = jnp.where(
        mask & use_ac,
        (1.0 - ac_a) * state.ewma_cross + ac_a * (du_curr * state.du_prev),
        state.ewma_cross,
    )
    noise_hat = jnp.maximum(jnp.asarray(0.0, dtype=dtype), -ewma_cross_next)
    proc_hat = jnp.maximum(jnp.asarray(0.0, dtype=dtype), ewma_du2_next + 2.0 * ewma_cross_next)

    vope_post = (pi_x_hat / pi_x_cand) + pi_x_hat * (vape ** 2) - 1.0
    # Include noise-estimation variance floor (0.35 * noise_hat) in denominator so finite-sample
    # fluctuations during a pure Noisy-TV burst never masquerade as process volatility!
    vope_denom = jnp.maximum(omega_x + 0.35 * noise_hat, jnp.asarray(1e-5, dtype=dtype))
    vope_ac = (proc_hat - omega_x) / vope_denom
    vope_raw = jnp.clip(jnp.where(use_ac, vope_ac, vope_post), -1.0, 10.0)
    vope = jnp.where(mask, vope_raw, jnp.asarray(0.0, dtype=dtype))

    # Robust Fisher-floored volatility precision update (guaranteed > 0 always!)
    kv = float(config.kappa_v)
    hess_factor = jnp.maximum(0.5 * gamma_x, gamma_x + (2.0 * gamma_x - 1.0) * vope)
    pi_v_cand = jnp.clip(pi_v_hat + 0.5 * (kv ** 2) * gamma_x * hess_factor, pi_min, pi_max)
    mu_v_cand = jnp.clip(mu_v_hat + 0.5 * (kv * gamma_x / pi_v_cand) * vope, -s_bound, s_bound)
    mu_v_next = jnp.where(mask, mu_v_cand, mu_v_hat)
    pi_v_next = jnp.where(mask, pi_v_cand, pi_v_hat)

    # NOPE (Weber Eqs. 72-78 fused with smoothed lag-1 autocovariance noise identity)
    post_obs_err = u - mu_x_cand
    nope_post = (pi_u_hat / pi_x_cand) + pi_u_hat * (post_obs_err ** 2) - 1.0
    nope_ac = pi_u_hat * noise_hat - 1.0
    nope_raw = jnp.clip(jnp.where(use_ac, nope_ac, nope_post), -1.0, 10.0)
    nope = jnp.where(mask, nope_raw, jnp.asarray(0.0, dtype=dtype))

    kn = float(config.kappa_n)
    # Positive-guarded curvature ensures noise precision is unconditionally positive!
    pi_n_cand = jnp.clip(pi_n_hat + 0.5 * (kn ** 2) * jnp.maximum(1.0 + nope, 0.25), pi_min, pi_max)
    mu_n_cand = jnp.clip(mu_n_hat + 0.5 * (kn / pi_n_cand) * nope, -s_bound, s_bound)
    mu_n_next = jnp.where(mask, mu_n_cand, mu_n_hat)
    pi_n_next = jnp.where(mask, pi_n_cand, pi_n_hat)

    # Shared global volatility parent update (Weber Ex. 1)
    if config.use_global_volatility and k > 1:
        eff_g = float(config.global_coupling) * (1.0 - float(config.ar_v))
        delta_v = jnp.where(mask, mu_v_next - mu_v_hat, jnp.asarray(0.0, dtype=dtype))
        pi_v_eff = jnp.where(mask, pi_v_hat, jnp.asarray(0.0, dtype=dtype))
        pi_g_next = jnp.clip(pi_g_hat + jnp.sum(pi_v_eff) * (eff_g ** 2), pi_min, pi_max)
        mu_g_next = jnp.clip(mu_g_hat + (eff_g / pi_g_next) * jnp.sum(pi_v_eff * delta_v), -s_bound, s_bound)
    else:
        mu_g_next = mu_g_hat
        pi_g_next = pi_g_hat

    # ------------------------------------------------------------------ #
    # 4. Bounded, Normalized Meta-Control Signals
    # ------------------------------------------------------------------ #
    # Volatility pushes plasticity UP (regime shift); observation noise pushes it DOWN (Noisy TV).
    meta_logit = float(config.vol_sensitivity) * mu_v_next - float(config.noise_sensitivity) * mu_n_next
    plasticity_gain = _calibrated_sigmoid_gain(
        meta_logit,
        float(config.plasticity_min),
        float(config.plasticity_max),
    )
    anchor_relax = jax.nn.sigmoid(meta_logit - 1.0)
    mean_vol = jnp.mean(mu_v_next)
    mean_surp = jnp.mean(jnp.maximum(surprise - 1.5, 0.0))
    deliberation_drive = jax.nn.sigmoid(
        float(config.vol_sensitivity) * mean_vol + 0.35 * mean_surp - 1.0
    )

    any_obs = jnp.any(mask)
    next_state = GhgfState(
        mu_x=mu_x_next,
        pi_x=pi_x_next,
        mu_v=mu_v_next,
        pi_v=pi_v_next,
        mu_n=mu_n_next,
        pi_n=pi_n_next,
        mu_g=mu_g_next,
        pi_g=pi_g_next,
        u_prev=jnp.where(mask, u, state.u_prev),
        du_prev=jnp.where(mask & state.has_u_prev, du_curr, state.du_prev),
        ewma_du2=ewma_du2_next,
        ewma_cross=ewma_cross_next,
        has_u_prev=state.has_u_prev | any_obs,
        has_du_prev=state.has_du_prev | (state.has_u_prev & any_obs),
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )
    return GhgfStepResult(
        state=next_state,
        pred_mean=mu_x_hat,
        pred_precision=pi_x_hat,
        obs_precision=pi_u_hat,
        kalman_gain=kalman_gain,
        vape=vape,
        vope=vope,
        nope=nope,
        surprise=surprise,
        plasticity_gain=plasticity_gain,
        anchor_relax=anchor_relax,
        deliberation_drive=deliberation_drive,
    )


def pool_residuals_for_ghgf(
    residuals: Array,
    num_channels: int,
) -> Array:
    """Pool an arbitrary-shape residual tensor into `num_channels` low-variance
    signed/RMS summaries suitable for `step_ghgf`.

    If `residuals` is 1-D with size == `num_channels`, returns it directly.
    Otherwise partitions flattened elements into `num_channels` equal blocks and
    returns each block's signed RMS (preserving sign of mean shift while scaling
    by block RMS), avoiding 1-DOF single-unit chi-squared noise.
    """
    flat = jnp.reshape(jnp.asarray(residuals, dtype=jnp.float32), (-1,))
    k = int(num_channels)
    if flat.shape[0] == k:
        return flat
    pad = (-flat.shape[0]) % k
    if pad > 0:
        flat = jnp.concatenate([flat, jnp.zeros((pad,), dtype=flat.dtype)], axis=0)
    blocks = jnp.reshape(flat, (k, -1))
    blk_mean = jnp.mean(blocks, axis=-1)
    blk_rms = jnp.sqrt(jnp.mean(blocks * blocks, axis=-1) + jnp.asarray(1e-8, dtype=flat.dtype))
    sign = jnp.where(blk_mean >= 0.0, jnp.asarray(1.0, dtype=flat.dtype), jnp.asarray(-1.0, dtype=flat.dtype))
    return sign * blk_rms


# --------------------------------------------------------------------------- #
# Optional pyHGF Interoperability Adapter (uses installed `pyhgf` library)
# --------------------------------------------------------------------------- #

def make_pyhgf_volatility_noise_step(
    *,
    tonic_omega_x: float = -2.2,
    tonic_omega_v: float = -2.0,
    tonic_omega_n: float = -1.6,
    tonic_noise_logvar: float = -1.8,
    max_posterior_precision: float = 1e4,
):
    """Build a 1-step JIT-compiled `(attributes, step_fn)` pair backed directly by
    the installed `pyhgf` library (`Network(volatility_updates="unbounded")`) with a
    4-node Value + Process-Volatility + Observation-Noise topology.

    Note:
        `pyhgf` is imported lazily here so SOMA remains zero-warning and fast
        when using the vectorized Equinox `GhgfState` (which additionally includes
        Mehra lag-1 autocovariance separation for sharper Regime-Shift vs.
        Noisy-TV discrimination). Use this helper when integrating custom
        arbitrary `pyhgf.model.Network` topologies directly.

    Returns:
        `(init_attributes, step_fn)` where `step_fn(attrs, obs_scalar, dt=1.0)`
        returns `(next_attrs, mu_v, mu_n, kalman_gain)`.
    """
    from functools import partial
    from pyhgf.model import Network
    from pyhgf.utils import beliefs_propagation

    net = (
        Network(volatility_updates="unbounded", max_posterior_precision=float(max_posterior_precision))
        .add_nodes(kind="continuous-state", mean=0.0, precision=1.0, tonic_volatility=float(tonic_noise_logvar))
        .add_nodes(value_children=0, mean=0.0, precision=2.0, tonic_volatility=float(tonic_omega_x))
        .add_nodes(volatility_children=1, mean=0.0, precision=2.0, tonic_volatility=float(tonic_omega_v))
        .add_nodes(volatility_children=0, mean=0.0, precision=2.0, tonic_volatility=float(tonic_omega_n))
    )
    net.create_belief_propagation_fn()
    bp_fn = partial(
        beliefs_propagation,
        update_sequence=net.update_sequence,
        edges=net.edges,
        input_idxs=net.input_idxs,
    )
    dummy_key = jax.random.PRNGKey(0)

    def _step(attrs, obs_scalar: Array, dt: Union[float, Array] = 1.0):
        u = jnp.asarray(obs_scalar, dtype=jnp.float32)
        t_step = jnp.asarray(dt, dtype=jnp.float32)
        next_attrs, _ = bp_fn(attrs, ((u,), (jnp.asarray(1),), t_step, dummy_key))
        mu_v = next_attrs[2]["mean"]
        mu_n = next_attrs[3]["mean"]
        px = next_attrs[1]["expected_precision"]
        pu = next_attrs[0]["expected_precision"]
        kalman_gain = pu / jnp.maximum(px + pu, 1e-6)
        return next_attrs, mu_v, mu_n, kalman_gain

    return net.attributes, _step

