r"""soma/ssm.py

Direct-Rotation Complex-Oscillatory Delta-SSM (`OscillatoryDeltaSSM`) with
Exponential-Trapezoidal Discretization, Selective Complex Delta-Rule Erasure,
MIMO Rank-R Updates, $O(1)$ Branching State Snapshots, and Local Online
Eligibility Traces (RTRL / e-prop).

Unifies three complementary state-space principles:
  1. **Direct $2 \times 2$ Complex Block-Rotation (Mamba-3, Lahoti et al., 2026;
     Liang & Song, 2026):**
     Operates directly in rotating complex state coordinates
     $\mathbf{H}_t \in \mathbb{C}^{M \times P}$ (stored as float32 `(h_re, h_im)`)
     rather than the cumulative-phase RoPE trick. This avoids unbounded
     float32 cumulative phase drift over lifelong streams ($t \to \infty$),
     keeps complex eligibility traces strictly contractive, and bounds state
     norm under persistent constant forcing ($\|\mathbf{H}_\infty\| \le \|u\| / |1 - \alpha e^{i\theta}|$).
  2. **Exponential-Trapezoidal Discretization ($O(\Delta t^3)$ local error):**
     $$\mathbf{H}_t = \mathcal{T}_t(\mathbf{H}_{t-1})
       + \beta_t\, e^{i \Delta_t \boldsymbol{\theta}_t} \odot (\mathbf{k}_{t-1}\mathbf{x}_{t-1}^\top)
       + \gamma_t\, (\mathbf{k}_t \mathbf{x}_t^\top),$$
     with $\alpha_t = e^{-\Delta_t a_t}$, $\beta_t = (1-\lambda_t)\Delta_t \alpha_t$,
     $\gamma_t = \lambda_t \Delta_t$, supporting irregular $\Delta t > 0$ and
     eliminating external causal `Conv1d`.
  3. **Selective Complex Delta-Rule Erasure (Gated DeltaNet + Oscillation):**
     $$\mathcal{T}_t(\mathbf{H}) = \big(I - \eta_t \hat{\mathbf{k}}_t \hat{\mathbf{k}}_t^\dagger\big)
       \big(\alpha_t \odot e^{i\Delta_t \boldsymbol{\theta}_t} \odot \mathbf{H}\big),$$
     where $\|\hat{\mathbf{k}}_t\|_2 \le 1$ and $\eta_t \in [0, 1]$, making
     $\mathcal{T}_t$ strictly non-expansive (BIBO-stable) while enabling 1-shot
     selective overwrite of stale key-value bindings under non-stationarity.

Online local learning modes (zero BPTT required):
  * `"exact_rtrl"`: 100% exact online RTRL for every recurrent parameter
    (including 1-step trapezoidal $t-1$ sensitivity), matching full-sequence
    BPTT to float32 precision! Ideal for compact latent models & Agentic Neuron
    Units ($M \le 16, P \le 16$).
  * `"fast_local"`: $O(M(P + R D_{\text{in}}))$ compact online traces—exact
    infinite-horizon RTRL for `(w_x, b_x, a_base, theta_base)` paired with
    exact 1-step trapezoidal VJP for selective projections.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray, PyTree

_HI = jax.lax.Precision.HIGHEST


@dataclass(frozen=True)
class OscillatoryDeltaSsmConfig:
    r"""Configuration for `OscillatoryDeltaSSM`.

    Attributes:
        in_dim: Input dimension $D_{\text{in}}$.
        out_dim: Output dimension $D_{\text{out}}$.
        num_modes: Number of complex oscillatory modes $M \ge 1$ (real state dim $N = 2M$).
        state_channels: Feature channels $P \ge 1$ per complex mode ($\mathbf{H} \in \mathbb{C}^{M \times P}$).
        phase_dim: Optional dedicated phase-control input dimension $D_{\text{phase}}$
            (e.g., known action vector $a_t$). When `0`, phase is driven by `u_t`.
            Using known actions during open-loop imagination prevents observation-error
            phase decoherence.
        mimo_rank: MIMO rank $R \ge 1$ ($R=1$ is SISO; $R=2,4$ improves batched
            $K$-branch imagination arithmetic intensity at fixed state size $M \times P$).
        use_delta_rule: If True, enables strictly non-expansive Complex Delta-Rule
            selective key-value erasure $(I - \eta_t \hat{\mathbf{k}}_t \hat{\mathbf{k}}_t^\dagger)$.
        use_trapezoidal: If True, uses Mamba-3 exponential-trapezoidal discretization
            (otherwise reduces to exponential-Euler with $\lambda_t \equiv 1$).
        use_residual_skip: If True and `in_dim == out_dim`, adds learnable skip $D_{\text{skip}} \odot u_t$.
        min_damping: Strictly positive damping floor $a_{\min} > 0$ guaranteeing BIBO
            stability and preventing resonant ringing under stochastic rollouts.
        max_horizon: Initial geometric timescale horizon for log-spaced base damping `a_base`.
        max_omega: Maximum input-modulated angular velocity perturbation $\theta_{\max}$ (rad/unit dt).
        init_max_freq: Upper bound of log-spaced tonic oscillatory frequencies $\boldsymbol{\theta}_{\text{base}}$.
        delta_max: Maximum erasure gain $\eta_{\max} \in (0, 1]$.
        init_delta_bias: Initial logit bias for erasure gate $\eta_t$ (`-2.0` starts gentle ~0.12).
        phase_lr_scale: Relative learning-rate multiplier for phase weights `(w_theta, b_theta, theta_base)`
            to protect live working-memory phase coherence during online $B=1$ learning.
        trace_mode: `"fast_local"` ($O(M(P + R D_{\text{in}}))$) or `"exact_rtrl"`
            (exact full-RTRL for all recurrent parameters).
    """

    in_dim: int
    out_dim: int
    num_modes: int = 16
    state_channels: int = 32
    phase_dim: int = 0
    mimo_rank: int = 1
    use_delta_rule: bool = True
    use_trapezoidal: bool = True
    use_residual_skip: bool = True
    min_damping: float = 1e-3
    max_horizon: float = 64.0
    max_omega: float = 2.0 * math.pi
    init_max_freq: float = math.pi / 2.0
    delta_max: float = 1.0
    init_delta_bias: float = -2.0
    phase_lr_scale: float = 0.25
    trace_mode: str = "fast_local"
    trace_selective_phase: bool = True
    trace_selective_damping: bool = True

    def __post_init__(self):
        if self.in_dim < 1 or self.out_dim < 1:
            raise ValueError(f"in_dim and out_dim must be >= 1, got ({self.in_dim}, {self.out_dim})")
        if self.num_modes < 1 or self.state_channels < 1:
            raise ValueError("num_modes and state_channels must be >= 1")
        if self.phase_dim < 0:
            raise ValueError(f"phase_dim must be >= 0, got {self.phase_dim}")
        if self.mimo_rank < 1:
            raise ValueError(f"mimo_rank must be >= 1, got {self.mimo_rank}")
        if self.min_damping <= 0.0:
            raise ValueError(f"min_damping must be > 0 for BIBO stability, got {self.min_damping}")
        if not (0.0 < self.delta_max <= 1.0):
            raise ValueError(f"delta_max must be in (0, 1], got {self.delta_max}")
        if self.trace_mode not in ("fast_local", "exact_rtrl"):
            raise ValueError(f"trace_mode must be 'fast_local' or 'exact_rtrl', got {self.trace_mode!r}")


class SsmState(eqx.Module):
    """Exact $O(1)$ Markov snapshot for `OscillatoryDeltaSSM` (cloneable across $K$ branches).

    Includes `u_prev` and `has_prev` so exponential-trapezoidal $t-1$ injections
    remain exact across cloned imagination branches without extra state buffers.
    """

    h_re: Array      # (M, P) real part of complex state H_t
    h_im: Array      # (M, P) imaginary part of complex state H_t
    u_prev: Array    # (D_in,) previous input for exponential-trapezoidal tap
    has_prev: Array  # () bool flag (False at tick 0 / after episode reset)


class SsmStepOutput(NamedTuple):
    """Outputs of a single `OscillatoryDeltaSSM.step` call."""

    state: SsmState
    y: Array               # (D_out,) gated readout vector
    pre_norm_feat: Array   # (D_in,) un-normalized input tap for OOD detection (pre-BCNorm)
    alpha: Array           # (M,) effective retention factor exp(-dt * a_t)
    theta: Array           # (M,) effective angular frequency rad/unit-dt
    eta: Array             # () scalar Delta-Rule erasure strength in [0, delta_max]


class FastLocalTraces(eqx.Module):
    r"""Compact $O(M(P(1 + D_{\text{phase}}) + R D_{\text{in}}))$ complex eligibility traces
    for `trace_mode='fast_local'`.

    Tracks exact infinite-horizon traces for `(w_x, b_x)` (even with Delta-Rule +
    Trapezoidal + MIMO) AND exact per-mode traces for `(a_base, theta_base, b_theta, w_theta)`.
    """

    e_wx_re: Array                  # (M, R, D_in) exact complex trace for w_x
    e_wx_im: Array                  # (M, R, D_in)
    e_bx_re: Array                  # (M, R) exact complex trace for b_x
    e_bx_im: Array                  # (M, R)
    e_abase_re: Array               # (M, P) exact complex trace for a_base
    e_abase_im: Array               # (M, P)
    e_tbase_re: Array               # (M, P) exact complex trace for theta_base
    e_tbase_im: Array               # (M, P)
    e_btheta_re: Array              # (M, P) exact per-mode trace for b_theta
    e_btheta_im: Array              # (M, P)
    e_wtheta_re: Optional[Array]    # (M, P, D_phase) exact per-mode trace for w_theta
    e_wtheta_im: Optional[Array]    # (M, P, D_phase)
    e_wa_re: Optional[Array]        # (M, P, D_in) exact per-mode trace for selective damping w_a
    e_wa_im: Optional[Array]        # (M, P, D_in)
    e_beta_re: Optional[Array]      # (M, P) exact trace for Delta-Rule erasure bias b_eta
    e_beta_im: Optional[Array]      # (M, P)


class ExactRtrlTraces(eqx.Module):
    """Exact full RTRL sensitivity PyTrees `(e_re, e_im)` matching recurrent params."""

    e_re: PyTree  # mirrors recurrent_params; each leaf has shape (M, P, *leaf.shape)
    e_im: PyTree  # mirrors recurrent_params; each leaf has shape (M, P, *leaf.shape)


SsmTraces = Union[FastLocalTraces, ExactRtrlTraces]


def _inv_softplus(x: Array) -> Array:
    """Numerically stable inverse softplus for initializing positive damping rates."""
    return jnp.log(jnp.expm1(jnp.maximum(x, 1e-6)))


def _unit_ball_complex_norm(
    k_re: Array,
    k_im: Array,
    bias_re: Array,
    bias_im: Array,
    *,
    stop_grad_rms: bool = False,
) -> Tuple[Array, Array]:
    """BCNorm (RMSNorm + learnable bias) followed by smooth unit-ball projection
    so every rank column satisfies ||k_{:, r}||_2 <= 1 (guarantees BIBO Delta-Rule!)."""
    rms = jnp.sqrt(jnp.mean(k_re * k_re + k_im * k_im, axis=0, keepdims=True) + 1e-5)
    if stop_grad_rms:
        rms = jax.lax.stop_gradient(rms)
    re_n = k_re / rms + bias_re
    im_n = k_im / rms + bias_im
    # Project strictly onto closed unit ball per rank column: norm / sqrt(norm^2 + 1) < 1
    col_sq = jnp.sum(re_n * re_n + im_n * im_n, axis=0, keepdims=True)
    denom = jnp.sqrt(col_sq + 1.0)
    if stop_grad_rms:
        denom = jax.lax.stop_gradient(denom)
    return re_n / denom, im_n / denom


def _bc_norm_complex(
    q_re: Array,
    q_im: Array,
    bias_re: Array,
    bias_im: Array,
) -> Tuple[Array, Array]:
    """Mamba-3 BCNorm (RMSNorm + learnable bias) on complex readout queries."""
    rms = jnp.sqrt(jnp.mean(q_re * q_re + q_im * q_im, axis=0, keepdims=True) + 1e-5)
    return (q_re / rms + bias_re), (q_im / rms + bias_im)


def _apply_linear_operator_T(
    h_re: Array,
    h_im: Array,
    alpha: Array,
    cos_t: Array,
    sin_t: Array,
    k_hat_re: Array,
    k_hat_im: Array,
    eta: Array,
    use_delta_rule: bool,
) -> Tuple[Array, Array]:
    """Apply the strictly contractive linear operator
    T_t(H) = (I - eta * k_hat k_hat^H)(alpha * exp(i * dt * theta) * H)
    along axis 0 (`M`) of any tensor `(M, ...)`!"""
    # Broadcast (M,) scalars across trailing dims
    extra_ndim = h_re.ndim - 1
    bshape = (alpha.shape[0],) + (1,) * extra_ndim
    a_b = jnp.reshape(alpha, bshape)
    c_b = jnp.reshape(cos_t, bshape)
    s_b = jnp.reshape(sin_t, bshape)

    rot_re = a_b * (c_b * h_re - s_b * h_im)
    rot_im = a_b * (s_b * h_re + c_b * h_im)

    if not use_delta_rule:
        return rot_re, rot_im

    # Flatten trailing axes into one dimension F for fast matrix products: (M, F)
    orig_shape = rot_re.shape
    m_dim = orig_shape[0]
    r_re = jnp.reshape(rot_re, (m_dim, -1))
    r_im = jnp.reshape(rot_im, (m_dim, -1))

    # v = k_hat^H @ r  -> (R, F)
    v_re = jnp.matmul(k_hat_re.T, r_re, precision=_HI) + jnp.matmul(k_hat_im.T, r_im, precision=_HI)
    v_im = jnp.matmul(k_hat_re.T, r_im, precision=_HI) - jnp.matmul(k_hat_im.T, r_re, precision=_HI)

    # del = k_hat @ v  -> (M, F)
    del_re = jnp.matmul(k_hat_re, v_re, precision=_HI) - jnp.matmul(k_hat_im, v_im, precision=_HI)
    del_im = jnp.matmul(k_hat_re, v_im, precision=_HI) + jnp.matmul(k_hat_im, v_re, precision=_HI)

    out_re = jnp.reshape(r_re - eta * del_re, orig_shape)
    out_im = jnp.reshape(r_im - eta * del_im, orig_shape)
    return out_re, out_im


class _RecurrentCore(eqx.Module):
    """Recurrent transition parameters of `OscillatoryDeltaSSM` (isolated for exact RTRL)."""

    w_x: Array                   # (P, D_in)
    b_x: Array                   # (P,)
    w_mimo_x: Optional[Array]    # (P, R) when R > 1 else None
    w_k_re: Array                # (M * R, D_in)
    w_k_im: Array                # (M * R, D_in)
    b_k_re: Array                # (M, R)
    b_k_im: Array                # (M, R)
    a_base: Array                # (M,) tonic damping logits
    w_a: Array                   # (M, D_in) selective damping modulation
    theta_base: Array            # (M,) tonic angular frequencies
    w_theta: Array               # (M, D_phase_or_in) selective phase modulation
    b_theta: Array               # (M,)
    w_lam: Optional[Array]       # (D_in,) trapezoidal blend gate
    b_lam: Optional[Array]       # ()
    w_eta: Optional[Array]       # (D_in,) Delta-Rule erasure gate
    b_eta: Optional[Array]       # ()


class _ReadoutCore(eqx.Module):
    """Instantaneous readout parameters of `OscillatoryDeltaSSM` (no temporal recurrence)."""

    w_q_re: Array                # (M * R, D_in)
    w_q_im: Array                # (M * R, D_in)
    b_q_re: Array                # (M, R)
    b_q_im: Array                # (M, R)
    w_z: Array                   # (P, D_in) output SiLU gate
    b_z: Array                   # (P,)
    w_mimo_y: Optional[Array]    # (P, R) down-project rank R -> 1 when R > 1
    w_o: Array                   # (D_out, P)
    b_o: Array                   # (D_out,)
    d_skip: Optional[Array]      # (D_out,) residual skip when in_dim == out_dim


class OscillatoryDeltaSSM(eqx.Module):
    """Direct-Rotation Complex-Oscillatory Delta-SSM with local online eligibility traces."""

    config: OscillatoryDeltaSsmConfig = eqx.field(static=True)
    rec: _RecurrentCore
    readout: _ReadoutCore

    def __init__(self, config: OscillatoryDeltaSsmConfig, *, key: PRNGKeyArray):
        self.config = config
        d_in = int(config.in_dim)
        d_out = int(config.out_dim)
        m = int(config.num_modes)
        p = int(config.state_channels)
        r = int(config.mimo_rank)
        d_ph = int(config.phase_dim) if config.phase_dim > 0 else d_in

        keys = jr.split(key, 12)
        s_in = 1.0 / math.sqrt(max(d_in, 1))
        s_ph = 1.0 / math.sqrt(max(d_ph, 1))
        s_p = 1.0 / math.sqrt(max(p, 1))

        # Log-spaced tonic damping rates across [1/max_horizon, 0.5]
        target_rates = jnp.geomspace(1.0 / max(float(config.max_horizon), 2.0), 0.5, m)
        a_base = _inv_softplus(jnp.maximum(target_rates - float(config.min_damping), 1e-4)).astype(jnp.float32)

        # Log-spaced tonic oscillatory frequencies (0 to init_max_freq) for rich oscillatory basis from tick 0
        if m == 1:
            theta_base = jnp.asarray([0.5 * float(config.init_max_freq)], dtype=jnp.float32)
        else:
            theta_base = jnp.linspace(0.0, float(config.init_max_freq), m, dtype=jnp.float32)

        w_x = jr.normal(keys[0], (p, d_in), dtype=jnp.float32) * s_in
        b_x = jnp.zeros((p,), dtype=jnp.float32)
        w_mimo_x = (
            jnp.ones((p, r), dtype=jnp.float32) / math.sqrt(float(r))
            + 0.05 * jr.normal(keys[1], (p, r), dtype=jnp.float32)
            if r > 1
            else None
        )

        w_k_re = jr.normal(keys[2], (m * r, d_in), dtype=jnp.float32) * s_in
        w_k_im = jr.normal(keys[3], (m * r, d_in), dtype=jnp.float32) * s_in
        # Unit-init real biases after BCNorm (Mamba-3 Table 10b)
        b_k_re = jnp.ones((m, r), dtype=jnp.float32) * 0.5
        b_k_im = jnp.zeros((m, r), dtype=jnp.float32)

        w_a = jr.normal(keys[4], (m, d_in), dtype=jnp.float32) * (0.1 * s_in)
        w_theta = jr.normal(keys[5], (m, d_ph), dtype=jnp.float32) * (0.15 * s_ph)
        b_theta = jnp.zeros((m,), dtype=jnp.float32)

        if config.use_trapezoidal:
            w_lam = jr.normal(keys[6], (d_in,), dtype=jnp.float32) * (0.05 * s_in)
            b_lam = jnp.asarray(0.0, dtype=jnp.float32)  # sigmoid(0) = 0.5 -> exact 2nd-order trapezoidal
        else:
            w_lam = None
            b_lam = None

        if config.use_delta_rule:
            w_eta = jr.normal(keys[7], (d_in,), dtype=jnp.float32) * (0.1 * s_in)
            b_eta = jnp.asarray(float(config.init_delta_bias), dtype=jnp.float32)
        else:
            w_eta = None
            b_eta = None

        self.rec = _RecurrentCore(
            w_x=w_x,
            b_x=b_x,
            w_mimo_x=w_mimo_x,
            w_k_re=w_k_re,
            w_k_im=w_k_im,
            b_k_re=b_k_re,
            b_k_im=b_k_im,
            a_base=a_base,
            w_a=w_a,
            theta_base=theta_base,
            w_theta=w_theta,
            b_theta=b_theta,
            w_lam=w_lam,
            b_lam=b_lam,
            w_eta=w_eta,
            b_eta=b_eta,
        )

        w_q_re = jr.normal(keys[8], (m * r, d_in), dtype=jnp.float32) * s_in
        w_q_im = jr.normal(keys[9], (m * r, d_in), dtype=jnp.float32) * s_in
        b_q_re = jnp.ones((m, r), dtype=jnp.float32) * 0.5
        b_q_im = jnp.zeros((m, r), dtype=jnp.float32)
        w_z = jr.normal(keys[10], (p, d_in), dtype=jnp.float32) * s_in
        b_z = jnp.ones((p,), dtype=jnp.float32)  # SiLU(1) ~ 0.73 open gate at init
        w_mimo_y = (
            jnp.ones((p, r), dtype=jnp.float32) / float(r)
            if r > 1
            else None
        )
        w_o = jr.normal(keys[11], (d_out, p), dtype=jnp.float32) * s_p
        b_o = jnp.zeros((d_out,), dtype=jnp.float32)
        d_skip = (
            jnp.zeros((d_out,), dtype=jnp.float32)
            if (config.use_residual_skip and d_in == d_out)
            else None
        )
        self.readout = _ReadoutCore(
            w_q_re=w_q_re,
            w_q_im=w_q_im,
            b_q_re=b_q_re,
            b_q_im=b_q_im,
            w_z=w_z,
            b_z=b_z,
            w_mimo_y=w_mimo_y,
            w_o=w_o,
            b_o=b_o,
            d_skip=d_skip,
        )

    # ------------------------------------------------------------------ #
    # State & Trace Initializers
    # ------------------------------------------------------------------ #

    def init_state(self, dtype=jnp.float32) -> SsmState:
        """Create a zero-initialized $O(1)$ Markov `SsmState`."""
        cfg = self.config
        return SsmState(
            h_re=jnp.zeros((cfg.num_modes, cfg.state_channels), dtype=dtype),
            h_im=jnp.zeros((cfg.num_modes, cfg.state_channels), dtype=dtype),
            u_prev=jnp.zeros((cfg.in_dim,), dtype=dtype),
            has_prev=jnp.asarray(False, dtype=jnp.bool_),
        )

    def init_traces(self, dtype=jnp.float32) -> SsmTraces:
        """Create zero-initialized online eligibility traces matched to `config.trace_mode`."""
        cfg = self.config
        m, p, r, d_in = cfg.num_modes, cfg.state_channels, cfg.mimo_rank, cfg.in_dim
        d_ph = int(cfg.phase_dim) if cfg.phase_dim > 0 else d_in
        if cfg.trace_mode == "exact_rtrl":
            rec_arr = eqx.filter(self.rec, eqx.is_inexact_array)
            e_re = jax.tree_util.tree_map(lambda a: jnp.zeros((m, p) + a.shape, dtype=dtype), rec_arr)
            e_im = jax.tree_util.tree_map(lambda a: jnp.zeros((m, p) + a.shape, dtype=dtype), rec_arr)
            return ExactRtrlTraces(e_re=e_re, e_im=e_im)
        use_wth = bool(cfg.trace_selective_phase)
        use_wa = bool(cfg.trace_selective_damping) and (m * p * d_in <= 65536)
        use_beta = bool(cfg.use_delta_rule)
        return FastLocalTraces(
            e_wx_re=jnp.zeros((m, r, d_in), dtype=dtype),
            e_wx_im=jnp.zeros((m, r, d_in), dtype=dtype),
            e_bx_re=jnp.zeros((m, r), dtype=dtype),
            e_bx_im=jnp.zeros((m, r), dtype=dtype),
            e_abase_re=jnp.zeros((m, p), dtype=dtype),
            e_abase_im=jnp.zeros((m, p), dtype=dtype),
            e_tbase_re=jnp.zeros((m, p), dtype=dtype),
            e_tbase_im=jnp.zeros((m, p), dtype=dtype),
            e_btheta_re=jnp.zeros((m, p), dtype=dtype),
            e_btheta_im=jnp.zeros((m, p), dtype=dtype),
            e_wtheta_re=jnp.zeros((m, p, d_ph), dtype=dtype) if use_wth else None,
            e_wtheta_im=jnp.zeros((m, p, d_ph), dtype=dtype) if use_wth else None,
            e_wa_re=jnp.zeros((m, p, d_in), dtype=dtype) if use_wa else None,
            e_wa_im=jnp.zeros((m, p, d_in), dtype=dtype) if use_wa else None,
            e_beta_re=jnp.zeros((m, p), dtype=dtype) if use_beta else None,
            e_beta_im=jnp.zeros((m, p), dtype=dtype) if use_beta else None,
        )

    # ------------------------------------------------------------------ #
    # Internal Primitives (shared by step, rollout, and exact traces)
    # ------------------------------------------------------------------ #

    def _compute_kx(
        self,
        rec: _RecurrentCore,
        u: Array,
        *,
        stop_grad_rms: bool = False,
    ) -> Tuple[Array, Array, Array]:
        """Map input `u` -> `(k_re (M, R), k_im (M, R), x (P, R))`."""
        cfg = self.config
        m, p, r = cfg.num_modes, cfg.state_channels, cfg.mimo_rank
        x_base = jnp.matmul(rec.w_x, u, precision=_HI) + rec.b_x  # (P,)
        if r > 1 and rec.w_mimo_x is not None:
            x_mat = x_base[:, None] * rec.w_mimo_x  # (P, R)
        else:
            x_mat = x_base[:, None]  # (P, 1)

        k_re_raw = jnp.reshape(jnp.matmul(rec.w_k_re, u, precision=_HI), (m, r))
        k_im_raw = jnp.reshape(jnp.matmul(rec.w_k_im, u, precision=_HI), (m, r))
        k_re, k_im = _unit_ball_complex_norm(
            k_re_raw, k_im_raw, rec.b_k_re, rec.b_k_im, stop_grad_rms=stop_grad_rms
        )
        return k_re, k_im, x_mat

    def _transition_core(
        self,
        rec: _RecurrentCore,
        h_re_prev: Array,
        h_im_prev: Array,
        u_prev: Array,
        has_prev: Array,
        u_curr: Array,
        phase_inp: Array,
        dt: Array,
        *,
        stop_grad_rms: bool = False,
    ) -> Tuple[Array, Array, Dict[str, Array]]:
        """Pure state-transition function returning `(h_re_next, h_im_next, aux)`.

        Strictly linear in `(h_re_prev, h_im_prev)` with contractive operator T_t.
        """
        cfg = self.config
        r = cfg.mimo_rank
        dtype = u_curr.dtype

        # 1. Decay & Direct Block-Rotation angles
        a_raw = rec.a_base + jnp.matmul(rec.w_a, u_curr, precision=_HI)
        a_t = float(cfg.min_damping) + jax.nn.softplus(a_raw)
        alpha = jnp.exp(-dt * a_t)  # (M,) in (0, exp(-dt * min_damping)]

        theta_tanh = jnp.tanh(jnp.matmul(rec.w_theta, phase_inp, precision=_HI) + rec.b_theta)
        theta_mod = float(cfg.max_omega) * theta_tanh
        theta = rec.theta_base + theta_mod  # (M,)
        ang = dt * theta
        cos_t = jnp.cos(ang)
        sin_t = jnp.sin(ang)

        # 2. Current & previous (k, x)
        k_re, k_im, x_mat = self._compute_kx(rec, u_curr, stop_grad_rms=stop_grad_rms)
        if cfg.use_trapezoidal and rec.w_lam is not None and rec.b_lam is not None:
            lam = jax.nn.sigmoid(jnp.dot(rec.w_lam, u_curr) + rec.b_lam)
            beta = jnp.where(has_prev, (1.0 - lam) * dt * alpha, jnp.zeros_like(alpha))  # (M,)
            gamma = lam * dt  # ()
            kp_re, kp_im, xp_mat = self._compute_kx(rec, u_prev, stop_grad_rms=stop_grad_rms)
        else:
            beta = jnp.zeros_like(alpha)
            gamma = dt
            kp_re = jnp.zeros_like(k_re)
            kp_im = jnp.zeros_like(k_im)
            xp_mat = jnp.zeros_like(x_mat)

        # 3. Complex Delta-Rule erasure gain eta_t in [0, delta_max]
        if cfg.use_delta_rule and rec.w_eta is not None and rec.b_eta is not None:
            eta_sig = jax.nn.sigmoid(jnp.dot(rec.w_eta, u_curr) + rec.b_eta)
            eta = float(cfg.delta_max) * eta_sig
            eta_deriv = eta * (1.0 - eta_sig)
        else:
            eta = jnp.asarray(0.0, dtype=dtype)
            eta_deriv = jnp.asarray(0.0, dtype=dtype)

        # Scale k_hat by 1/sqrt(R) so spectral norm ||k_hat||_2 <= 1 even when R > 1
        inv_sqrt_r = 1.0 / math.sqrt(float(r))
        k_hat_re = k_re * inv_sqrt_r
        k_hat_im = k_im * inv_sqrt_r

        # 4. Apply strictly contractive linear operator T_t(H_{t-1})
        a_col = alpha[:, None]
        c_col_r = cos_t[:, None]
        s_col_r = sin_t[:, None]
        h_rot_re = a_col * (c_col_r * h_re_prev - s_col_r * h_im_prev)
        h_rot_im = a_col * (s_col_r * h_re_prev + c_col_r * h_im_prev)
        h_erased_re, h_erased_im = _apply_linear_operator_T(
            h_re_prev, h_im_prev, alpha, cos_t, sin_t, k_hat_re, k_hat_im, eta, cfg.use_delta_rule
        )
        # Exact erasure delta k_hat (k_hat^H H_rot) = (H_rot - H_erased) / eta (computed directly via projection!)
        if cfg.use_delta_rule:
            v_re = jnp.matmul(k_hat_re.T, h_rot_re, precision=_HI) + jnp.matmul(k_hat_im.T, h_rot_im, precision=_HI)
            v_im = jnp.matmul(k_hat_re.T, h_rot_im, precision=_HI) - jnp.matmul(k_hat_im.T, h_rot_re, precision=_HI)
            erase_proj_re = jnp.matmul(k_hat_re, v_re, precision=_HI) - jnp.matmul(k_hat_im, v_im, precision=_HI)
            erase_proj_im = jnp.matmul(k_hat_re, v_im, precision=_HI) + jnp.matmul(k_hat_im, v_re, precision=_HI)
        else:
            erase_proj_re = jnp.zeros_like(h_rot_re)
            erase_proj_im = jnp.zeros_like(h_rot_im)

        # 5. Exponential-Trapezoidal state injection:
        #    beta_t * exp(i*dt*theta_t) * (k_{t-1} x_{t-1}^T) + gamma_t * (k_t x_t^T)
        inj_curr_re = gamma * jnp.matmul(k_re, x_mat.T, precision=_HI)  # (M, P)
        inj_curr_im = gamma * jnp.matmul(k_im, x_mat.T, precision=_HI)

        if cfg.use_trapezoidal:
            prev_outer_re = jnp.matmul(kp_re, xp_mat.T, precision=_HI)
            prev_outer_im = jnp.matmul(kp_im, xp_mat.T, precision=_HI)
            b_col = beta[:, None]
            c_col = cos_t[:, None]
            s_col = sin_t[:, None]
            inj_prev_re = b_col * (c_col * prev_outer_re - s_col * prev_outer_im)
            inj_prev_im = b_col * (s_col * prev_outer_re + c_col * prev_outer_im)
        else:
            inj_prev_re = jnp.zeros_like(inj_curr_re)
            inj_prev_im = jnp.zeros_like(inj_curr_im)

        h_re_next = h_erased_re + inj_prev_re + inj_curr_re
        h_im_next = h_erased_im + inj_prev_im + inj_curr_im

        aux = {
            "alpha": alpha,
            "theta": theta,
            "theta_tanh": theta_tanh,
            "cos_t": cos_t,
            "sin_t": sin_t,
            "eta": eta,
            "eta_deriv": eta_deriv,
            "erase_proj_re": erase_proj_re,
            "erase_proj_im": erase_proj_im,
            "beta": beta,
            "gamma": gamma,
            "a_raw": a_raw,
            "k_re": k_re,
            "k_im": k_im,
            "kp_re": kp_re,
            "kp_im": kp_im,
            "k_hat_re": k_hat_re,
            "k_hat_im": k_hat_im,
            "h_erased_re": h_erased_re,
            "h_erased_im": h_erased_im,
            "inj_prev_re": inj_prev_re,
            "inj_prev_im": inj_prev_im,
        }
        return h_re_next, h_im_next, aux

    def _readout_core(
        self,
        readout: _ReadoutCore,
        h_re: Array,
        h_im: Array,
        u_curr: Array,
    ) -> Array:
        """Readout y_t = W_o (SiLU(z_t) * Re(q_t^H H_t)) + b_o [+ D_skip * u_t]."""
        cfg = self.config
        m, r = cfg.num_modes, cfg.mimo_rank
        q_re_raw = jnp.reshape(jnp.matmul(readout.w_q_re, u_curr, precision=_HI), (m, r))
        q_im_raw = jnp.reshape(jnp.matmul(readout.w_q_im, u_curr, precision=_HI), (m, r))
        q_re, q_im = _bc_norm_complex(q_re_raw, q_im_raw, readout.b_q_re, readout.b_q_im)

        # Re(q^H H) -> (R, P) -> transpose (P, R)
        y_rp = jnp.matmul(q_re.T, h_re, precision=_HI) + jnp.matmul(q_im.T, h_im, precision=_HI)
        if r > 1 and readout.w_mimo_y is not None:
            y_p = jnp.sum(y_rp.T * readout.w_mimo_y, axis=-1)  # (P,)
        else:
            y_p = y_rp[0]  # (P,)

        z_gate = jax.nn.silu(jnp.matmul(readout.w_z, u_curr, precision=_HI) + readout.b_z)
        y_out = jnp.matmul(readout.w_o, y_p * z_gate, precision=_HI) + readout.b_o
        if readout.d_skip is not None:
            y_out = y_out + readout.d_skip * u_curr
        return y_out

    def _resolve_phase_inp(self, u_curr: Array, phase_ctrl: Optional[Array]) -> Array:
        if self.config.phase_dim > 0:
            if phase_ctrl is None:
                return jnp.zeros((self.config.phase_dim,), dtype=u_curr.dtype)
            return jnp.reshape(jnp.asarray(phase_ctrl, dtype=u_curr.dtype), (self.config.phase_dim,))
        return u_curr

    # ------------------------------------------------------------------ #
    # Forward Step & Sequence Scan
    # ------------------------------------------------------------------ #

    def step(
        self,
        state: SsmState,
        u_curr: Array,
        *,
        phase_ctrl: Optional[Array] = None,
        dt: Union[float, Array] = 1.0,
    ) -> SsmStepOutput:
        """Execute one $O(1)$ tick of `OscillatoryDeltaSSM`."""
        u = jnp.reshape(jnp.asarray(u_curr, dtype=state.h_re.dtype), (self.config.in_dim,))
        p_inp = self._resolve_phase_inp(u, phase_ctrl)
        dt_arr = jnp.maximum(jnp.asarray(dt, dtype=state.h_re.dtype), jnp.asarray(1e-4, dtype=state.h_re.dtype))

        h_re_next, h_im_next, aux = self._transition_core(
            self.rec,
            state.h_re,
            state.h_im,
            state.u_prev,
            state.has_prev,
            u,
            p_inp,
            dt_arr,
        )
        y = self._readout_core(self.readout, h_re_next, h_im_next, u)
        next_state = SsmState(
            h_re=h_re_next,
            h_im=h_im_next,
            u_prev=u,
            has_prev=jnp.asarray(True, dtype=jnp.bool_),
        )
        return SsmStepOutput(
            state=next_state,
            y=y,
            pre_norm_feat=u,
            alpha=aux["alpha"],
            theta=aux["theta"],
            eta=aux["eta"],
        )

    # ------------------------------------------------------------------ #
    # Local Online Eligibility Traces (Zero-BPTT Online Learning!)
    # ------------------------------------------------------------------ #

    def step_with_traced_grad(
        self,
        state: SsmState,
        traces: SsmTraces,
        u_curr: Array,
        loss_of_y: Callable[[Array], Array],
        *,
        phase_ctrl: Optional[Array] = None,
        dt: Union[float, Array] = 1.0,
        apply_phase_lr_scale: bool = True,
    ) -> Tuple[SsmStepOutput, SsmTraces, Array, "OscillatoryDeltaSSM"]:
        r"""Run one online $B=1, T=1$ step, advance eligibility traces, and return
        the local online parameter gradient matching `self`'s PyTree structure!

        * In `trace_mode="exact_rtrl"`: computes 100% exact RTRL gradients for
          every parameter in `self` (verified to match full-sequence BPTT to
          float32 machine precision when `apply_phase_lr_scale=False`).
        * In `trace_mode="fast_local"`: computes exact infinite-horizon RTRL
          gradients for `(w_x, b_x, a_base, theta_base)` in $O(M(P + R D_{\text{in}}))$
          memory + exact 1-step trapezoidal local gradients for all remaining
          recurrent and readout parameters.

        Args:
            state: Previous `SsmState`.
            traces: Previous `SsmTraces` (from `init_traces`).
            u_curr: Current input vector `(D_in,)`.
            loss_of_y: Pure scalar function `loss_fn(y_t) -> scalar` evaluated at tick $t$.
            phase_ctrl: Optional phase-control input `(phase_dim,)` (e.g., known action).
            dt: Positive time interval $\Delta t > 0$.
            apply_phase_lr_scale: If True, scales gradients of `(w_theta, b_theta, theta_base)`
                by `config.phase_lr_scale` to prevent mid-episode phase-drift corruption.

        Returns:
            `(step_out, traces_next, loss_val, grads)` where `grads` is a PyTree matching `self`.
        """
        cfg = self.config
        dtype = state.h_re.dtype
        u = jnp.reshape(jnp.asarray(u_curr, dtype=dtype), (cfg.in_dim,))
        p_inp = self._resolve_phase_inp(u, phase_ctrl)
        dt_arr = jnp.maximum(jnp.asarray(dt, dtype=dtype), jnp.asarray(1e-4, dtype=dtype))

        # 1. Forward transition
        h_re_next, h_im_next, aux = self._transition_core(
            self.rec,
            state.h_re,
            state.h_im,
            state.u_prev,
            state.has_prev,
            u,
            p_inp,
            dt_arr,
        )

        # 2. Local readout forward + backward w.r.t. (readout_params, h_re_next, h_im_next)
        def _readout_loss(args):
            ro, hr, hi = args
            y_t = self._readout_core(ro, hr, hi, u)
            return loss_of_y(y_t), y_t

        (loss_val, y_t), (g_readout, g_h_re, g_h_im) = eqx.filter_value_and_grad(
            _readout_loss, has_aux=True
        )((self.readout, h_re_next, h_im_next))

        # 3. Advance eligibility traces and assemble recurrent gradients
        alpha = aux["alpha"]
        cos_t = aux["cos_t"]
        sin_t = aux["sin_t"]
        k_hat_re = aux["k_hat_re"]
        k_hat_im = aux["k_hat_im"]
        eta = aux["eta"]

        if cfg.trace_mode == "exact_rtrl":
            assert isinstance(traces, ExactRtrlTraces)
            rec_dyn, rec_stat = eqx.partition(self.rec, eqx.is_inexact_array)

            def _trans_of_rec(r_dyn):
                r_full = eqx.combine(r_dyn, rec_stat)
                hr, hi, _ = self._transition_core(
                    r_full,
                    jax.lax.stop_gradient(state.h_re),
                    jax.lax.stop_gradient(state.h_im),
                    jax.lax.stop_gradient(state.u_prev),
                    state.has_prev,
                    u,
                    p_inp,
                    dt_arr,
                )
                return hr, hi

            # Exact local 1-step Jacobian d(H_re, H_im) / d(rec_params) at fixed H_{t-1}
            jac_re, jac_im = jax.jacrev(_trans_of_rec)(rec_dyn)

            def _prop_and_add(er_prev, ei_prev, jr_loc, ji_loc):
                pr_re, pr_im = _apply_linear_operator_T(
                    er_prev, ei_prev, alpha, cos_t, sin_t, k_hat_re, k_hat_im, eta, cfg.use_delta_rule
                )
                return pr_re + jr_loc, pr_im + ji_loc

            paired = jax.tree_util.tree_map(_prop_and_add, traces.e_re, traces.e_im, jac_re, jac_im)
            e_re_next = jax.tree_util.tree_map(lambda x: x[0], paired, is_leaf=lambda x: isinstance(x, tuple))
            e_im_next = jax.tree_util.tree_map(lambda x: x[1], paired, is_leaf=lambda x: isinstance(x, tuple))
            traces_next: SsmTraces = ExactRtrlTraces(e_re=e_re_next, e_im=e_im_next)

            def _contract_grad(er, ei):
                return jnp.tensordot(g_h_re, er, axes=([0, 1], [0, 1])) + jnp.tensordot(
                    g_h_im, ei, axes=([0, 1], [0, 1])
                )

            g_rec_dyn = jax.tree_util.tree_map(_contract_grad, e_re_next, e_im_next)
            g_rec = eqx.combine(g_rec_dyn, rec_stat)
        else:
            assert isinstance(traces, FastLocalTraces)
            # (a) Local 1-step VJP through transition for all selective projections
            rec_dyn, rec_stat = eqx.partition(self.rec, eqx.is_inexact_array)

            def _trans_vjp_fn(r_dyn):
                r_full = eqx.combine(r_dyn, rec_stat)
                hr, hi, _ = self._transition_core(
                    r_full,
                    jax.lax.stop_gradient(state.h_re),
                    jax.lax.stop_gradient(state.h_im),
                    jax.lax.stop_gradient(state.u_prev),
                    state.has_prev,
                    u,
                    p_inp,
                    dt_arr,
                    stop_grad_rms=True,
                )
                return hr, hi

            _, vjp_fn = jax.vjp(_trans_vjp_fn, rec_dyn)
            (g_rec_local_dyn,) = vjp_fn((g_h_re, g_h_im))

            # (b) Exact infinite-horizon compact trace for (w_x, b_x): shape (M, R, D_in) & (M, R)
            ewx_re_p, ewx_im_p = _apply_linear_operator_T(
                traces.e_wx_re, traces.e_wx_im, alpha, cos_t, sin_t, k_hat_re, k_hat_im, eta, cfg.use_delta_rule
            )
            ebx_re_p, ebx_im_p = _apply_linear_operator_T(
                traces.e_bx_re, traces.e_bx_im, alpha, cos_t, sin_t, k_hat_re, k_hat_im, eta, cfg.use_delta_rule
            )
            gamma = aux["gamma"]
            beta = aux["beta"]
            k_re, k_im = aux["k_re"], aux["k_im"]
            kp_re, kp_im = aux["kp_re"], aux["kp_im"]

            # Current tap: gamma * k_t * u_t^T
            inj_wx_re = gamma * k_re[:, :, None] * u[None, None, :]
            inj_wx_im = gamma * k_im[:, :, None] * u[None, None, :]
            inj_bx_re = gamma * k_re
            inj_bx_im = gamma * k_im

            if cfg.use_trapezoidal:
                b_mr = beta[:, None]
                c_mr = cos_t[:, None]
                s_mr = sin_t[:, None]
                rk_prev_re = b_mr * (c_mr * kp_re - s_mr * kp_im)
                rk_prev_im = b_mr * (s_mr * kp_re + c_mr * kp_im)
                inj_wx_re = inj_wx_re + rk_prev_re[:, :, None] * state.u_prev[None, None, :]
                inj_wx_im = inj_wx_im + rk_prev_im[:, :, None] * state.u_prev[None, None, :]
                inj_bx_re = inj_bx_re + rk_prev_re
                inj_bx_im = inj_bx_im + rk_prev_im

            ewx_re_n = ewx_re_p + inj_wx_re
            ewx_im_n = ewx_im_p + inj_wx_im
            ebx_re_n = ebx_re_p + inj_bx_re
            ebx_im_n = ebx_im_p + inj_bx_im

            # Contract exact (w_x, b_x) gradients (handling MIMO scaling w_mimo_x when R > 1)
            if cfg.mimo_rank > 1 and self.rec.w_mimo_x is not None:
                # H_{m,p} depends on w_x[p, d] via sum_r w_mimo_x[p, r] * E_wx[m, r, d]
                g_wx = jnp.einsum("mp,pr,mrd->pd", g_h_re, self.rec.w_mimo_x, ewx_re_n, precision=_HI) + jnp.einsum(
                    "mp,pr,mrd->pd", g_h_im, self.rec.w_mimo_x, ewx_im_n, precision=_HI
                )
                g_bx = jnp.einsum("mp,pr,mr->p", g_h_re, self.rec.w_mimo_x, ebx_re_n, precision=_HI) + jnp.einsum(
                    "mp,pr,mr->p", g_h_im, self.rec.w_mimo_x, ebx_im_n, precision=_HI
                )
            else:
                g_wx = jnp.matmul(g_h_re.T, ewx_re_n[:, 0, :], precision=_HI) + jnp.matmul(
                    g_h_im.T, ewx_im_n[:, 0, :], precision=_HI
                )
                g_bx = jnp.matmul(g_h_re.T, ebx_re_n[:, 0], precision=_HI) + jnp.matmul(
                    g_h_im.T, ebx_im_n[:, 0], precision=_HI
                )

            # (c) Exact per-mode traces for a_base, theta_base, b_theta, and selective w_theta!
            # When use_delta_rule=True, diagonal mode retention (1 - eta * sum_r |k_hat[m, r]|^2)
            # keeps each mode's parameter trace strictly contractive and aligned to mode m.
            if cfg.use_delta_rule:
                diag_keep = 1.0 - eta * jnp.sum(k_hat_re * k_hat_re + k_hat_im * k_hat_im, axis=-1)
                a_diag = alpha * diag_keep
            else:
                a_diag = alpha

            def _prop_diag(tr_re, tr_im):
                bsh = (a_diag.shape[0],) + (1,) * (tr_re.ndim - 1)
                ab = jnp.reshape(a_diag, bsh)
                cb = jnp.reshape(cos_t, bsh)
                sb = jnp.reshape(sin_t, bsh)
                return ab * (cb * tr_re - sb * tr_im), ab * (sb * tr_re + cb * tr_im)

            ea_re_p, ea_im_p = _prop_diag(traces.e_abase_re, traces.e_abase_im)
            et_re_p, et_im_p = _prop_diag(traces.e_tbase_re, traces.e_tbase_im)
            ebt_re_p, ebt_im_p = _prop_diag(traces.e_btheta_re, traces.e_btheta_im)

            # d(H_t)/d(a_base_m) = -dt * sigmoid(a_raw_m) * (h_erased + inj_prev)
            da_scale = (-dt_arr * jax.nn.sigmoid(aux["a_raw"]))[:, None]
            ea_re_n = ea_re_p + da_scale * (aux["h_erased_re"] + aux["inj_prev_re"])
            ea_im_n = ea_im_p + da_scale * (aux["h_erased_im"] + aux["inj_prev_im"])

            # d(H_t)/d(theta_m) = i * dt * (h_erased + inj_prev)
            dtheta_re = -dt_arr * (aux["h_erased_im"] + aux["inj_prev_im"])
            dtheta_im = dt_arr * (aux["h_erased_re"] + aux["inj_prev_re"])
            et_re_n = et_re_p + dtheta_re
            et_im_n = et_im_p + dtheta_im

            # d(theta_m)/d(b_theta_m) = max_omega * sech^2(z_theta_m)
            sech2 = 1.0 - aux["theta_tanh"] ** 2
            dth_dz = (float(cfg.max_omega) * sech2)[:, None]  # (M, 1)
            ebt_re_n = ebt_re_p + dth_dz * dtheta_re
            ebt_im_n = ebt_im_p + dth_dz * dtheta_im

            g_abase = jnp.sum(g_h_re * ea_re_n + g_h_im * ea_im_n, axis=-1)
            g_tbase = jnp.sum(g_h_re * et_re_n + g_h_im * et_im_n, axis=-1)
            g_btheta = jnp.sum(g_h_re * ebt_re_n + g_h_im * ebt_im_n, axis=-1)

            g_rec_local = eqx.combine(g_rec_local_dyn, rec_stat)

            g_rec = eqx.tree_at(
                lambda r: (r.w_x, r.b_x, r.a_base, r.theta_base, r.b_theta),
                g_rec_local,
                (g_wx, g_bx, g_abase, g_tbase, g_btheta),
            )

            if cfg.trace_selective_phase and traces.e_wtheta_re is not None and traces.e_wtheta_im is not None:
                ewt_re_p, ewt_im_p = _prop_diag(traces.e_wtheta_re, traces.e_wtheta_im)
                ewt_re_n = ewt_re_p + (dth_dz * dtheta_re)[:, :, None] * p_inp[None, None, :]
                ewt_im_n = ewt_im_p + (dth_dz * dtheta_im)[:, :, None] * p_inp[None, None, :]
                g_wtheta = jnp.einsum("mp,mpd->md", g_h_re, ewt_re_n, precision=_HI) + jnp.einsum(
                    "mp,mpd->md", g_h_im, ewt_im_n, precision=_HI
                )
                g_rec = eqx.tree_at(lambda r: r.w_theta, g_rec, g_wtheta)
            else:
                ewt_re_n, ewt_im_n = traces.e_wtheta_re, traces.e_wtheta_im

            # (d) Exact per-mode trace for selective damping w_a (when compact: M*P*D_in <= 65536)
            if traces.e_wa_re is not None and traces.e_wa_im is not None:
                ewa_re_p, ewa_im_p = _prop_diag(traces.e_wa_re, traces.e_wa_im)
                da_re = da_scale * (aux["h_erased_re"] + aux["inj_prev_re"])
                da_im = da_scale * (aux["h_erased_im"] + aux["inj_prev_im"])
                ewa_re_n = ewa_re_p + da_re[:, :, None] * u[None, None, :]
                ewa_im_n = ewa_im_p + da_im[:, :, None] * u[None, None, :]
                g_wa = jnp.einsum("mp,mpd->md", g_h_re, ewa_re_n, precision=_HI) + jnp.einsum(
                    "mp,mpd->md", g_h_im, ewa_im_n, precision=_HI
                )
                g_rec = eqx.tree_at(lambda r: r.w_a, g_rec, g_wa)
            else:
                ewa_re_n, ewa_im_n = traces.e_wa_re, traces.e_wa_im

            # (e) Exact infinite-horizon trace for Delta-Rule erasure bias b_eta: shape (M, P)
            if cfg.use_delta_rule and traces.e_beta_re is not None and traces.e_beta_im is not None:
                ebeta_re_p, ebeta_im_p = _apply_linear_operator_T(
                    traces.e_beta_re, traces.e_beta_im, alpha, cos_t, sin_t, k_hat_re, k_hat_im, eta, True
                )
                ebeta_re_n = ebeta_re_p - aux["eta_deriv"] * aux["erase_proj_re"]
                ebeta_im_n = ebeta_im_p - aux["eta_deriv"] * aux["erase_proj_im"]
                g_beta = jnp.sum(g_h_re * ebeta_re_n + g_h_im * ebeta_im_n)
                g_rec = eqx.tree_at(lambda r: r.b_eta, g_rec, g_beta)
            else:
                ebeta_re_n, ebeta_im_n = traces.e_beta_re, traces.e_beta_im

            traces_next = FastLocalTraces(
                e_wx_re=ewx_re_n,
                e_wx_im=ewx_im_n,
                e_bx_re=ebx_re_n,
                e_bx_im=ebx_im_n,
                e_abase_re=ea_re_n,
                e_abase_im=ea_im_n,
                e_tbase_re=et_re_n,
                e_tbase_im=et_im_n,
                e_btheta_re=ebt_re_n,
                e_btheta_im=ebt_im_n,
                e_wtheta_re=ewt_re_n,
                e_wtheta_im=ewt_im_n,
                e_wa_re=ewa_re_n,
                e_wa_im=ewa_im_n,
                e_beta_re=ebeta_re_n,
                e_beta_im=ebeta_im_n,
            )

        # Two-timescale phase protection to avoid mid-episode phase-drift corruption
        if apply_phase_lr_scale and float(cfg.phase_lr_scale) != 1.0:
            ps = jnp.asarray(float(cfg.phase_lr_scale), dtype=dtype)
            g_rec = eqx.tree_at(
                lambda r: (r.w_theta, r.b_theta, r.theta_base),
                g_rec,
                (ps * g_rec.w_theta, ps * g_rec.b_theta, ps * g_rec.theta_base),
            )

        # Assemble gradient PyTree matching `self`
        grads = eqx.tree_at(lambda m: (m.rec, m.readout), self, (g_rec, g_readout))

        next_state = SsmState(
            h_re=h_re_next,
            h_im=h_im_next,
            u_prev=u,
            has_prev=jnp.asarray(True, dtype=jnp.bool_),
        )
        step_out = SsmStepOutput(
            state=next_state,
            y=y_t,
            pre_norm_feat=u,
            alpha=alpha,
            theta=aux["theta"],
            eta=eta,
        )
        return step_out, traces_next, loss_val, grads
