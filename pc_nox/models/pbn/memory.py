"""pbn/memory.py

Extensible recurrent memory cells for PBN's posterior pathway (Figure 1).

Each memory cell implements:
    `cell(x, h_prev, *, control_input=None, context=None, key=None, inference=False) -> (out, h_next)`
and pairs with a registered `state_shape(latent_shape, options, action_dim)`
(plus optional `init_state(...)`) so `PredictiveBrainNetwork.zero_activities`
can construct matching state skeletons from `PbnConfig` alone.

Cells may also implement:
  * `call_with_aux(...) -> (out, h_next, aux_loss, trace_info)` for:
      - internal local VFE losses (e.g. `TpchGraphMemoryCell`), and
      - exact local e-prop / tPC-E eligibility traces (`DpcGatedCell`, `ContinuousGatedCell`).

Built-in memory kinds:
  * `"cgc"`         : Continuous Gated Cell (Gütlin et al., 2026, p. 16), with
                      optional local e-prop eligibility trace support.
  * `"mamba3"`      : Mamba-3 Oscillatory Trapezoidal SSM cell (Lahoti et al.,
                      ICLR 2026; Liang & Song, 2026): data-dependent 2x2
                      complex rotary transitions $\\rho_t R(\\theta_t)$ (underdamped
                      oscillatory state tracking + bounded state accumulation),
                      exponential-trapezoidal input discretization $\\lambda_t$,
                      BC-RMSNorm with all-ones biases, action conditioning, and
                      exact 2x2-block rotational e-prop eligibility traces!
  * `"dpc_cgc"`     : Multi-timescale DPC-Modulated CGC: analytically derived
                      log-spaced gate biases (`auto_cgc_gate_biases`) +
                      multiplicative DPC transition modulation (`HyperNet` +
                      `ModulatedLinear`) driven by `control_input` (actions)
                      and/or top-down `context`, + full gated local e-prop/tPC-E
                      eligibility traces on input and gate weights!
  * `"gru"`         : Channel-wise GRU cell with residual output projection.
  * `"tpch_memory"` : Compact temporal `GraphModel` (`tPC-H` with log-spaced
                      leaky `tpch_control -> tpch_obs`) embedded directly inside
                      PBN's posterior memory slot! Performs fast local PC
                      settling (`settle_scan`), emits its local VFE as an aux
                      loss, and outputs a predictive dynamical prior.
  * `"none"` / `"identity"`: Stateless pass-through (used in `PBN classic PC`).

Register custom memory cells via `@register_memory("my_cell", state_shape=...)`.
"""

from dataclasses import dataclass
import inspect
from typing import Any, Callable, Dict, Mapping, Optional, Tuple
import zlib

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray
from pc_nox.models.graph.config import GraphModelConfig, NodeSpec
from pc_nox.models.graph.model import GraphModel
from pc_nox.models.graph.nodes.modulation import (
    HyperNet,
    ModulatedLinear,
    default_mod_norm,
)
from pc_nox.core.eligibility import log_spaced_alphas

from .calibration import auto_cgc_gate_biases, auto_mod_rank


def _channel_linear(weight: Array, bias: Optional[Array], x: Array) -> Array:
    """Apply a `(C_out, C_in)` linear projection along axis 0 for any tensor rank."""
    y = jnp.tensordot(weight, x, axes=([1], [0]))
    if bias is not None:
        y = y + jnp.reshape(bias, (-1,) + (1,) * (x.ndim - 1))
    return y


def _init_weight(in_c: int, out_c: int, key: PRNGKeyArray, scale: Optional[float] = None) -> Array:
    lim = (1.0 / max(in_c, 1) ** 0.5) if scale is None else float(scale)
    return jr.uniform(key, (out_c, in_c), minval=-lim, maxval=lim)


def _spatial_mean(x: Array) -> Array:
    """Reduce `(C, *spatial)` to `(C,)` channel mean (no-op for 1-D `(C,)`)."""
    if x.ndim == 1:
        return x
    return jnp.mean(x, axis=tuple(range(1, x.ndim)))


def _broadcast_channel(v: Array, target_ndim: int) -> Array:
    """Reshape `(C,)` to `(C, 1, ..., 1)` matching `target_ndim`."""
    if target_ndim == 1:
        return v
    return jnp.reshape(v, (-1,) + (1,) * (target_ndim - 1))


def _rms_norm_channel(x: Array, eps: float = 1e-5) -> Array:
    """Channel-wise RMS normalisation along axis 0 for any tensor rank."""
    rms = jnp.sqrt(jnp.mean(x * x, axis=0, keepdims=True) + jnp.asarray(eps, dtype=x.dtype))
    return x / rms


def _apply_rotary_2d(v: Array, cos_t: Array, sin_t: Array, n_pairs: int) -> Array:
    """Apply block-diagonal 2x2 rotation `R(theta)` to the first `2 * n_pairs` channels along axis 0."""
    if n_pairs <= 0:
        return v
    even = v[0 : 2 * n_pairs : 2]
    odd = v[1 : 2 * n_pairs : 2]
    rot_even = cos_t * even - sin_t * odd
    rot_odd = sin_t * even + cos_t * odd
    stacked = jnp.stack([rot_even, rot_odd], axis=1)
    rot_part = jnp.reshape(stacked, (2 * n_pairs,) + v.shape[1:])
    if 2 * n_pairs == v.shape[0]:
        return rot_part
    return jnp.concatenate([rot_part, v[2 * n_pairs :]], axis=0)


class MemoryCellBase(eqx.Module):
    """Base interface for all PBN posterior-pathway memory cells."""

    supports_trace: bool = eqx.field(static=True, default=False)
    handles_dh_probe: bool = eqx.field(static=True, default=False)

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        raise NotImplementedError

    def call_with_aux(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array, Array, Optional[Tuple[Array, ...]]]:
        """Run cell returning `(out, h_next, aux_loss, trace_info)`.

        Default delegates to `__call__` with zero `aux_loss` and `trace_info=None`.
        Cells supporting local eligibility traces return `trace_info=(keep_mean, gate_mean, x_mean)`.
        """
        sig_params = inspect.signature(self.__call__).parameters
        kwargs: Dict[str, Any] = {"key": key, "inference": inference}
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        if has_varkw or "control_input" in sig_params:
            kwargs["control_input"] = control_input
        if has_varkw or "context" in sig_params:
            kwargs["context"] = context
        out, h_next = self(x, h_prev, **kwargs)
        return out, h_next, jnp.asarray(0.0, dtype=x.dtype), None

    def trace_param_shapes(self) -> Tuple[Tuple[str, Tuple[int, ...], bool], ...]:
        """Return `(attr_name, shape, is_bias)` tuples for e-prop traced parameters."""
        return ()

    def update_trace(
        self,
        prev_trace: Tuple[Array, ...],
        trace_info: Tuple[Array, ...],
    ) -> Tuple[Array, ...]:
        """Advance local e-prop eligibility traces by one tick (zero BPTT)."""
        return prev_trace

    def trace_grad_augmentation(
        self,
        delta_vec: Array,
        prev_trace: Tuple[Array, ...],
        trace_info: Tuple[Array, ...],
    ) -> Tuple[Tuple[str, Array], ...]:
        """Return `(param_attr_name, historical_grad_delta)` pairs from past traces."""
        return ()


class IdentityMemory(MemoryCellBase):
    """Stateless pass-through memory cell (used in `PBN classic PC`)."""

    supports_trace: bool = eqx.field(static=True, default=False)

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        return x, h_prev


class ContinuousGatedCell(MemoryCellBase):
    """Continuous Gated Cell (CGC; Gütlin et al., 2026, Methods p. 16).

    Projects the current encoder representation along axis 0 into a compact
    `mem_dim`-dimensional memory state (default 32), updates the state via a
    learned sigmoid gate from `[h_prev, x_proj]`, projects the updated memory
    back into the input channel space, and adds it residually to `x`.

    Supports optional local e-prop / tPC-E eligibility traces on `(w_in, b_in)`
    because $\\partial h_t / \\partial h_{t-1} = \\operatorname{diag}(1 - g_t)$.
    """

    w_in: Array
    b_in: Array
    w_gate_h: Array
    w_gate_x: Array
    b_gate: Array
    w_out: Array
    b_out: Array
    residual: bool = eqx.field(static=True)
    supports_trace: bool = eqx.field(static=True)

    def __init__(
        self,
        latent_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        mem_dim: int = 32,
        residual: bool = True,
        gate_bias_init: float = 0.0,
        log_spaced_init: bool = False,
        max_horizon: float = 32.0,
    ):
        c = latent_shape[0]
        m = int(mem_dim)
        if m <= 0:
            raise ValueError(f"mem_dim must be positive, got {mem_dim!r}")
        k_in, k_gh, k_gx, k_out = jr.split(key, 4)
        self.w_in = _init_weight(c, m, k_in)
        self.b_in = jnp.zeros((m,), dtype=jnp.float32)
        self.w_gate_h = _init_weight(m, m, k_gh)
        self.w_gate_x = _init_weight(m, m, k_gx)
        if log_spaced_init:
            self.b_gate = auto_cgc_gate_biases(m, max_horizon=max_horizon)
        else:
            self.b_gate = jnp.full((m,), float(gate_bias_init), dtype=jnp.float32)
        self.w_out = _init_weight(m, c, k_out, scale=0.1 / (m ** 0.5))
        self.b_out = jnp.zeros((c,), dtype=jnp.float32)
        self.residual = bool(residual)
        self.supports_trace = True

    def trace_param_shapes(self) -> Tuple[Tuple[str, Tuple[int, ...], bool], ...]:
        return (
            ("w_in", self.w_in.shape, False),
            ("b_in", self.b_in.shape, True),
            ("w_gate_h", self.w_gate_h.shape, False),
            ("w_gate_x", self.w_gate_x.shape, False),
            ("b_gate", self.b_gate.shape, True),
        )

    def update_trace(
        self,
        prev_trace: Tuple[Array, ...],
        trace_info: Tuple[Array, ...],
    ) -> Tuple[Array, ...]:
        keep_bar = jax.lax.stop_gradient(trace_info[0])
        g_bar = jax.lax.stop_gradient(trace_info[1])
        x_bar = jax.lax.stop_gradient(trace_info[2])
        if len(trace_info) >= 6 and len(prev_trace) == 5:
            psi_bar = jax.lax.stop_gradient(trace_info[3])
            ht_bar = jax.lax.stop_gradient(trace_info[4])
            xp_bar = jax.lax.stop_gradient(trace_info[5])
            e_wi, e_bi, e_wgh, e_wgx, e_bg = prev_trace
            return (
                keep_bar[:, None] * e_wi + g_bar[:, None] * x_bar[None, :],
                keep_bar * e_bi + g_bar,
                keep_bar[:, None] * e_wgh + psi_bar[:, None] * ht_bar[None, :],
                keep_bar[:, None] * e_wgx + psi_bar[:, None] * xp_bar[None, :],
                keep_bar * e_bg + psi_bar,
            )
        e_wi, e_bi = prev_trace[0], prev_trace[1]
        return (
            keep_bar[:, None] * e_wi + g_bar[:, None] * x_bar[None, :],
            keep_bar * e_bi + g_bar,
        )

    def trace_grad_augmentation(
        self,
        delta_vec: Array,
        prev_trace: Tuple[Array, ...],
        trace_info: Tuple[Array, ...],
    ) -> Tuple[Tuple[str, Array], ...]:
        keep_bar = jax.lax.stop_gradient(trace_info[0])
        if len(prev_trace) == 5:
            e_wi, e_bi, e_wgh, e_wgx, e_bg = prev_trace
            return (
                ("w_in", delta_vec[:, None] * (keep_bar[:, None] * e_wi)),
                ("b_in", delta_vec * (keep_bar * e_bi)),
                ("w_gate_h", delta_vec[:, None] * (keep_bar[:, None] * e_wgh)),
                ("w_gate_x", delta_vec[:, None] * (keep_bar[:, None] * e_wgx)),
                ("b_gate", delta_vec * (keep_bar * e_bg)),
            )
        e_wi, e_bi = prev_trace[0], prev_trace[1]
        return (
            ("w_in", delta_vec[:, None] * (keep_bar[:, None] * e_wi)),
            ("b_in", delta_vec * (keep_bar * e_bi)),
        )

    def call_with_aux(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array, Array, Optional[Tuple[Array, ...]]]:
        x_proj = _channel_linear(self.w_in, self.b_in, x)
        gate = jnn.sigmoid(
            _channel_linear(self.w_gate_h, None, h_prev)
            + _channel_linear(self.w_gate_x, self.b_gate, x_proj)
        )
        eff_keep = 1.0 - gate
        h_next = eff_keep * h_prev + gate * x_proj
        delta = _channel_linear(self.w_out, self.b_out, h_next)
        out = (x + delta) if self.residual else delta
        psi = gate * (1.0 - gate) * (x_proj - h_prev)
        trace_info = (
            _spatial_mean(eff_keep),
            _spatial_mean(gate),
            _spatial_mean(x),
            _spatial_mean(psi),
            _spatial_mean(h_prev),
            _spatial_mean(x_proj),
        )
        return out, h_next, jnp.asarray(0.0, dtype=x.dtype), trace_info

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        out, h_next, _, _ = self.call_with_aux(
            x, h_prev, control_input=control_input, context=context, key=key, inference=inference
        )
        return out, h_next


class DpcGatedCell(MemoryCellBase):
    r"""Multi-Timescale DPC-Modulated Continuous Gated Cell (`"dpc_cgc"`).

    Fuses three key mechanisms from `pc-nox`'s `GraphModel` directly into PBN's
    inbuilt memory slot:
      1. **Log-spaced multi-timescale gate initialisation** (`auto_cgc_gate_biases`):
         memory units span effective horizons $[1, H_{\max}]$ from tick 0.
      2. **DPC multiplicative transition modulation** (`HyperNet` + `ModulatedLinear`
         reused from `pc_nox.models.graph.nodes.modulation`): external
         `control_input` (actions) and/or slow internal `context` multiplicatively
         modulate the recurrent state transition $h_{\text{trans}} = \operatorname{ModRec}(h_{t-1}, m_t)$
         in `"gain"` (FiLM, identity-initialised), `"low_rank"`, or `"basis"` mode.
      3. **Exact local e-prop / tPC-E eligibility traces** (`supports_trace=True`)
         on `(w_in, b_in)` for multi-horizon credit assignment at strictly $T=1$
         online cost with zero BPTT!
    """

    w_in: Array
    b_in: Array
    w_gate_h: Array
    w_gate_x: Array
    b_gate: Array
    w_out: Array
    b_out: Array
    hypernet: Optional[HyperNet]
    mod_rec: Optional[ModulatedLinear]
    ctrl_bias: Optional[eqx.nn.Linear]
    ctrl_out: Optional[eqx.nn.Linear]
    residual: bool = eqx.field(static=True)
    mod_mode: str = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    supports_trace: bool = eqx.field(static=True)

    def __init__(
        self,
        latent_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        mem_dim: int = 32,
        action_dim: int = 0,
        max_horizon: float = 32.0,
        mod_mode: str = "gain",
        num_bases: int = 4,
        mod_rank: Optional[int] = None,
        mod_hidden: Optional[int] = None,
        residual: bool = True,
    ):
        c = latent_shape[0]
        m = int(mem_dim)
        if m <= 0:
            raise ValueError(f"mem_dim must be positive, got {mem_dim!r}")
        k_in, k_gh, k_gx, k_out, k_hyp, k_mod, k_cb, k_co = jr.split(key, 8)

        self.w_in = _init_weight(c, m, k_in)
        self.b_in = jnp.zeros((m,), dtype=jnp.float32)
        self.w_gate_h = _init_weight(m, m, k_gh, scale=0.1 / (m ** 0.5))
        self.w_gate_x = _init_weight(m, m, k_gx, scale=0.1 / (m ** 0.5))
        self.b_gate = auto_cgc_gate_biases(m, max_horizon=max_horizon)
        self.w_out = _init_weight(m, c, k_out, scale=0.25 / (m ** 0.5))
        self.b_out = jnp.zeros((c,), dtype=jnp.float32)

        act_d = int(action_dim)
        self.action_dim = act_d
        self.mod_mode = str(mod_mode)
        self.residual = bool(residual)
        self.supports_trace = True

        # Modulation source: action (control_input) if action_dim > 0, else self-context (x_mean)
        # so DPC multiplicative dynamics work both in action-conditioned agents AND pure sensory streams!
        mod_in_dim = act_d if act_d > 0 else c
        out_w_dim = m if mod_mode == "gain" else int(num_bases)
        rank = auto_mod_rank(m) if mod_rank is None else int(mod_rank)
        self.hypernet = HyperNet(
            mod_in_dim,
            out_w_dim,
            hidden_dim=mod_hidden,
            norm=default_mod_norm(mod_mode),
            key=k_hyp,
        )
        if mod_mode == "gain":
            # Pure identity-centred multiplicative gain on h_prev (exact diagonal Jacobian preserved
            # for e-prop eligibility traces AND rank-agnostic for 3-D (M, H, W) states!).
            self.mod_rec = None
        else:
            self.mod_rec = ModulatedLinear(
                m,
                m,
                num_bases=int(num_bases),
                mode=mod_mode,
                rank=rank,
                use_bias=False,
                key=k_mod,
            )
        if act_d > 0:
            cb = eqx.nn.Linear(act_d, m, use_bias=False, key=k_cb)
            self.ctrl_bias = eqx.tree_at(
                lambda l: l.weight,
                cb,
                jr.normal(k_cb, cb.weight.shape) * (0.2 / (act_d ** 0.5)),
            )
            # Zero-init direct action efference copy (`act_d -> c`): zero initial perturbation
            # while providing O(1) immediate 1-step kinematic control gradient from tick 1.
            co = eqx.nn.Linear(act_d, c, use_bias=False, key=k_co)
            self.ctrl_out = eqx.tree_at(lambda l: l.weight, co, jnp.zeros_like(co.weight))
        else:
            self.ctrl_bias = None
            self.ctrl_out = None

    def trace_param_shapes(self) -> Tuple[Tuple[str, Tuple[int, ...], bool], ...]:
        return (
            ("w_in", self.w_in.shape, False),
            ("b_in", self.b_in.shape, True),
            ("w_gate_h", self.w_gate_h.shape, False),
            ("w_gate_x", self.w_gate_x.shape, False),
            ("b_gate", self.b_gate.shape, True),
        )

    def update_trace(
        self,
        prev_trace: Tuple[Array, ...],
        trace_info: Tuple[Array, ...],
    ) -> Tuple[Array, ...]:
        keep_bar = jax.lax.stop_gradient(trace_info[0])
        g_bar = jax.lax.stop_gradient(trace_info[1])
        x_bar = jax.lax.stop_gradient(trace_info[2])
        if len(trace_info) >= 6 and len(prev_trace) == 5:
            psi_bar = jax.lax.stop_gradient(trace_info[3])
            ht_bar = jax.lax.stop_gradient(trace_info[4])
            xp_bar = jax.lax.stop_gradient(trace_info[5])
            e_wi, e_bi, e_wgh, e_wgx, e_bg = prev_trace
            return (
                keep_bar[:, None] * e_wi + g_bar[:, None] * x_bar[None, :],
                keep_bar * e_bi + g_bar,
                keep_bar[:, None] * e_wgh + psi_bar[:, None] * ht_bar[None, :],
                keep_bar[:, None] * e_wgx + psi_bar[:, None] * xp_bar[None, :],
                keep_bar * e_bg + psi_bar,
            )
        e_wi, e_bi = prev_trace[0], prev_trace[1]
        return (
            keep_bar[:, None] * e_wi + g_bar[:, None] * x_bar[None, :],
            keep_bar * e_bi + g_bar,
        )

    def trace_grad_augmentation(
        self,
        delta_vec: Array,
        prev_trace: Tuple[Array, ...],
        trace_info: Tuple[Array, ...],
    ) -> Tuple[Tuple[str, Array], ...]:
        keep_bar = jax.lax.stop_gradient(trace_info[0])
        if len(prev_trace) == 5:
            e_wi, e_bi, e_wgh, e_wgx, e_bg = prev_trace
            return (
                ("w_in", delta_vec[:, None] * (keep_bar[:, None] * e_wi)),
                ("b_in", delta_vec * (keep_bar * e_bi)),
                ("w_gate_h", delta_vec[:, None] * (keep_bar[:, None] * e_wgh)),
                ("w_gate_x", delta_vec[:, None] * (keep_bar[:, None] * e_wgx)),
                ("b_gate", delta_vec * (keep_bar * e_bg)),
            )
        e_wi, e_bi = prev_trace[0], prev_trace[1]
        return (
            ("w_in", delta_vec[:, None] * (keep_bar[:, None] * e_wi)),
            ("b_in", delta_vec * (keep_bar * e_bi)),
        )

    def call_with_aux(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array, Array, Optional[Tuple[Array, Array]]]:
        x_proj = _channel_linear(self.w_in, self.b_in, x)

        # Build modulation source vector
        if self.action_dim > 0:
            if control_input is None:
                mod_src = jnp.zeros((self.action_dim,), dtype=x.dtype)
            else:
                mod_src = jnp.reshape(control_input, (self.action_dim,))
        else:
            mod_src = _spatial_mean(x)

        mod_w = self.hypernet(mod_src)
        if self.mod_mode == "gain":
            # Multiplicative gain modulation g_mod * h_prev (rank-agnostic!).
            # We enforce strict Lyapunov/BIBO stability below on `(1 - gate) * mod_w <= 0.995`.
            mod_gain = _broadcast_channel(mod_w, h_prev.ndim)
            h_trans = mod_gain * h_prev
        else:
            # Apply ModulatedLinear channel-wise across spatial positions if 3-D,
            # softly bounded to prevent recurrent spectral blow-up.
            if h_prev.ndim == 1:
                h_raw = self.mod_rec(h_prev, mod_w)
            else:
                c_m = h_prev.shape[0]
                spatial = h_prev.shape[1:]
                flat = jnp.reshape(jnp.moveaxis(h_prev, 0, -1), (-1, c_m))
                mapped = jax.vmap(lambda v: self.mod_rec(v, mod_w))(flat)
                h_raw = jnp.moveaxis(jnp.reshape(mapped, (*spatial, c_m)), -1, 0)
            prev_rms = jnp.sqrt(jnp.mean(h_prev * h_prev) + jnp.asarray(1e-6, dtype=x.dtype))
            raw_rms = jnp.sqrt(jnp.mean(h_raw * h_raw) + jnp.asarray(1e-6, dtype=x.dtype))
            h_trans = h_raw * jnp.minimum(jnp.asarray(1.0, dtype=x.dtype), prev_rms / raw_rms)
            mod_gain = None

        if self.ctrl_bias is not None and control_input is not None:
            ctrl_term = self.ctrl_bias(jnp.reshape(control_input, (self.action_dim,)))
            x_proj = x_proj + _broadcast_channel(ctrl_term, x_proj.ndim)

        gate = jnn.sigmoid(
            _channel_linear(self.w_gate_h, None, h_trans)
            + _channel_linear(self.w_gate_x, self.b_gate, x_proj)
        )
        if self.mod_mode == "gain":
            # Strictly BIBO-stable recurrent retention: 0 <= (1 - gate) * mod_gain <= 0.995
            eff_keep = jnp.clip((1.0 - gate) * mod_gain, 0.0, 0.995)
            h_next = eff_keep * h_prev + gate * x_proj
        else:
            eff_keep = 1.0 - gate
            h_next = eff_keep * h_trans + gate * x_proj
        delta = _channel_linear(self.w_out, self.b_out, h_next)
        if self.ctrl_out is not None and control_input is not None:
            efference = self.ctrl_out(jnp.reshape(control_input, (self.action_dim,)))
            delta = delta + _broadcast_channel(efference, delta.ndim)
        out = (x + delta) if self.residual else delta
        psi = gate * (1.0 - gate) * (x_proj - h_trans)
        trace_info = (
            _spatial_mean(eff_keep),
            _spatial_mean(gate),
            _spatial_mean(x),
            _spatial_mean(psi),
            _spatial_mean(h_trans),
            _spatial_mean(x_proj),
        )
        return out, h_next, jnp.asarray(0.0, dtype=x.dtype), trace_info

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        out, h_next, _, _ = self.call_with_aux(
            x, h_prev, control_input=control_input, context=context, key=key, inference=inference
        )
        return out, h_next


class ChannelGRUCell(MemoryCellBase):
    """Rank-agnostic channel-wise GRU memory cell with residual output projection."""

    w_in: Array
    b_in: Array
    w_z_x: Array
    w_z_h: Array
    b_z: Array
    w_r_x: Array
    w_r_h: Array
    b_r: Array
    w_n_x: Array
    w_n_h: Array
    b_n: Array
    w_out: Array
    b_out: Array
    residual: bool = eqx.field(static=True)
    supports_trace: bool = eqx.field(static=True)

    def __init__(
        self,
        latent_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        mem_dim: int = 32,
        residual: bool = True,
    ):
        c = latent_shape[0]
        m = int(mem_dim)
        if m <= 0:
            raise ValueError(f"mem_dim must be positive, got {mem_dim!r}")
        keys = jr.split(key, 8)
        self.w_in = _init_weight(c, m, keys[0])
        self.b_in = jnp.zeros((m,), dtype=jnp.float32)
        self.w_z_x = _init_weight(m, m, keys[1])
        self.w_z_h = _init_weight(m, m, keys[2])
        self.b_z = jnp.zeros((m,), dtype=jnp.float32)
        self.w_r_x = _init_weight(m, m, keys[3])
        self.w_r_h = _init_weight(m, m, keys[4])
        self.b_r = jnp.zeros((m,), dtype=jnp.float32)
        self.w_n_x = _init_weight(m, m, keys[5])
        self.w_n_h = _init_weight(m, m, keys[6])
        self.b_n = jnp.zeros((m,), dtype=jnp.float32)
        self.w_out = _init_weight(m, c, keys[7], scale=0.1 / (m ** 0.5))
        self.b_out = jnp.zeros((c,), dtype=jnp.float32)
        self.residual = bool(residual)
        self.supports_trace = False

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        u = _channel_linear(self.w_in, self.b_in, x)
        z = jnn.sigmoid(_channel_linear(self.w_z_x, None, u) + _channel_linear(self.w_z_h, self.b_z, h_prev))
        r = jnn.sigmoid(_channel_linear(self.w_r_x, None, u) + _channel_linear(self.w_r_h, self.b_r, h_prev))
        n = jnp.tanh(_channel_linear(self.w_n_x, None, u) + _channel_linear(self.w_n_h, self.b_n, r * h_prev))
        h_next = (1.0 - z) * h_prev + z * n
        delta = _channel_linear(self.w_out, self.b_out, h_next)
        out = (x + delta) if self.residual else delta
        return out, h_next


class Mamba3OscillatoryCell(MemoryCellBase):
    r"""Mamba-3-inspired Oscillatory Trapezoidal SSM posterior memory cell (`"mamba3"`).

    Distills the three core dynamical principles from **Mamba-3** (Lahoti et al.,
    ICLR 2026) and **Understanding Mamba-3 Through Oscillatory Dynamics**
    (Liang & Song, 2026) directly into PBN's strictly-local online memory slot:
      1. **Underdamped Complex / 2x2 Rotational State Tracking:**
         Pairs the first `2 * n_pairs` state coordinates into 2-D rotary
         oscillators with data-dependent phase increments $\theta_t \in (-\pi, \pi)$
         and shared per-pair radial decay $\rho_t \in (0, 0.995)$:
         $$\bar{A}_t = \rho_t R(\theta_t), \qquad R(\theta_t) = \begin{bmatrix}\cos\theta_t & -\sin\theta_t \\ \sin\theta_t & \cos\theta_t\end{bmatrix},$$
         while keeping the remaining `mem_dim - 2 * n_pairs` channels as
         monotonic real retention units (`rotary_fraction=0.5` default).
         Rotational evolution unlocks cyclic/modular state tracking (parity,
         periodic phases) AND moderates constructive state-norm growth under
         persistent forcing ($\|z_\infty\| = \|u\| / |1 - \rho e^{i\theta}|$).
      2. **Exponential-Trapezoidal Discretization (`trapezoidal=True`):**
         $$h_t = \rho_t \mathcal{R}_t h_{t-1} + (1 - \lambda_t)\,\rho_t \mathcal{R}_t u_{t-1} + \lambda_t u_t,
           \qquad \lambda_t = \sigma(W_\lambda x_t + b_\lambda),$$
         acting as an implicit width-2 data-dependent temporal convolution.
      3. **BC-RMSNorm + All-Ones Channel Scale & Exact Rotational e-prop:**
         RMS-normalises both write (`u_t`) and readout (`h_t`) with learnable
         all-ones scales (`gamma_b`, `gamma_c`) for phase-consistent long-horizon
         readout, and maintains exact 2x2-block-rotated local eligibility traces
         on `(w_in, b_in, w_theta_x, b_theta)` with zero BPTT!
    """

    w_in: Array
    b_in: Array
    gamma_b: Array
    w_rho_x: Array
    b_rho: Array
    w_theta_x: Array
    b_theta: Array
    w_lam_x: Array
    b_lam: Array
    gamma_c: Array
    w_out: Array
    b_out: Array
    ctrl_in: Optional[eqx.nn.Linear]
    ctrl_theta: Optional[eqx.nn.Linear]
    ctrl_rho: Optional[eqx.nn.Linear]
    ctrl_out: Optional[eqx.nn.Linear]
    mem_dim: int = eqx.field(static=True)
    n_pairs: int = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    trapezoidal: bool = eqx.field(static=True)
    residual: bool = eqx.field(static=True)
    supports_trace: bool = eqx.field(static=True)
    handles_dh_probe: bool = eqx.field(static=True)

    def __init__(
        self,
        latent_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        mem_dim: int = 32,
        action_dim: int = 0,
        max_horizon: float = 32.0,
        rotary_fraction: float = 0.5,
        trapezoidal: bool = True,
        residual: bool = True,
    ):
        c = latent_shape[0]
        m = int(mem_dim)
        if m <= 0:
            raise ValueError(f"mem_dim must be positive, got {mem_dim!r}")
        rf = float(rotary_fraction)
        if not (0.0 <= rf <= 1.0):
            raise ValueError(f"rotary_fraction must be in [0, 1], got {rotary_fraction!r}")
        n_pairs = int((m * rf) // 2)
        act_d = int(action_dim)

        keys = jr.split(key, 10)
        self.w_in = _init_weight(c, m, keys[0])
        self.b_in = jnp.zeros((m,), dtype=jnp.float32)
        self.gamma_b = jnp.ones((m,), dtype=jnp.float32)

        # Retention rho_t: shared per rotary pair (n_pairs) + individual for real channels (m - 2*n_pairs)
        n_rho = n_pairs + (m - 2 * n_pairs)
        self.w_rho_x = _init_weight(c, n_rho, keys[1], scale=0.1 / (c ** 0.5))
        # Negate gate biases because auto_cgc_gate_biases returns logit(1 - rho)
        self.b_rho = -auto_cgc_gate_biases(n_rho, max_horizon=max_horizon)

        # Data-dependent phase angles theta_t in (-pi, pi) for rotary pairs
        if n_pairs > 0:
            self.w_theta_x = _init_weight(c, n_pairs, keys[2], scale=0.2 / (c ** 0.5))
            if n_pairs == 1:
                init_th = jnp.array([0.25], dtype=jnp.float32)
            else:
                init_th = jnp.geomspace(0.03, 0.6, n_pairs).astype(jnp.float32)
            self.b_theta = jnp.arctanh(jnp.clip(init_th, -0.95, 0.95))
        else:
            self.w_theta_x = jnp.zeros((0, c), dtype=jnp.float32)
            self.b_theta = jnp.zeros((0,), dtype=jnp.float32)

        # Exponential-trapezoidal blending gate lambda_t (init ~ 0.65 favouring current input)
        self.w_lam_x = _init_weight(c, m, keys[3], scale=0.1 / (c ** 0.5))
        self.b_lam = jnp.full((m,), 0.6, dtype=jnp.float32)

        # Phase-consistent readout with BC-RMSNorm + all-ones scale (Mamba-3 Table 10)
        self.gamma_c = jnp.ones((m,), dtype=jnp.float32)
        self.w_out = _init_weight(m, c, keys[4], scale=0.25 / (m ** 0.5))
        self.b_out = jnp.zeros((c,), dtype=jnp.float32)

        if act_d > 0:
            ci = eqx.nn.Linear(act_d, m, use_bias=False, key=keys[5])
            self.ctrl_in = eqx.tree_at(
                lambda l: l.weight, ci, jr.normal(keys[5], ci.weight.shape) * (0.2 / (act_d ** 0.5))
            )
            if n_pairs > 0:
                ct = eqx.nn.Linear(act_d, n_pairs, use_bias=False, key=keys[6])
                self.ctrl_theta = eqx.tree_at(
                    lambda l: l.weight, ct, jr.normal(keys[6], ct.weight.shape) * (0.25 / (act_d ** 0.5))
                )
            else:
                self.ctrl_theta = None
            cr = eqx.nn.Linear(act_d, n_rho, use_bias=False, key=keys[7])
            self.ctrl_rho = eqx.tree_at(
                lambda l: l.weight, cr, jr.normal(keys[7], cr.weight.shape) * (0.1 / (act_d ** 0.5))
            )
            co = eqx.nn.Linear(act_d, c, use_bias=False, key=keys[8])
            self.ctrl_out = eqx.tree_at(lambda l: l.weight, co, jnp.zeros_like(co.weight))
        else:
            self.ctrl_in = None
            self.ctrl_theta = None
            self.ctrl_rho = None
            self.ctrl_out = None

        self.mem_dim = m
        self.n_pairs = n_pairs
        self.action_dim = act_d
        self.trapezoidal = bool(trapezoidal)
        self.residual = bool(residual)
        self.supports_trace = True
        self.handles_dh_probe = True

    def _expand_rho(self, rho_raw: Array) -> Array:
        """Broadcast shared per-pair radial retention `rho` to all `mem_dim` channels."""
        if self.n_pairs == 0:
            return rho_raw
        pair_rho = jnp.repeat(rho_raw[: self.n_pairs], 2, axis=0)
        if 2 * self.n_pairs == self.mem_dim:
            return pair_rho
        return jnp.concatenate([pair_rho, rho_raw[self.n_pairs :]], axis=0)

    def trace_param_shapes(self) -> Tuple[Tuple[str, Tuple[int, ...], bool], ...]:
        shapes: Tuple[Tuple[str, Tuple[int, ...], bool], ...] = (
            ("w_in", self.w_in.shape, False),
            ("b_in", self.b_in.shape, True),
        )
        if self.n_pairs > 0:
            shapes = shapes + (
                ("w_theta_x", (2, self.n_pairs, self.w_theta_x.shape[1]), False),
                ("b_theta", (2, self.n_pairs), True),
            )
        return shapes

    def update_trace(
        self,
        prev_trace: Tuple[Array, ...],
        trace_info: Tuple[Array, ...],
    ) -> Tuple[Array, ...]:
        rho_bar = jax.lax.stop_gradient(trace_info[0])
        cos_bar = jax.lax.stop_gradient(trace_info[1])
        sin_bar = jax.lax.stop_gradient(trace_info[2])
        lam_bar = jax.lax.stop_gradient(trace_info[3])
        x_bar = jax.lax.stop_gradient(trace_info[4])
        u_scale = jax.lax.stop_gradient(trace_info[5])

        e_wi, e_bi = prev_trace[0], prev_trace[1]
        rot_ew = _apply_rotary_2d(e_wi, cos_bar[:, None], sin_bar[:, None], self.n_pairs)
        rot_eb = _apply_rotary_2d(e_bi, cos_bar, sin_bar, self.n_pairs)
        write_w = (lam_bar * u_scale)[:, None] * x_bar[None, :]
        write_b = lam_bar * u_scale
        e_wi_next = rho_bar[:, None] * rot_ew + write_w
        e_bi_next = rho_bar * rot_eb + write_b

        if self.n_pairs > 0 and len(prev_trace) == 4:
            psi_th_r = jax.lax.stop_gradient(trace_info[6])
            psi_th_i = jax.lax.stop_gradient(trace_info[7])
            rho_p = rho_bar[0 : 2 * self.n_pairs : 2]
            e_wth, e_bth = prev_trace[2], prev_trace[3]
            ew_r = rho_p[:, None] * (cos_bar[:, None] * e_wth[0] - sin_bar[:, None] * e_wth[1]) + psi_th_r[:, None] * x_bar[None, :]
            ew_i = rho_p[:, None] * (sin_bar[:, None] * e_wth[0] + cos_bar[:, None] * e_wth[1]) + psi_th_i[:, None] * x_bar[None, :]
            eb_r = rho_p * (cos_bar * e_bth[0] - sin_bar * e_bth[1]) + psi_th_r
            eb_i = rho_p * (sin_bar * e_bth[0] + cos_bar * e_bth[1]) + psi_th_i
            return (e_wi_next, e_bi_next, jnp.stack([ew_r, ew_i], axis=0), jnp.stack([eb_r, eb_i], axis=0))
        return (e_wi_next, e_bi_next)

    def trace_grad_augmentation(
        self,
        delta_vec: Array,
        prev_trace: Tuple[Array, ...],
        trace_info: Tuple[Array, ...],
    ) -> Tuple[Tuple[str, Array], ...]:
        dh = delta_vec[: self.mem_dim]
        rho_bar = jax.lax.stop_gradient(trace_info[0])
        cos_bar = jax.lax.stop_gradient(trace_info[1])
        sin_bar = jax.lax.stop_gradient(trace_info[2])

        e_wi, e_bi = prev_trace[0], prev_trace[1]
        rot_ew = rho_bar[:, None] * _apply_rotary_2d(e_wi, cos_bar[:, None], sin_bar[:, None], self.n_pairs)
        rot_eb = rho_bar * _apply_rotary_2d(e_bi, cos_bar, sin_bar, self.n_pairs)
        aug: Tuple[Tuple[str, Array], ...] = (
            ("w_in", dh[:, None] * rot_ew),
            ("b_in", dh * rot_eb),
        )
        if self.n_pairs > 0 and len(prev_trace) == 4:
            rho_p = rho_bar[0 : 2 * self.n_pairs : 2]
            dh_r = dh[0 : 2 * self.n_pairs : 2]
            dh_i = dh[1 : 2 * self.n_pairs : 2]
            e_wth, e_bth = prev_trace[2], prev_trace[3]
            rw_r = rho_p[:, None] * (cos_bar[:, None] * e_wth[0] - sin_bar[:, None] * e_wth[1])
            rw_i = rho_p[:, None] * (sin_bar[:, None] * e_wth[0] + cos_bar[:, None] * e_wth[1])
            rb_r = rho_p * (cos_bar * e_bth[0] - sin_bar * e_bth[1])
            rb_i = rho_p * (sin_bar * e_bth[0] + cos_bar * e_bth[1])
            aug = aug + (
                ("w_theta_x", dh_r[:, None] * rw_r + dh_i[:, None] * rw_i),
                ("b_theta", dh_r * rb_r + dh_i * rb_i),
            )
        return aug

    def call_with_aux(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        dh_probe: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array, Array, Optional[Tuple[Array, ...]]]:
        m = self.mem_dim
        if self.trapezoidal:
            h_state_prev = h_prev[:m]
            u_prev = h_prev[m : 2 * m]
        else:
            h_state_prev = h_prev
            u_prev = jnp.zeros_like(h_prev)

        ctrl = (
            None
            if (self.action_dim == 0 or control_input is None)
            else jnp.reshape(control_input, (self.action_dim,))
        )

        # 1. Input projection B(x, u) with learnable all-ones channel scale (preserves amplitude!)
        u_raw = _channel_linear(self.w_in, self.b_in, x)
        if self.ctrl_in is not None and ctrl is not None:
            u_raw = u_raw + _broadcast_channel(self.ctrl_in(ctrl), u_raw.ndim)
        gb = _broadcast_channel(self.gamma_b, u_raw.ndim)
        u_t = u_raw * gb

        # 2. Data-dependent radial retention rho_t in (0, 0.995) & step size dt_t = 1 - rho_t
        rho_logits = _channel_linear(self.w_rho_x, self.b_rho, x)
        if self.ctrl_rho is not None and ctrl is not None:
            rho_logits = rho_logits + _broadcast_channel(self.ctrl_rho(ctrl), rho_logits.ndim)
        rho_raw = jnp.clip(jnn.sigmoid(rho_logits), 0.0, 0.995)
        rho_t = self._expand_rho(rho_raw)
        dt_t = 1.0 - rho_t

        # 3. Data-dependent phase rotation theta_t in (-pi, pi) for 2x2 rotary pairs
        if self.n_pairs > 0:
            th_logits = _channel_linear(self.w_theta_x, self.b_theta, x)
            if self.ctrl_theta is not None and ctrl is not None:
                th_logits = th_logits + _broadcast_channel(self.ctrl_theta(ctrl), th_logits.ndim)
            th_tanh = jnp.tanh(th_logits)
            theta_t = jnp.asarray(3.14159265, dtype=x.dtype) * th_tanh
            cos_t = jnp.cos(theta_t)
            sin_t = jnp.sin(theta_t)
        else:
            th_tanh = jnp.zeros((0,), dtype=x.dtype)
            cos_t = jnp.ones((0,), dtype=x.dtype)
            sin_t = jnp.zeros((0,), dtype=x.dtype)

        # 4. Variance-preserving exponential-trapezoidal state transition (Mamba-3 Prop. 1):
        #    h_t = R(theta_t) * (rho_t * h_{t-1} + dt_t * (1 - lambda_t) * u_{t-1}) + dt_t * lambda_t * u_t
        if self.trapezoidal:
            lam_t = jnn.sigmoid(_channel_linear(self.w_lam_x, self.b_lam, x))
            pre_rot = rho_t * h_state_prev + (dt_t * (1.0 - lam_t)) * u_prev
        else:
            lam_t = jnp.ones_like(rho_t)
            pre_rot = rho_t * h_state_prev

        rot_prev = _apply_rotary_2d(pre_rot, cos_t, sin_t, self.n_pairs)
        h_state_next = rot_prev + (dt_t * lam_t) * u_t

        # Exact single-pass dh_probe injection directly on h_state_next
        h_for_read = h_state_next if dh_probe is None else (h_state_next + dh_probe[:m])
        gc = _broadcast_channel(self.gamma_c, h_for_read.ndim)
        h_read = h_for_read * gc
        delta = _channel_linear(self.w_out, self.b_out, h_read)
        if self.ctrl_out is not None and ctrl is not None:
            delta = delta + _broadcast_channel(self.ctrl_out(ctrl), delta.ndim)
        out = (x + delta) if self.residual else delta

        h_next = jnp.concatenate([h_state_next, u_t], axis=0) if self.trapezoidal else h_state_next

        u_scale_bar = _spatial_mean(dt_t) * self.gamma_b
        if self.n_pairs > 0:
            rot_even = rot_prev[0 : 2 * self.n_pairs : 2]
            rot_odd = rot_prev[1 : 2 * self.n_pairs : 2]
            dth_dlog = jnp.asarray(3.14159265, dtype=x.dtype) * (1.0 - th_tanh * th_tanh)
            psi_th_r = _spatial_mean(-rot_odd * dth_dlog)
            psi_th_i = _spatial_mean(rot_even * dth_dlog)
            trace_info: Tuple[Array, ...] = (
                _spatial_mean(rho_t),
                _spatial_mean(cos_t),
                _spatial_mean(sin_t),
                _spatial_mean(lam_t),
                _spatial_mean(x),
                u_scale_bar,
                psi_th_r,
                psi_th_i,
            )
        else:
            trace_info = (
                _spatial_mean(rho_t),
                cos_t,
                sin_t,
                _spatial_mean(lam_t),
                _spatial_mean(x),
                u_scale_bar,
            )
        return out, h_next, jnp.asarray(0.0, dtype=x.dtype), trace_info

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        out, h_next, _, _ = self.call_with_aux(
            x, h_prev, control_input=control_input, context=context, key=key, inference=inference
        )
        return out, h_next


class TpchGraphMemoryCell(MemoryCellBase):
    r"""Temporal `GraphModel` (`tPC-H`) embedded inside PBN's posterior memory slot (`"tpch_memory"`).

    Projects the incoming PBN latent (channel-pooled for 3-D `(C, H, W)`) into a
    compact internal `GraphModel` (`tpch_control` with log-spaced leaky alphas
    $\to$ optional `tpch_hidden` $\to$ `tpch_obs`), runs fast local PC settling
    (`settle_scan`), emits its local VFE as `aux_loss` (training the internal
    `GraphModel` locally at the settled states), and predicts the next latent
    step residually into PBN's posterior pathway.
    """

    w_in: Array
    b_in: Array
    graph: GraphModel
    w_out: Array
    b_out: Array
    node_names: Tuple[str, ...] = eqx.field(static=True)
    node_sizes: Tuple[int, ...] = eqx.field(static=True)
    n_settle_steps: int = eqx.field(static=True)
    settle_lr: float = eqx.field(static=True)
    vfe_weight: float = eqx.field(static=True)
    residual: bool = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    supports_trace: bool = eqx.field(static=True)

    def __init__(
        self,
        latent_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        mem_dim: int = 16,
        hidden_dim: int = 0,
        action_dim: int = 0,
        n_settle_steps: int = 6,
        settle_lr: float = 0.15,
        vfe_weight: float = 0.25,
        max_delay: float = 16.0,
        orthogonal_penalty: float = 0.02,
        residual: bool = True,
    ):
        c = latent_shape[0]
        m = int(mem_dim)
        h_d = int(hidden_dim)
        act_d = int(action_dim)
        k_in, k_g, k_out = jr.split(key, 3)

        self.w_in = _init_weight(c, m, k_in)
        self.b_in = jnp.zeros((m,), dtype=jnp.float32)

        alphas = tuple(float(a) for a in log_spaced_alphas(m, max_delay=max_delay))
        if h_d > 0:
            specs = (
                NodeSpec("core", "tpch_control", m, alpha=alphas),
                NodeSpec("h0", "tpch_hidden", h_d, parents=("core",)),
                NodeSpec("obs", "tpch_obs", m, parents=("h0",), clamped=True),
            )
            node_names = ("core", "h0")
            node_sizes = (m, h_d)
        else:
            specs = (
                NodeSpec("core", "tpch_control", m, alpha=alphas),
                NodeSpec("obs", "tpch_obs", m, parents=("core",), clamped=True),
            )
            node_names = ("core",)
            node_sizes = (m,)

        g_cfg = GraphModelConfig(
            node_specs=specs,
            input_size=act_d,
            td_act_fn="tanh",
            orthogonal_penalty=float(orthogonal_penalty),
            trace_mode="accumulate",
        )
        self.graph = GraphModel(g_cfg, key=k_g)
        self.w_out = _init_weight(m, c, k_out, scale=0.1 / (m ** 0.5))
        self.b_out = jnp.zeros((c,), dtype=jnp.float32)
        self.node_names = node_names
        self.node_sizes = node_sizes
        self.n_settle_steps = max(1, int(n_settle_steps))
        self.settle_lr = float(settle_lr)
        self.vfe_weight = float(vfe_weight)
        self.residual = bool(residual)
        self.action_dim = act_d
        self.supports_trace = False

    def _unpack_states(self, h_flat: Array) -> Dict[str, Array]:
        out: Dict[str, Array] = {}
        offset = 0
        for name, sz in zip(self.node_names, self.node_sizes):
            out[name] = h_flat[offset : offset + sz]
            offset += sz
        return out

    def _pack_states(self, states: Mapping[str, Array]) -> Array:
        return jnp.concatenate([states[name] for name in self.node_names], axis=0)

    def call_with_aux(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array, Array, Optional[Tuple[Array, Array]]]:
        x_vec_sg = jax.lax.stop_gradient(_spatial_mean(x))
        u_t = self.w_in @ x_vec_sg + self.b_in
        ctrl = (
            None
            if self.action_dim == 0
            else (
                jnp.zeros((self.action_dim,), dtype=x.dtype)
                if control_input is None
                else jnp.reshape(control_input, (self.action_dim,))
            )
        )
        states_prev = self._unpack_states(jax.lax.stop_gradient(h_prev))
        act_opt = optax.sgd(self.settle_lr)

        # Local PC settling (stop-grad through settling loop so inner inference stays strictly local!)
        states_curr = jax.lax.stop_gradient(
            self.graph.settle_scan(
                act_opt,
                states_prev,
                {"obs": jax.lax.stop_gradient(u_t)},
                control_input=ctrl,
                n_steps=self.n_settle_steps,
            )
        )
        # Local PC M-step energy (normalised by mem_dim) trains internal GraphModel weights locally
        vfe = self.graph.energy_fn(
            states_prev, states_curr, {"obs": jax.lax.stop_gradient(u_t)}, control_input=ctrl
        ) / float(max(u_t.shape[0], 1))
        aux_loss = self.vfe_weight * vfe

        # 1-step straight-through implicit/phantom differentiation at the settled fixed point:
        # keeps forward dynamics identical to `states_curr`, enforces exact 0.0 cross-level
        # leakage (via `x_vec_sg`) and 0.0 BPTT (via `states_prev`/`states_curr`), and gives
        # `(w_in, b_in)` non-collapsing predictive gradients driven by next-step accuracy.
        graph_sg = jax.lax.stop_gradient(self.graph)
        e_grads = jax.grad(
            lambda s_in: graph_sg.energy_fn(
                states_prev, s_in, {"obs": u_t}, control_input=ctrl
            )
        )(states_curr)
        states_curr_eff = jax.tree_util.tree_map(
            lambda s, g: s + ((-self.settle_lr * g) - jax.lax.stop_gradient(-self.settle_lr * g)),
            states_curr,
            e_grads,
        )

        # Predictive rollout of next latent observation from settled temporal state
        states_next_pred = self.graph.init_activities(states_curr_eff, control_input=ctrl)
        _, y_next = self.graph.predict(states_curr_eff, states_next_pred, control_input=ctrl)
        u_pred = y_next["obs"]

        delta_vec = self.w_out @ u_pred + self.b_out
        delta = _broadcast_channel(delta_vec, x.ndim)
        out = (x + delta) if self.residual else delta
        h_next = self._pack_states(states_curr)
        return out, h_next, aux_loss, None

    def __call__(
        self,
        x: Array,
        h_prev: Array,
        *,
        control_input: Optional[Array] = None,
        context: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
    ) -> Tuple[Array, Array]:
        out, h_next, _, _ = self.call_with_aux(
            x, h_prev, control_input=control_input, context=context, key=key, inference=inference
        )
        return out, h_next


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

MemoryBuilderFn = Callable[[Tuple[int, ...], PRNGKeyArray, Mapping[str, Any]], MemoryCellBase]
MemoryShapeFn = Callable[[Tuple[int, ...], Mapping[str, Any]], Tuple[int, ...]]
MemoryInitFn = Callable[[Tuple[int, ...], Mapping[str, Any]], Array]


@dataclass(frozen=True)
class MemoryEntry:
    """Registered memory cell builder paired with its state shape & init helpers."""

    build: MemoryBuilderFn
    state_shape: MemoryShapeFn
    init_state: Optional[MemoryInitFn] = None


MEMORY_REGISTRY: Dict[str, MemoryEntry] = {}


def register_memory(
    name: str,
    *,
    state_shape: MemoryShapeFn,
    init_state: Optional[MemoryInitFn] = None,
):
    """Decorator registering a memory cell builder and its hidden-state shape rule."""
    def decorator(fn: MemoryBuilderFn) -> MemoryBuilderFn:
        if name in MEMORY_REGISTRY:
            raise ValueError(f"memory {name!r} already registered")
        MEMORY_REGISTRY[name] = MemoryEntry(build=fn, state_shape=state_shape, init_state=init_state)
        return fn
    return decorator


def _none_state_shape(latent_shape: Tuple[int, ...], opts: Mapping[str, Any]) -> Tuple[int, ...]:
    return (0,)


def _channel_state_shape(latent_shape: Tuple[int, ...], opts: Mapping[str, Any]) -> Tuple[int, ...]:
    mem_dim = int(opts.get("mem_dim", 32))
    return (mem_dim, *latent_shape[1:])


def _tpch_state_shape(latent_shape: Tuple[int, ...], opts: Mapping[str, Any]) -> Tuple[int, ...]:
    mem_dim = int(opts.get("mem_dim", 16))
    hidden_dim = int(opts.get("hidden_dim", 0))
    return (mem_dim + hidden_dim,)


def _mamba3_state_shape(latent_shape: Tuple[int, ...], opts: Mapping[str, Any]) -> Tuple[int, ...]:
    mem_dim = int(opts.get("mem_dim", 32))
    trapezoidal = bool(opts.get("trapezoidal", True))
    c_state = (2 * mem_dim) if trapezoidal else mem_dim
    return (c_state, *latent_shape[1:])


@register_memory("none", state_shape=_none_state_shape)
def _build_none_memory(latent_shape, key, opts) -> MemoryCellBase:
    return IdentityMemory()


@register_memory("identity", state_shape=_none_state_shape)
def _build_identity_memory(latent_shape, key, opts) -> MemoryCellBase:
    return IdentityMemory()


@register_memory("cgc", state_shape=_channel_state_shape)
def _build_cgc(latent_shape, key, opts) -> MemoryCellBase:
    return ContinuousGatedCell(
        latent_shape,
        key=key,
        mem_dim=opts.get("mem_dim", 32),
        residual=opts.get("residual", True),
        gate_bias_init=opts.get("gate_bias_init", 0.0),
        log_spaced_init=bool(opts.get("log_spaced_init", False)),
        max_horizon=float(opts.get("max_horizon", 32.0)),
    )


@register_memory("dpc_cgc", state_shape=_channel_state_shape)
def _build_dpc_cgc(latent_shape, key, opts) -> MemoryCellBase:
    return DpcGatedCell(
        latent_shape,
        key=key,
        mem_dim=opts.get("mem_dim", 32),
        action_dim=int(opts.get("action_dim", 0)),
        max_horizon=float(opts.get("max_horizon", 32.0)),
        mod_mode=str(opts.get("mod_mode", "gain")),
        num_bases=int(opts.get("num_bases", 4)),
        mod_rank=opts.get("mod_rank", None),
        mod_hidden=opts.get("mod_hidden", None),
        residual=bool(opts.get("residual", True)),
    )


@register_memory("mamba3", state_shape=_mamba3_state_shape)
def _build_mamba3(latent_shape, key, opts) -> MemoryCellBase:
    return Mamba3OscillatoryCell(
        latent_shape,
        key=key,
        mem_dim=int(opts.get("mem_dim", 32)),
        action_dim=int(opts.get("action_dim", 0)),
        max_horizon=float(opts.get("max_horizon", 32.0)),
        rotary_fraction=float(opts.get("rotary_fraction", 0.5)),
        trapezoidal=bool(opts.get("trapezoidal", True)),
        residual=bool(opts.get("residual", True)),
    )


@register_memory("gru", state_shape=_channel_state_shape)
def _build_gru(latent_shape, key, opts) -> MemoryCellBase:
    return ChannelGRUCell(
        latent_shape,
        key=key,
        mem_dim=opts.get("mem_dim", 32),
        residual=opts.get("residual", True),
    )


@register_memory("tpch_memory", state_shape=_tpch_state_shape)
def _build_tpch_memory(latent_shape, key, opts) -> MemoryCellBase:
    return TpchGraphMemoryCell(
        latent_shape,
        key=key,
        mem_dim=int(opts.get("mem_dim", 16)),
        hidden_dim=int(opts.get("hidden_dim", 0)),
        action_dim=int(opts.get("action_dim", 0)),
        n_settle_steps=int(opts.get("n_settle_steps", 6)),
        settle_lr=float(opts.get("settle_lr", 0.15)),
        vfe_weight=float(opts.get("vfe_weight", 0.25)),
        max_delay=float(opts.get("max_delay", opts.get("max_horizon", 16.0))),
        orthogonal_penalty=float(opts.get("orthogonal_penalty", 0.02)),
        residual=bool(opts.get("residual", True)),
    )


def memory_state_shape(
    name: str,
    latent_shape: Tuple[int, ...],
    options: Optional[Mapping[str, Any]] = None,
) -> Tuple[int, ...]:
    """Return the hidden-state shape for a registered memory cell."""
    try:
        entry = MEMORY_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown memory {name!r}; registered memories: {sorted(MEMORY_REGISTRY)}"
        ) from None
    return entry.state_shape(latent_shape, dict(options or {}))


def init_memory_state(
    name: str,
    latent_shape: Tuple[int, ...],
    options: Optional[Mapping[str, Any]] = None,
) -> Array:
    """Return the initial hidden-state array for a registered memory cell."""
    try:
        entry = MEMORY_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown memory {name!r}; registered memories: {sorted(MEMORY_REGISTRY)}"
        ) from None
    opts = dict(options or {})
    if entry.init_state is not None:
        return entry.init_state(latent_shape, opts)
    return jnp.zeros(entry.state_shape(latent_shape, opts), dtype=jnp.float32)


def build_memory(
    name: str,
    latent_shape: Tuple[int, ...],
    *,
    key: PRNGKeyArray,
    options: Optional[Mapping[str, Any]] = None,
) -> MemoryCellBase:
    """Instantiate a registered memory cell for `latent_shape`."""
    try:
        entry = MEMORY_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown memory {name!r}; registered memories: {sorted(MEMORY_REGISTRY)}"
        ) from None
    return entry.build(latent_shape, key, dict(options or {}))
