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
  * `"dpc_cgc"`     : Multi-timescale DPC-Modulated CGC: analytically derived
                      log-spaced gate biases (`auto_cgc_gate_biases`) +
                      multiplicative DPC transition modulation (`HyperNet` +
                      `ModulatedLinear`) driven by `control_input` (actions)
                      and/or top-down `context`, + exact local e-prop/tPC-E
                      eligibility traces!
  * `"gru"`         : Channel-wise GRU cell with residual output projection.
  * `"tpch_memory"` : Compact temporal `GraphModel` (`tPC-H` with log-spaced
                      leaky `tpch_control -> tpch_obs`) embedded directly inside
                      PBN's posterior memory slot! Performs fast local PC
                      settling (`settle_scan`), emits its local VFE as an aux
                      loss, and outputs a predictive dynamical prior.
  * `"titans_slot"` : In-slot Titans + HOPE Continuum Neural Memory
                      (`TitansHopeMemoryState`, multi-frequency CMS `(1, 4, 16)`
                      with surprise-momentum & adaptive forgetting), updated
                      100% online at test time with zero outer backprop.
  * `"none"` / `"identity"`: Stateless pass-through (used in `PBN classic PC`).

Register custom memory cells via `@register_memory("my_cell", state_shape=...)`.
"""

from dataclasses import dataclass
import inspect
from typing import Any, Callable, Dict, Mapping, Optional, Tuple
import zlib

import equinox as eqx
import jax
import jax.flatten_util
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from pc_nox.memory.titans_hope import (
    TitansHopeConfig,
    init_titans_hope_memory,
    query_titans_hope_memory,
    resolve_titans_config,
    update_titans_hope_memory,
)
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


class MemoryCellBase(eqx.Module):
    """Base interface for all PBN posterior-pathway memory cells."""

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
        trace_info = (_spatial_mean(eff_keep), _spatial_mean(gate), _spatial_mean(x))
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
        trace_info = (_spatial_mean(eff_keep), _spatial_mean(gate), _spatial_mean(x))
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


def _titans_slot_template(mem_dim: int, action_dim: int, opts: Mapping[str, Any]):
    cfg = resolve_titans_config(
        mem_dim,
        TitansHopeConfig(
            hidden_dim=opts.get("hidden_dim", None),
            num_layers=int(opts.get("num_layers", 2)),
            chunk_periods=tuple(int(c) for c in opts.get("chunk_periods", (1, 4, 16))),
            base_lr=float(opts.get("base_lr", 0.25)),
            momentum_base=float(opts.get("momentum_base", 0.45)),
            forget_base=float(opts.get("forget_base", 0.015)),
        ),
    )
    key_dim = int(mem_dim) + int(action_dim)
    seed = int(opts.get("seed", 0))
    mem = init_titans_hope_memory(mem_dim, cfg, key_dim=key_dim, key=jr.PRNGKey(seed))
    flat_mem, unravel_fn = jax.flatten_util.ravel_pytree(mem)
    return cfg, key_dim, flat_mem, unravel_fn


class TitansHopeMemoryCell(MemoryCellBase):
    r"""In-slot Titans + HOPE Continuum Neural Memory (`"titans_slot"`).

    Embeds `pc_nox.memory.titans_hope.TitansHopeMemoryState` directly inside a
    PBN level's posterior memory slot!
      * Updates fast multi-frequency CMS weights (`chunk_periods=(1, 4, 16)`)
        online at test time via Titans surprise-momentum & adaptive forgetting
        on transitions `(prev_key -> u_t)` with ZERO outer backprop required.
      * Queries the fast neural memory with `(u_t, action_t)` to predict the
        next compressed latent `u_next_hat` and adds it residually to `x`.
      * Packs the entire `TitansHopeMemoryState` + `prev_key` + `has_prev` flag
        into a single flat 1-D vector in `PbnState.memories[l]` so `vmap`,
        `scan`, and `ModelBase` checkpointing work seamlessly.
    """

    w_in: Array
    b_in: Array
    w_out: Array
    b_out: Array
    titans_config: TitansHopeConfig = eqx.field(static=True)
    mem_dim: int = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    key_dim: int = eqx.field(static=True)
    flat_mem_len: int = eqx.field(static=True)
    unravel_fn: Callable = eqx.field(static=True)
    residual: bool = eqx.field(static=True)
    supports_trace: bool = eqx.field(static=True)

    def __init__(
        self,
        latent_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        mem_dim: int = 16,
        action_dim: int = 0,
        residual: bool = True,
        opts: Optional[Mapping[str, Any]] = None,
    ):
        c = latent_shape[0]
        m = int(mem_dim)
        act_d = int(action_dim)
        k_in, k_out = jr.split(key, 2)
        self.w_in = _init_weight(c, m, k_in)
        self.b_in = jnp.zeros((m,), dtype=jnp.float32)
        self.w_out = _init_weight(m, c, k_out, scale=0.1 / (m ** 0.5))
        self.b_out = jnp.zeros((c,), dtype=jnp.float32)

        cfg, key_dim, flat_mem, unravel_fn = _titans_slot_template(m, act_d, dict(opts or {}))
        self.titans_config = cfg
        self.mem_dim = m
        self.action_dim = act_d
        self.key_dim = key_dim
        self.flat_mem_len = int(flat_mem.shape[0])
        self.unravel_fn = unravel_fn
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
        x_vec = _spatial_mean(x)
        u_t = self.w_in @ x_vec + self.b_in
        if self.action_dim > 0:
            act = (
                jnp.zeros((self.action_dim,), dtype=x.dtype)
                if control_input is None
                else jnp.reshape(control_input, (self.action_dim,))
            )
            curr_key = jnp.concatenate([u_t, act], axis=0)
        else:
            curr_key = u_t

        h_sg = jax.lax.stop_gradient(h_prev)
        flat_mem = h_sg[: self.flat_mem_len]
        prev_key = h_sg[self.flat_mem_len : self.flat_mem_len + self.key_dim]
        has_prev = h_sg[-1] > 0.5

        mem_state = self.unravel_fn(flat_mem)
        # Online fast-weight Titans/HOPE update on completed transition (prev_key -> u_t)
        if not inference:
            mem_state, _ = update_titans_hope_memory(
                mem_state,
                prev_key,
                jax.lax.stop_gradient(u_t),
                self.titans_config,
                should_update=has_prev,
            )

        recall = query_titans_hope_memory(mem_state, curr_key, self.titans_config)
        # Gate recalled delta by `recall.ready` so warmup steps remain clean
        u_pred = jnp.where(recall.ready, recall.value, u_t)
        delta_vec = self.w_out @ u_pred + self.b_out
        delta = _broadcast_channel(delta_vec, x.ndim)
        out = (x + delta) if self.residual else delta

        flat_next, _ = jax.flatten_util.ravel_pytree(mem_state)
        h_next = jnp.concatenate(
            [
                jax.lax.stop_gradient(flat_next),
                jax.lax.stop_gradient(curr_key),
                jnp.asarray([1.0], dtype=x.dtype),
            ],
            axis=0,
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


def _titans_slot_state_shape(latent_shape: Tuple[int, ...], opts: Mapping[str, Any]) -> Tuple[int, ...]:
    mem_dim = int(opts.get("mem_dim", 16))
    action_dim = int(opts.get("action_dim", 0))
    _, key_dim, flat_mem, _ = _titans_slot_template(mem_dim, action_dim, opts)
    return (int(flat_mem.shape[0]) + key_dim + 1,)


def _titans_slot_init_state(latent_shape: Tuple[int, ...], opts: Mapping[str, Any]) -> Array:
    mem_dim = int(opts.get("mem_dim", 16))
    action_dim = int(opts.get("action_dim", 0))
    _, key_dim, flat_mem, _ = _titans_slot_template(mem_dim, action_dim, opts)
    return jnp.concatenate(
        [flat_mem, jnp.zeros((key_dim,), dtype=jnp.float32), jnp.asarray([0.0], dtype=jnp.float32)],
        axis=0,
    )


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


@register_memory("titans_slot", state_shape=_titans_slot_state_shape, init_state=_titans_slot_init_state)
def _build_titans_slot(latent_shape, key, opts) -> MemoryCellBase:
    return TitansHopeMemoryCell(
        latent_shape,
        key=key,
        mem_dim=int(opts.get("mem_dim", 16)),
        action_dim=int(opts.get("action_dim", 0)),
        residual=bool(opts.get("residual", True)),
        opts=opts,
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
