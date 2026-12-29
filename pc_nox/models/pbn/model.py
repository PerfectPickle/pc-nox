"""pbn/model.py

`PredictiveBrainNetwork`: modular, online-first, PC-compliant hierarchical
recurrent autoencoder framework (Gütlin, Auksztulewicz, & Doerig, 2026)
extended with:
  * Online & batched SIGReg (`sigreg.py`),
  * Action/control conditioning & DPC-modulated multi-timescale memory (`dpc_cgc`),
  * Embedded temporal `GraphModel` (`tpch_memory`) & Titans/HOPE (`titans_slot`) memory cells,
  * Exact local e-prop / tPC-E eligibility traces (`zero_eligibility_state`, `update_eligibility_state`),
  * Heteroscedastic & attentional precision (`PrecisionHead`, `expected_ambiguity`),
  * Stop-gradiented 1-hop sensory error highways (PBN-native HEP),
  * Optional interoceptive / homeostatic readout head (`intero_dim > 0`),
  * Monte Carlo dropout uncertainty (`mc_predict`; Gal & Ghahramani, 2016).

Inherits `(eqx.Module, ModelBase)` with `model_type = "pbn"`, registering
automatically in `MODEL_REGISTRY` for full `save_checkpoint` / `load_checkpoint`
compatibility.
"""

import math
from math import prod
from typing import ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import zlib

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from pc_nox.core.model_base import ModelBase
from .calibration import auto_highway_sigma, auto_pbn_intero_precision, auto_pbn_obs_precision
from .config import PbnConfig
from .level import PbnLevel, build_levels
from .losses import (
    ENC_REG_REGISTRY,
    LOSS_REGISTRY,
    compute_encoder_reg,
    compute_pair_loss,
)
from .memory import _broadcast_channel, _spatial_mean, init_memory_state
from .precision import resolve_level_attention, resolve_pbn_precision_shape
from .sigreg import is_online_sigreg, online_sigreg_step, zero_sigreg_state
from .state import McDropoutPrediction, PbnSequenceOutputs, PbnState, PbnStepOutputs

AttentionGains = Union[
    Mapping[str, Union[Array, float]],
    Sequence[Optional[Union[Array, float]]],
]
PbnEligibilityTraces = Tuple[Optional[Tuple[Array, Array]], ...]


def _validate_loss_names(config: PbnConfig) -> None:
    """Validate that every referenced loss and encoder regulariser is registered."""
    for spec in config.level_specs:
        for field_name in ("prior_loss", "posterior_loss"):
            lname = config.get(spec, field_name)
            if lname not in LOSS_REGISTRY:
                raise KeyError(
                    f"level {spec.name!r}: unknown {field_name}={lname!r}; "
                    f"registered losses: {sorted(LOSS_REGISTRY)}"
                )
        rname = config.get(spec, "encoder_reg")
        if rname not in ENC_REG_REGISTRY:
            raise KeyError(
                f"level {spec.name!r}: unknown encoder_reg={rname!r}; "
                f"registered regularisers: {sorted(ENC_REG_REGISTRY)}"
            )


class PredictiveBrainNetwork(eqx.Module, ModelBase):
    """Predictive Brain Network (PBN; Gütlin, Auksztulewicz, & Doerig, 2026).

    Attributes:
        config: Frozen, hashable ``PbnConfig`` (static field).
        levels: Tuple of ``PbnLevel`` modules ordered bottom-to-top ``0..L-1``.
        intero_head: Optional linear head predicting next-step interoceptive
            signals from the topmost level's posterior when ``config.intero_dim > 0``.
    """

    model_type: ClassVar[str] = "pbn"
    config_cls: ClassVar[type] = PbnConfig
    config: PbnConfig = eqx.field(static=True)
    levels: Tuple[PbnLevel, ...]
    intero_head: Optional[eqx.nn.Linear]

    def __init__(self, config: PbnConfig, *, key: PRNGKeyArray):
        if not isinstance(config, PbnConfig):
            raise TypeError(f"config must be a PbnConfig, got {type(config).__name__}")
        _validate_loss_names(config)
        self.config = config
        k_levels, k_intero = jr.split(key, 2)
        self.levels = build_levels(config, k_levels)
        if config.intero_dim > 0:
            if config.intero_source == "multi_scale":
                intero_in = sum(int(s.out_shape[0]) for s in config.level_specs)
            else:
                intero_in = config.top_shape[0]
            self.intero_head = eqx.nn.Linear(intero_in, config.intero_dim, key=k_intero)
        else:
            self.intero_head = None

    # ------------------------------------------------------------------ #
    # State & eligibility-trace initialisation
    # ------------------------------------------------------------------ #

    def init_state(self, batch_size: Optional[int] = None) -> PbnState:
        """Build an initial ``PbnState`` (unbatched, or with leading ``batch_size``)."""
        state = self.zero_activities(self.config)
        if batch_size is None:
            return state
        return jax.tree_util.tree_map(
            lambda z: jnp.broadcast_to(z[None, ...], (batch_size,) + z.shape).copy(), state
        )

    def zero_eligibility_state(self) -> PbnEligibilityTraces:
        """Build zero-initialised e-prop / tPC-E eligibility traces for every traceable memory cell."""
        traces: List[Optional[Tuple[Array, Array]]] = []
        for level in self.levels:
            if getattr(level.memory, "supports_trace", False):
                shapes = level.memory.trace_param_shapes()
                traces.append(tuple(jnp.zeros(shp, dtype=jnp.float32) for _, shp, _ in shapes))
            else:
                traces.append(None)
        return tuple(traces)

    def update_eligibility_state(
        self,
        traces: PbnEligibilityTraces,
        trace_infos: Sequence[Optional[Tuple[Array, ...]]],
    ) -> PbnEligibilityTraces:
        r"""Advance per-level memory eligibility traces by one tick:

        $$E_t^{(W)} = \bar{k}_t \odot E_{t-1}^{(W)} + \bar{g}_t \otimes \bar{x}_t, \qquad
          E_t^{(b)} = \bar{k}_t \odot E_{t-1}^{(b)} + \bar{g}_t,$$

        where $\bar{k}_t$ is the exact effective retention factor (e.g.
        $\operatorname{clip}((1 - g_t) m_t, 0, 0.995)$ in `DpcGatedCell` or
        $1 - g_t$ in `ContinuousGatedCell`). Accepts both 3-tuples
        `(keep_bar, gate_bar, x_bar)` and legacy 2-tuples `(gate_bar, x_bar)`.
        """
        updated: List[Optional[Tuple[Array, Array]]] = []
        for tr, info in zip(traces, trace_infos):
            if tr is None or info is None:
                updated.append(tr)
            else:
                if len(info) == 3:
                    keep_bar = jax.lax.stop_gradient(info[0])
                    g_bar = jax.lax.stop_gradient(info[1])
                    x_bar = jax.lax.stop_gradient(info[2])
                else:
                    g_bar = jax.lax.stop_gradient(info[0])
                    x_bar = jax.lax.stop_gradient(info[1])
                    keep_bar = 1.0 - g_bar
                e_w_prev, e_b_prev = tr
                e_w = keep_bar[:, None] * e_w_prev + g_bar[:, None] * x_bar[None, :]
                e_b = keep_bar * e_b_prev + g_bar
                updated.append((e_w, e_b))
        return tuple(updated)

    # ------------------------------------------------------------------ #
    # Fixed random stop-gradiented sensory error highways (PBN-native HEP)
    # ------------------------------------------------------------------ #

    def _highway_projection(self, level_idx: int, src_dim: int, dst_c: int, dtype) -> Array:
        """Regenerate deterministic fixed random matrix $V_{0 \\to l} \\in \\mathbb{R}^{C_{l+1} \\times d_{\\text{src}}}$."""
        base = jr.PRNGKey(int(self.config.highway_seed))
        key = jr.fold_in(base, zlib.crc32(f"pbn_hw:{self.config.level_specs[level_idx].name}:{src_dim}".encode()))
        sigma = auto_highway_sigma(src_dim)
        return sigma * jr.normal(key, (dst_c, src_dim), dtype=dtype)

    def _compute_highway_nudge(self, level_idx: int, sensory_err_raw: Array, target_shape: Tuple[int, ...], dtype) -> Array:
        """Compute stop-gradiented spatially-aware 1-hop sensory error highway nudge.

        For 3-D sensory inputs `(C, H, W)` with `highway_grid_size > 1`, pools
        `e_0` to a coarse `(C, g, g)` spatial error grid:
          * 3-D target levels `(C_l, H_l, W_l)` receive a spatially-aligned
            projected error map resized cleanly to `(H_l, W_l)`.
          * 1-D target levels `(C_l,)` receive a variance-preserving fixed random
            projection of the flattened `(C * g * g,)` spatial error vector.
        When `highway_grid_size == 1` or `e_0` is 1-D, preserves the exact
        channel-mean projection behaviour.
        """
        cfg = self.config
        dst_c = int(target_shape[0])
        if sensory_err_raw.ndim == 3 and cfg.highway_grid_size > 1:
            c0, h0, w0 = sensory_err_raw.shape
            g_h = min(int(cfg.highway_grid_size), h0)
            g_w = min(int(cfg.highway_grid_size), w0)
            err_grid = jax.image.resize(sensory_err_raw, (c0, g_h, g_w), method="bilinear")
            if len(target_shape) == 3:
                v_mat = self._highway_projection(level_idx, c0, dst_c, dtype)
                proj_grid = jnp.tensordot(v_mat, err_grid, axes=([1], [0]))  # (dst_c, g_h, g_w)
                nudge_grid = cfg.highway_alpha * jnp.tanh(proj_grid)
                if (g_h, g_w) != target_shape[1:]:
                    return jax.image.resize(nudge_grid, target_shape, method="bilinear")
                return nudge_grid
            flat_err = jnp.reshape(err_grid, (-1,))
            v_mat = self._highway_projection(level_idx, int(flat_err.shape[0]), dst_c, dtype)
            return cfg.highway_alpha * jnp.tanh(v_mat @ flat_err)

        err_vec = _spatial_mean(sensory_err_raw)
        v_mat = self._highway_projection(level_idx, int(err_vec.shape[0]), dst_c, dtype)
        nudge_vec = cfg.highway_alpha * jnp.tanh(v_mat @ err_vec)
        return _broadcast_channel(nudge_vec, len(target_shape))

    # ------------------------------------------------------------------ #
    # Forward dynamics: single step & fused sequence scan
    # ------------------------------------------------------------------ #

    def _step_internal(
        self,
        x_t: Array,
        state_prev: PbnState,
        *,
        control_input: Optional[Array] = None,
        memory_priors: Optional[Sequence[Optional[Tuple[Array, float]]]] = None,
        attention_gains: Optional[AttentionGains] = None,
        dh_probes: Optional[Sequence[Optional[Array]]] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[PbnState, PbnStepOutputs, Tuple[Optional[Tuple[Array, ...]], ...]]:
        """Internal step also returning per-level memory `trace_infos` for e-prop."""
        cfg = self.config
        n_levels = cfg.n_levels
        if x_t.shape != cfg.input_shape:
            raise ValueError(f"x_t shape {x_t.shape} != config.input_shape {cfg.input_shape}")

        if key is not None and not inference:
            all_keys = jr.split(key, 3 * n_levels)
            bu_keys = all_keys[:n_levels]
            td_keys = all_keys[n_levels : 2 * n_levels]
            reg_keys = all_keys[2 * n_levels :]
        else:
            bu_keys = (None,) * n_levels
            td_keys = (None,) * n_levels
            reg_keys = (None,) * n_levels

        # 1. Bottom-up pass: level 0 -> L - 1
        bu_inputs: List[Array] = []
        priors_used: List[Array] = []
        prior_merged: List[Array] = []
        encoder_outputs: List[Array] = []
        prediction_errors: List[Array] = []
        online_reg_losses: List[Array] = []
        sigreg_states_next = []

        raw_bu = x_t
        for i, (spec, level) in enumerate(zip(cfg.level_specs, self.levels)):
            prior_raw = state_prev.priors[i]
            bu_inputs.append(raw_bu)
            priors_used.append(prior_raw)
            prediction_errors.append(raw_bu - prior_raw)

            bu_for_enc = (
                jax.lax.stop_gradient(raw_bu)
                if (i > 0 and cfg.get(spec, "stop_grad_bu_in"))
                else raw_bu
            )
            prior_for_merge = (
                jax.lax.stop_gradient(prior_raw)
                if cfg.get(spec, "stop_grad_prior_time")
                else prior_raw
            )
            if cfg.get(spec, "enable_precision"):
                lp_prev = state_prev.log_precisions[i]
                lp_for_merge = (
                    jax.lax.stop_gradient(lp_prev)
                    if cfg.get(spec, "stop_grad_prior_time")
                    else lp_prev
                )
                prior_prec_i = jnp.exp(lp_for_merge)
            else:
                prior_prec_i = None
            attn_bu_i = resolve_level_attention(attention_gains, i, spec.name)

            merged_i, enc_i = level.encode_step(
                bu_for_enc,
                prior_for_merge,
                prior_precision=prior_prec_i,
                attention_gain=attn_bu_i,
                key=bu_keys[i],
                inference=inference,
                batch_axis_name=batch_axis_name,
            )
            prior_merged.append(merged_i)
            encoder_outputs.append(enc_i)

            enc_reg_name = cfg.get(spec, "encoder_reg")
            reg_loss_i, sr_next_i = online_sigreg_step(
                enc_reg_name,
                enc_i,
                state_prev.sigreg_states[i],
                key=reg_keys[i],
                level_name=spec.name,
                options=spec.opts_dict("encoder_reg_options"),
                update_state=not inference,
            )
            online_reg_losses.append(reg_loss_i)
            sigreg_states_next.append(sr_next_i)

            raw_bu = enc_i

        # Optional 1-hop sensory error highway signal (strictly stop-gradiented!)
        use_hw = cfg.highway_alpha > 0.0 and n_levels > 1
        sensory_err_sg = jax.lax.stop_gradient(prediction_errors[0]) if use_hw else None

        # 2. Top-down pass: level L - 1 -> 0
        memory_outputs: List[Optional[Array]] = [None] * n_levels
        mem_next_list: List[Optional[Array]] = [None] * n_levels
        td_inputs: List[Optional[Array]] = [None] * n_levels
        posteriors: List[Optional[Array]] = [None] * n_levels
        decoder_outputs: List[Optional[Array]] = [None] * n_levels
        mem_aux_losses: List[Optional[Array]] = [None] * n_levels
        log_prec_next: List[Optional[Array]] = [None] * n_levels
        trace_infos: List[Optional[Tuple[Array, Array]]] = [None] * n_levels

        for i in range(n_levels - 1, -1, -1):
            spec = cfg.level_specs[i]
            level = self.levels[i]
            enc_i = encoder_outputs[i]

            mem_prev_i = (
                jax.lax.stop_gradient(state_prev.memories[i])
                if cfg.get(spec, "stop_grad_memory_time")
                else state_prev.memories[i]
            )
            sg_post_skip = bool(cfg.get(spec, "stop_grad_posterior_skip"))

            if i == n_levels - 1:
                if cfg.top_td_source == "encoder":
                    td_in_i = jax.lax.stop_gradient(enc_i) if sg_post_skip else enc_i
                else:
                    td_in_i = jnp.zeros_like(enc_i)
            else:
                raw_td = decoder_outputs[i + 1]
                td_in_i = (
                    jax.lax.stop_gradient(raw_td)
                    if cfg.get(spec, "stop_grad_td_in")
                    else raw_td
                )

            hw_nudge = None
            if use_hw and i > 0:
                hw_nudge = self._compute_highway_nudge(i, sensory_err_sg, enc_i.shape, enc_i.dtype)

            mem_prior_i = None if memory_priors is None else memory_priors[i]
            dh_probe_i = None if dh_probes is None else dh_probes[i]
            if i < n_levels - 1 and cfg.get(cfg.level_specs[i + 1], "enable_precision"):
                raw_td_lp = log_prec_next[i + 1]
                td_lp = (
                    jax.lax.stop_gradient(raw_td_lp)
                    if cfg.get(spec, "stop_grad_td_in")
                    else raw_td_lp
                )
                td_prec_i = jnp.exp(td_lp)
            else:
                td_prec_i = None
            attn_post_i = (
                resolve_level_attention(attention_gains, i + 1, cfg.level_specs[i + 1].name)
                if i < n_levels - 1
                else None
            )

            (
                mem_out_i,
                mem_next_i,
                post_i,
                dec_i,
                aux_i,
                lp_i,
                tr_info_i,
            ) = level.decode_step(
                enc_i,
                mem_prev_i,
                td_in_i,
                control_input=control_input,
                highway_nudge=hw_nudge,
                memory_prior=mem_prior_i,
                dh_probe=dh_probe_i,
                td_precision=td_prec_i,
                attention_gain=attn_post_i,
                stop_grad_posterior_skip=sg_post_skip,
                key=td_keys[i],
                inference=inference,
                batch_axis_name=batch_axis_name,
            )
            memory_outputs[i] = mem_out_i
            mem_next_list[i] = mem_next_i
            td_inputs[i] = td_in_i
            posteriors[i] = post_i
            decoder_outputs[i] = dec_i
            mem_aux_losses[i] = aux_i
            log_prec_next[i] = lp_i
            trace_infos[i] = tr_info_i

        if self.intero_head is not None:
            if cfg.intero_source == "multi_scale":
                # Detached lower levels + live top level: preserves exact cross-level gradient
                # locality while giving interoception both fine spatial cues and slow context.
                intero_feat = jnp.concatenate(
                    [jax.lax.stop_gradient(_spatial_mean(posteriors[i])) for i in range(n_levels - 1)]
                    + [_spatial_mean(posteriors[-1])],
                    axis=0,
                )
            else:
                intero_feat = _spatial_mean(posteriors[-1])
            intero_pred = self.intero_head(intero_feat)
        else:
            intero_pred = None

        state_next = PbnState(
            priors=tuple(decoder_outputs),
            memories=tuple(mem_next_list),
            sigreg_states=tuple(sigreg_states_next),
            log_precisions=tuple(log_prec_next),
        )
        outputs = PbnStepOutputs(
            bu_inputs=tuple(bu_inputs),
            priors=tuple(priors_used),
            prior_merged=tuple(prior_merged),
            encoder_outputs=tuple(encoder_outputs),
            memory_outputs=tuple(memory_outputs),
            td_inputs=tuple(td_inputs),
            posteriors=tuple(posteriors),
            decoder_outputs=tuple(decoder_outputs),
            prediction_errors=tuple(prediction_errors),
            online_reg_losses=tuple(online_reg_losses),
            memory_aux_losses=tuple(mem_aux_losses),
            log_precisions=tuple(log_prec_next),
            prior_log_precisions=state_prev.log_precisions,
            intero_pred=intero_pred,
        )
        return state_next, outputs, tuple(trace_infos)

    def step(
        self,
        x_t: Array,
        state_prev: PbnState,
        *,
        control_input: Optional[Array] = None,
        memory_priors: Optional[Sequence[Optional[Tuple[Array, float]]]] = None,
        attention_gains: Optional[AttentionGains] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[PbnState, PbnStepOutputs]:
        """Run one autoregressive time step $t$ (unbatched input ``x_t``)."""
        state_next, outputs, _ = self._step_internal(
            x_t,
            state_prev,
            control_input=control_input,
            memory_priors=memory_priors,
            attention_gains=attention_gains,
            key=key,
            inference=inference,
            batch_axis_name=batch_axis_name,
        )
        return state_next, outputs

    def forward_sequence(
        self,
        x_seq: Array,
        state_init: Optional[PbnState] = None,
        *,
        control_inputs: Optional[Array] = None,
        attention_gains: Optional[AttentionGains] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[PbnState, PbnSequenceOutputs]:
        """Run the PBN over an unbatched sequence ``x_seq`` of shape ``(T, *input_shape)``."""
        if x_seq.ndim != len(self.config.input_shape) + 1 or x_seq.shape[1:] != self.config.input_shape:
            raise ValueError(
                f"x_seq must have shape (T, *{self.config.input_shape}), got {x_seq.shape}"
            )
        t_steps = x_seq.shape[0]
        state0 = self.init_state() if state_init is None else state_init

        if key is not None and not inference:
            step_keys = jr.split(key, t_steps)
            def scan_body(state, xs):
                x_t, c_t, k_t = xs
                return self.step(
                    x_t,
                    state,
                    control_input=c_t,
                    attention_gains=attention_gains,
                    key=k_t,
                    inference=False,
                    batch_axis_name=batch_axis_name,
                )
            return jax.lax.scan(scan_body, state0, (x_seq, control_inputs, step_keys))
        else:
            def scan_body(state, xs):
                x_t, c_t = xs
                return self.step(
                    x_t,
                    state,
                    control_input=c_t,
                    attention_gains=attention_gains,
                    key=None,
                    inference=True,
                    batch_axis_name=batch_axis_name,
                )
            return jax.lax.scan(scan_body, state0, (x_seq, control_inputs))

    def decode_from_latents(
        self,
        level_latents: Sequence[Optional[Array]],
        *,
        base_skips: Optional[Sequence[Optional[Array]]] = None,
        top_td: Optional[Array] = None,
        inference: bool = True,
        key: Optional[PRNGKeyArray] = None,
        batch_axis_name: Optional[str] = None,
    ) -> Array:
        """Decode compact upper-level latent representation(s) top-down into sensory space.

        Cascades from the highest non-None level in `level_latents` down to sensory
        level 0 using each level's learned `decoder` and `posterior_merge`.

        When `base_skips` (e.g. `out_prev.memory_outputs`) is supplied, lower levels
        whose `level_latents[i]` is `None` retain their live U-Net skip features
        `base_skips[i]` merged with the top-down recalled signal `td_signal`,
        eliminating U-Net skip-absence blur on visual PBNs. Passing `top_td`
        (e.g. `out_prev.td_inputs[-1]`) preserves exact identity parity at the top
        level as well.
        """
        cfg = self.config
        n_levels = cfg.n_levels
        if len(level_latents) != n_levels:
            raise ValueError(
                f"level_latents length ({len(level_latents)}) != n_levels ({n_levels})"
            )
        top_idx = -1
        for i in range(n_levels - 1, -1, -1):
            if level_latents[i] is not None:
                top_idx = i
                break
        if top_idx < 0:
            raise ValueError("decode_from_latents requires at least one non-None level latent")

        keys = jr.split(key, n_levels) if (key is not None and not inference) else (None,) * n_levels
        td_signal: Optional[Array] = top_td if (top_idx == n_levels - 1) else None
        for i in range(top_idx, -1, -1):
            lat_i = level_latents[i]
            if lat_i is None and base_skips is not None and i < len(base_skips):
                lat_i = base_skips[i]
            if td_signal is None:
                post_i = lat_i
            elif lat_i is not None:
                post_i = self.levels[i].posterior_merge(lat_i, td_signal, inference=inference)
            else:
                post_i = td_signal
            td_signal = self.levels[i].decoder(
                post_i,
                key=keys[i],
                inference=inference,
                batch_axis_name=batch_axis_name,
            )
        return td_signal

    def predict(
        self,
        x_seq: Array,
        state_init: Optional[PbnState] = None,
        *,
        control_inputs: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = True,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[Tuple[Array, ...], Array]:
        """Implement ``ModelBase.predict`` on a sequence ``x_seq`` of shape ``(T, *input_shape)``."""
        _, outputs = self.forward_sequence(
            x_seq,
            state_init=state_init,
            control_inputs=control_inputs,
            key=key,
            inference=inference,
            batch_axis_name=batch_axis_name,
        )
        return outputs.decoder_outputs, outputs.decoder_outputs[0]

    # ------------------------------------------------------------------ #
    # Heteroscedastic Ambiguity & Local Losses
    # ------------------------------------------------------------------ #

    def expected_ambiguity(self, outputs: PbnStepOutputs) -> Dict[str, Array]:
        r"""Gaussian expected ambiguity (aleatoric conditional entropy) per level:

        $$H[p(z_l \mid q_l)] = \frac{1}{2}\sum_i \left(\log(2\pi e) - \log \hat{\pi}_{l, i}\right).$$
        """
        const = math.log(2.0 * math.pi * math.e)
        out: Dict[str, Array] = {}
        for i, spec in enumerate(self.config.level_specs):
            lp = jnp.broadcast_to(outputs.log_precisions[i], outputs.decoder_outputs[i].shape)
            # Sum over feature dims (preserving any leading batch/time axes)
            feat_axes = tuple(range(lp.ndim - len(spec.in_shape), lp.ndim))
            out[spec.name] = 0.5 * jnp.sum(const - lp, axis=feat_axes)
        return out

    def _weight_decay_loss(self) -> Array:
        if self.config.weight_decay <= 0.0:
            return jnp.asarray(0.0, dtype=jnp.float32)
        leaves = jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_array))
        w_sq = [jnp.sum(w * w) for w in leaves if w.ndim >= 2]
        if not w_sq:
            return jnp.asarray(0.0, dtype=jnp.float32)
        return 0.5 * self.config.weight_decay * sum(w_sq)

    def compute_losses(
        self,
        outputs: PbnSequenceOutputs,
        *,
        score_initial_step: bool = False,
        attention_gains: Optional[AttentionGains] = None,
        intero_target: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
    ) -> Tuple[Array, Dict[str, Array]]:
        """Compute total loss and per-level diagnostics from ``PbnSequenceOutputs``
        or single-tick ``PbnStepOutputs``."""
        cfg = self.config
        in_ndim = len(cfg.input_shape)
        got_ndim = outputs.bu_inputs[0].ndim
        if got_ndim == in_ndim:
            outputs = jax.tree_util.tree_map(
                lambda a: a[None, None, ...] if a is not None else None, outputs
            )
            if intero_target is not None and intero_target.ndim == 1:
                intero_target = intero_target[None, None, :]
        elif got_ndim == in_ndim + 1:
            outputs = jax.tree_util.tree_map(
                lambda a: a[None, ...] if a is not None else None, outputs
            )
            if intero_target is not None and intero_target.ndim == 2:
                intero_target = intero_target[None, ...]

        t_steps = outputs.bu_inputs[0].shape[1]
        if not score_initial_step and t_steps < 2:
            raise ValueError(
                f"compute_losses with score_initial_step=False requires sequence length T >= 2, got T={t_steps}"
            )
        t_slice = slice(None) if score_initial_step else slice(1, None)

        reg_keys = jr.split(key, cfg.n_levels) if key is not None else (None,) * cfg.n_levels
        per_level_totals: List[Array] = []
        metrics: Dict[str, Array] = {}

        for i, spec in enumerate(cfg.level_specs):
            prior_loss_name = cfg.get(spec, "prior_loss")
            post_loss_name = cfg.get(spec, "posterior_loss")
            enc_reg_name = cfg.get(spec, "encoder_reg")
            enc_reg_w = float(cfg.get(spec, "encoder_reg_weight"))
            use_prec = bool(cfg.get(spec, "enable_precision"))
            raw_attn = resolve_level_attention(attention_gains, i, spec.name)
            attn_i = 1.0 if raw_attn is None else raw_attn

            # 1. Prior predictive loss (supports heteroscedastic Gaussian VFE when enable_precision=True)
            if prior_loss_name != "none" and spec.prior_loss_weight > 0.0:
                pred_prior = outputs.priors[i][:, t_slice]
                target_bu = outputs.bu_inputs[i][:, t_slice]
                if cfg.get(spec, "stop_grad_loss_target"):
                    target_bu = jax.lax.stop_gradient(target_bu)
                if use_prec and prior_loss_name in ("mse", "heteroscedastic_mse"):
                    log_prec = outputs.prior_log_precisions[i][:, t_slice]
                    prec = jnp.exp(log_prec)
                    sq_err = (pred_prior - target_bu) ** 2
                    l_prior = spec.prior_loss_weight * jnp.mean(
                        0.5 * attn_i * (prec * sq_err - log_prec)
                    )
                elif prior_loss_name == "mse" and raw_attn is not None:
                    l_prior = spec.prior_loss_weight * jnp.mean(attn_i * ((pred_prior - target_bu) ** 2))
                else:
                    attn_scalar = jnp.mean(attn_i) if raw_attn is not None else 1.0
                    l_prior = spec.prior_loss_weight * attn_scalar * compute_pair_loss(
                        prior_loss_name, pred_prior, target_bu, spec.opts_dict("prior_loss_options")
                    )
            else:
                l_prior = jnp.asarray(0.0, dtype=outputs.bu_inputs[i].dtype)

            # 2. Optional posterior fill-in loss
            if post_loss_name != "none" and spec.posterior_loss_weight > 0.0:
                td_sig = outputs.td_inputs[i]
                mem_sig = outputs.memory_outputs[i]
                if cfg.get(spec, "stop_grad_loss_target"):
                    mem_sig = jax.lax.stop_gradient(mem_sig)
                l_post = spec.posterior_loss_weight * compute_pair_loss(
                    post_loss_name, td_sig, mem_sig, spec.opts_dict("posterior_loss_options")
                )
            else:
                l_post = jnp.asarray(0.0, dtype=outputs.bu_inputs[i].dtype)

            # 3. Encoder regularisation (Online SIGReg or stateless reg)
            if enc_reg_name != "none" and enc_reg_w > 0.0:
                if is_online_sigreg(enc_reg_name):
                    l_reg = enc_reg_w * jnp.mean(outputs.online_reg_losses[i])
                else:
                    l_reg = enc_reg_w * compute_encoder_reg(
                        enc_reg_name,
                        outputs.encoder_outputs[i],
                        spec.opts_dict("encoder_reg_options"),
                        key=reg_keys[i],
                    )
            else:
                l_reg = jnp.asarray(0.0, dtype=outputs.bu_inputs[i].dtype)

            # 4. Internal memory cell local auxiliary loss (e.g. TpchGraphMemoryCell local VFE)
            l_mem_aux = jnp.mean(outputs.memory_aux_losses[i])

            level_total = l_prior + l_post + l_reg + l_mem_aux
            per_level_totals.append(level_total)
            metrics[f"{spec.name}/prior"] = l_prior
            metrics[f"{spec.name}/posterior"] = l_post
            metrics[f"{spec.name}/enc_reg"] = l_reg
            metrics[f"{spec.name}/mem_aux"] = l_mem_aux
            metrics[f"{spec.name}/total"] = level_total

        # 5. Optional local interoceptive / homeostatic readout loss at top level
        if self.intero_head is not None and intero_target is not None and outputs.intero_pred is not None:
            obs_d = prod(cfg.input_shape)
            l0_d = prod(cfg.level_specs[0].out_shape)
            top_d = cfg.top_shape[0]
            obs_p = auto_pbn_obs_precision(obs_d, l0_d)
            i_prec = (
                float(cfg.intero_precision)
                if cfg.intero_precision is not None
                else auto_pbn_intero_precision(cfg.intero_dim, obs_d, obs_p, top_d)
            )
            # Align intero_pred (t-1 -> t) when scoring sequence, or direct when single tick
            if intero_target.shape[1] == outputs.intero_pred.shape[1]:
                i_pred = outputs.intero_pred[:, t_slice]
                i_tgt = intero_target[:, t_slice]
            else:
                i_pred = outputs.intero_pred[:, : intero_target.shape[1]]
                i_tgt = intero_target
            l_intero = 0.5 * i_prec * jnp.mean((i_pred - i_tgt) ** 2)
        else:
            l_intero = jnp.asarray(0.0, dtype=outputs.bu_inputs[0].dtype)

        per_level_arr = jnp.stack(per_level_totals)
        wd_loss = self._weight_decay_loss()
        total_loss = jnp.sum(per_level_arr) + l_intero + wd_loss
        metrics["per_level"] = per_level_arr
        metrics["intero"] = l_intero
        metrics["weight_decay"] = wd_loss
        metrics["total"] = total_loss
        return total_loss, metrics

    # ------------------------------------------------------------------ #
    # Monte Carlo Dropout uncertainty quantification (Gal & Ghahramani, 2016)
    # ------------------------------------------------------------------ #

    def mc_predict(
        self,
        x_seq: Array,
        *,
        key: PRNGKeyArray,
        n_samples: int = 20,
        state_init: Optional[PbnState] = None,
        control_inputs: Optional[Array] = None,
        mc_dropout: bool = True,
        return_samples: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> McDropoutPrediction:
        """Estimate predictive mean and variance via Monte Carlo dropout."""
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        is_batched = x_seq.ndim == len(self.config.input_shape) + 2
        if not is_batched and x_seq.ndim != len(self.config.input_shape) + 1:
            raise ValueError(
                f"x_seq must have shape (T, *{self.config.input_shape}) or "
                f"(B, T, *{self.config.input_shape}), got {x_seq.shape}"
            )

        sample_keys = jr.split(key, int(n_samples))
        infer_flag = not bool(mc_dropout)

        if is_batched:
            batch_size = x_seq.shape[0]
            def one_sample(skey):
                bkeys = jr.split(skey, batch_size)
                _, outs = jax.vmap(
                    lambda xb, st, cb, kb: self.forward_sequence(
                        xb,
                        state_init=st,
                        control_inputs=cb,
                        key=kb,
                        inference=infer_flag,
                        batch_axis_name="batch",
                    ),
                    axis_name="batch",
                )(x_seq, state_init, control_inputs, bkeys)
                return outs.decoder_outputs, outs.encoder_outputs
        else:
            def one_sample(skey):
                _, outs = self.forward_sequence(
                    x_seq,
                    state_init=state_init,
                    control_inputs=control_inputs,
                    key=skey,
                    inference=infer_flag,
                    batch_axis_name=batch_axis_name,
                )
                return outs.decoder_outputs, outs.encoder_outputs

        if not mc_dropout:
            dec_0, enc_0 = one_sample(sample_keys[0])
            return McDropoutPrediction(
                mean_predictions=dec_0,
                var_predictions=tuple(jnp.zeros_like(a) for a in dec_0),
                mean_encoder_outputs=enc_0,
                var_encoder_outputs=tuple(jnp.zeros_like(a) for a in enc_0),
                samples=(
                    tuple(jnp.broadcast_to(a[None, ...], (int(n_samples), *a.shape)) for a in dec_0)
                    if return_samples
                    else None
                ),
            )

        dec_samples, enc_samples = jax.vmap(one_sample)(sample_keys)
        return McDropoutPrediction(
            mean_predictions=tuple(jnp.mean(s, axis=0) for s in dec_samples),
            var_predictions=tuple(jnp.var(s, axis=0) for s in dec_samples),
            mean_encoder_outputs=tuple(jnp.mean(s, axis=0) for s in enc_samples),
            var_encoder_outputs=tuple(jnp.var(s, axis=0) for s in enc_samples),
            samples=dec_samples if return_samples else None,
        )

    # ------------------------------------------------------------------ #
    # ModelBase hooks (checkpointing & labelling)
    # ------------------------------------------------------------------ #

    @classmethod
    def from_config(cls, config: PbnConfig, *, key: PRNGKeyArray) -> "PredictiveBrainNetwork":
        return cls(config, key=key)

    @classmethod
    def zero_activities(cls, config: PbnConfig) -> PbnState:
        """Build an unbatched initial ``PbnState`` skeleton from ``config``."""
        priors = tuple(jnp.zeros(spec.in_shape, dtype=jnp.float32) for spec in config.level_specs)
        memories = []
        sigreg_states = []
        log_precisions = []
        for spec in config.level_specs:
            mem_opts = spec.opts_dict("memory_options")
            if config.action_dim > 0:
                mem_opts.setdefault("action_dim", int(config.action_dim))
            memories.append(
                init_memory_state(config.get(spec, "memory_kind"), spec.out_shape, mem_opts)
            )
            sigreg_states.append(
                zero_sigreg_state(
                    config.get(spec, "encoder_reg"),
                    spec.out_shape,
                    spec.opts_dict("encoder_reg_options"),
                )
            )
            if config.get(spec, "enable_precision"):
                p_shape, _ = resolve_pbn_precision_shape(
                    spec.in_shape, config.get(spec, "precision_granularity")
                )
                log_precisions.append(
                    jnp.full(p_shape, math.log(config.precision_init), dtype=jnp.float32)
                )
            else:
                log_precisions.append(jnp.asarray(0.0, dtype=jnp.float32))
        return PbnState(
            priors=priors,
            memories=tuple(memories),
            sigreg_states=tuple(sigreg_states),
            log_precisions=tuple(log_precisions),
        )

    @classmethod
    def layer_labels(cls, config: PbnConfig) -> List[str]:
        return list(config.names)
