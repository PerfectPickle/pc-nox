"""pbn/level.py

`PbnLevel`: a single modular hierarchical autoencoder level (the dashed box in
Figure 1 of Gütlin, Auksztulewicz, & Doerig, 2026), extended with:
  * Optional action/control & top-down context conditioning in `memory`
    (`dpc_cgc`, `tpch_memory`, `titans_slot`).
  * Optional Pillar-1 heteroscedastic `PrecisionHead` predicting next-step
    log-precision $\\log \\hat{\\pi}_l^{(t)}$ from the level's posterior $q_l^{(t)}$.
  * Optional additive memory-state perturbation probe `dh_probe` for exact
    single-pass e-prop / tPC-E eligibility trace gradient extraction.
"""

import zlib
from typing import Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from pc_nox.models.graph.precision import PrecisionHead
from .blocks import BlockBase, build_decoder, build_encoder
from .config import PbnConfig, PbnLevelSpec
from .memory import MemoryCellBase, _spatial_mean, build_memory
from .merge import MergeBase, build_merge, call_merge
from .precision import SpatialPrecisionHead, build_pbn_precision_head


def level_key(key: PRNGKeyArray, name: str) -> PRNGKeyArray:
    """Deterministic PRNG key derived from level `name` (mirrors `graph.builders.node_key`)."""
    return jr.fold_in(key, zlib.crc32(name.encode()))


class PbnLevel(eqx.Module):
    """One hierarchical recurrent autoencoder level of a ``PredictiveBrainNetwork``."""

    prior_merge: MergeBase
    encoder: BlockBase
    memory: MemoryCellBase
    posterior_merge: MergeBase
    decoder: BlockBase
    precision_head: Optional[Union[PrecisionHead, SpatialPrecisionHead]]
    name: str = eqx.field(static=True)

    def __init__(self, config: PbnConfig, spec: PbnLevelSpec, *, key: PRNGKeyArray):
        k_pm, k_enc, k_mem, k_post, k_dec, k_prec = jr.split(key, 6)
        act_name = config.get(spec, "act_fn")
        norm_name = config.get(spec, "norm")
        dropout = float(config.get(spec, "dropout_rate"))

        self.name = spec.name
        self.prior_merge = build_merge(
            config.get(spec, "prior_merge"),
            spec.in_shape,
            key=k_pm,
            options=spec.opts_dict("prior_merge_options"),
        )
        self.encoder = build_encoder(
            spec.encoder_kind,
            spec.in_shape,
            spec.out_shape,
            act_fn_name=act_name,
            norm_name=norm_name,
            dropout_rate=dropout,
            options=spec.opts_dict("encoder_options"),
            key=k_enc,
        )
        mem_opts = spec.opts_dict("memory_options")
        if config.action_dim > 0:
            mem_opts.setdefault("action_dim", int(config.action_dim))
        self.memory = build_memory(
            config.get(spec, "memory_kind"),
            spec.out_shape,
            key=k_mem,
            options=mem_opts,
        )
        self.posterior_merge = build_merge(
            config.get(spec, "posterior_merge"),
            spec.out_shape,
            key=k_post,
            options=spec.opts_dict("posterior_merge_options"),
        )
        self.decoder = build_decoder(
            spec.decoder_kind,
            spec.out_shape,
            spec.in_shape,
            act_fn_name=act_name,
            norm_name=norm_name,
            dropout_rate=dropout,
            options=spec.opts_dict("decoder_options"),
            key=k_dec,
        )
        if config.get(spec, "enable_precision"):
            self.precision_head = build_pbn_precision_head(
                source_shape=spec.out_shape,
                target_shape=spec.in_shape,
                granularity=config.get(spec, "precision_granularity"),
                precision_min=config.precision_min,
                precision_max=config.precision_max,
                precision_init=config.precision_init,
                hidden_dim=config.precision_hidden,
                stop_grad_to_source=False,
                key=k_prec,
            )
        else:
            self.precision_head = None

    def encode_step(
        self,
        bu_in: Array,
        prior: Array,
        *,
        prior_precision: Optional[Array] = None,
        attention_gain: Optional[Array] = None,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[Array, Array]:
        """Run Prior fill-in + Encoder. Returns `(prior_merged, encoder_output)`."""
        k_pm, k_enc = jr.split(key, 2) if key is not None else (None, None)
        merged = call_merge(
            self.prior_merge,
            bu_in,
            prior,
            precision=prior_precision,
            attention=attention_gain,
            key=k_pm,
            inference=inference,
        )
        encoded = self.encoder(merged, key=k_enc, inference=inference, batch_axis_name=batch_axis_name)
        return merged, encoded

    def decode_step(
        self,
        encoded: Array,
        mem_prev: Array,
        td_in: Array,
        *,
        control_input: Optional[Array] = None,
        highway_nudge: Optional[Array] = None,
        memory_prior: Optional[Tuple[Array, float]] = None,
        dh_probe: Optional[Array] = None,
        td_precision: Optional[Array] = None,
        attention_gain: Optional[Array] = None,
        stop_grad_posterior_skip: bool = False,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[Array, Array, Array, Array, Array, Array, Optional[Tuple[Array, ...]]]:
        """Run Memory cell + Posterior fill-in + optional highway/memory-prior + Decoder + optional PrecisionHead.

        Returns:
            `(memory_output, mem_next, posterior, decoder_output, mem_aux_loss, log_prec, trace_info)`.
        """
        k_mem, k_post, k_dec = jr.split(key, 3) if key is not None else (None, None, None)
        if getattr(self.memory, "handles_dh_probe", False):
            mem_out, mem_next, mem_aux_loss, trace_info = self.memory.call_with_aux(
                encoded,
                mem_prev,
                control_input=control_input,
                dh_probe=dh_probe,
                key=k_mem,
                inference=inference,
            )
        else:
            mem_out, mem_next, mem_aux_loss, trace_info = self.memory.call_with_aux(
                encoded,
                mem_prev,
                control_input=control_input,
                key=k_mem,
                inference=inference,
            )
            # Optional zero-valued probe injected into `mem_next -> delta` for exact single-pass
            # e-prop eligibility gradient extraction (zero runtime effect when `dh_probe is None`).
            if dh_probe is not None and hasattr(self.memory, "w_out"):
                from .memory import _channel_linear
                mem_out = mem_out + _channel_linear(self.memory.w_out, None, dh_probe)

        skip_in = jax.lax.stop_gradient(mem_out) if stop_grad_posterior_skip else mem_out
        posterior = call_merge(
            self.posterior_merge,
            skip_in,
            td_in,
            precision=td_precision,
            attention=attention_gain,
            key=k_post,
            inference=inference,
        )

        if highway_nudge is not None:
            posterior = posterior + highway_nudge

        if memory_prior is not None:
            z_mem, blend = memory_prior
            post_rms = jnp.sqrt(jnp.mean(posterior * posterior) + jnp.asarray(1e-6, dtype=posterior.dtype))
            mem_rms = jnp.sqrt(jnp.mean(z_mem * z_mem) + jnp.asarray(1e-6, dtype=posterior.dtype))
            z_mem_safe = z_mem * jnp.minimum(jnp.asarray(1.0, dtype=posterior.dtype), post_rms / mem_rms)
            posterior = (1.0 - blend) * posterior + blend * z_mem_safe

        decoded = self.decoder(posterior, key=k_dec, inference=inference, batch_axis_name=batch_axis_name)
        if self.precision_head is not None:
            if isinstance(self.precision_head, SpatialPrecisionHead):
                _, log_prec = self.precision_head(posterior)
            else:
                _, log_prec = self.precision_head(_spatial_mean(posterior))
        else:
            log_prec = jnp.asarray(0.0, dtype=decoded.dtype)

        return mem_out, mem_next, posterior, decoded, mem_aux_loss, log_prec, trace_info


def build_levels(config: PbnConfig, key: PRNGKeyArray) -> Tuple[PbnLevel, ...]:
    """Build all levels of `config` in bottom-to-top order with name-derived keys."""
    levels = []
    for spec in config.level_specs:
        try:
            levels.append(PbnLevel(config, spec, key=level_key(key, spec.name)))
        except (ValueError, KeyError) as e:
            msg = str(e)
            if f"level {spec.name!r}" not in msg:
                msg = f"level {spec.name!r}: {msg}"
            raise type(e)(msg) from e
    return tuple(levels)
