"""pbn/level.py

`PbnLevel`: a single modular hierarchical autoencoder level (the dashed box in
Figure 1 of Gütlin, Auksztulewicz, & Doerig, 2026).

Each level owns five pluggable components built from their respective registries:
  1. `prior_merge`     : combines bottom-up input $z_l^{(t)}$ with previous prior $\\hat{z}_l^{(t-1)}$.
  2. `encoder`         : compresses $z_l \\to z_{l+1}$.
  3. `memory`          : recurrent memory cell in the posterior skip pathway.
  4. `posterior_merge` : combines memory output $c_l^{(t)}$ with top-down signal $\\hat{z}_{l+1}^{(t)}$.
  5. `decoder`         : expands posterior $q_l^{(t)} \\to \\hat{z}_l^{(t)}$ predicting $z_l^{(t+1)}$.
"""

import zlib
from typing import Optional, Tuple

import equinox as eqx
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .blocks import BlockBase, build_decoder, build_encoder
from .config import PbnConfig, PbnLevelSpec
from .memory import MemoryCellBase, build_memory
from .merge import MergeBase, build_merge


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
    name: str = eqx.field(static=True)

    def __init__(self, config: PbnConfig, spec: PbnLevelSpec, *, key: PRNGKeyArray):
        k_pm, k_enc, k_mem, k_post, k_dec = jr.split(key, 5)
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
        self.memory = build_memory(
            config.get(spec, "memory_kind"),
            spec.out_shape,
            key=k_mem,
            options=spec.opts_dict("memory_options"),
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

    def encode_step(
        self,
        bu_in: Array,
        prior: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[Array, Array]:
        """Run Prior fill-in + Encoder. Returns `(prior_merged, encoder_output)`."""
        k_pm, k_enc = jr.split(key, 2) if key is not None else (None, None)
        merged = self.prior_merge(bu_in, prior, key=k_pm, inference=inference)
        encoded = self.encoder(merged, key=k_enc, inference=inference, batch_axis_name=batch_axis_name)
        return merged, encoded

    def decode_step(
        self,
        encoded: Array,
        mem_prev: Array,
        td_in: Array,
        *,
        stop_grad_posterior_skip: bool = False,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[Array, Array, Array, Array]:
        """Run Memory cell + Posterior fill-in + Decoder.

        Returns `(memory_output, mem_next, posterior, decoder_output)`.
        """
        import jax

        k_mem, k_post, k_dec = jr.split(key, 3) if key is not None else (None, None, None)
        mem_out, mem_next = self.memory(encoded, mem_prev, key=k_mem, inference=inference)
        skip_in = jax.lax.stop_gradient(mem_out) if stop_grad_posterior_skip else mem_out
        posterior = self.posterior_merge(skip_in, td_in, key=k_post, inference=inference)
        decoded = self.decoder(posterior, key=k_dec, inference=inference, batch_axis_name=batch_axis_name)
        return mem_out, mem_next, posterior, decoded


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
