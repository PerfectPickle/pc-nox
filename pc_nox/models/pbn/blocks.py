"""pbn/blocks.py

Extensible Encoder and Decoder building blocks for Predictive Brain Networks.

Every encoder and decoder implements `BlockBase`:
    `block(x, *, key=None, inference=False, batch_axis_name=None) -> y`
mapping `in_shape -> out_shape` on unbatched inputs (batched callers `vmap`
over the batch axis with `axis_name="batch"`).

Built-in encoders (`ENCODER_REGISTRY`, `@register_encoder`):
  * `"linear"`      : Single linear projection (+ optional norm/act/dropout).
  * `"mlp"` / `"fc"`: Multi-layer dense stack with norm, activation, and MC
                      dropout (flattens spatial inputs automatically).
  * `"conv_res"`    : Vision PBN ConvNeXt-like convolutional stage (Gütlin et
                      al., 2026, Methods p. 16): projection/downsampling conv +
                      `num_blocks` residual depthwise/standard conv blocks with
                      norm & MC dropout, plus automatic Global Average Pooling
                      + dense head when `out_shape` is 1-D.
  * `"conv_simple"` : Lightweight strided Conv2d encoder (+ optional GAP).

Built-in decoders (`DECODER_REGISTRY`, `@register_decoder`):
  * `"linear"`        : Single linear projection (supports 1-D or 3-D shapes).
  * `"mlp"` / `"fc"`  : Multi-layer dense decoder (reshapes to spatial if needed).
  * `"conv_transpose"`: Vision PBN mirrored decoder (dense + spatial reshape
                        for 1-D -> 3-D, `ConvTranspose2d` upsampling + optional
                        refinement conv blocks with norm & MC dropout).
  * `"conv_upsample"` : Resize + Conv2d decoder supporting arbitrary `(H, W)`.

Register custom encoders/decoders via `@register_encoder("name")` and
`@register_decoder("name")`.
"""

from dataclasses import dataclass
from math import prod
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from pc_nox.core.activations import ACT_FN_REGISTRY
from .norm import NormBase, build_norm


def _apply_dropout(
    x: Array,
    rate: float,
    key: Optional[PRNGKeyArray],
    inference: bool,
) -> Array:
    """Inverted Monte Carlo dropout; active iff `rate > 0 and not inference and key is not None`."""
    if rate <= 0.0 or inference or key is None:
        return x
    keep_prob = 1.0 - rate
    mask = jr.bernoulli(key, keep_prob, shape=x.shape)
    return jnp.where(mask, x / keep_prob, jnp.asarray(0.0, dtype=x.dtype))


def _resolve_act_fn(name: str) -> Callable:
    try:
        return ACT_FN_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"act_fn={name!r} not in ACT_FN_REGISTRY; available: {sorted(ACT_FN_REGISTRY)}"
        ) from None


class BlockBase(eqx.Module):
    """Base interface for all PBN encoders and decoders."""

    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Array:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Linear & MLP blocks (usable as either encoder or decoder)
# --------------------------------------------------------------------------- #

class LinearBlock(BlockBase):
    """Single linear projection mapping any `in_shape` to any `out_shape`."""

    linear: eqx.nn.Linear
    norm: NormBase
    act_fn: Callable = eqx.field(static=True)
    out_shape: Tuple[int, ...] = eqx.field(static=True)
    dropout_rate: float = eqx.field(static=True)
    apply_act: bool = eqx.field(static=True)

    def __init__(
        self,
        in_shape: Tuple[int, ...],
        out_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        act_fn: Callable,
        norm_name: str = "none",
        dropout_rate: float = 0.0,
        apply_act: bool = False,
        use_bias: bool = True,
    ):
        self.linear = eqx.nn.Linear(prod(in_shape), prod(out_shape), use_bias=use_bias, key=key)
        self.norm = build_norm(norm_name, out_shape) if apply_act else build_norm("none", out_shape)
        self.act_fn = act_fn
        self.out_shape = out_shape
        self.dropout_rate = float(dropout_rate)
        self.apply_act = bool(apply_act)

    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Array:
        y = self.linear(jnp.reshape(x, (-1,)))
        y = jnp.reshape(y, self.out_shape)
        if self.apply_act:
            y = self.norm(y, batch_axis_name=batch_axis_name)
            y = self.act_fn(y)
            y = _apply_dropout(y, self.dropout_rate, key, inference)
        return y


class MlpBlock(BlockBase):
    """Multi-layer dense block with norm, activation, and Monte Carlo dropout.

    When `final_act=True` (default for encoders), the final layer also applies
    norm + activation + dropout; when `final_act=False` (default for decoders),
    the final layer is a pure linear projection so predictions are unbounded.
    """

    layers: Tuple[eqx.nn.Linear, ...]
    norms: Tuple[NormBase, ...]
    act_fn: Callable = eqx.field(static=True)
    out_shape: Tuple[int, ...] = eqx.field(static=True)
    dropout_rate: float = eqx.field(static=True)
    final_act: bool = eqx.field(static=True)
    residual: bool = eqx.field(static=True)

    def __init__(
        self,
        in_shape: Tuple[int, ...],
        out_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        act_fn: Callable,
        norm_name: str = "batch",
        dropout_rate: float = 0.1,
        hidden_dims: Sequence[int] = (),
        final_act: bool = True,
        residual: bool = False,
    ):
        dims = [prod(in_shape), *[int(d) for d in hidden_dims], prod(out_shape)]
        keys = jr.split(key, len(dims) - 1)
        layers: List[eqx.nn.Linear] = []
        norms: List[NormBase] = []
        for idx, (d_in, d_out, k) in enumerate(zip(dims[:-1], dims[1:], keys)):
            layers.append(eqx.nn.Linear(d_in, d_out, key=k))
            is_last = idx == (len(dims) - 2)
            norms.append(build_norm(norm_name, (d_out,)) if (not is_last or final_act) else build_norm("none", (d_out,)))
        self.layers = tuple(layers)
        self.norms = tuple(norms)
        self.act_fn = act_fn
        self.out_shape = out_shape
        self.dropout_rate = float(dropout_rate)
        self.final_act = bool(final_act)
        self.residual = bool(residual)

    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Array:
        h = jnp.reshape(x, (-1,))
        n_layers = len(self.layers)
        keys = jr.split(key, n_layers) if key is not None else (None,) * n_layers
        for i, (layer, norm, k) in enumerate(zip(self.layers, self.norms, keys)):
            is_last = i == (n_layers - 1)
            prev = h
            h = layer(h)
            if not is_last or self.final_act:
                h = norm(h, batch_axis_name=batch_axis_name)
                h = self.act_fn(h)
                h = _apply_dropout(h, self.dropout_rate, k, inference)
            if self.residual and prev.shape == h.shape and (not is_last or self.final_act):
                h = h + prev
        return jnp.reshape(h, self.out_shape)


# --------------------------------------------------------------------------- #
# Convolutional residual block & Vision PBN encoders / decoders
# --------------------------------------------------------------------------- #

class ResidualConvBlock(eqx.Module):
    """ConvNeXt-inspired residual convolutional block with standard MC dropout.

    Supports both depthwise-separable inverted bottlenecks (ConvNeXt style) and
    classic 2-conv residual blocks (`depthwise=False`), using configurable norm
    (BatchNorm by default per Vision PBN) and standard dropout (rate 0.1) so
    Monte Carlo dropout uncertainty works cleanly across every residual block.
    """

    conv1: eqx.nn.Conv2d
    norm1: NormBase
    conv2: eqx.nn.Conv2d
    conv3: Optional[eqx.nn.Conv2d]
    norm2: NormBase
    act_fn: Callable = eqx.field(static=True)
    dropout_rate: float = eqx.field(static=True)
    depthwise: bool = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        *,
        key: PRNGKeyArray,
        act_fn: Callable,
        norm_name: str = "batch",
        dropout_rate: float = 0.1,
        kernel_size: int = 3,
        expansion: int = 2,
        depthwise: bool = True,
    ):
        pad = kernel_size // 2
        if depthwise:
            k1, k2, k3 = jr.split(key, 3)
            mid_c = max(channels, int(channels * expansion))
            self.conv1 = eqx.nn.Conv2d(
                channels, channels, kernel_size=kernel_size, padding=pad, groups=channels, key=k1
            )
            self.norm1 = build_norm(norm_name, (channels,))
            self.conv2 = eqx.nn.Conv2d(channels, mid_c, kernel_size=1, key=k2)
            self.conv3 = eqx.nn.Conv2d(mid_c, channels, kernel_size=1, key=k3)
            self.norm2 = build_norm("none", (channels,))
        else:
            k1, k2 = jr.split(key, 2)
            self.conv1 = eqx.nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad, key=k1)
            self.norm1 = build_norm(norm_name, (channels,))
            self.conv2 = eqx.nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad, key=k2)
            self.conv3 = None
            self.norm2 = build_norm(norm_name, (channels,))
        self.act_fn = act_fn
        self.dropout_rate = float(dropout_rate)
        self.depthwise = bool(depthwise)

    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Array:
        k1, k2 = jr.split(key, 2) if key is not None else (None, None)
        if self.depthwise:
            # Pre-norm depthwise inverted bottleneck keeps the residual stream unconstrained
            # in R^C (critical for isotropic Gaussian SIGReg; LeWorldModel p. 5).
            h = self.norm1(x, batch_axis_name=batch_axis_name)
            h = self.conv1(h)
            h = self.conv2(h)
            h = self.act_fn(h)
            h = _apply_dropout(h, self.dropout_rate, k1, inference)
            h = self.conv3(h)
            h = _apply_dropout(h, self.dropout_rate, k2, inference)
        else:
            h = self.norm1(x, batch_axis_name=batch_axis_name)
            h = self.act_fn(h)
            h = self.conv1(h)
            h = _apply_dropout(h, self.dropout_rate, k1, inference)
            h = self.norm2(h, batch_axis_name=batch_axis_name)
            h = self.act_fn(h)
            h = self.conv2(h)
            h = _apply_dropout(h, self.dropout_rate, k2, inference)
        return x + h


class ConvResEncoder(BlockBase):
    """Vision PBN convolutional stage encoder (Gütlin et al., 2026, p. 16).

    Maps a 3-D spatial input ``(C_in, H_in, W_in)`` either to:
      * a 3-D spatial feature map ``(C_out, H_out, W_out)`` via a projection /
        downsampling conv followed by ``num_blocks`` residual conv blocks, OR
      * a 1-D vector ``(D_out,)`` via projection conv + ``num_blocks`` residual
        conv blocks + Global Average Pooling + optional FC head (matching
        Figure 6 Level 3 ``Conv. + GAP``).
    """

    stem_conv: eqx.nn.Conv2d
    stem_norm: NormBase
    blocks: Tuple[ResidualConvBlock, ...]
    head: Optional[MlpBlock]
    act_fn: Callable = eqx.field(static=True)
    out_shape: Tuple[int, ...] = eqx.field(static=True)
    target_hw: Optional[Tuple[int, int]] = eqx.field(static=True)
    use_gap: bool = eqx.field(static=True)

    def __init__(
        self,
        in_shape: Tuple[int, ...],
        out_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        act_fn: Callable,
        norm_name: str = "batch",
        dropout_rate: float = 0.1,
        num_blocks: int = 3,
        kernel_size: int = 3,
        expansion: int = 2,
        depthwise: bool = True,
        conv_channels: Optional[int] = None,
        downsample_stride: Optional[int] = None,
        fc_hidden_dims: Sequence[int] = (),
    ):
        if len(in_shape) != 3:
            raise ValueError(f"ConvResEncoder requires 3-D (C, H, W) in_shape, got {in_shape}")
        c_in, h_in, w_in = in_shape
        use_gap = len(out_shape) == 1
        if not use_gap and len(out_shape) != 3:
            raise ValueError(f"ConvResEncoder out_shape must be 1-D or 3-D, got {out_shape}")

        if use_gap:
            c_mid = int(conv_channels) if conv_channels is not None else int(out_shape[0])
            s = int(downsample_stride) if downsample_stride is not None else (2 if min(h_in, w_in) >= 4 else 1)
            sh, sw = s, s
            kh, kw = (s, s) if s > 1 else (3, 3)
            pad_h = 0 if s > 1 else 1
            pad_w = 0 if s > 1 else 1
            target_hw = None
        else:
            c_mid, h_out, w_out = out_shape
            if h_in == h_out and w_in == w_out:
                sh, sw, kh, kw, pad_h, pad_w = 1, 1, 1, 1, 0, 0
                target_hw = None
            elif h_in >= h_out and w_in >= w_out and (h_in % h_out == 0) and (w_in % w_out == 0):
                sh, sw = h_in // h_out, w_in // w_out
                kh, kw = sh, sw
                pad_h, pad_w = 0, 0
                target_hw = None
            else:
                sh = max(1, h_in // max(h_out, 1))
                sw = max(1, w_in // max(w_out, 1))
                kh, kw = max(3, sh), max(3, sw)
                pad_h, pad_w = kh // 2, kw // 2
                target_hw = (h_out, w_out)

        k_stem, k_blocks, k_head = jr.split(key, 3)
        self.stem_conv = eqx.nn.Conv2d(
            c_in, c_mid, kernel_size=(kh, kw), stride=(sh, sw), padding=(pad_h, pad_w), key=k_stem
        )
        self.stem_norm = build_norm(norm_name, (c_mid,)) if int(num_blocks) == 0 else build_norm("none", (c_mid,))

        block_keys = jr.split(k_blocks, max(1, int(num_blocks)))
        self.blocks = tuple(
            ResidualConvBlock(
                c_mid,
                key=bk,
                act_fn=act_fn,
                norm_name=norm_name,
                dropout_rate=dropout_rate,
                kernel_size=kernel_size,
                expansion=expansion,
                depthwise=depthwise,
            )
            for bk in block_keys[: int(num_blocks)]
        )

        if use_gap:
            if c_mid == out_shape[0] and not fc_hidden_dims:
                self.head = None
            else:
                self.head = MlpBlock(
                    (c_mid,),
                    out_shape,
                    key=k_head,
                    act_fn=act_fn,
                    norm_name=norm_name,
                    dropout_rate=dropout_rate,
                    hidden_dims=fc_hidden_dims,
                    final_act=False,
                )
        else:
            self.head = None

        self.act_fn = act_fn
        self.out_shape = out_shape
        self.target_hw = target_hw
        self.use_gap = use_gap

    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Array:
        h = self.stem_conv(x)
        if self.target_hw is not None and h.shape[1:] != self.target_hw:
            h = jax.image.resize(h, (h.shape[0], *self.target_hw), method="bilinear")
        if len(self.blocks) == 0:
            h = self.stem_norm(h, batch_axis_name=batch_axis_name)
            h = self.act_fn(h)

        n_steps = len(self.blocks) + (1 if self.head is not None else 0)
        keys = jr.split(key, max(1, n_steps)) if key is not None else (None,) * max(1, n_steps)
        for i, block in enumerate(self.blocks):
            h = block(h, key=keys[i], inference=inference, batch_axis_name=batch_axis_name)

        if self.use_gap:
            h = jnp.mean(h, axis=(1, 2))
            if self.head is not None:
                h = self.head(h, key=keys[len(self.blocks)], inference=inference, batch_axis_name=batch_axis_name)
        return h


class ConvSimpleEncoder(BlockBase):
    """Lightweight strided Conv2d encoder (+ optional GAP for 1-D outputs)."""

    conv: eqx.nn.Conv2d
    norm: NormBase
    proj: Optional[eqx.nn.Linear]
    act_fn: Callable = eqx.field(static=True)
    dropout_rate: float = eqx.field(static=True)
    target_hw: Optional[Tuple[int, int]] = eqx.field(static=True)
    use_gap: bool = eqx.field(static=True)

    def __init__(
        self,
        in_shape: Tuple[int, ...],
        out_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        act_fn: Callable,
        norm_name: str = "batch",
        dropout_rate: float = 0.1,
        kernel_size: int = 3,
    ):
        if len(in_shape) != 3:
            raise ValueError(f"ConvSimpleEncoder requires 3-D (C, H, W) in_shape, got {in_shape}")
        c_in, h_in, w_in = in_shape
        use_gap = len(out_shape) == 1
        k_conv, k_proj = jr.split(key, 2)
        if use_gap:
            c_mid = out_shape[0]
            s = 2 if min(h_in, w_in) >= 4 else 1
            self.conv = eqx.nn.Conv2d(
                c_in, c_mid, kernel_size=kernel_size, stride=s, padding=kernel_size // 2, key=k_conv
            )
            self.norm = build_norm(norm_name, (c_mid,))
            self.proj = None
            self.target_hw = None
        else:
            if len(out_shape) != 3:
                raise ValueError(f"ConvSimpleEncoder out_shape must be 1-D or 3-D, got {out_shape}")
            c_out, h_out, w_out = out_shape
            if h_in >= h_out and w_in >= w_out and (h_in % h_out == 0) and (w_in % w_out == 0):
                sh, sw = h_in // h_out, w_in // w_out
                kh, kw = (sh, sw) if (sh > 1 or sw > 1) else (kernel_size, kernel_size)
                pad_h = 0 if (sh > 1 or sw > 1) else kernel_size // 2
                pad_w = 0 if (sh > 1 or sw > 1) else kernel_size // 2
                target_hw = None
            else:
                sh = max(1, h_in // max(h_out, 1))
                sw = max(1, w_in // max(w_out, 1))
                kh, kw = kernel_size, kernel_size
                pad_h, pad_w = kernel_size // 2, kernel_size // 2
                target_hw = (h_out, w_out)
            self.conv = eqx.nn.Conv2d(
                c_in, c_out, kernel_size=(kh, kw), stride=(sh, sw), padding=(pad_h, pad_w), key=k_conv
            )
            self.norm = build_norm(norm_name, (c_out,))
            self.proj = None
            self.target_hw = target_hw
        self.act_fn = act_fn
        self.dropout_rate = float(dropout_rate)
        self.use_gap = use_gap

    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Array:
        h = self.conv(x)
        if self.target_hw is not None and h.shape[1:] != self.target_hw:
            h = jax.image.resize(h, (h.shape[0], *self.target_hw), method="bilinear")
        h = self.norm(h, batch_axis_name=batch_axis_name)
        h = self.act_fn(h)
        h = _apply_dropout(h, self.dropout_rate, key, inference)
        if self.use_gap:
            h = jnp.mean(h, axis=(1, 2))
        return h


class ConvTransposeDecoder(BlockBase):
    """Vision PBN mirrored convolutional decoder (Gütlin et al., 2026, p. 16).

    Supports both:
      * 1-D vector -> 3-D spatial ``(D_in,) -> (C_out, H_out, W_out)`` via a
        dense projection + spatial reshape + transposed convolution / refinement
        (matching Figure 6 Level 3 ``FC + Conv.``), and
      * 3-D spatial -> 3-D spatial ``(C_in, H_in, W_in) -> (C_out, H_out, W_out)``
        via exact ``ConvTranspose2d`` upsampling + optional refinement conv.
    """

    fc_proj: Optional[eqx.nn.Linear]
    fc_norm: Optional[NormBase]
    up_conv: eqx.nn.ConvTranspose2d
    up_norm: NormBase
    refine_conv: Optional[eqx.nn.Conv2d]
    act_fn: Callable = eqx.field(static=True)
    dropout_rate: float = eqx.field(static=True)
    start_shape: Optional[Tuple[int, int, int]] = eqx.field(static=True)
    target_hw: Optional[Tuple[int, int]] = eqx.field(static=True)
    final_act: bool = eqx.field(static=True)

    def __init__(
        self,
        in_shape: Tuple[int, ...],
        out_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        act_fn: Callable,
        norm_name: str = "batch",
        dropout_rate: float = 0.1,
        use_refine_conv: bool = True,
        final_act: bool = False,
        start_hw: Optional[Tuple[int, int]] = None,
        mid_channels: Optional[int] = None,
    ):
        if len(out_shape) != 3:
            raise ValueError(f"ConvTransposeDecoder requires 3-D (C, H, W) out_shape, got {out_shape}")
        c_out, h_out, w_out = out_shape
        k_fc, k_up, k_ref = jr.split(key, 3)

        if len(in_shape) == 1:
            d_in = in_shape[0]
            if start_hw is not None:
                h0, w0 = int(start_hw[0]), int(start_hw[1])
            else:
                h0 = h_out // 4 if (h_out >= 8 and h_out % 4 == 0) else (h_out // 2 if (h_out >= 4 and h_out % 2 == 0) else h_out)
                w0 = w_out // 4 if (w_out >= 8 and w_out % 4 == 0) else (w_out // 2 if (w_out >= 4 and w_out % 2 == 0) else w_out)
            c_start = int(mid_channels) if mid_channels is not None else min(d_in, max(c_out, 32))
            self.fc_proj = eqx.nn.Linear(d_in, c_start * h0 * w0, key=k_fc)
            self.fc_norm = build_norm(norm_name, (c_start,))
            self.start_shape = (c_start, h0, w0)
            c_in_sp, h_in, w_in = c_start, h0, w0
        elif len(in_shape) == 3:
            self.fc_proj = None
            self.fc_norm = None
            self.start_shape = None
            c_in_sp, h_in, w_in = in_shape
        else:
            raise ValueError(f"ConvTransposeDecoder in_shape must be 1-D or 3-D, got {in_shape}")

        c_up_out = c_out if not use_refine_conv else max(c_out, min(c_in_sp, c_out * 2))

        if h_out == h_in and w_out == w_in:
            sh, sw, kh, kw, pad_h, pad_w = 1, 1, 3, 3, 1, 1
            target_hw = None
        elif h_out >= h_in and w_out >= w_in and (h_out % h_in == 0) and (w_out % w_in == 0):
            sh, sw = h_out // h_in, w_out // w_in
            kh, kw = sh, sw
            pad_h, pad_w = 0, 0
            target_hw = None
        else:
            sh = max(1, h_out // max(h_in, 1))
            sw = max(1, w_out // max(w_in, 1))
            kh, kw = max(2, sh), max(2, sw)
            pad_h, pad_w = 0, 0
            target_hw = (h_out, w_out)

        self.up_conv = eqx.nn.ConvTranspose2d(
            c_in_sp, c_up_out, kernel_size=(kh, kw), stride=(sh, sw), padding=(pad_h, pad_w), key=k_up
        )
        if use_refine_conv:
            self.up_norm = build_norm(norm_name, (c_up_out,))
            self.refine_conv = eqx.nn.Conv2d(c_up_out, c_out, kernel_size=3, padding=1, key=k_ref)
        else:
            self.up_norm = build_norm(norm_name, (c_out,)) if final_act else build_norm("none", (c_out,))
            self.refine_conv = None

        self.act_fn = act_fn
        self.dropout_rate = float(dropout_rate)
        self.target_hw = target_hw
        self.final_act = bool(final_act)

    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Array:
        k1, k2 = jr.split(key, 2) if key is not None else (None, None)
        h = x
        if self.fc_proj is not None:
            h = self.fc_proj(h)
            h = jnp.reshape(h, self.start_shape)
            h = self.fc_norm(h, batch_axis_name=batch_axis_name)
            h = self.act_fn(h)
            h = _apply_dropout(h, self.dropout_rate, k1, inference)

        h = self.up_conv(h)
        if self.target_hw is not None and h.shape[1:] != self.target_hw:
            h = jax.image.resize(h, (h.shape[0], *self.target_hw), method="bilinear")

        if self.refine_conv is not None:
            h = self.up_norm(h, batch_axis_name=batch_axis_name)
            h = self.act_fn(h)
            h = _apply_dropout(h, self.dropout_rate, k2, inference)
            h = self.refine_conv(h)
        elif self.final_act:
            h = self.up_norm(h, batch_axis_name=batch_axis_name)
            h = self.act_fn(h)
            h = _apply_dropout(h, self.dropout_rate, k2, inference)
        return h


class ConvUpsampleDecoder(BlockBase):
    """Resize + Conv2d decoder supporting arbitrary spatial output sizes without checkerboard artifacts."""

    fc_proj: Optional[eqx.nn.Linear]
    conv1: eqx.nn.Conv2d
    norm1: NormBase
    conv2: eqx.nn.Conv2d
    act_fn: Callable = eqx.field(static=True)
    dropout_rate: float = eqx.field(static=True)
    start_shape: Optional[Tuple[int, int, int]] = eqx.field(static=True)
    out_hw: Tuple[int, int] = eqx.field(static=True)
    resize_method: str = eqx.field(static=True)

    def __init__(
        self,
        in_shape: Tuple[int, ...],
        out_shape: Tuple[int, ...],
        *,
        key: PRNGKeyArray,
        act_fn: Callable,
        norm_name: str = "batch",
        dropout_rate: float = 0.1,
        resize_method: str = "bilinear",
        start_hw: Optional[Tuple[int, int]] = None,
    ):
        if len(out_shape) != 3:
            raise ValueError(f"ConvUpsampleDecoder requires 3-D (C, H, W) out_shape, got {out_shape}")
        c_out, h_out, w_out = out_shape
        k_fc, k1, k2 = jr.split(key, 3)

        if len(in_shape) == 1:
            d_in = in_shape[0]
            h0, w0 = start_hw if start_hw is not None else (min(4, h_out), min(4, w_out))
            c_in_sp = min(d_in, max(c_out, 32))
            self.fc_proj = eqx.nn.Linear(d_in, c_in_sp * h0 * w0, key=k_fc)
            self.start_shape = (c_in_sp, h0, w0)
        elif len(in_shape) == 3:
            self.fc_proj = None
            self.start_shape = None
            c_in_sp = in_shape[0]
        else:
            raise ValueError(f"ConvUpsampleDecoder in_shape must be 1-D or 3-D, got {in_shape}")

        c_mid = max(c_out, min(c_in_sp, c_out * 2))
        self.conv1 = eqx.nn.Conv2d(c_in_sp, c_mid, kernel_size=3, padding=1, key=k1)
        self.norm1 = build_norm(norm_name, (c_mid,))
        self.conv2 = eqx.nn.Conv2d(c_mid, c_out, kernel_size=3, padding=1, key=k2)
        self.act_fn = act_fn
        self.dropout_rate = float(dropout_rate)
        self.out_hw = (h_out, w_out)
        self.resize_method = str(resize_method)

    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Array:
        h = x
        if self.fc_proj is not None:
            h = jnp.reshape(self.fc_proj(h), self.start_shape)
        if h.shape[1:] != self.out_hw:
            h = jax.image.resize(h, (h.shape[0], *self.out_hw), method=self.resize_method)
        h = self.conv1(h)
        h = self.norm1(h, batch_axis_name=batch_axis_name)
        h = self.act_fn(h)
        h = _apply_dropout(h, self.dropout_rate, key, inference)
        return self.conv2(h)


# --------------------------------------------------------------------------- #
# Registries
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class BlockBuildContext:
    """Context passed to registered encoder and decoder builders."""

    in_shape: Tuple[int, ...]
    out_shape: Tuple[int, ...]
    act_fn: Callable
    norm_name: str
    dropout_rate: float
    options: Mapping[str, Any]
    key: PRNGKeyArray


BlockBuilder = Callable[[BlockBuildContext], BlockBase]

ENCODER_REGISTRY: Dict[str, BlockBuilder] = {}
DECODER_REGISTRY: Dict[str, BlockBuilder] = {}


def register_encoder(name: str):
    """Decorator registering an encoder builder `(BlockBuildContext) -> BlockBase`."""
    def decorator(fn: BlockBuilder) -> BlockBuilder:
        if name in ENCODER_REGISTRY:
            raise ValueError(f"encoder {name!r} already registered")
        ENCODER_REGISTRY[name] = fn
        return fn
    return decorator


def register_decoder(name: str):
    """Decorator registering a decoder builder `(BlockBuildContext) -> BlockBase`."""
    def decorator(fn: BlockBuilder) -> BlockBuilder:
        if name in DECODER_REGISTRY:
            raise ValueError(f"decoder {name!r} already registered")
        DECODER_REGISTRY[name] = fn
        return fn
    return decorator


# --- Built-in encoders ---

@register_encoder("linear")
def _build_linear_enc(ctx: BlockBuildContext) -> BlockBase:
    return LinearBlock(
        ctx.in_shape,
        ctx.out_shape,
        key=ctx.key,
        act_fn=ctx.act_fn,
        norm_name=ctx.norm_name,
        dropout_rate=ctx.dropout_rate,
        apply_act=bool(ctx.options.get("apply_act", False)),
        use_bias=bool(ctx.options.get("use_bias", True)),
    )


@register_encoder("mlp")
def _build_mlp_enc(ctx: BlockBuildContext) -> BlockBase:
    # Default to an unconstrained linear output projection (`final_act=False`) when
    # hidden_dims is provided so embeddings can match N(0, I) under SIGReg without
    # terminal LayerNorm/RMSNorm hypersphere projection or GELU lower-bound clipping.
    hidden_dims = ctx.options.get("hidden_dims", ())
    default_final_act = False if len(hidden_dims) > 0 else False
    return MlpBlock(
        ctx.in_shape,
        ctx.out_shape,
        key=ctx.key,
        act_fn=ctx.act_fn,
        norm_name=ctx.norm_name,
        dropout_rate=ctx.dropout_rate,
        hidden_dims=hidden_dims,
        final_act=bool(ctx.options.get("final_act", default_final_act)),
        residual=bool(ctx.options.get("residual", False)),
    )


@register_encoder("fc")
def _build_fc_enc(ctx: BlockBuildContext) -> BlockBase:
    return _build_mlp_enc(ctx)


@register_encoder("conv_res")
def _build_conv_res_enc(ctx: BlockBuildContext) -> BlockBase:
    return ConvResEncoder(
        ctx.in_shape,
        ctx.out_shape,
        key=ctx.key,
        act_fn=ctx.act_fn,
        norm_name=ctx.norm_name,
        dropout_rate=ctx.dropout_rate,
        num_blocks=int(ctx.options.get("num_blocks", 3)),
        kernel_size=int(ctx.options.get("kernel_size", 3)),
        expansion=int(ctx.options.get("expansion", 2)),
        depthwise=bool(ctx.options.get("depthwise", True)),
        conv_channels=ctx.options.get("conv_channels", None),
        downsample_stride=ctx.options.get("downsample_stride", None),
        fc_hidden_dims=ctx.options.get("fc_hidden_dims", ()),
    )


@register_encoder("conv_simple")
def _build_conv_simple_enc(ctx: BlockBuildContext) -> BlockBase:
    return ConvSimpleEncoder(
        ctx.in_shape,
        ctx.out_shape,
        key=ctx.key,
        act_fn=ctx.act_fn,
        norm_name=ctx.norm_name,
        dropout_rate=ctx.dropout_rate,
        kernel_size=int(ctx.options.get("kernel_size", 3)),
    )


# --- Built-in decoders ---

@register_decoder("linear")
def _build_linear_dec(ctx: BlockBuildContext) -> BlockBase:
    return LinearBlock(
        ctx.in_shape,
        ctx.out_shape,
        key=ctx.key,
        act_fn=ctx.act_fn,
        norm_name=ctx.norm_name,
        dropout_rate=ctx.dropout_rate,
        apply_act=bool(ctx.options.get("apply_act", False)),
        use_bias=bool(ctx.options.get("use_bias", True)),
    )


@register_decoder("mlp")
def _build_mlp_dec(ctx: BlockBuildContext) -> BlockBase:
    return MlpBlock(
        ctx.in_shape,
        ctx.out_shape,
        key=ctx.key,
        act_fn=ctx.act_fn,
        norm_name=ctx.norm_name,
        dropout_rate=ctx.dropout_rate,
        hidden_dims=ctx.options.get("hidden_dims", ()),
        final_act=bool(ctx.options.get("final_act", False)),
        residual=bool(ctx.options.get("residual", False)),
    )


@register_decoder("fc")
def _build_fc_dec(ctx: BlockBuildContext) -> BlockBase:
    return _build_mlp_dec(ctx)


@register_decoder("conv_transpose")
def _build_conv_transpose_dec(ctx: BlockBuildContext) -> BlockBase:
    return ConvTransposeDecoder(
        ctx.in_shape,
        ctx.out_shape,
        key=ctx.key,
        act_fn=ctx.act_fn,
        norm_name=ctx.norm_name,
        dropout_rate=ctx.dropout_rate,
        use_refine_conv=bool(ctx.options.get("use_refine_conv", True)),
        final_act=bool(ctx.options.get("final_act", False)),
        start_hw=ctx.options.get("start_hw", None),
        mid_channels=ctx.options.get("mid_channels", None),
    )


@register_decoder("conv_upsample")
def _build_conv_upsample_dec(ctx: BlockBuildContext) -> BlockBase:
    return ConvUpsampleDecoder(
        ctx.in_shape,
        ctx.out_shape,
        key=ctx.key,
        act_fn=ctx.act_fn,
        norm_name=ctx.norm_name,
        dropout_rate=ctx.dropout_rate,
        resize_method=str(ctx.options.get("resize_method", "bilinear")),
        start_hw=ctx.options.get("start_hw", None),
    )


def build_encoder(
    kind: str,
    in_shape: Tuple[int, ...],
    out_shape: Tuple[int, ...],
    *,
    act_fn_name: str,
    norm_name: str,
    dropout_rate: float,
    options: Optional[Mapping[str, Any]] = None,
    key: PRNGKeyArray,
) -> BlockBase:
    """Instantiate a registered encoder block."""
    try:
        builder = ENCODER_REGISTRY[kind]
    except KeyError:
        raise KeyError(
            f"unknown encoder kind {kind!r}; registered encoders: {sorted(ENCODER_REGISTRY)}"
        ) from None
    ctx = BlockBuildContext(
        in_shape=in_shape,
        out_shape=out_shape,
        act_fn=_resolve_act_fn(act_fn_name),
        norm_name=norm_name,
        dropout_rate=dropout_rate,
        options=dict(options or {}),
        key=key,
    )
    return builder(ctx)


def build_decoder(
    kind: str,
    in_shape: Tuple[int, ...],
    out_shape: Tuple[int, ...],
    *,
    act_fn_name: str,
    norm_name: str,
    dropout_rate: float,
    options: Optional[Mapping[str, Any]] = None,
    key: PRNGKeyArray,
) -> BlockBase:
    """Instantiate a registered decoder block."""
    try:
        builder = DECODER_REGISTRY[kind]
    except KeyError:
        raise KeyError(
            f"unknown decoder kind {kind!r}; registered decoders: {sorted(DECODER_REGISTRY)}"
        ) from None
    ctx = BlockBuildContext(
        in_shape=in_shape,
        out_shape=out_shape,
        act_fn=_resolve_act_fn(act_fn_name),
        norm_name=norm_name,
        dropout_rate=dropout_rate,
        options=dict(options or {}),
        key=key,
    )
    return builder(ctx)
