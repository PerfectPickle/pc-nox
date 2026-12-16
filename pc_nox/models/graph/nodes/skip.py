"""graph/nodes/skip.py

The receiver-side map for an OUTER skip connection: how a skip source's state is carried onto the
receiving node's own state shape before being added to its prediction.

    pred = act_fn(W @ x + b) + apply_skip(op, skip_state, own_shape)
                                 ^ added AFTER the activation, so the skip bypasses it

The skip source is typically an auxiliary node: a weightless copy of an earlier state that delays the
error signal so it stays in step with the main path. Everything else about the skip (the copy, the
delay) lives in that node. This file only decides how the RECEIVER maps the copy onto its own shape,
which is the identity when the shapes match and something that changes shape when they differ.

This is the "outside the activation" form. The alternative, "inside", needs no code here: list the
source in the node's `parents`, and its state is concatenated into `parents_curr` and projected by the
node's ordinary `op_td` (see `builders.combine`).

Modes (`SKIP_MODES`), selected with `make_skip_op(mode=...)`:

    mode       parameters           changes shape?   notes
    ---------  -------------------  ---------------  ------------------------------------------------
    identity   none                 no               the default when shapes match; keeps the error path clean
    gain       learnable, per unit  no               starts at 1, so it begins as the identity
    linear     learnable            yes              Linear (dense side) or strided 1x1 Conv2d, or a transposed one to grow (conv to conv)
    pad        none                 yes              subsample H, W; zero-pad or truncate channels
    random     none (frozen)        yes              random projection regenerated from a seed each call

"pad" and "random" hold no arrays, so the optimiser, weight decay and checkpoints never touch them.
The random matrix is regenerated from a static integer seed on every call (a constant under jit)
instead of being stored, for that reason.

Shapes are `(D,)` or `(C, H, W)`. Between two `(C, H, W)` shapes the spatial size must change by an integer STRIDE
per axis (`ceil(big / stride) == small`, as a "same"-padded conv gives, so odd sizes work), in ONE direction (the H and W factors may differ). It SHRINKS for a top-down skip, whose source sits earlier
in the network where resolution is higher, and GROWS for a bottom-up skip, whose source (the consumer) sits later and
must be carried back up to the receiving node's finer grid. Shrinking subsamples (or uses a strided 1x1 conv);
growing repeats pixels (or uses a transposed conv whose kernel equals its stride, so output pixels never overlap).
"""
from math import prod
from typing import Optional, Tuple

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .activity_norm import Gain

SKIP_MODES = ("identity", "gain", "linear", "pad", "random")


def _axis_stride(big: int, small: int):
    """The smallest integer stride f >= 1 with ceil(big / f) == small, or None if there is none.

    `ceil(size / f)` is what a "same"-padded conv of stride f, a subsample `x[::f]`, and a stride-f 1x1 conv all give,
    so this is the relation between a finer grid and the coarser one it feeds, for ANY size (14 -> 7 -> 4, 15 -> 8).
    """
    for f in range(1, big + 1):
        if -(-big // f) == small:
            return f
    return None


def _spatial_resample(skip_shape, own_shape):
    """How a skip source's spatial grid maps onto this node's: `(kind, factor_h, factor_w)`.

    kind is "same" (nothing to do), "down" (the source is finer: keep every `factor`-th row and column) or "up"
    (the source is coarser: spread each pixel over `factor` pixels). The relation per axis is `ceil(fine / factor) ==
    coarse`, so odd sizes work: a (64, 7, 7) source feeding a (128, 4, 4) node gives ("down", 2, 2), and the reverse,
    a (128, 4, 4) source feeding a (64, 7, 7) node, gives ("up", 2, 2). The two axes may use different factors, but must
    move in the same direction.

    Both arguments must be `(C, H, W)`; the channel counts are ignored here (channels are handled by the mode).
    Called once, at build time, so a bad shape fails with a clear message instead of inside a traced function.

    Raises:
        ValueError: if H and W do not BOTH shrink or BOTH grow by an integer stride.
    """
    (_, h_in, w_in), (_, h_out, w_out) = skip_shape, own_shape
    if (h_in, w_in) == (h_out, w_out):
        return "same", 1, 1
    if h_in >= h_out and w_in >= w_out:
        fh, fw = _axis_stride(h_in, h_out), _axis_stride(w_in, w_out)
        if fh is not None and fw is not None:
            return "down", fh, fw
    if h_out >= h_in and w_out >= w_in:
        fh, fw = _axis_stride(h_out, h_in), _axis_stride(w_out, w_in)
        if fh is not None and fw is not None:
            return "up", fh, fw
    raise ValueError(f"skip {skip_shape} -> {own_shape}: H and W must BOTH shrink, or BOTH grow, by an integer stride "
                     "(out = ceil(in / stride))")


def _resample(x, kind, fh, fw, out_hw):
    """Apply `_spatial_resample`'s result to a `(C, H, W)` array (no parameters). `out_hw` is the target (H, W)."""
    if kind == "down":
        return x[:, ::fh, ::fw]                                              # ceil(H / fh) rows, as the target expects
    if kind == "up":
        up = jnp.repeat(jnp.repeat(x, fh, axis=1), fw, axis=2)               # nearest neighbour
        return up[:, :out_hw[0], :out_hw[1]]                                 # trim the excess when the target is odd
    return x


def _trim(excess: int):
    """`(padding, output_padding)` for one axis of a transposed conv with kernel = stride that must lose `excess`
    pixels: out = in * f - 2 * padding + output_padding."""
    return (excess // 2, 0) if excess % 2 == 0 else ((excess + 1) // 2, 1)


class PadTruncateSkip(eqx.Module):
    """No parameters. Conv: resample H,W by integer factors, zero-pad or truncate channels (ResNet 'option A').
    Dense or mixed: flatten, zero-pad or truncate, reshape."""
    in_shape: Tuple[int, ...] = eqx.field(static=True)
    own_shape: Tuple[int, ...] = eqx.field(static=True)

    def __call__(self, x):
        if len(self.in_shape) == 3 and len(self.own_shape) == 3:
            x = _resample(x, *_spatial_resample(self.in_shape, self.own_shape), self.own_shape[1:])
            c_in, c_out = self.in_shape[0], self.own_shape[0]
            return jnp.pad(x, ((0, c_out - c_in), (0, 0), (0, 0))) if c_out > c_in else x[:c_out]
        flat, n = jnp.reshape(x, (-1,)), prod(self.own_shape)
        flat = jnp.pad(flat, (0, n - flat.size)) if n > flat.size else flat[:n]
        return jnp.reshape(flat, self.own_shape)


class RandomProjectionSkip(eqx.Module):
    """Frozen random projection, never stored: regenerated from a static seed (so no leaf, no decay).
    Entries ~ N(0, 1/fan_in), which preserves RMS in expectation. Conv->conv uses a per-pixel
    channel mix (a frozen 1x1 conv) after resampling; a full dense matrix over (C,H,W) would be enormous."""
    in_shape: Tuple[int, ...] = eqx.field(static=True)
    own_shape: Tuple[int, ...] = eqx.field(static=True)
    seed: int = eqx.field(static=True)

    def __call__(self, x):
        k = jr.PRNGKey(self.seed)
        if len(self.in_shape) == 3 and len(self.own_shape) == 3:
            x = _resample(x, *_spatial_resample(self.in_shape, self.own_shape), self.own_shape[1:])
            w = jr.normal(k, (self.own_shape[0], self.in_shape[0])) / jnp.sqrt(self.in_shape[0])
            return jnp.einsum("oc,chw->ohw", w, x)
        n_in, n_out = prod(self.in_shape), prod(self.own_shape)
        w = jr.normal(k, (n_out, n_in)) / jnp.sqrt(n_in)
        return jnp.reshape(w @ jnp.reshape(x, (-1,)), self.own_shape)


def make_skip_op(
    skip_shape: Tuple[int, ...],
    own_shape: Tuple[int, ...],
    key: PRNGKeyArray,
    mode: str = "auto",
    seed: int = 0,
) -> Optional[eqx.Module]:
    """Build the receiver-side map that carries a skip source's state onto this node's state shape.

    The skip source (e.g. an auxiliary node) holds a plain copy of an earlier state. This op is what
    the RECEIVING node applies to it before adding it to its prediction (see `apply_skip`). When the
    shapes already match, no op is needed and the skip is a pure identity.

    Args:
        skip_shape: Shape of the (combined) skip source state, `(D,)` or `(C, H, W)`.
        own_shape: Shape of this node's state, the shape the skip must be mapped onto.
        key: PRNG key, used only by the "linear" mode (the other modes need no random init).
        mode: How to map the skip. One of `SKIP_MODES`:
            "auto"     -> "identity" if the shapes match, else "linear".
            "identity" -> no op (returns None). Shapes must match.
            "gain"     -> learnable per-unit (or per-channel, for `(C, H, W)`) scale, initialised at 1,
                          so the identity path is preserved at the start. Shapes must match.
            "linear"   -> learnable projection: a `Linear` (any dense side, flattened); or, conv to conv, a 1x1
                          strided `Conv2d` (spatial size shrinking by an integer factor) or a `ConvTranspose2d`
                          with kernel = stride (spatial size growing by an integer factor).
            "pad"      -> no parameters: subsample (or repeat) H, W by integer factors, then zero-pad or truncate
                          channels (the original ResNet "option A"); for dense or mixed shapes,
                          flatten and zero-pad or truncate. Truncating discards information.
            "random"   -> no learned parameters: a FROZEN random projection, regenerated from `seed`
                          on every call, so no array is stored and no optimiser or weight decay touches it.
        seed: Integer seed for "random". Should be derived deterministically (e.g. from the node name),
            not from `key`, so a reloaded checkpoint reproduces the same matrix.

    Returns:
        None for an identity skip, otherwise an `eqx.Module` callable on one example. Only
        "linear" and "gain" contain trainable arrays; "pad" and "random" have no leaves.

    Raises:
        ValueError: unknown mode; "identity" or "gain" with different shapes; or a conv-to-conv map
            whose H and W do not both shrink, or both grow, by integer factors (raised here, at build time,
            rather than during tracing).
    """
    skip_shape, own_shape = tuple(skip_shape), tuple(own_shape)
    same = skip_shape == own_shape
    if mode == "auto":
        mode = "identity" if same else "linear"
    if mode not in SKIP_MODES:
        raise ValueError(f"skip mode {mode!r} not in {SKIP_MODES}")
    if mode in ("identity", "gain") and not same:
        raise ValueError(f"skip {skip_shape} -> {own_shape}: {mode!r} cannot change shape; use 'linear', 'pad' or 'random'")

    # Conv-to-conv: validate once, at build time, and keep the resampling for the "linear" branch below.
    # Raises unless H and W each change by an integer factor, in the same direction.
    conv_to_conv = len(skip_shape) == 3 == len(own_shape)
    resample = _spatial_resample(skip_shape, own_shape) if (conv_to_conv and mode in ("linear", "pad", "random")) else None

    if mode == "identity": return None
    if mode == "gain":     return Gain(own_shape)
    if mode == "pad":      return PadTruncateSkip(skip_shape, own_shape)
    if mode == "random":   return RandomProjectionSkip(skip_shape, own_shape, seed)

    # mode == "linear"
    if not conv_to_conv:                                     # any dense side: flatten, Linear, reshape in apply_skip
        return eqx.nn.Linear(prod(skip_shape), prod(own_shape), use_bias=False, key=key)
    kind, fh, fw = resample
    if kind == "up":                                         # a bottom-up skip: a coarse consumer back onto a fine grid
        # kernel = stride makes each input pixel own a fh x fw block (so `in * f` pixels); when the target is smaller
        # (odd sizes) padding / output_padding trim the excess.
        (ph, oph), (pw, opw) = _trim(skip_shape[1] * fh - own_shape[1]), _trim(skip_shape[2] * fw - own_shape[2])
        return eqx.nn.ConvTranspose2d(skip_shape[0], own_shape[0], kernel_size=(fh, fw), stride=(fh, fw),
                                      padding=(ph, pw), output_padding=(oph, opw), use_bias=False, key=key)
    return eqx.nn.Conv2d(skip_shape[0], own_shape[0], kernel_size=1, stride=(fh, fw), use_bias=False, key=key)


def apply_skip(op: Optional[eqx.Module], x: Array, own_shape: Tuple[int, ...]) -> Array:
    """Map a skip source state `x` onto `own_shape` using the op from `make_skip_op`.

    Called inside a node's `predict`, after the activation function, so the skip is added OUTSIDE it:
        pred = act_fn(pre) + apply_skip(self.op_skip, inp.skip_..._curr, self.state_shape)

    Args:
        op: The module from `make_skip_op`, or None for an identity skip.
        x: The skip source state for one example (already combined across skip sources by the model).
        own_shape: This node's state shape. Only needed for the `Linear` case, whose flat
            output is reshaped to it; every other op already returns `own_shape`.

    Returns:
        An array of shape `own_shape`, ready to be added to the node's prediction.
    """
    if op is None:
        return x
    if isinstance(op, eqx.nn.Linear):
        return jnp.reshape(op(jnp.reshape(x, (-1,))), own_shape)
    return op(x)