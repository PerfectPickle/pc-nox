r"""graph/weight_norm.py

Variance-based weight normalisation from Meta-PCN (Ha et al., ICLR 2026,
Sec. 4.2 and Alg. 1 lines 21-24). Applied AFTER every optimiser step through
the `postprocess_params` hook, so it is a transform on the weights
themselves, not a term in the energy.

WHY. During inference, prediction errors are passed between layers through
$W^\top D(h)$, so their size is multiplied by roughly the spectral norm
$\lVert W\rVert_2$ per layer. If that is above 1 the errors explode with
depth; below 1 they vanish (the paper's "EVPE" pathology). Computing a
spectral norm every step is costly, so the paper uses a random-matrix
shortcut: for an $m\times n$ matrix with i.i.d. zero-mean entries of
variance $\sigma_w^2$,

    $\lVert W\rVert_2 \approx (\sqrt m + \sqrt n)\,\sigma_w$ .

Dividing by that estimate pins the spectral norm near 1:

    $W \leftarrow \dfrac{W}{(\sqrt m + \sqrt n)\,\sigma_w},\qquad
      \sigma_w = \sqrt{\mathrm{Var}(W)}$ .

It is one scalar per weight matrix, so it costs one reduction (a standard
deviation) and one multiply.

WHAT IS NORMALISED. Every tensor a node lists in `weight_entries()`:
  * dense weights as `(m, n) = (out, in)`;
  * conv kernels through the 2-D view `(C_out, C_in * kH * kW)` the node
    already provides -- the rescale is a SCALAR, so it is applied to the real
    (4-D) kernel and nothing needs reshaping back;
  * biases and the root `prior` are NOT in `weight_entries()`, so they are
    left alone (the paper normalises weight matrices only).
Which entries are touched is further narrowed by `weight_norm_scope`
("all" | "rec" | "ff", same tags as the weight-decay/orthogonal scopes).

Configured with `GraphModelConfig.weight_norm` ("none" | "variance" |
"spectral_clip"), with a per-node override `NodeSpec.weight_norm`.

`"spectral_clip"` applies a one-sided upper bound on the spectral norm
(leaving contractive weights untouched):
  * for 4-D conv kernels `(d0, d1, kH, kW)`, it estimates the true 2-D
    convolution spectral norm across spatial frequencies via `rfft2` and
    deterministic 2-start power iteration on the smaller Hermitian Gram matrix
    (preventing spatial DC constructive interference across kernel taps);
  * for 2-D weight matrices, it estimates the matrix spectral norm via
    deterministic 2-start power iteration on the smaller Gram matrix.
Caps are configured with `spectral_clip_rec` (recurrent `"rec"` entries),
`spectral_clip_skip` (outer skip `"op_skip_*"` entries), and
`spectral_clip_ff` (all other feedforward/bottom-up entries).
"""

import math
from typing import Callable, List, Mapping

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from .nodes.base import WeightEntry

WEIGHT_NORMS = ("none", "variance", "spectral_clip")


def variance_norm_scale(matrix: Array, eps: float = 1e-12) -> Array:
    r"""The factor $1 / \big((\sqrt m + \sqrt n)\,\sigma_w\big)$ for one weight matrix.

    Args:
        matrix: A 2-D `(m, n)` view of the weight (for a conv kernel,
            `(C_out, C_in * kH * kW)`).
        eps: Floor on $\sigma_w$ so an all-constant matrix cannot divide by zero.

    Returns:
        A scalar; multiply the real weight by it.
    """
    m, n = matrix.shape
    sigma_w = jnp.maximum(jnp.std(matrix), eps)      # sqrt(Var(W)) over all entries
    return 1.0 / ((math.sqrt(m) + math.sqrt(n)) * sigma_w)


def _power_init_pair(m: int, dtype) -> Array:
    """Two deterministic, non-collinear unit starting vectors of shape `(2, m)`."""
    idx = jnp.arange(m, dtype=jnp.float32)
    v0 = jnp.cos(idx * 1.61803398875 + 0.3)
    v1 = jnp.sin(idx * 2.71828182846 + 0.7)
    v_pair = jnp.stack([v0, v1], axis=0)
    return (v_pair / jnp.maximum(jnp.linalg.norm(v_pair, axis=-1, keepdims=True), 1e-8)).astype(dtype)


def conv_spectral_norm(weight: Array, *, grid: int = 8, n_iters: int = 8) -> Array:
    """Estimate the 2-D convolution spectral norm of a 4-D kernel `(d0, d1, kH, kW)`
    across spatial frequencies using `rfft2` and 2-start Hermitian Gram power iteration.
    """
    d0, d1, kh, kw = weight.shape
    fft_h, fft_w = max(grid, kh), max(grid, kw)
    fft_w_arr = jnp.fft.rfft2(weight, s=(fft_h, fft_w), axes=(2, 3))
    mats = jnp.transpose(fft_w_arr, (2, 3, 0, 1))
    if d0 <= d1:
        gram = jnp.einsum("...ik,...jk->...ij", mats, jnp.conj(mats))
        m = d0
    else:
        gram = jnp.einsum("...ki,...kj->...ij", jnp.conj(mats), mats)
        m = d1
    if m == 1:
        lam_max = jnp.max(jnp.real(gram[..., 0, 0]))
    else:
        v_pair = _power_init_pair(m, gram.dtype)
        v = jnp.broadcast_to(v_pair[None, None, :, :], (fft_h, fft_w // 2 + 1, 2, m))
        for _ in range(n_iters):
            v_new = jnp.einsum("...ij,...kj->...ki", gram, v)
            nrm = jnp.linalg.norm(v_new, axis=-1, keepdims=True)
            v = v_new / jnp.maximum(nrm, 1e-8)
        gv = jnp.einsum("...ij,...kj->...ki", gram, v)
        lam = jnp.real(jnp.sum(jnp.conj(v) * gv, axis=-1))
        lam_max = jnp.max(lam)
    return jnp.sqrt(jnp.maximum(lam_max, 1e-12))


def matrix_spectral_norm(matrix: Array, *, n_iters: int = 8) -> Array:
    """Estimate the largest singular value of a 2-D matrix `(d0, d1)` using
    2-start power iteration on the smaller Gram matrix.
    """
    d0, d1 = matrix.shape
    if d0 <= d1:
        gram = matrix @ matrix.T
        m = d0
    else:
        gram = matrix.T @ matrix
        m = d1
    if m == 1:
        lam_max = jnp.real(gram[0, 0])
    else:
        v = _power_init_pair(m, gram.dtype)
        for _ in range(n_iters):
            v_new = v @ gram.T
            nrm = jnp.linalg.norm(v_new, axis=-1, keepdims=True)
            v = v_new / jnp.maximum(nrm, 1e-8)
        gv = v @ gram.T
        lam = jnp.real(jnp.sum(jnp.conj(v) * gv, axis=-1))
        lam_max = jnp.max(lam)
    return jnp.sqrt(jnp.maximum(lam_max, 1e-12))


def spectral_clip_scale(
    weight: Array,
    max_norm: float,
    *,
    grid: int = 8,
    n_iters: int = 8,
    eps: float = 1e-6,
) -> Array:
    """One-sided spectral clip factor `min(1, max_norm / ||weight||_2)`.

    Uses `conv_spectral_norm` for 4-D conv kernels and `matrix_spectral_norm`
    for 2-D weight matrices. Leaves weights with spectral norm `<= max_norm`
    unchanged.
    """
    sn = conv_spectral_norm(weight, grid=grid, n_iters=n_iters) if weight.ndim == 4 else matrix_spectral_norm(weight, n_iters=n_iters)
    return jnp.minimum(1.0, max_norm / jnp.maximum(sn, eps))


def tag_in_scope(tag: str, scope: str) -> bool:
    """Whether a `WeightEntry.tag` ("rec" or "ff") falls in `scope` ("all" | "rec" | "ff")."""
    return scope == "all" or (scope == "rec") == (tag == "rec")


def weight_getter(node_name: str, path: str) -> Callable:
    """`f(model) -> the live array at model.nodes[node_name].<path>`, for a
    dotted `WeightEntry.name` such as `'op_td.weight'` or `'op_rec.bases.0'`.
    Used both to read the weight and to tell `eqx.tree_at` where to write the
    rescaled one."""
    attrs = path.split(".")

    def get(model):
        obj = model.nodes[node_name]
        for a in attrs:
            if isinstance(obj, Mapping):
                obj = obj[a]
            elif a.isdigit():
                obj = obj[int(a)]
            else:
                obj = getattr(obj, a)
        return obj

    return get


def normalise_weights(model):
    """Return `model` with every in-scope weight of every opted-in node rescaled.

    Supports `"variance"` (Meta-PCN scalar variance norm) and `"spectral_clip"`
    (one-sided spectral norm cap using `spectral_clip_rec`, `spectral_clip_skip`,
    or `spectral_clip_ff`). Nodes with `"none"`, and any model with nothing
    opted in, come back unchanged (the same object).

    `model` needs only `.config` (a `GraphModelConfig`) and `.nodes`.
    """
    cfg = model.config
    getters: List[Callable] = []
    rescaled: List[Array] = []
    for spec in cfg.node_specs:
        mode = cfg.get(spec, "weight_norm")
        if mode == "none":
            continue
        entry: WeightEntry
        for entry in model.nodes[spec.name].weight_entries():
            if not tag_in_scope(entry.tag, cfg.weight_norm_scope):
                continue
            get = weight_getter(spec.name, entry.name)
            if mode == "variance":
                scale = variance_norm_scale(entry.matrix)
            elif mode == "spectral_clip":
                if entry.tag == "rec":
                    cap = cfg.spectral_clip_rec
                elif entry.name.startswith("op_skip_"):
                    cap = cfg.spectral_clip_skip
                else:
                    cap = cfg.spectral_clip_ff
                target_w = entry.tensor if entry.tensor is not None else entry.matrix
                scale = spectral_clip_scale(target_w, cap)
            else:
                continue
            getters.append(get)
            rescaled.append(get(model) * scale)
    if not getters:
        return model
    return eqx.tree_at(lambda m: tuple(g(m) for g in getters), model, tuple(rescaled))
