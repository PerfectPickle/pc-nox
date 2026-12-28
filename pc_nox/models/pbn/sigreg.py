"""pbn/sigreg.py

Sketched Isotropic Gaussian Regularisation (SIGReg; LeJEPA & LeWorldModel)
implemented in both **batched** and **three $B=1$ online** formulations for
local, negative-free, augmentation-free Predictive Brain Networks.

Mathematical core (Epps & Pulley, 1983; Balestriero et al., LeJEPA; Maes et al., LeWorldModel):
    Project embeddings $z \\in \\mathbb{R}^C$ onto $M$ unit directions
    $\\mathbf{a}_1, \\dots, \\mathbf{a}_M \\in \\mathbb{S}^{C-1}$ giving 1-D
    projections $h_m = \\mathbf{a}_m^\\top z$. Compare the Empirical
    Characteristic Function (ECF)
        $$\\hat{\\phi}_m(s) = \\mathbb{E}[e^{i s h_m}] = \\mathbb{E}[\\cos(s h_m)] + i\\,\\mathbb{E}[\\sin(s h_m)]$$
    against the standard normal CF $\\phi(s) = e^{-s^2 / 2}$ under Gaussian
    weighting $w(s) = e^{-s^2 / 2}$ over $s \\in [-t_{\\max}, t_{\\max}]$:
        $$J(P_\\theta) = \\frac{1}{M} \\sum_{m=1}^M \\int_{-t_{\\max}}^{t_{\\max}} |\\hat{\\phi}_m(s) - e^{-s^2/2}|^2 e^{-s^2/2}\\,ds.$$

Unbiased $B=1$ online stochastic gradient & zero-bias tail barrier:
    Differentiating $J(P_\\theta)$ w.r.t. a live sample $z_t$ yields
        $$\\nabla_{z_t} J = \\frac{2}{M} \\sum_{m, q} \\tilde{w}_q \\left[(\\tilde{c}_{m,q} - \\phi_q)\\,\\nabla_{z_t}\\psi^{\\cos}_{t,m,q} + \\tilde{s}_{m,q}\\,\\nabla_{z_t}\\psi^{\\sin}_{t,m,q}\\right],$$
    whose gradient norm is uniformly bounded (LeJEPA Thm. 4) and **independent
    of the EMA rate $\\eta$ or reservoir buffer size $K$**. Because the
    Gaussian-windowed Epps–Pulley gradient vanishes as $h e^{-h^2/2} \\to 0$
    for $|h| \\gg 3$ (which can let momentum overshoot under lagged online
    statistics), each online formulation includes a smooth tail barrier
    $\\frac{1}{2}\\mathbb{E}[\\mathrm{relu}(|h| - r_{\\text{tail}})^2]$
    ($r_{\\text{tail}} = 3.5$, identically zero for 99.95% of $\\mathcal{N}(0, 1)$
    samples), eliminating runaway norms without biasing the Gaussian optimum.

Four formulations:
  1. **Batched (`"sigreg"`)**: Stateless exact LeJEPA Alg. 1 over all
     $B \\cdot T \\cdot P$ tokens with freshly resampled unit slices $A_t$.
  2. **Online Formulation 1 (`"online_sigreg_ema"`) — Novelty-Gated EMA-ECF**:
     True $B=1, T=1$, $O(M \\cdot Q)$ memory. Maintains a bias-corrected,
     novelty-gated EMA of the complex ECF along deterministic fixed unit slices.
  3. **Online Formulation 2 (`"online_sigreg_reservoir"`) — Novelty-Gated
     Reservoir Buffer**:
     True $B=1, T=1$, $O(K \\cdot C)$ memory. Stores a detached reservoir/FIFO
     buffer of $K$ past channel tokens (using random spatial token sampling for
     3-D feature maps so buffer variance matches token variance) and evaluates
     exact Epps–Pulley on `[z_live, sg(buffer)]` with **freshly resampled unit
     slices $A_t$ every tick**.
  4. **Online Formulation 3 (`"online_sigreg_hybrid"`) — Spatial/Population +
     Temporal EMA-ECF Hybrid**:
     Combines instantaneous within-frame Epps–Pulley across spatial/population
     tokens ($P = H \\cdot W$ for 3-D conv maps, freshly resampled slices $A_t$)
     with temporal novelty-gated EMA-ECF across ticks. Reduces cleanly to 100%
     temporal EMA-ECF on 1-D vectors ($P = 1$).
"""

from math import prod
from typing import Any, Mapping, NamedTuple, Optional, Tuple
import zlib

import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

ONLINE_SIGREG_MODES = frozenset(
    {"online_sigreg_ema", "online_sigreg_reservoir", "online_sigreg_hybrid"}
)
ALL_SIGREG_MODES = ONLINE_SIGREG_MODES | {"sigreg"}


class SigRegState(NamedTuple):
    """Per-level carried state for online SIGReg formulations (pure JAX PyTree).

    Stateless regularisers (`"none"`, `"l1"`, `"sigreg"`, etc.) use empty
    `(0,)` / `(0, 0)` arrays so `PbnState` stays homogeneous across mixed
    levels and serialises cleanly through `ModelBase.save_checkpoint`.
    """

    ecf_cos: Array
    ecf_sin: Array
    buffer: Array
    prev_z: Array
    count: Array
    write_ptr: Array


# --------------------------------------------------------------------------- #
# Quadrature, slice & surrogate helpers
# --------------------------------------------------------------------------- #

def _epps_pulley_grid(
    n_knots: int = 17,
    t_max: float = 5.0,
    dtype=jnp.float32,
) -> Tuple[Array, Array, Array]:
    """Return `(t_grid, target_cf, weighted_trapz)` each of shape `(Q,)`."""
    q = max(3, int(n_knots))
    t = jnp.linspace(-float(t_max), float(t_max), q, dtype=dtype)
    dt = (2.0 * float(t_max)) / float(q - 1)
    trapz = jnp.full((q,), dt, dtype=dtype).at[0].set(0.5 * dt).at[-1].set(0.5 * dt)
    target_cf = jnp.exp(-0.5 * (t ** 2))
    weighted_trapz = trapz * target_cf
    return t, target_cf, weighted_trapz


def _unit_slices(dim: int, num_slices: int, key: PRNGKeyArray, dtype=jnp.float32) -> Array:
    """Sample `num_slices` random unit-norm directions in $S^{dim-1}$, shape `(dim, M)`."""
    raw = jr.normal(key, (dim, num_slices), dtype=dtype)
    norms = jnp.linalg.norm(raw, axis=0, keepdims=True)
    return raw / jnp.maximum(norms, jnp.asarray(1e-8, dtype=dtype))


def _fixed_slices(dim: int, num_slices: int, level_name: str, seed: int = 0, dtype=jnp.float32) -> Array:
    """Deterministic unit slices derived from `(seed, level_name)` (never stored as weights)."""
    base = jr.PRNGKey(int(seed))
    skey = jr.fold_in(base, zlib.crc32(f"sigreg:{level_name}:{dim}:{num_slices}".encode()))
    return _unit_slices(dim, num_slices, skey, dtype=dtype)


def _to_tokens(z: Array) -> Array:
    """Reshape unbatched `(C,)` or `(C, *spatial)` into `(P, C)` channel tokens."""
    c = z.shape[0]
    if z.ndim == 1:
        return z[None, :]
    p = prod(z.shape[1:])
    return jnp.reshape(jnp.moveaxis(z, 0, -1), (p, c))


def _epps_pulley_from_ecf(
    ecf_cos: Array,
    ecf_sin: Array,
    target_cf: Array,
    weighted_trapz: Array,
) -> Array:
    """Mean Epps–Pulley integral across `M` slices from `(M, Q)` real/imag ECF parts."""
    err_sq = (ecf_cos - target_cf[None, :]) ** 2 + (ecf_sin ** 2)
    per_slice = jnp.sum(err_sq * weighted_trapz[None, :], axis=-1)
    return jnp.mean(per_slice)


def _st_epps_pulley_loss(
    ref_cos: Array,
    ref_sin: Array,
    live_cos: Array,
    live_sin: Array,
    target_cf: Array,
    weighted_trapz: Array,
) -> Array:
    """Straight-through unbiased stochastic Epps–Pulley loss.

    Forward value equals the interpretable Epps–Pulley discrepancy
    `_epps_pulley_from_ecf(ref_cos, ref_sin, ...)` in `[0, ~0.8]`; backward
    gradient equals the exact stochastic gradient of $J(P_\\theta)$ w.r.t.
    `live_cos, live_sin`, independent of EMA rate $\\eta$ or buffer size $K$.
    """
    raw_val = _epps_pulley_from_ecf(ref_cos, ref_sin, target_cf, weighted_trapz)
    diff_c = jax.lax.stop_gradient(ref_cos - target_cf[None, :])
    diff_s = jax.lax.stop_gradient(ref_sin)
    surrogate = 2.0 * jnp.mean(
        jnp.sum(weighted_trapz[None, :] * (diff_c * live_cos + diff_s * live_sin), axis=-1)
    )
    return jax.lax.stop_gradient(raw_val) + (surrogate - jax.lax.stop_gradient(surrogate))


def _tail_barrier(proj: Array, radius: float = 3.5, weight: float = 1.0) -> Array:
    """Zero-bias smooth tail tether: `0.5 * weight * mean(relu(|h| - radius)^2)`.

    Identically zero for 99.95% of standard normal $h \\sim \\mathcal{N}(0, 1)$
    (when `radius=3.5`), while providing an immediate linear restoring force if
    online lag/momentum ever pushes projections outside the active Epps–Pulley
    basin where $h e^{-h^2/2} \\to 0$.
    """
    if weight <= 0.0 or radius <= 0.0:
        return jnp.asarray(0.0, dtype=proj.dtype)
    excess = jnn.relu(jnp.abs(proj) - jnp.asarray(float(radius), dtype=proj.dtype))
    return 0.5 * jnp.asarray(float(weight), dtype=proj.dtype) * jnp.mean(excess ** 2)


def _novelty_gate(
    z_mean: Array,
    prev_z: Array,
    count: Array,
    *,
    enabled: bool,
    delta_ref: float,
    min_gate: float,
) -> Array:
    """Relative state-change gate in `[min_gate, 1.0]` preventing stationary drift."""
    if not enabled:
        return jnp.asarray(1.0, dtype=z_mean.dtype)
    diff_norm = jnp.linalg.norm(z_mean - jax.lax.stop_gradient(prev_z))
    scale = jnp.linalg.norm(jax.lax.stop_gradient(z_mean)) + jnp.linalg.norm(
        jax.lax.stop_gradient(prev_z)
    ) + jnp.asarray(1e-6, dtype=z_mean.dtype)
    rel_delta = diff_norm / scale
    gate = jnp.clip(
        rel_delta / jnp.asarray(max(float(delta_ref), 1e-6), dtype=z_mean.dtype),
        float(min_gate),
        1.0,
    )
    return jnp.where(count < 0.5, jnp.asarray(1.0, dtype=z_mean.dtype), gate)


# --------------------------------------------------------------------------- #
# State skeleton helper (for `PbnState` / `ModelBase.zero_activities`)
# --------------------------------------------------------------------------- #

def is_online_sigreg(name: str) -> bool:
    """Return True iff `name` is one of the stateful online SIGReg regularisers."""
    return name in ONLINE_SIGREG_MODES


def zero_sigreg_state(
    reg_name: str,
    latent_shape: Tuple[int, ...],
    options: Optional[Mapping[str, Any]] = None,
) -> SigRegState:
    """Construct an unbatched zero-initialised `SigRegState` for `reg_name`."""
    opts = dict(options or {})
    c = int(latent_shape[0])
    num_slices = int(opts.get("num_slices", 64))
    n_knots = int(opts.get("n_knots", 17))
    buf_size = int(opts.get("buffer_size", 64))

    empty_2d = jnp.zeros((0, 0), dtype=jnp.float32)
    empty_1d = jnp.zeros((0,), dtype=jnp.float32)
    zero_f = jnp.asarray(0.0, dtype=jnp.float32)
    zero_i = jnp.asarray(0, dtype=jnp.int32)

    if reg_name in ("online_sigreg_ema", "online_sigreg_hybrid"):
        return SigRegState(
            ecf_cos=jnp.zeros((num_slices, n_knots), dtype=jnp.float32),
            ecf_sin=jnp.zeros((num_slices, n_knots), dtype=jnp.float32),
            buffer=empty_2d,
            prev_z=jnp.zeros((c,), dtype=jnp.float32),
            count=zero_f,
            write_ptr=zero_i,
        )
    if reg_name == "online_sigreg_reservoir":
        return SigRegState(
            ecf_cos=empty_2d,
            ecf_sin=empty_2d,
            buffer=jnp.zeros((buf_size, c), dtype=jnp.float32),
            prev_z=jnp.zeros((c,), dtype=jnp.float32),
            count=zero_f,
            write_ptr=zero_i,
        )
    return SigRegState(
        ecf_cos=empty_2d,
        ecf_sin=empty_2d,
        buffer=empty_2d,
        prev_z=empty_1d,
        count=zero_f,
        write_ptr=zero_i,
    )


# --------------------------------------------------------------------------- #
# Formulation 0: Batched SIGReg (exact LeJEPA Alg. 1 / LeWorldModel Eq. 2)
# --------------------------------------------------------------------------- #

def batched_sigreg(
    z: Array,
    *,
    num_slices: int = 128,
    n_knots: int = 17,
    t_max: float = 5.0,
    key: Optional[PRNGKeyArray] = None,
    seed: int = 0,
    scale_by_n: bool = True,
) -> Array:
    """Stateless batched SIGReg over `(B, T, *feat_shape)` embeddings.

    Operates channel-wise on axis 2 (dim `C`), pooling across batch `B`, time
    `T`, and any trailing spatial dimensions `(H, W)`.
    """
    if z.ndim < 3:
        raise ValueError(f"batched_sigreg expects shape (B, T, C, ...), got {z.shape}")
    c = z.shape[2]
    tokens = jnp.reshape(jnp.moveaxis(z, 2, -1), (-1, c))
    n_tokens = tokens.shape[0]
    if n_tokens < 2:
        return jnp.asarray(0.0, dtype=z.dtype)

    skey = jr.PRNGKey(int(seed)) if key is None else key
    slices = _unit_slices(c, int(num_slices), skey, dtype=z.dtype)
    t_grid, target_cf, weighted_trapz = _epps_pulley_grid(n_knots, t_max, dtype=z.dtype)

    proj = tokens @ slices
    angles = proj[:, :, None] * t_grid[None, None, :]
    ecf_cos = jnp.mean(jnp.cos(angles), axis=0)
    ecf_sin = jnp.mean(jnp.sin(angles), axis=0)
    stat = _epps_pulley_from_ecf(ecf_cos, ecf_sin, target_cf, weighted_trapz)
    if scale_by_n:
        return stat * jnp.asarray(n_tokens, dtype=z.dtype)
    return stat


# --------------------------------------------------------------------------- #
# Online Formulation 1: Novelty-Gated EMA-ECF SIGReg (`online_sigreg_ema`)
# --------------------------------------------------------------------------- #

def online_sigreg_ema_step(
    z_t: Array,
    state: SigRegState,
    *,
    level_name: str,
    eta: float = 0.05,
    num_slices: int = 64,
    n_knots: int = 17,
    t_max: float = 5.0,
    novelty_gate: bool = True,
    novelty_delta_ref: float = 0.05,
    novelty_min_gate: float = 0.02,
    tail_radius: float = 3.5,
    tail_weight: float = 1.0,
    seed: int = 0,
    update_state: bool = True,
) -> Tuple[Array, SigRegState]:
    """Single-tick online EMA-ECF SIGReg ($B=1, T=1$, $O(M \\cdot Q)$ state)."""
    tokens = _to_tokens(z_t)  # (P, C)
    c = tokens.shape[1]
    z_mean = jnp.mean(tokens, axis=0)

    slices = _fixed_slices(c, int(num_slices), level_name, seed=seed, dtype=z_t.dtype)
    t_grid, target_cf, weighted_trapz = _epps_pulley_grid(n_knots, t_max, dtype=z_t.dtype)

    proj = tokens @ slices  # (P, M)
    angles = proj[:, :, None] * t_grid[None, None, :]  # (P, M, Q)
    psi_cos = jnp.mean(jnp.cos(angles), axis=0)  # (M, Q)
    psi_sin = jnp.mean(jnp.sin(angles), axis=0)  # (M, Q)

    eta_base = jnp.asarray(float(eta), dtype=z_t.dtype)
    count_next = state.count + jnp.asarray(1.0, dtype=z_t.dtype)
    eta_eff = jnp.maximum(eta_base, jnp.asarray(1.0, dtype=z_t.dtype) / count_next)

    prev_cos = jax.lax.stop_gradient(state.ecf_cos)
    prev_sin = jax.lax.stop_gradient(state.ecf_sin)
    blend_cos = (1.0 - eta_eff) * prev_cos + eta_eff * jax.lax.stop_gradient(psi_cos)
    blend_sin = (1.0 - eta_eff) * prev_sin + eta_eff * jax.lax.stop_gradient(psi_sin)

    ep_loss = _st_epps_pulley_loss(
        blend_cos, blend_sin, psi_cos, psi_sin, target_cf, weighted_trapz
    )
    tail_loss = _tail_barrier(proj, radius=tail_radius, weight=tail_weight)

    has_enough = (state.count >= 0.5) | (tokens.shape[0] >= 2)
    loss = jnp.where(has_enough, ep_loss + tail_loss, tail_loss)

    if not update_state:
        return loss, state

    gate = _novelty_gate(
        z_mean,
        state.prev_z,
        state.count,
        enabled=bool(novelty_gate),
        delta_ref=float(novelty_delta_ref),
        min_gate=float(novelty_min_gate),
    )
    eta_upd = gate * eta_eff
    new_cos = (1.0 - eta_upd) * prev_cos + eta_upd * jax.lax.stop_gradient(psi_cos)
    new_sin = (1.0 - eta_upd) * prev_sin + eta_upd * jax.lax.stop_gradient(psi_sin)

    next_state = SigRegState(
        ecf_cos=new_cos,
        ecf_sin=new_sin,
        buffer=state.buffer,
        prev_z=jax.lax.stop_gradient(z_mean),
        count=count_next,
        write_ptr=state.write_ptr,
    )
    return loss, next_state


# --------------------------------------------------------------------------- #
# Online Formulation 2: Novelty-Gated Reservoir SIGReg (`online_sigreg_reservoir`)
# --------------------------------------------------------------------------- #

def online_sigreg_reservoir_step(
    z_t: Array,
    state: SigRegState,
    *,
    key: Optional[PRNGKeyArray],
    level_name: str,
    buffer_size: int = 64,
    num_slices: int = 64,
    n_knots: int = 17,
    t_max: float = 5.0,
    novelty_gate: bool = True,
    novelty_threshold: float = 0.02,
    replace_mode: str = "reservoir",
    tail_radius: float = 3.5,
    tail_weight: float = 1.0,
    seed: int = 0,
    update_state: bool = True,
) -> Tuple[Array, SigRegState]:
    """Single-tick online Reservoir Buffer SIGReg ($B=1, T=1$, freshly resampled slices).

    Evaluates the unbiased stochastic Epps–Pulley objective over live token(s)
    `z_t` against a detached novelty-gated reservoir buffer `sg(state.buffer)`
    with freshly resampled unit slices $A_t$ every tick. For 3-D `(C, H, W)`
    maps, writes a randomly sampled spatial token into the buffer so buffer
    variance matches token variance.
    """
    tokens = _to_tokens(z_t)  # (P, C)
    p, c = tokens.shape
    k_cap = state.buffer.shape[0]
    z_mean = jnp.mean(tokens, axis=0)

    if key is not None:
        k_slice, k_res, k_tok = jr.split(key, 3)
    else:
        base = jr.fold_in(jr.PRNGKey(int(seed)), zlib.crc32(level_name.encode()))
        k_slice, k_res, k_tok = jr.split(jr.fold_in(base, state.count.astype(jnp.int32)), 3)

    slices = _unit_slices(c, int(num_slices), k_slice, dtype=z_t.dtype)  # (C, M)
    t_grid, target_cf, weighted_trapz = _epps_pulley_grid(n_knots, t_max, dtype=z_t.dtype)

    # Live projections: (P, M, Q)
    live_proj = tokens @ slices
    live_ang = live_proj[:, :, None] * t_grid[None, None, :]
    live_cos = jnp.mean(jnp.cos(live_ang), axis=0)
    live_sin = jnp.mean(jnp.sin(live_ang), axis=0)

    # Buffered projections (detached): (K, M, Q), masked by valid_count = min(count, K)
    buf_sg = jax.lax.stop_gradient(state.buffer)
    buf_proj = buf_sg @ slices
    buf_ang = buf_proj[:, :, None] * t_grid[None, None, :]
    valid_mask = (jnp.arange(k_cap, dtype=z_t.dtype) < state.count).astype(z_t.dtype)
    n_buf_valid = jnp.sum(valid_mask)
    w_mask = valid_mask[:, None, None]

    buf_cos_sum = jnp.sum(jnp.cos(buf_ang) * w_mask, axis=0)
    buf_sin_sum = jnp.sum(jnp.sin(buf_ang) * w_mask, axis=0)

    # Combine buffered samples + 1 unit-weighted live contribution (or P spatial tokens)
    # Using p_weight = 1.0 when p == 1, or min(p, max(1, k_cap // 4)) so a single 64-token
    # frame doesn't drown out the temporal buffer while still getting full live gradient.
    p_eff = jnp.asarray(float(min(p, max(1, k_cap // 4))), dtype=z_t.dtype)
    n_total = p_eff + n_buf_valid
    denom = jnp.maximum(n_total, jnp.asarray(1.0, dtype=z_t.dtype))
    ref_cos = (p_eff * jax.lax.stop_gradient(live_cos) + buf_cos_sum) / denom
    ref_sin = (p_eff * jax.lax.stop_gradient(live_sin) + buf_sin_sum) / denom

    ep_loss = _st_epps_pulley_loss(
        ref_cos, ref_sin, live_cos, live_sin, target_cf, weighted_trapz
    )
    tail_loss = _tail_barrier(live_proj, radius=tail_radius, weight=tail_weight)

    has_enough = (n_buf_valid >= 0.5) | (p >= 2)
    loss = jnp.where(has_enough, ep_loss + tail_loss, tail_loss)

    if not update_state:
        return loss, state

    # Write a single representative channel token into the buffer (random spatial token for 3-D
    # so buffer marginal variance equals spatial token variance, not 1/P-shrunk spatial mean).
    if p > 1:
        tok_idx = jr.randint(k_tok, (), 0, p, dtype=jnp.int32)
        z_write = jax.lax.stop_gradient(tokens[tok_idx])
    else:
        z_write = jax.lax.stop_gradient(tokens[0])

    filling = state.count < jnp.asarray(k_cap, dtype=z_t.dtype)
    if novelty_gate:
        diff = jnp.linalg.norm(jax.lax.stop_gradient(z_mean) - jax.lax.stop_gradient(state.prev_z))
        scale = (
            jnp.linalg.norm(jax.lax.stop_gradient(z_mean))
            + jnp.linalg.norm(jax.lax.stop_gradient(state.prev_z))
            + 1e-6
        )
        is_novel = (diff / scale) >= float(novelty_threshold)
    else:
        is_novel = jnp.asarray(True)

    should_write = filling | is_novel

    if replace_mode == "reservoir":
        rand_slot = jr.randint(k_res, (), 0, k_cap, dtype=jnp.int32)
        slot = jnp.where(filling, state.count.astype(jnp.int32), rand_slot)
    elif replace_mode == "fifo":
        slot = jnp.mod(state.write_ptr, k_cap)
    else:
        raise ValueError(f"replace_mode must be 'reservoir' or 'fifo', got {replace_mode!r}")

    updated_buf = state.buffer.at[slot].set(z_write)
    new_buf = jnp.where(should_write, updated_buf, state.buffer)
    new_count = jnp.where(should_write, state.count + jnp.asarray(1.0, dtype=z_t.dtype), state.count)
    new_ptr = jnp.where(should_write, state.write_ptr + jnp.asarray(1, dtype=jnp.int32), state.write_ptr)

    next_state = SigRegState(
        ecf_cos=state.ecf_cos,
        ecf_sin=state.ecf_sin,
        buffer=new_buf,
        prev_z=jax.lax.stop_gradient(z_mean),
        count=new_count,
        write_ptr=new_ptr,
    )
    return loss, next_state


# --------------------------------------------------------------------------- #
# Online Formulation 3: Spatial/Population + Temporal EMA Hybrid
# --------------------------------------------------------------------------- #

def online_sigreg_hybrid_step(
    z_t: Array,
    state: SigRegState,
    *,
    key: Optional[PRNGKeyArray],
    level_name: str,
    eta: float = 0.05,
    spatial_weight: float = 0.5,
    num_slices: int = 64,
    n_knots: int = 17,
    t_max: float = 5.0,
    novelty_gate: bool = True,
    novelty_delta_ref: float = 0.05,
    novelty_min_gate: float = 0.02,
    tail_radius: float = 3.5,
    tail_weight: float = 1.0,
    seed: int = 0,
    update_state: bool = True,
) -> Tuple[Array, SigRegState]:
    """Single-tick online Spatial/Population + Temporal EMA-ECF Hybrid SIGReg.

    When `z_t` has multiple spatial/population tokens ($P > 1$, e.g. `(C, H, W)`):
      * Computes an instantaneous within-frame Epps–Pulley loss across the $P$
        tokens using **freshly resampled unit slices $A_t$** (works from tick 0!).
      * Blends it with the temporal novelty-gated EMA-ECF loss across ticks:
        `spatial_weight * L_spatial + (1 - spatial_weight) * L_ema`.
    When `z_t` is 1-D ($P = 1$), reduces cleanly to 100% temporal EMA-ECF.
    """
    loss_ema, next_state = online_sigreg_ema_step(
        z_t,
        state,
        level_name=level_name,
        eta=eta,
        num_slices=num_slices,
        n_knots=n_knots,
        t_max=t_max,
        novelty_gate=novelty_gate,
        novelty_delta_ref=novelty_delta_ref,
        novelty_min_gate=novelty_min_gate,
        tail_radius=tail_radius,
        tail_weight=tail_weight,
        seed=seed,
        update_state=update_state,
    )

    tokens = _to_tokens(z_t)  # (P, C)
    p, c = tokens.shape
    if p < 2:
        return loss_ema, next_state

    if key is not None:
        k_slice = key
    else:
        base = jr.fold_in(jr.PRNGKey(int(seed)), zlib.crc32(f"hyb:{level_name}".encode()))
        k_slice = jr.fold_in(base, state.count.astype(jnp.int32))

    slices = _unit_slices(c, int(num_slices), k_slice, dtype=z_t.dtype)
    t_grid, target_cf, weighted_trapz = _epps_pulley_grid(n_knots, t_max, dtype=z_t.dtype)
    proj = tokens @ slices
    angles = proj[:, :, None] * t_grid[None, None, :]
    ecf_cos = jnp.mean(jnp.cos(angles), axis=0)
    ecf_sin = jnp.mean(jnp.sin(angles), axis=0)
    # Same per-sample gradient scale as EMA & reservoir!
    loss_spatial = _st_epps_pulley_loss(
        ecf_cos, ecf_sin, ecf_cos, ecf_sin, target_cf, weighted_trapz
    ) + _tail_barrier(proj, radius=tail_radius, weight=tail_weight)

    w_sp = float(spatial_weight)
    loss = w_sp * loss_spatial + (1.0 - w_sp) * loss_ema
    return loss, next_state


# --------------------------------------------------------------------------- #
# Unified dispatch for `PredictiveBrainNetwork.step`
# --------------------------------------------------------------------------- #

def online_sigreg_step(
    reg_name: str,
    z_t: Array,
    state: SigRegState,
    *,
    key: Optional[PRNGKeyArray],
    level_name: str,
    options: Optional[Mapping[str, Any]] = None,
    update_state: bool = True,
) -> Tuple[Array, SigRegState]:
    """Dispatch one online SIGReg tick for `reg_name` (no-op for non-online regs)."""
    if reg_name not in ONLINE_SIGREG_MODES:
        return jnp.asarray(0.0, dtype=z_t.dtype), state

    opts = dict(options or {})
    if reg_name == "online_sigreg_ema":
        return online_sigreg_ema_step(
            z_t,
            state,
            level_name=level_name,
            eta=float(opts.get("eta", 0.05)),
            num_slices=int(opts.get("num_slices", 64)),
            n_knots=int(opts.get("n_knots", 17)),
            t_max=float(opts.get("t_max", 5.0)),
            novelty_gate=bool(opts.get("novelty_gate", True)),
            novelty_delta_ref=float(opts.get("novelty_delta_ref", 0.05)),
            novelty_min_gate=float(opts.get("novelty_min_gate", 0.02)),
            tail_radius=float(opts.get("tail_radius", 3.5)),
            tail_weight=float(opts.get("tail_weight", 1.0)),
            seed=int(opts.get("seed", 0)),
            update_state=update_state,
        )
    if reg_name == "online_sigreg_reservoir":
        return online_sigreg_reservoir_step(
            z_t,
            state,
            key=key,
            level_name=level_name,
            buffer_size=int(opts.get("buffer_size", 64)),
            num_slices=int(opts.get("num_slices", 64)),
            n_knots=int(opts.get("n_knots", 17)),
            t_max=float(opts.get("t_max", 5.0)),
            novelty_gate=bool(opts.get("novelty_gate", True)),
            novelty_threshold=float(opts.get("novelty_threshold", 0.02)),
            replace_mode=str(opts.get("replace_mode", "reservoir")),
            tail_radius=float(opts.get("tail_radius", 3.5)),
            tail_weight=float(opts.get("tail_weight", 1.0)),
            seed=int(opts.get("seed", 0)),
            update_state=update_state,
        )
    return online_sigreg_hybrid_step(
        z_t,
        state,
        key=key,
        level_name=level_name,
        eta=float(opts.get("eta", 0.05)),
        spatial_weight=float(opts.get("spatial_weight", 0.5)),
        num_slices=int(opts.get("num_slices", 64)),
        n_knots=int(opts.get("n_knots", 17)),
        t_max=float(opts.get("t_max", 5.0)),
        novelty_gate=bool(opts.get("novelty_gate", True)),
        novelty_delta_ref=float(opts.get("novelty_delta_ref", 0.05)),
        novelty_min_gate=float(opts.get("novelty_min_gate", 0.02)),
        tail_radius=float(opts.get("tail_radius", 3.5)),
        tail_weight=float(opts.get("tail_weight", 1.0)),
        seed=int(opts.get("seed", 0)),
        update_state=update_state,
    )
