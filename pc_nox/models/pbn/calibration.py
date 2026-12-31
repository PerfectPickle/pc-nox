"""pbn/calibration.py

Analytically derived hyperparameter & calibration utilities for online and
agentic Predictive Brain Networks (mirroring `pc_nox.memory.hierarchy` and
`pc_nox.models.graph.multihorizon`).

Every formula here is closed-form, zero-JIT-cost, and derived from dimension
or horizon scaling laws so PBN defaults generalise across tiny 8-D agentic
neuron units, medium kinematic state vectors, and high-resolution spatial
feature maps without hand-tuned magic constants.
"""

import math
from typing import Tuple

import jax.numpy as jnp
from jaxtyping import Array


def auto_mem_dim(latent_dim: int, *, min_dim: int = 8, max_dim: int = 64) -> int:
    """Scale posterior memory dimension cleanly to channel/latent width `latent_dim`."""
    return max(int(min_dim), min(int(max_dim), int(latent_dim)))


def auto_mod_rank(mem_dim: int, *, min_rank: int = 2, max_rank: int = 16) -> int:
    """Scale DPC low-rank transition modulation rank to `mem_dim`."""
    return min(int(mem_dim), max(int(min_rank), min(int(max_rank), int(mem_dim) // 4)))


def auto_cgc_gate_biases(
    mem_dim: int,
    *,
    max_horizon: float = 32.0,
    min_alpha: float | None = None,
    max_alpha: float = 0.95,
    dtype=jnp.float32,
) -> Array:
    r"""Analytically derived log-spaced gate biases for multi-timescale CGC / DPC-CGC.

    Matches `tPC-H` Stage-1 `log_spaced_alphas`: chooses per-unit update rates
    $\alpha_k$ geometrically spaced across $[\alpha_{\min}, \alpha_{\max}]$ with
    $\alpha_{\min} = 1 / \max(H_{\max}, 2)$ so effective memory time constants
    $\tau_k = 1 / \alpha_k$ span $[1, H_{\max}]$. Since the CGC sigmoid gate
    evaluates to $g_k = \sigma(b_{g, k})$ at zero input, setting

    $$b_{g, k} = \operatorname{logit}(\alpha_k) = \log\!\left(\frac{\alpha_k}{1 - \alpha_k}\right)$$

    initialises the memory spectrum to cover all timescales from tick 0.
    """
    m = int(mem_dim)
    if m < 1:
        raise ValueError(f"mem_dim must be >= 1, got {mem_dim}")
    lo = float(1.0 / max(float(max_horizon), 2.0)) if min_alpha is None else float(min_alpha)
    hi = float(max_alpha)
    lo = min(max(lo, 1e-4), 0.999)
    hi = min(max(hi, lo), 0.999)
    if m == 1:
        alphas = jnp.asarray([0.5 * (lo + hi)], dtype=dtype)
    else:
        log_alphas = jnp.linspace(math.log(lo), math.log(hi), m, dtype=dtype)
        alphas = jnp.exp(log_alphas)
    return jnp.log(alphas / (1.0 - alphas))


def auto_sigreg_slices(dim: int, *, min_slices: int = 32, max_slices: int = 128) -> int:
    """Directional slice count $M$ scaled linearly with channel dimension $C$."""
    return max(int(min_slices), min(int(max_slices), 4 * int(dim)))


def auto_sigreg_eta(max_horizon: float = 32.0) -> float:
    """EMA decay rate $\\eta \\approx 2 / H_{\\max}$ clamped to $[0.01, 0.10]$."""
    raw = 2.0 / max(float(max_horizon), 2.0)
    return float(min(0.10, max(0.01, raw)))


def auto_sigreg_buffer_size(dim: int, *, min_size: int = 32, max_size: int = 128) -> int:
    """Reservoir buffer capacity $K$ scaled to channel dimension $C$."""
    return max(int(min_size), min(int(max_size), 4 * int(dim)))


def auto_sigreg_tail_radius(num_slices: int = 64, *, tail_prob: float = 0.05) -> float:
    r"""Simultaneous Gaussian quantile tail barrier radius.

    For $M$ unit-norm projections $h_m \sim \mathcal{N}(0, 1)$, union-bounding
    $\mathbb{P}(\max_{m \le M} |h_m| > r) \le 2 M e^{-r^2 / 2} = \delta$ gives

    $$r_{\text{tail}} = \sqrt{2 \log(2 M / \delta)}$$

    (e.g. $r_{\text{tail}} \approx 3.96$ for $M=64, \delta=0.05$), ensuring zero
    bias inside the high-probability Gaussian core while guaranteeing linear
    restoration outside the active Epps–Pulley basin.
    """
    m = max(1, int(num_slices))
    delta = min(max(float(tail_prob), 1e-6), 0.5)
    return float(math.sqrt(2.0 * math.log(2.0 * m / delta)))


def auto_highway_sigma(source_dim: int) -> float:
    r"""Variance-preserving fixed random highway scale $\sigma_v = 1 / \sqrt{d_{\text{src}}}$."""
    return float(1.0 / math.sqrt(max(int(source_dim), 1)))


def auto_pbn_obs_precision(
    obs_dim: int,
    latent_dim: int,
    *,
    base: float = 1.0,
    max_precision: float = 12.0,
) -> float:
    """Dimensional stiffness balance between sensory `obs_dim` and level-0 `latent_dim`."""
    ratio = float(max(int(latent_dim), 1)) / float(max(int(obs_dim), 1))
    return float(base) * float(min(max_precision, max(1.0, ratio)))


def auto_pbn_intero_precision(
    intero_dim: int,
    obs_dim: int,
    obs_precision: float,
    top_latent_dim: int,
) -> float:
    """Balance low-D interoceptive readout stiffness against exteroceptive & top latent width."""
    d_i = float(max(int(intero_dim), 1))
    raw = (0.25 * float(max(int(top_latent_dim), 1)) + 0.02 * float(obs_precision) * float(max(int(obs_dim), 1))) / d_i
    return float(min(30.0, max(2.0, raw)))


def auto_pbn_memory_blend(
    latent_dim: int,
    *,
    min_blend: float = 0.25,
    max_blend: float = 0.75,
) -> float:
    """Default Tier-2/Tier-3 recall trust ceiling for online PBN memory injection."""
    # Higher-dimensional latents benefit from slightly stronger episodic disambiguation,
    # capped safely so live bottom-up perception is never overridden blindly.
    raw = 0.35 + 0.10 * math.log2(max(float(latent_dim), 4.0) / 4.0)
    return float(min(max_blend, max(min_blend, raw)))


def auto_pbn_similarity_threshold(key_dim: int) -> float:
    r"""Dimension-aware whitened-cosine recall threshold for Online-SIGReg PBN keys.

    Because Online SIGReg actively drives PBN latents toward isotropic
    $\mathcal{N}(0, I)$, unrelated unit keys have zero mean and cosine std
    $\sigma = 1 / \sqrt{D_k}$. Setting
    $$\tau_{\text{PBN}}(D_k) = \operatorname{clip}\!\left(0.30 + \frac{1.0}{\sqrt{D_k}},\; 0.40,\; 0.62\right)$$
    keeps false-positive matches $\approx 3\sigma$ above chance while reliably
    recalling online-drifting revisits on 1-shot episodic sequences.
    """
    d = max(int(key_dim), 1)
    return float(min(0.62, max(0.40, 0.30 + 1.0 / math.sqrt(d))))


def auto_pbn_level_widths(
    in_dim: int,
    n_levels: int = 3,
    *,
    min_width: int = 8,
    bottleneck_ratio: float = 0.5,
) -> Tuple[int, ...]:
    """Generate a smooth hierarchical width ladder `[d_0, d_1, ..., d_L]` from `in_dim`."""
    n = max(1, int(n_levels))
    d0 = int(in_dim)
    d_top = max(int(min_width), int(round(d0 * float(bottleneck_ratio))))
    if n == 1:
        return (d0, d_top)
    widths = [d0]
    for i in range(1, n + 1):
        frac = i / float(n)
        w = int(round(d0 * ((d_top / float(d0)) ** frac)))
        widths.append(max(int(min_width), w))
    widths[-1] = d_top
    return tuple(widths)


def auto_pbn_rl_horizons(max_horizon: float = 32.0) -> Tuple[int, ...]:
    """Analytically derive a 3-scale multi-horizon TD return ladder from `max_horizon`.

    Scales short, medium, and long credit-assignment horizons cleanly across
    arbitrary temporal environments (e.g., `max_horizon=32 -> (5, 20, 40)`,
    `max_horizon=16 -> (3, 10, 20)`, `max_horizon=6 -> (1, 4, 8)`).
    """
    h = max(float(max_horizon), 2.0)
    h_short = max(1, int(round(0.16 * h)))
    h_mid = max(h_short + 1, int(round(0.625 * h)))
    h_long = max(h_mid + 1, int(round(1.25 * h)))
    return (h_short, h_mid, h_long)
