r"""graph/bayesian_heads.py

Decoupled Conjugate Bayesian Epistemic Heads for `GraphModel` (Pillar 2).

Extracts the core epistemic strength of **Bayesian Predictive Coding**
(Tschantz et al., 2025) and **AXIOM** (Heins et al., 2025) without forcing
network-wide $\mathcal{O}(LD^3)$ Matrix Normal–Wishart inversions or breaking
`tPC-H` eligibility traces, `DPC` multiplicative modulation, `bPC` precision
ratios, or `HEP`:

1. **`BayesianLinearHeadState` (Conjugate Normal–Gamma RLS / Woodbury Head):**
   Models linear readouts, reward/preference heads, or outcome predictors
   $\mathbf{y} = \mathbf{W}\tilde{\mathbf{x}} + \boldsymbol{\varepsilon}$ on top
   of `GraphModel`'s settled latent states with factorised conjugate posterior:
   $$q(\mathbf{W}, \boldsymbol{\sigma}^{-2}) = \prod_{j=1}^{d_{\text{out}}}
     \mathcal{N}\!\big(\mathbf{w}_j \;\big|\; \mathbf{m}_j,\, \sigma_j^2 \mathbf{V}\big)\,
     \operatorname{Gamma}\!\big(\sigma_j^{-2} \;\big|\; \alpha_j,\, \beta_j\big).$$
   Updated sequentially online using the exact positive-definite recursive
   residual identity ($\Delta\beta_j = e_j^2 / (2(1 + \tilde{\mathbf{x}}^\top \mathbf{V}\tilde{\mathbf{x}})) \ge 0$),
   eliminating `float32` Schur-complement cancellation and supporting three
   covariance regimes:
     * `"sherman_morrison"`: Exact $\mathcal{O}(D^2)$ rank-1 updates (at
       $\gamma = 1$) or exact prior-anchored forgetting ($\gamma < 1$, zero
       covariance windup).
     * `"low_rank_diag"`: $\mathcal{O}(D \cdot r)$ orthogonal low-rank +
       diagonal Woodbury sketch (scales cleanly to $D = 1024\text{--}4096+$
       including exact matrix-free posterior weight sampling!).
     * `"diagonal"`: $\mathcal{O}(D)$ ultra-fast diagonal precision.
   Exposes exact decomposed **epistemic variance** ($h(\mathbf{x})\hat{\sigma}_{\text{alea}}^2$),
   **aleatoric variance** ($\hat{\sigma}_{\text{alea}}^2$), **Expected Ambiguity**,
   and closed-form **EFE Parameter Information Gain (Novelty)**:
   $$\operatorname{IG}_{\text{param}}(\mathbf{x}) = \frac{d_{\text{out}}}{2}\log\!\big(1 + \tilde{\mathbf{x}}^\top \mathbf{V}\tilde{\mathbf{x}}\big) \ge 0.$$

2. **`DirichletSwitchState` (AXIOM-Style Conjugate Dirichlet Epistemic Counts):**
   Tracks Dirichlet concentration counts $\mathbf{a} \in \mathbb{R}_{>0}^{K}$
   over discrete outcomes (e.g., `DPC` transition regimes or `W-MCAHN` branch
   switches) with optional prior-anchored exponential forgetting and exact
   analytical expected KL Parameter Information Gain:
   $$\operatorname{IG}_{\text{Dir}}(\mathbf{a}) = \sum_{k=1}^K \bar{p}_k
     \left[\log\!\left(\frac{A_0}{a_k}\right) + \psi(a_k) - \psi(A_0) + \frac{1}{a_k} - \frac{1}{A_0}\right].$$

All precision linear algebra uses `jax.lax.Precision.HIGHEST` (full IEEE-754
FP32) to avoid Tensor Core TF32 cancellation on ill-conditioned matrices.
"""

import math
from dataclasses import dataclass
from math import prod
from typing import Mapping, NamedTuple, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import digamma, gammaln
from jaxtyping import Array, PRNGKeyArray

_HI = jax.lax.Precision.HIGHEST
BAYESIAN_COV_MODES = ("sherman_morrison", "low_rank_diag", "diagonal", "auto")


def auto_bayesian_rank(feat_dim: int) -> int:
    """Default Woodbury sketch rank $r$ scaled to feature dimension `feat_dim`."""
    return min(int(feat_dim), max(8, min(32, int(feat_dim) // 16)))


def resolve_bayesian_cov_mode(feat_dim: int, cov_mode: str, *, auto_threshold: int = 256) -> str:
    """Resolve `"auto"` into `"sherman_morrison"` ($D \\le 256$) or `"low_rank_diag"` ($D > 256$)."""
    if cov_mode not in BAYESIAN_COV_MODES:
        raise ValueError(f"cov_mode must be one of {BAYESIAN_COV_MODES}, got {cov_mode!r}")
    if cov_mode == "auto":
        return "sherman_morrison" if feat_dim <= auto_threshold else "low_rank_diag"
    return cov_mode


@dataclass(frozen=True)
class BayesianHeadConfig:
    """Static, hashable configuration for `BayesianLinearHeadState`.

    Attributes:
        cov_mode: `"sherman_morrison"`, `"low_rank_diag"`, `"diagonal"`, or `"auto"`.
        rank: Sketch rank $r$ for `"low_rank_diag"` (`None` = auto-scaled).
        prior_precision: Isotropic prior precision $\\lambda_0 > 0$ ($\\mathbf{V}_0 = \\lambda_0^{-1}I$)
            applied to feature weights.
        bias_prior_precision: Optional separate prior precision for the constant
            bias coordinate when `use_bias=True` (defaults to `prior_precision`
            when `None`; set e.g. `1.0` when `prior_precision >> 1` on high-D
            features so the intercept mean is never shrunk toward zero).
        alpha0: Prior Gamma shape $\\alpha_0 > 1$ (guarantees finite initial expected variance).
        beta0: Prior Gamma rate $\\beta_0 > 0$.
        forgetting: Exponential forgetting factor $\\gamma \\in (0, 1]$ (`1.0` = exact
            stationary conjugate Bayes; `< 1.0` = prior-anchored continual tracking).
        use_bias: If True, appends constant `1.0` feature internally.
        jitter: Small SPD floor added before Cholesky factorisations.
        auto_low_rank_threshold: Feature dimension above which `"auto"` switches
            from `"sherman_morrison"` to `"low_rank_diag"`.
    """
    cov_mode: str = "auto"
    rank: Optional[int] = None
    prior_precision: float = 1.0
    bias_prior_precision: Optional[float] = None
    alpha0: float = 2.0
    beta0: float = 1.0
    forgetting: float = 1.0
    adaptive_forgetting: bool = False
    forgetting_min: float = 0.992
    use_bias: bool = True
    jitter: float = 1e-6
    auto_low_rank_threshold: int = 256

    def __post_init__(self):
        if self.cov_mode not in BAYESIAN_COV_MODES:
            raise ValueError(f"cov_mode must be one of {BAYESIAN_COV_MODES}, got {self.cov_mode!r}")
        if self.rank is not None and (isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1):
            raise ValueError(f"rank must be None or a positive int, got {self.rank!r}")
        if not (math.isfinite(self.prior_precision) and self.prior_precision > 0.0):
            raise ValueError(f"prior_precision must be finite and > 0, got {self.prior_precision!r}")
        if self.bias_prior_precision is not None and not (
            math.isfinite(self.bias_prior_precision) and self.bias_prior_precision > 0.0
        ):
            raise ValueError(
                f"bias_prior_precision must be None or finite > 0, got {self.bias_prior_precision!r}"
            )
        if not (math.isfinite(self.alpha0) and self.alpha0 > 1.0):
            raise ValueError(f"alpha0 must be finite and > 1.0 (finite expected variance), got {self.alpha0!r}")
        if not (math.isfinite(self.beta0) and self.beta0 > 0.0):
            raise ValueError(f"beta0 must be finite and > 0, got {self.beta0!r}")
        if not (math.isfinite(self.forgetting) and 0.0 < self.forgetting <= 1.0):
            raise ValueError(f"forgetting must be in (0, 1], got {self.forgetting!r}")
        if not (math.isfinite(self.jitter) and self.jitter > 0.0):
            raise ValueError(f"jitter must be finite and > 0, got {self.jitter!r}")


class BayesianLinearHeadState(eqx.Module):
    """Online conjugate Normal–Gamma linear head PyTree (JIT/vmap/checkpoint-safe)."""
    mean: Array        # (out_dim, feat_dim)
    cov: Array         # (feat_dim, feat_dim) for sherman_morrison; (1, 1) placeholder otherwise
    prec_mat: Array    # (feat_dim, feat_dim) for sherman_morrison with forgetting < 1; (1, 1) otherwise
    diag_prec: Array   # (feat_dim,) for diagonal/low_rank_diag; (1,) otherwise
    lr_factors: Array  # (feat_dim, r) for low_rank_diag; (1, 1) otherwise
    alpha: Array       # (out_dim,) Gamma shape
    beta: Array        # (out_dim,) Gamma rate
    count: Array       # () effective observation count


class BayesianPrediction(NamedTuple):
    """Decomposed predictive distribution and Active Inference epistemic metrics."""
    mean: Array                # (out_dim,) predictive mean M x_tilde
    leverage: Array            # () dimensionless epistemic variance h(x) = x_tilde^T V x_tilde >= 0
    aleatoric_var: Array       # (out_dim,) expected observation noise variance beta / (alpha - 1)
    epistemic_var: Array       # (out_dim,) parameter-uncertainty predictive variance h(x) * aleatoric_var
    total_var: Array           # (out_dim,) (1 + h(x)) * aleatoric_var
    param_ig: Array            # () exact EFE Parameter Information Gain 0.5 * out_dim * log(1 + h(x))
    expected_ambiguity: Array  # () Gaussian expected ambiguity 0.5 * sum(log(2*pi*e*aleatoric_var))


def _prior_prec_vector(feat_dim: int, config: BayesianHeadConfig, dtype) -> Array:
    """Return `(feat_dim,)` prior precision vector (optional separate bias precision)."""
    lam0 = float(config.prior_precision)
    vec = jnp.full((feat_dim,), lam0, dtype=dtype)
    if config.use_bias and config.bias_prior_precision is not None:
        vec = vec.at[-1].set(float(config.bias_prior_precision))
    return vec


def _augment_feature(x: Array, use_bias: bool) -> Array:
    """Flatten `x` to 1-D and optionally append constant bias coordinate `1.0`."""
    flat = jnp.reshape(x, (-1,))
    if not use_bias:
        return flat
    return jnp.concatenate([flat, jnp.ones((1,), dtype=flat.dtype)])


def _woodbury_apply(diag_d: Array, u_mat: Array, vec: Array, jitter: float) -> Array:
    r"""Apply $(\operatorname{diag}(\mathbf{d}) + \mathbf{U}\mathbf{U}^\top)^{-1}\mathbf{v}$
    in $\mathcal{O}(D r + r^3)$ via the Woodbury matrix identity."""
    inv_d = 1.0 / jnp.maximum(diag_d, jitter)
    inv_d_v = inv_d * vec
    inv_d_u = inv_d[:, None] * u_mat                       # (D, r)
    r = u_mat.shape[1]
    cap = jnp.eye(r, dtype=u_mat.dtype) + jnp.matmul(u_mat.T, inv_d_u, precision=_HI)
    cap = 0.5 * (cap + cap.T) + jitter * jnp.eye(r, dtype=u_mat.dtype)
    rhs = jnp.matmul(u_mat.T, inv_d_v, precision=_HI)      # (r,)
    solved = jnp.linalg.solve(cap, rhs)
    return inv_d_v - jnp.matmul(inv_d_u, solved, precision=_HI)


def _woodbury_apply_matrix(diag_d: Array, u_mat: Array, mat: Array, jitter: float) -> Array:
    r"""Apply $(\operatorname{diag}(\mathbf{d}) + \mathbf{U}\mathbf{U}^\top)^{-1}\mathbf{M}$
    for a `(D, K)` matrix $\mathbf{M}$ by factoring the `(r, r)` capacitance matrix ONCE
    via Cholesky in $\mathcal{O}(D r K + r^3)$ instead of solving `K` separate systems."""
    inv_d = 1.0 / jnp.maximum(diag_d, jitter)
    inv_d_m = inv_d[:, None] * mat                         # (D, K)
    inv_d_u = inv_d[:, None] * u_mat                       # (D, r)
    r = u_mat.shape[1]
    cap = jnp.eye(r, dtype=u_mat.dtype) + jnp.matmul(u_mat.T, inv_d_u, precision=_HI)
    cap = 0.5 * (cap + cap.T) + jitter * jnp.eye(r, dtype=u_mat.dtype)
    c_fac = jax.scipy.linalg.cho_factor(cap, lower=True)
    rhs = jnp.matmul(u_mat.T, inv_d_m, precision=_HI)      # (r, K)
    solved = jax.scipy.linalg.cho_solve(c_fac, rhs)        # (r, K)
    return inv_d_m - jnp.matmul(inv_d_u, solved, precision=_HI)


def _apply_cov(state: BayesianLinearHeadState, vec: Array, cov_mode: str, jitter: float) -> Array:
    """Compute $\\mathbf{V}\\mathbf{v}$ under the active covariance representation."""
    if cov_mode == "sherman_morrison":
        return jnp.matmul(state.cov, vec, precision=_HI)
    if cov_mode == "diagonal":
        return vec / jnp.maximum(state.diag_prec, jitter)
    return _woodbury_apply(state.diag_prec, state.lr_factors, vec, jitter)


def init_bayesian_linear_head(
    in_dim: int,
    out_dim: int,
    config: BayesianHeadConfig = BayesianHeadConfig(),
    *,
    init_mean: Optional[Array] = None,
    dtype=jnp.float32,
) -> Tuple[BayesianLinearHeadState, BayesianHeadConfig]:
    """Initialise a `BayesianLinearHeadState` and resolved `BayesianHeadConfig`.

    Args:
        in_dim: Input feature dimension (before optional bias augmentation).
        out_dim: Output target dimension.
        config: `BayesianHeadConfig` (`cov_mode="auto"` is resolved concretely).
        init_mean: Optional initial weight matrix of shape `(out_dim, in_dim + use_bias)`
            (defaults to zeros).
        dtype: Floating-point dtype (default `jnp.float32`).

    Returns:
        `(state, resolved_config)` where `resolved_config.cov_mode` is concrete.
    """
    if in_dim < 1 or out_dim < 1:
        raise ValueError(f"in_dim and out_dim must be >= 1, got ({in_dim}, {out_dim})")
    feat_dim = int(in_dim) + (1 if config.use_bias else 0)
    mode = resolve_bayesian_cov_mode(feat_dim, config.cov_mode, auto_threshold=config.auto_low_rank_threshold)
    rank = config.rank if config.rank is not None else auto_bayesian_rank(feat_dim)
    rank = min(rank, feat_dim)
    resolved = BayesianHeadConfig(
        cov_mode=mode,
        rank=rank if mode == "low_rank_diag" else config.rank,
        prior_precision=config.prior_precision,
        bias_prior_precision=config.bias_prior_precision,
        alpha0=config.alpha0,
        beta0=config.beta0,
        forgetting=config.forgetting,
        adaptive_forgetting=config.adaptive_forgetting,
        forgetting_min=config.forgetting_min,
        use_bias=config.use_bias,
        jitter=config.jitter,
        auto_low_rank_threshold=config.auto_low_rank_threshold,
    )

    if init_mean is None:
        mean = jnp.zeros((out_dim, feat_dim), dtype=dtype)
    else:
        mean = jnp.asarray(init_mean, dtype=dtype)
        if mean.shape != (out_dim, feat_dim):
            raise ValueError(f"init_mean shape {mean.shape} != expected {(out_dim, feat_dim)}")

    lam_vec = _prior_prec_vector(feat_dim, resolved, dtype)
    if mode == "sherman_morrison":
        cov = jnp.diag(1.0 / lam_vec)
        prec_mat = (
            jnp.diag(lam_vec)
            if (resolved.forgetting < 1.0 or resolved.adaptive_forgetting)
            else jnp.ones((1, 1), dtype=dtype)
        )
        diag_prec = jnp.ones((1,), dtype=dtype)
        lr_factors = jnp.zeros((1, 1), dtype=dtype)
    elif mode == "diagonal":
        cov = jnp.ones((1, 1), dtype=dtype)
        prec_mat = jnp.ones((1, 1), dtype=dtype)
        diag_prec = lam_vec
        lr_factors = jnp.zeros((1, 1), dtype=dtype)
    else:  # "low_rank_diag"
        cov = jnp.ones((1, 1), dtype=dtype)
        prec_mat = jnp.ones((1, 1), dtype=dtype)
        diag_prec = lam_vec
        lr_factors = jnp.zeros((feat_dim, rank), dtype=dtype)

    state = BayesianLinearHeadState(
        mean=mean,
        cov=cov,
        prec_mat=prec_mat,
        diag_prec=diag_prec,
        lr_factors=lr_factors,
        alpha=jnp.full((out_dim,), resolved.alpha0, dtype=dtype),
        beta=jnp.full((out_dim,), resolved.beta0, dtype=dtype),
        count=jnp.asarray(0.0, dtype=dtype),
    )
    return state, resolved


def predict_bayesian_linear_head(
    state: BayesianLinearHeadState,
    x: Array,
    config: BayesianHeadConfig,
) -> BayesianPrediction:
    """Compute predictive mean, decomposed epistemic/aleatoric variances,
    Expected Ambiguity, and exact EFE Parameter Information Gain at query `x`."""
    feat = _augment_feature(x, config.use_bias)
    mode = resolve_bayesian_cov_mode(feat.shape[0], config.cov_mode, auto_threshold=config.auto_low_rank_threshold)

    mean = jnp.matmul(state.mean, feat, precision=_HI)
    u = _apply_cov(state, feat, mode, config.jitter)
    leverage = jnp.maximum(jnp.dot(feat, u, precision=_HI), 0.0)

    aleatoric_var = state.beta / jnp.maximum(state.alpha - 1.0, 1e-3)
    epistemic_var = leverage * aleatoric_var
    total_var = (1.0 + leverage) * aleatoric_var

    out_dim = state.mean.shape[0]
    param_ig = 0.5 * out_dim * jnp.log1p(leverage)
    const = math.log(2.0 * math.pi * math.e)
    expected_ambiguity = 0.5 * jnp.sum(const + jnp.log(jnp.maximum(aleatoric_var, 1e-12)))

    return BayesianPrediction(
        mean=mean,
        leverage=leverage,
        aleatoric_var=aleatoric_var,
        epistemic_var=epistemic_var,
        total_var=total_var,
        param_ig=param_ig,
        expected_ambiguity=expected_ambiguity,
    )


def update_bayesian_linear_head(
    state: BayesianLinearHeadState,
    x: Array,
    y: Array,
    config: BayesianHeadConfig,
) -> BayesianLinearHeadState:
    r"""Exact online conjugate Normal–Gamma update for one pair $(\mathbf{x}, \mathbf{y})$.

    Uses the exact positive-definite recursive residual identity
    $\Delta \beta_j = e_j^2 / (2(1 + \tilde{\mathbf{x}}^\top \mathbf{V}_{\text{prior}}\tilde{\mathbf{x}})) \ge 0$,
    avoiding `float32` Schur-complement cancellation.
    """
    feat = _augment_feature(x, config.use_bias)
    y_flat = jnp.reshape(y, (-1,))
    feat_dim = feat.shape[0]
    mode = resolve_bayesian_cov_mode(feat_dim, config.cov_mode, auto_threshold=config.auto_low_rank_threshold)
    gamma = float(config.forgetting)
    lam_vec = _prior_prec_vector(feat_dim, config, feat.dtype)
    jitter = float(config.jitter)

    y_hat = jnp.matmul(state.mean, feat, precision=_HI)
    err = y_flat - y_hat

    # Optional online Kalman innovation-gated forgetting: automatically softens
    # gamma when an online-learning world model's latent basis drifts or a task shifts!
    if config.adaptive_forgetting:
        u_probe = _apply_cov(state, feat, mode, jitter)
        h_probe = jnp.maximum(jnp.dot(feat, u_probe, precision=_HI), 0.0)
        alea_var = state.beta / jnp.maximum(state.alpha - 1.0, 1e-3)
        pred_var = jnp.maximum(jnp.mean(alea_var) * (1.0 + h_probe), 1e-6)
        innov_z2 = jnp.mean(err * err) / pred_var
        gamma_min = min(float(config.forgetting_min), gamma)
        gamma_raw = gamma - 0.002 * jnp.maximum(innov_z2 - 3.0, 0.0)
        gamma_eff = jnp.where(
            state.count >= 5.0,
            jnp.clip(gamma_raw, gamma_min, gamma),
            jnp.asarray(gamma, dtype=feat.dtype),
        )
    else:
        gamma_eff = jnp.asarray(gamma, dtype=feat.dtype)

    if mode == "sherman_morrison":
        if gamma == 1.0 and not config.adaptive_forgetting:
            mean_prior = state.mean
            err = y_flat - jnp.matmul(mean_prior, feat, precision=_HI)
            u = jnp.matmul(state.cov, feat, precision=_HI)
            h = jnp.maximum(jnp.dot(feat, u, precision=_HI), 0.0)
            s = 1.0 + h
            k_gain = u / s
            new_cov = state.cov - jnp.outer(u, u) / s
            new_cov = 0.5 * (new_cov + new_cov.T)
            new_prec_mat = state.prec_mat
        else:
            # Exact prior-anchored exponential forgetting toward N(0, diag(lam_vec)^{-1}):
            # P_prior = gamma_eff * P + (1 - gamma_eff) * diag(lam_vec) >= diag(lam_vec) > 0 (SPD)
            # Factor P_reg ONCE via Cholesky to obtain cov_prior = P_reg^{-1}, then apply
            # exact Sherman-Morrison rank-1 update for new_cov = (P_reg + feat feat^T)^{-1}!
            eye = jnp.eye(feat_dim, dtype=feat.dtype)
            p_prior = gamma_eff * state.prec_mat + (1.0 - gamma_eff) * jnp.diag(lam_vec)
            p_prior = 0.5 * (p_prior + p_prior.T)
            p_reg = p_prior + jitter * eye
            c_fac = jax.scipy.linalg.cho_factor(p_reg, lower=True)
            cov_prior = jax.scipy.linalg.cho_solve(c_fac, eye)
            cov_prior = 0.5 * (cov_prior + cov_prior.T)
            u = jnp.matmul(cov_prior, feat, precision=_HI)
            rhs_mean = gamma_eff * jnp.matmul(state.prec_mat, state.mean.T, precision=_HI)  # (D, O)
            mean_prior = jnp.matmul(cov_prior, rhs_mean, precision=_HI).T                   # (O, D)
            err = y_flat - jnp.matmul(mean_prior, feat, precision=_HI)
            h = jnp.maximum(jnp.dot(feat, u, precision=_HI), 0.0)
            s = 1.0 + h
            k_gain = u / s
            new_prec_mat = p_prior + jnp.outer(feat, feat)
            new_prec_mat = 0.5 * (new_prec_mat + new_prec_mat.T)
            new_cov = cov_prior - jnp.outer(u, u) / s
            new_cov = 0.5 * (new_cov + new_cov.T)
        new_diag = state.diag_prec
        new_lr = state.lr_factors

    elif mode == "diagonal":
        p_prior = gamma_eff * state.diag_prec + (1.0 - gamma_eff) * lam_vec
        # Exact prior-anchored mean shrinkage: m_prior = (gamma * p_old / p_prior) * m_old
        shrink = (gamma_eff * state.diag_prec) / jnp.maximum(p_prior, jitter)
        mean_prior = state.mean * shrink[None, :]
        err = y_flat - jnp.matmul(mean_prior, feat, precision=_HI)
        u = feat / jnp.maximum(p_prior, jitter)
        h = jnp.maximum(jnp.dot(feat, u, precision=_HI), 0.0)
        s = 1.0 + h
        k_gain = u / s
        new_diag = p_prior + feat * feat
        new_cov = state.cov
        new_prec_mat = state.prec_mat
        new_lr = state.lr_factors

    else:  # "low_rank_diag"
        d_prior = gamma_eff * state.diag_prec + (1.0 - gamma_eff) * lam_vec
        u_prior = jnp.sqrt(gamma_eff) * state.lr_factors
        # Exact batched prior-anchored mean shrinkage + leverage vector via single Woodbury Cholesky:
        # P_prior^{-1} [gamma * P_old * M^T, feat] in ONE (r x r) Cholesky factorisation!
        m_t = state.mean.T                                                                  # (D, O)
        p_old_mt = state.diag_prec[:, None] * m_t + jnp.matmul(
            state.lr_factors,
            jnp.matmul(state.lr_factors.T, m_t, precision=_HI),
            precision=_HI,
        )
        rhs_all = jnp.concatenate([gamma_eff * p_old_mt, feat[:, None]], axis=1)            # (D, O + 1)
        sol_all = _woodbury_apply_matrix(d_prior, u_prior, rhs_all, jitter)                 # (D, O + 1)
        mean_prior = sol_all[:, :-1].T                                                      # (O, D)
        u = sol_all[:, -1]                                                                  # (D,)
        err = y_flat - jnp.matmul(mean_prior, feat, precision=_HI)
        h = jnp.maximum(jnp.dot(feat, u, precision=_HI), 0.0)
        s = 1.0 + h
        k_gain = u / s

        # Energy-preserving rank-r + diagonal update via (r+1) x (r+1) Gram eigh
        r = u_prior.shape[1]
        u_aug = jnp.concatenate([u_prior, feat[:, None]], axis=1)        # (D, r+1)
        gram = jnp.matmul(u_aug.T, u_aug, precision=_HI)                 # (r+1, r+1)
        gram = 0.5 * (gram + gram.T)
        eigvals, eigvecs = jnp.linalg.eigh(gram)                         # ascending order
        # Index 0 is the smallest component to fold back into diagonal; 1..r are top r
        # Compute orthonormal left vectors scaled by sqrt(eigval):
        # For each eigenpair (lam_j, q_j), w_j = (u_aug @ q_j) / sqrt(lam_j) has ||w_j||=1,
        # so u_aug @ q_j ALREADY has norm sqrt(lam_j) and (u_aug @ Q)(u_aug @ Q)^T = u_aug @ u_aug^T!
        proj = jnp.matmul(u_aug, eigvecs, precision=_HI)                 # (D, r+1)
        dropped = proj[:, 0]
        new_lr = proj[:, 1:]                                             # (D, r)
        new_diag = jnp.maximum(d_prior + dropped * dropped, lam_vec)
        new_cov = state.cov
        new_prec_mat = state.prec_mat

    new_mean = mean_prior + jnp.outer(err, k_gain)
    new_alpha = gamma_eff * state.alpha + (1.0 - gamma_eff) * config.alpha0 + 0.5
    new_beta = gamma_eff * state.beta + (1.0 - gamma_eff) * config.beta0 + 0.5 * (err * err) / s
    new_count = gamma_eff * state.count + 1.0

    return BayesianLinearHeadState(
        mean=new_mean,
        cov=new_cov,
        prec_mat=new_prec_mat,
        diag_prec=new_diag,
        lr_factors=new_lr,
        alpha=new_alpha,
        beta=new_beta,
        count=new_count,
    )


def sample_bayesian_linear_head_weights(
    state: BayesianLinearHeadState,
    config: BayesianHeadConfig,
    *,
    key: PRNGKeyArray,
    n_samples: int = 1,
) -> Array:
    """Draw exact posterior weight matrices $\\mathbf{W}^{(k)} \\sim q(\\mathbf{W})$
    of shape `(n_samples, out_dim, feat_dim)`.

    In `"low_rank_diag"` mode, draws exact covariance-$\\mathbf{V}$ samples via
    Woodbury without materialising a $D \\times D$ matrix:
    $\\mathbf{b} = \\mathbf{D}^{1/2}\\boldsymbol{\\xi}_1 + \\mathbf{U}\\boldsymbol{\\xi}_2
    \\implies \\operatorname{Cov}(\\mathbf{V}\\mathbf{b}) = \\mathbf{V}\\mathbf{P}\\mathbf{V} = \\mathbf{V}$.
    """
    out_dim, feat_dim = state.mean.shape
    mode = resolve_bayesian_cov_mode(feat_dim, config.cov_mode, auto_threshold=config.auto_low_rank_threshold)
    k_tau, k_z1, k_z2 = jr.split(key, 3)

    # tau ~ Gamma(alpha, rate=beta) => sigma = 1 / sqrt(tau)
    tau = jr.gamma(k_tau, state.alpha[None, :], shape=(n_samples, out_dim)) / jnp.maximum(state.beta[None, :], 1e-12)
    sigma = 1.0 / jnp.sqrt(jnp.maximum(tau, 1e-8))                        # (n_samples, out_dim)

    if mode == "sherman_morrison":
        # Symmetric eigendecomposition square root: SPD-safe (clamps tiny negative fp32 noise)
        # and avoids cuSolver potrf issues on small GPU matrices.
        cov_sym = 0.5 * (state.cov + state.cov.T)
        eigvals, eigvecs = jnp.linalg.eigh(cov_sym)
        sqrt_cov = eigvecs * jnp.sqrt(jnp.maximum(eigvals, config.jitter))[None, :]
        z = jr.normal(k_z1, (n_samples, out_dim, feat_dim), dtype=state.mean.dtype)
        delta = jnp.einsum("so,sof,df->sod", sigma, z, sqrt_cov, precision=_HI)
    elif mode == "diagonal":
        inv_sqrt_p = 1.0 / jnp.sqrt(jnp.maximum(state.diag_prec, config.jitter))
        z = jr.normal(k_z1, (n_samples, out_dim, feat_dim), dtype=state.mean.dtype)
        delta = sigma[:, :, None] * z * inv_sqrt_p[None, None, :]
    else:  # "low_rank_diag" — exact matrix-free Woodbury sampling
        r = state.lr_factors.shape[1]
        xi1 = jr.normal(k_z1, (n_samples, out_dim, feat_dim), dtype=state.mean.dtype)
        xi2 = jr.normal(k_z2, (n_samples, out_dim, r), dtype=state.mean.dtype)
        rhs = xi1 * jnp.sqrt(jnp.maximum(state.diag_prec, config.jitter))[None, None, :] + jnp.einsum(
            "dr,sor->sod", state.lr_factors, xi2, precision=_HI
        )
        apply_one = lambda v: _woodbury_apply(state.diag_prec, state.lr_factors, v, config.jitter)
        v_samples = jax.vmap(jax.vmap(apply_one))(rhs)                    # (n_samples, out_dim, feat_dim)
        delta = sigma[:, :, None] * v_samples

    return state.mean[None, :, :] + delta


def apply_sampled_bayesian_weights(weights: Array, x: Array, use_bias: bool = True) -> Array:
    """Apply sampled weight matrix `(out_dim, feat_dim)` to feature `x`."""
    feat = _augment_feature(x, use_bias)
    return jnp.matmul(weights, feat, precision=_HI)


# --------------------------------------------------------------------------- #
# AXIOM-Style Conjugate Dirichlet Epistemic Switch Head
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class DirichletSwitchConfig:
    """Static, hashable configuration for `DirichletSwitchState`."""
    num_branches: int
    num_contexts: int = 1
    prior_alpha: float = 1.0
    forgetting: float = 1.0

    def __post_init__(self):
        if self.num_branches < 2:
            raise ValueError(f"num_branches must be >= 2, got {self.num_branches}")
        if self.num_contexts < 1:
            raise ValueError(f"num_contexts must be >= 1, got {self.num_contexts}")
        if not (math.isfinite(self.prior_alpha) and self.prior_alpha > 0.0):
            raise ValueError(f"prior_alpha must be finite and > 0, got {self.prior_alpha!r}")
        if not (math.isfinite(self.forgetting) and 0.0 < self.forgetting <= 1.0):
            raise ValueError(f"forgetting must be in (0, 1], got {self.forgetting!r}")


class DirichletSwitchState(eqx.Module):
    """Conjugate Dirichlet concentration counts over discrete regime/branch switches."""
    counts: Array  # (num_contexts, num_branches)


def init_dirichlet_switch(config: DirichletSwitchConfig, *, dtype=jnp.float32) -> DirichletSwitchState:
    """Initialise uniform Dirichlet concentration counts at `config.prior_alpha`."""
    return DirichletSwitchState(
        counts=jnp.full((config.num_contexts, config.num_branches), config.prior_alpha, dtype=dtype)
    )


def update_dirichlet_switch(
    state: DirichletSwitchState,
    branch_probs: Array,
    config: DirichletSwitchConfig,
    *,
    context_idx: Optional[Array] = None,
    context_weights: Optional[Array] = None,
) -> DirichletSwitchState:
    """Update Dirichlet concentration counts from observed/inferred branch probabilities.

    Supports either a discrete `context_idx` (default `0`) or soft `context_weights`
    of shape `(num_contexts,)` (e.g., soft regime responsibilities).
    """
    p = jnp.reshape(jnp.asarray(branch_probs, dtype=state.counts.dtype), (config.num_branches,))
    gamma = float(config.forgetting)
    a0 = float(config.prior_alpha)

    if context_weights is not None:
        cw = jnp.reshape(jnp.asarray(context_weights, dtype=state.counts.dtype), (config.num_contexts,))
        # Blend forgetting proportional to context responsibility
        eff_gamma = 1.0 - (1.0 - gamma) * cw[:, None]
        new_counts = eff_gamma * state.counts + (1.0 - eff_gamma) * a0 + jnp.outer(cw, p)
        return DirichletSwitchState(counts=new_counts)

    idx = 0 if context_idx is None else context_idx
    row = gamma * state.counts[idx] + (1.0 - gamma) * a0 + p
    return DirichletSwitchState(counts=state.counts.at[idx].set(row))


def dirichlet_switch_ig(
    state: DirichletSwitchState,
    *,
    context_idx: Optional[Array] = None,
    context_weights: Optional[Array] = None,
    branch_probs: Optional[Array] = None,
) -> Array:
    r"""Exact analytical expected KL Parameter Information Gain (Dirichlet novelty):

    $$\operatorname{IG}_{\text{Dir}}(\mathbf{a}) = \sum_{k=1}^K \bar{p}_k
      \left[\log\!\left(\frac{A_0}{a_k}\right) + \psi(a_k) - \psi(A_0) + \frac{1}{a_k} - \frac{1}{A_0}\right] \ge 0.$$

    Evaluates the exact expected reduction in parameter uncertainty upon observing
    one draw from the predictive categorical $\bar{\mathbf{p}} = \mathbf{a}/A_0$
    (or from an explicitly supplied distribution `branch_probs`).
    """
    def _ig_row(a: Array) -> Array:
        a_safe = jnp.maximum(a, 1e-8)
        a0 = jnp.sum(a_safe)
        p = (a_safe / a0) if branch_probs is None else jnp.asarray(branch_probs, dtype=a.dtype)
        kl_per_k = jnp.log(a0 / a_safe) + digamma(a_safe) - digamma(a0) + (1.0 / a_safe) - (1.0 / a0)
        return jnp.maximum(jnp.sum(p * kl_per_k), 0.0)

    if context_weights is not None:
        cw = jnp.reshape(jnp.asarray(context_weights, dtype=state.counts.dtype), (-1,))
        row_igs = jax.vmap(_ig_row)(state.counts)
        return jnp.sum(cw * row_igs)

    idx = 0 if context_idx is None else context_idx
    return _ig_row(state.counts[idx])


# --------------------------------------------------------------------------- #
# Closed-Form Bayesian Model Reduction (BMR) & Model EIG (Active Reasoning)
# (Friston et al., 2025, Eqs. 7-13; exact Normal-Gamma BMR extension)
# --------------------------------------------------------------------------- #

class DirichletBMRResult(NamedTuple):
    """Result of exact closed-form Dirichlet Bayesian Model Reduction (BMR)."""
    model_probs: Array         # (M,) posterior P(m | o)
    log_evidence_delta: Array  # (M,) exact log Bayes factor ln[p(o|m) / p(o|full)]
    occam_log_odds: Array      # () ln[P(m* | o) / (1 - P(m* | o))]
    entropy: Array             # () Shannon entropy H[P(m | o)] in nats
    best_model_idx: Array      # () int32 argmax_m P(m | o)
    bma_counts: Array          # same shape as `counts`: reversible soft-BMA posterior counts


class GaussianBMRResult(NamedTuple):
    """Result of exact closed-form conjugate Normal-Gamma BMR on `BayesianLinearHeadState`."""
    model_probs: Array         # (M,) posterior P(m | y)
    log_evidence_delta: Array  # (M,) exact Student-t log Bayes factor ln[p(y|m) / p(y|full)]
    occam_log_odds: Array      # () ln[P(m* | y) / (1 - P(m* | y))]
    entropy: Array             # () Shannon entropy H[P(m | y)] in nats
    best_model_idx: Array      # () int32 argmax_m P(m | y)
    bma_mean: Array            # (out_dim, feat_dim) reversible soft-BMA weight mean


def _log_mvbeta(a: Array, axis: int = -1) -> Array:
    """Exact multivariate log-Beta function $\\ln \\mathcal{B}(a) = \\sum_i \\ln\\Gamma(a_i) - \\ln\\Gamma(\\sum_i a_i)$."""
    a_safe = jnp.maximum(a, 1e-6)
    return jnp.sum(gammaln(a_safe), axis=axis) - gammaln(jnp.sum(a_safe, axis=axis))


def dirichlet_bmr_posterior(
    counts: Array,
    reduced_priors: Array,
    *,
    full_prior: Optional[Array] = None,
    model_log_priors: Optional[Array] = None,
) -> DirichletBMRResult:
    r"""Exact closed-form Dirichlet Bayesian Model Reduction (Friston et al., 2025, Eqs. 7-13).

    Evaluates $M$ candidate structural Dirichlet priors $\{a_m\}_{m=1}^M$ against
    observed full-model posterior counts $a$ in a single vectorised pass without
    running parallel inference models:

    $$\Delta \ln p(o \mid m) = \ln\mathcal{B}(a + a_m - \bar{a}) + \ln\mathcal{B}(\bar{a})
      - \ln\mathcal{B}(a) - \ln\mathcal{B}(a_m)$$

    where $\bar{a}$ defaults to the Bayesian Model Average prior $\mathbb{E}_{P(m)}[a_m]$
    (Eq. 8). Supports both single-row `(K,)` and multi-context `(..., K)` counts
    (summing log Bayes factors across leading context axes).

    Instead of Friston et al.'s irreversible hard snap ($a \leftarrow 512\,a_{m^*}$),
    returns **reversible soft-BMA counts** $a_{\text{BMA}} = \sum_m P(m \mid o)\,
    \max(a + a_m - \bar{a}, 10^{-6})$ so continual forgetting can still re-open
    exploration if environment rules shift.

    Args:
        counts: Full-model posterior Dirichlet counts `(..., K)` (or `DirichletSwitchState.counts`).
        reduced_priors: Candidate model priors of shape `(M, ..., K)` matching `counts.shape`.
        full_prior: Optional parent prior $\\bar{a}$ of shape `(..., K)`. Defaults to
            the prior-weighted average $\\sum_m P(m)\\, a_m$.
        model_log_priors: Optional `(M,)` log prior over models (defaults to uniform).

    Returns:
        `DirichletBMRResult` with posterior model probabilities, log Bayes factors,
        Occam log-odds, entropy, MAP model index, and reversible soft-BMA counts.
    """
    a = jnp.asarray(counts, dtype=jnp.float32)
    a_m = jnp.asarray(reduced_priors, dtype=a.dtype)
    num_models = a_m.shape[0]
    if a_m.shape[1:] != a.shape:
        raise ValueError(f"reduced_priors shape {a_m.shape} must be (M,) + counts.shape {a.shape}")

    if model_log_priors is None:
        log_pm = jnp.full((num_models,), -math.log(num_models), dtype=a.dtype)
    else:
        lp = jnp.asarray(model_log_priors, dtype=a.dtype)
        log_pm = lp - jax.scipy.special.logsumexp(lp)
    pm = jnp.exp(log_pm)

    if full_prior is None:
        bcast = pm.reshape((num_models,) + (1,) * a.ndim)
        bar_a = jnp.sum(bcast * a_m, axis=0)
    else:
        bar_a = jnp.asarray(full_prior, dtype=a.dtype)

    # Reduced posterior counts: a_post_m = max(a + a_m - bar_a, eps)
    a_post_m = jnp.maximum(a[None, ...] + a_m - bar_a[None, ...], 1e-6)

    # Sum log Bayes factors over any context axes (all axes except model axis 0 and category axis -1)
    ctx_axes = tuple(range(1, a_post_m.ndim - 1))
    delta_per_ctx = (
        _log_mvbeta(a_post_m, axis=-1)
        + _log_mvbeta(bar_a, axis=-1)[None, ...]
        - _log_mvbeta(a, axis=-1)[None, ...]
        - _log_mvbeta(a_m, axis=-1)
    )
    log_ev_delta = jnp.sum(delta_per_ctx, axis=ctx_axes) if ctx_axes else delta_per_ctx

    log_post = log_pm + log_ev_delta
    log_post = log_post - jax.scipy.special.logsumexp(log_post)
    probs = jnp.exp(log_post)

    best_idx = jnp.argmax(probs).astype(jnp.int32)
    p_best = jnp.clip(probs[best_idx], 1e-7, 1.0 - 1e-7)
    occam_log_odds = jnp.log(p_best / (1.0 - p_best))
    entropy = jnp.maximum(-jnp.sum(probs * jnp.where(probs > 1e-12, log_post, 0.0)), 0.0)

    bcast_post = probs.reshape((num_models,) + (1,) * a.ndim)
    bma_counts = jnp.sum(bcast_post * a_post_m, axis=0)

    return DirichletBMRResult(
        model_probs=probs,
        log_evidence_delta=log_ev_delta,
        occam_log_odds=occam_log_odds,
        entropy=entropy,
        best_model_idx=best_idx,
        bma_counts=bma_counts,
    )


def dirichlet_model_ig(
    counts: Array,
    reduced_priors: Array,
    *,
    full_prior: Optional[Array] = None,
    model_log_priors: Optional[Array] = None,
    context_idx: Optional[Array] = None,
    context_weights: Optional[Array] = None,
    outcome_probs: Optional[Array] = None,
    use_bma_predictive: bool = True,
) -> Array:
    r"""Exact Expected Information Gain over Models (Active Reasoning, Friston et al., 2025, Eqs. 10-11).

    Computes the expected reduction in structural model entropy upon observing one
    outcome drawn from the predictive distribution at the queried context:

    $$\operatorname{IG}_{\text{model}} = H[Q(m)] - \sum_{k=1}^K q(o = k)\, H[Q(m \mid o = k)] \ge 0$$

    where $Q(m \mid o = k)$ is evaluated instantaneously via exact Dirichlet BMR on
    the hypothetical updated counts $a + \Delta^{(k)}$.

    Supports:
      * Single-row counts `(K,)` with `reduced_priors` `(M, K)`.
      * Multi-context counts `(C, K)` with `reduced_priors` `(M, C, K)` and either
        discrete `context_idx` or soft `context_weights` `(C,)` specifying which
        context row(s) would receive the hypothetical observation $\\Delta^{(k)}$.

    Returns:
        Non-negative scalar Expected Information Gain over models (in nats).
    """
    a = jnp.asarray(counts, dtype=jnp.float32)
    a_m = jnp.asarray(reduced_priors, dtype=a.dtype)
    base = dirichlet_bmr_posterior(
        a, a_m, full_prior=full_prior, model_log_priors=model_log_priors,
    )

    k_dim = a.shape[-1]
    eye_k = jnp.eye(k_dim, dtype=a.dtype)

    if a.ndim == 1:
        # Single-row counts (K,)
        pred_counts = base.bma_counts if use_bma_predictive else a
        q_o = (
            pred_counts / jnp.maximum(jnp.sum(pred_counts), 1e-8)
            if outcome_probs is None
            else jnp.asarray(outcome_probs, dtype=a.dtype)
        )

        def _post_ent(e_k: Array) -> Array:
            res_k = dirichlet_bmr_posterior(
                a + e_k, a_m, full_prior=full_prior, model_log_priors=model_log_priors,
            )
            return res_k.entropy

        cond_ents = jax.vmap(_post_ent)(eye_k)
        return jnp.maximum(base.entropy - jnp.sum(q_o * cond_ents), 0.0)

    if a.ndim != 2:
        raise ValueError(f"dirichlet_model_ig supports 1-D (K,) or 2-D (C, K) counts, got shape {a.shape}")

    num_ctx = a.shape[0]
    if context_weights is not None:
        cw = jnp.reshape(jnp.asarray(context_weights, dtype=a.dtype), (num_ctx,))
    else:
        idx = 0 if context_idx is None else context_idx
        cw = jax.nn.one_hot(jnp.asarray(idx, dtype=jnp.int32), num_ctx, dtype=a.dtype)

    pred_counts_mat = base.bma_counts if use_bma_predictive else a  # (C, K)
    row_probs = pred_counts_mat / jnp.maximum(jnp.sum(pred_counts_mat, axis=-1, keepdims=True), 1e-8)
    q_o = (
        jnp.sum(cw[:, None] * row_probs, axis=0)
        if outcome_probs is None
        else jnp.asarray(outcome_probs, dtype=a.dtype)
    )

    def _post_ent_ctx(e_k: Array) -> Array:
        delta = jnp.outer(cw, e_k)  # (C, K)
        res_k = dirichlet_bmr_posterior(
            a + delta, a_m, full_prior=full_prior, model_log_priors=model_log_priors,
        )
        return res_k.entropy

    cond_ents = jax.vmap(_post_ent_ctx)(eye_k)
    return jnp.maximum(base.entropy - jnp.sum(q_o * cond_ents), 0.0)


def gaussian_bmr_feature_masks(
    masks: Array,
    *,
    active_precision: float = 1.0,
    inactive_precision: float = 1e4,
    use_bias: bool = True,
    bias_precision: Optional[float] = None,
    dtype=jnp.float32,
) -> Array:
    """Build `(M, feat_dim)` diagonal prior-precision hypotheses from `(M, in_dim)` boolean/float masks.

    Excluded features receive high shrinkage precision `inactive_precision` ($\\lambda_{\\text{off}} \\gg \\lambda_0$),
    effectively clamping their weights near zero for closed-form causal/sparsity hypothesis testing.
    """
    m = jnp.asarray(masks, dtype=dtype)
    if m.ndim != 2:
        raise ValueError(f"masks must have shape (M, in_dim), got {m.shape}")
    precs = jnp.where(m > 0.5, float(active_precision), float(inactive_precision))
    if use_bias:
        b_prec = float(active_precision if bias_precision is None else bias_precision)
        bias_col = jnp.full((m.shape[0], 1), b_prec, dtype=dtype)
        precs = jnp.concatenate([precs, bias_col], axis=1)
    return precs


def _low_rank_diag_logdet(diag_d: Array, u_mat: Array, jitter: float) -> Array:
    """Exact $\\ln|\\operatorname{diag}(d) + U U^\\top|$ via matrix determinant lemma in $\\mathcal{O}(Dr + r^3)$."""
    d_safe = jnp.maximum(diag_d, jitter)
    inv_d_u = (1.0 / d_safe)[:, None] * u_mat
    r = u_mat.shape[1]
    cap = jnp.eye(r, dtype=u_mat.dtype) + jnp.matmul(u_mat.T, inv_d_u, precision=_HI)
    cap = 0.5 * (cap + cap.T)
    _, logdet_cap = jnp.linalg.slogdet(cap)
    return jnp.sum(jnp.log(d_safe)) + logdet_cap


def _woodbury_solve_exact(diag_d: Array, u_mat: Array, vec: Array, jitter: float) -> Array:
    """Exact $(\\operatorname{diag}(d) + U U^\\top)^{-1} v$ without perturbing $I_r + U^\\top D^{-1} U \\succeq I_r$."""
    inv_d = 1.0 / jnp.maximum(diag_d, jitter)
    inv_d_v = inv_d * vec
    inv_d_u = inv_d[:, None] * u_mat
    r = u_mat.shape[1]
    cap = jnp.eye(r, dtype=u_mat.dtype) + jnp.matmul(u_mat.T, inv_d_u, precision=_HI)
    cap = 0.5 * (cap + cap.T)
    rhs = jnp.matmul(u_mat.T, inv_d_v, precision=_HI)
    solved = jnp.linalg.solve(cap, rhs)
    return inv_d_v - jnp.matmul(inv_d_u, solved, precision=_HI)


def gaussian_bmr_posterior(
    state: BayesianLinearHeadState,
    config: BayesianHeadConfig,
    reduced_prior_precs: Array,
    *,
    model_log_priors: Optional[Array] = None,
) -> GaussianBMRResult:
    r"""Exact closed-form conjugate Normal–Gamma BMR on `BayesianLinearHeadState`.

    Tests $M$ structural diagonal prior-precision hypotheses $\{\mathbf{P}_m =
    \operatorname{diag}(\boldsymbol{\lambda}_m)\}_{m=1}^M$ against the full model
    posterior $(\mathbf{M}, \mathbf{P}, \boldsymbol{\alpha}, \boldsymbol{\beta})$,
    integrating out BOTH weights $\mathbf{W}$ and unknown noise precisions
    $\boldsymbol{\sigma}^{-2}$ analytically:

    $$\Delta \ln p(\mathbf{Y} \mid m) = \frac{d_{\text{out}}}{2}\Big(
      \ln|\mathbf{P}_m| - \ln|\mathbf{P}_0| - \ln|\mathbf{P}_m^{\text{post}}| + \ln|\mathbf{P}|\Big)
      + \sum_{j=1}^{d_{\text{out}}} \alpha_j \ln\!\left(\frac{\beta_j}{\beta_{m, j}}\right)$$

    where $\mathbf{P}_m^{\text{post}} = \mathbf{P} + \mathbf{P}_m - \mathbf{P}_0$ and
    $\beta_{m,j} = \beta_j + \tfrac{1}{2}(\mathbf{m}_j^\top \mathbf{P}\mathbf{m}_j -
    \mathbf{m}_{m,j}^{\text{post}\top} \mathbf{P}_m^{\text{post}} \mathbf{m}_{m,j}^{\text{post}})$.

    Supports all three covariance modes (`"sherman_morrison"`, `"low_rank_diag"`, `"diagonal"`).

    Args:
        state: Fitted `BayesianLinearHeadState`.
        config: Matching `BayesianHeadConfig`.
        reduced_prior_precs: Candidate diagonal prior precisions of shape `(M, feat_dim)`.
        model_log_priors: Optional `(M,)` log prior over models (defaults to uniform).

    Returns:
        `GaussianBMRResult` with posterior model probabilities, exact log Bayes factors,
        Occam log-odds, entropy, MAP index, and soft-BMA weight mean.
    """
    out_dim, feat_dim = state.mean.shape
    dtype = state.mean.dtype
    lam_m = jnp.asarray(reduced_prior_precs, dtype=dtype)
    if lam_m.ndim != 2 or lam_m.shape[1] != feat_dim:
        raise ValueError(f"reduced_prior_precs must have shape (M, {feat_dim}), got {lam_m.shape}")
    num_models = lam_m.shape[0]

    if model_log_priors is None:
        log_pm = jnp.full((num_models,), -math.log(num_models), dtype=dtype)
    else:
        lp = jnp.asarray(model_log_priors, dtype=dtype)
        log_pm = lp - jax.scipy.special.logsumexp(lp)

    mode = resolve_bayesian_cov_mode(feat_dim, config.cov_mode, auto_threshold=config.auto_low_rank_threshold)
    lam0 = _prior_prec_vector(feat_dim, config, dtype)  # (D,)
    logdet_p0 = jnp.sum(jnp.log(jnp.maximum(lam0, config.jitter)))
    delta_lam = lam_m - lam0[None, :]                   # (M, D)

    if mode == "diagonal":
        p_diag = jnp.maximum(state.diag_prec, config.jitter)            # (D,)
        logdet_p = jnp.sum(jnp.log(p_diag))

        def _eval_diag(lam_i: Array, dlam_i: Array):
            p_post = jnp.maximum(p_diag + dlam_i, config.jitter)
            logdet_pm_i = jnp.sum(jnp.log(jnp.maximum(lam_i, config.jitter)))
            logdet_post = jnp.sum(jnp.log(p_post))
            # Cancellation-free identity: P_post * (m - m_post) = dlam * m
            delta_m = (state.mean * dlam_i[None, :]) / p_post[None, :]
            m_post = state.mean - delta_m
            # Exact identity: m^T P m - m_post^T P_post m_post == sum(dlam * m * m_post)
            delta_quad = jnp.sum(dlam_i[None, :] * state.mean * m_post, axis=-1)
            beta_m = jnp.maximum(state.beta + 0.5 * delta_quad, 1e-12)
            log_bf = (
                0.5 * out_dim * (logdet_pm_i - logdet_p0 - logdet_post + logdet_p)
                + jnp.sum(state.alpha * jnp.log(jnp.maximum(state.beta, 1e-12) / beta_m))
            )
            return log_bf, m_post

        log_ev_delta, m_posts = jax.vmap(_eval_diag)(lam_m, delta_lam)

    elif mode == "low_rank_diag":
        d_full = jnp.maximum(state.diag_prec, config.jitter)
        U = state.lr_factors                                            # (D, r)
        logdet_p = _low_rank_diag_logdet(d_full, U, config.jitter)

        def _eval_lr(lam_i: Array, dlam_i: Array):
            d_post = jnp.maximum(d_full + dlam_i, config.jitter)
            logdet_pm_i = jnp.sum(jnp.log(jnp.maximum(lam_i, config.jitter)))
            logdet_post = _low_rank_diag_logdet(d_post, U, config.jitter)
            rhs = state.mean * dlam_i[None, :]
            delta_m = jax.vmap(lambda v: _woodbury_solve_exact(d_post, U, v, config.jitter))(rhs)
            m_post = state.mean - delta_m
            delta_quad = jnp.sum(dlam_i[None, :] * state.mean * m_post, axis=-1)
            beta_m = jnp.maximum(state.beta + 0.5 * delta_quad, 1e-12)
            log_bf = (
                0.5 * out_dim * (logdet_pm_i - logdet_p0 - logdet_post + logdet_p)
                + jnp.sum(state.alpha * jnp.log(jnp.maximum(state.beta, 1e-12) / beta_m))
            )
            return log_bf, m_post

        log_ev_delta, m_posts = jax.vmap(_eval_lr)(lam_m, delta_lam)

    else:  # "sherman_morrison"
        eye_d = jnp.eye(feat_dim, dtype=dtype)
        if config.forgetting < 1.0 or config.adaptive_forgetting:
            P = 0.5 * (state.prec_mat + state.prec_mat.T)
        else:
            cov_sym = 0.5 * (state.cov + state.cov.T) + config.jitter * eye_d
            P = jnp.linalg.solve(cov_sym, eye_d)
            P = 0.5 * (P + P.T)
        P_reg = P + config.jitter * eye_d
        _, logdet_p = jnp.linalg.slogdet(P_reg)

        def _eval_sm(lam_i: Array, dlam_i: Array):
            P_post = P_reg + jnp.diag(dlam_i)
            P_post = 0.5 * (P_post + P_post.T)
            logdet_pm_i = jnp.sum(jnp.log(jnp.maximum(lam_i, config.jitter)))
            _, logdet_post = jnp.linalg.slogdet(P_post)
            # Cancellation-free identity: P_post @ (m - m_post).T = (dlam * m).T
            rhs = state.mean * dlam_i[None, :]
            delta_m = jnp.linalg.solve(P_post, rhs.T).T                 # (out_dim, D)
            m_post = state.mean - delta_m
            delta_quad = jnp.sum(dlam_i[None, :] * state.mean * m_post, axis=-1)
            beta_m = jnp.maximum(state.beta + 0.5 * delta_quad, 1e-12)
            log_bf = (
                0.5 * out_dim * (logdet_pm_i - logdet_p0 - logdet_post + logdet_p)
                + jnp.sum(state.alpha * jnp.log(jnp.maximum(state.beta, 1e-12) / beta_m))
            )
            return log_bf, m_post

        log_ev_delta, m_posts = jax.vmap(_eval_sm)(lam_m, delta_lam)

    log_post = log_pm + log_ev_delta
    log_post = log_post - jax.scipy.special.logsumexp(log_post)
    probs = jnp.exp(log_post)

    best_idx = jnp.argmax(probs).astype(jnp.int32)
    p_best = jnp.clip(probs[best_idx], 1e-7, 1.0 - 1e-7)
    occam_log_odds = jnp.log(p_best / (1.0 - p_best))
    entropy = jnp.maximum(-jnp.sum(probs * jnp.where(probs > 1e-12, log_post, 0.0)), 0.0)
    bma_mean = jnp.sum(probs[:, None, None] * m_posts, axis=0)

    return GaussianBMRResult(
        model_probs=probs,
        log_evidence_delta=log_ev_delta,
        occam_log_odds=occam_log_odds,
        entropy=entropy,
        best_model_idx=best_idx,
        bma_mean=bma_mean,
    )


# 5-point Gauss-Hermite nodes & weights for N(0, 1) expectation (zero-variance deterministic EIG)
_GH5_NODES = (-2.8569700138728056, -1.3556261799742659, 0.0, 1.3556261799742659, 2.8569700138728056)
_GH5_WEIGHTS = (0.011257411327720689, 0.22207592200561264, 0.5333333333333333, 0.22207592200561264, 0.011257411327720689)


def gaussian_model_ig(
    state: BayesianLinearHeadState,
    config: BayesianHeadConfig,
    x: Array,
    reduced_prior_precs: Array,
    *,
    model_log_priors: Optional[Array] = None,
) -> Array:
    r"""Expected Information Gain over continuous structural hypotheses at query `x`.

    Uses deterministic 5-point Gauss–Hermite quadrature over the predictive outcome
    distribution $y \sim \mathcal{N}(\hat{\mu}(x), \hat{\sigma}^2_{\text{tot}}(x))$
    (summed across outputs when $d_{\text{out}} > 1$ via diagonal quadrature) to
    compute:

    $$\operatorname{IG}_{\text{model}}(x) = H[Q(m)] - \mathbb{E}_{q(y \mid x)}\!\big[H[Q(m \mid x, y)]\big] \ge 0$$

    with zero Monte Carlo variance and full `jax.jit` / `jax.vmap` compatibility.
    """
    base = gaussian_bmr_posterior(
        state, config, reduced_prior_precs, model_log_priors=model_log_priors,
    )
    pred = predict_bayesian_linear_head(state, x, config)
    std_tot = jnp.sqrt(jnp.maximum(pred.total_var, 1e-8))

    nodes = jnp.asarray(_GH5_NODES, dtype=state.mean.dtype)
    weights = jnp.asarray(_GH5_WEIGHTS, dtype=state.mean.dtype)

    # Evaluate along predictive mean +/- node * std_tot (exact for 1-D; fast correlated slice for multi-D)
    y_pts = pred.mean[None, :] + nodes[:, None] * std_tot[None, :]  # (5, out_dim)

    def _cond_ent(y_hyp: Array) -> Array:
        st_hyp = update_bayesian_linear_head(state, x, y_hyp, config)
        res_hyp = gaussian_bmr_posterior(
            st_hyp, config, reduced_prior_precs, model_log_priors=model_log_priors,
        )
        return res_hyp.entropy

    cond_ents = jax.vmap(_cond_ent)(y_pts)
    return jnp.maximum(base.entropy - jnp.sum(weights * cond_ents), 0.0)


# --------------------------------------------------------------------------- #
# GraphModel & Tier-3 Memory Integration Helpers
# --------------------------------------------------------------------------- #

def extract_graph_features(states: Mapping[str, Array], feature_nodes: Sequence[str]) -> Array:
    """Flatten and concatenate selected `GraphModel` node states into a 1-D feature vector."""
    if not feature_nodes:
        raise ValueError("feature_nodes must be non-empty")
    return jnp.concatenate([jnp.reshape(states[n], (-1,)) for n in feature_nodes])


def init_bayesian_head_for_graph(
    model,
    feature_nodes: Sequence[str],
    out_dim: int,
    config: BayesianHeadConfig = BayesianHeadConfig(),
    *,
    dtype=jnp.float32,
) -> Tuple[BayesianLinearHeadState, BayesianHeadConfig]:
    """Build a `BayesianLinearHeadState` sized automatically from `model.config`."""
    in_dim = sum(int(prod(model.config.spec(n).shape)) for n in feature_nodes)
    return init_bayesian_linear_head(in_dim, out_dim, config, dtype=dtype)


def epistemic_write_gate(pred: BayesianPrediction, threshold: float = 0.25) -> Tuple[Array, Array]:
    """Compute a bounded epistemic novelty ratio $h / (1 + h) \\in [0, 1)$ and boolean
    write decision for Tier-3 `W-MCAHN` gating.

    Unlike raw MSE surprise (which fires on irreducible aleatoric sensor noise),
    `epistemic_ratio` fires ONLY along under-observed feature directions where
    parameter uncertainty $h(\\mathbf{x}) = \\tilde{\\mathbf{x}}^\\top \\mathbf{V}\\tilde{\\mathbf{x}}$ is high.
    """
    ratio = pred.leverage / (1.0 + pred.leverage)
    return ratio, ratio >= threshold
