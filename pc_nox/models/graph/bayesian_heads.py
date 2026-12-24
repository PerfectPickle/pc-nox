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
from jax.scipy.special import digamma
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
            # P_prior = gamma_eff * P + (1 - gamma_eff) * diag(lam_vec) >= diag(lam_vec)
            # m_prior = P_prior^{-1} (gamma_eff * P * m_old)  (contractive -> prevents TD blowup!)
            eye = jnp.eye(feat_dim, dtype=feat.dtype)
            p_prior = gamma_eff * state.prec_mat + (1.0 - gamma_eff) * jnp.diag(lam_vec)
            p_prior = 0.5 * (p_prior + p_prior.T)
            p_reg = p_prior + jitter * eye
            rhs_mean = gamma_eff * jnp.matmul(state.prec_mat, state.mean.T, precision=_HI)  # (D, O)
            rhs_all = jnp.concatenate([feat[:, None], rhs_mean], axis=1)                    # (D, 1 + O)
            sol_all = jnp.linalg.solve(p_reg, rhs_all)
            u = sol_all[:, 0]
            mean_prior = sol_all[:, 1:].T                                                   # (O, D)
            err = y_flat - jnp.matmul(mean_prior, feat, precision=_HI)
            h = jnp.maximum(jnp.dot(feat, u, precision=_HI), 0.0)
            s = 1.0 + h
            k_gain = u / s
            new_prec_mat = p_prior + jnp.outer(feat, feat)
            new_prec_mat = 0.5 * (new_prec_mat + new_prec_mat.T)
            new_cov = jnp.linalg.solve(new_prec_mat + jitter * eye, eye)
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
        # Exact prior-anchored mean shrinkage via Woodbury: m_prior = P_prior^{-1} (gamma * P_old * m_old)
        def _shrink_row(m_row: Array) -> Array:
            p_old_m = state.diag_prec * m_row + jnp.matmul(
                state.lr_factors, jnp.matmul(state.lr_factors.T, m_row, precision=_HI), precision=_HI,
            )
            return _woodbury_apply(d_prior, u_prior, gamma_eff * p_old_m, jitter)

        mean_prior = jax.vmap(_shrink_row)(state.mean)
        err = y_flat - jnp.matmul(mean_prior, feat, precision=_HI)
        u = _woodbury_apply(d_prior, u_prior, feat, jitter)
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
