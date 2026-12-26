r"""graph/discrete_aif.py

Orthogonal, Topology-Agnostic Nonparametric Discrete Active Inference Layer
for `pc-nox` (`GraphModel`).

Designed as pure, composable Equinox PyTrees (`eqx.Module` / `NamedTuple`) with
static JAX array shapes (`active_mask: Array[M_max]`, zero XLA recompilation)
that operate cleanly over ANY continuous feature stream — whether from deep
dense traced `tPC-H` hierarchies, conv + deep dense traced stacks, multimodal
multi-tail graphs, or external pretrained modality backbones:

1. **Expanding Generative Latent rMM (`ExpandingRegimeState` — AXIOM + DP-Cache + Pillars 1–2):**
   - Fixed-cap truncated stick-breaking online CRP expansion (`active_mask`) with
     diagonal Normal–Inverse-Gamma (Diag-NIG) continuous receptive fields
     ($\mathcal{O}(M_{\max} D)$, quadratic boundaries, optional Pillar-1 precision
     weighting) and batched conjugate Dirichlet rows over `(action, outcome, next_cluster)`.
   - Prior-anchored exponential forgetting tracks online `tPC-H` representation drift.
   - Replay-free **ancestral-sampling BMR consolidation** (`bmr_consolidate_regimes`)
     using exact prior-subtracted sufficient-statistic merges
     $\eta_{k_1 \cup k_2} = \eta_{k_1} + \eta_{k_2} - \eta_0$, guarded by a minimum
     visit count `bmr_min_visits` (fixing AXIOM's premature `Cross` IG collapse).
   - Descending soft precision-weighted `external_priors` bridge (`regime_to_external_prior`).

2. **Online Soft-Belief Macro-SR Graph (`MacroSRState` — Hierarchical SR-AIF + Epistemic AIF):**
   - Learns soft online macro-transitions $T_{\text{macro}} \leftarrow (1-\eta) T_{\text{macro}}
     + \eta\, q_{t-1} q_t^\top$ (preserving POMDP belief uncertainty — no MAP collapse)
     and solves exact tiny-matrix macro-SR $M_{\text{macro}} = (I - \gamma_{\text{macro}}
     \tilde{T}_{\text{macro}})^{-1}$ inside `jax.jit` (eliminating $\gamma^N$ vanishing gradients).
   - Uses **mean** (not sum — fixing Rangarajan & Rao Eq. 28's cluster-size bias)
     per-cluster pragmatic utility minus ambiguity plus macro-level epistemic novelty,
     enabling instant zero-shot goal replanning and subgoal routing.
   - Ports Appendix 2's visitation-confidence-weighted SR + RBF affinity blend
     (`blended_sr_rbf_affinity`) for online super-node coarsening.

3. **APC Option Hypernetwork Modulator (`OptionModulatedPolicy`) & Pezzato Retry POMDP (`RetryPomdpState`):**
   - Bounded FiLM option modulator ($H_a$) generating reusable local-frame policies
     with surprise-gated adaptive termination (fixing APC's fixed-$T_1$ clock).
   - Lightweight discrete Retry POMDP supervisor backed by Pillar-2 conjugate
     `DirichletSwitchState` for online failure recovery + Dirichlet Novelty exploration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import digamma, gammaln
from jaxtyping import Array, PRNGKeyArray

from .bayesian_heads import (
    DirichletSwitchConfig,
    DirichletSwitchState,
    dirichlet_switch_ig,
    extract_graph_features,
    init_dirichlet_switch,
    update_dirichlet_switch,
)

_HI = jax.lax.Precision.HIGHEST


# --------------------------------------------------------------------------- #
# 1. Expanding Generative Latent rMM (AXIOM + DP-Cache + Conjugate Bayes)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ExpandingRegimeConfig:
    """Static, hashable configuration for `ExpandingRegimeState`.

    Attributes:
        max_clusters: Static JAX capacity ceiling $M_{\\max}$ (active count grows
            organically from 0 up to $M_{\\max}$ via `active_mask`).
        num_actions: Number of discrete actions modeled in the generative switch.
        num_outcomes: Number of discrete outcome/event bins (e.g. shock/neutral/reward).
        spawn_ll_threshold: Per-dimension average log-likelihood threshold $\\tau_{\\text{spawn}}$
            below which a surprising observation spawns a new cluster (dimension-normalised
            so it transfers cleanly across latent dimensions $D$!).
        prior_kappa: Initial NIG mean pseudo-count $\\kappa_0$.
        prior_alpha: Initial NIG Gamma shape $\\alpha_0 > 1$.
        prior_beta: Initial NIG Gamma rate $\\beta_0 > 0$ (sets initial expected variance $\\beta_0/(\\alpha_0 - 1)$).
        init_spawn_var: Initial per-dimension variance assigned to a newly spawned cluster.
        dir_action_prior: Dirichlet concentration prior for action factor.
        dir_outcome_prior: Dirichlet concentration prior for outcome/event factor.
        dir_next_prior: Dirichlet concentration prior for cluster-to-cluster transitions.
        forgetting: Exponential forgetting factor $\\gamma \\in (0, 1]$ on cluster stats
            (tracks slow online `tPC-H` representation drift; `1.0` = stationary Bayes).
        utility_ema_decay: EMA rate for per-cluster mean utility tracking.
        bmr_min_visits: Minimum cluster visit count $N_{\\min}$ required before a cluster
            may participate in BMR merging (prevents AXIOM's premature `Cross` IG collapse).
        bmr_elbo_margin: Minimum ELBO improvement $\\Delta L > \\epsilon_{\\text{BMR}}$
            required to accept a BMR cluster merge.
        bmr_feature_kl_max: Maximum symmetric Gaussian KL (per dimension) for proposing
            a merge pair.
    """
    max_clusters: int = 64
    num_actions: int = 4
    num_outcomes: int = 3
    spawn_ll_threshold: float = -2.8
    prior_kappa: float = 0.5
    prior_alpha: float = 2.5
    prior_beta: float = 0.75
    init_spawn_var: float = 0.5
    dir_action_prior: float = 0.5
    dir_outcome_prior: float = 0.5
    dir_next_prior: float = 0.25
    forgetting: float = 0.995
    utility_ema_decay: float = 0.1
    bmr_min_visits: float = 5.0
    bmr_elbo_margin: float = 0.0
    bmr_feature_kl_max: float = 1.5

    def __post_init__(self):
        if self.max_clusters < 2:
            raise ValueError(f"max_clusters must be >= 2, got {self.max_clusters}")
        if self.num_actions < 1 or self.num_outcomes < 2:
            raise ValueError("num_actions must be >= 1 and num_outcomes >= 2")
        if self.prior_alpha <= 1.0 or self.prior_beta <= 0.0 or self.init_spawn_var <= 0.0:
            raise ValueError("prior_alpha must be > 1, prior_beta > 0, init_spawn_var > 0")
        if not (0.0 < self.forgetting <= 1.0):
            raise ValueError(f"forgetting must be in (0, 1], got {self.forgetting!r}")


class ExpandingRegimeState(eqx.Module):
    """Static-shape nonparametric generative rMM PyTree (Diag-NIG + batched Dirichlet)."""
    active_mask: Array      # (M,) bool
    mean: Array             # (M, D) continuous cluster centroids
    kappa: Array            # (M,) NIG mean precision pseudo-counts
    alpha_nig: Array        # (M, D) NIG Gamma shape
    beta_nig: Array         # (M, D) NIG Gamma rate
    dir_action: Array       # (M, A) Dirichlet action counts
    dir_outcome: Array      # (M, K_out) Dirichlet outcome/event counts
    dir_next: Array         # (M, M) Dirichlet transition counts to next cluster
    cluster_counts: Array   # (M,) effective visit counts
    cluster_utility: Array  # (M,) running mean pragmatic utility per cluster
    alloc_temp: Array       # () allocation-rate temperature EMA (DP-Cache style)
    steps: Array            # () int32 total updates


class RegimeInferenceResult(NamedTuple):
    """Soft POMDP belief and missing-variable generative readout from `ExpandingRegimeState`."""
    belief: Array                  # (M,) soft posterior q(s_t) masked by active_mask
    per_dim_ll: Array              # (M,) per-dimension average expected log-likelihood
    max_per_dim_ll: Array          # () highest active per-dim log-likelihood
    best_idx: Array                # () int32 MAP active cluster index
    expected_outcome_probs: Array  # (K_out,) predictive outcome mixture sum_m q(m) E[p(o|m)]
    outcome_param_ig: Array        # () exact expected Dirichlet Parameter IG across belief
    next_belief_pred: Array        # (M,) predictive next-cluster belief sum_m q(m) E[p(s'|m)]


def auto_gaussian_spawn_threshold(init_var: float, *, z_sigma: float = 2.15) -> float:
    r"""Exact per-dimension Gaussian log-density at a standardised distance of `z_sigma` stds:

    $$\tau_{\text{ll}}(\sigma_0^2, z) = -\frac{1}{2}\Big(\ln(2\pi \sigma_0^2) + z^2\Big).$$

    Eliminates arbitrary log-likelihood magic numbers across latent scales.
    """
    v = max(float(init_var), 1e-6)
    z = max(float(z_sigma), 0.5)
    return float(-0.5 * (math.log(2.0 * math.pi * v) + z * z))


def auto_expanding_regime_config(
    feat_dim: int,
    *,
    num_actions: int = 2,
    num_outcomes: int = 3,
    max_clusters: Optional[int] = None,
    max_delay: float = 20.0,
    init_spawn_var: float = 0.5,
    z_sigma: float = 2.15,
) -> ExpandingRegimeConfig:
    """Analytically derive `ExpandingRegimeConfig` from feature dimension, horizon & variance scale.

    - `max_clusters`: `clamp(4 * int(sqrt(feat_dim)) + 16, 32, 128)` when `None`.
    - `spawn_ll_threshold`: exact Gaussian tail quantile `auto_gaussian_spawn_threshold(init_spawn_var, z_sigma)`.
    - `forgetting`: matched to slow drift timescale `1 - 1 / clip(10 * max_delay, 50, 500)`.
    """
    d = max(int(feat_dim), 1)
    m_cap = (
        int(min(128, max(32, 4 * int(math.sqrt(d)) + 16)))
        if max_clusters is None
        else max(2, int(max_clusters))
    )
    spawn_th = auto_gaussian_spawn_threshold(init_spawn_var, z_sigma=z_sigma)
    tau_forget = min(500.0, max(50.0, 10.0 * float(max(max_delay, 1.0))))
    forgetting = float(1.0 - 1.0 / tau_forget)
    return ExpandingRegimeConfig(
        max_clusters=m_cap,
        num_actions=max(1, int(num_actions)),
        num_outcomes=max(2, int(num_outcomes)),
        spawn_ll_threshold=spawn_th,
        init_spawn_var=float(init_spawn_var),
        forgetting=forgetting,
    )


def init_expanding_regime(
    feat_dim: int,
    config: ExpandingRegimeConfig = ExpandingRegimeConfig(),
    *,
    dtype=jnp.float32,
) -> ExpandingRegimeState:
    """Initialise an empty static-capacity `ExpandingRegimeState` (`active_mask` all False)."""
    M = int(config.max_clusters)
    D = int(feat_dim)
    if D < 1:
        raise ValueError(f"feat_dim must be >= 1, got {feat_dim}")
    return ExpandingRegimeState(
        active_mask=jnp.zeros((M,), dtype=jnp.bool_),
        mean=jnp.zeros((M, D), dtype=dtype),
        kappa=jnp.full((M,), float(config.prior_kappa), dtype=dtype),
        alpha_nig=jnp.full((M, D), float(config.prior_alpha), dtype=dtype),
        beta_nig=jnp.full((M, D), float(config.prior_beta), dtype=dtype),
        dir_action=jnp.full((M, int(config.num_actions)), float(config.dir_action_prior), dtype=dtype),
        dir_outcome=jnp.full((M, int(config.num_outcomes)), float(config.dir_outcome_prior), dtype=dtype),
        dir_next=jnp.full((M, M), float(config.dir_next_prior), dtype=dtype),
        cluster_counts=jnp.zeros((M,), dtype=dtype),
        cluster_utility=jnp.zeros((M,), dtype=dtype),
        alloc_temp=jnp.asarray(0.0, dtype=dtype),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def _diag_nig_expected_ll(
    state: ExpandingRegimeState,
    x: Array,
    precision: Optional[Array] = None,
) -> Tuple[Array, Array]:
    r"""Variational expected log-likelihood $\mathbb{E}_{q(\mu,\tau)}[\log \mathcal{N}(x;\mu,\tau^{-1})]$
    per cluster `(M,)` (both total and dimension-normalised).

    If Pillar-1 heteroscedastic `precision` `(D,)` is supplied, effective per-dimension
    precision scales harmonically as $\tau_{\text{eff}} = \frac{\tau_m \pi_x}{\tau_m + \pi_x}$.
    """
    D = x.shape[0]
    diff = x[None, :] - state.mean                                         # (M, D)
    e_tau = state.alpha_nig / jnp.maximum(state.beta_nig, 1e-6)            # (M, D)
    if precision is not None:
        pi_x = jnp.maximum(jnp.reshape(jnp.asarray(precision, dtype=x.dtype), (D,)), 1e-6)
        e_tau_eff = (e_tau * pi_x[None, :]) / (e_tau + pi_x[None, :])
        e_log_tau = jnp.log(jnp.maximum(e_tau_eff, 1e-8))
    else:
        e_tau_eff = e_tau
        e_log_tau = digamma(jnp.maximum(state.alpha_nig, 1e-4)) - jnp.log(jnp.maximum(state.beta_nig, 1e-6))

    inv_kappa = 1.0 / jnp.maximum(state.kappa, 1e-4)[:, None]              # (M, 1)
    ll_per_dim = 0.5 * (e_log_tau - math.log(2.0 * math.pi) - e_tau_eff * (diff * diff) - inv_kappa)
    total_ll = jnp.sum(ll_per_dim, axis=-1)                                # (M,)
    mean_ll = total_ll / float(D)
    return total_ll, mean_ll


def infer_regime_belief(
    state: ExpandingRegimeState,
    feat: Array,
    config: ExpandingRegimeConfig = ExpandingRegimeConfig(),
    *,
    precision: Optional[Array] = None,
    action_idx: Optional[Array] = None,
    temperature: float = 1.0,
) -> RegimeInferenceResult:
    """Compute soft POMDP cluster belief $q(s_t)$ and missing-variable generative readouts."""
    x = jnp.reshape(jnp.asarray(feat, dtype=state.mean.dtype), (-1,))
    has_any = jnp.any(state.active_mask)

    total_ll, mean_ll = _diag_nig_expected_ll(state, x, precision=precision)

    # Stick-breaking / count log prior over active clusters
    count_sum = jnp.maximum(jnp.sum(jnp.where(state.active_mask, state.cluster_counts + 0.5, 0.0)), 1e-6)
    log_pi = jnp.log(jnp.maximum(state.cluster_counts + 0.5, 1e-6) / count_sum)
    joint_log = total_ll + log_pi

    if action_idx is not None:
        a_i = jnp.asarray(action_idx, dtype=jnp.int32)
        da = jnp.maximum(state.dir_action, 1e-6)
        log_pa = digamma(da[:, a_i]) - digamma(jnp.sum(da, axis=-1))
        joint_log = joint_log + log_pa

    masked_logits = jnp.where(state.active_mask, joint_log / max(float(temperature), 1e-4), -1e9)
    belief = jnp.where(has_any, jax.nn.softmax(masked_logits), jnp.zeros_like(total_ll))

    masked_mean_ll = jnp.where(state.active_mask, mean_ll, -1e9)
    best_idx = jnp.argmax(masked_mean_ll).astype(jnp.int32)
    max_per_dim_ll = jnp.where(has_any, masked_mean_ll[best_idx], jnp.asarray(-1e9, dtype=x.dtype))

    # Missing-variable readout: expected outcome distribution & exact Dirichlet IG
    out_probs_m = state.dir_outcome / jnp.maximum(jnp.sum(state.dir_outcome, axis=-1, keepdims=True), 1e-8)
    expected_outcome_probs = jnp.where(
        has_any,
        jnp.matmul(belief, out_probs_m, precision=_HI),
        jnp.full((config.num_outcomes,), 1.0 / config.num_outcomes, dtype=x.dtype),
    )

    out_dir_state = DirichletSwitchState(counts=state.dir_outcome)
    outcome_param_ig = jnp.where(
        has_any,
        dirichlet_switch_ig(out_dir_state, context_weights=belief),
        jnp.asarray(0.0, dtype=x.dtype),
    )

    # Predictive next-cluster belief over active clusters
    next_masked = jnp.where(state.active_mask[None, :], state.dir_next, 0.0)
    next_row_sum = jnp.maximum(jnp.sum(next_masked, axis=-1, keepdims=True), 1e-8)
    next_probs_m = next_masked / next_row_sum
    next_belief_pred = jnp.where(has_any, jnp.matmul(belief, next_probs_m, precision=_HI), jnp.zeros_like(belief))

    return RegimeInferenceResult(
        belief=belief,
        per_dim_ll=mean_ll,
        max_per_dim_ll=max_per_dim_ll,
        best_idx=best_idx,
        expected_outcome_probs=expected_outcome_probs,
        outcome_param_ig=outcome_param_ig,
        next_belief_pred=next_belief_pred,
    )


def update_expanding_regime(
    state: ExpandingRegimeState,
    feat: Array,
    config: ExpandingRegimeConfig = ExpandingRegimeConfig(),
    *,
    action_idx: Optional[Array] = None,
    outcome_probs: Optional[Array] = None,
    utility: Array = jnp.asarray(0.0),
    prev_belief: Optional[Array] = None,
    precision: Optional[Array] = None,
    should_update: Array = jnp.asarray(True),
) -> Tuple[ExpandingRegimeState, RegimeInferenceResult, Array]:
    r"""Online $B = 1$ CRP expansion + conjugate natural-gradient update for `ExpandingRegimeState`.

    1. Runs `infer_regime_belief` to evaluate per-dimension expected log-likelihood.
    2. **Branchless static-shape expansion (AXIOM Alg. 1):** If no cluster is active
       or `max_per_dim_ll < config.spawn_ll_threshold` (and a free slot exists in
       `~active_mask`), spawns slot `new_idx = jnp.argmin(active_mask)` directly at
       `feat` with variance `config.init_spawn_var` and hard belief `one_hot(new_idx)`.
    3. **Conjugate Diag-NIG + Dirichlet update (AXIOM Eqs. 37–39):** Updates cluster
       sufficient statistics smoothly using soft belief $q(s_t)$ and prior-anchored
       forgetting $\gamma$, tracking slow online `tPC-H` drift while capturing
       novel discrete regimes/events in 1 shot.

    Returns:
        `(new_state, inference_result, spawned_bool)`.
    """
    dtype = state.mean.dtype
    x = jnp.reshape(jnp.asarray(feat, dtype=dtype), (-1,))
    M, D = state.mean.shape
    upd_gate = jnp.asarray(should_update, dtype=jnp.bool_)

    inf = infer_regime_belief(state, x, config, precision=precision, action_idx=action_idx)
    has_any = jnp.any(state.active_mask)
    has_free = jnp.any(~state.active_mask)
    spawned = upd_gate & has_free & ((~has_any) | (inf.max_per_dim_ll < float(config.spawn_ll_threshold)))
    new_idx = jnp.argmin(state.active_mask).astype(jnp.int32)

    # Initialise newly spawned slot directly on surprising token (1-shot event capture)
    spawn_alpha = jnp.full((D,), float(config.prior_alpha) + 0.5, dtype=dtype)
    spawn_beta = jnp.full((D,), float(config.init_spawn_var) * (float(config.prior_alpha) - 0.5), dtype=dtype)
    active_after = jnp.where(spawned, state.active_mask.at[new_idx].set(True), state.active_mask)
    mean_base = jnp.where(spawned, state.mean.at[new_idx].set(x), state.mean)
    kappa_base = jnp.where(spawned, state.kappa.at[new_idx].set(float(config.prior_kappa) + 1.0), state.kappa)
    alpha_base = jnp.where(spawned, state.alpha_nig.at[new_idx].set(spawn_alpha), state.alpha_nig)
    beta_base = jnp.where(spawned, state.beta_nig.at[new_idx].set(spawn_beta), state.beta_nig)
    counts_base = jnp.where(spawned, state.cluster_counts.at[new_idx].set(1.0), state.cluster_counts)
    util_base = jnp.where(
        spawned,
        state.cluster_utility.at[new_idx].set(jnp.asarray(utility, dtype=dtype)),
        state.cluster_utility,
    )

    # Effective soft belief for M-step: hard one-hot on spawned slot, else soft inferred belief
    r = jnp.where(spawned, jax.nn.one_hot(new_idx, M, dtype=dtype), inf.belief)

    # Conjugate Diag-NIG update for non-spawned updates (skip double-counting on spawned step)
    gamma = float(config.forgetting)
    r_upd = jnp.where(spawned, jnp.zeros_like(r), r)
    eff_gamma = 1.0 - (1.0 - gamma) * r_upd

    # Prior-anchored forgetting on sufficient counts before adding soft observation r_upd
    k_prev = eff_gamma * kappa_base + (1.0 - eff_gamma) * float(config.prior_kappa)
    k_new = k_prev + r_upd
    diff = x[None, :] - mean_base
    mean_new = mean_base + (r_upd / jnp.maximum(k_new, 1e-6))[:, None] * diff

    a_prev = eff_gamma[:, None] * alpha_base + (1.0 - eff_gamma[:, None]) * float(config.prior_alpha)
    b_prev = eff_gamma[:, None] * beta_base + (1.0 - eff_gamma[:, None]) * float(config.prior_beta)
    alpha_new = a_prev + 0.5 * r_upd[:, None]
    beta_new = b_prev + 0.5 * (r_upd * k_prev / jnp.maximum(k_new, 1e-6))[:, None] * (diff * diff)

    counts_new = eff_gamma * counts_base + r_upd

    # Running MEAN utility per cluster (fixes Rangarajan & Rao Eq. 28 sum-aggregation bias)
    u_val = jnp.asarray(utility, dtype=dtype)
    u_lr = jnp.maximum(float(config.utility_ema_decay), 1.0 / jnp.maximum(counts_new, 1.0)) * r_upd
    util_new = (1.0 - u_lr) * util_base + u_lr * u_val

    # Dirichlet action, outcome, and cluster-transition updates (always applied using r)
    eff_gamma_dir = 1.0 - (1.0 - gamma) * r[:, None]
    if action_idx is not None:
        a_oh = jax.nn.one_hot(jnp.asarray(action_idx, dtype=jnp.int32), int(config.num_actions), dtype=dtype)
        dir_act_new = (
            eff_gamma_dir * state.dir_action
            + (1.0 - eff_gamma_dir) * float(config.dir_action_prior)
            + jnp.outer(r, a_oh)
        )
    else:
        dir_act_new = state.dir_action

    if outcome_probs is not None:
        op = jnp.reshape(jnp.asarray(outcome_probs, dtype=dtype), (int(config.num_outcomes),))
        dir_out_new = (
            eff_gamma_dir * state.dir_outcome
            + (1.0 - eff_gamma_dir) * float(config.dir_outcome_prior)
            + jnp.outer(r, op)
        )
    else:
        dir_out_new = state.dir_outcome

    if prev_belief is not None:
        pb = jnp.reshape(jnp.asarray(prev_belief, dtype=dtype), (M,))
        eff_g_tr = 1.0 - (1.0 - gamma) * pb[:, None]
        dir_next_new = (
            eff_g_tr * state.dir_next
            + (1.0 - eff_g_tr) * float(config.dir_next_prior)
            + jnp.outer(pb, r)
        )
    else:
        dir_next_new = state.dir_next

    o_t = jnp.where(spawned, 1.0, 0.0).astype(dtype)
    new_temp = 0.95 * state.alloc_temp + 0.05 * o_t

    updated = ExpandingRegimeState(
        active_mask=active_after,
        mean=mean_new,
        kappa=k_new,
        alpha_nig=alpha_new,
        beta_nig=beta_new,
        dir_action=dir_act_new,
        dir_outcome=dir_out_new,
        dir_next=dir_next_new,
        cluster_counts=counts_new,
        cluster_utility=util_new,
        alloc_temp=new_temp,
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )
    final_state = jax.tree_util.tree_map(lambda a, b: jnp.where(upd_gate, a, b), updated, state)

    # Re-evaluate belief if a new slot spawned so caller receives accurate current belief
    out_inf = RegimeInferenceResult(
        belief=r,
        per_dim_ll=inf.per_dim_ll,
        max_per_dim_ll=inf.max_per_dim_ll,
        best_idx=jnp.where(spawned, new_idx, inf.best_idx),
        expected_outcome_probs=inf.expected_outcome_probs,
        outcome_param_ig=inf.outcome_param_ig,
        next_belief_pred=inf.next_belief_pred,
    )
    return final_state, out_inf, spawned


def _log_mvbeta_row(a: Array) -> Array:
    a_s = jnp.maximum(a, 1e-6)
    return jnp.sum(gammaln(a_s), axis=-1) - gammaln(jnp.sum(a_s, axis=-1))


def bmr_consolidate_regimes(
    state: ExpandingRegimeState,
    config: ExpandingRegimeConfig = ExpandingRegimeConfig(),
    *,
    max_merges: int = 8,
) -> Tuple[ExpandingRegimeState, Array]:
    r"""Replay-free Bayesian Model Reduction (BMR) cluster consolidation (AXIOM Alg. 2).

    Runs periodically (as a separate JIT-compiled "sleep" consolidation pass, zero
    replay buffer needed):
      1. Considers active pairs $(k_1, k_2)$ where BOTH exceed `config.bmr_min_visits`
         (fixing AXIOM's premature `Cross` BMR-vs-IG collapse!).
      2. Computes pairwise symmetric Gaussian KL divergence (per dimension) between
         Diag-NIG cluster distributions and selects the closest eligible pair.
      3. Evaluates the exact closed-form Dirichlet-Multinomial predictive ELBO change
         for merging their outcome counts via prior-subtracted natural-parameter
         addition $\eta_{1 \cup 2} = \eta_1 + \eta_2 - \eta_0$:
         $$\Delta L = \big[\ln\mathcal{B}(a_1 + a_2 - a_0) - \ln\mathcal{B}(a_0)\big]
           - \big[\ln\mathcal{B}(a_1) + \ln\mathcal{B}(a_2) - 2\ln\mathcal{B}(a_0)\big]$$
      4. If symmetric feature KL $\le$ `config.bmr_feature_kl_max` AND $\Delta L \ge$
         `config.bmr_elbo_margin`, merges $k_2$ into $k_1$ (exact prior-subtracted
         NIG + Dirichlet natural parameters) and deactivates $k_2$ (`active_mask[k_2] = False`)
         so static JAX capacity is recycled indefinitely.

    Returns:
        `(consolidated_state, n_merged)` where `n_merged` is an `int32` count.
    """
    M, D = state.mean.shape
    dtype = state.mean.dtype
    a0_out = jnp.full((int(config.num_outcomes),), float(config.dir_outcome_prior), dtype=dtype)
    a0_act = jnp.full((int(config.num_actions),), float(config.dir_action_prior), dtype=dtype)
    a0_nxt = jnp.full((M,), float(config.dir_next_prior), dtype=dtype)
    logb_a0 = _log_mvbeta_row(a0_out)
    triu_mask = jnp.triu(jnp.ones((M, M), dtype=jnp.bool_), k=1)

    def _merge_one(carry, _):
        st, merged_count = carry
        eligible = st.active_mask & (st.cluster_counts >= float(config.bmr_min_visits))
        pair_elig = eligible[:, None] & eligible[None, :] & triu_mask

        # Per-dimension symmetric Gaussian KL between active clusters (M, M)
        var = jnp.maximum(st.beta_nig / jnp.maximum(st.alpha_nig - 1.0, 0.5), 1e-4)  # (M, D)
        diff_sq = (st.mean[:, None, :] - st.mean[None, :, :]) ** 2                    # (M, M, D)
        kl_12 = 0.5 * jnp.mean(
            var[:, None, :] / var[None, :, :] + diff_sq / var[None, :, :] - 1.0
            + jnp.log(var[None, :, :] / var[:, None, :]),
            axis=-1,
        )
        sym_kl = 0.5 * (kl_12 + kl_12.T)

        masked_kl = jnp.where(pair_elig, sym_kl, 1e9)
        flat_best = jnp.argmin(masked_kl)
        k1 = (flat_best // M).astype(jnp.int32)
        k2 = (flat_best % M).astype(jnp.int32)
        best_kl = masked_kl[k1, k2]

        # Exact closed-form Dirichlet-Multinomial BMR log-evidence delta on outcome distributions
        a1 = st.dir_outcome[k1]
        a2 = st.dir_outcome[k2]
        a_merged = jnp.maximum(a1 + a2 - a0_out, 1e-6)
        # Note: ln p(D1 + D2 | single cluster) - [ln p(D1 | c1) + ln p(D2 | c2)]
        elbo_delta = (_log_mvbeta_row(a_merged) - logb_a0) - (
            (_log_mvbeta_row(a1) - logb_a0) + (_log_mvbeta_row(a2) - logb_a0)
        )

        accept = (
            pair_elig[k1, k2]
            & (best_kl <= float(config.bmr_feature_kl_max))
            & (elbo_delta >= float(config.bmr_elbo_margin))
        )

        # Prior-subtracted exact Diag-NIG sufficient-statistic merge
        k0 = float(config.prior_kappa)
        al0 = float(config.prior_alpha)
        be0 = float(config.prior_beta)
        n1 = jnp.maximum(st.kappa[k1] - k0, 1e-6)
        n2 = jnp.maximum(st.kappa[k2] - k0, 1e-6)
        n_tot = n1 + n2
        k_new = k0 + n_tot
        mu1, mu2 = st.mean[k1], st.mean[k2]
        mu_new = (n1 * mu1 + n2 * mu2) / n_tot
        al_new = jnp.maximum(st.alpha_nig[k1] + st.alpha_nig[k2] - al0, al0 + 0.5)
        # Parallel-axis variance term when combining two empirical means
        be_new = jnp.maximum(
            st.beta_nig[k1] + st.beta_nig[k2] - be0 + 0.5 * (n1 * n2 / n_tot) * ((mu1 - mu2) ** 2),
            1e-4,
        )

        c1, c2 = st.cluster_counts[k1], st.cluster_counts[k2]
        c_new = c1 + c2
        u_new = (c1 * st.cluster_utility[k1] + c2 * st.cluster_utility[k2]) / jnp.maximum(c_new, 1e-6)

        da_new = jnp.maximum(st.dir_action[k1] + st.dir_action[k2] - a0_act, 1e-6)
        dn_new = jnp.maximum(st.dir_next[k1] + st.dir_next[k2] - a0_nxt, 1e-6)

        # Redirect incoming transitions pointing to k2 into k1 and reset k2 to prior
        dir_next_upd = st.dir_next.at[k1].set(dn_new)
        in_col = jnp.maximum(dir_next_upd[:, k1] + dir_next_upd[:, k2] - float(config.dir_next_prior), 1e-6)
        dir_next_upd = dir_next_upd.at[:, k1].set(in_col)
        dir_next_upd = dir_next_upd.at[k2].set(a0_nxt).at[:, k2].set(float(config.dir_next_prior))

        merged_st = ExpandingRegimeState(
            active_mask=st.active_mask.at[k2].set(False),
            mean=st.mean.at[k1].set(mu_new).at[k2].set(jnp.zeros((D,), dtype=dtype)),
            kappa=st.kappa.at[k1].set(k_new).at[k2].set(k0),
            alpha_nig=st.alpha_nig.at[k1].set(al_new).at[k2].set(jnp.full((D,), al0, dtype=dtype)),
            beta_nig=st.beta_nig.at[k1].set(be_new).at[k2].set(jnp.full((D,), be0, dtype=dtype)),
            dir_action=st.dir_action.at[k1].set(da_new).at[k2].set(a0_act),
            dir_outcome=st.dir_outcome.at[k1].set(a_merged).at[k2].set(a0_out),
            dir_next=dir_next_upd,
            cluster_counts=st.cluster_counts.at[k1].set(c_new).at[k2].set(0.0),
            cluster_utility=st.cluster_utility.at[k1].set(u_new).at[k2].set(0.0),
            alloc_temp=st.alloc_temp,
            steps=st.steps,
        )
        next_st = jax.tree_util.tree_map(lambda a, b: jnp.where(accept, a, b), merged_st, st)
        next_cnt = merged_count + jnp.where(accept, 1, 0).astype(jnp.int32)
        return (next_st, next_cnt), None

    (final_st, total_merged), _ = jax.lax.scan(
        _merge_one, (state, jnp.asarray(0, dtype=jnp.int32)), jnp.arange(int(max_merges)),
    )
    return final_st, total_merged


def regime_to_external_prior(
    state: ExpandingRegimeState,
    target_belief: Array,
    latent_nodes: Sequence[str],
    node_shapes: Mapping[str, Tuple[int, ...]],
    *,
    prior_precision: float = 1.0,
) -> Dict[str, Tuple[Array, Array]]:
    """Convert a discrete regime belief / subgoal distribution into soft `external_priors`
    for `GraphModel.settle_scan`, unpacking the expected continuous prototype across `latent_nodes`."""
    tb = jnp.reshape(jnp.asarray(target_belief, dtype=state.mean.dtype), (-1,))
    proto = jnp.matmul(tb, state.mean, precision=_HI)  # (D,)
    priors: Dict[str, Tuple[Array, Array]] = {}
    offset = 0
    prec_arr = jnp.asarray(prior_precision, dtype=state.mean.dtype)
    for name in latent_nodes:
        shape = tuple(node_shapes[name])
        size = int(math.prod(shape))
        priors[name] = (jnp.reshape(proto[offset : offset + size], shape), prec_arr)
        offset += size
    return priors


# --------------------------------------------------------------------------- #
# 2. Online Soft-Belief Macro-SR Graph (Hierarchical SR-AIF + Epistemic AIF)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MacroSRConfig:
    """Static, hashable configuration for `MacroSRState`."""
    max_clusters: int = 64
    gamma_macro: float = 0.90
    trans_ema: float = 0.08
    stat_ema: float = 0.10
    dirichlet_smooth: float = 1e-3
    min_transition_prob: float = 0.10

    def __post_init__(self):
        if self.max_clusters < 2:
            raise ValueError(f"max_clusters must be >= 2, got {self.max_clusters}")
        if not (0.0 <= self.gamma_macro < 1.0):
            raise ValueError(f"gamma_macro must be in [0, 1), got {self.gamma_macro!r}")
        if not (0.0 < self.trans_ema <= 1.0 and 0.0 < self.stat_ema <= 1.0):
            raise ValueError("trans_ema and stat_ema must be in (0, 1]")


class MacroSRState(eqx.Module):
    """Online soft-belief macro-transition & utility/ambiguity graph (pure JAX PyTree)."""
    trans_counts: Array    # (M, M) soft EMA macro-transition counts
    visitation: Array      # (M,) cumulative soft visitation mass per cluster
    mean_utility: Array    # (M,) running MEAN pragmatic utility per cluster
    mean_ambiguity: Array  # (M,) running MEAN observation ambiguity per cluster
    steps: Array           # () int32


class MacroPlanResult(NamedTuple):
    """Output of exact tiny-matrix Macro-SR Active Inference subgoal planning."""
    macro_values: Array       # (M,) nu_macro = M_macro @ g_macro
    subgoal_probs: Array      # (M,) Boltzmann distribution over reachable neighbor subgoals
    best_subgoal_idx: Array   # () int32 argmax reachable subgoal cluster
    sr_matrix: Array          # (M, M) exact (I - gamma_macro * T_macro)^-1
    transition_matrix: Array  # (M, M) row-normalised T_macro


def auto_macro_sr_config(
    max_clusters: int = 64,
    *,
    max_delay: float = 20.0,
) -> MacroSRConfig:
    """Analytically derive `MacroSRConfig` from cluster ceiling and temporal horizon `max_delay`.

    - `gamma_macro`: `clip(1 - 1 / max(0.5 * max_delay, 4), 0.75, 0.96)`.
    - `min_transition_prob`: `clip(2.0 / max_clusters, 0.05, 0.15)` (prevents soft-belief leakage).
    """
    m_cap = max(2, int(max_clusters))
    eff_h = max(4.0, 0.5 * float(max(max_delay, 1.0)))
    gamma = float(min(0.96, max(0.75, 1.0 - 1.0 / eff_h)))
    min_tp = float(min(0.15, max(0.05, 2.0 / float(m_cap))))
    return MacroSRConfig(
        max_clusters=m_cap,
        gamma_macro=gamma,
        min_transition_prob=min_tp,
    )


def init_macro_sr(
    config: MacroSRConfig = MacroSRConfig(),
    *,
    dtype=jnp.float32,
) -> MacroSRState:
    """Initialise an empty `MacroSRState` of static capacity `config.max_clusters`."""
    M = int(config.max_clusters)
    return MacroSRState(
        trans_counts=jnp.zeros((M, M), dtype=dtype),
        visitation=jnp.zeros((M,), dtype=dtype),
        mean_utility=jnp.zeros((M,), dtype=dtype),
        mean_ambiguity=jnp.zeros((M,), dtype=dtype),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def update_macro_sr(
    sr_state: MacroSRState,
    prev_belief: Array,
    curr_belief: Array,
    active_mask: Array,
    config: MacroSRConfig = MacroSRConfig(),
    *,
    utility: Array = jnp.asarray(0.0),
    ambiguity: Array = jnp.asarray(0.0),
    done: Array = jnp.asarray(False),
) -> MacroSRState:
    """Online $B = 1$ soft-belief update for `MacroSRState` (zero MAP belief collapse).

    Tracks row-wise soft transitions $T \\leftarrow (1-\\eta)T + \\eta\\, q_{t-1} q_t^\\top$
    and **mean** per-cluster utility & ambiguity (fixing Rangarajan & Rao Eq. 28's
    sum-aggregation cluster-size bias). Clears any inactive slots automatically.
    """
    dtype = sr_state.trans_counts.dtype
    vf = jnp.asarray(active_mask, dtype=dtype)
    pair_mask = vf[:, None] * vf[None, :]
    q_prev = jnp.reshape(jnp.asarray(prev_belief, dtype=dtype), (-1,)) * vf
    q_curr = jnp.reshape(jnp.asarray(curr_belief, dtype=dtype), (-1,)) * vf
    not_done = 1.0 - jnp.asarray(done, dtype=dtype)

    # Only decay rows proportional to q_prev so unvisited clusters retain learned edges
    row_lr = float(config.trans_ema) * q_prev * not_done
    new_trans = (
        (1.0 - row_lr[:, None]) * (sr_state.trans_counts * pair_mask)
        + row_lr[:, None] * q_curr[None, :]
    ) * pair_mask

    new_vis = sr_state.visitation * vf + q_curr
    lr_stat = jnp.maximum(float(config.stat_ema), 1.0 / jnp.maximum(new_vis, 1.0)) * q_curr
    new_util = ((1.0 - lr_stat) * sr_state.mean_utility + lr_stat * jnp.asarray(utility, dtype=dtype)) * vf
    new_amb = ((1.0 - lr_stat) * sr_state.mean_ambiguity + lr_stat * jnp.asarray(ambiguity, dtype=dtype)) * vf

    return MacroSRState(
        trans_counts=new_trans,
        visitation=new_vis,
        mean_utility=new_util,
        mean_ambiguity=new_amb,
        steps=sr_state.steps + jnp.asarray(1, dtype=jnp.int32),
    )


def compute_macro_sr_matrix(
    sr_state: MacroSRState,
    active_mask: Array,
    config: MacroSRConfig = MacroSRConfig(),
) -> Tuple[Array, Array]:
    r"""Compute row-normalised $T_{\text{macro}}$ and exact macro-SR
    $M_{\text{macro}} = (I - \gamma_{\text{macro}} T_{\text{macro}})^{-1}$ in microseconds inside `jax.jit`."""
    M = sr_state.trans_counts.shape[0]
    dtype = sr_state.trans_counts.dtype
    vf = jnp.asarray(active_mask, dtype=dtype)
    pair_mask = vf[:, None] * vf[None, :]

    raw = sr_state.trans_counts * pair_mask
    row_sum = jnp.sum(raw, axis=-1, keepdims=True)
    # Rows with zero observed outgoing transitions remain self-absorbing (identity row)
    eye_m = jnp.eye(M, dtype=dtype)
    t_norm = jnp.where(row_sum > 1e-7, raw / jnp.maximum(row_sum, 1e-7), eye_m * vf[:, None])
    # Inactive rows stay strictly zero so they cannot leak value
    t_mat = t_norm * pair_mask

    lhs = eye_m - float(config.gamma_macro) * t_mat
    sr_mat = jnp.linalg.solve(lhs, eye_m)
    sr_mat = sr_mat * pair_mask
    return t_mat, sr_mat


def plan_macro_subgoal(
    sr_state: MacroSRState,
    curr_belief: Array,
    active_mask: Array,
    config: MacroSRConfig = MacroSRConfig(),
    *,
    goal_preferences: Optional[Array] = None,
    epistemic_bonus: Optional[Array] = None,
    w_pragmatic: float = 1.0,
    w_ambiguity: float = 0.2,
    w_epistemic: float = 0.5,
    beta: float = 6.0,
    allow_self_stay: bool = True,
) -> MacroPlanResult:
    r"""Zero-shot long-horizon macro-subgoal planning via exact Macro-SR Active Inference.

    Evaluates $\boldsymbol{\nu}_{\text{macro}} = M_{\text{macro}}\, \bar{\mathbf{g}}_{\text{macro}}$,
    where per-cluster one-step value combines:
      * **Pragmatic preference:** instant zero-shot `goal_preferences` (if supplied) or
        learned `sr_state.mean_utility`.
      * **Ambiguity aversion:** $-w_{\text{ambig}}\,\text{mean\_ambiguity}$.
      * **Macro epistemic novelty:** $+w_{\text{epi}} / \sqrt{\text{visitation} + 1}$
        (or external Pillar-2 `epistemic_bonus`), fixing Rangarajan & Rao's missing epistemic drive.

    Selects the best reachable neighbor subgoal from `curr_belief` via `T_macro` adjacency.
    """
    dtype = sr_state.trans_counts.dtype
    mask = jnp.asarray(active_mask, dtype=jnp.bool_)
    vf = mask.astype(dtype)
    q = jnp.reshape(jnp.asarray(curr_belief, dtype=dtype), (-1,)) * vf

    t_mat, sr_mat = compute_macro_sr_matrix(sr_state, mask, config)

    prag = (
        sr_state.mean_utility
        if goal_preferences is None
        else jnp.reshape(jnp.asarray(goal_preferences, dtype=dtype), (-1,))
    )
    epi = (
        1.0 / jnp.sqrt(jnp.maximum(sr_state.visitation, 0.0) + 1.0)
        if epistemic_bonus is None
        else jnp.reshape(jnp.asarray(epistemic_bonus, dtype=dtype), (-1,))
    )
    g_macro = (
        float(w_pragmatic) * prag
        - float(w_ambiguity) * sr_state.mean_ambiguity
        + float(w_epistemic) * epi
    ) * vf

    macro_values = jnp.matmul(sr_mat, g_macro, precision=_HI)  # (M,)

    # Reachable candidate mask from current soft belief q via T_macro
    reach_prob = jnp.matmul(q, t_mat, precision=_HI)
    reachable = mask & (reach_prob >= float(config.min_transition_prob))
    if not allow_self_stay:
        cur_top = jnp.argmax(jnp.where(mask, q, -1e9))
        reachable = reachable & (jnp.arange(mask.shape[0]) != cur_top)
    has_reach = jnp.any(reachable)
    cand_mask = jnp.where(has_reach, reachable, mask)

    logits = jnp.where(cand_mask, float(beta) * macro_values, -1e9)
    subgoal_probs = jnp.where(jnp.any(cand_mask), jax.nn.softmax(logits), jnp.zeros_like(q))
    best_subgoal_idx = jnp.argmax(logits).astype(jnp.int32)

    return MacroPlanResult(
        macro_values=macro_values,
        subgoal_probs=subgoal_probs,
        best_subgoal_idx=best_subgoal_idx,
        sr_matrix=sr_mat,
        transition_matrix=t_mat,
    )


def blended_sr_rbf_affinity(
    sr_matrix: Array,
    visitation: Array,
    prototypes: Array,
    active_mask: Array,
    *,
    alpha_max: float = 0.25,
    rbf_sigma: float = 1.0,
) -> Array:
    r"""Visitation-confidence-weighted SR + latent RBF affinity blend
    (Rangarajan & Rao, 2026, Appendix 2, Eqs. 30–37).

    Well-visited cluster pairs rely purely on dynamical SR affinity (preserving
    bottlenecks/barriers); sparsely visited pairs fall back smoothly on geometric
    latent RBF proximity so under-explored boundary clusters do not splinter.
    """
    dtype = sr_matrix.dtype
    vf = jnp.asarray(active_mask, dtype=dtype)
    pair_mask = vf[:, None] * vf[None, :]

    sym_sr = jnp.maximum(sr_matrix, sr_matrix.T) * pair_mask
    sr_min = jnp.min(jnp.where(pair_mask > 0.5, sym_sr, 1e9))
    sr_max = jnp.max(jnp.where(pair_mask > 0.5, sym_sr, -1e9))
    sr_span = jnp.maximum(sr_max - sr_min, 1e-6)
    sr_norm = jnp.clip((sym_sr - sr_min) / sr_span, 0.0, 1.0) * pair_mask

    # Visitation confidence c_hat_i in [0, 1]
    vis_act = visitation * vf
    c_hat = vis_act / jnp.maximum(jnp.max(vis_act), 1e-6)
    c_ij = jnp.minimum(c_hat[:, None], c_hat[None, :])
    alpha_ij = float(alpha_max) * (1.0 - c_ij)

    # Geometric RBF affinity in prototype latent space
    diff = prototypes[:, None, :] - prototypes[None, :, :]
    sq_dist = jnp.sum(diff * diff, axis=-1)
    rbf = jnp.exp(-sq_dist / max(2.0 * float(rbf_sigma) ** 2, 1e-6)) * pair_mask

    return ((1.0 - alpha_ij) * sr_norm + alpha_ij * rbf) * pair_mask


# --------------------------------------------------------------------------- #
# 3. APC Option Hypernetwork Modulator (H_a) & Pezzato Retry POMDP
# --------------------------------------------------------------------------- #

class OptionModulatedPolicy(eqx.Module):
    r"""APC-inspired Option Hypernetwork Policy ($H_a$, Rao et al., 2023) with
    bounded FiLM modulation and surprise-gated adaptive termination.

    A medium-timescale option embedding $\mathbf{z}_{\text{opt}} \in \mathbb{R}^{d_{\text{opt}}}$
    modulates a shared local policy MLP via bounded FiLM gains
    $\mathbf{g} = 1 + \tanh(W_g \mathbf{z}_{\text{opt}} + b_g)$ and shifts
    $\mathbf{s} = W_s \mathbf{z}_{\text{opt}} + b_s$, enabling reusable local-frame
    skills without full weight-matrix BPTT blowup. Also outputs a termination logit
    that composes with `adaptive_dpc` surprise gates (fixing APC's rigid $T_1$ clock).
    """

    in_proj: eqx.nn.Linear
    film_scale: eqx.nn.Linear
    film_shift: eqx.nn.Linear
    out_action: eqx.nn.Linear
    out_term: eqx.nn.Linear
    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    num_actions: int = eqx.field(static=True)
    option_dim: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        option_dim: int,
        num_actions: int,
        *,
        hidden_dim: int = 32,
        source_nodes: Sequence[str] = (),
        key: PRNGKeyArray = jr.PRNGKey(0),
    ):
        if in_dim < 1 or option_dim < 1 or num_actions < 2 or hidden_dim < 1:
            raise ValueError("in_dim, option_dim, hidden_dim must be >= 1 and num_actions >= 2")
        k1, k2, k3, k4, k5 = jr.split(key, 5)
        self.source_nodes = tuple(source_nodes)
        self.num_actions = int(num_actions)
        self.option_dim = int(option_dim)
        self.hidden_dim = int(hidden_dim)

        self.in_proj = eqx.nn.Linear(int(in_dim), int(hidden_dim), use_bias=True, key=k1)
        fs = eqx.nn.Linear(int(option_dim), int(hidden_dim), use_bias=True, key=k2)
        self.film_scale = eqx.tree_at(lambda l: (l.weight, l.bias), fs, (0.1 * fs.weight, jnp.zeros_like(fs.bias)))
        fb = eqx.nn.Linear(int(option_dim), int(hidden_dim), use_bias=True, key=k3)
        self.film_shift = eqx.tree_at(lambda l: (l.weight, l.bias), fb, (0.1 * fb.weight, jnp.zeros_like(fb.bias)))
        oa = eqx.nn.Linear(int(hidden_dim), int(num_actions), use_bias=True, key=k4)
        self.out_action = eqx.tree_at(lambda l: (l.weight, l.bias), oa, (0.05 * oa.weight, jnp.zeros_like(oa.bias)))
        ot = eqx.nn.Linear(int(hidden_dim), 1, use_bias=True, key=k5)
        # Initialise termination bias negative so options persist briefly by default
        self.out_term = eqx.tree_at(lambda l: (l.weight, l.bias), ot, (0.05 * ot.weight, jnp.full_like(ot.bias, -2.0)))

    def _hidden(self, state_or_feat: Union[Mapping[str, Array], Array], option_emb: Array) -> Array:
        if isinstance(state_or_feat, Mapping):
            x = extract_graph_features(state_or_feat, self.source_nodes)
        else:
            x = jnp.reshape(jnp.asarray(state_or_feat, dtype=jnp.float32), (-1,))
        opt = jnp.reshape(jnp.asarray(option_emb, dtype=x.dtype), (self.option_dim,))
        h = self.in_proj(x)
        gain = 1.0 + jnp.tanh(self.film_scale(opt))
        shift = self.film_shift(opt)
        return jnp.tanh(gain * h + shift)

    def __call__(
        self,
        state_or_feat: Union[Mapping[str, Array], Array],
        option_emb: Array,
        *,
        surprise_gate: Optional[Array] = None,
        surprise_term_weight: float = 2.0,
    ) -> Tuple[Array, Array]:
        """Return `(action_logits, termination_prob)` for the current local state & option."""
        h = self._hidden(state_or_feat, option_emb)
        logits = self.out_action(h)
        term_logit = self.out_term(h)[0]
        if surprise_gate is not None:
            g = jnp.clip(jnp.asarray(surprise_gate, dtype=h.dtype), 0.0, 1.0)
            term_logit = term_logit + float(surprise_term_weight) * g
        return logits, jax.nn.sigmoid(term_logit)


@dataclass(frozen=True)
class RetryPomdpConfig:
    """Static, hashable configuration for Pezzato et al. (2025) Retry POMDP supervisor."""
    num_variants: int = 5
    num_contexts: int = 16
    prior_alpha: float = 1.0
    forgetting: float = 0.98
    failed_penalty: float = 4.0

    def __post_init__(self):
        if self.num_variants < 2 or self.num_contexts < 1:
            raise ValueError("num_variants must be >= 2 and num_contexts >= 1")
        if self.prior_alpha <= 0.0 or not (0.0 < self.forgetting <= 1.0):
            raise ValueError("prior_alpha must be > 0 and forgetting in (0, 1]")


class RetryPomdpState(eqx.Module):
    """Conjugate Dirichlet Retry POMDP tracking `(context, variant) -> [fail, succeed]` counts."""
    # Batched DirichletSwitchState with leading axis (num_variants,) each (num_contexts, 2)
    variant_switches: DirichletSwitchState
    attempt_failed_mask: Array  # (num_variants,) bool variants failed on current attempt


def init_retry_pomdp(
    config: RetryPomdpConfig = RetryPomdpConfig(),
    *,
    dtype=jnp.float32,
) -> RetryPomdpState:
    """Initialise a uniform `RetryPomdpState` backed by Pillar-2 `DirichletSwitchState`."""
    d_cfg = DirichletSwitchConfig(
        num_branches=2,
        num_contexts=int(config.num_contexts),
        prior_alpha=float(config.prior_alpha),
        forgetting=float(config.forgetting),
    )
    single = init_dirichlet_switch(d_cfg, dtype=dtype)
    batched = jax.tree_util.tree_map(
        lambda a: jnp.broadcast_to(a[None, ...], (int(config.num_variants),) + a.shape).copy(),
        single,
    )
    return RetryPomdpState(
        variant_switches=batched,
        attempt_failed_mask=jnp.zeros((int(config.num_variants),), dtype=jnp.bool_),
    )


def reset_retry_attempt(retry_state: RetryPomdpState) -> RetryPomdpState:
    """Clear current-attempt `attempt_failed_mask` when starting a new subgoal attempt."""
    return eqx.tree_at(
        lambda s: s.attempt_failed_mask,
        retry_state,
        jnp.zeros_like(retry_state.attempt_failed_mask),
    )


def select_retry_variant(
    retry_state: RetryPomdpState,
    context_belief: Array,
    config: RetryPomdpConfig = RetryPomdpConfig(),
    *,
    w_epistemic: float = 0.5,
    beta: float = 6.0,
) -> Tuple[Array, Array, Array]:
    r"""Select an approach/option variant via Active Inference EFE over `(success prob, Dirichlet IG)`.

    Automatically switches away from variants marked in `attempt_failed_mask` on the
    current attempt (online failure recovery) while exploring under-tested variants
    via exact Pillar-2 `dirichlet_switch_ig`.

    Returns:
        `(best_variant_idx, variant_probs, variant_efe)` where `variant_efe` is `(V,)` (lower is better).
    """
    cw = jnp.reshape(jnp.asarray(context_belief, dtype=retry_state.variant_switches.counts.dtype), (int(config.num_contexts),))

    def _score_one(sw: DirichletSwitchState):
        # sw.counts: (C, 2) where index 0 = failure, index 1 = success
        probs = sw.counts / jnp.maximum(jnp.sum(sw.counts, axis=-1, keepdims=True), 1e-8)
        p_succ = jnp.sum(cw * probs[:, 1])
        ig = dirichlet_switch_ig(sw, context_weights=cw)
        # EFE (lower is better): -log(p_succ) - w_epi * IG
        risk = -jnp.log(jnp.clip(p_succ, 1e-4, 1.0))
        return risk - float(w_epistemic) * ig

    efe = jax.vmap(_score_one)(retry_state.variant_switches)
    efe = efe + jnp.where(retry_state.attempt_failed_mask, float(config.failed_penalty), 0.0)
    probs = jax.nn.softmax(-float(beta) * efe)
    best_v = jnp.argmin(efe).astype(jnp.int32)
    return best_v, probs, efe


def update_retry_pomdp(
    retry_state: RetryPomdpState,
    context_belief: Array,
    variant_idx: Array,
    succeeded: Array,
    config: RetryPomdpConfig = RetryPomdpConfig(),
) -> RetryPomdpState:
    """Update Dirichlet success/failure counts for `variant_idx` and record attempt failure."""
    d_cfg = DirichletSwitchConfig(
        num_branches=2,
        num_contexts=int(config.num_contexts),
        prior_alpha=float(config.prior_alpha),
        forgetting=float(config.forgetting),
    )
    v_i = jnp.asarray(variant_idx, dtype=jnp.int32)
    succ_bool = jnp.asarray(succeeded, dtype=jnp.bool_)
    outcome_oh = jnp.where(
        succ_bool,
        jnp.array([0.0, 1.0], dtype=retry_state.variant_switches.counts.dtype),
        jnp.array([1.0, 0.0], dtype=retry_state.variant_switches.counts.dtype),
    )

    cur_sw = jax.tree_util.tree_map(lambda a: a[v_i], retry_state.variant_switches)
    upd_sw = update_dirichlet_switch(cur_sw, outcome_oh, d_cfg, context_weights=context_belief)
    new_switches = jax.tree_util.tree_map(
        lambda full, leaf: full.at[v_i].set(leaf),
        retry_state.variant_switches,
        upd_sw,
    )
    # On failure, mark variant failed for this attempt; on success, clear attempt mask
    new_mask = jnp.where(
        succ_bool,
        jnp.zeros_like(retry_state.attempt_failed_mask),
        retry_state.attempt_failed_mask.at[v_i].set(True),
    )
    return RetryPomdpState(variant_switches=new_switches, attempt_failed_mask=new_mask)
