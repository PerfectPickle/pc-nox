"""Tests for Pillar 2: Decoupled Bayesian Epistemic Heads (`bayesian_heads.py`)."""

import math
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.models.graph import (
    BayesianHeadConfig,
    DirichletSwitchConfig,
    GraphModel,
    apply_sampled_bayesian_weights,
    dirichlet_switch_ig,
    epistemic_write_gate,
    extract_graph_features,
    init_bayesian_head_for_graph,
    init_bayesian_linear_head,
    init_dirichlet_switch,
    predict_bayesian_linear_head,
    sample_bayesian_linear_head_weights,
    update_bayesian_linear_head,
    update_dirichlet_switch,
)
from pc_nox.utils.node_specs import make_tpch_config


# --------------------------------------------------------------------------- #
# 1. Exact Equivalence to Batch Closed-Form Conjugate Normal-Gamma Posterior
# --------------------------------------------------------------------------- #

def test_sherman_morrison_matches_exact_batch_conjugate_posterior():
    """Online sequential updates at forgetting=1.0 must match batch closed-form
    Normal-Gamma posterior (V_N, M_N, alpha_N, beta_N) to float32 precision."""
    key = jr.PRNGKey(0)
    k_x, k_w, k_e = jr.split(key, 3)
    N, D, O = 40, 6, 3
    lam0, alpha0, beta0 = 0.5, 2.5, 1.2

    X_raw = jr.normal(k_x, (N, D))
    W_true = jr.normal(k_w, (O, D + 1))
    X = jnp.concatenate([X_raw, jnp.ones((N, 1))], axis=1)
    Y = X @ W_true.T + 0.3 * jr.normal(k_e, (N, O))

    cfg = BayesianHeadConfig(
        cov_mode="sherman_morrison",
        prior_precision=lam0,
        alpha0=alpha0,
        beta0=beta0,
        forgetting=1.0,
        use_bias=True,
    )
    state, resolved = init_bayesian_linear_head(D, O, cfg)

    def scan_step(st, xy):
        x_i, y_i = xy
        return update_bayesian_linear_head(st, x_i, y_i, resolved), None

    state, _ = jax.lax.scan(scan_step, state, (X_raw, Y))

    # Closed-form batch posterior (FP32 HIGHEST precision to avoid TF32 drift)
    _hi = jax.lax.Precision.HIGHEST
    P_batch = lam0 * jnp.eye(D + 1) + jnp.matmul(X.T, X, precision=_hi)
    V_batch = jnp.linalg.solve(P_batch, jnp.eye(D + 1))
    M_batch = jnp.matmul(jnp.matmul(Y.T, X, precision=_hi), V_batch, precision=_hi)
    alpha_batch = jnp.full((O,), alpha0 + 0.5 * N)
    rss = jnp.sum(Y * Y, axis=0) - jnp.sum(M_batch * jnp.matmul(M_batch, P_batch, precision=_hi), axis=1)
    beta_batch = beta0 + 0.5 * rss

    assert jnp.allclose(state.cov, V_batch, atol=1e-4, rtol=1e-4)
    assert jnp.allclose(state.mean, M_batch, atol=1e-4, rtol=1e-4)
    assert jnp.allclose(state.alpha, alpha_batch, atol=1e-5)
    assert jnp.allclose(state.beta, beta_batch, atol=1e-4, rtol=1e-4)


# --------------------------------------------------------------------------- #
# 2. Epistemic vs Aleatoric Disentanglement & Write Gating
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("cov_mode", ["sherman_morrison", "low_rank_diag", "diagonal"])
def test_epistemic_vs_aleatoric_disentanglement(cov_mode):
    """Training on noisy data confined to dims [0, 1] shrinks epistemic leverage
    on seen directions while keeping leverage & param_ig high on unseen dims [2, 3],
    and accurately tracks irreducible aleatoric noise."""
    D, O = 4, 2
    cfg = BayesianHeadConfig(
        cov_mode=cov_mode, rank=2, prior_precision=1.0,
        alpha0=2.0, beta0=0.5, forgetting=1.0, use_bias=False,
    )
    state, resolved = init_bayesian_linear_head(D, O, cfg)

    W_true = jnp.array([[1.5, -1.0, 0.5, 0.5], [-0.5, 2.0, -0.5, 0.5]])
    noise_std = jnp.array([0.2, 1.2])  # dim 0 clean, dim 1 noisy!

    key = jr.PRNGKey(42)
    k1, k2 = jr.split(key)
    N = 120
    # Only populate dims 0, 1 (leave dims 2, 3 completely unseen)
    X_seen = jnp.concatenate([jr.normal(k1, (N, 2)), jnp.zeros((N, 2))], axis=1)
    Y = X_seen @ W_true.T + noise_std[None, :] * jr.normal(k2, (N, O))

    state, _ = jax.lax.scan(lambda s, xy: (update_bayesian_linear_head(s, xy[0], xy[1], resolved), None), state, (X_seen, Y))

    pred_seen = predict_bayesian_linear_head(state, jnp.array([1.0, 0.0, 0.0, 0.0]), resolved)
    pred_unseen = predict_bayesian_linear_head(state, jnp.array([0.0, 0.0, 1.0, 0.0]), resolved)

    # Epistemic leverage & parameter IG strictly much higher on unseen direction!
    assert float(pred_unseen.leverage) > 10.0 * float(pred_seen.leverage)
    assert float(pred_unseen.param_ig) > 10.0 * float(pred_seen.param_ig)

    # Epistemic write gate rejects seen noisy direction and accepts unseen novel direction
    ratio_seen, write_seen = epistemic_write_gate(pred_seen, threshold=0.25)
    ratio_unseen, write_unseen = epistemic_write_gate(pred_unseen, threshold=0.25)
    assert not bool(write_seen) and bool(write_unseen)
    assert float(ratio_unseen) > float(ratio_seen)

    # Aleatoric variance separates clean dim 0 (~0.04) from noisy dim 1 (~1.44)
    assert float(pred_seen.aleatoric_var[1]) > 5.0 * float(pred_seen.aleatoric_var[0])
    # Exact analytical param_ig formula check
    assert jnp.allclose(pred_unseen.param_ig, 0.5 * O * jnp.log1p(pred_unseen.leverage), atol=1e-6)


# --------------------------------------------------------------------------- #
# 3. Continual Forgetting (Zero Covariance Windup) & High-Dim Woodbury Scaling
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("cov_mode", ["sherman_morrison", "low_rank_diag", "diagonal"])
def test_prior_anchored_forgetting_tracks_regime_shift_without_windup(cov_mode):
    """Forgetting gamma < 1 adapts to sign-flipping targets while keeping
    unvisited-direction covariance strictly bounded by 1/prior_precision."""
    D, O = 6, 2
    lam0 = 1.0
    cfg = BayesianHeadConfig(
        cov_mode=cov_mode, rank=4, prior_precision=lam0, forgetting=0.9, use_bias=False,
    )
    state, resolved = init_bayesian_linear_head(D, O, cfg)

    W1 = jnp.ones((O, D))
    W2 = -jnp.ones((O, D))
    key = jr.PRNGKey(7)
    # Only excite dims 0..2 so dims 3..5 stay unvisited for 80 steps
    X_part = jnp.concatenate([jr.normal(key, (80, 3)), jnp.zeros((80, 3))], axis=1)
    Y1 = X_part[:40] @ W1.T
    Y2 = X_part[40:] @ W2.T
    Y_all = jnp.concatenate([Y1, Y2], axis=0)

    state, _ = jax.lax.scan(lambda s, xy: (update_bayesian_linear_head(s, xy[0], xy[1], resolved), None), state, (X_part, Y_all))

    # Mean on active dims adapted to negative W2!
    pred_active = predict_bayesian_linear_head(state, jnp.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), resolved)
    assert float(jnp.mean(pred_active.mean)) < -1.5

    # Unvisited unit vector leverage must stay <= 1 / lam0 (zero windup!)
    pred_unvisited = predict_bayesian_linear_head(state, jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), resolved)
    assert float(pred_unvisited.leverage) <= (1.0 / lam0) + 1e-4


def test_low_rank_diag_high_dim_auto_and_exact_woodbury_sampling():
    """Verify auto mode selects low_rank_diag for D > 256 and that matrix-free
    Woodbury sampling matches the exact posterior covariance V."""
    # High-dim auto check
    st_hi, cfg_hi = init_bayesian_linear_head(300, 4, BayesianHeadConfig(cov_mode="auto", use_bias=False))
    assert cfg_hi.cov_mode == "low_rank_diag"
    assert st_hi.cov.shape == (1, 1)  # no D x D matrix allocated!
    x_hi = jr.normal(jr.PRNGKey(1), (300,))
    st_hi = update_bayesian_linear_head(st_hi, x_hi, jnp.ones((4,)), cfg_hi)
    w_hi = sample_bayesian_linear_head_weights(st_hi, cfg_hi, key=jr.PRNGKey(2), n_samples=4)
    assert w_hi.shape == (4, 4, 300) and bool(jnp.all(jnp.isfinite(w_hi)))

    # Empirical covariance verification of Woodbury sampling on small D with rank=D (exact!)
    D = 4
    cfg_lr = BayesianHeadConfig(
        cov_mode="low_rank_diag", rank=D, prior_precision=1.0,
        alpha0=1000.0, beta0=1000.0,  # pin sigma^2 ~ 1.0 so sample Cov(W_row) == V
        use_bias=False,
    )
    st_lr, res_lr = init_bayesian_linear_head(D, 1, cfg_lr)
    X = jr.normal(jr.PRNGKey(5), (15, D))
    for i in range(15):
        st_lr = update_bayesian_linear_head(st_lr, X[i], jnp.zeros((1,)), res_lr)

    V_exact = jnp.linalg.inv(jnp.eye(D) + X.T @ X)
    samples = sample_bayesian_linear_head_weights(st_lr, res_lr, key=jr.PRNGKey(6), n_samples=4000)[:, 0, :]
    emp_cov = jnp.cov(samples.T)
    assert jnp.allclose(emp_cov, V_exact, atol=0.05)


# --------------------------------------------------------------------------- #
# 4. AXIOM-Style Dirichlet Switch Head & Exact Analytical KL IG
# --------------------------------------------------------------------------- #

def test_dirichlet_switch_exact_kl_ig_and_decay():
    """Verify exact closed-form Beta/Dirichlet IG at a=[1,1] equals log(2) - 0.5
    and decays monotonically as observations accumulate."""
    cfg = DirichletSwitchConfig(num_branches=2, num_contexts=3, prior_alpha=1.0, forgetting=1.0)
    st = init_dirichlet_switch(cfg)

    ig0 = dirichlet_switch_ig(st, context_idx=0)
    expected_exact = math.log(2.0) - 0.5
    assert jnp.allclose(ig0, expected_exact, atol=1e-6)

    # Observing context 0 repeatedly reduces context 0's IG, leaving context 1's IG high
    st1 = st
    for _ in range(25):
        st1 = update_dirichlet_switch(st1, jnp.array([1.0, 0.0]), cfg, context_idx=0)
    ig_seen = dirichlet_switch_ig(st1, context_idx=0)
    ig_unseen = dirichlet_switch_ig(st1, context_idx=1)
    assert float(ig_seen) < 0.05
    assert jnp.allclose(ig_unseen, expected_exact, atol=1e-6)

    # Soft context weighting
    ig_soft = dirichlet_switch_ig(st1, context_weights=jnp.array([0.5, 0.5, 0.0]))
    assert jnp.allclose(ig_soft, 0.5 * (ig_seen + ig_unseen), atol=1e-6)


# --------------------------------------------------------------------------- #
# 5. End-to-End Integration with GraphModel
# --------------------------------------------------------------------------- #

def test_bayesian_head_integration_with_graph_model():
    cfg = make_tpch_config(obs_dim=6, num_hidden=2, min_width=10, leaky_top_layers=1, dpc_modulator=True, dpc_dynamics_mode="sticky")
    model = GraphModel(cfg, key=jr.PRNGKey(0))
    head, h_cfg = init_bayesian_head_for_graph(model, ("h1", "core"), out_dim=2)
    assert head.mean.shape == (2, 10 + 10 + 1)

    states = model.settle_scan(optax.sgd(0.1), GraphModel.zero_activities(cfg), {"obs": jnp.ones((6,))}, n_steps=5)
    feat = extract_graph_features(states, ("h1", "core"))
    pred_before = predict_bayesian_linear_head(head, feat, h_cfg)
    head = update_bayesian_linear_head(head, feat, jnp.array([1.0, -1.0]), h_cfg)
    pred_after = predict_bayesian_linear_head(head, feat, h_cfg)

    assert float(pred_after.param_ig) < float(pred_before.param_ig)
    w_samps = sample_bayesian_linear_head_weights(head, h_cfg, key=jr.PRNGKey(9), n_samples=5)
    y_samps = jax.vmap(lambda w: apply_sampled_bayesian_weights(w, feat, h_cfg.use_bias))(w_samps)
    assert y_samps.shape == (5, 2) and bool(jnp.all(jnp.isfinite(y_samps)))


def test_bias_prior_precision_prevents_intercept_shrinkage():
    """Separate `bias_prior_precision=1.0` keeps the intercept unbiased under high weight
    `prior_precision` and exponential forgetting across all three covariance modes."""
    for mode in ("sherman_morrison", "low_rank_diag", "diagonal"):
        cfg_unbiased = BayesianHeadConfig(
            cov_mode=mode,
            rank=4 if mode == "low_rank_diag" else None,
            prior_precision=200.0,
            bias_prior_precision=1.0,
            forgetting=0.98,
        )
        cfg_shrunk = BayesianHeadConfig(
            cov_mode=mode,
            rank=4 if mode == "low_rank_diag" else None,
            prior_precision=200.0,
            bias_prior_precision=None,
            forgetting=0.98,
        )
        st_u, cfg_u = init_bayesian_linear_head(16, 1, cfg_unbiased)
        st_s, cfg_s = init_bayesian_linear_head(16, 1, cfg_shrunk)
        key = jr.PRNGKey(42)
        for i in range(60):
            key, kx = jr.split(key)
            x = 0.2 * jr.normal(kx, (16,))
            y = jnp.asarray([5.0], dtype=jnp.float32)
            st_u = update_bayesian_linear_head(st_u, x, y, cfg_u)
            st_s = update_bayesian_linear_head(st_s, x, y, cfg_s)
        pred_u = float(predict_bayesian_linear_head(st_u, jnp.zeros((16,)), cfg_u).mean[0])
        pred_s = float(predict_bayesian_linear_head(st_s, jnp.zeros((16,)), cfg_s).mean[0])
        # Unpenalised bias tracks true offset 5.0 closely (~4.9), whereas penalised bias shrinks severely (<1.5)
        assert abs(pred_u - 5.0) < 0.35, f"{mode}: unbiased pred {pred_u} too far from 5.0"
        assert pred_u > pred_s + 2.0, f"{mode}: unbiased {pred_u} should greatly exceed shrunk {pred_s}"


def test_prior_anchored_mean_shrinkage_prevents_td_bootstrap_blowup():
    """Verify exact prior-anchored mean shrinkage keeps weights bounded under correlated
    TD bootstrapping across all three covariance modes (zero weight random-walk explosion)."""
    for mode in ("sherman_morrison", "low_rank_diag", "diagonal"):
        cfg = BayesianHeadConfig(
            cov_mode=mode,
            rank=4 if mode == "low_rank_diag" else None,
            prior_precision=10.0,
            bias_prior_precision=1.0,
            forgetting=0.98,
        )
        st, rcfg = init_bayesian_linear_head(12, 1, cfg)
        key = jr.PRNGKey(7)
        x_prev = jnp.ones((12,), dtype=jnp.float32)
        for t in range(150):
            key, kx = jr.split(key)
            x_next = 0.8 * x_prev + 0.2 * jr.normal(kx, (12,))
            v_next = predict_bayesian_linear_head(st, x_next, rcfg).mean
            td_target = 0.1 + 0.99 * v_next
            st = update_bayesian_linear_head(st, x_prev, td_target, rcfg)
            x_prev = x_next
        v_final = float(predict_bayesian_linear_head(st, x_prev, rcfg).mean[0])
        assert math.isfinite(v_final) and abs(v_final) < 50.0, f"{mode}: TD value exploded to {v_final}"
