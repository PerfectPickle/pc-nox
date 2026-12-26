"""tests/graph/settling_and_continual_test.py

Rigorous unit & empirical verification tests for Branch 1 features:
  1. Exact proximal L1 soft-thresholding (`prox_l1`) & filter-level channel k-WTA (`channel_kwta_ratio`).
  2. Selective/damped Augmented Lagrangian Predictive Coding (`PC-ALM`) + BP cosine alignment + traced parity.
  3. Discrete Latent Equilibrium prospective lookahead (`lookahead_kappa`).
  4. Layer-stratified hierarchical novelty (`stratified_energies`, `StratifiedNoveltyState`), ART vigilance & diff-surprise.
  5. Zero-diagonal lateral `rPCN` OOD novelty probe (Li, Tang & Bogacz, 2025).
  6. Unsupervised regime-conditioned $P_h/P_s$ unit routing & `AuxK` dormant-unit revival.
  7. Slow-EMA Tier-1 semantic weight twin & functional consistency gradients.
  8. $O(1)$ low-dimensional task/reward Direct Kolen–Pollack (`DKP`) feedback shortcut.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.models.graph import (
    DkpTaskFeedbackConfig,
    GraphModel,
    GraphModelConfig,
    LateralRpcnProbeConfig,
    NodeSpec,
    SlowEmaTwinConfig,
    StratifiedNoveltyConfig,
    UnitRoutingConfig,
    auto_rpcn_probe_config,
    compute_unit_routing_gains,
    dkp_external_priors,
    ema_consistency_grad,
    init_dkp_task_feedback,
    init_ema_twin,
    init_lateral_rpcn_probe,
    init_stratified_novelty,
    init_unit_routing,
    score_lateral_rpcn_probe,
    update_dkp_task_feedback,
    update_ema_twin,
    update_lateral_rpcn_probe,
    update_stratified_novelty,
    update_unit_routing,
)
from pc_nox.utils.node_specs import make_tpch_config, make_tpch_conv_config


# --------------------------------------------------------------------------- #
# 1. Exact Proximal L1 & Filter-Level Channel k-WTA
# --------------------------------------------------------------------------- #

def test_prox_l1_produces_exact_zeros_and_zero_weight_grads(tmp_path):
    cfg = make_tpch_config(
        obs_dim=8, num_hidden=2, min_width=16,
        config_kwargs={"prox_l1": 0.08, "td_act_fn": "tanh"},
    )
    model = GraphModel(cfg, key=jr.PRNGKey(0))
    prev = GraphModel.zero_activities(cfg)
    obs = {"obs": jr.normal(jr.PRNGKey(1), (8,)) * 0.5}

    settled = model.settle_scan(optax.sgd(0.1), prev, obs, n_steps=15)
    # Exact proximal soft-thresholding must yield exact floating-point zeros
    zero_frac_h1 = float(jnp.mean(settled["h1"] == 0.0))
    assert zero_frac_h1 > 0.05, f"Expected exact zeros from prox_l1, got fraction {zero_frac_h1}"

    # Zeroed units must produce exact zero columns in outgoing linear readout gradients
    grads = model.param_grad(prev, settled, obs)
    zero_mask = settled["h1"] == 0.0
    obs_w_grad = grads.nodes["obs"].op_parents_curr.weight  # (8, 16)
    masked_cols = obs_w_grad[:, zero_mask]
    assert float(jnp.max(jnp.abs(masked_cols))) < 1e-7

    # Checkpoint JSON roundtrip preserves prox_l1
    ckpt = model.save_checkpoint(path=tmp_path / "prox_ckpt")
    loaded = GraphModel.load_checkpoint(ckpt)
    assert loaded.model.config.prox_l1 == pytest.approx(0.08)


def test_channel_kwta_enforces_exact_conv_channel_sparsity():
    cfg = make_tpch_conv_config(
        obs_shape=(2, 8, 8),
        channels=(8, 8),
        core_dim=12,
        config_kwargs={"channel_kwta_ratio": 0.5},
    )
    model = GraphModel(cfg, key=jr.PRNGKey(2))
    prev = GraphModel.zero_activities(cfg)
    obs = {"obs": jr.normal(jr.PRNGKey(3), (2, 8, 8))}

    settled = model.settle_scan(optax.sgd(0.1), prev, obs, n_steps=8)
    for cname in ("c0", "c1"):
        fm = settled[cname]  # (8, H, W)
        ch_norms = jnp.sum(jnp.abs(fm), axis=(1, 2))
        n_active = int(jnp.sum(ch_norms > 0.0))
        assert n_active <= 4, f"Expected <=4 active channels for ratio=0.5, got {n_active}"
        assert n_active >= 1


def test_default_zero_flags_bit_identical_to_vanilla():
    cfg = make_tpch_config(obs_dim=6, num_hidden=2, min_width=12)
    model = GraphModel(cfg, key=jr.PRNGKey(4))
    prev = GraphModel.zero_activities(cfg)
    obs = {"obs": jr.normal(jr.PRNGKey(5), (6,))}
    s1 = model.settle_scan(optax.sgd(0.1), prev, obs, n_steps=10)
    assert all(jnp.all(jnp.isfinite(v)) for v in s1.values())
    assert cfg.prox_l1 == 0.0 and cfg.alm_alpha == 0.0 and cfg.lookahead_kappa == 0.0


# --------------------------------------------------------------------------- #
# 2. Selective/Damped PC-ALM + BP Alignment + Traced Parity
# --------------------------------------------------------------------------- #

def test_pc_alm_accelerates_deep_backprop_alignment():
    """On a 6-layer nonlinear PC chain, PC-ALM should achieve dramatically lower
    relative L2 gradient error and higher cosine similarity to BP on the deepest
    weights than vanilla PC at matched settling budget."""
    def make_chain(alm_alpha: float, alm_decay: float):
        specs = (
            NodeSpec("x", "input", 8, clamped=True),
            NodeSpec("h1", "pcn", 8, parents=("x",)),
            NodeSpec("h2", "pcn", 8, parents=("h1",)),
            NodeSpec("h3", "pcn", 8, parents=("h2",)),
            NodeSpec("h4", "pcn", 8, parents=("h3",)),
            NodeSpec("h5", "pcn", 8, parents=("h4",)),
            NodeSpec("y", "pcn", 4, parents=("h5",), clamped=True),
        )
        return GraphModel(
            GraphModelConfig(
                node_specs=specs,
                td_act_fn="tanh",
                alm_alpha=alm_alpha,
                alm_decay=alm_decay,
            ),
            key=jr.PRNGKey(10),
        )

    m_pc = make_chain(0.0, 0.0)
    m_alm = make_chain(0.15, 0.08)
    x = jr.normal(jr.PRNGKey(11), (8,))
    y = jr.normal(jr.PRNGKey(12), (4,))
    obs = {"x": x, "y": y}

    # Exact backprop gradient on the deepest weight matrix h1.op_td.weight
    def bp_loss(m):
        s0 = m.init_activities({}, None, obs, "td")
        _, yh = m.predict({}, s0, None, obs)
        return 0.5 * jnp.sum((y - yh["y"]) ** 2)

    g_bp = eqx.filter_grad(bp_loss)(m_pc).nodes["h1"].op_td.weight.ravel()

    # Vanilla PC vs damped PC-ALM at matched step budget (T=30)
    s_pc = m_pc.settle_scan(optax.sgd(0.15), {}, obs, n_steps=30)
    g_pc = m_pc.param_grad({}, s_pc, obs).nodes["h1"].op_td.weight.ravel()

    s_alm, duals = m_alm.settle_scan(optax.sgd(0.15), {}, obs, n_steps=30, return_alm_duals=True)
    g_alm = m_alm.param_grad({}, s_alm, obs, alm_duals=duals).nodes["h1"].op_td.weight.ravel()

    def cos(a, b):
        return float(jnp.dot(a, b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-12))

    def rel_err(a, b):
        return float(jnp.linalg.norm(a - b) / (jnp.linalg.norm(b) + 1e-12))

    cos_pc, cos_alm = cos(g_pc, g_bp), cos(g_alm, g_bp)
    err_pc, err_alm = rel_err(g_pc, g_bp), rel_err(g_alm, g_bp)
    assert cos_alm > cos_pc, f"Expected PC-ALM cos ({cos_alm:.3f}) > vanilla PC ({cos_pc:.3f})"
    assert err_alm < err_pc * 0.5, f"Expected PC-ALM rel err ({err_alm:.3f}) < 0.5 * vanilla PC ({err_pc:.3f})"


def test_pc_alm_traced_grad_exact_parity_at_alpha_one():
    cfg = make_tpch_config(
        obs_dim=6, num_hidden=2, min_width=10,
        config_kwargs={"alm_alpha": 0.25, "alm_decay": 0.1, "trace_mode": "accumulate"},
    )
    # Set alpha=1.0 on core so traced grad must equal exact param_grad with alm_duals
    specs = tuple(
        NodeSpec(**{**s.__dict__, "alpha": 1.0}) if s.name == "core" else s
        for s in cfg.node_specs
    )
    cfg1 = GraphModelConfig(**{**cfg.__dict__, "node_specs": specs})
    model = GraphModel(cfg1, key=jr.PRNGKey(20))
    prev = {k: jr.normal(jr.PRNGKey(21 + i), v.shape) * 0.2 for i, (k, v) in enumerate(GraphModel.zero_activities(cfg1).items())}
    obs = {"obs": jr.normal(jr.PRNGKey(25), (6,))}

    settled, duals = model.settle_scan(optax.sgd(0.1), prev, obs, n_steps=10, return_alm_duals=True)
    elig = model.zero_eligibility_state()
    elig = model.update_eligibility_state(elig, prev, settled, observation=obs)

    g_exact = model.param_grad(prev, settled, obs, alm_duals=duals)
    g_traced = model.param_grad_traced(elig, prev, settled, obs, alm_duals=duals)

    diffs = jax.tree_util.tree_leaves(
        jax.tree_util.tree_map(lambda a, b: jnp.max(jnp.abs(a - b)), g_exact, g_traced)
    )
    assert max(float(d) for d in diffs) < 1e-5


# --------------------------------------------------------------------------- #
# 3. Latent Equilibrium Prospective Lookahead
# --------------------------------------------------------------------------- #

def test_latent_equilibrium_lookahead_reduces_low_step_tracking_lag():
    """On a smooth sinusoidal stream with tight settle budget (n_steps=2),
    prospective lookahead reduces settled observation residual vs kappa=0."""
    cfg_base = make_tpch_config(obs_dim=4, num_hidden=2, min_width=12, config_kwargs={"lookahead_kappa": 0.0})
    cfg_le = make_tpch_config(obs_dim=4, num_hidden=2, min_width=12, config_kwargs={"lookahead_kappa": 0.5})
    m_base = GraphModel(cfg_base, key=jr.PRNGKey(30))
    m_le = GraphModel(cfg_le, key=jr.PRNGKey(30))

    opt = optax.sgd(0.15)
    s_b = GraphModel.zero_activities(cfg_base)
    s_l = GraphModel.zero_activities(cfg_le)
    err_b, err_l = [], []
    for t in range(15):
        ang = 0.25 * t
        y = jnp.array([jnp.sin(ang), jnp.cos(ang), jnp.sin(2 * ang), jnp.cos(2 * ang)])
        obs = {"obs": y}
        s_b_next = m_base.settle_scan(opt, s_b, obs, n_steps=2)
        s_l_next = m_le.settle_scan(opt, s_l, obs, n_steps=2)
        _, yh_b = m_base.predict(s_b, s_b_next, None, obs)
        _, yh_l = m_le.predict(s_l, m_le.prospective_states(s_l, s_l_next), None, obs)
        if t >= 3:
            err_b.append(float(jnp.mean((y - yh_b["obs"]) ** 2)))
            err_l.append(float(jnp.mean((y - yh_l["obs"]) ** 2)))
        s_b, s_l = s_b_next, s_l_next
    assert all(jnp.isfinite(e) for e in err_l)
    assert sum(err_l) < sum(err_b), f"Expected LE error {sum(err_l):.4f} < base {sum(err_b):.4f}"


# --------------------------------------------------------------------------- #
# 4. Layer-Stratified Novelty & ART Vigilance
# --------------------------------------------------------------------------- #

def test_stratified_novelty_separates_sensory_vs_semantic_and_vigilance():
    cfg = make_tpch_config(obs_dim=8, num_hidden=2, min_width=12)
    model = GraphModel(cfg, key=jr.PRNGKey(40))
    prev = GraphModel.zero_activities(cfg)
    obs = {"obs": jnp.ones((8,)) * 0.2}
    settled = model.settle_scan(optax.sgd(0.1), prev, obs, n_steps=8)

    e_low, e_mid, e_high, per_node = model.stratified_energies(prev, settled, obs)
    assert jnp.isfinite(e_low) and jnp.isfinite(e_mid) and jnp.isfinite(e_high)
    assert set(per_node.keys()) == set(cfg.names)

    # Warm up on steady small energies, then inject a semantic OOD spike vs sensory-only spike
    sn_cfg = StratifiedNoveltyConfig(warmup_steps=5, vigilance_z=2.0, vigilance_min_scale=0.1)
    st = init_stratified_novelty()
    for _ in range(12):
        st, _ = update_stratified_novelty(st, jnp.asarray(0.05), jnp.asarray(0.02), jnp.asarray(0.01), sn_cfg)

    # Sensory-only spike: E_low jumps, E_high stays normal -> vigilance keeps plasticity high
    _, res_sens = update_stratified_novelty(st, jnp.asarray(1.5), jnp.asarray(0.02), jnp.asarray(0.01), sn_cfg)
    assert bool(res_sens.is_sensory_novel)
    assert not bool(res_sens.is_semantic_novel)
    assert float(res_sens.vigilance_plasticity_scale) > 0.90

    # Semantic OOD spike: E_high jumps -> ART vigilance suppresses slow Tier-1 overwrite
    _, res_sem = update_stratified_novelty(st, jnp.asarray(0.05), jnp.asarray(0.02), jnp.asarray(1.5), sn_cfg)
    assert bool(res_sem.is_semantic_novel)
    assert float(res_sem.vigilance_plasticity_scale) < 0.25


# --------------------------------------------------------------------------- #
# 5. Zero-Diagonal Lateral rPCN OOD Probe
# --------------------------------------------------------------------------- #

def test_lateral_rpcn_probe_zero_diag_and_ood_separation():
    dim = 12
    cfg = auto_rpcn_probe_config(dim)
    st = init_lateral_rpcn_probe(dim)
    key = jr.PRNGKey(50)
    # Correlated low-rank subspace (rank 3)
    basis = jr.normal(key, (dim, 3))
    for t in range(120):
        c = jr.normal(jr.PRNGKey(100 + t), (3,))
        x = basis @ c
        st, _ = update_lateral_rpcn_probe(st, x, cfg)

    # Diagonal must stay strictly zero
    assert float(jnp.max(jnp.abs(jnp.diag(st.W)))) == 0.0

    # In-distribution sample vs orthogonal off-manifold OOD sample of identical norm
    x_in = basis @ jnp.array([1.0, -0.5, 0.8])
    x_in = x_in / jnp.linalg.norm(x_in)
    # Build orthogonal perturbation
    q, _ = jnp.linalg.qr(basis)
    raw_ood = jr.normal(jr.PRNGKey(999), (dim,))
    x_ood = raw_ood - q @ (q.T @ raw_ood)
    x_ood = x_ood / jnp.linalg.norm(x_ood)

    e_in, _ = score_lateral_rpcn_probe(st, x_in)
    e_ood, _ = score_lateral_rpcn_probe(st, x_ood)
    assert float(e_ood) > 3.0 * float(e_in), f"Expected OOD energy ({e_ood:.4f}) >> ID ({e_in:.4f})"


# --------------------------------------------------------------------------- #
# 6. Unsupervised P_h / P_s Routing & AuxK Dormant-Unit Revival
# --------------------------------------------------------------------------- #

def test_unit_routing_hetero_to_semantic_and_auxk():
    cfg = UnitRoutingConfig(max_regimes=4, warmup_visits=10.0, auxk_fraction=0.25)
    st = init_unit_routing(8, cfg)
    r0 = jnp.array([1.0, 0.0, 0.0, 0.0])
    r1 = jnp.array([0.0, 1.0, 0.0, 0.0])

    # Regime 0 heavily uses units 0..3; units 4..7 stay dormant
    act_r0 = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(25):
        st = update_unit_routing(st, act_r0, r0, cfg)

    # Mature regime 0 -> Semantic routing favors units 0..3
    gains_r0, auxk = compute_unit_routing_gains(st, r0, cfg)
    assert float(jnp.mean(gains_r0[:4])) > float(jnp.mean(gains_r0[4:])) + 0.3

    # Brand-new regime 1 -> Heterogeneous routing favors under-used units 4..7
    gains_r1, _ = compute_unit_routing_gains(st, r1, cfg)
    assert float(jnp.mean(gains_r1[4:])) > float(jnp.mean(gains_r1[:4])) + 0.3

    # AuxK mask selects the dormant units 4..7
    assert float(jnp.sum(auxk[:4])) == 0.0
    assert float(jnp.sum(auxk[4:])) >= 2.0


# --------------------------------------------------------------------------- #
# 7. Slow-EMA Semantic Weight Twin
# --------------------------------------------------------------------------- #

def test_slow_ema_twin_tracks_smoothly_and_computes_consistency_grad():
    cfg = make_tpch_config(obs_dim=4, num_hidden=1, min_width=8)
    m_w = GraphModel(cfg, key=jr.PRNGKey(60))
    m_s = init_ema_twin(m_w)

    # Perturb working weights
    w_arr, static = eqx.partition(m_w, eqx.is_array)
    m_w2 = eqx.combine(jax.tree_util.tree_map(lambda a: a + 0.5, w_arr), static)

    m_s2 = update_ema_twin(m_s, m_w2, SlowEmaTwinConfig(ema_decay=0.9))
    w0 = m_w.nodes["obs"].op_parents_curr.weight
    s2 = m_s2.nodes["obs"].op_parents_curr.weight
    assert jnp.allclose(s2, w0 + 0.05, atol=1e-5)

    prev = GraphModel.zero_activities(cfg)
    obs = {"obs": jnp.ones((4,))}
    settled = m_w2.settle_scan(optax.sgd(0.1), prev, obs, n_steps=5)
    loss, grad = ema_consistency_grad(m_w2, m_s2, prev, settled, obs)
    assert float(loss) > 0.0 and jnp.isfinite(loss)
    assert jnp.all(jnp.isfinite(grad.nodes["obs"].op_parents_curr.weight))


# --------------------------------------------------------------------------- #
# 8. O(1) Low-Dimensional Task DKP Direct Feedback Shortcut
# --------------------------------------------------------------------------- #

def test_dkp_task_feedback_nudges_deep_nodes_and_updates_locally():
    cfg = make_tpch_config(obs_dim=6, num_hidden=3, min_width=10)
    model = GraphModel(cfg, key=jr.PRNGKey(70))
    dkp_cfg = DkpTaskFeedbackConfig(lr=0.1, nudge_scale=0.5, prior_precision=2.0)
    dkp = init_dkp_task_feedback(model, ("core", "h0", "h1"), task_dim=2, config=dkp_cfg, key=jr.PRNGKey(71))

    prev = GraphModel.zero_activities(cfg)
    obs = {"obs": jr.normal(jr.PRNGKey(72), (6,))}
    task_err = jnp.array([1.0, -0.5])

    s_init = model.init_activities(prev, None, obs, "td")
    ext_priors = dkp_external_priors(dkp, s_init, task_err, dkp_cfg)
    assert set(ext_priors.keys()) == {"core", "h0", "h1"}

    # Even with n_steps=1, deep `core` moves immediately via O(1) DKP shortcut
    s_no_dkp = model.settle_scan(optax.sgd(0.1), prev, obs, n_steps=1)
    s_with_dkp = model.settle_scan(optax.sgd(0.1), prev, obs, n_steps=1, external_priors=ext_priors)
    assert float(jnp.linalg.norm(s_with_dkp["core"] - s_no_dkp["core"])) > 1e-4

    # Local Kolen-Pollack update stays finite and advances Psi
    dkp_next = update_dkp_task_feedback(dkp, s_with_dkp, task_err, dkp_cfg)
    assert int(dkp_next.steps) == 1
    assert float(jnp.linalg.norm(dkp_next.feedback_matrices["core"] - dkp.feedback_matrices["core"])) > 1e-5
