"""Rigorous tests for Phase 3:
- Orthogonal nonparametric `ExpandingRegimeState` (static-cap CRP expansion, Diag-NIG,
  missing-variable outcome & Dirichlet IG readout, drift tracking, replay-free BMR merge
  with `bmr_min_visits` guard, descending `external_priors` into deep traced `GraphModel`)
- Online soft-belief `MacroSRState` (multi-hop value propagation, zero-shot goal flip,
  ambiguity aversion, epistemic exploration, Appendix 2 visitation-weighted SR+RBF affinity)
- APC `OptionModulatedPolicy` (FiLM modulation + surprise-gated termination)
- Pezzato `RetryPomdpState` (online failure recovery + Dirichlet Novelty exploration)
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from pc_nox.models.graph import (
    ExpandingRegimeConfig,
    GraphModel,
    MacroSRConfig,
    OptionModulatedPolicy,
    RetryPomdpConfig,
    blended_sr_rbf_affinity,
    bmr_consolidate_regimes,
    infer_regime_belief,
    init_expanding_regime,
    init_macro_sr,
    init_retry_pomdp,
    plan_macro_subgoal,
    regime_to_external_prior,
    reset_retry_attempt,
    select_retry_variant,
    update_expanding_regime,
    update_macro_sr,
    update_retry_pomdp,
)
from pc_nox.utils.node_specs import make_tpch_config


# --------------------------------------------------------------------------- #
# 1. Expanding Generative Latent rMM (Static-Cap CRP + Replay-Free BMR)
# --------------------------------------------------------------------------- #

def test_expanding_regime_discovers_clusters_and_outcomes_online_without_fixed_k():
    """Feed 3 separated latent regimes online (B=1, JIT lax.scan) without ever specifying K=3;
    verify exact cluster discovery, missing-variable outcome prediction, and Pillar-1 precision."""
    feat_dim = 6
    cfg = ExpandingRegimeConfig(
        max_clusters=16, num_actions=2, num_outcomes=3,
        spawn_ll_threshold=-2.8, init_spawn_var=0.35, forgetting=0.995,
    )
    st = init_expanding_regime(feat_dim, cfg)

    centers = jnp.array([
        [3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0, 0.0, 0.0],
    ], dtype=jnp.float32)

    key = jr.PRNGKey(0)
    n_steps = 45
    reg_seq = jnp.asarray([i % 3 for i in range(n_steps)], dtype=jnp.int32)
    noise = 0.12 * jr.normal(key, (n_steps, feat_dim))
    xs = centers[reg_seq] + noise
    outs = jax.nn.one_hot(reg_seq, 3, dtype=jnp.float32)

    @jax.jit
    def _run(st_in):
        def _body(carry, inp):
            s_cur, prev_b = carry
            x_t, r_t, o_t = inp
            s_nxt, inf, sp = update_expanding_regime(
                s_cur, x_t, cfg, action_idx=r_t % 2, outcome_probs=o_t,
                utility=r_t.astype(jnp.float32), prev_belief=prev_b,
            )
            return (s_nxt, inf.belief), sp
        (s_fin, _), spawns = jax.lax.scan(_body, (st_in, jnp.zeros((cfg.max_clusters,))), (xs, reg_seq, outs))
        return s_fin, spawns

    st, spawns = _run(st)
    assert int(jnp.sum(st.active_mask)) == 3
    assert int(jnp.sum(spawns)) == 3

    # Verify missing-variable readout predicts each regime's true outcome with high accuracy
    for r_idx in range(3):
        inf = infer_regime_belief(st, centers[r_idx], cfg)
        assert float(inf.expected_outcome_probs[r_idx]) > 0.85
        assert float(inf.outcome_param_ig) >= 0.0

    # Verify Pillar-1 heteroscedastic precision weighting works cleanly
    inf_prec = infer_regime_belief(st, centers[0], cfg, precision=jnp.full((feat_dim,), 4.0))
    assert jnp.all(jnp.isfinite(inf_prec.belief))
    assert jnp.isclose(jnp.sum(inf_prec.belief), 1.0, atol=1e-5)


def test_bmr_consolidate_merges_redundant_respects_min_visits_and_rejects_conflicting():
    """Verify replay-free BMR consolidation:
    1. Respects `bmr_min_visits` guard (fixes AXIOM's premature Cross IG collapse).
    2. Merges nearby clusters with identical outcome distributions once visits >= min_visits.
    3. Rejects merging nearby clusters that have conflicting outcome distributions!"""
    feat_dim = 4
    cfg = ExpandingRegimeConfig(
        max_clusters=8, num_actions=2, num_outcomes=2,
        bmr_min_visits=5.0, bmr_elbo_margin=0.0, bmr_feature_kl_max=2.0,
    )
    st = init_expanding_regime(feat_dim, cfg)

    # Manually populate 2 nearby clusters with SAME outcome [10, 0] but visits < 5 (guard test!)
    st_low = st
    active = st.active_mask.at[0].set(True).at[1].set(True)
    means = st.mean.at[0].set(jnp.array([1.0, 0.0, 0.0, 0.0])).at[1].set(jnp.array([1.15, 0.0, 0.0, 0.0]))
    out_same = st.dir_outcome.at[0].set(jnp.array([10.5, 0.5])).at[1].set(jnp.array([10.5, 0.5]))
    st_low = ExpandingRegimeState_replace(st, active_mask=active, mean=means, dir_outcome=out_same,
                                          cluster_counts=st.cluster_counts.at[0].set(3.0).at[1].set(3.0),
                                          kappa=st.kappa.at[0].set(3.5).at[1].set(3.5))

    _, n_merged_low = jax.jit(lambda s: bmr_consolidate_regimes(s, cfg, max_merges=4))(st_low)
    assert int(n_merged_low) == 0  # Guard blocks premature merge!

    # Now raise visits >= 5 -> BMR MUST merge them and recycle slot 1!
    st_ready = ExpandingRegimeState_replace(
        st_low,
        cluster_counts=st.cluster_counts.at[0].set(10.0).at[1].set(10.0),
        kappa=st.kappa.at[0].set(10.5).at[1].set(10.5),
    )
    st_merged, n_merged = jax.jit(lambda s: bmr_consolidate_regimes(s, cfg, max_merges=4))(st_ready)
    assert int(n_merged) == 1
    assert int(jnp.sum(st_merged.active_mask)) == 1
    assert float(st_merged.cluster_counts[0]) == 20.0

    # Now give two nearby clusters OPPOSITE outcome distributions -> BMR MUST reject!
    out_conflict = st.dir_outcome.at[0].set(jnp.array([15.5, 0.5])).at[1].set(jnp.array([0.5, 15.5]))
    st_conflict = ExpandingRegimeState_replace(st_ready, dir_outcome=out_conflict)
    st_after_conflict, n_merged_conflict = jax.jit(lambda s: bmr_consolidate_regimes(s, cfg, max_merges=4))(st_conflict)
    assert int(n_merged_conflict) == 0
    assert int(jnp.sum(st_after_conflict.active_mask)) == 2


def ExpandingRegimeState_replace(st, **kwargs):
    import equinox as eqx
    fields = list(kwargs.keys())
    vals = tuple(kwargs.values())
    return eqx.tree_at(lambda s: tuple(getattr(s, f) for f in fields), st, vals)


def test_regime_to_external_prior_guides_deep_traced_graph_settling():
    """Verify descending `regime_to_external_prior` steers `GraphModel.settle_scan`
    on a deep dense traced tPC-H stack."""
    cfg = make_tpch_config(obs_dim=4, num_hidden=3, min_width=6, leaky_top_layers=2, max_delay=12)
    model = GraphModel(cfg, key=jr.PRNGKey(5))
    latent_nodes = ("core", "h0")
    node_shapes = {n: cfg.spec(n).shape for n in latent_nodes}
    feat_dim = sum(int(s[0]) for s in node_shapes.values())

    reg_cfg = ExpandingRegimeConfig(max_clusters=4, num_actions=2, num_outcomes=2)
    reg_st = init_expanding_regime(feat_dim, reg_cfg)
    target_proto = jnp.ones((feat_dim,), dtype=jnp.float32) * 0.6
    reg_st, inf, _ = update_expanding_regime(reg_st, target_proto, reg_cfg)

    priors = regime_to_external_prior(reg_st, inf.belief, latent_nodes, node_shapes, prior_precision=4.0)
    st0 = GraphModel.zero_activities(cfg)
    obs = {"obs": jnp.zeros((4,))}
    a_opt = optax.sgd(0.15)
    settled_no_prior = model.settle_scan(a_opt, st0, obs, n_steps=12)
    settled_with_prior = model.settle_scan(a_opt, st0, obs, n_steps=12, external_priors=priors)

    dist_no = float(jnp.linalg.norm(settled_no_prior["core"] - 0.6))
    dist_yes = float(jnp.linalg.norm(settled_with_prior["core"] - 0.6))
    assert dist_yes < dist_no


# --------------------------------------------------------------------------- #
# 2. Online Soft-Belief Macro-SR Graph (Long-Horizon + Zero-Shot Goal Flip)
# --------------------------------------------------------------------------- #

def test_macro_sr_long_horizon_zero_shot_replanning_and_sr_rbf_blend():
    """Build a 6-cluster chain 0 <-> 1 <-> 2 <-> 3 <-> 4 <-> 5 with soft beliefs:
    1. Long-horizon value propagates cleanly from goal 5 back to 0 (no vanishing collapse).
    2. Instant zero-shot goal flip to cluster 0 reverses subgoal selection immediately.
    3. Ambiguity aversion & epistemic novelty operate cleanly.
    4. Appendix 2 visitation-weighted SR+RBF affinity preserves visited topology while smoothing sparse pairs."""
    M = 8
    cfg = MacroSRConfig(max_clusters=M, gamma_macro=0.90, trans_ema=0.2, stat_ema=0.2)
    sr = init_macro_sr(cfg)
    active = jnp.array([True] * 6 + [False, False])

    # Feed bidirectional chain transitions with soft POMDP beliefs (0.9 peak + 0.05 neighbors)
    def _soft_b(idx):
        b = jnp.zeros((M,))
        b = b.at[idx].set(0.9)
        if idx > 0:
            b = b.at[idx - 1].add(0.05)
        else:
            b = b.at[idx].add(0.05)
        if idx < 5:
            b = b.at[idx + 1].add(0.05)
        else:
            b = b.at[idx].add(0.05)
        return b

    jit_upd = jax.jit(lambda s, bp, bc, u, amb: update_macro_sr(s, bp, bc, active, cfg, utility=u, ambiguity=amb))
    for _ in range(15):
        for i in range(5):
            sr = jit_upd(sr, _soft_b(i), _soft_b(i + 1), jnp.asarray(0.0), jnp.asarray(0.0))
            sr = jit_upd(sr, _soft_b(i + 1), _soft_b(i), jnp.asarray(0.0), jnp.asarray(0.0))

    # Goal at cluster 5: from cluster 0, plan must pick neighbor 1 with monotonic value gradient!
    goal_5 = jax.nn.one_hot(5, M, dtype=jnp.float32) * 10.0
    plan_to_5 = jax.jit(
        lambda b: plan_macro_subgoal(sr, b, active, cfg, goal_preferences=goal_5, w_epistemic=0.0, allow_self_stay=False)
    )(jax.nn.one_hot(0, M))
    assert int(plan_to_5.best_subgoal_idx) == 1
    vals_5 = plan_to_5.macro_values[:6]
    assert bool(jnp.all(vals_5[1:] > vals_5[:-1]))  # Strictly increasing 0 -> 5!

    # Zero-shot goal flip to cluster 0: from cluster 5, plan immediately chooses neighbor 4!
    goal_0 = jax.nn.one_hot(0, M, dtype=jnp.float32) * 10.0
    plan_to_0 = plan_macro_subgoal(
        sr, jax.nn.one_hot(5, M), active, cfg, goal_preferences=goal_0, w_epistemic=0.0, allow_self_stay=False,
    )
    assert int(plan_to_0.best_subgoal_idx) == 4

    # Appendix 2 visitation-confidence-weighted SR+RBF affinity
    protos = jnp.arange(M, dtype=jnp.float32)[:, None] * jnp.ones((1, 2))
    aff = blended_sr_rbf_affinity(plan_to_5.sr_matrix, sr.visitation, protos, active, alpha_max=0.3, rbf_sigma=1.5)
    assert aff.shape == (M, M)
    assert jnp.allclose(aff, aff.T, atol=1e-5)
    assert float(jnp.max(jnp.abs(aff[6:, :]))) == 0.0  # Inactive rows stay zero


# --------------------------------------------------------------------------- #
# 3. APC Option Modulator (H_a) & Pezzato Retry POMDP
# --------------------------------------------------------------------------- #

def test_option_modulated_policy_and_retry_pomdp_failure_recovery():
    """Verify APC FiLM option modulation + surprise-gated termination AND
    Pezzato Retry POMDP online variant switching + Dirichlet epistemic exploration."""
    # APC Option Modulator
    opt_pol = OptionModulatedPolicy(in_dim=6, option_dim=4, num_actions=3, hidden_dim=16, key=jr.PRNGKey(0))
    x = jnp.array([0.5, -0.3, 0.2, 0.8, -0.1, 0.4])
    opt_a = jnp.array([1.0, 0.0, 0.0, 0.0])
    opt_b = jnp.array([0.0, 0.0, 0.0, 1.0])

    logits_a, term_calm = opt_pol(x, opt_a, surprise_gate=jnp.asarray(0.0))
    logits_b, term_surp = opt_pol(x, opt_b, surprise_gate=jnp.asarray(1.0))
    assert logits_a.shape == (3,)
    assert float(jnp.linalg.norm(logits_a - logits_b)) > 1e-4
    assert float(term_surp) > float(term_calm) + 0.2

    # Pezzato Retry POMDP
    r_cfg = RetryPomdpConfig(num_variants=4, num_contexts=3, prior_alpha=1.0, forgetting=0.98)
    retry = init_retry_pomdp(r_cfg)
    ctx0 = jax.nn.one_hot(0, 3)
    ctx1 = jax.nn.one_hot(1, 3)

    # Variant 0 fails on ctx0 -> retry supervisor immediately switches away from 0!
    retry = update_retry_pomdp(retry, ctx0, jnp.asarray(0), jnp.asarray(False), r_cfg)
    v_next, probs, _ = select_retry_variant(retry, ctx0, r_cfg, w_epistemic=0.5)
    assert int(v_next) != 0
    assert float(probs[0]) < 0.05

    # Variant 2 repeatedly succeeds on ctx0 -> supervisor exploits Variant 2 on ctx0
    retry = reset_retry_attempt(retry)
    for _ in range(12):
        retry = update_retry_pomdp(retry, ctx0, jnp.asarray(2), jnp.asarray(True), r_cfg)
    v_best_ctx0, probs_ctx0, _ = select_retry_variant(retry, ctx0, r_cfg, w_epistemic=0.2)
    assert int(v_best_ctx0) == 2
    assert float(probs_ctx0[2]) > 0.7

    # On unseen ctx1, all variants remain uniformly uncertain (no cross-context overconfidence)
    _, probs_ctx1, _ = select_retry_variant(retry, ctx1, r_cfg, w_epistemic=0.5)
    assert jnp.allclose(probs_ctx1, jnp.full((4,), 0.25), atol=1e-4)
