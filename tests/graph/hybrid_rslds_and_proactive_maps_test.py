"""tests/graph/hybrid_rslds_and_proactive_maps_test.py

Rigorous unit & empirical tests for Branch 4 features:
  1. Maxwell's Demon MI Active-Learning Gate (`maxwells_demon_dirichlet_update`,
     Friston et al., 2024b) & $\\Delta F + \\Delta G + \\Delta H$ active model selection.
  2. Proactive Cognitive Map Upgrades (AIMAPP, de Tinguy et al., 2023/2026; Friston et al., 2024a):
     - Prospective frontier slot allocation (respecting max_out_degree cap).
     - 4-Regime localization confidence gating (freezes structural writes when kidnapped/lost,
       flags appearance drift for multi-view attachment).
     - Asymmetric signed edge unlearning on blocked transitions.
     - Exact backward inductive reachability $H$ (monotone hop gradient + dead-end barrier).
     - Jeffreys-KL information-geometry cluster affinity & cross-boundary rollout prior swapping.
  3. Online $B=1$ Nonparametric Hybrid rSLDS (`OnlineHybridRsldsState`, Collis et al., 2024)
     + First-Exit Semi-MDP + Interior Subgoal Extraction + Cached DARE/LQR +
     Velocity Laplace-BMR (`accumulate_velocity_laplace_bmr`, Priorelli & Stoianov, 2025).
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from pc_nox.models.graph import (
    ExpandingRegimeConfig,
    MacroSRConfig,
    OnlineHybridRsldsConfig,
    accumulate_velocity_laplace_bmr,
    active_model_selection_score,
    backward_inductive_reachability,
    check_localization_confidence,
    compute_rslds_mode_lqr,
    cross_boundary_rollout_prior,
    extract_mode_interior_subgoal,
    init_expanding_regime,
    init_macro_sr,
    init_online_hybrid_rslds,
    jeffreys_kl_cluster_affinity,
    maxwells_demon_dirichlet_gate,
    maxwells_demon_dirichlet_update,
    register_prospective_frontier,
    signed_edge_unlearning_update,
    solve_dare_lqr_controller,
    update_expanding_regime,
    update_online_hybrid_rslds,
)


# --------------------------------------------------------------------------- #
# 1. Maxwell's Demon Mutual-Information Active-Learning Gate
# --------------------------------------------------------------------------- #

def test_maxwells_demon_assimilates_crisp_and_rejects_blurring_updates():
    # Start with a cleanly structured 3x3 diagonal likelihood matrix
    counts = jnp.eye(3, dtype=jnp.float32) * 5.0 + 0.5

    # Crisp informative observation aligned with state 0 -> increases MI -> high gate
    crisp_o = jnp.array([1.0, 0.0, 0.0])
    crisp_s = jnp.array([1.0, 0.0, 0.0])
    gate_crisp, dmi_crisp = maxwells_demon_dirichlet_gate(counts, jnp.outer(crisp_o, crisp_s), precision_alpha=25.0)

    # Noisy uniform/blurring observation on state 0 -> decreases MI -> low gate
    noisy_o = jnp.array([0.33, 0.33, 0.34])
    gate_noisy, dmi_noisy = maxwells_demon_dirichlet_gate(counts, jnp.outer(noisy_o, crisp_s), precision_alpha=25.0)

    assert float(dmi_crisp) > 0.0 and float(dmi_noisy) < 0.0
    assert float(gate_crisp) > float(gate_noisy) + 0.3

    upd, g, _ = maxwells_demon_dirichlet_update(counts, crisp_o, crisp_s, precision_alpha=25.0)
    assert float(upd[0, 0]) > float(counts[0, 0]) + 0.4

    # Active model selection score: positive when VFE + MI beat novelty prior
    s_accept = active_model_selection_score(jnp.asarray(2.0), jnp.asarray(2.0), novelty_prior_prob=0.1)
    s_reject = active_model_selection_score(jnp.asarray(0.1), jnp.asarray(0.0), novelty_prior_prob=0.05)
    assert float(s_accept) > 0.0 and float(s_reject) < 0.0


# --------------------------------------------------------------------------- #
# 2. Proactive Cognitive Map Upgrades
# --------------------------------------------------------------------------- #

def test_proactive_frontier_confidence_gating_reachability_and_jeffreys():
    reg_cfg = ExpandingRegimeConfig(max_clusters=8, num_actions=2, num_outcomes=3, init_spawn_var=0.25)
    sr_cfg = MacroSRConfig(max_clusters=8)
    reg = init_expanding_regime(feat_dim=4, config=reg_cfg)
    sr = init_macro_sr(sr_cfg)
    unvisited = jnp.zeros((8,), dtype=jnp.bool_)

    # Seed 3 observed clusters at distinct locations
    z0 = jnp.array([0.0, 0.0, 0.0, 0.0])
    z1 = jnp.array([3.0, 0.0, 0.0, 0.0])
    z2 = jnp.array([6.0, 0.0, 0.0, 0.0])
    reg, inf0, _ = update_expanding_regime(reg, z0, reg_cfg)
    reg, inf1, _ = update_expanding_regime(reg, z1, reg_cfg)
    reg, inf2, _ = update_expanding_regime(reg, z2, reg_cfg)

    # Pre-allocate a prospective frontier cluster at z_frontier = [9, 0, 0, 0]
    reg, sr, unvisited, f_slot, alloc = register_prospective_frontier(
        reg, sr, unvisited,
        from_cluster=jnp.asarray(2), action_idx=jnp.asarray(0),
        predicted_latent=jnp.array([9.0, 0.0, 0.0, 0.0]),
        config=reg_cfg, max_out_degree=6,
    )
    assert bool(alloc) and bool(unvisited[f_slot]) and bool(reg.active_mask[f_slot])

    # 4-regime confidence gating: sharp belief vs uniform "kidnapped" belief vs appearance drift
    sharp_b = jnp.zeros((8,)).at[0].set(0.96).at[1].set(0.02).at[2].set(0.02)
    lost_b = jnp.zeros((8,)).at[0].set(0.25).at[1].set(0.25).at[2].set(0.25).at[3].set(0.25)
    res_conf = check_localization_confidence(sharp_b, reg.active_mask, z_lost_threshold=1.5)
    res_lost = check_localization_confidence(lost_b, reg.active_mask, z_lost_threshold=1.5)
    res_drift = check_localization_confidence(
        sharp_b, reg.active_mask,
        transition_entropy=jnp.asarray(0.1), obs_log_lik=jnp.asarray(-5.0),
        z_lost_threshold=1.5,
    )
    assert int(res_conf.regime) == 0 and bool(res_conf.allow_structural_write)
    assert int(res_lost.regime) == 2 and not bool(res_lost.allow_structural_write) and bool(res_lost.boost_epistemic)
    assert int(res_drift.regime) == 3 and bool(res_drift.suggest_multiview)

    # Chain 0 -> 1 -> 2 -> 3 (goal at 3) and disconnected dead-end 4
    T = jnp.zeros((8, 8), dtype=jnp.float32)
    T = T.at[0, 1].set(1.0).at[1, 2].set(1.0).at[2, 3].set(1.0).at[3, 3].set(1.0).at[4, 4].set(1.0)
    act_5 = jnp.zeros((8,), dtype=jnp.bool_).at[:5].set(True)
    goal_3 = jnp.zeros((8,), dtype=jnp.float32).at[3].set(1.0)
    hop_score, H_cost = backward_inductive_reachability(T, goal_3, act_5, max_hops=5)
    # Monotone ordering: goal (3) < 1-hop (2) < 2-hop (1) < 3-hop (0) < unreachable dead-end (4)
    assert float(H_cost[3]) < float(H_cost[2]) < float(H_cost[1]) < float(H_cost[0]) < float(H_cost[4])

    # Asymmetric signed edge unlearning severs blocked edge (0 -> 1) immediately
    sr_chain = sr.__class__(
        trans_counts=T.at[0, 0].set(0.2).at[0, 1].set(0.8),
        visitation=sr.visitation, mean_utility=sr.mean_utility,
        mean_ambiguity=sr.mean_ambiguity, steps=sr.steps,
    )
    sr_un = signed_edge_unlearning_update(sr_chain, jnp.asarray(0), jnp.asarray(1), edge_blocked=True, forward_decay=0.8)
    assert float(sr_un.trans_counts[0, 1]) < float(sr_chain.trans_counts[0, 1]) - 0.2

    # Jeffreys-KL cluster affinity: symmetric, diagonal=1 for active, closer clusters have higher affinity
    aff = jeffreys_kl_cluster_affinity(reg)
    assert jnp.allclose(aff, aff.T, atol=1e-5)
    assert float(aff[0, 1]) > float(aff[0, 2])

    # Cross-boundary rollout prior swapping returns finite prototype target
    tgt, next_b, prec = cross_boundary_rollout_prior(reg, sharp_b)
    assert tgt.shape == (4,) and jnp.all(jnp.isfinite(tgt)) and float(jnp.sum(next_b)) == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------- #
# 3. Online B=1 Hybrid rSLDS + Semi-MDP + DARE/LQR + Velocity Laplace-BMR
# --------------------------------------------------------------------------- #

def test_online_hybrid_rslds_discovers_piecewise_modes_and_lqr_stabilizes():
    cfg = OnlineHybridRsldsConfig(
        max_modes=4,
        max_dwell_steps=20,
        spawn_mse_threshold=0.15,
        boundary_lr=0.2,
    )
    st = init_online_hybrid_rslds(latent_dim=2, action_dim=1, config=cfg, key=jr.PRNGKey(0))

    # Regime 0 (x[0] < 0): moves right (+0.5 * a + [0.4, 0.0])
    # Regime 1 (x[0] >= 0): moves sharply down (+0.5 * a + [0.0, -1.5])
    wakeups = 0
    spawned_any = False
    for t in range(40):
        in_r1 = (t // 10) % 2 == 1
        h_prev = jnp.array([2.0, 0.0]) if in_r1 else jnp.array([-2.0, 0.0])
        a_prev = jnp.array([0.2 * ((t % 3) - 1)], dtype=jnp.float32)
        if not in_r1:
            h_curr = h_prev + jnp.array([0.4 + 0.5 * a_prev[0], 0.0])
        else:
            h_curr = h_prev + jnp.array([0.0, -1.5 + 0.5 * a_prev[0]])
        st, res = update_online_hybrid_rslds(st, h_prev, a_prev, h_curr, cfg)
        wakeups += int(res.semi_mdp_wakeup)
        spawned_any = spawned_any or bool(res.spawned_mode)

    assert spawned_any, "Expected rSLDS to spawn a second piecewise-affine mode on dynamics regime change"
    assert int(jnp.sum(st.active_mask)) >= 2
    assert wakeups > 0

    # Interior subgoal extraction for mode 0 reaches high confidence
    h_sub, p_sub = extract_mode_interior_subgoal(st, target_mode=0, config=cfg)
    assert h_sub.shape == (2,) and float(p_sub) > 0.5

    # DARE/LQR solver stabilizes a double-integrator-like linear system
    A = jnp.array([[1.0, 0.5], [0.0, 1.0]], dtype=jnp.float32)
    B = jnp.array([[0.125], [0.5]], dtype=jnp.float32)
    K_gain, P_mat = solve_dare_lqr_controller(A, B, jnp.eye(2), jnp.array([[0.1]]), n_iters=40)
    # Closed-loop matrix A - B K must have spectral radius < 1
    eigs = jnp.linalg.eigvals(A - B @ K_gain)
    assert float(jnp.max(jnp.abs(eigs))) < 0.95

    u_lqr, _, cost_lqr = compute_rslds_mode_lqr(st, 0, jnp.array([-1.0, 0.5]), h_sub, cfg)
    assert u_lqr.shape == (1,) and float(cost_lqr) >= 0.0 and jnp.all(jnp.isfinite(u_lqr))


def test_velocity_laplace_bmr_identifies_true_dynamics_basis():
    # 3 candidate basis velocities; true settled velocity matches basis 1
    f_cands = jnp.array([
        [+1.0, 0.0, 0.0],
        [0.0, -1.0, 0.5],
        [-1.0, +1.0, 0.0],
    ], dtype=jnp.float32)
    log_ev = jnp.zeros((3,), dtype=jnp.float32)
    for _ in range(5):
        log_ev, v_post = accumulate_velocity_laplace_bmr(
            log_ev,
            settled_velocity=jnp.array([0.05, -0.95, 0.48]),
            candidate_velocities=f_cands,
            posterior_precision=jnp.array([4.0, 4.0, 4.0]),
        )
    assert int(jnp.argmax(v_post)) == 1
    assert float(v_post[1]) > 0.95
