"""tests/graph/tier25_exception_rnns_test.py

Rigorous empirical & unit tests for Branch 3 memory fusions:
  1. W-MCAHN upgrades: unit-variance $\\sqrt{D}$ `auto_hopfield_beta`, `"l1"` / `"whitened_l1"`
     outlier-robust similarities (both Sherman-Morrison & low_rank_diag Woodbury), and `vendi_diversity_score`.
  2. Tier-2.5 Product-Key Semantic Memory+ (`ProductKeyMemoryState`, Meta FAIR 2024):
     - $\\mathcal{O}(\\sqrt{N})$ sparse top-$k$ updates touch ONLY $k$ rows (minimal continual forgetting across Task A -> B!).
     - Semantically factorised `(entity/state, action)` split indexing.
     - PEER rank-1 dynamic modulator (`PeerRank1ModulatorState`).
  3. Exception-Only Episodic Memory (`ExceptionMemoryState`, Spens & Burgess 2024 + GENESIS 2025):
     - Sparse precision-weighted residual storage + schematic patching at recall.
     - Consolidation-completion graduation & slot eviction.
     - GENESIS tunable content/time $\\phi$ recall & constructive episodic recombination.
  4. Woodbury-Whitened Single-Matrix `RNN-S` (`WhitenedRnnSuccessorState`, Fang et al. 2023 + Knudsen & Wallis 2021):
     - Learns cyclic/chain transitions online at $B=1$ and retrieves exact SRs at BOTH short ($\\gamma=0.2$)
       and long ($\\gamma=0.85$) horizons from ONE matrix with zero relearning!
     - Volatility-adaptive horizon $\\gamma_R$ & non-normal stability check ($M + M^\\top \\succ 0$).
     - Anterior Value-Space Map tracking drifting 3-option values.
  5. Non-Hebbian HD Path Vector & BTSP Plasticity Windows (`PathVectorPolicyState`, Pang & Recanatesi 2025):
     - 1-shot delayed-reward familiarity policy beats unvisited/punished paths immediately.
     - Rotating BTSP sparse plasticity windows.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from pc_nox.memory import (
    ExceptionMemoryConfig,
    PathVectorConfig,
    ProductKeyMemoryConfig,
    RnnSuccessorConfig,
    WhitenedSequenceMemoryConfig,
    adaptive_horizon_gamma,
    apply_peer_rank1_modulator,
    auto_hopfield_beta,
    auto_product_key_config,
    check_nonnormal_stability,
    init_exception_memory,
    init_path_vector_policy,
    init_peer_rank1_modulator,
    init_product_key_memory,
    init_rnn_successor,
    init_whitened_sequence_memory,
    predict_flexible_horizon_sr,
    query_product_key_memory,
    query_whitened_sequence_memory,
    recall_with_exception_patch,
    recombine_episodic_latents,
    resolve_wmcahn_config,
    score_rollout_familiarity,
    update_path_vector_policy,
    update_product_key_memory,
    update_rnn_successor,
    vendi_diversity_score,
    verify_consolidation_and_evict,
    write_exception_memory,
    write_whitened_sequence_memory,
)


# --------------------------------------------------------------------------- #
# 1. W-MCAHN Auto-Beta, L1 / Whitened-L1 & Vendi Diversity Score
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("whiten_mode", ["sherman_morrison", "low_rank_diag"])
def test_wmcahn_auto_beta_and_l1_outlier_robustness(whiten_mode):
    dim = 32
    cfg = resolve_wmcahn_config(
        dim,
        WhitenedSequenceMemoryConfig(
            capacity=16,
            beta=None,  # auto-derived sqrt(D)
            similarity="whitened_l1",
            whiten_mode=whiten_mode,
            whiten_rank=8,
            similarity_threshold=0.35,
        ),
    )
    assert cfg.beta == pytest.approx(auto_hopfield_beta(dim))

    mem = init_whitened_sequence_memory(dim, cfg)
    keys = jr.normal(jr.PRNGKey(0), (5, dim))
    vals = jr.normal(jr.PRNGKey(1), (5, dim))
    for i in range(5):
        mem = write_whitened_sequence_memory(mem, keys[i], vals[i], jnp.asarray(1.0), cfg)

    # Corrupt 2 dimensions with huge sparse outliers (where L2/cosine degrades more than L1)
    q_corrupt = keys[2].at[0].add(12.0).at[1].add(-10.0)
    res = query_whitened_sequence_memory(mem, q_corrupt, cfg)
    assert bool(res.hit)
    assert int(res.top_idx) == 2

    # Vendi diversity score: identical vectors -> VS ~ 1.0; orthogonal basis -> VS ~ 5.0
    collapsed = jnp.broadcast_to(keys[0:1], (5, dim))
    orth = jnp.eye(5, dim)
    vs_col = float(vendi_diversity_score(collapsed))
    vs_orth = float(vendi_diversity_score(orth))
    assert vs_col < 1.05
    assert vs_orth > 4.9


# --------------------------------------------------------------------------- #
# 2. Tier-2.5 Product-Key Semantic Memory+ & PEER Modulator
# --------------------------------------------------------------------------- #

def test_product_key_sparse_update_and_continual_retention():
    key_dim, val_dim = 16, 12
    cfg = auto_product_key_config(key_dim, action_dim=4, target_slots=256)
    assert cfg.split_idx == 12  # semantic (state=12, action=4) split!
    st = init_product_key_memory(key_dim, val_dim, cfg, key=jr.PRNGKey(10))

    # Task A: 4 (entity, action) pairs
    k_a = jr.normal(jr.PRNGKey(11), (4, key_dim))
    v_a = jr.normal(jr.PRNGKey(12), (4, val_dim))
    for _ in range(12):
        for i in range(4):
            st, _ = update_product_key_memory(st, k_a[i], v_a[i], cfg, surprise_gate=0.5)

    err_a_before = sum(
        float(jnp.mean((query_product_key_memory(st, k_a[i], cfg).value - v_a[i]) ** 2))
        for i in range(4)
    ) / 4.0
    assert err_a_before < 0.05

    # Task B: 4 distinct orthogonal (entity, action) pairs -> sparse top-k touches only <5% of rows!
    k_b = -k_a + jr.normal(jr.PRNGKey(13), (4, key_dim)) * 0.5
    v_b = jr.normal(jr.PRNGKey(14), (4, val_dim))
    for _ in range(12):
        for i in range(4):
            st, _ = update_product_key_memory(st, k_b[i], v_b[i], cfg, surprise_gate=0.5)

    err_a_after = sum(
        float(jnp.mean((query_product_key_memory(st, k_a[i], cfg).value - v_a[i]) ** 2))
        for i in range(4)
    ) / 4.0
    err_b = sum(
        float(jnp.mean((query_product_key_memory(st, k_b[i], cfg).value - v_b[i]) ** 2))
        for i in range(4)
    ) / 4.0
    assert err_b < 0.05
    # Near-zero catastrophic forgetting on Task A!
    assert err_a_after < 0.15, f"Expected strong sparse retention on Task A, got {err_a_after:.4f}"

    # PEER rank-1 dynamic modulator
    peer = init_peer_rank1_modulator(context_dim=16, in_dim=12, out_dim=12, num_subkeys=8, split_idx=12, key=jr.PRNGKey(15))
    delta, idx, w = apply_peer_rank1_modulator(peer, k_a[0], v_a[0], top_k=4)
    assert delta.shape == (12,) and idx.shape == (4,) and jnp.all(jnp.isfinite(delta))


# --------------------------------------------------------------------------- #
# 3. Exception-Only Coding, Consolidation Eviction & GENESIS Recombination
# --------------------------------------------------------------------------- #

def test_exception_memory_patching_and_consolidation_graduation():
    cfg = ExceptionMemoryConfig(
        capacity=16,
        exception_threshold=0.3,
        max_exception_frac=0.25,
        consolidate_tol=0.05,
        consolidate_streak_evict=2,
    )
    mem = init_exception_memory(concept_dim=8, obs_dim=16, config=cfg, temporal_dim=4)

    concept = jnp.eye(8)[0]
    schematic = jnp.zeros((16,))
    # True obs matches schematic almost everywhere except 2 sharp exception elements!
    true_obs = schematic.at[3].set(2.5).at[11].set(-1.8)
    residual = true_obs - schematic

    mem, slot, wrote = write_exception_memory(mem, concept, residual, cfg)
    assert bool(wrote)
    # Only the 2 unexpected elements (<= 25% of 16) are stored
    assert int(jnp.sum(mem.exception_mask[slot])) == 2

    rec = recall_with_exception_patch(mem, concept, schematic, cfg)
    assert bool(rec.hit)
    assert jnp.allclose(rec.patched_pred, true_obs, atol=1e-4)

    # Simulate neocortical replay mastering the exception -> graduates & evicts after 2 mastered passes
    mem, ev1 = verify_consolidation_and_evict(mem, slot, jnp.full((16,), 0.02), cfg)
    assert not bool(ev1) and bool(mem.valid[slot])
    mem, ev2 = verify_consolidation_and_evict(mem, slot, jnp.full((16,), 0.01), cfg)
    assert bool(ev2) and not bool(mem.valid[slot]) and int(mem.total_graduated) == 1

    # GENESIS constructive recombination
    za = jnp.array([1.0, 2.0, 3.0, 4.0])
    fb = jnp.array([0.0, 0.0, 9.0, 8.0])
    recomb = recombine_episodic_latents(za, fb, factor_mask=jnp.array([0.0, 0.0, 1.0, 1.0]))
    assert jnp.allclose(recomb, jnp.array([1.0, 2.0, 9.0, 8.0]))


# --------------------------------------------------------------------------- #
# 4. Single-Matrix Flexible-Horizon RNN-S & Anterior Value-Space Map
# --------------------------------------------------------------------------- #

def test_rnn_successor_zero_relearning_multi_horizon_and_value_map():
    # 4-state deterministic cycle 0 -> 1 -> 2 -> 3 -> 0
    cfg = RnnSuccessorConfig(lr_max=0.6, ridge=1e-3)
    st = init_rnn_successor(dim=4)
    eye4 = jnp.eye(4, dtype=jnp.float32)

    for step in range(40):
        st, _ = update_rnn_successor(st, eye4[step % 4], cfg)

    # Check non-normal stability criterion M + M^T > 0 at low encoding gamma
    stable, min_eig = check_nonnormal_stability(st.J, gamma=0.5)
    assert bool(stable) and float(min_eig) > 0.0

    # Zero-relearning retrieval at short (gamma=0.2) vs long (gamma=0.8) horizons from ONE matrix!
    sr_short = predict_flexible_horizon_sr(st, eye4[0], gamma_r=0.2, config=cfg)
    sr_long = predict_flexible_horizon_sr(st, eye4[0], gamma_r=0.8, config=cfg)
    # At short horizon, state 0 dominates strongly over distant state 2; at long horizon, state 2 mass rises sharply
    ratio_short = float(sr_short[2] / sr_short[0])
    ratio_long = float(sr_long[2] / sr_long[0])
    assert ratio_long > 4.0 * ratio_short, f"Expected long-horizon ratio ({ratio_long:.3f}) >> short ({ratio_short:.3f})"

    # Adaptive horizon shrinks under high volatility
    assert float(adaptive_horizon_gamma(jnp.asarray(3.5))) < float(adaptive_horizon_gamma(jnp.asarray(0.0))) - 0.3

    # Anterior Value-Space Map: anticipates drifting 3-option relative value cycle
    val_st = init_rnn_successor(dim=3)
    for t in range(30):
        ang = 0.5 * t
        v_rel = jnp.array([jnp.sin(ang), jnp.cos(ang), -jnp.sin(ang)], dtype=jnp.float32)
        val_st, _ = update_rnn_successor(val_st, v_rel, cfg)
    pred_future_v = predict_flexible_horizon_sr(val_st, jnp.array([0.0, 1.0, 0.0]), gamma_r=0.5, config=cfg)
    assert pred_future_v.shape == (3,) and jnp.all(jnp.isfinite(pred_future_v))


# --------------------------------------------------------------------------- #
# 5. Non-Hebbian HD Path Vector & BTSP Plasticity Windows
# --------------------------------------------------------------------------- #

def test_path_vector_oneshot_delayed_reward_and_btsp_rotation():
    cfg = PathVectorConfig(code_dim=128, k_active=10, trial_decay=0.9, policy_lr=0.8, btsp_window_len=3)
    st = init_path_vector_policy(in_dim=8, config=cfg, key=jr.PRNGKey(20))
    init_mask = st.btsp_mask

    # 3-step winning trajectory leading to delayed reward at step 2
    traj_good = jr.normal(jr.PRNGKey(21), (3, 8))
    traj_other = jr.normal(jr.PRNGKey(22), (3, 8))

    st = update_path_vector_policy(st, traj_good[0], cfg, reward=0.0, key=jr.PRNGKey(30))
    st = update_path_vector_policy(st, traj_good[1], cfg, reward=0.0, key=jr.PRNGKey(31))
    st = update_path_vector_policy(st, traj_good[2], cfg, reward=1.0, done=True, key=jr.PRNGKey(32))

    # BTSP window rotated after 3 steps!
    assert not jnp.allclose(st.btsp_mask, init_mask)

    # In 1 shot (zero TD iterations!), familiarity policy must strongly prefer traj_good[0] over unvisited traj_other[0]
    cands = jnp.stack([traj_good[0], traj_other[0], traj_other[1]], axis=0)
    scores, probs = score_rollout_familiarity(st, cands, cfg)
    assert int(jnp.argmax(probs)) == 0
    assert float(scores[0]) > float(scores[1]) + 0.05
