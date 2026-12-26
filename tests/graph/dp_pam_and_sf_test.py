"""Rigorous tests for Phase 2:
- DP-Cache whitened novelty gating, rare-tail preservation, drift tracking & adaptive budget
- PAM familiarity-normalised temporal co-occurrence, novel-viewpoint robustness,
  cross-episode creative bridging (A -> B -> C), episodic specificity, and CLS replay to Titans/HOPE
- Conjugate-RLS Multi-Scale Successor Features (zero-shot goal replanning, epistemic novelty,
  topology-agnostic GraphModel & Design A5 `plan_discrete_efe` integration)
"""

import jax
import jax.numpy as jnp
import jax.random as jr

from pc_nox.memory import (
    DpBudgetConfig,
    PamAssociativeConfig,
    TitansHopeConfig,
    WhitenedSequenceMemoryConfig,
    dp_novelty_write_whitened_sequence_memory,
    init_dp_budget_state,
    init_pam_associative_state,
    init_titans_hope_memory,
    init_whitened_sequence_memory,
    normalized_cooccurrence_matrix,
    query_pam_associative,
    query_titans_hope_memory,
    query_whitened_sequence_memory,
    replay_pam_to_titans_hope,
    reset_pam_episode_trace,
    update_pam_cooccurrence,
)
from pc_nox.models.graph import (
    GraphModel,
    NodeSpec,
    GraphModelConfig,
    init_successor_feature_bank,
    make_sf_terminal_efe_fn,
    plan_discrete_efe,
    score_actions_from_sf,
    update_successor_feature_bank,
)
from pc_nox.core.eligibility import log_spaced_alphas


# --------------------------------------------------------------------------- #
# 1. DP-Cache Novelty Gating, Rare-Tail Preservation & Adaptive Budget
# --------------------------------------------------------------------------- #

def test_dp_cache_deduplicates_distinct_items_and_preserves_rare_tail():
    """On a redundant stream of K=8 distinct items repeated many times (with a rare-tail item),
    whitened DP-means must allocate exactly K=8 slots and retain 100% recall including the rare item."""
    dim = 16
    cap = 32
    k_items = 8
    mem_cfg = WhitenedSequenceMemoryConfig(
        capacity=cap, beta=25.0, similarity="whitened_cosine", whiten_mode="sherman_morrison",
        similarity_threshold=0.70,
    )
    dp_cfg = DpBudgetConfig(
        novelty_threshold=0.55, centroid_blend=0.1, base_budget=16, budget_temp_scale=16.0,
        enforce_adaptive_budget=False,
    )
    mem = init_whitened_sequence_memory(dim, mem_cfg)
    dp_st = init_dp_budget_state(cap, dp_cfg)

    # Orthonormal distinct items (item 7 is the rare tail: seen only once!)
    Q, _ = jnp.linalg.qr(jr.normal(jr.PRNGKey(0), (dim, dim)))
    items = Q[:k_items]  # (8, 16)

    # Stream: items 0..6 repeated 8x, item 7 seen only ONCE early on
    order = [7] + [i % 7 for i in range(56)]
    order_arr = jnp.asarray(order, dtype=jnp.int32)

    @jax.jit
    def _run_stream(mem_in, dp_in):
        def _step(carry, idx):
            m, d = carry
            vec = items[idx]
            m2, d2, _, alloc = dp_novelty_write_whitened_sequence_memory(
                m, d, vec, vec, jnp.asarray(1.0), mem_cfg, dp_cfg,
            )
            return (m2, d2), alloc
        return jax.lax.scan(_step, (mem_in, dp_in), order_arr)

    (mem, dp_st), allocs = _run_stream(mem, dp_st)

    assert int(jnp.sum(mem.valid)) == k_items
    assert int(dp_st.total_allocs) == k_items
    assert int(dp_st.total_merges) == len(order) - k_items

    # Verify rare-tail item 7 is recalled cleanly!
    rec_rare = query_whitened_sequence_memory(mem, items[7], mem_cfg)
    assert bool(rec_rare.hit)
    assert float(jnp.linalg.norm(rec_rare.value - items[7])) < 0.05


def test_dp_cache_adaptive_budget_expands_on_burst_and_consolidates():
    """Allocation-rate temperature T_t expands working budget M_t during novel bursts
    and prunes back toward M_0 during calm redundant phases within static JAX shapes."""
    dim = 16
    cap = 24
    mem_cfg = WhitenedSequenceMemoryConfig(capacity=cap, similarity="cosine", whiten_mode="none")
    dp_cfg = DpBudgetConfig(
        novelty_threshold=0.55, base_budget=6, budget_temp_scale=18.0, temp_ema_decay=0.2,
        min_budget=4, enforce_adaptive_budget=True,
    )
    mem = init_whitened_sequence_memory(dim, mem_cfg)
    dp_st = init_dp_budget_state(cap, dp_cfg)

    Q, _ = jnp.linalg.qr(jr.normal(jr.PRNGKey(3), (dim, dim)))

    # Phase 1: Burst of 14 distinct items -> temperature & dynamic budget rise sharply
    for i in range(14):
        mem, dp_st, _, _ = dp_novelty_write_whitened_sequence_memory(
            mem, dp_st, Q[i], Q[i], jnp.asarray(1.0), mem_cfg, dp_cfg,
        )
    burst_temp = float(dp_st.temperature)
    burst_budget = float(dp_st.current_budget)
    burst_active = int(jnp.sum(mem.valid))
    assert burst_temp > 0.6
    assert burst_budget > dp_cfg.base_budget + 8.0
    assert burst_active >= 10

    # Phase 2: Calm redundant phase repeating only items 0 & 1 -> temperature cools and active count shrinks
    for t in range(40):
        vec = Q[t % 2]
        mem, dp_st, _, _ = dp_novelty_write_whitened_sequence_memory(
            mem, dp_st, vec, vec, jnp.asarray(1.0), mem_cfg, dp_cfg,
        )
    calm_temp = float(dp_st.temperature)
    calm_budget = float(dp_st.current_budget)
    calm_active = int(jnp.sum(mem.valid))
    assert calm_temp < 0.1
    assert calm_budget < burst_budget - 6.0
    assert calm_active <= int(jnp.ceil(calm_budget)) + 1
    assert calm_active < burst_active


# --------------------------------------------------------------------------- #
# 2. PAM Cross-Boundary Recall, Creative Bridging, Familiarity & CLS Replay
# --------------------------------------------------------------------------- #

def test_pam_creative_bridging_novel_viewpoint_and_familiarity_normalisation():
    """Verify the exact DP-Cache + PAM synergies at B=1:
    1. Cross-boundary retrieval between orthogonal items A and B (zero cosine sim).
    2. Novel-viewpoint robustness: noisy cue (A + noise) snaps via W-MCAHN then traverses PAM.
    3. Cross-episode creative bridging (A -> B in ep1; B -> C in ep2 => 2-hop A -> C!).
    4. Familiarity normalisation suppresses a ubiquitous background item BG."""
    dim = 16
    cap = 16
    mem_cfg = WhitenedSequenceMemoryConfig(
        capacity=cap, beta=25.0, similarity="cosine", whiten_mode="none", similarity_threshold=0.65,
    )
    dp_cfg = DpBudgetConfig(novelty_threshold=0.5, enforce_adaptive_budget=False, centroid_blend=0.05)
    pam_cfg = PamAssociativeConfig(
        trace_decay=0.5, cooc_lr=0.5, base_decay=0.001, density_decay_scale=0.0,
        familiarity_weight=0.8, assoc_beta=12.0, symmetric=True,
    )

    mem = init_whitened_sequence_memory(dim, mem_cfg)
    dp_st = init_dp_budget_state(cap, dp_cfg)
    pam = init_pam_associative_state(cap)

    Q, _ = jnp.linalg.qr(jr.normal(jr.PRNGKey(9), (dim, dim)))
    A, B, C, BG = Q[0], Q[1], Q[2], Q[3]

    def _observe(m, d, p, item, reset=False):
        m, d, slot, _ = dp_novelty_write_whitened_sequence_memory(
            m, d, item, item, jnp.asarray(1.0), mem_cfg, dp_cfg,
        )
        act = jax.nn.one_hot(slot, cap, dtype=jnp.float32)
        p = update_pam_cooccurrence(p, act, m.valid, pam_cfg, salience=jnp.asarray(1.0), reset_trace=jnp.asarray(reset))
        return m, d, p

    # Episode 1 (repeated 3x): A -> B (never sees C!)
    for _ in range(3):
        mem, dp_st, pam = _observe(mem, dp_st, pam, A, reset=True)
        mem, dp_st, pam = _observe(mem, dp_st, pam, B, reset=False)

    # Episode 2 (repeated 3x): B -> C (never sees A! Shares persistent entity B via DP dedup!)
    for _ in range(3):
        mem, dp_st, pam = _observe(mem, dp_st, pam, B, reset=True)
        mem, dp_st, pam = _observe(mem, dp_st, pam, C, reset=False)

    # Verify DP deduplicated to exactly 3 persistent slots (A, B, C)
    assert int(jnp.sum(mem.valid)) == 3

    # 1. Cross-boundary 1-hop retrieval from a NOISY novel-viewpoint cue near A -> retrieves B!
    noisy_A = A + 0.15 * jr.normal(jr.PRNGKey(101), (dim,))
    res_1hop = jax.jit(
        lambda q: query_pam_associative(mem, pam, q, mem_cfg, pam_cfg, n_hops=1, retrieve_keys=True)
    )(noisy_A)
    assert bool(res_1hop.hit)
    # Outward snaps to A; Inward 1-hop traverses to orthogonal B
    assert float(jnp.dot(res_1hop.outward_value, A)) > 0.9
    assert float(jnp.dot(res_1hop.inward_value, B)) > 0.85

    # 2. Cross-episode Creative Bridging (2-hop): A -> B -> C across separate episodes!
    res_2hop = jax.jit(
        lambda q: query_pam_associative(mem, pam, q, mem_cfg, pam_cfg, n_hops=2, retrieve_keys=True)
    )(noisy_A)
    assert float(jnp.dot(res_2hop.inward_value, C)) > 0.75

    # 3. Familiarity normalisation suppresses ubiquitous static background BG
    pam_bg = reset_pam_episode_trace(pam)
    for _ in range(15):
        mem, dp_st, pam_bg = _observe(mem, dp_st, pam_bg, BG, reset=False)
    A_norm = normalized_cooccurrence_matrix(pam_bg, mem.valid, pam_cfg)
    assert float(jnp.max(jnp.diag(A_norm))) == 0.0
    assert jnp.all(jnp.isfinite(A_norm))


def test_pam_cls_replay_distils_into_titans_hope():
    """Verify CLS replay from Tier-3 PAM co-occurrence graph reduces Tier-2 Titans/HOPE associative error."""
    dim = 12
    cap = 8
    mem_cfg = WhitenedSequenceMemoryConfig(capacity=cap, similarity="cosine", whiten_mode="none")
    dp_cfg = DpBudgetConfig(novelty_threshold=0.5, enforce_adaptive_budget=False)
    pam_cfg = PamAssociativeConfig(trace_decay=0.4, cooc_lr=0.8, familiarity_weight=0.0, symmetric=False)
    titans_cfg = TitansHopeConfig(hidden_dim=32, chunk_periods=(1, 4), base_lr=0.35)

    mem = init_whitened_sequence_memory(dim, mem_cfg)
    dp_st = init_dp_budget_state(cap, dp_cfg)
    pam = init_pam_associative_state(cap)
    titans = init_titans_hope_memory(dim, titans_cfg, key=jr.PRNGKey(0))

    Q, _ = jnp.linalg.qr(jr.normal(jr.PRNGKey(5), (dim, dim)))
    X, Y = Q[0], Q[1]

    # Store X -> Y temporal association in Tier-3 DP-PAM
    for _ in range(3):
        mem, dp_st, s0, _ = dp_novelty_write_whitened_sequence_memory(mem, dp_st, X, X, jnp.asarray(1.0), mem_cfg, dp_cfg)
        pam = update_pam_cooccurrence(pam, jax.nn.one_hot(s0, cap), mem.valid, pam_cfg, reset_trace=jnp.asarray(True))
        mem, dp_st, s1, _ = dp_novelty_write_whitened_sequence_memory(mem, dp_st, Y, Y, jnp.asarray(1.0), mem_cfg, dp_cfg)
        pam = update_pam_cooccurrence(pam, jax.nn.one_hot(s1, cap), mem.valid, pam_cfg, reset_trace=jnp.asarray(False))

    mse_before = float(jnp.mean((query_titans_hope_memory(titans, X, titans_cfg).value - Y) ** 2))

    # Run CLS replay ticks (pure JAX JIT)
    jit_replay = jax.jit(
        lambda t_st, k: replay_pam_to_titans_hope(
            mem, pam, t_st, titans_cfg, pam_cfg, key=k, n_pairs=16, temperature=0.1,
        )
    )
    titans_after, replay_loss = jit_replay(titans, jr.PRNGKey(7))
    mse_after = float(jnp.mean((query_titans_hope_memory(titans_after, X, titans_cfg).value - Y) ** 2))

    assert jnp.isfinite(replay_loss)
    assert mse_after < 0.35 * mse_before


# --------------------------------------------------------------------------- #
# 3. Conjugate-RLS Successor Features (Zero-Shot Replanning + GraphModel)
# --------------------------------------------------------------------------- #

def test_successor_feature_bank_zero_shot_goal_replanning_and_epistemic_ig():
    """Train SuccessorFeatureBank with zero reward signal, then switch goal preferences
    zero-shot across 3 goals AND verify unvisited actions retain higher Pillar-2 param_ig."""
    num_actions = 3
    sf_dim = 3
    feat_dim = 4
    bank = init_successor_feature_bank(
        num_actions=num_actions,
        sf_dim=sf_dim,
        gammas=(0.5, 0.9),
        feature_dim=feat_dim,
        rf_dim=None,
        key=jr.PRNGKey(0),
    )

    s0 = jnp.array([1.0, 0.0, 0.0, 0.0])
    s_next_map = [
        jnp.array([0.0, 1.0, 0.0, 0.0]),  # action 0 -> feature 0
        jnp.array([0.0, 0.0, 1.0, 0.0]),  # action 1 -> feature 1
        jnp.array([0.0, 0.0, 0.0, 1.0]),  # action 2 -> feature 2
    ]
    phi_map = jnp.eye(3, dtype=jnp.float32)

    jit_upd = jax.jit(update_successor_feature_bank)

    # Visit actions 0 & 1 heavily (15x each), action 2 only 3x (so action 2 has higher epistemic IG!)
    for _ in range(15):
        bank = jit_upd(bank, s0, jnp.asarray(0), phi_map[0], s_next_map[0], jnp.asarray(True))
        bank = jit_upd(bank, s0, jnp.asarray(1), phi_map[1], s_next_map[1], jnp.asarray(True))
    for _ in range(3):
        bank = jit_upd(bank, s0, jnp.asarray(2), phi_map[2], s_next_map[2], jnp.asarray(True))

    # Zero-shot goal replanning across ALL 3 goals with zero retraining!
    for goal_idx in range(3):
        w_goal = jax.nn.one_hot(goal_idx, sf_dim, dtype=jnp.float32)
        probs, efe, prag, ig = score_actions_from_sf(bank, s0, w_goal, w_pragmatic=1.0, w_param_ig=0.0, beta=10.0)
        assert int(jnp.argmax(probs)) == goal_idx
        assert float(probs[goal_idx]) > 0.95

    # Verify epistemic Pillar-2 param_ig is strictly higher for under-visited action 2
    _, _, _, ig = score_actions_from_sf(bank, s0, jnp.zeros(sf_dim), w_pragmatic=0.0, w_param_ig=1.0)
    assert float(ig[2]) > float(ig[0]) + 0.1
    assert float(ig[2]) > float(ig[1]) + 0.1


def test_successor_feature_bank_with_conv_plus_deep_dense_traced_graph_and_efe():
    """Ensure SuccessorFeatureBank & `make_sf_terminal_efe_fn` work seamlessly on a
    hybrid Conv-bottom + Deep Dense Traced-top `GraphModel` (no TpchConvNode-only assumptions)."""
    # Build Conv bottom (c0) + 2 deep dense leaky traced layers above it (h0, core)!
    num_actions = 3
    cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 8, alpha=log_spaced_alphas(8, max_delay=10)),
            NodeSpec("h0", "tpch_hidden", 8, parents=("core",), alpha=log_spaced_alphas(8, max_delay=5)),
            NodeSpec("c0", "tpch_conv", (4, 4, 4), parents=("h0",)),
            NodeSpec("obs", "pcn_conv", (1, 8, 8), parents=("c0",), clamped=True, td_act_fn="identity",
                     options={"td_stride": 2, "td_kernel_size": 3, "td_padding": 1, "td_output_padding": 1}),
        ),
        input_size=num_actions,
        trace_mode="accumulate",
        td_act_fn="tanh",
    )
    model = GraphModel(cfg, key=jr.PRNGKey(2))
    st0 = GraphModel.zero_activities(cfg)

    # Read from the deep dense traced stack ("h0", "core") sitting above the conv layer!
    sf_bank = init_successor_feature_bank(
        model, ("h0", "core"), num_actions=num_actions, sf_dim=4, gammas=(0.5, 0.9), rf_dim="auto", key=jr.PRNGKey(3),
    )
    sf_bank = update_successor_feature_bank(
        sf_bank, st0, jnp.asarray(1), jnp.array([1.0, 0.0, 0.0, 0.0]), st0, jnp.asarray(False),
    )

    term_fn = make_sf_terminal_efe_fn(sf_bank, jnp.array([1.0, 0.0, 0.0, 0.0]))
    plan = jax.jit(
        lambda k: plan_discrete_efe(
            model, st0, num_actions=num_actions, horizon=2, key=k, n_particles=2,
            terminal_efe_fn=term_fn,
        )
    )(jr.PRNGKey(4))
    assert plan.action_probs.shape == (num_actions,)
    assert jnp.all(jnp.isfinite(plan.action_probs))
    assert jnp.isfinite(plan.best_efe)
