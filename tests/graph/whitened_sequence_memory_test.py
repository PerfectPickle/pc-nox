"""Unit and integration tests for `pc_nox.memory.whitened_sequence` (W-MCAHN)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.memory.episodic import context_dim
from pc_nox.memory.whitened_sequence import (
    WhitenedSequenceMemoryConfig,
    compute_whitening_stats,
    decay_whitened_sequence_memory,
    init_whitened_sequence_memory,
    make_sequence_memory_step,
    memorise_sequence_oneshot,
    query_top_k_branches,
    query_whitened_sequence_memory,
    recall_arbitrary_sequence,
    reconsolidate_whitened_sequence_memory,
    refresh_whitened_sequence_memory,
    write_whitened_sequence_memory,
)
from pc_nox.models.graph import GraphModel
from pc_nox.models.graph.runners import make_train_step, zero_states
from pc_nox.utils.node_specs import make_config, make_tpch_specs


# --------------------------------------------------------------------------- #
# 1. Config Validation & Exact Sherman-Morrison Mathematical Equivalence
# --------------------------------------------------------------------------- #

def test_config_validation():
    with pytest.raises(ValueError, match="capacity"):
        WhitenedSequenceMemoryConfig(capacity=0)
    with pytest.raises(ValueError, match="beta"):
        WhitenedSequenceMemoryConfig(beta=0.0)
    with pytest.raises(ValueError, match="similarity"):
        WhitenedSequenceMemoryConfig(similarity="hamming")
    with pytest.raises(ValueError, match="whiten_mode"):
        WhitenedSequenceMemoryConfig(whiten_mode="pca")
    with pytest.raises(ValueError, match="whiten_ridge"):
        WhitenedSequenceMemoryConfig(whiten_ridge=0.0)
    with pytest.raises(ValueError, match="cov_ewma_decay"):
        WhitenedSequenceMemoryConfig(cov_ewma_decay=1.0)
    with pytest.raises(ValueError, match="ttl_decay_rate"):
        WhitenedSequenceMemoryConfig(ttl_decay_rate=0.0)


@pytest.mark.parametrize("whiten_center", [False, True])
def test_sherman_morrison_matches_exact_ridge_inversion(whiten_center):
    """Exact cumulative Welford + Sherman-Morrison must match `(lambda I + scatter)^-1`."""
    rng = np.random.default_rng(123)
    D, N = 12, 20
    keys = jnp.asarray(rng.normal(0.0, 1.0, size=(N, D)).astype(np.float32))
    vals = jnp.asarray(rng.normal(0.0, 1.0, size=(N, D)).astype(np.float32))

    cfg_sm = WhitenedSequenceMemoryConfig(
        capacity=32, whiten_mode="sherman_morrison", whiten_center=whiten_center,
        whiten_ridge=1e-2, dedup_threshold=2.0,
    )
    cfg_ex = WhitenedSequenceMemoryConfig(
        capacity=32, whiten_mode="exact", whiten_center=whiten_center,
        whiten_ridge=1e-2, dedup_threshold=2.0,
    )
    mem_sm = init_whitened_sequence_memory(D, cfg_sm)
    mem_ex = init_whitened_sequence_memory(D, cfg_ex)

    for i in range(N):
        mem_sm = write_whitened_sequence_memory(mem_sm, keys[i], vals[i], jnp.asarray(1.0), cfg_sm)
        mem_ex = write_whitened_sequence_memory(mem_ex, keys[i], vals[i], jnp.asarray(1.0), cfg_ex)

    mu_sm, P_sm = compute_whitening_stats(mem_sm, cfg_sm)
    mu_ex, P_ex = compute_whitening_stats(mem_ex, cfg_ex)

    assert jnp.allclose(mu_sm, mu_ex, atol=1e-5)
    assert jnp.allclose(P_sm, P_ex, atol=1e-3, rtol=1e-3)

    # Single-key edge case with whiten_center=True must still match itself with similarity 1.0
    mem1 = init_whitened_sequence_memory(D, cfg_sm)
    mem1 = write_whitened_sequence_memory(mem1, keys[0], vals[0], jnp.asarray(1.0), cfg_sm)
    r1 = query_whitened_sequence_memory(mem1, keys[0], cfg_sm)
    assert bool(r1.hit)
    assert float(r1.confidence) == pytest.approx(1.0, abs=1e-4)
    assert jnp.allclose(r1.value, vals[0], atol=1e-4)


def test_ewma_sherman_morrison_stays_symmetric_psd():
    rng = np.random.default_rng(5)
    D = 10
    cfg = WhitenedSequenceMemoryConfig(
        capacity=32, whiten_mode="sherman_morrison", whiten_center=True,
        cov_ewma_decay=0.1, whiten_ridge=5e-2, dedup_threshold=2.0,
    )
    mem = init_whitened_sequence_memory(D, cfg)
    for i in range(25):
        x = jnp.asarray(rng.normal(0.0, 1.0, size=(D,)).astype(np.float32))
        y = jnp.asarray(rng.normal(0.0, 1.0, size=(D,)).astype(np.float32))
        mem = write_whitened_sequence_memory(mem, x, y, jnp.asarray(1.0), cfg)

    assert jnp.allclose(mem.precision, mem.precision.T, atol=1e-5)
    eigs = jnp.linalg.eigvalsh(mem.precision)
    assert float(jnp.min(eigs)) > 0.0
    assert jnp.all(jnp.isfinite(mem.precision))


# --------------------------------------------------------------------------- #
# 2. Bright-Frame Strong-Attractor Invariance & Correlated Retrieval
# --------------------------------------------------------------------------- #

def test_whitening_eliminates_bright_frame_attractor_collapse():
    """W-MCAHN must beat unwhitened Dot & Cosine MCAHN on correlated + bright-frame sequences."""
    rng = np.random.default_rng(42)
    D = 24
    bg = rng.normal(0.0, 1.0, size=(D,)).astype(np.float32)
    bg = bg / np.linalg.norm(bg) * 2.5

    # 30 correlated transitions (> D) with a 6x bright-frame distractor
    keys = np.stack([bg + rng.normal(0.0, 0.12, size=(D,)).astype(np.float32) for _ in range(30)])
    vals = rng.normal(0.0, 1.0, size=(30, D)).astype(np.float32)
    keys[7] = keys[7] * 6.0  # bright-frame distractor

    cfg_dot = WhitenedSequenceMemoryConfig(capacity=64, beta=15.0, similarity="dot", whiten_mode="none", dedup_threshold=2.0)
    cfg_cos = WhitenedSequenceMemoryConfig(capacity=64, beta=30.0, similarity="cosine", whiten_mode="none", dedup_threshold=2.0)
    cfg_wh = WhitenedSequenceMemoryConfig(capacity=64, beta=30.0, similarity="whitened_cosine", whiten_mode="sherman_morrison", whiten_ridge=1e-2, dedup_threshold=2.0)

    def eval_cfg(cfg):
        mem = init_whitened_sequence_memory(D, cfg)
        for i in range(30):
            mem = write_whitened_sequence_memory(mem, jnp.asarray(keys[i]), jnp.asarray(vals[i]), jnp.asarray(1.0), cfg)
        errs = []
        r = np.random.default_rng(99)
        for i in range(30):
            q = jnp.asarray(keys[i] + r.normal(0.0, 0.03, size=(D,)).astype(np.float32))
            res = query_whitened_sequence_memory(mem, q, cfg)
            errs.append(float(jnp.mean((res.value - vals[i]) ** 2)))
        return float(np.mean(errs))

    err_dot = eval_cfg(cfg_dot)
    err_cos = eval_cfg(cfg_cos)
    err_wh = eval_cfg(cfg_wh)

    assert err_wh < err_dot * 0.25
    assert err_wh < err_cos * 0.25


# --------------------------------------------------------------------------- #
# 3. TTL Lifecycle: Surprise Init, Dedup, Eviction, Decay & Reconsolidation
# --------------------------------------------------------------------------- #

def test_ttl_lifecycle_eviction_and_reconsolidation():
    cfg = WhitenedSequenceMemoryConfig(
        capacity=3, beta=20.0, similarity="whitened_cosine", whiten_mode="sherman_morrison",
        dedup_threshold=0.98, ttl_base=10.0, ttl_surprise_scale=20.0, ttl_max=100.0,
        ttl_decay_rate=0.5, ttl_evict_threshold=4.0, ttl_recall_boost=25.0,
    )
    mem = init_whitened_sequence_memory(4, cfg)
    e = jnp.eye(4, dtype=jnp.float32)

    mem = write_whitened_sequence_memory(mem, e[0], e[1], jnp.asarray(0.0), cfg)  # TTL=10
    mem = write_whitened_sequence_memory(mem, e[1], e[2], jnp.asarray(2.0), cfg)  # TTL=50
    mem = write_whitened_sequence_memory(mem, e[2], e[3], jnp.asarray(0.5), cfg)  # TTL=20
    assert jnp.allclose(mem.ttl, jnp.array([10.0, 50.0, 20.0]))

    # Dedup reinforces slot 0 in place
    mem = write_whitened_sequence_memory(mem, e[0], e[1], jnp.asarray(0.0), cfg)
    assert int(jnp.sum(mem.valid)) == 3
    assert float(mem.ttl[0]) == pytest.approx(15.0)

    # 4th distinct key evicts lowest-TTL slot (slot 0: 15 < 20 < 50)
    mem = write_whitened_sequence_memory(mem, e[3], e[0], jnp.asarray(1.0), cfg)
    assert jnp.allclose(mem.keys[0], e[3])
    assert float(mem.ttl[0]) == pytest.approx(30.0)

    # Reconsolidation boosts TTL & recall_count only when improved=True
    mem = reconsolidate_whitened_sequence_memory(mem, jnp.asarray(2), jnp.asarray(True), cfg)
    assert int(mem.recall_count[2]) == 1
    assert float(mem.ttl[2]) == pytest.approx(45.0)

    # 3x decay by 0.5 -> [3.75, 6.25, 5.625] -> slot 0 evicted (< 4.0)
    for _ in range(3):
        mem = decay_whitened_sequence_memory(mem, cfg)
    assert not bool(mem.valid[0])
    assert bool(mem.valid[1]) and bool(mem.valid[2])


# --------------------------------------------------------------------------- #
# 4. GraphModel Integration: 1-Shot Aliased Recall & Continual Online Step
# --------------------------------------------------------------------------- #

def _make_pretrained_tpch_and_alphabet(seed: int = 0, obs_dim: int = 12):
    rng = np.random.default_rng(seed)
    alphabet = np.tanh(rng.normal(0.0, 0.7, size=(10, obs_dim)).astype(np.float32))
    specs = make_tpch_specs(obs_dim=obs_dim, num_hidden=2, min_width=18, leaky_top_layers=1, max_delay=10)
    cfg = make_config(specs, td_act_fn="tanh", orthogonal_penalty=0.05, orthogonal_scope="rec", trace_mode="accumulate")
    model = GraphModel(cfg, key=jr.PRNGKey(seed))
    p_opt = optax.adam(4e-3)
    a_opt = optax.sgd(0.2)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    train_step = make_train_step(p_opt, a_opt, n_infer_steps=10)

    B = 8
    states = zero_states(model, B)
    for step in range(200):
        idx = rng.integers(0, len(alphabet), size=(B,))
        if step % 6 == 0:
            states = zero_states(model, B)
        model, opt_state, states, *_ = train_step(model, opt_state, {"obs": jnp.asarray(alphabet[idx])}, states_prev=states)
    return model, a_opt, alphabet


def test_oneshot_aliased_sequence_recall_offline_and_online():
    """tPC-H hidden-space W-MCAHN must de-alias `A->B->C->B->D` in 1 shot with zero weight updates."""
    model, a_opt, alphabet = _make_pretrained_tpch_and_alphabet(seed=0, obs_dim=12)
    idx_seq = [0, 1, 2, 1, 3, 4]  # repeated symbol 1 at t=1 and t=3!
    seq = jnp.asarray(alphabet[idx_seq])

    latent_nodes = ("h0", "h1", "core")
    mem_cfg = WhitenedSequenceMemoryConfig(
        capacity=32, beta=30.0, similarity="whitened_cosine",
        whiten_mode="sherman_morrison", whiten_ridge=1e-2, dedup_threshold=2.0,
    )
    mem = init_whitened_sequence_memory(context_dim(model, latent_nodes), mem_cfg)
    mem, _ = memorise_sequence_oneshot(model, mem, seq, latent_nodes, mem_config=mem_cfg, activity_optim=a_opt, n_infer_steps=12)
    assert int(jnp.sum(mem.valid)) == len(idx_seq) - 1

    # Offline open-loop recall from ONLY frame 0
    rec_off, conf_off = recall_arbitrary_sequence(
        model, mem, seq[:1], latent_nodes, horizon=len(idx_seq) - 1,
        mode="offline", mem_config=mem_cfg, activity_optim=a_opt, n_infer_steps=12,
    )
    assert rec_off.shape == (len(idx_seq) - 1, 12)
    assert jnp.all(jnp.isfinite(rec_off))
    assert float(jnp.min(conf_off)) > 0.9

    dists = np.sum((np.asarray(rec_off)[:, None, :] - alphabet[None, :, :]) ** 2, axis=-1)
    recalled_syms = list(np.argmin(dists, axis=-1))
    assert recalled_syms == idx_seq[1:]

    # Online mode must also match cleanly
    rec_on, _ = recall_arbitrary_sequence(
        model, mem, seq, latent_nodes, horizon=len(idx_seq) - 1,
        mode="online", mem_config=mem_cfg, activity_optim=a_opt, n_infer_steps=12,
    )
    dists_on = np.sum((np.asarray(rec_on)[:, None, :] - alphabet[None, :, :]) ** 2, axis=-1)
    assert list(np.argmin(dists_on, axis=-1)) == idx_seq[1:]

    # Also verify decoding works when latent_nodes omits h0 (top-down fill of h0)
    upper_nodes = ("h1", "core")
    mem_u = init_whitened_sequence_memory(context_dim(model, upper_nodes), mem_cfg)
    mem_u, _ = memorise_sequence_oneshot(model, mem_u, seq, upper_nodes, mem_config=mem_cfg, activity_optim=a_opt, n_infer_steps=10)
    rec_u, _ = recall_arbitrary_sequence(
        model, mem_u, seq[:1], upper_nodes, horizon=3,
        mode="offline", mem_config=mem_cfg, activity_optim=a_opt, n_infer_steps=10,
    )
    assert rec_u.shape == (3, 12)
    assert jnp.all(jnp.isfinite(rec_u))


def test_make_sequence_memory_step_online_and_with_param_updates(tmp_path):
    model, a_opt, alphabet = _make_pretrained_tpch_and_alphabet(seed=1, obs_dim=12)
    latent_nodes = ("h0", "h1", "core")
    cfg = WhitenedSequenceMemoryConfig(
        capacity=32, beta=25.0, similarity="whitened_cosine",
        whiten_mode="sherman_morrison", whiten_ridge=1e-2,
        similarity_threshold=0.75, dedup_threshold=0.95,
        ttl_base=20.0, ttl_decay_rate=0.99, ttl_recall_boost=20.0,
        prior_precision=0.25,
    )
    mem = init_whitened_sequence_memory(context_dim(model, latent_nodes), cfg)
    step = make_sequence_memory_step(a_opt, latent_nodes, cfg, n_infer_steps=10)
    zeros = GraphModel.zero_activities(model.config)
    seq = jnp.asarray(alphabet[[0, 1, 2, 1, 3, 4]])

    # Pass 1: 1-shot acquisition (0 hits)
    st = zeros
    for t in range(len(seq)):
        _, _, mem, st, info = step(model, mem, st, {"obs": seq[t]}, has_prev=jnp.asarray(t > 0))
    assert int(jnp.sum(mem.valid)) == len(seq) - 1

    # Pass 2: immediate 1-shot recall & reconsolidation reduces combined_mse well below base_mse
    st = zeros
    base_mses, comb_mses, hits = [], [], 0
    for t in range(len(seq)):
        _, _, mem, st, info = step(model, mem, st, {"obs": seq[t]}, has_prev=jnp.asarray(t > 0))
        if t > 0:
            base_mses.append(float(info["base_mse"]))
            comb_mses.append(float(info["combined_mse"]))
            hits += int(bool(info["recall_hit"]))
    assert hits >= 4
    assert np.mean(comb_mses) < np.mean(base_mses) * 0.5
    assert int(jnp.max(mem.recall_count)) >= 1

    # Equinox leaf serialisation round-trip for WhitenedSequenceMemoryState
    ckpt = tmp_path / "wmcahn.eqx"
    eqx.tree_serialise_leaves(ckpt, mem)
    mem_loaded = eqx.tree_deserialise_leaves(ckpt, init_whitened_sequence_memory(context_dim(model, latent_nodes), cfg))
    assert jnp.allclose(mem_loaded.keys, mem.keys)
    assert jnp.allclose(mem_loaded.precision, mem.precision)
    assert jnp.array_equal(mem_loaded.valid, mem.valid)

    # Also verify optional online param_optim works cleanly
    p_opt = optax.adam(1e-4)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    step_train = make_sequence_memory_step(a_opt, latent_nodes, cfg, param_optim=p_opt, n_infer_steps=6)
    model2, opt_state2, mem2, st2, info2 = step_train(
        model, mem, st, {"obs": seq[0]}, has_prev=jnp.asarray(True), param_opt_state=opt_state,
    )
    assert jnp.isfinite(info2["combined_mse"])
    for leaf in jax.tree_util.tree_leaves(eqx.filter(model2, eqx.is_array)):
        assert jnp.all(jnp.isfinite(leaf))


# --------------------------------------------------------------------------- #
# 5. Four W-MCAHN Upgrades: Low-Rank+Diag, Branch-Aware, Surprise-Gated, Refresh
# --------------------------------------------------------------------------- #

def test_low_rank_diag_whitening_exact_low_rank_and_high_dim_scaling():
    """O(D*r) low_rank_diag avoids D x D allocation, matches exact on low-rank data,
    and scales cleanly to D=1024 with bright-frame resistance."""
    rng = np.random.default_rng(7)
    # 1. Exact agreement with exact ridge when number of keys <= rank
    D, r = 16, 8
    keys = jnp.asarray(rng.normal(0.0, 1.0, size=(6, D)).astype(np.float32))
    vals = jnp.asarray(rng.normal(0.0, 1.0, size=(6, D)).astype(np.float32))
    cfg_lr = WhitenedSequenceMemoryConfig(
        capacity=16, whiten_mode="low_rank_diag", whiten_rank=r,
        whiten_ridge=1e-2, dedup_threshold=2.0,
    )
    cfg_ex = WhitenedSequenceMemoryConfig(
        capacity=16, whiten_mode="exact", whiten_ridge=1e-2, dedup_threshold=2.0,
    )
    m_lr = init_whitened_sequence_memory(D, cfg_lr)
    m_ex = init_whitened_sequence_memory(D, cfg_ex)
    assert m_lr.precision.shape == (1, 1)  # no D x D allocation!
    for i in range(6):
        m_lr = write_whitened_sequence_memory(m_lr, keys[i], vals[i], jnp.asarray(1.0), cfg_lr)
        m_ex = write_whitened_sequence_memory(m_ex, keys[i], vals[i], jnp.asarray(1.0), cfg_ex)

    q = keys[2] + jnp.asarray(rng.normal(0.0, 0.05, size=(D,)).astype(np.float32))
    r_lr = query_whitened_sequence_memory(m_lr, q, cfg_lr)
    r_ex = query_whitened_sequence_memory(m_ex, q, cfg_ex)
    assert jnp.allclose(r_lr.attn, r_ex.attn, atol=1e-4)
    assert jnp.allclose(r_lr.value, r_ex.value, atol=1e-4)

    # 2. High-D scaling (D=1024, r=8) with correlated background + 6x bright-frame distractor
    D_hi = 1024
    bg = rng.normal(0.0, 1.0, size=(D_hi,)).astype(np.float32)
    bg = bg / np.linalg.norm(bg) * 3.0
    k_hi = np.stack([bg + rng.normal(0.0, 0.03, size=(D_hi,)).astype(np.float32) for _ in range(12)])
    v_hi = rng.normal(0.0, 1.0, size=(12, D_hi)).astype(np.float32)
    k_hi[3] = k_hi[3] * 6.0  # bright distractor

    cfg_hi = WhitenedSequenceMemoryConfig(
        capacity=32, beta=30.0, similarity="whitened_cosine",
        whiten_mode="low_rank_diag", whiten_rank=8, whiten_ridge=1e-2, dedup_threshold=2.0,
    )
    cfg_cos = WhitenedSequenceMemoryConfig(
        capacity=32, beta=30.0, similarity="cosine", whiten_mode="none", dedup_threshold=2.0,
    )
    m_hi = init_whitened_sequence_memory(D_hi, cfg_hi)
    m_cos = init_whitened_sequence_memory(D_hi, cfg_cos)
    assert m_hi.precision.shape == (1, 1)
    assert m_hi.lr_factors.shape == (D_hi, 8)
    for i in range(12):
        m_hi = write_whitened_sequence_memory(m_hi, jnp.asarray(k_hi[i]), jnp.asarray(v_hi[i]), jnp.asarray(1.0), cfg_hi)
        m_cos = write_whitened_sequence_memory(m_cos, jnp.asarray(k_hi[i]), jnp.asarray(v_hi[i]), jnp.asarray(1.0), cfg_cos)

    errs_hi, errs_cos = [], []
    for i in range(12):
        qi = jnp.asarray(k_hi[i] + rng.normal(0.0, 0.005, size=(D_hi,)).astype(np.float32))
        errs_hi.append(float(jnp.mean((query_whitened_sequence_memory(m_hi, qi, cfg_hi).value - v_hi[i]) ** 2)))
        errs_cos.append(float(jnp.mean((query_whitened_sequence_memory(m_cos, qi, cfg_cos).value - v_hi[i]) ** 2)))
    assert np.mean(errs_hi) < np.mean(errs_cos) * 0.2


def test_branch_aware_and_top_k_multimodal_recall():
    """On an equal 2-way fork A -> +B and A -> -B, softmax blurs to 0 while
    branch_aware / sample returns crisp branches and query_top_k_branches recovers both."""
    D = 6
    kA = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    vB = jnp.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    vC = jnp.array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0])

    cfg_soft = WhitenedSequenceMemoryConfig(
        capacity=8, beta=25.0, similarity="cosine", whiten_mode="none",
        recall_mode="softmax", dedup_threshold=2.0,
    )
    cfg_ba = WhitenedSequenceMemoryConfig(
        capacity=8, beta=25.0, similarity="cosine", whiten_mode="none",
        recall_mode="branch_aware", branch_entropy_threshold=0.4, dedup_threshold=2.0,
    )
    mem = init_whitened_sequence_memory(D, cfg_soft)
    mem = write_whitened_sequence_memory(mem, kA, vB, jnp.asarray(1.0), cfg_soft)
    mem = write_whitened_sequence_memory(mem, kA, vC, jnp.asarray(1.0), cfg_soft)

    # Softmax blurs vB and vC into exact zero
    r_soft = query_whitened_sequence_memory(mem, kA, cfg_soft)
    assert jnp.allclose(r_soft.value, jnp.zeros(D), atol=1e-5)

    # Top-k branches returns both vB and vC with 0.5/0.5 probs and entropy ~ ln(2)
    br = query_top_k_branches(mem, kA, k=2, config=cfg_ba)
    assert bool(br.hit)
    assert float(br.entropy) == pytest.approx(float(np.log(2.0)), abs=1e-3)
    assert jnp.allclose(br.probs, jnp.array([0.5, 0.5]), atol=1e-4)

    # Branch-aware with PRNG keys samples crisp vB or vC (never blurry 0), and hits both branches
    seen_b, seen_c = False, False
    for s in range(20):
        rb = query_whitened_sequence_memory(mem, kA, cfg_ba, key=jr.PRNGKey(s))
        is_b = bool(jnp.allclose(rb.value, vB, atol=1e-5))
        is_c = bool(jnp.allclose(rb.value, vC, atol=1e-5))
        assert is_b or is_c
        seen_b = seen_b or is_b
        seen_c = seen_c or is_c
    assert seen_b and seen_c


def test_surprise_gated_keyframe_writes_saves_slots():
    """Surprise-gated writes should skip predictable low-error frames and record jumps."""
    model, a_opt, alphabet = _make_pretrained_tpch_and_alphabet(seed=2, obs_dim=12)
    # Teach tPC-H a predictable repeating steady pattern (symbol 0 -> symbol 0)
    p_opt = optax.adam(5e-3)
    opt_st = p_opt.init(eqx.filter(model, eqx.is_array))
    train_step = make_train_step(p_opt, a_opt, n_infer_steps=8)
    st_tr = zero_states(model, 1)
    obs0_b = {"obs": jnp.asarray(alphabet[0])[None, :]}
    for _ in range(30):
        model, opt_st, st_tr, *_ = train_step(model, opt_st, obs0_b, states_prev=st_tr)

    latent_nodes = ("h0", "h1", "core")
    lat_dim = context_dim(model, latent_nodes)

    cfg_all = WhitenedSequenceMemoryConfig(
        capacity=64, surprise_gated_writes=False, dedup_threshold=2.0, ttl_decay_rate=1.0,
    )
    cfg_gated = WhitenedSequenceMemoryConfig(
        capacity=64, surprise_gated_writes=True, write_z_threshold=1.5,
        surprise_warmup_steps=3, dedup_threshold=2.0, ttl_decay_rate=1.0,
    )
    m_all = init_whitened_sequence_memory(lat_dim, cfg_all)
    m_gated = init_whitened_sequence_memory(lat_dim, cfg_gated)

    step_all = make_sequence_memory_step(a_opt, latent_nodes, cfg_all, n_infer_steps=8)
    step_gated = make_sequence_memory_step(a_opt, latent_nodes, cfg_gated, n_infer_steps=8)

    # Stream: 25 predictable repetitions of symbol 0, then a sudden jump to symbol 5, then 15 more symbol 0s
    frames = [alphabet[0]] * 25 + [alphabet[5]] + [alphabet[0]] * 15
    st_a = GraphModel.zero_activities(model.config)
    st_g = st_a
    jump_wrote = False
    for t, fr in enumerate(frames):
        obs = {"obs": jnp.asarray(fr)}
        _, _, m_all, st_a, _ = step_all(model, m_all, st_a, obs, has_prev=jnp.asarray(t > 0))
        _, _, m_gated, st_g, info_g = step_gated(model, m_gated, st_g, obs, has_prev=jnp.asarray(t > 0))
        if t == 25:
            jump_wrote = bool(info_g["wrote_slot"])

    assert jump_wrote  # sudden jump must trigger a keyframe write
    assert int(jnp.sum(m_gated.valid)) < int(jnp.sum(m_all.valid)) * 0.5  # major slot savings


def test_refresh_whitened_sequence_memory_recovers_from_weight_drift():
    """Re-encoding cached obs anchors recovers confidence & recall after GraphModel weights drift."""
    model, a_opt, alphabet = _make_pretrained_tpch_and_alphabet(seed=3, obs_dim=12)
    latent_nodes = ("h0", "h1", "core")
    lat_dim = context_dim(model, latent_nodes)
    seq = jnp.asarray(alphabet[[0, 1, 2, 3, 4]])

    cfg = WhitenedSequenceMemoryConfig(
        capacity=16, beta=30.0, similarity="whitened_cosine",
        whiten_mode="sherman_morrison", whiten_ridge=1e-2, dedup_threshold=2.0,
    )
    # Use a step size strictly inside the Euler stability limit (2 / lambda_max)
    # even after aggressive drift grows ||C||_2, so settling never oscillates.
    a_opt_stable = optax.sgd(0.1)
    mem = init_whitened_sequence_memory(lat_dim, cfg, obs_anchor_dim=12)
    mem, _ = memorise_sequence_oneshot(model, mem, seq, latent_nodes, mem_config=cfg, activity_optim=a_opt_stable, n_infer_steps=15)
    mem = eqx.tree_at(lambda m: m.recall_count, mem, mem.recall_count.at[0].set(7))

    # Induce realistic weight drift by further training on a different distribution (keeping alpha valid!)
    p_opt = optax.adam(1e-2)
    opt_st = p_opt.init(eqx.filter(model, eqx.is_array))
    train_step = make_train_step(p_opt, a_opt_stable, n_infer_steps=8)
    model_drifted = model
    st_d = zero_states(model_drifted, 4)
    rng = np.random.default_rng(77)
    for _ in range(40):
        idx = rng.integers(5, len(alphabet), size=(4,))
        model_drifted, opt_st, st_d, *_ = train_step(
            model_drifted, opt_st, {"obs": jnp.asarray(alphabet[idx])}, states_prev=st_d,
        )

    rec_stale, conf_stale = recall_arbitrary_sequence(
        model_drifted, mem, seq[:1], latent_nodes, horizon=4,
        mode="offline", mem_config=cfg, activity_optim=a_opt_stable, n_infer_steps=15,
    )
    mem_refreshed = refresh_whitened_sequence_memory(
        model_drifted, mem, latent_nodes, mem_config=cfg, activity_optim=a_opt_stable, n_infer_steps=15,
    )
    rec_ref, conf_refreshed = recall_arbitrary_sequence(
        model_drifted, mem_refreshed, seq[:1], latent_nodes, horizon=4,
        mode="offline", mem_config=cfg, activity_optim=a_opt_stable, n_infer_steps=15,
    )

    assert int(mem_refreshed.recall_count[0]) == 7
    assert jnp.array_equal(mem_refreshed.valid, mem.valid)
    assert float(jnp.mean(conf_refreshed)) > 0.95
    assert float(jnp.mean(conf_refreshed)) > float(jnp.mean(conf_stale)) + 0.1
    assert float(jnp.mean((rec_ref - seq[1:]) ** 2)) < float(jnp.mean((rec_stale - seq[1:]) ** 2))

