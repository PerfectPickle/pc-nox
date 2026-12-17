"""Unit and integration tests for `pc_nox.memory.episodic` and `GraphModel` external priors."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.memory.episodic import (
    EpisodicMemoryConfig,
    consolidate_replay,
    context_dim,
    cue_dim,
    decay_episodic_memory,
    init_episodic_memory,
    init_segment_tracker,
    make_episodic_step,
    pack_context,
    query_episodic_memory,
    recall_sequence,
    reconsolidate_episodic_memory,
    unpack_context,
    write_episodic_memory,
)
from pc_nox.models.graph import GraphModel
from pc_nox.models.graph.adaptive_dpc import init_surprise_state
from pc_nox.models.graph.optim_utils import grouped_optimiser
from pc_nox.utils.node_specs import add_dpc_modulator, make_config, make_tpch_specs


def _make_dpc_tpch_model(seed: int = 0, obs_dim: int = 8, mod_mode: str = "gain"):
    specs = make_tpch_specs(obs_dim=obs_dim, num_hidden=2, min_width=10, leaky_top_layers=1, max_delay=8)
    specs = add_dpc_modulator(
        specs,
        ["h0", "h1"],
        name="dpc_mod",
        dim=6,
        num_bases=1 if mod_mode == "gain" else 3,
        mod_mode=mod_mode,
        mod_rank=3,
        dynamics_mode="adaptive",
        alpha_min=0.05,
        alpha_max=0.85,
        min_precision_scale=0.1,
        td_precision=0.3,
    )
    cfg = make_config(specs, td_act_fn="tanh", trace_mode="accumulate")
    model = GraphModel(cfg, key=jr.PRNGKey(seed))
    a_opt = grouped_optimiser(cfg, optax.sgd, 0.15, {"kind:dpc_modulator": 1.5}, target="states")
    return model, a_opt


# --------------------------------------------------------------------------- #
# 1. Pure-JAX Modern Hopfield Primitives & TTL Mechanics
# --------------------------------------------------------------------------- #

def test_config_validation():
    with pytest.raises(ValueError, match="capacity"):
        EpisodicMemoryConfig(capacity=0)
    with pytest.raises(ValueError, match="beta"):
        EpisodicMemoryConfig(beta=0.0)
    with pytest.raises(ValueError, match="similarity"):
        EpisodicMemoryConfig(similarity="l2")
    with pytest.raises(ValueError, match="ttl_decay_rate"):
        EpisodicMemoryConfig(ttl_decay_rate=0.0)


@pytest.mark.parametrize("similarity", ["cosine", "dot"])
def test_empty_and_exact_modern_hopfield_retrieval(similarity):
    cfg = EpisodicMemoryConfig(capacity=8, beta=25.0, similarity=similarity, similarity_threshold=0.5)
    mem = init_episodic_memory(key_dim=4, val_dim=3, config=cfg)

    # Empty store returns miss and zeros safely
    res_empty = query_episodic_memory(mem, jnp.array([1.0, 0.0, 0.0, 0.0]), cfg)
    assert not bool(res_empty.hit)
    assert float(res_empty.confidence) < 0.0
    assert jnp.allclose(res_empty.value, jnp.zeros(3))

    # Write 3 orthogonal patterns
    k0, v0 = jnp.array([1.0, 0.0, 0.0, 0.0]), jnp.array([1.0, 2.0, 3.0])
    k1, v1 = jnp.array([0.0, 1.0, 0.0, 0.0]), jnp.array([-4.0, 5.0, -6.0])
    k2, v2 = jnp.array([0.0, 0.0, 1.0, 0.0]), jnp.array([7.0, -8.0, 9.0])
    mem = write_episodic_memory(mem, k0, v0, jnp.asarray(1.0), cfg)
    mem = write_episodic_memory(mem, k1, v1, jnp.asarray(2.0), cfg)
    mem = write_episodic_memory(mem, k2, v2, jnp.asarray(0.5), cfg)

    assert int(jnp.sum(mem.valid)) == 3
    res = query_episodic_memory(mem, k1, cfg)
    assert bool(res.hit)
    assert int(res.top_idx) == 1
    assert jnp.allclose(res.value, v1, atol=1e-4)

    # Orthogonal unknown cue misses threshold
    res_miss = query_episodic_memory(mem, jnp.array([0.0, 0.0, 0.0, 1.0]), cfg)
    assert not bool(res_miss.hit)


def test_surprise_ttl_dedup_eviction_and_reconsolidation():
    cfg = EpisodicMemoryConfig(
        capacity=3,
        beta=20.0,
        similarity="cosine",
        similarity_threshold=0.8,
        dedup_threshold=0.95,
        ttl_base=10.0,
        ttl_surprise_scale=20.0,
        ttl_max=100.0,
        ttl_decay_rate=0.5,
        ttl_evict_threshold=4.0,
        ttl_recall_boost=25.0,
    )
    mem = init_episodic_memory(key_dim=4, val_dim=2, config=cfg)

    k0 = jnp.array([1.0, 0.0, 0.0, 0.0])
    k1 = jnp.array([0.0, 1.0, 0.0, 0.0])
    k2 = jnp.array([0.0, 0.0, 1.0, 0.0])
    k3 = jnp.array([0.0, 0.0, 0.0, 1.0])

    # Surprise-initialised TTL: slot 1 gets higher TTL than slot 0
    mem = write_episodic_memory(mem, k0, jnp.array([1.0, 0.0]), jnp.asarray(0.0), cfg)  # TTL=10
    mem = write_episodic_memory(mem, k1, jnp.array([0.0, 1.0]), jnp.asarray(2.0), cfg)  # TTL=50
    mem = write_episodic_memory(mem, k2, jnp.array([2.0, 2.0]), jnp.asarray(0.5), cfg)  # TTL=20
    assert jnp.allclose(mem.ttl, jnp.array([10.0, 50.0, 20.0]))

    # Deduplication reinforces slot 0 in-place rather than allocating new slot
    mem = write_episodic_memory(mem, k0, jnp.array([3.0, 0.0]), jnp.asarray(0.0), cfg)
    assert int(jnp.sum(mem.valid)) == 3
    assert jnp.allclose(mem.values[0], jnp.array([2.0, 0.0]))  # value_blend=0.5
    assert float(mem.ttl[0]) == pytest.approx(15.0)

    # Writing a 4th distinct key evicts lowest-TTL slot (slot 0, TTL=15 < 20 < 50)
    mem = write_episodic_memory(mem, k3, jnp.array([9.0, 9.0]), jnp.asarray(1.0), cfg)
    assert jnp.allclose(mem.keys[0], k3)
    assert float(mem.ttl[0]) == pytest.approx(30.0)

    # Reconsolidation boosts TTL & recall_count only when improved=True
    mem = reconsolidate_episodic_memory(mem, jnp.asarray(2), jnp.asarray(False), cfg)
    assert int(mem.recall_count[2]) == 0
    mem = reconsolidate_episodic_memory(mem, jnp.asarray(2), jnp.asarray(True), cfg)
    assert int(mem.recall_count[2]) == 1
    assert float(mem.ttl[2]) == pytest.approx(45.0)

    # Multiplicative decay eventually evicts lower-TTL slots before higher-TTL ones
    # TTLs are [30, 50, 45]; after 3x 0.5 decay -> [3.75, 6.25, 5.625] -> slot 0 evicted (< 4.0)
    for _ in range(3):
        mem = decay_episodic_memory(mem, cfg)
    assert not bool(mem.valid[0])
    assert bool(mem.valid[1]) and bool(mem.valid[2])


def test_write_should_write_false_is_noop():
    cfg = EpisodicMemoryConfig(capacity=4)
    mem = init_episodic_memory(3, 2, cfg)
    mem2 = write_episodic_memory(
        mem, jnp.ones(3), jnp.ones(2), jnp.asarray(5.0), cfg, should_write=jnp.asarray(False)
    )
    assert int(jnp.sum(mem2.valid)) == 0


# --------------------------------------------------------------------------- #
# 2. GraphModel external_priors Integration
# --------------------------------------------------------------------------- #

def test_graph_model_external_priors_pulls_settled_state():
    model, a_opt = _make_dpc_tpch_model(seed=1, obs_dim=8)
    zeros = GraphModel.zero_activities(model.config)
    obs = {"obs": jnp.linspace(0.1, 0.8, 8)}
    target = jnp.full((6,), 1.25)

    st_no_prior = model.settle_scan(a_opt, zeros, obs, n_steps=15)
    st_with_prior = model.settle_scan(
        a_opt, zeros, obs, n_steps=15,
        external_priors={"dpc_mod": (target, jnp.asarray(5.0))},
    )

    dist_no = float(jnp.linalg.norm(st_no_prior["dpc_mod"] - target))
    dist_with = float(jnp.linalg.norm(st_with_prior["dpc_mod"] - target))
    assert dist_with < dist_no * 0.5

    # Energy must include the exact quadratic prior penalty
    e_base = model.energy_fn(zeros, st_no_prior, obs)
    e_prior = model.energy_fn(zeros, st_no_prior, obs, external_priors={"dpc_mod": (target, jnp.asarray(2.0))})
    expected_delta = 0.5 * 2.0 * jnp.sum((st_no_prior["dpc_mod"] - target) ** 2)
    assert jnp.allclose(e_prior - e_base, expected_delta, atol=1e-4)


# --------------------------------------------------------------------------- #
# 3. Context Packing, Automatic Online Step, Sequence Recall & Replay
# --------------------------------------------------------------------------- #

def test_pack_unpack_roundtrip():
    model, _ = _make_dpc_tpch_model(seed=2, obs_dim=8)
    states = GraphModel.zero_activities(model.config)
    states["core"] = jnp.arange(10, dtype=jnp.float32)
    states["dpc_mod"] = jnp.arange(6, dtype=jnp.float32) * -0.5

    vec = pack_context(states, ("core", "dpc_mod"))
    assert vec.shape == (context_dim(model, ("core", "dpc_mod")),)
    unpacked = unpack_context(model, vec, ("core", "dpc_mod"))
    assert jnp.allclose(unpacked["core"], states["core"])
    assert jnp.allclose(unpacked["dpc_mod"], states["dpc_mod"])


@pytest.mark.parametrize("cue_node", ["obs", "h0"])
def test_make_episodic_step_jit_and_online_lifecycle(cue_node):
    model, a_opt = _make_dpc_tpch_model(seed=3, obs_dim=8, mod_mode="low_rank")
    p_opt = optax.adam(1e-3)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

    cfg = EpisodicMemoryConfig(
        capacity=8,
        beta=15.0,
        similarity="cosine",
        similarity_threshold=0.85,
        ttl_base=20.0,
        ttl_surprise_scale=50.0,
        ttl_decay_rate=0.98,
        ttl_evict_threshold=2.0,
        ttl_recall_boost=20.0,
        prior_precision=1.0,
        write_gate_threshold=0.3,
        recall_on_surprise_only=True,
        min_segment_len=2,
        max_segment_len=4,
    )
    step = make_episodic_step(
        a_opt, cue_node, ("dpc_mod",), cfg,
        param_optim=p_opt, n_infer_steps=6, warmup_steps=2,
    )

    mem = init_episodic_memory(cue_dim(model, cue_node), context_dim(model, ("dpc_mod",)), cfg)
    tracker = init_segment_tracker(model, cue_node)
    surp = init_surprise_state(model)
    states = GraphModel.zero_activities(model.config)

    # Feed two recurring short patterns so writes and recall hits both occur
    pA = [jnp.eye(8)[i % 8] for i in range(4)]
    pB = [jnp.eye(8)[(7 - i) % 8] for i in range(4)]
    stream = pA + pB + pA + pB

    wrote_any = False
    hit_any = False
    for frame in stream:
        model, opt_state, mem, tracker, surp, states, info = step(
            model, mem, tracker, surp, states, {"obs": frame}, param_opt_state=opt_state,
        )
        assert jnp.isfinite(info["prior_mse"])
        wrote_any = wrote_any or bool(info["wrote_segment"])
        hit_any = hit_any or bool(info["recall_hit"])

    assert wrote_any
    assert int(jnp.sum(mem.valid)) >= 1
    # Obs cue is exact across repeats so it must trigger at least one hit
    if cue_node == "obs":
        assert hit_any


def test_recall_sequence_and_consolidate_replay():
    model, a_opt = _make_dpc_tpch_model(seed=4, obs_dim=8, mod_mode="gain")
    mem_cfg = EpisodicMemoryConfig(capacity=8, beta=20.0, similarity="cosine", similarity_threshold=0.7)
    ctx_nodes = ("core", "dpc_mod")
    mem = init_episodic_memory(cue_dim(model, "obs"), context_dim(model, ctx_nodes), mem_cfg)

    zeros = GraphModel.zero_activities(model.config)
    cue = jnp.eye(8)[0]
    st = model.settle_scan(a_opt, zeros, {"obs": cue}, n_steps=10)
    st_shifted = {**st, "dpc_mod": jnp.ones_like(st["dpc_mod"]) * 0.75}
    mem = write_episodic_memory(mem, cue, pack_context(st_shifted, ctx_nodes), jnp.asarray(1.0), mem_cfg)

    frames, res = recall_sequence(
        model, mem, {"obs": cue}, "obs", ctx_nodes, horizon=5,
        mem_config=mem_cfg, activity_optim=a_opt, n_infer_steps=8,
    )
    assert frames.shape == (5, 8)
    assert jnp.all(jnp.isfinite(frames))
    assert bool(res.hit)

    # Generative replay consolidation runs cleanly and keeps all model weights finite
    p_opt = optax.adam(1e-3)
    opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
    model_after, opt_state_after, mean_e = consolidate_replay(
        model, opt_state, p_opt, mem, "obs", ctx_nodes,
        n_episodes=2, rollout_len=4, activity_optim=a_opt, n_infer_steps=5,
    )
    assert jnp.isfinite(mean_e)
    for leaf in jax.tree_util.tree_leaves(eqx.filter(model_after, eqx.is_array)):
        assert jnp.all(jnp.isfinite(leaf))
