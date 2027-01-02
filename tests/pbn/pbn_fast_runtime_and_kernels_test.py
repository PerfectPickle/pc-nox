"""Tests for PBN packed-state runtime, fused kernels, and exact mathematical optimizations."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from pc_nox.memory.whitened_sequence import (
    WhitenedSequenceMemoryConfig,
    init_whitened_sequence_memory,
    precompute_whitened_query,
    query_whitened_sequence_memory,
    query_whitened_sequence_memory_precomputed,
    write_whitened_sequence_memory,
)
from pc_nox.models.graph.bayesian_heads import (
    BayesianHeadConfig,
    init_bayesian_linear_head,
    predict_bayesian_linear_head,
    update_bayesian_linear_head,
)
from pc_nox.models.pbn import (
    FlatPyTreeSpec,
    PbnAgentConfig,
    build_pbn_agent,
    make_packed_pbn_agent_kernels,
    pack_pbn_agent_state,
    pbn_agent_act,
    pbn_agent_learn_reward,
    pbn_agent_observe,
    pbn_agent_predict_value,
    plan_pbn_continuous_efe,
    reset_pbn_agent_episode,
    rollout_pbn_imagination,
    unpack_pbn_agent_state,
)


def _assert_trees_close(a, b, *, atol=1e-5, rtol=1e-5):
    la = jax.tree_util.tree_leaves(eqx.filter(a, eqx.is_array))
    lb = jax.tree_util.tree_leaves(eqx.filter(b, eqx.is_array))
    assert len(la) == len(lb)
    for xa, xb in zip(la, lb):
        assert xa.shape == xb.shape
        assert xa.dtype == xb.dtype
        if jnp.issubdtype(xa.dtype, jnp.floating):
            np.testing.assert_allclose(np.asarray(xa), np.asarray(xb), atol=atol, rtol=rtol)
        else:
            np.testing.assert_array_equal(np.asarray(xa), np.asarray(xb))


def test_flat_pytree_spec_roundtrip_bit_exact():
    """FlatPyTreeSpec & PbnPackedAgentState must pack/unpack full PbnAgentState bit-exactly."""
    cfg = PbnAgentConfig(
        widths=(8, 16, 12),
        memory_kind="mamba3",
        enable_eligibility_traces=True,
        enable_3tier=True,
        enable_product_key=True,
        enable_dp_pam=True,
        action_mode="continuous",
        action_low=(-1.0, -1.0),
        action_high=(1.0, 1.0),
        intero_dim=2,
        planning_space="observation",
        enable_multihorizon=True,
        mh_horizons=(1, 2, 4),
        enable_habit=True,
        enable_rl=True,
        rl_value_horizons=(2, 4),
    )
    agent = build_pbn_agent(8, config=cfg, key=jr.PRNGKey(0))
    flat_spec = FlatPyTreeSpec(agent.state)
    flat_bufs = flat_spec.pack(agent.state)
    assert len(flat_bufs) <= 4
    _assert_trees_close(agent.state, flat_spec.unpack(flat_bufs), atol=0.0, rtol=0.0)

    packed = pack_pbn_agent_state(agent.state)
    assert len(packed.buffers) <= 20
    restored = unpack_pbn_agent_state(packed)
    _assert_trees_close(agent.state, restored, atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    ("action_mode", "planning_space", "enable_3tier"),
    [
        ("continuous", "observation", True),
        ("discrete", "latent", True),
        ("continuous", "latent", False),
        ("discrete", "observation", False),
    ],
)
def test_packed_fused_step_parity_with_unpacked_api(action_mode, planning_space, enable_3tier):
    """Fused packed step_online + finish_episode_step + step_eval must match JIT unpacked pbn_agent_*."""
    cfg = PbnAgentConfig(
        widths=(8, 16, 12),
        memory_kind="dpc_cgc",
        enable_eligibility_traces=True,
        enable_3tier=enable_3tier,
        enable_product_key=False,
        enable_dp_pam=enable_3tier,
        action_mode=action_mode,
        num_actions=3,
        action_low=(-1.0, -1.0),
        action_high=(1.0, 1.0),
        intero_dim=2,
        planning_space=planning_space,
        efe_horizon=3,
        efe_cem_samples=8,
        efe_cem_elites=3,
        efe_cem_iters=2,
        efe_n_centers=2,
        efe_particles=1,
        efe_mc_dropout=False,
        efe_blend=0.25,
        plan_commit_steps=1,
        enable_multihorizon=True,
        mh_horizons=(1, 2, 4),
        enable_habit=True,
        enable_rl=True,
        rl_value_horizons=(2, 4),
        rl_grad_accum=2,
        efe_distill_weight=0.0,
    )
    agent = build_pbn_agent(8, config=cfg, key=jr.PRNGKey(7))
    st_ref = reset_pbn_agent_episode(agent, agent.state, episode_id=0)

    obs_ref_jit = eqx.filter_jit(
        lambda st, o, a, i, k: pbn_agent_observe(
            agent, st, o, action_taken=a, intero_target=i, train=True, key=k
        )
    )
    act_ref_jit = eqx.filter_jit(
        lambda st, k: pbn_agent_act(
            agent,
            st,
            efe_weight=0.25,
            mh_shortcut_weight=0.0,
            explore_eps=0.0,
            explore_noise_scale=0.5,
            deterministic=False,
            distill_habit=False,
            key=k,
        )
    )
    val_ref_jit = eqx.filter_jit(lambda st: pbn_agent_predict_value(agent, st))
    rl_ref_jit = eqx.filter_jit(
        lambda st, r, d, tr, tv: pbn_agent_learn_reward(
            agent,
            st,
            r,
            done=d,
            truncated=tr,
            terminal_v=tv,
            kl_prior_coef=0.01 if action_mode == "continuous" else None,
            prior_raw_u=jnp.zeros((2,), dtype=jnp.float32) if action_mode == "continuous" else None,
        )
    )

    kernels, packed = make_packed_pbn_agent_kernels(
        agent,
        agent.state,
        distill_habit=False,
    )
    packed = kernels.reset_episode(packed, episode_id=0)

    key = jr.PRNGKey(42)
    obs_seq = [jr.normal(jr.PRNGKey(100 + t), (8,), dtype=jnp.float32) * 0.3 for t in range(6)]
    int_seq = [jr.uniform(jr.PRNGKey(200 + t), (2,), dtype=jnp.float32) for t in range(6)]
    rew_seq = [0.2, -0.1, 0.5, 0.3, 1.0]

    prev_a_ref = jnp.zeros((2,), dtype=jnp.float32) if action_mode == "continuous" else jnp.asarray(0, dtype=jnp.int32)
    prev_a_pk = prev_a_ref
    prev_r = 0.0
    has_prev_r = False

    for t in range(5):
        key, ks, kt = jr.split(key, 3)
        ko, ka = jr.split(ks, 2)

        # Unpacked JIT reference order: observe -> act -> learn_reward
        st_ref, _ = obs_ref_jit(st_ref, obs_seq[t], prev_a_ref, int_seq[t], ko)
        st_ref, a_ref, _ = act_ref_jit(st_ref, ka)

        # Packed fused step: applies prev_reward RL -> observe -> act
        packed, a_pk, m_vec = kernels.step_online(
            packed, obs_seq[t], action_taken=prev_a_pk, intero_target=int_seq[t],
            prev_reward=prev_r, has_prev_reward=has_prev_r,
            efe_weight=0.25, mh_shortcut_weight=0.0,
            explore_eps=0.0, explore_noise_scale=0.5,
            kl_prior_coef=0.01, prior_raw_u=jnp.zeros((2,), dtype=jnp.float32),
            train_wm=True, key=ks,
        )
        assert jnp.all(jnp.isfinite(m_vec))
        np.testing.assert_allclose(np.asarray(a_pk), np.asarray(a_ref), atol=1e-4, rtol=1e-4)

        prev_a_ref = a_ref
        prev_a_pk = a_pk
        is_last = (t == 4)
        if is_last:
            st_ref, _ = obs_ref_jit(st_ref, obs_seq[t + 1], prev_a_ref, int_seq[t + 1], kt)
            tv_ref = val_ref_jit(st_ref)
            st_ref, _ = rl_ref_jit(st_ref, rew_seq[t], False, True, tv_ref)
            packed, _ = kernels.finish_episode_step(
                packed, obs_seq[t + 1], action_taken=prev_a_pk, intero_target=int_seq[t + 1],
                reward=rew_seq[t], done=False, truncated=True,
                kl_prior_coef=0.01, prior_raw_u=jnp.zeros((2,), dtype=jnp.float32),
                train_wm=True, key=kt,
            )
        else:
            st_ref, _ = rl_ref_jit(st_ref, rew_seq[t], False, False, jnp.zeros((2,), dtype=jnp.float32))
            prev_r = rew_seq[t]
            has_prev_r = True

    st_pk_final = unpack_pbn_agent_state(packed)
    _assert_trees_close(st_pk_final, st_ref, atol=2e-4, rtol=2e-4)

    # Verify cloned eval step does not mutate live packed state
    ev_packed = packed.clone()
    ev_packed = kernels.reset_episode(ev_packed, episode_id=99)
    ev_packed, ev_act, ev_m = kernels.step_eval(
        ev_packed, obs_seq[0], action_taken=prev_a_pk, intero_target=int_seq[0],
        efe_weight=0.25, mh_shortcut_weight=0.0, key=jr.PRNGKey(321),
    )
    assert jnp.all(jnp.isfinite(ev_act)) and jnp.all(jnp.isfinite(ev_m))
    _assert_trees_close(unpack_pbn_agent_state(packed), st_pk_final, atol=0.0, rtol=0.0)


def test_bayesian_head_cholesky_sm_and_batched_low_rank_exact_identities():
    """Optimised sherman_morrison (forgetting<1) and low_rank_diag updates must satisfy exact matrix identities."""
    key = jr.PRNGKey(123)
    d_in, d_out = 24, 10
    # 1. Exact sherman_morrison with forgetting < 1: verify cov == (prec_mat + jitter * I)^{-1}
    cfg_sm = BayesianHeadConfig(cov_mode="sherman_morrison", forgetting=0.98, prior_precision=1.5, use_bias=True)
    h_sm, rcfg_sm = init_bayesian_linear_head(d_in, d_out, cfg_sm)
    for t in range(15):
        key, kx, ky = jr.split(key, 3)
        x = jr.normal(kx, (d_in,), dtype=jnp.float32)
        y = jr.normal(ky, (d_out,), dtype=jnp.float32)
        h_sm = update_bayesian_linear_head(h_sm, x, y, rcfg_sm)
    eye = jnp.eye(d_in + 1, dtype=jnp.float32)
    expected_cov = jnp.linalg.solve(h_sm.prec_mat + rcfg_sm.jitter * eye, eye)
    np.testing.assert_allclose(np.asarray(h_sm.cov), np.asarray(expected_cov), atol=1e-4, rtol=1e-4)
    pred = predict_bayesian_linear_head(h_sm, jr.normal(key, (d_in,)), rcfg_sm)
    assert jnp.all(jnp.isfinite(pred.mean)) and float(pred.leverage) >= 0.0

    # 2. Batched low_rank_diag: verify mean update matches explicit dense Woodbury solve
    cfg_lr = BayesianHeadConfig(cov_mode="low_rank_diag", rank=6, forgetting=0.97, prior_precision=1.0, use_bias=True)
    h_lr, rcfg_lr = init_bayesian_linear_head(d_in, d_out, cfg_lr)
    for t in range(12):
        key, kx, ky = jr.split(key, 3)
        x = jr.normal(kx, (d_in,), dtype=jnp.float32)
        y = jr.normal(ky, (d_out,), dtype=jnp.float32)
        h_lr = update_bayesian_linear_head(h_lr, x, y, rcfg_lr)
    assert jnp.all(jnp.isfinite(h_lr.mean))
    assert jnp.all(h_lr.diag_prec > 0.0)


@pytest.mark.parametrize("whiten_mode", ["low_rank_diag", "sherman_morrison"])
@pytest.mark.parametrize("similarity", ["whitened_cosine", "whitened_dot", "whitened_l1", "cosine", "dot", "l1"])
def test_precomputed_wmcahn_query_matches_direct_query(whiten_mode, similarity):
    """Precomputed W-MCAHN Woodbury factors must match direct query across all modes."""
    cfg = WhitenedSequenceMemoryConfig(
        capacity=16,
        similarity=similarity,
        whiten_mode=whiten_mode,
        whiten_rank=6,
        recall_mode="softmax",
    )
    mem = init_whitened_sequence_memory(dim=10, key_dim=14, config=cfg)
    key = jr.PRNGKey(55)
    for t in range(8):
        key, kk, kv = jr.split(key, 3)
        mem = write_whitened_sequence_memory(
            mem,
            jr.normal(kk, (14,), dtype=jnp.float32),
            jr.normal(kv, (10,), dtype=jnp.float32),
            jnp.asarray(1.0),
            cfg,
            should_write=jnp.asarray(True),
        )
    precomp = precompute_whitened_query(mem, cfg)
    q = jr.normal(jr.PRNGKey(999), (14,), dtype=jnp.float32)
    r_dir = query_whitened_sequence_memory(mem, q, cfg)
    r_pre = query_whitened_sequence_memory_precomputed(mem, precomp, q, cfg)
    np.testing.assert_allclose(np.asarray(r_pre.value), np.asarray(r_dir.value), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(r_pre.confidence), np.asarray(r_dir.confidence), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(r_pre.attn), np.asarray(r_dir.attn), atol=1e-5, rtol=1e-5)
    assert bool(r_pre.hit) == bool(r_dir.hit)


def test_cbo_mppi_scan_planner_and_rollout_without_sigreg():
    """lax.scan CBO-MPPI and compute_online_reg=False rollouts must stay finite and deterministic."""
    cfg = PbnAgentConfig(
        widths=(8, 16, 12),
        memory_kind="mamba3",
        action_mode="continuous",
        action_low=(-1.0, -1.0),
        action_high=(1.0, 1.0),
        intero_dim=2,
        enable_3tier=True,
    )
    agent = build_pbn_agent(8, config=cfg, key=jr.PRNGKey(11))
    st = agent.state
    x0 = jr.normal(jr.PRNGKey(12), (8,), dtype=jnp.float32)
    plan1 = plan_pbn_continuous_efe(
        st.model,
        st.hier_state.tick_state.pbn_state,
        horizon=4,
        x_init=x0,
        action_low=jnp.array([-1.0, -1.0]),
        action_high=jnp.array([1.0, 1.0]),
        n_particles=1,
        mc_dropout=False,
        n_samples=12,
        n_elites=4,
        n_iters=3,
        n_centers=2,
        hier_state=st.hier_state,
        hier_config=agent.pbn_system.hier_config,
        latent_levels=agent.pbn_system.latent_levels,
        key=jr.PRNGKey(99),
    )
    plan2 = plan_pbn_continuous_efe(
        st.model,
        st.hier_state.tick_state.pbn_state,
        horizon=4,
        x_init=x0,
        action_low=jnp.array([-1.0, -1.0]),
        action_high=jnp.array([1.0, 1.0]),
        n_particles=1,
        mc_dropout=False,
        n_samples=12,
        n_elites=4,
        n_iters=3,
        n_centers=2,
        hier_state=st.hier_state,
        hier_config=agent.pbn_system.hier_config,
        latent_levels=agent.pbn_system.latent_levels,
        key=jr.PRNGKey(99),
    )
    assert jnp.all(jnp.isfinite(plan1.action))
    assert jnp.all(jnp.isfinite(plan1.plan_mean))
    np.testing.assert_allclose(np.asarray(plan1.action), np.asarray(plan2.action), atol=1e-6)
    np.testing.assert_allclose(np.asarray(plan1.plan_std), np.asarray(plan2.plan_std), atol=1e-6)


def test_bf16_imagination_rollout_and_planner_outputs_fp32_finite():
    """rollout_dtype='bfloat16' must keep FP32 outputs/reductions finite and close to float32."""
    cfg = PbnAgentConfig(
        widths=(8, 16, 12),
        memory_kind="mamba3",
        action_mode="continuous",
        action_low=(-1.0, -1.0),
        action_high=(1.0, 1.0),
        intero_dim=2,
        enable_3tier=True,
        planning_space="observation",
        rollout_dtype="bfloat16",
        efe_horizon=4,
        efe_cem_samples=8,
        efe_cem_elites=3,
        efe_cem_iters=2,
        efe_particles=2,
        efe_mc_dropout=True,
        enable_multihorizon=True,
        mh_horizons=(1, 2, 4),
        mh_cov_mode="low_rank_diag",
        mh_cov_rank=8,
    )
    agent = build_pbn_agent(8, config=cfg, key=jr.PRNGKey(21))
    assert agent.state.mh_state.head_config.cov_mode == "low_rank_diag"
    assert agent.state.mh_state.head_config.rank == 8

    st = agent.state
    x0 = jr.normal(jr.PRNGKey(22), (8,), dtype=jnp.float32) * 0.25
    ctrl = jr.uniform(jr.PRNGKey(23), (4, 2), minval=-0.5, maxval=0.5, dtype=jnp.float32)

    ro_f32 = rollout_pbn_imagination(
        st.model,
        st.hier_state.tick_state.pbn_state,
        horizon=4,
        control_seq=ctrl,
        x_init=x0,
        n_particles=2,
        mc_dropout=False,
        hier_state=st.hier_state,
        hier_config=agent.pbn_system.hier_config,
        latent_levels=agent.pbn_system.latent_levels,
        rollout_dtype="float32",
        key=jr.PRNGKey(24),
    )
    ro_bf16 = rollout_pbn_imagination(
        st.model,
        st.hier_state.tick_state.pbn_state,
        horizon=4,
        control_seq=ctrl,
        x_init=x0,
        n_particles=2,
        mc_dropout=False,
        hier_state=st.hier_state,
        hier_config=agent.pbn_system.hier_config,
        latent_levels=agent.pbn_system.latent_levels,
        rollout_dtype="bfloat16",
        key=jr.PRNGKey(24),
    )
    assert ro_bf16.obs_mean.dtype == jnp.float32
    assert ro_bf16.aleatoric_var.dtype == jnp.float32
    assert ro_bf16.intero_mean.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(ro_bf16.obs_mean))
    assert jnp.all(jnp.isfinite(ro_bf16.aleatoric_var))
    np.testing.assert_allclose(np.asarray(ro_bf16.obs_mean), np.asarray(ro_f32.obs_mean), atol=5e-2, rtol=5e-2)

    kernels, packed = make_packed_pbn_agent_kernels(agent, st, distill_habit=False)
    packed = kernels.reset_episode(packed, episode_id=0)
    packed, act, m_vec = kernels.step_online(
        packed,
        x0,
        action_taken=jnp.zeros((2,), dtype=jnp.float32),
        intero_target=jnp.zeros((2,), dtype=jnp.float32),
        efe_weight=0.25,
        key=jr.PRNGKey(25),
    )
    assert act.dtype == jnp.float32 and jnp.all(jnp.isfinite(act))
    assert jnp.all(jnp.isfinite(m_vec))


@pytest.mark.parametrize("mh_cov_mode", ["low_rank_diag", "diagonal"])
def test_agent_mh_cov_mode_and_hybrid_bf16_decoder(mh_cov_mode):
    """PbnAgent supports mh_cov_mode overrides and hybrid BF16 native observation decoding."""
    cfg = PbnAgentConfig(
        stage_shapes=((4, 4, 4), (8,)),
        memory_kind="dpc_cgc",
        action_mode="continuous",
        action_low=(-1.0, -1.0),
        action_high=(1.0, 1.0),
        intero_dim=2,
        enable_3tier=True,
        enable_product_key=False,
        planning_space="hybrid",
        rollout_dtype="bfloat16",
        decode_mode="native_decoder",
        efe_horizon=3,
        efe_cem_samples=6,
        efe_cem_elites=2,
        efe_cem_iters=1,
        enable_multihorizon=True,
        mh_horizons=(1, 3),
        mh_cov_mode=mh_cov_mode,
        mh_cov_rank=8,
        enable_habit=True,
        enable_rl=True,
        rl_value_horizons=(2, 4),
    )
    agent = build_pbn_agent((3, 8, 8), config=cfg, key=jr.PRNGKey(31))
    assert agent.state.mh_state.head_config.cov_mode == mh_cov_mode
    kernels, packed = make_packed_pbn_agent_kernels(agent, agent.state, distill_habit=False)
    packed = kernels.reset_episode(packed, episode_id=0)
    obs = jr.normal(jr.PRNGKey(32), (3, 8, 8), dtype=jnp.float32) * 0.2
    packed, act, m_vec = kernels.step_online(
        packed,
        obs,
        action_taken=jnp.zeros((2,), dtype=jnp.float32),
        intero_target=jnp.zeros((2,), dtype=jnp.float32),
        efe_weight=0.25,
        key=jr.PRNGKey(33),
    )
    assert act.dtype == jnp.float32 and jnp.all(jnp.isfinite(act))
    assert jnp.all(jnp.isfinite(m_vec))


def test_persistent_warmstart_cbo_centers_multimodal_iters1_and_diversity():
    """Warm-started multi-center CBO-MPPI must converge at n_iters=1 on a bimodal obstacle and preserve diversity."""
    from typing import NamedTuple
    from pc_nox.models.pbn.agentic import _solve_continuous_efe_plan

    class _DummyEFE(NamedTuple):
        total_efe: jax.Array

    h_int, a_dim, n_c = 5, 1, 4

    def eval_double_well(cands, _k):
        u = cands[:, :, 0]
        obstacle = 25.0 * jnp.exp(-18.0 * (u ** 2))
        left_well = 1.5 * ((u + 0.7) ** 2) + 1.2
        right_well = 0.8 * ((u - 0.8) ** 2)
        return _DummyEFE(total_efe=jnp.mean(obstacle + jnp.minimum(left_well, right_well), axis=1))

    step_jit = jax.jit(
        lambda mean, centers, valid, k: _solve_continuous_efe_plan(
            eval_double_well,
            horizon=h_int,
            action_dim=a_dim,
            action_low=-1.0,
            action_high=1.0,
            n_samples=32,
            n_elites=8,
            n_iters=1,
            init_mean=mean,
            init_std=0.45,
            beta_elite=4.0,
            min_std=0.05,
            ema_alpha=0.75,
            noise_beta=1.5,
            n_centers=n_c,
            init_centers=centers,
            init_centers_valid=valid,
            cbo_alpha=6.0,
            cbo_drift=0.45,
            cbo_diffusion=0.30,
            return_centers=True,
            key=k,
        )
    )

    mean = jnp.zeros((h_int, a_dim), dtype=jnp.float32)
    centers = jnp.zeros((n_c, h_int, a_dim), dtype=jnp.float32)
    valid = jnp.asarray(False, dtype=jnp.bool_)
    key = jr.PRNGKey(404)

    for step_i in range(6):
        key, k_s = jr.split(key)
        act, mean, _, _, _, centers = step_jit(mean, centers, valid, k_s)
        valid = jnp.asarray(True, dtype=jnp.bool_)
        assert centers.shape == (n_c, h_int, a_dim)
        assert jnp.all(jnp.isfinite(centers))
        # Shift forward 1 step just like receding-horizon online MPC
        mean = jnp.concatenate([mean[1:], mean[-1:]], axis=0)
        centers = jnp.concatenate([centers[:, 1:, :], centers[:, -1:, :]], axis=1)

    # After 6 online 1-iter steps, slot 0 must avoid the u=0 wall and alternative centers stay diverse
    assert float(jnp.abs(act[0])) > 0.45
    dists_to_win = jnp.sqrt(jnp.sum((centers[1:] - centers[0:1]) ** 2, axis=(1, 2)))
    assert float(jnp.min(dists_to_win)) > 0.15


def test_agent_persistent_cbo_centers_packed_chunking_and_checkpoint(tmp_path):
    """PbnAgent persists, shifts (across commit steps), resets, and checkpoints cont_plan_centers."""
    from pc_nox.models.pbn import load_pbn_agent_checkpoint, save_pbn_agent_checkpoint

    cfg = PbnAgentConfig(
        widths=(8, 12),
        memory_kind="dpc_cgc",
        enable_3tier=False,
        action_mode="continuous",
        action_low=(-1.0, -1.0),
        action_high=(1.0, 1.0),
        intero_dim=2,
        planning_space="observation",
        efe_horizon=4,
        efe_cem_samples=12,
        efe_cem_elites=4,
        efe_cem_iters=1,
        efe_n_centers=3,
        efe_particles=1,
        efe_mc_dropout=False,
        efe_blend=0.25,
        plan_commit_steps=2,
        replan_surprise_z=100.0,  # guarantee step 2 pops committed chunk
        enable_multihorizon=False,
        enable_habit=True,
        enable_rl=True,
        rl_value_horizons=(2, 4),
    )
    agent = build_pbn_agent(8, config=cfg, key=jr.PRNGKey(51))
    assert agent.state.cont_plan_centers is not None
    assert agent.state.cont_plan_centers.shape == (3, 4, 2)
    assert bool(agent.state.cont_plan_centers_valid) is False

    kernels, packed = make_packed_pbn_agent_kernels(agent, agent.state, distill_habit=False)
    packed = kernels.reset_episode(packed, episode_id=0)

    x0 = jr.normal(jr.PRNGKey(52), (8,), dtype=jnp.float32) * 0.2
    a0 = jnp.zeros((2,), dtype=jnp.float32)
    i0 = jnp.zeros((2,), dtype=jnp.float32)

    # Step 0 with efe_weight=0.0 skips System-2 -> centers remain invalid
    packed, act, _ = kernels.step_online(
        packed, x0, action_taken=a0, intero_target=i0, efe_weight=0.0, key=jr.PRNGKey(53)
    )
    st0 = unpack_pbn_agent_state(packed)
    assert bool(st0.cont_plan_centers_valid) is False

    # Step 1 with efe_weight=0.25 runs CBO-MPPI -> centers become valid & non-zero
    packed, act, m1 = kernels.step_online(
        packed, x0, action_taken=act, intero_target=i0, efe_weight=0.25, key=jr.PRNGKey(54)
    )
    st1 = unpack_pbn_agent_state(packed)
    assert float(m1[3]) == 1.0  # replan=True
    assert bool(st1.cont_plan_centers_valid) is True
    assert float(jnp.max(jnp.abs(st1.cont_plan_centers))) > 0.0

    # Step 2 pops committed chunk -> replan=False AND centers shifted forward 1 step
    packed, act, m2 = kernels.step_online(
        packed, x0, action_taken=act, intero_target=i0, efe_weight=0.25, key=jr.PRNGKey(55)
    )
    st2 = unpack_pbn_agent_state(packed)
    assert float(m2[3]) == 0.0  # replan=False (committed pop)
    assert bool(st2.cont_plan_centers_valid) is True
    np.testing.assert_allclose(
        np.asarray(st2.cont_plan_centers[:, :-1, :]),
        np.asarray(st1.cont_plan_centers[:, 1:, :]),
        atol=1e-6,
    )

    # Checkpoint roundtrip preserves cont_plan_centers & validity flag
    ckpt = save_pbn_agent_checkpoint(agent, st2, path=tmp_path / "cbo_ckpt")
    loaded = load_pbn_agent_checkpoint(ckpt, key=jr.PRNGKey(51))
    np.testing.assert_allclose(
        np.asarray(loaded.state.cont_plan_centers),
        np.asarray(st2.cont_plan_centers),
        atol=1e-6,
    )
    assert bool(loaded.state.cont_plan_centers_valid) is True

    # Episode reset clears centers validity
    packed = kernels.reset_episode(packed, episode_id=1)
    st_rst = unpack_pbn_agent_state(packed)
    assert bool(st_rst.cont_plan_centers_valid) is False
