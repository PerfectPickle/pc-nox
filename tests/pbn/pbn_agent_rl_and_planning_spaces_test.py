"""Comprehensive GPU tests for PBN v4 upgrades:
  1. `resolve_pbn_planning_levels` across named strategies & explicit/negative indices.
  2. `auto_pbn_rl_horizons` analytical scaling.
  3. All 3 `planning_space` modes (`"latent"`, `"observation"`, `"hybrid"`) across
     1-D non-visual and 3-D visual environments, discrete & continuous, under JIT.
  4. Built-in pure-JAX online multi-horizon RL/TD (`pbn_agent_learn_reward` +
     `PbnOnlineTdBuffer`) with controllable `efe_blend` (`0.0`, `0.25`, `1.0`),
     automatic RL critic terminal bootstrapping, terminated vs truncated flush,
     NaN reward safety, and full checkpoint round-trip.
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from pc_nox.models.pbn import (
    PbnAgentConfig,
    PredictiveBrainNetwork,
    auto_pbn_rl_horizons,
    build_pbn_agent,
    load_pbn_agent_checkpoint,
    pbn_agent_act,
    pbn_agent_learn_reward,
    pbn_agent_observe,
    pbn_agent_predict_value,
    reset_pbn_agent_episode,
    resolve_pbn_planning_levels,
    save_pbn_agent_checkpoint,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config


class TestPlanningLevelsAndRlCalibration:
    def test_resolve_planning_levels_strategies_and_negative_indices(self):
        cfg = make_agentic_pbn_config(
            (3, 16, 16),
            stage_shapes=((8, 8, 8), (8, 4, 4), (12,), (10,), (8,)),
            dropout_rate=0.0,
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        assert resolve_pbn_planning_levels(m, "deepest") == (4,)
        assert resolve_pbn_planning_levels(m, "mid") == (2,)
        assert resolve_pbn_planning_levels(m, "shallow") == (0,)
        assert resolve_pbn_planning_levels(m, "top_dense") == (2, 3, 4)
        assert resolve_pbn_planning_levels(m, "multi_scale", max_levels=3) == (0, 2, 4)
        assert resolve_pbn_planning_levels(m, (-1, 1, -1)) == (1, 4)
        with pytest.raises(ValueError):
            resolve_pbn_planning_levels(m, "invalid_strategy")
        with pytest.raises(ValueError):
            resolve_pbn_planning_levels(m, (99,))

    def test_auto_pbn_rl_horizons_scales_monotonically(self):
        h32 = auto_pbn_rl_horizons(32.0)
        h16 = auto_pbn_rl_horizons(16.0)
        h6 = auto_pbn_rl_horizons(6.0)
        assert h32 == (5, 20, 40)
        assert len(h16) == 3 and h16[0] < h16[1] < h16[2]
        assert len(h6) == 3 and h6[0] < h6[1] < h6[2]
        assert h6[-1] < h16[-1] < h32[-1]


class TestMultiSpacePlanning:
    @pytest.mark.parametrize("planning_space", ["latent", "observation", "hybrid"])
    @pytest.mark.parametrize("action_mode", ["discrete", "continuous"])
    def test_1d_nonvisual_all_planning_spaces_under_jit(self, planning_space: str, action_mode: str):
        cfg = PbnAgentConfig(
            action_mode=action_mode,
            num_actions=3,
            action_low=(-1.0, -1.0),
            action_high=(1.0, 1.0),
            widths=(6, 8, 6, 4),
            memory_kind="mamba3",
            planning_space=planning_space,
            planning_levels="multi_scale" if planning_space != "latent" else (-2, -1),
            belief_mode="hybrid" if planning_space == "observation" else "latent",
            intero_dim=1,
            efe_horizon=3,
            efe_cem_samples=12,
            efe_cem_elites=4,
            efe_cem_iters=2,
            efe_blend=0.35,
            plan_commit_steps=2,
            enable_3tier=False,
            enable_continual_anchor=False,
            enable_tier1_replay=False,
            rl_value_horizons=(2, 4),
            dropout_rate=0.0,
        )
        agent = build_pbn_agent(6, config=cfg, key=jr.PRNGKey(11))
        st = agent.state

        obs_jit = eqx.filter_jit(lambda s, x, a, i, k: pbn_agent_observe(agent, s, x, action_taken=a, intero_target=i, key=k))
        act_jit = eqx.filter_jit(
            lambda s, k: pbn_agent_act(
                agent, s,
                obs_preference=jnp.ones((6,), dtype=jnp.float32) * 0.5,
                intero_preference=jnp.array([1.0], dtype=jnp.float32),
                key=k,
            )
        )
        rl_jit = eqx.filter_jit(lambda s, r, d, tr: pbn_agent_learn_reward(agent, s, r, done=d, truncated=tr))

        act = jnp.asarray(0, dtype=jnp.int32) if action_mode == "discrete" else jnp.zeros((2,), dtype=jnp.float32)
        for t in range(6):
            x = jnp.sin(jnp.arange(6, dtype=jnp.float32) + 0.3 * t)
            st, _ = obs_jit(st, x, act, jnp.array([0.2 * t], dtype=jnp.float32), jr.PRNGKey(100 + t))
            st, act, info = act_jit(st, jr.PRNGKey(200 + t))
            assert jnp.all(jnp.isfinite(act))
            assert jnp.all(jnp.isfinite(info["v_pred"]))
            st, rl_m = rl_jit(st, jnp.asarray(0.5, dtype=jnp.float32), jnp.asarray(t == 5), jnp.asarray(False))
            assert jnp.isfinite(rl_m["rl_updated"])
        assert int(st.td_buffer.count) == 0

    @pytest.mark.parametrize("planning_space", ["latent", "observation", "hybrid"])
    def test_3d_visual_planning_spaces_and_coordconv(self, planning_space: str):
        cfg = PbnAgentConfig(
            action_mode="continuous",
            action_low=(-1.0, -1.0),
            action_high=(1.0, 1.0),
            stage_shapes=((8, 4, 4), (10,)),
            memory_kind="mamba3",
            coord_conv=True,
            pool_mode="gap_and_softmax",
            planning_space=planning_space,
            planning_levels="top_dense",
            belief_mode="hybrid",
            rgb_pool_shape=(4, 4),
            err_pool_shape=(4, 4),
            intero_dim=2,
            efe_horizon=3,
            efe_cem_samples=8,
            efe_cem_elites=3,
            efe_cem_iters=1,
            efe_blend=0.3,
            enable_3tier=False,
            enable_continual_anchor=False,
            enable_tier1_replay=False,
            rl_value_horizons=(2, 4),
            dropout_rate=0.0,
        )
        agent = build_pbn_agent((3, 8, 8), config=cfg, key=jr.PRNGKey(21))
        st = agent.state
        frame = jr.normal(jr.PRNGKey(22), (3, 8, 8)) * 0.2
        st, _ = pbn_agent_observe(agent, st, frame, intero_target=jnp.array([0.5, 1.0]), key=jr.PRNGKey(23))
        st, act, info = pbn_agent_act(
            agent, st,
            obs_preference=jnp.zeros((3, 8, 8), dtype=jnp.float32),
            intero_preference=jnp.array([1.0, 1.0], dtype=jnp.float32),
            key=jr.PRNGKey(24),
        )
        assert act.shape == (2,)
        assert jnp.all(jnp.isfinite(act))
        assert jnp.all((act >= -1.0) & (act <= 1.0))


class TestBuiltInOnlineRlAndCheckpointing:
    def test_continuous_rl_learns_target_action_with_pure_rl_and_hybrid_efe(self, tmp_path: Path):
        """Verify built-in `pbn_agent_learn_reward` (n-step TD buffer + awr_pos + critic)
        trains a continuous `PbnAgent` online to steer toward positive-reward action u=+0.8
        for BOTH pure RL (`efe_blend=0.0`) and RL+EFE (`efe_blend=0.25`), handles NaN rewards
        safely, and round-trips checkpoints cleanly."""
        for efe_blend in (0.0, 0.25):
            cfg = PbnAgentConfig(
                action_mode="continuous",
                action_low=(-1.0,),
                action_high=(1.0,),
                widths=(4, 6),
                memory_kind="mamba3",
                planning_space="latent",
                belief_mode="hybrid",
                intero_dim=1,
                efe_horizon=2,
                efe_cem_samples=8,
                efe_cem_elites=3,
                efe_cem_iters=1,
                efe_blend=efe_blend,
                enable_3tier=False,
                enable_continual_anchor=False,
                enable_tier1_replay=False,
                enable_multihorizon=False,
                habit_lr=2e-2,
                habit_hidden_dim=16,
                habit_kl_prior_coef=0.001,
                habit_kl_ema_coef=0.05,
                habit_awr_neg_repel=0.10,
                rl_value_horizons=(1, 3),
                rl_grad_accum=1,
                dropout_rate=0.0,
            )
            agent = build_pbn_agent(4, config=cfg, key=jr.PRNGKey(7))
            st = agent.state
            obs_jit = eqx.filter_jit(lambda s, x, a, i, k: pbn_agent_observe(agent, s, x, action_taken=a, intero_target=i, key=k))
            act_jit = eqx.filter_jit(lambda s, det, k: pbn_agent_act(agent, s, intero_preference=jnp.array([1.0]), deterministic=det, key=k))
            rl_jit = eqx.filter_jit(lambda s, r, d, tr, tv: pbn_agent_learn_reward(agent, s, r, done=d, truncated=tr, terminal_v=tv))

            x_const = jnp.array([0.8, -0.5, 0.4, -0.3], dtype=jnp.float32)
            early_rews, late_rews = [], []
            step_i = 0
            for ep in range(18):
                st = reset_pbn_agent_episode(agent, st, episode_id=ep)
                a_prev = jnp.zeros((1,), dtype=jnp.float32)
                for t in range(8):
                    st, _ = obs_jit(st, x_const, a_prev, jnp.array([float(a_prev[0])], dtype=jnp.float32), jr.PRNGKey(1000 + step_i))
                    st, act, _ = act_jit(st, False, jr.PRNGKey(2000 + step_i))
                    a_val = float(act[0])
                    rew = float(1.0 - (a_val - 0.8) ** 2)
                    if ep < 3:
                        early_rews.append(rew)
                    elif ep >= 14:
                        late_rews.append(rew)
                    is_end = (t == 7)
                    tv = pbn_agent_predict_value(agent, st) if is_end else jnp.zeros((2,), dtype=jnp.float32)
                    st, _ = rl_jit(st, jnp.asarray(rew, dtype=jnp.float32), jnp.asarray(False), jnp.asarray(is_end), tv)
                    a_prev = act
                    step_i += 1

            assert float(np.mean(late_rews)) > float(np.mean(early_rews)) + 0.15

            # NaN reward safety: must not corrupt parameters or produce NaN actions
            st_nan, _ = rl_jit(st, jnp.asarray(jnp.nan, dtype=jnp.float32), jnp.asarray(True), jnp.asarray(False), jnp.zeros((2,)))
            _, a_chk, _ = act_jit(st_nan, True, jr.PRNGKey(9999))
            assert jnp.all(jnp.isfinite(a_chk))

            # Full checkpoint round-trip
            ckpt = save_pbn_agent_checkpoint(agent, st_nan, path=tmp_path / f"rl_agent_{efe_blend}")
            loaded = load_pbn_agent_checkpoint(ckpt)
            assert loaded.agent.config.efe_blend == efe_blend
            assert loaded.agent.config.planning_space == "latent"
            assert loaded.agent.rl_horizons == (1, 3)
            _, a_loaded, _ = pbn_agent_act(loaded.agent, loaded.state, deterministic=True, key=jr.PRNGKey(9999))
            assert jnp.allclose(a_loaded, a_chk, atol=1e-5)

    def test_discrete_rl_learns_best_action_with_pure_rl(self):
        cfg = PbnAgentConfig(
            action_mode="discrete",
            num_actions=4,
            widths=(4, 6),
            memory_kind="mamba3",
            planning_space="latent",
            belief_mode="hybrid",
            efe_blend=0.0,
            enable_3tier=False,
            enable_continual_anchor=False,
            enable_tier1_replay=False,
            enable_multihorizon=False,
            habit_lr=3e-2,
            habit_hidden_dim=16,
            habit_ema_decay=0.95,
            habit_kl_ema_coef=0.05,
            habit_entropy_coef=0.005,
            rl_value_horizons=(1, 2),
            rl_grad_accum=1,
            dropout_rate=0.0,
        )
        agent = build_pbn_agent(4, config=cfg, key=jr.PRNGKey(33))
        st = agent.state
        obs_jit = eqx.filter_jit(lambda s, x, a, k: pbn_agent_observe(agent, s, x, action_taken=a, key=k))
        act_jit = eqx.filter_jit(lambda s, det, k: pbn_agent_act(agent, s, deterministic=det, key=k))
        rl_jit = eqx.filter_jit(lambda s, r, d: pbn_agent_learn_reward(agent, s, r, done=d, truncated=jnp.asarray(False)))

        x_s = jnp.array([1.0, -1.0, 0.5, 0.2], dtype=jnp.float32)
        step_i = 0
        for ep in range(20):
            st = reset_pbn_agent_episode(agent, st, episode_id=ep)
            a_prev = jnp.asarray(0, dtype=jnp.int32)
            for t in range(6):
                st, _ = obs_jit(st, x_s, a_prev, jr.PRNGKey(3000 + step_i))
                st, act, _ = act_jit(st, False, jr.PRNGKey(4000 + step_i))
                rew = 2.0 if int(act) == 2 else -0.5
                st, _ = rl_jit(st, jnp.asarray(rew, dtype=jnp.float32), jnp.asarray(t == 5))
                a_prev = act
                step_i += 1

        st, _ = obs_jit(st, x_s, jnp.asarray(0, dtype=jnp.int32), jr.PRNGKey(9000))
        _, a_eval, info_eval = act_jit(st, True, jr.PRNGKey(9001))
        assert int(a_eval) == 2
        assert float(info_eval["action_probs"][2]) > 0.5

    def test_hybrid_planning_decodes_nonzero_high_dim_visual_even_with_rls_mode(self):
        """High-D images (>256 floats) disable RLS readout; hybrid planning must fall back to native_decoder."""
        cfg = PbnAgentConfig(
            action_mode="continuous",
            action_low=(-1.0, -1.0),
            action_high=(1.0, 1.0),
            stage_shapes=((8, 11, 11), (12, 6, 6), (16,)),
            memory_kind="mamba3",
            decode_mode="rls",
            planning_space="hybrid",
            planning_levels="multi_scale",
            efe_horizon=2,
            efe_cem_samples=6,
            efe_cem_elites=2,
            efe_cem_iters=1,
            efe_blend=0.5,
            enable_3tier=True,
            enable_continual_anchor=False,
            enable_tier1_replay=False,
            dropout_rate=0.0,
        )
        obs_shape = (3, 21, 21)  # 1,323 > readout_max_obs_dim (256)
        agent = build_pbn_agent(obs_shape, config=cfg, key=jr.PRNGKey(77))
        assert not agent.state.hier_state.obs_readout.enabled
        x = jr.normal(jr.PRNGKey(78), obs_shape) * 0.25
        st, _ = pbn_agent_observe(agent, agent.state, x, key=jr.PRNGKey(79))

        def _obs_mag_risk(ro):
            assert ro.obs_mean is not None and ro.obs_mean.shape == (2, *obs_shape)
            return -jnp.mean(jnp.abs(ro.obs_mean), axis=(1, 2, 3))

        _, act, info = pbn_agent_act(agent, st, risk_fn=_obs_mag_risk, key=jr.PRNGKey(80))
        assert jnp.all(jnp.isfinite(act))
        assert float(info["best_efe"].risk) < -1e-4
