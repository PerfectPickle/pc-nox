"""End-to-end integration tests for the unified general-purpose `PbnAgent`.

Verifies that all 5 PBN online-agent pillars compose cleanly under JIT:
  1. Tier-1 PBN (`dpc_cgc` + exact e-prop + spatial highways + spatial/unit precision
     + `kalman_precision` / `precision_error_gate` + internal surprise/goal attention),
  2. Lifelong memory (`memory_scope="top_dense"` on 3-D, `decode_mode="auto"`,
     Tier-2/2.5/3 + slow-EMA continual anchor + closed-loop generative latent replay),
  3. Online heteroscedastic `PbnLatentDynamicsEnsemble` + `PbnMultiHorizonState` shortcut,
  4. Fast latent-space discrete & continuous epistemic EFE planners,
  5. Amortised System-2 -> System-1 habit distillation + full checkpoint round-trip.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from pc_nox.models.pbn import (
    PbnAgentConfig,
    PbnLatentEFEWeights,
    build_pbn_agent,
    load_pbn_agent_checkpoint,
    pbn_agent_act,
    pbn_agent_observe,
    predict_pbn_latent_ensemble,
    reset_pbn_agent_episode,
    save_pbn_agent_checkpoint,
)


class TestUnifiedPbnAgent:
    def test_continuous_1d_online_agent_loop_and_checkpoint(self, tmp_path):
        cfg = PbnAgentConfig(
            widths=(8, 12, 10),
            action_mode="continuous",
            action_low=(-1.0, -1.0),
            action_high=(1.0, 1.0),
            intero_dim=2,
            enable_precision=True,
            prior_merge="kalman_precision",
            enable_internal_attention=True,
            enable_3tier=True,
            enable_continual_anchor=True,
            enable_tier1_replay=True,
            replay_mode="generative_latent",
            replay_every=4,
            ensemble_members=3,
            ensemble_hidden_dim=32,
            efe_horizon=3,
            efe_cem_samples=16,
            efe_cem_elites=4,
            efe_cem_iters=2,
            efe_weights=PbnLatentEFEWeights(
                risk=1.0, ambiguity=0.1, epistemic_ig=0.2, param_ig=0.05, mh_shortcut_weight=0.2
            ),
            mh_horizons=(2, 4),
            enable_habit=True,
            efe_distill_weight=0.3,
        )
        agent = build_pbn_agent(8, config=cfg, key=jr.PRNGKey(0))
        st = agent.state

        @eqx.filter_jit
        def obs_step(s, x, a, intero, k):
            return pbn_agent_observe(agent, s, x, action_taken=a, intero_target=intero, train=True, key=k)

        @eqx.filter_jit
        def act_step(s, pref_i, k):
            return pbn_agent_act(agent, s, intero_preference=pref_i, distill_habit=True, key=k)

        pref_intero = jnp.array([1.0, 1.0], dtype=jnp.float32)
        env_x = jnp.zeros((8,), dtype=jnp.float32)
        act = jnp.zeros((2,), dtype=jnp.float32)
        key = jr.PRNGKey(1)

        replay_fired = False
        nlls = []
        for t in range(14):
            key, ko, ka = jr.split(key, 3)
            intero = jnp.array([jnp.tanh(env_x[0]), jnp.tanh(env_x[1])], dtype=jnp.float32)
            st, info = obs_step(st, env_x, act, intero, ko)
            assert bool(jnp.isfinite(info["tier1_mse"]))
            assert bool(jnp.isfinite(info["latent_ens_nll"]))
            if t >= 1:
                nlls.append(float(info["latent_ens_nll"]))
            if float(info["tier1_replay_loss"]) > 0.0:
                replay_fired = True

            st, act, plan_info = act_step(st, pref_intero, ka)
            assert act.shape == (2,)
            assert bool(jnp.all(act >= -1.0 - 1e-5)) and bool(jnp.all(act <= 1.0 + 1e-5))
            assert bool(jnp.isfinite(plan_info["best_efe"].total_efe))
            assert bool(jnp.isfinite(plan_info["distill_loss"]))

            # Simple smooth controlled dynamics
            env_x = 0.7 * env_x + jnp.concatenate([0.3 * act, jnp.sin(env_x[:6] + 0.1 * t)])

        assert replay_fired, "Generative latent replay should trigger during online steps"
        assert st.attention_gains is not None
        assert len(st.attention_gains) == len(st.model.config.level_specs)
        for g in st.attention_gains:
            assert bool(jnp.all(jnp.isfinite(g)))
            assert bool(jnp.all(g >= cfg.attention_gain_min - 1e-5))
            assert bool(jnp.all(g <= cfg.attention_gain_max + 1e-5))

        # Checkpoint save/load round-trip
        ckpt_dir = save_pbn_agent_checkpoint(agent, st, path=tmp_path / "agent_ckpt", metadata={"tag": "v1"})
        loaded = load_pbn_agent_checkpoint(ckpt_dir, key=jr.PRNGKey(99))
        assert loaded.metadata["tag"] == "v1"

        probe_z = st.prev_z
        probe_a = act
        pred_before = predict_pbn_latent_ensemble(st.latent_ens, probe_z, probe_a)
        pred_after = predict_pbn_latent_ensemble(loaded.state.latent_ens, probe_z, probe_a)
        assert jnp.allclose(pred_before[0], pred_after[0], atol=1e-5)
        assert int(loaded.state.steps) == int(st.steps)

        # Episode reset clears episodic recurrent state while preserving lifelong memories
        st_ep2 = reset_pbn_agent_episode(agent, st)
        assert int(st_ep2.episode_id) == int(st.episode_id) + 1
        assert not bool(st_ep2.has_prev)
        assert jnp.allclose(st_ep2.hier_state.wmcahn.values, st.hier_state.wmcahn.values)

    def test_3d_visual_discrete_agent_with_spatial_precision_and_top_dense_memory(self):
        cfg = PbnAgentConfig(
            stage_shapes=((8, 8, 8), (12, 4, 4), (16,)),
            action_mode="discrete",
            num_actions=3,
            intero_dim=2,
            enable_precision=True,
            precision_granularity="auto",  # -> "spatial" on 3-D
            prior_merge="precision_error_gate",
            enable_internal_attention=True,
            highway_alpha=0.1,
            enable_3tier=True,
            memory_scope="auto",  # -> "top_dense" on 3-D
            decode_mode="auto",   # -> native top-down decoder since 3*16*16=768 > 256
            enable_continual_anchor=True,
            enable_tier1_replay=True,
            replay_mode="generative_latent",
            replay_every=4,
            ensemble_members=3,
            ensemble_hidden_dim=32,
            efe_horizon=2,
            efe_max_exact_policies=16,
            mh_horizons=(2, 4),
            enable_habit=True,
            efe_distill_weight=0.25,
        )
        agent = build_pbn_agent((3, 16, 16), config=cfg, key=jr.PRNGKey(10))
        st = agent.state

        # Verify auto-resolutions for 3-D visual input
        assert agent.pbn_system.hier_config.memory_scope == "top_dense"
        assert agent.pbn_system.hier_config.decode_mode == "auto"
        assert agent.pbn_system.latent_levels == (2,)
        assert agent.latent_dim == 16
        assert st.model.config.precision_granularity == "spatial"
        assert st.model.config.highway_grid_size == 4

        def goal_salience(x_img):
            # Goal salience focuses on center patch
            return jnp.mean(x_img[:, 6:10, 6:10])

        @eqx.filter_jit
        def obs_step(s, x, a, intero, k):
            return pbn_agent_observe(
                agent, s, x, action_taken=a, intero_target=intero,
                goal_salience_fn=goal_salience, train=True, key=k,
            )

        @eqx.filter_jit
        def act_step(s, pref_i, k):
            return pbn_agent_act(agent, s, intero_preference=pref_i, distill_habit=True, key=k)

        key = jr.PRNGKey(11)
        pref_intero = jnp.array([1.0, 0.5], dtype=jnp.float32)
        act = jnp.asarray(0, dtype=jnp.int32)
        for t in range(10):
            key, kx, ko, ka = jr.split(key, 4)
            x_img = 0.2 * jr.normal(kx, (3, 16, 16), dtype=jnp.float32) + 0.1 * float(t % 3)
            intero = jnp.array([0.1 * t, 0.5], dtype=jnp.float32)
            st, info = obs_step(st, x_img, act, intero, ko)
            assert bool(jnp.isfinite(info["tier1_mse"]))
            assert bool(jnp.isfinite(info["tier3_mse"]))
            st, act, plan_info = act_step(st, pref_intero, ka)
            assert 0 <= int(act) < 3
            assert jnp.isclose(jnp.sum(plan_info["action_probs"]), 1.0, atol=1e-5)
            assert bool(jnp.isfinite(plan_info["best_efe"].total_efe))
