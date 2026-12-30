"""Rigorous integration pytest suite for `PBN + SOMA` (`pc_nox.models.soma.pbn_bridge`)."""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from pc_nox.models.soma import (
    SomaEfeWeights,
    build_pbn_soma_system,
    pbn_soma_online_step,
    plan_pbn_soma_continuous_efe,
    plan_pbn_soma_discrete_efe,
)


def test_pbn_soma_1d_multimodal_online_step_reset_and_discrete_efe():
    """Verify 1-D PBN + extra_modal (multimodal) + SOMA online ticks, clean done=True
    reset preserving SIGReg & replay, and discrete CRN latent-EFE planning."""
    bundle = build_pbn_soma_system(
        8,
        action_dim=3,
        intero_dim=2,
        extra_modal_dim=4,
        soma_num_modes=6,
        soma_state_channels=8,
        soma_n_ensemble=3,
        soma_head_hidden=24,
        soma_replay_every=4,
        soma_replay_capacity=32,
        soma_snippet_len=2,
        key=jr.PRNGKey(0),
    )
    pbn, soma, st = bundle.pbn_model, bundle.soma_model, bundle.state

    step_jit = jax.jit(
        lambda pm, sm, s, x, a, i, em, d, k: pbn_soma_online_step(
            pm, sm, s, x, bundle.pbn_optim, bundle.soma_optim, bundle.config,
            action_prev=a, intero_t=i, extra_modal=em, done=d, key=k,
        )
    )

    for t in range(10):
        x_t = jr.normal(jr.PRNGKey(10 + t), (8,))
        act = jax.nn.one_hot(t % 3, 3)
        intero = jnp.array([0.5, -0.2])
        extra = jr.normal(jr.PRNGKey(100 + t), (4,))
        done = (t == 5)
        pbn, soma, st, metrics = step_jit(pbn, soma, st, x_t, act, intero, extra, done, jr.PRNGKey(200 + t))
        for k_m, v_m in metrics.items():
            assert jnp.all(jnp.isfinite(v_m)), f"non-finite metric {k_m}"
        if done:
            assert not bool(st.pbn_tick_state.has_prev)
            assert not bool(st.soma_runtime.has_prev)
            assert float(jnp.max(jnp.abs(st.soma_runtime.ssm_state.h_re))) == 0.0
            # Continual anchors & replay survive episode reset
            assert int(st.pbn_anchor.steps) > 0
            assert int(st.soma_runtime.anchor_state.steps) > 0

    plan = plan_pbn_soma_discrete_efe(
        soma, st,
        num_actions=3, horizon=3,
        intero_preference=jnp.array([1.0, 0.0]),
        weights=SomaEfeWeights(risk=1.0, ambiguity=0.25, epistemic_ig=1.0),
        key=jr.PRNGKey(77),
    )
    assert plan.action_probs.shape == (3,)
    assert abs(float(jnp.sum(plan.action_probs)) - 1.0) < 1e-5
    assert jnp.all(jnp.isfinite(plan.action_efe))


def test_pbn_soma_3d_visual_conv_bridge_and_continuous_mppi():
    """Verify 3-D visual Conv+Dense PBN feeding SOMA + bounded CRN-MPPI continuous planning."""
    bundle = build_pbn_soma_system(
        (3, 16, 16),
        stage_shapes=((12, 8, 8), (16, 4, 4), (24,)),
        action_dim=2,
        intero_dim=3,
        soma_num_modes=8,
        soma_state_channels=12,
        soma_n_ensemble=3,
        soma_head_hidden=24,
        soma_replay_every=4,
        soma_replay_capacity=32,
        soma_snippet_len=2,
        key=jr.PRNGKey(3),
    )
    pbn, soma, st = bundle.pbn_model, bundle.soma_model, bundle.state
    # Auto-resolved dense tail should be level (2,) -> dim 24
    assert bundle.config.latent_levels == (2,)
    assert bundle.config.soma_config.obs_dim == 24

    step_jit = jax.jit(
        lambda pm, sm, s, x, a, i, k: pbn_soma_online_step(
            pm, sm, s, x, bundle.pbn_optim, bundle.soma_optim, bundle.config,
            action_prev=a, intero_t=i, key=k,
        )
    )
    for t in range(8):
        img = 0.2 * jr.normal(jr.PRNGKey(50 + t), (3, 16, 16))
        act = jnp.array([0.2, 0.4], dtype=jnp.float32)
        intero = jnp.array([0.1, 0.3, 1.0], dtype=jnp.float32)
        pbn, soma, st, metrics = step_jit(pbn, soma, st, img, act, intero, jr.PRNGKey(300 + t))
        assert jnp.isfinite(metrics["obs_mse"])
        assert jnp.isfinite(metrics["soma_lat_mse"])

    cplan = plan_pbn_soma_continuous_efe(
        soma, st,
        horizon=4, n_samples=16, n_iters=2,
        action_low=jnp.array([-1.0, -1.0]),
        action_high=jnp.array([1.0, 1.0]),
        intero_preference=jnp.array([1.0, 0.5, 1.0]),
        key=jr.PRNGKey(99),
    )
    assert cplan.action.shape == (2,)
    assert float(jnp.min(cplan.action)) >= -1.0 - 1e-5
    assert float(jnp.max(cplan.action)) <= 1.0 + 1e-5


def test_pbn_soma_sensory_ghgf_protects_pbn_during_noisy_tv_burst():
    """Sensory gHGF reduces `pbn_plasticity_gain` during a sudden Noisy-TV visual static burst
    compared to a clean visual regime shift, protecting PBN weights from noise corruption!"""
    bundle = build_pbn_soma_system(
        8,
        action_dim=0,
        intero_dim=0,
        soma_num_modes=4,
        soma_state_channels=6,
        soma_n_ensemble=2,
        soma_head_hidden=16,
        soma_replay_every=0,
        use_ghgf_pbn_gating=True,
        pbn_lr=2e-3,
        key=jr.PRNGKey(11),
    )
    step_jit = jax.jit(
        lambda pm, sm, s, x, k: pbn_soma_online_step(
            pm, sm, s, x, bundle.pbn_optim, bundle.soma_optim, bundle.config, key=k
        )
    )

    # Warm up on clean static/smooth signal
    pbn, soma, st = bundle.pbn_model, bundle.soma_model, bundle.state
    for t in range(40):
        x = jnp.ones((8,)) * 0.2 + 0.02 * jr.normal(jr.PRNGKey(t), (8,))
        pbn, soma, st, _ = step_jit(pbn, soma, st, x, jr.PRNGKey(1000 + t))

    # Branch A: Visual Regime Shift (clean step shifts)
    pbn_s, soma_s, st_s = pbn, soma, st
    pg_shift = []
    for t in range(40):
        val = 2.0 if ((t // 10) % 2 == 0) else -2.0
        x = jnp.full((8,), val)
        pbn_s, soma_s, st_s, m = step_jit(pbn_s, soma_s, st_s, x, jr.PRNGKey(2000 + t))
        pg_shift.append(float(m["pbn_plasticity_gain"]))

    # Branch B: Noisy-TV Sensor Burst (high-variance zero-mean static noise)
    pbn_n, soma_n, st_n = pbn, soma, st
    pg_noisy = []
    for t in range(40):
        x = 2.5 * jr.normal(jr.PRNGKey(3000 + t), (8,))
        pbn_n, soma_n, st_n, m = step_jit(pbn_n, soma_n, st_n, x, jr.PRNGKey(4000 + t))
        pg_noisy.append(float(m["pbn_plasticity_gain"]))

    assert sum(pg_shift[-15:]) / 15.0 > sum(pg_noisy[-15:]) / 15.0
    assert sum(pg_noisy[-15:]) / 15.0 < 1.0  # suppresses PBN weight corruption!
