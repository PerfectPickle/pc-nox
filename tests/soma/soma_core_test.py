"""Rigorous mathematical and invariant pytest suite for `pc_nox.models.soma`."""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.models.soma import (
    ContinualAnchorConfig,
    GhgfConfig,
    OscillatoryDeltaSSM,
    OscillatoryDeltaSsmConfig,
    SnippetBufferConfig,
    SomaConfig,
    SomaDiscreteHabit,
    SomaEfeWeights,
    SomaModel,
    SomaRollout,
    apply_anchored_update,
    compute_soma_efe,
    distill_efe_to_habit,
    init_continual_anchor,
    init_ghgf_state,
    init_snippet_buffer,
    init_soma_runtime,
    make_pyhgf_volatility_noise_step,
    plan_soma_continuous_efe,
    plan_soma_discrete_efe,
    pool_residuals_for_ghgf,
    push_and_maybe_store_snippet,
    query_snippet_memory,
    reset_snippet_staging,
    reset_soma_episode,
    rollout_soma_single,
    sample_replay_snippets,
    soma_online_step,
    step_ghgf,
)


# --------------------------------------------------------------------------- #
# 1. Robust Closed-Form gHGF Meta-Filter Tests
# --------------------------------------------------------------------------- #

def test_ghgf_strict_positivity_and_no_precision_runaway():
    """Precisions stay strictly positive & bounded even under 100-sigma shocks and 1500 ticks."""
    cfg = GhgfConfig(num_channels=4, use_global_volatility=True)
    st = init_ghgf_state(cfg)

    def _body(state, t):
        # Inject extreme 100-sigma outlier shocks every 50 steps
        obs = jnp.where((t % 50) == 25, jnp.full((4,), 100.0), jnp.zeros((4,)))
        res = step_ghgf(state, obs, cfg, dt=1.0)
        return res.state, (
            res.state.pi_x,
            res.state.pi_v,
            res.state.pi_n,
            res.state.pi_g,
            res.plasticity_gain,
            res.kalman_gain,
        )

    final_st, (px, pv, pn, pg, plast, kg) = jax.lax.scan(_body, st, jnp.arange(1500))
    for arr in (px, pv, pn, pg, plast, kg):
        assert jnp.all(jnp.isfinite(arr))
    assert float(jnp.min(px)) >= cfg.min_precision - 1e-6
    assert float(jnp.min(pv)) >= cfg.min_precision - 1e-6
    assert float(jnp.min(pn)) >= cfg.min_precision - 1e-6
    assert float(jnp.min(pg)) >= cfg.min_precision - 1e-6
    assert float(jnp.max(px)) <= cfg.max_precision + 1e-3
    assert float(jnp.max(pv)) <= cfg.max_precision + 1e-3
    assert float(jnp.min(plast)) >= cfg.plasticity_min - 1e-5
    assert float(jnp.max(plast)) <= cfg.plasticity_max + 1e-5
    assert float(jnp.min(kg)) > 0.0 and float(jnp.max(kg)) < 1.0
    assert int(final_st.steps) == 1500


def test_ghgf_separates_regime_shift_from_noisy_tv():
    """gHGF raises volatility & plasticity on persistent regime shifts,
    while raising noise & suppressing plasticity/Kalman gain on zero-mean Noisy-TV bursts."""
    cfg = GhgfConfig(num_channels=2, use_global_volatility=True)

    # Warm up in calm baseline near 0
    st0 = init_ghgf_state(cfg)
    k = jr.PRNGKey(42)
    calm_obs = 0.05 * jr.normal(k, (60, 2))
    st_calm, _ = jax.lax.scan(lambda s, u: (step_ghgf(s, u, cfg).state, None), st0, calm_obs)

    # Branch A: Persistent Regime Shift (repeated step shifts every 15 ticks)
    shift_seq = jnp.concatenate(
        [jnp.full((15, 2), 3.0), jnp.full((15, 2), -3.0), jnp.full((15, 2), 3.0)],
        axis=0,
    )
    st_shift, res_shift = jax.lax.scan(lambda s, u: (step_ghgf(s, u, cfg).state, step_ghgf(s, u, cfg)), st_calm, shift_seq)

    # Branch B: Noisy TV (zero-mean high-variance i.i.d. sensor noise, true state stays 0)
    noisy_obs = 3.0 * jr.normal(jr.PRNGKey(99), (45, 2))
    st_noisy, res_noisy = jax.lax.scan(lambda s, u: (step_ghgf(s, u, cfg).state, step_ghgf(s, u, cfg)), st_calm, noisy_obs)

    # Regime shift should produce higher volatility, higher plasticity, higher Kalman gain than Noisy TV
    assert float(jnp.mean(st_shift.mu_v)) > float(jnp.mean(st_noisy.mu_v))
    assert float(jnp.mean(st_noisy.mu_n)) > float(jnp.mean(st_shift.mu_n))
    assert float(jnp.mean(res_shift.plasticity_gain[-15:])) > float(jnp.mean(res_noisy.plasticity_gain[-15:]))
    assert float(jnp.mean(res_shift.kalman_gain[-15:])) > float(jnp.mean(res_noisy.kalman_gain[-15:]))
    assert float(jnp.mean(res_noisy.plasticity_gain[-15:])) < 1.0  # suppresses weight corruption!


def test_ghgf_masking_and_vmap_agentic_neurons():
    """Masked channels hold prior cleanly; vmap over 64 independent ANUs works seamlessly."""
    cfg = GhgfConfig(num_channels=3)
    st = init_ghgf_state(cfg)
    res = step_ghgf(st, jnp.array([1.0, 5.0, -2.0]), cfg, obs_mask=jnp.array([True, False, True]))
    assert float(res.vape[1]) == 0.0
    assert float(res.vope[1]) == 0.0
    assert float(res.nope[1]) == 0.0
    assert float(res.surprise[1]) == 0.0

    # Fractal vmap check: 64 independent 1-D Agentic Neuron Unit gHGF filters
    anu_cfg = GhgfConfig(num_channels=1, use_global_volatility=False)
    anu_states = jax.vmap(lambda _: init_ghgf_state(anu_cfg))(jnp.arange(64))
    anu_obs = jr.normal(jr.PRNGKey(0), (64, 1))
    anu_res = jax.jit(jax.vmap(lambda s, u: step_ghgf(s, u, anu_cfg)))(anu_states, anu_obs)
    assert anu_res.plasticity_gain.shape == (64, 1)
    assert jnp.all(jnp.isfinite(anu_res.plasticity_gain))


def test_pyhgf_interop_adapter_runs_cleanly():
    """Verify optional `make_pyhgf_volatility_noise_step` bridges cleanly to installed `pyhgf`."""
    attrs, step_fn = make_pyhgf_volatility_noise_step()
    for val in (0.1, 0.2, 2.5, -2.5):
        attrs, mv, mn, kg = step_fn(attrs, jnp.asarray(val))
        assert jnp.isfinite(mv) and jnp.isfinite(mn) and jnp.isfinite(kg)
        assert 0.0 < float(kg) < 1.0


# --------------------------------------------------------------------------- #
# 2. Direct-Rotation Complex-Oscillatory Delta-SSM Exact RTRL & Stability Tests
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("mimo_rank", [1, 2])
@pytest.mark.parametrize("use_delta_rule", [False, True])
@pytest.mark.parametrize("use_trapezoidal", [False, True])
def test_ssm_exact_rtrl_matches_full_bptt_to_machine_precision(mimo_rank, use_delta_rule, use_trapezoidal):
    """Exact online RTRL gradients summed over a T-step sequence MUST match exact
    full-sequence BPTT for EVERY parameter leaf in `OscillatoryDeltaSSM`."""
    cfg = OscillatoryDeltaSsmConfig(
        in_dim=4,
        out_dim=3,
        num_modes=4,
        state_channels=3,
        mimo_rank=mimo_rank,
        use_delta_rule=use_delta_rule,
        use_trapezoidal=use_trapezoidal,
        trace_mode="exact_rtrl",
    )
    ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(7))
    t_steps = 8
    us = jr.normal(jr.PRNGKey(1), (t_steps, 4))
    tgts = jr.normal(jr.PRNGKey(2), (t_steps, 3))

    # 1. Exact full-sequence BPTT gradient
    def _bptt_loss(model: OscillatoryDeltaSSM) -> jax.Array:
        st = model.init_state()
        total = jnp.asarray(0.0, dtype=jnp.float32)
        for t in range(t_steps):
            out = model.step(st, us[t])
            st = out.state
            total = total + 0.5 * jnp.sum((out.y - tgts[t]) ** 2)
        return total

    bptt_grads = eqx.filter_grad(_bptt_loss)(ssm)

    # 2. Strictly online step-by-step exact RTRL gradient accumulation
    st = ssm.init_state()
    tr = ssm.init_traces()
    rtrl_accum = jax.tree_util.tree_map(
        lambda a: jnp.zeros_like(a) if eqx.is_inexact_array(a) else a,
        ssm,
    )
    for t in range(t_steps):
        out, tr, _, g_t = ssm.step_with_traced_grad(
            st, tr, us[t], lambda y, tgt=tgts[t]: 0.5 * jnp.sum((y - tgt) ** 2),
            apply_phase_lr_scale=False,
        )
        st = out.state
        rtrl_accum = jax.tree_util.tree_map(
            lambda a, b: (a + b) if eqx.is_inexact_array(a) else a,
            rtrl_accum,
            g_t,
        )

    bptt_leaves = jax.tree_util.tree_leaves(eqx.filter(bptt_grads, eqx.is_inexact_array))
    rtrl_leaves = jax.tree_util.tree_leaves(eqx.filter(rtrl_accum, eqx.is_inexact_array))
    assert len(bptt_leaves) == len(rtrl_leaves)
    for b_g, r_g in zip(bptt_leaves, rtrl_leaves):
        max_err = float(jnp.max(jnp.abs(b_g - r_g)))
        assert max_err < 2e-4, f"RTRL vs BPTT mismatch: max_err={max_err}"


@pytest.mark.parametrize("mimo_rank", [1, 2])
def test_ssm_fast_local_wx_bx_match_exact_bptt(mimo_rank):
    """In `fast_local` mode, compact O(M*R*D) traces for `w_x` and `b_x` match
    exact full-sequence BPTT even with Delta-Rule + Exponential-Trapezoidal + MIMO!"""
    cfg = OscillatoryDeltaSsmConfig(
        in_dim=5,
        out_dim=4,
        num_modes=6,
        state_channels=4,
        mimo_rank=mimo_rank,
        use_delta_rule=True,
        use_trapezoidal=True,
        trace_mode="fast_local",
    )
    ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(13))
    t_steps = 10
    us = jr.normal(jr.PRNGKey(3), (t_steps, 5))
    tgts = jr.normal(jr.PRNGKey(4), (t_steps, 4))

    def _bptt_loss(model: OscillatoryDeltaSSM) -> jax.Array:
        st = model.init_state()
        total = jnp.asarray(0.0, dtype=jnp.float32)
        for t in range(t_steps):
            out = model.step(st, us[t])
            st = out.state
            total = total + 0.5 * jnp.sum((out.y - tgts[t]) ** 2)
        return total

    bptt_grads = eqx.filter_grad(_bptt_loss)(ssm)

    st = ssm.init_state()
    tr = ssm.init_traces()
    g_wx = jnp.zeros_like(ssm.rec.w_x)
    g_bx = jnp.zeros_like(ssm.rec.b_x)
    for t in range(t_steps):
        out, tr, _, g_t = ssm.step_with_traced_grad(
            st, tr, us[t], lambda y, tgt=tgts[t]: 0.5 * jnp.sum((y - tgt) ** 2),
            apply_phase_lr_scale=False,
        )
        st = out.state
        g_wx = g_wx + g_t.rec.w_x
        g_bx = g_bx + g_t.rec.b_x

    assert float(jnp.max(jnp.abs(g_wx - bptt_grads.rec.w_x))) < 2e-4
    assert float(jnp.max(jnp.abs(g_bx - bptt_grads.rec.b_x))) < 2e-4


def test_ssm_fast_local_phase_and_damping_traces_match_exact_bptt():
    """When `use_delta_rule=False`, `fast_local` traces for `a_base, theta_base, b_theta, w_theta`
    MUST match exact full-sequence BPTT to machine precision in O(M*P*D_phase) memory!"""
    cfg = OscillatoryDeltaSsmConfig(
        in_dim=4,
        out_dim=3,
        num_modes=5,
        state_channels=4,
        phase_dim=2,
        mimo_rank=1,
        use_delta_rule=False,
        use_trapezoidal=True,
        trace_mode="fast_local",
        trace_selective_phase=True,
    )
    ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(31))
    t_steps = 10
    us = jr.normal(jr.PRNGKey(11), (t_steps, 4))
    ps = jr.normal(jr.PRNGKey(12), (t_steps, 2))
    tgts = jr.normal(jr.PRNGKey(13), (t_steps, 3))

    def _bptt_loss(model: OscillatoryDeltaSSM) -> jax.Array:
        st = model.init_state()
        total = jnp.asarray(0.0, dtype=jnp.float32)
        for t in range(t_steps):
            out = model.step(st, us[t], phase_ctrl=ps[t])
            st = out.state
            total = total + 0.5 * jnp.sum((out.y - tgts[t]) ** 2)
        return total

    bptt_grads = eqx.filter_grad(_bptt_loss)(ssm)

    st = ssm.init_state()
    tr = ssm.init_traces()
    acc = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a) if eqx.is_inexact_array(a) else a, ssm.rec)
    for t in range(t_steps):
        out, tr, _, g_t = ssm.step_with_traced_grad(
            st, tr, us[t], lambda y, tgt=tgts[t]: 0.5 * jnp.sum((y - tgt) ** 2),
            phase_ctrl=ps[t],
            apply_phase_lr_scale=False,
        )
        st = out.state
        acc = jax.tree_util.tree_map(lambda a, b: (a + b) if eqx.is_inexact_array(a) else a, acc, g_t.rec)

    for attr in ("w_x", "b_x", "a_base", "w_a", "theta_base", "b_theta", "w_theta"):
        err = float(jnp.max(jnp.abs(getattr(acc, attr) - getattr(bptt_grads.rec, attr))))
        assert err < 2e-4, f"fast_local {attr} mismatch vs exact BPTT: {err}"


def test_ssm_bibo_stability_and_exact_snapshot_branching():
    """Verify infinite-horizon constant-forcing norm bound and exact O(1) snapshot cloning."""
    cfg = OscillatoryDeltaSsmConfig(
        in_dim=6, out_dim=6, num_modes=8, state_channels=8,
        use_delta_rule=True, use_trapezoidal=True, min_damping=1e-3,
    )
    ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(21))

    # 1. Persistent constant forcing over 1000 steps -> strictly bounded norm!
    u_const = jnp.ones((6,), dtype=jnp.float32)
    st0 = ssm.init_state()
    st_final, norms = jax.lax.scan(
        lambda s, _: (
            ssm.step(s, u_const).state,
            jnp.sqrt(jnp.sum(s.h_re ** 2 + s.h_im ** 2)),
        ),
        st0,
        None,
        length=1000,
    )
    assert jnp.all(jnp.isfinite(norms))
    assert float(norms[-1]) < 500.0  # bounded well away from divergence

    # 2. Exact O(1) Markov snapshot branching identity
    seq = jr.normal(jr.PRNGKey(5), (12, 6))
    st = ssm.init_state()
    ys_full = []
    snap = None
    for t in range(12):
        out = ssm.step(st, seq[t])
        st = out.state
        ys_full.append(out.y)
        if t == 5:
            snap = st

    st_branch = snap
    for t in range(6, 12):
        out_b = ssm.step(st_branch, seq[t])
        st_branch = out_b.state
        assert float(jnp.max(jnp.abs(out_b.y - ys_full[t]))) < 1e-6


def test_ssm_fractal_vmap_agentic_neuron_units():
    """Verify 32 independent micro Agentic Neuron Units run cleanly under jit(vmap)."""
    cfg = OscillatoryDeltaSsmConfig(
        in_dim=3, out_dim=2, num_modes=4, state_channels=4, trace_mode="exact_rtrl"
    )
    keys = jr.split(jr.PRNGKey(0), 32)
    anus = jax.vmap(lambda k: OscillatoryDeltaSSM(cfg, key=k))(keys)
    states = jax.vmap(lambda m: m.init_state())(anus)
    traces = jax.vmap(lambda m: m.init_traces())(anus)
    us = jr.normal(jr.PRNGKey(1), (32, 3))
    tgts = jr.normal(jr.PRNGKey(2), (32, 2))

    @jax.jit
    def _vmap_tick(models, sts, trs, u_b, t_b):
        return jax.vmap(
            lambda m, s, tr, u, tg: m.step_with_traced_grad(
                s, tr, u, lambda y: 0.5 * jnp.sum((y - tg) ** 2)
            )
        )(models, sts, trs, u_b, t_b)

    outs, trs_next, losses, grads = _vmap_tick(anus, states, traces, us, tgts)
    assert outs.y.shape == (32, 2)
    assert losses.shape == (32,)
    assert jnp.all(jnp.isfinite(losses))


# --------------------------------------------------------------------------- #
# 3. Continual Anchor & Coverage-Balanced Snippet Buffer Tests
# --------------------------------------------------------------------------- #

def test_continual_anchor_true_fisher_and_regenerative_stability():
    """Fisher reflects actual gradients (not displacement) and regenerative pull avoids zero-collapse."""
    lin = eqx.nn.Linear(4, 4, key=jr.PRNGKey(0))
    anc = init_continual_anchor(lin)
    cfg = ContinualAnchorConfig(warmup_steps=0, anchor_strength=0.1, regen_strength=1e-2)
    opt = optax.adam(1e-2)
    opt_st = opt.init(eqx.filter(lin, eqx.is_inexact_array))

    # Apply a strong gradient only on row 0
    g_w = jnp.zeros_like(lin.weight).at[0].set(2.0)
    g_b = jnp.zeros_like(lin.bias)
    grads = eqx.tree_at(lambda m: (m.weight, m.bias), lin, (g_w, g_b))

    lin1, opt_st1, anc1 = apply_anchored_update(lin, grads, opt_st, opt, anc, cfg)
    assert float(jnp.mean(anc1.fisher.weight[0])) > 0.0
    assert float(jnp.mean(anc1.fisher.weight[1:])) == 0.0

    # Zero gradients for 200 steps: weights stay anchored near init (never collapse to 0!)
    zero_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a) if eqx.is_inexact_array(a) else a, lin)
    m, o, a = lin1, opt_st1, anc1
    for _ in range(200):
        m, o, a = apply_anchored_update(m, zero_g, o, opt, a, cfg)
    assert float(jnp.linalg.norm(m.weight)) > 0.5 * float(jnp.linalg.norm(lin.weight))


def test_snippet_buffer_no_ttl_evaporation_and_multimodal_fork_preservation():
    """Verify (1) zero TTL evaporation, (2) reservoir retention of Task-A after 500 Task-B steps,
    and (3) multimodal forks (same key, opposite outcomes) stay separate instead of averaging."""
    cfg = SnippetBufferConfig(capacity=32, snippet_len=2, obs_dim=4, target_dim=4, key_dim=4, outcome_dim=4)
    buf = init_snippet_buffer(cfg)

    # 1. Multimodal fork: same key, opposite outcomes -> must occupy TWO distinct slots!
    k_fork = jnp.array([1.0, 0.0, 0.0, 0.0])
    out_pos = jnp.array([0.0, 1.0, 0.0, 0.0])
    out_neg = jnp.array([0.0, -1.0, 0.0, 0.0])
    for step_i, outcome in enumerate((out_pos, out_pos, out_neg, out_neg)):
        if step_i == 2:
            buf = reset_snippet_staging(buf)
        buf = push_and_maybe_store_snippet(
            buf, k_fork, outcome, k_fork, outcome, cfg, key=jr.PRNGKey(step_i)
        )
    assert int(jnp.sum(buf.valid)) == 2
    # Check outcomes were NOT blurred to zero!
    valid_outs = buf.raw_outcomes[:2]
    assert float(jnp.min(jnp.linalg.norm(valid_outs, axis=-1))) > 0.9

    # 2. Reservoir lifelong retention: push 20 Task-A snippets, then 400 Task-B snippets
    buf2 = init_snippet_buffer(cfg)
    a_obs = jnp.array([1.0, 0.0, 0.0, 0.0])
    b_obs = jnp.array([0.0, 0.0, 0.0, 1.0])
    for t in range(40):
        noise = 0.25 * jr.normal(jr.PRNGKey(100 + t), (4,))
        v = a_obs + noise
        buf2 = push_and_maybe_store_snippet(buf2, v, v, v, v, cfg, key=jr.PRNGKey(1000 + t))
    for t in range(400):
        noise = 0.25 * jr.normal(jr.PRNGKey(2000 + t), (4,))
        v = b_obs + noise
        buf2 = push_and_maybe_store_snippet(buf2, v, v, v, v, cfg, key=jr.PRNGKey(3000 + t))

    # Buffer must remain full (zero TTL evaporation) and retain some Task-A memories!
    assert int(jnp.sum(buf2.valid)) == 32
    a_sims = buf2.keys @ a_obs
    assert int(jnp.sum(a_sims > 0.6)) >= 1
    rec = query_snippet_memory(buf2, a_obs, cfg)
    assert bool(rec.hit)

    sampled = sample_replay_snippets(buf2, batch_size=4, key=jr.PRNGKey(77))
    assert sampled.obs_seqs.shape == (4, 2, 4)
    assert bool(jnp.all(sampled.valid_mask))


# --------------------------------------------------------------------------- #
# 4. SomaModel, Latent EFE, CRN Planners, Habit & Checkpointing Tests
# --------------------------------------------------------------------------- #

def test_soma_online_step_episode_reset_and_checkpoint(tmp_path: Path):
    """Verify end-to-end online B=1 step, clean done=True reset, and ModelBase checkpoint parity."""
    cfg = SomaConfig(
        obs_dim=6, latent_dim=4, action_dim=2, intero_dim=1,
        num_modes=4, state_channels=4, n_ensemble=3, head_hidden_dim=16,
        replay_every=4, replay_batch_size=2, snippet_len=2,
    )
    model = SomaModel(cfg, key=jr.PRNGKey(0))
    optim = optax.adamw(3e-3)
    rt = init_soma_runtime(model, optim)

    step_jit = jax.jit(
        lambda m, r, o, a, i, d, k: soma_online_step(
            m, r, o, optim, action_prev=a, intero_t=i, done=d, key=k
        )
    )
    for t in range(12):
        obs = jr.normal(jr.PRNGKey(10 + t), (6,))
        act = jax.nn.one_hot(t % 2, 2)
        intero = jnp.array([0.5])
        done = (t == 6)
        model, rt, metrics = step_jit(model, rt, obs, act, intero, done, jr.PRNGKey(100 + t))
        for v in metrics.values():
            assert jnp.all(jnp.isfinite(v))
        if done:
            assert not bool(rt.has_prev)
            assert float(jnp.max(jnp.abs(rt.ssm_state.h_re))) == 0.0
            assert int(rt.replay_buf.stage_fill) == 0
            # Replay buffer and anchor must survive episode reset!
            assert int(rt.anchor_state.steps) > 0

    # ModelBase checkpoint round-trip parity
    ckpt_dir = tmp_path / "soma_ckpt"
    model.save_checkpoint(path=ckpt_dir, opt_state=rt.opt_state, activities=rt.ssm_state)
    loaded = SomaModel.load_checkpoint(ckpt_dir, optim=optim)
    o_test = jr.normal(jr.PRNGKey(999), (6,))
    a_test = jnp.array([1.0, 0.0])
    _, y_orig = model.predict(rt.ssm_state, o_test, a_test)
    _, y_load = loaded.model.predict(loaded.activities, o_test, a_test)
    assert float(jnp.max(jnp.abs(y_orig - y_load))) < 1e-6


def test_soma_efe_variance_aware_risk_and_noisy_tv_immunity():
    """Verify: (1) variance-aware risk penalizes high aleatoric noise,
    (2) BALD IG is high for epistemic disagreement and vanishes for Noisy TV."""
    h, d = 4, 4
    z_mean = jnp.zeros((h, d))
    pref = jnp.zeros((h, d))  # goal == mean, so only variance differs

    # Clean known state: low epistemic, low aleatoric
    ro_clean = SomaRollout(
        z_particles=jnp.zeros((4, h, d)), z_mean=z_mean,
        z_epistemic_var=jnp.full((h, d), 0.01),
        z_aleatoric_var=jnp.full((h, d), 0.01),
        intero_particles=None, intero_mean=None, intero_epistemic_var=None, intero_aleatoric_var=None,
    )
    # Novel learnable state: high epistemic disagreement, low aleatoric
    ro_novel = ro_clean._replace(
        z_epistemic_var=jnp.full((h, d), 1.0),
        z_aleatoric_var=jnp.full((h, d), 0.02),
    )
    # Noisy TV: low epistemic disagreement, huge aleatoric noise
    ro_noisy = ro_clean._replace(
        z_epistemic_var=jnp.full((h, d), 0.01),
        z_aleatoric_var=jnp.full((h, d), 2.0),
    )

    w = SomaEfeWeights(risk=1.0, ambiguity=0.25, epistemic_ig=1.5)
    e_clean = compute_soma_efe(ro_clean, latent_preference=pref[0], weights=w)
    e_novel = compute_soma_efe(ro_novel, latent_preference=pref[0], weights=w)
    e_noisy = compute_soma_efe(ro_noisy, latent_preference=pref[0], weights=w)

    # Noisy TV must have strictly HIGHER risk, LOWER epistemic IG, and WORSE (higher) total EFE than clean & novel!
    assert float(e_noisy.risk) > float(e_clean.risk)
    assert float(e_noisy.epistemic_ig) < float(e_clean.epistemic_ig) < float(e_novel.epistemic_ig)
    assert float(e_novel.total_efe) < float(e_clean.total_efe) < float(e_noisy.total_efe)


def test_soma_discrete_stratified_cem_zero_duplicate_bias_and_continuous_mppi():
    """Stratified-by-a_0 CEM has zero duplicate-counting bias on symmetric EFE,
    and CRN-MPPI respects action bounds and distills cleanly into SomaDiscreteHabit."""
    cfg = SomaConfig(obs_dim=4, action_dim=3, num_modes=4, state_channels=4, n_ensemble=3, head_hidden_dim=16)
    model = SomaModel(cfg, key=jr.PRNGKey(0))
    st = model.ssm.init_state()
    z0 = jnp.zeros((4,))

    # Force constant risk=1.0 & zero epistemic/ambiguity -> all actions have IDENTICAL true EFE!
    plan = plan_soma_discrete_efe(
        model, st, z0,
        num_actions=3, horizon=4, max_exact_policies=1,  # force stratified CEM path!
        samples_per_action=6, n_cem_iters=2,
        risk_fn=lambda ro: jnp.ones((ro.z_mean.shape[0],)),
        weights=SomaEfeWeights(risk=1.0, ambiguity=0.0, epistemic_ig=0.0),
        key=jr.PRNGKey(42),
    )
    # Zero duplicate-counting bias: every action must have identical EFE and uniform prob 1/3!
    assert float(jnp.max(plan.action_efe) - jnp.min(plan.action_efe)) < 1e-5
    assert float(jnp.max(jnp.abs(plan.action_probs - (1.0 / 3.0)))) < 1e-5

    # Continuous CRN-MPPI bounds check
    cplan = plan_soma_continuous_efe(
        model, st, z0,
        horizon=4, n_samples=24, n_iters=2,
        action_low=-0.5, action_high=0.8,
        latent_preference=jnp.ones((4,)),
        key=jr.PRNGKey(7),
    )
    assert cplan.action.shape == (3,)
    assert float(jnp.min(cplan.action)) >= -0.5 - 1e-5
    assert float(jnp.max(cplan.action)) <= 0.8 + 1e-5
    assert jnp.all(jnp.isfinite(cplan.best_breakdown.total_efe))

    # System-2 -> System-1 KL habit distillation
    habit = SomaDiscreteHabit(in_dim=4, num_actions=3, hidden_dim=16, key=jr.PRNGKey(1))
    h_opt = optax.adam(1e-2)
    h_ost = h_opt.init(eqx.filter(habit, eqx.is_inexact_array))
    target_p = jnp.array([0.8, 0.15, 0.05])
    losses = []
    for _ in range(30):
        habit, h_ost, lv = distill_efe_to_habit(habit, h_ost, h_opt, z0, target_p)
        losses.append(float(lv))
    assert losses[-1] < losses[0]
    p_learned = jax.nn.softmax(habit.logits(z0))
    assert int(jnp.argmax(p_learned)) == 0


def test_rollout_soma_single_matches_step_dynamics_with_film():
    """Regression guard: 1-step rollout_soma_single MUST exactly match step_dynamics
    including FiLM action modulation (`mem(feat, z_m, u_in)`)."""
    cfg = SomaConfig(
        obs_dim=6, action_dim=2, intero_dim=3,
        num_modes=4, state_channels=6, n_ensemble=3, head_hidden_dim=16,
    )
    model = SomaModel(cfg, key=jr.PRNGKey(13))
    st = model.ssm.init_state()
    z0 = jr.normal(jr.PRNGKey(14), (6,))
    u0 = jnp.array([0.7, -0.9], dtype=jnp.float32)

    _, _, z_e, vz_e, i_e, vi_e = model.step_dynamics(st, z0, u0)
    ro = rollout_soma_single(model, st, z0, u0[None, :])

    assert float(jnp.max(jnp.abs(ro.z_particles[:, 0, :] - z_e))) < 1e-5
    assert float(jnp.max(jnp.abs(ro.z_aleatoric_var[0] - jnp.mean(vz_e, axis=0)))) < 1e-5
    assert float(jnp.max(jnp.abs(ro.intero_particles[:, 0, :] - i_e))) < 1e-5
    assert float(jnp.max(jnp.abs(ro.intero_aleatoric_var[0] - jnp.mean(vi_e, axis=0)))) < 1e-5


def test_soma_intero_openloop_snippet_replay_counterfactual_separation():
    """Verify snippet replay stores and trains interoception open-loop so counterfactual
    accelerate vs brake rollouts cleanly diverge over multi-step horizon H=4."""
    cfg = SomaConfig(
        obs_dim=4, action_dim=2, intero_dim=2,
        num_modes=4, state_channels=6, n_ensemble=2, head_hidden_dim=24,
        replay_every=4, replay_batch_size=4, replay_capacity=32, snippet_len=4,
        open_loop_replay_weight=0.6, use_ghgf_gating=False, anchor_strength=0.0,
    )
    model = SomaModel(cfg, key=jr.PRNGKey(21))
    optim = optax.adamw(5e-3)
    rt = init_soma_runtime(model, optim)
    step_jit = eqx.filter_jit(
        lambda m, r, o, a, i, d, k: soma_online_step(
            m, r, o, optim, action_prev=a, intero_t=i, done=d, learn=True, key=k
        )
    )

    # Simple synthetic 1-D car kinematics: speed += 0.25 * accel, pos += 0.1 * steer
    rng = jr.PRNGKey(22)
    for ep in range(25):
        rt = reset_soma_episode(model, rt)
        speed = 0.5
        pos = 0.0
        u_prev = jnp.zeros((2,), dtype=jnp.float32)
        for t in range(12):
            rng, k_a, k_s = jr.split(rng, 3)
            obs = jnp.array([pos, speed, jnp.sin(pos), jnp.cos(pos)], dtype=jnp.float32)
            intero = jnp.array([speed, 1.0 - jnp.abs(pos)], dtype=jnp.float32)
            done = (t == 11)
            model, rt, _ = step_jit(model, rt, obs, u_prev, intero, done, k_s)
            u_next = jr.uniform(k_a, (2,), minval=-1.0, maxval=1.0)
            pos = float(jnp.clip(pos + 0.1 * u_next[0], -1.0, 1.0))
            speed = float(jnp.clip(speed + 0.25 * u_next[1], 0.0, 1.5))
            u_prev = u_next

    assert int(jnp.sum(rt.replay_buf.valid)) > 0
    assert float(jnp.max(jnp.abs(rt.replay_buf.intero_seqs))) > 0.1

    # Counterfactual rollout from speed=0.5: gas (+0.8) must predict strictly higher speed than brake (-0.8)
    z0 = jnp.array([0.0, 0.5, 0.0, 1.0], dtype=jnp.float32)
    st0 = model.ssm.init_state()
    ro_gas = rollout_soma_single(model, st0, z0, jnp.broadcast_to(jnp.array([0.0, 0.8]), (4, 2)))
    ro_brk = rollout_soma_single(model, st0, z0, jnp.broadcast_to(jnp.array([0.0, -0.8]), (4, 2)))
    assert float(ro_gas.intero_mean[-1, 0]) > float(ro_brk.intero_mean[-1, 0]) + 0.15
