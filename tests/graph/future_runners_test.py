"""Tests for `pc_nox/models/graph/future_runners.py`: multi-step open-loop
rollout forecasts, `StateHistory` ring buffer, `make_future_train_step`
(delayed forecast loss + PC gradient blending), `HorizonRecorders`, and
`replay_all_horizons`.
"""

import os

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec, log_spaced_alphas
from pc_nox.models.graph.future_runners import (
    HorizonRecorders,
    StateHistory,
    horizon_dirname,
    make_future_train_step,
    make_future_train_step_traced,
    replay_all_horizons,
    rollout_forecast,
)
from pc_nox.models.graph.runners import (
    make_train_step,
    make_train_step_traced,
    zero_eligibility,
    zero_states,
)

KEY = jr.PRNGKey(0)


def allclose(a, b, rtol=1e-4, atol=1e-5):
    return np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


def leaves_close(a, b, **kw):
    la = jax.tree_util.tree_leaves(eqx.filter(a, eqx.is_array))
    lb = jax.tree_util.tree_leaves(eqx.filter(b, eqx.is_array))
    return len(la) == len(lb) and all(allclose(x, y, **kw) for x, y in zip(la, lb))


def tpch_config(input_size=0, obs_dim=4):
    return GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 6, alpha=0.5),
            NodeSpec("h0", "tpch_hidden", 5, parents=("core",), alpha=0.5),
            NodeSpec("obs", "tpch_obs", obs_dim, parents=("h0",), clamped=True),
        ),
        input_size=input_size,
    )


# =========================================================================== #
# 1. rollout_forecast
# =========================================================================== #

def test_rollout_forecast_horizon_1_matches_y_hat_before_and_multi_step_unrolls():
    cfg = tpch_config(input_size=2)
    m = GraphModel(cfg, key=KEY)
    anchor = {"core": jr.normal(jr.PRNGKey(1), (6,)), "h0": jr.normal(jr.PRNGKey(2), (5,))}
    ctrl = jnp.array([0.4, -0.7])

    # horizon=1 must match y_hat_before (one td init step + predict)
    s1 = m.init_activities(anchor, ctrl, None, "td")
    _, y_hat_1_ref = m.predict(anchor, s1, ctrl, None)
    y_hat_1 = rollout_forecast(m, anchor, ctrl, horizon=1)
    assert allclose(y_hat_1["obs"], y_hat_1_ref["obs"])

    # horizon=3 must match 3 manual open-loop td sweeps + readout
    s2 = m.init_activities(s1, ctrl, None, "td")
    s3 = m.init_activities(s2, ctrl, None, "td")
    _, y_hat_3_ref = m.predict(s2, s3, ctrl, None)
    y_hat_3 = rollout_forecast(m, anchor, ctrl, horizon=3)
    assert allclose(y_hat_3["obs"], y_hat_3_ref["obs"])

    # Control input genuinely affects the rollout
    y_hat_3_zero = rollout_forecast(m, anchor, jnp.zeros(2), horizon=3)
    assert not allclose(y_hat_3["obs"], y_hat_3_zero["obs"])


# =========================================================================== #
# 2. StateHistory ring buffer
# =========================================================================== #

def test_state_history_tracks_valid_flags_and_exact_delayed_anchors():
    cfg = tpch_config()
    hist = StateHistory(cfg, horizons=[3, 1, 3], batch_size=2)
    assert hist.horizons == (1, 3)

    # Step 0: nothing pushed yet -> neither horizon valid; anchors are zero placeholders
    anchors0, valid0 = hist.anchors()
    assert not bool(jnp.any(valid0[1])) and not bool(jnp.any(valid0[3]))
    assert jnp.all(anchors0[1]["core"] == 0.0) and anchors0[1]["core"].shape == (2, 6)

    pushed = []
    for t in range(5):
        st = {"core": jnp.full((2, 6), float(t + 1)), "h0": jnp.full((2, 5), float(t + 10))}
        hist.push(st)
        pushed.append(st)
        anchors, valid = hist.anchors()
        # Horizon 1 is valid once >= 1 item is pushed (t >= 0) and holds pushed[t]
        assert bool(jnp.all(valid[1]))
        assert jnp.array_equal(anchors[1]["core"], pushed[t]["core"])
        # Horizon 3 is valid once >= 3 items are pushed (t >= 2) and holds pushed[t - 2]
        if t < 2:
            assert not bool(jnp.any(valid[3]))
        else:
            assert bool(jnp.all(valid[3]))
            assert jnp.array_equal(anchors[3]["core"], pushed[t - 2]["core"])
            assert jnp.array_equal(anchors[3]["h0"], pushed[t - 2]["h0"])


# =========================================================================== #
# 3. make_future_train_step: validation, exact gradients, pc_weight=0, e2e
# =========================================================================== #

def test_make_future_train_step_validates_horizons():
    opt = optax.sgd(0.01)
    with pytest.raises(ValueError, match="positive ints"):
        make_future_train_step(opt, opt, 5, horizons=[])
    with pytest.raises(ValueError, match="positive ints"):
        make_future_train_step(opt, opt, 5, horizons=[0, 2])
    with pytest.raises(ValueError, match="positive ints"):
        make_future_train_step(opt, opt, 5, horizons=[-1])


def test_invalid_horizons_produce_zero_forecast_loss_and_match_standard_train_step():
    cfg = tpch_config()
    m = GraphModel(cfg, key=KEY)
    p_opt, a_opt = optax.sgd(0.05), optax.sgd(0.1)
    st0 = p_opt.init(eqx.filter(m, eqx.is_array))
    prev = zero_states(m, batch_size=2)
    obs = {"obs": jr.normal(jr.PRNGKey(1), (2, 4))}

    hist = StateHistory(m, horizons=(1, 2), batch_size=2)
    anchors, valid = hist.anchors()   # all False

    f_step = make_future_train_step(p_opt, a_opt, n_infer_steps=5, horizons=(1, 2), pc_weight=1.0, future_weight=2.0)
    s_step = make_train_step(p_opt, a_opt, n_infer_steps=5)

    m_f, _, sc_f, yb_f, ya_f, eb_f, ea_f, tr_f, forecasts, fl = f_step(
        m, st0, obs, anchors, valid, states_prev=prev, return_layerwise=True,
    )
    m_s, _, sc_s, yb_s, ya_s, eb_s, ea_s, tr_s = s_step(
        m, st0, obs, states_prev=prev, return_layerwise=True,
    )

    assert allclose(fl[1], jnp.zeros(2)) and allclose(fl[2], jnp.zeros(2))
    assert forecasts[1]["obs"].shape == (2, 4) and tr_f.shape == (2, 5, 3)
    assert leaves_close(m_f, m_s)
    assert all(allclose(sc_f[k], sc_s[k]) for k in sc_s)
    assert allclose(ea_f, ea_s) and allclose(tr_f, tr_s)


def test_future_train_step_blends_pc_and_delayed_forecast_gradients_exactly():
    """Verify exact gradient combination:
        total_grad = pc_weight * mean_b(grad_pc) + sum_h future_weights[h] * future_weight * mean_b(grad_L_h)
    and that pc_weight=0 isolates pure forecast gradients."""
    cfg = tpch_config()
    m = GraphModel(cfg, key=KEY)
    B = 2
    lr = 0.05
    p_opt, a_opt = optax.sgd(lr), optax.sgd(0.1)
    st0 = p_opt.init(eqx.filter(m, eqx.is_array))

    prev = {"core": jr.normal(jr.PRNGKey(1), (B, 6)), "h0": jr.normal(jr.PRNGKey(2), (B, 5))}
    obs = {"obs": jr.normal(jr.PRNGKey(3), (B, 4))}
    a1 = {"core": jr.normal(jr.PRNGKey(4), (B, 6)), "h0": jr.normal(jr.PRNGKey(5), (B, 5))}
    a2 = {"core": jr.normal(jr.PRNGKey(6), (B, 6)), "h0": jr.normal(jr.PRNGKey(7), (B, 5))}
    anchors = {1: a1, 2: a2}
    valid = {1: jnp.array([True, True]), 2: jnp.array([True, False])}  # mixed validity across batch!

    pc_w, fut_w, fw_map = 0.4, 0.5, {1: 1.0, 2: 3.0}
    f_step = make_future_train_step(
        p_opt, a_opt, n_infer_steps=4, horizons=(1, 2),
        pc_weight=pc_w, future_weight=fut_w, future_weights=fw_map,
    )
    m_got, _, _, _, _, _, _, _, forecasts, fl = f_step(m, st0, obs, anchors, valid, states_prev=prev)

    # Check reported forecasts & losses match pre-update rollout
    for b in range(B):
        y1 = rollout_forecast(m, {k: a1[k][b] for k in a1}, None, 1)["obs"]
        y2 = rollout_forecast(m, {k: a2[k][b] for k in a2}, None, 2)["obs"]
        assert allclose(forecasts[1]["obs"][b], y1)
        assert allclose(fl[1][b], 0.5 * jnp.sum((obs["obs"][b] - y1) ** 2))
        expected_l2 = 0.5 * jnp.sum((obs["obs"][b] - y2) ** 2) if bool(valid[2][b]) else 0.0
        assert allclose(fl[2][b], expected_l2)

    # Compute reference combined gradient by hand
    grads_pc = []
    for b in range(B):
        sp = {k: prev[k][b] for k in prev}
        ob = {"obs": obs["obs"][b]}
        sc = m.settle_scan(a_opt, sp, ob, n_steps=4)
        grads_pc.append(m.param_grad(sp, sc, ob))
    mean_g_pc = jax.tree_util.tree_map(lambda *gs: sum(gs) / B, *grads_pc)

    def ref_fut_loss(mod):
        tot = 0.0
        for b in range(B):
            y1 = rollout_forecast(mod, {k: a1[k][b] for k in a1}, None, 1)["obs"]
            tot += (fw_map[1] * fut_w) * 0.5 * jnp.sum((obs["obs"][b] - y1) ** 2)
            if bool(valid[2][b]):
                y2 = rollout_forecast(mod, {k: a2[k][b] for k in a2}, None, 2)["obs"]
                tot += (fw_map[2] * fut_w) * 0.5 * jnp.sum((obs["obs"][b] - y2) ** 2)
        return tot / B

    g_fut = eqx.filter_grad(ref_fut_loss)(m)
    comb_g = jax.tree_util.tree_map(lambda a, b: pc_w * a + b, mean_g_pc, g_fut)
    m_expected = eqx.apply_updates(m, jax.tree_util.tree_map(lambda g: -lr * g, comb_g))
    assert leaves_close(m_got, m_expected)

    # pc_weight=0.0: purely forecast-driven update
    f_only = make_future_train_step(
        p_opt, a_opt, n_infer_steps=4, horizons=(1, 2),
        pc_weight=0.0, future_weight=fut_w, future_weights=fw_map,
    )
    m_fonly, *_ = f_only(m, st0, obs, anchors, valid, states_prev=prev)
    m_fonly_expected = eqx.apply_updates(m, jax.tree_util.tree_map(lambda g: -lr * g, g_fut))
    assert leaves_close(m_fonly, m_fonly_expected)


def test_future_train_step_reduces_multi_step_forecast_loss_on_periodic_signal():
    cfg = tpch_config(obs_dim=3)
    m = GraphModel(cfg, key=KEY)
    p_opt, a_opt = optax.adam(1e-2), optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))
    horizons = (1, 3)
    step = make_future_train_step(p_opt, a_opt, n_infer_steps=6, horizons=horizons, pc_weight=1.0, future_weight=1.0)

    T = 16
    ts = jnp.linspace(0.0, 2.0 * jnp.pi, T, endpoint=False)
    frames = jnp.stack([jnp.sin(ts), jnp.cos(ts), jnp.sin(2.0 * ts)], axis=-1)  # (T, 3)

    epoch_h3_losses = []
    for _ in range(12):
        states_prev = zero_states(m, batch_size=1)
        hist = StateHistory(m, horizons, batch_size=1)
        losses_h3 = []
        for t in range(T):
            anchors, valid = hist.anchors()
            m, opt_state, states_curr, _, _, _, _, _, _, fl = step(
                m, opt_state, {"obs": frames[t][None]}, anchors, valid, states_prev=states_prev,
            )
            if t >= 3:
                losses_h3.append(float(fl[3][0]))
            hist.push(states_curr)
            states_prev = states_curr
        epoch_h3_losses.append(float(np.mean(losses_h3)))

    assert np.all(np.isfinite(epoch_h3_losses))
    assert epoch_h3_losses[-1] < epoch_h3_losses[0]


# =========================================================================== #
# 4. HorizonRecorders & replay_all_horizons
# =========================================================================== #

def test_horizon_recorders_and_replay_all_horizons(tmp_path):
    assert horizon_dirname(1) == "t_plus_001"
    assert horizon_dirname(23) == "t_plus_023"

    raw_root = str(tmp_path / "raw")
    out_root = str(tmp_path / "out")
    horizons = (1, 3)
    rec = HorizonRecorders(horizons, raw_root=raw_root, inference_steps=5)

    for frame_num in range(5):
        y = np.full((4, 4), float(frame_num) / 5.0, dtype=np.float32)
        forecasts = {h: y * 0.5 for h in horizons}
        rec.append(frame_number=frame_num, y=y, forecasts=forecasts, posterior=y * 0.9)
    rec.flush()

    # Check subdirectories created and frame_number < h skipped
    for h, expected_count in ((1, 4), (3, 2)):
        h_dir = os.path.join(raw_root, horizon_dirname(h))
        assert os.path.isdir(h_dir)
        files = sorted(f for f in os.listdir(h_dir) if f.endswith(".npz"))
        assert len(files) >= 1
        total_recorded = sum(len(np.load(os.path.join(h_dir, f))["frame_numbers"]) for f in files)
        assert total_recorded == expected_count

    replay_all_horizons(
        raw_root=raw_root, out_root=out_root, horizons=horizons,
        output_shape=(4, 4), total_frames=5, save_separate=False, make_videos=False,
    )
    for h in horizons:
        out_dir = os.path.join(out_root, horizon_dirname(h), "combined")
        assert os.path.isdir(out_dir)
        assert any(f.endswith(".png") for f in os.listdir(out_dir))


# =========================================================================== #
# 5. make_future_train_step_traced (eligibility-traced + delayed forecast)
# =========================================================================== #

def _multiscale_tpch_config(obs_dim=4):
    return GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 6, alpha=log_spaced_alphas(6, max_delay=20)),
            NodeSpec("h0", "tpch_hidden", 5, parents=("core",), alpha=log_spaced_alphas(5, max_delay=10)),
            NodeSpec("h1", "tpch_hidden", 4, parents=("h0",)),  # fast non-leaky lower layer
            NodeSpec("obs", "tpch_obs", obs_dim, parents=("h1",), clamped=True),
        ),
        trace_mode="accumulate",
    )


def test_make_future_train_step_traced_matches_traced_step_when_invalid_and_blends_exactly():
    cfg = _multiscale_tpch_config()
    m = GraphModel(cfg, key=KEY)
    B = 2
    lr = 0.05
    p_opt, a_opt = optax.sgd(lr), optax.sgd(0.1)
    st0 = p_opt.init(eqx.filter(m, eqx.is_array))

    prev = zero_states(m, batch_size=B)
    elig0 = zero_eligibility(m, batch_size=B)
    obs = {"obs": jr.normal(jr.PRNGKey(10), (B, 4))}

    # (a) All horizons invalid -> matches make_train_step_traced identically
    hist = StateHistory(m, horizons=(1, 2), batch_size=B)
    anchors_inv, valid_inv = hist.anchors()
    f_step = make_future_train_step_traced(p_opt, a_opt, n_infer_steps=4, horizons=(1, 2), pc_weight=1.0, future_weight=2.0)
    t_step = make_train_step_traced(p_opt, a_opt, n_infer_steps=4)

    m_f, _, e_f, sc_f, _, _, _, ea_f, _, _, fl = f_step(m, st0, elig0, obs, anchors_inv, valid_inv, states_prev=prev)
    m_t, _, e_t, sc_t, _, _, _, ea_t, _ = t_step(m, st0, elig0, obs, states_prev=prev)
    assert allclose(fl[1], jnp.zeros(B)) and allclose(fl[2], jnp.zeros(B))
    assert leaves_close(m_f, m_t) and leaves_close(e_f, e_t) and allclose(ea_f, ea_t)
    assert all(allclose(sc_f[k], sc_t[k]) for k in sc_t)

    # (b) Valid anchors -> exact blend of traced PC gradient + delayed forecast gradient
    prev2 = {k: jr.normal(jr.PRNGKey(20 + i), v.shape) for i, (k, v) in enumerate(prev.items())}
    a1 = {k: jr.normal(jr.PRNGKey(30 + i), v.shape) for i, (k, v) in enumerate(prev.items())}
    a2 = {k: jr.normal(jr.PRNGKey(40 + i), v.shape) for i, (k, v) in enumerate(prev.items())}
    anchors = {1: a1, 2: a2}
    valid = {1: jnp.array([True, True]), 2: jnp.array([True, False])}

    pc_w, fut_w, fw_map = 0.6, 0.5, {1: 1.0, 2: 2.0}
    f_blend = make_future_train_step_traced(
        p_opt, a_opt, n_infer_steps=4, horizons=(1, 2),
        pc_weight=pc_w, future_weight=fut_w, future_weights=fw_map,
    )
    m_got, _, e_got, *_ = f_blend(m, st0, e_f, obs, anchors, valid, states_prev=prev2)

    # Hand-computed reference
    grads_pc = []
    for b in range(B):
        sp_b = {k: prev2[k][b] for k in prev2}
        e_b = jax.tree_util.tree_map(lambda a: a[b], e_f)
        ob_b = {"obs": obs["obs"][b]}
        sc_b = m.settle_scan(a_opt, sp_b, ob_b, n_steps=4)
        e_b_next = m.update_eligibility_state(e_b, sp_b, sc_b, None, ob_b)
        grads_pc.append(m.param_grad_traced(e_b_next, sp_b, sc_b, ob_b))
    mean_g_pc = jax.tree_util.tree_map(lambda *gs: sum(gs) / B, *grads_pc)

    def ref_fut_loss(mod):
        tot = 0.0
        for b in range(B):
            y1 = rollout_forecast(mod, {k: a1[k][b] for k in a1}, None, 1)["obs"]
            tot += (fw_map[1] * fut_w) * 0.5 * jnp.sum((obs["obs"][b] - y1) ** 2)
            if bool(valid[2][b]):
                y2 = rollout_forecast(mod, {k: a2[k][b] for k in a2}, None, 2)["obs"]
                tot += (fw_map[2] * fut_w) * 0.5 * jnp.sum((obs["obs"][b] - y2) ** 2)
        return tot / B

    g_fut = eqx.filter_grad(ref_fut_loss)(m)
    comb_g = jax.tree_util.tree_map(lambda a, b: pc_w * a + b, mean_g_pc, g_fut)
    m_expected = eqx.apply_updates(m, jax.tree_util.tree_map(lambda g: -lr * g, comb_g))
    assert leaves_close(m_got, m_expected)
    assert not leaves_close(e_got, e_f)


def test_make_future_train_step_traced_reduces_forecast_loss_on_periodic_signal():
    cfg = _multiscale_tpch_config(obs_dim=3)
    m = GraphModel(cfg, key=KEY)
    p_opt, a_opt = optax.adam(1e-2), optax.sgd(0.1)
    opt_state = p_opt.init(eqx.filter(m, eqx.is_array))
    horizons = (1, 3)
    step = make_future_train_step_traced(p_opt, a_opt, n_infer_steps=6, horizons=horizons, pc_weight=1.0, future_weight=1.0)

    T = 16
    ts = jnp.linspace(0.0, 2.0 * jnp.pi, T, endpoint=False)
    frames = jnp.stack([jnp.sin(ts), jnp.cos(ts), jnp.sin(2.0 * ts)], axis=-1)

    epoch_h3_losses = []
    for _ in range(10):
        states_prev = zero_states(m, batch_size=1)
        elig_state = zero_eligibility(m, batch_size=1)
        hist = StateHistory(m, horizons, batch_size=1)
        losses_h3 = []
        for t in range(T):
            anchors, valid = hist.anchors()
            m, opt_state, elig_state, states_curr, _, _, _, _, _, _, fl = step(
                m, opt_state, elig_state, {"obs": frames[t][None]}, anchors, valid, states_prev=states_prev,
            )
            if t >= 3:
                losses_h3.append(float(fl[3][0]))
            hist.push(states_curr)
            states_prev = states_curr
        epoch_h3_losses.append(float(np.mean(losses_h3)))

    assert np.all(np.isfinite(epoch_h3_losses))
    assert epoch_h3_losses[-1] < epoch_h3_losses[0]
