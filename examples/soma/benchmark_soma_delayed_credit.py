"""Step 1 Stress Test: Delayed-Supervision & Long-Horizon Non-Markovian Credit Assignment.

Strictly online, zero-BPTT benchmarks where supervision arrives ONLY on the final
tick (so naive T=1 truncated gradients mathematically receive ZERO credit for past
bits or cues!):
  1A. End-of-Sequence Parity (L=6 and L=10):
      SOMA `exact_rtrl` vs. `fast_local` (with O(M*P*D_phase) selective phase traces!)
      vs. Real-Only SSM vs. Naive T=1 Truncated.
  1B. End-of-Sequence Mod-3 Cyclic Counter (L=6, 3-class):
      Tests learning 120-degree phase rotations from final-tick-only labels.
  1C. Delayed T-Maze Cue-Reward Binding (Distractor corridor gaps G=8 and G=16):
      Tests bridging noisy silent corridors strictly via forward eligibility traces.
  1D. Scaling & Latency Benchmark (`exact_rtrl` vs. `fast_local` across D in {4, 16, 64, 128}).
"""

from __future__ import annotations

import math
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from pc_nox.models.soma import OscillatoryDeltaSSM, OscillatoryDeltaSsmConfig


def _count_trace_floats(traces) -> int:
    leaves = jax.tree_util.tree_leaves(eqx.filter(traces, eqx.is_inexact_array))
    return int(sum(int(a.size) for a in leaves))


# --------------------------------------------------------------------------- #
# 1A. End-of-Sequence Parity (Strict Final-Tick-Only Loss, Zero BPTT)
# --------------------------------------------------------------------------- #

def run_delayed_parity(seq_len: int = 8, n_episodes: int = 800) -> dict:
    print(f"\n=== 1A. End-of-Sequence Parity (L={seq_len}, Final-Tick-Only Loss, Zero BPTT) ===")

    def _run(name: str, *, trace_mode: str, oscillatory: bool, use_traces: bool) -> float:
        cfg = OscillatoryDeltaSsmConfig(
            in_dim=3,
            out_dim=2,
            num_modes=4,
            state_channels=4,
            use_delta_rule=False,
            use_trapezoidal=False,
            use_residual_skip=False,
            max_omega=2.0 * math.pi if oscillatory else 0.0,
            init_max_freq=math.pi / 2.0 if oscillatory else 0.0,
            min_damping=1e-3,
            max_horizon=32.0,
            phase_lr_scale=1.0,
            trace_mode=trace_mode,
            trace_selective_phase=True,
        )
        ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(42))
        if not oscillatory:
            ssm = eqx.tree_at(
                lambda m: (m.rec.theta_base, m.rec.w_theta, m.rec.b_theta),
                ssm,
                (jnp.zeros_like(ssm.rec.theta_base), jnp.zeros_like(ssm.rec.w_theta), jnp.zeros_like(ssm.rec.b_theta)),
            )
        opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(1e-2))
        opt_st = opt.init(eqx.filter(ssm, eqx.is_inexact_array))
        zero_loss = lambda y: jnp.asarray(0.0, dtype=jnp.float32)

        @jax.jit
        def _train(model, ost, bits_all):
            bos = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)

            def _ep(carry, bits_ep):
                m, o = carry
                st = m.init_state()
                tr = m.init_traces()
                out_b, tr, _, _ = m.step_with_traced_grad(st, tr, bos, zero_loss, apply_phase_lr_scale=False)
                st = out_b.state

                # First L-1 bits: ZERO loss (traces accumulate silently forward in time!)
                def _silent_tick(c_s, bit):
                    s_c, t_c = c_s
                    u = jax.nn.one_hot(bit, 3, dtype=jnp.float32)
                    if use_traces:
                        out, t_n, _, _ = m.step_with_traced_grad(s_c, t_c, u, zero_loss, apply_phase_lr_scale=False)
                    else:
                        out = m.step(s_c, u)
                        t_n = t_c
                    return (out.state, t_n), None

                (st, tr), _ = jax.lax.scan(_silent_tick, (st, tr), bits_ep[:-1])

                # Final bit ONLY receives the parity label!
                target = jnp.sum(bits_ep) % 2
                u_last = jax.nn.one_hot(bits_ep[-1], 3, dtype=jnp.float32)
                ce_fn = lambda logits: -jax.nn.log_softmax(logits)[target]

                if use_traces:
                    out_f, _, _, grads = m.step_with_traced_grad(st, tr, u_last, ce_fn, apply_phase_lr_scale=False)
                else:
                    def _t1_loss(mod):
                        o_f = mod.step(jax.lax.stop_gradient(st), u_last)
                        return ce_fn(o_f.y), o_f

                    (_, out_f), grads = eqx.filter_value_and_grad(_t1_loss, has_aux=True)(m)

                if not oscillatory:
                    grads = eqx.tree_at(
                        lambda g: (g.rec.theta_base, g.rec.w_theta, g.rec.b_theta),
                        grads,
                        (jnp.zeros_like(m.rec.theta_base), jnp.zeros_like(m.rec.w_theta), jnp.zeros_like(m.rec.b_theta)),
                    )
                upd, o_n = opt.update(grads, o, eqx.filter(m, eqx.is_inexact_array))
                m_n = eqx.apply_updates(m, upd)
                correct = (jnp.argmax(out_f.y) == target).astype(jnp.float32)
                return (m_n, o_n), correct

            _, accs = jax.lax.scan(_ep, (model, ost), bits_all)
            return accs

        bits = jr.bernoulli(jr.PRNGKey(100 + seq_len), 0.5, shape=(n_episodes, seq_len)).astype(jnp.int32)
        accs = _train(ssm, opt_st, bits)
        final_acc = float(jnp.mean(accs[-100:]))
        print(f"  {name:46s} | Last-100-ep acc = {final_acc * 100:5.1f}%")
        return final_acc

    r_exact = _run("SOMA Oscillatory (exact_rtrl)", trace_mode="exact_rtrl", oscillatory=True, use_traces=True)
    r_fast = _run("SOMA Oscillatory (fast_local + phase trace)", trace_mode="fast_local", oscillatory=True, use_traces=True)
    r_real = _run("Real-Only Non-Oscillatory (exact_rtrl)", trace_mode="exact_rtrl", oscillatory=False, use_traces=True)
    r_trunc = _run("Oscillatory (naive T=1 truncated, no traces)", trace_mode="fast_local", oscillatory=True, use_traces=False)
    return {"exact_rtrl": r_exact, "fast_local": r_fast, "real_only": r_real, "trunc_t1": r_trunc}


# --------------------------------------------------------------------------- #
# 1B. End-of-Sequence Mod-3 Cyclic Counter (L=6, 3-Class, Zero BPTT)
# --------------------------------------------------------------------------- #

def run_delayed_mod3(seq_len: int = 6, n_episodes: int = 1200) -> dict:
    print(f"\n=== 1B. End-of-Sequence Mod-3 Counter (L={seq_len}, 3-Class Final-Tick-Only, Zero BPTT) ===")

    def _run(name: str, *, trace_mode: str, oscillatory: bool, use_traces: bool) -> float:
        cfg = OscillatoryDeltaSsmConfig(
            in_dim=3,
            out_dim=3,
            num_modes=6,
            state_channels=4,
            use_delta_rule=False,
            use_trapezoidal=False,
            use_residual_skip=False,
            max_omega=2.0 * math.pi if oscillatory else 0.0,
            init_max_freq=math.pi / 2.0 if oscillatory else 0.0,
            min_damping=1e-3,
            max_horizon=32.0,
            phase_lr_scale=1.0,
            trace_mode=trace_mode,
            trace_selective_phase=True,
        )
        ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(7))
        if not oscillatory:
            ssm = eqx.tree_at(
                lambda m: (m.rec.theta_base, m.rec.w_theta, m.rec.b_theta),
                ssm,
                (jnp.zeros_like(ssm.rec.theta_base), jnp.zeros_like(ssm.rec.w_theta), jnp.zeros_like(ssm.rec.b_theta)),
            )
        opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(8e-3))
        opt_st = opt.init(eqx.filter(ssm, eqx.is_inexact_array))
        zero_loss = lambda y: jnp.asarray(0.0, dtype=jnp.float32)

        @jax.jit
        def _train(model, ost, bits_all):
            bos = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)

            def _ep(carry, bits_ep):
                m, o = carry
                st = m.init_state()
                tr = m.init_traces()
                out_b, tr, _, _ = m.step_with_traced_grad(st, tr, bos, zero_loss, apply_phase_lr_scale=False)
                st = out_b.state

                def _silent(c_s, bit):
                    s_c, t_c = c_s
                    u = jax.nn.one_hot(bit, 3, dtype=jnp.float32)
                    if use_traces:
                        out, t_n, _, _ = m.step_with_traced_grad(s_c, t_c, u, zero_loss, apply_phase_lr_scale=False)
                    else:
                        out = m.step(s_c, u)
                        t_n = t_c
                    return (out.state, t_n), None

                (st, tr), _ = jax.lax.scan(_silent, (st, tr), bits_ep[:-1])
                target = jnp.sum(bits_ep) % 3
                u_last = jax.nn.one_hot(bits_ep[-1], 3, dtype=jnp.float32)
                ce_fn = lambda logits: -jax.nn.log_softmax(logits)[target]

                if use_traces:
                    out_f, _, _, grads = m.step_with_traced_grad(st, tr, u_last, ce_fn, apply_phase_lr_scale=False)
                else:
                    def _t1_loss(mod):
                        o_f = mod.step(jax.lax.stop_gradient(st), u_last)
                        return ce_fn(o_f.y), o_f

                    (_, out_f), grads = eqx.filter_value_and_grad(_t1_loss, has_aux=True)(m)

                if not oscillatory:
                    grads = eqx.tree_at(
                        lambda g: (g.rec.theta_base, g.rec.w_theta, g.rec.b_theta),
                        grads,
                        (jnp.zeros_like(m.rec.theta_base), jnp.zeros_like(m.rec.w_theta), jnp.zeros_like(m.rec.b_theta)),
                    )
                upd, o_n = opt.update(grads, o, eqx.filter(m, eqx.is_inexact_array))
                m_n = eqx.apply_updates(m, upd)
                correct = (jnp.argmax(out_f.y) == target).astype(jnp.float32)
                return (m_n, o_n), correct

            _, accs = jax.lax.scan(_ep, (model, ost), bits_all)
            return accs

        bits = jr.bernoulli(jr.PRNGKey(202), 0.5, shape=(n_episodes, seq_len)).astype(jnp.int32)
        accs = _train(ssm, opt_st, bits)
        final_acc = float(jnp.mean(accs[-100:]))
        print(f"  {name:46s} | Last-100-ep acc = {final_acc * 100:5.1f}% (chance 33.3%)")
        return final_acc

    r_exact = _run("SOMA Oscillatory (exact_rtrl)", trace_mode="exact_rtrl", oscillatory=True, use_traces=True)
    r_fast = _run("SOMA Oscillatory (fast_local + phase trace)", trace_mode="fast_local", oscillatory=True, use_traces=True)
    r_real = _run("Real-Only Non-Oscillatory (exact_rtrl)", trace_mode="exact_rtrl", oscillatory=False, use_traces=True)
    r_trunc = _run("Oscillatory (naive T=1 truncated, no traces)", trace_mode="fast_local", oscillatory=True, use_traces=False)
    return {"exact_rtrl": r_exact, "fast_local": r_fast, "real_only": r_real, "trunc_t1": r_trunc}


# --------------------------------------------------------------------------- #
# 1C. Delayed T-Maze Cue-Reward Binding (Corridor Gaps G=8 and G=16)
# --------------------------------------------------------------------------- #

def run_delayed_tmaze(gap: int = 12, n_episodes: int = 400) -> dict:
    print(f"\n=== 1C. Delayed T-Maze Cue-Reward Binding (Corridor Gap G={gap}, Zero BPTT) ===")

    def _run(name: str, *, trace_mode: str, use_traces: bool) -> float:
        cfg = OscillatoryDeltaSsmConfig(
            in_dim=4,  # [cue_L, cue_R, corridor, junction]
            out_dim=2,
            num_modes=6,
            state_channels=6,
            use_delta_rule=True,
            use_trapezoidal=True,
            use_residual_skip=False,
            min_damping=1e-3,
            max_horizon=float(max(32, 3 * gap)),
            phase_lr_scale=0.5,
            trace_mode=trace_mode,
            trace_selective_phase=True,
        )
        ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(19))
        opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(1e-2))
        opt_st = opt.init(eqx.filter(ssm, eqx.is_inexact_array))
        zero_loss = lambda y: jnp.asarray(0.0, dtype=jnp.float32)

        @jax.jit
        def _train(model, ost, cues, noises):
            def _ep(carry, inp):
                m, o = carry
                cue, noise_seq = inp
                st = m.init_state()
                tr = m.init_traces()

                # Tick 0: Cue arrives (left=[1,0,0,0] or right=[0,1,0,0])
                u_cue = jax.nn.one_hot(cue, 4, dtype=jnp.float32)
                if use_traces:
                    out0, tr, _, _ = m.step_with_traced_grad(st, tr, u_cue, zero_loss)
                    st = out0.state
                else:
                    st = m.step(st, u_cue).state

                # Ticks 1..G: Noisy distractor corridor (zero loss!)
                def _corridor(c_s, n_vec):
                    s_c, t_c = c_s
                    u_c = jnp.array([0.0, 0.0, 1.0, 0.0], dtype=jnp.float32) + 0.15 * n_vec
                    if use_traces:
                        out, t_n, _, _ = m.step_with_traced_grad(s_c, t_c, u_c, zero_loss)
                    else:
                        out = m.step(s_c, u_c)
                        t_n = t_c
                    return (out.state, t_n), None

                (st, tr), _ = jax.lax.scan(_corridor, (st, tr), noise_seq)

                # Tick G+1: Junction query -> must recall cue from G+1 steps ago!
                u_q = jnp.array([0.0, 0.0, 0.0, 1.0], dtype=jnp.float32)
                ce_fn = lambda logits: -jax.nn.log_softmax(logits)[cue]

                if use_traces:
                    out_f, _, _, grads = m.step_with_traced_grad(st, tr, u_q, ce_fn)
                else:
                    def _t1_loss(mod):
                        o_f = mod.step(jax.lax.stop_gradient(st), u_q)
                        return ce_fn(o_f.y), o_f

                    (_, out_f), grads = eqx.filter_value_and_grad(_t1_loss, has_aux=True)(m)

                upd, o_n = opt.update(grads, o, eqx.filter(m, eqx.is_inexact_array))
                m_n = eqx.apply_updates(m, upd)
                correct = (jnp.argmax(out_f.y) == cue).astype(jnp.float32)
                return (m_n, o_n), correct

            _, accs = jax.lax.scan(_ep, (model, ost), (cues, noises))
            return accs

        cues = jr.bernoulli(jr.PRNGKey(50), 0.5, shape=(n_episodes,)).astype(jnp.int32)
        noises = jr.normal(jr.PRNGKey(51), (n_episodes, gap, 4))
        accs = _train(ssm, opt_st, cues, noises)
        final_acc = float(jnp.mean(accs[-80:]))
        print(f"  {name:46s} | Last-80-ep acc = {final_acc * 100:5.1f}%")
        return final_acc

    r_exact = _run("SOMA (exact_rtrl)", trace_mode="exact_rtrl", use_traces=True)
    r_fast = _run("SOMA (fast_local, O(M*(P+D)))", trace_mode="fast_local", use_traces=True)
    r_trunc = _run("Naive T=1 truncated (no traces)", trace_mode="fast_local", use_traces=False)
    return {"exact_rtrl": r_exact, "fast_local": r_fast, "trunc_t1": r_trunc}


# --------------------------------------------------------------------------- #
# 1D. Scaling Benchmark: Memory & Tick Latency (exact_rtrl vs fast_local)
# --------------------------------------------------------------------------- #

def run_scaling_profile() -> None:
    print("\n=== 1D. Scaling Profile: Trace Memory & Per-Tick GPU Latency ===")
    configs = [
        ("Micro ANU (D=4, M=4, P=4)", 4, 4, 4, 2, "exact_rtrl"),
        ("Micro ANU (D=4, M=4, P=4)", 4, 4, 4, 2, "fast_local"),
        ("Small Latent (D=16, M=8, P=12)", 16, 8, 12, 4, "exact_rtrl"),
        ("Small Latent (D=16, M=8, P=12)", 16, 8, 12, 4, "fast_local"),
        ("Macro Latent (D=64, M=16, P=32)", 64, 16, 32, 4, "fast_local"),
        ("Wide Latent (D=128, M=24, P=48)", 128, 24, 48, 4, "fast_local"),
    ]
    for label, d_in, m_dim, p_dim, ph_dim, tmode in configs:
        cfg = OscillatoryDeltaSsmConfig(
            in_dim=d_in, out_dim=d_in, num_modes=m_dim, state_channels=p_dim,
            phase_dim=ph_dim, trace_mode=tmode, trace_selective_phase=True,
        )
        ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(0))
        st = ssm.init_state()
        tr = ssm.init_traces()
        n_floats = _count_trace_floats(tr)
        us = jr.normal(jr.PRNGKey(1), (100, d_in))
        ps = jr.normal(jr.PRNGKey(2), (100, ph_dim))

        @jax.jit
        def _scan_100(s0, tr0):
            def _body(c, xs):
                sc, tc = c
                u, ph = xs
                out, tn, lv, _ = ssm.step_with_traced_grad(
                    sc, tc, u, lambda y: 0.5 * jnp.sum(y * y), phase_ctrl=ph
                )
                return (out.state, tn), lv

            return jax.lax.scan(_body, (s0, tr0), (us, ps))

        # Warmup JIT compile
        res = _scan_100(st, tr)
        jax.block_until_ready(res[1])
        t0 = time.perf_counter()
        res = _scan_100(st, tr)
        jax.block_until_ready(res[1])
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
        print(f"  {label:32s} | {tmode:10s} | trace={n_floats:9,d} floats ({n_floats*4/1024:7.1f} KB) | {dt_ms:6.3f} ms/tick")


if __name__ == "__main__":
    print(f"Running Step 1 Delayed-Credit Benchmarks on {jax.devices()}")
    run_delayed_parity(seq_len=6, n_episodes=700)
    run_delayed_mod3(seq_len=6, n_episodes=1200)
    run_delayed_tmaze(gap=16, n_episodes=400)
    run_scaling_profile()
