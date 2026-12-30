"""Fundamental 5-Benchmark Verification Suite for SOMA (`pc_nox.models.soma`).

Tests the five core capabilities required for resilient, generalisable online
(B=1, T=1) lifelong learning and Active Inference agency—with honest ablations:
  1. Online B=1, T=1 Cyclic State Tracking (Running Parity with <BOS>, zero BPTT):
     Complex-Oscillatory exact-RTRL vs. Real-Only SSM vs. T=1 Truncated.
  2. Non-Stationary Key-Value Fact Flip (true unnormalized value recovery):
     Complex Delta-Rule Selective Erasure vs. Pure Additive SSM.
  3. Volatility (Regime Shift) vs. Noisy-TV Sensor Corruption:
     Robust Closed-Form gHGF Meta-Filter separation (+ pyHGF adapter check).
  4. Lifelong Continual Retention (Conflicting same-subspace Task A -> Task B -> Task A):
     Full SOMA (Fisher Slow-EMA + Functional Anchor + Coverage Snippet Replay)
     vs. Unanchored Online Adam.
  5. Online Active Inference (Dark Room + Noisy TV + Goal Room):
     Noisy-TV-Safe Latent BALD/EFE + CRN Planning + Habit Distillation.
"""

from __future__ import annotations

import math
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from pc_nox.models.soma import (
    GhgfConfig,
    OscillatoryDeltaSSM,
    OscillatoryDeltaSsmConfig,
    SomaConfig,
    SomaDiscreteHabit,
    SomaEfeWeights,
    SomaModel,
    distill_efe_to_habit,
    init_ghgf_state,
    init_soma_runtime,
    plan_soma_discrete_efe,
    reset_soma_episode,
    soma_online_step,
    step_ghgf,
)


# --------------------------------------------------------------------------- #
# Benchmark 1: Online B=1, T=1 Cyclic State Tracking (Parity with <BOS>, Zero BPTT)
# --------------------------------------------------------------------------- #

def run_benchmark_1_parity() -> dict:
    print("\n=== Benchmark 1: Online B=1, T=1 Running Parity with <BOS> (Zero BPTT) ===")
    seq_len = 8
    n_episodes = 500

    def _train_variant(name: str, *, oscillatory: bool, use_traces: bool) -> float:
        cfg = OscillatoryDeltaSsmConfig(
            in_dim=3,  # [bit=0, bit=1, <BOS>]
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
            trace_mode="exact_rtrl",
        )
        ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(42))
        if not oscillatory:
            ssm = eqx.tree_at(
                lambda m: (m.rec.theta_base, m.rec.w_theta, m.rec.b_theta),
                ssm,
                (jnp.zeros_like(ssm.rec.theta_base), jnp.zeros_like(ssm.rec.w_theta), jnp.zeros_like(ssm.rec.b_theta)),
            )
        opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(8e-3))
        opt_st = opt.init(eqx.filter(ssm, eqx.is_inexact_array))

        @jax.jit
        def _run_all(model, o_st, bits_all):
            bos_vec = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)

            def _ep_body(carry, bits_ep):
                m, ost = carry
                st0 = m.init_state()
                tr0 = m.init_traces()
                # Feed <BOS> token to initialize parity phase reference cleanly (zero loss on <BOS>)
                out_bos, tr0, _, _ = m.step_with_traced_grad(
                    st0, tr0, bos_vec, lambda y: jnp.asarray(0.0, dtype=jnp.float32), apply_phase_lr_scale=False
                )
                st0 = out_bos.state
                par0 = jnp.asarray(0, dtype=jnp.int32)
                zero_g = jax.tree_util.tree_map(
                    lambda a: jnp.zeros_like(a) if eqx.is_inexact_array(a) else a, m
                )

                # Accumulate strictly online local RTRL gradients across the 8-bit episode
                # (zero BPTT — gradients come purely from forward eligibility traces!)
                # so mid-episode W_theta mutations never corrupt live phase coherence.
                def _tick(c_t, bit):
                    s_c, t_c, par_c, g_acc = c_t
                    par_n = (par_c + bit) % 2
                    u = jax.nn.one_hot(bit, 3, dtype=jnp.float32)

                    def _ce_loss(logits):
                        return -jax.nn.log_softmax(logits)[par_n]

                    if use_traces:
                        out, t_n, _, grads = m.step_with_traced_grad(
                            s_c, t_c, u, _ce_loss, apply_phase_lr_scale=False
                        )
                    else:
                        def _t1_loss(mod):
                            o_t = mod.step(jax.lax.stop_gradient(s_c), u)
                            return _ce_loss(o_t.y), o_t

                        (_, out), grads = eqx.filter_value_and_grad(_t1_loss, has_aux=True)(m)
                        t_n = t_c

                    g_acc_n = jax.tree_util.tree_map(
                        lambda a, b: (a + b) if eqx.is_inexact_array(a) else a, g_acc, grads
                    )
                    acc = (jnp.argmax(out.y) == par_n).astype(jnp.float32)
                    return (out.state, t_n, par_n, g_acc_n), acc

                (_, _, _, g_ep), accs = jax.lax.scan(_tick, (st0, tr0, par0, zero_g), bits_ep)
                g_ep = jax.tree_util.tree_map(
                    lambda a: (a / float(seq_len)) if eqx.is_inexact_array(a) else a, g_ep
                )
                if not oscillatory:
                    g_ep = eqx.tree_at(
                        lambda g: (g.rec.theta_base, g.rec.w_theta, g.rec.b_theta),
                        g_ep,
                        (jnp.zeros_like(m.rec.theta_base), jnp.zeros_like(m.rec.w_theta), jnp.zeros_like(m.rec.b_theta)),
                    )
                upd, o_n = opt.update(g_ep, ost, eqx.filter(m, eqx.is_inexact_array))
                m_n = eqx.apply_updates(m, upd)
                return (m_n, o_n), jnp.mean(accs)

            _, ep_accs = jax.lax.scan(_ep_body, (model, o_st), bits_all)
            return ep_accs

        bits = jr.bernoulli(jr.PRNGKey(0), 0.5, shape=(n_episodes, seq_len)).astype(jnp.int32)
        ep_accs = _run_all(ssm, opt_st, bits)
        final_acc = float(jnp.mean(ep_accs[-50:]))
        print(f"  {name:44s} | Last-50-ep accuracy = {final_acc * 100:5.1f}%")
        return final_acc

    acc_osc = _train_variant("SOMA OscillatoryDeltaSSM (exact_rtrl)", oscillatory=True, use_traces=True)
    acc_real = _train_variant("Real-Only Non-Oscillatory SSM (exact_rtrl)", oscillatory=False, use_traces=True)
    acc_trunc = _train_variant("Oscillatory SSM (naive T=1 truncated)", oscillatory=True, use_traces=False)
    return {"osc_rtrl": acc_osc, "real_rtrl": acc_real, "trunc_t1": acc_trunc}


# --------------------------------------------------------------------------- #
# Benchmark 2: Non-Stationary Key-Value Fact Flip (Unnormalized Value Recovery!)
# --------------------------------------------------------------------------- #

def run_benchmark_2_fact_flip() -> dict:
    print("\n=== Benchmark 2: Non-Stationary Key-Value Fact Flip (Unnormalized Recovery) ===")
    d = 4
    keys_orth = jnp.eye(d, dtype=jnp.float32)
    vals_init = jnp.eye(d, dtype=jnp.float32)
    val_flipped_0 = jnp.array([-1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

    def _eval_mode(use_delta: bool) -> dict:
        cfg = OscillatoryDeltaSsmConfig(
            in_dim=2 * d,
            out_dim=d,
            num_modes=d,
            state_channels=d,
            use_delta_rule=use_delta,
            use_trapezoidal=False,
            use_residual_skip=False,
            min_damping=1e-4,
            max_omega=0.0,
            init_max_freq=0.0,
            delta_max=1.0,
            init_delta_bias=8.0,
        )
        ssm = OscillatoryDeltaSSM(cfg, key=jr.PRNGKey(0))
        zero_dd = jnp.zeros((d, d), dtype=jnp.float32)
        eye_d = jnp.eye(d, dtype=jnp.float32)
        # Unit-ball projection scales norm 10 -> 10/sqrt(101) ~ 0.995; multiply x by 1/0.995 for exact unit write
        w_k_re = jnp.concatenate([eye_d * 20.0, zero_dd], axis=1)
        w_x = jnp.concatenate([zero_dd, eye_d], axis=1)
        ssm = eqx.tree_at(
            lambda m: (
                m.rec.w_k_re, m.rec.w_k_im, m.rec.b_k_re, m.rec.b_k_im,
                m.rec.w_x, m.rec.b_x, m.rec.a_base, m.rec.w_a,
                m.rec.theta_base, m.rec.w_theta, m.rec.b_theta,
            ),
            ssm,
            (
                w_k_re, jnp.zeros_like(w_k_re), jnp.zeros((d, 1)), jnp.zeros((d, 1)),
                w_x, jnp.zeros((d,)), jnp.full((d,), -10.0), jnp.zeros((d, 2 * d)),
                jnp.zeros((d,)), jnp.zeros((d, 2 * d)), jnp.zeros((d,)),
            ),
        )
        if use_delta:
            ssm = eqx.tree_at(lambda m: m.rec.w_eta, ssm, jnp.zeros((2 * d,)))

        # Phase 1: Write all 4 key -> +val bindings
        st = ssm.init_state()
        for i in range(d):
            st = ssm.step(st, jnp.concatenate([keys_orth[i], vals_init[i]])).state

        # Phase 2: Fact Flip! Overwrite ONLY key 0 -> -val_0
        st = ssm.step(st, jnp.concatenate([keys_orth[0], val_flipped_0])).state

        # Unnormalized retrieval: k_i^T H_re should equal exact target value!
        rec_0 = jnp.matmul(keys_orth[0], st.h_re)
        mse_flipped = float(jnp.mean((rec_0 - val_flipped_0) ** 2))
        mag_flipped = float(jnp.dot(rec_0, val_flipped_0))
        mse_preserved = float(
            jnp.mean(jnp.array([jnp.mean((jnp.matmul(keys_orth[i], st.h_re) - vals_init[i]) ** 2) for i in range(1, d)]))
        )
        label = "Complex Delta-Rule Erasure" if use_delta else "Pure Additive SSM (no erasure)"
        print(
            f"  {label:35s} | Flipped key0 proj={mag_flipped:+.3f} (MSE={mse_flipped:.4f}) | "
            f"Untouched keys1-3 MSE={mse_preserved:.4f}"
        )
        return {"proj": mag_flipped, "mse_flipped": mse_flipped, "mse_preserved": mse_preserved}

    r_delta = _eval_mode(True)
    r_add = _eval_mode(False)
    return {"delta_rule": r_delta, "additive": r_add}


# --------------------------------------------------------------------------- #
# Benchmark 3: gHGF Volatility vs. Noisy-TV Sensor Corruption
# --------------------------------------------------------------------------- #

def run_benchmark_3_ghgf() -> dict:
    print("\n=== Benchmark 3: gHGF Volatility (Regime Shift) vs. Noisy-TV Separation ===")
    cfg = GhgfConfig(num_channels=4, use_global_volatility=True)
    st = init_ghgf_state(cfg)

    phases = [
        ("Calm 1", 0.05 * jr.normal(jr.PRNGKey(1), (60, 4))),
        ("Regime Shift", jnp.concatenate([jnp.full((15, 4), 2.5), jnp.full((15, 4), -2.5), jnp.full((15, 4), 2.5), jnp.full((15, 4), -2.5)], axis=0)),
        ("Calm 2", 0.05 * jr.normal(jr.PRNGKey(2), (60, 4))),
        ("Noisy-TV Burst", 2.5 * jr.normal(jr.PRNGKey(3), (60, 4))),
    ]
    summary = {}
    for name, seq in phases:
        st, outs = jax.lax.scan(lambda s, u: (step_ghgf(s, u, cfg).state, step_ghgf(s, u, cfg)), st, seq)
        mv = float(jnp.mean(outs.state.mu_v[-30:]))
        mn = float(jnp.mean(outs.state.mu_n[-30:]))
        pg = float(jnp.mean(outs.plasticity_gain[-30:]))
        kg = float(jnp.mean(outs.kalman_gain[-30:]))
        ar = float(jnp.mean(outs.anchor_relax[-30:]))
        summary[name] = {"mu_v": mv, "mu_n": mn, "plasticity": pg, "kalman": kg, "anchor_relax": ar}
        print(
            f"  {name:15s} | mu_v={mv:+.2f} | mu_n={mn:+.2f} | "
            f"plasticity={pg:.2f} | kalman_K={kg:.2f} | anchor_relax={ar:.2f}"
        )
    return summary


# --------------------------------------------------------------------------- #
# Benchmark 4: Hard Lifelong Continual Retention (Conflicting Same-Subspace A -> B -> A)
# --------------------------------------------------------------------------- #

def run_benchmark_4_continual() -> dict:
    print("\n=== Benchmark 4: Conflicting Same-Subspace Continual Retention (A -> 800B -> A) ===")
    # State x in R^4 + 2-dim task context one-hot => obs_dim = 6.
    # Task A and Task B drive the EXACT SAME 4 state coordinates with OPPOSITE dynamics!
    d_state, a_dim = 4, 2
    d_obs = d_state + 2

    def _rot_mat(angle: float) -> jnp.ndarray:
        c, s = math.cos(angle), math.sin(angle)
        return jnp.array([
            [c, -s, 0.0, 0.0],
            [s,  c, 0.0, 0.0],
            [0.0, 0.0, c,  s],
            [0.0, 0.0, -s, c],
        ], dtype=jnp.float32)

    rot_a = 0.92 * _rot_mat(+0.65)
    rot_b = 0.92 * _rot_mat(-0.85)
    act_a = jnp.array([[0.45, -0.25, 0.35, 0.15], [-0.45, 0.25, -0.35, -0.15]], dtype=jnp.float32)
    act_b = jnp.array([[-0.50, 0.35, -0.20, 0.45], [0.50, -0.35, 0.20, -0.45]], dtype=jnp.float32)

    def _gen_regime(rot, act_eff, ctx_idx: int, n_steps: int, key):
        k_a, k_x = jr.split(key)
        acts = jr.bernoulli(k_a, 0.5, shape=(n_steps,)).astype(jnp.int32)
        act_oh = jax.nn.one_hot(acts, a_dim, dtype=jnp.float32)
        ctx = jax.nn.one_hot(ctx_idx, 2, dtype=jnp.float32)
        x0 = 0.4 * jr.normal(k_x, (d_state,))

        def _step_env(x, u):
            drive = u @ act_eff
            x_n = jnp.tanh(rot @ x + drive)
            return x_n, jnp.concatenate([x_n, ctx], axis=0)

        _, obs_seq = jax.lax.scan(_step_env, x0, act_oh)
        return obs_seq, act_oh

    obs_a_tr, act_a_tr = _gen_regime(rot_a, act_a, 0, 300, jr.PRNGKey(10))
    obs_b_tr, act_b_tr = _gen_regime(rot_b, act_b, 1, 800, jr.PRNGKey(20))
    obs_a_ev, act_a_ev = _gen_regime(rot_a, act_a, 0, 80, jr.PRNGKey(30))
    obs_b_ev, act_b_ev = _gen_regime(rot_b, act_b, 1, 80, jr.PRNGKey(40))

    def _run_continual(name: str, *, full_soma: bool) -> dict:
        cfg = SomaConfig(
            obs_dim=d_obs,
            action_dim=a_dim,
            num_modes=8,
            state_channels=12,
            n_ensemble=3,
            head_hidden_dim=32,
            use_ghgf_gating=full_soma,
            ema_decay=0.997,
            anchor_strength=0.10 if full_soma else 0.0,
            regen_strength=1e-4 if full_soma else 0.0,
            functional_anchor_weight=0.20 if full_soma else 0.0,
            replay_capacity=128,
            snippet_len=4,
            replay_every=4 if full_soma else 0,
            replay_batch_size=4,
            replay_lr_scale=0.8,
        )
        model = SomaModel(cfg, key=jr.PRNGKey(0))
        optim = optax.adamw(5e-3, weight_decay=1e-4)
        rt = init_soma_runtime(model, optim)

        @jax.jit
        def _train_stream(m, r, xs, us, keys):
            def _body(carry, inp):
                mc, rc = carry
                x_t, u_prev, k_t = inp
                mn, rn, _ = soma_online_step(mc, rc, x_t, optim, action_prev=u_prev, key=k_t)
                return (mn, rn), None

            (mf, rf), _ = jax.lax.scan(_body, (m, r), (xs, us, keys))
            return mf, rf

        @jax.jit
        def _eval_mse(m, xs, us):
            st0 = m.ssm.init_state()

            def _body(st, inp):
                x_prev, u_prev, x_curr = inp
                st_n, _, z_e, _, _, _ = m.step_dynamics(st, m.encode(x_prev), u_prev)
                # Score MSE on the 4 physical state dims!
                mse = jnp.mean((jnp.mean(z_e, axis=0)[:d_state] - x_curr[:d_state]) ** 2)
                return st_n, mse

            _, mses = jax.lax.scan(_body, st0, (xs[:-1], us[:-1], xs[1:]))
            return jnp.mean(mses[5:])

        u_a_shift = jnp.concatenate([jnp.zeros((1, a_dim)), act_a_tr[:-1]], axis=0)
        u_b_shift = jnp.concatenate([jnp.zeros((1, a_dim)), act_b_tr[:-1]], axis=0)

        model, rt = _train_stream(model, rt, obs_a_tr, u_a_shift, jr.split(jr.PRNGKey(101), 300))
        mse_a_before = float(_eval_mse(model, obs_a_ev, act_a_ev))

        rt = reset_soma_episode(model, rt)
        model, rt = _train_stream(model, rt, obs_b_tr, u_b_shift, jr.split(jr.PRNGKey(202), 800))
        mse_a_after = float(_eval_mse(model, obs_a_ev, act_a_ev))
        mse_b_after = float(_eval_mse(model, obs_b_ev, act_b_ev))
        forget_ratio = mse_a_after / max(mse_a_before, 1e-6)
        print(
            f"  {name:35s} | TaskA(pre)={mse_a_before:.4f} -> TaskA(post-800B)={mse_a_after:.4f} "
            f"({forget_ratio:.2f}x) | TaskB={mse_b_after:.4f}"
        )
        return {
            "a_pre": mse_a_before,
            "a_post": mse_a_after,
            "b_post": mse_b_after,
            "forget_ratio": forget_ratio,
        }

    res_full = _run_continual("Full SOMA (Anchor+Func+SnippetCLS)", full_soma=True)
    res_base = _run_continual("Ablation (Unanchored Online Adam)", full_soma=False)
    return {"full_soma": res_full, "unanchored": res_base}


# --------------------------------------------------------------------------- #
# Benchmark 5: Online Active Inference (Dark Room + Noisy TV + Goal Room)
# --------------------------------------------------------------------------- #

def run_benchmark_5_active_inference() -> dict:
    print("\n=== Benchmark 5: Online Active Inference (Dark Room + Noisy TV + Goal Room) ===")
    d_obs, n_act, d_int = 4, 3, 1
    goal_pref = jnp.array([1.0], dtype=jnp.float32)

    def _env_step(action: int, key):
        if action == 0:
            obs = jnp.array([0.0, 0.0, 0.0, 0.0]) + 0.02 * jr.normal(key, (d_obs,))
            intero = jnp.array([0.0])
        elif action == 1:
            obs = 1.5 * jr.normal(key, (d_obs,))
            intero = jnp.array([0.0])
        else:
            obs = jnp.array([1.0, 1.0, 0.0, 0.0]) + 0.02 * jr.normal(key, (d_obs,))
            intero = jnp.array([1.0])
        return obs, intero

    def _run_agent(name: str, *, epistemic_w: float, ambig_w: float) -> dict:
        cfg = SomaConfig(
            obs_dim=d_obs,
            action_dim=n_act,
            intero_dim=d_int,
            num_modes=4,
            state_channels=8,
            n_ensemble=4,
            head_hidden_dim=24,
            replay_every=0,
            use_ghgf_gating=False,
            anchor_strength=0.0,
        )
        model = SomaModel(cfg, key=jr.PRNGKey(7))
        optim = optax.adam(8e-3)
        rt = init_soma_runtime(model, optim)
        habit = SomaDiscreteHabit(in_dim=d_obs, num_actions=n_act, hidden_dim=16, key=jr.PRNGKey(9))
        h_opt = optax.adam(1e-2)
        h_ost = h_opt.init(eqx.filter(habit, eqx.is_inexact_array))

        step_jit = jax.jit(
            lambda m, r, o, a, i, k: soma_online_step(
                m, r, o, optim, action_prev=a, intero_t=i, key=k
            )
        )
        plan_jit = jax.jit(
            lambda m, st, z, k: plan_soma_discrete_efe(
                m, st, z,
                num_actions=n_act, horizon=2, beta=6.0,
                intero_preference=goal_pref, intero_pref_precision=4.0,
                weights=SomaEfeWeights(risk=1.0, ambiguity=ambig_w, epistemic_ig=epistemic_w),
                key=k,
            )
        )

        # Pre-seed agent inside Dark Room (15 ticks) + slight exposure to Noisy TV (5 ticks)
        obs, intero = _env_step(0, jr.PRNGKey(0))
        model, rt, _ = step_jit(model, rt, obs, jnp.zeros((n_act,)), intero, jr.PRNGKey(1))
        for t in range(15):
            obs, intero = _env_step(0, jr.PRNGKey(10 + t))
            model, rt, _ = step_jit(model, rt, obs, jax.nn.one_hot(0, n_act), intero, jr.PRNGKey(100 + t))

        counts = [0, 0, 0]
        late_counts = [0, 0, 0]
        for t in range(80):
            plan = plan_jit(model, rt.ssm_state, rt.prev_z, jr.PRNGKey(500 + t))
            act = int(plan.best_action)
            counts[act] += 1
            if t >= 40:
                late_counts[act] += 1
            habit, h_ost, _ = distill_efe_to_habit(habit, h_ost, h_opt, rt.prev_z, plan.action_probs)
            obs, intero = _env_step(act, jr.PRNGKey(1000 + t))
            model, rt, _ = step_jit(model, rt, obs, jax.nn.one_hot(act, n_act), intero, jr.PRNGKey(2000 + t))

        habit_top = int(jnp.argmax(habit.logits(rt.prev_z)))
        print(
            f"  {name:35s} | All80 [Dark={counts[0]:2d}, TV={counts[1]:2d}, Goal={counts[2]:2d}] | "
            f"Late40 [Dark={late_counts[0]:2d}, TV={late_counts[1]:2d}, Goal={late_counts[2]:2d}] | "
            f"Habit->a={habit_top}"
        )
        return {"counts": counts, "late_counts": late_counts, "habit_top": habit_top}

    res_aif = _run_agent("SOMA Active Inference (BALD+Risk)", epistemic_w=1.5, ambig_w=0.25)
    res_prag = _run_agent("Pragmatic-Only (w_ep=0, w_amb=0)", epistemic_w=0.0, ambig_w=0.0)
    return {"soma_aif": res_aif, "pragmatic_only": res_prag}


if __name__ == "__main__":
    t0 = time.perf_counter()
    print(f"Running SOMA Fundamental Benchmarks on JAX devices: {jax.devices()}")
    r1 = run_benchmark_1_parity()
    r2 = run_benchmark_2_fact_flip()
    r3 = run_benchmark_3_ghgf()
    r4 = run_benchmark_4_continual()
    r5 = run_benchmark_5_active_inference()
    print(f"\nCompleted all 5 benchmarks in {time.perf_counter() - t0:.1f}s")
