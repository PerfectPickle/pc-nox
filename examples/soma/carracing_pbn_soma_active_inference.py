r"""carracing_pbn_soma_active_inference.py

Online ($B=1, T=1$) CarRacing-v3 Active Inference benchmark for **PBN + SOMA**
(`PredictiveBrainNetwork` Online-SIGReg visual encoder + `SomaModel`
Direct-Rotation Complex-Oscillatory Delta-SSM + Heteroscedastic Ensemble +
Robust gHGF Volatility/Noise Meta-Filter + Fisher Slow-EMA Anchor + Coverage
Snippet Replay + CRN-MPPI Latent EFE).

Apples-to-apples environment, preprocessing, 3-D interoception, continuous
2-D pedal control, and unseen-track evaluation protocol matching
`examples/pbn/carracing_pbn_active_inference.py`, plus built-in robustness
stress modes:
  * `--noisy-tv-eps START END`: injects zero-mean Gaussian static noise bursts
    on visual frames during training episodes `[START, END]` to verify sensory
    gHGF protects PBN's conv weights from noise corruption!
  * `--domain-shift-ep EP`: switches to `domain_randomize=True` mid-run at
    episode `EP` to verify continual adaptation & retention!
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
from collections import deque
import time
from typing import List, Optional, Tuple

import equinox as eqx
import gymnasium as gym
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from pc_nox.models.graph import (
    BayesianContinuousHabitualPolicyConfig,
    act_bayesian_continuous_habitual_policy,
    init_bayesian_continuous_habitual_policy,
    pool_spatial_target,
    update_bayesian_continuous_habitual_policy,
)
from pc_nox.models.soma import (
    SomaEfeWeights,
    build_pbn_soma_system,
    pbn_soma_online_step,
    plan_pbn_soma_continuous_efe,
    reset_pbn_soma_episode,
)

# Exact CarRacing-v3 constants matching carracing_pbn_active_inference.py
CONT_ACTION_DIM = 3
STEER_SCALE = 0.85
GAS_SCALE = 0.45
BRAKE_SCALE = 0.80
CONT_LOW = (-STEER_SCALE, 0.0, 0.0)
CONT_HIGH = (STEER_SCALE, GAS_SCALE, BRAKE_SCALE)
PEDAL_DIM = 2
PEDAL_LOW = (-1.0, -1.0)
PEDAL_HIGH = (1.0, 1.0)
CROP_SIZE = 84


def pedal_to_car_action(pedal_2d: jnp.ndarray) -> jnp.ndarray:
    steer = STEER_SCALE * jnp.clip(pedal_2d[..., 0], -1.0, 1.0)
    accel = jnp.clip(pedal_2d[..., 1], -1.0, 1.0)
    gas = GAS_SCALE * jnp.maximum(accel, 0.0)
    brake = BRAKE_SCALE * jnp.maximum(-accel, 0.0)
    return jnp.stack([steer, gas, brake], axis=-1)


def preprocess_frame(frame: np.ndarray, obs_size: int = 42) -> np.ndarray:
    crop = frame[:CROP_SIZE, 6 : 6 + CROP_SIZE].astype(np.float32) / 255.0
    s = int(obs_size)
    if CROP_SIZE % s == 0:
        f = CROP_SIZE // s
        ds = crop.reshape(s, f, s, f, 3).mean(axis=(1, 3))
    else:
        ds = np.asarray(jax.image.resize(crop, (s, s, 3), method="bilinear"), dtype=np.float32)
    return np.transpose(ds - 0.5, (2, 0, 1)).astype(np.float32)


def estimate_on_track(frame: np.ndarray) -> float:
    patch = frame[52:64, 40:56].astype(np.float32) / 255.0
    is_grass = (patch[:, :, 1] > patch[:, :, 0] + 0.08) & (patch[:, :, 1] > patch[:, :, 2] + 0.08)
    return float(1.0 - np.mean(is_grass))


class CarRacingWrapper:
    """Continuous CarRacing-v3 wrapper matching `carracing_pbn_active_inference.py`."""

    def __init__(
        self,
        *,
        obs_size: int = 42,
        action_repeat: int = 4,
        stall_limit: int = 100,
        speed_bonus: float = 0.05,
        reward_scale: float = 0.1,
        domain_randomize: bool = False,
    ):
        self.obs_size = int(obs_size)
        self.action_repeat = int(action_repeat)
        self.stall_limit = int(stall_limit)
        self.speed_bonus = float(speed_bonus)
        self.reward_scale = float(reward_scale)
        self.env = gym.make(
            "CarRacing-v3",
            continuous=True,
            lap_complete_percent=0.95,
            domain_randomize=domain_randomize,
            render_mode=None,
        )
        self.stall = 0

    def reset(self, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        frame, _ = self.env.reset(seed=int(seed))
        self.stall = 0
        noop = np.zeros((3,), dtype=np.float32)
        for _ in range(12):
            frame, _, _, _, _ = self.env.step(noop)
        obs = preprocess_frame(frame, self.obs_size)
        intero = np.asarray([0.0, 0.0, estimate_on_track(frame)], dtype=np.float32)
        return obs, intero

    def step(self, car_action_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, bool, bool]:
        raw_reward = 0.0
        bonus = 0.0
        terminated = truncated = False
        speeds: List[float] = []
        frame = None
        env_act = np.clip(
            np.asarray(car_action_3d, dtype=np.float32).reshape(3),
            np.asarray(CONT_LOW, dtype=np.float32),
            np.asarray(CONT_HIGH, dtype=np.float32),
        )
        for _ in range(self.action_repeat):
            frame, r, terminated, truncated, _ = self.env.step(env_act)
            raw_reward += float(r)
            v = self.env.unwrapped.car.hull.linearVelocity
            spd = float(np.hypot(v[0], v[1]))
            speeds.append(spd)
            bonus += self.speed_bonus * spd / 100.0
            if terminated or truncated:
                break

        self.stall = 0 if raw_reward > 0.0 else self.stall + 1
        if self.stall_limit > 0 and self.stall >= self.stall_limit and not terminated:
            truncated = True

        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        on_track = estimate_on_track(frame)
        intero = np.asarray(
            [
                float(np.clip(raw_reward / 5.0, -0.5, 1.5)),
                float(np.clip(mean_speed / 50.0, 0.0, 1.5)),
                on_track,
            ],
            dtype=np.float32,
        )
        shaped_reward = self.reward_scale * (raw_reward + on_track * bonus)
        return preprocess_frame(frame, self.obs_size), intero, raw_reward, shaped_reward, terminated, truncated

    def close(self) -> None:
        self.env.close()


def build_hybrid_belief(obs_chw: jnp.ndarray, obs_err_chw: jnp.ndarray, intero: jnp.ndarray, z_soma: jnp.ndarray) -> jnp.ndarray:
    """Resolution-aligned belief `[RGB(14,14), lum_err(7,7), intero(3), z_soma]`."""
    rgb_14 = pool_spatial_target(obs_chw, (14, 14)).reshape(-1)
    gw = jnp.asarray([0.299, 0.587, 0.114], dtype=jnp.float32)
    err_lum = jnp.tensordot(gw, obs_err_chw, axes=([0], [0]))[None, :, :]
    err_7 = pool_spatial_target(err_lum, (7, 7)).reshape(-1)
    return jnp.concatenate([rgb_14, err_7, intero, z_soma], axis=0)


def count_params(model) -> int:
    return int(sum(int(a.size) for a in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))))


def run(args: argparse.Namespace) -> None:
    print(f"JAX devices: {jax.devices()}")
    obs_size = int(args.obs_size)
    stage_shapes = ((24, 21, 21), (32, 11, 11), (32, 6, 6), (48,), (64,))

    bundle = build_pbn_soma_system(
        (3, obs_size, obs_size),
        stage_shapes=stage_shapes,
        action_dim=PEDAL_DIM,
        intero_dim=3,
        latent_levels=(4,),  # compact 64-D Online-SIGReg top dense bottleneck
        sigreg_mode="hybrid",
        sigreg_weight=0.05,
        memory_kind="dpc_cgc",
        conv_decoder_kind="conv_upsample",
        enable_eligibility_traces=True,
        highway_alpha=0.1,
        dropout_rate=0.0,
        pbn_lr=float(args.pbn_lr),
        use_ghgf_pbn_gating=bool(args.use_ghgf_gating),
        pbn_anchor_strength=float(args.pbn_anchor_strength),
        pbn_anchor_warmup=400,
        soma_num_modes=12,
        soma_state_channels=24,
        soma_n_ensemble=4,
        soma_head_hidden=64,
        soma_trace_mode="fast_local",
        soma_anchor_strength=float(args.soma_anchor_strength),
        soma_replay_every=int(args.soma_replay_every),
        soma_replay_capacity=128,
        soma_snippet_len=4,
        soma_lr=float(args.soma_lr),
        key=jr.PRNGKey(args.seed),
    )
    pbn, soma, st = bundle.pbn_model, bundle.soma_model, bundle.state
    pbn_params = count_params(pbn)
    soma_params = count_params(soma)
    print(
        f"Model params: PBN={pbn_params:,d} + SOMA={soma_params:,d} = {pbn_params + soma_params:,d} total "
        f"(vs GraphModel 510,000–600,000)"
    )

    # System-1 Continuous Squashed-Gaussian AWR Habitual Policy (apples-to-apples with PBN CarRacing)
    belief_dim = 3 * 14 * 14 + 7 * 7 + 3 + bundle.config.soma_config.obs_dim
    value_horizons = (5, 20, 40)
    max_val_h = max(value_horizons)
    cpol_cfg_in = BayesianContinuousHabitualPolicyConfig(
        horizons=value_horizons,
        hidden_dim=64,
        action_low=PEDAL_LOW,
        action_high=PEDAL_HIGH,
        init_mean_bias=(0.0, 0.35),
        init_log_std=-0.45,
        log_std_min=-1.1,
        log_std_max=0.0,
        policy_lr=float(args.policy_lr),
        grad_accum=4,
        ema_decay=0.995,
        kl_ema_coef=0.15,
        kl_prior_coef=0.020,
        prior_raw_u=(0.0, 0.35),
        prior_std=1.0,
        entropy_coef=0.005,
        update_mode="awr_pos",
        awr_temperature=0.7,
        awr_max_weight=10.0,
        natural_grad=True,
    )
    cpol_state, cpol_optim, cpol_cfg = init_bayesian_continuous_habitual_policy(
        None, PEDAL_DIM, feature_dim=belief_dim, config=cpol_cfg_in, key=jr.PRNGKey(args.seed + 7)
    )

    intero_pref = jnp.array([1.2, 0.8, 1.0], dtype=jnp.float32)  # [progress, speed, on_track]
    efe_weights = SomaEfeWeights(
        risk=1.0,
        ambiguity=float(args.w_ambiguity),
        epistemic_ig=float(args.w_epistemic_ig),
        discount=0.95,
    )

    # JIT-compiled step, System-1 act, System-2 SOMA CRN-MPPI plan, and System-1 update
    step_train_jit = jax.jit(
        lambda pm, sm, s, x, a, i, d, k: pbn_soma_online_step(
            pm, sm, s, x, bundle.pbn_optim, bundle.soma_optim, bundle.config,
            action_prev=a, intero_t=i, done=d, learn_pbn=True, learn_soma=True, key=k,
        )
    )
    step_eval_jit = jax.jit(
        lambda pm, sm, s, x, a, i, d, k: pbn_soma_online_step(
            pm, sm, s, x, bundle.pbn_optim, bundle.soma_optim, bundle.config,
            action_prev=a, intero_t=i, done=d, learn_pbn=False, learn_soma=False, key=k,
        )
    )
    act_train_jit = jax.jit(
        lambda cp, feat, k: act_bayesian_continuous_habitual_policy(
            cp, None, features=feat, config=cpol_cfg, key=k, update_norm=True, greedy=False
        )
    )
    act_eval_jit = jax.jit(
        lambda cp, feat, k: act_bayesian_continuous_habitual_policy(
            cp, None, features=feat, config=cpol_cfg, key=k, update_norm=False, greedy=True
        )
    )
    plan_soma_jit = jax.jit(
        lambda sm, s, init_u, k: plan_pbn_soma_continuous_efe(
            sm, s,
            horizon=int(args.efe_horizon),
            n_samples=int(args.efe_samples),
            n_iters=int(args.efe_iters),
            temperature=0.5,
            action_low=jnp.array(PEDAL_LOW, dtype=jnp.float32),
            action_high=jnp.array(PEDAL_HIGH, dtype=jnp.float32),
            init_mean=jnp.broadcast_to(init_u[None, :], (int(args.efe_horizon), PEDAL_DIM)),
            init_std=0.35,
            intero_preference=intero_pref,
            intero_pref_precision=2.5,
            weights=efe_weights,
            key=k,
        )
    )
    upd_pol_jit = jax.jit(
        lambda cp, phi_anc, raw_u_anc, rets, v_anc, mu_anc, std_anc: update_bayesian_continuous_habitual_policy(
            cp,
            cpol_optim,
            phi_anc,
            raw_u_anc,
            rets,
            config=cpol_cfg,
            value_preds_at_t=v_anc,
            behavior_mu=mu_anc,
            behavior_std=std_anc,
        )
    )

    def _evaluate(ep_label: str, pm, sm, base_st, cp) -> Tuple[float, float, float]:
        eval_env = CarRacingWrapper(obs_size=obs_size, action_repeat=args.action_repeat, stall_limit=args.stall_limit)
        rets, obs_mses, lat_mses = [], [], []
        for idx, seed in enumerate((9001, 9002, 9003)[: int(args.eval_episodes)]):
            ev_st = reset_pbn_soma_episode(pm, sm, base_st)
            obs_np, int_np = eval_env.reset(seed=seed)
            obs_j = jnp.asarray(obs_np)
            int_j = jnp.asarray(int_np)
            _, _, ev_st, _ = step_eval_jit(
                pm, sm, ev_st, obs_j, jnp.zeros((PEDAL_DIM,), dtype=jnp.float32), int_j,
                jnp.asarray(False, dtype=jnp.bool_), jr.PRNGKey(80000 + idx),
            )
            ep_ret = 0.0
            for t in range(int(args.max_steps)):
                feat = build_hybrid_belief(obs_j, ev_st.last_obs_err, int_j, ev_st.last_z_pbn)
                _, _, _, _, _, _, pedal = act_eval_jit(cp, feat, jr.PRNGKey(81000 + idx * 500 + t))
                if float(args.efe_blend) > 0.0:
                    plan = plan_soma_jit(sm, ev_st, pedal, jr.PRNGKey(82000 + idx * 500 + t))
                    pedal = jnp.clip(
                        (1.0 - float(args.efe_blend)) * pedal + float(args.efe_blend) * plan.action,
                        jnp.array(PEDAL_LOW), jnp.array(PEDAL_HIGH),
                    )
                car_a = np.asarray(pedal_to_car_action(pedal))
                obs_np, int_np, raw_r, _, term, trunc = eval_env.step(car_a)
                ep_ret += raw_r
                obs_j = jnp.asarray(obs_np)
                int_j = jnp.asarray(int_np)
                _, _, ev_st, m = step_eval_jit(
                    pm, sm, ev_st, obs_j, pedal, int_j,
                    jnp.asarray(False, dtype=jnp.bool_), jr.PRNGKey(83000 + idx * 500 + t),
                )
                obs_mses.append(float(m["obs_mse"]))
                lat_mses.append(float(m["soma_lat_mse"]))
                if term or trunc:
                    break
            rets.append(ep_ret)
        eval_env.close()
        mean_r = float(np.mean(rets))
        mean_om = float(np.mean(obs_mses))
        mean_lm = float(np.mean(lat_mses))
        print(
            f"  [EVAL {ep_label}] mean_return={mean_r:+6.1f} {[round(r, 1) for r in rets]} | "
            f"val_rgb_mse={mean_om:.4f} | soma_lat_mse={mean_lm:.4f}",
            flush=True,
        )
        return mean_r, mean_om, mean_lm

    env = CarRacingWrapper(
        obs_size=obs_size,
        action_repeat=args.action_repeat,
        stall_limit=args.stall_limit,
        domain_randomize=False,
    )
    train_returns: List[float] = []
    global_step = 0
    t_start = time.perf_counter()
    rng_np = np.random.default_rng(args.seed)

    for ep in range(1, int(args.episodes) + 1):
        # Optional mid-run domain shift (non-stationary track-color regime change!)
        if args.domain_shift_ep > 0 and ep == int(args.domain_shift_ep):
            env.close()
            env = CarRacingWrapper(
                obs_size=obs_size,
                action_repeat=args.action_repeat,
                stall_limit=args.stall_limit,
                domain_randomize=True,
            )
            print(f"  >>> [REGIME SHIFT @ ep {ep}] Switched CarRacing-v3 to domain_randomize=True!", flush=True)

        in_noisy_tv = (args.noisy_tv_start > 0) and (int(args.noisy_tv_start) <= ep <= int(args.noisy_tv_end))
        if args.noisy_tv_start > 0 and ep == int(args.noisy_tv_start):
            print(f"  >>> [NOISY-TV BURST @ ep {ep}..{args.noisy_tv_end}] Injecting high-variance sensor static!", flush=True)

        st = reset_pbn_soma_episode(pbn, soma, st)
        obs_np, int_np = env.reset(seed=args.seed * 1000 + ep)
        if in_noisy_tv:
            obs_np = np.clip(obs_np + rng_np.normal(0.0, float(args.noisy_tv_std), size=obs_np.shape).astype(np.float32), -0.5, 0.5)
        obs_j = jnp.asarray(obs_np)
        int_j = jnp.asarray(int_np)

        pbn, soma, st, _ = step_train_jit(
            pbn, soma, st, obs_j, jnp.zeros((PEDAL_DIM,), dtype=jnp.float32), int_j,
            jnp.asarray(False, dtype=jnp.bool_), jr.PRNGKey(global_step),
        )
        global_step += 1

        # Ring buffer for multi-horizon returns (value_horizons = (5, 20, 40))
        phi_hist: deque = deque(maxlen=max_val_h + 1)
        raw_u_hist: deque = deque(maxlen=max_val_h + 1)
        v_hist: deque = deque(maxlen=max_val_h + 1)
        mu_hist: deque = deque(maxlen=max_val_h + 1)
        std_hist: deque = deque(maxlen=max_val_h + 1)
        rew_hist: deque = deque(maxlen=max_val_h + 1)

        ep_ret = 0.0
        ep_obs_mse, ep_lat_mse, ep_pg, ep_delib = [], [], [], []

        for t in range(int(args.max_steps)):
            feat = build_hybrid_belief(obs_j, st.last_obs_err, int_j, st.last_z_pbn)
            cpol_state, phi_t, mean_pedal, raw_u, std_t, v_t, pedal = act_train_jit(
                cpol_state, feat, jr.PRNGKey(100000 + global_step)
            )
            mu_t = jnp.arctanh(jnp.clip(mean_pedal, -0.95, 0.95))

            # System-2 SOMA CRN-MPPI latent EFE refinement (initialized around habitual mean)
            if float(args.efe_blend) > 0.0 and ep >= 3:
                plan = plan_soma_jit(soma, st, pedal, jr.PRNGKey(200000 + global_step))
                w_blend = float(args.efe_blend)
                pedal = jnp.clip(
                    (1.0 - w_blend) * pedal + w_blend * plan.action,
                    jnp.array(PEDAL_LOW), jnp.array(PEDAL_HIGH),
                )
                raw_u = jnp.arctanh(jnp.clip(pedal, -0.95, 0.95))

            car_a = np.asarray(pedal_to_car_action(pedal))
            obs_np, int_np, raw_r, shaped_r, term, trunc = env.step(car_a)
            ep_ret += raw_r

            if in_noisy_tv:
                obs_np = np.clip(obs_np + rng_np.normal(0.0, float(args.noisy_tv_std), size=obs_np.shape).astype(np.float32), -0.5, 0.5)
            obs_j = jnp.asarray(obs_np)
            int_j = jnp.asarray(int_np)

            done_ep = term or trunc or (t == int(args.max_steps) - 1)
            pbn, soma, st, m = step_train_jit(
                pbn, soma, st, obs_j, pedal, int_j,
                jnp.asarray(done_ep, dtype=jnp.bool_), jr.PRNGKey(300000 + global_step),
            )
            ep_obs_mse.append(float(m["obs_mse"]))
            ep_lat_mse.append(float(m["soma_lat_mse"]))
            ep_pg.append(float(m["pbn_plasticity_gain"]))
            ep_delib.append(float(m["soma_deliberation"]))

            phi_hist.append(phi_t)
            raw_u_hist.append(raw_u)
            v_hist.append(v_t)
            mu_hist.append(mu_t)
            std_hist.append(std_t)
            rew_hist.append(shaped_r)

            # Delayed multi-horizon AWR update when horizon h matures
            if len(rew_hist) >= max_val_h:
                rets_arr = []
                for h in value_horizons:
                    g_ret = 0.0
                    for k_i in range(h):
                        g_ret += (0.99 ** k_i) * rew_hist[k_i]
                    rets_arr.append(g_ret)
                cpol_state = upd_pol_jit(
                    cpol_state,
                    phi_hist[0],
                    raw_u_hist[0],
                    jnp.asarray(rets_arr, dtype=jnp.float32),
                    v_hist[0],
                    mu_hist[0],
                    std_hist[0],
                )

            global_step += 1
            if done_ep:
                break

        train_returns.append(ep_ret)
        if ep % int(args.log_every) == 0 or ep == 1:
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            avg10 = float(np.mean(train_returns[-10:]))
            tag = " [NOISY-TV]" if in_noisy_tv else (" [SHIFT]" if (args.domain_shift_ep > 0 and ep >= args.domain_shift_ep) else "")
            print(
                f"ep {ep:3d}/{args.episodes} | ret={ep_ret:+6.1f} | avg10={avg10:+6.1f} | "
                f"rgb_mse={np.mean(ep_obs_mse):.4f} | soma_mse={np.mean(ep_lat_mse):.4f} | "
                f"pbn_pg={np.mean(ep_pg):.2f} | delib={np.mean(ep_delib):.2f} | "
                f"{global_step / elapsed:5.1f} st/s{tag}",
                flush=True,
            )

        if int(args.eval_every) > 0 and ep % int(args.eval_every) == 0:
            _evaluate(f"ep{ep:03d}", pbn, soma, st, cpol_state)

    env.close()
    print(f"Finished {args.episodes} episodes ({global_step} steps) in {time.perf_counter() - t_start:.1f}s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CarRacing-v3 Online PBN + SOMA Active Inference Benchmark")
    p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--obs-size", type=int, default=42)
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--stall-limit", type=int, default=80)
    p.add_argument("--pbn-lr", type=float, default=5e-4)
    p.add_argument("--soma-lr", type=float, default=2e-3)
    p.add_argument("--policy-lr", type=float, default=5e-4)
    p.add_argument("--pbn-anchor-strength", type=float, default=0.015)
    p.add_argument("--soma-anchor-strength", type=float, default=0.05)
    p.add_argument("--soma-replay-every", type=int, default=12)
    p.add_argument("--no-ghgf-gating", dest="use_ghgf_gating", action="store_false", default=True)
    p.add_argument("--efe-blend", type=float, default=0.20)
    p.add_argument("--efe-horizon", type=int, default=5)
    p.add_argument("--efe-samples", type=int, default=24)
    p.add_argument("--efe-iters", type=int, default=2)
    p.add_argument("--w-ambiguity", type=float, default=0.15)
    p.add_argument("--w-epistemic-ig", type=float, default=0.15)
    p.add_argument("--noisy-tv-start", type=int, default=0, help="Start episode for Noisy-TV burst (0=off)")
    p.add_argument("--noisy-tv-end", type=int, default=0, help="End episode for Noisy-TV burst")
    p.add_argument("--noisy-tv-std", type=float, default=0.35, help="Noisy-TV visual static std")
    p.add_argument("--domain-shift-ep", type=int, default=0, help="Episode to switch domain_randomize=True (0=off)")
    p.add_argument("--eval-every", type=int, default=30)
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
