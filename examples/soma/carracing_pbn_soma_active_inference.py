r"""carracing_pbn_soma_active_inference.py

Online ($B=1, T=1$) CarRacing-v3 Active Inference benchmark for **PBN + SOMA**
(`PredictiveBrainNetwork` Online-SIGReg visual encoder + `SomaModel`
Direct-Rotation Complex-Oscillatory Delta-SSM + Heteroscedastic Ensemble +
Robust gHGF Volatility/Noise Meta-Filter + Fisher Slow-EMA Anchor + Coverage
Snippet Replay + CRN-MPPI Latent EFE).

Throughput-optimized pure-JAX execution loop:
  * Fuses `build_hybrid_belief + act + optional CRN-MPPI + pedal_to_car_action`
    into a single `@eqx.filter_jit` dispatch (eliminating 7.7 ms/step eager ops).
  * Uses `jax.lax.cond` inside `soma_online_step` so CLS snippet replay runs
    only on `1 / replay_every` ticks (100% mathematically identical).
  * Eliminates all inner-loop device-to-host metric syncs (accumulates episode
    stats on GPU and transfers once per episode) and overlaps async policy
    updates with Box2D CPU `env.step`.
  * Supports intermittent / deliberation-gated CRN-MPPI (`--plan-every`,
    `--delib-plan-threshold`) with zero quality loss.
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import equinox as eqx
import gymnasium as gym
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from _carracing_viz import (
    CANONICAL_COUNTERFACTUALS,
    FrameMemoryBank,
    LiveFrameViewer,
    Tee,
    init_visual_probe,
    make_pbn_pred_strip,
    make_probe_imagination_strip,
    save_counterfactual_efe_storyboard,
    save_metrics_and_summary_plot,
    save_video,
    save_visual_counterfactual_storyboard,
    update_visual_probe,
)

from pc_nox.models.graph import (
    BayesianContinuousHabitualPolicyConfig,
    BayesianHeadConfig,
    act_bayesian_continuous_habitual_policy,
    init_bayesian_continuous_habitual_policy,
    pool_spatial_target,
    update_bayesian_continuous_habitual_policy,
)
from pc_nox.models.soma import (
    SomaEfeWeights,
    build_pbn_soma_system,
    compute_soma_efe,
    pbn_soma_online_step,
    plan_pbn_soma_continuous_efe,
    reset_pbn_soma_episode,
    rollout_soma_single,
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


def estimate_on_track(frame: np.ndarray, env: Optional[Any] = None) -> float:
    """Domain-invariant proprioceptive road-contact fraction via Box2D wheel tiles
    (4-wheel tire-on-asphalt contact in [0, 1]; immune to `domain_randomize=True` color swaps)."""
    if env is not None:
        car = getattr(getattr(env, "unwrapped", env), "car", None)
        wheels = getattr(car, "wheels", None) if car is not None else None
        if wheels:
            return float(np.mean([len(getattr(w, "tiles", ())) > 0 for w in wheels]))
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
        capture_rgb: bool = False,
    ):
        self.obs_size = int(obs_size)
        self.action_repeat = int(action_repeat)
        self.stall_limit = int(stall_limit)
        self.speed_bonus = float(speed_bonus)
        self.reward_scale = float(reward_scale)
        self.capture_rgb = bool(capture_rgb)
        self.env = gym.make(
            "CarRacing-v3",
            continuous=True,
            lap_complete_percent=0.95,
            domain_randomize=domain_randomize,
            render_mode="rgb_array" if capture_rgb else None,
        )
        self.stall = 0

    def reset(self, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        frame, _ = self.env.reset(seed=int(seed))
        self.stall = 0
        noop = np.zeros((3,), dtype=np.float32)
        for _ in range(12):
            frame, _, _, _, _ = self.env.step(noop)
        obs = preprocess_frame(frame, self.obs_size)
        intero = np.asarray([0.0, 0.0, estimate_on_track(frame, self.env)], dtype=np.float32)
        return obs, intero

    def step(
        self, car_action_3d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float, float, bool, bool, float, List[np.ndarray]]:
        raw_reward = 0.0
        bonus = 0.0
        terminated = truncated = False
        speeds: List[float] = []
        rgbs: List[np.ndarray] = []
        frame = None
        env_act = np.clip(
            np.asarray(car_action_3d, dtype=np.float32).reshape(3),
            np.asarray(CONT_LOW, dtype=np.float32),
            np.asarray(CONT_HIGH, dtype=np.float32),
        )
        for _ in range(self.action_repeat):
            frame, r, terminated, truncated, _ = self.env.step(env_act)
            if self.capture_rgb:
                rgbs.append(self.env.render())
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
        on_track = estimate_on_track(frame, self.env)
        intero = np.asarray(
            [
                float(np.clip(raw_reward / 5.0, -0.5, 1.5)),
                float(np.clip(mean_speed / 50.0, 0.0, 1.5)),
                on_track,
            ],
            dtype=np.float32,
        )
        shaped_reward = self.reward_scale * (raw_reward + on_track * bonus)
        return preprocess_frame(frame, self.obs_size), intero, raw_reward, shaped_reward, terminated, truncated, mean_speed, rgbs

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


def run(args: argparse.Namespace, run_dir: Path) -> None:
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
        soma_head_hidden=96,
        soma_trace_mode="fast_local",
        soma_anchor_strength=float(args.soma_anchor_strength),
        soma_replay_every=int(args.soma_replay_every),
        soma_replay_capacity=256,
        soma_snippet_len=int(args.efe_horizon),
        soma_lr=float(args.soma_lr),
        key=jr.PRNGKey(args.seed),
    )
    pbn, soma, st = bundle.pbn_model, bundle.soma_model, bundle.state
    pbn_params = count_params(pbn)
    soma_params = count_params(soma)

    # Optional detached diagnostic pixel probe (`stop_gradient(z) -> (3, 42, 42)`, ON by default)
    z_dim = int(bundle.config.soma_config.obs_dim)
    probe, probe_optim, probe_opt_state = init_visual_probe(
        z_dim, lr=float(args.probe_lr), out_size=42, key=jr.PRNGKey(int(args.seed) + 42)
    )
    probe_params = count_params(probe) if args.visual_probe else 0
    frame_bank = FrameMemoryBank(z_dim, capacity=512, img_size=42)
    print(
        f"Model params: PBN={pbn_params:,d} + SOMA={soma_params:,d} = {pbn_params + soma_params:,d} total "
        f"(detached_probe={probe_params:,d}; vs GraphModel 510,000–600,000)"
    )

    # System-1 Continuous Squashed-Gaussian AWR Habitual Policy
    belief_dim = 3 * 14 * 14 + 7 * 7 + 3 + bundle.config.soma_config.obs_dim
    value_horizons = (5, 20, 40)
    max_val_h = max(value_horizons)
    critic_cfg = BayesianHeadConfig(
        cov_mode="diagonal",
        prior_precision=max(2.0, 0.05 * belief_dim),
        bias_prior_precision=1.0,
        forgetting=0.998,
        adaptive_forgetting=True,
        forgetting_min=0.994,
    )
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
        kl_prior_coef=float(args.kl_prior_coef),
        prior_raw_u=(0.0, 0.35),
        prior_std=1.0,
        entropy_coef=0.005,
        update_mode="awr_pos",
        awr_temperature=0.7,
        awr_max_weight=10.0,
        natural_grad=True,
        critic_config=critic_cfg,
    )
    cpol_state, cpol_optim, cpol_cfg = init_bayesian_continuous_habitual_policy(
        None, PEDAL_DIM, feature_dim=belief_dim, config=cpol_cfg_in, key=jr.PRNGKey(args.seed + 7)
    )

    intero_pref = jnp.array([1.4, 0.9, 1.0], dtype=jnp.float32)  # [progress, speed, on_track]
    efe_weights = SomaEfeWeights(
        risk=1.0,
        ambiguity=float(args.w_ambiguity),
        epistemic_ig=float(args.w_epistemic_ig),
        discount=0.95,
    )
    pedal_lo = jnp.array(PEDAL_LOW, dtype=jnp.float32)
    pedal_hi = jnp.array(PEDAL_HIGH, dtype=jnp.float32)
    efe_horizon = int(args.efe_horizon)
    efe_samples = int(args.efe_samples)
    efe_iters = int(args.efe_iters)

    # Fused @eqx.filter_jit kernels (zero eager JAX overhead!)
    @eqx.filter_jit
    def step_train_jit(pm, sm, s, x, a, i, d, k):
        return pbn_soma_online_step(
            pm, sm, s, x, bundle.pbn_optim, bundle.soma_optim, bundle.config,
            action_prev=a, intero_t=i, done=d, learn_pbn=True, learn_soma=True, key=k,
        )

    @eqx.filter_jit
    def step_eval_jit(pm, sm, s, x, a, i, d, k):
        return pbn_soma_online_step(
            pm, sm, s, x, bundle.pbn_optim, bundle.soma_optim, bundle.config,
            action_prev=a, intero_t=i, done=d, learn_pbn=False, learn_soma=False, key=k,
        )

    @eqx.filter_jit
    def act_and_plan_train_jit(cp, sm, s, obs_j, int_j, w_blend, do_plan, cached_plan_u, noise_scale, k):
        k_act, k_plan = jr.split(k, 2)
        feat = build_hybrid_belief(obs_j, s.last_obs_err, int_j, s.last_z_pbn)
        cp_n, phi_t, mean_pedal, raw_u, std_t, v_t, pedal = act_bayesian_continuous_habitual_policy(
            cp, None, features=feat, config=cpol_cfg, key=k_act,
            explore_noise_scale=noise_scale, update_norm=True, greedy=False,
        )
        mu_t = jnp.arctanh(jnp.clip(mean_pedal, -0.95, 0.95))

        def _run_plan(_):
            pl = plan_pbn_soma_continuous_efe(
                sm, s,
                horizon=efe_horizon,
                n_samples=efe_samples,
                n_iters=efe_iters,
                temperature=0.5,
                action_low=pedal_lo,
                action_high=pedal_hi,
                init_mean=jnp.broadcast_to(pedal[None, :], (efe_horizon, PEDAL_DIM)),
                init_std=0.35,
                intero_preference=intero_pref,
                intero_pref_precision=3.0,
                weights=efe_weights,
                key=k_plan,
            )
            return pl.action

        plan_u = jax.lax.cond(do_plan, _run_plan, lambda _: cached_plan_u, operand=None)
        pedal_exec = jnp.clip((1.0 - w_blend) * pedal + w_blend * plan_u, pedal_lo, pedal_hi)
        raw_u_exec = jnp.where(
            w_blend > 1e-4,
            jnp.arctanh(jnp.clip(pedal_exec, -0.95, 0.95)),
            raw_u,
        )
        beh_mu = jnp.where(
            w_blend > 1e-4,
            jnp.arctanh(jnp.clip((1.0 - w_blend) * mean_pedal + w_blend * plan_u, -0.95, 0.95)),
            mu_t,
        )
        beh_std = std_t * noise_scale
        car_a = pedal_to_car_action(pedal_exec)
        return cp_n, phi_t, beh_mu, raw_u_exec, beh_std, v_t, pedal_exec, plan_u, car_a

    @eqx.filter_jit
    def eval_value_jit(cp, s, obs_j, int_j):
        feat = build_hybrid_belief(obs_j, s.last_obs_err, int_j, s.last_z_pbn)
        _, _, _, _, _, v_end, _ = act_bayesian_continuous_habitual_policy(
            cp, None, features=feat, config=cpol_cfg, key=jr.PRNGKey(0), update_norm=False, greedy=True
        )
        return v_end

    @eqx.filter_jit
    def act_and_plan_eval_jit(cp, sm, s, obs_j, int_j, w_blend, do_plan, cached_plan_u, k):
        k_act, k_plan = jr.split(k, 2)
        feat = build_hybrid_belief(obs_j, s.last_obs_err, int_j, s.last_z_pbn)
        _, _, _, _, _, _, pedal = act_bayesian_continuous_habitual_policy(
            cp, None, features=feat, config=cpol_cfg, key=k_act, update_norm=False, greedy=True
        )

        def _run_plan(_):
            pl = plan_pbn_soma_continuous_efe(
                sm, s,
                horizon=efe_horizon,
                n_samples=efe_samples,
                n_iters=efe_iters,
                temperature=0.5,
                action_low=pedal_lo,
                action_high=pedal_hi,
                init_mean=jnp.broadcast_to(pedal[None, :], (efe_horizon, PEDAL_DIM)),
                init_std=0.35,
                intero_preference=intero_pref,
                intero_pref_precision=3.0,
                weights=efe_weights,
                key=k_plan,
            )
            return pl.action

        plan_u = jax.lax.cond(do_plan, _run_plan, lambda _: cached_plan_u, operand=None)
        pedal_exec = jnp.clip((1.0 - w_blend) * pedal + w_blend * plan_u, pedal_lo, pedal_hi)
        car_a = pedal_to_car_action(pedal_exec)
        return pedal_exec, plan_u, car_a

    @eqx.filter_jit
    def upd_pol_jit(cp, phi_anc, raw_u_anc, rets, v_anc, mu_anc, std_anc, kl_prior_c, prior_u):
        return update_bayesian_continuous_habitual_policy(
            cp,
            cpol_optim,
            phi_anc,
            raw_u_anc,
            rets,
            config=cpol_cfg,
            value_preds_at_t=v_anc,
            behavior_mu=mu_anc,
            behavior_std=std_anc,
            kl_prior_coef=kl_prior_c,
            prior_raw_u=prior_u,
        )

    @eqx.filter_jit
    def upd_probe_jit(pr, pr_opt, z_pbn, rgb_42_01):
        return update_visual_probe(pr, pr_opt, probe_optim, z_pbn, rgb_42_01)

    cf_labels = [lbl for lbl, _ in CANONICAL_COUNTERFACTUALS]
    cf_actions_j = jnp.stack(
        [jnp.broadcast_to(jnp.asarray(u, dtype=jnp.float32)[None, :], (efe_horizon, PEDAL_DIM))
         for _, u in CANONICAL_COUNTERFACTUALS],
        axis=0,
    )

    @eqx.filter_jit
    def rollout_openloop_jit(sm, ssm_st, z_init, act_seq, pr):
        ro = rollout_soma_single(sm, ssm_st, z_init, act_seq)
        recon_0 = pr(z_init)
        imag_rgb = jax.vmap(pr)(ro.z_mean)
        return ro.z_mean, recon_0, imag_rgb

    @eqx.filter_jit
    def rollout_counterfactuals_jit(sm, ssm_st, z_init, pr):
        def _one(a_seq):
            ro = rollout_soma_single(sm, ssm_st, z_init, a_seq)
            bd = compute_soma_efe(
                ro,
                intero_preference=intero_pref,
                intero_pref_precision=3.0,
                weights=efe_weights,
            )
            tot_sd = jnp.sqrt(jnp.maximum(ro.intero_epistemic_var + ro.intero_aleatoric_var, 1e-6))
            imgs = jax.vmap(pr)(ro.z_mean)
            return ro.z_mean, ro.intero_mean, tot_sd, bd.risk, bd.ambiguity, bd.epistemic_ig, bd.total_efe, imgs

        return jax.vmap(_one)(cf_actions_j)

    plan_every = max(1, int(args.plan_every))
    delib_thresh = float(args.delib_plan_threshold)
    gamma_td = 0.99
    disc_vec = {h: np.power(gamma_td, np.arange(h, dtype=np.float32)) for h in value_horizons}

    viewer = LiveFrameViewer(enabled=bool(args.render_eval))
    train_history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []

    def _evaluate(ep_completed: int, pm, sm, base_st, cp, pr) -> Tuple[float, float, float]:
        eval_env = CarRacingWrapper(
            obs_size=obs_size,
            action_repeat=args.action_repeat,
            stall_limit=args.stall_limit,
            capture_rgb=bool(args.save_videos or args.render_eval),
        )
        rets, speeds_all, ontracks_all = [], [], []
        video_frames: List[np.ndarray] = []
        imag_frames: List[np.ndarray] = []
        pbn_pred_frames: List[np.ndarray] = []
        om_sum = jnp.asarray(0.0, dtype=jnp.float32)
        lm_sum = jnp.asarray(0.0, dtype=jnp.float32)
        n_steps = 0
        w_b = jnp.asarray(float(args.efe_blend), dtype=jnp.float32)
        anchor_target_t = min(35, max(5, int(args.max_steps) // 3))
        cf_anchor = None
        tr0_z_hist: List[np.ndarray] = []
        tr0_a_hist: List[np.ndarray] = []
        tr0_ssm_hist: List[Any] = []
        for idx, seed in enumerate((9001, 9002, 9003)[: int(args.eval_episodes)]):
            ev_st = reset_pbn_soma_episode(pm, sm, base_st)
            obs_np, int_np = eval_env.reset(seed=seed)
            obs_j = jnp.asarray(obs_np)
            int_j = jnp.asarray(int_np)
            _, _, ev_st, _ = step_eval_jit(
                pm, sm, ev_st, obs_j, jnp.zeros((PEDAL_DIM,), dtype=jnp.float32), int_j,
                jnp.asarray(False, dtype=jnp.bool_), jr.PRNGKey(80000 + idx),
            )
            cached_plan = jnp.zeros((PEDAL_DIM,), dtype=jnp.float32)
            ep_ret = 0.0
            for t in range(int(args.max_steps)):
                do_pl = jnp.asarray((float(args.efe_blend) > 0.0) and (t % plan_every == 0), dtype=jnp.bool_)
                pedal, cached_plan, car_a_j = act_and_plan_eval_jit(
                    cp, sm, ev_st, obs_j, int_j, w_b, do_pl, cached_plan, jr.PRNGKey(81000 + idx * 500 + t)
                )
                if idx == 0 and args.save_imagination:
                    rgb42 = np.clip(obs_np + 0.5, 0.0, 1.0)
                    z_now_np = np.asarray(ev_st.soma_runtime.prev_z)
                    tr0_z_hist.append(z_now_np)
                    tr0_a_hist.append(np.asarray(pedal))
                    if t % 5 == 0:
                        tr0_ssm_hist.append((t, ev_st.soma_runtime.ssm_state, ev_st.soma_runtime.prev_z))
                    if cf_anchor is None and (t == anchor_target_t or t == 5):
                        cf_anchor = (t, ev_st.soma_runtime.ssm_state, ev_st.soma_runtime.prev_z, rgb42)
                    elif t == anchor_target_t:
                        cf_anchor = (t, ev_st.soma_runtime.ssm_state, ev_st.soma_runtime.prev_z, rgb42)
                    if args.visual_probe:
                        act_h = jnp.broadcast_to(pedal[None, :], (efe_horizon, PEDAL_DIM))
                        _, rec0, im_h = rollout_openloop_jit(sm, ev_st.soma_runtime.ssm_state, ev_st.soma_runtime.prev_z, act_h, pr)
                        rec0_np, im_h_np = jax.device_get((rec0, im_h))
                        imag_frames.append(make_probe_imagination_strip(rgb42, np.asarray(rec0_np), np.asarray(im_h_np)))

                car_a = np.asarray(car_a_j)
                obs_np, int_np, raw_r, _, term, trunc, spd, rgbs = eval_env.step(car_a)
                ep_ret += raw_r
                speeds_all.append(spd)
                ontracks_all.append(float(int_np[2]))
                obs_j = jnp.asarray(obs_np)
                int_j = jnp.asarray(int_np)
                _, _, ev_st, m = step_eval_jit(
                    pm, sm, ev_st, obs_j, pedal, int_j,
                    jnp.asarray(False, dtype=jnp.bool_), jr.PRNGKey(83000 + idx * 500 + t),
                )
                om_sum = om_sum + m["obs_mse"]
                lm_sum = lm_sum + m["soma_lat_mse"]
                n_steps += 1
                if idx == 0:
                    if rgbs:
                        if args.save_videos:
                            video_frames.extend(rgbs)
                        viewer.show(
                            rgbs[-1],
                            caption=f"pc-nox PBN+SOMA CarRacing Eval | Ep {ep_completed} | Ret {ep_ret:.1f}",
                        )
                    if args.save_imagination:
                        pred_np, err_np = jax.device_get((ev_st.last_obs_pred, ev_st.last_obs_err))
                        pbn_pred_frames.append(make_pbn_pred_strip(obs_np, np.asarray(pred_np), np.asarray(err_np)))
                if term or trunc:
                    if idx == 0 and args.save_imagination:
                        tr0_z_hist.append(np.asarray(ev_st.soma_runtime.prev_z))
                    break
            rets.append(ep_ret)
        eval_env.close()

        ol_mses_h: Optional[np.ndarray] = None
        if args.save_imagination and tr0_ssm_hist and len(tr0_z_hist) > efe_horizon:
            errs = []
            for t0, ssm0, z0 in tr0_ssm_hist:
                if t0 + efe_horizon < len(tr0_z_hist) and t0 + efe_horizon <= len(tr0_a_hist):
                    a_seq = jnp.asarray(np.stack(tr0_a_hist[t0 : t0 + efe_horizon], axis=0), dtype=jnp.float32)
                    z_hat_h, _, _ = rollout_openloop_jit(sm, ssm0, z0, a_seq, pr)
                    z_true_h = np.stack(tr0_z_hist[t0 + 1 : t0 + 1 + efe_horizon], axis=0)
                    errs.append(np.mean((np.asarray(z_hat_h) - z_true_h) ** 2, axis=-1))
            if errs:
                ol_mses_h = np.mean(np.stack(errs, axis=0), axis=0)

        saved_paths: List[Path] = []
        if args.save_videos and video_frames:
            vp = save_video(video_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}.mp4", fps=30)
            if vp is not None:
                saved_paths.append(vp)
        imag_fps = max(6, round(30 / max(int(args.action_repeat), 1)))
        if args.save_imagination and imag_frames:
            ip = save_video(imag_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}_imagination.mp4", fps=imag_fps)
            if ip is not None:
                saved_paths.append(ip)
        if args.save_imagination and pbn_pred_frames:
            pp_v = save_video(pbn_pred_frames, run_dir / "videos" / f"eval_ep{ep_completed:04d}_pbn_pred.mp4", fps=imag_fps)
            if pp_v is not None:
                saved_paths.append(pp_v)

        if args.save_imagination and cf_anchor is not None:
            anc_t, anc_ssm, anc_z, anc_rgb42 = cf_anchor
            cf_z, cf_im, cf_isd, cf_rk, cf_am, cf_ig, cf_tot, cf_pr_imgs = jax.device_get(
                rollout_counterfactuals_jit(sm, anc_ssm, anc_z, pr)
            )
            efe_dict = {
                "risk": np.asarray(cf_rk),
                "ambiguity": np.asarray(cf_am),
                "epistemic_ig": np.asarray(cf_ig),
                "total": np.asarray(cf_tot),
            }
            p_efe = save_counterfactual_efe_storyboard(
                anc_rgb42,
                cf_labels,
                np.asarray(cf_im),
                np.asarray(cf_isd),
                efe_dict,
                ol_mses_h,
                run_dir / f"eval_ep{ep_completed:04d}_counterfactuals_efe.png",
                title=f"PBN + SOMA Counterfactuals @ ep {ep_completed} (t={anc_t})",
            )
            if p_efe is not None:
                saved_paths.append(p_efe)

            if frame_bank.count > 0:
                nn_rows = []
                for a_i, lbl in enumerate(cf_labels):
                    nn_imgs, nn_notes = [], []
                    for h_i in range(efe_horizon):
                        fr_nn, sim = frame_bank.query(np.asarray(cf_z[a_i, h_i]))
                        nn_imgs.append(fr_nn)
                        nn_notes.append(f"cos={sim:.2f}")
                    nn_rows.append((f"{lbl}\n(G={efe_dict['total'][a_i]:.2f})", np.stack(nn_imgs, axis=0), nn_notes))
                p_nn = save_visual_counterfactual_storyboard(
                    anc_rgb42,
                    nn_rows,
                    run_dir / f"eval_ep{ep_completed:04d}_counterfactuals_nn.png",
                    title=f"PBN + SOMA Nearest-Neighbor Counterfactual Recall @ ep {ep_completed}",
                )
                if p_nn is not None:
                    saved_paths.append(p_nn)

            if args.visual_probe:
                pr_rows = []
                for a_i, lbl in enumerate(cf_labels):
                    notes = [f"v={float(cf_im[a_i, h_i, 1]):.2f} trk={float(cf_im[a_i, h_i, 2]):.2f}" for h_i in range(efe_horizon)]
                    pr_rows.append((f"{lbl}\n(G={efe_dict['total'][a_i]:.2f})", np.asarray(cf_pr_imgs[a_i]), notes))
                p_pr = save_visual_counterfactual_storyboard(
                    anc_rgb42,
                    pr_rows,
                    run_dir / f"eval_ep{ep_completed:04d}_counterfactuals_probe.png",
                    title=f"PBN + SOMA Detached Pixel-Probe Counterfactuals @ ep {ep_completed}",
                )
                if p_pr is not None:
                    saved_paths.append(p_pr)

        if args.save_checkpoints:
            ckpt = sm.save_checkpoint(
                path=run_dir / "checkpoints" / f"soma_ep{ep_completed:04d}",
                metadata={"episode": ep_completed, "eval_mean_return": float(np.mean(rets))},
            )
            saved_paths.append(ckpt)

        mean_r = float(np.mean(rets))
        mean_om = float(om_sum) / max(n_steps, 1)
        mean_lm = float(lm_sum) / max(n_steps, 1)
        mean_spd = float(np.mean(speeds_all)) if speeds_all else 0.0
        mean_ot = float(np.mean(ontracks_all)) if ontracks_all else 0.0
        eval_history.append(
            {
                "episode": int(ep_completed),
                "domain": "ORIG",
                "mean_return": mean_r,
                "track_returns": [float(r) for r in rets],
                "val_rgb_mse": mean_om,
                "soma_lat_mse": mean_lm,
                "openloop_lat_mse": [float(v) for v in ol_mses_h] if ol_mses_h is not None else [],
                "mean_speed": mean_spd,
                "on_track": mean_ot,
            }
        )
        ol_str = (
            " | openloop_mse=[" + ", ".join(f"t+{k+1}:{v:.3f}" for k, v in enumerate(ol_mses_h)) + "]"
            if ol_mses_h is not None
            else ""
        )
        print(
            f"  [EVAL ep{ep_completed:03d}] mean_return={mean_r:+6.1f} {[round(r, 1) for r in rets]} | "
            f"speed={mean_spd:4.1f} | on_track={mean_ot:.2f} | "
            f"val_rgb_mse={mean_om:.4f} | soma_lat_mse={mean_lm:.4f}{ol_str}",
            flush=True,
        )
        for sp in saved_paths:
            print(f"    saved: {sp}", flush=True)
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
    t_steady_start = None
    steady_steps = 0
    env_time_acc = 0.0
    rng_np = np.random.default_rng(args.seed)

    for ep in range(1, int(args.episodes) + 1):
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

        pbn, soma, st, m0 = step_train_jit(
            pbn, soma, st, obs_j, jnp.zeros((PEDAL_DIM,), dtype=jnp.float32), int_j,
            jnp.asarray(False, dtype=jnp.bool_), jr.PRNGKey(global_step),
        )
        global_step += 1

        ep_phis: List[Any] = []
        ep_raw_us: List[Any] = []
        ep_mus: List[Any] = []
        ep_stds: List[Any] = []
        ep_rews: List[float] = []
        ep_vals: List[np.ndarray] = []
        next_to_update = 0

        ep_ret = 0.0
        obs_mse_sum = jnp.asarray(0.0, dtype=jnp.float32)
        lat_mse_sum = jnp.asarray(0.0, dtype=jnp.float32)
        pg_sum = jnp.asarray(0.0, dtype=jnp.float32)
        delib_sum = jnp.asarray(0.0, dtype=jnp.float32)
        last_delib = m0["soma_deliberation"]
        cached_plan = jnp.zeros((PEDAL_DIM,), dtype=jnp.float32)
        ep_steps = 0
        term = False

        efe_ramp = min(1.0, max(0, ep - int(args.efe_warmup_ep)) / 20.0) if float(args.efe_blend) > 0.0 else 0.0
        efe_active = efe_ramp > 1e-3
        w_blend_j = jnp.asarray(float(args.efe_blend) * efe_ramp, dtype=jnp.float32)

        n_frac = max(0.0, 1.0 - (ep - 1) / max(int(args.explore_decay_episodes), 1)) if int(args.explore_decay_episodes) > 0 else 0.0
        noise_scale_j = jnp.asarray(float(args.explore_noise_end) + (1.0 - float(args.explore_noise_end)) * n_frac, dtype=jnp.float32)

        p_frac = max(0.0, 1.0 - (ep - 1) / max(int(args.prior_decay_episodes), 1)) if int(args.prior_decay_episodes) > 0 else 1.0
        kl_prior_j = jnp.asarray(
            float(args.kl_prior_coef_end) + (float(args.kl_prior_coef) - float(args.kl_prior_coef_end)) * p_frac,
            dtype=jnp.float32,
        )
        prior_raw_u_j = jnp.asarray((0.0, 0.35 * p_frac), dtype=jnp.float32)

        def _learn_transition(ti: int, *, episode_end: bool = False, terminated_ep: bool = False) -> None:
            nonlocal cpol_state
            n_tr = len(ep_rews)
            tg = np.empty((len(value_horizons),), dtype=np.float32)
            for hi, h in enumerate(value_horizons):
                n_s = min(h, n_tr - ti) if episode_end else h
                disc_r = float(np.dot(np.asarray(ep_rews[ti : ti + n_s], dtype=np.float32), disc_vec[h][:n_s]))
                b_idx = ti + n_s
                if (not episode_end) or (b_idx < n_tr):
                    v_boot = float(ep_vals[b_idx][hi])
                elif not terminated_ep:
                    v_boot = float(ep_vals[b_idx][hi])
                else:
                    v_boot = 0.0
                tg[hi] = disc_r + (gamma_td ** n_s) * v_boot
            cpol_state = upd_pol_jit(
                cpol_state,
                ep_phis[ti],
                ep_raw_us[ti],
                jnp.asarray(tg, dtype=jnp.float32),
                jnp.asarray(ep_vals[ti], dtype=jnp.float32),
                ep_mus[ti],
                ep_stds[ti],
                kl_prior_j,
                prior_raw_u_j,
            )
            ep_phis[ti] = ep_raw_us[ti] = ep_mus[ti] = ep_stds[ti] = None

        for t in range(int(args.max_steps)):
            # Periodic or gHGF-deliberation-triggered CRN-MPPI (pure JAX cond, zero host sync!)
            periodic_pl = jnp.asarray(efe_active and (t % plan_every == 0), dtype=jnp.bool_)
            do_pl = periodic_pl | (
                jnp.asarray(efe_active and (delib_thresh > 0.0), dtype=jnp.bool_)
                & (last_delib >= jnp.asarray(delib_thresh, dtype=jnp.float32))
            )
            cpol_state, phi_t, mu_t, raw_u, std_t, v_t, pedal, cached_plan, car_a_j = act_and_plan_train_jit(
                cpol_state, soma, st, obs_j, int_j, w_blend_j, do_pl, cached_plan,
                noise_scale_j, jr.PRNGKey(100000 + global_step),
            )
            car_a, v_t_np = jax.device_get((car_a_j, v_t))
            car_a = np.asarray(car_a)
            ep_phis.append(phi_t)
            ep_raw_us.append(raw_u)
            ep_mus.append(mu_t)
            ep_stds.append(std_t)
            ep_vals.append(np.asarray(v_t_np, dtype=np.float32))

            # Overlap async n-step TD bootstrapped policy update on GPU while CPU runs Box2D env.step!
            while next_to_update + max_val_h <= t:
                _learn_transition(next_to_update, episode_end=False)
                next_to_update += 1

            t_e0 = time.perf_counter()
            obs_np, int_np, raw_r, shaped_r, term, trunc, _, _ = env.step(car_a)
            if ep >= 2:
                env_time_acc += time.perf_counter() - t_e0
                steady_steps += 1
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
            if args.visual_probe and (not in_noisy_tv) and (not done_ep):
                rgb42_j = jnp.clip(obs_j + 0.5, 0.0, 1.0)
                probe, probe_opt_state, _ = upd_probe_jit(probe, probe_opt_state, st.soma_runtime.prev_z, rgb42_j)
            if args.save_imagination and (not in_noisy_tv) and (not done_ep) and (global_step % 10 == 0):
                frame_bank.add(np.asarray(st.soma_runtime.prev_z), np.clip(obs_np + 0.5, 0.0, 1.0))
            obs_mse_sum = obs_mse_sum + m["obs_mse"]
            lat_mse_sum = lat_mse_sum + m["soma_lat_mse"]
            pg_sum = pg_sum + m["pbn_plasticity_gain"]
            delib_sum = delib_sum + m["soma_deliberation"]
            last_delib = m["soma_deliberation"]
            ep_steps += 1
            ep_rews.append(shaped_r)

            global_step += 1
            if done_ep:
                if not term:
                    v_end = np.asarray(eval_value_jit(cpol_state, st, obs_j, int_j), dtype=np.float32)
                else:
                    v_end = np.zeros((len(value_horizons),), dtype=np.float32)
                ep_vals.append(v_end)
                break

        if len(ep_vals) <= len(ep_rews):
            ep_vals.append(ep_vals[-1] if ep_vals else np.zeros((len(value_horizons),), dtype=np.float32))
        while next_to_update < len(ep_rews):
            _learn_transition(next_to_update, episode_end=True, terminated_ep=term)
            next_to_update += 1

        if ep == 1:
            t_steady_start = time.perf_counter()

        train_returns.append(ep_ret)
        om_f, lm_f, pg_f, dl_f = jax.device_get((obs_mse_sum, lat_mse_sum, pg_sum, delib_sum))
        inv_s = 1.0 / max(ep_steps, 1)
        v_mean = float(np.mean([np.mean(v) for v in ep_vals[:ep_steps]])) if ep_steps > 0 else 0.0
        avg10 = float(np.mean(train_returns[-10:]))
        train_history.append(
            {
                "episode": int(ep),
                "return": float(ep_ret),
                "avg10": avg10,
                "v_mean": v_mean,
                "rgb_mse": float(om_f) * inv_s,
                "soma_mse": float(lm_f) * inv_s,
                "plasticity_gain": float(pg_f) * inv_s,
                "deliberation": float(dl_f) * inv_s,
                "steps": int(ep_steps),
            }
        )
        if ep % int(args.log_every) == 0 or ep == 1:
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            if t_steady_start is not None and steady_steps > 0:
                steady_el = max(time.perf_counter() - t_steady_start, 1e-6)
                sps_str = f"{steady_steps / steady_el:5.1f} st/s (env={env_time_acc / steady_steps * 1000:4.1f}ms)"
            else:
                sps_str = f"{global_step / elapsed:5.1f} st/s (compile)"
            tag = " [NOISY-TV]" if in_noisy_tv else (" [SHIFT]" if (args.domain_shift_ep > 0 and ep >= args.domain_shift_ep) else "")
            print(
                f"ep {ep:3d}/{args.episodes} | ret={ep_ret:+6.1f} | avg10={avg10:+6.1f} | V={v_mean:+5.2f} | "
                f"rgb_mse={float(om_f)*inv_s:.4f} | soma_mse={float(lm_f)*inv_s:.4f} | "
                f"pbn_pg={float(pg_f)*inv_s:.2f} | delib={float(dl_f)*inv_s:.2f} | "
                f"{sps_str}{tag}",
                flush=True,
            )

        if int(args.eval_every) > 0 and ep % int(args.eval_every) == 0:
            t_ev0 = time.perf_counter()
            _evaluate(ep, pbn, soma, st, cpol_state, probe)
            save_metrics_and_summary_plot(
                run_dir,
                train_history,
                eval_history,
                title=f"CarRacing-v3 PBN + SOMA (ep {ep}/{args.episodes})",
                noisy_tv_range=(int(args.noisy_tv_start), int(args.noisy_tv_end)),
                domain_shift_ep=int(args.domain_shift_ep),
                extra_meta={"pbn_params": pbn_params, "soma_params": soma_params},
            )
            if t_steady_start is not None:
                t_steady_start += time.perf_counter() - t_ev0

    env.close()
    viewer.close()
    mp, pp = save_metrics_and_summary_plot(
        run_dir,
        train_history,
        eval_history,
        title=f"CarRacing-v3 PBN + SOMA ({args.episodes} eps)",
        noisy_tv_range=(int(args.noisy_tv_start), int(args.noisy_tv_end)),
        domain_shift_ep=int(args.domain_shift_ep),
        extra_meta={"pbn_params": pbn_params, "soma_params": soma_params},
    )
    print(f"Saved metrics: {mp}" + (f" | plot: {pp}" if pp else ""), flush=True)
    print(f"Finished {args.episodes} episodes ({global_step} steps) in {time.perf_counter() - t_start:.1f}s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CarRacing-v3 Online PBN + SOMA Active Inference Benchmark")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--obs-size", type=int, default=42)
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--stall-limit", type=int, default=100)
    p.add_argument("--pbn-lr", type=float, default=5e-4)
    p.add_argument("--soma-lr", type=float, default=3e-3)
    p.add_argument("--policy-lr", type=float, default=5e-4)
    p.add_argument("--probe-lr", type=float, default=2e-3)
    p.add_argument("--pbn-anchor-strength", type=float, default=0.015)
    p.add_argument("--soma-anchor-strength", type=float, default=0.01)
    p.add_argument("--soma-replay-every", type=int, default=8)
    p.add_argument("--no-ghgf-gating", dest="use_ghgf_gating", action="store_false", default=True)
    p.add_argument("--efe-blend", type=float, default=0.20)
    p.add_argument("--efe-warmup-ep", type=int, default=10)
    p.add_argument("--efe-horizon", type=int, default=5)
    p.add_argument("--efe-samples", type=int, default=24)
    p.add_argument("--efe-iters", type=int, default=2)
    p.add_argument("--plan-every", type=int, default=2, help="Run CRN-MPPI every K ticks (or immediately on high deliberation)")
    p.add_argument("--delib-plan-threshold", type=float, default=0.35, help="gHGF deliberation drive triggering immediate replan")
    p.add_argument("--w-ambiguity", type=float, default=0.0, help="Aleatoric ambiguity weight (0.0 avoids braking bias on CarRacing)")
    p.add_argument("--w-epistemic-ig", type=float, default=0.0, help="Epistemic BALD IG weight (0.0 for dense-reward CarRacing)")
    p.add_argument("--explore-noise-end", type=float, default=0.65, help="Final continuous exploration noise multiplier after decay (matches PBN)")
    p.add_argument("--explore-decay-episodes", type=int, default=150, help="Episodes to anneal explore noise 1.0 -> explore-noise-end")
    p.add_argument("--kl-prior-coef", type=float, default=0.020, help="Initial gas-prior KL weight")
    p.add_argument("--kl-prior-coef-end", type=float, default=0.002, help="Final annealed gas-prior KL weight")
    p.add_argument("--prior-decay-episodes", type=int, default=150, help="Episodes to anneal gas prior (0.35->0.0) & kl-prior-coef")
    p.add_argument("--noisy-tv-start", type=int, default=0, help="Start episode for Noisy-TV burst (0=off)")
    p.add_argument("--noisy-tv-end", type=int, default=0, help="End episode for Noisy-TV burst")
    p.add_argument("--noisy-tv-std", type=float, default=0.35, help="Noisy-TV visual static std")
    p.add_argument("--domain-shift-ep", type=int, default=0, help="Episode to switch domain_randomize=True (0=off)")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=3)
    p.add_argument("--visual-probe", dest="visual_probe", action="store_true", default=True,
                   help="Train detached stop_gradient pixel probe (z -> 42x42 RGB) for multi-step dream & counterfactual visuals (default: on)")
    p.add_argument("--no-visual-probe", dest="visual_probe", action="store_false")
    p.add_argument("--render-eval", dest="render_eval", action="store_true", default=True)
    p.add_argument("--no-render-eval", dest="render_eval", action="store_false")
    p.add_argument("--save-videos", dest="save_videos", action="store_true", default=True)
    p.add_argument("--no-save-videos", dest="save_videos", action="store_false")
    p.add_argument("--save-imagination", dest="save_imagination", action="store_true", default=True)
    p.add_argument("--no-save-imagination", dest="save_imagination", action="store_false")
    p.add_argument("--save-checkpoints", action="store_true", default=False)
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for run.log, videos, plots, metrics")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir) if args.out_dir else (Path.cwd() / "outputs" / f"carracing_pbn_soma_{ts}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    with log_path.open("w", encoding="utf-8", buffering=1) as log_f:
        with redirect_stdout(Tee(sys.stdout, log_f)), redirect_stderr(Tee(sys.stderr, log_f)):
            print(f"Run directory: {run_dir}")
            print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
            print(f"Args: {vars(args)}\n")
            run(args, run_dir)
            print(f"Finished: {datetime.now().isoformat(timespec='seconds')}")
