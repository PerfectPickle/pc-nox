r"""soma/pbn_bridge.py

PBN + SOMA Bridge: Composes `PredictiveBrainNetwork` (single-pass $O(1)$ local
perceptual encoder + Online SIGReg) with `SomaModel` (Direct-Rotation
Complex-Oscillatory Delta-SSM + Heteroscedastic Epistemic Ensemble + Robust
gHGF Meta-Filter + Fisher Slow-EMA Anchor + Coverage Snippet Replay + CRN
Latent EFE Planning).

Clean division of labor:
  1. **PBN (Perception & Representation):** Maps raw high-D visual frames (e.g.
     `(3, 42, 42)` RGB) or vector observations into isotropic, collapse-free
     Online-SIGReg latents in a single local-gradient pass (zero VFE settling).
  2. **SOMA Sensory gHGF Meta-Filter (Closed-Loop Protection):** Monitors PBN's
     sensory prediction residuals $x_t - \hat{x}_{t|t-1}$ with Mehra lag-1
     autocovariance VOPE/NOPE separation BEFORE updating PBN weights:
       * On **Noisy-TV / sensor corruption** (NOPE $\uparrow$): drops
         `pbn_plasticity_gain` down toward `0.15` to protect PBN conv filters!
       * On **visual regime shift / domain shift** (VOPE $\uparrow$): boosts
         `pbn_plasticity_gain` and relaxes PBN's continual anchor for rapid
         adaptation!
  3. **SOMA (Latent Dynamics, Lifelong Memory & Active Inference):** Consumes
     PBN's compact top-level latent (plus optional `extra_modal` vectors such as
     proprioception or frozen DINOv3 embeddings for multimodality) and performs
     zero-BPTT local online temporal modeling, continual snippet consolidation,
     and fast $O(1)$-branched CRN latent-space EFE planning!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from pc_nox.models.pbn import (
    OnlineTickState,
    PredictiveBrainNetwork,
    init_online_tick_state,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config
from pc_nox.models.pbn.state import PbnState, PbnStepOutputs

from .continual import (
    ContinualAnchorConfig,
    SlowEmaAnchorState,
    apply_anchored_update,
    init_continual_anchor,
)
from .ghgf import (
    GhgfConfig,
    GhgfState,
    init_ghgf_state,
    pool_residuals_for_ghgf,
    step_ghgf,
)
from .world_model import (
    SomaConfig,
    SomaContinuousPlanResult,
    SomaDiscretePlanResult,
    SomaEfeWeights,
    SomaModel,
    SomaRollout,
    SomaRuntimeState,
    init_soma_runtime,
    plan_soma_continuous_efe,
    plan_soma_discrete_efe,
    reset_soma_episode,
    soma_online_step,
)


@dataclass(frozen=True)
class PbnSomaConfig:
    """Configuration for the composed `PBN + SOMA` online agentic system.

    Attributes:
        latent_levels: Canonical PBN level indices (non-negative ints) whose
            spatially pooled `encoder_outputs` are concatenated as SOMA's perceptual
            input (e.g., `(3, 4)` for top dense levels of a 5-level visual PBN).
        extra_modal_dim: Optional dimension of auxiliary modality embeddings
            (e.g., proprioception, audio, or frozen DINOv3 features) concatenated
            alongside PBN's latent before entering SOMA.
        use_ghgf_pbn_gating: If True, SOMA's sensory gHGF meta-filter gates PBN's
            online weight update (`plasticity_gain`) and anchor stiffness
            (`anchor_relax`), protecting conv filters from Noisy-TV bursts while
            accelerating adaptation on true visual regime shifts.
        sensory_ghgf_channels: Number of pooled channels $K$ for sensory gHGF.
        pbn_ema_decay: Slow-EMA decay for PBN's Fisher continual anchor.
        pbn_anchor_strength: Proximal Fisher anchor pull on PBN weights (`0.0` disables).
        pbn_regen_strength: Gentle regenerative plasticity pull on PBN weights.
        pbn_anchor_warmup: Warmup ticks before PBN continual anchor activates.
        soma_config: Underlying `SomaConfig` for the latent world model.
    """

    latent_levels: Tuple[int, ...]
    soma_config: SomaConfig
    extra_modal_dim: int = 0
    use_ghgf_pbn_gating: bool = True
    sensory_ghgf_channels: int = 4
    pbn_ema_decay: float = 0.998
    pbn_anchor_strength: float = 0.02
    pbn_regen_strength: float = 5e-5
    pbn_anchor_warmup: int = 200


class PbnSomaState(eqx.Module):
    """Complete pure-JAX runtime state for a composed `PBN + SOMA` online system."""

    pbn_tick_state: OnlineTickState
    pbn_opt_state: Any
    pbn_anchor: SlowEmaAnchorState
    sensory_ghgf: GhgfState
    soma_runtime: SomaRuntimeState
    last_z_pbn: Array       # (soma_config.obs_dim,)
    last_obs_err: Array     # (*pbn.config.input_shape,)
    last_obs_pred: Array    # (*pbn.config.input_shape,)
    steps: Array            # () int32


class PbnSomaBundle(NamedTuple):
    """Turnkey initialized `(pbn_model, soma_model, state, pbn_optim, soma_optim, config)`."""

    pbn_model: PredictiveBrainNetwork
    soma_model: SomaModel
    state: PbnSomaState
    pbn_optim: optax.GradientTransformation
    soma_optim: optax.GradientTransformation
    config: PbnSomaConfig


def resolve_pbn_latent_levels(
    pbn_model: PredictiveBrainNetwork,
    latent_levels: Optional[Sequence[int]] = None,
) -> Tuple[int, ...]:
    """Resolve canonical non-negative PBN level indices for SOMA's latent input.

    Defaults to all trailing 1-D dense levels (e.g., `(3, 4)` on a 5-level visual
    PBN), or `(n_levels - 1,)` if all levels are 3-D spatial.
    """
    n_lvl = pbn_model.config.n_levels
    if latent_levels is not None:
        resolved = tuple(int(i) % n_lvl for i in latent_levels)
        if not resolved:
            raise ValueError("latent_levels must not be empty")
        return resolved
    dense_tail = []
    for i in range(n_lvl - 1, -1, -1):
        if len(pbn_model.config.level_specs[i].out_shape) == 1:
            dense_tail.append(i)
        else:
            break
    if dense_tail:
        return tuple(reversed(dense_tail))
    return (n_lvl - 1,)


def compute_pbn_latent_dim(
    pbn_model: PredictiveBrainNetwork,
    latent_levels: Sequence[int],
    extra_modal_dim: int = 0,
) -> int:
    """Compute exact 1-D dimension of the multimodal latent vector fed to SOMA."""
    dim = 0
    for idx in latent_levels:
        shp = pbn_model.config.level_specs[int(idx)].out_shape
        dim += int(shp[0])  # spatial maps are channel-mean pooled; 1-D vectors pass directly
    return dim + int(extra_modal_dim)


def extract_pbn_soma_latent(
    pbn_out: PbnStepOutputs,
    latent_levels: Sequence[int],
    *,
    extra_modal: Optional[Array] = None,
    rms_normalize: bool = True,
) -> Array:
    """Extract compact, RMS-normalized 1-D multimodal latent from PBN outputs.

    Uses `encoder_outputs[l]` (pure Online-SIGReg perceptual features) spatially
    averaged if 3-D, concatenated with optional `extra_modal` embeddings (e.g.,
    proprioception or frozen DINOv3 tokens).
    """
    parts = []
    for idx in latent_levels:
        e_l = jnp.asarray(pbn_out.encoder_outputs[int(idx)], dtype=jnp.float32)
        if e_l.ndim == 3:
            e_l = jnp.mean(e_l, axis=(1, 2))
        else:
            e_l = jnp.reshape(e_l, (-1,))
        if rms_normalize:
            rms = jnp.sqrt(jnp.mean(e_l * e_l) + jnp.asarray(1e-4, dtype=jnp.float32))
            e_l = e_l / rms
        parts.append(e_l)

    if extra_modal is not None:
        em = jnp.reshape(jnp.asarray(extra_modal, dtype=jnp.float32), (-1,))
        if rms_normalize and em.size > 0:
            rms_e = jnp.sqrt(jnp.mean(em * em) + jnp.asarray(1e-4, dtype=jnp.float32))
            em = em / rms_e
        parts.append(em)

    return jnp.concatenate(parts, axis=0)


def build_pbn_soma_system(
    obs_shape: Union[int, Tuple[int, ...]],
    *,
    stage_shapes: Optional[Sequence[Tuple[int, ...]]] = None,
    action_dim: int = 0,
    intero_dim: int = 0,
    extra_modal_dim: int = 0,
    latent_levels: Optional[Sequence[int]] = None,
    # PBN encoder settings
    sigreg_mode: str = "hybrid",
    sigreg_weight: float = 0.05,
    memory_kind: str = "dpc_cgc",
    conv_decoder_kind: str = "conv_upsample",
    enable_precision: bool = False,
    prior_merge: str = "pass_through",
    enable_eligibility_traces: bool = True,
    highway_alpha: float = 0.1,
    dropout_rate: float = 0.0,
    pbn_lr: float = 5e-4,
    pbn_weight_decay: float = 1e-4,
    pbn_grad_clip: float = 5.0,
    use_ghgf_pbn_gating: bool = True,
    pbn_anchor_strength: float = 0.02,
    pbn_anchor_warmup: int = 200,
    # SOMA world model settings
    soma_latent_dim: Optional[int] = None,
    soma_num_modes: int = 16,
    soma_state_channels: int = 32,
    soma_mimo_rank: int = 1,
    soma_n_ensemble: int = 4,
    soma_head_hidden: int = 64,
    soma_trace_mode: str = "fast_local",
    soma_anchor_strength: float = 0.05,
    soma_replay_every: int = 8,
    soma_replay_capacity: int = 128,
    soma_snippet_len: int = 4,
    soma_lr: float = 2e-3,
    soma_weight_decay: float = 1e-4,
    soma_grad_clip: float = 5.0,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> PbnSomaBundle:
    """One-call turnkey builder composing PBN (Online-SIGReg perception) + SOMA (latent world model)."""
    k_pbn, k_soma = jr.split(key, 2)
    in_shape = (int(obs_shape),) if isinstance(obs_shape, int) else tuple(int(d) for d in obs_shape)
    eff_sigreg = sigreg_mode if len(in_shape) == 3 else ("ema" if sigreg_mode == "hybrid" else sigreg_mode)

    pbn_cfg = make_agentic_pbn_config(
        in_shape,
        stage_shapes=stage_shapes,
        action_dim=action_dim,
        intero_dim=intero_dim,
        sigreg_mode=eff_sigreg,
        sigreg_weight=sigreg_weight,
        memory_kind=memory_kind,
        conv_decoder_kind=conv_decoder_kind,
        enable_precision=enable_precision,
        prior_merge=prior_merge,
        enable_eligibility_traces=enable_eligibility_traces,
        highway_alpha=highway_alpha,
        dropout_rate=dropout_rate,
    )
    pbn_model = PredictiveBrainNetwork(pbn_cfg, key=k_pbn)
    resolved_lvls = resolve_pbn_latent_levels(pbn_model, latent_levels)
    soma_in_dim = compute_pbn_latent_dim(pbn_model, resolved_lvls, extra_modal_dim=extra_modal_dim)

    soma_cfg = SomaConfig(
        obs_dim=soma_in_dim,
        latent_dim=soma_latent_dim,
        action_dim=action_dim,
        intero_dim=intero_dim,
        num_modes=soma_num_modes,
        state_channels=soma_state_channels,
        mimo_rank=soma_mimo_rank,
        n_ensemble=soma_n_ensemble,
        head_hidden_dim=soma_head_hidden,
        trace_mode=soma_trace_mode,
        anchor_strength=soma_anchor_strength,
        replay_every=soma_replay_every,
        replay_capacity=soma_replay_capacity,
        snippet_len=soma_snippet_len,
    )
    soma_model = SomaModel(soma_cfg, key=k_soma)

    pbn_optim = optax.chain(
        optax.clip_by_global_norm(float(pbn_grad_clip)),
        optax.adamw(float(pbn_lr), weight_decay=float(pbn_weight_decay)),
    )
    soma_optim = optax.chain(
        optax.clip_by_global_norm(float(soma_grad_clip)),
        optax.adamw(float(soma_lr), weight_decay=float(soma_weight_decay)),
    )

    bridge_cfg = PbnSomaConfig(
        latent_levels=resolved_lvls,
        soma_config=soma_cfg,
        extra_modal_dim=int(extra_modal_dim),
        use_ghgf_pbn_gating=bool(use_ghgf_pbn_gating),
        pbn_anchor_strength=float(pbn_anchor_strength),
        pbn_anchor_warmup=int(pbn_anchor_warmup),
    )

    sensory_ghgf_cfg = GhgfConfig(num_channels=int(bridge_cfg.sensory_ghgf_channels))
    state = PbnSomaState(
        pbn_tick_state=init_online_tick_state(pbn_model),
        pbn_opt_state=pbn_optim.init(eqx.filter(pbn_model, eqx.is_inexact_array)),
        pbn_anchor=init_continual_anchor(pbn_model),
        sensory_ghgf=init_ghgf_state(sensory_ghgf_cfg),
        soma_runtime=init_soma_runtime(soma_model, soma_optim),
        last_z_pbn=jnp.zeros((soma_in_dim,), dtype=jnp.float32),
        last_obs_err=jnp.zeros(in_shape, dtype=jnp.float32),
        last_obs_pred=jnp.zeros(in_shape, dtype=jnp.float32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )
    return PbnSomaBundle(
        pbn_model=pbn_model,
        soma_model=soma_model,
        state=state,
        pbn_optim=pbn_optim,
        soma_optim=soma_optim,
        config=bridge_cfg,
    )


def reset_pbn_soma_episode(
    pbn_model: PredictiveBrainNetwork,
    soma_model: SomaModel,
    state: PbnSomaState,
) -> PbnSomaState:
    """Cleanly reset episodic states in BOTH PBN and SOMA while preserving all
    learned weights, Online SIGReg statistics, Fisher anchors, and replay memory!"""
    old_pbn_st = state.pbn_tick_state.pbn_state
    zero_pbn = pbn_model.init_state()
    # Keep learned Online SIGReg running statistics across episodes!
    reset_pbn_st = PbnState(
        priors=zero_pbn.priors,
        memories=zero_pbn.memories,
        sigreg_states=old_pbn_st.sigreg_states,
        log_precisions=zero_pbn.log_precisions,
    )
    new_tick = OnlineTickState(
        pbn_state=reset_pbn_st,
        prev_x=jnp.zeros_like(state.pbn_tick_state.prev_x),
        has_prev=jnp.asarray(False),
        prev_control=(
            None
            if state.pbn_tick_state.prev_control is None
            else jnp.zeros_like(state.pbn_tick_state.prev_control)
        ),
        eligibility_traces=(
            None
            if state.pbn_tick_state.eligibility_traces is None
            else pbn_model.zero_eligibility_state()
        ),
    )
    return eqx.tree_at(
        lambda s: (s.pbn_tick_state, s.soma_runtime, s.last_z_pbn, s.last_obs_err, s.last_obs_pred),
        state,
        (
            new_tick,
            reset_soma_episode(soma_model, state.soma_runtime),
            jnp.zeros_like(state.last_z_pbn),
            jnp.zeros_like(state.last_obs_err),
            jnp.zeros_like(state.last_obs_pred),
        ),
    )


def pbn_soma_online_step(
    pbn_model: PredictiveBrainNetwork,
    soma_model: SomaModel,
    state: PbnSomaState,
    x_t: Array,
    pbn_optim: optax.GradientTransformation,
    soma_optim: optax.GradientTransformation,
    config: PbnSomaConfig,
    *,
    action_prev: Optional[Array] = None,
    intero_t: Optional[Array] = None,
    extra_modal: Optional[Array] = None,
    dt: Union[float, Array] = 1.0,
    done: Union[bool, Array] = False,
    learn_pbn: bool = True,
    learn_soma: bool = True,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[PredictiveBrainNetwork, SomaModel, PbnSomaState, Dict[str, Array]]:
    r"""Execute one strictly local, $B=1, T=1$ online tick of `PBN + SOMA` (zero BPTT!).

    Dataflow:
      1. Compute PBN prior sensory error $e_0 = x_t - \hat{x}_{t|t-1}$ and step
         SOMA's sensory gHGF meta-filter BEFORE updating PBN weights.
      2. Run PBN's exact local-gradient online tick (`control_timing="transition"`
         + exact `dpc_cgc` e-prop traces), gating PBN's update via sensory gHGF's
         `plasticity_gain` and Fisher Slow-EMA continual anchor!
      3. Extract RMS-normalized multimodal latent `z_pbn` from PBN's Online-SIGReg
         encoder outputs (+ optional `extra_modal`).
      4. Advance `SomaModel` online on `(z_pbn, action_prev, intero_t)` with local
         traced `OscillatoryDeltaSSM`, ensemble NLL, latent gHGF, and snippet CLS!
      5. Cleanly reset episodic buffers if `done=True` (zero cross-episode leak).
    """
    k_pbn, k_soma = jr.split(key, 2)
    x_arr = jnp.asarray(x_t, dtype=jnp.float32)
    tick_in = state.pbn_tick_state
    has_prev = tick_in.has_prev

    # ------------------------------------------------------------------ #
    # 1. Sensory gHGF Meta-Filter (evaluates Noisy-TV vs Visual Shift BEFORE PBN update!)
    # ------------------------------------------------------------------ #
    prior_obs_hat = jax.lax.stop_gradient(tick_in.pbn_state.priors[0])
    obs_err_prior = x_arr - prior_obs_hat
    obs_mse = jnp.mean(obs_err_prior ** 2)

    s_ghgf_cfg = GhgfConfig(num_channels=int(config.sensory_ghgf_channels))
    pooled_obs_err = pool_residuals_for_ghgf(obs_err_prior, s_ghgf_cfg.num_channels)
    s_ghgf_res = step_ghgf(state.sensory_ghgf, pooled_obs_err, s_ghgf_cfg, dt=dt)
    sensory_ghgf_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(has_prev, a, b), s_ghgf_res.state, state.sensory_ghgf
    )
    pbn_pg = (
        jnp.mean(s_ghgf_res.plasticity_gain)
        if config.use_ghgf_pbn_gating
        else jnp.asarray(1.0, dtype=jnp.float32)
    )
    pbn_relax = (
        jnp.mean(s_ghgf_res.anchor_relax)
        if config.use_ghgf_pbn_gating
        else jnp.asarray(0.0, dtype=jnp.float32)
    )

    # ------------------------------------------------------------------ #
    # 2. Local-Gradient PBN Online Tick (transition timing + exact e-prop traces!)
    # ------------------------------------------------------------------ #
    state_in = jax.lax.stop_gradient(tick_in.pbn_state)
    prev_x = jax.lax.stop_gradient(tick_in.prev_x)
    d_act = int(pbn_model.config.action_dim)
    u_zero = jnp.zeros((d_act,), dtype=x_arr.dtype) if d_act > 0 else None
    u_trans = (
        None
        if d_act == 0
        else (
            u_zero
            if action_prev is None
            else jax.lax.stop_gradient(jnp.reshape(jnp.asarray(action_prev, dtype=x_arr.dtype), (d_act,)))
        )
    )
    use_pbn_traces = bool(
        pbn_model.config.enable_eligibility_traces and tick_in.eligibility_traces is not None
    )
    dh_probes0 = (
        tuple(
            jnp.zeros_like(state_in.memories[i]) if getattr(lvl.memory, "supports_trace", False) else None
            for i, lvl in enumerate(pbn_model.levels)
        )
        if use_pbn_traces
        else None
    )

    def _pbn_loss_fn(m_and_probes):
        m, probes = m_and_probes
        k_prev, k_curr, k_loss = jr.split(k_pbn, 3)
        state_mid, out_prev, trace_infos = m._step_internal(
            prev_x,
            state_in,
            control_input=u_trans,
            dh_probes=probes,
            key=k_prev,
            inference=False,
            batch_axis_name=None,
        )
        state_for_curr = jax.tree_util.tree_map(
            lambda a, b: jnp.where(has_prev, a, b), state_mid, state_in
        )
        _, out_curr, _ = m._step_internal(
            x_arr,
            state_for_curr,
            control_input=u_zero,
            key=k_curr,
            inference=True,
            batch_axis_name=None,
        )
        combined = out_curr._replace(
            encoder_outputs=out_prev.encoder_outputs,
            memory_outputs=out_prev.memory_outputs,
            td_inputs=out_prev.td_inputs,
            posteriors=out_prev.posteriors,
            online_reg_losses=out_prev.online_reg_losses,
            memory_aux_losses=out_prev.memory_aux_losses,
            intero_pred=out_prev.intero_pred,
        )
        total_loss, pbn_metrics = m.compute_losses(
            combined,
            score_initial_step=True,
            intero_target=intero_t,
            key=k_loss,
        )
        gated_loss = jnp.where(has_prev, total_loss, jnp.asarray(0.0, dtype=total_loss.dtype))
        return gated_loss, (state_mid, pbn_metrics, out_curr, trace_infos)

    (pbn_loss, (state_mid, pbn_metrics, out_curr, trace_infos)), (pbn_grads, dh_grads) = (
        eqx.filter_value_and_grad(_pbn_loss_fn, has_aux=True)((pbn_model, dh_probes0))
    )

    traces_next = tick_in.eligibility_traces
    if use_pbn_traces:
        traces_prev = tick_in.eligibility_traces
        traces_cand = pbn_model.update_eligibility_state(traces_prev, trace_infos)
        traces_next = jax.tree_util.tree_map(
            lambda a, b: jnp.where(has_prev, a, b) if a is not None else None,
            traces_cand,
            traces_prev,
        )
        where_fns, replacements = [], []
        for i, lvl in enumerate(pbn_model.levels):
            if (
                getattr(lvl.memory, "supports_trace", False)
                and traces_prev[i] is not None
                and trace_infos[i] is not None
                and dh_grads[i] is not None
            ):
                delta_h = dh_grads[i]
                delta_vec = (
                    delta_h
                    if delta_h.ndim == 1
                    else jnp.sum(delta_h, axis=tuple(range(1, delta_h.ndim)))
                )
                info_i = trace_infos[i]
                keep_bar = (
                    jax.lax.stop_gradient(info_i[0])
                    if len(info_i) == 3
                    else (1.0 - jax.lax.stop_gradient(info_i[0]))
                )
                e_w_prev, e_b_prev = traces_prev[i]
                g_w_live = pbn_grads.levels[i].memory.w_in
                g_b_live = pbn_grads.levels[i].memory.b_in
                where_fns.append(lambda g, idx=i: g.levels[idx].memory.w_in)
                replacements.append(g_w_live + delta_vec[:, None] * (keep_bar[:, None] * e_w_prev))
                where_fns.append(lambda g, idx=i: g.levels[idx].memory.b_in)
                replacements.append(g_b_live + delta_vec * (keep_bar * e_b_prev))
        if where_fns:
            pbn_grads = eqx.tree_at(lambda g: tuple(fn(g) for fn in where_fns), pbn_grads, tuple(replacements))

    pbn_anc_cfg = ContinualAnchorConfig(
        ema_decay=config.pbn_ema_decay,
        anchor_strength=config.pbn_anchor_strength,
        regen_strength=config.pbn_regen_strength,
        warmup_steps=config.pbn_anchor_warmup,
    )
    do_pbn_upd = jnp.asarray(learn_pbn, dtype=jnp.bool_) & has_prev
    pbn_next, pbn_opt_next, pbn_anc_next = apply_anchored_update(
        pbn_model,
        pbn_grads,
        state.pbn_opt_state,
        pbn_optim,
        state.pbn_anchor,
        pbn_anc_cfg,
        plasticity_gain=pbn_pg,
        anchor_relax=pbn_relax,
        consolidate_slow=(pbn_relax < jnp.asarray(0.6, dtype=jnp.float32)),
        should_update=do_pbn_upd,
    )

    pbn_state_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(has_prev, jax.lax.stop_gradient(a), b), state_mid, state_in
    )
    tick_next = OnlineTickState(
        pbn_state=pbn_state_next,
        prev_x=jax.lax.stop_gradient(x_arr),
        has_prev=jnp.asarray(True),
        prev_control=u_trans,
        eligibility_traces=traces_next,
    )

    # ------------------------------------------------------------------ #
    # 3. Extract Multimodal Online-SIGReg Latent & Advance SOMA Online!
    # ------------------------------------------------------------------ #
    z_pbn = jax.lax.stop_gradient(
        extract_pbn_soma_latent(out_curr, config.latent_levels, extra_modal=extra_modal)
    )
    soma_next, soma_rt_next, soma_metrics = soma_online_step(
        soma_model,
        state.soma_runtime,
        z_pbn,
        soma_optim,
        action_prev=action_prev,
        intero_t=intero_t,
        dt=dt,
        done=False,  # handled jointly below so PBN and SOMA reset synchronously
        learn=learn_soma,
        key=k_soma,
    )

    state_next = PbnSomaState(
        pbn_tick_state=tick_next,
        pbn_opt_state=pbn_opt_next,
        pbn_anchor=pbn_anc_next,
        sensory_ghgf=sensory_ghgf_next,
        soma_runtime=soma_rt_next,
        last_z_pbn=z_pbn,
        last_obs_err=jax.lax.stop_gradient(obs_err_prior),
        last_obs_pred=prior_obs_hat,
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )

    is_done = jnp.asarray(done, dtype=jnp.bool_)
    state_reset = reset_pbn_soma_episode(pbn_next, soma_next, state_next)
    state_out = jax.tree_util.tree_map(
        lambda a, b: jnp.where(is_done, a, b) if eqx.is_array(a) else a,
        state_reset,
        state_next,
    )

    metrics = {
        "pbn_loss": pbn_loss,
        "obs_mse": jnp.where(has_prev, obs_mse, jnp.asarray(0.0, dtype=jnp.float32)),
        "pbn_plasticity_gain": pbn_pg,
        "pbn_anchor_relax": pbn_relax,
        "sensory_ghgf_vol": jnp.mean(sensory_ghgf_next.mu_v),
        "sensory_ghgf_noise": jnp.mean(sensory_ghgf_next.mu_n),
        "soma_loss": soma_metrics["loss"],
        "soma_lat_mse": soma_metrics["pred_mse"],
        "soma_epistemic_var": soma_metrics["epistemic_var"],
        "soma_aleatoric_var": soma_metrics["aleatoric_var"],
        "soma_deliberation": soma_metrics["deliberation_drive"],
        "soma_replay_loss": soma_metrics["replay_loss"],
    }
    return pbn_next, soma_next, state_out, metrics


def plan_pbn_soma_discrete_efe(
    soma_model: SomaModel,
    state: PbnSomaState,
    *,
    num_actions: int,
    horizon: int = 4,
    beta: float = 4.0,
    habit_logits: Optional[Array] = None,
    latent_preference: Optional[Array] = None,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 2.0,
    risk_fn: Optional[Callable[[SomaRollout], Array]] = None,
    weights: SomaEfeWeights = SomaEfeWeights(),
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> SomaDiscretePlanResult:
    """Plan discrete actions via SOMA's $O(1)$-branched CRN Latent EFE planner on PBN latents."""
    return plan_soma_discrete_efe(
        soma_model,
        state.soma_runtime.ssm_state,
        state.last_z_pbn,
        num_actions=num_actions,
        horizon=horizon,
        beta=beta,
        habit_logits=habit_logits,
        latent_preference=latent_preference,
        intero_preference=intero_preference,
        intero_pref_precision=intero_pref_precision,
        risk_fn=risk_fn,
        weights=weights,
        key=key,
    )


def plan_pbn_soma_continuous_efe(
    soma_model: SomaModel,
    state: PbnSomaState,
    *,
    horizon: int = 5,
    n_samples: int = 32,
    n_iters: int = 2,
    temperature: float = 0.5,
    action_low: Union[float, Array] = -1.0,
    action_high: Union[float, Array] = 1.0,
    init_mean: Optional[Array] = None,
    init_std: Union[float, Array] = 0.4,
    latent_preference: Optional[Array] = None,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 2.0,
    risk_fn: Optional[Callable[[SomaRollout], Array]] = None,
    weights: SomaEfeWeights = SomaEfeWeights(),
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> SomaContinuousPlanResult:
    """Plan continuous actions via SOMA's bounded CRN-MPPI Latent EFE planner on PBN latents."""
    return plan_soma_continuous_efe(
        soma_model,
        state.soma_runtime.ssm_state,
        state.last_z_pbn,
        horizon=horizon,
        n_samples=n_samples,
        n_iters=n_iters,
        temperature=temperature,
        action_low=action_low,
        action_high=action_high,
        init_mean=init_mean,
        init_std=init_std,
        latent_preference=latent_preference,
        intero_preference=intero_preference,
        intero_pref_precision=intero_pref_precision,
        risk_fn=risk_fn,
        weights=weights,
        key=key,
    )
