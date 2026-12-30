"""pbn/runners.py

JIT-compiled online single-tick ($B=1, T=1$), chunked streaming, batched
sequence, and representation-extraction runners for ``PredictiveBrainNetwork``.

Supports:
  * Optional external action/control inputs (`control_input` / `control_inputs`),
  * Optional top-down `attention_gains` & `intero_target`,
  * Exact local e-prop / tPC-E eligibility traces on CGC / DPC-CGC memory cells
    when `model.config.enable_eligibility_traces=True` (zero BPTT!).
"""

import warnings
from typing import Dict, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from .model import AttentionGains, PredictiveBrainNetwork
from .state import OnlineTickState, PbnSequenceOutputs, PbnState


def zero_states(model_or_config, batch_size: Optional[int] = None) -> PbnState:
    """Build an initial ``PbnState`` (unbatched if ``batch_size is None``, else batched)."""
    config = getattr(model_or_config, "config", model_or_config)
    base = PredictiveBrainNetwork.zero_activities(config)
    if batch_size is None:
        return base
    return jax.tree_util.tree_map(
        lambda z: jnp.broadcast_to(z[None, ...], (batch_size,) + z.shape).copy(), base
    )


def _forward_batch(
    model: PredictiveBrainNetwork,
    x_seq: Array,
    state_init: Optional[PbnState],
    key: Optional[PRNGKeyArray],
    inference: bool,
    control_inputs: Optional[Array] = None,
    attention_gains: Optional[AttentionGains] = None,
) -> Tuple[PbnState, PbnSequenceOutputs]:
    """Run `model.forward_sequence` over a batch `(B, T, *input_shape)` under `vmap`."""
    batch_size = x_seq.shape[0]
    state0 = zero_states(model, batch_size) if state_init is None else state_init
    if key is not None and not inference:
        batch_keys = jr.split(key, batch_size)
        return jax.vmap(
            lambda xb, sb, cb, kb: model.forward_sequence(
                xb,
                state_init=sb,
                control_inputs=cb,
                attention_gains=attention_gains,
                key=kb,
                inference=False,
                batch_axis_name="batch",
            ),
            axis_name="batch",
        )(x_seq, state0, control_inputs, batch_keys)
    return jax.vmap(
        lambda xb, sb, cb: model.forward_sequence(
            xb,
            state_init=sb,
            control_inputs=cb,
            attention_gains=attention_gains,
            key=None,
            inference=True,
            batch_axis_name="batch",
        ),
        axis_name="batch",
    )(x_seq, state0, control_inputs)


def make_train_step(
    param_optim: optax.GradientTransformation,
    *,
    score_initial_step: bool = False,
    return_outputs: bool = False,
):
    """Build a JIT-compiled batched sequence training step for a PBN."""

    @eqx.filter_jit
    def train_step(
        model: PredictiveBrainNetwork,
        opt_state: optax.OptState,
        x_seq: Array,
        *,
        key: PRNGKeyArray,
        state_prev: Optional[PbnState] = None,
        control_inputs: Optional[Array] = None,
        attention_gains: Optional[AttentionGains] = None,
        intero_target: Optional[Array] = None,
    ):
        def loss_fn(m: PredictiveBrainNetwork):
            k_fwd, k_loss = jr.split(key, 2)
            state_final, outputs = _forward_batch(
                m,
                x_seq,
                state_prev,
                key=k_fwd,
                inference=False,
                control_inputs=control_inputs,
                attention_gains=attention_gains,
            )
            total_loss, metrics = m.compute_losses(
                outputs,
                score_initial_step=score_initial_step,
                attention_gains=attention_gains,
                intero_target=intero_target,
                key=k_loss,
            )
            return total_loss, (state_final, metrics, outputs if return_outputs else None)

        (_, (state_final, metrics, outputs)), grads = eqx.filter_value_and_grad(
            loss_fn, has_aux=True
        )(model)
        params = eqx.filter(model, eqx.is_array)
        updates, opt_state = param_optim.update(grads, opt_state, params)
        model = eqx.apply_updates(model, updates).postprocess_params()
        return model, opt_state, state_final, metrics, outputs

    return train_step


def make_eval_step(
    *,
    score_initial_step: bool = False,
    inference: bool = True,
    return_outputs: bool = True,
):
    """Build a JIT-compiled batched evaluation step (no parameter updates)."""

    @eqx.filter_jit
    def eval_step(
        model: PredictiveBrainNetwork,
        x_seq: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        state_prev: Optional[PbnState] = None,
        control_inputs: Optional[Array] = None,
        attention_gains: Optional[AttentionGains] = None,
        intero_target: Optional[Array] = None,
    ):
        state_final, outputs = _forward_batch(
            model,
            x_seq,
            state_prev,
            key=key,
            inference=inference,
            control_inputs=control_inputs,
            attention_gains=attention_gains,
        )
        _, metrics = model.compute_losses(
            outputs,
            score_initial_step=score_initial_step,
            attention_gains=attention_gains,
            intero_target=intero_target,
        )
        return state_final, metrics, (outputs if return_outputs else None)

    return eval_step


def init_online_tick_state(model_or_config) -> OnlineTickState:
    """Initialise an unbatched ``OnlineTickState`` for ``make_online_tick``."""
    config = getattr(model_or_config, "config", model_or_config)
    model = model_or_config if isinstance(model_or_config, PredictiveBrainNetwork) else None
    prev_ctrl = jnp.zeros((config.action_dim,), dtype=jnp.float32) if config.action_dim > 0 else None
    traces = (
        model.zero_eligibility_state()
        if (model is not None and config.enable_eligibility_traces)
        else None
    )
    return OnlineTickState(
        pbn_state=zero_states(config, batch_size=None),
        prev_x=jnp.zeros(config.input_shape, dtype=jnp.float32),
        has_prev=jnp.asarray(False),
        prev_control=prev_ctrl,
        eligibility_traces=traces,
    )


def make_online_tick(
    param_optim: optax.GradientTransformation,
    *,
    return_outputs: bool = False,
    return_prev_outputs: bool = False,
    return_curr_state: bool = False,
    control_timing: str = "prev_step",
):
    """Build a JIT-compiled true $B=1, T=1$ online single-tick learning step.

    Supports:
      * Optional ``control_input`` (actions) and ``intero_target`` (homeostatic signals),
      * Optional top-down ``attention_gains`` and external ``memory_priors``,
      * Exact local e-prop / tPC-E eligibility trace updates when
        ``model.config.enable_eligibility_traces=True`` (zero BPTT!),
      * ``control_timing="prev_step"`` (default): ``control_input`` at tick $t$ is
        action $u_t$ taken at $x_t$ (so cached ``prev_control`` $= u_{t-1}$ drove
        $x_{t-1} \\to x_t$).
      * ``control_timing="transition"`` (standard RL / Active Inference loop):
        ``control_input`` at tick $t$ is action $u_{t-1}$ that just caused
        $x_{t-1} \\to x_t$ (arriving alongside $x_t$ before $u_t$ is chosen).
    """
    if control_timing not in ("prev_step", "transition"):
        raise ValueError(
            f"control_timing must be 'prev_step' or 'transition', got {control_timing!r}"
        )

    @eqx.filter_jit
    def online_tick(
        model: PredictiveBrainNetwork,
        opt_state: optax.OptState,
        x_t: Array,
        tick_state: OnlineTickState,
        *,
        key: PRNGKeyArray,
        control_input: Optional[Array] = None,
        attention_gains: Optional[AttentionGains] = None,
        intero_target: Optional[Array] = None,
        memory_priors=None,
        memory_priors_curr=None,
    ):
        for lvl_spec in model.config.level_specs:
            p_loss = lvl_spec.prior_loss if lvl_spec.prior_loss is not None else model.config.prior_loss
            e_reg = lvl_spec.encoder_reg if lvl_spec.encoder_reg is not None else model.config.encoder_reg
            if p_loss == "cpc" and float(lvl_spec.prior_loss_weight) > 0.0:
                warnings.warn(
                    f"Level {lvl_spec.name!r} uses batch-only prior_loss='cpc' inside B=1, T=1 "
                    "make_online_tick where it evaluates to 0. Use 'mse' + online SIGReg instead.",
                    UserWarning,
                    stacklevel=2,
                )
            if e_reg in ("variance", "covariance") and float(lvl_spec.encoder_reg_weight) > 0.0:
                warnings.warn(
                    f"Level {lvl_spec.name!r} uses batch-only encoder_reg={e_reg!r} inside B=1, T=1 "
                    "make_online_tick where it evaluates to 0. "
                    "Use an online SIGReg variant ('online_sigreg_ema' or 'online_sigreg_reservoir') instead.",
                    UserWarning,
                    stacklevel=2,
                )

        state_in = jax.lax.stop_gradient(tick_state.pbn_state)
        prev_x = jax.lax.stop_gradient(tick_state.prev_x)
        prev_ctrl = (
            None
            if tick_state.prev_control is None
            else jax.lax.stop_gradient(tick_state.prev_control)
        )
        u_zero = (
            None
            if model.config.action_dim == 0
            else jnp.zeros((model.config.action_dim,), dtype=x_t.dtype)
        )
        ctrl_in = (
            None
            if model.config.action_dim == 0
            else (
                u_zero
                if control_input is None
                else jax.lax.stop_gradient(jnp.reshape(control_input, (model.config.action_dim,)))
            )
        )
        if control_timing == "transition":
            u_trans = ctrl_in
            u_curr = u_zero
        else:
            u_trans = prev_ctrl
            u_curr = ctrl_in

        has_prev = tick_state.has_prev
        use_traces = bool(model.config.enable_eligibility_traces and tick_state.eligibility_traces is not None)

        dh_probes0 = (
            tuple(
                jnp.zeros_like(state_in.memories[i]) if getattr(lvl.memory, "supports_trace", False) else None
                for i, lvl in enumerate(model.levels)
            )
            if use_traces
            else None
        )

        def loss_fn(m_and_probes):
            m, probes = m_and_probes
            k_prev, k_curr, k_loss = jr.split(key, 3)
            state_mid, out_prev, trace_infos = m._step_internal(
                prev_x,
                state_in,
                control_input=u_trans,
                memory_priors=memory_priors,
                attention_gains=attention_gains,
                dh_probes=probes,
                key=k_prev,
                inference=False,
                batch_axis_name=None,
            )
            state_for_curr = jax.tree_util.tree_map(
                lambda a, b: jnp.where(has_prev, a, b),
                state_mid,
                state_in,
            )
            state_after_curr, out_curr, _ = m._step_internal(
                x_t,
                state_for_curr,
                control_input=u_curr,
                memory_priors=memory_priors_curr,
                attention_gains=attention_gains,
                key=k_curr,
                inference=True,
                batch_axis_name=None,
            )
            combined_out = out_curr._replace(
                encoder_outputs=out_prev.encoder_outputs,
                memory_outputs=out_prev.memory_outputs,
                td_inputs=out_prev.td_inputs,
                posteriors=out_prev.posteriors,
                online_reg_losses=out_prev.online_reg_losses,
                memory_aux_losses=out_prev.memory_aux_losses,
                intero_pred=out_prev.intero_pred,
            )
            total_loss, metrics = m.compute_losses(
                combined_out,
                score_initial_step=True,
                attention_gains=attention_gains,
                intero_target=intero_target,
                key=k_loss,
            )
            gated_loss = jnp.where(has_prev, total_loss, jnp.asarray(0.0, dtype=total_loss.dtype))
            gated_metrics = jax.tree_util.tree_map(
                lambda v: jnp.where(has_prev, v, jnp.zeros_like(v)), metrics
            )
            if return_curr_state:
                out_ret = (
                    (out_curr, out_prev, jax.lax.stop_gradient(state_after_curr))
                    if (return_outputs and return_prev_outputs)
                    else ((out_curr, jax.lax.stop_gradient(state_after_curr)) if return_outputs else jax.lax.stop_gradient(state_after_curr))
                )
            else:
                out_ret = (
                    (out_curr, out_prev)
                    if (return_outputs and return_prev_outputs)
                    else (out_curr if return_outputs else None)
                )
            return gated_loss, (state_mid, gated_metrics, out_ret, trace_infos)

        (_, (state_mid, metrics, out_curr, trace_infos)), (grads, dh_grads) = eqx.filter_value_and_grad(
            loss_fn, has_aux=True
        )((model, dh_probes0))

        # Exact local e-prop / tPC-E eligibility trace augmentation on traceable memory cells:
        # Keeps the exact live step-(t-1) gradient (preserving full spatial outer products on
        # 3-D conv maps!) and adds the strictly historical traced component
        # `delta_vec * (keep_bar * E_{t-2})`. For 1-D cells this equals `delta_vec * E_{t-1}`
        # identically, while also honouring DPC `eff_keep = clip((1 - g) * mod_gain, 0, 0.995)`.
        traces_next = tick_state.eligibility_traces
        if use_traces:
            traces_prev = tick_state.eligibility_traces
            traces_cand = model.update_eligibility_state(traces_prev, trace_infos)
            traces_next = jax.tree_util.tree_map(
                lambda a, b: jnp.where(has_prev, a, b) if a is not None else None,
                traces_cand,
                traces_prev,
            )
            where_fns = []
            replacements = []
            for i, lvl in enumerate(model.levels):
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
                    g_w_live = grads.levels[i].memory.w_in
                    g_b_live = grads.levels[i].memory.b_in
                    hist_w = delta_vec[:, None] * (keep_bar[:, None] * e_w_prev)
                    hist_b = delta_vec * (keep_bar * e_b_prev)
                    where_fns.append(lambda g, idx=i: g.levels[idx].memory.w_in)
                    replacements.append(g_w_live + hist_w)
                    where_fns.append(lambda g, idx=i: g.levels[idx].memory.b_in)
                    replacements.append(g_b_live + hist_b)
            if where_fns:
                grads = eqx.tree_at(lambda g: tuple(fn(g) for fn in where_fns), grads, tuple(replacements))

        params = eqx.filter(model, eqx.is_array)
        updates, opt_state_cand = param_optim.update(grads, opt_state, params)
        model_cand = eqx.apply_updates(model, updates).postprocess_params()

        model_next = jax.tree_util.tree_map(
            lambda a, b: jnp.where(has_prev, a, b) if eqx.is_array(a) else a,
            model_cand,
            model,
        )
        opt_state_next = jax.tree_util.tree_map(
            lambda a, b: jnp.where(has_prev, a, b) if eqx.is_array(a) else a,
            opt_state_cand,
            opt_state,
        )
        pbn_state_next = jax.tree_util.tree_map(
            lambda a, b: jnp.where(has_prev, jax.lax.stop_gradient(a), b),
            state_mid,
            state_in,
        )
        next_prev_ctrl = ctrl_in
        tick_state_next = OnlineTickState(
            pbn_state=pbn_state_next,
            prev_x=jax.lax.stop_gradient(x_t),
            has_prev=jnp.asarray(True),
            prev_control=next_prev_ctrl,
            eligibility_traces=traces_next,
        )
        return model_next, opt_state_next, tick_state_next, metrics, out_curr

    return online_tick


def make_online_step(
    param_optim: optax.GradientTransformation,
    *,
    detach_state: bool = True,
    return_outputs: bool = False,
):
    """Build a JIT-compiled streaming / continual-learning chunk step."""
    base_step = make_train_step(
        param_optim, score_initial_step=True, return_outputs=return_outputs
    )

    @eqx.filter_jit
    def online_step(
        model: PredictiveBrainNetwork,
        opt_state: optax.OptState,
        x_chunk: Array,
        state_prev: PbnState,
        *,
        key: PRNGKeyArray,
        control_inputs: Optional[Array] = None,
        attention_gains: Optional[AttentionGains] = None,
        intero_target: Optional[Array] = None,
    ):
        state_in = jax.lax.stop_gradient(state_prev) if detach_state else state_prev
        model, opt_state, state_next, metrics, outputs = base_step(
            model,
            opt_state,
            x_chunk,
            key=key,
            state_prev=state_in,
            control_inputs=control_inputs,
            attention_gains=attention_gains,
            intero_target=intero_target,
        )
        if detach_state:
            state_next = jax.lax.stop_gradient(state_next)
        return model, opt_state, state_next, metrics, outputs

    return online_step


def extract_representations(
    model: PredictiveBrainNetwork,
    x_seq: Array,
    *,
    key: Optional[PRNGKeyArray] = None,
    inference: bool = True,
    state_prev: Optional[PbnState] = None,
    control_inputs: Optional[Array] = None,
) -> Dict[str, Dict[str, Array]]:
    """Extract named per-level encoder, decoder, prediction-error, posterior, memory, and precision activations."""
    _, outputs = _forward_batch(
        model, x_seq, state_prev, key=key, inference=inference, control_inputs=control_inputs
    )
    names = model.config.names
    reps: Dict[str, Dict[str, Array]] = {
        "encoder": {name: outputs.encoder_outputs[i] for i, name in enumerate(names)},
        "decoder": {name: outputs.decoder_outputs[i] for i, name in enumerate(names)},
        "prediction_error": {name: outputs.prediction_errors[i] for i, name in enumerate(names)},
        "posterior": {name: outputs.posteriors[i] for i, name in enumerate(names)},
        "memory": {name: outputs.memory_outputs[i] for i, name in enumerate(names)},
    }
    if model.config.enable_precision:
        reps["log_precision"] = {name: outputs.log_precisions[i] for i, name in enumerate(names)}
    return reps
