"""graph/future_runners.py

Delayed, multi-step-ahead prediction for `GraphModel`, built on `runners._frame`.

Place this file next to `runners.py` (pc_nox/models/graph/).

THE IDEA
--------
At time t the network has settled to z_t. From z_t it can issue a forecast of
the observation h steps ahead by rolling its own top-down dynamics forward
WITHOUT data (the same td initialisation sweep it already uses to produce
`y_hat_before`, applied h times, then the observation read-out):

    s_0 = z_t,   s_j = model.init_activities(s_{j-1}, observation=None, "td"),
    forecast_h(t) = read-out(s_h)                       (h = 1 reproduces y_hat_before at t+1)

The forecast is stored (implicitly: we keep z_t in a short history and re-run the
rollout later). At time t+h the real frame arrives and the forecast error
    0.5 * || frame_{t+h} - forecast_h(t) ||^2
is formed at the OBSERVATION layer only.

WHY THIS DOES NOT INTERACT WITH SETTLING
----------------------------------------
z_t was settled h steps ago and is not touched again. The future-prediction error
therefore never enters the activity dynamics at t+h: z_{t+h} is still settled
by the ordinary PC energy (current frame clamped, previous-step prediction
errors at every layer). The delayed error is a pure WEIGHT-learning signal:
its gradient flows through the h-step rollout into the weights, with the anchor
state z_t held constant (truncated at the anchor -- no BPTT beyond it).

    total weight gradient = pc_weight * mean_b grad E_settled
                          + sum_h future_weights[h] * future_weight * grad L_h

`pc_weight=0` gives a purely forecast-driven weight update (settling still runs).

Assumptions
-----------
* Forecast rollouts hold `control_input` constant over the horizon.
* The observation node(s) read only their parents' CURRENT state (true for
  `tpch_obs`), so a forecast needs only the rolled-out states.
* Data layout is as in `runners.py`: leading batch axis on everything per-example.
"""

import os
from collections import deque
from typing import Dict, Mapping, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, PyTree

from .model import EligibilityTraces
from .runners import _frame, _frame_traced, zero_eligibility, zero_states


# --------------------------------------------------------------------------- #
# Rollout and loss (single example)
# --------------------------------------------------------------------------- #

def rollout_forecast(
    model,
    anchor_states: PyTree,
    control_input: Optional[Array],
    horizon: int,
    *,
    modulator_gates: Optional[Mapping[str, Array]] = None,
) -> Dict[str, Array]:
    """Open-loop forecast of the clamped nodes `horizon` steps after `anchor_states`.

    Supports either a constant `control_input` of shape `(D_a,)` or an exact
    action sequence of shape `(horizon, D_a)` applied step-by-step during rollout.
    Returns `{clamped_node: prediction}` (unbatched), like `y_hat`."""
    if control_input is not None and control_input.ndim == 2 and control_input.shape[0] == horizon:
        def body_seq(carry, u_t):
            _, s_curr = carry
            s_next = model.init_activities(s_curr, u_t, None, "td", modulator_gates=modulator_gates)
            return (s_curr, s_next), None

        (s_prev, s_curr), _ = jax.lax.scan(body_seq, (anchor_states, anchor_states), control_input)
        _, y_hat = model.predict(s_prev, s_curr, control_input[-1], None, modulator_gates=modulator_gates)
        return y_hat

    def body(carry, _):
        _, s_curr = carry
        s_next = model.init_activities(s_curr, control_input, None, "td", modulator_gates=modulator_gates)
        return (s_curr, s_next), None

    (s_prev, s_curr), _ = jax.lax.scan(body, (anchor_states, anchor_states), None, length=horizon)
    _, y_hat = model.predict(s_prev, s_curr, control_input, None, modulator_gates=modulator_gates)
    return y_hat


def _future_loss_one(
    model,
    anchors,
    valid,
    observation,
    control_input,
    horizons,
    weights,
    *,
    control_seqs: Optional[Mapping[int, Array]] = None,
    modulator_gates: Optional[Mapping[str, Array]] = None,
):
    """Sum over horizons of weight_h * valid_h * 0.5 * ||obs - forecast_h||^2 for ONE example.

    `anchors[h]` is the settled state from h steps ago, `valid[h]` is False while
    fewer than h frames have been seen (that horizon's loss is then 0). When
    `control_seqs` is supplied (`{h: (h, D_a)}`), each horizon rolls out through
    the exact recorded action sequence `(u_{t-h}, ..., u_{t-1})`."""
    total = 0.0
    forecasts, losses = {}, {}
    for h in horizons:
        u_h = control_seqs[h] if (control_seqs is not None and h in control_seqs) else control_input
        y_hat = rollout_forecast(model, anchors[h], u_h, h, modulator_gates=modulator_gates)
        keys = [k for k in y_hat if k in observation]
        if not keys:
            raise ValueError("no clamped node with a prediction is present in `observation`")
        err = sum(0.5 * jnp.sum((observation[k] - y_hat[k]) ** 2) for k in keys)
        err = jnp.where(valid[h], err, 0.0)
        forecasts[h], losses[h] = y_hat, err
        total = total + weights[h] * err
    return total, (forecasts, losses)


# --------------------------------------------------------------------------- #
# Train step
# --------------------------------------------------------------------------- #

def make_future_train_step(
    param_optim: optax.GradientTransformation,
    activity_optim: optax.GradientTransformation,
    n_infer_steps: int,
    horizons: Sequence[int],
    *,
    pc_weight: float = 1.0,
    future_weight: float = 1.0,
    future_weights: Optional[Mapping[int, float]] = None,
):
    """Like `runners.make_train_step`, plus the delayed h-step forecast loss.

    Returns `train_step(model, param_opt_state, observation, anchors, valid, *,
    states_prev, control_input=None, return_layerwise=False,
    init_direction="td", before_init_dir="td")` ->

        (model, param_opt_state, states_curr, y_hat_before, y_hat_after,
         energy_before, energy_after, energy_trace, forecasts, future_losses)

    i.e. exactly `train_step`'s outputs, followed by
      forecasts[h]     {node: (B, ...)}  forecast OF THE CURRENT frame, issued h steps ago
      future_losses[h] (B,)              0.5*||frame - forecast||^2 (0 where not yet valid)
    Forecasts use the pre-update weights, like `y_hat_before`.

    `anchors[h]` / `valid[h]` come from `StateHistory.anchors()`.
    """
    horizons = tuple(sorted({int(h) for h in horizons}))
    if not horizons or horizons[0] < 1:
        raise ValueError(f"horizons must be positive ints, got {horizons}")
    fw = dict(future_weights or {})
    weights = {h: float(fw.get(h, 1.0)) * float(future_weight) for h in horizons}

    @eqx.filter_jit
    def train_step(model, param_opt_state, observation: Mapping[str, Array], anchors, valid, *,
                   states_prev, control_input=None, return_layerwise: bool = False,
                   init_direction: Optional[str] = "td", before_init_dir: Optional[str] = "td"):
        # (1) the ordinary settled-energy frame, exactly as in runners._train_batch
        frame = _frame(model, activity_optim, n_infer_steps, return_layerwise, True, init_direction, before_init_dir)
        grads_pc, *outputs = jax.vmap(frame)(states_prev, observation, control_input)
        grads_pc = jax.tree_util.tree_map(lambda g: jnp.mean(g, axis=0), grads_pc)

        # (2) delayed forecast loss: rollout from the stored anchors, compare to the frame that has now arrived
        def loss_fn(m):
            per_ex = jax.vmap(lambda a, v, o, c: _future_loss_one(m, a, v, o, c, horizons, weights))
            total, aux = per_ex(anchors, valid, observation, control_input)
            return jnp.mean(total), aux

        (_, (forecasts, future_losses)), grads_f = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)

        grads = jax.tree_util.tree_map(lambda a, b: pc_weight * a + b, grads_pc, grads_f)
        updates, param_opt_state = param_optim.update(grads, param_opt_state, model)
        model = eqx.apply_updates(model, updates).postprocess_params()
        return (model, param_opt_state, *outputs, forecasts, future_losses)

    return train_step


def make_future_train_step_traced(
    param_optim: optax.GradientTransformation,
    activity_optim: optax.GradientTransformation,
    n_infer_steps: int,
    horizons: Sequence[int],
    *,
    pc_weight: float = 1.0,
    future_weight: float = 1.0,
    future_weights: Optional[Mapping[int, float]] = None,
):
    """Eligibility-traced analogue of `make_future_train_step`.

    Replaces the ordinary instantaneous PC gradient term with the tPC-E
    eligibility-traced gradient (`update_eligibility_state` +
    `param_grad_traced` via `_frame_traced`), while still blending in the
    delayed $h$-step rollout forecast gradient:

        total_grad = pc_weight * mean_b(grad_pc_traced)
                   + sum_h future_weights[h] * future_weight * mean_b(grad_L_h)

    Args:
        param_optim: Optax transform for parameter updates.
        activity_optim: Optax transform for inference/settling.
        n_infer_steps: Number of relaxation steps per frame.
        horizons: Positive integer forecast horizons.
        pc_weight: Multiplier on the eligibility-traced PC gradient term.
        future_weight: Global multiplier on the delayed forecast loss term.
        future_weights: Optional per-horizon multipliers `{h: weight}`.

    Returns:
        `train_step(model, param_opt_state, eligibility_state, observation,
        anchors, valid, *, states_prev, control_input=None,
        return_layerwise=False, init_direction="td", before_init_dir="td")` ->

            (model, param_opt_state, eligibility_state, states_curr,
             y_hat_before, y_hat_after, energy_before, energy_after,
             energy_trace, forecasts, future_losses)
    """
    horizons = tuple(sorted({int(h) for h in horizons}))
    if not horizons or horizons[0] < 1:
        raise ValueError(f"horizons must be positive ints, got {horizons}")
    fw = dict(future_weights or {})
    weights = {h: float(fw.get(h, 1.0)) * float(future_weight) for h in horizons}

    @eqx.filter_jit
    def train_step(
        model,
        param_opt_state,
        eligibility_state: EligibilityTraces,
        observation: Mapping[str, Array],
        anchors,
        valid,
        *,
        states_prev,
        control_input=None,
        return_layerwise: bool = False,
        init_direction: Optional[str] = "td",
        before_init_dir: Optional[str] = "td",
    ):
        # (1) Eligibility-traced settled PC frame (updates traces after settling)
        frame = _frame_traced(
            model, activity_optim, n_infer_steps, return_layerwise, init_direction, before_init_dir
        )
        grads_pc, eligibility_next, *outputs = jax.vmap(frame)(
            states_prev, eligibility_state, observation, control_input
        )
        grads_pc = jax.tree_util.tree_map(lambda g: jnp.mean(g, axis=0), grads_pc)

        # (2) Delayed forecast loss: rollout from stored anchors, score against current frame
        def loss_fn(m):
            per_ex = jax.vmap(lambda a, v, o, c: _future_loss_one(m, a, v, o, c, horizons, weights))
            total, aux = per_ex(anchors, valid, observation, control_input)
            return jnp.mean(total), aux

        (_, (forecasts, future_losses)), grads_f = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)

        grads = jax.tree_util.tree_map(lambda a, b: pc_weight * a + b, grads_pc, grads_f)
        updates, param_opt_state = param_optim.update(grads, param_opt_state, model)
        model = eqx.apply_updates(model, updates).postprocess_params()
        return (model, param_opt_state, eligibility_next, *outputs, forecasts, future_losses)

    return train_step


# --------------------------------------------------------------------------- #
# Anchor history (host side)
# --------------------------------------------------------------------------- #

class StateHistory:
    """Ring buffer of the last `max(horizons)` settled states.

        history = StateHistory(model, horizons, batch_size=1)
        anchors, valid = history.anchors()      # before the step at time t: z_{t-h} for each h
        ... train_step(...)
        history.push(states_curr)               # after the step: z_t
    """
    def __init__(self, model_or_config, horizons: Sequence[int], batch_size: int = 1):
        self.horizons = tuple(sorted({int(h) for h in horizons}))
        self.batch_size = batch_size
        self._zero = zero_states(model_or_config, batch_size)
        self._buf = deque(maxlen=max(self.horizons))

    def anchors(self):
        anchors, valid = {}, {}
        for h in self.horizons:
            ok = len(self._buf) >= h
            anchors[h] = self._buf[-h] if ok else self._zero    # placeholder keeps shapes (and the jit trace) fixed
            valid[h] = jnp.full((self.batch_size,), ok)
        return anchors, valid

    def push(self, states_curr: PyTree) -> None:
        self._buf.append(states_curr)


# --------------------------------------------------------------------------- #
# Per-horizon recording and replay
# --------------------------------------------------------------------------- #

def horizon_dirname(h: int) -> str:
    return f"t_plus_{h:03d}"


class HorizonRecorders:
    """One `PredictionRecorder` per horizon, in `<raw_root>/t_plus_XXX/`.

    For horizon h, the record at frame number n holds
        y              frame n (ground truth)
        prior_pred     the forecast of frame n issued at time n-h  (shown as the "prior" panel)
        posterior_pred the usual settled reconstruction of frame n
    Frames n < h have no forecast and are skipped for that horizon."""
    def __init__(self, horizons: Sequence[int], raw_root: str, inference_steps: int):
        from pc_nox.utils.visualisation import PredictionRecorder
        self.horizons = tuple(sorted({int(h) for h in horizons}))
        self.raw_root = raw_root
        self.inference_steps = inference_steps
        self._rec = {h: PredictionRecorder(output_dir=os.path.join(raw_root, horizon_dirname(h))) for h in self.horizons}

    def append(self, frame_number: int, y, forecasts: Mapping[int, Array], posterior) -> None:
        for h in self.horizons:
            if frame_number < h:
                continue
            self._rec[h].append(y=y, prior_pred=forecasts[h], posterior_pred=posterior,
                                inference_steps_made=self.inference_steps, frame_number=frame_number)

    def flush(self) -> None:
        for r in self._rec.values():
            r.flush()


def replay_all_horizons(raw_root: str, out_root: str, horizons: Sequence[int], output_shape, total_frames: int,
                        save_separate: bool = False, make_videos: bool = True) -> None:
    """Rebuild images (and mp4s) for each horizon into `<out_root>/t_plus_XXX/`."""
    from pc_nox.utils.visualisation import replay_recordings, compile_videos_from_frames
    for h in sorted({int(h) for h in horizons}):
        out_dir = os.path.join(out_root, horizon_dirname(h))
        replay_recordings(
            recordings_dir=os.path.join(raw_root, horizon_dirname(h)),
            output_shape=output_shape, total_frames=total_frames, output_dir=out_dir,
            save_separate=save_separate,
            prior_label=f"Forecast of t from t-{h}", posterior_label="Posterior (reconstruction)",
            show_steps_made=False,
        )
        if make_videos:
            compile_videos_from_frames(output_dir=out_dir)
