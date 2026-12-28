"""pbn/runners.py

JIT-compiled batched sequence, online/streaming, and representation-extraction
runners for ``PredictiveBrainNetwork`` (mirroring `pc_nox.models.graph.runners`).

Data layout:
    x_seq      : Array of shape ``(B, T, *input_shape)`` (batch-first, time-second,
                 matching video/sequence mini-batches and CPC negative sampling).
    state_prev : Optional ``PbnState`` with leading batch axis ``B`` (defaults to zeros).
    key        : PRNGKey split across the batch axis for independent MC dropout masks.
"""

from typing import Dict, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from .model import PredictiveBrainNetwork
from .state import PbnSequenceOutputs, PbnState


def zero_states(model_or_config, batch_size: Optional[int] = None) -> PbnState:
    """Build an all-zero ``PbnState`` (unbatched if ``batch_size is None``, else batched)."""
    config = getattr(model_or_config, "config", model_or_config)
    zeros = PredictiveBrainNetwork.zero_activities(config)
    if batch_size is None:
        return zeros
    return jax.tree_util.tree_map(
        lambda z: jnp.zeros((batch_size,) + z.shape, dtype=z.dtype), zeros
    )


def _forward_batch(
    model: PredictiveBrainNetwork,
    x_seq: Array,
    state_init: Optional[PbnState],
    key: Optional[PRNGKeyArray],
    inference: bool,
) -> Tuple[PbnState, PbnSequenceOutputs]:
    """Run `model.forward_sequence` over a batch `(B, T, *input_shape)` under `vmap`."""
    batch_size = x_seq.shape[0]
    state0 = zero_states(model, batch_size) if state_init is None else state_init
    if key is not None and not inference:
        batch_keys = jr.split(key, batch_size)
        return jax.vmap(
            lambda xb, sb, kb: model.forward_sequence(
                xb, state_init=sb, key=kb, inference=False, batch_axis_name="batch"
            ),
            axis_name="batch",
        )(x_seq, state0, batch_keys)
    return jax.vmap(
        lambda xb, sb: model.forward_sequence(
            xb, state_init=sb, key=None, inference=True, batch_axis_name="batch"
        ),
        axis_name="batch",
    )(x_seq, state0)


def make_train_step(
    param_optim: optax.GradientTransformation,
    *,
    score_initial_step: bool = False,
    return_outputs: bool = False,
):
    """Build a JIT-compiled batched sequence training step for a PBN.

    Args:
        param_optim: Optax gradient transformation (e.g. ``optax.adamw`` or
            ``make_pbn_paper_optimiser``).
        score_initial_step: If ``False`` (default), score time steps ``1..T-1``
            using predictions from ``0..T-2``. Set ``True`` when continuing
            from a warm ``state_prev`` (including ``T == 1`` online chunks).
        return_outputs: If ``True``, return the full ``PbnSequenceOutputs``;
            otherwise return ``None`` in that slot to reduce host transfers.

    Returns:
        ``train_step(model, opt_state, x_seq, *, key, state_prev=None)`` ->
        ``(model, opt_state, state_final, losses, outputs)``.
    """

    @eqx.filter_jit
    def train_step(
        model: PredictiveBrainNetwork,
        opt_state: optax.OptState,
        x_seq: Array,
        *,
        key: PRNGKeyArray,
        state_prev: Optional[PbnState] = None,
    ):
        def loss_fn(m: PredictiveBrainNetwork):
            state_final, outputs = _forward_batch(m, x_seq, state_prev, key=key, inference=False)
            total_loss, metrics = m.compute_losses(outputs, score_initial_step=score_initial_step)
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
    """Build a JIT-compiled batched evaluation step (no parameter updates).

    Args:
        score_initial_step: Whether to score step ``t = 0`` against ``state_prev``.
        inference: If ``True`` (default), disable dropout for deterministic eval;
            if ``False``, pass ``key=`` for stochastic dropout evaluation.
        return_outputs: Whether to return full ``PbnSequenceOutputs``.

    Returns:
        ``eval_step(model, x_seq, *, key=None, state_prev=None)`` ->
        ``(state_final, losses, outputs)``.
    """

    @eqx.filter_jit
    def eval_step(
        model: PredictiveBrainNetwork,
        x_seq: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        state_prev: Optional[PbnState] = None,
    ):
        state_final, outputs = _forward_batch(
            model, x_seq, state_prev, key=key, inference=inference
        )
        _, metrics = model.compute_losses(outputs, score_initial_step=score_initial_step)
        return state_final, metrics, (outputs if return_outputs else None)

    return eval_step


def make_online_step(
    param_optim: optax.GradientTransformation,
    *,
    detach_state: bool = True,
    return_outputs: bool = False,
):
    """Build a JIT-compiled streaming / continual-learning chunk step.

    Equivalent to ``make_train_step(param_optim, score_initial_step=True)``
    with optional ``stop_gradient`` detachment of the carried ``PbnState``
    between chunks (truncated BPTT across online streams, supporting ``T >= 1``).
    """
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
    ):
        state_in = jax.lax.stop_gradient(state_prev) if detach_state else state_prev
        model, opt_state, state_next, metrics, outputs = base_step(
            model, opt_state, x_chunk, key=key, state_prev=state_in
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
) -> Dict[str, Dict[str, Array]]:
    """Extract named per-level encoder, decoder, and prediction-error activations.

    Designed for neuroconnectionist analyses from Gütlin et al. (2026):
      * Representational Similarity Analysis (RSA) across levels & time steps
      * Unique decoder variance ($R^2(\\text{brain} \\mid \\text{enc} \\cup \\text{dec}) - R^2(\\text{brain} \\mid \\text{enc})$)
      * Downstream kNN / linear readout on deepest encoder state
      * Early-vs-late prediction-error dynamics (Schwiedrzik & Freiwald paradigm)

    Args:
        model: Trained (or untrained) ``PredictiveBrainNetwork``.
        x_seq: Batched input sequences of shape ``(B, T, *input_shape)``.
        key: Optional PRNGKey (only used if ``inference=False``).
        inference: Disable dropout when ``True`` (default).
        state_prev: Optional initial ``PbnState``.

    Returns:
        Dict with keys ``"encoder"``, ``"decoder"``, ``"prediction_error"``,
        ``"posterior"``, and ``"memory"``, each mapping ``level_name -> Array``
        of shape ``(B, T, ...)``.
    """
    _, outputs = _forward_batch(model, x_seq, state_prev, key=key, inference=inference)
    names = model.config.names
    return {
        "encoder": {name: outputs.encoder_outputs[i] for i, name in enumerate(names)},
        "decoder": {name: outputs.decoder_outputs[i] for i, name in enumerate(names)},
        "prediction_error": {name: outputs.prediction_errors[i] for i, name in enumerate(names)},
        "posterior": {name: outputs.posteriors[i] for i, name in enumerate(names)},
        "memory": {name: outputs.memory_outputs[i] for i, name in enumerate(names)},
    }
