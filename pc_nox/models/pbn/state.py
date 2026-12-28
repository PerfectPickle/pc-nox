"""pbn/state.py

PyTree containers for Predictive Brain Network recurrent states, single-step
activations, sequence trajectories, and Monte Carlo dropout predictions.

Every container is a `NamedTuple` so it is natively a JAX PyTree that composes
cleanly with `jax.lax.scan`, `jax.vmap`, `eqx.filter_jit`, and
`ModelBase.save_checkpoint` / `load_checkpoint`.
"""

from typing import NamedTuple, Optional, Tuple

from jaxtyping import Array

from .sigreg import SigRegState


class PbnState(NamedTuple):
    """Recurrent carry state of a ``PredictiveBrainNetwork`` between time steps.

    Attributes:
        priors: Per-level top-down decoder predictions $\\hat{z}_l^{(t-1)}$
            from the previous time step, ordered bottom-to-top ``(0, ..., L-1)``.
            Entry ``l`` has shape ``level_specs[l].in_shape`` (plus optional
            leading batch axes).
        memories: Per-level recurrent memory cell hidden states $h_l^{(t-1)}$,
            ordered bottom-to-top ``(0, ..., L-1)``. Stateless memory cells
            (``"none"``) store a zero-length ``(0,)`` array so the PyTree
            remains homogeneous and serialisable.
        sigreg_states: Per-level carried online SIGReg state (running EMA-ECF
            or novelty-gated reservoir buffer). Stateless regularisers store
            empty ``(0,)`` / ``(0, 0)`` arrays so checkpointing remains uniform.
    """

    priors: Tuple[Array, ...]
    memories: Tuple[Array, ...]
    sigreg_states: Tuple[SigRegState, ...]
    log_precisions: Tuple[Array, ...]


class PbnStepOutputs(NamedTuple):
    """Full population-level signals emitted at a single time step $t$.

    Maintaining distinct tuples for bottom-up inputs, top-down priors,
    prior-merged signals, encoder latents, memory outputs, posteriors, decoder
    predictions, and explicit prediction errors satisfies PC Requirement 4 and
    directly supports neuroconnectionist analyses (RSA, unique decoder variance,
    expectation-violation prediction error dynamics, and downstream readouts).

    Attributes:
        bu_inputs: Incoming bottom-up representation $z_l^{(t)}$ at each level
            ``l`` (``bu_inputs[0] == x_t``, ``bu_inputs[l] == encoder_outputs[l-1]``).
        priors: Top-down prior $\\hat{z}_l^{(t-1)}$ entering level ``l`` from
            the previous time step.
        prior_merged: Output $m_l^{(t)}$ of ``prior_merge`` entering encoder ``l``.
        encoder_outputs: Compressed bottom-up latent $e_l^{(t)} = z_{l+1}^{(t)}$.
        memory_outputs: Memory-enriched skip representation $c_l^{(t)}$.
        td_inputs: Top-down signal entering ``posterior_merge`` at level ``l``
            (decoder output of level ``l+1`` for ``l < L-1``, or ``top_td_source``
            at ``l == L-1``).
        posteriors: Refined posterior $q_l^{(t)}$ output by ``posterior_merge``.
        decoder_outputs: Top-down prediction $\\hat{z}_l^{(t)}$ for $z_l^{(t+1)}$.
        prediction_errors: Explicit mismatch $z_l^{(t)} - \\hat{z}_l^{(t-1)}$
            at each level ``l``.
    """

    bu_inputs: Tuple[Array, ...]
    priors: Tuple[Array, ...]
    prior_merged: Tuple[Array, ...]
    encoder_outputs: Tuple[Array, ...]
    memory_outputs: Tuple[Array, ...]
    td_inputs: Tuple[Array, ...]
    posteriors: Tuple[Array, ...]
    decoder_outputs: Tuple[Array, ...]
    prediction_errors: Tuple[Array, ...]
    online_reg_losses: Tuple[Array, ...]
    memory_aux_losses: Tuple[Array, ...]
    log_precisions: Tuple[Array, ...]
    prior_log_precisions: Tuple[Array, ...]
    intero_pred: Optional[Array] = None


# Sequence outputs have the exact same fields as `PbnStepOutputs`, stacked along
# the time axis (shape `(T, ...)` unbatched, or `(B, T, ...)` when batched).
PbnSequenceOutputs = PbnStepOutputs


class OnlineTickState(NamedTuple):
    """Carried state for true $B=1, T=1$ online single-tick PBN learning.

    Stores the detached ``PbnState`` from before the previous observation
    together with the previous observation ``prev_x``, optional previous
    control/action ``prev_control``, optional eligibility traces, and
    ``has_prev`` flag so that when a new observation ``x_t`` arrives, the
    single transition ``(prev_x, prev_control) -> x_t`` is differentiated live
    without unbounded BPTT or batching.
    """

    pbn_state: PbnState
    prev_x: Array
    has_prev: Array
    prev_control: Optional[Array] = None
    eligibility_traces: Optional[Tuple[Optional[Tuple[Array, Array]], ...]] = None


class McDropoutPrediction(NamedTuple):
    """Predictive distribution statistics estimated via Monte Carlo dropout
    (Gal & Ghahramani, 2016; Gütlin et al., 2026).

    Attributes:
        mean_predictions: Per-level mean top-down decoder predictions across
            ``n_samples`` stochastic forward passes. ``mean_predictions[0]``
            is the sensory/pixel-level predictive mean.
        var_predictions: Per-level predictive variance across ``n_samples``
            stochastic forward passes. ``var_predictions[0]`` is the spatial
            uncertainty map at sensory level 0.
        mean_encoder_outputs: Per-level mean bottom-up encoder representations.
        var_encoder_outputs: Per-level variance of bottom-up encoder
            representations.
        samples: Optional raw stacked ``decoder_outputs`` of shape
            ``(n_samples, ...)`` per level when ``return_samples=True``, else
            ``None``.
    """

    mean_predictions: Tuple[Array, ...]
    var_predictions: Tuple[Array, ...]
    mean_encoder_outputs: Tuple[Array, ...]
    var_encoder_outputs: Tuple[Array, ...]
    samples: Optional[Tuple[Array, ...]] = None
