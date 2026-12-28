"""pbn/model.py

`PredictiveBrainNetwork`: modular, PC-compliant hierarchical recurrent
autoencoder framework (Gütlin, Auksztulewicz, & Doerig, 2026).

Inherits `(eqx.Module, ModelBase)` with `model_type = "pbn"`, registering
automatically in `MODEL_REGISTRY` for seamless `save_checkpoint` /
`load_checkpoint` support.

At every time step $t$:
  1. **Bottom-up pass** ($l = 0 \\to L - 1$):
     Combines incoming bottom-up signal $z_l^{(t)}$ with previous top-down
     prior $\\hat{z}_l^{(t-1)}$ via `prior_merge`, then encodes
     $e_l^{(t)} = \\text{Encoder}_l(m_l^{(t)})$.
  2. **Top-down pass** ($l = L - 1 \\to 0$):
     Updates the optional posterior-pathway `memory` cell
     $(c_l^{(t)}, h_l^{(t)}) = \\text{Memory}_l(e_l^{(t)}, h_l^{(t-1)})$,
     fuses $c_l^{(t)}$ with the top-down prediction from level $l+1$ via
     `posterior_merge`, and decodes the next-step top-down prediction
     $\\hat{z}_l^{(t)} = \\text{Decoder}_l(q_l^{(t)})$.
  3. **Configurable stop-gradients** control gradient locality at every
     hierarchical and temporal boundary (`stop_grad_bu_in`, `stop_grad_td_in`,
     `stop_grad_loss_target`, `stop_grad_prior_time`, `stop_grad_memory_time`,
     `stop_grad_posterior_skip`).
  4. **Local losses** (`prior_loss`, optional `posterior_loss`, optional
     `encoder_reg`) are evaluated per level and summed for training.
  5. **Bayesian uncertainty** is estimated via Monte Carlo dropout
     (`mc_predict`; Gal & Ghahramani, 2016).
"""

from typing import ClassVar, Dict, List, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from pc_nox.core.model_base import ModelBase
from .config import PbnConfig
from .level import PbnLevel, build_levels
from .losses import (
    ENC_REG_REGISTRY,
    LOSS_REGISTRY,
    compute_encoder_reg,
    compute_pair_loss,
)
from .memory import memory_state_shape
from .sigreg import is_online_sigreg, online_sigreg_step, zero_sigreg_state
from .state import McDropoutPrediction, PbnSequenceOutputs, PbnState, PbnStepOutputs


def _validate_loss_names(config: PbnConfig) -> None:
    """Validate that every referenced loss and encoder regulariser is registered."""
    for spec in config.level_specs:
        for field_name in ("prior_loss", "posterior_loss"):
            lname = config.get(spec, field_name)
            if lname not in LOSS_REGISTRY:
                raise KeyError(
                    f"level {spec.name!r}: unknown {field_name}={lname!r}; "
                    f"registered losses: {sorted(LOSS_REGISTRY)}"
                )
        rname = config.get(spec, "encoder_reg")
        if rname not in ENC_REG_REGISTRY:
            raise KeyError(
                f"level {spec.name!r}: unknown encoder_reg={rname!r}; "
                f"registered regularisers: {sorted(ENC_REG_REGISTRY)}"
            )


class PredictiveBrainNetwork(eqx.Module, ModelBase):
    """Predictive Brain Network (PBN; Gütlin, Auksztulewicz, & Doerig, 2026).

    Example:
        >>> from pc_nox.utils.pbn_specs import make_mlp_pbn_config
        >>> from pc_nox.models.pbn import PredictiveBrainNetwork
        >>> cfg = make_mlp_pbn_config([32, 16, 8], variant="local_gradients")
        >>> model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        >>> state, outputs = model.forward_sequence(x_seq, key=jr.PRNGKey(1))

    Attributes:
        config: Frozen, hashable ``PbnConfig`` (static field).
        levels: Tuple of ``PbnLevel`` modules ordered bottom-to-top ``0..L-1``.
    """

    model_type: ClassVar[str] = "pbn"
    config_cls: ClassVar[type] = PbnConfig
    config: PbnConfig = eqx.field(static=True)
    levels: Tuple[PbnLevel, ...]

    def __init__(self, config: PbnConfig, *, key: PRNGKeyArray):
        if not isinstance(config, PbnConfig):
            raise TypeError(f"config must be a PbnConfig, got {type(config).__name__}")
        _validate_loss_names(config)
        self.config = config
        self.levels = build_levels(config, key)

    # ------------------------------------------------------------------ #
    # State initialisation
    # ------------------------------------------------------------------ #

    def init_state(self, batch_size: Optional[int] = None) -> PbnState:
        """Build an all-zero ``PbnState`` (unbatched, or with leading ``batch_size``)."""
        state = self.zero_activities(self.config)
        if batch_size is None:
            return state
        return jax.tree_util.tree_map(
            lambda z: jnp.zeros((batch_size,) + z.shape, dtype=z.dtype), state
        )

    # ------------------------------------------------------------------ #
    # Forward dynamics: single step & fused sequence scan
    # ------------------------------------------------------------------ #

    def step(
        self,
        x_t: Array,
        state_prev: PbnState,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[PbnState, PbnStepOutputs]:
        """Run one autoregressive time step $t$ (unbatched input ``x_t``).

        Args:
            x_t: Sensory input at step $t$, shape ``config.input_shape``.
            state_prev: Previous recurrent ``PbnState(priors, memories)``.
            key: Optional PRNGKey for Monte Carlo dropout. Ignored when
                ``inference=True``.
            inference: If ``True``, disables dropout (deterministic forward pass).
            batch_axis_name: Optional ``vmap`` axis name for ``PbnBatchNorm``.

        Returns:
            ``(state_next, outputs)`` where ``state_next`` holds the updated
            priors (current decoder outputs) and memory states, and ``outputs``
            is a ``PbnStepOutputs`` containing every distinct population signal.
        """
        cfg = self.config
        n_levels = cfg.n_levels
        if x_t.shape != cfg.input_shape:
            raise ValueError(f"x_t shape {x_t.shape} != config.input_shape {cfg.input_shape}")

        if key is not None and not inference:
            all_keys = jr.split(key, 3 * n_levels)
            bu_keys = all_keys[:n_levels]
            td_keys = all_keys[n_levels : 2 * n_levels]
            reg_keys = all_keys[2 * n_levels :]
        else:
            bu_keys = (None,) * n_levels
            td_keys = (None,) * n_levels
            reg_keys = (None,) * n_levels

        # 1. Bottom-up pass: level 0 -> L - 1
        bu_inputs: List[Array] = []
        priors_used: List[Array] = []
        prior_merged: List[Array] = []
        encoder_outputs: List[Array] = []
        prediction_errors: List[Array] = []
        online_reg_losses: List[Array] = []
        sigreg_states_next = []

        raw_bu = x_t
        for i, (spec, level) in enumerate(zip(cfg.level_specs, self.levels)):
            prior_raw = state_prev.priors[i]
            bu_inputs.append(raw_bu)
            priors_used.append(prior_raw)
            prediction_errors.append(raw_bu - prior_raw)

            # Cross-level bottom-up stop-gradient (only between levels, i > 0)
            bu_for_enc = (
                jax.lax.stop_gradient(raw_bu)
                if (i > 0 and cfg.get(spec, "stop_grad_bu_in"))
                else raw_bu
            )
            # Temporal stop-gradient through recurrent prior merge
            prior_for_merge = (
                jax.lax.stop_gradient(prior_raw)
                if cfg.get(spec, "stop_grad_prior_time")
                else prior_raw
            )

            merged_i, enc_i = level.encode_step(
                bu_for_enc,
                prior_for_merge,
                key=bu_keys[i],
                inference=inference,
                batch_axis_name=batch_axis_name,
            )
            prior_merged.append(merged_i)
            encoder_outputs.append(enc_i)

            # Stateful online SIGReg step (no-op for stateless / non-online regularisers)
            enc_reg_name = cfg.get(spec, "encoder_reg")
            reg_loss_i, sr_next_i = online_sigreg_step(
                enc_reg_name,
                enc_i,
                state_prev.sigreg_states[i],
                key=reg_keys[i],
                level_name=spec.name,
                options=spec.opts_dict("encoder_reg_options"),
                update_state=not inference,
            )
            online_reg_losses.append(reg_loss_i)
            sigreg_states_next.append(sr_next_i)

            raw_bu = enc_i

        # 2. Top-down pass: level L - 1 -> 0
        memory_outputs: List[Optional[Array]] = [None] * n_levels
        mem_next_list: List[Optional[Array]] = [None] * n_levels
        td_inputs: List[Optional[Array]] = [None] * n_levels
        posteriors: List[Optional[Array]] = [None] * n_levels
        decoder_outputs: List[Optional[Array]] = [None] * n_levels

        for i in range(n_levels - 1, -1, -1):
            spec = cfg.level_specs[i]
            level = self.levels[i]
            enc_i = encoder_outputs[i]

            mem_prev_i = (
                jax.lax.stop_gradient(state_prev.memories[i])
                if cfg.get(spec, "stop_grad_memory_time")
                else state_prev.memories[i]
            )
            sg_post_skip = bool(cfg.get(spec, "stop_grad_posterior_skip"))

            if i == n_levels - 1:
                if cfg.top_td_source == "encoder":
                    td_in_i = jax.lax.stop_gradient(enc_i) if sg_post_skip else enc_i
                else:
                    td_in_i = jnp.zeros_like(enc_i)
            else:
                raw_td = decoder_outputs[i + 1]
                td_in_i = (
                    jax.lax.stop_gradient(raw_td)
                    if cfg.get(spec, "stop_grad_td_in")
                    else raw_td
                )

            mem_out_i, mem_next_i, post_i, dec_i = level.decode_step(
                enc_i,
                mem_prev_i,
                td_in_i,
                stop_grad_posterior_skip=sg_post_skip,
                key=td_keys[i],
                inference=inference,
                batch_axis_name=batch_axis_name,
            )
            memory_outputs[i] = mem_out_i
            mem_next_list[i] = mem_next_i
            td_inputs[i] = td_in_i
            posteriors[i] = post_i
            decoder_outputs[i] = dec_i

        state_next = PbnState(
            priors=tuple(decoder_outputs),
            memories=tuple(mem_next_list),
            sigreg_states=tuple(sigreg_states_next),
        )
        outputs = PbnStepOutputs(
            bu_inputs=tuple(bu_inputs),
            priors=tuple(priors_used),
            prior_merged=tuple(prior_merged),
            encoder_outputs=tuple(encoder_outputs),
            memory_outputs=tuple(memory_outputs),
            td_inputs=tuple(td_inputs),
            posteriors=tuple(posteriors),
            decoder_outputs=tuple(decoder_outputs),
            prediction_errors=tuple(prediction_errors),
            online_reg_losses=tuple(online_reg_losses),
        )
        return state_next, outputs

    def forward_sequence(
        self,
        x_seq: Array,
        state_init: Optional[PbnState] = None,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[PbnState, PbnSequenceOutputs]:
        """Run the PBN over an unbatched sequence ``x_seq`` of shape ``(T, *input_shape)``.

        Fuses all time steps into a single ``jax.lax.scan``.

        Args:
            x_seq: Input sequence of shape ``(T, *config.input_shape)``.
            state_init: Optional initial ``PbnState`` (defaults to zeros).
            key: Optional PRNGKey (split across time steps for MC dropout).
            inference: If ``True``, disables dropout.
            batch_axis_name: Optional ``vmap`` axis name for ``PbnBatchNorm``.

        Returns:
            ``(state_final, seq_outputs)`` where every field of ``seq_outputs``
            has leading time axis ``T``.
        """
        if x_seq.ndim != len(self.config.input_shape) + 1 or x_seq.shape[1:] != self.config.input_shape:
            raise ValueError(
                f"x_seq must have shape (T, *{self.config.input_shape}), got {x_seq.shape}"
            )
        t_steps = x_seq.shape[0]
        state0 = self.init_state() if state_init is None else state_init

        if key is not None and not inference:
            step_keys = jr.split(key, t_steps)
            def scan_body(state, xs):
                x_t, k_t = xs
                return self.step(
                    x_t, state, key=k_t, inference=False, batch_axis_name=batch_axis_name
                )
            return jax.lax.scan(scan_body, state0, (x_seq, step_keys))
        else:
            def scan_body(state, x_t):
                return self.step(
                    x_t, state, key=None, inference=True, batch_axis_name=batch_axis_name
                )
            return jax.lax.scan(scan_body, state0, x_seq)

    def predict(
        self,
        x_seq: Array,
        state_init: Optional[PbnState] = None,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: bool = True,
        batch_axis_name: Optional[str] = None,
    ) -> Tuple[Tuple[Array, ...], Array]:
        """Implement ``ModelBase.predict`` on a sequence ``x_seq`` of shape ``(T, *input_shape)``.

        Returns:
            ``(decoder_outputs, sensory_prediction)`` where ``decoder_outputs``
            is the per-level tuple of top-down predictions and
            ``sensory_prediction = decoder_outputs[0]`` is the lowest-level
            next-frame prediction.
        """
        _, outputs = self.forward_sequence(
            x_seq, state_init=state_init, key=key, inference=inference, batch_axis_name=batch_axis_name
        )
        return outputs.decoder_outputs, outputs.decoder_outputs[0]

    # ------------------------------------------------------------------ #
    # Local losses & weight decay
    # ------------------------------------------------------------------ #

    def _weight_decay_loss(self) -> Array:
        """Optional explicit L2 penalty on 2-D+ weight arrays when `config.weight_decay > 0`."""
        if self.config.weight_decay <= 0.0:
            return jnp.asarray(0.0, dtype=jnp.float32)
        leaves = jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_array))
        w_sq = [jnp.sum(w * w) for w in leaves if w.ndim >= 2]
        if not w_sq:
            return jnp.asarray(0.0, dtype=jnp.float32)
        return 0.5 * self.config.weight_decay * sum(w_sq)

    def compute_losses(
        self,
        outputs: PbnSequenceOutputs,
        *,
        score_initial_step: bool = False,
        key: Optional[PRNGKeyArray] = None,
    ) -> Tuple[Array, Dict[str, Array]]:
        """Compute total loss and per-level diagnostics from ``PbnSequenceOutputs``
        or single-tick ``PbnStepOutputs``.

        Accepts batched sequence ``(B, T, ...)``, unbatched sequence ``(T, ...)``,
        or unbatched single-tick ``(*input_shape,)`` outputs.

        By default (``score_initial_step=False``), prior prediction losses align
        step ``t - 1``'s decoder prediction ``outputs.priors[l][:, 1:]`` with
        step ``t``'s bottom-up representation ``outputs.bu_inputs[l][:, 1:]``
        (requires ``T >= 2``). Pass ``score_initial_step=True`` when continuing
        from a warm recurrent ``state_init`` so step ``0`` is scored as well
        (supports online ``T == 1`` learning).

        Args:
            outputs: ``PbnSequenceOutputs`` or ``PbnStepOutputs``.
            score_initial_step: Whether to include step ``t = 0`` in prior loss.
            key: Optional PRNGKey used to resample random slices in batched
                ``encoder_reg="sigreg"``.

        Returns:
            ``(total_loss, metrics)`` where ``metrics`` maps ``"total"``,
            ``"per_level"`` (shape ``(L,)``), ``"weight_decay"``, and per-level
            entries ``"{level.name}/prior"``, ``"{level.name}/posterior"``,
            ``"{level.name}/enc_reg"``, ``"{level.name}/total"``.
        """
        cfg = self.config
        in_ndim = len(cfg.input_shape)
        got_ndim = outputs.bu_inputs[0].ndim
        if got_ndim == in_ndim:
            # Unbatched single-tick `PbnStepOutputs` -> shape (1, 1, ...)
            outputs = jax.tree_util.tree_map(lambda a: a[None, None, ...], outputs)
        elif got_ndim == in_ndim + 1:
            # Unbatched sequence `(T, ...)` -> shape (1, T, ...)
            outputs = jax.tree_util.tree_map(lambda a: a[None, ...], outputs)

        t_steps = outputs.bu_inputs[0].shape[1]
        if not score_initial_step and t_steps < 2:
            raise ValueError(
                f"compute_losses with score_initial_step=False requires sequence length T >= 2, got T={t_steps}"
            )
        t_slice = slice(None) if score_initial_step else slice(1, None)

        reg_keys = jr.split(key, cfg.n_levels) if key is not None else (None,) * cfg.n_levels
        per_level_totals: List[Array] = []
        metrics: Dict[str, Array] = {}

        for i, spec in enumerate(cfg.level_specs):
            prior_loss_name = cfg.get(spec, "prior_loss")
            post_loss_name = cfg.get(spec, "posterior_loss")
            enc_reg_name = cfg.get(spec, "encoder_reg")
            enc_reg_w = float(cfg.get(spec, "encoder_reg_weight"))

            # 1. Prior predictive loss: compares previous top-down prediction against new bottom-up input.
            if prior_loss_name != "none" and spec.prior_loss_weight > 0.0:
                pred_prior = outputs.priors[i][:, t_slice]
                target_bu = outputs.bu_inputs[i][:, t_slice]
                if cfg.get(spec, "stop_grad_loss_target"):
                    target_bu = jax.lax.stop_gradient(target_bu)
                l_prior = spec.prior_loss_weight * compute_pair_loss(
                    prior_loss_name, pred_prior, target_bu, spec.opts_dict("prior_loss_options")
                )
            else:
                l_prior = jnp.asarray(0.0, dtype=outputs.bu_inputs[i].dtype)

            # 2. Optional posterior fill-in loss: compares top-down signal vs memory output.
            if post_loss_name != "none" and spec.posterior_loss_weight > 0.0:
                td_sig = outputs.td_inputs[i]
                mem_sig = outputs.memory_outputs[i]
                if cfg.get(spec, "stop_grad_loss_target"):
                    mem_sig = jax.lax.stop_gradient(mem_sig)
                l_post = spec.posterior_loss_weight * compute_pair_loss(
                    post_loss_name, td_sig, mem_sig, spec.opts_dict("posterior_loss_options")
                )
            else:
                l_post = jnp.asarray(0.0, dtype=outputs.bu_inputs[i].dtype)

            # 3. Optional encoder activity / covariance / variance / SIGReg regularisation.
            if enc_reg_name != "none" and enc_reg_w > 0.0:
                if is_online_sigreg(enc_reg_name):
                    l_reg = enc_reg_w * jnp.mean(outputs.online_reg_losses[i])
                else:
                    l_reg = enc_reg_w * compute_encoder_reg(
                        enc_reg_name,
                        outputs.encoder_outputs[i],
                        spec.opts_dict("encoder_reg_options"),
                        key=reg_keys[i],
                    )
            else:
                l_reg = jnp.asarray(0.0, dtype=outputs.bu_inputs[i].dtype)

            level_total = l_prior + l_post + l_reg
            per_level_totals.append(level_total)
            metrics[f"{spec.name}/prior"] = l_prior
            metrics[f"{spec.name}/posterior"] = l_post
            metrics[f"{spec.name}/enc_reg"] = l_reg
            metrics[f"{spec.name}/total"] = level_total

        per_level_arr = jnp.stack(per_level_totals)
        wd_loss = self._weight_decay_loss()
        total_loss = jnp.sum(per_level_arr) + wd_loss
        metrics["per_level"] = per_level_arr
        metrics["weight_decay"] = wd_loss
        metrics["total"] = total_loss
        return total_loss, metrics

    # ------------------------------------------------------------------ #
    # Monte Carlo Dropout uncertainty quantification (Gal & Ghahramani, 2016)
    # ------------------------------------------------------------------ #

    def mc_predict(
        self,
        x_seq: Array,
        *,
        key: PRNGKeyArray,
        n_samples: int = 20,
        state_init: Optional[PbnState] = None,
        mc_dropout: bool = True,
        return_samples: bool = False,
        batch_axis_name: Optional[str] = None,
    ) -> McDropoutPrediction:
        """Estimate predictive mean and variance via Monte Carlo dropout.

        Runs ``n_samples`` forward passes over ``x_seq`` (unbatched ``(T, *input_shape)``
        or batched ``(B, T, *input_shape)``) with distinct dropout masks when
        ``mc_dropout=True`` (or deterministic passes when ``mc_dropout=False``,
        producing zero variance as in Figure 5's control condition).

        Args:
            x_seq: Input sequence of shape ``(T, *input_shape)`` or
                ``(B, T, *input_shape)``.
            key: PRNGKey split across ``n_samples`` stochastic passes.
            n_samples: Number of Monte Carlo forward passes (must be >= 1).
            state_init: Optional initial ``PbnState``.
            mc_dropout: If ``True``, keep dropout active (``inference=False``);
                if ``False``, disable dropout (deterministic control).
            return_samples: If ``True``, include raw per-sample decoder
                predictions in ``McDropoutPrediction.samples``.
            batch_axis_name: Optional batch axis name when called inside an
                outer ``vmap``.

        Returns:
            ``McDropoutPrediction`` with per-level predictive mean and variance.
        """
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        is_batched = x_seq.ndim == len(self.config.input_shape) + 2
        if not is_batched and x_seq.ndim != len(self.config.input_shape) + 1:
            raise ValueError(
                f"x_seq must have shape (T, *{self.config.input_shape}) or "
                f"(B, T, *{self.config.input_shape}), got {x_seq.shape}"
            )

        sample_keys = jr.split(key, int(n_samples))
        infer_flag = not bool(mc_dropout)

        if is_batched:
            batch_size = x_seq.shape[0]
            def one_sample(skey):
                bkeys = jr.split(skey, batch_size)
                _, outs = jax.vmap(
                    lambda xb, st, kb: self.forward_sequence(
                        xb, state_init=st, key=kb, inference=infer_flag, batch_axis_name="batch"
                    ),
                    axis_name="batch",
                )(x_seq, state_init, bkeys)
                return outs.decoder_outputs, outs.encoder_outputs
        else:
            def one_sample(skey):
                _, outs = self.forward_sequence(
                    x_seq,
                    state_init=state_init,
                    key=skey,
                    inference=infer_flag,
                    batch_axis_name=batch_axis_name,
                )
                return outs.decoder_outputs, outs.encoder_outputs

        if not mc_dropout:
            dec_0, enc_0 = one_sample(sample_keys[0])
            mean_preds = dec_0
            var_preds = tuple(jnp.zeros_like(a) for a in dec_0)
            mean_encs = enc_0
            var_encs = tuple(jnp.zeros_like(a) for a in enc_0)
            samples = (
                tuple(jnp.broadcast_to(a[None, ...], (int(n_samples), *a.shape)) for a in dec_0)
                if return_samples
                else None
            )
            return McDropoutPrediction(
                mean_predictions=mean_preds,
                var_predictions=var_preds,
                mean_encoder_outputs=mean_encs,
                var_encoder_outputs=var_encs,
                samples=samples,
            )

        dec_samples, enc_samples = jax.vmap(one_sample)(sample_keys)

        mean_preds = tuple(jnp.mean(s, axis=0) for s in dec_samples)
        var_preds = tuple(jnp.var(s, axis=0) for s in dec_samples)
        mean_encs = tuple(jnp.mean(s, axis=0) for s in enc_samples)
        var_encs = tuple(jnp.var(s, axis=0) for s in enc_samples)

        return McDropoutPrediction(
            mean_predictions=mean_preds,
            var_predictions=var_preds,
            mean_encoder_outputs=mean_encs,
            var_encoder_outputs=var_encs,
            samples=dec_samples if return_samples else None,
        )

    # ------------------------------------------------------------------ #
    # ModelBase hooks (checkpointing & labelling)
    # ------------------------------------------------------------------ #

    @classmethod
    def from_config(cls, config: PbnConfig, *, key: PRNGKeyArray) -> "PredictiveBrainNetwork":
        """Build a ``PredictiveBrainNetwork`` from a ``PbnConfig``."""
        return cls(config, key=key)

    @classmethod
    def zero_activities(cls, config: PbnConfig) -> PbnState:
        """Build an unbatched all-zero ``PbnState`` skeleton from ``config``."""
        priors = tuple(jnp.zeros(spec.in_shape, dtype=jnp.float32) for spec in config.level_specs)
        memories = tuple(
            jnp.zeros(
                memory_state_shape(
                    config.get(spec, "memory_kind"),
                    spec.out_shape,
                    spec.opts_dict("memory_options"),
                ),
                dtype=jnp.float32,
            )
            for spec in config.level_specs
        )
        sigreg_states = tuple(
            zero_sigreg_state(
                config.get(spec, "encoder_reg"),
                spec.out_shape,
                spec.opts_dict("encoder_reg_options"),
            )
            for spec in config.level_specs
        )
        return PbnState(priors=priors, memories=memories, sigreg_states=sigreg_states)

    @classmethod
    def layer_labels(cls, config: PbnConfig) -> List[str]:
        """Human-readable label per level matching ``metrics['per_level']``."""
        return list(config.names)
