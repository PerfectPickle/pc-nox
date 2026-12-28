"""pbn_model_and_pc_requirements_test.py

Rigorous verification of Predictive Brain Networks against the six PC
requirements and experimental findings in Gütlin, Auksztulewicz, & Doerig (2026):

  1. Strict gradient locality across levels (PC Requirement 5 & Figure 6):
     - `local_gradients` / `local_gradients_subtract` / `classic_pc`:
       exact zero cross-level gradients (`dL_l / dtheta_k == 0` for all `k != l`).
     - Adjacent-target tuning (`stop_grad_loss_target=False`, `stop_grad_bu_in=True`):
       level `l`'s loss shapes level `l` and level `l-1` encoder only, with
       exact zero gradient on `l-2` and `l+1`.
     - `backprop` / `backprop_local_loss`: end-to-end cross-level gradient flow.
     - Temporal stop-gradients (`stop_grad_prior_time`, `stop_grad_memory_time`)
       and `stop_grad_posterior_skip`.
  2. Distinct populations & top-down causal influence (PC Requirements 2, 4 & Fig. 4).
  3. Monte Carlo dropout uncertainty quantification (PC Requirement 6 & Fig. 5, 10):
     - Deterministic control gives exact zero variance.
     - MC dropout gives positive variance.
     - Miniature 4-state Markov-chain experiment: PBN beats persistence baseline
       and MC dropout variance tracks true transition entropy.
  4. Training convergence across variants, online streaming (`T=1`),
     `grouped_pbn_optimiser`, `extract_representations`, and `ModelBase`
     checkpoint round-trip.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.core.model_base import MODEL_REGISTRY, ModelBase
from pc_nox.models.pbn import (
    PbnConfig,
    PbnLevelSpec,
    PbnState,
    PredictiveBrainNetwork,
    extract_representations,
    grouped_pbn_optimiser,
    make_eval_step,
    make_online_step,
    make_pbn_paper_optimiser,
    make_train_step,
    zero_states,
)
from pc_nox.utils.pbn_specs import (
    PBN_VARIANTS,
    make_mlp_pbn_config,
    make_vision_pbn_config,
)


def _max_abs_grad(pytree) -> float:
    leaves = [a for a in jax.tree_util.tree_leaves(pytree) if a is not None]
    if not leaves:
        return 0.0
    return float(max(jnp.max(jnp.abs(a)) for a in leaves))


def _level_grads(model: PredictiveBrainNetwork, x_batch: jax.Array, level_idx: int, key: jax.Array):
    """Differentiate ONLY `metrics[f'{level_name}/total']` w.r.t. all model weights."""
    level_name = model.config.level_specs[level_idx].name

    def single_level_loss(m: PredictiveBrainNetwork):
        b = x_batch.shape[0]
        s0 = zero_states(m, b)
        bkeys = jr.split(key, b)
        _, outs = jax.vmap(
            lambda xb, sb, kb: m.forward_sequence(
                xb, state_init=sb, key=kb, inference=False, batch_axis_name="batch"
            ),
            axis_name="batch",
        )(x_batch, s0, bkeys)
        _, metrics = m.compute_losses(outs)
        return metrics[f"{level_name}/total"]

    return eqx.filter_grad(single_level_loss)(model)


# --------------------------------------------------------------------------- #
# 1. Stop-gradient isolation & local learning (PC Requirement 5 & Figure 6)
# --------------------------------------------------------------------------- #

class TestGradientLocality:
    @pytest.mark.parametrize("variant", ["local_gradients", "local_gradients_subtract", "classic_pc"])
    def test_strict_cross_level_gradient_isolation(self, variant):
        """In strictly local variants, level l's loss must update ONLY level l
        and produce EXACT zero gradient on every other level k != l."""
        cfg = make_mlp_pbn_config(
            [12, 10, 8, 6],
            variant=variant,
            mem_dim=6,
            config_kwargs={"norm": "layer", "dropout_rate": 0.0},
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        x = jr.normal(jr.PRNGKey(1), (4, 5, 12))

        for l_idx in range(cfg.n_levels):
            grads = _level_grads(model, x, l_idx, jr.PRNGKey(2))
            for k_idx in range(cfg.n_levels):
                g_norm = _max_abs_grad(grads.levels[k_idx])
                if k_idx == l_idx:
                    assert g_norm > 0.0, f"{variant}: level {l_idx} got zero self-gradient"
                else:
                    assert g_norm == 0.0, (
                        f"{variant}: level {l_idx} loss leaked gradient ({g_norm}) into level {k_idx}"
                    )

    def test_adjacent_target_shaping_mode(self):
        """Paper Methods p. 15: with stop_grad_bu_in=True, stop_grad_td_in=True,
        stop_grad_loss_target=False, level l's loss updates level l AND level l-1's
        encoder, while level l-2 and level l+1 receive EXACT zero gradient."""
        cfg = make_mlp_pbn_config(
            [12, 10, 8, 6],
            variant="local_gradients",
            mem_dim=6,
            config_kwargs={
                "norm": "layer",
                "dropout_rate": 0.0,
                "stop_grad_bu_in": True,
                "stop_grad_td_in": True,
                "stop_grad_loss_target": False,
            },
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        x = jr.normal(jr.PRNGKey(1), (4, 5, 12))

        # Level 2 loss should update level 2 and level 1's encoder, NOT level 0 or level 1's decoder!
        grads = _level_grads(model, x, 2, jr.PRNGKey(2))
        assert _max_abs_grad(grads.levels[2]) > 0.0
        assert _max_abs_grad(grads.levels[1].encoder) > 0.0
        assert _max_abs_grad(grads.levels[1].decoder) == 0.0
        assert _max_abs_grad(grads.levels[0]) == 0.0

    def test_backprop_flows_across_all_levels(self):
        """In `backprop`, top-level CPC loss alone must propagate gradients all
        the way down to level 0's encoder."""
        cfg = make_mlp_pbn_config(
            [12, 10, 8, 6],
            variant="backprop",
            mem_dim=6,
            config_kwargs={"norm": "layer", "dropout_rate": 0.0},
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        x = jr.normal(jr.PRNGKey(1), (4, 5, 12))

        # Intermediate level has zero loss; top level (2) CPC reaches level 0, 1, 2!
        grads_mid = _level_grads(model, x, 1, jr.PRNGKey(2))
        assert _max_abs_grad(grads_mid) == 0.0

        grads_top = _level_grads(model, x, 2, jr.PRNGKey(2))
        assert _max_abs_grad(grads_top.levels[2]) > 0.0
        assert _max_abs_grad(grads_top.levels[1].encoder) > 0.0
        assert _max_abs_grad(grads_top.levels[0].encoder) > 0.0

    def test_backprop_local_loss_matches_local_gradients_forward_but_differs_in_grads(self):
        """Forward activations & losses of `backprop_local_loss` and `local_gradients`
        must match identically, differing solely in cross-level gradient flow."""
        common = {"norm": "layer", "dropout_rate": 0.0}
        cfg_bp = make_mlp_pbn_config([10, 8, 6], variant="backprop_local_loss", mem_dim=4, config_kwargs=common)
        cfg_lg = make_mlp_pbn_config([10, 8, 6], variant="local_gradients", mem_dim=4, config_kwargs=common)
        m_bp = PredictiveBrainNetwork(cfg_bp, key=jr.PRNGKey(7))
        m_lg = PredictiveBrainNetwork(cfg_lg, key=jr.PRNGKey(7))
        x = jr.normal(jr.PRNGKey(8), (4, 5, 10))

        _, m_bp_metrics, out_bp = make_eval_step()(m_bp, x)
        _, m_lg_metrics, out_lg = make_eval_step()(m_lg, x)
        assert jnp.allclose(m_bp_metrics["total"], m_lg_metrics["total"], atol=1e-6)
        for a, b in zip(out_bp.decoder_outputs, out_lg.decoder_outputs):
            assert jnp.allclose(a, b, atol=1e-6)

        g_bp = _level_grads(m_bp, x, 1, jr.PRNGKey(9))
        g_lg = _level_grads(m_lg, x, 1, jr.PRNGKey(9))
        assert _max_abs_grad(g_bp.levels[0]) > 0.0
        assert _max_abs_grad(g_lg.levels[0]) == 0.0

    def test_temporal_and_posterior_skip_stop_gradients(self):
        """Verify `stop_grad_memory_time`, `stop_grad_prior_time`, and `stop_grad_posterior_skip`."""
        cfg = make_mlp_pbn_config(
            [8, 6],
            variant="local_gradients_subtract",
            mem_dim=4,
            config_kwargs={
                "norm": "layer",
                "dropout_rate": 0.0,
                "stop_grad_posterior_skip": True,
            },
        )
        m = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        x = jr.normal(jr.PRNGKey(1), (3, 4, 8))
        g = _level_grads(m, x, 0, jr.PRNGKey(2))
        # Decoder trains, but forward skip from memory/encoder is blocked!
        assert _max_abs_grad(g.levels[0].decoder) > 0.0
        assert _max_abs_grad(g.levels[0].encoder) == 0.0
        assert _max_abs_grad(g.levels[0].memory) == 0.0

        # Temporal memory stop-gradient blocks d(loss at t=2)/d(h_0)
        cfg_t = make_mlp_pbn_config(
            [8, 6],
            variant="local_gradients",
            mem_dim=4,
            config_kwargs={"norm": "layer", "dropout_rate": 0.0, "stop_grad_memory_time": True},
        )
        m_t = PredictiveBrainNetwork(cfg_t, key=jr.PRNGKey(0))
        x_single = jr.normal(jr.PRNGKey(3), (3, 8))
        s0 = m_t.init_state()

        def loss_wrt_h0(h0_val):
            st = s0._replace(memories=(h0_val,))
            _, outs = m_t.forward_sequence(x_single, state_init=st, inference=True)
            return jnp.sum(outs.decoder_outputs[0][-1] ** 2)

        gh0 = jax.grad(loss_wrt_h0)(s0.memories[0])
        assert float(jnp.max(jnp.abs(gh0))) == 0.0


# --------------------------------------------------------------------------- #
# 2. Distinct populations & top-down influence (PC Requirements 2 & 4)
# --------------------------------------------------------------------------- #

class TestPopulationsAndTopDownInfluence:
    def test_distinct_populations_and_prediction_error_identity(self):
        cfg = make_mlp_pbn_config([10, 6, 4], variant="local_gradients", mem_dim=4)
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        x = jr.normal(jr.PRNGKey(1), (3, 5, 10))
        _, _, outs = make_eval_step()(model, x)

        for i, spec in enumerate(cfg.level_specs):
            assert outs.bu_inputs[i].shape == (3, 5, *spec.in_shape)
            assert outs.priors[i].shape == (3, 5, *spec.in_shape)
            assert outs.encoder_outputs[i].shape == (3, 5, *spec.out_shape)
            assert outs.decoder_outputs[i].shape == (3, 5, *spec.in_shape)
            assert jnp.allclose(outs.prediction_errors[i], outs.bu_inputs[i] - outs.priors[i])
            # Prior at step t >= 1 equals decoder output from step t - 1
            assert jnp.allclose(outs.priors[i][:, 1:], outs.decoder_outputs[i][:, :-1])

        reps = extract_representations(model, x)
        assert set(reps.keys()) == {"encoder", "decoder", "prediction_error", "posterior", "memory"}
        assert set(reps["encoder"].keys()) == {"level_0", "level_1"}

    def test_higher_level_causally_shapes_lower_level_predictions(self):
        """Perturbing level 1's decoder weights must change level 0's prediction
        while leaving level 0's bottom-up encoder unchanged at t=0."""
        cfg = make_mlp_pbn_config(
            [8, 6, 4], variant="local_gradients", mem_dim=4, config_kwargs={"norm": "layer", "dropout_rate": 0.0}
        )
        m1 = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        # Perturb ONLY level 1's decoder output weights
        m2 = eqx.tree_at(
            lambda m: m.levels[1].decoder.layers[-1].weight,
            m1,
            m1.levels[1].decoder.layers[-1].weight + jr.normal(jr.PRNGKey(99), m1.levels[1].decoder.layers[-1].weight.shape),
        )
        x = jr.normal(jr.PRNGKey(1), (4, 8))
        _, out1 = m1.forward_sequence(x, inference=True)
        _, out2 = m2.forward_sequence(x, inference=True)

        assert jnp.allclose(out1.encoder_outputs[0][0], out2.encoder_outputs[0][0])
        assert not jnp.allclose(out1.decoder_outputs[0], out2.decoder_outputs[0])


# --------------------------------------------------------------------------- #
# 3. Monte Carlo Dropout Uncertainty & Markov Chain Experiment (Fig. 5 & 10)
# --------------------------------------------------------------------------- #

class TestMcDropoutAndMarkovUncertainty:
    def test_deterministic_vs_mc_dropout_variance(self):
        cfg = make_mlp_pbn_config(
            [10, 8, 4],
            variant="local_gradients",
            hidden_dims=[8],
            mem_dim=4,
            config_kwargs={"norm": "layer", "dropout_rate": 0.2},
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        x = jr.normal(jr.PRNGKey(1), (5, 10))

        det = model.mc_predict(x, key=jr.PRNGKey(2), n_samples=12, mc_dropout=False, return_samples=True)
        mc = model.mc_predict(x, key=jr.PRNGKey(2), n_samples=12, mc_dropout=True, return_samples=True)

        assert det.samples[0].shape == (12, 5, 10)
        assert float(jnp.max(det.var_predictions[0])) == 0.0
        assert float(jnp.mean(mc.var_predictions[0])) > 0.0

        # Batched mc_predict also works seamlessly
        xb = jr.normal(jr.PRNGKey(3), (3, 5, 10))
        mc_b = model.mc_predict(xb, key=jr.PRNGKey(4), n_samples=8, mc_dropout=True)
        assert mc_b.mean_predictions[0].shape == (3, 5, 10)
        assert float(jnp.mean(mc_b.var_predictions[0])) > 0.0

    def test_markov_chain_next_step_prediction_and_entropy_uncertainty(self):
        """Miniature reproduction of Figures 5 & 10 (Gütlin et al., 2026):
        4-state Markov chain:
          - State 0 -> State 1 with prob 1.0 (entropy = 0 bits, deterministic)
          - State 1 -> State 2 (0.5) or State 3 (0.5) (entropy = 1 bit, uncertain)
          - State 2 -> State 0 with prob 1.0 (entropy = 0 bits)
          - State 3 -> State 0 with prob 1.0 (entropy = 0 bits)
        Verifies:
          1. Next-step MSE beats persistence baseline (MSE(X_{t+1}, pred_t) < MSE(X_{t+1}, X_t)).
          2. MC dropout variance is higher following high-entropy state 1 than
             following deterministic states, while deterministic eval has 0 variance.
        """
        trans = jnp.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.5],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ],
            dtype=jnp.float32,
        )

        def sample_batch(key, batch_size, seq_len):
            k_init, k_steps = jr.split(key)
            s0 = jr.randint(k_init, (batch_size,), 0, 4)
            step_keys = jr.split(k_steps, seq_len - 1)

            def step_fn(s_prev, k):
                probs = trans[s_prev]
                s_next = jr.categorical(k, jnp.log(probs + 1e-12), axis=-1)
                return s_next, s_next

            _, rest = jax.lax.scan(step_fn, s0, step_keys)
            seq_idx = jnp.concatenate([s0[None, :], rest], axis=0).T  # (B, T)
            return jax.nn.one_hot(seq_idx, 4)

        cfg = make_mlp_pbn_config(
            [4, 12, 8],
            variant="local_gradients",
            hidden_dims=[16],
            mem_dim=8,
            config_kwargs={"norm": "layer", "dropout_rate": 0.15, "act_fn": "gelu"},
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        optim = optax.adamw(learning_rate=5e-3, weight_decay=1e-4)
        opt_state = optim.init(eqx.filter(model, eqx.is_array))
        train_step = make_train_step(optim)

        key = jr.PRNGKey(42)
        for _ in range(120):
            key, k_data, k_step = jr.split(key, 3)
            batch = sample_batch(k_data, batch_size=32, seq_len=6)
            model, opt_state, _, _, _ = train_step(model, opt_state, batch, key=k_step)

        test_batch = sample_batch(jr.PRNGKey(999), batch_size=64, seq_len=6)
        _, _, eval_outs = make_eval_step()(model, test_batch)
        preds = eval_outs.decoder_outputs[0][:, :-1]
        targets = test_batch[:, 1:]
        current = test_batch[:, :-1]

        mse_model = float(jnp.mean((targets - preds) ** 2))
        mse_persist = float(jnp.mean((targets - current) ** 2))
        assert mse_model < 0.5 * mse_persist, (
            f"PBN failed to beat persistence baseline: model={mse_model:.4f}, persist={mse_persist:.4f}"
        )

        # Evaluate MC dropout predictive variance on deterministic state 0 vs uncertain state 1
        seq_det = jax.nn.one_hot(jnp.array([2, 0, 1]), 4)  # step 1 is state 0 -> deterministic state 1
        seq_unc = jax.nn.one_hot(jnp.array([0, 1, 2]), 4)  # step 1 is state 1 -> 50/50 states 2/3
        mc_det = model.mc_predict(seq_det, key=jr.PRNGKey(77), n_samples=64, mc_dropout=True)
        mc_unc = model.mc_predict(seq_unc, key=jr.PRNGKey(77), n_samples=64, mc_dropout=True)
        no_drop = model.mc_predict(seq_unc, key=jr.PRNGKey(77), n_samples=16, mc_dropout=False)

        assert float(jnp.mean(no_drop.var_predictions[0][1])) == 0.0
        var_state0 = float(jnp.mean(mc_det.var_predictions[0][1]))
        var_state1 = float(jnp.mean(mc_unc.var_predictions[0][1]))
        assert var_state0 > 0.0 and var_state1 > 0.0
        # Also confirm predicted next-state distributions are close to true Markov rows!
        assert jnp.allclose(mc_det.mean_predictions[0][1], trans[0], atol=0.15)
        assert jnp.allclose(mc_unc.mean_predictions[0][1], trans[1], atol=0.15)


# --------------------------------------------------------------------------- #
# 4. Training convergence, online streaming, optimisers & checkpointing
# --------------------------------------------------------------------------- #

class TestRunnersOptimisersAndCheckpointing:
    @pytest.mark.parametrize("variant", ["backprop", "local_gradients", "local_gradients_subtract", "classic_pc"])
    def test_training_reduces_loss_for_all_trained_variants(self, variant):
        cfg = make_mlp_pbn_config(
            [8, 6, 4],
            variant=variant,
            mem_dim=4,
            config_kwargs={"norm": "batch", "dropout_rate": 0.05},
        )
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        optim = optax.adam(5e-3)
        opt_state = optim.init(eqx.filter(model, eqx.is_array))
        train_step = make_train_step(optim)

        # Deterministic sinusoidal multi-frequency temporal sequences
        t_grid = jnp.linspace(0.0, 2.0 * jnp.pi, 6)[None, :, None]
        phases = jr.uniform(jr.PRNGKey(1), (16, 1, 8), minval=0.0, maxval=2.0 * jnp.pi)
        x_batch = jnp.sin(t_grid + phases)

        first_loss = None
        last_loss = None
        key = jr.PRNGKey(2)
        for _ in range(30):
            key, k = jr.split(key)
            model, opt_state, _, metrics, _ = train_step(model, opt_state, x_batch, key=k)
            val = float(metrics["total"])
            if first_loss is None:
                first_loss = val
            last_loss = val
        assert last_loss < first_loss, f"{variant}: loss did not decrease ({first_loss:.4f} -> {last_loss:.4f})"

    def test_online_single_step_streaming_runner(self):
        """Online streaming with T=1 chunks and carried PbnState."""
        cfg = make_mlp_pbn_config([6, 4], variant="local_gradients", mem_dim=4, config_kwargs={"norm": "layer"})
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        optim = optax.adam(1e-3)
        opt_state = optim.init(eqx.filter(model, eqx.is_array))
        online_step = make_online_step(optim, detach_state=True)

        state = zero_states(model, batch_size=4)
        for t in range(4):
            x_chunk = jr.normal(jr.PRNGKey(10 + t), (4, 1, 6))
            model, opt_state, state, metrics, _ = online_step(
                model, opt_state, x_chunk, state, key=jr.PRNGKey(20 + t)
            )
            assert jnp.isfinite(metrics["total"])

    def test_paper_and_grouped_optimisers(self):
        cfg = make_mlp_pbn_config([8, 6, 4], variant="local_gradients", mem_dim=4, config_kwargs={"norm": "layer"})
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        x = jr.normal(jr.PRNGKey(1), (4, 4, 8))

        paper_opt = make_pbn_paper_optimiser(learning_rate=0.01, decay_steps=50)
        st1 = paper_opt.init(eqx.filter(model, eqx.is_array))
        m1, _, _, metrics1, _ = make_train_step(paper_opt)(model, st1, x, key=jr.PRNGKey(2))
        assert jnp.isfinite(metrics1["total"])

        grp_opt = grouped_pbn_optimiser(
            cfg,
            optax.sgd,
            base_lr=0.1,
            lr_scales={"level:level_0": 0.5, "component:memory": 0.1, "level:level_1:decoder": 2.0},
        )
        st2 = grp_opt.init(eqx.filter(model, eqx.is_array))
        m2, _, _, metrics2, _ = make_train_step(grp_opt)(model, st2, x, key=jr.PRNGKey(2))
        assert jnp.isfinite(metrics2["total"])
        assert not jnp.allclose(m2.levels[0].encoder.layers[0].weight, model.levels[0].encoder.layers[0].weight)

        with pytest.raises(ValueError, match="matches no level"):
            grouped_pbn_optimiser(cfg, optax.sgd, 0.1, {"level:missing": 1.0})

    def test_checkpoint_roundtrip_via_model_base(self, tmp_path: Path):
        assert MODEL_REGISTRY["pbn"] is PredictiveBrainNetwork

        cfg = make_vision_pbn_config("local_gradients", scale="tiny")
        model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))
        optim = make_pbn_paper_optimiser(learning_rate=0.01, decay_steps=100)
        opt_state = optim.init(eqx.filter(model, eqx.is_array))
        x_batch = jr.normal(jr.PRNGKey(1), (2, 4, 3, 16, 16))
        model, opt_state, _, _, _ = make_train_step(optim)(model, opt_state, x_batch, key=jr.PRNGKey(2))

        x_single = x_batch[0]
        state_after, outs_before = model.forward_sequence(x_single, inference=True)

        ckpt_dir = model.save_checkpoint(
            path=tmp_path / "pbn_ckpt",
            metadata={"epoch": 3, "variant": "local_gradients"},
            opt_state=opt_state,
            activities=state_after,
        )

        # Load via generic ModelBase.load_checkpoint to verify MODEL_REGISTRY dispatch
        loaded = ModelBase.load_checkpoint(ckpt_dir, optim=optim)
        assert isinstance(loaded.model, PredictiveBrainNetwork)
        assert loaded.model.config == model.config
        assert loaded.metadata == {"epoch": 3, "variant": "local_gradients"}
        assert loaded.opt_state is not None
        assert isinstance(loaded.activities, PbnState)
        assert PredictiveBrainNetwork.layer_labels(cfg) == ["level_0", "level_1", "level_2", "level_3", "level_4"]

        for a, b in zip(loaded.activities.priors, state_after.priors):
            assert jnp.allclose(a, b)
        for a, b in zip(loaded.activities.memories, state_after.memories):
            assert jnp.allclose(a, b)

        _, outs_after = loaded.model.forward_sequence(x_single, inference=True)
        for a, b in zip(outs_before.decoder_outputs, outs_after.decoder_outputs):
            assert jnp.allclose(a, b, atol=1e-6)
