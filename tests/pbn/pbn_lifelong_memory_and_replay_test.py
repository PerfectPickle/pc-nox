"""pbn_lifelong_memory_and_replay_test.py

Rigorous GPU tests for Branch 3 (`feat/pbn-lifelong-memory-and-generative-replay`):
  1. `PredictiveBrainNetwork.decode_from_latents` + `decode_mode="auto"` /
     `"native_decoder"` + `memory_scope="top_dense"` on high-D 3-D visual frames
     (`obs_dim = 768 > 256`), unlocking Tier-2/2.5/3 visual decoding without
     raw pixel caches.
  2. `PbnContinualAnchorState` (slow-EMA semantic anchor + online diagonal
     synaptic importance + lower-level crystallisation) protects Tier-1 weights
     and reduces forgetting on an `A -> B -> A` online regime switch.
  3. Closed-loop CLS Tier-1 replay (`"keyframe"` and `"generative_latent"` modes)
     + periodic `auto_refresh_every` + full checkpoint round-trip.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from pc_nox.models.pbn import (
    PbnContinualAnchorConfig,
    PbnMemoryHierarchyConfig,
    PbnReplayConfig,
    PredictiveBrainNetwork,
    build_pbn_system,
    decode_pbn_memory_latent,
    load_pbn_system_checkpoint,
    save_pbn_system_checkpoint,
)
from pc_nox.utils.pbn_specs import make_agentic_pbn_config


class TestNativeTopDownMemoryDecoding:
    def test_decode_from_latents_and_top_dense_scope_on_high_dim_images(self):
        """On (3, 16, 16) images (768-D > readout_max_obs_dim=256), `decode_mode='auto'`
        and `memory_scope='top_dense'` must decode Tier-2/2.5/3 natively via PBN's own
        top-down decoders with cache_obs_anchors=False!"""
        hcfg = PbnMemoryHierarchyConfig(
            cache_obs_anchors=False,
            memory_scope="top_dense",
            decode_mode="auto",
        )
        sys = build_pbn_system(
            (3, 16, 16),
            stage_shapes=((8, 8, 8), (12, 4, 4), (16,), (12,)),
            action_dim=2,
            enable_product_key=True,
            hier_config=hcfg,
            config_kwargs={"dropout_rate": 0.0},
            key=jr.PRNGKey(0),
        )
        # Only compact 1-D dense upper levels (2, 3) are selected!
        assert sys.latent_levels == (2, 3)
        assert sys.hier_state.obs_readout.enabled is False
        assert sys.hier_state.wmcahn.obs_vals.shape[1] == 0

        m, os_, hs = sys.model, sys.opt_state, sys.hier_state
        # Verify native decoder produces valid (3, 16, 16) image directly from packed z
        y_dec, can_dec = decode_pbn_memory_latent(
            m, hs.obs_readout, jnp.ones_like(hs.prev_z) * 0.2, sys.latent_levels, sys.hier_config
        )
        assert bool(can_dec) is True
        assert y_dec.shape == (3, 16, 16)
        assert bool(jnp.all(jnp.isfinite(y_dec)))

        for t in range(6):
            frame = jr.normal(jr.PRNGKey(10 + t), (3, 16, 16))
            u = jnp.array([0.5, -0.5])
            m, os_, hs, met, _ = sys.step_fn(m, os_, hs, frame, control_input=u, key=jr.PRNGKey(20 + t))
            assert jnp.isfinite(met["tier1_mse"])
            assert jnp.isfinite(met["tier2_mse"])
            assert jnp.isfinite(met["tier25_mse"])
            assert jnp.isfinite(met["tier3_mse"])
        # Because native decoding works, tier2_mse should differ from tier1_mse after warmup
        assert abs(float(met["tier2_mse"]) - float(met["tier1_mse"])) > 1e-6


class TestLifelongAnchorAndGenerativeReplay:
    @pytest.mark.parametrize("replay_mode", ["generative_latent", "keyframe"])
    def test_continual_anchor_and_cls_replay_reduce_regime_switch_forgetting(self, replay_mode):
        """On an online B=1 `Regime A -> Regime B -> Regime A` stream, Tier-1 continual
        anchor + closed-loop CLS replay must reduce forgetting upon returning to Regime A."""
        # Regime A: low-frequency wave; Regime B: orthogonal high-frequency wave
        t_a = np.arange(55, dtype=np.float32)
        t_b = np.arange(55, dtype=np.float32)
        d = 6
        reg_a = jnp.asarray(np.stack([np.sin(0.35 * t_a + 0.5 * j) for j in range(d)], axis=-1))
        reg_b = jnp.asarray(np.stack([np.cos(1.15 * t_b - 0.7 * j) * 1.3 for j in range(d)], axis=-1))

        def run_regime_switch(enable_lifelong: bool) -> float:
            hcfg = PbnMemoryHierarchyConfig(
                enable_titans_hope=False,
                enable_wmcahn=False,
                enable_dp_pam=False,
                enable_continual_anchor=enable_lifelong,
                continual_anchor_config=PbnContinualAnchorConfig(
                    ema_decay=0.985,
                    anchor_strength=0.18,
                    crystallise_lower_levels=True,
                    lower_level_min_scale=0.4,
                    warmup_steps=15,
                ),
                enable_tier1_replay=enable_lifelong,
                replay_config=PbnReplayConfig(
                    capacity=64,
                    mode=replay_mode,
                    replay_every=4,
                    replay_batch_size=3,
                    replay_lr_scale=0.6,
                    min_buffer_fill=6,
                ),
            )
            sys = build_pbn_system(
                d,
                widths=[d, 10, 6],
                memory_kind="dpc_cgc",
                learning_rate=6e-3,
                enable_titans_hope=False,
                enable_wmcahn=False,
                enable_dp_pam=False,
                hier_config=hcfg,
                config_kwargs={"dropout_rate": 0.0},
                key=jr.PRNGKey(42),
            )
            m, os_, hs = sys.model, sys.opt_state, sys.hier_state
            step_i = 0
            # Phase 1: Learn Regime A
            for t in range(len(reg_a)):
                m, os_, hs, _, _ = sys.step_fn(m, os_, hs, reg_a[t], key=jr.PRNGKey(1000 + step_i))
                step_i += 1
            # Phase 2: Learn Regime B
            for t in range(len(reg_b)):
                m, os_, hs, _, _ = sys.step_fn(m, os_, hs, reg_b[t], key=jr.PRNGKey(1000 + step_i))
                step_i += 1
            # Phase 3: Evaluate immediate re-entry on Regime A (first 12 steps, frozen Tier-1)
            reentry_mses = []
            for t in range(12):
                _, _, hs, met, _ = sys.step_fn(m, None, hs, reg_a[t], key=jr.PRNGKey(1000 + step_i))
                step_i += 1
                if t >= 2:
                    reentry_mses.append(float(met["tier1_mse"]))
            return float(np.mean(reentry_mses))

        mse_plain = run_regime_switch(False)
        mse_lifelong = run_regime_switch(True)
        assert np.isfinite(mse_lifelong)
        assert mse_lifelong < mse_plain, (
            f"mode={replay_mode}: expected lifelong ({mse_lifelong:.4f}) < plain ({mse_plain:.4f})"
        )

    def test_auto_refresh_and_full_lifelong_checkpoint_roundtrip(self, tmp_path: Path):
        """Verify periodic auto_refresh_every + continual_anchor + replay_buffer serialise cleanly."""
        hcfg = PbnMemoryHierarchyConfig(
            enable_continual_anchor=True,
            enable_tier1_replay=True,
            replay_config=PbnReplayConfig(capacity=32, mode="generative_latent", replay_every=3, min_buffer_fill=2),
            auto_refresh_every=4,
            enable_product_key=True,
            enable_stratified_novelty=True,
        )
        sys = build_pbn_system(
            6,
            widths=[6, 8, 4],
            action_dim=2,
            intero_dim=1,
            hier_config=hcfg,
            config_kwargs={"dropout_rate": 0.0},
            key=jr.PRNGKey(77),
        )
        m, os_, hs = sys.model, sys.opt_state, sys.hier_state
        for t in range(7):
            x = jr.normal(jr.PRNGKey(300 + t), (6,))
            u = jnp.array([1.0, -0.5])
            m, os_, hs, met, _ = sys.step_fn(
                m, os_, hs, x, control_input=u, intero_target=jnp.array([0.3]), key=jr.PRNGKey(400 + t)
            )
            assert jnp.isfinite(met["combined_mse"])
            assert jnp.isfinite(met["tier1_replay_loss"])

        assert hs.continual_anchor is not None and int(hs.continual_anchor.steps) >= 5
        assert hs.replay_buffer is not None and int(jnp.sum(hs.replay_buffer.valid)) >= 5

        ckpt = save_pbn_system_checkpoint(
            m, hs, sys.latent_levels, sys.hier_config,
            path=tmp_path / "lifelong_ckpt",
            opt_state=os_,
        )
        loaded = load_pbn_system_checkpoint(ckpt, optim=sys.param_optim)
        assert loaded.hier_config.enable_continual_anchor is True
        assert loaded.hier_config.enable_tier1_replay is True
        assert loaded.hier_config.auto_refresh_every == 4
        assert loaded.hier_state.continual_anchor is not None
        assert loaded.hier_state.replay_buffer is not None
        assert jnp.allclose(loaded.hier_state.replay_buffer.prev_items, hs.replay_buffer.prev_items)

    def test_skip_consistent_native_decode_matches_forward_decoder_exactly(self):
        from pc_nox.models.pbn import decode_pbn_memory_latent, pack_pbn_context

        sys = build_pbn_system(
            (3, 16, 16),
            stage_shapes=((8, 8, 8), (12, 4, 4), (16,)),
            memory_scope="all",
            decode_mode="auto",
            config_kwargs={"dropout_rate": 0.0},
            key=jr.PRNGKey(88),
        )
        m = sys.model
        st0 = m.init_state()
        x = jr.normal(jr.PRNGKey(89), (3, 16, 16))
        _, out = m.step(x, st0, inference=True)
        z_exact = pack_pbn_context(out, m, sys.latent_levels, sys.hier_config)
        y_rec, can_dec = decode_pbn_memory_latent(
            m,
            sys.hier_state.obs_readout,
            z_exact,
            sys.latent_levels,
            sys.hier_config,
            base_skips=out.memory_outputs,
            top_td=out.td_inputs[-1],
        )
        assert bool(can_dec)
        assert jnp.allclose(y_rec, out.decoder_outputs[0], atol=1e-5)
