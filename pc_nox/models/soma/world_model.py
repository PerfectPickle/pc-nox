r"""soma/world_model.py

SOMA (`State-space Oscillatory Memory & Agency`): a lean, fractal, online-first
($B=1, T=1$) continual world model and Active Inference planner built from four
tightly integrated, mathematically verified pillars:

  1. **Optional Modality Adapter** (`obs_dim -> latent_dim`, ready for raw
     vectors, PBN Online-SIGReg latents, multimodal pretrained embeddings like
     DINOv3 + proprioception, or 1–8D micro Agentic Neuron Unit drives).
  2. **Direct-Rotation Complex-Oscillatory Delta-SSM** (`OscillatoryDeltaSSM`):
     exponential-trapezoidal discretization, BIBO-stable complex rotations +
     selective Delta-Rule erasure, exact $O(1)$ branching snapshots, and zero-BPTT
     online eligibility traces.
  3. **Bootstrapped Heteroscedastic Prediction Ensemble** ($E \ge 2$ members):
     predicts next latent $(\hat{z}_{t+1}^{(e)}, \hat{\sigma}_{z}^{2,(e)})$ and
     optional interoception $(\hat{\iota}_{t+1}^{(e)}, \hat{\sigma}_{\iota}^{2,(e)})$
     from SSM readout + current state + action, disentangling reducible epistemic
     BALD Information Gain from irreducible aleatoric ambiguity (Noisy-TV safe).
  4. **Closed-Form Robust gHGF Meta-Filter + Fisher Slow-EMA Anchor + Coverage
     Snippet Replay**: separates environmental volatility (regime shifts) from
     sensor noise (Noisy TVs) to gate plasticity, anchor stiffness, and System-2
     deliberation, while rehearsing contiguous trajectory snippets directly into
     model weights with functional coordinate anchoring.

Active Inference planners (`plan_soma_discrete_efe`, `plan_soma_continuous_efe`)
use **Common Random Numbers (CRN)**, **stratified-by-$a_0$ sampling** (zero CEM
duplicate-counting bias), **action-driven imagination phase** (zero phase
random-walk decoherence), **variance-aware pragmatic risk**, and **System-2 ->
System-1 KL habit distillation**.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, ClassVar, Dict, NamedTuple, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray

from pc_nox.core.model_base import ModelBase

from .continual import (
    ContinualAnchorConfig,
    SlowEmaAnchorState,
    SnippetBufferConfig,
    SnippetReplayBuffer,
    apply_anchored_update,
    functional_anchor_loss,
    init_continual_anchor,
    init_snippet_buffer,
    push_and_maybe_store_snippet,
    query_snippet_memory,
    reset_snippet_staging,
    sample_replay_snippets,
)
from .ghgf import (
    GhgfConfig,
    GhgfState,
    GhgfStepResult,
    init_ghgf_state,
    pool_residuals_for_ghgf,
    step_ghgf,
)
from .ssm import (
    OscillatoryDeltaSSM,
    OscillatoryDeltaSsmConfig,
    SsmState,
    SsmTraces,
)

_HI = jax.lax.Precision.HIGHEST
_TWO_PI_E = 2.0 * math.pi * math.e


# --------------------------------------------------------------------------- #
# 1. Configuration & Vectorized Heteroscedastic Ensemble Heads
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SomaConfig:
    """Static, hashable configuration for `SomaModel` (ModelBase compatible)."""

    obs_dim: int
    latent_dim: Optional[int] = None
    action_dim: int = 0
    intero_dim: int = 0
    # SSM core
    num_modes: int = 16
    state_channels: int = 32
    mimo_rank: int = 1
    use_delta_rule: bool = True
    use_trapezoidal: bool = True
    action_driven_phase: bool = True
    min_damping: float = 1e-3
    max_horizon: float = 64.0
    phase_lr_scale: float = 0.25
    trace_mode: str = "fast_local"
    # Bootstrapped heteroscedastic ensemble
    n_ensemble: int = 4
    head_hidden_dim: int = 64
    residual_latent: bool = True
    var_min: float = 1e-3
    var_max: float = 4.0
    var_init: float = 0.05
    nll_beta: float = 0.75  # Seitzer et al. (ICLR 2022) beta-NLL: preserves exact var=err^2 calibration while preventing 1/var downweighting of sharp transitions
    bootstrap_prob: float = 0.85
    intero_loss_weight: float = 2.0
    # gHGF meta-filter
    ghgf_channels: int = 4
    use_ghgf_gating: bool = True
    # Continual anchor & snippet CLS replay
    ema_decay: float = 0.998
    anchor_strength: float = 0.05
    regen_strength: float = 1e-4
    functional_anchor_weight: float = 0.25
    replay_capacity: int = 128
    snippet_len: int = 4
    replay_every: int = 8
    replay_batch_size: int = 4
    replay_lr_scale: float = 0.5
    open_loop_replay_weight: float = 0.5

    @property
    def resolved_latent_dim(self) -> int:
        return int(self.obs_dim) if self.latent_dim is None else int(self.latent_dim)

    @property
    def use_adapter(self) -> bool:
        return self.latent_dim is not None and int(self.latent_dim) != int(self.obs_dim)

    def __post_init__(self):
        if self.obs_dim < 1:
            raise ValueError(f"obs_dim must be >= 1, got {self.obs_dim}")
        if self.latent_dim is not None and self.latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1 when set, got {self.latent_dim}")
        if self.action_dim < 0 or self.intero_dim < 0:
            raise ValueError("action_dim and intero_dim must be >= 0")
        if self.n_ensemble < 2:
            raise ValueError(f"n_ensemble must be >= 2 for epistemic BALD IG, got {self.n_ensemble}")
        if not (0.0 < self.var_min < self.var_init < self.var_max):
            raise ValueError("must satisfy 0 < var_min < var_init < var_max")


class _HeteroscedasticHeadMember(eqx.Module):
    """Single residual MLP ensemble member predicting `(z_next, log_var_z, intero_next, log_var_i)`
    with multiplicative + additive FiLM action conditioning when `action_dim > 0`."""

    w1: Array
    b1: Array
    w2: Array
    b2: Array
    w_act_g1: Optional[Array]
    w_act_b1: Optional[Array]
    w_act_g2: Optional[Array]
    w_act_b2: Optional[Array]
    w_dz: Array
    b_dz: Array
    w_lvz: Array
    b_lvz: Array
    w_int: Optional[Array]
    b_int: Optional[Array]
    w_lvi: Optional[Array]
    b_lvi: Optional[Array]
    log_var_min: float = eqx.field(static=True)
    log_var_max: float = eqx.field(static=True)
    residual_latent: bool = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        latent_dim: int,
        intero_dim: int,
        hidden_dim: int,
        *,
        action_dim: int = 0,
        var_min: float,
        var_max: float,
        var_init: float,
        residual_latent: bool,
        key: PRNGKeyArray,
    ):
        k1, k2, k3, k4, k5, k6, ka1, ka2, ka3, ka4 = jr.split(key, 10)
        s1 = 1.0 / math.sqrt(max(in_dim, 1))
        s2 = 1.0 / math.sqrt(max(hidden_dim, 1))

        self.w1 = jr.normal(k1, (hidden_dim, in_dim), dtype=jnp.float32) * s1
        self.b1 = jnp.zeros((hidden_dim,), dtype=jnp.float32)
        self.w2 = jr.normal(k2, (hidden_dim, hidden_dim), dtype=jnp.float32) * s2
        self.b2 = jnp.zeros((hidden_dim,), dtype=jnp.float32)

        if int(action_dim) > 0:
            sa = 0.5 / math.sqrt(max(int(action_dim), 1))
            self.w_act_g1 = jr.normal(ka1, (hidden_dim, int(action_dim)), dtype=jnp.float32) * sa
            self.w_act_b1 = jr.normal(ka2, (hidden_dim, int(action_dim)), dtype=jnp.float32) * sa
            self.w_act_g2 = jr.normal(ka3, (hidden_dim, int(action_dim)), dtype=jnp.float32) * sa
            self.w_act_b2 = jr.normal(ka4, (hidden_dim, int(action_dim)), dtype=jnp.float32) * sa
        else:
            self.w_act_g1 = None
            self.w_act_b1 = None
            self.w_act_g2 = None
            self.w_act_b2 = None

        # Diverse small randomized priors on output head -> calibrated epistemic disagreement OOD
        self.w_dz = jr.normal(k3, (latent_dim, hidden_dim), dtype=jnp.float32) * (0.25 * s2)
        self.b_dz = jnp.zeros((latent_dim,), dtype=jnp.float32)

        lv_min = math.log(var_min)
        lv_max = math.log(var_max)
        lv_init = math.log(var_init)
        frac = min(max((lv_init - lv_min) / (lv_max - lv_min), 1e-5), 1.0 - 1e-5)
        lv_bias = math.log(frac / (1.0 - frac))

        self.w_lvz = jr.normal(k4, (latent_dim, hidden_dim), dtype=jnp.float32) * (0.05 * s2)
        self.b_lvz = jnp.full((latent_dim,), lv_bias, dtype=jnp.float32)

        if intero_dim > 0:
            self.w_int = jr.normal(k5, (intero_dim, hidden_dim), dtype=jnp.float32) * (0.15 * s2)
            self.b_int = jnp.zeros((intero_dim,), dtype=jnp.float32)
            self.w_lvi = jr.normal(k6, (intero_dim, hidden_dim), dtype=jnp.float32) * (0.05 * s2)
            self.b_lvi = jnp.full((intero_dim,), lv_bias, dtype=jnp.float32)
        else:
            self.w_int = None
            self.b_int = None
            self.w_lvi = None
            self.b_lvi = None

        self.log_var_min = float(lv_min)
        self.log_var_max = float(lv_max)
        self.residual_latent = bool(residual_latent)

    def __call__(self, feat: Array, z_base: Array, action: Optional[Array] = None) -> Tuple[Array, Array, Array, Array]:
        h = jnp.matmul(self.w1, feat, precision=_HI) + self.b1
        h = h * jax.lax.rsqrt(jnp.mean(h * h) + jnp.asarray(1e-5, dtype=feat.dtype))
        if self.w_act_g1 is not None and self.w_act_b1 is not None and action is not None:
            g1 = jnp.tanh(jnp.matmul(self.w_act_g1, action, precision=_HI))
            b1 = jnp.matmul(self.w_act_b1, action, precision=_HI)
            h = h * (1.0 + g1) + b1
        h = jax.nn.silu(h)

        h2 = jnp.matmul(self.w2, h, precision=_HI) + self.b2
        h2 = h2 * jax.lax.rsqrt(jnp.mean(h2 * h2) + jnp.asarray(1e-5, dtype=feat.dtype))
        if self.w_act_g2 is not None and self.w_act_b2 is not None and action is not None:
            g2 = jnp.tanh(jnp.matmul(self.w_act_g2, action, precision=_HI))
            b2 = jnp.matmul(self.w_act_b2, action, precision=_HI)
            h2 = h2 * (1.0 + g2) + b2
        h = h + jax.nn.silu(h2)

        dz = jnp.matmul(self.w_dz, h, precision=_HI) + self.b_dz
        z_next = (z_base + dz) if self.residual_latent else dz
        lvz_raw = jnp.matmul(self.w_lvz, h, precision=_HI) + self.b_lvz
        log_var_z = self.log_var_min + (self.log_var_max - self.log_var_min) * jax.nn.sigmoid(lvz_raw)

        if self.w_int is not None and self.b_int is not None and self.w_lvi is not None and self.b_lvi is not None:
            intero_next = jnp.matmul(self.w_int, h, precision=_HI) + self.b_int
            lvi_raw = jnp.matmul(self.w_lvi, h, precision=_HI) + self.b_lvi
            log_var_i = self.log_var_min + (self.log_var_max - self.log_var_min) * jax.nn.sigmoid(lvi_raw)
        else:
            intero_next = jnp.zeros((0,), dtype=feat.dtype)
            log_var_i = jnp.zeros((0,), dtype=feat.dtype)
        return z_next, log_var_z, intero_next, log_var_i


# --------------------------------------------------------------------------- #
# 2. SomaModel (ModelBase-compatible Equinox Module)
# --------------------------------------------------------------------------- #

class SomaModel(eqx.Module, ModelBase):
    """Unified SOMA world model combining optional modality adapter,
    `OscillatoryDeltaSSM`, and vectorized $E$-member heteroscedastic ensemble."""

    model_type: ClassVar[str] = "soma"
    config_cls: ClassVar[type] = SomaConfig

    config: SomaConfig = eqx.field(static=True)
    encoder: Optional[eqx.nn.Linear]
    decoder: Optional[eqx.nn.Linear]
    ssm: OscillatoryDeltaSSM
    ensemble: _HeteroscedasticHeadMember  # batched along axis 0 with size E

    def __init__(self, config: SomaConfig, *, key: PRNGKeyArray):
        self.config = config
        d_obs = int(config.obs_dim)
        d_lat = config.resolved_latent_dim
        d_act = int(config.action_dim)
        d_int = int(config.intero_dim)

        k_enc, k_dec, k_ssm, k_ens = jr.split(key, 4)
        if config.use_adapter:
            self.encoder = eqx.nn.Linear(d_obs, d_lat, use_bias=True, key=k_enc)
            self.decoder = eqx.nn.Linear(d_lat, d_obs, use_bias=True, key=k_dec)
        else:
            self.encoder = None
            self.decoder = None

        ssm_in = d_lat + d_act
        phase_dim = d_act if (d_act > 0 and config.action_driven_phase) else 0
        ssm_cfg = OscillatoryDeltaSsmConfig(
            in_dim=ssm_in,
            out_dim=d_lat,
            num_modes=config.num_modes,
            state_channels=config.state_channels,
            phase_dim=phase_dim,
            mimo_rank=config.mimo_rank,
            use_delta_rule=config.use_delta_rule,
            use_trapezoidal=config.use_trapezoidal,
            use_residual_skip=False,
            min_damping=config.min_damping,
            max_horizon=config.max_horizon,
            phase_lr_scale=config.phase_lr_scale,
            trace_mode=config.trace_mode,
        )
        self.ssm = OscillatoryDeltaSSM(ssm_cfg, key=k_ssm)

        # Ensemble receives [ssm_y, z_curr, action] (pre-norm z_curr preserves OOD norm cues!)
        ens_in = d_lat + d_lat + d_act
        ens_keys = jr.split(k_ens, int(config.n_ensemble))

        def _build_member(k_m):
            return _HeteroscedasticHeadMember(
                ens_in,
                d_lat,
                d_int,
                int(config.head_hidden_dim),
                action_dim=d_act,
                var_min=config.var_min,
                var_max=config.var_max,
                var_init=config.var_init,
                residual_latent=config.residual_latent,
                key=k_m,
            )

        self.ensemble = jax.vmap(_build_member)(ens_keys)

    def encode(self, obs: Array) -> Array:
        """Map incoming observation/embedding `(obs_dim,)` to compact latent `(latent_dim,)`."""
        x = jnp.reshape(jnp.asarray(obs, dtype=jnp.float32), (int(self.config.obs_dim),))
        if self.encoder is None:
            return x
        return self.encoder(x)

    def decode(self, z: Array) -> Array:
        """Map compact latent `(latent_dim,)` back to observation space `(obs_dim,)`."""
        z_v = jnp.reshape(jnp.asarray(z, dtype=jnp.float32), (self.config.resolved_latent_dim,))
        if self.decoder is None:
            return z_v
        return self.decoder(z_v)

    def _pack_ssm_input(self, z: Array, action: Optional[Array]) -> Tuple[Array, Optional[Array]]:
        d_act = int(self.config.action_dim)
        if d_act > 0:
            u = (
                jnp.zeros((d_act,), dtype=z.dtype)
                if action is None
                else jnp.reshape(jnp.asarray(action, dtype=z.dtype), (d_act,))
            )
            inp = jnp.concatenate([z, u], axis=0)
            p_ctrl = u if self.config.action_driven_phase else None
            return inp, p_ctrl
        return z, None

    def predict_ensemble(
        self,
        ssm_y: Array,
        z_curr: Array,
        action: Optional[Array] = None,
    ) -> Tuple[Array, Array, Array, Array]:
        """Evaluate all $E$ ensemble heads -> `(z_next_E, var_z_E, intero_E, var_i_E)`."""
        d_act = int(self.config.action_dim)
        if d_act > 0:
            u = (
                jnp.zeros((d_act,), dtype=z_curr.dtype)
                if action is None
                else jnp.reshape(jnp.asarray(action, dtype=z_curr.dtype), (d_act,))
            )
            feat = jnp.concatenate([ssm_y, z_curr, u], axis=0)
            z_e, lvz_e, i_e, lvi_e = jax.vmap(lambda mem: mem(feat, z_curr, u))(self.ensemble)
        else:
            feat = jnp.concatenate([ssm_y, z_curr], axis=0)
            z_e, lvz_e, i_e, lvi_e = jax.vmap(lambda mem: mem(feat, z_curr, None))(self.ensemble)
        return z_e, jnp.exp(lvz_e), i_e, jnp.exp(lvi_e)

    def step_dynamics(
        self,
        ssm_state: SsmState,
        z_curr: Array,
        action: Optional[Array] = None,
        *,
        dt: Union[float, Array] = 1.0,
    ) -> Tuple[SsmState, Array, Array, Array, Array, Array]:
        """Advance SSM by 1 tick on `(z_curr, action)` and evaluate ensemble predictions."""
        inp, p_ctrl = self._pack_ssm_input(z_curr, action)
        out = self.ssm.step(ssm_state, inp, phase_ctrl=p_ctrl, dt=dt)
        z_e, var_z_e, i_e, var_i_e = self.predict_ensemble(out.y, z_curr, action)
        return out.state, out.y, z_e, var_z_e, i_e, var_i_e

    def predict(
        self,
        ssm_state: SsmState,
        obs: Array,
        action: Optional[Array] = None,
        *,
        dt: Union[float, Array] = 1.0,
    ) -> Tuple[SsmState, Array]:
        """ModelBase.predict: single-step mean observation prediction from `(ssm_state, obs, action)`."""
        z = self.encode(obs)
        st_next, _, z_e, _, _, _ = self.step_dynamics(ssm_state, z, action, dt=dt)
        z_hat = jnp.mean(z_e, axis=0)
        return st_next, self.decode(z_hat)

    @classmethod
    def from_config(cls, config: SomaConfig, *, key: PRNGKeyArray) -> "SomaModel":
        return cls(config, key=key)

    @classmethod
    def zero_activities(cls, config: SomaConfig) -> SsmState:
        tmp = cls(config, key=jr.PRNGKey(0))
        return tmp.ssm.init_state()


# --------------------------------------------------------------------------- #
# 3. Runtime State & Online B=1, T=1 Continual Step
# --------------------------------------------------------------------------- #

class SomaRuntimeState(eqx.Module):
    """Complete pure-JAX online state for a SOMA agent/unit."""

    ssm_state: SsmState
    ssm_traces: SsmTraces
    ghgf_state: GhgfState
    anchor_state: SlowEmaAnchorState
    replay_buf: SnippetReplayBuffer
    opt_state: Any
    prev_obs: Array        # (obs_dim,) previous observation for true forward (obs_{t-1}, u_{t-1}) -> z_t snippets
    prev_z: Array          # (latent_dim,)
    prev_ssm_state: SsmState
    has_prev: Array        # () bool
    steps: Array           # () int32
    risk_scale_ema: Array  # () running dispersion scale for scale-invariant EFE
    ig_scale_ema: Array    # () running dispersion scale for scale-invariant EFE


def make_soma_configs(config: SomaConfig) -> Tuple[GhgfConfig, ContinualAnchorConfig, SnippetBufferConfig]:
    """Derive matched `(GhgfConfig, ContinualAnchorConfig, SnippetBufferConfig)` from `SomaConfig`."""
    d_lat = config.resolved_latent_dim
    ghgf_k = min(int(config.ghgf_channels), d_lat)
    ghgf_cfg = GhgfConfig(num_channels=max(1, ghgf_k))
    anc_cfg = ContinualAnchorConfig(
        ema_decay=config.ema_decay,
        anchor_strength=config.anchor_strength,
        regen_strength=config.regen_strength,
    )
    buf_cfg = SnippetBufferConfig(
        capacity=config.replay_capacity,
        snippet_len=config.snippet_len,
        obs_dim=config.obs_dim,
        action_dim=config.action_dim,
        target_dim=d_lat,
        intero_dim=config.intero_dim,
        key_dim=d_lat,
        outcome_dim=d_lat,
    )
    return ghgf_cfg, anc_cfg, buf_cfg


def init_soma_runtime(
    model: SomaModel,
    optim: optax.GradientTransformation,
) -> SomaRuntimeState:
    """Initialize a complete `SomaRuntimeState` matched to `model` and `optim`."""
    cfg = model.config
    ghgf_cfg, _, buf_cfg = make_soma_configs(cfg)
    ssm_st = model.ssm.init_state()
    return SomaRuntimeState(
        ssm_state=ssm_st,
        ssm_traces=model.ssm.init_traces(),
        ghgf_state=init_ghgf_state(ghgf_cfg),
        anchor_state=init_continual_anchor(model),
        replay_buf=init_snippet_buffer(buf_cfg),
        opt_state=optim.init(eqx.filter(model, eqx.is_inexact_array)),
        prev_obs=jnp.zeros((cfg.obs_dim,), dtype=jnp.float32),
        prev_z=jnp.zeros((cfg.resolved_latent_dim,), dtype=jnp.float32),
        prev_ssm_state=ssm_st,
        has_prev=jnp.asarray(False, dtype=jnp.bool_),
        steps=jnp.asarray(0, dtype=jnp.int32),
        risk_scale_ema=jnp.asarray(1.0, dtype=jnp.float32),
        ig_scale_ema=jnp.asarray(1.0, dtype=jnp.float32),
    )


def reset_soma_episode(model: SomaModel, rt: SomaRuntimeState) -> SomaRuntimeState:
    """Cleanly reset episodic temporal state (`ssm_state`, `ssm_traces`, `has_prev`,
    and snippet staging window) without losing learned weights, anchor, or replay buffer."""
    z_ssm = model.ssm.init_state()
    return eqx.tree_at(
        lambda r: (
            r.ssm_state,
            r.ssm_traces,
            r.prev_obs,
            r.prev_z,
            r.prev_ssm_state,
            r.has_prev,
            r.replay_buf,
        ),
        rt,
        (
            z_ssm,
            model.ssm.init_traces(),
            jnp.zeros_like(rt.prev_obs),
            jnp.zeros_like(rt.prev_z),
            z_ssm,
            jnp.asarray(False, dtype=jnp.bool_),
            reset_snippet_staging(rt.replay_buf),
        ),
    )


def soma_online_step(
    model: SomaModel,
    rt: SomaRuntimeState,
    obs_t: Array,
    optim: optax.GradientTransformation,
    *,
    action_prev: Optional[Array] = None,
    intero_t: Optional[Array] = None,
    dt: Union[float, Array] = 1.0,
    done: Union[bool, Array] = False,
    learn: bool = True,
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> Tuple[SomaModel, SomaRuntimeState, Dict[str, Array]]:
    """Run one strictly online $B=1, T=1$ SOMA step:
      1. Optional clean episode-boundary reset if `done` was flagged previously.
      2. Advance SSM with local eligibility traces on transition `(prev_z, action_prev) -> z_t`.
      3. Evaluate ensemble heteroscedastic prediction error -> step closed-form gHGF meta-filter.
      4. Apply gHGF-gated, Fisher-anchored, regenerative online update (zero BPTT!).
      5. Store contiguous trajectory snippet and run periodic CLS replay + functional anchoring.
    """
    cfg = model.config
    ghgf_cfg, anc_cfg, buf_cfg = make_soma_configs(cfg)
    k_boot, k_buf, k_rep = jr.split(key, 3)

    z_curr = jax.lax.stop_gradient(model.encode(obs_t))
    has_prev = rt.has_prev
    do_learn = jnp.asarray(learn, dtype=jnp.bool_) & has_prev

    # 1. Transition step from prev_z + action_prev -> predicts z_curr & intero_t
    inp_prev, p_ctrl = model._pack_ssm_input(rt.prev_z, action_prev)
    d_act = int(cfg.action_dim)
    u_vec = (
        jnp.zeros((d_act,), dtype=z_curr.dtype)
        if (d_act == 0 or action_prev is None)
        else jnp.reshape(jnp.asarray(action_prev, dtype=z_curr.dtype), (d_act,))
    )
    has_int = cfg.intero_dim > 0 and intero_t is not None
    i_tgt = (
        jax.lax.stop_gradient(jnp.reshape(jnp.asarray(intero_t, dtype=z_curr.dtype), (cfg.intero_dim,)))
        if has_int
        else None
    )

    # Bernoulli bootstrap mask over E ensemble members
    e_cnt = int(cfg.n_ensemble)
    bmask = jr.bernoulli(k_boot, float(cfg.bootstrap_prob), shape=(e_cnt,)).astype(jnp.float32)
    boot_w = jnp.where(jnp.sum(bmask) > 0.5, bmask, jnp.ones((e_cnt,), dtype=jnp.float32))

    # Helper computing bootstrapped heteroscedastic NLL given (ensemble, ssm_y)
    def _ens_loss_of(ens_m: _HeteroscedasticHeadMember, ssm_y: Array):
        if d_act > 0:
            feat = jnp.concatenate([ssm_y, rt.prev_z, u_vec], axis=0)
            z_e, lvz_e, i_e, lvi_e = jax.vmap(lambda m: m(feat, rt.prev_z, u_vec))(ens_m)
        else:
            feat = jnp.concatenate([ssm_y, rt.prev_z], axis=0)
            z_e, lvz_e, i_e, lvi_e = jax.vmap(lambda m: m(feat, rt.prev_z, None))(ens_m)
        var_z = jnp.exp(lvz_e)
        beta_nll = float(cfg.nll_beta)
        wz = jax.lax.stop_gradient(var_z ** beta_nll) if beta_nll > 0.0 else 1.0
        nll_z = 0.5 * jnp.mean(wz * (((z_e - z_curr[None, :]) ** 2) / var_z + lvz_e), axis=-1)
        if has_int:
            var_i = jnp.exp(lvi_e)
            wi = jax.lax.stop_gradient(var_i ** beta_nll) if beta_nll > 0.0 else 1.0
            nll_i = 0.5 * jnp.mean(wi * (((i_e - i_tgt[None, :]) ** 2) / var_i + lvi_e), axis=-1)
            tot_e = nll_z + float(cfg.intero_loss_weight) * nll_i
        else:
            tot_e = nll_z
        loss = jnp.sum(boot_w * tot_e) / jnp.maximum(jnp.sum(boot_w), 1.0)
        return loss, (z_e, var_z, i_e)

    # 2. Local online traced SSM gradient (zero BPTT!)
    ssm_out, traces_cand, _, g_ssm = model.ssm.step_with_traced_grad(
        rt.ssm_state,
        rt.ssm_traces,
        inp_prev,
        lambda y_t: _ens_loss_of(model.ensemble, y_t)[0],
        phase_ctrl=p_ctrl,
        dt=dt,
    )

    # 3. Local ensemble & adapter gradients at settled ssm_out.y
    (ens_loss, (z_e, var_z, _)), g_ens = eqx.filter_value_and_grad(_ens_loss_of, has_aux=True)(
        model.ensemble, jax.lax.stop_gradient(ssm_out.y)
    )

    # Optional adapter reconstruction loss (when latent_dim != obs_dim)
    if cfg.use_adapter and model.encoder is not None and model.decoder is not None:
        obs_vec = jnp.reshape(jnp.asarray(obs_t, dtype=jnp.float32), (cfg.obs_dim,))

        def _adapter_loss(enc_dec):
            enc, dec = enc_dec
            z_e0 = enc(obs_vec)
            x_rec = dec(z_e0)
            # Reconstruction + gentle unit-variance isotropic pull on latent norm
            rec_l = 0.5 * jnp.mean((x_rec - obs_vec) ** 2)
            iso_l = 0.05 * (jnp.mean(z_e0 * z_e0) - 1.0) ** 2
            return rec_l + iso_l

        _, (g_enc, g_dec) = eqx.filter_value_and_grad(_adapter_loss)((model.encoder, model.decoder))
    else:
        g_enc, g_dec = model.encoder, model.decoder

    full_grads = eqx.tree_at(
        lambda m: (m.encoder, m.decoder, m.ssm, m.ensemble),
        model,
        (g_enc, g_dec, g_ssm, g_ens),
        is_leaf=lambda x: x is None,
    )

    # 4. Closed-form gHGF Volatility vs Observation-Noise Meta-Filter
    mean_pred = jnp.mean(z_e, axis=0)
    pred_err = z_curr - mean_pred
    pred_mse = jnp.mean(pred_err ** 2)
    ep_var = jnp.mean(jnp.var(z_e, axis=0))
    al_var = jnp.mean(var_z)

    pooled_err = pool_residuals_for_ghgf(pred_err, ghgf_cfg.num_channels)
    ghgf_res = step_ghgf(rt.ghgf_state, pooled_err, ghgf_cfg, dt=dt)
    ghgf_next = jax.tree_util.tree_map(
        lambda a, b: jnp.where(has_prev, a, b), ghgf_res.state, rt.ghgf_state
    )

    pg_scalar = jnp.mean(ghgf_res.plasticity_gain) if cfg.use_ghgf_gating else jnp.asarray(1.0, dtype=jnp.float32)
    relax_scalar = jnp.mean(ghgf_res.anchor_relax) if cfg.use_ghgf_gating else jnp.asarray(0.0, dtype=jnp.float32)
    consolidate_ok = relax_scalar < jnp.asarray(0.6, dtype=jnp.float32)

    # 5. gHGF-modulated, Fisher-anchored, regenerative online update
    model_upd, opt_upd, anc_upd = apply_anchored_update(
        model,
        full_grads,
        rt.opt_state,
        optim,
        rt.anchor_state,
        anc_cfg,
        plasticity_gain=pg_scalar,
        anchor_relax=relax_scalar,
        consolidate_slow=consolidate_ok,
        should_update=do_learn,
    )

    # 6. Coverage-balanced episodic snippet storage of TRUE forward transitions (prev_obs, action_prev) -> (z_curr, intero_t)
    obs_vec_curr = jnp.reshape(jnp.asarray(obs_t, dtype=jnp.float32), (cfg.obs_dim,))
    buf_next = push_and_maybe_store_snippet(
        rt.replay_buf,
        rt.prev_obs,
        z_curr,
        summary_key=rt.prev_z,
        summary_outcome=z_curr,
        config=buf_cfg,
        action=action_prev,
        intero=i_tgt,
        surprise=pred_mse,
        should_store=has_prev,
        key=k_buf,
    )

    # 7. Periodic forward CLS snippet replay + functional slow-EMA anchoring into model!
    next_steps = rt.steps + jnp.asarray(1, dtype=jnp.int32)
    n_valid = jnp.sum(buf_next.valid.astype(jnp.int32))
    run_replay = (
        do_learn
        & jnp.asarray(cfg.replay_every > 0, dtype=jnp.bool_)
        & ((next_steps % jnp.asarray(max(cfg.replay_every, 1), dtype=jnp.int32)) == 0)
        & (n_valid >= jnp.asarray(max(cfg.replay_batch_size, 2), dtype=jnp.int32))
        & consolidate_ok
    )

    if cfg.replay_every > 0:
        def _do_replay(carry):
            m_in, o_in, a_in = carry
            batch = sample_replay_snippets(buf_next, cfg.replay_batch_size, key=k_rep)

            def _replay_loss_fn(m: SomaModel) -> Array:
                w_ol = float(min(max(cfg.open_loop_replay_weight, 0.0), 1.0))
                beta_r = float(cfg.nll_beta)

                def _one_snippet(o_seq, a_seq, t_seq, i_seq, is_v):
                    st0 = m.ssm.init_state()

                    def _scan_tf(st, xs):
                        o_k, a_k, t_k, i_k = xs
                        z_k = m.encode(o_k)
                        u_k = a_k if d_act > 0 else None
                        st_n, _, ze_k, vz_k, ie_k, vi_k = m.step_dynamics(st, z_k, u_k)
                        wb = jax.lax.stop_gradient(vz_k ** beta_r) if beta_r > 0.0 else 1.0
                        nll = 0.5 * jnp.mean(wb * (((ze_k - t_k[None, :]) ** 2) / vz_k + jnp.log(vz_k)))
                        if has_int:
                            wbi = jax.lax.stop_gradient(vi_k ** beta_r) if beta_r > 0.0 else 1.0
                            nll_i = 0.5 * jnp.mean(wbi * (((ie_k - i_k[None, :]) ** 2) / vi_k + jnp.log(vi_k)))
                            nll = nll + float(cfg.intero_loss_weight) * nll_i
                        return st_n, nll

                    _, tf_nlls = jax.lax.scan(_scan_tf, st0, (o_seq, a_seq, t_seq, i_seq))
                    sn_loss = jnp.mean(tf_nlls)

                    # True open-loop multi-step dreaming loss on the replayed snippet:
                    # starts from z_0 = encode(o_0) and feeds predicted mean z_hat_{k} forward!
                    # Supervises BOTH latent z_hat AND interoception i_hat over all H dreamed steps!
                    if w_ol > 0.0 and int(cfg.snippet_len) >= 2:
                        z0 = m.encode(o_seq[0])

                        def _scan_ol(carry, xs):
                            st, z_cur = carry
                            a_k, t_k, i_k = xs
                            u_k = a_k if d_act > 0 else None
                            st_n, _, ze_k, vz_k, ie_k, vi_k = m.step_dynamics(st, z_cur, u_k)
                            wb = jax.lax.stop_gradient(vz_k ** beta_r) if beta_r > 0.0 else 1.0
                            nll = 0.5 * jnp.mean(wb * (((ze_k - t_k[None, :]) ** 2) / vz_k + jnp.log(vz_k)))
                            if has_int:
                                wbi = jax.lax.stop_gradient(vi_k ** beta_r) if beta_r > 0.0 else 1.0
                                nll_i = 0.5 * jnp.mean(wbi * (((ie_k - i_k[None, :]) ** 2) / vi_k + jnp.log(vi_k)))
                                nll = nll + float(cfg.intero_loss_weight) * nll_i
                            z_pred_mean = jnp.mean(ze_k, axis=0)
                            return (st_n, z_pred_mean), nll

                        _, ol_nlls = jax.lax.scan(_scan_ol, (st0, z0), (a_seq, t_seq, i_seq))
                        sn_loss = (1.0 - w_ol) * sn_loss + w_ol * jnp.mean(ol_nlls)

                    return jnp.where(is_v, sn_loss, jnp.asarray(0.0, dtype=jnp.float32))

                sn_losses = jax.vmap(_one_snippet)(
                    batch.obs_seqs, batch.action_seqs, batch.target_seqs, batch.intero_seqs, batch.valid_mask
                )
                cls_loss = jnp.sum(sn_losses) / jnp.maximum(jnp.sum(batch.valid_mask.astype(jnp.float32)), 1.0)

                # Functional coordinate anchoring on replayed snippets (pins both encoder & SSM basis!)
                if float(cfg.functional_anchor_weight) > 0.0:
                    def _repr_fn(mod: SomaModel, inputs_b) -> Array:
                        o_b, a_b = inputs_b

                        def _one_repr(o_seq, a_seq):
                            st0 = mod.ssm.init_state()

                            def _sc(st, xs):
                                ok, ak = xs
                                zk = mod.encode(ok)
                                uk = ak if d_act > 0 else None
                                inp_k, pc_k = mod._pack_ssm_input(zk, uk)
                                out_k = mod.ssm.step(st, inp_k, phase_ctrl=pc_k)
                                return out_k.state, jnp.concatenate([zk, out_k.y], axis=0)

                            _, reps = jax.lax.scan(_sc, st0, (o_seq, a_seq))
                            return reps

                        return jax.vmap(_one_repr)(o_b, a_b)

                    func_l = functional_anchor_loss(m, a_in, _repr_fn, (batch.obs_seqs, batch.action_seqs))
                    return cls_loss + float(cfg.functional_anchor_weight) * func_l
                return cls_loss

            r_loss, g_rep = eqx.filter_value_and_grad(_replay_loss_fn)(m_in)
            m_rep, o_rep, a_rep = apply_anchored_update(
                m_in,
                g_rep,
                o_in,
                optim,
                a_in,
                anc_cfg,
                plasticity_gain=float(cfg.replay_lr_scale),
                anchor_relax=0.0,
                consolidate_slow=False,
                should_update=True,
            )
            return m_rep, o_rep, a_rep, r_loss

        def _skip_replay(carry):
            m_in, o_in, a_in = carry
            return m_in, o_in, a_in, jnp.asarray(0.0, dtype=jnp.float32)

        model_final, opt_final, anc_final, rep_loss = jax.lax.cond(
            run_replay,
            _do_replay,
            _skip_replay,
            (model_upd, opt_upd, anc_upd),
        )
    else:
        rep_loss = jnp.asarray(0.0, dtype=jnp.float32)
        model_final, opt_final, anc_final = model_upd, opt_upd, anc_upd

    # Advance live SSM state (gated by has_prev so tick 0 initializes prev_z cleanly)
    ssm_next = jax.tree_util.tree_map(lambda a, b: jnp.where(has_prev, a, b), ssm_out.state, rt.ssm_state)
    traces_next = jax.tree_util.tree_map(lambda a, b: jnp.where(has_prev, a, b), traces_cand, rt.ssm_traces)

    rt_next = SomaRuntimeState(
        ssm_state=ssm_next,
        ssm_traces=traces_next,
        ghgf_state=ghgf_next,
        anchor_state=anc_final,
        replay_buf=buf_next,
        opt_state=opt_final,
        prev_obs=obs_vec_curr,
        prev_z=z_curr,
        prev_ssm_state=rt.ssm_state,
        has_prev=jnp.asarray(True, dtype=jnp.bool_),
        steps=next_steps,
        risk_scale_ema=rt.risk_scale_ema,
        ig_scale_ema=rt.ig_scale_ema,
    )

    # Clean episode-boundary reset if done=True (zero cross-episode leakage!)
    is_done = jnp.asarray(done, dtype=jnp.bool_)
    rt_reset = reset_soma_episode(model_final, rt_next)
    rt_out = jax.tree_util.tree_map(
        lambda a, b: jnp.where(is_done, a, b) if eqx.is_array(a) else a,
        rt_reset,
        rt_next,
    )

    metrics = {
        "loss": jnp.where(has_prev, ens_loss, jnp.asarray(0.0, dtype=jnp.float32)),
        "pred_mse": jnp.where(has_prev, pred_mse, jnp.asarray(0.0, dtype=jnp.float32)),
        "epistemic_var": ep_var,
        "aleatoric_var": al_var,
        "ghgf_volatility": jnp.mean(ghgf_next.mu_v),
        "ghgf_noise": jnp.mean(ghgf_next.mu_n),
        "plasticity_gain": pg_scalar,
        "anchor_relax": relax_scalar,
        "deliberation_drive": ghgf_res.deliberation_drive,
        "replay_loss": jnp.where(run_replay, rep_loss, jnp.asarray(0.0, dtype=jnp.float32)),
    }
    return model_final, rt_out, metrics


# --------------------------------------------------------------------------- #
# 4. Exact O(1) CRN Branching Rollouts & Disentangled Latent EFE
# --------------------------------------------------------------------------- #

class SomaRollout(NamedTuple):
    """Multi-member $O(1)$-branched latent imagination rollout."""

    z_particles: Array          # (E, H, latent_dim)
    z_mean: Array               # (H, latent_dim)
    z_epistemic_var: Array      # (H, latent_dim)
    z_aleatoric_var: Array      # (H, latent_dim)
    intero_particles: Optional[Array]     # (E, H, intero_dim) or None
    intero_mean: Optional[Array]          # (H, intero_dim) or None
    intero_epistemic_var: Optional[Array] # (H, intero_dim) or None
    intero_aleatoric_var: Optional[Array] # (H, intero_dim) or None


@dataclass(frozen=True)
class SomaEfeWeights:
    """Weights for disentangled, Noisy-TV-safe Latent Expected Free Energy."""

    risk: float = 1.0
    ambiguity: float = 0.25
    epistemic_ig: float = 1.0
    discount: float = 0.95
    aleatoric_eps: float = 1e-4
    include_aleatoric_in_risk: bool = True


class SomaEfeBreakdown(NamedTuple):
    """Interpretable latent EFE decomposition (zero double-counted ambiguity)."""

    total_efe: Array
    risk: Array
    ambiguity: Array
    epistemic_ig: Array
    terminal_cost: Array


def rollout_soma_single(
    model: SomaModel,
    ssm_state: SsmState,
    z_init: Array,
    control_seq: Array,
    *,
    crn_noise: Optional[Array] = None,
    stochastic_scale: float = 0.0,
    dt: float = 1.0,
) -> SomaRollout:
    r"""Roll out ONE candidate action sequence `(H, action_dim)` across all $E$ ensemble
    members in parallel from the $O(1)$ Markov snapshot `(ssm_state, z_init)`.

    Each ensemble member $e \in \{0..E-1\}$ carries its own trajectory-consistent
    `ssm_state` and latent state `z_e` so epistemic disagreement compounds cleanly
    over horizon $H$, while known actions drive phase increments cleanly!
    """
    cfg = model.config
    e_cnt = int(cfg.n_ensemble)
    d_lat = cfg.resolved_latent_dim
    h_int = int(control_seq.shape[0])
    dtype = z_init.dtype

    z0 = jnp.reshape(jnp.asarray(z_init, dtype=dtype), (d_lat,))
    z_e0 = jnp.broadcast_to(z0[None, :], (e_cnt, d_lat))
    st_e0 = jax.tree_util.tree_map(
        lambda a: jnp.broadcast_to(a[None, ...], (e_cnt,) + a.shape),
        ssm_state,
    )
    if crn_noise is None:
        noise_seq = jnp.zeros((h_int, e_cnt, d_lat), dtype=dtype)
    else:
        # crn_noise expected shape (E, H, D) -> transpose to (H, E, D)
        noise_seq = jnp.swapaxes(jnp.asarray(crn_noise, dtype=dtype), 0, 1)

    d_act = int(cfg.action_dim)

    def _scan_step(carry, xs):
        st_e, z_e = carry
        u_h, eps_h = xs
        u_in = u_h if d_act > 0 else None

        def _member_step(mem, st_m, z_m, eps_m):
            inp, p_ctrl = model._pack_ssm_input(z_m, u_in)
            ssm_out = model.ssm.step(st_m, inp, phase_ctrl=p_ctrl, dt=dt)
            feat = (
                jnp.concatenate([ssm_out.y, z_m, u_in], axis=0)
                if d_act > 0
                else jnp.concatenate([ssm_out.y, z_m], axis=0)
            )
            z_pred, lvz, i_pred, lvi = mem(feat, z_m, u_in)
            vz = jnp.exp(lvz)
            vi = jnp.exp(lvi)
            z_next = z_pred + float(stochastic_scale) * jnp.sqrt(vz) * eps_m
            return ssm_out.state, z_next, z_pred, vz, i_pred, vi

        st_n, z_n, z_pred_e, vz_e, i_pred_e, vi_e = jax.vmap(_member_step)(
            model.ensemble, st_e, z_e, eps_h
        )
        return (st_n, z_n), (z_pred_e, vz_e, i_pred_e, vi_e)

    _, (z_traj, vz_traj, i_traj, vi_traj) = jax.lax.scan(_scan_step, (st_e0, z_e0), (control_seq, noise_seq))
    z_p = jnp.swapaxes(z_traj, 0, 1)     # (E, H, D)
    vz_p = jnp.swapaxes(vz_traj, 0, 1)   # (E, H, D)
    i_p = jnp.swapaxes(i_traj, 0, 1)     # (E, H, D_i)
    vi_p = jnp.swapaxes(vi_traj, 0, 1)   # (E, H, D_i)

    has_i = cfg.intero_dim > 0
    return SomaRollout(
        z_particles=z_p,
        z_mean=jnp.mean(z_p, axis=0),
        z_epistemic_var=jnp.var(z_p, axis=0),
        z_aleatoric_var=jnp.mean(vz_p, axis=0),
        intero_particles=i_p if has_i else None,
        intero_mean=jnp.mean(i_p, axis=0) if has_i else None,
        intero_epistemic_var=jnp.var(i_p, axis=0) if has_i else None,
        intero_aleatoric_var=jnp.mean(vi_p, axis=0) if has_i else None,
    )


def compute_soma_efe(
    rollout: SomaRollout,
    *,
    latent_preference: Optional[Array] = None,
    latent_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    risk_fn: Optional[Callable[[SomaRollout], Array]] = None,
    terminal_cost_fn: Optional[Callable[[SomaRollout], Array]] = None,
    weights: SomaEfeWeights = SomaEfeWeights(),
    risk_scale: Union[float, Array] = 1.0,
    ig_scale: Union[float, Array] = 1.0,
) -> SomaEfeBreakdown:
    r"""Compute variance-aware, Noisy-TV-safe, zero-double-count Latent Expected Free Energy:

    $$G(\pi) = \sum_{h=0}^{H-1} \gamma^h \Big[
        w_{\text{risk}} \frac{R_h}{s_R}
        + w_{\text{amb}} A_h
        - w_{\text{ep}} \frac{\mathrm{IG}_{\text{BALD}, h}}{s_{\text{IG}}}
      \Big] + \gamma^H G_{\text{term}}(z_H).$$

    * Variance-aware risk includes BOTH epistemic and aleatoric variance
      $(\mu - g)^2 + \sigma^2_{\text{ep}} + \sigma^2_{\text{alea}}$ so risky/noisy
      states are properly penalized.
    * Epistemic BALD IG = $\frac{1}{2}\mathrm{mean}\log(1 + \sigma^2_{\text{ep}} / (\sigma^2_{\text{alea}} + \epsilon))$
      in compact latent space: high in novel learnable states, vanishes on Noisy TVs!
    """
    h_int = int(rollout.z_mean.shape[0])
    dtype = rollout.z_mean.dtype
    gammas = jnp.asarray([float(weights.discount) ** h for h in range(h_int)], dtype=dtype)

    risk_h = jnp.zeros((h_int,), dtype=dtype)
    if latent_preference is not None:
        lp = jnp.asarray(latent_preference, dtype=dtype)
        sq = (rollout.z_mean - lp[None, :]) ** 2 + rollout.z_epistemic_var
        if weights.include_aleatoric_in_risk:
            sq = sq + rollout.z_aleatoric_var
        risk_h = risk_h + 0.5 * float(latent_pref_precision) * jnp.mean(sq, axis=-1)

    if intero_preference is not None and rollout.intero_mean is not None:
        ip = jnp.asarray(intero_preference, dtype=dtype)
        sq_i = (rollout.intero_mean - ip[None, :]) ** 2 + rollout.intero_epistemic_var
        if weights.include_aleatoric_in_risk and rollout.intero_aleatoric_var is not None:
            sq_i = sq_i + rollout.intero_aleatoric_var
        risk_h = risk_h + 0.5 * float(intero_pref_precision) * jnp.mean(sq_i, axis=-1)

    if risk_fn is not None:
        risk_h = risk_h + jnp.asarray(risk_fn(rollout), dtype=dtype)

    alea_safe = jnp.maximum(rollout.z_aleatoric_var, jnp.asarray(weights.aleatoric_eps, dtype=dtype))
    amb_h = 0.5 * jnp.mean(jnp.log(_TWO_PI_E * alea_safe), axis=-1)
    ep_ig_h = 0.5 * jnp.mean(jnp.log1p(rollout.z_epistemic_var / alea_safe), axis=-1)

    r_sc = jnp.maximum(jnp.asarray(risk_scale, dtype=dtype), jnp.asarray(1e-4, dtype=dtype))
    ig_sc = jnp.maximum(jnp.asarray(ig_scale, dtype=dtype), jnp.asarray(1e-4, dtype=dtype))

    risk_tot = jnp.sum(gammas * risk_h) / r_sc
    amb_tot = jnp.sum(gammas * amb_h)
    ep_ig_tot = jnp.sum(gammas * ep_ig_h) / ig_sc
    term_tot = (
        jnp.asarray(0.0, dtype=dtype)
        if terminal_cost_fn is None
        else (float(weights.discount) ** h_int) * jnp.asarray(terminal_cost_fn(rollout), dtype=dtype)
    )

    total = (
        float(weights.risk) * risk_tot
        + float(weights.ambiguity) * amb_tot
        - float(weights.epistemic_ig) * ep_ig_tot
        + term_tot
    )
    return SomaEfeBreakdown(
        total_efe=total,
        risk=risk_tot,
        ambiguity=amb_tot,
        epistemic_ig=ep_ig_tot,
        terminal_cost=term_tot,
    )


# --------------------------------------------------------------------------- #
# 5. CRN Stratified Discrete & Continuous MPPI/CEM Planners + Habit Policy
# --------------------------------------------------------------------------- #

class SomaDiscretePlanResult(NamedTuple):
    """Output of `plan_soma_discrete_efe` (zero duplicate-counting bias)."""

    best_action: Array
    sampled_action: Array
    action_probs: Array       # (A,)
    action_efe: Array         # (A,) unbiased per-first-action EFE
    best_sequence: Array      # (H,) int32
    best_breakdown: SomaEfeBreakdown


class SomaContinuousPlanResult(NamedTuple):
    """Output of `plan_soma_continuous_efe` (CRN-MPPI / Soft-CEM)."""

    action: Array             # (action_dim,)
    mean_seq: Array           # (H, action_dim)
    std_seq: Array            # (H, action_dim)
    best_sequence: Array      # (H, action_dim)
    best_breakdown: SomaEfeBreakdown


def _enumerate_discrete(num_actions: int, horizon: int) -> Array:
    """Enumerate all A^H discrete action sequences of shape `(A^H, H)`."""
    grids = jnp.meshgrid(*([jnp.arange(num_actions, dtype=jnp.int32)] * horizon), indexing="ij")
    return jnp.stack([g.reshape(-1) for g in grids], axis=-1)


def plan_soma_discrete_efe(
    model: SomaModel,
    ssm_state: SsmState,
    z_init: Array,
    *,
    num_actions: int,
    horizon: int = 4,
    beta: float = 4.0,
    max_exact_policies: int = 64,
    samples_per_action: int = 8,
    n_cem_iters: int = 2,
    habit_logits: Optional[Array] = None,
    habit_weight: float = 1.0,
    stochastic_scale: float = 0.0,
    latent_preference: Optional[Array] = None,
    latent_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    risk_fn: Optional[Callable[[SomaRollout], Array]] = None,
    terminal_cost_fn: Optional[Callable[[SomaRollout], Array]] = None,
    weights: SomaEfeWeights = SomaEfeWeights(),
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> SomaDiscretePlanResult:
    r"""Exact or stratified-by-$a_0$ CRN discrete Active Inference EFE planner.

    When $A^H > \text{max\_exact\_policies}$, allocates an **identical** budget of
    `samples_per_action` rollouts to every first action $a_0 \in \{0..A-1\}$ using
    shared **Common Random Numbers (CRN)** across all candidate policies—completely
    eliminating the CEM duplicate-counting bias!
    """
    n_act = int(num_actions)
    h_int = int(horizon)
    e_cnt = int(model.config.n_ensemble)
    d_lat = model.config.resolved_latent_dim
    k_crn, k_cem, k_samp = jr.split(key, 3)

    # Shared CRN noise tensor across ALL candidate policies (zero inter-policy MC noise!)
    crn_noise = (
        jr.normal(k_crn, (e_cnt, h_int, d_lat), dtype=jnp.float32)
        if stochastic_scale > 0.0
        else None
    )

    def _eval_seqs(seqs_int: Array) -> SomaEfeBreakdown:
        ctrl = jax.nn.one_hot(seqs_int, n_act, dtype=jnp.float32)  # (K, H, A)

        def _one(c_seq):
            ro = rollout_soma_single(
                model, ssm_state, z_init, c_seq,
                crn_noise=crn_noise, stochastic_scale=stochastic_scale,
            )
            return compute_soma_efe(
                ro,
                latent_preference=latent_preference,
                latent_pref_precision=latent_pref_precision,
                intero_preference=intero_preference,
                intero_pref_precision=intero_pref_precision,
                risk_fn=risk_fn,
                terminal_cost_fn=terminal_cost_fn,
                weights=weights,
            )

        return jax.vmap(_one)(ctrl)

    use_exact = (n_act ** h_int) <= int(max_exact_policies)
    if use_exact:
        seqs = _enumerate_discrete(n_act, h_int)  # (A^H, H)
        bds = _eval_seqs(seqs)
        # Reshape into (A, A^(H-1)) so every first action has identical count M
        m_per = seqs.shape[0] // n_act
        efe_per_a = jnp.reshape(bds.total_efe, (n_act, m_per))
    else:
        m_per = max(1, int(samples_per_action))
        # Stratified-by-a_0 CEM: per-first-action tail proposal probs of shape (A, H-1, A)
        if h_int == 1:
            seqs = jnp.arange(n_act, dtype=jnp.int32)[:, None]
            bds = _eval_seqs(seqs)
            efe_per_a = bds.total_efe[:, None]
        else:
            tail_probs = jnp.full((n_act, h_int - 1, n_act), 1.0 / float(n_act), dtype=jnp.float32)
            iter_keys = jr.split(k_cem, max(1, int(n_cem_iters)))
            seqs = jnp.zeros((n_act * m_per, h_int), dtype=jnp.int32)
            bds = None
            for it in range(max(1, int(n_cem_iters))):
                a_keys = jr.split(iter_keys[it], n_act)

                def _sample_for_a(a_idx, k_a, tp_a):
                    t_keys = jr.split(k_a, h_int - 1)
                    logits_a = jnp.log(jnp.maximum(tp_a, 1e-6))
                    tails = jax.vmap(lambda kh, lh: jr.categorical(kh, lh, shape=(m_per,)))(
                        t_keys, logits_a
                    ).T  # (m_per, H-1)
                    firsts = jnp.full((m_per, 1), a_idx, dtype=jnp.int32)
                    return jnp.concatenate([firsts, tails], axis=-1)

                seqs_am = jax.vmap(_sample_for_a)(
                    jnp.arange(n_act, dtype=jnp.int32), a_keys, tail_probs
                )  # (A, m_per, H)
                seqs = jnp.reshape(seqs_am, (n_act * m_per, h_int))
                bds = _eval_seqs(seqs)
                efe_am = jnp.reshape(bds.total_efe, (n_act, m_per))
                # Soft-CEM update per first action a_0
                w_am = jax.nn.softmax(-float(beta) * efe_am, axis=-1)  # (A, m_per)
                tail_oh = jax.nn.one_hot(seqs_am[:, :, 1:], n_act, dtype=jnp.float32)  # (A, m_per, H-1, A)
                new_tp = jnp.einsum("am,amhk->ahk", w_am, tail_oh)
                tail_probs = jnp.clip(0.5 * tail_probs + 0.5 * new_tp, 0.02, 1.0)
                tail_probs = tail_probs / jnp.sum(tail_probs, axis=-1, keepdims=True)
            efe_per_a = jnp.reshape(bds.total_efe, (n_act, m_per))

    # Unbiased per-first-action soft-min EFE: -(1/beta) * (logsumexp(-beta * G) - log(M))
    b_safe = max(float(beta), 1e-6)
    m_count = float(efe_per_a.shape[1])
    action_efe = -(jax.scipy.special.logsumexp(-b_safe * efe_per_a, axis=-1) - math.log(m_count)) / b_safe

    policy_logits = -b_safe * action_efe
    if habit_logits is not None and habit_weight != 0.0:
        policy_logits = policy_logits + float(habit_weight) * jax.nn.log_softmax(
            jnp.asarray(habit_logits, dtype=policy_logits.dtype)
        )
    action_probs = jax.nn.softmax(policy_logits)
    best_action = jnp.argmax(policy_logits).astype(jnp.int32)
    sampled_action = jr.categorical(k_samp, policy_logits).astype(jnp.int32)

    best_idx = jnp.argmin(bds.total_efe)
    return SomaDiscretePlanResult(
        best_action=best_action,
        sampled_action=sampled_action,
        action_probs=action_probs,
        action_efe=action_efe,
        best_sequence=seqs[best_idx],
        best_breakdown=jax.tree_util.tree_map(lambda a: a[best_idx], bds),
    )


def plan_soma_continuous_efe(
    model: SomaModel,
    ssm_state: SsmState,
    z_init: Array,
    *,
    horizon: int = 5,
    n_samples: int = 48,
    n_iters: int = 3,
    temperature: float = 1.0,
    action_low: Union[float, Array] = -1.0,
    action_high: Union[float, Array] = 1.0,
    init_mean: Optional[Array] = None,
    init_std: Union[float, Array] = 0.5,
    stochastic_scale: float = 0.0,
    latent_preference: Optional[Array] = None,
    latent_pref_precision: float = 1.0,
    intero_preference: Optional[Array] = None,
    intero_pref_precision: float = 1.0,
    risk_fn: Optional[Callable[[SomaRollout], Array]] = None,
    terminal_cost_fn: Optional[Callable[[SomaRollout], Array]] = None,
    weights: SomaEfeWeights = SomaEfeWeights(),
    key: PRNGKeyArray = jr.PRNGKey(0),
) -> SomaContinuousPlanResult:
    """Bounded pure-JAX **CRN-MPPI** continuous Active Inference EFE planner.

    Uses Common Random Numbers (CRN) across all `n_samples` candidate trajectories
    and softmax MPPI weighting (smooth, zero hard-elite truncation bias).
    """
    h_int = int(horizon)
    d_act = int(model.config.action_dim)
    if d_act < 1:
        raise ValueError("plan_soma_continuous_efe requires model.config.action_dim >= 1")
    e_cnt = int(model.config.n_ensemble)
    d_lat = model.config.resolved_latent_dim

    lo = jnp.broadcast_to(jnp.asarray(action_low, dtype=jnp.float32), (d_act,))
    hi = jnp.broadcast_to(jnp.asarray(action_high, dtype=jnp.float32), (d_act,))
    mean_seq = (
        jnp.broadcast_to(0.5 * (lo + hi)[None, :], (h_int, d_act)).copy()
        if init_mean is None
        else jnp.clip(jnp.broadcast_to(jnp.asarray(init_mean, dtype=jnp.float32), (h_int, d_act)), lo, hi)
    )
    std_seq = jnp.broadcast_to(jnp.asarray(init_std, dtype=jnp.float32), (h_int, d_act)).copy()

    k_crn, k_mppi = jr.split(key, 2)
    crn_noise = (
        jr.normal(k_crn, (e_cnt, h_int, d_lat), dtype=jnp.float32)
        if stochastic_scale > 0.0
        else None
    )

    def _eval_batch(c_batch: Array) -> SomaEfeBreakdown:
        def _one(c_seq):
            ro = rollout_soma_single(
                model, ssm_state, z_init, c_seq,
                crn_noise=crn_noise, stochastic_scale=stochastic_scale,
            )
            return compute_soma_efe(
                ro,
                latent_preference=latent_preference,
                latent_pref_precision=latent_pref_precision,
                intero_preference=intero_preference,
                intero_pref_precision=intero_pref_precision,
                risk_fn=risk_fn,
                terminal_cost_fn=terminal_cost_fn,
                weights=weights,
            )

        return jax.vmap(_one)(c_batch)

    iter_keys = jr.split(k_mppi, max(1, int(n_iters)))
    n_s = max(2, int(n_samples))
    temp = max(float(temperature), 1e-4)

    def _mppi_iter(carry, k_it):
        m_seq, s_seq = carry
        eps = jr.normal(k_it, (n_s - 1, h_int, d_act), dtype=jnp.float32)
        cands = jnp.clip(m_seq[None, :, :] + s_seq[None, :, :] * eps, lo, hi)
        # Always include current mean sequence at index 0 for monotonic refinement
        cands = jnp.concatenate([m_seq[None, :, :], cands], axis=0)
        bds = _eval_batch(cands)

        # MPPI softmax weights over shifted EFE
        g = bds.total_efe
        w = jax.nn.softmax(-(g - jnp.min(g)) / temp)  # (n_s,)
        m_new = jnp.einsum("k,kha->ha", w, cands)
        diff = cands - m_new[None, :, :]
        s_new = jnp.sqrt(jnp.einsum("k,kha->ha", w, diff * diff) + 1e-4)
        m_next = jnp.clip(0.25 * m_seq + 0.75 * m_new, lo, hi)
        s_next = jnp.clip(0.25 * s_seq + 0.75 * s_new, 0.03, 0.5 * (hi - lo))
        best_i = jnp.argmin(g)
        return (m_next, s_next), (cands[best_i], jax.tree_util.tree_map(lambda a: a[best_i], bds))

    (mean_f, std_f), (best_seqs, best_bds) = jax.lax.scan(_mppi_iter, (mean_seq, std_seq), iter_keys)
    best_it = jnp.argmin(best_bds.total_efe)
    return SomaContinuousPlanResult(
        action=mean_f[0],
        mean_seq=mean_f,
        std_seq=std_f,
        best_sequence=best_seqs[best_it],
        best_breakdown=jax.tree_util.tree_map(lambda a: a[best_it], best_bds),
    )


# --------------------------------------------------------------------------- #
# 6. Amortized System-2 -> System-1 KL-Regularized Habit Policy
# --------------------------------------------------------------------------- #

class SomaDiscreteHabit(eqx.Module):
    """Lightweight KL-regularized System-1 discrete habit distilled from System-2 EFE."""

    net_w1: Array
    net_b1: Array
    net_w2: Array
    net_b2: Array
    ema_w1: Array
    ema_b1: Array
    ema_w2: Array
    ema_b2: Array
    in_dim: int = eqx.field(static=True)
    num_actions: int = eqx.field(static=True)

    def __init__(self, in_dim: int, num_actions: int, hidden_dim: int = 32, *, key: PRNGKeyArray):
        k1, k2 = jr.split(key, 2)
        s1 = 1.0 / math.sqrt(max(in_dim, 1))
        s2 = 1.0 / math.sqrt(max(hidden_dim, 1))
        w1 = jr.normal(k1, (hidden_dim, in_dim), dtype=jnp.float32) * s1
        b1 = jnp.zeros((hidden_dim,), dtype=jnp.float32)
        w2 = jr.normal(k2, (num_actions, hidden_dim), dtype=jnp.float32) * (0.1 * s2)
        b2 = jnp.zeros((num_actions,), dtype=jnp.float32)
        self.net_w1, self.net_b1, self.net_w2, self.net_b2 = w1, b1, w2, b2
        self.ema_w1, self.ema_b1, self.ema_w2, self.ema_b2 = w1, b1, w2, b2
        self.in_dim = int(in_dim)
        self.num_actions = int(num_actions)

    def logits(self, feat: Array, *, use_ema: bool = False) -> Array:
        x = jnp.reshape(jnp.asarray(feat, dtype=jnp.float32), (self.in_dim,))
        w1, b1, w2, b2 = (
            (self.ema_w1, self.ema_b1, self.ema_w2, self.ema_b2)
            if use_ema
            else (self.net_w1, self.net_b1, self.net_w2, self.net_b2)
        )
        h = jax.nn.silu(jnp.matmul(w1, x, precision=_HI) + b1)
        return jnp.matmul(w2, h, precision=_HI) + b2


def distill_efe_to_habit(
    habit: SomaDiscreteHabit,
    opt_state: Any,
    optim: optax.GradientTransformation,
    feat: Array,
    target_action_probs: Array,
    *,
    kl_trust_weight: float = 0.25,
    ema_decay: float = 0.99,
) -> Tuple[SomaDiscreteHabit, Any, Array]:
    """Distill System-2 EFE action posterior into System-1 `SomaDiscreteHabit` with
    an EMA KL trust region (preventing online oscillation / policy collapse)."""
    q_tgt = jax.lax.stop_gradient(jnp.asarray(target_action_probs, dtype=jnp.float32))
    x = jax.lax.stop_gradient(feat)
    log_p_ema = jax.lax.stop_gradient(jax.nn.log_softmax(habit.logits(x, use_ema=True)))

    def _loss(h: SomaDiscreteHabit) -> Array:
        log_p = jax.nn.log_softmax(h.logits(x, use_ema=False))
        p = jnp.exp(log_p)
        # Forward KL: KL(q_EFE || p_habit) + trust KL(p_habit || p_ema)
        ce = -jnp.sum(q_tgt * log_p)
        kl_tr = jnp.sum(p * (log_p - log_p_ema))
        return ce + float(kl_trust_weight) * kl_tr

    loss_val, grads = eqx.filter_value_and_grad(_loss)(habit)
    # Only update live weights (keep ema weights updated via EMA below)
    zero_g = eqx.tree_at(
        lambda g: (g.ema_w1, g.ema_b1, g.ema_w2, g.ema_b2),
        grads,
        (jnp.zeros_like(habit.ema_w1), jnp.zeros_like(habit.ema_b1), jnp.zeros_like(habit.ema_w2), jnp.zeros_like(habit.ema_b2)),
    )
    updates, opt_next = optim.update(zero_g, opt_state, eqx.filter(habit, eqx.is_inexact_array))
    h_upd = eqx.apply_updates(habit, updates)
    d = float(ema_decay)
    h_next = eqx.tree_at(
        lambda h: (h.ema_w1, h.ema_b1, h.ema_w2, h.ema_b2),
        h_upd,
        (
            d * h_upd.ema_w1 + (1.0 - d) * h_upd.net_w1,
            d * h_upd.ema_b1 + (1.0 - d) * h_upd.net_b1,
            d * h_upd.ema_w2 + (1.0 - d) * h_upd.net_w2,
            d * h_upd.ema_b2 + (1.0 - d) * h_upd.net_b2,
        ),
    )
    return h_next, opt_next, loss_val
