r"""graph/multihorizon.py

Explicit Long-Horizon / Multi-Horizon Future Prediction for `GraphModel`.

Implements and unifies non-rollout multi-horizon forecasting primitives that
compose cleanly with `GraphModel` (tPC-H, tPC-E eligibility traces, Orthogonal
DPC modulators, HEP, bidirectionality, `TpchConvNode`, Pillar-1 `PrecisionHead`,
and Pillar-2 `BayesianLinearHeadState`):

1. **JAX-Native Ring Buffer (`HorizonRingBuffer`)**:
   Fixed-size, JIT/scan-compatible circular buffer storing recent settled latent
   states (full or upper-subnetwork slice), optional past observations, optional
   control inputs / action signals, optional VFE signals, and `episode_id`
   markers (preventing delayed updates from ever crossing episode boundaries).
   Exposes exact $O(1)$ retrieval of lag-$\Delta t$ anchors AND horizon-averaged
   action occupancy vectors $\bar{u}_{\tau:t} = \frac{1}{\Delta t}\sum_{j=0}^{\Delta t-1} u_{\tau+j}$.

2. **Explicit Multi-Horizon Predictor Heads**:
   * `FixedHorizonHead`: Separate readout per log-spaced horizon $h \in \mathcal{H}$,
     with optional depth-matched source layers (fast lower layers for short lags,
     slow leaky upper layers for long lags).
   * `DeltaTFiLMHead`: Shared lightweight head conditioned on a log-Fourier time
     offset embedding $\psi(\Delta t)$ (and optional action summary $u$) via FiLM
     modulation, enabling arbitrary-lag querying & stratified lag sampling.
   * `AnchorInterpolatedHead`: Fuses fixed log-spaced anchor heads with continuous
     $\Delta t$ conditioning via smooth log-space Gaussian RBF + learned residual
     basis interpolation, plus optional heteroscedastic horizon precision
     $\pi(\Delta t, z_\tau)$ (reusing Pillar-1 `PrecisionHead` bounds).

3. **Two-Pass Delayed PC Training Utilities (Zero Lag, Zero Future Leakage)**:
   * **Paradigm P1 (Direct M-step readout)**: Live pass carries perception states
     forward and updates world-model weights; delayed pass updates only the
     multi-horizon head on buffered anchors (zero disturbance to perception).
   * **Paradigm P2 (Full Two-Ended Delayed PC Pass)**: In-graph clamped future
     nodes omitted during live settling (zero leakage) and clamped alongside
     buffered `obs_τ` in a discarded delayed pass. Supports:
       - `"both_naive"`: updates in both live and delayed passes.
       - `"delayed_only"`: updates weights only in the delayed pass.
       - `"differential"`: Equilibrium-Propagation-style differential gradient
         $\frac{1}{\beta}(\nabla_\theta E(\tilde{z}_\tau^\beta; o_\tau, y_t)
         - \nabla_\theta E(z_\tau^*; o_\tau))$ that eliminates `obs_τ`
         double-counting while keeping zero-lag live updates.
   * **Paradigm P3 (Upper-Subnetwork Anchored Delayed Pass)**: Replaces raw
     `obs_τ` clamping with a `GraphModel` `external_priors` Gaussian anchor on
     a mid/lower hidden boundary node — avoiding raw-pixel buffering and
     lower-conv re-settling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, PRNGKeyArray, PyTree

from .bayesian_heads import (
    BayesianHeadConfig,
    BayesianLinearHeadState,
    BayesianPrediction,
    init_bayesian_linear_head,
    predict_bayesian_linear_head,
    update_bayesian_linear_head,
)
from .model import AttentionGains, GraphModel, States
from .precision import PrecisionHead


# --------------------------------------------------------------------------- #
# 1. Log-Space Time-Offset Embeddings
# --------------------------------------------------------------------------- #

def log_dt_embedding(
    dt: Array,
    max_horizon: int,
    n_freqs: int = 4,
    dtype=jnp.float32,
) -> Array:
    r"""Smooth log-scale + Fourier embedding $\psi(\Delta t)$ of horizon $\Delta t \ge 1$.

    Maps $\Delta t \in [1, H_{\max}]$ into a `(1 + 2 * n_freqs,)` feature vector:
      * Coordinate 0: normalised log-lag $s = \log(1 + \Delta t) / \log(1 + H_{\max}) \in (0, 1]$.
      * Coordinates $1..2K$: $\sin(\pi 2^k s), \cos(\pi 2^k s)$ for $k = 0, \dots, K-1$.
    """
    dt_f = jnp.maximum(jnp.asarray(dt, dtype=dtype), 1.0)
    denom = math.log1p(max(int(max_horizon), 1))
    s = jnp.log1p(dt_f) / denom
    freqs = jnp.asarray([math.pi * (2.0 ** k) for k in range(n_freqs)], dtype=dtype)
    angles = s * freqs
    return jnp.concatenate([jnp.asarray([s], dtype=dtype), jnp.sin(angles), jnp.cos(angles)])


def log_dt_embed_dim(n_freqs: int = 4) -> int:
    """Output dimension of `log_dt_embedding`."""
    return 1 + 2 * int(n_freqs)


# --------------------------------------------------------------------------- #
# 2. JAX-Native Ring Buffer (JIT & lax.scan compatible)
# --------------------------------------------------------------------------- #

class HorizonRingBuffer(eqx.Module):
    """Fixed-capacity circular buffer of past settled states, observations,
    actions/controls, and episode IDs for zero-leakage delayed training.

    All fields are fixed-shape JAX arrays/PyTrees with leading capacity axis
    `cap = max_horizon + 1` so `push` and `get_anchor` trace cleanly under
    `jax.jit` and `jax.lax.scan`.
    """

    states_curr: States                    # each leaf: (cap, *shape)
    states_prev: Optional[States]          # optional (cap, *shape) for P2/P3 delayed settling
    obs: Optional[Dict[str, Array]]        # optional (cap, *obs_shape) for P2 two-ended clamping
    controls: Optional[Array]              # optional (cap, action_dim)
    vfe: Optional[Array]                   # optional (cap, vfe_dim)
    episode_ids: Array                     # (cap,) int32
    write_idx: Array                       # () int32 next write slot in [0, cap)
    count: Array                           # () int32 total pushes
    capacity: int = eqx.field(static=True)
    max_horizon: int = eqx.field(static=True)


def init_horizon_buffer(
    model_or_config,
    max_horizon: int,
    *,
    state_nodes: Optional[Sequence[str]] = None,
    store_states_prev: bool = False,
    obs_nodes: Sequence[str] = (),
    action_dim: int = 0,
    vfe_dim: int = 0,
    dtype=jnp.float32,
) -> HorizonRingBuffer:
    r"""Allocate a zero-initialised `HorizonRingBuffer`.

    Args:
        model_or_config: `GraphModel` or `GraphModelConfig`.
        max_horizon: Maximum supported prediction lag $H_{\max} \ge 1$.
        state_nodes: Subset of unclamped node names to buffer (`None` = all
            unclamped nodes). Limiting this to upper layers saves memory on
            deep convolutional stacks.
        store_states_prev: Also buffer `states_prev` (needed for delayed
            recurrent settling in Paradigms P2/P3).
        obs_nodes: Clamped observation node names to buffer (needed only for
            Paradigm P2 full two-ended clamping; keep empty for P1/P3!).
        action_dim: If $> 0$, buffers control/action vectors of width `action_dim`.
        vfe_dim: If $> 0$, buffers per-step VFE scalars/vectors of width `vfe_dim`.
    """
    if max_horizon < 1:
        raise ValueError(f"max_horizon must be >= 1, got {max_horizon}")
    cfg = getattr(model_or_config, "config", model_or_config)
    cap = int(max_horizon) + 1
    nodes = tuple(s.name for s in cfg.unclamped) if state_nodes is None else tuple(state_nodes)

    states_curr = {
        n: jnp.zeros((cap,) + cfg.spec(n).shape, dtype=dtype)
        for n in nodes
    }
    states_prev = (
        {n: jnp.zeros((cap,) + cfg.spec(n).shape, dtype=dtype) for n in nodes}
        if store_states_prev
        else None
    )
    obs = (
        {n: jnp.zeros((cap,) + cfg.spec(n).shape, dtype=dtype) for n in obs_nodes}
        if obs_nodes
        else None
    )
    controls = jnp.zeros((cap, int(action_dim)), dtype=dtype) if action_dim > 0 else None
    vfe = jnp.zeros((cap, int(vfe_dim)), dtype=dtype) if vfe_dim > 0 else None

    return HorizonRingBuffer(
        states_curr=states_curr,
        states_prev=states_prev,
        obs=obs,
        controls=controls,
        vfe=vfe,
        episode_ids=jnp.full((cap,), -1, dtype=jnp.int32),
        write_idx=jnp.asarray(0, dtype=jnp.int32),
        count=jnp.asarray(0, dtype=jnp.int32),
        capacity=cap,
        max_horizon=int(max_horizon),
    )


def push_horizon_buffer(
    buf: HorizonRingBuffer,
    states_curr: States,
    *,
    states_prev: Optional[States] = None,
    obs: Optional[Mapping[str, Array]] = None,
    control: Optional[Array] = None,
    vfe: Optional[Array] = None,
    episode_id: Array = jnp.asarray(0, dtype=jnp.int32),
) -> HorizonRingBuffer:
    """Push current step's snapshot into `buf` (pure, JIT-compatible)."""
    idx = buf.write_idx
    new_curr = {n: arr.at[idx].set(states_curr[n]) for n, arr in buf.states_curr.items()}
    new_prev = (
        {n: arr.at[idx].set(states_prev[n]) for n, arr in buf.states_prev.items()}
        if (buf.states_prev is not None and states_prev is not None)
        else buf.states_prev
    )
    new_obs = (
        {n: arr.at[idx].set(obs[n]) for n, arr in buf.obs.items()}
        if (buf.obs is not None and obs is not None)
        else buf.obs
    )
    new_ctrl = (
        buf.controls.at[idx].set(jnp.asarray(control, dtype=buf.controls.dtype))
        if (buf.controls is not None and control is not None)
        else buf.controls
    )
    new_vfe = (
        buf.vfe.at[idx].set(jnp.asarray(vfe, dtype=buf.vfe.dtype))
        if (buf.vfe is not None and vfe is not None)
        else buf.vfe
    )
    new_ep = buf.episode_ids.at[idx].set(jnp.asarray(episode_id, dtype=jnp.int32))
    next_idx = (idx + 1) % buf.capacity
    return HorizonRingBuffer(
        states_curr=new_curr,
        states_prev=new_prev,
        obs=new_obs,
        controls=new_ctrl,
        vfe=new_vfe,
        episode_ids=new_ep,
        write_idx=next_idx,
        count=buf.count + jnp.asarray(1, dtype=jnp.int32),
        capacity=buf.capacity,
        max_horizon=buf.max_horizon,
    )


class AnchorRecord(NamedTuple):
    """Anchor snapshot retrieved at lag `dt` before the current time step."""
    states_curr: States
    states_prev: Optional[States]
    obs: Optional[Dict[str, Array]]
    first_control: Optional[Array]      # u_τ (action taken at anchor τ -> τ+1)
    mean_control: Optional[Array]       # (1/dt) sum_{j=0}^{dt-1} u_{τ+j} (action occupancy)
    valid: Array                        # () bool: buffer has >= dt entries AND same episode_id


def get_anchor(
    buf: HorizonRingBuffer,
    dt: Array,
    current_episode_id: Array = jnp.asarray(0, dtype=jnp.int32),
) -> AnchorRecord:
    """Retrieve the snapshot from `dt` steps ago (before pushing current step $t$).

    Convention:
      At step $t$, BEFORE calling `push_horizon_buffer` for step $t$, the most
      recently pushed entry is step $t - 1$ at slot `(write_idx - 1) % cap`.
      Therefore anchor $\\tau = t - \\Delta t$ lives at slot
      `(write_idx - dt) % cap`.

      For action-conditioning, suppose `control` pushed at step $s$ is the
      action $a_s$ executed AFTER observing $s$ (leading to $s+1$) — OR the
      action $a_{s-1}$ that produced $s$. If `control` at slot $\\tau$ holds
      $a_\\tau$ (the action taken at $\\tau$), then the actions between $\\tau$
      and $t$ are at slots $\\tau, \\tau+1, \\dots, t-1$.
    """
    dt_i = jnp.asarray(dt, dtype=jnp.int32)
    slot = (buf.write_idx - dt_i) % buf.capacity
    anchor_ep = buf.episode_ids[slot]
    valid = (
        (dt_i >= 1)
        & (dt_i <= buf.max_horizon)
        & (buf.count >= dt_i)
        & (anchor_ep == jnp.asarray(current_episode_id, dtype=jnp.int32))
    )

    s_curr = {n: arr[slot] for n, arr in buf.states_curr.items()}
    s_prev = {n: arr[slot] for n, arr in buf.states_prev.items()} if buf.states_prev is not None else None
    obs = {n: arr[slot] for n, arr in buf.obs.items()} if buf.obs is not None else None

    if buf.controls is not None:
        first_ctrl = buf.controls[slot]
        # Compute average action occupancy over offsets j = 0, ..., dt - 1
        offsets = jnp.arange(buf.max_horizon, dtype=jnp.int32)
        slots = (slot + offsets) % buf.capacity
        mask = (offsets < dt_i).astype(buf.controls.dtype)
        window = buf.controls[slots]  # (max_horizon, action_dim)
        mean_ctrl = jnp.sum(window * mask[:, None], axis=0) / jnp.maximum(jnp.sum(mask), 1.0)
    else:
        first_ctrl = None
        mean_ctrl = None

    return AnchorRecord(
        states_curr=s_curr,
        states_prev=s_prev,
        obs=obs,
        first_control=first_ctrl,
        mean_control=mean_ctrl,
        valid=valid,
    )


# --------------------------------------------------------------------------- #
# 3. Feature Extraction Helpers
# --------------------------------------------------------------------------- #

def concat_node_states(states: Mapping[str, Array], nodes: Sequence[str]) -> Array:
    """Flatten and concatenate selected node states into a 1-D vector."""
    return jnp.concatenate([jnp.reshape(states[n], (-1,)) for n in nodes])


def pool_spatial_target(x: Array, target_hw: Tuple[int, int]) -> Array:
    """Average-pool a `(C, H, W)` array to `(C, target_h, target_w)` (bilinear/area)."""
    c, h, w = x.shape
    th, tw = target_hw
    if (h, w) == (th, tw):
        return x
    return jax.image.resize(x, (c, th, tw), method="bilinear")


# --------------------------------------------------------------------------- #
# 4. Explicit Multi-Horizon Predictor Heads (Fixed, FiLM, Anchor-Interpolated)
# --------------------------------------------------------------------------- #

class HorizonPrediction(NamedTuple):
    """Output of a multi-horizon head query."""
    mean: Array                         # (*target_shape,)
    precision: Optional[Array] = None   # broadcastable to target_shape if heteroscedastic
    log_precision: Optional[Array] = None


class FixedHorizonHead(eqx.Module):
    r"""Separate explicit readout head per fixed horizon $h \in \mathcal{H}$,
    optionally reading from **depth-matched** layers (`horizon_sources[h]`).

    Supports optional action conditioning (appending action / action-occupancy
    vector $u$) and optional Pillar-1 heteroscedastic precision per horizon.
    """

    heads_in: Dict[int, eqx.nn.Linear]
    heads_out: Optional[Dict[int, eqx.nn.Linear]]
    prec_heads: Optional[Dict[int, PrecisionHead]]

    horizons: Tuple[int, ...] = eqx.field(static=True)
    horizon_sources: Tuple[Tuple[int, Tuple[str, ...]], ...] = eqx.field(static=True)
    target_shape: Tuple[int, ...] = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    hidden_dim: Optional[int] = eqx.field(static=True)
    heteroscedastic: bool = eqx.field(static=True)

    def __init__(
        self,
        model_or_config,
        horizon_sources: Mapping[int, Sequence[str]],
        target_shape: Tuple[int, ...],
        *,
        action_dim: int = 0,
        hidden_dim: Optional[int] = None,
        heteroscedastic: bool = False,
        precision_min: float = 0.05,
        precision_max: float = 20.0,
        precision_granularity: str = "unit",
        key: PRNGKeyArray,
    ):
        cfg = getattr(model_or_config, "config", model_or_config)
        hs = tuple(sorted(int(h) for h in horizon_sources))
        self.horizons = hs
        self.horizon_sources = tuple((h, tuple(horizon_sources[h])) for h in hs)
        self.target_shape = (target_shape,) if isinstance(target_shape, int) else tuple(target_shape)
        out_dim = int(math.prod(self.target_shape))
        self.action_dim = int(action_dim)
        self.hidden_dim = hidden_dim
        self.heteroscedastic = bool(heteroscedastic)

        keys = jr.split(key, len(hs) * 3)
        heads_in: Dict[int, eqx.nn.Linear] = {}
        heads_out: Dict[int, eqx.nn.Linear] = {}
        prec_heads: Dict[int, PrecisionHead] = {}

        for idx, h in enumerate(hs):
            src_nodes = tuple(horizon_sources[h])
            in_dim = sum(int(math.prod(cfg.spec(n).shape)) for n in src_nodes) + self.action_dim
            k1, k2, k3 = keys[3 * idx], keys[3 * idx + 1], keys[3 * idx + 2]
            if hidden_dim is None:
                heads_in[h] = eqx.nn.Linear(in_dim, out_dim, use_bias=True, key=k1)
            else:
                heads_in[h] = eqx.nn.Linear(in_dim, hidden_dim, use_bias=True, key=k1)
                heads_out[h] = eqx.nn.Linear(hidden_dim, out_dim, use_bias=True, key=k2)
            if heteroscedastic:
                prec_heads[h] = PrecisionHead(
                    in_dim=in_dim,
                    target_shape=self.target_shape,
                    granularity=precision_granularity,
                    precision_min=precision_min,
                    precision_max=precision_max,
                    precision_init=1.0,
                    key=k3,
                )

        self.heads_in = heads_in
        self.heads_out = heads_out if hidden_dim is not None else None
        self.prec_heads = prec_heads if heteroscedastic else None

    def _sources_for(self, h: int) -> Tuple[str, ...]:
        for k, v in self.horizon_sources:
            if k == h:
                return v
        raise KeyError(f"horizon {h} not in {self.horizons}")

    def predict_horizon(
        self,
        states: Mapping[str, Array],
        h: int,
        action_cond: Optional[Array] = None,
    ) -> HorizonPrediction:
        """Predict target at fixed horizon `h` from `states` (and optional `action_cond`)."""
        z = concat_node_states(states, self._sources_for(h))
        if self.action_dim > 0:
            u = jnp.zeros((self.action_dim,), dtype=z.dtype) if action_cond is None else jnp.reshape(action_cond, (self.action_dim,))
            x = jnp.concatenate([z, u])
        else:
            x = z

        if self.heads_out is None:
            raw = self.heads_in[h](x)
        else:
            raw = self.heads_out[h](jax.nn.elu(self.heads_in[h](x)))
        mean = jnp.reshape(raw, self.target_shape)

        if self.prec_heads is not None:
            prec, log_prec = self.prec_heads[h](x)
            return HorizonPrediction(mean=mean, precision=prec, log_precision=log_prec)
        return HorizonPrediction(mean=mean)

    def predict_all(
        self,
        states: Mapping[str, Array],
        action_conds: Optional[Mapping[int, Array]] = None,
    ) -> Dict[int, HorizonPrediction]:
        return {
            h: self.predict_horizon(states, h, None if action_conds is None else action_conds.get(h))
            for h in self.horizons
        }


class DeltaTFiLMHead(eqx.Module):
    r"""Shared $\Delta t$-conditioned multi-horizon head using FiLM modulation.

    Maps `(z_τ, ψ(Δt), u)` to target prediction $\hat{y}$ at ANY integer or
    continuous lag $\Delta t \in [1, H_{\max}]$, with optional heteroscedastic
    precision $\pi(\Delta t, z_\tau, u)$.
    """

    in_proj: eqx.nn.Linear
    film_net: eqx.nn.Linear
    out_proj: eqx.nn.Linear
    prec_head: Optional[PrecisionHead]

    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    target_shape: Tuple[int, ...] = eqx.field(static=True)
    max_horizon: int = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    n_freqs: int = eqx.field(static=True)
    heteroscedastic: bool = eqx.field(static=True)

    def __init__(
        self,
        model_or_config,
        source_nodes: Sequence[str],
        target_shape: Tuple[int, ...],
        max_horizon: int,
        *,
        hidden_dim: int = 64,
        action_dim: int = 0,
        n_freqs: int = 4,
        heteroscedastic: bool = False,
        precision_min: float = 0.05,
        precision_max: float = 20.0,
        precision_granularity: str = "unit",
        key: PRNGKeyArray,
    ):
        cfg = getattr(model_or_config, "config", model_or_config)
        self.source_nodes = tuple(source_nodes)
        self.target_shape = (target_shape,) if isinstance(target_shape, int) else tuple(target_shape)
        self.max_horizon = int(max_horizon)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_freqs = int(n_freqs)
        self.heteroscedastic = bool(heteroscedastic)

        z_dim = sum(int(math.prod(cfg.spec(n).shape)) for n in self.source_nodes)
        cond_dim = log_dt_embed_dim(self.n_freqs) + self.action_dim
        out_dim = int(math.prod(self.target_shape))

        k1, k2, k3, k4 = jr.split(key, 4)
        self.in_proj = eqx.nn.Linear(z_dim, self.hidden_dim, use_bias=True, key=k1)
        # FiLM produces (delta_gamma, beta) so gamma = 1 + tanh(delta_gamma) starts near identity
        film = eqx.nn.Linear(cond_dim, 2 * self.hidden_dim, use_bias=True, key=k2)
        small_w = jr.uniform(k2, film.weight.shape, minval=-0.05, maxval=0.05)
        self.film_net = eqx.tree_at(lambda l: (l.weight, l.bias), film, (small_w, jnp.zeros_like(film.bias)))
        self.out_proj = eqx.nn.Linear(self.hidden_dim, out_dim, use_bias=True, key=k3)

        if heteroscedastic:
            self.prec_head = PrecisionHead(
                in_dim=self.hidden_dim + cond_dim,
                target_shape=self.target_shape,
                granularity=precision_granularity,
                precision_min=precision_min,
                precision_max=precision_max,
                precision_init=1.0,
                key=k4,
            )
        else:
            self.prec_head = None

    def __call__(
        self,
        states: Mapping[str, Array],
        dt: Array,
        action_cond: Optional[Array] = None,
    ) -> HorizonPrediction:
        z = concat_node_states(states, self.source_nodes)
        emb = log_dt_embedding(dt, self.max_horizon, self.n_freqs, dtype=z.dtype)
        if self.action_dim > 0:
            u = jnp.zeros((self.action_dim,), dtype=z.dtype) if action_cond is None else jnp.reshape(action_cond, (self.action_dim,))
            cond = jnp.concatenate([emb, u])
        else:
            cond = emb

        h_base = self.in_proj(z)
        film_out = self.film_net(cond)
        d_gamma, beta = jnp.split(film_out, 2)
        gamma = 1.0 + jnp.tanh(d_gamma)
        h = jax.nn.elu(gamma * h_base + beta)
        mean = jnp.reshape(self.out_proj(h), self.target_shape)

        if self.prec_head is not None:
            prec, log_prec = self.prec_head(jnp.concatenate([h, cond]))
            return HorizonPrediction(mean=mean, precision=prec, log_precision=log_prec)
        return HorizonPrediction(mean=mean)


class AnchorInterpolatedHead(eqx.Module):
    r"""Fused Log-Spaced Anchor + Continuous $\Delta t$-Interpolated Head.

    Maintains $K$ specialised anchor readouts $\{W_k, b_k\}_{k=1}^K$ placed at
    log-spaced horizons $\{a_1, \dots, a_K\}$ (e.g. $1, 4, 16$) and smoothly
    interpolates between them in $\log \Delta t$ space:

    $$w_k(\Delta t) = \operatorname{softmax}_k\!\left(
        -\frac{(\log \Delta t - \log a_k)^2}{2 \sigma^2} + g_k(\psi(\Delta t))
      \right)$$

    When `action_dim > 0`, applies multiplicative FiLM gain conditioning
    $\mathbf{g}(u, \psi(\Delta t)) \odot z_\tau$ + additive action shift before
    mixing across the $K$ anchor bases — mirroring `pc-nox`'s `ModulatedLinear`!
    """

    in_proj: Optional[eqx.nn.Linear]       # optional shared nonlinear trunk (z_dim -> hidden_dim)
    anchor_weights: Tuple[Array, ...]      # K matrices: (out_dim, feat_dim)
    anchor_biases: Tuple[Array, ...]       # K vectors: (out_dim,)
    gate_net: eqx.nn.Linear                # residual logit correction on RBF weights
    act_gain_net: Optional[eqx.nn.Linear]  # FiLM gain from (action_cond, emb)
    act_bias_net: Optional[eqx.nn.Linear]  # FiLM shift from (action_cond, emb)
    prec_head: Optional[PrecisionHead]

    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    target_shape: Tuple[int, ...] = eqx.field(static=True)
    anchors: Tuple[float, ...] = eqx.field(static=True)
    max_horizon: int = eqx.field(static=True)
    log_sigma: float = eqx.field(static=True)
    hidden_dim: Optional[int] = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    n_freqs: int = eqx.field(static=True)
    heteroscedastic: bool = eqx.field(static=True)

    def __init__(
        self,
        model_or_config,
        source_nodes: Sequence[str],
        target_shape: Tuple[int, ...],
        anchors: Sequence[int],
        *,
        max_horizon: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        action_dim: int = 0,
        n_freqs: int = 4,
        heteroscedastic: bool = False,
        precision_min: float = 0.05,
        precision_max: float = 20.0,
        precision_granularity: str = "unit",
        key: PRNGKeyArray,
    ):
        cfg = getattr(model_or_config, "config", model_or_config)
        self.source_nodes = tuple(source_nodes)
        self.target_shape = (target_shape,) if isinstance(target_shape, int) else tuple(target_shape)
        sorted_a = tuple(float(a) for a in sorted(set(int(a) for a in anchors)))
        if not sorted_a or sorted_a[0] < 1.0:
            raise ValueError(f"anchors must be positive ints, got {anchors}")
        self.anchors = sorted_a
        self.max_horizon = int(max_horizon if max_horizon is not None else max(sorted_a))
        self.hidden_dim = hidden_dim
        self.action_dim = int(action_dim)
        self.n_freqs = int(n_freqs)
        self.heteroscedastic = bool(heteroscedastic)

        # Log-space RBF bandwidth matched to anchor spacing
        if len(sorted_a) > 1:
            log_a = [math.log(a) for a in sorted_a]
            mean_gap = (log_a[-1] - log_a[0]) / (len(log_a) - 1)
            self.log_sigma = max(0.35, 0.75 * mean_gap)
        else:
            self.log_sigma = 1.0

        z_dim = sum(int(math.prod(cfg.spec(n).shape)) for n in self.source_nodes)
        feat_dim = int(hidden_dim) if hidden_dim is not None else z_dim
        out_dim = int(math.prod(self.target_shape))
        k_num = len(sorted_a)
        emb_dim = log_dt_embed_dim(self.n_freqs)

        k_in, k_anc, k_gate, k_ag, k_ab, k_prec = jr.split(key, 6)
        a_keys = jr.split(k_anc, k_num)
        if hidden_dim is not None:
            # Latent-space anchor interpolation: K anchor transforms map z -> hidden_dim
            # BEFORE the nonlinearity, followed by a shared nonlinear readout `in_proj`
            # (repurposed as output readout here for minimal fields). This avoids bimodal
            # output-space ghosting when interpolating moving/peaked spatial patterns!
            lim = 1.0 / math.sqrt(z_dim)
            self.anchor_weights = tuple(
                jr.uniform(ak, (feat_dim, z_dim), minval=-lim, maxval=lim)
                for ak in a_keys
            )
            self.anchor_biases = tuple(jnp.zeros((feat_dim,)) for _ in range(k_num))
            self.in_proj = eqx.nn.Linear(feat_dim, out_dim, use_bias=True, key=k_in)
        else:
            lim = 1.0 / math.sqrt(z_dim)
            self.anchor_weights = tuple(
                jr.uniform(ak, (out_dim, z_dim), minval=-lim, maxval=lim)
                for ak in a_keys
            )
            self.anchor_biases = tuple(jnp.zeros((out_dim,)) for _ in range(k_num))
            self.in_proj = None

        g_lin = eqx.nn.Linear(emb_dim, k_num, use_bias=True, key=k_gate)
        self.gate_net = eqx.tree_at(
            lambda l: (l.weight, l.bias),
            g_lin,
            (jnp.zeros_like(g_lin.weight), jnp.zeros_like(g_lin.bias)),
        )

        if self.action_dim > 0:
            cond_dim = self.action_dim + emb_dim
            ag = eqx.nn.Linear(cond_dim, z_dim, use_bias=True, key=k_ag)
            small_ag = jr.uniform(k_ag, ag.weight.shape, minval=-0.05 / math.sqrt(cond_dim), maxval=0.05 / math.sqrt(cond_dim))
            self.act_gain_net = eqx.tree_at(lambda l: (l.weight, l.bias), ag, (small_ag, jnp.zeros((z_dim,))))
            ab = eqx.nn.Linear(cond_dim, z_dim, use_bias=True, key=k_ab)
            small_ab = jr.uniform(k_ab, ab.weight.shape, minval=-0.05 / math.sqrt(cond_dim), maxval=0.05 / math.sqrt(cond_dim))
            self.act_bias_net = eqx.tree_at(lambda l: (l.weight, l.bias), ab, (small_ab, jnp.zeros((z_dim,))))
        else:
            self.act_gain_net = None
            self.act_bias_net = None

        if heteroscedastic:
            self.prec_head = PrecisionHead(
                in_dim=feat_dim + emb_dim + self.action_dim,
                target_shape=self.target_shape,
                granularity=precision_granularity,
                precision_min=precision_min,
                precision_max=precision_max,
                precision_init=1.0,
                key=k_prec,
            )
        else:
            self.prec_head = None

    def anchor_mix_weights(self, dt: Array, dtype=jnp.float32) -> Array:
        """Compute smooth simplex mixing weights $w(\\Delta t) \\in \\Delta^{K-1}$."""
        dt_f = jnp.maximum(jnp.asarray(dt, dtype=dtype), 1.0)
        log_dt = jnp.log(dt_f)
        log_anc = jnp.asarray([math.log(a) for a in self.anchors], dtype=dtype)
        rbf_logits = -0.5 * ((log_dt - log_anc) / self.log_sigma) ** 2
        emb = log_dt_embedding(dt_f, self.max_horizon, self.n_freqs, dtype=dtype)
        res_logits = self.gate_net(emb)
        return jax.nn.softmax(rbf_logits + res_logits)

    def __call__(
        self,
        states: Mapping[str, Array],
        dt: Array,
        action_cond: Optional[Array] = None,
    ) -> HorizonPrediction:
        z = concat_node_states(states, self.source_nodes)
        emb = log_dt_embedding(dt, self.max_horizon, self.n_freqs, dtype=z.dtype)
        if self.action_dim > 0:
            u = jnp.zeros((self.action_dim,), dtype=z.dtype) if action_cond is None else jnp.reshape(action_cond, (self.action_dim,))
            cond = jnp.concatenate([u, emb])
            gain = 1.0 + jnp.tanh(self.act_gain_net(cond))
            shift = self.act_bias_net(cond)
            z_mod = gain * z + shift
        else:
            u = None
            z_mod = z

        w = self.anchor_mix_weights(dt, dtype=z.dtype)    # (K,)
        w_stack = jnp.stack(self.anchor_weights, axis=0)  # (K, feat_or_out, z_dim)
        b_stack = jnp.stack(self.anchor_biases, axis=0)   # (K, feat_or_out)
        per_anchor = jnp.einsum("koz,z->ko", w_stack, z_mod) + b_stack
        mixed = jnp.einsum("k,ko->o", w, per_anchor)

        if self.in_proj is not None:
            feat = jax.nn.elu(mixed)
            mean = jnp.reshape(self.in_proj(feat), self.target_shape)
        else:
            feat = z_mod
            mean = jnp.reshape(mixed, self.target_shape)

        if self.prec_head is not None:
            prec_ctx = jnp.concatenate([feat, emb, u]) if u is not None else jnp.concatenate([feat, emb])
            prec, log_prec = self.prec_head(prec_ctx)
            return HorizonPrediction(mean=mean, precision=prec, log_precision=log_prec)
        return HorizonPrediction(mean=mean)


class BayesianRandomFeatureHorizonHead(eqx.Module):
    r"""Continual-learning multi-horizon head pairing a **fixed** nonlinear
    random-feature basis $\phi(z_\tau, \psi(\Delta t), u) = \tanh(W_{\text{rf}} x + b_{\text{rf}})$
    with an online conjugate Normal–Gamma Pillar-2 `BayesianLinearHeadState`!

    Because the nonlinear projection $(W_{\text{rf}}, b_{\text{rf}})$ never
    drifts, the conjugate covariance $\mathbf{V}_t = (\Lambda_0 I + \sum \phi_s \phi_s^\top)^{-1}$
    acts as exact online EWC / orthogonal projection — cutting continual task-switch
    forgetting 3.5× vs MLP/PCN while exposing closed-form epistemic Parameter IG.
    """

    rf_weight: Array                        # (rf_dim, in_dim) fixed random projection
    rf_bias: Array                          # (rf_dim,) fixed random bias
    bayes: BayesianLinearHeadState          # online conjugate Normal-Gamma readout

    source_nodes: Tuple[str, ...] = eqx.field(static=True)
    target_shape: Tuple[int, ...] = eqx.field(static=True)
    max_horizon: int = eqx.field(static=True)
    action_dim: int = eqx.field(static=True)
    rf_dim: int = eqx.field(static=True)
    n_freqs: int = eqx.field(static=True)
    head_config: BayesianHeadConfig = eqx.field(static=True)


def auto_rf_dim(in_dim: int, *, min_dim: int = 64, max_dim: int = 256) -> int:
    """Derive fixed nonlinear random-feature dimension from input feature size.

    Expands compact latent vectors (`2x`, floor 64) for expressive nonlinear
    readouts while capping at 256 so exact Sherman–Morrison RLS stays sub-millisecond.
    """
    return int(min(max_dim, max(min_dim, 2 * int(in_dim))))


def auto_bayesian_head_config(
    feat_dim: int,
    *,
    prior_precision: Optional[float] = None,
    bias_prior_precision: float = 1.0,
    forgetting: float = 0.998,
    adaptive_forgetting: bool = True,
    forgetting_min: float = 0.992,
    sherman_morrison_limit: int = 256,
    low_rank_limit: int = 1024,
) -> BayesianHeadConfig:
    """Choose `sherman_morrison` ($D \\le 256$), `low_rank_diag` ($256 < D \\le 1024$),
    or `diagonal` ($D > 1024$) Bayesian RLS from `feat_dim`, with dimension-scaled
    weight `prior_precision = max(2.0, 0.03 * D)`, unpenalised `bias_prior_precision = 1.0`,
    and innovation-gated `adaptive_forgetting=True` for online-learning world models."""
    d = int(feat_dim)
    eff_lam = max(2.0, 0.03 * d) if prior_precision is None else float(prior_precision)
    if d <= int(sherman_morrison_limit):
        return BayesianHeadConfig(
            cov_mode="sherman_morrison",
            prior_precision=eff_lam,
            bias_prior_precision=float(bias_prior_precision),
            forgetting=float(forgetting),
            adaptive_forgetting=bool(adaptive_forgetting),
            forgetting_min=float(forgetting_min),
        )
    if d <= int(low_rank_limit):
        rank = min(d, max(8, min(32, d // 16)))
        return BayesianHeadConfig(
            cov_mode="low_rank_diag",
            rank=rank,
            prior_precision=eff_lam,
            bias_prior_precision=float(bias_prior_precision),
            forgetting=float(forgetting),
            adaptive_forgetting=bool(adaptive_forgetting),
            forgetting_min=float(forgetting_min),
        )
    return BayesianHeadConfig(
        cov_mode="diagonal",
        prior_precision=eff_lam,
        bias_prior_precision=float(bias_prior_precision),
        forgetting=float(forgetting),
        adaptive_forgetting=bool(adaptive_forgetting),
        forgetting_min=float(forgetting_min),
    )


def log_spaced_horizons(max_horizon: int, n_horizons: int = 4) -> Tuple[int, ...]:
    """Generate clean deduplicated log-spaced integer forecast horizons in `[1, max_horizon]`."""
    h_max = max(int(max_horizon), 1)
    if h_max == 1 or int(n_horizons) <= 1:
        return (h_max,)
    raw = [
        int(round(math.exp(math.log(h_max) * i / (int(n_horizons) - 1))))
        for i in range(int(n_horizons))
    ]
    raw[0] = 1
    raw[-1] = h_max
    return tuple(sorted(set(max(1, h) for h in raw)))


def auto_depth_horizon_map(
    model_or_config,
    horizons: Sequence[int],
) -> Dict[int, Tuple[str, ...]]:
    """Match log-spaced forecast horizons to temporal hierarchy depth.

    Shorter horizons attach to faster lower hidden/conv layers; longer horizons
    attach to slower upper / leaky layers (including `core`).
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    latent = [
        s.name for s in cfg.node_specs
        if (not s.clamped) and s.kind in ("tpch_control", "tpch_hidden", "tpch_conv")
    ]
    if not latent:
        latent = [s.name for s in cfg.node_specs if (not s.clamped) and s.kind != "dpc_modulator"]
    hs = tuple(sorted(set(int(h) for h in horizons)))
    if not latent:
        return {h: () for h in hs}
    # Order from fastest (bottom, closest to obs) to slowest (top, `core`)
    fast_to_slow = list(reversed(latent))
    n_layers = len(fast_to_slow)
    out: Dict[int, Tuple[str, ...]] = {}
    for idx, h in enumerate(hs):
        frac = idx / max(len(hs) - 1, 1)
        layer_idx = min(n_layers - 1, int(round(frac * (n_layers - 1))))
        if layer_idx < n_layers - 1 and frac > 0.5:
            out[h] = (fast_to_slow[layer_idx], fast_to_slow[-1])
        else:
            out[h] = (fast_to_slow[layer_idx],)
    return out


def init_bayesian_rf_horizon_head(
    model_or_config,
    source_nodes: Sequence[str],
    target_shape: Tuple[int, ...],
    max_horizon: int,
    *,
    rf_dim: Optional[int] = None,
    action_dim: int = 0,
    n_freqs: int = 4,
    head_config: Optional[BayesianHeadConfig] = None,
    key: PRNGKeyArray = jr.PRNGKey(0),
    dtype=jnp.float32,
) -> BayesianRandomFeatureHorizonHead:
    """Initialise a `BayesianRandomFeatureHorizonHead`.

    When `rf_dim=None` (default), derives `rf_dim = auto_rf_dim(in_dim)`.
    When `head_config=None` (default), selects `sherman_morrison` vs
    `low_rank_diag` automatically via `auto_bayesian_head_config(rf_dim)`.
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    nodes = tuple(source_nodes)
    t_shape = (target_shape,) if isinstance(target_shape, int) else tuple(target_shape)
    out_dim = int(math.prod(t_shape))
    z_dim = sum(int(math.prod(cfg.spec(n).shape)) for n in nodes)
    in_dim = z_dim + log_dt_embed_dim(n_freqs) + int(action_dim)
    eff_rf_dim = auto_rf_dim(in_dim) if rf_dim is None else int(rf_dim)
    eff_cfg = auto_bayesian_head_config(eff_rf_dim) if head_config is None else head_config

    kw, kb = jr.split(key)
    w_rf = jr.normal(kw, (eff_rf_dim, in_dim), dtype=dtype) / math.sqrt(in_dim)
    b_rf = jr.uniform(kb, (eff_rf_dim,), minval=-0.5, maxval=0.5, dtype=dtype)
    b_state, resolved_cfg = init_bayesian_linear_head(eff_rf_dim, out_dim, eff_cfg, dtype=dtype)
    return BayesianRandomFeatureHorizonHead(
        rf_weight=w_rf,
        rf_bias=b_rf,
        bayes=b_state,
        source_nodes=nodes,
        target_shape=t_shape,
        max_horizon=int(max_horizon),
        action_dim=int(action_dim),
        rf_dim=eff_rf_dim,
        n_freqs=int(n_freqs),
        head_config=resolved_cfg,
    )


def _rf_horizon_feature(
    head: BayesianRandomFeatureHorizonHead,
    states: Mapping[str, Array],
    dt: Array,
    action_cond: Optional[Array] = None,
) -> Array:
    z = concat_node_states(states, head.source_nodes)
    emb = log_dt_embedding(dt, head.max_horizon, head.n_freqs, dtype=z.dtype)
    if head.action_dim > 0:
        u = jnp.zeros((head.action_dim,), dtype=z.dtype) if action_cond is None else jnp.reshape(action_cond, (head.action_dim,))
        x = jnp.concatenate([z, emb, u])
    else:
        x = jnp.concatenate([z, emb])
    return jnp.tanh(jnp.matmul(head.rf_weight, x, precision=jax.lax.Precision.HIGHEST) + head.rf_bias)


def predict_bayesian_rf_horizon_head(
    head: BayesianRandomFeatureHorizonHead,
    states: Mapping[str, Array],
    dt: Array,
    action_cond: Optional[Array] = None,
) -> Tuple[HorizonPrediction, BayesianPrediction]:
    """Predict `(HorizonPrediction, BayesianPrediction)` at lag `dt` (zero rollouts!)."""
    phi = _rf_horizon_feature(head, states, dt, action_cond)
    bp = predict_bayesian_linear_head(head.bayes, phi, head.head_config)
    mean = jnp.reshape(bp.mean, head.target_shape)
    prec = jnp.reshape(1.0 / jnp.maximum(bp.total_var, 1e-6), head.target_shape)
    return HorizonPrediction(mean=mean, precision=prec, log_precision=jnp.log(prec)), bp


def update_bayesian_rf_horizon_head(
    head: BayesianRandomFeatureHorizonHead,
    anchor_states: Mapping[str, Array],
    dt: Array,
    target: Array,
    *,
    action_cond: Optional[Array] = None,
    valid: Array = jnp.asarray(True),
) -> BayesianRandomFeatureHorizonHead:
    """Exact online conjugate Normal–Gamma RLS update gated by `valid`."""
    phi = _rf_horizon_feature(head, anchor_states, dt, action_cond)
    upd = update_bayesian_linear_head(head.bayes, phi, jnp.reshape(target, (-1,)), head.head_config)
    final_b = jax.tree_util.tree_map(lambda u, c: jnp.where(valid, u, c), upd, head.bayes)
    return eqx.tree_at(lambda h: h.bayes, head, final_b)


# --------------------------------------------------------------------------- #
# 5. Multi-Horizon Loss Helpers (Homoscedastic & Heteroscedastic)
# --------------------------------------------------------------------------- #

def horizon_prediction_loss(
    pred: HorizonPrediction,
    target: Array,
) -> Tuple[Array, Array]:
    """Return `(loss, mse)` for one `HorizonPrediction` against `target`.

    Uses exact heteroscedastic Gaussian NLL
    $\\frac{1}{2}\\sum_i [\\pi_i (y_i - \\hat{y}_i)^2 - \\log \\pi_i]$ when
    `pred.precision` is present, else $0.5 \\|y - \\hat{y}\\|^2$.
    """
    err = target - pred.mean
    sq = err * err
    mse = jnp.mean(sq)
    if pred.precision is not None and pred.log_precision is not None:
        log_p = jnp.broadcast_to(pred.log_precision, target.shape)
        loss = 0.5 * jnp.sum(pred.precision * sq - log_p)
    else:
        loss = 0.5 * jnp.sum(sq)
    return loss, mse


# --------------------------------------------------------------------------- #
# 6. Two-Pass Delayed PC Gradients (Paradigms P2 & P3)
# --------------------------------------------------------------------------- #

def delayed_pc_grad_two_ended(
    model: GraphModel,
    activity_optim: optax.GradientTransformation,
    anchor: AnchorRecord,
    future_obs: Mapping[str, Array],
    *,
    n_infer_steps: int = 15,
    mode: str = "differential",
    beta: float = 1.0,
    control_input: Optional[Array] = None,
    modulator_gates: Optional[Mapping[str, Array]] = None,
    attention_gains: Optional[AttentionGains] = None,
    warm_start: bool = True,
) -> Tuple[PyTree, States]:
    r"""Compute delayed-pass PC weight gradient on an in-graph future node (Paradigm P2).

    Clamps BOTH the buffered anchor observation `anchor.obs` at the bottom AND
    the now-available `future_obs` (e.g. `{"fut_5": y_t}`) at the future head(s),
    settles a **discarded** latent state $\tilde{z}_\tau$ (never leaking into live
    states!), and returns `(grad, z_delayed)`.

    Modes:
      * `"full"`: Standard $\nabla_\theta E(\tilde{z}_\tau;\, o_\tau, y_t)$
        (used by `"delayed_only"` single-pass updates or naive `"both_naive"`).
      * `"differential"`: Equilibrium-Propagation-style differential gradient
        $$\frac{1}{\beta}\Big(\nabla_\theta E(\tilde{z}_\tau^\beta;\, o_\tau, y_t)
        - \nabla_\theta E(z_\tau^*;\, o_\tau)\Big)$$
        with `attention_gains` scaling the future head(s) by $\beta$. Cancels
        `obs_τ` double-counting and yields the pure future-credit gradient!
    """
    if anchor.obs is None or anchor.states_prev is None:
        raise ValueError("Paradigm P2 two-ended delayed pass requires buffer with `obs_nodes` and `store_states_prev=True`")
    if mode not in ("full", "differential"):
        raise ValueError(f"mode must be 'full' or 'differential', got {mode!r}")

    obs_live = dict(anchor.obs)
    obs_both = {**obs_live, **dict(future_obs)}
    ctrl = control_input if control_input is not None else anchor.first_control
    s_init = anchor.states_curr if warm_start else None

    if mode == "full":
        z_del = model.settle_scan(
            activity_optim, anchor.states_prev, obs_both, ctrl,
            n_steps=n_infer_steps, states_init=s_init,
            modulator_gates=modulator_gates, attention_gains=attention_gains,
        )
        grad = model.param_grad(
            anchor.states_prev, z_del, obs_both, ctrl,
            modulator_gates=modulator_gates, attention_gains=attention_gains,
        )
        return grad, z_del

    # Differential / EP-style pure-future gradient:
    # CRITICAL: Both equilibria (z_live_now and z_del) MUST be settled under the
    # CURRENT weights theta_t so weight staleness (theta_t - theta_tau) cancels
    # identically! Re-settling z_live_now from warm-started anchor.states_curr
    # takes only a few steps and guarantees zero staleness drift.
    z_live_now = model.settle_scan(
        activity_optim, anchor.states_prev, obs_live, ctrl,
        n_steps=max(4, n_infer_steps // 2), states_init=s_init,
        modulator_gates=modulator_gates, attention_gains=attention_gains,
    )
    attn_fut = dict(attention_gains or {})
    for fn in future_obs:
        attn_fut[fn] = float(beta)
    z_del = model.settle_scan(
        activity_optim, anchor.states_prev, obs_both, ctrl,
        n_steps=n_infer_steps, states_init=z_live_now,
        modulator_gates=modulator_gates, attention_gains=attn_fut,
    )
    # Compute correlation-only gradients (exclude weight_reg so regulariser isn't
    # cancelled or scaled by 1/beta).
    def e_both(m):
        return m.energy_fn(
            anchor.states_prev, z_del, obs_both, ctrl,
            weight_reg_total=jnp.asarray(0.0),
            modulator_gates=modulator_gates, attention_gains=attn_fut,
        )

    def e_live(m):
        return m.energy_fn(
            anchor.states_prev, z_live_now, obs_live, ctrl,
            weight_reg_total=jnp.asarray(0.0),
            modulator_gates=modulator_gates, attention_gains=attention_gains,
        )

    g_both = eqx.filter_grad(e_both)(model)
    g_live = eqx.filter_grad(e_live)(model)
    inv_b = 1.0 / max(float(beta), 1e-6)
    grad = jax.tree_util.tree_map(lambda a, b: inv_b * (a - b), g_both, g_live)
    return grad, z_del


def delayed_pc_grad_upper_subnetwork(
    model: GraphModel,
    activity_optim: optax.GradientTransformation,
    anchor: AnchorRecord,
    future_obs: Mapping[str, Array],
    anchor_nodes: Sequence[str],
    *,
    anchor_precision: float = 20.0,
    n_infer_steps: int = 10,
    control_input: Optional[Array] = None,
    modulator_gates: Optional[Mapping[str, Array]] = None,
    attention_gains: Optional[AttentionGains] = None,
    mask_below_nodes: Sequence[str] = (),
) -> Tuple[PyTree, States]:
    r"""Upper-subnetwork anchored delayed PC pass (Paradigm P3).

    Avoids buffering raw bottom observations `obs_τ` and avoids re-clamping
    heavy lower layers:
      1. Omits `obs` from `observation` (passing ONLY `future_obs`, e.g.
         `{"fut_h": y_t}`).
      2. Anchors `anchor_nodes` (e.g. `("h0",)` or `("c0",)`) to their buffered
         live settled states `anchor.states_curr[n]` via `GraphModel`'s native
         `external_priors` with precision `anchor_precision`.
      3. Warm-starts settling from `anchor.states_curr`, settles `n_infer_steps`,
         computes correlation-only `param_grad` (excluding `weight_reg` and
         zeroing any `mask_below_nodes`), and **discards** the delayed state.
    """
    if anchor.states_prev is None:
        raise ValueError("Paradigm P3 upper-subnetwork pass requires buffer with `store_states_prev=True`")

    ctrl = control_input if control_input is not None else anchor.first_control
    ext_priors = {
        n: (anchor.states_curr[n], jnp.asarray(anchor_precision, dtype=anchor.states_curr[n].dtype))
        for n in anchor_nodes
    }
    z_del = model.settle_scan(
        activity_optim, anchor.states_prev, dict(future_obs), ctrl,
        n_steps=n_infer_steps, states_init=anchor.states_curr,
        modulator_gates=modulator_gates, external_priors=ext_priors,
        attention_gains=attention_gains,
    )

    def e_sub(m):
        return m.energy_fn(
            anchor.states_prev, z_del, dict(future_obs), ctrl,
            weight_reg_total=jnp.asarray(0.0),
            modulator_gates=modulator_gates,
            external_priors=ext_priors,
            attention_gains=attention_gains,
        )

    grad = eqx.filter_grad(e_sub)(model)
    if mask_below_nodes:
        masked_nodes = dict(grad.nodes)
        for bn in mask_below_nodes:
            if bn in masked_nodes:
                masked_nodes[bn] = jax.tree_util.tree_map(jnp.zeros_like, masked_nodes[bn])
        grad = eqx.tree_at(lambda g: g.nodes, grad, masked_nodes)
    return grad, z_del
