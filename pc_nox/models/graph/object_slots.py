r"""graph/object_slots.py

Domain-General, Topology-Agnostic Nonparametric Latent Object Discovery,
Salience Gating, Identity Type Abstraction (iMM), APC Local Reference Frames,
and Relational BMR for `pc-nox`.

Unlike AXIOM's monochromatic 2D pixel `(x, y, R, G, B)` Slot Mixture Model,
this module operates over **arbitrary continuous token sets** `(features: (N, D_feat),
coords: (N, D_coord))` — making ZERO assumptions about `TpchConvNode` or flat sprites:
  * Works directly on 3-D `(C, H, W)` feature maps from `TpchConvNode`, `PcnConvNode`,
    raw visual streams, or hybrid conv + deep dense traced `tPC-H` stacks (via
    `spatial_map_to_tokens`).
  * Works equally well on external pretrained patch tokens (e.g. ViT / DINOv2),
    3-D `(x, y, z)` point clouds / splats, or abstract multimodal token streams
    (including `coord_dim = 0`).

All states are pure, static-shape Equinox PyTrees (`active_mask: Array[K_max]`,
`jax.jit` / `jax.vmap` / `jax.lax.scan` safe):

1. **Domain-General Salience / Activity Gate (`compute_token_salience`):**
   Combines temporal latent velocity $\|\Delta \phi_{t, n}\|$ and optional
   Pillar-1 precision-weighted prediction error to softly filter out static
   background clutter without hardcoded background models.
2. **Expanding Latent Slot Mixture (`ObjectSlotState` — Generalized sMM):**
   Static-cap truncated stick-breaking (`K_max`, `active_mask`) with motion-prior
   prediction $\hat{p}_{t|t-1}^{(k)} = p_{t-1}^{(k)} + v_{t-1}^{(k)}$, fast
   online CAVI refinement, branchless CRP slot spawning on surprising high-salience
   tokens, damped presence / unused-step tracking, and automatic slot eviction.
3. **Identity Type Mixture (`ObjectIdentityState` — Generalized iMM):**
   Clusters active slots' appearance features (`feat_mean`, decoupled from position
   and slot index) into $V \le V_{\max}$ discrete object classes via online
   nonparametric clustering with prior-anchored forgetting.
4. **APC Local Reference Frames & Relational BMR (`extract_slot_local_relations`,
   `RelationalRuleState`):**
   Computes translation-invariant pairwise relative displacements $\Delta p^{(k)}$,
   interacting partner type distributions, salience-weighted scene summaries, and
   connects discovered `(self_type, partner_type)` pairs directly to Phase 1's
   exact closed-form `dirichlet_bmr_posterior` & `dirichlet_model_ig`!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from .bayesian_heads import (
    DirichletBMRResult,
    dirichlet_bmr_posterior,
    dirichlet_model_ig,
)

_HI = jax.lax.Precision.HIGHEST


# --------------------------------------------------------------------------- #
# 1. Topology-Agnostic Tokenisation & Salience / Activity Gating
# --------------------------------------------------------------------------- #

def spatial_map_to_tokens(
    feature_map: Array,
    *,
    prev_feature_map: Optional[Array] = None,
    pred_error_map: Optional[Array] = None,
    precision_map: Optional[Array] = None,
) -> Tuple[Array, Array, Array]:
    """Convert any `(C, H, W)` spatial feature map into canonical `(features, coords, salience)` tokens.

    Args:
        feature_map: `(C, H, W)` array from `TpchConvNode`, `PcnConvNode`, raw image,
            or any external spatial backbone.
        prev_feature_map: Optional `(C, H, W)` previous-step map for temporal-velocity salience.
        pred_error_map: Optional `(C, H, W)` prediction error map for surprise salience.
        precision_map: Optional `(C, H, W)` or `(C, 1, 1)` Pillar-1 precision map weighting `pred_error_map`.

    Returns:
        `(features, coords, salience)` with shapes `(H*W, C)`, `(H*W, 2)` in `[-1, 1]^2`, and `(H*W,)`.
    """
    fm = jnp.asarray(feature_map, dtype=jnp.float32)
    if fm.ndim != 3:
        raise ValueError(f"feature_map must have shape (C, H, W), got {fm.shape}")
    C, H, W = fm.shape
    features = jnp.reshape(jnp.transpose(fm, (1, 2, 0)), (H * W, C))

    ys = jnp.linspace(-1.0, 1.0, H, dtype=fm.dtype) if H > 1 else jnp.zeros((1,), dtype=fm.dtype)
    xs = jnp.linspace(-1.0, 1.0, W, dtype=fm.dtype) if W > 1 else jnp.zeros((1,), dtype=fm.dtype)
    gy, gx = jnp.meshgrid(ys, xs, indexing="ij")
    coords = jnp.stack([jnp.reshape(gx, (-1,)), jnp.reshape(gy, (-1,))], axis=-1)  # (H*W, 2)

    prev_toks = (
        jnp.reshape(jnp.transpose(jnp.asarray(prev_feature_map, dtype=fm.dtype), (1, 2, 0)), (H * W, C))
        if prev_feature_map is not None
        else None
    )
    err_toks = (
        jnp.reshape(jnp.transpose(jnp.asarray(pred_error_map, dtype=fm.dtype), (1, 2, 0)), (H * W, C))
        if pred_error_map is not None
        else None
    )
    prec_toks = (
        jnp.reshape(
            jnp.transpose(jnp.broadcast_to(jnp.asarray(precision_map, dtype=fm.dtype), fm.shape), (1, 2, 0)),
            (H * W, C),
        )
        if precision_map is not None
        else None
    )
    salience = compute_token_salience(features, prev_features=prev_toks, pred_error=err_toks, precision=prec_toks)
    return features, coords, salience


def compute_token_salience(
    features: Array,
    *,
    prev_features: Optional[Array] = None,
    pred_error: Optional[Array] = None,
    precision: Optional[Array] = None,
    vel_weight: float = 1.0,
    err_weight: float = 1.0,
    threshold: float = 0.25,
    temperature: float = 0.05,
    min_salience: float = 0.0,
) -> Array:
    r"""Domain-general soft salience / activity gate $g_n \in [\text{min\_salience}, 1]$ per token.

    Combines temporal latent velocity $\|\phi_{t,n} - \phi_{t-1,n}\|_2 / \sqrt{D}$
    and optional Pillar-1 precision-weighted prediction error
    $\sqrt{\frac{1}{D}\sum_c \pi_{n,c} \varepsilon_{n,c}^2}$. When neither
    `prev_features` nor `pred_error` is supplied, returns uniform `1.0` salience.
    """
    feats = jnp.asarray(features, dtype=jnp.float32)
    N, D = feats.shape
    if prev_features is None and pred_error is None:
        return jnp.ones((N,), dtype=feats.dtype)

    score = jnp.zeros((N,), dtype=feats.dtype)
    if prev_features is not None:
        dv = feats - jnp.asarray(prev_features, dtype=feats.dtype)
        vel_rms = jnp.sqrt(jnp.mean(dv * dv, axis=-1) + 1e-8)
        score = score + float(vel_weight) * vel_rms
    if pred_error is not None:
        err = jnp.asarray(pred_error, dtype=feats.dtype)
        if precision is not None:
            pi = jnp.maximum(jnp.asarray(precision, dtype=feats.dtype), 1e-6)
            err_rms = jnp.sqrt(jnp.mean(pi * err * err, axis=-1) + 1e-8)
        else:
            err_rms = jnp.sqrt(jnp.mean(err * err, axis=-1) + 1e-8)
        score = score + float(err_weight) * err_rms

    gate = jax.nn.sigmoid((score - float(threshold)) / max(float(temperature), 1e-4))
    return float(min_salience) + (1.0 - float(min_salience)) * gate


# --------------------------------------------------------------------------- #
# 2. Static-Cap Nonparametric Latent Object Slot Mixture (Generalized sMM)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ObjectSlotConfig:
    """Static, hashable configuration for `ObjectSlotState`.

    Attributes:
        max_slots: Static JAX capacity ceiling $K_{\\max}$ (active count grows/shrinks
            dynamically via `active_mask`).
        coord_weight: Precision weight on coordinate match relative to appearance feature match.
        feat_weight: Precision weight on appearance feature match.
        init_coord_var: Initial coordinate variance of a newly spawned slot.
        init_feat_var: Initial appearance feature variance of a newly spawned slot.
        min_var: Positive variance floor preventing collapse.
        spawn_ll_threshold: Per-dimension weighted log-likelihood threshold below which
            an unexplained high-salience token spawns a new slot.
        spawn_min_salience: Minimum token salience required to trigger spawning a new slot.
        max_spawns_per_step: Maximum new slots spawned in one frame (static `lax.scan` loop).
        n_cavi_iters: Number of closed-form coordinate-ascent variational E/M passes per step.
        vel_ema: Smoothing rate for slot velocity estimation $v_t = (1-\\eta)v_{t-1} + \\eta(p_t - p_{t-1})$.
        presence_ema: Damped presence update rate $\\zeta$ (AXIOM App. A.3).
        active_mass_threshold: Minimum explained salience mass for a slot to count as observed ($o_t = 1$).
        evict_presence_threshold: Presence floor below which an absent slot is deactivated (`active_mask=False`).
        max_unused_steps: Maximum consecutive absent steps before slot deactivation.
        feat_forgetting: Blending rate allowing slot appearance features to track slow online drift.
    """
    max_slots: int = 16
    coord_weight: float = 2.0
    feat_weight: float = 1.0
    init_coord_var: float = 0.08
    init_feat_var: float = 0.25
    min_var: float = 0.02
    spawn_ll_threshold: float = -3.0
    spawn_min_salience: float = 0.35
    max_spawns_per_step: int = 2
    n_cavi_iters: int = 2
    vel_ema: float = 0.5
    presence_ema: float = 0.25
    active_mass_threshold: float = 0.5
    init_spawn_presence: float = 0.25
    evict_presence_threshold: float = 0.05
    max_unused_steps: int = 15
    feat_forgetting: float = 0.25

    def __post_init__(self):
        if self.max_slots < 1:
            raise ValueError(f"max_slots must be >= 1, got {self.max_slots}")
        if self.n_cavi_iters < 1 or self.max_spawns_per_step < 0:
            raise ValueError("n_cavi_iters must be >= 1 and max_spawns_per_step >= 0")


class ObjectSlotState(eqx.Module):
    """Static-shape nonparametric object-slot mixture PyTree (works for any `coord_dim >= 0`)."""
    active_mask: Array    # (K,) bool
    coord_mean: Array     # (K, D_coord)
    coord_var: Array      # (K, D_coord)
    coord_vel: Array      # (K, D_coord)
    feat_mean: Array      # (K, D_feat)
    feat_var: Array       # (K, D_feat)
    presence: Array       # (K,) damped presence belief in [0, 1]
    activity_gate: Array  # (K,) soft activity gate G_t^(k) in [0, 1]
    unused_steps: Array   # (K,) float32 consecutive absent steps u_t^(k)
    slot_mass: Array      # (K,) explained salience mass on latest frame
    steps: Array          # () int32


def select_default_object_slot_node(
    model_or_config,
    *,
    obs_node: str = "obs",
) -> Tuple[str, int]:
    """Select the best default node & `coord_dim` for `ObjectSlotState` on ANY `GraphModel` topology.

    - If a spatial 3-D `(C, H, W)` hidden node directly feeds `obs_node` (e.g. finest
      `TpchConvNode` / `PcnConvNode`, even beneath a deep dense traced stack), selects it
      with `coord_dim=2`.
    - Else if `obs_node` itself is 3-D `(C, H, W)`, selects `obs_node` with `coord_dim=2`.
    - Else (pure dense / flat 1-D graph), selects the lowest non-clamped temporal/hidden
      node with `coord_dim=0` (coordinate-free abstract entity tokens).
    """
    cfg = getattr(model_or_config, "config", model_or_config)
    names_set = set(cfg.names)
    if obs_node in names_set:
        obs_spec = cfg.spec(obs_node)
        spatial_parents = [
            p for p in obs_spec.parents
            if p in names_set and (not cfg.spec(p).clamped) and len(cfg.spec(p).shape) == 3
        ]
        if spatial_parents:
            return spatial_parents[0], 2
        if len(obs_spec.shape) == 3:
            return obs_node, 2

    # Fallback for any spatial hidden node anywhere in graph
    for s in reversed(cfg.node_specs):
        if (not s.clamped) and len(s.shape) == 3:
            return s.name, 2

    # Pure dense / flat graph fallback: lowest non-clamped non-modulator node, coord_dim=0
    for s in reversed(cfg.node_specs):
        if (not s.clamped) and s.kind != "dpc_modulator":
            return s.name, 0
    return obs_node, 0


def auto_object_slot_config(
    feat_dim: int,
    *,
    spatial_shape: Optional[Tuple[int, int]] = None,
    n_tokens: Optional[int] = None,
    coord_dim: int = 2,
    max_slots: int = 16,
    init_feat_var: float = 0.25,
    z_sigma: float = 2.15,
) -> ObjectSlotConfig:
    r"""Analytically derive `ObjectSlotConfig` from token/spatial geometry and feature dimension.

    - `init_coord_var`: derived from spatial grid spacing $\Delta = 2 / \max(\min(H, W) - 1, 1)$
      on $[-1, 1]^2$ as $\operatorname{clip}((1.25\,\Delta)^2,\; 0.02,\; 0.25)$.
    - `active_mass_threshold`: scales gently with total token count $N$ via
      $\operatorname{clip}(0.01\, N,\; 0.35,\; 4.0)$.
    - `spawn_ll_threshold`: exact weighted per-dimension Gaussian tail quantile at `z_sigma`.
    """
    df = max(int(feat_dim), 1)
    dc = max(int(coord_dim), 0)
    if spatial_shape is not None and len(spatial_shape) == 2:
        h, w = int(spatial_shape[0]), int(spatial_shape[1])
        delta = 2.0 / float(max(min(h, w) - 1, 1))
        init_cvar = float(min(0.25, max(0.02, (1.25 * delta) ** 2)))
        n_tok = h * w if n_tokens is None else int(n_tokens)
    else:
        init_cvar = 0.08
        n_tok = 64 if n_tokens is None else int(n_tokens)

    mass_th = float(min(4.0, max(0.35, 0.01 * float(max(n_tok, 1)))))
    cw, fw = 2.0, 1.0
    ll_f = -0.5 * (math.log(2.0 * math.pi * max(float(init_feat_var), 1e-6)) + float(z_sigma) ** 2)
    ll_c = -0.5 * (math.log(2.0 * math.pi * max(init_cvar, 1e-6)) + float(z_sigma) ** 2)
    denom = fw * df + (cw * dc if dc > 0 else 0.0)
    spawn_th = float((fw * df * ll_f + (cw * dc * ll_c if dc > 0 else 0.0)) / max(denom, 1e-6))

    return ObjectSlotConfig(
        max_slots=max(1, int(max_slots)),
        coord_weight=cw,
        feat_weight=fw,
        init_coord_var=init_cvar,
        init_feat_var=float(init_feat_var),
        spawn_ll_threshold=spawn_th,
        active_mass_threshold=mass_th,
    )


def init_object_slots(
    feat_dim: int,
    coord_dim: int = 2,
    config: ObjectSlotConfig = ObjectSlotConfig(),
    *,
    dtype=jnp.float32,
) -> ObjectSlotState:
    """Initialise an empty static-capacity `ObjectSlotState` (`active_mask` all False)."""
    K = int(config.max_slots)
    Df = int(feat_dim)
    Dc = int(coord_dim)
    if Df < 1 or Dc < 0:
        raise ValueError(f"feat_dim ({Df}) must be >= 1 and coord_dim ({Dc}) >= 0")
    return ObjectSlotState(
        active_mask=jnp.zeros((K,), dtype=jnp.bool_),
        coord_mean=jnp.zeros((K, Dc), dtype=dtype),
        coord_var=jnp.full((K, Dc), float(config.init_coord_var), dtype=dtype),
        coord_vel=jnp.zeros((K, Dc), dtype=dtype),
        feat_mean=jnp.zeros((K, Df), dtype=dtype),
        feat_var=jnp.full((K, Df), float(config.init_feat_var), dtype=dtype),
        presence=jnp.zeros((K,), dtype=dtype),
        activity_gate=jnp.zeros((K,), dtype=dtype),
        unused_steps=jnp.zeros((K,), dtype=dtype),
        slot_mass=jnp.zeros((K,), dtype=dtype),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def _slot_token_logliks(
    features: Array,
    coords: Array,
    coord_mean: Array,
    coord_var: Array,
    feat_mean: Array,
    feat_var: Array,
    config: ObjectSlotConfig,
) -> Tuple[Array, Array]:
    """Compute `(N, K)` total and per-dimension weighted Gaussian log-likelihoods."""
    N, Df = features.shape
    Dc = coords.shape[1]

    f_diff = features[:, None, :] - feat_mean[None, :, :]                      # (N, K, Df)
    f_v = jnp.maximum(feat_var[None, :, :], float(config.min_var))
    f_ll = -0.5 * jnp.sum(jnp.log(2.0 * math.pi * f_v) + (f_diff * f_diff) / f_v, axis=-1)

    if Dc > 0:
        c_diff = coords[:, None, :] - coord_mean[None, :, :]                   # (N, K, Dc)
        c_v = jnp.maximum(coord_var[None, :, :], float(config.min_var))
        c_ll = -0.5 * jnp.sum(jnp.log(2.0 * math.pi * c_v) + (c_diff * c_diff) / c_v, axis=-1)
        total_ll = float(config.feat_weight) * f_ll + float(config.coord_weight) * c_ll
        denom = float(config.feat_weight) * Df + float(config.coord_weight) * Dc
    else:
        total_ll = float(config.feat_weight) * f_ll
        denom = float(config.feat_weight) * Df

    return total_ll, total_ll / max(denom, 1e-6)


def update_object_slots(
    state: ObjectSlotState,
    features: Array,
    coords: Optional[Array] = None,
    *,
    salience: Optional[Array] = None,
    config: ObjectSlotConfig = ObjectSlotConfig(),
) -> Tuple[ObjectSlotState, Array, Array]:
    r"""Online variational CAVI + branchless CRP slot expansion & eviction.

    Args:
        state: Previous `ObjectSlotState`.
        features: `(N, D_feat)` token feature array (from any backbone/conv/dense layer).
        coords: Optional `(N, D_coord)` token coordinates (defaults to `(N, 0)` if `D_coord == 0`).
        salience: Optional `(N,)` soft token salience gates in `[0, 1]` (defaults to ones).
        config: Static `ObjectSlotConfig`.

    Returns:
        `(new_state, responsibilities, n_spawned)` where `responsibilities` has shape `(N, K_max)`.
    """
    dtype = state.feat_mean.dtype
    feats = jnp.asarray(features, dtype=dtype)
    N, Df = feats.shape
    K, Dc = state.coord_mean.shape

    if coords is None:
        if Dc != 0:
            raise ValueError(f"coords must be provided when state.coord_mean has coord_dim={Dc}")
        crd = jnp.zeros((N, 0), dtype=dtype)
    else:
        crd = jnp.asarray(coords, dtype=dtype)
        if crd.shape != (N, Dc):
            raise ValueError(f"coords shape {crd.shape} != expected {(N, Dc)}")

    sal = jnp.ones((N,), dtype=dtype) if salience is None else jnp.reshape(jnp.asarray(salience, dtype=dtype), (N,))
    sal = jnp.clip(sal, 0.0, 1.0)

    # 1. Motion-prior prediction for existing active slots
    pred_coord = state.coord_mean + state.coord_vel
    prev_coord = state.coord_mean

    active = state.active_mask
    c_mean = pred_coord
    c_var = state.coord_var
    f_mean = state.feat_mean
    f_var = state.feat_var
    pres = state.presence
    unused = state.unused_steps

    # 2. Branchless online CRP spawning on unexplained high-salience tokens
    def _spawn_step(carry, _):
        act, cm, cv, fm, fv, pr, un, sp_cnt = carry
        _, per_dim_ll = _slot_token_logliks(feats, crd, cm, cv, fm, fv, config)
        has_any = jnp.any(act)
        masked_ll = jnp.where(act[None, :], per_dim_ll, -1e9)
        best_ll_per_tok = jnp.where(has_any, jnp.max(masked_ll, axis=-1), jnp.full((N,), -1e9, dtype=dtype))

        unexplained = (best_ll_per_tok < float(config.spawn_ll_threshold)) & (sal >= float(config.spawn_min_salience))
        # Pick highest-salience unexplained token (break ties by worst log-likelihood)
        spawn_score = jnp.where(unexplained, sal - 0.01 * best_ll_per_tok, -1e9)
        tok_idx = jnp.argmax(spawn_score).astype(jnp.int32)
        do_spawn = jnp.any(unexplained) & jnp.any(~act)
        new_k = jnp.argmin(act).astype(jnp.int32)

        act2 = jnp.where(do_spawn, act.at[new_k].set(True), act)
        cm2 = jnp.where(do_spawn, cm.at[new_k].set(crd[tok_idx]), cm) if Dc > 0 else cm
        cv2 = jnp.where(do_spawn, cv.at[new_k].set(float(config.init_coord_var)), cv) if Dc > 0 else cv
        fm2 = jnp.where(do_spawn, fm.at[new_k].set(feats[tok_idx]), fm)
        fv2 = jnp.where(do_spawn, fv.at[new_k].set(float(config.init_feat_var)), fv)
        pr2 = jnp.where(do_spawn, pr.at[new_k].set(float(config.init_spawn_presence)), pr)
        un2 = jnp.where(do_spawn, un.at[new_k].set(0.0), un)
        sp2 = sp_cnt + jnp.where(do_spawn, 1, 0).astype(jnp.int32)
        return (act2, cm2, cv2, fm2, fv2, pr2, un2, sp2), None

    if config.max_spawns_per_step > 0:
        (active, c_mean, c_var, f_mean, f_var, pres, unused, n_spawned), _ = jax.lax.scan(
            _spawn_step,
            (active, c_mean, c_var, f_mean, f_var, pres, unused, jnp.asarray(0, dtype=jnp.int32)),
            jnp.arange(int(config.max_spawns_per_step)),
        )
    else:
        n_spawned = jnp.asarray(0, dtype=jnp.int32)

    # 3. Fast online CAVI E/M updates weighted by token salience
    # Include a background/dustbin logit at the exact spawn_ll_threshold scale so
    # unexplained/background tokens never hijack an active slot or block eviction.
    denom = float(config.feat_weight) * Df + (float(config.coord_weight) * Dc if Dc > 0 else 0.0)
    bg_logit = jnp.full((N, 1), float(config.spawn_ll_threshold) * denom, dtype=dtype)

    def _cavi_iter(carry, _):
        cm, cv, fm, fv = carry
        total_ll, _ = _slot_token_logliks(feats, crd, cm, cv, fm, fv, config)
        has_any = jnp.any(active)
        slot_logits = jnp.where(active[None, :], total_ll, -1e9)
        ext_logits = jnp.concatenate([slot_logits, bg_logit], axis=-1)         # (N, K + 1)
        resp_ext = jax.nn.softmax(ext_logits, axis=-1)
        resp = jnp.where(has_any, resp_ext[:, :-1], jnp.zeros((N, K), dtype=dtype))
        w = resp * sal[:, None]                                                # (N, K)
        mass = jnp.sum(w, axis=0)                                              # (K,)
        has_mass = active & (mass > 1e-4)

        # Update coordinate moments
        if Dc > 0:
            c_num = jnp.matmul(w.T, crd, precision=_HI)                        # (K, Dc)
            c_obs = c_num / jnp.maximum(mass[:, None], 1e-4)
            cm_new = jnp.where(has_mass[:, None], c_obs, cm)
            c_sq = jnp.matmul(w.T, (crd ** 2), precision=_HI) / jnp.maximum(mass[:, None], 1e-4) - cm_new ** 2
            cv_obs = jnp.maximum(c_sq, float(config.min_var))
            cv_new = jnp.where(has_mass[:, None], 0.5 * cv + 0.5 * cv_obs, cv)
        else:
            cm_new, cv_new = cm, cv

        # Update appearance moments with drift-tracking blend
        f_num = jnp.matmul(w.T, feats, precision=_HI)                          # (K, Df)
        f_obs = f_num / jnp.maximum(mass[:, None], 1e-4)
        bf = float(config.feat_forgetting)
        fm_blend = (1.0 - bf) * fm + bf * f_obs
        fm_new = jnp.where(has_mass[:, None], fm_blend, fm)
        f_sq = jnp.matmul(w.T, (feats ** 2), precision=_HI) / jnp.maximum(mass[:, None], 1e-4) - fm_new ** 2
        fv_obs = jnp.maximum(f_sq, float(config.min_var))
        fv_new = jnp.where(has_mass[:, None], 0.5 * fv + 0.5 * fv_obs, fv)

        return (cm_new, cv_new, fm_new, fv_new), (resp, mass)

    (c_mean, c_var, f_mean, f_var), (resp_hist, mass_hist) = jax.lax.scan(
        _cavi_iter, (c_mean, c_var, f_mean, f_var), jnp.arange(int(config.n_cavi_iters)),
    )
    resp = resp_hist[-1]
    mass = mass_hist[-1]

    # 4. Velocity, damped presence, unused counter, activity gate G_t^(k), and eviction
    observed = active & (mass >= float(config.active_mass_threshold))
    obs_f = observed.astype(dtype)
    was_active = state.active_mask
    if Dc > 0:
        inst_vel = jnp.where((was_active & observed)[:, None], c_mean - prev_coord, jnp.zeros_like(c_mean))
        c_vel = jnp.where(
            (was_active & observed)[:, None],
            (1.0 - float(config.vel_ema)) * state.coord_vel + float(config.vel_ema) * inst_vel,
            jnp.where(observed[:, None], jnp.zeros_like(state.coord_vel), state.coord_vel * 0.8),
        )
        speed = jnp.sqrt(jnp.sum(c_vel * c_vel, axis=-1) + 1e-8)
    else:
        c_vel = state.coord_vel
        speed = jnp.zeros((K,), dtype=dtype)

    zeta = float(config.presence_ema)
    pres_new = jnp.where(active, (1.0 - zeta) * pres + zeta * obs_f, 0.0)
    unused_new = jnp.where(active, jnp.where(observed, 0.0, unused + 1.0), 0.0)

    # Evict slots that have vanished beyond presence/unused thresholds
    still_active = (
        active
        & (pres_new >= float(config.evict_presence_threshold))
        & (unused_new <= float(config.max_unused_steps))
    )
    # Activity gate combines presence and normalized salience/motion evidence
    mass_gate = mass / (mass + float(config.active_mass_threshold))
    act_gate = jnp.where(still_active, pres_new * jnp.clip(mass_gate + 0.5 * speed, 0.0, 1.0), 0.0)

    new_state = ObjectSlotState(
        active_mask=still_active,
        coord_mean=jnp.where(still_active[:, None], c_mean, 0.0),
        coord_var=jnp.where(still_active[:, None], c_var, float(config.init_coord_var)),
        coord_vel=jnp.where(still_active[:, None], c_vel, 0.0),
        feat_mean=jnp.where(still_active[:, None], f_mean, 0.0),
        feat_var=jnp.where(still_active[:, None], f_var, float(config.init_feat_var)),
        presence=jnp.where(still_active, pres_new, 0.0),
        activity_gate=act_gate,
        unused_steps=jnp.where(still_active, unused_new, 0.0),
        slot_mass=jnp.where(still_active, mass, 0.0),
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )
    return new_state, resp, n_spawned


# --------------------------------------------------------------------------- #
# 3. Identity Type Mixture (iMM) & APC Local Reference Frames
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ObjectIdentityConfig:
    """Static, hashable configuration for nonparametric object-type clustering (`iMM`)."""
    max_types: int = 16
    init_var: float = 0.25
    min_var: float = 0.02
    spawn_ll_threshold: float = -2.5
    min_activity_gate: float = 0.2
    forgetting: float = 0.99

    def __post_init__(self):
        if self.max_types < 2:
            raise ValueError(f"max_types must be >= 2, got {self.max_types}")
        if not (0.0 < self.forgetting <= 1.0):
            raise ValueError(f"forgetting must be in (0, 1], got {self.forgetting!r}")


class ObjectIdentityState(eqx.Module):
    """Static-cap object-type mixture (`iMM`) clustering slot appearances decoupled from slot index."""
    active_mask: Array   # (V,) bool
    type_mean: Array     # (V, D_feat)
    type_var: Array      # (V, D_feat)
    type_counts: Array   # (V,)


def auto_object_identity_config(
    feat_dim: int,
    *,
    max_types: int = 16,
    init_var: float = 0.25,
    z_sigma: float = 2.15,
) -> ObjectIdentityConfig:
    """Analytically derive `ObjectIdentityConfig` (`iMM`) with exact Gaussian tail spawn threshold."""
    _ = int(feat_dim)
    v = max(float(init_var), 1e-6)
    spawn_th = float(-0.5 * (math.log(2.0 * math.pi * v) + float(z_sigma) ** 2))
    return ObjectIdentityConfig(
        max_types=max(2, int(max_types)),
        init_var=v,
        spawn_ll_threshold=spawn_th,
    )


def init_object_identities(
    feat_dim: int,
    config: ObjectIdentityConfig = ObjectIdentityConfig(),
    *,
    dtype=jnp.float32,
) -> ObjectIdentityState:
    """Initialise an empty static-capacity `ObjectIdentityState` (`active_mask` all False)."""
    V = int(config.max_types)
    Df = int(feat_dim)
    return ObjectIdentityState(
        active_mask=jnp.zeros((V,), dtype=jnp.bool_),
        type_mean=jnp.zeros((V, Df), dtype=dtype),
        type_var=jnp.full((V, Df), float(config.init_var), dtype=dtype),
        type_counts=jnp.zeros((V,), dtype=dtype),
    )


def infer_and_update_object_identities(
    id_state: ObjectIdentityState,
    slot_state: ObjectSlotState,
    config: ObjectIdentityConfig = ObjectIdentityConfig(),
) -> Tuple[ObjectIdentityState, Array]:
    r"""Cluster active slots' appearance vectors into $V \le V_{\max}$ discrete object types (`iMM`).

    Processes each slot sequentially inside a compact `lax.scan` over $K_{\max}$ so
    multiple novel object types appearing on the same frame each spawn their own
    distinct type cluster cleanly.

    Returns:
        `(new_id_state, type_probs)` where `type_probs` has shape `(K_max, V_max)`
        (rows are soft type distributions for active slots and zero for inactive slots).
    """
    dtype = id_state.type_mean.dtype
    V, Df = id_state.type_mean.shape
    K = slot_state.active_mask.shape[0]
    gamma = float(config.forgetting)

    def _slot_step(st: ObjectIdentityState, k_idx: Array):
        is_act = slot_state.active_mask[k_idx]
        gate = slot_state.activity_gate[k_idx]
        x = slot_state.feat_mean[k_idx]  # (Df,)

        v_safe = jnp.maximum(st.type_var, float(config.min_var))
        diff = x[None, :] - st.type_mean  # (V, Df)
        ll_tot = -0.5 * jnp.sum(jnp.log(2.0 * math.pi * v_safe) + (diff * diff) / v_safe, axis=-1)
        ll_per_dim = ll_tot / float(Df)

        has_any = jnp.any(st.active_mask)
        masked_ll = jnp.where(st.active_mask, ll_per_dim, -1e9)
        max_ll = jnp.where(has_any, jnp.max(masked_ll), jnp.asarray(-1e9, dtype=dtype))

        can_spawn = is_act & (gate >= float(config.min_activity_gate)) & jnp.any(~st.active_mask)
        do_spawn = can_spawn & ((~has_any) | (max_ll < float(config.spawn_ll_threshold)))
        new_v = jnp.argmin(st.active_mask).astype(jnp.int32)

        act2 = jnp.where(do_spawn, st.active_mask.at[new_v].set(True), st.active_mask)
        mean2 = jnp.where(do_spawn, st.type_mean.at[new_v].set(x), st.type_mean)
        var2 = jnp.where(do_spawn, st.type_var.at[new_v].set(float(config.init_var)), st.type_var)
        cnt2 = jnp.where(do_spawn, st.type_counts.at[new_v].set(1.0), st.type_counts)

        # Compute soft type assignment q(type | slot k)
        v_safe2 = jnp.maximum(var2, float(config.min_var))
        diff2 = x[None, :] - mean2
        ll2 = -0.5 * jnp.sum(jnp.log(2.0 * math.pi * v_safe2) + (diff2 * diff2) / v_safe2, axis=-1)
        logits = jnp.where(act2, ll2, -1e9)
        t_prob = jnp.where(is_act & jnp.any(act2), jax.nn.softmax(logits), jnp.zeros((V,), dtype=dtype))

        # Activity-gated online conjugate update (AXIOM G_t masking)
        w = jnp.where(do_spawn, jnp.zeros((V,), dtype=dtype), t_prob * gate)
        eff_g = 1.0 - (1.0 - gamma) * w
        cnt_prev = eff_g * cnt2
        cnt_new = cnt_prev + w
        lr = w / jnp.maximum(cnt_new, 1.0)
        mean_new = mean2 + lr[:, None] * (x[None, :] - mean2)
        sq_err = (x[None, :] - mean_new) ** 2
        var_new = jnp.maximum((1.0 - lr[:, None]) * var2 + lr[:, None] * sq_err, float(config.min_var))

        st_out = ObjectIdentityState(
            active_mask=act2,
            type_mean=mean_new,
            type_var=var_new,
            type_counts=cnt_new,
        )
        return st_out, t_prob

    final_id, type_probs = jax.lax.scan(_slot_step, id_state, jnp.arange(K, dtype=jnp.int32))
    return final_id, type_probs


class SlotLocalRelations(NamedTuple):
    """APC-style slot-local relative coordinates, interacting partner types & scene summary."""
    rel_disp: Array            # (K, D_coord) relative displacement to nearest active neighbor
    min_dist: Array            # (K,) Euclidean distance to nearest active neighbor
    interacting_prob: Array    # (K,) soft proximity interaction indicator in [0, 1]
    partner_type_probs: Array  # (K, V + 1) soft interacting partner type (+ last bin = "none")
    scene_summary: Array       # (D_feat,) permutation-invariant salience-weighted summary


def extract_slot_local_relations(
    slot_state: ObjectSlotState,
    type_probs: Array,
    *,
    interaction_radius: float = 0.35,
    interaction_temp: float = 0.08,
) -> SlotLocalRelations:
    """Compute canonical slot-local relative displacements (APC reference frames),
    soft interacting partner type distributions, and a permutation-invariant scene summary."""
    dtype = slot_state.feat_mean.dtype
    K, Dc = slot_state.coord_mean.shape
    V = type_probs.shape[1]
    act = slot_state.active_mask

    if Dc > 0:
        disp = slot_state.coord_mean[None, :, :] - slot_state.coord_mean[:, None, :]  # (K, K, Dc): p_j - p_i
        dist = jnp.sqrt(jnp.sum(disp * disp, axis=-1) + 1e-8)                          # (K, K)
        other_mask = act[None, :] & (~jnp.eye(K, dtype=jnp.bool_))
        masked_dist = jnp.where(other_mask, dist, 1e9)
        nearest_j = jnp.argmin(masked_dist, axis=-1)                                   # (K,)
        min_d = masked_dist[jnp.arange(K), nearest_j]
        has_other = act & jnp.any(other_mask, axis=-1)
        rel_disp = jnp.where(has_other[:, None], disp[jnp.arange(K), nearest_j], jnp.zeros((K, Dc), dtype=dtype))
        int_prob = jnp.where(
            has_other,
            jax.nn.sigmoid((float(interaction_radius) - min_d) / max(float(interaction_temp), 1e-4)),
            jnp.zeros((K,), dtype=dtype),
        )
        nearest_t = type_probs[nearest_j]                                              # (K, V)
    else:
        rel_disp = jnp.zeros((K, 0), dtype=dtype)
        min_d = jnp.full((K,), 1e9, dtype=dtype)
        int_prob = jnp.zeros((K,), dtype=dtype)
        nearest_t = jnp.zeros((K, V), dtype=dtype)

    partner_type_probs = jnp.concatenate(
        [int_prob[:, None] * nearest_t, (1.0 - int_prob)[:, None]],
        axis=-1,
    )  # (K, V + 1)

    # Salience-weighted permutation-invariant summary for downstream dense/traced networks
    weights = jnp.where(act, slot_state.activity_gate, 0.0)
    w_sum = jnp.sum(weights)
    w_norm = jnp.where(w_sum > 1e-6, weights / jnp.maximum(w_sum, 1e-6), jnp.zeros((K,), dtype=dtype))
    scene_summary = jnp.matmul(w_norm, slot_state.feat_mean, precision=_HI)

    return SlotLocalRelations(
        rel_disp=rel_disp,
        min_dist=min_d,
        interacting_prob=int_prob,
        partner_type_probs=partner_type_probs,
        scene_summary=scene_summary,
    )


# --------------------------------------------------------------------------- #
# 4. Relational Rule Learning & Active Reasoning (BMR) Over Discovered Types
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RelationalRuleConfig:
    """Static, hashable configuration for relational Dirichlet rule tracking over `(type_i, partner_j)`."""
    max_types: int = 16
    num_outcomes: int = 3
    prior_alpha: float = 0.5
    forgetting: float = 0.99

    def __post_init__(self):
        if self.max_types < 2 or self.num_outcomes < 2:
            raise ValueError("max_types and num_outcomes must be >= 2")
        if self.prior_alpha <= 0.0 or not (0.0 < self.forgetting <= 1.0):
            raise ValueError("prior_alpha must be > 0 and forgetting in (0, 1]")


class RelationalRuleState(eqx.Module):
    """Conjugate Dirichlet counts over learned `(self_type, partner_type_or_none) -> outcome` relations."""
    counts: Array  # (V * (V + 1), K_out) flattened interaction contexts


def init_relational_rules(
    config: RelationalRuleConfig = RelationalRuleConfig(),
    *,
    init_counts: Optional[Array] = None,
    dtype=jnp.float32,
) -> RelationalRuleState:
    """Initialise relational Dirichlet counts over `(V * (V + 1), num_outcomes)`.

    Pass `init_counts=bar_prior` (the BMA parent prior $\\bar{a} = \\mathbb{E}[a_m]$)
    when pairing directly with closed-form `evaluate_relational_bmr` (Friston et al., 2025, Eq. 8).
    """
    V = int(config.max_types)
    expected_shape = (V * (V + 1), int(config.num_outcomes))
    if init_counts is not None:
        c = jnp.asarray(init_counts, dtype=dtype)
        if c.shape != expected_shape:
            raise ValueError(f"init_counts shape {c.shape} != expected {expected_shape}")
        return RelationalRuleState(counts=c)
    return RelationalRuleState(
        counts=jnp.full(expected_shape, float(config.prior_alpha), dtype=dtype)
    )


def relational_context_weights(
    type_probs: Array,
    partner_type_probs: Array,
    slot_weights: Array,
) -> Array:
    """Aggregate active slots' `(self_type, partner_type)` soft outer products into a `(V*(V+1),)` context belief."""
    # type_probs: (K, V), partner_type_probs: (K, V+1), slot_weights: (K,)
    K, V = type_probs.shape
    Vp1 = partner_type_probs.shape[1]
    joint = jnp.einsum("k,kv,kp->vp", slot_weights, type_probs, partner_type_probs, precision=_HI)
    flat = jnp.reshape(joint, (V * Vp1,))
    total = jnp.sum(flat)
    return jnp.where(total > 1e-6, flat / jnp.maximum(total, 1e-6), flat)


def update_relational_rules(
    rel_state: RelationalRuleState,
    type_probs: Array,
    relations: SlotLocalRelations,
    slot_state: ObjectSlotState,
    outcome_probs: Array,
    config: RelationalRuleConfig = RelationalRuleConfig(),
) -> RelationalRuleState:
    """Online $B = 1$ conjugate update of `(self_type, partner_type) -> outcome` Dirichlet counts."""
    dtype = rel_state.counts.dtype
    slot_w = jnp.where(slot_state.active_mask, slot_state.activity_gate, 0.0)
    ctx_w = relational_context_weights(type_probs, relations.partner_type_probs, slot_w)
    op = jnp.reshape(jnp.asarray(outcome_probs, dtype=dtype), (int(config.num_outcomes),))

    gamma = float(config.forgetting)
    eff_g = 1.0 - (1.0 - gamma) * ctx_w[:, None]
    new_counts = eff_g * rel_state.counts + (1.0 - eff_g) * float(config.prior_alpha) + jnp.outer(ctx_w, op)
    return RelationalRuleState(counts=new_counts)


def evaluate_relational_bmr(
    rel_state: RelationalRuleState,
    reduced_priors: Array,
    *,
    full_prior: Optional[Array] = None,
    query_context_weights: Optional[Array] = None,
) -> Tuple[DirichletBMRResult, Array]:
    """Run Phase 1's exact closed-form Dirichlet BMR & Model EIG directly over learned object relations.

    Args:
        rel_state: Current `RelationalRuleState`.
        reduced_priors: `(M, V*(V+1), K_out)` candidate relational rule priors.
        full_prior: Optional `(V*(V+1), K_out)` parent prior (defaults to BMA prior).
        query_context_weights: Optional `(V*(V+1),)` hypothetical interaction context
            whose Expected Information Gain over Models is evaluated.

    Returns:
        `(bmr_result, model_ig)` where `model_ig` is `0.0` if `query_context_weights is None`.
    """
    bmr = dirichlet_bmr_posterior(rel_state.counts, reduced_priors, full_prior=full_prior)
    if query_context_weights is None:
        mig = jnp.asarray(0.0, dtype=rel_state.counts.dtype)
    else:
        mig = dirichlet_model_ig(
            rel_state.counts,
            reduced_priors,
            full_prior=full_prior,
            context_weights=query_context_weights,
        )
    return bmr, mig
