r"""graph/allocentric_and_mpc.py

Multi-View Product-of-Experts (PoE) Allocentric Identity, Occlusion-Completing
Local Part-Prototype Priors, Entity-Relational Dynamic Priors & Affordances,
Core-Knowledge Structural Particle Ensembles ($n=4$), and Active Meta-
Representational Predictive Coding (`Active MPC`) for `pc-nox`.

All modules are orthogonal, static-shape Equinox PyTrees (`jax.jit` / `jax.vmap`
safe) that compose cleanly with `ObjectSlotState`, `ObjectIdentityState`,
`RelationalRuleState`, `TpchConvNode`, `PrecisionHead`, and `GraphModel`:

1. **Multi-View PoE Allocentric Accumulator & Multi-View Sub-Prototypes**
   (de Tinguy et al., 2023, 2026):
   Fuses sequential `(view_feat, relative_pose)` pairs via exact online Gaussian
   Product-of-Experts into a viewpoint-invariant object/room belief, with
   surprise-triggered boundary resets and non-destructive multi-view attachment.
2. **Occlusion-Completing Local Part-Prototype EMA Priors** (V-HMN, Wang et al., 2026):
   Compact unsupervised EMA bank of spatial patch prototypes retrieved via
   unit-variance $\sqrt{C}$ cosine Hopfield attention to complete occluded
   object parts *before* `ObjectSlotState` binding.
3. **Entity-Relational Dynamic Priors, Parallel Self-Affordances & Virtual Tool
   Binding** (Priorelli & Stoianov, 2024, 2025; Friston et al., 2018):
   Computes moving-object-tracking priors $\eta_{\text{self}} = W[\mu_{\text{self}};
   \mu_{\text{slot}}; v_{\text{slot}}] + b$, maintains parallel counterfactual
   self-interaction states per slot + virtual tool attachment, and builds
   alias-free type–token keys.
4. **Core-Knowledge Animate/Inanimate Sparsity & $n$-Particle Structural Posterior**
   (Da Costa, Friston et al., 2025):
   Masks inanimate interactions by spatial contact proximity and runs a `jax.vmap`
   ensemble of $n$ competing `RelationalRuleState` hypotheses, exporting exact
   cross-particle `model_ig` (Jensen–Shannon predictive disagreement) for
   disambiguating causal interventions.
5. **Active Meta-Representational Predictive Coding (`Active MPC`)**
   (Ororbia, Friston & Rao, 2025):
   Multi-resolution foveal/parafoveal/peripheral glimpse extraction, decoder-free
   sparse cross-stream `GraphModelConfig` builder, $B=1$ NWTA competition with
   duty-cycle homeostasis, and EFE-driven active gaze selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, NamedTuple, Optional, Sequence, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from .config import GraphModelConfig, NodeSpec
from .object_slots import (
    ObjectSlotState,
    RelationalRuleConfig,
    RelationalRuleState,
    SlotLocalRelations,
    init_relational_rules,
    relational_context_weights,
    update_relational_rules,
)

_EPS = 1e-6


# --------------------------------------------------------------------------- #
# 1. Multi-View Precision-Weighted PoE Allocentric Integrator & Sub-Prototypes
#    (de Tinguy et al., 2023, 2026)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class AllocentricPoEConfig:
    """Static configuration for online conjugate Gaussian PoE view accumulation."""
    prior_precision: float = 0.5
    obs_precision_default: float = 2.0
    forgetting: float = 1.0           # <1.0 tracks slow drift within a scene/object
    boundary_surprise_tol: float = 6.0  # Mahalanobis squared surprise triggering reset

    def __post_init__(self):
        if self.prior_precision <= 0.0 or self.obs_precision_default <= 0.0:
            raise ValueError("precisions must be > 0")
        if not (0.0 < self.forgetting <= 1.0):
            raise ValueError("forgetting must be in (0, 1]")


class AllocentricPoEState(eqx.Module):
    """Exact online diagonal Gaussian Product-of-Experts belief over `(view, pose)`."""
    precision_sum: Array      # (D_z,) Lambda_t = Lambda_0 + sum_k Pi_k
    nat_mean_sum: Array       # (D_z,) eta_t = Lambda_0 mu_0 + sum_k Pi_k z_k
    view_proj: Array          # (D_z, D_feat + D_pose) linear canonical frame encoder
    n_views: Array            # () int32


class PoEUpdateResult(NamedTuple):
    """Output of `update_allocentric_poe`."""
    mean: Array               # (D_z,) viewpoint-invariant allocentric belief
    variance: Array           # (D_z,) posterior diagonal variance 1 / Lambda_t
    surprise: Array           # () mean-per-dim Mahalanobis surprise vs prior belief
    boundary_reset: Array     # () bool whether surprise triggered a place/object boundary reset


def init_allocentric_poe(
    feat_dim: int,
    pose_dim: int,
    latent_dim: int,
    config: AllocentricPoEConfig = AllocentricPoEConfig(),
    *,
    key: PRNGKeyArray,
) -> AllocentricPoEState:
    """Initialise an `AllocentricPoEState` with a fixed orthogonal-ish view-pose encoder."""
    dz = int(latent_dim)
    din = int(feat_dim) + int(pose_dim)
    proj = jr.normal(key, (dz, din), dtype=jnp.float32) / math.sqrt(float(max(din, 1)))
    return AllocentricPoEState(
        precision_sum=jnp.full((dz,), config.prior_precision, dtype=jnp.float32),
        nat_mean_sum=jnp.zeros((dz,), dtype=jnp.float32),
        view_proj=proj,
        n_views=jnp.asarray(0, dtype=jnp.int32),
    )


def update_allocentric_poe(
    state: AllocentricPoEState,
    view_feat: Array,
    relative_pose: Array,
    config: AllocentricPoEConfig = AllocentricPoEConfig(),
    *,
    obs_precision: Optional[Array] = None,
    auto_reset_on_boundary: bool = False,
) -> Tuple[AllocentricPoEState, PoEUpdateResult]:
    r"""Fuse a new egocentric `(view_feat, relative_pose)` into the allocentric
    Product-of-Experts Gaussian posterior (de Tinguy et al., 2023 Eq. 3):

    $$\Lambda_t = \gamma \Lambda_{t-1} + (1 - \gamma)\Lambda_0 + \Pi_t, \qquad
      \mu_t = \Lambda_t^{-1}\!\big(\gamma \eta_{t-1} + \Pi_t \hat{z}_t\big)$$
    """
    vf = jnp.reshape(jnp.asarray(view_feat, dtype=jnp.float32), (-1,))
    rp = jnp.reshape(jnp.asarray(relative_pose, dtype=jnp.float32), (-1,))
    z_obs = jnp.tanh(state.view_proj @ jnp.concatenate([vf, rp], axis=0))
    pi_obs = (
        jnp.full_like(z_obs, config.obs_precision_default)
        if obs_precision is None
        else jnp.broadcast_to(jnp.asarray(obs_precision, dtype=jnp.float32), z_obs.shape)
    )

    prev_mean = state.nat_mean_sum / jnp.maximum(state.precision_sum, _EPS)
    prev_var = 1.0 / jnp.maximum(state.precision_sum, _EPS)
    pred_var = prev_var + 1.0 / jnp.maximum(pi_obs, _EPS)
    surprise = jnp.where(
        state.n_views > 0,
        jnp.mean(((z_obs - prev_mean) ** 2) / pred_var),
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    do_reset = jnp.asarray(auto_reset_on_boundary, dtype=jnp.bool_) & (state.n_views >= 2) & (
        surprise > config.boundary_surprise_tol
    )

    base_p = jnp.full_like(state.precision_sum, config.prior_precision)
    g = jnp.asarray(config.forgetting, dtype=jnp.float32)
    p_prior = jnp.where(do_reset, base_p, g * state.precision_sum + (1.0 - g) * base_p)
    eta_prior = jnp.where(do_reset, jnp.zeros_like(state.nat_mean_sum), g * state.nat_mean_sum)

    p_next = p_prior + pi_obs
    eta_next = eta_prior + pi_obs * z_obs
    mean_next = eta_next / jnp.maximum(p_next, _EPS)
    var_next = 1.0 / jnp.maximum(p_next, _EPS)

    next_st = AllocentricPoEState(
        precision_sum=p_next,
        nat_mean_sum=eta_next,
        view_proj=state.view_proj,
        n_views=jnp.where(do_reset, jnp.asarray(1, dtype=jnp.int32), state.n_views + jnp.asarray(1, dtype=jnp.int32)),
    )
    return next_st, PoEUpdateResult(
        mean=mean_next, variance=var_next, surprise=surprise, boundary_reset=do_reset,
    )


class MultiViewIdentityState(eqx.Module):
    """Non-destructive multi-view prototype bank storing up to `M_views` appearance
    views per object/place identity $v$ (AIMAPP Sec. 3.3)."""
    views: Array              # (V_max, M_views, D_feat)
    view_valid: Array         # (V_max, M_views) bool
    write_ptr: Array          # (V_max,) int32


def init_multiview_identities(max_types: int, max_views: int, feat_dim: int) -> MultiViewIdentityState:
    """Allocate an empty `MultiViewIdentityState`."""
    return MultiViewIdentityState(
        views=jnp.zeros((int(max_types), int(max_views), int(feat_dim)), dtype=jnp.float32),
        view_valid=jnp.zeros((int(max_types), int(max_views)), dtype=jnp.bool_),
        write_ptr=jnp.zeros((int(max_types),), dtype=jnp.int32),
    )


def attach_identity_view(
    state: MultiViewIdentityState,
    type_idx: Array,
    feat: Array,
    *,
    dedup_cosine: float = 0.92,
) -> Tuple[MultiViewIdentityState, Array]:
    """Attach a new appearance view to `type_idx` without overwriting existing views
    (if sufficiently distinct from stored views for that identity)."""
    v = jnp.asarray(type_idx, dtype=jnp.int32)
    f = jnp.reshape(jnp.asarray(feat, dtype=jnp.float32), (-1,))
    fn = f / jnp.maximum(jnp.linalg.norm(f), _EPS)
    existing = state.views[v]  # (M_views, D)
    en = existing / jnp.maximum(jnp.linalg.norm(existing, axis=-1, keepdims=True), _EPS)
    sims = jnp.where(state.view_valid[v], en @ fn, jnp.asarray(-1.0, dtype=jnp.float32))
    is_new_view = (~jnp.any(state.view_valid[v])) | (jnp.max(sims) < dedup_cosine)

    M = state.views.shape[1]
    slot = state.write_ptr[v] % M
    next_views = jnp.where(is_new_view, state.views.at[v, slot].set(f), state.views)
    next_valid = jnp.where(is_new_view, state.view_valid.at[v, slot].set(True), state.view_valid)
    next_ptr = jnp.where(is_new_view, state.write_ptr.at[v].add(1), state.write_ptr)
    return MultiViewIdentityState(views=next_views, view_valid=next_valid, write_ptr=next_ptr), is_new_view


def match_multiview_identity(state: MultiViewIdentityState, feat: Array) -> Tuple[Array, Array]:
    """Return `(best_type_idx, max_sim_per_type)` by taking the max cosine similarity
    across all stored views of each identity type."""
    f = jnp.reshape(jnp.asarray(feat, dtype=jnp.float32), (-1,))
    fn = f / jnp.maximum(jnp.linalg.norm(f), _EPS)
    vn = state.views / jnp.maximum(jnp.linalg.norm(state.views, axis=-1, keepdims=True), _EPS)
    sims = jnp.einsum("vmd,d->vm", vn, fn)
    sims = jnp.where(state.view_valid, sims, jnp.asarray(-1e9, dtype=jnp.float32))
    per_type = jnp.max(sims, axis=-1)
    return jnp.argmax(per_type).astype(jnp.int32), per_type


# --------------------------------------------------------------------------- #
# 2. Occlusion-Completing Local Part-Prototype EMA Priors (V-HMN, Wang et al. 2026)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LocalPartMemoryConfig:
    """Static configuration for compact unsupervised spatial part-prototype priors."""
    num_prototypes: int = 32
    ema_blend: float = 0.15
    novelty_cosine: float = 0.80      # below this -> allocate new prototype if capacity available
    prior_precision: float = 0.25     # soft PC refinement gain beta ~ 0.2 (V-HMN Eq. 4)
    beta_scale: float = 1.0           # multiplier on unit-variance sqrt(C) Hopfield temperature

    def __post_init__(self):
        if self.num_prototypes < 2 or not (0.0 < self.ema_blend <= 1.0):
            raise ValueError("num_prototypes >= 2 and ema_blend in (0, 1] required")


class LocalPartMemoryState(eqx.Module):
    """Compact unsupervised EMA bank of spatial local part prototypes `(K, C)`."""
    prototypes: Array          # (K, C)
    valid: Array               # (K,) bool
    usage: Array               # (K,)
    steps: Array               # () int32


def init_local_part_memory(channels: int, config: LocalPartMemoryConfig = LocalPartMemoryConfig()) -> LocalPartMemoryState:
    """Allocate an empty `LocalPartMemoryState` for a `(C, H, W)` conv node."""
    K = config.num_prototypes
    return LocalPartMemoryState(
        prototypes=jnp.zeros((K, int(channels)), dtype=jnp.float32),
        valid=jnp.zeros((K,), dtype=jnp.bool_),
        usage=jnp.zeros((K,), dtype=jnp.float32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def complete_spatial_map_with_part_priors(
    state: LocalPartMemoryState,
    feature_map: Array,
    config: LocalPartMemoryConfig = LocalPartMemoryConfig(),
) -> Tuple[Array, Array]:
    r"""Retrieve local part prototypes per spatial location using unit-variance
    $\sqrt{C}$ cosine Hopfield attention (V-HMN App. A.2), returning
    `(completed_map, prior_precision)` ready for `GraphModel` `external_priors`."""
    fm = jnp.asarray(feature_map, dtype=jnp.float32)  # (C, H, W)
    C, H, W = fm.shape
    tokens = jnp.reshape(jnp.transpose(fm, (1, 2, 0)), (H * W, C))  # (N, C)
    tn = tokens / jnp.maximum(jnp.linalg.norm(tokens, axis=-1, keepdims=True), _EPS)
    pn = state.prototypes / jnp.maximum(jnp.linalg.norm(state.prototypes, axis=-1, keepdims=True), _EPS)

    beta = config.beta_scale * math.sqrt(float(max(C, 1)))
    logits = beta * (tn @ pn.T)  # (N, K)
    logits = jnp.where(state.valid[None, :], logits, jnp.asarray(-1e9, dtype=jnp.float32))
    attn = jax.nn.softmax(logits, axis=-1)
    retrieved = attn @ state.prototypes  # (N, C)
    has_any = jnp.any(state.valid)
    completed = jnp.where(has_any, retrieved, tokens)
    completed_map = jnp.transpose(jnp.reshape(completed, (H, W, C)), (2, 0, 1))
    eff_prec = jnp.where(has_any, jnp.asarray(config.prior_precision, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32))
    return completed_map, eff_prec


def update_local_part_memory(
    state: LocalPartMemoryState,
    feature_map: Array,
    config: LocalPartMemoryConfig = LocalPartMemoryConfig(),
) -> LocalPartMemoryState:
    """Update the compact EMA part-prototype bank online from the most salient
    spatial token in `feature_map: (C, H, W)` (unsupervised DP-novelty allocation)."""
    fm = jnp.asarray(feature_map, dtype=jnp.float32)
    C, H, W = fm.shape
    tokens = jnp.reshape(jnp.transpose(fm, (1, 2, 0)), (H * W, C))
    norms = jnp.linalg.norm(tokens, axis=-1)
    # Pick highest-energy spatial patch token for clean 1-step online update
    best_tok = tokens[jnp.argmax(norms)]
    bn = best_tok / jnp.maximum(jnp.linalg.norm(best_tok), _EPS)
    pn = state.prototypes / jnp.maximum(jnp.linalg.norm(state.prototypes, axis=-1, keepdims=True), _EPS)
    sims = jnp.where(state.valid, pn @ bn, jnp.asarray(-1.0, dtype=jnp.float32))
    best_k = jnp.argmax(sims).astype(jnp.int32)
    max_sim = sims[best_k]

    has_empty = jnp.any(~state.valid)
    empty_k = jnp.argmax(~state.valid).astype(jnp.int32)
    alloc_new = (~jnp.any(state.valid)) | ((max_sim < config.novelty_cosine) & has_empty)
    target_k = jnp.where(alloc_new, empty_k, best_k)

    blended = (1.0 - config.ema_blend) * state.prototypes[target_k] + config.ema_blend * best_tok
    new_proto = jnp.where(alloc_new, best_tok, blended)
    return LocalPartMemoryState(
        prototypes=state.prototypes.at[target_k].set(new_proto),
        valid=state.valid.at[target_k].set(True),
        usage=state.usage.at[target_k].add(1.0),
        steps=state.steps + jnp.asarray(1, dtype=jnp.int32),
    )


# --------------------------------------------------------------------------- #
# 3. Entity-Relational Dynamic Priors, Parallel Affordances & Type-Token Keys
#    (Priorelli & Stoianov, 2024, 2025; Friston et al., 2018)
# --------------------------------------------------------------------------- #

def relational_dynamic_prior(
    self_state: Array,
    slots: ObjectSlotState,
    target_slot_idx: Array,
    *,
    offset: Optional[Array] = None,
    lead_steps: float = 1.0,
    prior_precision: float = 1.5,
) -> Tuple[Array, Array]:
    r"""Entity-relational dynamic intention prior (Priorelli & Stoianov, 2024 Eq. 11):
    computes a moving-object-tracking target $\eta_{\text{self}} = p_{\text{slot}}
    + \Delta t\, v_{\text{slot}} + b_{\text{offset}}$ for `external_priors` so
    continuous settling tracks moving objects between discrete replans."""
    idx = jnp.asarray(target_slot_idx, dtype=jnp.int32)
    target_pos = slots.coord_mean[idx] + float(lead_steps) * slots.coord_vel[idx]
    if offset is not None:
        target_pos = target_pos + jnp.asarray(offset, dtype=target_pos.dtype)
    # If self_state has higher dimension than coord_dim, embed target_pos in leading coords
    s = jnp.reshape(jnp.asarray(self_state, dtype=jnp.float32), (-1,))
    dc = target_pos.shape[0]
    target_full = s.at[:dc].set(target_pos) if s.shape[0] > dc else target_pos[: s.shape[0]]
    prec = jnp.where(slots.active_mask[idx], jnp.asarray(prior_precision, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32))
    return jnp.reshape(target_full, self_state.shape), prec


class AffordanceSlotState(eqx.Module):
    """Parallel self-affordance configurations per object slot + virtual tool-limb
    composition (Priorelli & Stoianov, 2025 Sec. 3.3)."""
    affordance_configs: Array      # (K_max, D_self) counterfactual self-config per object
    attached_tool_slot: Array      # () int32 (-1 if no grasped tool, else slot index)
    tool_tip_offset: Array         # (D_coord,) virtual kinematic extension vector


def init_affordance_slots(max_slots: int, self_dim: int, coord_dim: int = 2) -> AffordanceSlotState:
    """Initialise parallel self-affordance states with no tool attached."""
    return AffordanceSlotState(
        affordance_configs=jnp.zeros((int(max_slots), int(self_dim)), dtype=jnp.float32),
        attached_tool_slot=jnp.asarray(-1, dtype=jnp.int32),
        tool_tip_offset=jnp.zeros((int(coord_dim),), dtype=jnp.float32),
    )


def update_affordance_slots(
    state: AffordanceSlotState,
    self_state: Array,
    slots: ObjectSlotState,
    *,
    relax_rate: float = 0.4,
    attach_slot: Optional[Array] = None,
    tool_offset: Optional[Array] = None,
) -> AffordanceSlotState:
    """Continuously relax every active slot's parallel self-affordance state toward
    reaching/interacting with that slot (accounting for any attached virtual tool offset)."""
    s = jnp.reshape(jnp.asarray(self_state, dtype=jnp.float32), (-1,))
    K, dc = slots.coord_mean.shape
    tool_slot = state.attached_tool_slot if attach_slot is None else jnp.asarray(attach_slot, dtype=jnp.int32)
    tip_off = state.tool_tip_offset if tool_offset is None else jnp.reshape(jnp.asarray(tool_offset, dtype=jnp.float32), (dc,))
    has_tool = tool_slot >= 0
    eff_off = jnp.where(has_tool, tip_off, jnp.zeros((dc,), dtype=jnp.float32))

    # Target self-coord for each slot = slot_pos + slot_vel - virtual_tool_offset
    targets_coord = slots.coord_mean + slots.coord_vel - eff_off[None, :]  # (K, dc)
    base_full = jnp.broadcast_to(s[None, :], (K, s.shape[0]))
    targets_full = base_full.at[:, :dc].set(targets_coord) if s.shape[0] >= dc else targets_coord[:, : s.shape[0]]

    updated = (1.0 - relax_rate) * state.affordance_configs + relax_rate * targets_full
    updated = jnp.where(slots.active_mask[:, None], updated, base_full)
    return AffordanceSlotState(
        affordance_configs=updated,
        attached_tool_slot=tool_slot,
        tool_tip_offset=tip_off,
    )


def build_type_token_keys(
    slots: ObjectSlotState,
    type_probs: Array,
) -> Array:
    """Explicit Type–Token binding (Friston et al., 2018 Sec. 6): concatenates
    slot identity *type* distribution with its unique *token* coordinate/velocity
    and slot-index phase so repeated identical objects never alias in Tier-3 PAM."""
    K = slots.active_mask.shape[0]
    token_id = jnp.linspace(-1.0, 1.0, K, dtype=jnp.float32)[:, None]
    parts = [jnp.asarray(type_probs, dtype=jnp.float32), token_id]
    if slots.coord_mean.shape[1] > 0:
        parts.extend([slots.coord_mean, slots.coord_vel])
    keys = jnp.concatenate(parts, axis=-1)
    return jnp.where(slots.active_mask[:, None], keys, 0.0)


# --------------------------------------------------------------------------- #
# 4. Core-Knowledge Animate/Inanimate Sparsity & Small-n Structural Particles
#    (Da Costa, Friston et al., 2025)
# --------------------------------------------------------------------------- #

def animate_inanimate_contact_mask(
    slots: ObjectSlotState,
    type_probs: Array,
    type_is_animate: Array,
    *,
    contact_radius: float = 0.35,
) -> Array:
    r"""Core-knowledge causal sparsity prior (Da Costa et al., 2025 Sec. 4.4):
    inanimate objects only interact via spatial contact ($\|p_i - p_j\| \le r$),
    whereas animate/agentic entities can interact at a distance. Returns a `(K, K)`
    interaction mask in `[0, 1]`."""
    K = slots.active_mask.shape[0]
    act = slots.active_mask.astype(jnp.float32)
    # Probability each slot is animate
    slot_anim = jnp.clip(jnp.asarray(type_probs, dtype=jnp.float32) @ jnp.asarray(type_is_animate, dtype=jnp.float32), 0.0, 1.0)
    either_anim = jnp.maximum(slot_anim[:, None], slot_anim[None, :])  # (K, K)

    if slots.coord_mean.shape[1] > 0:
        diff = slots.coord_mean[:, None, :] - slots.coord_mean[None, :, :]
        dist = jnp.sqrt(jnp.sum(diff ** 2, axis=-1) + _EPS)
        in_contact = (dist <= contact_radius).astype(jnp.float32)
    else:
        in_contact = jnp.ones((K, K), dtype=jnp.float32)

    raw_mask = jnp.maximum(in_contact, either_anim)
    off_diag = 1.0 - jnp.eye(K, dtype=jnp.float32)
    return raw_mask * off_diag * act[:, None] * act[None, :]


class StructuralParticleEnsemble(eqx.Module):
    """Small-$n$ ($n \\approx 4$) variational particle posterior $Q(m) = \\sum_i
    \\lambda_i \\delta_{m_i}$ over competing `RelationalRuleState` hypotheses
    (Da Costa et al., 2025 Sec. 3.4)."""
    particles: RelationalRuleState    # vmapped leading axis (N_particles, ...)
    contact_radii: Array              # (N_particles,) structural hypothesis parameter per particle
    log_weights: Array                # (N_particles,) variational log-evidence weights
    steps: Array                      # () int32


def init_structural_particle_ensemble(
    rule_config: RelationalRuleConfig,
    *,
    contact_radii: Sequence[float] = (0.20, 0.45, 0.90, 10.0),
) -> StructuralParticleEnsemble:
    """Initialise $n$ structural particles spanning local-contact to global causal hypotheses."""
    radii = jnp.asarray(contact_radii, dtype=jnp.float32)
    n = radii.shape[0]
    particles = jax.vmap(lambda _: init_relational_rules(rule_config))(jnp.arange(n))
    return StructuralParticleEnsemble(
        particles=particles,
        contact_radii=radii,
        log_weights=jnp.zeros((n,), dtype=jnp.float32),
        steps=jnp.asarray(0, dtype=jnp.int32),
    )


def _predict_particle_outcome(
    particle: RelationalRuleState,
    type_probs: Array,
    rels: SlotLocalRelations,
    slots: ObjectSlotState,
    contact_radius: Array,
) -> Array:
    """Predict outcome distribution `(K_out,)` under one structural particle's contact radius."""
    if slots.coord_mean.shape[1] > 0:
        in_rad = (rels.min_dist <= contact_radius).astype(jnp.float32)
    else:
        in_rad = jnp.ones((slots.active_mask.shape[0],), dtype=jnp.float32)
    w_slot = slots.active_mask.astype(jnp.float32) * slots.presence * in_rad
    ctx_w = relational_context_weights(type_probs, rels.partner_type_probs, w_slot)  # (V*(V+1),)
    probs_ck = particle.counts / jnp.maximum(jnp.sum(particle.counts, axis=-1, keepdims=True), _EPS)
    pred = ctx_w @ probs_ck
    total = jnp.sum(pred)
    uniform = jnp.ones_like(pred) / float(pred.shape[0])
    return jnp.where(total > _EPS, pred / jnp.maximum(total, _EPS), uniform)


def update_structural_particle_ensemble(
    ensemble: StructuralParticleEnsemble,
    type_probs: Array,
    rels: SlotLocalRelations,
    slots: ObjectSlotState,
    outcome_probs: Array,
    rule_config: RelationalRuleConfig,
    *,
    evidence_decay: float = 0.98,
) -> Tuple[StructuralParticleEnsemble, Array, Array]:
    """Score every structural particle by predictive log-evidence, update all
    particles in parallel via `jax.vmap`, and return `(next_ensemble,
    particle_weights, model_ig)` where `model_ig` is the exact Jensen–Shannon
    predictive disagreement across structural hypotheses."""
    o_obs = jnp.asarray(outcome_probs, dtype=jnp.float32)
    o_obs = o_obs / jnp.maximum(jnp.sum(o_obs), _EPS)

    # Predict outcomes under each particle BEFORE updating (honest prequential evidence!)
    preds = jax.vmap(_predict_particle_outcome, in_axes=(0, None, None, None, 0))(
        ensemble.particles, type_probs, rels, slots, ensemble.contact_radii,
    )  # (N, K_out)

    # Prequential log-likelihood per particle
    ll = jnp.sum(o_obs[None, :] * jnp.log(jnp.maximum(preds, _EPS)), axis=-1)
    log_w_next = float(evidence_decay) * ensemble.log_weights + ll
    log_w_next = log_w_next - jax.scipy.special.logsumexp(log_w_next)
    weights = jnp.exp(log_w_next)

    # Exact cross-particle Model IG = H[sum_i w_i p_i] - sum_i w_i H[p_i] >= 0
    mix_p = jnp.sum(weights[:, None] * preds, axis=0)
    H_mix = -jnp.sum(mix_p * jnp.log(jnp.maximum(mix_p, _EPS)))
    H_each = -jnp.sum(preds * jnp.log(jnp.maximum(preds, _EPS)), axis=-1)
    model_ig = jnp.maximum(H_mix - jnp.sum(weights * H_each), 0.0)

    # Update each particle's RelationalRuleState gated by its contact radius
    def _upd_one(p_state, rad):
        if slots.coord_mean.shape[1] > 0:
            eff_mask = slots.active_mask & (rels.min_dist <= rad)
        else:
            eff_mask = slots.active_mask
        eff_slots = eqx.tree_at(lambda s: s.active_mask, slots, eff_mask)
        return update_relational_rules(p_state, type_probs, rels, eff_slots, o_obs, rule_config)

    particles_next = jax.vmap(_upd_one)(ensemble.particles, ensemble.contact_radii)
    next_ens = StructuralParticleEnsemble(
        particles=particles_next,
        contact_radii=ensemble.contact_radii,
        log_weights=log_w_next,
        steps=ensemble.steps + jnp.asarray(1, dtype=jnp.int32),
    )
    return next_ens, weights, model_ig


# --------------------------------------------------------------------------- #
# 5. Active Meta-Representational Predictive Coding (`Active MPC`)
#    (Ororbia, Friston & Rao, 2025)
# --------------------------------------------------------------------------- #

def extract_multiscale_glimpse(
    image: Array,
    gaze_xy: Array,
    *,
    patch_size: int = 8,
    scales: Sequence[int] = (1, 2, 3),
) -> Tuple[Array, ...]:
    """Extract multi-resolution foveal / parafoveal / peripheral patches centered
    at normalised `gaze_xy in [-1, 1]^2` from `image: (C, H, W)`, each resized via
    bilinear resampling to `(C, patch_size, patch_size)` in pure JIT-safe JAX."""
    img = jnp.asarray(image, dtype=jnp.float32)
    C, H, W = img.shape
    gx, gy = jnp.clip(gaze_xy[0], -1.0, 1.0), jnp.clip(gaze_xy[1], -1.0, 1.0)
    cx = 0.5 * (gx + 1.0) * float(W - 1)
    cy = 0.5 * (gy + 1.0) * float(H - 1)
    P = int(patch_size)
    base = jnp.linspace(-0.5, 0.5, P, dtype=jnp.float32)

    views = []
    for sc in scales:
        span = float(P * int(sc) - 1)
        xs = jnp.clip(cx + base * span, 0.0, float(W - 1))
        ys = jnp.clip(cy + base * span, 0.0, float(H - 1))
        x0 = jnp.floor(xs).astype(jnp.int32)
        y0 = jnp.floor(ys).astype(jnp.int32)
        x1 = jnp.minimum(x0 + 1, W - 1)
        y1 = jnp.minimum(y0 + 1, H - 1)
        wx = (xs - x0)[None, None, :]  # (1, 1, P)
        wy = (ys - y0)[None, :, None]  # (1, P, 1)

        tl = img[:, y0[:, None], x0[None, :]]
        tr = img[:, y0[:, None], x1[None, :]]
        bl = img[:, y1[:, None], x0[None, :]]
        br = img[:, y1[:, None], x1[None, :]]
        patch = (1.0 - wy) * ((1.0 - wx) * tl + wx * tr) + wy * ((1.0 - wx) * bl + wx * br)
        views.append(patch)
    return tuple(views)


def apply_nwta_with_duty_cycle(
    z: Array,
    duty_ema: Array,
    *,
    n_winners: int,
    boost_strength: float = 1.0,
    ema_decay: float = 0.05,
) -> Tuple[Array, Array]:
    """Online $B=1$ anti-collapse $N$-Winners-Take-All competition with duty-cycle
    homeostasis (Ororbia, Friston & Rao, 2025; Ahmad & Scheinkman, 2019)."""
    zv = jnp.asarray(z, dtype=jnp.float32)
    d = zv.shape[-1]
    k = max(1, min(d, int(n_winners)))
    target_duty = float(k) / float(d)
    boost = jnp.exp(boost_strength * (target_duty - duty_ema))
    scored = jnp.abs(zv) * boost
    _, top_idx = jax.lax.top_k(scored, k)
    win_mask = jnp.zeros_like(scored).at[..., top_idx].set(1.0)
    z_sparse = zv * win_mask
    duty_next = (1.0 - ema_decay) * duty_ema + ema_decay * win_mask
    return z_sparse, duty_next


def make_active_mpc_config(
    patch_dim: int,
    latent_dim: int,
    *,
    num_streams: int = 3,
    gaze_dim: int = 2,
    prox_l1: float = 0.02,
    use_heteroscedastic_precision: bool = True,
) -> GraphModelConfig:
    """Build a decoder-free Active Meta-Representational PC (`Active MPC`)
    `GraphModelConfig` with `num_streams` multi-scale sensory streams predicting
    a shared gaze-conditioned temporal core + sparse cross-stream latent couplings
    and Pillar-1 heteroscedastic precision (Ororbia, Friston & Rao, 2025)."""
    n_s = max(2, int(num_streams))
    energy = "heteroscedastic_pc" if use_heteroscedastic_precision else "pc"
    specs = [
        NodeSpec("core", "tpch_control", int(latent_dim), alpha=0.5, prox_l1=prox_l1),
    ]
    for i in range(n_s):
        # Sparse neighbor cross-stream coupling: each stream connects to core + previous stream (coarse-to-fine chain)
        parents = ("core",) if i == 0 else ("core", f"stream_{i - 1}")
        prec_parents = ("core",) if use_heteroscedastic_precision else ()
        specs.append(
            NodeSpec(
                f"stream_{i}",
                "tpch_hidden",
                int(latent_dim),
                parents=parents,
                prox_l1=prox_l1,
                precision_parents=prec_parents,
                energy=energy,
            )
        )
        specs.append(
            NodeSpec(
                f"glimpse_{i}",
                "tpch_obs",
                int(patch_dim),
                parents=(f"stream_{i}",),
                clamped=True,
                precision_parents=(f"stream_{i}",) if use_heteroscedastic_precision else (),
                energy=energy,
            )
        )
    return GraphModelConfig(
        node_specs=tuple(specs),
        input_size=int(gaze_dim),
        td_act_fn="tanh",
        orthogonal_penalty=0.05,
        orthogonal_scope="rec",
        trace_mode="accumulate",
    )


def select_epistemic_glimpse_efe(
    candidate_gazes: Array,
    predicted_state_vars: Array,
    predicted_ambiguities: Array,
    *,
    pragmatic_risks: Optional[Array] = None,
    w_pragmatic: float = 1.0,
    w_state_ig: float = 1.0,
    w_ambiguity: float = 0.5,
    beta: float = 6.0,
) -> Tuple[Array, Array, Array]:
    """Select the next active saccade gaze coordinate from `candidate_gazes: (G, 2)`
    by minimizing Expected Free Energy (replacing MPC's random involuntary saccades
    with epistemic foraging!). Returns `(best_gaze, gaze_probs, efe_per_gaze)`."""
    vars_ = jnp.maximum(jnp.asarray(predicted_state_vars, dtype=jnp.float32), 1e-6)
    ambig = jnp.asarray(predicted_ambiguities, dtype=jnp.float32)
    # Epistemic state information gain proxy: 0.5 * log(1 + epistemic_var / exp_noise)
    state_ig = 0.5 * jnp.log1p(vars_ / jnp.maximum(jnp.exp(ambig / jnp.maximum(vars_.shape[-1] if vars_.ndim > 1 else 1.0, 1.0)), 1e-4))
    if state_ig.ndim > 1:
        state_ig = jnp.sum(state_ig, axis=-1)
    if ambig.ndim > 1:
        ambig = jnp.sum(ambig, axis=-1)
    risk = jnp.zeros_like(state_ig) if pragmatic_risks is None else jnp.asarray(pragmatic_risks, dtype=jnp.float32)
    efe = w_pragmatic * risk + w_ambiguity * ambig - w_state_ig * state_ig
    probs = jax.nn.softmax(-beta * efe)
    best_gaze = jnp.asarray(candidate_gazes, dtype=jnp.float32)[jnp.argmax(probs)]
    return best_gaze, probs, efe
