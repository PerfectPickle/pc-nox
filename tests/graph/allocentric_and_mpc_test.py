"""tests/graph/allocentric_and_mpc_test.py

Rigorous unit & empirical tests for Branch 5 features:
  1. Multi-view PoE Allocentric Accumulator & non-destructive Multi-View Identity sub-prototypes
     (de Tinguy et al., 2023, 2026).
  2. Occlusion-completing Local Part-Prototype EMA Priors (V-HMN, Wang et al., 2026).
  3. Entity-relational dynamic priors, parallel self-affordances + virtual tool extension,
     and explicit Type-Token keys (Priorelli & Stoianov, 2024, 2025; Friston et al., 2018).
  4. Core-knowledge animate/inanimate contact sparsity & small-n (n=4) structural particle
     ensemble with prequential evidence & cross-particle Model IG (Da Costa et al., 2025).
  5. Active Meta-Representational Predictive Coding (`Active MPC`, Ororbia, Friston & Rao, 2025):
     multi-resolution glimpse extraction, decoder-free GraphModel settling, NWTA duty-cycle
     anti-collapse, and EFE active gaze selection.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest

from pc_nox.models.graph import (
    AllocentricPoEConfig,
    GraphModel,
    LocalPartMemoryConfig,
    ObjectSlotConfig,
    RelationalRuleConfig,
    animate_inanimate_contact_mask,
    apply_nwta_with_duty_cycle,
    attach_identity_view,
    build_type_token_keys,
    complete_spatial_map_with_part_priors,
    extract_multiscale_glimpse,
    extract_slot_local_relations,
    init_affordance_slots,
    init_allocentric_poe,
    init_local_part_memory,
    init_multiview_identities,
    init_object_slots,
    init_structural_particle_ensemble,
    make_active_mpc_config,
    match_multiview_identity,
    relational_dynamic_prior,
    select_epistemic_glimpse_efe,
    update_affordance_slots,
    update_allocentric_poe,
    update_local_part_memory,
    update_object_slots,
    update_structural_particle_ensemble,
)


# --------------------------------------------------------------------------- #
# 1. Multi-View PoE Allocentric Accumulator & Multi-View Identity
# --------------------------------------------------------------------------- #

def test_allocentric_poe_sharpens_belief_and_resets_on_boundary():
    cfg = AllocentricPoEConfig(prior_precision=0.5, obs_precision_default=2.0, boundary_surprise_tol=1.0)
    st = init_allocentric_poe(feat_dim=6, pose_dim=2, latent_dim=8, config=cfg, key=jr.PRNGKey(0))

    # Consistent views of room/object A sharpen variance monotonically
    vf_a = jnp.ones((6,)) * 0.8
    v0 = float(jnp.mean(1.0 / st.precision_sum))
    for k in range(3):
        st, res = update_allocentric_poe(st, vf_a + 0.02 * k, jnp.array([0.1 * k, 0.0]), cfg, auto_reset_on_boundary=True)
        assert not bool(res.boundary_reset)
    v3 = float(jnp.mean(res.variance))
    assert v3 < v0 * 0.25

    # Sudden jump to totally distinct room/object B triggers boundary reset!
    st_b, res_b = update_allocentric_poe(st, -vf_a * 4.0, jnp.array([2.0, -2.0]), cfg, auto_reset_on_boundary=True)
    assert bool(res_b.boundary_reset)
    assert int(st_b.n_views) == 1

    # Non-destructive multi-view attachment preserves both day & night views of type 0
    mv = init_multiview_identities(max_types=4, max_views=3, feat_dim=6)
    day_view = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    night_view = jnp.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    other_obj = jnp.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    mv, a1 = attach_identity_view(mv, jnp.asarray(0), day_view)
    mv, a2 = attach_identity_view(mv, jnp.asarray(0), night_view)
    mv, a3 = attach_identity_view(mv, jnp.asarray(1), other_obj)
    assert bool(a1) and bool(a2) and bool(a3)
    # Both views still map to type 0!
    t_day, _ = match_multiview_identity(mv, day_view)
    t_night, _ = match_multiview_identity(mv, night_view)
    assert int(t_day) == 0 and int(t_night) == 0


# --------------------------------------------------------------------------- #
# 2. Occlusion-Completing Local Part-Prototype EMA Priors
# --------------------------------------------------------------------------- #

def test_local_part_memory_completes_occluded_spatial_map():
    cfg = LocalPartMemoryConfig(num_prototypes=8, prior_precision=0.3)
    mem = init_local_part_memory(channels=4, config=cfg)

    # Teach 2 distinct local part motifs
    part_a = jnp.array([1.0, 0.5, -0.5, 0.2])
    part_b = jnp.array([-0.5, 1.0, 0.8, -0.4])
    fm_a = jnp.broadcast_to(part_a[:, None, None], (4, 4, 4))
    fm_b = jnp.broadcast_to(part_b[:, None, None], (4, 4, 4))
    mem = update_local_part_memory(mem, fm_a, cfg)
    mem = update_local_part_memory(mem, fm_b, cfg)

    # Occlude 1 channel of part_a -> part-prototype prior completes it back toward part_a!
    occluded = fm_a.at[2, :, :].set(0.0)
    completed, prec = complete_spatial_map_with_part_priors(mem, occluded, cfg)
    assert float(prec) == pytest.approx(0.3)
    # Completed map recovers the occluded negative channel [2]
    assert float(jnp.mean(completed[2])) < -0.25


# --------------------------------------------------------------------------- #
# 3. Dynamic Relational Priors, Parallel Affordances & Type-Token Keys
# --------------------------------------------------------------------------- #

def test_relational_dynamic_prior_affordances_and_type_tokens():
    s_cfg = ObjectSlotConfig(max_slots=4)
    slots = init_object_slots(feat_dim=4, coord_dim=2, config=s_cfg)
    # Activate 2 identical-type slots at distinct positions with nonzero velocity
    slots = slots.__class__(
        active_mask=jnp.array([True, True, False, False]),
        coord_mean=jnp.array([[0.0, 0.0], [0.8, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        coord_var=slots.coord_var,
        coord_vel=jnp.array([[0.2, 0.1], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        feat_mean=slots.feat_mean,
        feat_var=slots.feat_var,
        presence=jnp.array([1.0, 1.0, 0.0, 0.0]),
        activity_gate=jnp.array([1.0, 1.0, 0.0, 0.0]),
        unused_steps=slots.unused_steps,
        slot_mass=slots.slot_mass,
        steps=slots.steps,
    )

    self_s = jnp.zeros((4,))
    tgt, prec = relational_dynamic_prior(self_s, slots, jnp.asarray(0), lead_steps=1.0)
    assert float(prec) > 0.0
    assert jnp.allclose(tgt[:2], jnp.array([0.2, 0.1]), atol=1e-5)

    # Parallel affordances + virtual tool offset shift
    aff = init_affordance_slots(max_slots=4, self_dim=4, coord_dim=2)
    aff = update_affordance_slots(
        aff, self_s, slots, relax_rate=1.0,
        attach_slot=jnp.asarray(1), tool_offset=jnp.array([0.1, 0.0]),
    )
    # Reaching slot 0 with a +0.1 x-tool places hand at [0.2 - 0.1, 0.1] = [0.1, 0.1]
    assert jnp.allclose(aff.affordance_configs[0, :2], jnp.array([0.1, 0.1]), atol=1e-5)

    # Identical type_probs on slots 0 and 1 produce distinct Type-Token keys (zero aliasing!)
    type_probs = jnp.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    tt_keys = build_type_token_keys(slots, type_probs)
    assert float(jnp.linalg.norm(tt_keys[0] - tt_keys[1])) > 0.5


# --------------------------------------------------------------------------- #
# 4. Animate/Inanimate Contact Mask & Small-n Structural Particle Ensemble
# --------------------------------------------------------------------------- #

def test_animate_inanimate_mask_and_structural_particle_ensemble():
    s_cfg = ObjectSlotConfig(max_slots=3)
    slots = init_object_slots(feat_dim=4, coord_dim=2, config=s_cfg)
    # Slot 0 (inanimate) near Slot 1 (inanimate, dist=0.2), far from Slot 2 (animate, dist=1.5)
    slots = slots.__class__(
        active_mask=jnp.array([True, True, True]),
        coord_mean=jnp.array([[0.0, 0.0], [0.2, 0.0], [1.5, 0.0]]),
        coord_var=slots.coord_var,
        coord_vel=slots.coord_vel,
        feat_mean=slots.feat_mean,
        feat_var=slots.feat_var,
        presence=jnp.array([1.0, 1.0, 1.0]),
        activity_gate=jnp.array([1.0, 1.0, 1.0]),
        unused_steps=slots.unused_steps,
        slot_mass=slots.slot_mass,
        steps=slots.steps,
    )
    # Type 0 = inanimate, Type 1 = animate
    type_probs = jnp.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    type_is_anim = jnp.array([0.0, 1.0])

    mask = animate_inanimate_contact_mask(slots, type_probs, type_is_anim, contact_radius=0.35)
    assert float(mask[0, 1]) == 1.0  # inanimate in contact -> allowed
    assert float(mask[0, 2]) == 1.0  # animate at distance -> allowed
    # If slot 2 were inanimate, dist 1.5 > 0.35 -> masked out!
    mask_all_inanim = animate_inanimate_contact_mask(slots, type_probs, jnp.array([0.0, 0.0]), contact_radius=0.35)
    assert float(mask_all_inanim[0, 2]) == 0.0

    # Structural particle ensemble (4 competing contact radii)
    r_cfg = RelationalRuleConfig(max_types=2, num_outcomes=3)
    ens = init_structural_particle_ensemble(r_cfg, contact_radii=(0.15, 0.35, 1.0, 5.0))
    rels = extract_slot_local_relations(slots, type_probs)
    outcome = jnp.array([0.0, 0.0, 1.0])
    for _ in range(5):
        ens, weights, model_ig = update_structural_particle_ensemble(ens, type_probs, rels, slots, outcome, r_cfg)
    assert weights.shape == (4,) and float(jnp.sum(weights)) == pytest.approx(1.0, abs=1e-4)
    assert float(model_ig) >= 0.0 and jnp.isfinite(model_ig)


# --------------------------------------------------------------------------- #
# 5. Active MPC (Multi-Scale Glimpse, Decoder-Free Graph, NWTA & EFE Gaze)
# --------------------------------------------------------------------------- #

def test_active_mpc_glimpse_graph_nwta_and_epistemic_gaze():
    img = jr.normal(jr.PRNGKey(5), (2, 16, 16))
    views = extract_multiscale_glimpse(img, jnp.array([0.2, -0.3]), patch_size=4, scales=(1, 2, 3))
    assert len(views) == 3 and all(v.shape == (2, 4, 4) for v in views)

    # Active MPC GraphModel builds, settles & learns with heteroscedastic precision
    mpc_cfg = make_active_mpc_config(patch_dim=32, latent_dim=12, num_streams=3, gaze_dim=2, prox_l1=0.02)
    model = GraphModel(mpc_cfg, key=jr.PRNGKey(6))
    prev = GraphModel.zero_activities(mpc_cfg)
    obs = {f"glimpse_{i}": v.ravel() for i, v in enumerate(views)}
    settled = model.settle_scan(optax.sgd(0.1), prev, obs, control_input=jnp.array([0.2, -0.3]), n_steps=8)
    assert all(jnp.all(jnp.isfinite(v)) for v in settled.values())

    # NWTA with duty-cycle homeostasis enforces exact k winners and boosts under-used units
    duty = jnp.array([0.8, 0.8, 0.0, 0.0, 0.0, 0.0])
    z_sp, duty_next = apply_nwta_with_duty_cycle(jnp.ones((6,)), duty, n_winners=2, boost_strength=2.0)
    assert int(jnp.sum(z_sp > 0.0)) == 2
    assert float(jnp.sum(z_sp[:2])) == 0.0  # over-used units suppressed by duty cycle!

    # EFE active saccade selects the high-epistemic-uncertainty gaze
    gazes = jnp.array([[-0.5, -0.5], [0.5, 0.5], [0.0, 0.0]])
    vars_ = jnp.array([0.05, 2.5, 0.1])
    ambigs = jnp.array([0.2, 0.2, 0.2])
    best_g, probs, efe = select_epistemic_glimpse_efe(gazes, vars_, ambigs)
    assert jnp.allclose(best_g, jnp.array([0.5, 0.5]))
    assert float(probs[1]) > 0.9
