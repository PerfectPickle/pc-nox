"""Rigorous tests for Phase 4:
- Domain-general salience gating over static textured backgrounds (`spatial_map_to_tokens`)
- Static-cap nonparametric `ObjectSlotState` discovery, tracking, velocity & automatic eviction
- Topology-agnostic operation: 3-D tokens (`coord_dim=3`), coordinate-free abstract tokens (`coord_dim=0`),
  and hybrid Conv + deep dense traced `GraphModel` integration
- Identity type clustering (`ObjectIdentityState` / iMM) with cross-instance type sharing
- APC local reference frames (`extract_slot_local_relations`) + closed-form Relational BMR over learned types
"""

import jax
import jax.numpy as jnp
import jax.random as jr

from pc_nox.core.eligibility import log_spaced_alphas
from pc_nox.models.graph import (
    GraphModel,
    GraphModelConfig,
    NodeSpec,
    ObjectIdentityConfig,
    ObjectSlotConfig,
    RelationalRuleConfig,
    evaluate_relational_bmr,
    extract_slot_local_relations,
    infer_and_update_object_identities,
    init_object_identities,
    init_object_slots,
    init_relational_rules,
    relational_context_weights,
    spatial_map_to_tokens,
    update_object_slots,
    update_relational_rules,
)


def _make_scene(bg: jax.Array, objs):
    """Build a `(C=4, H=8, W=8)` feature map with a static textured background + moving objects.
    Each object is `(y, x, feat_vec)` placing a 2x2 patch at `(y:y+2, x:x+2)`."""
    fm = bg
    for y, x, feat in objs:
        fm = fm.at[:, y : y + 2, x : x + 2].set(feat[:, None, None])
    return fm


# --------------------------------------------------------------------------- #
# 1. Salience-Gated Multi-Object Discovery, Tracking & Automatic Eviction
# --------------------------------------------------------------------------- #

def test_salience_gated_object_slot_discovery_tracking_and_eviction():
    """On a textured static background with 2 moving objects:
    1. Salience gate suppresses the static textured background automatically.
    2. `update_object_slots` discovers K=2 slots without hardcoding K=2.
    3. Tracks motion smoothly; when Object B leaves, its slot deactivates cleanly."""
    bg = 0.25 * jr.normal(jr.PRNGKey(0), (4, 8, 8))
    feat_a = jnp.array([2.5, 0.0, 0.0, 0.0])
    feat_b = jnp.array([0.0, 2.5, 0.0, 0.0])

    cfg = ObjectSlotConfig(
        max_slots=8, coord_weight=2.0, feat_weight=1.5,
        init_coord_var=0.10, init_feat_var=0.25,
        spawn_ll_threshold=-2.2, spawn_min_salience=0.45,
        max_spawns_per_step=2, n_cavi_iters=2,
        active_mass_threshold=0.5, presence_ema=0.35,
        evict_presence_threshold=0.12, max_unused_steps=8,
    )
    slots = init_object_slots(feat_dim=4, coord_dim=2, config=cfg)

    jit_upd = jax.jit(lambda st, f, c, s: update_object_slots(st, f, c, salience=s, config=cfg))

    # Move Object A rightward along top, Object B leftward along bottom.
    # Supply Predictive Coding prediction error `curr_fm - bg` (matching `obs - y_hat` from GraphModel),
    # which highlights foreground objects cleanly without frame-differencing wake artifacts!
    for step in range(5):
        curr_fm = _make_scene(bg, [(1, 1 + step, feat_a), (5, 5 - step, feat_b)])
        feats, coords, sal = spatial_map_to_tokens(curr_fm, pred_error_map=curr_fm - bg)
        slots, resp, _ = jit_upd(slots, feats, coords, sal)

    # Discovered exactly 2 persistent confirmed objects while ignoring the static textured background
    confirmed_both = slots.active_mask & (slots.presence >= 0.45)
    assert int(jnp.sum(confirmed_both)) == 2
    assert int(jnp.sum(slots.active_mask)) == 2
    assert resp.shape == (64, 8)
    assert jnp.all(jnp.isfinite(slots.coord_mean))

    # Now Object B leaves the scene completely while Object A moves smoothly back and forth -> Slot B evicts!
    ax_path = [4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2, 1]
    for ax in ax_path:
        curr_fm = _make_scene(bg, [(1, ax, feat_a)])
        feats, coords, sal = spatial_map_to_tokens(curr_fm, pred_error_map=curr_fm - bg)
        slots, _, _ = jit_upd(slots, feats, coords, sal)

    confirmed_after = slots.active_mask & (slots.presence >= 0.45)
    assert int(jnp.sum(confirmed_after)) == 1
    assert int(jnp.sum(slots.active_mask)) == 1
    # Verify the surviving confirmed object has Object A's appearance (not B or background)
    surv_idx = int(jnp.argmax(jnp.where(confirmed_after, slots.presence, -1.0)))
    assert float(slots.feat_mean[surv_idx, 0]) > 1.5
    assert float(slots.feat_mean[surv_idx, 1]) < 0.5


# --------------------------------------------------------------------------- #
# 2. Topology-Agnostic Tokens: 3-D Coords, Coord-Free (D_coord=0) & Hybrid Graph
# --------------------------------------------------------------------------- #

def test_object_slots_work_on_3d_tokens_coord_free_tokens_and_hybrid_traced_graph():
    """Ensure ZERO `TpchConvNode`-only assumptions:
    - 3-D point/patch tokens (`coord_dim=3`)
    - Abstract coordinate-free tokens (`coord_dim=0`)
    - Hybrid Conv + deep dense traced `GraphModel` (eligibility traces enabled throughout upper stack)"""
    cfg_3d = ObjectSlotConfig(max_slots=6, spawn_ll_threshold=-2.5, max_spawns_per_step=2)
    st_3d = init_object_slots(feat_dim=4, coord_dim=3, config=cfg_3d)
    feats_3d = jnp.concatenate([
        jnp.tile(jnp.array([[2.0, 0.0, 0.0, 0.0]]), (6, 1)),
        jnp.tile(jnp.array([[0.0, 2.0, 0.0, 0.0]]), (6, 1)),
    ], axis=0)
    coords_3d = jnp.concatenate([
        jnp.tile(jnp.array([[-0.6, -0.5, 0.2]]), (6, 1)),
        jnp.tile(jnp.array([[0.6, 0.5, -0.4]]), (6, 1)),
    ], axis=0)
    st_3d, _, _ = jax.jit(lambda s: update_object_slots(s, feats_3d, coords_3d, config=cfg_3d))(st_3d)
    assert int(jnp.sum(st_3d.active_mask)) == 2

    # Coordinate-free abstract tokens (coord_dim=0, e.g. multimodal/dense entity vectors)
    cfg_0d = ObjectSlotConfig(max_slots=6, spawn_ll_threshold=-2.5, max_spawns_per_step=2)
    st_0d = init_object_slots(feat_dim=4, coord_dim=0, config=cfg_0d)
    st_0d, _, _ = jax.jit(lambda s: update_object_slots(s, feats_3d, None, config=cfg_0d))(st_0d)
    assert int(jnp.sum(st_0d.active_mask)) == 2

    # Hybrid Conv bottom + 2 deep dense leaky traced layers above it (h0, core)
    g_cfg = GraphModelConfig(
        node_specs=(
            NodeSpec("core", "tpch_control", 8, alpha=log_spaced_alphas(8, max_delay=10)),
            NodeSpec("h0", "tpch_hidden", 8, parents=("core",), alpha=log_spaced_alphas(8, max_delay=5)),
            NodeSpec("c0", "tpch_conv", (4, 4, 4), parents=("h0",)),
            NodeSpec("obs", "pcn_conv", (1, 8, 8), parents=("c0",), clamped=True, td_act_fn="identity",
                     options={"td_stride": 2, "td_kernel_size": 3, "td_padding": 1, "td_output_padding": 1}),
        ),
        trace_mode="accumulate",
        td_act_fn="tanh",
    )
    model = GraphModel(g_cfg, key=jr.PRNGKey(4))
    st0 = GraphModel.zero_activities(g_cfg)
    st1 = model.init_activities(st0, observation=None, direction="td")

    # Tokenise mid-level spatial feature map from hybrid graph and extract slot scene summary
    tok_f, tok_c, tok_s = spatial_map_to_tokens(st1["c0"], prev_feature_map=st0["c0"])
    slot_st = init_object_slots(feat_dim=4, coord_dim=2, config=cfg_3d)
    slot_st, _, _ = update_object_slots(slot_st, tok_f, tok_c, salience=tok_s, config=cfg_3d)
    id_st = init_object_identities(feat_dim=4)
    id_st, t_probs = infer_and_update_object_identities(id_st, slot_st)
    rels = extract_slot_local_relations(slot_st, t_probs)
    assert rels.scene_summary.shape == (4,)
    assert jnp.all(jnp.isfinite(rels.scene_summary))


# --------------------------------------------------------------------------- #
# 3. Identity Type Abstraction (iMM) + Local Frames + Relational BMR
# --------------------------------------------------------------------------- #

def test_identity_type_clustering_local_frames_and_relational_bmr():
    """Verify end-to-end object-centric reasoning over LEARNED (non-hardcoded) object types:
    1. 3 slots (2 instances of Class A + 1 instance of Class B) cluster into exactly V=2 types.
    2. APC local reference frames detect proximity interaction between Class A and Class B.
    3. Closed-form Relational BMR identifies the true interaction rule & computes positive Model EIG."""
    K_max = 6
    V_max = 4
    feat_dim = 4
    feat_a = jnp.array([2.5, 0.0, 0.0, 0.0])
    feat_b = jnp.array([0.0, 2.5, 0.0, 0.0])

    slot_cfg = ObjectSlotConfig(max_slots=K_max)
    slots = init_object_slots(feat_dim=feat_dim, coord_dim=2, config=slot_cfg)

    # Populate 3 active slots:
    # Slot 0 (Class A) at (0.0, 0.0), Slot 1 (Class A) at (-0.9, -0.9), Slot 2 (Class B) at (0.15, 0.0) -> near Slot 0!
    import equinox as eqx
    slots = eqx.tree_at(
        lambda s: (s.active_mask, s.coord_mean, s.feat_mean, s.presence, s.activity_gate),
        slots,
        (
            slots.active_mask.at[0].set(True).at[1].set(True).at[2].set(True),
            slots.coord_mean.at[0].set(jnp.array([0.0, 0.0]))
                            .at[1].set(jnp.array([-0.9, -0.9]))
                            .at[2].set(jnp.array([0.15, 0.0])),
            slots.feat_mean.at[0].set(feat_a).at[1].set(feat_a + 0.05).at[2].set(feat_b),
            slots.presence.at[0].set(1.0).at[1].set(1.0).at[2].set(1.0),
            slots.activity_gate.at[0].set(1.0).at[1].set(1.0).at[2].set(1.0),
        ),
    )

    id_cfg = ObjectIdentityConfig(max_types=V_max, spawn_ll_threshold=-2.2, init_var=0.2)
    id_st = init_object_identities(feat_dim, id_cfg)
    id_st, type_probs = jax.jit(lambda st: infer_and_update_object_identities(st, slots, id_cfg))(id_st)

    # Exactly 2 discrete types discovered; Slots 0 & 1 share the same type != Slot 2's type!
    assert int(jnp.sum(id_st.active_mask)) == 2
    t0 = int(jnp.argmax(type_probs[0]))
    t1 = int(jnp.argmax(type_probs[1]))
    t2 = int(jnp.argmax(type_probs[2]))
    assert t0 == t1
    assert t0 != t2

    # APC local reference frames: Slot 0 and Slot 2 are interacting (dist = 0.15 < 0.35), Slot 1 is isolated
    rels = extract_slot_local_relations(slots, type_probs, interaction_radius=0.35, interaction_temp=0.05)
    assert float(rels.interacting_prob[0]) > 0.9
    assert float(rels.interacting_prob[2]) > 0.9
    assert float(rels.interacting_prob[1]) < 0.05
    assert jnp.allclose(rels.rel_disp[0], jnp.array([0.15, 0.0]), atol=1e-5)

    # Relational Rule Learning + Exact Closed-Form BMR over learned (t0, t2) interaction!
    rel_cfg = RelationalRuleConfig(max_types=V_max, num_outcomes=2, prior_alpha=0.5, forgetting=0.99)

    # Build two competing relational hypotheses on (self=t0, partner=t2) context index:
    # Rule 0: (t0 interacting with t2) -> outcome 1 (reward)
    # Rule 1: (t0 interacting with t2) -> outcome 0 (shock)
    ctx_idx_02 = t0 * (V_max + 1) + t2
    base_prior = jnp.full((V_max * (V_max + 1), 2), 0.5, dtype=jnp.float32)
    hyp0 = base_prior.at[ctx_idx_02].set(jnp.array([0.1, 4.0]))
    hyp1 = base_prior.at[ctx_idx_02].set(jnp.array([4.0, 0.1]))
    reduced_priors = jnp.stack([hyp0, hyp1], axis=0)
    bar_prior = jnp.mean(reduced_priors, axis=0)
    # Initialise full parent counts at BMA parent prior bar_prior (Friston et al., 2025, Eq. 8)
    rel_st = init_relational_rules(rel_cfg, init_counts=bar_prior)

    # Querying (t0, t2) interaction before observing data yields positive Model EIG!
    slot_w = jnp.where(slots.active_mask, slots.activity_gate, 0.0)
    q_ctx = relational_context_weights(type_probs, rels.partner_type_probs, slot_w)
    _, mig_before = evaluate_relational_bmr(rel_st, reduced_priors, full_prior=bar_prior, query_context_weights=q_ctx)
    assert float(mig_before) > 0.05

    # Observe outcome 1 (reward) whenever t0 interacts with t2 -> BMR cleanly selects Rule 0!
    for _ in range(15):
        rel_st = update_relational_rules(rel_st, type_probs, rels, slots, jnp.array([0.0, 1.0]), rel_cfg)

    bmr_after, mig_after = evaluate_relational_bmr(
        rel_st, reduced_priors, full_prior=bar_prior, query_context_weights=q_ctx,
    )
    assert int(bmr_after.best_model_idx) == 0
    assert float(bmr_after.model_probs[0]) > 0.95
    assert float(mig_after) < float(mig_before)
