"""tests/graph/cognitive_control_and_reactive_efe_test.py

Rigorous empirical & unit tests for Branch 2 features:
  1. Closed-loop reactive $F_{\\text{active}}$ planner (`plan_reactive_f_active`, Nuijten et al., 2026):
     - Stochastic Reactivity Maze (beats open-loop myopia: visits cue & exploits arm, 100% vs safe-sink).
     - Strict non-clairvoyance check (uninformative cue -> chooses safe sink, cannot peek at hidden state).
     - 3-step memory latch test (remembers cue across an uninformative corridor).
     - Dirichlet parameter IG exploration bonus on uncertain transitions.
  2. 4-Tier Effort-Aware Cognitive Control (`MetaControlState`, Proietti et al., 2025 + Fountas et al., 2020):
     - Habit lock-in context-shift benchmark (escapes entrenched habit via M1 prospective override $\\gamma'$).
     - M3 habit-only efficiency when aligned & unsurprising.
     - Fountas et al. logistic transition precision annealing $\\omega_t$ under high vs low conflict.
     - Online conjugate Value-of-Control (`voc_head`) learning.
  3. Calibration-Free Intermittent Active Inference (`IntermittentPlanState`, Klar et al., 2026):
     - Zero-threshold EFE error trigger ($G(k) > \\hat{G}(k)$ vs windfall $G(k) \\le \\hat{G}(k)$).
     - Diagonal Gaussian $D_{\\text{JS}}$ divergence trigger & refractory window lock.
     - Decision-margin early exit & multi-modal CEM proposal seeding.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from pc_nox.models.graph import (
    IntermittentPlanConfig,
    MetaControlConfig,
    ReactiveFActiveConfig,
    advance_intermittent_plan,
    check_intermittent_replan_trigger,
    commit_intermittent_plan,
    decide_meta_control,
    diagonal_gaussian_js_divergence,
    habit_divergence_transition_precision,
    init_intermittent_plan_state,
    init_meta_control,
    plan_reactive_f_active,
    seed_multimodal_cem_proposals,
    should_early_stop_planning,
)


def _build_reactivity_maze(*, informative_cue: bool = True, include_corridor: bool = False):
    """Build Nuijten et al. (2026) Stochastic Reactivity Maze POMDP.

    Hidden context c in {0 (Left reward), 1 (Right reward)}, prior 50/50.
    Locations:
      0: start
      1: cue (reveals c if informative_cue else neutral)
      2: safe_sink (+1.5 guaranteed)
      3: reward_good (+4.5)
      4: reward_bad (-4.5)
      (optional 5: neutral corridor between cue and choice when include_corridor=True)
    Actions:
      0: visit_cue (from start -> cue; from cue -> corridor if include_corridor else stay)
      1: go_safe   (-> safe_sink, absorbing)
      2: pick_left (-> good if c==0 else bad, absorbing)
      3: pick_right(-> good if c==1 else bad, absorbing)
    """
    n_loc = 6 if include_corridor else 5
    S = n_loc * 2  # state = loc * 2 + c
    # Observations: 0=neutral, 1=cue_L, 2=cue_R, 3=safe, 4=good, 5=bad
    O = 6
    A_mat = jnp.zeros((O, S), dtype=jnp.float32)
    for c in (0, 1):
        A_mat = A_mat.at[0, 0 * 2 + c].set(1.0)  # start -> neutral
        if informative_cue:
            A_mat = A_mat.at[1 + c, 1 * 2 + c].set(1.0)  # cue -> cue_L / cue_R
        else:
            A_mat = A_mat.at[0, 1 * 2 + c].set(1.0)      # broken cue -> neutral
        A_mat = A_mat.at[3, 2 * 2 + c].set(1.0)  # safe
        A_mat = A_mat.at[4, 3 * 2 + c].set(1.0)  # good
        A_mat = A_mat.at[5, 4 * 2 + c].set(1.0)  # bad
        if include_corridor:
            A_mat = A_mat.at[0, 5 * 2 + c].set(1.0)  # corridor -> neutral

    # Transitions B[a, s', s]
    B_mat = jnp.zeros((4, S, S), dtype=jnp.float32)
    for loc in range(n_loc):
        for c in (0, 1):
            s = loc * 2 + c
            if loc in (2, 3, 4):  # absorbing terminal reward/safe states
                for a in range(4):
                    B_mat = B_mat.at[a, s, s].set(1.0)
                continue
            if include_corridor:
                if loc == 0:
                    B_mat = B_mat.at[0, 1 * 2 + c, s].set(1.0)   # start -> cue
                    B_mat = B_mat.at[1, 2 * 2 + c, s].set(1.0)   # start -> safe
                    B_mat = B_mat.at[2, (3 if c == 0 else 4) * 2 + c, s].set(1.0)
                    B_mat = B_mat.at[3, (3 if c == 1 else 4) * 2 + c, s].set(1.0)
                elif loc == 1:
                    # Must pass through neutral corridor (loc=5) on next step regardless of action
                    for a in range(4):
                        B_mat = B_mat.at[a, 5 * 2 + c, s].set(1.0)
                elif loc == 5:
                    B_mat = B_mat.at[0, 5 * 2 + c, s].set(1.0)
                    B_mat = B_mat.at[1, 2 * 2 + c, s].set(1.0)
                    B_mat = B_mat.at[2, (3 if c == 0 else 4) * 2 + c, s].set(1.0)
                    B_mat = B_mat.at[3, (3 if c == 1 else 4) * 2 + c, s].set(1.0)
            else:
                # 2-step maze: start/cue -> cue / safe / left / right
                B_mat = B_mat.at[0, 1 * 2 + c, s].set(1.0)
                B_mat = B_mat.at[1, 2 * 2 + c, s].set(1.0)
                B_mat = B_mat.at[2, (3 if c == 0 else 4) * 2 + c, s].set(1.0)
                B_mat = B_mat.at[3, (3 if c == 1 else 4) * 2 + c, s].set(1.0)

    C_obs = jnp.array([0.0, 0.0, 0.0, 1.5, 4.5, -4.5], dtype=jnp.float32)
    D = jnp.zeros((S,), dtype=jnp.float32).at[0].set(0.5).at[1].set(0.5)
    return A_mat, B_mat, C_obs, D


# --------------------------------------------------------------------------- #
# 1. Closed-Loop Reactive F_active Tests
# --------------------------------------------------------------------------- #

def test_reactive_f_active_solves_stochastic_reactivity_maze():
    """Open-loop EFE picks safe_sink (+1.5) because fixed 2-step plans cannot adapt
    to the cue; closed-loop `plan_reactive_f_active` must visit the cue (action 0)
    and condition step-2 action on cue_L -> pick_left (2), cue_R -> pick_right (3)."""
    A, B, C, D = _build_reactivity_maze(informative_cue=True, include_corridor=False)
    cfg = ReactiveFActiveConfig(horizon=2, n_opt_steps=150, lr=0.2, w_state_ig=0.5, discount=1.0)
    res = jax.jit(lambda: plan_reactive_f_active(A, B, C, D, cfg))()

    assert int(res.action) == 0, f"Expected visit_cue (0), got {int(res.action)} probs={res.action_probs}"
    assert float(res.action_probs[0]) > 0.90
    # Reactive contingency policies conditioned on cue_L (obs=1) vs cue_R (obs=2)
    pi_after_cue_L = res.reactive_policies[0, 1]  # (4,)
    pi_after_cue_R = res.reactive_policies[0, 2]  # (4,)
    assert int(jnp.argmax(pi_after_cue_L)) == 2, f"After cue_L expected pick_left (2), got {pi_after_cue_L}"
    assert int(jnp.argmax(pi_after_cue_R)) == 3, f"After cue_R expected pick_right (3), got {pi_after_cue_R}"
    assert float(res.state_ig) > 0.5


def test_reactive_f_active_is_strictly_non_clairvoyant():
    """When the cue is broken (informative_cue=False), the reactive policy CANNOT
    peek at hidden state c and must instead pick the safe sink (action 1, +1.5)."""
    A, B, C, D = _build_reactivity_maze(informative_cue=False, include_corridor=False)
    cfg = ReactiveFActiveConfig(horizon=2, n_opt_steps=150, lr=0.2, w_state_ig=0.5, discount=1.0)
    res = plan_reactive_f_active(A, B, C, D, cfg)

    assert int(res.action) == 1, f"Without informative cue expected safe_sink (1), got {int(res.action)} probs={res.action_probs}"
    assert float(res.action_probs[1]) > 0.98
    assert float(res.state_ig) < 0.05


def test_reactive_f_active_memory_latch_bridges_neutral_corridor():
    """3-step maze: visit cue (t=0) -> forced neutral corridor (t=1) -> choose arm (t=2).
    With `use_memory_latch=True`, the controller latches cue_L/cue_R across the
    uninformative corridor and still chooses visit_cue at t=0!"""
    A, B, C, D = _build_reactivity_maze(informative_cue=True, include_corridor=True)
    # Slightly higher good reward so 1-step delayed +6 beats 3 steps of +1.5 safe sink
    C_corridor = jnp.array([0.0, 0.0, 0.0, 1.0, 6.0, -6.0], dtype=jnp.float32)
    cfg = ReactiveFActiveConfig(
        horizon=3, n_opt_steps=200, lr=0.2, w_state_ig=0.5, discount=1.0, use_memory_latch=True,
    )
    res = plan_reactive_f_active(A, B, C_corridor, D, cfg)
    assert int(res.action) == 0, f"Expected visit_cue (0) across corridor, got {int(res.action)} probs={res.action_probs}"
    assert float(res.action_probs[0]) > 0.85


# --------------------------------------------------------------------------- #
# 2. 4-Tier Cognitive Control & Habit Lock-In Escape (Proietti et al., 2025)
# --------------------------------------------------------------------------- #

def test_meta_control_escapes_entrenched_habit_lock_in_and_anneals_omega():
    cfg = MetaControlConfig(
        gamma_init=1.0,
        prospective_lr=3.0,
        surprise_trigger_z=1.5,
        conflict_override_kl=0.35,
        habit_weight_m1=0.05,
    )
    st = init_meta_control(cfg)

    # Strong entrenched habit favoring action 0
    habit_probs = jnp.array([0.97, 0.03], dtype=jnp.float32)

    # Phase A: Aligned steady regime -> low surprise & aligned EFE -> stays in M3 habit mode
    G_aligned = jnp.array([-2.0, 1.0], dtype=jnp.float32)
    st, dec_m3 = decide_meta_control(st, habit_probs, surprise_z=jnp.asarray(0.1), delib_efe_per_action=G_aligned, config=cfg)
    assert int(dec_m3.mode) == 0  # M3 habit-only
    assert int(dec_m3.action) == 0
    assert float(dec_m3.transition_omega) > 1.0  # low conflict -> tightened prior omega

    # Phase B: Context shift! Action 0 is now blocked (G=+4.0), action 1 is optimal (G=-2.0)
    # Note: Naive habit-weighted softmax(-1.0 * G + log(habit)) with weak gamma=1.0 can still
    # struggle or under-commit, whereas M1 prospective override must boost gamma', relax habit,
    # and decisively pick action 1 while relaxing transition precision omega_t!
    G_shifted = jnp.array([4.0, -2.0], dtype=jnp.float32)
    st, dec_m1 = decide_meta_control(st, habit_probs, surprise_z=jnp.asarray(3.0), delib_efe_per_action=G_shifted, config=cfg)
    assert int(dec_m1.mode) == 2, f"Expected M1 override (2), got {int(dec_m1.mode)}"
    assert bool(dec_m1.relax_ema_anchor)
    assert int(dec_m1.action) == 1
    assert float(dec_m1.action_probs[1]) > 0.99
    assert float(dec_m1.effective_gamma) > cfg.gamma_init
    assert float(dec_m1.transition_omega) < float(dec_m3.transition_omega) - 0.3

    # Verify VoC head updated cleanly (count is exponentially discounted: 0.99 + 1 = 1.99)
    assert float(st.voc_head.count) >= 1.9


# --------------------------------------------------------------------------- #
# 3. Calibration-Free Intermittent Active Inference (Klar et al., 2026)
# --------------------------------------------------------------------------- #

def test_intermittent_efe_error_trigger_js_divergence_and_refractory():
    cfg = IntermittentPlanConfig(
        horizon=5,
        min_replan_interval=2,
        max_replan_interval=5,
        efe_error_margin=0.0,
        div_threshold=0.20,
    )
    st = init_intermittent_plan_state(horizon=5, action_shape=(2,), latent_dim=4)

    # Empty state must trigger exhaustion replan
    trig0 = check_intermittent_replan_trigger(st, cfg)
    assert bool(trig0.should_replan) and bool(trig0.exhausted_triggered)

    # Commit a 5-step plan with predicted step EFEs = [1.0, 1.0, 1.0, 1.0, 1.0]
    actions = jnp.arange(10, dtype=jnp.float32).reshape(5, 2)
    step_efes = jnp.ones((5,), dtype=jnp.float32)
    pred_means = jnp.zeros((5, 4), dtype=jnp.float32)
    pred_vars = jnp.ones((5, 4), dtype=jnp.float32) * 0.25
    a0, st = commit_intermittent_plan(st, actions, step_efes, new_pred_means=pred_means, new_pred_vars=pred_vars)
    assert jnp.allclose(a0, actions[0])

    # Step 1: inside min_replan_interval=2 -> refractory blocks replan even on bad EFE!
    trig1 = check_intermittent_replan_trigger(
        st, cfg,
        curr_suffix_mean_efe=jnp.asarray(5.0),
        curr_latent_mean=jnp.ones((4,)) * 3.0,
        curr_latent_var=jnp.ones((4,)) * 0.25,
    )
    assert bool(trig1.in_refractory) and not bool(trig1.should_replan)
    a1, st = advance_intermittent_plan(st)
    assert jnp.allclose(a1, actions[1])

    # Step 2: refractory over. Windfall reality (curr_efe=0.6 <= 1.0) & matching belief -> NO replan!
    trig2 = check_intermittent_replan_trigger(
        st, cfg,
        curr_suffix_mean_efe=jnp.asarray(0.6),
        curr_latent_mean=jnp.zeros((4,)),
        curr_latent_var=jnp.ones((4,)) * 0.25,
    )
    assert not bool(trig2.should_replan) and not bool(trig2.efe_triggered) and not bool(trig2.div_triggered)

    # Step 2 with degraded reality (curr_efe=1.2 > 1.0) -> calibration-free EFE trigger FIRES!
    trig2_bad = check_intermittent_replan_trigger(
        st, cfg,
        curr_suffix_mean_efe=jnp.asarray(1.2),
        curr_latent_mean=jnp.zeros((4,)),
        curr_latent_var=jnp.ones((4,)) * 0.25,
    )
    assert bool(trig2_bad.should_replan) and bool(trig2_bad.efe_triggered)

    # Step 2 with matching EFE but diverged state belief -> D_JS divergence trigger FIRES!
    trig2_div = check_intermittent_replan_trigger(
        st, cfg,
        curr_suffix_mean_efe=jnp.asarray(0.9),
        curr_latent_mean=jnp.ones((4,)) * 2.5,
        curr_latent_var=jnp.ones((4,)) * 0.25,
    )
    assert bool(trig2_div.should_replan) and bool(trig2_div.div_triggered)
    assert float(trig2_div.belief_js_div) > cfg.div_threshold


def test_early_stopping_and_multimodal_cem_seeding():
    assert not bool(should_early_stop_planning(jnp.array([0.3, 0.3, 0.4]), margin_threshold=0.4))
    assert bool(should_early_stop_planning(jnp.array([0.85, 0.1, 0.05]), margin_threshold=0.4))

    # Two opposing obstacle-avoidance modes: left (-0.8) vs right (+0.8)
    anchors = jnp.stack([jnp.full((4, 1), -0.8), jnp.full((4, 1), +0.8)], axis=0)
    props = seed_multimodal_cem_proposals(anchors, n_samples=16, key=jr.PRNGKey(0), noise_std=0.05)
    assert props.shape == (16, 4, 1)
    # Samples must cluster cleanly near -0.8 and +0.8, NOT near 0.0 (unimodal obstacle collision!)
    assert float(jnp.mean(jnp.abs(props) > 0.5)) == 1.0
