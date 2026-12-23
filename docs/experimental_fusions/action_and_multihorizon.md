# Explicit Multi-Horizon Prediction, Discrete Action / EFE Control & 3-Tier Memory Calibration

`pc-nox` provides plug-and-play **explicit (non-rollout) multi-horizon forecasting** (`pc_nox/models/graph/multihorizon.py`), **discrete Active Inference / EFE / homeostatic-VFE control** (`pc_nox/models/graph/policy.py`), and **action-conditioned 3-tier memory integration** (`pc_nox/memory/hierarchy.py`), designed from the ground up for continual online learning ($B = 1$) without breaking `tPC-E` eligibility traces, Orthogonal DPC modulators, `TpchConvNode`, or Pillars 1–3.

---

## 1. Quick-Start Plug-and-Play Recipes

### A. Dense Kinematics / POMDP Agent (e.g. CartPole, T-Maze, Delayed-Consequence)

```python
import jax.random as jr
import optax
from pc_nox.memory import build_temporal_system, reset_hierarchy_trajectory
from pc_nox.models.graph import (
    encode_discrete_action,
    init_bayesian_action_horizon_bank,
    log_spaced_horizons,
    plan_discrete_efe,
    recommended_vfe_weights,
    score_actions_from_bank,
    update_action_horizon_bank,
)

NUM_ACTIONS = 2
# Efference-copy control_input = [one_hot(a_{t-1}), probs(pi_{t-1})] -> 2 * NUM_ACTIONS
sys = build_temporal_system(
    obs_dim=4,
    num_hidden=2,
    min_width=32,
    action_dim=2 * NUM_ACTIONS,   # auto-enables static action_mod, action-keyed Tier 2/3, prior_align=0.5!
    intero_dim=2,                 # auto-calibrates obs_td_precision, intero_precision & memory prior caps!
    param_optim=optax.adam(1.5e-3),
    key=jr.PRNGKey(0),
)

# Continual nonlinear Bayesian action-horizon controller (zero rollouts, 3.5x less forgetting!)
horizons = log_spaced_horizons(max_horizon=24, n_horizons=4)  # (1, 3, 8, 24)
bank = init_bayesian_action_horizon_bank(
    sys.model, sys.latent_nodes, num_actions=NUM_ACTIONS,
    horizons=horizons, out_dim=1, rf_dim="auto", key=jr.PRNGKey(1),
)
w_ext, w_int = recommended_vfe_weights(sys.model, intero_dim=2)
```

### B. Visual Pixel Agent (`TpchConvNode` + 3-Tier Memory + Explicit Multi-Horizon Forecasting)

```python
from pc_nox.memory import build_conv_temporal_system
from pc_nox.models.graph import (
    init_bayesian_rf_horizon_head,
    init_horizon_buffer,
    pool_spatial_target,
    predict_bayesian_rf_horizon_head,
    push_horizon_buffer,
    update_bayesian_rf_horizon_head,
)

sys = build_conv_temporal_system(
    obs_shape=(3, 28, 28),
    channels=(16, 16, 16),
    core_dim=48,
    action_dim=2 * 5,             # 5 discrete actions -> 10-D efference copy
    intero_dim=3,                 # auto-attached to flat `core` with calibrated intero_precision!
    bidirectional=True,
    param_optim=optax.adam(1.5e-3),
    key=jr.PRNGKey(0),
)

# Explicit multi-horizon pooled-pixel + intero forecasting (auto rf_dim & cov_mode!)
mh_head = init_bayesian_rf_horizon_head(
    sys.model, ("core", "c0"), target_shape=(3 * 7 * 7 + 3,),
    max_horizon=8, action_dim=10, key=jr.PRNGKey(1),
)
buf = init_horizon_buffer(sys.model, max_horizon=8, state_nodes=("core", "c0"), action_dim=10)
```

---

## 2. Automatically Derived & Online-Adaptive Hyperparameters (Zero JIT Overhead)

Every rule below is either **analytically derived at init time** from architectural dimensions or **adapted online via $O(1)$ JAX scalar EWMAs** inside `MemoryHierarchyState`, preserving static JAX shapes and JIT speed:

| Parameter / Mechanism | Derivation / Online Rule | Why It Matters |
| :--- | :--- | :--- |
| **`obs_td_precision`** (`auto_obs_precision`) | $\pi_{\text{obs}} = \pi_0 \cdot \operatorname{clip}(D_{\text{parent}} / D_{\text{obs}},\; 1.0,\; 12.0)$ | Balances total Fisher stiffness ($\pi_{\text{obs}} D_{\text{obs}} \sim \pi_{\text{lat}} D_{\text{parent}}$). Prevents 4-D kinematics (e.g. CartPole) from shrinking toward a 32-D latent prior while leaving high-D pixels at $1.0\times$. |
| **`intero_precision`** (`auto_intero_precision`) | $\pi_{\text{int}} = \operatorname{clip}\!\big((0.25 D_{\text{parent}} + 0.02 \pi_{\text{obs}} D_{\text{obs}}) / D_{\text{int}},\; 2.0,\; 30.0\big)$ | Prevents 1–3-D interoceptive rewards/shocks from being drowned out by 2,352 visual pixels without overpowering low-D kinematics. |
| **`prior_precision` cap** (`auto_memory_prior_precision`) | $\pi_{\text{mem}} \le \operatorname{clip}(\pi_{\text{obs}} D_{\text{obs}} / D_{\text{mem}},\; 0.2,\; 2.0)$ | Prevents external Tier-2/Tier-3 memory priors ($\pi_{\text{mem}} D_{\text{mem}}$) from overpowering live sensory observations during settling. Disable with `auto_calibrate_memory_priors=False`. |
| **`similarity_threshold`** (`auto_similarity_threshold`) | $\tau(D_k) = \operatorname{clip}(0.68 + 0.9 / \sqrt{D_k},\; 0.72,\; 0.88)$ | Matches the $1/\sqrt{D_k}$ random cosine std in whitened $\mathbb{R}^{D_k}$: stops false-positive hits in small latents while staying sensitive in high-D latents. |
| **`action_key_scale`** (`auto_action_key_scale`) | $s_a = \operatorname{clip}(0.35 \sqrt{D_z / D_a},\; 0.5,\; 2.5)$ | Balances action-suffix norm against latent norm during early whitener warmup so `(z_{t-1}, u_{t-1})` transitions separate from Step 1. |
| **`enable_action_modulator`** | Auto `True` when `action_dim > 0` (`dynamics_mode="static"`, `use_control_input=True`) | Injects instantaneous action modulation into lower fast hidden/conv layers alongside adaptive `dpc_mod` (mandatory `"static"` — `"adaptive"` lags by `alpha_min=0.02`). |
| **`prior_align_weight`** | Auto `0.5` when `action_dim > 0`, else `0.0` | Adds zero-buffer $h=1$ open-loop prior alignment so counterfactual `plan_discrete_efe` rollouts are sharp out-of-the-box. |
| **Self-healing W-MCAHN (`ttl_mismatch_decay=0.5`)** | Multiplies slot TTL by `0.5` whenever a hit is worse than Tier 1/2 (`tier3_mse > 1.05 * best_lower_mse`) | Automatically prunes stale early-epoch or pre-regime-shift slots (systems consolidation), cutting post-shift error by ~40%. |
| **Online Adaptive Tier-3 Trust (`adaptive_tier3_trust=True`)** | Causal EWMA ratio $\text{trust}_3 = \operatorname{clip}(\text{MSE}_{1\mid\text{hit}} / \text{MSE}_{3\mid\text{hit}}, 0, 1)$, with exact-match override (`sim >= 0.92`) | Stands Tier 3 down on fuzzy unseen OOD geometry (preserving Tier-1 generalization) while still firing immediately on 1-shot exact episodic matches! |
| **`rf_dim` & `cov_mode`** (`auto_rf_dim`, `auto_bayesian_head_config`) | `rf_dim = clamp(2 * in_dim, 64, 256)`; `sherman_morrison` for `<= 256`, `low_rank_diag` above | Sub-millisecond exact conjugate Bayesian RLS with 3.5× less continual forgetting than Adam MLPs/PCNs. |
| **`recommended_vfe_weights`** | `(0.0, 1.0)` when `obs_dim >= 64` & `intero_dim > 0`; `(0.02/obs_dim, 1.0)` for low-D | Automatically avoids the **Visual Dark Room** trap in pixel domains. |

---

## 3. Domain-Dependent Hyperparameters (Practical Guidance)

These parameters depend on task timescale, reward structure, or exploration–exploitation tradeoff and **cannot** be derived purely from dimensions:

| Parameter | Where | Guidance & Pitfalls |
| :--- | :--- | :--- |
| **`max_delay` / `max_horizon`** | `build_*_system`, `init_horizon_buffer`, `log_spaced_horizons` | Match to your environment's longest causal credit-assignment delay or occlusion gap (e.g. `12–24` for CartPole/delayed cues, `8–16` for frame-skipped visual driving). |
| **Efference-copy `control_input`** | `encode_discrete_action(a, A, extra_features=probs)` | **Always feed `[one_hot(a_{t-1}), probs(pi_{t-1})]`** during live perception (`action_dim = 2 * A`). Never feed `probs` alone (blinds the world model to the realized discrete action when policy is exploratory). |
| **Policy precision `beta` & epistemic weights (`w_param_ig`, `w_state_ig`)** | `plan_discrete_efe`, `score_actions_from_bank` | Higher `beta` (`8–12`) gives crisp exploitation; lower `beta` (`2–4`) increases stochastic exploration. Keep `w_param_ig` modest (`0.1–0.2`) for online control, or raise (`1.0–2.0`) for pure epistemic information-seeking tasks (e.g. T-Maze cue inspection). |
| **Bayesian `forgetting` factor** | `BayesianHeadConfig(forgetting=...)` | Controls plasticity vs. stability in `BayesianRandomFeatureHorizonHead` and `BayesianActionHorizonBank`. Use `0.998–0.999` for mostly stationary continual streams (maximises retention), or `0.992–0.996` when environment physics/rewards shift frequently. |
| **Exteroceptive VFE weight (`w_ext`) in pixel worlds** | `recommended_vfe_weights`, `compute_decomposed_vfe` | **Watch out for the Visual Dark Room!** In high-dimensional visual domains (e.g. `CarRacing-v3`), fast movement induces large optical-flow pixel VFE while sitting still on uniform grass minimizes pixel VFE. Set `w_ext = 0.0` (pure homeostatic/interoceptive VFE) for pragmatic pixel control, and reserve pixel surprise for epistemic curiosity or world-model learning. |
| **`preference_fn` / interoceptive channels** | `plan_discrete_efe`, `intero` node | Always attach 1-D `intero` tails to flat-layout `core` on `TpchConvNode` models (attaching 1-D `intero` to a 3-D conv node conflicts under `bidirectional=True`). |
| **Action repeat & `horizon` in `plan_discrete_efe`** | `plan_discrete_efe(..., horizon=H, action_repeat=R)` | Exact enumeration (`A^H <= exact_max_policies`, default `64`) is exact and fastest for small `(A, H)`; CEM activates automatically for larger spaces. Always pass `wmcahn_action_scale=sys.hier_config.action_key_scale` when passing `wmcahn_memory` to `plan_discrete_efe`! |
| **Zero-shot OOD vs. Episodic `similarity_threshold`** | `MemoryHierarchyConfig.wmcahn_config` | The auto-derived threshold + online `adaptive_tier3_trust=True` handles both regimes automatically. If your task is *strictly* zero-shot unseen continuous geometry where episodic recall is unwanted until exact revisitation, you can additionally raise `similarity_threshold` to `0.86–0.92`. |

---

## 4. Choosing the Right Head & Controller Architecture

| Need | Recommended Module | Notes |
| :--- | :--- | :--- |
| **Continual / online multi-horizon forecasting** | **`BayesianRandomFeatureHorizonHead`** | Best default: fixed nonlinear random basis + conjugate Bayesian RLS. Zero basis drift, 3.5× less continual forgetting than MLP/PCN, closed-form epistemic Parameter IG. |
| **High-capacity stationary / replay multi-horizon forecasting** | `FixedHorizonHead` (fixed log lags) or `DeltaTFiLMHead` / `AnchorInterpolatedHead` (arbitrary $\Delta t$) | Use `FixedHorizonHead` with `auto_depth_horizon_map(model, horizons)` for fixed lags, or `DeltaTFiLMHead` when querying unseen intermediate lags. Prefer pooled raw pixel targets (`pool_spatial_target`) over lower-layer latent targets on `TpchConvNode` (avoids online basis drift). |
| **Fast continual discrete control (short & long delayed horizons)** | **`BayesianActionHorizonBank(..., rf_dim="auto")`** | Zero rollouts, ~0.13 ms/step, handles long delayed consequences and nonlinear visual steering (`CarRacing-v3`, `CartPole-v1`, `T-Maze`). |
| **Zero-shot goal changes, epistemic State IG & 1-shot episodic planning** | **`plan_discrete_efe(..., wmcahn_memory=..., terminal_efe_fn=...)`** | Full Active Inference multi-particle rollout (`exact` or `cem`), compatible with action-conditioned W-MCAHN for 1-shot episodic exploitation and optional terminal bootstrapping from `BayesianActionHorizonBank`. |
| **Fast reactive System-1 habit / differentiable imagination** | `DiscretePolicyHead` (`policy_distillation_loss` or `soft_action_imagination_loss`) | Distills EFE / bank posteriors into a single forward pass, or optimizes soft action probabilities directly through `TpchControlNode.control_input`. |
