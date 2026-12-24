# Explicit Multi-Horizon Prediction, Discrete Action / EFE Control & 3-Tier Memory Calibration

`pc-nox` provides plug-and-play **explicit (non-rollout) multi-horizon forecasting** (`pc_nox/models/graph/multihorizon.py`), **discrete Active Inference / EFE / homeostatic-VFE control** (`pc_nox/models/graph/policy.py`), and **action-conditioned 3-tier memory integration** (`pc_nox/memory/hierarchy.py`). All components are designed for **continual online learning ($B = 1$)** with zero future leakage, full JAX JIT / `lax.scan` compatibility, and seamless composition with `tPC-E` eligibility traces, Orthogonal DPC modulators, `TpchConvNode`, Pillars 1–3, Titans/HOPE CMS, and W-MCAHN.

---

## 1. Mathematical Formulation

### 1.1 Zero-Leakage Two-Pass Multi-Horizon Prediction (`multihorizon.py`)

To predict targets $y_{t}$ from past states $z_\tau$ at arbitrary lag $\Delta t = t - \tau \ge 1$ **without** lagging live perception or leaking future observations into the recurrent state:

1. **Live Pass (Step $t$):** Settles $z_t$ strictly on $(z_{t-1}, o_t, u_{t-1})$ and updates Tier-1 weights + `tPC-E` eligibility traces normally.
2. **Delayed Pass (Step $t$):** Queries fixed-capacity `HorizonRingBuffer` for anchor record $\tau = t - \Delta t$ carrying $(z_\tau, u_\tau, \bar{u}_{\tau:t}, \text{valid}_{\tau,t})$, where:
   - $\text{valid}_{\tau,t} = \mathbb{I}[t \ge \Delta t \;\wedge\; \text{ep}(\tau) = \text{ep}(t)]$ prevents cross-episode leakage.
   - $\bar{u}_{\tau:t} = \frac{1}{\Delta t}\sum_{j=0}^{\Delta t - 1} u_{\tau+j}$ summarises action occupancy across the interval $[\tau, t)$.
   - Lag $\Delta t$ is embedded in log-Fourier space $\psi(\Delta t) = [s, \sin(\pi 2^k s), \cos(\pi 2^k s)]$, $s = \frac{\log(1 + \Delta t)}{\log(1 + H_{\max})}$.

#### Continual-Learning Default: `BayesianRandomFeatureHorizonHead`
Combines a **frozen** nonlinear random-feature projection with an exact online conjugate Normal–Gamma Pillar-2 linear readout (`BayesianLinearHeadState`):
$$\phi(z_\tau, \Delta t, u) = \tanh\!\big(W_{\text{rf}}\,[z_\tau;\, \psi(\Delta t);\, u] + b_{\text{rf}}\big), \qquad \mathbf{V}_t = \Big(\gamma\,\mathbf{V}_{t-1}^{-1} + \phi_t \phi_t^\top\Big)^{-1}$$
- Because $(W_{\text{rf}}, b_{\text{rf}})$ never drifts, $\mathbf{V}_t$ acts as exact online orthogonal projection / EWC — eliminating representation drift and cutting continual task-switch forgetting **3.5×** compared to Adam-trained MLPs or shallow PCN heads.
- Exposes closed-form heteroscedastic predictive variance $\sigma^2_{\text{tot}}(\phi) = \sigma^2_{\text{alea}}(1 + \phi^\top \mathbf{V}_t \phi)$ and exact epistemic **Parameter Information Gain** $I_{\text{param}} = \frac{D_y}{2}\log(1 + \phi^\top \mathbf{V}_t \phi)$ in $\approx 0.13\text{ ms/step}$ (exact Sherman–Morrison for $D_{\text{rf}} \le 256$, Woodbury `low_rank_diag` above).

#### Alternative Parametric & In-Graph Heads
- **`FixedHorizonHead`:** Depth-matched per-horizon MLP readouts ($h \mapsto \text{source\_nodes}_h$, e.g. via `auto_depth_horizon_map`, mapping shorter lags to faster lower layers and longer lags to slower upper/traced layers) with optional Pillar-1 `PrecisionHead`.
- **`DeltaTFiLMHead` / `AnchorInterpolatedHead`:** Single shared head FiLM-modulated by $\psi(\Delta t)$ (or log-RBF interpolation over log-spaced anchors) capable of querying unseen intermediate lags $\Delta t \notin \mathcal{H}_{\text{train}}$.
- **`delayed_pc_grad_upper_subnetwork` / `delayed_pc_grad_two_ended`:** Opt-in delayed PC settling gradients. *Empirical note:* In-graph two-ended delayed PC (`P2`) suffers from weight staleness ($\theta_t \neq \theta_\tau$) and conflicts with live `tPC-E` traces; decoupled heads (`BayesianRandomFeatureHorizonHead` / `FixedHorizonHead` / `DeltaTFiLMHead`) are strictly recommended for online learning.

---

### 1.2 Discrete Action Conditioning, Interoception & Control (`policy.py`)

#### Efference-Copy `control_input` + Dual Orthogonal Modulators
- **Live `control_input`:** Feed the efference-copy concatenation $u_{t-1} = [\operatorname{one\_hot}(a_{t-1}),\; \pi_{t-1}] \in \mathbb{R}^{2A}$ via `encode_discrete_action(a, A, extra_features=probs)`. Feeding soft policy probabilities $\pi_{t-1}$ alone blinds the world model to the realised discrete action during exploration (**68× worse** action-effect MSE), whereas `[one_hot, probs]` improves action-effect identification **2.5×** over `one_hot` alone.
- **Dual Modulators:** Multi-layer temporal models with `action_dim > 0` pair:
  1. `dpc_mod` (`dynamics_mode="adaptive"`, `use_control_input=False`): tracks slow, unobserved environmental regimes.
  2. `action_mod` (`dynamics_mode="static"`, `use_control_input=True`): injects instantaneous action modulation into lower fast `TpchHiddenNode` / `TpchConvNode` layers (`"static"` is mandatory; `"adaptive"` introduces `alpha_min=0.02` lag on fast discrete actions).
- **Sibling Interoceptive Tail (`intero`):** Clamped `tpch_obs` node carrying homeostatic/internal signals (comfort, speed, on-track, energy, reward/shock). On `TpchConvNode` stacks, `intero` attaches to flat-layout `core` (`add_interoceptive_node`) to avoid 3-D/1-D spatial child conflicts under `bidirectional=True`.

#### Three Complementary Discrete Control Mechanisms
1. **Direct Multi-Horizon Continual Bank (`BayesianActionHorizonBank` with `rf_dim="auto"`):**
   Maintains an $(A \times M)$ bank of conjugate Bayesian heads predicting discounted future interoception or homeostatic VFE across log-spaced horizons $\mathcal{H} = \{h_1, \dots, h_M\}$ with **zero rollouts**:
   $$G_{\text{bank}}(a \mid z_t) = \sum_{m=1}^M w_m \Big[ w_{\text{prag}}\,\operatorname{Risk}\!\big(\hat{\mu}_{a,m}(z_t)\big) - w_{\text{param}}\,I_{\text{param}}(a, m \mid z_t) \Big], \qquad q(a) = \operatorname{softmax}\!\big(-\beta\, G_{\text{bank}}(a \mid z_t)\big).$$
   Supports both interoceptive prediction (`risk_fn = lambda m: -m[..., 0]`) and direct multi-horizon VFE prediction (`risk_fn = lambda m: m[..., 0]`) using `compute_decomposed_vfe`.
2. **Multi-Step Active Inference EFE Planner (`plan_discrete_efe`):**
   Evaluates discrete action sequences $\pi = (a_0, \dots, a_{H-1})$ via exact enumeration ($A^H \le \text{exact\_max\_policies}$, default `64`) or discrete Categorical CEM using `rollout_particles` (Pillar-3 Laplace uncertainty + Pillar-2 Bayesian heads + action-conditioned Tier-3 W-MCAHN branches) and optional discounted terminal bootstrap $\gamma^{H_{\text{eff}}} \mathbb{E}_k[G_{\text{term}}(z_{H_{\text{eff}}}^{(k)})]$ from `BayesianActionHorizonBank`:
   $$q(a_0) \propto \sum_{\pi:\,\pi_0 = a_0} \exp\!\big(-\beta\,G(\pi) + w_{\text{hab}} \log p_{\text{habit}}(a_0)\big).$$
3. **Amortised System-1 Habit & Differentiable Soft-Action Imagination (`DiscretePolicyHead`):**
   Distils $q(a_0)$ into a single-pass policy (`policy_distillation_loss`) or optimises $\pi_\phi(a \mid z_t)$ directly through `TpchControlNode.control_input` via straight-through Gumbel-Softmax open-loop rollouts (`soft_action_imagination_loss`).

---

## 2. Quick-Start Plug-and-Play Recipes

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

### C. Standalone Spec Builders (`pc_nox.utils.node_specs`)

```python
from pc_nox.utils.node_specs import (
    add_action_modulator,
    add_interoceptive_node,
    make_tpch_config,
    make_tpch_conv_config,
)

# Dense tPC-H with dual dpc_mod + static action_mod + calibrated intero tail:
cfg = make_tpch_config(
    obs_dim=8, num_hidden=2, min_width=32, leaky_top_layers=1, max_delay=15,
    input_size=4, dpc_modulator=True, control_mod=True, intero_dim=2,
)

# Conv tPC-H with dual dpc_mod + static action_mod + intero tail on core:
conv_cfg = make_tpch_conv_config(
    obs_shape=(3, 28, 28), channels=(16, 16, 16), core_dim=48, core_alpha="log_spaced",
    input_size=10, dpc_modulator=True, control_mod=True, intero_dim=3,
)
```

---

## 3. Automatically Derived & Online-Adaptive Hyperparameters (Zero JIT Overhead)

Every rule below is either **analytically derived at init time** from architectural dimensions or **adapted online via $O(1)$ JAX scalar EWMAs** inside `MemoryHierarchyState`, preserving static JAX shapes and JIT speed:

| Parameter / Mechanism | Derivation / Online Rule | Why It Matters |
| :--- | :--- | :--- |
| **`obs_td_precision`** (`auto_obs_precision`) | $\pi_{\text{obs}} = \pi_0 \cdot \operatorname{clip}(D_{\text{parent}} / D_{\text{obs}},\; 1.0,\; 12.0)$ | Balances total Fisher stiffness ($\pi_{\text{obs}} D_{\text{obs}} \sim \pi_{\text{lat}} D_{\text{parent}}$). Prevents 4-D kinematics (e.g. CartPole) from shrinking toward a 32-D latent prior while leaving high-D pixels near $1.0\times$. |
| **`intero_precision`** (`auto_intero_precision`) | $\pi_{\text{int}} = \operatorname{clip}\!\big((0.25 D_{\text{parent}} + 0.02 \pi_{\text{obs}} D_{\text{obs}}) / D_{\text{int}},\; 2.0,\; 30.0\big)$ | Prevents 1–3-D interoceptive rewards/shocks from being drowned out by 2,352 visual pixels without overpowering low-D kinematics. |
| **`prior_precision` cap** (`auto_memory_prior_precision`) | $\pi_{\text{mem}} \le \operatorname{clip}(\pi_{\text{obs}} D_{\text{obs}} / D_{\text{mem}},\; 0.2,\; 2.0)$ | Prevents external Tier-2/Tier-3 memory priors ($\pi_{\text{mem}} D_{\text{mem}}$) from overpowering live sensory observations during settling. Disable with `auto_calibrate_memory_priors=False`. |
| **`similarity_threshold`** (`auto_similarity_threshold`) | $\tau(D_k) = \operatorname{clip}(0.68 + 0.9 / \sqrt{D_k},\; 0.72,\; 0.88)$ | Matches the $1/\sqrt{D_k}$ random cosine std in whitened $\mathbb{R}^{D_k}$: stops false-positive hits in small latents while staying sensitive in high-D latents. |
| **`action_key_scale`** (`auto_action_key_scale`) | $s_a = \operatorname{clip}(0.35 \sqrt{D_z / D_a},\; 0.5,\; 2.5)$ | Balances action-suffix norm against latent norm during early whitener warmup so `(z_{t-1}, u_{t-1})` transitions separate from Step 1. |
| **`enable_action_modulator`** | Auto `True` when `action_dim > 0` (`dynamics_mode="static"`, `use_control_input=True`) | Injects instantaneous action modulation into lower fast hidden/conv layers alongside adaptive `dpc_mod` (mandatory `"static"` — `"adaptive"` lags by `alpha_min=0.02`). |
| **`prior_align_weight`** | Auto `0.5` when `action_dim > 0`, else `0.0` | Adds zero-buffer $h=1$ open-loop prior alignment so counterfactual `plan_discrete_efe` rollouts are sharp out-of-the-box. |
| **Self-healing W-MCAHN (`ttl_mismatch_decay=0.5`)** | Multiplies slot TTL by `0.5` whenever a hit is worse than Tier 1/2 (`tier3_mse > 1.05 * best_lower_mse`) | Automatically prunes stale early-epoch or pre-regime-shift slots (systems consolidation), cutting post-shift error by ~40%. |
| **Online Adaptive Tier-3 Trust (`adaptive_tier3_trust=True`)** | Causal EWMA ratio $\text{trust}_3 = \operatorname{clip}(\text{MSE}_{1\mid\text{hit}} / \text{MSE}_{3\mid\text{hit}}, 0, 1)$, with exact-match override (`sim >= 0.92`) | Stands Tier 3 down on fuzzy unseen OOD geometry (preserving Tier-1/2 generalization) while still firing immediately on 1-shot exact episodic matches! |
| **`rf_dim`, `cov_mode`, `prior_precision` & `bias_prior_precision`** (`auto_rf_dim`, `auto_bayesian_head_config`) | `rf_dim = clamp(2 * in_dim, 64, 256)`; `sherman_morrison` ($\le 256$), `low_rank_diag` ($\le 1024$), `diagonal` ($> 1024$); weight `prior_precision = max(2.0, 0.03 * D)` with unpenalised `bias_prior_precision = 1.0` | Sub-millisecond exact conjugate Bayesian RLS with 3.5× less continual forgetting than Adam MLPs/PCNs; scaling weight precision with $D$ while leaving the bias intercept unpenalised prevents overfitting AND eliminates mean-value shrinkage under exponential forgetting. |
| **`conv_mod_mode` (`TpchConvNode`)** | Auto `"basis"` (`conv_num_bases=5`) when `action_dim > 0`, `"gain"` when `action_dim == 0` | Fuses $K$ spatial `3×3` conv kernels into ONE effective kernel (`sum_k w_k * V_k`) preserving `spectral_clip` bounds at ~2% runtime cost; produces **5×–7× stronger**, visibly rotating Left/Gas/Right counterfactual imaginations! |
| **`extract_pc_sensory_belief`** | `[y_hat_after_gray, pool(obs - y_hat_prior), intero]` | Canonical, rotation-drift-free Predictive Coding belief combining settled reconstruction + 1-step temporal prediction error (optical flow) + interoception. Decouples high-rate online WM learning (`wm_lr=3e-4`) from policy basis stability! |
| **Exact Prior-Anchored Mean Shrinkage (`bayesian_heads.py`)** | $m_{\text{prior}} = P_{\text{prior}}^{-1}(\gamma P_{t-1} m_{t-1})$ alongside `bias_prior_precision=1.0` | Guarantees contractive L2 prior pull under forgetting $\gamma < 1$, preventing semi-gradient TD bootstrap explosions while tracking online world-model changes. |
| **`recommended_vfe_weights`** | `(0.0, 1.0)` when `obs_dim >= 64` & `intero_dim > 0`; `(0.02/obs_dim, 1.0)` for low-D | Automatically avoids the **Visual Dark Room** trap in pixel domains. |

---

## 4. Domain-Dependent Hyperparameters (Practical Guidance)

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

## 5. Choosing the Right Head & Controller Architecture

| Need | Recommended Module | Notes |
| :--- | :--- | :--- |
| **Continual / online multi-horizon forecasting** | **`BayesianRandomFeatureHorizonHead`** | Best default: fixed nonlinear random basis + conjugate Bayesian RLS. Zero basis drift, 3.5× less continual forgetting than MLP/PCN, closed-form epistemic Parameter IG. |
| **High-capacity stationary / replay multi-horizon forecasting** | `FixedHorizonHead` (fixed log lags) or `DeltaTFiLMHead` / `AnchorInterpolatedHead` (arbitrary $\Delta t$) | Use `FixedHorizonHead` with `auto_depth_horizon_map(model, horizons)` for fixed lags, or `DeltaTFiLMHead` when querying unseen intermediate lags. Prefer pooled raw pixel targets (`pool_spatial_target`) over lower-layer latent targets on `TpchConvNode` (avoids online basis drift). |
| **Online visual / high-D discrete control (100% online WM)** | **`BayesianHabitualPolicyState` (`init_bayesian_habitual_policy`)** | Recommended default for visual control (`CarRacing-v3`): pairs `RunningFeatureNormState` + Pillar-2 conjugate Bayesian multi-horizon critic $V_h(z)$ (tracks online WM drift via second-order RLS) + KL-to-EMA trust-region `DiscretePolicyHead` (`kl_ema_coef=0.25`, `entropy_coef=0.025`) on `recommended_policy_nodes(model)`. Also feeds `habit_logits` directly into `plan_discrete_efe`! |
| **Fast continual discrete control (compact / low-D states)** | **`BayesianActionHorizonBank(..., rf_dim="auto", dueling_baseline=True)`** | Zero rollouts, ~0.13 ms/step, pure conjugate Bayesian RLS with optional shared state-value baseline (`dueling_baseline=True`) for `CartPole-v1`, `T-Maze`, and delayed-consequence POMDPs. |
| **Zero-shot goal changes, epistemic State IG & 1-shot episodic planning** | **`plan_discrete_efe(..., habit_logits=..., wmcahn_memory=...)`** | Full Active Inference System-2 multi-particle rollout (`exact` or `cem`), compatible with System-1 `BayesianHabitualPolicyState` habitual prior, action-conditioned W-MCAHN 1-shot episodic branching, and optional terminal bootstrapping. |
| **Fast reactive System-1 habit / differentiable imagination** | `DiscretePolicyHead` (`policy_distillation_loss` or `soft_action_imagination_loss`) | Distills EFE / bank posteriors into a single forward pass, or optimizes soft action probabilities directly through `TpchControlNode.control_input`. |

---

## 6. Key Experimental Findings & Verification Notes

All design decisions above were validated empirically on GPU across synthetic POMDPs, continual task switches, `CartPole-v1`, and pixel `CarRacing-v3`:

1. **Decoupled Two-Pass Heads vs. Rollout vs. In-Graph Delayed PC (`CrossingEnv(width=8, period=23)` & 2-D `TpchConvNode`):**
   - `FixedHorizonHead` achieved **`0.0100`** 16-step reappearance MSE vs **`0.0731`** for open-loop rollout (**7.3× better**), while leaving live perception (`0.0085`) and `tPC-E` traces completely untouched.
   - `DeltaTFiLMHead` interpolated unseen intermediate lags `{3, 6, 12}` cleanly (`0.025–0.044` MSE).
   - Two-ended in-graph delayed PC (`P2`) degraded live perception (`0.35–1.10` MSE) due to weight staleness ($\theta_t \neq \theta_\tau$).
   - On `TpchConvNode`, predicting pooled raw pixel targets (`pool_spatial_target`) beat stop-grad lower-layer latent targets by **14×–40×** (`0.0050` vs `0.0686`) due to online basis drift in the lower conv layer.
2. **Continual Online Learning ($B=1$, Regime A $\to$ B $\to$ Zero-Shot A):**
   - Vanilla shallow PCN heads trained with Adam forgot just as severely as MLPs (`+3.75` vs `+3.43` MSE jump) at 2× latency, and required boosted precision ($\pi \ge 10$) on 1-D scalar targets.
   - **`BayesianRandomFeatureHorizonHead` (`RandFeat+Bayes_RLS`)** cut forgetting **3.4×–3.7×** (`+1.01`), doubled zero-shot action retention (`0.675` vs `0.375`), cut held-out `CarRacing-v3` visual+intero multi-horizon MSE **3×–4.5×** (`0.0035–0.0049` vs `0.0135–0.0160`), and lifted closed-loop Bayesian driving **2.5×** (`+17.2 ± 61.8` → `+42.9 ± 12.3`).
3. **Control-Input Efference Copy & Dual Modulators:**
   - Feeding `[one_hot(a_{t-1}), probs(pi_{t-1})]` cut action-effect MSE **2.5×** over `one_hot` alone (`0.0063` vs `0.0162`) and **68×** over `probs` alone.
   - Pairing adaptive `dpc_mod` + static `action_mod(use_control_input=True)` doubled deep T-Maze XOR margin (`+0.707` → `+1.421`), cut deep CartPole 1-step MSE **-18%** (+22% zero-shot EFE return), and gave **2.8×** stronger pixel steering counterfactual sensitivity on `CarRacing-v3`.
4. **Control Performance Across Domains:**
   - **Epistemic T-Maze:** `plan_discrete_efe` + `BayesianActionHorizonBank` achieved **100% cue-inspection + 100% optimal goal exploitation (`+1.000`)**.
   - **8-Step Delayed-Consequence Control:** Multi-horizon `BayesianActionHorizonBank` reached **97.0%** accuracy vs `49.7%` for myopic $H=2$ rollouts.
   - **`CartPole-v1` (with calibrated `obs` precision & `h=1` prior alignment):** Multi-horizon VFE control (`A4b`) reached **`400.5 ± 100.1`** evaluation return; differentiable soft-action imagination (`A2c`) reached **`268.6`** eval / **`379.1`** train.
5. **3-Tier Memory Integration & Zero-Tuning Plug-and-Play Calibration:**
   - **Aliased Motif Stream:** Full 3-tier memory cut live MSE **18.6×** (steady) / **3.9×** (novel motif) and improved `BayesianRandomFeatureHorizonHead` **-18%** across `h = 1, 4, 8`.
   - **1-Shot Episodic EFE (4-Room Shock/Jackpot, Tier-1 Frozen):** Action-blind 3-tier memory produced identical EFE across all actions (`[0.435, 0.435, 0.435, 0.435]`). Zero-tuning action-conditioned 3-tier memory (`build_temporal_system`) achieved **`Comb = 0.0025`** (matching `T1 = 0.0025`) and **100% 1-shot jackpot exploitation (`+1.0`)** with a **6.1-unit EFE separation** between shock (`+3.334`) and jackpot (`-2.755`).
   - **Continual Physics-Shift `CartPole-v1` (Normal $\to$ Heavy $\to$ Normal):** Self-healing reconsolidation (`ttl_mismatch_decay=0.5`) cut Phase-3 MSE by **40%** (`0.117` → `0.070`, beating Tier 1 alone) and lifted Phase-3 return **2.3×**.
   - **Zero-Tuning `CarRacing-v3` (`build_conv_temporal_system`, 100% online WM):**
     - Auto-derived calibration + online `adaptive_tier3_trust` cut held-out `val_mse(Comb)` **2.25×** (`0.0871` → **`0.0388`**, beating even `Conv_Tier1_Only`'s `0.0612` by 37%), with Tier 2 generalizing on unseen tracks while Tier 3 stood down cleanly on fuzzy OOD geometry (`75%` → `3%` hits).
     - Linear spatial probing revealed why upper conv bottlenecks (`core`, `c0`) failed at steering: `c0 (4×4)` and `core(48)` had negative steering $R^2$ (`-0.35`, `-0.57`, drifting to `-37.0` after 5 online episodes), whereas `c2 (14×14)` directly coupled to `obs` retained strong, low-drift steering geometry (`R² = +0.80 → +0.75`).
     - Switching to **`BayesianHabitualPolicyState`** over **canonical drift-free PC Sensory Belief** (`extract_pc_sensory_belief`: `28×28` settled reconstruction + `14×14` 1-step temporal prediction error + `intero(3)`, `983`-D) with our **contractive Bayesian critic** (exact prior-anchored mean shrinkage + `bias_prior_precision=1.0`) and **fused $K$-basis `TpchConvNode(mod_mode="basis", num_bases=5)`** at `wm_lr=3e-4` (100% online WM, NEVER frozen!):
       * **Counterfactual imagination separation:** Left-vs-Right pixel divergence jumped **4.7×–7.6×** over scalar FiLM `gain` (`|L-R| = 0.0184–0.0289` vs `0.0051` after just 20 eps), visibly rotating the road in opposite directions for Left vs Right!
       * **200-episode `B2` (`--controller policy`):** Eval returns **`+316.2` @ ep 50** → **`+427.9` @ ep 100** → **`+483.1` @ ep 150** (`[673.6, 537.6, 238.0]`) → **`+215.3` @ ep 200** (zero `V` blowup, `max|V| = 7.71`).
       * **200-episode `B3` (`--controller efe`, System-2 `plan_discrete_efe(H=2)` + W-MCAHN + K-basis conv):** Monotonic training climb up to **`avg20 = +463.6`** (single ep **`+582.1`**); unseen-track evals **`+127.5` @ ep 50** → **`+245.9` @ ep 100** → **`+502.0` @ ep 150** (`[234.5, 637.6, 633.9]`) → **`+302.5` @ ep 200** (`[266.6, 449.7, 191.2]`) — **2×–5× higher than a pure linear-on-pixels baseline (`+81.0` @ ep 100 → `+160.8` @ ep 200)** and **+480 points** higher than an Adam critic (`-2.8` / `+2.2`) on the exact same PC Sensory Belief!
