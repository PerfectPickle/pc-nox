# SOMA: State-space Oscillatory Memory & Agency (`pc_nox.models.soma`)

**SOMA** is a lean, fractal, online-first ($B=1, T=1$) continual learning and Active Inference framework built in pure JAX / Equinox (`ModelBase` subclass, `model_type="soma"`).

It is designed as a **scale-agnostic dynamical primitive**—every state and module is a static-shape, `jit`/`scan`/`vmap`-compatible Equinox PyTree so the exact same verified math scales seamlessly across three distinct agentic roles and timescales:
- **Macro Generative Belief Network ($D = 32\text{--}512$):** Multimodal latent world modeling (consuming raw vectors, PBN Online-SIGReg latents, or frozen/adapted pretrained embeddings such as DINOv3 + proprioception), episodic memory, and counterfactual Active Inference planning.
- **Meso Synapse / Routing Mixer:** Continual cross-unit coupling protected against drift and plasticity collapse.
- **Micro Agentic Neuron Units ($D = 1\text{--}8$, `jax.vmap`-able across $N$ heterogeneous units):** Self-contained cellular/neuronal agents predicting local synaptic pre-activations and minimizing local VFE/EFE at private timescales.

---

## Core Architecture & Mathematics

SOMA combines four tightly integrated, mathematically verified pillars—each doing only the single job it mathematically dominates:

### 1. Direct-Rotation Complex-Oscillatory Delta-SSM ([ssm.py](file:///var/home/wilfred/Repos/ai/pc-nox/pc_nox/models/soma/ssm.py))
Maintains a complex state matrix $\mathbf{H}_t \in \mathbb{C}^{M \times P}$ (stored in float32 as `(h_re, h_im)`) directly in rotating coordinates (avoiding Mamba-3's cumulative-phase RoPE drift over infinite lifelong streams):

$$\mathbf{H}_t = \underbrace{\big(I - \eta_t \hat{\mathbf{k}}_t \hat{\mathbf{k}}_t^\dagger\big)\big(\alpha_t \odot e^{i\Delta_t \boldsymbol{\theta}_t} \odot \mathbf{H}_{t-1}\big)}_{\mathcal{T}_t(\mathbf{H}_{t-1})\;(\text{strictly non-expansive})} + \beta_t\,e^{i\Delta_t \boldsymbol{\theta}_t} \odot (\mathbf{k}_{t-1}\mathbf{x}_{t-1}^\top) + \gamma_t\,(\mathbf{k}_t \mathbf{x}_t^\top)$$

where:
- **Underdamped complex rotations** ($\boldsymbol{\theta}_t \in \mathbb{R}^M$, default `max_omega = 2*pi`) provide 2nd-order oscillatory physics ($\ddot{H} + 2a\dot{H} + (a^2+\nu^2)H = U$), exact cyclic state tracking (Parity / Mod-$m$), and bounded state norms under persistent forcing ($\|\mathbf{H}_\infty\| \le \|u\|/|1 - \alpha e^{i\theta}|$).
- **Exponential-trapezoidal discretization** ($\alpha_t = e^{-\Delta_t a_t}$, $\beta_t = (1-\lambda_t)\Delta_t\alpha_t$, $\gamma_t = \lambda_t\Delta_t$, $a_t \ge a_{\min} > 0$) gives $O(\Delta t^3)$ local error, irregular $\Delta t > 0$, and removes external `Conv1d`.
- **Selective Complex Delta-Rule erasure** ($\|\hat{\mathbf{k}}_t\|_2 \le 1$, $\eta_t \in [0, 1]$) preserves strict BIBO stability while enabling 1-shot selective overwrite of flipped key–value associations without wiping orthogonal memories.
- **Exact $O(1)$ Markov snapshots** `SsmState(h_re, h_im, u_prev, has_prev)` clone cleanly across $K$ parallel imagination branches (with MIMO rank-$R$ tensor-core support).
- **Zero-BPTT local online eligibility traces (`step_with_traced_grad`):**
  - `"exact_rtrl"`: 100% exact online RTRL matching full-sequence BPTT to float32 machine precision (`< 2e-4`) across every recurrent parameter (ideal for compact latent models & Agentic Neuron Units).
  - `"fast_local"`: $O(M(P + R D_{\text{in}}))$ compact online traces with exact infinite-horizon RTRL for `(w_x, b_x, a_base, w_a, theta_base, b_theta, w_theta, b_eta)` and local 1-step trapezoidal VJP for the remaining key/readout projections.

### 2. Robust Closed-Form gHGF Volatility vs. Noise Meta-Filter ([ghgf.py](file:///var/home/wilfred/Repos/ai/pc-nox/pc_nox/models/soma/ghgf.py))
A compact $K$-channel ($K \in [1, 32]$) closed-form Bayesian meta-filter combining Weber et al. (2026) gHGF message passing with **Mehra's exact lag-1 autocovariance separation**:
$$\mathbb{E}[(\Delta u_t)^2] = \Omega + 2\sigma_u^2, \qquad \mathbb{E}[\Delta u_t \cdot \Delta u_{t-1}] = -\sigma_u^2$$
with Fisher-floored strictly positive precisions ($\pi \in [\pi_{\min}, \pi_{\max}]$—zero negative-precision crashes or $10^{13}$ blowups). It emits bounded meta-control signals:
- **Regime Shift (VOPE $\uparrow$):** boosts `plasticity_gain`, raises `kalman_gain`, relaxes the slow-EMA continual anchor (`anchor_relax`), and raises `deliberation_drive`.
- **Noisy TV / Sensor Corruption (NOPE $\uparrow$):** suppresses `plasticity_gain < 1` (preventing weight corruption), drops `kalman_gain` (relying on prior), and keeps the continual anchor stiff.
- Includes an optional lazy `make_pyhgf_volatility_noise_step` interop adapter directly wrapping the installed `pyhgf` library (`Network(volatility_updates="unbounded")`).

### 3. Continual Anchor, Regenerative Plasticity & Coverage Snippet Replay ([continual.py](file:///var/home/wilfred/Repos/ai/pc-nox/pc_nox/models/soma/continual.py))
- **`SlowEmaAnchorState`:** Tracks true accumulated squared-gradient Fisher importance $\Omega_i$ (not step displacement), pulls important weights proximally toward a slow semantic twin $\theta_{\text{slow}}$ modulated by gHGF `anchor_relax`, applies gentle regenerative pull toward initialization $\theta_0$ (preventing dead-unit / zero-saddle plasticity loss), and supports `functional_anchor_loss` to pin latent coordinates on replayed inputs.
- **`SnippetReplayBuffer`:** Stores contiguous trajectory snippets `(obs_{t-1}, action_{t-1}) -> z_t` of length $L$ with **zero unconditional TTL evaporation**, unbiased reservoir + surprise coverage, and **joint `(key, outcome)` deduplication** so multimodal forks are never blurred into averages.

### 4. Stochastic Ensemble World Model, Disentangled Latent EFE & CRN Planners ([world_model.py](file:///var/home/wilfred/Repos/ai/pc-nox/pc_nox/models/soma/world_model.py))
- **`SomaModel`:** Wraps `OscillatoryDeltaSSM` with an $E$-member ($E \ge 2$) bootstrapped heteroscedastic ensemble predicting $(\hat{z}_{t+1}^{(e)}, \hat{\sigma}_{z}^{2,(e)}, \hat{\iota}_{t+1}^{(e)}, \hat{\sigma}_{\iota}^{2,(e)})$ and drives open-loop imagination phase from **known actions** (preventing observation-error phase decoherence).
- **Latent EFE (`compute_soma_efe`):** Variance-aware pragmatic risk (includes both epistemic + aleatoric variance), Noisy-TV-safe latent BALD IG $\frac{1}{2}\mathrm{mean}\log(1 + \sigma^2_{\text{ep}}/(\sigma^2_{\text{alea}} + \epsilon))$, and zero double-counted ambiguity.
- **Planners & Habit Distillation:** `plan_soma_discrete_efe` uses exact enumeration or **stratified-by-$a_0$ CRN CEM** (eliminating duplicate-counting bias); `plan_soma_continuous_efe` uses bounded **CRN-MPPI**; `distill_efe_to_habit` distills System-2 EFE posteriors into an EMA KL-regularized `SomaDiscreteHabit`.

### 5. Multimodal PBN + SOMA Integration ([pbn_bridge.py](file:///var/home/wilfred/Repos/ai/pc-nox/pc_nox/models/soma/pbn_bridge.py))
Cleanly separates **spatial/sensory perception** from **temporal dynamics, continual memory, and agency** without altering `PredictiveBrainNetwork` or `GraphModel`:
- **Sensory gHGF Gate (Pre-Update):** Runs a compact $K$-channel gHGF meta-filter on PBN's prior visual prediction error *before* PBN's gradient step. During visual static / Noisy-TV bursts, `pbn_plasticity_gain` drops and PBN's Fisher continual anchor stiffens to shield early convolutional filters; during real visual regime shifts (e.g. `domain_randomize=True`), `pbn_plasticity_gain` boosts and the anchor relaxes.
- **Local-Gradient Visual Frontend (`PredictiveBrainNetwork`):** Online $B=1, T=1$ Conv+Dense hierarchy with Online-SIGReg isotropic latent regularization and `dpc_cgc` e-prop eligibility traces compresses high-dimensional frames $(3, H, W)$ into compact RMS-normalized top-level latents $z_{\text{pbn}}$, optionally concatenated with `extra_modal` streams (proprioception, DINOv3 embeddings, audio, etc.).
- **Temporal Dynamics & Agency (`SomaModel`):** Consumes `[z_pbn, extra_modal]` in latent space for complex oscillatory state tracking, heteroscedastic ensemble rollout, snippet replay, and CRN-MPPI / discrete-CEM Active Inference planning (`plan_pbn_soma_discrete_efe`, `plan_pbn_soma_continuous_efe`).

---

## Quick Start

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from pc_nox.models.soma import (
    SomaConfig,
    SomaEfeWeights,
    SomaModel,
    init_soma_runtime,
    plan_soma_discrete_efe,
    soma_online_step,
)

cfg = SomaConfig(obs_dim=16, action_dim=4, intero_dim=2, num_modes=8, state_channels=16)
model = SomaModel(cfg, key=jr.PRNGKey(0))
optim = optax.adamw(3e-3, weight_decay=1e-4)
rt = init_soma_runtime(model, optim)

step_fn = jax.jit(
    lambda m, r, o, a, i, k: soma_online_step(m, r, o, optim, action_prev=a, intero_t=i, key=k)
)

for t in range(50):
    obs_t = jr.normal(jr.PRNGKey(t), (16,))
    plan = plan_soma_discrete_efe(
        model, rt.ssm_state, rt.prev_z,
        num_actions=4, horizon=3,
        intero_preference=jnp.array([1.0, 0.0]),
        weights=SomaEfeWeights(risk=1.0, ambiguity=0.25, epistemic_ig=1.5),
        key=jr.PRNGKey(1000 + t),
    )
    act = jax.nn.one_hot(plan.best_action, 4)
    model, rt, metrics = step_fn(model, rt, obs_t, act, jnp.array([0.5, 0.0]), jr.PRNGKey(2000 + t))
```

---

## Verified Fundamental Benchmark Summary

Run `python examples/soma/benchmark_soma_fundamentals.py` (GPU verified):

| Benchmark | SOMA Result | Ablation / Baseline | Verified Property |
| :--- | :---: | :---: | :--- |
| **1. Online Parity w/ `<BOS>` (Zero BPTT)** | **`100.0%`** (`exact_rtrl`) | `52.5%` (Real-only SSM) | Underdamped complex rotation learns exact cyclic phase tracking online |
| **2. Non-Stationary Key–Value Fact Flip** | Flipped proj **`+0.715`**, MSE **`0.0202`** | Pure additive: **`+0.001`**, MSE `0.2497` | Selective Delta-Rule erasure cuts overwrite MSE **12.4×** with untouched keys MSE `0.0028` |
| **3. gHGF Volatility vs. Noisy-TV Burst** | Shift: `plast=2.50, K=1.00, relax=1.00`<br>Noisy TV: `plast=0.80, K=0.43, relax=0.23` | Stock `pyhgf`: `mu_v` higher on Noisy TV (`+1.72`) than Shift (`+1.15`), `K=0.27 vs 0.25` | **3.1×** lower plasticity & **4.3×** stiffer anchor on Noisy TV vs. Regime Shift |
| **4. Conflicting Same-Subspace Continual (`A -> 800B -> A`)** | `TaskA: 0.0829 -> 0.1166` (`1.41×`), `TaskB: 0.1141` | Unanchored Adam: `0.0829 -> 0.1398` (`1.69×`), `TaskB: 0.1123` | **41% less forgetting delta** with zero loss of Task-B plasticity |
| **5. Dark Room + Noisy TV + Goal Room EFE** | Late40: **`[Dark=0, TV=0, Goal=40]`**, `Habit -> Goal` | Pragmatic-only: `[Dark=40, TV=0, Goal=0]`, `Habit -> Dark` | Escapes Dark Room via BALD IG, refuses Noisy TV trap, converges 100% to Goal |

---

## Verified Delayed-Credit & Scaling Summary (Zero BPTT)

Run `python examples/soma/benchmark_soma_delayed_credit.py` (GPU verified; every task receives supervision **only** at the final tick $t=L-1$, with zero BPTT):

| Benchmark | `exact_rtrl` | `fast_local` | Real-Only SSM | $T=1$ Truncated | Verified Property |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1A. End-of-Sequence Parity ($L=6$)** | **`100.0%`** | **`100.0%`** | `47.0%` | `50.0%` | Input-dependent phase rotation traces carry credit across silent steps |
| **1B. End-of-Sequence Mod-3 ($L=6$, 3-class)** | **`100.0%`** | **`88.0%`** | `42.0%` | `78.0%` | Exact cyclic 3-state tracking via complex rotations without BPTT |
| **1C. Delayed T-Maze ($G=16$, zero BPTT)** | **`95.0%`** | **`77.5%`** | — | `65.0%` | Non-Markovian cue retention across 16 distractor steps (`exact_rtrl` traces key projection $\mathbf{W}_k$ directly) |

### Single-Tick GPU Scaling Profile (`step_with_traced_grad`, CUDA)

| Scale / Role | Dimensions $(D_{\text{in}}, M, P)$ | `fast_local` Latency | `fast_local` Trace RAM | `exact_rtrl` Latency | `exact_rtrl` Trace RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Micro ANU** | `(4, 4, 4)` | `0.037 ms/tick` | `1.4 KB` (`360` floats) | `0.083 ms/tick` | `13.2 KB` (`3,392` floats) |
| **Small Latent** | `(16, 8, 12)` | `0.032 ms/tick` | `19.1 KB` (`4,880` floats) | `0.090 ms/tick` | `520.5 KB` (`133,248` floats) |
| **Macro Latent** | `(64, 16, 32)` | `0.044 ms/tick` | `296.1 KB` (`75,808` floats) | — | — |
| **Wide Latent** | `(128, 24, 48)` | `0.055 ms/tick` | `96.2 KB` (`24,624` floats) | — | — |

---

## Verified Online CarRacing-v3 (`PBN + SOMA`) Benchmark

Run `python examples/soma/carracing_pbn_soma_active_inference.py --episodes 50 --eval-every 25 --log-every 5 --noisy-tv-start 26 --noisy-tv-end 35 --domain-shift-ep 36` (online $B=1, T=1$, 271,718 total params: `PBN=177,684 + SOMA=94,034`, less than half of `GraphModel`'s 510K–600K):

| Phase | Metric | Observed Result | Notes |
| :--- | :--- | :---: | :--- |
| **Clean Online Driving (`ep 1–25`)** | Unseen-track Eval (`ep 25`, 3 tracks) | **`+208.8`** (`[80.6, 298.1, 247.7]`) | `val_rgb_mse = 0.0080`, `soma_lat_mse = 0.0713` |
| **Noisy-TV Static Burst (`ep 26–35`, $\sigma=0.35$)** | Sensory gHGF `pbn_plasticity_gain` | **`1.13 -> 1.04`** (down from `1.68`) | Suppresses PBN plasticity despite 18× higher pixel MSE (`0.086`) |
| **Domain-Randomized Shift (`ep 36–50`)** | Sensory gHGF `pbn_plasticity_gain` | **`1.93 -> 1.96`** (~1.9× higher than static) | Boosts plasticity on real track-color shift; `soma_mse` drops to `0.0137` |
| **Post-Stress Retention (`ep 50`, orig tracks)** | Unseen-track Eval (`ep 50`, 3 tracks) | **`+93.5`** (`[8.3, 168.2, 104.1]`) | `soma_lat_mse` **improved** (`0.0713 -> 0.0323`); PBN `val_rgb_mse` drifted (`0.0080 -> 0.0326`) because PBN has no pixel replay buffer |

> [!NOTE]
> **Honest limitation observed:** SOMA's latent dynamics retained and improved accuracy (`0.0713 -> 0.0323`) across both the Noisy-TV burst and `domain_randomize=True` shift thanks to latent snippet replay + Fisher anchoring, whereas PBN's raw pixel decoder drifted (`0.0080 -> 0.0326`) because PBN relies solely on weight anchoring without pixel-space replay. For long-horizon visual continual learning, pairing SOMA with a frozen pretrained backbone (e.g. DINOv3) or adding PBN latent-to-pixel replay is the natural next step.
