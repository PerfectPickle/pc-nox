# Agentic & 3-Tier Memory Fusions for Predictive Brain Networks (PBN)

This document details the online continual-learning, memory, uncertainty, and Active Inference extensions fused into `PredictiveBrainNetwork` (`pc_nox.models.pbn`) while strictly preserving PBN's **single-pass $\mathcal{O}(1)$ execution**, **exact cross-level local gradients**, and **Online SIGReg** compatibility.

---

## 1. Posterior-Slot Memory Cells (`pc_nox.models.pbn.memory`)

PBN's architecture naturally places a recurrent memory cell on the posterior skip pathway of every level $l$. Four agentic/continual memory cells are registered in `MEMORY_REGISTRY`:

### 1.1 Multi-Timescale DPC-Modulated CGC (`"dpc_cgc"`, `DpcGatedCell`)
Extends PBN's Continuous Gated Cell with three mechanisms adapted from `tPC-H`, `DPC`, and `tPC-E`:
1. **Log-Spaced Multi-Timescale Gate Biases (`auto_cgc_gate_biases`):**
   Initialises per-unit update rates $\alpha_k$ geometrically across $[1/\max(H_{\max}, 2),\; 0.95]$ via $b_{g, k} = \operatorname{logit}(\alpha_k)$ so memory units span effective time constants $\tau_k = 1/\alpha_k \in [1, H_{\max}]$ from tick 0.
2. **BIBO-Stable DPC Multiplicative Transition Modulation + Direct Action Efference:**
   Drives a `HyperNet` from `control_input` $u_t$ (or self-context when `action_dim == 0`) to modulate $h_{t-1}$ via `"gain"` (rank-agnostic FiLM), `"low_rank"`, or `"basis"` (`ModulatedLinear`). To guarantee strict Lyapunov/BIBO stability across arbitrary horizons:
   $$\text{keep}_t = \operatorname{clip}\!\big((1 - g_t) \odot m_t,\; 0,\; 0.995\big), \qquad h_t = \text{keep}_t \odot h_{t-1} + g_t \odot \big(W_{\text{in}} e_t + b_{\text{in}} + W_c u_t\big)$$
   plus a zero-initialised direct action efference residual $W_{\text{eff}} u_t$ added to the memory output so 1-step kinematic control receives $\mathcal{O}(1)$ gradient from tick 1 without perturbing initial dynamics.
3. **Exact Local e-prop / tPC-E Eligibility Traces (`enable_eligibility_traces=True`):**
   Tracks local recurrent eligibility traces on `(w_in, b_in)` at strictly $T=1$ online cost:
   $$E_{W, t} = (1 - \bar{g}_t) E_{W, t-1} + \bar{g}_t \otimes \bar{e}_t, \qquad \nabla_{W_{\text{in}}} \mathcal{L}_l^{\text{e-prop}} = \left(\frac{\partial \mathcal{L}_l}{\partial h_t}\right) \odot E_{W, t}$$
   extracted in a single backward pass via a zero-valued additive `dh_probe` on `w_out`, preserving exact zero cross-level gradient leakage.

### 1.2 Embedded Temporal `GraphModel` Slot (`"tpch_memory"`, `TpchGraphMemoryCell`)
Embeds a compact internal temporal `GraphModel` (`tpch_control` with `log_spaced_alphas` $\to$ optional `tpch_hidden` $\to$ `tpch_obs`, with `input_size = action_dim`) directly inside a PBN level's memory slot. On each tick, the internal `GraphModel` performs stop-gradiented local PC settling (`settle_scan`), emits its local M-step VFE as an auxiliary level loss (`level_l/mem_aux`), and adds its predictive rollout residually to the PBN posterior pathway.

### 1.3 In-Slot Titans + HOPE Continuum Neural Memory (`"titans_slot"`, `TitansHopeMemoryCell`)
Embeds `pc_nox.memory.titans_hope.TitansHopeMemoryState` (multi-frequency CMS `(1, 4, 16)` with Titans surprise-momentum and adaptive forgetting) directly inside `PbnState.memories[l]`. Adapts fast neural weights 100% online at test time with zero outer backprop.

---

## 2. Heteroscedastic Precision, Interoception & Sensory Error Highways

- **Heteroscedastic & Attentional Precision (`enable_precision=True`):**
  Each level $l$ owns a smoothly bounded `PrecisionHead` predicting $\log \hat{\pi}_l^{(t)} \in [\log \pi_{\min}, \log \pi_{\max}]$ at `"unit"`, `"channel"`, or `"scalar"` granularity, replacing plain MSE with the exact heteroscedastic Gaussian VFE:
  $$\mathcal{L}_l^{\text{prior}} = \frac{1}{2}\,\mathbb{E}\!\left[\gamma_l \odot \left(\hat{\pi}_l^{(t-1)} \odot \big(z_l^{(t)} - \hat{z}_l^{(t-1)}\big)^2 - \log \hat{\pi}_l^{(t-1)}\right)\right]$$
  where optional top-down `attention_gains` $\gamma_l$ modulate per-level/per-unit salience.
- **Stop-Gradiented Sensory Error Highways (`highway_alpha > 0`):**
  PBN analogue of Highway Error Propagation (HEP): projects the detached sensory prediction error $e_0^{(t)} = \operatorname{sg}(x_t - \hat{x}_t)$ through fixed variance-preserving random projections $V_l \sim \mathcal{N}(0, 1/d_0)$ into upper-level posteriors $q_l^{(t)} \leftarrow q_l^{(t)} + \alpha_{\text{hw}} \tanh(V_l \bar{e}_0^{(t)})$, grounding deep levels ($L \ge 4$) in sensory surprise with **exact zero cross-level gradient leakage**.
- **Multi-Scale Detached Interoceptive Readout (`intero_dim > 0`, `intero_source="multi_scale"`):**
  Linear homeostatic head calibrated via `auto_pbn_intero_precision`. Under `intero_source="multi_scale"` (default in `make_agentic_pbn_config`), it concatenates spatially averaged detached posteriors from lower levels $\operatorname{sg}(\bar{q}_{0..L-2}^{(t)})$ with the top posterior $\bar{q}_{L-1}^{(t)}$ — giving homeostatic predictions immediate fine spatial cues (e.g. road-under-hood fraction) plus slow context with **zero cross-level gradient leakage**.
- **Checkerboard-Free Conv Upsampling & Auto Channel Precision:**
  Spatial 3-D conv decoders default to `conv_decoder_kind="conv_upsample"` (nearest-neighbour upsampling + stride-1 conv, eliminating 2×2 `ConvTranspose2d` checkerboards and cutting CarRacing RGB MSE by 43%), and `precision_granularity="auto"` resolves to `"channel"` for 3-D feature maps (4.5× fewer parameters than per-pixel `"unit"` precision).

---

## 3. Unified 3-Tier PBN Memory Hierarchy (`pc_nox.models.pbn.memory_hierarchy`)

`build_pbn_system` composes a plug-'n-play 3-tier Complementary Learning Systems stack:

1. **Tier 1 (`PredictiveBrainNetwork` + Online SIGReg):** Fast $\mathcal{O}(1)$ local-gradient world model whose Online SIGReg regulariser drives latents toward isotropic $\mathcal{N}(0, I)$, naturally pre-whitening associative keys.
2. **Tier 2 (`TitansHopeMemoryState` + Prior-Anchored Bayesian RLS Readout):** Multi-frequency CMS neural memory mapping de-aliased keys $k_{t-1} = [z_{t-1},\; h_{t-1},\; s_u u_{t-1}]$ to $z_t$, paired with a zero-windup prior-anchored `BayesianLinearHeadState` reconstructive readout $z_t \mapsto \hat{x}_t$ for zero-lag sensory decoding.
3. **Tier 3 (`WhitenedSequenceMemoryState` + DP-PAM):** 1-shot episodic sequence tape caching raw sensory anchors `obs_vals` for exact 1-shot sensory recall (`attn @ obs_vals`), DP-means novelty gating & adaptive working budget, PAM temporal co-occurrence spreading + low-surprise CLS replay into Tier 2, TTL mismatch decay, and single-pass `refresh_pbn_memory_hierarchy` drift refresh.

Key stability & analytical calibration invariants:
- **Pre-Injection Packing + Non-Expansive RMS Guard:** Tier-2/Tier-3 pack pre-injection `memory_outputs[l]` (plus `memories[l]` in the query key for temporal de-aliasing of `A -> B -> C -> B -> D`), and `PbnLevel.decode_step` enforces an RMS norm guard on injected `memory_priors` so $\|q_{\text{blended}}\|_2 \le \|q\|_2$ (preventing feedback amplification).
- **SIGReg-Matched Whitening Ridge (`whiten_ridge=0.5`) & Threshold:** Because Online SIGReg already produces unit-variance isotropic keys, `whiten_ridge=0.5` provides Bayesian shrinkage toward $\Sigma_0 = I$ during early 1-shot passes ($N < D_k$), paired with:
  $$\tau_{\text{PBN}}(D_k) = \operatorname{clip}\!\left(0.30 + \frac{1.0}{\sqrt{D_k}},\; 0.40,\; 0.62\right)$$
- **RL Transition Action Timing (`control_timing="transition"`) & Train/Eval Parity:**
  Both `make_online_tick` and `PbnMemoryHierarchyConfig` support `control_timing="prev_step"` (default, where `control_input` at tick $t$ is $u_t$ taken at $x_t$) and `control_timing="transition"` (standard RL / Active Inference convention where `control_input` arriving alongside $x_t$ is $u_{t-1}$ that caused $x_{t-1} \to x_t$). The frozen/eval (`opt_state=None`) path in `make_pbn_hierarchy_step` uses the exact same 2-step `state_mid` carry as `make_online_tick`, guaranteeing bit-identical `pbn_state`, `tier1_mse`, and zero double-feeding during `rollout_pbn_imagination`.
- **1-Flag Optional Extensions:** `enable_product_key=True` (Tier-2.5 $\mathcal{O}(\sqrt{N})$ sparse semantic memory) and `enable_stratified_novelty=True` (bottom-vs-top ART vigilance plasticity guard).

---

## 4. Multi-Horizon Forecasting, Imagination & Active Inference EFE (`pc_nox.models.pbn.agentic`)

- **Continual Multi-Horizon Forecasting (`PbnMultiHorizonState`):** Pure-JAX circular buffer (`PbnHorizonBuffer`, zero episode-boundary leakage) + conjugate Normal–Gamma Random-Feature heads (`BayesianLinearHeadState` + `log_dt_embedding`) delivering calibrated aleatoric/epistemic variance and OOD `param_ig`.
- **MC-Dropout Imagination Rollouts (`rollout_pbn_imagination`):** Parallel $K$-particle open-loop rollouts (`jax.vmap`) feeding PBN's own sensory predictions + candidate actions forward (with optional Tier-2/Tier-3 memory assist).
- **Expected Free Energy (`compute_pbn_efe`):**
  $$G(\pi) = \sum_{h=0}^{H-1} \gamma^h \Big[ w_{\text{risk}} \operatorname{Risk}_h + w_{\text{amb}} \operatorname{Ambiguity}_h - w_{\text{mc}} \operatorname{IG}_{\text{MC}, h} - w_{\text{param}} \operatorname{IG}_{\text{param}, h} \Big] + G_{\text{term}}(z_H)$$
  where $\operatorname{IG}_{\text{MC}, h} = \frac{1}{2}\operatorname{mean}\!\left[\log\!\left(1 + \operatorname{Var}_{\text{MC}}[\hat{x}_h] / (\hat{\sigma}_{\text{alea}, h}^2 + \epsilon)\right)\right]$ directly leverages PBN's native Gal & Ghahramani MC dropout uncertainty.
- **Planners, Belief Extraction & Continual Controllers:** `extract_pbn_belief` (drift-resistant full-RGB + luminance prediction error + interoception + RMS-normalised Online-SIGReg latent belief), `plan_pbn_discrete_efe` (exact enumeration + warm-started `DiscreteCEMState`), `plan_pbn_continuous_efe` (bounded pure-JAX CEM with vector `init_std`), `PbnBayesianActionController` (zero-rollout $\mathcal{O}(A \cdot |\mathcal{H}|)$ continual Bayesian EFE controller), and Online $B=1$ Self-Imitation AWR (`update_mode="awr_pos"` in `BayesianContinuousHabitualPolicyConfig`, gating out negative-advantage self-cloning on correlated online episodes).

---

## 5. Analytical Hyperparameter Defaults (`pc_nox.models.pbn.calibration`)

| Utility | Formula | Rationale |
| :--- | :--- | :--- |
| `auto_mem_dim(C)` | $\operatorname{clip}(C,\; 8,\; 64)$ | Matches memory capacity to latent width |
| `auto_mod_rank(M)` | $\min(M,\; \operatorname{clip}(M // 4,\; 2,\; 16))$ | Compact DPC low-rank modulation |
| `auto_cgc_gate_biases(M, H)` | $\operatorname{logit}\!\big(\operatorname{geomspace}(1/H, 0.95, M)\big)$ | Multi-timescale coverage $\tau_k \in [1, H]$ from tick 0 |
| `auto_sigreg_slices(C)` | $\operatorname{clip}(4C,\; 32,\; 128)$ | Directional coverage scaling with channel dim |
| `auto_sigreg_eta(H)` | $\operatorname{clip}(2/H,\; 0.01,\; 0.10)$ | EMA window matched to temporal horizon |
| `auto_sigreg_tail_radius(M)` | $\sqrt{2\log(2M / 0.05)}$ | Simultaneous Gaussian quantile (zero core bias) |
| `auto_pbn_similarity_threshold(D)` | $\operatorname{clip}(0.30 + 1/\sqrt{D},\; 0.40,\; 0.62)$ | $\approx 3\sigma$ isotropic SIGReg recall boundary |
| `auto_pbn_memory_blend(D)` | $\operatorname{clip}(0.35 + 0.10\log_2(D/4),\; 0.25,\; 0.75)$ | Safe recall trust ceiling |
| `highway_alpha` (in `make_agentic_pbn_config`) | `0.1` if $L \ge 4$ else `0.0` | Grounds deep local PBNs in sensory error |

---

## 6. Empirical Benchmark Summary ($B=1, T=1$ Online)

| Experiment / Metric | Baseline | New Agentic PBN | Improvement |
| :--- | :--- | :--- | :--- |
| **1A Aliased 1-Shot Recall** (`A->B->C->B->D`, Pass-2 MSE) | `cgc`: `0.7841` | **3-Tier PBN**: `0.3654` | **-53.4% error** on Pass 2 |
| **1B Multi-Freq Oscillators** (late MSE) | `cgc`: `0.2212` | `titans_slot`: `0.2095` / **3-Tier PBN**: `0.1046` | **-52.7% MSE** (2.1× better) |
| **1C Regime Switch A$\to$B$\to$A** (Re-entry MSE) | `cgc`: `0.5316` | `titans_slot`: `0.4266` / **3-Tier PBN**: `0.2821` | **-47.0% forgetting** |
| **2A Heteroscedastic `PrecisionHead`** (clean/noisy $\pi$ ratio & clean MSE) | Fixed $\pi=1$: `1.00×`, `0.4313` | `enable_precision=True`: **`2.02×`**, `0.4065` | Recovers true noise structure |
| **2B 5-Level Deep PBN Highways** (top L4 probe accuracy) | `alpha=0.0`: `37.5%` | `alpha=0.10`: `57.5%` / `alpha=0.20`: **`75.0%`** | **+20–37.5 pp** (zero cross-level grads) |
| **3 Multi-Horizon Forecasting** ($h=8$ MSE & OOD IG) | Persistence: `1.8952` | `PbnMultiHorizonState`: **`0.0038`** (`OOD IG 10.6×`) | **499× lower $h=8$ MSE** |
| **4A Action-Conditioned EFE Control** (dist to target `(+1,+1)`) | Random: `1.873` | Discrete EFE: `1.219` / **Continuous CEM**: **`0.292`** | **6.4× closer** to goal |
| **4B Dark-Room Escape** (`PbnBayesianActionController`) | Pragmatic (`w_ig=0`): `0/25` (`+2.5`) | Active Inference (`w_ig=1.5`): **`24/25` (`+23.5`)** | Escapes Dark Room on tick 1 |
| **5 CarRacing-v3 Online $B=1$ GPU** (`examples/pbn/carracing_pbn_active_inference.py`, 100 eps, `178K` params vs `GraphModel` `510K–600K`) | Ep 50 `avg20`: `+128..+213`<br>Ep 100 `avg20`: `+180..+316`<br>1-step RGB MSE: `0.030–0.045` (`11.5–12.7 st/s`) | Ep 50 `avg20`: **`+351.2`** (`EVAL +360.9`)<br>Ep 100 `avg20`: **`+461.0`** (peak `+465.8`, `EVAL +396.5`, single ep `+703.3`)<br>1-step RGB MSE: **`0.0026–0.0031`** (`13.4–13.8 st/s`) | **~10× lower RGB MSE**, faster ep-50/100 climb, **3× fewer params**, faster GPU throughput |
