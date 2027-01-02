# Agentic & 3-Tier Memory Fusions for Predictive Brain Networks (PBN)

This document details the online continual-learning, memory, uncertainty, and Active Inference extensions fused into `PredictiveBrainNetwork` (`pc_nox.models.pbn`) while strictly preserving PBN's **single-pass $\mathcal{O}(1)$ execution**, **exact cross-level local gradients**, and **Online SIGReg** compatibility.

---

## 1. Posterior-Slot Memory Cells (`pc_nox.models.pbn.memory`)

PBN's architecture naturally places a recurrent memory cell on the posterior skip pathway of every level $l$. Three agentic/continual memory cells are registered in `MEMORY_REGISTRY` (alongside `"cgc"`, `"gru"`, and `"none"`):

### 1.1 Mamba-3 Oscillatory Trapezoidal SSM (`"mamba3"`, `Mamba3OscillatoryCell`)
Distills the state-space principles of **Mamba-3** (Lahoti et al., ICLR 2026) and **Understanding Mamba-3 Through Oscillatory Dynamics** (Liang & Song, 2026) directly into PBN's strictly local online memory slot:
1. **Underdamped Complex / 2×2 Rotational State Tracking:** Pairs the first $2P$ channels (`rotary_fraction=0.5` default) into 2-D rotary oscillators with shared per-pair radial retention $\rho_t \in (0, 0.995)$ and input-/action-dependent phase increment $\theta_t \in (-\pi, \pi)$, while keeping the remaining $M - 2P$ channels as monotonic real retention units:
   $$\bar{A}_t = \rho_t R(\theta_t), \qquad R(\theta_t) = \begin{bmatrix}\cos\theta_t & -\sin\theta_t \\ \sin\theta_t & \cos\theta_t\end{bmatrix}$$
   Unlocking cyclic/modular state tracking while bounding persistent forcing accumulation ($\|z_\infty\| = \|u\| / |1 - \rho e^{i\theta}|$).
2. **Variance-Preserving Exponential-Trapezoidal Discretization (`trapezoidal=True`):**
   With step size $\Delta_t = 1 - \rho_t$ and data-dependent blending gate $\lambda_t = \sigma(W_\lambda x_t + b_\lambda)$:
   $$h_t = \mathcal{R}(\theta_t)\big(\rho_t h_{t-1} + \Delta_t (1 - \lambda_t) u_{t-1}\big) + \Delta_t \lambda_t u_t$$
   acting as an implicit width-2 data-dependent temporal convolution with convex BIBO stability across all timescales.
3. **Exact 2×2-Block Rotational e-prop:** Maintains phase-rotated local eligibility traces on `(w_in, b_in, w_theta_x, b_theta)` at strictly $T=1$ online cost with zero BPTT and exact zero cross-level gradient leakage.

### 1.2 Multi-Timescale DPC-Modulated CGC (`"dpc_cgc"`, `DpcGatedCell`)
Extends PBN's Continuous Gated Cell with three mechanisms adapted from `tPC-H`, `DPC`, and `tPC-E`:
1. **Log-Spaced Multi-Timescale Gate Biases (`auto_cgc_gate_biases`):**
   Initialises per-unit update rates $\alpha_k$ geometrically across $[1/\max(H_{\max}, 2),\; 0.95]$ via $b_{g, k} = \operatorname{logit}(\alpha_k)$ so memory units span effective time constants $\tau_k = 1/\alpha_k \in [1, H_{\max}]$ from tick 0.
2. **BIBO-Stable DPC Multiplicative Transition Modulation + Direct Action Efference:**
   Drives a `HyperNet` from `control_input` $u_t$ (or self-context when `action_dim == 0`) to modulate $h_{t-1}$ via `"gain"` (rank-agnostic FiLM), `"low_rank"`, or `"basis"` (`ModulatedLinear`). To guarantee strict Lyapunov/BIBO stability across arbitrary horizons:
   $$\text{keep}_t = \operatorname{clip}\!\big((1 - g_t) \odot m_t,\; 0,\; 0.995\big), \qquad h_t = \text{keep}_t \odot h_{t-1} + g_t \odot \big(W_{\text{in}} e_t + b_{\text{in}} + W_c u_t\big)$$
   plus a zero-initialised direct action efference residual $W_{\text{eff}} u_t$ added to the memory output so 1-step kinematic control receives $\mathcal{O}(1)$ gradient from tick 1 without perturbing initial dynamics.
3. **Full 5-Parameter Gated Local e-prop / tPC-E Eligibility Traces (`enable_eligibility_traces=True`):**
   Tracks local recurrent eligibility traces on BOTH input weights `(w_in, b_in)` AND gate weights `(w_gate_h, w_gate_x, b_gate)` using $\psi_t = g_t(1 - g_t)(u_t - h_{\text{trans}})$ and exact effective retention $\bar{\kappa}_t = \overline{\operatorname{clip}((1 - g_t) \odot m_t, 0, 0.995)}$:
   $$E_{W_{\text{in}}, t} = \bar{\kappa}_t E_{W_{\text{in}}, t-1} + \bar{g}_t \otimes \bar{e}_t, \qquad E_{W_g, t} = \bar{\kappa}_t E_{W_g, t-1} + \bar{\psi}_t \otimes \bar{z}_t$$
   extracted in a single backward pass via a zero-valued additive `dh_probe` with zero cross-level gradient leakage.

### 1.3 Embedded Temporal `GraphModel` Slot (`"tpch_memory"`, `TpchGraphMemoryCell`)
Embeds a compact internal temporal `GraphModel` (`tpch_control` with `log_spaced_alphas` $\to$ optional `tpch_hidden` $\to$ `tpch_obs`, with `input_size = action_dim`) directly inside a PBN level's memory slot. On each tick, the internal `GraphModel` performs stop-gradiented local PC settling (`settle_scan`), emits its local M-step VFE as an auxiliary level loss (`level_l/mem_aux`), trains `(w_in, b_in)` via a 1-step straight-through implicit/phantom gradient step at the settled fixed point (zero BPTT, zero cross-level leakage), and adds its predictive rollout residually to the PBN posterior pathway.

---

## 2. Heteroscedastic Precision, Interoception & Sensory Error Highways

- **Heteroscedastic, Spatial & Forward-Pass Attentional Precision (`enable_precision=True`, `pc_nox.models.pbn.precision`):**
  Each level $l$ owns a smoothly bounded `PrecisionHead` (or 3-D `SpatialPrecisionHead` for `"spatial"` $\to (1, H, W)$ and `"spatial_channel"` $\to (C, H, W)$) predicting $\log \hat{\pi}_l^{(t)} \in [\log \pi_{\min}, \log \pi_{\max}]$, replacing plain MSE with the exact heteroscedastic Gaussian VFE:
  $$\mathcal{L}_l^{\text{prior}} = \frac{1}{2}\,\mathbb{E}\!\left[\gamma_l \odot \left(\hat{\pi}_l^{(t-1)} \odot \big(z_l^{(t)} - \hat{z}_l^{(t-1)}\big)^2 - \log \hat{\pi}_l^{(t-1)}\right)\right]$$
  Precision and attentional gains also actively steer **forward inference** when paired with precision-aware `prior_merge` layers:
  - `"kalman_precision"` (`KalmanPrecisionMerge`): $K_l = \frac{\gamma_l \hat{\pi}_l}{\gamma_l \hat{\pi}_l + \pi_{\text{prior}}}$, $m_l = p_l + K_l \odot (b_l - p_l)$ (trusts bottom-up sensory evidence where predicted sensory precision $\hat{\pi}_l$ or attention $\gamma_l$ is high, and denoises noisy/occluded regions with the top-down prior $p_l$ where $\hat{\pi}_l$ is low).
  - `"precision_error_gate"` (`PrecisionErrorGateMerge`): $m_l = b_l + \alpha_l \tanh(\log(\gamma_l \hat{\pi}_l)) \odot (b_l - p_l)$ (precision-weighted sensory surprise boosting without erasing baseline features).
  - **Spatial Coordinate Preservation (`coord_conv=True`, `pool_mode="spatial_softmax" | "gap_and_softmax"`):** `ConvResEncoder` optionally appends normalized `(y, x) in [-1, 1]` CoordConv channels and extracts per-channel Spatial Soft-Argmax coordinates $(\bar{y}_c, \bar{x}_c)$ alongside/instead of GAP so compact 1-D visual bottlenecks retain exact object locations.
  - **Internal Attentional Gain Generator (`compute_pbn_attention_gains`):** Synthesises detached, mean-1.0 bounded gains $\gamma_l \in [\gamma_{\min}, \gamma_{\max}]$ online by fusing precision-weighted surprise salience $\hat{\pi}_l^{1/2}|e_l^{(t)}|$ with optional top-down goal-gradient salience $|\nabla_x U_{\text{goal}}(x_t)|$.
- **Spatially-Aware Stop-Gradiented Sensory Error Highways (`highway_alpha > 0`, `highway_grid_size`):**
  PBN analogue of Highway Error Propagation (HEP): pools 3-D sensory prediction errors $e_0^{(t)} = \operatorname{sg}(x_t - \hat{x}_t)$ to a spatial grid $(C, g, g)$ (default $g = 4$ in `make_agentic_pbn_config` on visual inputs, preserving left/right/top/bottom spatial surprise instead of collapsing to 3 global RGB scalars) and projects through fixed variance-preserving random maps $V_l$ into upper-level posteriors $q_l^{(t)} \leftarrow q_l^{(t)} + \alpha_{\text{hw}} \tanh(V_l \bar{e}_0^{(t)})$ with **exact zero cross-level gradient leakage**.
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
- **Pre-Injection Packing, Exact Transition Keying & Causal Trust Gating:** Tier-2, Tier-2.5, and Tier-3 pack pre-injection `memory_outputs[l]` (paired with pre-step recurrent `memories[l]` in the query key for temporal de-aliasing of `A -> B -> C -> B -> D`). `make_pbn_hierarchy_step` queries `mem_key_prev` with the true transition action $u_{\text{trans}}$ *before* running `tick_fn`, injects `memory_priors` solely into `prev_x` (`memory_priors_curr=None`, avoiding double-injection into $x_t$), and gates prior blending by online causal sensory + latent EWMA trust (`t3_trusted`, `t25_lat_trusted`, `t2_lat_trusted`). `PbnLevel.decode_step` enforces a non-expansive RMS norm guard $\|q_{\text{blended}}\|_2 \le \|q\|_2$.
- **Native Top-Down Sensory Decoding & Compact Semantic Scope (`decode_mode="auto"`, `memory_scope="top_dense"`):**
  For high-dimensional visual streams ($\text{obs\_dim} > 256$), `decode_mode="auto"` automatically routes Tier-2, Tier-2.5, and Tier-3 latent recalls through `PredictiveBrainNetwork.decode_from_latents` (running PBN's own top-down decoders downward from the recalled upper-level latents into full-resolution RGB space without needing a flat RLS projection or raw pixel caches). Setting `memory_scope="top_dense"` restricts memory keys/values to compact dense semantic levels (e.g. levels `(3, 4)` on 42×42 CarRacing) so Tier-2/2.5/3 operate at low dimension and high recall fidelity.
- **Tier-1 Lifelong Protection & Closed-Loop Generative Replay (`pc_nox.models.pbn.continual`):**
  - *Slow-EMA Continual Anchor (`enable_continual_anchor=True`):* Maintains a slow semantic twin $\theta_{\text{slow}}$ and per-parameter online squared-displacement importance $\Omega_i$, applying an unconditionally stable proximal anchor pull $\theta \leftarrow \theta - \frac{\lambda \tilde{\Omega}}{1 + \lambda \tilde{\Omega}}(\theta - \theta_{\text{slow}})$ plus depth-graded lower-level crystallisation with automatic `visual_warmup_steps` (default 120 on 3-D inputs) and smooth `crystallise_ramp_steps` ramp.
  - *Closed-Loop Generative Latent CLS Replay (`enable_tier1_replay=True`, `mode="generative_latent"`):* Stores only compact top-level latent pairs `(z_top_prev, z_top_curr, u, intero)` in a priority/reservoir buffer and periodically synthesises pseudo-sensory transitions via the slow anchor's `decode_from_latents`, running strictly local-gradient Tier-1 PBN consolidation updates without storing raw high-resolution pixels.
  - *Automatic Periodic Drift Refresh (`auto_refresh_every > 0`):* Re-encodes valid Tier-3 observation anchors via a memory-efficient `lax.scan` (honouring stored transition actions and preserving mid-episode recurrent context `h`).
- **SIGReg-Matched Whitening Ridge (`whiten_ridge=0.5`) & Threshold:** Because Online SIGReg already produces unit-variance isotropic keys, `whiten_ridge=0.5` provides Bayesian shrinkage toward $\Sigma_0 = I$ during early 1-shot passes ($N < D_k$), paired with:
  $$\tau_{\text{PBN}}(D_k) = \operatorname{clip}\!\left(0.30 + \frac{1.0}{\sqrt{D_k}},\; 0.40,\; 0.62\right)$$
- **RL Transition Action Timing (`control_timing="transition"`) & Train/Eval Parity:**
  Both `make_online_tick` and `PbnMemoryHierarchyConfig` support `control_timing="prev_step"` (default, where `control_input` at tick $t$ is $u_t$ taken at $x_t$) and `control_timing="transition"` (standard RL / Active Inference convention where `control_input` arriving alongside $x_t$ is $u_{t-1}$ that caused $x_{t-1} \to x_t$). The frozen/eval (`opt_state=None`) path in `make_pbn_hierarchy_step` uses the exact same 2-step `state_mid` carry as `make_online_tick`, guaranteeing bit-identical `pbn_state`, `tier1_mse`, and zero double-feeding during `rollout_pbn_imagination`.
- **1-Flag Optional Extensions:** `enable_product_key=True` (Tier-2.5 $\mathcal{O}(\sqrt{N})$ sparse semantic memory, fully wired into routing, posterior injection, and imagination) and `enable_stratified_novelty=True` (bottom-vs-top ART vigilance plasticity guard).

---

## 4. Latent-Space Imagination, Epistemic EFE & Amortised Active Inference (`pc_nox.models.pbn.latent_aif`, `agent.py`)

To avoid multi-step pixel-space blur and disentangle reducible epistemic curiosity from irreducible stochasticity ("Noisy TV" traps), `latent_aif.py` and `agent.py` add a full latent-space Active Inference stack:

- **Online Bootstrapped Latent Dynamics Ensemble (`PbnLatentDynamicsEnsemble`):**
  Vectorised $E$-member residual RMSNorm+SiLU MLP ensemble with a smooth `max_latent_rms` soft-cap (preventing long open-loop rollout drift) and an internal **Vitter reservoir transition replay buffer** (`replay_capacity=256`, `replay_batch_size=4`, preventing catastrophic forgetting during corner/region dwelling), trained 100% online ($B=1, T=1$) via Bernoulli-bootstrapped heteroscedastic Gaussian NLL predicting `(z_next, log_var_alea, intero_next)`:
  $$\mathcal{L}_e = \frac{1}{2}\operatorname{mean}\!\left[\frac{(z_{t+1} - \hat{z}_{e, t+1})^2}{\hat{\sigma}^2_{\text{alea}, e}} + \log \hat{\sigma}^2_{\text{alea}, e}\right] + w_{\text{int}}\|\hat{\iota}_e - \iota_{t+1}\|_2^2$$
- **Full-Spectrum Latent EFE with Direct Multi-Horizon Shortcut (`compute_pbn_latent_efe`):**
  Rolls $E$ latent particles forward (zero pixel decoding, optionally fused with trusted Tier-2/2.5/3 latent recalls) and decomposes:
  $$G(\pi) = \sum_{h=0}^{H-1}\gamma^h\Big[w_{\text{risk}} R_h + w_{\text{amb}} \overline{\log \hat{\sigma}^2_{\text{alea}, h}} - w_{\text{ep}}\,\frac{1}{2}\operatorname{mean}\!\log\!\Big(1 + \frac{\operatorname{Var}_e[\hat{z}_{e,h}]}{\overline{\hat{\sigma}^2_{\text{alea}, h}} + \epsilon}\Big)\Big] + \gamma^H w_{\text{mh}} G_{\text{MH}}(z_H, \bar{u}) + \gamma^H G_{\text{term}}(z_H)$$
  Because $\operatorname{Var}_e[\hat{z}_{e,h}]$ vanishes once an unpredictable Noisy-TV channel is observed while $\hat{\sigma}^2_{\text{alea}, h}$ rises, the ambiguity penalty actively avoids Noisy TVs while epistemic BALD IG seeks genuinely learnable novel states! Directly queries `PbnMultiHorizonState` at the rollout horizon $z_H$ for long-horizon foresight beyond $H$.
- **Amortised System-2 $\to$ System-1 Habit Distillation (`distill_efe_to_discrete_habit`, `distill_efe_to_continuous_habit`):**
  Continuously distills System-2 EFE posteriors into fast System-1 habitual policies over compact resolution-invariant `extract_pbn_latent_belief` features via EMA-anchored KL / pre-squash precision-weighted distillation.
- **Unified Plug-'n-Play Agent (`pc_nox.models.pbn.agent`):**
  `build_pbn_agent` + `pbn_agent_observe` (clean `train=False` memory freeze and `update_memory` override) + `pbn_agent_act` + `pbn_agent_learn_reward` / `pbn_agent_learn_transition` + `save_pbn_agent_checkpoint` / `load_pbn_agent_checkpoint` compose all pillars behind one functional Equinox/JAX state PyTree (`PbnAgentState`), featuring:
  - **Configurable Multi-Space & Level-Selectable Planning:** `planning_space="latent" | "observation" | "hybrid"` (general across 1-D vector and 3-D visual environments) paired with `planning_levels="auto" | "deepest" | "mid" | "shallow" | "top_dense" | "multi_scale" | Tuple[int, ...]` (`resolve_pbn_planning_levels`) and `belief_mode="latent" | "hybrid"`.
  - **Built-In Online Multi-Horizon RL/TD + Controllable EFE Arbitration:** Pure-JAX circular $n$-step TD buffer (`PbnOnlineTdBuffer`, horizons analytically derived via `auto_pbn_rl_horizons(max_horizon)`) training the Pillar-2 Bayesian critic and KL-anchored habitual policy (`awr_pos` / `awr` / `reinforce` with positive-gated EMA and optional bounded crash repulsion), smoothly arbitrated against System-2 EFE via `efe_blend` (and dynamic per-step `efe_weight`) with automatic critic terminal bootstrapping inside System-2 planning.
  - **Surprise-Gated Chunking, Persistent Multi-Center CBO-MPPI & OOD System-2 Damping:** JIT-safe intermittent action-chunk execution (`plan_commit_steps > 1`, `replan_surprise_z`), temporally warm-started persistent multi-center CBO-MPPI (`efe_n_centers > 1`, shifting `cont_plan_centers` across replan and committed-pop steps with a diversity floor to prevent unimodal center collapse while supporting fast `efe_cem_iters=1` multimodal tracking), and smooth OOD System-2 trust damping (`compute_pbn_system2_trust` / `s2_ood_surprise_z`) scaling back System-2 overrides and habit distillation under extreme world-model surprise.
  - **High-Throughput Packed-State Runtime (`pc_nox.models.pbn.runtime`):** `FlatPyTreeSpec` + `make_packed_pbn_agent_kernels` partition `PbnAgentState` into 6 subsystem-grouped flat contiguous per-dtype device buffers (`wm`, `hier`, `ens`, `mh`, `rl`, `ep`) and execute subsystem-donated (`donate_argnums`) modular JIT kernels, paired with Cholesky/Sherman–Morrison & batched low-rank `BayesianLinearHeadState` updates, `jax.vmap`-batched `PbnMultiHorizonState` heads, precomputed W-MCAHN Woodbury factors (`PrecomputedWhitenedQuery`), and `jax.lax.scan` CBO-MPPI loops for maximum online GPU throughput with exact numerical parity.

---

## 5. Multi-Horizon Forecasting, Pixel Imagination & Active Inference EFE (`pc_nox.models.pbn.agentic`)

- **Continual Multi-Horizon Forecasting (`PbnMultiHorizonState`):** Pure-JAX circular buffer (`PbnHorizonBuffer`, zero episode-boundary leakage) + conjugate Normal–Gamma Random-Feature heads (`BayesianLinearHeadState` + `log_dt_embedding`) delivering calibrated aleatoric/epistemic variance and OOD `param_ig`.
- **MC-Dropout Imagination Rollouts (`rollout_pbn_imagination`):** Parallel $K$-particle open-loop rollouts (`jax.vmap`) feeding PBN's own sensory predictions + candidate actions forward (with optional Tier-2/Tier-3 memory assist).
- **Expected Free Energy (`compute_pbn_efe`):**
  $$G(\pi) = \sum_{h=0}^{H-1} \gamma^h \Big[ w_{\text{risk}} \operatorname{Risk}_h + w_{\text{amb}} \operatorname{Ambiguity}_h - w_{\text{mc}} \operatorname{IG}_{\text{MC}, h} - w_{\text{param}} \operatorname{IG}_{\text{param}, h} \Big] + G_{\text{term}}(z_H)$$
  where $\operatorname{IG}_{\text{MC}, h} = \frac{1}{2}\operatorname{mean}\!\left[\log\!\left(1 + \operatorname{Var}_{\text{MC}}[\hat{x}_h] / (\hat{\sigma}_{\text{alea}, h}^2 + \epsilon)\right)\right]$ directly leverages PBN's native Gal & Ghahramani MC dropout uncertainty.
- **Planners, Belief Extraction & Continual Controllers:**
  - `extract_pbn_belief`: drift-resistant full-RGB + luminance prediction error + interoception + RMS-normalised Online-SIGReg latent belief.
  - `plan_pbn_discrete_efe` / `plan_pbn_latent_discrete_efe`: exact enumeration + warm-started `DiscreteCEMState` with non-finite EFE guards and dynamic JIT-safe inverse temperature `beta`.
  - `plan_pbn_continuous_efe` / `plan_pbn_latent_continuous_efe`: shared pure-JAX **MPPI-iCEM / CBO-MPPI / opt-in GradCEM** continuous planner featuring:
    1. Wiener–Khinchin $1/f^\beta$ colored-noise Toeplitz Cholesky temporal correlation (`noise_beta=1.5`, unit marginal variance per step) + antithetic paired sampling ($\pm\epsilon$, `antithetic=True`) for smooth, low-variance proposals at small $N$;
    2. Inner-iteration & warm-start elite memory (`elite_keep_frac=0.3`, `init_elites`);
    3. Scale-normalised MPPI Boltzmann weighting (`adaptive_temp=True`) returning the smooth MPPI-weighted first action (`return_mode="mppi_mean"`);
    4. Multi-center **CBO-MPPI** free-energy search (`n_centers > 1`; Inoue, Huang & Kalise, 2026) combining per-center shifted log-sum-exp free energy $\widehat{F}_i = -\tau \log(\frac{1}{L}\sum_j e^{-S_{ij}/\tau})$, local MPPI center updates, and consensus drift/diffusion to escape multi-modal obstacle/basin traps;
    5. Opt-in **GradCEM** clipped action-gradient refinement on top elites (`grad_refine_steps > 0`, latent planner).
  - `compute_pbn_system2_trust`: smooth $C^\infty$ sigmoid OOD trust weight $w_{\text{S2}}(z) = w_{\min} + (1 - w_{\min})\sigma(-k(z - z_{\text{th}}))$ damping System-2 overrides and habit distillation during severe world-model surprise spikes.
  - `PbnBayesianActionController`: zero-rollout $\mathcal{O}(A \cdot |\mathcal{H}|)$ continual Bayesian EFE controller.
  - Continual Policy Stability (`BayesianHabitualPolicyConfig` & `BayesianContinuousHabitualPolicyConfig`): supports Online $B=1$ Self-Imitation AWR (`update_mode="awr_pos"`), positive-advantage EMA gating (`ema_gate_positive=True`, freezing the `policy_ema` KL anchor during negative-advantage crash streaks), and optional bounded proximity-masked crash repulsion (`awr_neg_repel > 0`).

---

## 6. Analytical Hyperparameter Defaults (`pc_nox.models.pbn.calibration`)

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

## 7. Empirical Benchmark Summary ($B=1, T=1$ Online)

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
