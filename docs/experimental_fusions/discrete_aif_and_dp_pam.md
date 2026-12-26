# Orthogonal Nonparametric Discrete Active Inference, Active Reasoning (BMR), DP-PAM Memory & Object Slots

**Source:**
- `pc_nox/models/graph/bayesian_heads.py` (Dirichlet & Normal–Gamma BMR + Model EIG)
- `pc_nox/models/graph/uncertainty.py` & `pc_nox/models/graph/policy.py` (Model EIG in EFE, AXIOM warm-started structured CEM, Conjugate-RLS `SuccessorFeatureBank`)
- `pc_nox/memory/dp_pam.py` (DP-Cache novelty gating + adaptive working budget, PAM familiarity-normalised temporal co-occurrence graph, multi-hop creative bridging, CLS replay to `Titans/HOPE`)
- `pc_nox/models/graph/discrete_aif.py` (`ExpandingRegimeState`, `MacroSRState`, `OptionModulatedPolicy`, `RetryPomdpState`)
- `pc_nox/models/graph/object_slots.py` (Salience-gated `ObjectSlotState`, `ObjectIdentityState`, APC local reference frames, `RelationalRuleState` + relational BMR)

**Tests:**
- `tests/graph/bmr_and_warm_cem_test.py`
- `tests/graph/dp_pam_and_sf_test.py`
- `tests/graph/discrete_aif_test.py`
- `tests/graph/object_slots_test.py`

---

## Design Principles

All four extensions are **composable, orthogonal, static-shape Equinox PyTrees** (`active_mask: Array[C_max]`) operating strictly online at $B = 1$ under `jax.jit` / `jax.vmap` / `jax.lax.scan`, with **zero assumptions about perception topology** (they work identically on dense deep traced `tPC-H` hierarchies, `TpchConvNode`, hybrid conv + deep dense traced stacks, multimodal multi-tail graphs, or external pretrained embeddings).

---

## 1. Closed-Form BMR, Model EIG & Warm-Started Structured CEM (Phase 1)

### 1.1 Exact Dirichlet & Normal–Gamma BMR (Active Reasoning — Friston et al., 2025)
- **Dirichlet BMR (`dirichlet_bmr_posterior`, `dirichlet_model_ig`):** Given full-model posterior counts $a$, candidate sparse priors $\{a_m\}_{m=1}^M$, and parent BMA prior $\bar{a} = \mathbb{E}[a_m]$, evaluates exact log Bayes factors analytically:
  $$\Delta \ln p(o \mid m) = \ln\mathcal{B}(a + a_m - \bar{a}) + \ln\mathcal{B}(\bar{a}) - \ln\mathcal{B}(a) - \ln\mathcal{B}(a_m)$$
  and Expected Information Gain over Models:
  $$\operatorname{IG}_{\text{model}} = H[Q(m)] - \sum_k q(o=k)\, H[Q(m \mid o=k)] \ge 0.$$
  Uses **reversible soft BMA** (`bma_counts`) + prior-anchored forgetting $\gamma < 1$ (avoiding irreversible hard-snap lock-in on rule shifts).
- **Exact Conjugate Normal–Gamma BMR (`gaussian_bmr_posterior`, `gaussian_model_ig`):** Operates across all three `BayesianLinearHeadState` covariance modes (`"sherman_morrison"`, `"low_rank_diag"`, `"diagonal"`), integrating out both weights and unknown noise precision analytically via a cancellation-free identity $\Delta Q_m = \sum_i \Delta \lambda_{m, i} m_{j, i} m_{m, j, i}^{\text{post}}$, with 5-point deterministic Gauss–Hermite quadrature for $\operatorname{IG}_{\text{model}}(x)$.
- **EFE Integration (`compute_efe`):** Adds `- w_model_ig * model_ig` (with optional `entropy_coupled_model_ig=True` to smoothly anneal structural exploration as $H[P(m \mid o)] \to 0$).

### 1.2 AXIOM Alg. 3 Warm-Started Structured CEM (`DiscreteCEMState`)
`plan_discrete_efe(..., method="cem", n_iters=1, cem_state=...)` carries a shifted persistent proposal across timesteps and injects the structured candidate batch `[shifted_prev_best, all_A_constant_seqs, cem_samples, smooth_random_walks]`, reducing CEM iterations to 1 while preserving multi-step commitment and exploration diversity.

---

## 2. DP-Cache + PAM Memory Extension & Conjugate-RLS Successor Features (Phase 2)

### 2.1 DP-Cache Novelty Gating & PAM Co-Occurrence (`pc_nox/memory/dp_pam.py`)
- **Whitened DP-means (`dp_novelty_write_whitened_sequence_memory`):** Computes whitened novelty $\text{nov}_t = 1 - \max_i \operatorname{sim}_P(k_t, \kappa_i) > \tau_{\text{dp}}$, preserving rare-tail items, updating centroids via drift-resilient EMA, and adapting active slot ceiling via allocation-rate temperature $T_t = (1-\eta)T_{t-1} + \eta o_t$, $M_t = \operatorname{clip}(M_0 + \beta T_t, M_{\min}, C_{\max})$.
- **Two-Stage Outward $\to$ Inward Retrieval (`update_pam_cooccurrence`, `query_pam_associative`):**
  1. Stage 1 (`W-MCAHN`) snaps noisy/novel-viewpoint cues onto clean slot activation $a^{(0)}$.
  2. Stage 2 propagates across a familiarity-normalised, density-adaptive temporal co-occurrence matrix $\mathbf{A}_{\text{norm}}[i, j] = \max(\mathbf{A}_{ij} - \gamma_{\text{fam}}\bar{p}_i\bar{p}_j, 0)$ updated online via eligibility traces weighted by free-energy salience — enabling **cross-boundary recall**, **multi-hop cross-episode creative bridging ($A \to B \to C$)** via shared DP-deduplicated slots, and **Episodic Specificity Intersection** ($\operatorname{softmax}(\ell_{\text{sim}} + \gamma \ell_{\text{assoc}})$).
- **CLS Replay (`replay_pam_to_titans_hope`):** Samples high-$\mathbf{A}_{\text{norm}}$ slot pairs into Tier-2 `TitansHopeMemoryState` during low-surprise ticks.

### 2.2 Multi-Scale Conjugate-RLS Successor Features (`SuccessorFeatureBank`)
Learns discounted expected future canonical features $\hat{\boldsymbol{\psi}}_{\gamma_m}(z_t, a)$ online across multiple discount scales $\gamma_m \in (0, 1)$, enabling **instant zero-shot goal replanning** for any linear preference $\mathbf{w}_C^\top \hat{\boldsymbol{\psi}}_{\gamma_m}(z_t, a)$ alongside exact Pillar-2 `param_ig` and Design A5 `make_sf_terminal_efe_fn` bootstrapping.

---

## 3. Orthogonal Nonparametric Discrete AIF, Macro-SR & Options/Retry (Phase 3)

- **`ExpandingRegimeState` (`discrete_aif.py`):** Static-cap (`active_mask`) generative latent rMM with Diagonal Normal–Inverse-Gamma continuous fields, batched Dirichlet `(action, outcome, next_cluster)` factors, online branchless CRP spawning, drift-tracking forgetting, and **replay-free BMR consolidation** (`bmr_consolidate_regimes`) guarded by `bmr_min_visits` (fixing AXIOM's premature `Cross` IG collapse). Connects back to `GraphModel.settle_scan` via `regime_to_external_prior`.
- **`MacroSRState`:** Online soft-belief macro-transition EMA and exact tiny-matrix macro-SR $M_{\text{macro}} = (I - \gamma_{\text{macro}} T_{\text{macro}})^{-1}$, using **mean** per-cluster utility/ambiguity plus macro epistemic novelty (`plan_macro_subgoal`) and Appendix 2 visitation-weighted SR+RBF affinity (`blended_sr_rbf_affinity`).
- **`OptionModulatedPolicy` & `RetryPomdpState`:** Bounded FiLM option hypernetwork ($H_a$) with surprise-gated adaptive termination, paired with a Pezzato-style discrete Retry POMDP backed by `DirichletSwitchState` for online failure recovery + Dirichlet Novelty.

---

## 4. General Latent Object Slots, Identity iMM, Local Frames & Relational BMR (Phase 4)

- **`ObjectSlotState` (`object_slots.py`):** Token-agnostic static-cap nonparametric slot mixture accepting `(features: (N, D_feat), coords: (N, D_coord))` for any `D_coord >= 0` (including `(C, H, W)` via `spatial_map_to_tokens`, 3-D point clouds, or ViT patch tokens). Uses predictive-coding/velocity salience gating (`compute_token_salience`), a dustbin background logit, tentative-presence spawning, and automatic eviction.
- **`ObjectIdentityState` (`iMM`) + `extract_slot_local_relations`:** Clusters active slots' appearance features into $V \le V_{\max}$ discrete object types decoupled from slot index, computes translation-invariant relative displacements $\Delta p^{(k)}$ and interacting partner type beliefs, and exports a permutation-invariant `scene_summary`.
- **`RelationalRuleState` + `evaluate_relational_bmr`:** Tracks conjugate Dirichlet counts over discovered `(self_type, partner_type) -> outcome` interactions and feeds directly into Phase 1's exact closed-form Dirichlet BMR & Model EIG.

---

## 5. Plug-'n-Play Builder Integration & Analytically Derived Auto-Calibration

Both `build_temporal_system` and `build_conv_temporal_system` (`pc_nox/memory/hierarchy.py`) expose one-flag plug-and-play toggles with **zero manual threshold tuning** and full `save_hierarchy_checkpoint` / `load_hierarchy_checkpoint` roundtrip (100% backwards-compatible with legacy checkpoints):

| Toggle / Helper | Default in `build_*_system` | Analytical Auto-Derivation (when config is `None`) |
| :--- | :---: | :--- |
| **`enable_dp_pam`** (`auto_dp_budget_config`, `auto_pam_config`) | **`True`** (when `enable_wmcahn=True`) | $\tau_{\text{dp}}(D_k) = \operatorname{clip}(1.25 - \tau_{\text{sim}}(D_k), 0.35, 0.60)$; $M_0 = \max(8, C/4)$, $\beta = C - M_0$; $\lambda_e = 1 - 1/\operatorname{clip}(0.25\,T_{\max}, 2, 12)$; $\beta_{\text{assoc}} = \operatorname{clip}(4 + 1.5\ln C, 8, 16)$. |
| **`enable_discrete_aif`** (`auto_expanding_regime_config`, `auto_macro_sr_config`) | `False` (opt-in) | $\tau_{\text{ll}} = -\tfrac{1}{2}(\ln(2\pi\sigma_0^2) + z^2)$ (exact Gaussian tail quantile); $M_{\max} = \operatorname{clip}(4\lfloor\sqrt{D}\rfloor + 16, 32, 128)$; $\gamma_{\text{macro}} = \operatorname{clip}(1 - 1/\max(0.5\,T_{\max}, 4), 0.75, 0.96)$; `min_transition_prob` $= \operatorname{clip}(2/M_{\max}, 0.05, 0.15)$. |
| **`enable_object_slots`** (`select_default_object_slot_node`, `auto_object_slot_config`, `auto_object_identity_config`) | `False` (opt-in) | Auto-selects finest spatial `(C,H,W)` node (`coord_dim=2`) or falls back to flat dense node (`coord_dim=0`); $\sigma^2_{\text{coord},0} = \operatorname{clip}((1.25\Delta)^2, 0.02, 0.25)$ from grid spacing $\Delta = 2/(\min(H,W)-1)$; `active_mass_threshold` $= \operatorname{clip}(0.01 N, 0.35, 4.0)$; exact weighted Gaussian tail spawn threshold. |

## Minimal Plug-'n-Play Example

```python
import jax.random as jr, optax
from pc_nox.memory import build_conv_temporal_system
from pc_nox.models.graph import plan_macro_subgoal

sys = build_conv_temporal_system(
    obs_shape=(3, 28, 28),
    channels=(16, 16),
    core_dim=48,
    dense_widths=(48, 48),        # optional deep dense traced stack above conv layers!
    dense_leaky_top_layers=2,
    action_dim=10,
    intero_dim=3,
    enable_dp_pam=True,           # default when enable_wmcahn=True
    enable_discrete_aif=True,     # ExpandingRegimeState + MacroSRState + periodic BMR
    enable_object_slots=True,     # salience-gated ObjectSlotState + iMM + RelationalRuleState
    num_retry_variants=4,         # optional Pezzato RetryPomdpState
    param_optim=optax.adam(1e-3),
    key=jr.PRNGKey(0),
)
# Online B=1 step runs all enabled tiers + extensions in one JIT-compiled call!
model, opt_state, hier, info = sys.step_fn(
    sys.model, sys.hier_state, {"obs": frame_t, "intero": intero_t},
    param_opt_state=opt_state, control_input=u_prev, key=jr.PRNGKey(t),
)
macro_plan = plan_macro_subgoal(
    hier.discrete_aif.macro_sr, hier.discrete_aif.prev_belief,
    hier.discrete_aif.regime.active_mask, sys.hier_config.macro_sr_config,
)
```
