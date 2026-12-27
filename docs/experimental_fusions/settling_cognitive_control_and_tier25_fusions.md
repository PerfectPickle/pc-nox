# v0.4 Fusions: Settling Sparsity, Cognitive Control, Tier-2.5 Product-Key Memory, Hybrid rSLDS & Allocentric Object Identity

This document summarises the orthogonal, $B=1$ online continual-learning and Active Inference fusions added in `pc-nox` v0.4. Every module is a pure, static-shape Equinox PyTree (`jax.jit` / `jax.lax.scan` safe) with analytically derived plug-'n-play defaults and zero overhead when disabled.

---

## 1. Tier-1 Settling Sparsity, PC-ALM, Prospective Lookahead & Continual Protection
**Modules:** `pc_nox/models/graph/config.py`, `pc_nox/models/graph/model.py`, `pc_nox/models/graph/continual.py`

### Exact Proximal $L_1$ Sparsity & Conv Channel $k$-WTA
Standard subgradient $L_1$ activity decay jitters around zero without producing exact zeros. Setting `prox_l1 > 0` on `GraphModelConfig` or `NodeSpec` applies exact proximal soft-thresholding after each settling step:
$$s_v \leftarrow \operatorname{sign}(s_v)\,\max(|s_v| - \lambda_{\text{prox}}, 0)$$
yielding exact floating-point zeros and strictly zero outgoing local weight updates on inactive units. For 3-D spatial convolutional nodes `(C, H, W)`, setting `channel_kwta_ratio` $\in (0, 1]$ zeroes out the weakest spatial channels by Frobenius norm after settling, inducing clean filter-level selectivity.

### Selective / Damped Augmented Lagrangian Predictive Coding (PC-ALM)
On deep chains, standard PC settling suffers from primal-error attenuation across layers. Enabling `alm_alpha > 0` (e.g. `alm_alpha=0.15, alm_decay=0.08`) augments each inferred node's energy with a linear dual term $\langle \operatorname{sg}(\lambda_v), s_v - \mu_v^{\text{td}} \rangle$ and interleaves primal state descent with damped dual ascent:
$$\lambda_v^{(k+1)} = (1 - \gamma_\lambda)\,\lambda_v^{(k)} + \alpha_v\,(s_v^{(k)} - \mu_v^{\text{td},(k)})$$
Pass `return_alm_duals=True` to `settle_scan` and feed `alm_duals` into `param_grad` / `param_grad_traced` for exact KKT M-step gradients (automatically handled inside `make_memory_hierarchy_step`). Empirically, damped `alm_alpha=0.15, alm_decay=0.08` cuts deep 6-layer backprop relative $L_2$ gradient error by **3.1×** with zero long-$T$ ringing on unidirectional SGD-settled chains without HEP, while preserving exact equivalence with `param_grad_traced`. *(Note: on temporal conv+dense stacks already using `optax.adam` settling + `HEP` + `bPC`, leave `alm_alpha=0.0`—HEP+bPC already handles deep credit propagation while keeping the latent manifold smooth.)*

### Discrete Latent Equilibrium Prospective Lookahead
Setting `lookahead_kappa > 0` evaluates node predictions at the prospective state
$$\tilde{s}_t = s_t + \kappa\,(s_t - s_{t-1})$$
reducing phase lag on rapidly moving trajectories without changing parameter count.

### Orthogonal Online Continual-Learning Protectors (`continual.py`)
- **Layer-Stratified Hierarchical Novelty & ART Vigilance (`StratifiedNoveltyState`):** Uses `model.stratified_energies(...)` to maintain separate Winsorised online EWMA z-scores for sensory/instance energy ($E_{\text{low}}$) and top-level semantic/regime energy ($E_{\text{high}}$). High semantic OOD ($z_{\text{high}} > z_{\text{vig}}$) smoothly scales down Tier-1 slow-weight gradients (`vigilance_plasticity_scale`) while still permitting Tier-3 episodic writes on sensory novelty.
- **Zero-Diagonal Lateral `rPCN` OOD Probe (`LateralRpcnProbeState`):** Inverse-free local lateral predictor $\varepsilon = x - Wx - \nu$ ($\operatorname{diag}(W) = 0$) whose energy penalises off-manifold components quadratically ($\lambda_k^{-2}$).
- **Modular $P_h / P_s$ Unit Routing & `AuxK` Revival (`UnitRoutingState`):** Tracks global and per-regime/object activity EMAs to route novel regimes onto under-used units and revive dormant units on high prediction errors.
- **Slow-EMA Tier-1 Semantic Weight Twin (`SlowEmaTwinConfig`):** Exponential moving average shadow $\theta_s$ of `GraphModel` array leaves for recency-bias-free rollouts and replay consistency (`ema_consistency_grad`).
- **$O(1)$ Direct Kolen–Pollack (`DkpTaskFeedbackState`):** Broadcasts low-dimensional reward/interoceptive errors directly to hidden nodes via soft `external_priors` aligned locally by $\Delta\Psi_v = \alpha \phi_v^* \epsilon_{\text{task}}^\top - \lambda \Psi_v$.

---

## 2. Cognitive Control, Closed-Loop Reactive $F_{\text{active}}$ & Intermittent Planning
**Module:** `pc_nox/models/graph/cognitive_control.py`

### Temporally Factorized Closed-Loop Reactive $F_{\text{active}}$ Planner (`plan_reactive_f_active`)
Open-loop policy enumeration $G(\pi)$ cannot represent future closed-loop contingency ("visit the cue first, then choose the arm conditioned on what the cue reveals"). `plan_reactive_f_active` performs backward Bellman dynamic programming over a joint `(state, memory-latch)` product space with **exact action-conditioned State Information Gain**:
$$I(S'; O \mid m, u) = H[q(o \mid m, u)] - \mathbb{E}_{q(s' \mid m, u)}\big[H[P(o \mid s')]\big]$$
This naturally values active information gathering when cues are informative, avoids clairvoyance traps when cues are broken, and propagates cue observations across multi-step neutral corridors via a differentiable memory latch.

### 4-Tier Effort-Aware Cognitive Control (`MetaControlState`)
Arbitrates online between fast habit execution (**M3**), surprise-triggered deliberation (**M2**), and conflict-triggered prospective precision override $\gamma'$ (**M1**), driven by an online conjugate `BayesianLinearHeadState` Value-of-Control (VoC) estimator and logistic transition precision annealing $\omega_t$ (Fountas et al., 2020).

### Calibration-Free Intermittent Active Inference (`IntermittentPlanState`)
Triggers replanning only when realised EFE exceeds predicted EFE ($G(k) > \hat{G}(k)$, zero hand-tuned threshold) or when closed-form diagonal Gaussian $D_{\text{JS}}$ spikes, guarded by a refractory lock, early-stop checking (`should_early_stop_planning`), and multimodal CEM proposal seeding (`seed_multimodal_cem_proposals`).

---

## 3. Tier-2.5 Product-Key Memory+, Exception Memory, Flexible-Horizon `RNN-S` & Path Vectors
**Modules:** `pc_nox/memory/whitened_sequence.py`, `pc_nox/memory/product_key.py`, `pc_nox/memory/exception_and_rnns.py`

- **W-MCAHN Upgrades:** Unit-variance $\sqrt{D}$ `auto_hopfield_beta` (auto-resolved when `beta=None`), outlier-robust `"l1"` and `"whitened_l1"` similarities (both Sherman–Morrison and Woodbury `low_rank_diag`), and `vendi_diversity_score` for episodic slot diversity.
- **Tier-2.5 $\mathcal{O}(\sqrt{N})$ Product-Key Semantic Memory+ (`ProductKeyMemoryState`) & PEER Rank-1 Modulator (`PeerRank1ModulatorState`):**
  Indexes $N = M^2$ semantic slots via Cartesian sub-key sums $s_1[i_1] + s_2[i_2]$ with QK-norm, SiLU input gating, semantic `(state, action)` `split_idx` auto-calibration (`auto_product_key_config`), and sparse top-$k$ Titans surprise-momentum updates touching only $k \ll N$ rows per step — preventing cross-task dense overwrite. `PeerRank1ModulatorState` retrieves $k$ rank-1 transition operators $\sum_{i \in I} a_i u_i (v_i^\top x)$ in $\mathcal{O}(\sqrt{N})$.
- **Precision-Weighted Exception-Only Episodic Memory (`ExceptionMemoryState`):** Stores only high-precision sparse residual exceptions, patches schematic predictions (`recall_with_exception_patch` with GENESIS tunable content/temporal mix $\phi$ and `recombine_episodic_latents`), and graduates mastered exceptions automatically via `verify_consolidation_and_evict`.
- **Single-Matrix Flexible-Horizon `RNN-S` (`WhitenedRnnSuccessorState`):** Learns one local-rule transition operator $J$ online with metaplasticity $\eta_j = \operatorname{clip}(1/n_j, \eta_{\min}, \eta_{\max})$ and optional Tier-3 precision preconditioning, then retrieves exact Successor Representations at **any** continuous horizon $\gamma_R \in [0, 1)$ via $(I - \gamma_R J)^{-1}\phi$ (`predict_flexible_horizon_sr`), with volatility-coupled `adaptive_horizon_gamma` and `check_nonnormal_stability`.
- **Non-Hebbian HD Path Vectors & Rotating BTSP Windows (`PathVectorPolicyState`):** Encodes latents into sparse $K$-WTA Bloom codes $r(z_t)$, accumulates a discounted presynaptic path $w_n$, folds delayed rewards into a 1-shot familiarity policy vector $p$, and rotates sparse BTSP plastic windows (`score_rollout_familiarity`).

---

## 4. Online Hybrid rSLDS, Proactive Cognitive Maps & Maxwell's Demon MI Gating
**Module:** `pc_nox/models/graph/hybrid_rslds.py`

- **Maxwell's Demon MI Active-Learning Gate:** Computes exact Dirichlet mutual information (`dirichlet_mutual_information`), gates Dirichlet updates on informative observations (`maxwells_demon_dirichlet_gate`), and scores candidate hypotheses via `active_model_selection_score`.
- **Proactive Cognitive Map Upgrades:** `register_prospective_frontier` (with `max_out_degree` cap), 4-regime AIMAPP localization confidence (`check_localization_confidence`), `signed_edge_unlearning_update` for newly blocked corridors, exact hop-barrier `backward_inductive_reachability`, symmetric `jeffreys_kl_cluster_affinity`, and `cross_boundary_rollout_prior`.
- **Online $B=1$ Nonparametric Hybrid rSLDS (`OnlineHybridRsldsState`):** Spawns piecewise-affine continuous modes online with per-mode Sherman–Morrison RLS linear dynamics $(A_k, B_k, b_k)$ and a polyhedral softmax boundary classifier, emitting **event-triggered first-exit Semi-MDP wakeups** whenever the mode changes or `dwell_steps >= max_dwell_steps`. Paired with Collis-style interior subgoal extraction (`extract_mode_interior_subgoal`, stopping at confidence $\theta = 0.7$), closed-loop DARE/LQR gain synthesis (`solve_dare_lqr_controller`, `compute_rslds_mode_lqr`), and velocity Laplace-BMR (`accumulate_velocity_laplace_bmr`).

---

## 5. Allocentric Object Identity, Affordances, Core-Knowledge Ensembles & Active MPC
**Module:** `pc_nox/models/graph/allocentric_and_mpc.py`

- **Allocentric Multi-View Identity:** `AllocentricPoEState` accumulates precision-weighted Product-of-Experts beliefs across egocentric views with surprise-triggered boundary resets; `MultiViewIdentityState` attaches multiple canonical view prototypes per object type non-destructively (`attach_identity_view`, `match_multiview_identity`).
- **Occlusion-Completing Part Memory (`LocalPartMemoryState`):** Spatial EMA prototypes that complete occluded feature maps prior to slot extraction (`complete_spatial_map_with_part_priors`).
- **Relational Dynamic Priors & Affordance Slots:** `relational_dynamic_prior` computes entity-relative kinematic priors; `AffordanceSlotState` tracks graspable/tool affordances with virtual tool-tip offsets; `build_type_token_keys` produces alias-free `(type, token)` memory keys.
- **Core-Knowledge Contact Priors & Structural Particle Ensemble:** `animate_inanimate_contact_mask` biases inanimate motion attribution toward physical contact; `StructuralParticleEnsemble` runs $n=4$ `jax.vmap` competing `RelationalRuleState` hypotheses with prequential log-evidence and cross-particle `model_ig`.
- **Active MPC (`extract_multiscale_glimpse`, `apply_nwta_with_duty_cycle`, `make_active_mpc_config`, `select_epistemic_glimpse_efe`):** Foveated multi-scale glimpse extraction, duty-cycle $N$-WTA sparsity, and epistemic EFE saccade selection.

---

## 6. Plug-'n-Play Builder Integration

All Tier-1 settling flags and orthogonal online modules are wired directly into `build_temporal_system` and `build_conv_temporal_system` (`pc_nox/memory/hierarchy.py`), with automatic analytical calibration, trajectory reset (`reset_hierarchy_trajectory`), and bit-exact checkpointing (`save_hierarchy_checkpoint` / `load_hierarchy_checkpoint`):

```python
import equinox as eqx
import jax.random as jr
import optax
from pc_nox.memory import build_temporal_system

p_opt = optax.adam(1.5e-3)
sys = build_temporal_system(
    obs_dim=16, num_hidden=2, min_width=32, action_dim=4, intero_dim=1,
    param_optim=p_opt,
    # Optional Tier-1 settling upgrades:
    prox_l1=0.01, alm_alpha=0.15, alm_decay=0.08, lookahead_kappa=0.1,
    # Optional orthogonal online v0.4 fusions (each auto-calibrated when True):
    enable_stratified_novelty=True,
    enable_product_key=True,
    enable_rnn_successor=True,
    enable_path_vector=True,
    enable_hybrid_rslds=True,
)
model, hier = sys.model, sys.hier_state
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

model, opt_state, hier, info = sys.step_fn(
    model, hier, {"obs": obs_t, "intero": intero_t},
    param_opt_state=opt_state, control_input=act_t, key=jr.PRNGKey(0),
)
```
