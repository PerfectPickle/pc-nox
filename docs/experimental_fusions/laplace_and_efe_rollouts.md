# Post-Settle Laplace State Uncertainty & Multi-Particle EFE Rollouts (Pillar 3)

**Source:** `pc_nox/models/graph/uncertainty.py`  
**Tests:** `tests/graph/uncertainty_test.py`

## Motivation

Running MCMC or particle filtering inside online `GraphModel` settling (as in MCPC or DCPC) clashes with `HEP` (breaking detailed balance / local-blanket ESS), `tPC-H` eligibility traces (path degeneracy & averaging-rule collapse), `DPC` bilinear stability, and $B=1$ streaming latency.

Pillar 3 cleanly separates **online perception** from **planning-time imagination**:
1. **Online perception** keeps `GraphModel`'s fast deterministic MAP settling (`settle_scan` / `settle_diffrax`) completely untouched, then computes a **post-settle diagonal Generalized Gauss–Newton (Laplace) posterior** $q(z^*) = \mathcal{N}(z^*, \operatorname{diag}(\Lambda^{\text{post}})^{-1})$ in one local pass.
2. **Planning / imagination** runs $K$ parallel open-loop particles (`jax.vmap` + `jax.lax.scan`) combining Pillar-1 heteroscedastic precisions, Pillar-2 posterior weight draws & Parameter IG, Pillar-3 initial state uncertainty, and optional Tier-3 `W-MCAHN` multimodal branches to score **Active Inference Expected Free Energy (EFE)** $G(\pi)$.

---

## Mathematical Formulation

### 1. Post-Settle Diagonal Laplace / Generalized Gauss–Newton (`estimate_state_uncertainty`)

Holding effective precisions $\Pi_{n, p}^*$ fixed at the settled point $z^*$, define the whitened residual vector $r(z)$ concatenating $\sqrt{\Pi_{n, p}^*}\odot(z_n - \mu_{n, p}(z))$ across all active nodes/paths (plus exact categorical Fisher residuals $\sqrt{w p^*}\odot(\mu - \sum_c p_c^* \mu_c)$ for `"ce"` nodes, `external_priors`, and L2 `activity_decay`):

$$
\Lambda_{z}^{\text{post}} = \operatorname{diag}\!\big(J_r(z^*)^\top J_r(z^*)\big), \qquad
\Sigma_{z}^{\text{post}} = (\Lambda_{z}^{\text{post}})^{-1}, \qquad
H[q(z_\ell)] = \frac{1}{2}\sum_{i=1}^{d_\ell} \log\!\big(2\pi e\,\Sigma_{z_\ell, i}^{\text{post}}\big)
$$

- `"exact_ggn"`: Exact diagonal via `jax.jacfwd` (exact Kalman posterior precision $\operatorname{diag}(\Pi_z + C^\top \Pi_y C)$ for linear-Gaussian graphs; guaranteed strictly positive definite).
- `"hutchinson_ggn"`: Matrix-free Rademacher VJP estimator $\frac{1}{P}\sum_{p=1}^P (J_r^\top v_p)^2$ ($\mathcal{O}(P)$ parallel VJPs, independent of latent dimension $D$; scales to deep `TpchConvNode` hierarchies).
- `"exact_hessian"`: True clamped diagonal Hessian $\max(\operatorname{diag}(\nabla_z^2 E(z^*)), \pi_{\min})$.

### 2. Multi-Particle Rollouts & Expected Free Energy (`rollout_particles`, `compute_efe`, `plan_cem_efe`)

Given $K$ parallel open-loop trajectories `(K, H, ...)` under candidate action sequence $\pi = a_{0:H-1}$:

1. **Pragmatic Risk:** $\text{Risk}_\tau = -\mathbb{E}_k[\ln p(o_\tau^{(k)} \mid C)]$ (custom `preference_fn` or Gaussian goal preference $\frac{1}{2}\pi_C \|o_\tau^{(k)} - o^\star\|^2$).
2. **Expected Ambiguity (Pillar 1):** $\text{Ambiguity}_\tau = \frac{1}{2}\sum_i \mathbb{E}_k[\log(2\pi e / \pi_{o, \tau, i}^{(k)})]$.
3. **State Information Gain / Salience (Gaussian Law of Total Variance, $\ge 0$):**
   $$\operatorname{IG}_{\text{state}, \tau} = \frac{1}{2}\sum_i \log\!\left(1 + \frac{\operatorname{Var}_k(\hat{o}_{\tau, i}^{(k)})}{\mathbb{E}_k[1/\pi_{o, \tau, i}^{(k)}]}\right)$$
4. **Parameter Information Gain / Novelty (Pillar 2, $\ge 0$):**
   $$\operatorname{IG}_{\text{param}, \tau} = \sum_{h} \mathbb{E}_k\!\Big[\tfrac{d_h}{2}\log\!\big(1 + \tilde{\mathbf{x}}_\tau^{(k)\top}\mathbf{V}_h\tilde{\mathbf{x}}_\tau^{(k)}\big)\Big] \;[+\, \operatorname{IG}_{\text{Dir}}]$$
5. **Total Discounted EFE (lower is better):**
   $$G(\pi) = \sum_{\tau=0}^{H-1} \gamma^{\tau} \Big(w_{\text{prag}}\,\text{Risk}_\tau + w_{\text{ambig}}\,\text{Ambiguity}_\tau - w_{\text{state}}\,\operatorname{IG}_{\text{state}, \tau} - w_{\text{param}}\,\operatorname{IG}_{\text{param}, \tau}\Big)$$

`plan_cem_efe` minimises $G(\pi)$ over continuous action sequences via pure-JAX `vmap` + `lax.scan` Cross-Entropy Method iterations.

---

## How-To Example

```python
import jax.random as jr
import optax
from pc_nox.models.graph import (
    GraphModel,
    estimate_state_uncertainty,
    init_bayesian_head_for_graph,
    plan_cem_efe,
)
from pc_nox.utils.node_specs import make_tpch_config

cfg = make_tpch_config(obs_dim=4, num_hidden=2, min_width=12, input_size=2, control_mod=True)
model = GraphModel(cfg, key=jr.PRNGKey(0))
r_head, r_cfg = init_bayesian_head_for_graph(model, ("h1", "core"), out_dim=1)

# 1. Online perception + post-settle Laplace state uncertainty
states = model.settle_scan(optax.sgd(0.1), GraphModel.zero_activities(cfg), {"obs": y_t}, control_input=a_prev)
unc = estimate_state_uncertainty(model, states_prev, states, {"obs": y_t}, control_input=a_prev)

# 2. Pure-JAX Active Inference CEM planning minimising EFE
plan = plan_cem_efe(
    model, states,
    horizon=5, action_dim=2, key=jr.PRNGKey(1),
    state_uncertainty=unc,
    bayesian_heads={"reward": (r_head, r_cfg, ("h1", "core"))},
    efe_kwargs={"target_obs": {"obs": goal_obs}, "w_pragmatic": 1.0, "w_state_ig": 0.5, "w_param_ig": 1.0},
)
next_action = plan.best_actions[0]
```
