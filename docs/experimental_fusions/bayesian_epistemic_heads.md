# Decoupled Bayesian Epistemic Heads for `GraphModel` (Pillar 2)

**Source:** `pc_nox/models/graph/bayesian_heads.py`  
**Tests:** `tests/graph/bayesian_heads_test.py`

## Motivation

Full-network Matrix Normal–Wishart **Bayesian Predictive Coding** (Tschantz et al., 2025) provides principled epistemic parameter uncertainty, but forces weights outside nonlinearities ($\mathbf{W} f(\mathbf{z})$), incurs $\mathcal{O}(L D^3)$ Cholesky inversions per step, and breaks `tPC-H` eligibility traces, `orthogonal_penalty`, `DPC` FiLM/low-rank modulation, and `bPC` precision ratios.

Pillar 2 decouples conjugate Bayesian parameter inference onto **linear readout, reward, value, or transition-switch boundaries** operating on `GraphModel`'s settled latent features—delivering exact epistemic vs. aleatoric disentanglement and closed-form **Active Inference Parameter Information Gain (Novelty)** at $\mathcal{O}(D^2)$, $\mathcal{O}(D \cdot r)$, or $\mathcal{O}(D)$ cost with zero disruption to Tier-1 perception.

---

## Mathematical Formulation

### 1. Conjugate Normal–Gamma Linear Head (`BayesianLinearHeadState`)

Given settled latent features $\tilde{\mathbf{x}}_t = [\boldsymbol{\phi}(\mathbf{z}_t); 1] \in \mathbb{R}^{D}$ and targets $\mathbf{y}_t \in \mathbb{R}^{d_{\text{out}}}$, we maintain the factorised conjugate posterior:

$$
q(\mathbf{W}, \boldsymbol{\sigma}^{-2}) = \prod_{j=1}^{d_{\text{out}}}
\mathcal{N}\!\big(\mathbf{w}_j \;\big|\; \mathbf{m}_j,\, \sigma_j^2 \mathbf{V}\big)\,
\operatorname{Gamma}\!\big(\sigma_j^{-2} \;\big|\; \alpha_j,\, \beta_j\big)
$$

Using the **exact positive-definite recursive residual identity** (eliminating `float32` Schur-complement cancellation) with prior-anchored exponential forgetting $\gamma \in (0, 1]$:

$$
\mathbf{e}_t = \mathbf{y}_t - \mathbf{M}_{t-1}\tilde{\mathbf{x}}_t, \qquad
\mathbf{u}_t = \mathbf{V}_{\text{prior}}\tilde{\mathbf{x}}_t, \qquad
h_t = \tilde{\mathbf{x}}_t^\top \mathbf{u}_t \ge 0, \qquad
s_t = 1 + h_t
$$

$$
\mathbf{M}_t = \mathbf{M}_{t-1} + \mathbf{e}_t \frac{\mathbf{u}_t^\top}{s_t}, \qquad
\boldsymbol{\alpha}_t = \gamma \boldsymbol{\alpha}_{t-1} + (1 - \gamma)\alpha_0 + \tfrac{1}{2}, \qquad
\boldsymbol{\beta}_t = \gamma \boldsymbol{\beta}_{t-1} + (1 - \gamma)\beta_0 + \frac{\mathbf{e}_t^2}{2 s_t}
$$

Three covariance modes (`cov_mode`):
- `"sherman_morrison"` ($\mathcal{O}(D^2)$ at $\gamma = 1$; exact prior-anchored precision update $\mathbf{P}_t = \gamma \mathbf{P}_{t-1} + (1-\gamma)\lambda_0 I + \tilde{\mathbf{x}}_t\tilde{\mathbf{x}}_t^\top$ for $\gamma < 1$, preventing covariance windup).
- `"low_rank_diag"` ($\mathcal{O}(D \cdot r)$ Woodbury sketch $\mathbf{P} = \operatorname{diag}(\mathbf{d}) + \mathbf{U}\mathbf{U}^\top$ via division-free $(r+1)\times(r+1)$ Gram eigendecomposition and exact matrix-free posterior sampling $\mathbf{V}(\mathbf{D}^{1/2}\boldsymbol{\xi}_1 + \mathbf{U}\boldsymbol{\xi}_2)$).
- `"diagonal"` ($\mathcal{O}(D)$).

#### Predictive Decomposition & EFE Parameter Information Gain

At any query $\tilde{\mathbf{x}}$:
- **Aleatoric variance:** $\hat{\boldsymbol{\sigma}}_{\text{alea}}^2 = \boldsymbol{\beta} / (\boldsymbol{\alpha} - 1)$
- **Epistemic variance:** $\hat{\boldsymbol{\sigma}}_{\text{epi}}^2(\tilde{\mathbf{x}}) = h(\tilde{\mathbf{x}})\,\hat{\boldsymbol{\sigma}}_{\text{alea}}^2$
- **Closed-form EFE Parameter Information Gain (Novelty):**
  $$\operatorname{IG}_{\text{param}}(\tilde{\mathbf{x}}) = \frac{d_{\text{out}}}{2}\log\!\big(1 + h(\tilde{\mathbf{x}})\big) \ge 0$$
- **Epistemic write gate for Tier-3 W-MCAHN (`epistemic_write_gate`):** $h / (1 + h) \in [0, 1)$ fires on under-observed feature directions while ignoring irreducible aleatoric sensor noise.

### 2. AXIOM-Style Conjugate Dirichlet Switch Head (`DirichletSwitchState`)

Tracks concentration counts $\mathbf{a} \in \mathbb{R}_{>0}^{K}$ over discrete branches (`DPC` regimes or `W-MCAHN` branch forks) with exact analytical expected KL Parameter Information Gain:

$$
\operatorname{IG}_{\text{Dir}}(\mathbf{a}) = \sum_{k=1}^K \bar{p}_k
\left[\log\!\left(\frac{A_0}{a_k}\right) + \psi(a_k) - \psi(A_0) + \frac{1}{a_k} - \frac{1}{A_0}\right] \ge 0
$$

---

## How-To Example

```python
import jax.random as jr
from pc_nox.models.graph import (
    BayesianHeadConfig,
    GraphModel,
    epistemic_write_gate,
    extract_graph_features,
    init_bayesian_head_for_graph,
    predict_bayesian_linear_head,
    update_bayesian_linear_head,
)
from pc_nox.utils.node_specs import make_tpch_config

model = GraphModel(make_tpch_config(obs_dim=8, num_hidden=2, min_width=16), key=jr.PRNGKey(0))
head, head_cfg = init_bayesian_head_for_graph(
    model, ("h1", "core"), out_dim=1,  # e.g., reward / preference predictor
    config=BayesianHeadConfig(cov_mode="auto", forgetting=0.99),
)

feat = extract_graph_features(states_curr, ("h1", "core"))
pred = predict_bayesian_linear_head(head, feat, head_cfg)
# pred.mean, pred.epistemic_var, pred.aleatoric_var, pred.param_ig
epi_ratio, should_write = epistemic_write_gate(pred, threshold=0.25)
head = update_bayesian_linear_head(head, feat, reward_t, head_cfg)
```
