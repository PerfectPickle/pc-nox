# Bidirectional tPC-H, Depth-Scaling & Multi-Horizon Fusions

Because `GraphModel` decouples node dynamics, energy strategies, activity normalisation, outer skips, and error highways, several cross-paper fusions arise cleanly in `pc-nox`:

---

## 1. Bidirectional tPC-H (tPC-H + bPC)

`TpchControlNode` and `TpchHiddenNode` extend tPC-H with an optional bottom-up projection from their current children (`bidirectional=True`):

$$
\mu^{\text{td}}_t = (1 - \alpha) z_{t-1} + \alpha\,\phi_{\text{td}}(h^{\text{td}}_t), \qquad
\mu^{\text{bu}}_t = \phi_{\text{bu}}\!\big(W_{\text{bu}}\, z_{\text{children}, t} + b_{\text{bu}}\big)
$$

with independent precisions ($\alpha_{\text{td}}$, $\alpha_{\text{bu}}$) and activations ($\phi_{\text{td}}$, $\phi_{\text{bu}}$). At inference time, temporal priors from $t-1$ compete with bottom-up sensory evidence from $t$ within the same free energy, and `runners.py`'s `before_init_dir="td"` with `init_direction="bu"` allows fast bottom-up amortised initialisation while still logging purely generative prior predictions.

---

## 2. Bidirectional HEP (`highway_from_td` + `highway_from_bu`)

Mohammadi & Ororbia (2026) define HEP for a single clamped output layer. `GraphModel` generalises Eq. (7) to arbitrary clamped, observed sources on **either** pathway:

$$
\tilde{F}(z) = E(z) + \alpha \sum_{i \in \mathcal{S}} \left(
  \sum_{s \in H_i^{\text{td}}} z_i^\top V_{s \to i}^{\text{td}} \operatorname{sg}(\epsilon_s^{\text{td}})
  + \sum_{s \in H_i^{\text{bu}}} z_i^\top V_{s \to i}^{\text{bu}} \operatorname{sg}(\epsilon_s^{\text{bu}})
\right)
$$

For example, in a bidirectional classifier, hidden nodes can receive discriminative errors from `y:td` and generative errors from `x:bu` simultaneously through independent fixed matrices.

---

## 3. Dual-Pathway Auxiliary Skip Chains + Leaky / Conv Nodes

Extending Qi et al. (2025) to bidirectional and temporal graphs:
- Top-down and bottom-up skips each use a dedicated unidirectional `AuxNode` chain (`skip_parents` for `"td"`, `skip_children` for `"bu"`), preventing the state-averaging collapse of a shared bidirectional aux node and preventing self-copy feedback loops in `config.children()`.
- On leaky tPC-H nodes, outer skips are added **after** the leaky blend so they preserve unit gain regardless of $\alpha$:
  $$\mu^{\text{td}}_t = (1 - \alpha)\, z_{t-1} + \alpha\, \phi(h_t) + \operatorname{skip}(z_{\text{skip}, t})$$
- On `PcnConvNode`, outer skips handle arbitrary integer spatial strides (including odd grids where $\text{out} = \lceil \text{in}/s \rceil$) in both shrinking (`td`) and growing (`bu`) directions.

---

## 4. Meta-PCN on Leaky Temporal & Bidirectional Nodes

`meta_init_frozen` extends Ha et al. (2026) path-by-path to bidirectional nodes (freezing separate $(c, D^{(0)})$ per `"td"`/`"bu"` path) and to leaky tPC-H nodes by scaling the frozen top-down derivative to $D_{\text{td}}^{(0)} = \alpha \operatorname{diag}(\phi'(h^{(0)}))$.

---

## 5. Delayed Multi-Horizon Forecast Learning (`future_runners.py`)

Combines local PC settling at time $t$ with a truncated multi-step open-loop forecast loss evaluated against stored settled anchor states $z_{t-h}$:

$$
\nabla_\theta \mathcal{L}_{\text{total}} = w_{\text{pc}} \nabla_\theta E_{\text{PC}}(z_t) + \sum_{h \in \mathcal{H}} w_{\text{future}}\, w_h\, \nabla_\theta \left[\frac{1}{2} \big\| y_t - \hat{y}_h(z_{t-h}; \theta) \big\|_2^2 \right]
$$

Settling at $t$ stays purely local PC; the delayed forecast loss acts solely as a weight-learning signal truncated at $z_{t-h}$ (no BPTT before the anchor).
