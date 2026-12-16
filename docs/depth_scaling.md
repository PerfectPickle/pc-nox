# Depth Scaling: HEP, Activity Normalisation & Auxiliary Skip Neurons

Deep predictive coding networks suffer from two coupled issues: forward activations can explode or vanish across layers, and backward error signals attenuate as $\mathcal{O}(\lambda^{L-i})$ over finite inference budgets (taking $L - i$ steps just to reach layer $i$). `pc-nox` provides three orthogonal, composable remedies implemented across every node type.

---

## 1. Highway Error Propagation (HEP)

**Reference:** Mohammadi, A., & Ororbia, A. G. (2026). *Error Highways: Scaling Predictive Coding to Very Deep Networks* ([arXiv:2606.22744](https://arxiv.org/abs/2606.22744)), Eqs. (2), (7)–(9).

### Math

For a clamped, observed source node $s$ on pathway $p \in \{\text{td}, \text{bu}\}$, its output error is:

$$
\epsilon_s^{(p)} := -\nabla_{\mu_s^{(p)}} E_s(y_s, \mu_s^{(p)})
$$

(e.g. $w_p (y_s - \mu_s^{(p)})$ for `"pc"` energy, or $w_{\text{td}}(y_s - \operatorname{softmax}(\mu_s^{\text{td}}))$ for `"ce"`).

Selected inferred checkpoint nodes $i \in \mathcal{S}$ receive a direct 1-hop feedback projection through fixed, frozen Gaussian matrices $V_{s \to i}^{(p)} \sim \mathcal{N}(0, \sigma_v^2)$ via an augmented free energy:

$$
\tilde{F}(z) = E(z) + \alpha \sum_{i \in \mathcal{S}} \sum_{(s, p)} z_i^\top V_{s \to i}^{(p)} \, \operatorname{sg}\!\big(\epsilon_s^{(p)}\big)
$$

- **E-step (Eq. 8):** $\nabla_{z_i} \tilde{F} = \nabla_{z_i} E + \alpha \sum_{(s,p)} V_{s \to i}^{(p)} \operatorname{sg}(\epsilon_s^{(p)})$, delivering a depth-independent nudge on step 1.
- **M-step (Eq. 9):** Because $\epsilon_s^{(p)}$ is stop-gradiented ($\operatorname{sg}$), the local Hebbian weight update $\partial \tilde{F} / \partial W_\ell = \partial E / \partial W_\ell$ is completely unchanged.
- **Implementation details:** $V$ matrices are regenerated deterministically from `config.highway_seed` and node names (never stored as model leaves, so optimisers, weight decay, and `weight_norm` cannot touch them). Setting `highway_alpha=0.0` short-circuits HEP completely so it is bit-for-bit identical to vanilla PC. Sources must use a non-frozen energy (`"pc"` or `"ce"`, not `"meta"`).

---

## 2. Activity Normalisation (RMSNorm)

**Reference:** Mohammadi & Ororbia (2026), Sec. 5.3, Eq. (10).

### Math

Before projecting incoming activities into a node, they are rescaled by their root-mean-square and a learnable per-unit (dense) or per-channel (conv) gain $\gamma$ (initialised to 1):

$$
\operatorname{RMSNorm}(z) = \gamma \odot \frac{z}{\sqrt{\operatorname{mean}(z^2) + \varepsilon}}, \qquad \mu = \phi\!\big(W \operatorname{RMSNorm}(z) + b\big)
$$

### Model / Node Split

`pc-nox` splits normalisation cleanly into two parts:
1. **Statistic (`GraphModel._inputs`):** parameter-free reduction applied by the model, supporting `activity_norm_mode="joint"` (over concatenated inputs) or `"per_source"` (each parent/child normalised independently before concatenation). Outer-skip inputs are always normalised `"per_source"`.
2. **Affine (`NodeBase.activity_norms`):** learnable `Gain` module owned by the node.

Control which `NodeInputs` fields are normalised with `activity_norm_inputs` (default `("parents_curr", "children_curr")`; also supports `"own_prev"`, `"parents_prev"`, `"skip_parents_curr"`, `"skip_children_curr"`), and override per node via `NodeSpec.activity_norm`.

---

## 3. Skip Connections & Auxiliary Skip Neurons

**Reference:** Qi et al. (2025). *Towards the Training of Deeper Predictive Coding Neural Networks*, Sec. 4.2 & Fig. 4.

### Why Auxiliary Neurons?

In a residual block jumping over $k$ layers, a direct skip delivers errors to the block's start $k$ inference steps *earlier* than the main path, causing temporal interference. Placing a chain of $k - 1$ weightless identity **`AuxNode`** buffers along the skip delays the skip signal so both streams arrive synchronously on the exact same inference step.

In bidirectional networks, top-down and bottom-up skips each use their **own** unidirectional aux chain (`pathway="td"` via `skip_parents`, and `pathway="bu"` via `skip_children`), never a shared bidirectional node (which would average source and consumer instead of copying either). Skip edges are excluded from `config.children()` so an aux copy never feeds back into its source's `children_curr`.

### Placement & Skip Modes (`nodes/skip.py`)

- **Outer skips (default):** added *after* the activation (and after the leaky blend on tPC-H nodes), $\mu = \phi(W x + b) + \operatorname{skip}(z_{\text{skip}})$, using `skip_parents` / `skip_children`.
  - Modes (`skip_td` / `skip_bu` in `NodeSpec.options`): `"auto"` (`"identity"` if shapes match else `"linear"`), `"identity"`, `"gain"` (learnable per-unit/channel scale starting at 1), `"linear"` (`Linear`, strided `1x1 Conv2d`, or `ConvTranspose2d` supporting odd spatial grids), `"pad"` (parameter-free resample + pad/truncate), and `"random"` (frozen seed-regenerated projection).
- **Inner skips:** concatenated into ordinary `parents` and projected through the node's main weights and activation.

---

## How-To Example (HEP + RMSNorm + Synchronised Skips)

```python
import jax.random as jr
from pc_nox.models.graph import GraphModel
from pc_nox.utils.node_specs import make_pcn_classifier_config

cfg = make_pcn_classifier_config(
    in_dim=784,
    num_classes=10,
    hidden_widths=[128] * 16,
    highway_every=2,          # checkpoints at h0, h2, ..., h14 fed by y:td
    skip_span=2,              # residual blocks h0->h2, h2->h4, ...
    skip_via="aux",           # synchronised td auxiliary neurons
    bu_skip_via="aux",        # synchronised bu auxiliary neurons
    config_kwargs={
        "bidirectional": True,
        "td_act_fn": "silu",
        "bu_act_fn": "silu",
        "activity_norm": "rms",
        "activity_norm_mode": "per_source",
        "highway_alpha": 0.1,
        "highway_sigma": 1e-3,
        "highway_seed": 0,
    },
)
model = GraphModel(cfg, key=jr.PRNGKey(0))
```
