# Heteroscedastic & Attentional Precision for `GraphModel` (Pillar 1)

**Source:** `pc_nox/models/graph/precision.py`, `pc_nox/models/graph/energies.py`, `pc_nox/models/graph/model.py`  
**Tests:** `tests/graph/precision_test.py`

## Motivation

Standard Predictive Coding (as well as DCPC, Bayesian PC, MCPC, and homoscedastic variance trackers) lacks **attentional precision**: fast, context-/state-/task-dependent dynamic precision gating of prediction errors on the inference timescale (Feldman & Friston, 2010; Parr & Friston, 2017).

In `GraphModel`, precision does **not** need a special modulator node kind. **Any** upstream node(s)—an orthogonal static `PcnNode`, a recurrent `TpchControlNode` / `TpchHiddenNode` (with multi-timescale eligibility traces), a sticky/adaptive `DpcModulatorNode` (for discontinuous noise-regime switches), or even a node's own regular `parents` (intrinsic heteroscedastic decoder)—can drive the bounded precision of any downstream perception node's prediction errors through `NodeSpec.precision_parents`.

---

## Mathematical Formulation

### 1. Smoothly Bounded Log-Precision (`PrecisionHead`)

Given a flattened context vector $\mathbf{c}_t \in \mathbb{R}^{d_{\text{in}}}$ gathered from `precision_parents` (or a static trainable parameter when `precision_parents=()`), `PrecisionHead` predicts raw logits $\mathbf{u}(\mathbf{c}_t)$ (linear or 2-layer LayerNorm+ELU MLP) and maps them smoothly into $(\pi_{\min}, \pi_{\max})$:

$$
\boldsymbol{\rho}(\mathbf{c}_t) = \rho_{\min} + (\rho_{\max} - \rho_{\min})\,\sigma\!\big(\mathbf{u}(\mathbf{c}_t)\big),
\qquad
\boldsymbol{\pi}_{\text{rel}}(\mathbf{c}_t) = \exp\!\big(\boldsymbol{\rho}(\mathbf{c}_t)\big) \in (\pi_{\min}, \pi_{\max})
$$

where $\rho_{\min} = \log \pi_{\min}$ and $\rho_{\max} = \log \pi_{\max}$. Output biases are initialised at $\operatorname{logit}\!\big((\log \pi_{\text{init}} - \rho_{\min})/(\rho_{\max}-\rho_{\min})\big)$ so every node starts at $\boldsymbol{\pi}_{\text{rel}} \approx \pi_{\text{init}}$ (default $1.0$).

Three granularities (`precision_granularity`) are supported:
- `"unit"`: per-unit diagonal precision matching `spec.shape`.
- `"channel"`: per-channel `(C, 1, 1)` precision broadcast over `(H, W)` for `PcnConvNode` / `TpchConvNode`.
- `"scalar"`: single scalar precision per node/path (modality-level attentional weighting).

### 2. Heteroscedastic Gaussian VFE (`energy="heteroscedastic_pc"`)

For each prediction path $p \in \{\text{"td"}, \text{"bu"}\}$ with base weight $w_{\ell,p}^{\text{base}}$ (`td_precision` / `bu_precision`), learned/inferred relative precision $\boldsymbol{\pi}_{\text{rel}}$, and optional external top-down task-attentional gain $\boldsymbol{\gamma}_{\ell, p}^{\text{att}} \ge 0$ (`attention_gains`):

$$
E_{\ell, p} = \frac{1}{2}\, w_{\ell, p}^{\text{base}} \sum_{i} \gamma_{\ell, p, i}^{\text{att}}
\Big[\pi_{\text{rel}, i}\,(z_{\ell, i} - \mu_{\ell, p, i})^2 - \log \pi_{\text{rel}, i}\Big]
$$

Key properties:
1. **Precision-weighted inference:** $\nabla_{z_{\ell, i}} E_{\ell, p} = w_{\ell,p}^{\text{base}} \gamma_{\ell,p,i}^{\text{att}} \pi_{\text{rel},i}(z_{\ell,i} - \mu_{\ell,p,i})$.
2. **Exact MLE stationary point (invariant to $\gamma^{\text{att}}$ and $w^{\text{base}}$):**
   $$\frac{\partial E_{\ell, p}}{\partial \rho_i} = \frac{1}{2} w_{\ell, p}^{\text{base}} \gamma_{\ell, p, i}^{\text{att}} \big(\pi_{\text{rel}, i}\epsilon_i^2 - 1\big) = 0 \iff \pi_{\text{rel}}^\star = \frac{1}{\mathrm{MSE}}$$
   (clamped smoothly in $(\pi_{\min}, \pi_{\max})$, preserving `bPC`'s `bu_precision << td_precision` balance without pathway hijacking).
3. **Live precision inference:** When `precision_stop_grad_to_source=False` (default), $\nabla_{\mathbf{c}_t} E_{\ell, p}$ flows directly into the orthogonal precision node(s) during settling so context states actively infer which sensory channels are currently reliable.
4. **Top-down attentional gating (`attention_gains`):** Passing `attention_gains={"obs": mask}` scales a channel's influence on perception and learning (or silences masked channels with `0.0`) without distorting $\boldsymbol{\pi}_{\text{rel}}$'s noise estimate.
5. **Active Inference Expected Ambiguity:** `model.expected_ambiguity(states_curr, observation)` computes the exact conditional differential entropy $H[p(o \mid s)] = \frac{1}{2}\sum_i \log(2\pi e / \pi_{\text{eff}, i})$.

### Compatibility & Guardrails

- Owned at `GraphModel.precision_heads` (`{}` when unused $\implies$ zero overhead and 100% backwards compatibility with existing checkpoints).
- Works natively with `tPC-H` + `tPC-E` eligibility traces (`"readout"` and `"accumulate"`, exact at $\alpha = 1$), `bPC`, `HEP`, `DpcModulatorNode`, `PcnConvNode`/`TpchConvNode`, `grouped_optimiser`, and `settle_diffrax`.
- `validate_pairings` enforces `energy="heteroscedastic_pc"` whenever `precision_parents` or `precision_paths` is active, preventing silent precision collapse under plain `"pc"`.

---

## How-To Example

```python
import jax.random as jr
from pc_nox.models.graph import GraphModel
from pc_nox.utils.node_specs import (
    add_heteroscedastic_precision,
    add_precision_modulator,
    make_config,
    make_tpch_specs,
)

# 1. Orthogonal precision modulator (use kind="pcn", "tpch_control", or "dpc_modulator")
specs = make_tpch_specs(obs_dim=16, num_hidden=2, min_width=32, leaky_top_layers=1)
specs = add_precision_modulator(
    specs, ["obs", "h1"],
    name="prec_ctx", kind="tpch_control", dim=8,
    granularity="unit", precision_min=0.05, precision_max=20.0,
)
cfg = make_config(specs, trace_mode="accumulate")
model = GraphModel(cfg, key=jr.PRNGKey(0))

# 2. Or intrinsic parent-driven heteroscedastic observation precision:
specs2 = add_heteroscedastic_precision(
    make_tpch_specs(obs_dim=16, num_hidden=2, min_width=32),
    "obs", sources="parents",
)
```
