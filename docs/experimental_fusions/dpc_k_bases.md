# DPC-Modulated $K$-Basis Transitions in tPC-H

**Origin papers:** Jiang & Rao (2024), *Dynamic Predictive Coding* (PLOS Comput Biol), fused with Ng-Kee-Kwong et al. (2026), *tPC-H + tPC-E*.

Standard `TpchHiddenNode` and `TpchControlNode` use a single fixed recurrent matrix $W_{\text{rec}}$, so parents or control inputs can only bias the pre-activation *additively*. This fusion equips `tPC-H` channels (defaulting to `op_rec`) with multiplicative, context-modulated transition operators (`pc_nox/models/graph/nodes/modulation.py`) via `NodeSpec.options` or the `add_k_bases` spec transform.

---

## 1. Mathematical Formulation

Given a 1-D modulation source $m_t$, a lightweight `HyperNet` $\mathcal{H}_\theta$ (linear by default, or a 2-layer LayerNorm+ELU MLP when `mod_hidden` is set) generates modulation weights $\mathbf{w}_t = g(\mathcal{H}_\theta(m_t))$. Each modulated channel replaces $W x$ with one of three modes (`mod_mode`):

1. **`"basis"` (exact DPC Eq. 2):** $K$ independent learnable matrices $\{V_k\}_{k=1}^K$:
   $$\text{op}(x; \mathbf{w}_t) = \sum_{k=1}^K w_{t,k}\, (V_k x) \quad [+ b]$$
   Computed as $\sum_k w_{t,k}(V_k x)$ via `jnp.einsum`, avoiding per-example $(d_{\text{out}} \times d_{\text{in}})$ materialisation under `vmap`.
2. **`"low_rank"` (scalable residual bases):** A shared base matrix $V_0$ plus $K$ rank-$r$ perturbations:
   $$\text{op}(x; \mathbf{w}_t) = V_0 x + \sum_{k=1}^K w_{t,k}\, A_k (B_k x) \quad [+ b]$$
3. **`"gain"` (per-unit multiplicative gain / FiLM, DPC SI Eq. 43):** A single matrix $V_0$ modulated elementwise on its input:
   $$\text{op}(x; \mathbf{g}_t) = V_0 (\mathbf{g}_t \odot x) \quad [+ b], \qquad \mathbf{g}_t = 1 + \tanh(\mathcal{H}_\theta(m_t)) \text{ or } 1 + \mathcal{H}_\theta(m_t)$$

Normalisation (`mod_norm`): `"softmax"` (convex combination, spectral-norm-safe under `orthogonal_penalty`), `"none"` (unbounded linear, DPC Eq. 7), `"tanh"` (bounded signed, allowing a single basis to encode opposite velocities via $\pm w_k$), or `"gain_tanh"` / `"gain_linear"` for `"gain"` mode.

### Compatibility with tPC-E Eligibility Traces & Depth Scaling

Each basis matrix $V_k$ is stored as an individual 2-D leaf, so:
- `orthogonal_penalty` (`orthogonal_scope="rec"`) pulls every individual $V_k$ toward orthogonality.
- `weight_norm="variance"` normalises every basis independently.
- **tPC-E eligibility traces** (`"readout"` and `"accumulate"`, including per-unit vector $\boldsymbol{\alpha}$) track effective input $u_{t,k} = w_{t,k} x$ per basis and match exact `param_grad` identically at $\alpha = 1$.
- Fully compatible with `bPC`, `HEP`, `skips`, `RMSNorm`, `Meta-PCN`, `settle_diffrax`, `future_runners`, and JSON checkpoints.

---

## 2. Empirical Findings (Online 4-Regime Switching Ring)

Tested strictly online (1,800 frames, 4 velocity regimes $\{+1, -1, +2, -2\}$ switching every 15 steps, `tanh`, `orthogonal_penalty=0.05`, Stage-1 traced `core`):

| Configuration | Params | Overall MSE | Steady MSE | Post-Switch +1 | Post-Switch +2 |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Baseline `tPC-H` ($K=1$, traced) | 2,080 | 0.04797 | 0.04614 | 0.07990 | 0.05191 |
| **`LowRank(K=4, r=4)` on `op_rec`, `src=parents_curr`** | **3,240** | **0.04164** | **0.03937** | 0.07528 | 0.05079 |
| **`K=2` `op_rec`, `src=parents_curr`, `softmax`** | **2,660** | **0.04394** | **0.04257** | **0.06402** | **0.03990** |
| `K=4` `op_rec`, `src=parents_curr`, `norm=tanh` | 3,752 | 0.04739 | 0.04662 | 0.06460 | 0.04437 |
| `K=4` `rec+pp+pc` (all channels), `src=parents_curr` | 6,824 | 0.09295 | 0.09029 | 0.11952 | 0.09073 |
| `K=4` `op_rec`, `src=parents_prev` (frozen at $t$) | 3,752 | 0.11279 | 0.10956 | 0.14117 | 0.10970 |
| `K=4` `op_rec`, `src=own_prev` (frozen at $t$) | 3,752 | 0.09892 | 0.09621 | 0.12924 | 0.09964 |
| *Control-conditioned:* Baseline additive `control_input` | 2,160 | 0.06470 | 0.06290 | 0.08959 | 0.08049 |
| *Control-conditioned:* **`K=4` `core(ctrl->rec)` + `h(pc->rec)`** | **4,620** | **0.05369** | **0.05203** | **0.06423** | **0.05100** |

**Key design takeaways:**
1. **Modulate `op_rec` only (`mod_channels=("rec",)`):** Adding $K$ bases to `op_parents_prev` / `op_parents_curr` creates redundant bilinear over-parameterisation and degrades online learning (~2× worse).
2. **Modulate from a *live inferred* current-step source (`parents_curr`, or `control_input`):** Using frozen $t-1$ states (`parents_prev`, `own_prev`) blocks inference gradients from correcting the active regime during step-$t$ settling (2–2.5× worse).
3. **`LowRank` and modest $K$ (`K=2..4`) excel online:** Sharing a base matrix $V_0$ while specialising rank-$r$ perturbations learns shared spatial geometry immediately without splitting online data $K$-ways.

---

## 3. How-To Example

```python
import jax.random as jr
from pc_nox.models.graph import GraphModel
from pc_nox.utils.node_specs import add_k_bases, make_config, make_tpch_specs

specs = make_tpch_specs(
    obs_dim=16, num_hidden=2, min_width=16,
    leaky_top_layers=1, max_delay=15,
)
# Low-rank DPC modulation on hidden recurrent channels (or mod_mode="basis", num_bases=4)
specs = add_k_bases(
    specs, ["h0", "h1"], num_bases=4,
    mod_mode="low_rank", mod_rank=4,
    mod_channels=("rec",), mod_source="parents_curr",
)
cfg = make_config(
    specs, td_act_fn="tanh",
    orthogonal_penalty=0.05, orthogonal_scope="rec",
    trace_mode="accumulate",
)
model = GraphModel(cfg, key=jr.PRNGKey(0))
```

## Practical Assessment

- **Standalone vs. Orthogonal DPC:** For unconditioned sequence modelling (`mod_source="parents_curr"`), standalone $K$-basis modulation is strictly outperformed by an [Orthogonal DPC Modulator](orthogonal_dpc.md) (`0.0353` vs `0.0394` steady MSE, plus better noise robustness and zero-shot compositionality).
- **Where standalone `add_k_bases` still shines:** **Action/control-conditioned world models** (`mod_source="control_input"`), where an external action or ego-motion vector $u_t \in \mathbb{R}^{d_u}$ multiplicatively switches transition dynamics (`0.0520` vs `0.0629` additive `control_input`, and `sw+2`: `0.0510` vs `0.0805`). See the [Architecture Selection Guide](../architecture_selection_guide.md).
