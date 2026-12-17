# Orthogonal DPC Modulators & Adaptive Surprise-Gated Dynamics

**Origin papers:** Jiang & Rao (2024), *Dynamic Predictive Coding* (PLOS Comput Biol), fused orthogonally with `tPC-H + tPC-E` (`GraphModel`).

Rather than replacing `tPC-H`, an orthogonal **`DpcModulatorNode`** (`kind="dpc_modulator"`, `pc_nox/models/graph/nodes/dpc.py`) sits alongside `TpchControlNode` (at level 0, or stacked hierarchically) and broadcasts a low-dimensional regime/context state $\mathbf{r}^h_t \in \mathbb{R}^{N_h}$ to one or more `tPC-H` layers via `NodeSpec.modulator_parents`. Downstream targets receive $\mathbf{r}^h_t$ through `NodeInputs.modulator_curr` to multiplicatively reconfigure their transition operators ($K$-basis, low-rank perturbation, or per-unit FiLM gain).

---

## 1. Three Temporal Prior Modes (Improving on Vanilla DPC)

Vanilla 2-level DPC uses an unconditional zero-mean prior $p(\mathbf{r}^h) = \mathcal{N}(0, I)$ with no temporal continuity, while 3-level DPC relies on a brittle offline binary threshold $b_t = (\|\epsilon_t\|^2 > \rho)$. `DpcModulatorNode` provides three modes (`dynamics_mode`):

1. **`"static"` (Vanilla DPC Eq. 4):** $\bar{\mathbf{r}}^h_t = \mathbf{0}$ (or learned `prior` / parent drive).
2. **`"sticky"` (Fixed persistence prior, optional recurrent meta-dynamics):**
   $$\bar{\mathbf{r}}^h_t = (1 - \alpha_{\text{mod}})\,\mathbf{r}^h_{t-1} + \alpha_{\text{mod}}\,\mu_{\text{target}}$$
   where $\mu_{\text{target}} = \mathbf{0}$ (pure persistence) or $\phi(W_{\text{rec}}\mathbf{r}^h_{t-1} [+ W_p p_t] [+ W_{\text{in}} x_t] + b)$ when `use_recurrent=True` / parents / control input are enabled.
3. **`"adaptive"` (Online Normalized Surprise Gate, `adaptive_dpc.py`):**
   Using the prior prediction error $\epsilon_{m,t}$ at downstream clamped observations and Winsorised running EWMA statistics $(\mu_{m,t-1}, v_{m,t-1})$:
   $$z_{m,t} = \frac{\epsilon_{m,t} - \mu_{m,t-1}}{\sqrt{v_{m,t-1} + \epsilon_0}}, \qquad
     g_{m,t} = \sigma\!\left(\frac{z_{m,t} - \theta}{\tau}\right) \in (0, 1)$$
   $$\alpha_t = \alpha_{\min} + (\alpha_{\max} - \alpha_{\min})\,g_{m,t}, \qquad
     w_{\text{td}, t} = w_{\text{td}}\,\big(1 - (1 - \gamma_{\min})\,g_{m,t}\big)$$
   During steady regimes ($g_{m,t} \approx 0$), strong persistence rejects sensor noise; on sudden regime switches ($g_{m,t} \approx 1$), persistence relaxes smoothly so lower-level prediction errors snap $\mathbf{r}^h_t$ into the new dynamical basin.

---

## 2. Empirical Findings (Online 4-Regime Switching Ring, Width 16)

Strictly online (1,800 frames, 4 velocity regimes $\{+1,-1,+2,-2\}$ switching every 15 steps; `tanh`, `orthogonal_penalty=0.05`, Stage-1 traced `core`). Evaluated on clean stream, noisy stream ($\sigma = 0.15$), and **zero-shot compositional generalisation** (trained on single blob, tested on unseen double-bar pattern):

| Configuration | Params | Clean Steady | Clean `r5` (5-step rollout) | Noisy Steady ($\sigma=0.15$) | Zero-Shot Unseen Shape `r5` |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Baseline `tPC-H` ($K=1$, traced) | 2,080 | 0.04614 | 0.12038 | 0.06389 | 0.09437 |
| Feature 1: parent-mod `LowRank(K=4,r=4)` | 3,240 | 0.03937 | 0.11196 | — | — |
| `OrthDPC(h0,h1)` `static` (vanilla DPC) | 3,176 | 0.04325 | 0.11460 | 0.05570 | — |
| `OrthDPC(h0,h1)` **`sticky` (`a=0.05`)** | 3,176 | **0.03826** | **0.10675** | **0.05359** | — |
| `OrthDPC(h0,h1)` **`sticky+rec` (`a=0.1`)** | 3,248 | **0.03529** | 0.10915 | — | — |
| `OrthDPC(h0,h1)` **`adaptive` (`LR K=4,r=4,d=8`)** | 3,176 | **0.03857** | **0.10771** | **0.05386** | **0.07612** |
| `PerLayer OrthDPC(h0,h1)` `adaptive` (`LR K=4`) | 3,176 | **0.03829** | 0.10936 | **0.05383** | 0.08291 |
| `OrthDPC(h0,h1)` `adaptive` **`Gain(FiLM)` (`d=8`)** | **2,368** | 0.04555 | **0.08487** | — | — |
| `OrthDPC(core+h0+h1)` `adaptive` (`LR K=4`) | 3,724 | 0.06413 | 0.24178 | — | — |

**Key design takeaways:**
1. **Leave `core` unmodulated; modulate fast hidden layers (`h0, h1`):** Modulating the slow Stage-1 traced `core` interferes with its multi-timescale eligibility memory, whereas placing `DpcModulatorNode` orthogonal to `core` and modulating `["h0", "h1"]` improves steady MSE by up to **−24%** and zero-shot 5-step rollout MSE by **−19%**.
2. **Temporal continuity priors (`sticky` / `adaptive`) beat vanilla `static` DPC** across both clean and noisy streams (−11% clean steady MSE, −16% noisy MSE vs baseline). Adding `use_recurrent=True` yields the lowest clean steady error (`0.03529`).
3. **Global vs per-layer:** Both match on 1-step steady MSE; a **single global bottleneck ($N_h = 4\text{--}8$)** yields sharper multi-step compositional rollouts (`0.0761` vs `0.0829`).
4. **Choosing $K$ and mode:** `LowRank(K=4, r=4)` gives the best 1-step online accuracy (saturating by $K=4\text{--}8$); **`Gain(FiLM)`** gives the best 5-step open-loop rollout accuracy (`0.0849`, −30% vs baseline) at minimal parameter cost.

---

## 3. How-To Example

```python
import equinox as eqx
import jax.random as jr
import optax
from pc_nox.models.graph import GraphModel
from pc_nox.models.graph.adaptive_dpc import make_train_run_traced_adaptive
from pc_nox.models.graph.optim_utils import grouped_optimiser
from pc_nox.utils.node_specs import add_dpc_modulator, make_config, make_tpch_specs

specs = make_tpch_specs(
    obs_dim=16, num_hidden=2, min_width=16,
    leaky_top_layers=1, max_delay=15,
)
specs = add_dpc_modulator(
    specs, ["h0", "h1"],
    name="dpc_mod", dim=8,
    num_bases=4, mod_mode="low_rank", mod_rank=4,
    dynamics_mode="adaptive", td_precision=0.5,
)
cfg = make_config(
    specs, td_act_fn="tanh",
    orthogonal_penalty=0.05, orthogonal_scope="rec",
    trace_mode="accumulate",
)
model = GraphModel(cfg, key=jr.PRNGKey(0))
p_opt = optax.adam(1e-3)
a_opt = grouped_optimiser(cfg, optax.sgd, 0.15, {"kind:dpc_modulator": 2.0}, target="states")
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

train_run = make_train_run_traced_adaptive(p_opt, a_opt, n_infer_steps=15, run_length=50)
```

## Practical Assessment & Gotchas

- **Best general-purpose upgrade to `tPC-H`:** Start with a **single global** `DpcModulatorNode` (`dim=4..8`) modulating only the **fast lower hidden layers** (`h0, h1`), leaving Stage-1 leaky/traced `core` unmodulated.
- **`Gain` vs. `LowRank`:** Use `mod_mode="gain"` (FiLM) as the default for multi-step rollouts and high-dimensional/visual models; use `mod_mode="low_rank"` (`K=4, r=4`) for sharpest 1-step discrete regime switching.
- **Global vs. Per-Layer:** On compact stacks, a single global modulator beat per-layer modulators on zero-shot compositional rollouts (`0.0761` vs `0.0829`) with lower overhead. Use `add_per_layer_dpc_modulators` only on deep multi-timescale stacks where layer dynamics switch on separate clocks.
- **`adaptive` gate guard:** Calling `settle_scan` / `settle_diffrax` (or standard runners like `make_train_step` / `make_future_train_step_traced`) on an `adaptive` modulator with observed data and `modulator_gates=None` emits a `UserWarning`, because omitting gates leaves the modulator locked at `alpha_min`. Either use `adaptive_dpc.py` runners, pass `modulator_gates` explicitly, or switch to `dynamics_mode="sticky"` when using standard/future runners. See the [Architecture Selection Guide](../architecture_selection_guide.md).
