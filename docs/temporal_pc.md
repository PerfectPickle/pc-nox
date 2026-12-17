# Temporal Predictive Coding & Multi-Horizon Forecasting

**Reference:** Ng-Kee-Kwong, J., Tang, M., Akam, T., & Bogacz, R. (2026). *Learning Complex Temporal Dependencies via Local Synaptic Plasticity*. bioRxiv ([10.64898/2026.07.09.737423](https://doi.org/10.64898/2026.07.09.737423)).

---

## 1. Hierarchical Temporal PC (tPC-H)

A tPC-H hierarchy chains three node roles (available both in standalone `TpchModel` and as `GraphModel` nodes `"tpch_control"`, `"tpch_hidden"`, `"tpch_obs"`):

- **Control node ($s_t$):** driven by its own previous state and optional external control input $x_t$:
  $$\hat{s}_t = \phi(W_{\text{rec}} s_{t-1} + W_{\text{in}} x_t)$$
- **Hidden node ($z_t$):** combines self-recurrence with both the previous and current states of its parent(s) $p$:
  $$\hat{z}_t = \phi(W_{\text{rec}} z_{t-1} + W_{\text{parents\_prev}} p_{t-1} + W_{\text{parents\_curr}} p_t)$$
- **Observation node ($y_t$):** linear readout of its parent's current state:
  $$\hat{y}_t = W_{\text{parents\_curr}} z_t$$

At every time step $t$, states are initialised by a top-down sweep (`init_activities`), settled by minimising free energy (via `settle_scan` or continuous-time `settle_diffrax`), updated locally (`param_grad`), and carried forward as `states_prev` for step $t+1$.

### Leaky Integration (`alpha`) & Eligibility Traces (tPC-E)

Setting `alpha` on temporal nodes (`tpch_control`, `tpch_hidden`) blends the instantaneous prediction with the node's previous state:

$$\hat{z}_t = (1 - \boldsymbol{\alpha}) \odot z_{t-1} + \boldsymbol{\alpha} \odot \phi(\text{pre}_t)$$

where $\boldsymbol{\alpha}$ may be either a uniform scalar in $(0, 1]$ or a fixed per-unit vector tuple (e.g. `log_spaced_alphas(width, max_delay=20)` spanning $[1/T_{\max}, 1.0]$ with zero new trainable parameters). Both `GraphModel` and `TpchModel` pair leaky nodes with `zero_eligibility_state`, `update_eligibility_state`, `param_grad_traced`, and traced scan runners (`pc_nox.models.graph.runners.make_train_step_traced` / `make_train_run_traced`, and `runners_temporal.make_train_step_traced` / `make_train_run_traced`). See [tPC-H + tPC-E](experimental_fusions/tpch_tpce.md) for `"readout"` vs `"accumulate"` trace modes and [Practical Design Guidelines for Deep & Temporal PC](temporal_design_guidelines.md) for critical configuration defaults (`orthogonal_penalty`, inner skips, `activity_norm="none"`, and `tanh`).

---

## 2. Multi-Horizon Delayed Forecast Training (`future_runners.py`)

`pc_nox.models.graph.future_runners` trains a temporal `GraphModel` to produce accurate open-loop forecasts $h$ steps into the future without modifying settling dynamics:

1. Keep a ring buffer (`StateHistory`) of the last $\max(h)$ settled states.
2. At time $t$, roll each stored anchor $z_{t-h}$ forward $h$ steps open-loop (`rollout_forecast`, applying `init_activities(..., observation=None, direction="td")` $h$ times) and compare to the frame $y_t$ that has just arrived:
   $$L_h = \frac{1}{2} \| y_t - \hat{y}_h(z_{t-h}) \|_2^2$$
3. Blend the delayed forecast gradient (truncated at anchor $z_{t-h}$, no BPTT beyond it) with the standard PC settled-energy gradient:
   $$g_{\text{total}} = w_{\text{pc}}\, g_{\text{pc}} + \sum_{h} w_{\text{future}}\, w_h\, \nabla_\theta L_h$$

---

## How-To Example

```python
import equinox as eqx
import jax.random as jr
import optax
from pc_nox.models.graph import GraphModel
from pc_nox.models.graph.future_runners import StateHistory, make_future_train_step
from pc_nox.models.graph.runners import zero_states
from pc_nox.utils.node_specs import make_tpch_config

cfg = make_tpch_config(
    obs_dim=16, num_hidden=4, min_width=8, alpha=0.5,
    skip_span=2, highway_every=2,
    config_kwargs={"bidirectional": True, "activity_norm": "rms", "highway_alpha": 0.1},
)
model = GraphModel(cfg, key=jr.PRNGKey(0))
p_opt, a_opt = optax.adam(1e-3), optax.sgd(0.1)
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

horizons = (1, 5, 10)
step = make_future_train_step(p_opt, a_opt, n_infer_steps=10, horizons=horizons, pc_weight=1.0, future_weight=0.5)
history = StateHistory(model, horizons, batch_size=1)
states_prev = zero_states(model, batch_size=1)

# Inside your frame loop:
# anchors, valid = history.anchors()
# model, opt_state, states_curr, *logs, forecasts, future_losses = step(
#     model, opt_state, {"obs": frame_t}, anchors, valid, states_prev=states_prev
# )
# history.push(states_curr)
# states_prev = states_curr
```
