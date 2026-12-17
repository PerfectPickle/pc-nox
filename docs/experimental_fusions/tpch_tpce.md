# tPC-H + tPC-E: Nonlinear Hierarchical & Multi-Timescale Eligibility Traces

**Origin papers:** Ng-Kee-Kwong et al. (2026) introduce hierarchical tPC-H (nonlinear hidden dynamics, no traces) and single-layer tPC-E (linear internal dynamics with leaky states and eligibility traces, moving nonlinearity to the readout) separately. `pc-nox` fuses both in `GraphModel` (`NodeSpec.alpha`, `zero_eligibility_state`, `update_eligibility_state`, `param_grad_traced`, and `graph.runners.make_train_step_traced` / `make_train_run_traced`) and `TpchModel` (`control_alpha`, `hidden_alphas`, `trace_mode`).

---

## 1. Leaky Nonlinear Hierarchical Dynamics

Each leaky node/layer $\ell$ with leak rate $\boldsymbol{\alpha}_\ell \in (0, 1]^{d_\ell}$ (either a uniform scalar $\alpha_\ell \in (0, 1]$ or a fixed per-unit vector $\boldsymbol{\alpha}_\ell = (\alpha_{\ell, 1}, \dots, \alpha_{\ell, d_\ell})$) retains tPC-H's nonlinearity $\phi$ inside the leaky blend:

$$
\hat{z}_{\ell, t} = (1 - \boldsymbol{\alpha}_\ell) \odot z_{\ell, t-1} + \boldsymbol{\alpha}_\ell \odot \phi(h_{\ell, t})
$$

where $h_{\ell, t} = W_{\text{rec}} z_{\ell, t-1} + W_{\text{parents\_prev}} p_{\ell, t-1} + W_{\text{parents\_curr}} p_{\ell, t} + b_\ell$ (or $W_{\text{rec}} s_{t-1} + W_{\text{in}} x_t + b$ for the control node; inputs include any active activity-norm statistic + affine gain). Setting $\alpha_\ell = \text{None}$ or $\boldsymbol{\alpha}_\ell = \mathbf{1}$ recovers standard tPC-H exactly.

All top-down weights and biases of a leaky node — including $W_{\text{parents\_curr}}$ — receive traces because their contribution persists forward through $z_{\ell, t}$'s own leaky memory. Non-leaky parameters (observation readouts, non-leaky hidden or static nodes, bottom-up weights $W_{\text{bu}}$, and outer skip projections added after the leaky mix) keep their exact instantaneous `param_grad`.

---

## 2. Two Trace Modes (`trace_mode`)

Because the source tPC-E derivation uses linear internal dynamics ($\phi' \equiv 1$), placing $\phi'(h_{\ell, t})$ for nonlinear dynamics introduces an open modelling choice. Both `GraphModel` and `TpchModel` implement both modes (with precision-scaled error $\tilde{\varepsilon}_{\ell, t} = w_{\ell, \text{td}} (z_{\ell, t} - \hat{z}_{\ell, t})$):

### `"readout"` Mode (Default, Scalar $\alpha_\ell$ Only, $\mathcal{O}(d_{\text{in}})$ Memory)

Each weight trace is a **vector** matching the weight's input $u_t$ (and each bias trace is a scalar tracking constant input $1$), with $\phi'$ applied once at read-out:

$$
e_t = (1 - \alpha_\ell)\, e_{t-1} + \alpha_\ell\, u_t, \qquad \nabla_W^{\text{traced}} F_t = -\big(\phi'(h_{\ell, t}) \odot \tilde{\varepsilon}_{\ell, t}\big)\, e_t^\top
$$

### `"accumulate"` Mode (Scalar or Per-Unit Vector $\boldsymbol{\alpha}_\ell$, $\mathcal{O}(d_{\text{out}} \times d_{\text{in}})$ Memory)

Each weight trace is a **matrix** matching $W$, folding each time step's own $\phi'(h_{\ell, t})$ and per-unit leak rate $\alpha_{\ell, i}$ into the trace accumulation row-by-row:

$$
E_{t, ij} = (1 - \alpha_{\ell, i})\, E_{t-1, ij} + \alpha_{\ell, i}\, \phi'(h_{\ell, t, i})\, u_{t, j}, \qquad \nabla_W^{\text{traced}} F_t = -\tilde{\varepsilon}_{\ell, t} \odot_{\text{row}} E_t
$$

For nodes with a bias $b_\ell \in \mathbb{R}^{d_\ell}$ (viewing $b_\ell$ as multiplying constant input $1$):

$$
e_{b, t, i} = (1 - \alpha_{\ell, i})\, e_{b, t-1, i} + \alpha_{\ell, i}\, \phi'(h_{\ell, t, i}), \qquad \nabla_{b_\ell}^{\text{traced}} F_t = -\tilde{\varepsilon}_{\ell, t} \odot e_{b, t}
$$

Both modes coincide identically at $\boldsymbol{\alpha}_\ell = \mathbf{1}$ (collapsing to exact `param_grad`) and diverge for $\alpha < 1$ over multiple steps. Per-unit vector $\boldsymbol{\alpha}_\ell$ strictly requires `trace_mode="accumulate"` (enforced at config construction). Both modes inherit the slow-weight approximation from the source paper's S4 Appendix.

---

## 3. Stage 1: Hierarchical Separation + Fixed Log-Spaced Per-Unit $\boldsymbol{\alpha}$

To avoid state smearing in sensory layers, collapsing learned gates, and retroactive derivative distortion across long traces, `pc-nox` provides first-class support for a three-part Stage 1 temporal architecture:

1. **Fast non-leaky lower layers (`alpha=None`):** Hidden layers closest to the observation remain completely non-leaky, acting as crisp nonlinear feature extractors that absorb immediate sensory prediction errors during settling.
2. **Fixed log-spaced per-unit $\boldsymbol{\alpha}$ at the top:** The control node (and optionally the highest hidden node) receives a fixed tuple of per-unit leak rates log-spaced across $[1/T_{\max}, 1.0]$ via `log_spaced_alphas(size, max_delay=T_max)` (e.g. $[0.05, 1.0]$ for $T_{\max} = 20$). Fast units ($\alpha_i \approx 1$) track sharp updates while slow units ($\alpha_i \ll 1$) maintain long eligibility traces. Because $\boldsymbol{\alpha}$ is stored as a static config tuple, it introduces **zero new trainable parameters** and **zero new nonlinearities** inside `settle_scan` or `settle_diffrax`.
3. **Exclusive `"accumulate"` mode:** Automatically selected by `make_tpch_config` whenever any node uses a per-unit vector `alpha`, and strictly enforced by `GraphModelConfig` and `TpchConfig`.

### Compatibility Enforcement

- Per-unit vector `alpha` requires `trace_mode="accumulate"` and 1-D dense temporal nodes (`tpch_control`, `tpch_hidden`).
- Non-temporal / clamped nodes (`pcn`, `pcn_conv`, `tpch_obs`, `input`, `aux`) reject `alpha` at build time and in `validate_pairings`.
- Eligibility-traced methods (`zero_eligibility_state`, `update_eligibility_state`, `param_grad_traced`) require squared-error `"pc"` energy on leaky nodes and reject frozen-context Meta-PCN energies (`"meta"`, `"meta_ce"`).

See [Practical Design Guidelines for Deep & Temporal PC](../temporal_design_guidelines.md) for empirically verified configuration defaults (recurrent `orthogonal_penalty`, `skip_placement="inner"` on leaky layers, avoiding `activity_norm="rms"` on sparse/blank-gap temporal tasks, and using bounded `tanh`).

---

## 4. How-To Example

```python
import equinox as eqx
import jax.random as jr
import optax
from pc_nox.models.graph import GraphModel
from pc_nox.models.graph.runners import make_train_run_traced
from pc_nox.utils.node_specs import make_tpch_config

# Option A: Leaky top layers only (`core` gets log-spaced per-unit alpha; all lower hidden layers `alpha=None`)
cfg = make_tpch_config(
    obs_dim=16,
    num_hidden=3,
    min_width=16,
    leaky_top_layers=1,   # use 2 to also make the highest hidden layer `h0` multi-timescale
    max_delay=20,         # alpha_i log-spaced in [0.05, 1.0]
    input_size=4,
)

# Option B: Hierarchical timescale ramp (lowest `fast_bottom_layers` hidden layer(s) stay `alpha=None`;
# every layer above ramps maximum leakiness geometrically from `max_delay_bottom` up to `max_delay` at `core`)
cfg_ramp = make_tpch_config(
    obs_dim=16,
    num_hidden=6,
    min_width=16,
    fast_bottom_layers=1, # `h5` (+ `obs`) non-leaky; `h4`..`core` ramp from delay 2 up to delay 30
    max_delay=30,
    max_delay_bottom=2,
)

model = GraphModel(cfg, key=jr.PRNGKey(0))
p_opt, a_opt = optax.adam(1e-3), optax.sgd(0.1)
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

train_run = make_train_run_traced(p_opt, a_opt, n_infer_steps=10, run_length=25)
# model, opt_state, elig_state, states_curr, *logs = train_run(
#     model, opt_state, {"obs": obs_seq}, control_inputs=ctrl_seq
# )
```
