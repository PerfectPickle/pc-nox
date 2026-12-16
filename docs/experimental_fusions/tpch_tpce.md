# tPC-H + tPC-E: Nonlinear Hierarchical Eligibility Traces

**Origin papers:** Ng-Kee-Kwong et al. (2026) introduce hierarchical tPC-H (nonlinear hidden dynamics, no traces) and single-layer tPC-E (linear internal dynamics with leaky states and eligibility traces, moving nonlinearity to the readout) separately. `pc-nox` fuses both in `TpchModel` (`control_alpha`, `hidden_alphas`, `trace_mode`) and leaky `GraphModel` tPC-H nodes (`NodeSpec.alpha`).

---

## 1. Leaky Nonlinear Hierarchical Dynamics

Each leaky layer $\ell$ with leak rate $\alpha_\ell \in (0, 1]$ retains tPC-H's nonlinearity $\phi$ inside the leaky blend:

$$
\hat{z}_{\ell, t} = (1 - \alpha_\ell)\, z_{\ell, t-1} + \alpha_\ell\, \phi(h_{\ell, t})
$$

where $h_{\ell, t} = W_{\text{rec}} z_{\ell, t-1} + W_{\text{parents\_prev}} p_{\ell, t-1} + W_{\text{parents\_curr}} p_{\ell, t}$ (or $W_{\text{rec}} s_{t-1} + W_{\text{in}} x_t$ for the control layer). Setting $\alpha_\ell = \text{None}$ or $\alpha_\ell = 1$ recovers standard tPC-H exactly.

All three weights of a leaky hidden layer — including $W_{\text{parents\_curr}}$ — receive traces because their contribution persists forward through $z_{\ell, t}$'s own leaky memory. The memoryless observation readout is never traced.

---

## 2. Two Trace Modes (`trace_mode`)

Because the source tPC-E derivation uses linear internal dynamics ($\phi' \equiv 1$), placing $\phi'(h_{\ell, t})$ for nonlinear dynamics introduces an open modelling choice. `TpchModel` implements both modes:

### `"readout"` Mode (Default, $\mathcal{O}(d_{\text{in}})$ Memory)

Each trace is a **vector** matching the weight's input $u_t$, and $\phi'$ is applied once at read-out:

$$
e_t = (1 - \alpha_\ell)\, e_{t-1} + \alpha_\ell\, u_t, \qquad \nabla_W^{\text{traced}} F_t = -\big(\phi'(h_{\ell, t}) \odot \varepsilon_{\ell, t}\big)\, e_t^\top
$$

### `"accumulate"` Mode ($\mathcal{O}(d_{\text{out}} \times d_{\text{in}})$ Memory)

Each trace is a **matrix** matching the weight $W$, folding each time step's own $\phi'(h_{\ell, t})$ into the trace accumulation:

$$
E_t = (1 - \alpha_\ell)\, E_{t-1} + \alpha_\ell\, \phi'(h_{\ell, t})\, u_t^\top, \qquad \nabla_W^{\text{traced}} F_t = -\varepsilon_{\ell, t} \odot_{\text{row}} E_t
$$

Both modes coincide identically at $\alpha_\ell = 1$ (collapsing to exact `param_grad`) and diverge for $\alpha_\ell < 1$ over multiple time steps. Both inherit the slow-weight approximation from the source paper's S4 Appendix.
