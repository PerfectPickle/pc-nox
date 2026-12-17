# Practical Design Guidelines for Deep & Temporal Predictive Coding

This guide summarises general architectural and dynamical-systems takeaways for building stable, long-horizon temporal `GraphModel` networks (tPC-H, tPC-E eligibility traces, and multi-horizon forecasting). Several depth-scaling techniques that work well in **static** PCNs (e.g. image classification with HEP + RMSNorm + SiLU + outer skips) interact in non-obvious ways with **recurrent, leaky** temporal dynamics.

---

## Quick Checklist (Temporal Defaults vs Static Defaults)

| Design Choice | Static Deep PCN (e.g. MNIST / CIFAR) | Temporal PC with Leaky / Traced Layers |
| :--- | :--- | :--- |
| **Recurrent regularisation** | N/A | **`orthogonal_penalty > 0`, `orthogonal_scope="rec"`** (e.g. `0.05`) |
| **Weight decay scope** | `"all"` | `"ff"` if combined with `orthogonal_penalty` on `"rec"` |
| **Activity normalisation** | `activity_norm="rms"` | **`activity_norm="none"`** (especially with sparse/blank frames; see §2) |
| **Activation (`td_act_fn`)** | `"silu"` / `"gelu"` (with RMSNorm) | **`"tanh"`** (bounded, preserves decay amplitudes without RMSNorm) |
| **Skip placement** | `"outer"` or `"inner"` | **`skip_placement="inner"`** on leaky layers (avoids $1/\alpha$ blowup; see §3) |
| **Leakiness placement** | N/A | **Keep lowest 1–2 hidden layers non-leaky (`alpha=None`)**; leak/trace upper layers (§4) |
| **Trace mode** | N/A | **`trace_mode="accumulate"`** (required for per-unit log-spaced $\boldsymbol{\alpha}$) |
| **HEP strength** | `highway_alpha ≈ 0.1` | Modest (`highway_alpha ≈ 0.1`, default `highway_sigma=1e-3`); match `n_infer_steps` to depth |

---

## 1. Orthogonal Regularisation on Recurrent Weights (`orthogonal_scope="rec"`)

**General rule:** Whenever a temporal network must maintain information or autonomous timing across quiet gaps or long delays, regularise recurrent weights toward orthogonality (`orthogonal_penalty=0.05`, `orthogonal_scope="rec"`).

- **Why:** Standard uniform linear initialisation produces sub-critical recurrent matrices ($\rho(W_{\text{rec}}) < 1$). Without external drive (e.g. during blank frames or delay periods), unforced states contract exponentially toward zero, making autonomous phase/clock trajectories impossible.
- Pulling $W_{\text{rec}}^\top W_{\text{rec}} \to I$ keeps singular values near $1$ (eigenvalues near the unit circle), allowing states to rotate and persist cleanly across long gaps.
- **Watch out:** Never combine strong `weight_decay` on `"rec"` with `orthogonal_penalty` on `"rec"` — they pull singular values in opposite directions (`0` vs `1`). Use `weight_decay_scope="ff"` with `orthogonal_scope="rec"`.

---

## 2. `activity_norm="rms"` Hurts Sparse / Long-Delay Temporal Memory

**General rule:** Avoid `activity_norm="rms"` in temporal networks that rely on leaky decay, sparse events, or quiet/blank intervals; prefer bounded `tanh` with `activity_norm="none"`.

- **Why:** `RMSNorm` rescales every vector by $x / \sqrt{\text{mean}(x^2) + \epsilon}$ at every layer boundary:
  1. **Destroys radial / amplitude cues:** Slow leaky units encode elapsed time partly through smooth amplitude decay. Dividing out the RMS projects states onto a sphere, erasing decay magnitude at every hop.
  2. **Amplifies resting noise during blank frames:** When sensory input is zero/sparse and true activity shrinks, $1/\text{RMS}$ blows tiny noise back up to $\mathcal{O}(\sqrt{d})$, drowning out weak slow-memory signals.
- **When RMSNorm *can* still help:** On very deep networks driven by *dense, continuous, never-zero* sensory streams (e.g. natural video or pretrained vision latents) where activations never approach zero. Even then, exclude `"own_prev"` from `activity_norm_inputs` so recurrent self-memory isn't rescaled every step.
- **Paired activation:** `silu` was primarily paired with `RMSNorm` in static HEP networks. Without `RMSNorm`, unbounded `silu` can diverge to `NaN` over long online temporal runs; bounded `tanh` keeps states naturally well-behaved while preserving radial decay information.

---

## 3. Never Put Outer Skips on Leaky Nodes — Use `skip_placement="inner"`

**General rule:** When adding residual skips to a leaky temporal hierarchy (`alpha is not None`), use `skip_placement="inner"` (or restrict outer skips to non-leaky layers only).

- **Why:** By design (for unit-gain static skips), outer skips on `TpchControlNode` / `TpchHiddenNode` are added *after* the leaky blend:
  $$\hat{z}_t = (1 - \boldsymbol{\alpha}) \odot z_{t-1} + \boldsymbol{\alpha} \odot \phi(h_t) + \text{skip}(s_t)$$
  Iterating this recurrence integrates $\text{skip}(s_t)$ with a steady-state gain of **$1/\alpha_i$** (e.g. $20\times$–$30\times$ for slow units with $\alpha_i \approx 0.03$–$0.05$). Across stacked skip blocks, states snowball into large static fixed points that drown out recurrent dynamics and prediction errors.
- With `skip_placement="inner"`, the skip enters inside $h_t$ (concatenated with `parents_curr` and `parents_prev`) and is multiplied by $\boldsymbol{\alpha}$ inside the leaky blend, keeping state magnitudes bounded and participating cleanly in eligibility tracing.

---

## 4. Keep the Lowest Hidden Layer(s) Fast (`alpha=None`)

**General rule:** Leave at least the lowest 1–2 hidden layers closest to `obs` completely non-leaky (`alpha=None`), and place fixed log-spaced per-unit $\boldsymbol{\alpha}$ vectors on the upper layer(s) with `trace_mode="accumulate"`.

- **Why:** Making the layer directly above `obs` leaky smears sharp sensory transitions during settling and degrades both immediate reconstruction and delayed prediction. Non-leaky lower layers act as crisp nonlinear feature extractors, while upper layers with fixed log-spaced $\alpha_i \in [1/T_{\max}, 1.0]$ maintain mixed fast + slow basis dynamics without gate collapse.
- `pc_nox.utils.node_specs` provides two ready-made patterns via `make_tpch_specs` / `make_tpch_config`:
  - **Top-layers-only** (`leaky_top_layers=1` or `2`, `max_delay=T_max`): only `core` (and optionally `h0`) is leaky/traced; all lower hidden layers are fast (`alpha=None`). Works especially well in compact hierarchies (1–6 hidden layers).
  - **Hierarchical timescale ramp** (`fast_bottom_layers=1` or `2`, `max_delay=T_max`, `max_delay_bottom=4`): keeps the bottom 1–2 hidden layers fast (`alpha=None`), and geometrically ramps maximum leakiness from `1 / max_delay_bottom` just above them up to `1 / max_delay` at `core`. Useful in deep stacks where intermediate layers also need bridging timescales.

---

## 5. Depth, Settling Budget, HEP & Benchmark Sanity Checks

- **Match `n_infer_steps` to network depth:** Local PC errors propagate roughly 1 hop per settling step. In a 22-hidden-layer stack with only 20 settling steps, the lowest layer absorbs nearly all sensory surprise (`|td_err|` can be $50\times$–$100\times$ smaller at `core` than at `h21`), starving upper eligibility traces of error signal ($\Delta W = -\varepsilon \odot E \approx 0$). Increase `n_infer_steps` (e.g. `>= num_hidden + 5`) or use a shallower stack when the sensory dimensionality doesn't require 20+ layers.
- **Keep HEP gentle in temporal nets:** Modest `highway_alpha ≈ 0.1` (default `highway_sigma=1e-3`) stabilises deep settling without perturbing recurrent trajectories; aggressively increasing both `highway_alpha` and `highway_sigma` alongside unbounded activations risks `NaN` divergence.
- **Check `FUTURE_HORIZON` vs gap length when benchmarking:** In `make_future_train_step` / `make_future_train_step_traced`, the $h$-step rollout gradient (`grads_f`) directly backpropagates across $h$ open-loop steps. If a benchmark's silent gap is $\le h$ (e.g. `CrossingEnv(width=8, spawn_interval=13)` has a 5-frame gap = `FUTURE_HORIZON=5`), short-horizon rollout alone bridges it without testing long-range memory. Score reappearance frames whose anchor `t - h` falls strictly inside the silent gap to measure genuine long-horizon credit assignment.

---

## Reference Ablation (`CrossingEnv`, `width=8`, `spawn_interval=23`, `FUTURE_HORIZON=5`)

In `CrossingEnv(width=8, spawn_interval=23)`, a pixel crosses for 8 frames followed by **15 frames of blackness** (`3×` longer than `FUTURE_HORIZON=5`). Measured over the final 20 cycles after 4,600 online frames (`t+5 reapp` = forecast MSE on reappearance phases `0..4`, where `0.50` = predicts all black and `0.00` = perfect; `spawn_px` = predicted pixel brightness at the exact spawn frame, target `1.0`):

| Configuration | `t+5 reapp (0..4)` | `t+5 spawn_px` | Takeaway |
| :--- | :---: | :---: | :--- |
| `1h-w64`, no `orthogonal_penalty` | `0.443` | `0.085` | Sub-critical `op_rec` collapses across 15 blank frames |
| `1h-w64`, `orth=0.05`, `fast_bottom=0` (leaky bottom) | `0.449` | `0.060` | Leaky lowest hidden layer smears sensory events |
| `1h-w64`, `orth=0.05`, plain non-leaky (`PC+fut`) | `0.099` | `0.717` | Orthogonal `op_rec` enables a 23-step clock |
| `1h-w64`, `orth=0.05`, `fast_bottom=1` + traced | **`0.035`** | **`0.831`** | Fast bottom + log-spaced traced `core` cuts error ~3× further |
| `6h-w32`, `inner`, `orth=0.05`, plain non-leaky | `0.377` | `0.127` | Deeper non-leaky stack struggles to lock onto period 23 |
| `6h-w32`, `inner`, `orth=0.05`, `leaky_top=2` + traced | **`0.154`** | **`0.541`** | Multi-timescale eligibility traces strongly improve deeper learning |
| `22h-w32`, `fb2`, `inner`, `orth=0.05`, **`activity_norm="rms"`** | `0.517` | `0.025` | RMSNorm erases blank-gap memory completely |
| `22h-w32`, `fb2`, `inner`, `orth=0.05`, **`activity_norm="none"`** | **`0.133`** | **`0.577`** | Removing RMSNorm + inner skips + `orth` + `tanh` unlocks 22-layer learning |
