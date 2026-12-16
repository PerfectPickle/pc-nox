# Meta-PCN & Variance-Based Weight Normalisation

**Reference:** Ha, M. H., Kim, H., Sung, Y., Jo, Y., Kang, M. S., & Lee, S. W. (2026). *Stable and Scalable Deep Predictive Coding Networks with Meta-Prediction Errors*. ICLR 2026 ([OpenReview](https://openreview.net/forum?id=kE5jJUHl9i)), Sec. 4.1–4.2, Alg. 1, App. D & F.

---

## 1. Meta-Prediction Error Inference (`energy="meta"`, `"meta_ce"`)

Standard PC minimises $\mathcal{F}(z) = \frac{1}{2}\sum_\ell \|z_\ell - \phi(h_\ell)\|_2^2$, whose nonlinear feedback dynamics can starve interior layers of prediction errors (gradient starvation) or cause exploding/vanishing prediction errors (EVPE).

**Meta-PCN** freezes the predictions and activation derivatives at the feedforward initialisation point $z^{(0)}$:

$$
c_\ell := \phi\!\big(h_\ell^{(0)}\big), \qquad D_\ell^{(0)} := \operatorname{diag}\!\big(\phi'(h_\ell^{(0)})\big), \qquad \tilde{\delta}_\ell := z_\ell - c_\ell
$$

Inference minimises the linearised "error-of-errors" (meta-PE) objective $\mathcal{J}(\tilde{\delta})$ whose gradient with respect to every inferred state $z_\ell$ is the linear stationarity map:

$$
\nabla_{z_\ell} \mathcal{J} = \tilde{\delta}_\ell - W_\ell^\top D_{\ell+1}^{(0)} \tilde{\delta}_{\ell+1}
$$

In `pc-nox` (`energies.py`), this is realised cleanly as a sum of per-node local energies using a per-settle frozen context (`GraphModel.frozen_context`):

$$
E_k^{\text{meta}} = \frac{1}{2} \| z_k - c_k \|_2^2 \;-\; \Big\langle \operatorname{sg}\!\big(D_k^{(0)} (z_k - c_k)\big),\; h_k \Big\rangle
$$

where $h_k$ is node $k$'s live pre-activation. For classification leaves, `"meta_ce"` replaces the squared error with cross-entropy against the frozen logits $c_L$.

### Parameter Learning (Eq. 27 / App. F)

Weight updates do **not** differentiate through $\mathcal{J}$ (which would introduce second derivatives). Instead, `model.param_grad(..., states_init=z0)` rebuilds the frozen context in **learning mode** (`learning=True`), dropping the coupling term and differentiating the standard PC/CE loss against the forward pass evaluated at $z^{(0)}$:

$$
\mathcal{L}(\theta) = \frac{1}{2} \sum_\ell \big\| z_\ell^{(T)} - f_{\ell-1}(z_{\ell-1}^{(0)}; \theta) \big\|_2^2
$$

---

## 2. Variance-Based Weight Normalisation (`weight_norm="variance"`)

To prevent EVPE without expensive SVD spectral norm computation, Meta-PCN uses the random-matrix estimate $\|W\|_2 \approx (\sqrt{m} + \sqrt{n})\sigma_w$ and rescales each $(m \times n)$ weight matrix after every optimiser update (via `GraphModel.postprocess_params`):

$$
W \leftarrow \frac{W}{(\sqrt{m} + \sqrt{n})\,\sigma_w}, \qquad \sigma_w = \sqrt{\operatorname{Var}(W)}
$$

- Dense weights use $(m, n) = (d_{\text{out}}, d_{\text{in}})$; conv kernels use the 2-D view $(C_{\text{out}}, C_{\text{in}} k_H k_W)$ with a single scalar multiplier.
- Biases, root `prior` vectors, `Gain` modules, and frozen projections are untouched.
- Scope is controlled by `weight_norm_scope` (`"all"`, `"rec"`, `"ff"`), with per-node overrides via `NodeSpec.weight_norm`.

---

## How-To Example

```python
import equinox as eqx
import jax.random as jr
import optax
from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec
from pc_nox.models.graph.runners import make_train_step

cfg = GraphModelConfig(
    node_specs=(
        NodeSpec("x", "input", (784,), clamped=True),
        NodeSpec("h0", "pcn", 256, parents=("x",)),
        NodeSpec("h1", "pcn", 256, parents=("h0",)),
        NodeSpec("y", "pcn", 10, parents=("h1",), clamped=True,
                 energy="meta_ce", td_act_fn="identity"),
    ),
    energy="meta",
    td_act_fn="tanh",
    weight_norm="variance",
    weight_norm_scope="all",
)

model = GraphModel(cfg, key=jr.PRNGKey(0))
p_opt, a_opt = optax.adam(1e-3), optax.sgd(0.1)
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

# runners.make_train_step automatically builds frozen_context, passes states_init
# into param_grad, and calls model.postprocess_params() after every update.
train_step = make_train_step(p_opt, a_opt, n_infer_steps=15)
```
