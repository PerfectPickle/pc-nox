# Bidirectional Predictive Coding (bPC)

**Reference:** Oliviers, G., Tang, M., & Bogacz, R. (2026). *Bidirectional Predictive Coding*. ICLR 2026 ([arXiv:2505.23415](https://arxiv.org/abs/2505.23415)).

---

## Key Concept & Math

Classical PC networks run in a single direction: either generative (predicting sensory inputs from top-down latents) or discriminative (predicting labels from bottom-up sensory features). **Bidirectional Predictive Coding (bPC)** equips each interior node with *two* independent weight pathways — top-down (`td`) and bottom-up (`bu`) — and minimises their precision-weighted sum of squared prediction errors:

$$
E_{\text{bPC}}(z) = \sum_{\ell} \frac{\alpha_{\text{td},\ell}}{2} \left\| z_\ell - \mu^{\text{td}}_\ell \right\|_2^2 \;+\; \sum_{\ell} \frac{\alpha_{\text{bu},\ell}}{2} \left\| z_\ell - \mu^{\text{bu}}_\ell \right\|_2^2
$$

where:
- `"td"` and `"bu"` name **graph directions** (parent $\to$ child and child $\to$ parent), not fixed task roles. In a supervised chain `image -> h0 -> ... -> label`, `"td"` is the discriminative pathway ($V$) and `"bu"` is the generative pathway ($W$).
- $\alpha_{\text{td},\ell}$ (`td_precision`) and $\alpha_{\text{bu},\ell}$ (`bu_precision`) correspond to the paper's $\alpha_{\text{disc}}$ and $\alpha_{\text{gen}}$. As noted in Oliviers et al. (2026), setting the generative precision much smaller than the discriminative precision (e.g. `1e-2` to `1e-6`) balances gradient magnitudes when the input dimension is much larger than the label dimension.
- Setting `bidirectional=True` on `GraphModelConfig` structurally enables `"bu"` on every node that has ordinary children: data roots become bottom-up-only (`prediction_keys == ("bu",)`), leaves stay top-down-only (`("td",)`), and interior nodes carry both (`("td", "bu")`).

---

## Free Modalities (`release=True`) & Dual Initialisation Sweeps

Setting `release=True` on a clamped `NodeSpec` turns that node into an **inferred state** whenever it is omitted from `observation`:

- **Training:** clamp both `x` and `y` (`observation={"x": img, "y": label}`).
- **Classification:** omit `y` (`observation={"x": img}`), sweep `init_direction="td"`, and read the settled `states["y"]`.
- **Class-Conditional Generation:** omit `x` (`observation={"y": label}`), sweep `init_direction="bu"`, and read the settled `states["x"]`.

In `runners.py`, the optional `before_init_dir` argument lets you decouple the pre-settling diagnostics (`y_hat_before`, `energy_before`) from the settling initialisation sweep (e.g. reporting purely generative `"td"` prior predictions while settling from `"bu"`).

---

## How-To Example

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec
from pc_nox.models.graph.runners import make_eval_step, make_train_step

cfg = GraphModelConfig(
    node_specs=(
        NodeSpec("x", "input", (784,), clamped=True, release=True, bu_act_fn="identity"),
        NodeSpec("h0", "pcn", 256, parents=("x",)),
        NodeSpec("h1", "pcn", 256, parents=("h0",)),
        NodeSpec("y", "pcn", 10, parents=("h1",), clamped=True, release=True, td_act_fn="identity"),
    ),
    bidirectional=True,
    td_act_fn="tanh",
    bu_act_fn="tanh",
    td_precision=1.0,
    bu_precision=1e-2,
)

model = GraphModel(cfg, key=jr.PRNGKey(0))
p_opt, a_opt = optax.adam(1e-3), optax.sgd(0.1)
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))

train_step = make_train_step(p_opt, a_opt, n_infer_steps=20)
eval_step = make_eval_step(a_opt, n_infer_steps=40)

# Joint training: both modalities clamped
# model, opt_state, *_ = train_step(model, opt_state, {"x": images, "y": one_hot_labels})

# Discriminative inference: label released
# states, *_ = eval_step(model, {"x": test_images}, init_direction="td")
# preds = jnp.argmax(states["y"], axis=-1)

# Generative inference: image released, label clamped
# gen_states, *_ = eval_step(model, {"y": jnp.eye(10)}, init_direction="bu")
# generated_images = gen_states["x"]
```
