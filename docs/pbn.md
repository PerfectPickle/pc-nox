# Predictive Brain Networks (PBN)

`PredictiveBrainNetwork` (`pc_nox.models.pbn`) implements **Predictive Brain Networks** from **Gütlin, Auksztulewicz, & Doerig (2026)**, *"Local learning is all you need: brain-aligned predictive coding networks"* (`arXiv:2610.37327`).

PBNs are implemented as a standalone `ModelBase` subclass (`model_type="pbn"`) rather than inside `GraphModel` because they operate as **single-pass hierarchical recurrent autoregressive autoencoders** trained with batch/sequence **Contrastive Predictive Coding (CPC)** losses, fine-grained **stop-gradient** boundaries, and **Monte Carlo dropout** uncertainty—without iterative Variational Free Energy settling (`settle_scan` / `settle_diffrax`).

---

## Architecture & Mathematics

A PBN stacks $L$ repeating autoencoder levels $l = 0, \dots, L - 1$ mapping sensory inputs $z_0^{(t)} = x_t$ through increasingly abstract latent representations $z_1^{(t)}, \dots, z_L^{(t)}$.

At each time step $t$:

1. **Bottom-up pass ($l = 0 \to L - 1$):**
   Given incoming bottom-up signal $b_l^{(t)}$ ($b_0^{(t)} = x_t$, $b_l^{(t)} = e_{l-1}^{(t)}$ for $l > 0$) and previous top-down prediction (prior) $p_l^{(t)} = \hat{z}_l^{(t-1)}$:
   $$m_l^{(t)} = \text{PriorMerge}_l\!\left(\text{sg}_{\text{bu}}(b_l^{(t)}),\; \text{sg}_{\text{prior}}(p_l^{(t)})\right), \qquad e_l^{(t)} = \text{Encoder}_l(m_l^{(t)})$$
2. **Top-down pass ($l = L - 1 \to 0$):**
   Each level updates its optional posterior-pathway memory cell (Continuous Gated Cell by default), merges with the top-down prediction from level $l + 1$, and decodes a prediction for $z_l^{(t+1)}$:
   $$(c_l^{(t)}, h_l^{(t)}) = \text{Memory}_l\!\left(e_l^{(t)},\; \text{sg}_{\text{mem}}(h_l^{(t-1)})\right)$$
   $$q_l^{(t)} = \text{PosteriorMerge}_l\!\left(\text{sg}_{\text{skip}}(c_l^{(t)}),\; \text{sg}_{\text{td}}(d_l^{(t)})\right), \qquad \hat{z}_l^{(t)} = \text{Decoder}_l(q_l^{(t)})$$
   where $d_l^{(t)} = \hat{z}_{l+1}^{(t)}$ for $l < L - 1$, and $d_{L-1}^{(t)} = e_{L-1}^{(t)}$ (when `top_td_source="encoder"`, matching Figures 1 & 6) or $0$ (`"zeros"`).

### Continuous Gated Cell (CGC)

At each level $l$, the default `"cgc"` memory cell projects $e_l^{(t)}$ along the channel axis into a $M$-dimensional memory state ($M = 32$ in Vision PBN), updates with a learned sigmoid gate, and adds the projected memory residually:
$$u_l^{(t)} = W_{\text{in}} e_l^{(t)} + b_{\text{in}}, \qquad g_l^{(t)} = \sigma\!\left(W_{gh} h_l^{(t-1)} + W_{gx} u_l^{(t)} + b_g\right)$$
$$h_l^{(t)} = (1 - g_l^{(t)}) \odot h_l^{(t-1)} + g_l^{(t)} \odot u_l^{(t)}, \qquad c_l^{(t)} = e_l^{(t)} + W_{\text{out}} h_l^{(t)} + b_{\text{out}}$$

### Local Losses & Stop-Gradients

For a sequence of length $T$, level $l$'s prior predictive loss compares predictions $\hat{z}_l^{(0:T-2)}$ against future bottom-up inputs $z_l^{(1:T-1)}$ (or all $T$ steps when `score_initial_step=True` with a warm `PbnState`):
$$\mathcal{L}_l^{\text{prior}} = w_l^{\text{prior}} \, \ell_l\!\left(\hat{z}_l^{(t-1)},\; \text{sg}_{\text{target}}(z_l^{(t)})\right)$$
Optional posterior losses ($\mathcal{L}_l^{\text{post}}$) and encoder regularisers ($\mathcal{L}_l^{\text{reg}}$, e.g. L1, L2, covariance, variance) can be attached at any level.

Six independent boolean stop-gradient switches (`PbnConfig` defaults, overridable per `PbnLevelSpec`) control gradient locality:
- `stop_grad_bu_in`: blocks gradients from level $l$ flowing down into level $l - 1$'s encoder.
- `stop_grad_td_in`: blocks gradients from level $l$ flowing up into level $l + 1$'s decoder.
- `stop_grad_loss_target`: blocks level $l$'s prior loss from tuning the bottom-up target $z_l^{(t)}$ (set `False` with `stop_grad_bu_in=True` to tune adjacent bottom-up encoders via CPC while blocking deeper gradient propagation).
- `stop_grad_prior_time`: truncates BPTT through the recurrent prior connection into `prior_merge`.
- `stop_grad_memory_time`: truncates BPTT through the memory cell state $h_l^{(t-1)}$.
- `stop_grad_posterior_skip`: blocks decoder gradients through the forward U-Net skip inside a level.

### Monte Carlo Dropout Uncertainty (Gal & Ghahramani, 2016)

Keeping dropout active (`mc_dropout=True`) across $S$ stochastic forward passes yields per-level predictive means and variances (`model.mc_predict`), approximating Bayesian posterior inference over weights when paired with weight decay.

---

## Canonical Paper Variants (`PBN_VARIANTS`)

`apply_pbn_variant` and all spec builders (`make_mlp_pbn_config`, `make_conv_pbn_config`, `make_vision_pbn_config`) accept any of the six variants from Table 1 & Figure 6:

| Variant | Losses (level 0 / higher) | Local Gradients | `prior_merge` | `memory_kind` |
| :--- | :--- | :---: | :--- | :--- |
| `"untrained"` | `none` / `none` | — | `pass_through` | `cgc` |
| `"backprop"` | `mse` / `none` (top: `cpc`) | No | `pass_through` | `cgc` |
| `"backprop_local_loss"` | `mse` / `cpc` | No | `pass_through` | `cgc` |
| `"local_gradients"` | `mse` / `cpc` | **Yes** | `pass_through` | `cgc` |
| `"local_gradients_subtract"` | `mse` / `cpc` | **Yes** | `subtract` | `cgc` |
| `"classic_pc"` | `mse` / `mse` | **Yes** | `subtract` | `none` |

---

## Quick Start

### 1. Build & Train a Vision PBN

```python
import equinox as eqx
import jax.random as jr
from pc_nox.models.pbn import (
    PredictiveBrainNetwork,
    make_pbn_paper_optimiser,
    make_train_step,
    extract_representations,
)
from pc_nox.utils.pbn_specs import make_vision_pbn_config

# Scale: "paper" (128x128, ~36M params), "small" (32x32), or "tiny" (16x16)
cfg = make_vision_pbn_config(variant="local_gradients", scale="small")
model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))

optim = make_pbn_paper_optimiser(learning_rate=0.075, decay_steps=100_000)
opt_state = optim.init(eqx.filter(model, eqx.is_array))
train_step = make_train_step(optim)

# Batched video sequences: (B, T, C, H, W)
x_batch = jr.normal(jr.PRNGKey(1), (8, 6, 3, 32, 32))
model, opt_state, state_final, metrics, _ = train_step(
    model, opt_state, x_batch, key=jr.PRNGKey(2)
)

# Extract distinct encoder / decoder / prediction-error populations for RSA or readout
reps = extract_representations(model, x_batch)
```

### 2. Estimate Uncertainty with Monte Carlo Dropout

```python
mc = model.mc_predict(x_batch[0], key=jr.PRNGKey(3), n_samples=20, mc_dropout=True)
pred_mean = mc.mean_predictions[0]  # (T, C, H, W)
pred_var = mc.var_predictions[0]    # (T, C, H, W) spatial uncertainty map
```

### 3. Checkpointing (`ModelBase` compatible)

```python
ckpt = model.save_checkpoint(
    path="checkpoints/pbn_run",
    opt_state=opt_state,
    activities=model.init_state(),
    metadata={"variant": "local_gradients"},
)
loaded = PredictiveBrainNetwork.load_checkpoint(ckpt, optim=optim)
```

---

## Modularity & Extensibility

Every computational block in Figure 1 is backed by a decorator registry so competing PC hypotheses (new merge operations, memory cells, contrastive/invariance losses, or domain-specific encoders/decoders) plug in without modifying core PBN code:

- `@register_merge("name")` (`MERGE_REGISTRY`): built-ins `"pass_through"`, `"identity"`, `"subtract"`, `"add"`, `"weighted_add"`, `"gated"`, `"precision_weighted"`, `"concat_proj"`.
- `@register_memory("name", state_shape=...)` (`MEMORY_REGISTRY`): built-ins `"cgc"`, `"gru"`, `"none"`, `"identity"`.
- `@register_encoder("name")` (`ENCODER_REGISTRY`): built-ins `"linear"`, `"mlp"`, `"fc"`, `"conv_res"`, `"conv_simple"`.
- `@register_decoder("name")` (`DECODER_REGISTRY`): built-ins `"linear"`, `"mlp"`, `"fc"`, `"conv_transpose"`, `"conv_upsample"`.
- `@register_loss("name")` (`LOSS_REGISTRY`): built-ins `"cpc"`, `"mse"`, `"mae"`, `"huber"`, `"cosine"`, `"none"`.
- `@register_encoder_reg("name")` (`ENC_REG_REGISTRY`): built-ins `"none"`, `"l1"`, `"l2"`, `"covariance"`, `"variance"`.
- `@register_norm("name")` (`NORM_REGISTRY`): built-ins `"batch"`, `"layer"`, `"group"`, `"rms"`, `"none"`.

```python
import jax.numpy as jnp
from pc_nox.models.pbn import MergeBase, register_merge

@register_merge("scaled_residual")
def _build_scaled_residual(shape, key, opts):
    alpha = float(opts.get("alpha", 0.5))
    class ScaledResidual(MergeBase):
        def __call__(self, primary, secondary, *, key=None, inference=False):
            return primary - alpha * secondary
    return ScaledResidual()
```
