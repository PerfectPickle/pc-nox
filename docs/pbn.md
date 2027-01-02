# Predictive Brain Networks (PBN)

`PredictiveBrainNetwork` (`pc_nox.models.pbn`) implements **Predictive Brain Networks** from **Gütlin, Auksztulewicz, & Doerig (2026)**, *"Local learning is all you need: brain-aligned predictive coding networks"* (`arXiv:2610.37327`), extended with **Online Sketched Isotropic Gaussian Regularisation (Online SIGReg)** inspired by **LeJEPA** and **LeWorldModel** so PBN works natively in true **$B=1, T=1$ online continual-learning** regimes without minibatches, negative pairs, or data augmentations.

PBNs are implemented as a standalone `ModelBase` subclass (`model_type="pbn"`) rather than inside `GraphModel` because they operate as **single-pass hierarchical recurrent autoregressive autoencoders** with local predictive losses, fine-grained **stop-gradient** boundaries, and **Monte Carlo dropout** uncertainty—without iterative Variational Free Energy settling (`settle_scan` / `settle_diffrax`).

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

### Local Predictive Objective + Online SIGReg (Default Online Mode)

In the **online-first default** (`variant="online_local"`), each level $l$ minimises a purely local, negative-free, augmentation-free objective combining next-step prediction MSE with an isotropic Gaussian regulariser on its unconstrained linear encoder output $e_l^{(t)}$ (matching `LeWorldModel` Eq. 1–3, without terminal `LayerNorm`/`RMSNorm` hypersphere projection):
$$\mathcal{L}_l = \underbrace{\|\hat{z}_l^{(t-1)} - \text{sg}(z_l^{(t)})\|_2^2}_{\text{prior\_loss="mse"}} + \lambda \, \underbrace{\text{SIGReg}(e_l^{(t)})}_{\text{encoder\_reg}}$$

SIGReg projects embeddings $z \in \mathbb{R}^C$ onto $M$ unit directions $\mathbf{a}_m \in \mathbb{S}^{C-1}$ ($h_m = \mathbf{a}_m^\top z$) and minimises the Gaussian-weighted Epps–Pulley distance between the Empirical Characteristic Function $\hat{\phi}_m(s) = \mathbb{E}[e^{i s h_m}]$ and $\phi(s) = e^{-s^2/2}$:
$$J(P_\theta) = \frac{1}{M}\sum_{m=1}^{M}\int_{-t_{\max}}^{t_{\max}} \left|\hat{\phi}_m(s) - e^{-s^2/2}\right|^2 e^{-s^2/2}\,ds$$

Because the Epps–Pulley gradient decays as $h e^{-h^2/2} \to 0$ for $|h| \gg 3$, all online formulations add a zero-bias smooth tail barrier $\frac{1}{2}\mathbb{E}[\mathrm{relu}(|h| - 3.5)^2]$ (identically zero across 99.95% of $\mathcal{N}(0, 1)$) and use a straight-through unbiased stochastic gradient whose scale is independent of EMA rate $\eta$ or buffer size $K$.

Four SIGReg formulations are provided in [sigreg.py](file:///var/home/wilfred/Repos/ai/pc-nox/pc_nox/models/pbn/sigreg.py):

| Mode (`sigreg_mode` / `encoder_reg`) | State Cost | Strengths & Recommended Use |
| :--- | :--- | :--- |
| `"ema"` (`"online_sigreg_ema"`) *(default)* | $O(M \cdot Q)$ | Novelty-gated EMA of the complex ECF along fixed slices. Fastest (~2.7 ms/tick), smallest memory footprint (independent of dim $C$), strongest Gaussianity & stationary-plateau resilience across 1-D vectors, 3-D convs, and tiny agentic units. |
| `"reservoir"` (`"online_sigreg_reservoir"`) | $O(K \cdot C)$ | Novelty-gated reservoir/FIFO buffer of detached tokens with freshly resampled slices every tick. Strongest downstream linear-probe readout and lowest vector MSE; ~2× tick cost vs EMA. |
| `"hybrid"` (`"online_sigreg_hybrid"`) | $O(M \cdot Q)$ | Blends instantaneous within-frame spatial/population Epps–Pulley (resampled slices across $H \times W$ tokens from tick 0) with temporal EMA-ECF. Best Gaussianity & rank on spatial 3-D conv streams; reduces to EMA on 1-D. |
| `"batched"` (`"sigreg"`) | Stateless | Exact `LeJEPA` Algorithm 1 over all $(B, T, \dots)$ tokens. Optional offline/batched mode. |

### Stop-Gradients & Continuous Gated Cell (CGC)

Six independent boolean stop-gradient switches (`PbnConfig` defaults, overridable per `PbnLevelSpec`) control gradient locality:
- `stop_grad_bu_in`, `stop_grad_td_in`, `stop_grad_loss_target`: cross-level spatial locality (all `True` by default).
- `stop_grad_prior_time`, `stop_grad_memory_time`: 1-tick temporal locality (`True` by default in `online_local`; `False` in offline batched presets).
- `stop_grad_posterior_skip`: optionally decouples decoder gradients from the forward U-Net skip inside a level.

The default `"cgc"` memory cell updates a $M$-dim memory state via a learned sigmoid gate and adds the projection residually:
$$u_l^{(t)} = W_{\text{in}} e_l^{(t)} + b_{\text{in}}, \quad g_l^{(t)} = \sigma(W_{gh} h_l^{(t-1)} + W_{gx} u_l^{(t)} + b_g), \quad h_l^{(t)} = (1 - g_l^{(t)}) \odot h_l^{(t-1)} + g_l^{(t)} \odot u_l^{(t)}$$

---

## Variants (`PBN_VARIANTS`)

| Variant | Mode | Losses (level 0 / higher) | `encoder_reg` | Local Spatial / Temporal Grads | `norm` |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `"online_local"` *(default)* | Online $B=1$ | `mse` / `mse` | `online_sigreg_ema` (configurable) | Yes / Yes | `rms` |
| `"batched_sigreg"` | Batched | `mse` / `mse` | `sigreg` | Yes / No | `rms` |
| `"local_gradients"` | Paper batched | `mse` / `cpc` | `none` | Yes / No | `batch` |
| `"local_gradients_subtract"` | Paper batched | `mse` / `cpc` (`subtract`) | `none` | Yes / No | `batch` |
| `"classic_pc"` | Paper batched | `mse` / `mse` (`subtract`, no memory) | `none` | Yes / No | `batch` |
| `"backprop_local_loss"` | Paper batched | `mse` / `cpc` | `none` | No / No | `batch` |
| `"backprop"` | Paper batched | `mse` / `none` (top: `cpc`) | `none` | No / No | `batch` |
| `"untrained"` | Baseline | `none` / `none` | `none` | — | `batch` |

---

## Quick Start

### 1. Default Online $B=1, T=1$ Continual Learning (`make_online_tick`)

```python
import equinox as eqx
import jax.random as jr
import optax
from pc_nox.models.pbn import (
    PredictiveBrainNetwork,
    init_online_tick_state,
    make_online_tick,
)
from pc_nox.utils.pbn_specs import make_mlp_pbn_config

# Online-first defaults: local MSE + novelty-gated online_sigreg_ema + RMSNorm
cfg = make_mlp_pbn_config([16, 12, 8, 6])  # swap via sigreg_mode="reservoir" or "hybrid"
model = PredictiveBrainNetwork(cfg, key=jr.PRNGKey(0))

optim = optax.adamw(learning_rate=3e-3, weight_decay=1e-4)
opt_state = optim.init(eqx.filter(model, eqx.is_array))
tick = make_online_tick(optim)
tick_state = init_online_tick_state(model)

for t in range(100):
    x_t = jr.normal(jr.PRNGKey(t), (16,))  # single unbatched observation (B=1, T=1)
    model, opt_state, tick_state, metrics, _ = tick(
        model, opt_state, x_t, tick_state, key=jr.PRNGKey(1000 + t)
    )
```

### 2. Optional Batched Training & Paper Vision PBN Replication

```python
from pc_nox.models.pbn import (
    PredictiveBrainNetwork,
    make_pbn_paper_optimiser,
    make_train_step,
)
from pc_nox.utils.pbn_specs import make_batched_mlp_pbn_config, make_vision_pbn_config

# Optional LeWorldModel-style batched SIGReg
cfg_bsig = make_batched_mlp_pbn_config([16, 12, 8, 6])

# Optional offline Vision PBN paper setup (BatchNorm + CPC; scale="paper"|"small"|"tiny")
cfg_paper = make_vision_pbn_config(scale="small", mode="paper_batched")
model = PredictiveBrainNetwork(cfg_paper, key=jr.PRNGKey(0))
optim = make_pbn_paper_optimiser(learning_rate=0.075, decay_steps=100_000)
opt_state = optim.init(eqx.filter(model, eqx.is_array))
train_step = make_train_step(optim)
```

### 3. Monte Carlo Dropout Uncertainty & Checkpointing

```python
# Predictive mean & spatial/latent uncertainty (Gal & Ghahramani, 2016)
mc = model.mc_predict(x_seq, key=jr.PRNGKey(3), n_samples=20, mc_dropout=True)
pred_mean, pred_var = mc.mean_predictions[0], mc.var_predictions[0]

# Checkpointing preserves weights, config, opt_state, priors, memories, AND SigRegState
ckpt = model.save_checkpoint(
    path="checkpoints/pbn_online",
    opt_state=opt_state,
    activities=tick_state.pbn_state,
)
loaded = PredictiveBrainNetwork.load_checkpoint(ckpt, optim=optim)
```

### 4. Plug-'n-Play Online Learning & Active Inference Agent (`build_pbn_agent` & `build_pbn_system`)

For a turnkey general-purpose online learning agent combining all five pillars (Tier-1 local-gradient PBN + spatial precision & forward attention + lifelong continual anchor & generative latent CLS replay + Tier-2/2.5/3 semantic memory + fast latent-space ensemble epistemic EFE + amortised System-2 $\to$ System-1 habit distillation), use `build_pbn_agent`:

```python
import jax.numpy as jnp
import jax.random as jr
from pc_nox.models.pbn import (
    PbnAgentConfig,
    build_pbn_agent,
    pbn_agent_act,
    pbn_agent_observe,
)

cfg = PbnAgentConfig(
    action_mode="discrete",
    num_actions=4,
    intero_dim=2,
    enable_precision=True,
    prior_merge="kalman_precision",
    enable_internal_attention=True,
    enable_continual_anchor=True,
    enable_tier1_replay=True,
    replay_mode="generative_latent",
    efe_horizon=5,
)
agent = build_pbn_agent((3, 32, 32), config=cfg, key=jr.PRNGKey(0))
state = agent.state

for t in range(50):
    x_t = jr.normal(jr.PRNGKey(t), (3, 32, 32))
    state, metrics = pbn_agent_observe(
        agent, state, x_t, intero_target=jnp.array([0.5, 0.2]), key=jr.PRNGKey(100 + t)
    )
    state, action, plan_info = pbn_agent_act(
        agent, state, intero_preference=jnp.array([1.0, 1.0]), key=jr.PRNGKey(200 + t)
    )
```

For maximum online GPU throughput on full-featured `PbnAgent` instances (where `PbnAgentState` spans 800+ array leaves across Tier-1 weights, AdamW state, 3-tier memory, multi-horizon Bayesian heads, and RL habit/critic buffers), use `make_packed_pbn_agent_kernels` (`pc_nox.models.pbn.runtime`). It partitions dynamic leaves into 6 subsystem-grouped flat per-dtype device buffers (`wm`, `hier`, `ens`, `mh`, `rl`, `ep`) via `FlatPyTreeSpec` and dispatches subsystem-donated (`donate_argnums`) JIT kernels so `act` and `learn_reward` never copy or touch the 38 MB world-model/memory buffers, eliminating ~50–60 ms/step of host PyTree marshalling overhead while preserving exact numerical parity with `pbn_agent_*`:

```python
from pc_nox.models.pbn import make_packed_pbn_agent_kernels, unpack_pbn_agent_state

kernels, packed = make_packed_pbn_agent_kernels(
    agent,
    intero_preference=jnp.array([1.0, 1.0]),
)
packed = kernels.reset_episode(packed, episode_id=0)
packed, action, metrics_vec = kernels.step_online(
    packed, x_t, action_taken=prev_act, intero_target=intero_t,
    prev_reward=prev_r, has_prev_reward=(t > 0), key=jr.PRNGKey(100 + t),
)
# Unpack anytime for inspection or checkpointing:
state = unpack_pbn_agent_state(packed)
```

Additional throughput controls on `PbnAgentConfig` include `mh_cov_mode` (`"auto"`, `"sherman_morrison"`, `"low_rank_diag"`, or `"diagonal"` with `mh_cov_rank`) for faster multi-horizon Bayesian updates, `rollout_dtype` (`"float32"` or `"bfloat16"`) for read-only imagination forward passes (keeping Tier-1 learning, SIGReg, 3-tier memory whitening, and EFE reductions in FP32), `plan_commit_steps > 1` for surprise-gated action chunking, persistent warm-started multi-center CBO-MPPI (`efe_n_centers > 1`, carrying and shifting `cont_plan_centers` with a diversity floor across timesteps so multimodal planning works cleanly even at `efe_cem_iters=1`), and `planning_space="hybrid" | "latent"`.

For lower-level composition of the 3-tier memory hierarchy, native top-down memory decoding, multi-horizon forecasting, and pixel or latent Active Inference planners (see [pbn_agentic_fusions.md](experimental_fusions/pbn_agentic_fusions.md) for all equations and benchmarks):

```python
import jax
import jax.numpy as jnp
import jax.random as jr
from pc_nox.models.pbn import (
    build_pbn_system,
    init_pbn_latent_ensemble,
    plan_pbn_latent_discrete_efe,
    update_pbn_latent_ensemble,
)

# One-call analytically calibrated 3-tier PBN with continual anchor + generative replay
sys = build_pbn_system(
    8,
    action_dim=4,
    intero_dim=2,
    enable_precision=True,
    prior_merge="kalman_precision",
    enable_eligibility_traces=True,
    enable_product_key=True,           # Tier-2.5 sparse semantic memory
    enable_stratified_novelty=True,    # bottom-vs-top ART vigilance
    enable_continual_anchor=True,      # slow-EMA synaptic importance anchor
    enable_tier1_replay=True,          # closed-loop generative latent CLS replay
    decode_mode="auto",                # RLS for low-D, native top-down decoder for high-D
    key=jr.PRNGKey(0),
)
model, opt_state, hier_state = sys.model, sys.opt_state, sys.hier_state
ens = init_pbn_latent_ensemble(int(hier_state.prev_z.shape[0]), action_dim=4, intero_dim=2, key=jr.PRNGKey(1))
for t in range(20):
    x_t = jr.normal(jr.PRNGKey(t), (8,))
    u_t = jax.nn.one_hot(t % 4, 4)
    z_prev = hier_state.prev_z
    model, opt_state, hier_state, metrics, _ = sys.step_fn(
        model, opt_state, hier_state, x_t, control_input=u_t,
        intero_target=jnp.array([0.5, 0.0]), key=jr.PRNGKey(100 + t),
    )
    ens, _ = update_pbn_latent_ensemble(ens, z_prev, hier_state.prev_z, control=u_t, should_update=(t > 0), key=jr.PRNGKey(300 + t))

# Fast latent-space Active Inference EFE planning (epistemic BALD IG + ambiguity + MH shortcut)
plan = plan_pbn_latent_discrete_efe(
    ens, hier_state.prev_z, num_actions=4, horizon=4,
    intero_preference=jnp.array([1.0, 0.0]), key=jr.PRNGKey(999),
)
```

For an end-to-end online $B=1, T=1$ GPU continuous Active Inference benchmark (apples-to-apples counterpart to `examples/graph/carracing_tpch_active_inference.py`), run:

```bash
# Default online PBN continuous Active Inference (hits +429.6 eval by ep 60 on GPU):
python examples/pbn/carracing_pbn_active_inference.py --episodes 100 --eval-every 50

# With SpatialPrecisionHead + Kalman precision forward attention + internal surprise/goal salience:
python examples/pbn/carracing_pbn_active_inference.py --enable-precision --precision-granularity spatial --prior-merge kalman_precision --enable-internal-attention

# Continual / domain-randomised mode with latent EFE, native decoding, continual anchor & keyframe replay:
python examples/pbn/carracing_pbn_active_inference.py --domain-randomize --enable-continual-anchor --enable-tier1-replay --decode-mode auto --imagination-mode latent
```

---

## Modularity & Extensibility

Every component is backed by a decorator registry:
- `@register_merge("name")` (`MERGE_REGISTRY`): `"pass_through"`, `"identity"`, `"subtract"`, `"add"`, `"weighted_add"`, `"gated"`, `"kalman_precision"`, `"precision_error_gate"`, `"concat_proj"`.
- `@register_memory("name", state_shape=...)` (`MEMORY_REGISTRY`): `"mamba3"` (Mamba-3 oscillatory trapezoidal SSM with rotational e-prop), `"dpc_cgc"` (multi-timescale DPC-modulated CGC with 5-param gated e-prop), `"cgc"`, `"gru"`, `"tpch_memory"` (embedded temporal `GraphModel`), `"none"`, `"identity"`.
- `@register_encoder("name")` / `@register_decoder("name")`: `"linear"`, `"mlp"`, `"fc"`, `"conv_res"` (with optional `coord_conv=True` and `pool_mode="gap" | "spatial_softmax" | "gap_and_softmax"`), `"conv_transpose"`, `"conv_upsample"`.
- `@register_loss("name")` (`LOSS_REGISTRY`): `"mse"`, `"heteroscedastic_mse"`, `"cpc"`, `"mae"`, `"huber"`, `"cosine"`, `"none"`.
- `@register_encoder_reg("name")` (`ENC_REG_REGISTRY`): `"online_sigreg_ema"`, `"online_sigreg_reservoir"`, `"online_sigreg_hybrid"`, `"sigreg"`, `"l1"`, `"l2"`, `"covariance"`, `"variance"`, `"none"`.
- `@register_norm("name")` (`NORM_REGISTRY`): `"rms"`, `"layer"`, `"group"`, `"batch"`, `"none"`.
