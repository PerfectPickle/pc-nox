<p align="center">
  <img src=".github/images/logo.png" alt="Predictions" width="300">
</p>
<h1 align="center">pc-nox: Deep and Temporal Predictive Coding</h1>

This library provides easy-to-use [Equinox](https://github.com/patrick-kidger/equinox) ([JAX](https://github.com/jax-ml/jax)) implementations of cutting-edge Predictive Coding (PC) architectures and experimental fusions, with an emphasis on deep, bidirectional, and temporal models. Development is centred around a unified, modular **`GraphModel`** built to support continual learning and agentic meta-architectures.

See the [docs/](docs/README.md) directory for mathematical overviews, the [Architecture Selection Guide](docs/architecture_selection_guide.md) (recommended defaults and feature combinations), and [experimental fusions](docs/experimental_fusions/README.md).

---

## Currently Supported Architectures & Features

### Unified `GraphModel` ([docs/graph_model.md](docs/graph_model.md))
A level-ordered, named graph of predictive-coding nodes supporting multi-tail branching, multi-parent fusion, and heterogeneous node types on the same level:
- **Node Types**: Static dense (`PcnNode`), direction-aware convolutional (`PcnConvNode` with automatic `Conv2d`/`ConvTranspose2d`), temporal recurrent (`TpchControlNode`, `TpchHiddenNode`, `TpchObservationNode`), orthogonal temporal modulators (`DpcModulatorNode`), clamped data roots (`InputNode`), and weightless identity buffers (`AuxNode`).
- **Bidirectional Predictive Coding — bPC ([Oliviers et al., ICLR 2026](https://arxiv.org/abs/2505.23415))** ([docs/bidirectional_pc.md](docs/bidirectional_pc.md)): Independent top-down (`td`) and bottom-up (`bu`) pathways with per-path precisions (`td_precision`, `bu_precision`), separate activations (`td_act_fn`, `bu_act_fn`), `release`d modalities for classification and generation, and dual (`td`/`bu`) initialisation sweeps.
- **Highway Error Propagation — HEP ([Mohammadi & Ororbia, 2026](https://arxiv.org/abs/2606.22744))** ([docs/depth_scaling.md](docs/depth_scaling.md)): Fixed random 1-hop error highways (`highway_from_td`, `highway_from_bu`) from clamped sources to selected hidden checkpoints, bypassing Jacobian/transient attenuation while keeping local M-step weight updates unchanged.
- **Activity Normalisation (RMSNorm)** ([docs/depth_scaling.md](docs/depth_scaling.md)): Model-side statistic reduction (`"joint"` or `"per_source"`) paired with node-owned learnable `Gain` modules, configurable per input field and per node.
- **Skip Connections & Auxiliary Skip Neurons ([Qi et al., 2025](docs/depth_scaling.md))** ([docs/depth_scaling.md](docs/depth_scaling.md)): Outer and inner residual skips across all node types (`"auto"`, `"identity"`, `"gain"`, `"linear"`, `"pad"`, `"random"` modes, including odd spatial strides) with dedicated top-down and bottom-up `AuxNode` delay chains for synchronised error arrival.
- **Meta-PCN ([Ha et al., ICLR 2026](https://openreview.net/forum?id=kE5jJUHl9i))** ([docs/meta_pcn.md](docs/meta_pcn.md)): Meta-prediction-error energies (`"meta"`, `"meta_ce"`) with frozen linearisation contexts and variance-based weight normalisation (`weight_norm="variance"`).
- **Temporal Predictive Coding & Eligibility Traces — tPC-H + tPC-E ([Ng-Kee-Kwong et al., 2026](https://www.biorxiv.org/content/10.64898/2026.07.09.737423v1))** ([docs/experimental_fusions/tpch_tpce.md](docs/experimental_fusions/tpch_tpce.md)): Full `GraphModel` eligibility traces (`"readout"` and `"accumulate"` modes, batched/temporal traced runners `make_train_step_traced` / `make_train_run_traced`), plus Stage 1 hierarchical separation (`alpha=None` on lower hidden layers) and fixed log-spaced per-unit $\boldsymbol{\alpha}$ vectors (`log_spaced_alphas`, `set_log_spaced_alphas`, `make_tpch_config(..., leaky_top_layers=...)`).
- **Spec Builders & Grouped Optimisers**: Composable builders (`layer_widths`, `make_chain`, `set_log_spaced_alphas`, `add_skips`, `add_highways`, `add_k_bases`, `add_dpc_modulator`, `add_per_layer_dpc_modulators`, `plan_conv_stack`, `make_tpch_config`, `make_pcn_classifier_config`, `make_conv_classifier_config`) and per-node/per-kind learning-rate scaling (`grouped_optimiser`).
- **Delayed Multi-Horizon Forecasting** ([docs/temporal_pc.md](docs/temporal_pc.md)): Open-loop $h$-step rollout forecast training (`future_runners.py`) blended with local PC settling.
- **Dynamic Predictive Coding (DPC) Fusions ([Jiang & Rao, 2024](https://www.nature.com/articles/s41467-024-49767-z))**: Multiplicative $K$-basis, low-rank, and FiLM gain-modulated recurrent transitions (`op_rec`) on `tPC-H` ([docs/experimental_fusions/dpc_k_bases.md](docs/experimental_fusions/dpc_k_bases.md)), plus single-global and per-layer orthogonal `DpcModulatorNode`s with sticky/recurrent persistence priors and online normalised surprise-gated adaptive leakiness (`adaptive_dpc.py`, [docs/experimental_fusions/orthogonal_dpc.md](docs/experimental_fusions/orthogonal_dpc.md)).
- **Unified 3-Tier Memory Hierarchy & Associative Memory (`pc_nox.memory`)**: Recommended default temporal stack (`make_recommended_temporal_model` + `init_memory_hierarchy` + `make_memory_hierarchy_step`, [docs/architecture_selection_guide.md](docs/architecture_selection_guide.md)) combining **Tier 1** (`Orthogonal DPC tPC-H`), **Tier 2** (Titans surprise-momentum & adaptive forgetting + HOPE multi-frequency Continuum Memory System, [docs/experimental_fusions/titans_hope_hierarchy.md](docs/experimental_fusions/titans_hope_hierarchy.md)), and **Tier 3** (1-shot **Whitened-MCAHN** with surprise-gated writes, branch-aware/top-$k$ recall, $\mathcal{O}(D \cdot r)$ Woodbury whitening, and drift-resistant key refresh, [docs/experimental_fusions/whitened_sequence_memory.md](docs/experimental_fusions/whitened_sequence_memory.md)), alongside automatic Modern-Hopfield episodic memory & generative replay ([docs/experimental_fusions/dpc_episodic_memory.md](docs/experimental_fusions/dpc_episodic_memory.md)).

### Standalone Legacy / Reference Models
- **tPC-H + tPC-E ([Ng-Kee-Kwong et al., 2026](https://www.biorxiv.org/content/10.64898/2026.07.09.737423v1))**: Hierarchical temporal PC with optional leaky integration and nonlinear eligibility traces (`"readout"` and `"accumulate"` modes), plus heterogeneous multi-loss observation layers.
- **PCN**: Classic static multi-layer PCN.

### Tooling & Infrastructure
- **Flexible Inference & Training Modes**: Fixed-iteration execution fused via `jax.lax.scan`, batched+temporal `GraphModel` runners (`runners.py`), and adaptive continuous-time ODE solving via [Diffrax](https://github.com/patrick-kidger/diffrax).
- **Checkpointing**: Save/load models, hashable JSON configs, optimiser states, activities, and metadata across environments.
- **Visual Prediction & VFE Plotting**: Compare ground truth to prior/posterior predictions (with offline replay and video compilation) and plot configurable layerwise variational free energy graphs.
- **PyHGF Compatibility**: Matches [pyHGF](https://github.com/ComputationalPsychiatry/pyhgf) (0.3.2) shared dependencies for cross-compatibility.

| Visual Predictions Plotting | Energy Graph |
| :---: | :---: |
| <img src=".github/images/predictions.gif" alt="Predictions" height="250"> | <img src=".github/images/energies.png" alt="VFE Plot" height="250"> |

---

## Planned Extensions

1. Further eligibility trace extensions (e.g. gated/adaptive multi-timescale mechanisms building on Stage 1 fixed log-spaced per-unit traces).
2. Action and policy solutions (action nodes, task-augmented free energy, multi-horizon free energy prediction).
3. Associative memory addons for static and temporal (sub-)networks.
4. Explicit uncertainty representations.
5. Predictive Brain Network and Dynamic Predictive Coding.

---

## Quick Start

```python
import equinox as eqx
import jax.random as jr
import optax
from pc_nox.models.graph import GraphModel
from pc_nox.models.graph.runners import make_train_step
from pc_nox.utils.node_specs import make_pcn_classifier_config

cfg = make_pcn_classifier_config(
    in_dim=784,
    num_classes=10,
    hidden_widths=[128, 128, 128, 128],
    highway_every=2,
    skip_span=2,
    config_kwargs={
        "td_act_fn": "silu",
        "activity_norm": "rms",
        "highway_alpha": 0.1,
    },
)

model = GraphModel(cfg, key=jr.PRNGKey(0))
p_opt, a_opt = optax.adam(1e-3), optax.sgd(0.1)
opt_state = p_opt.init(eqx.filter(model, eqx.is_array))
train_step = make_train_step(p_opt, a_opt, n_infer_steps=15)
```

---

## Installation

```bash
# Clone repo
git clone https://github.com/PerfectPickle/pc-nox
cd pc-nox

# Create and activate a Python 3.12 environment
micromamba create -n pc-nox python=3.12 -y
micromamba activate pc-nox

# Install the package locally
pip install -e .

# For CUDA 12 usage, install GPU-enabled JAX
pip install "jax[cuda12]>=0.4.38,<0.7" "jaxlib>=0.4.38,<0.7" "numpy>=2.0,<2.5" --force-reinstall
```

Run the test suite:

```bash
pytest
```

---

## See Also

- **[JPC](https://github.com/thebuckleylab/jpc)**: A JAX predictive coding library supporting other developments not covered by `pc-nox`, such as ePC.
- **[pyHGF](https://github.com/ComputationalPsychiatry/pyhgf)**: Modular framework for predictive coding and the Generalised Hierarchical Gaussian Filter.

---

## References

1. **Kidger, P., & Garcia, C. (2021).** *Equinox: Neural networks in JAX via callable PyTrees and filtered transformations*. arXiv. https://doi.org/10.48550/arXiv.2111.00254
2. **Bradbury, J., Frostig, R., Hawkins, P., Johnson, M. J., Katariya, Y., Leary, C., Maclaurin, D., Necula, G., Paszke, A., VanderPlas, J., Wanderman-Milne, S., & Zhang, Q. (2018).** *JAX: Composable transformations of Python+NumPy programs*. GitHub. http://github.com/jax-ml/jax
3. **Ng-Kee-Kwong, J., Tang, M., Akam, T., & Bogacz, R. (2026).** *Learning complex temporal dependencies via local synaptic plasticity*. bioRxiv. https://doi.org/10.64898/2026.07.09.737423
4. **Oliviers, G., Tang, M., & Bogacz, R. (2026).** *Bidirectional predictive coding*. International Conference on Learning Representations (ICLR 2026). https://arxiv.org/abs/2505.23415
5. **Mohammadi, A., & Ororbia, A. G. (2026).** *Error highways: Scaling predictive coding to very deep networks*. arXiv. https://doi.org/10.48550/arXiv.2606.22744
6. **Ha, M. H., Kim, H., Sung, Y., Jo, Y., Kang, M. S., & Lee, S. W. (2026).** *Stable and scalable deep predictive coding networks with meta-prediction errors*. International Conference on Learning Representations (ICLR 2026). https://openreview.net/forum?id=kE5jJUHl9i
7. **Qi, et al. (2025).** *Towards the training of deeper predictive coding neural networks*.
8. **PyHGF Development Team. (2026).** *PyHGF: A neural network library for predictive coding*. GitHub. https://github.com/ComputationalPsychiatry/pyhgf
9. **Jiang, L. P., & Rao, R. P. N. (2024).** *Dynamic predictive coding: A model of hierarchical sequence learning and prediction in the neocortex*. PLOS Computational Biology. https://doi.org/10.1371/journal.pcbi.1011801
10. **Tang, M., Barron, H., & Bogacz, R. (2023).** *Sequential memory with temporal predictive coding*. Advances in Neural Information Processing Systems (NeurIPS 2023).
11. **Ramsauer, H., Schäfl, B., Lehner, J., Seidl, P., Widrich, M., Gruber, L., Holzleitner, M., Pavlović, M., Sandve, G. K., Greiff, V., Kreil, D., Kopp, M., Klambauer, G., Brandstetter, J., & Hochreiter, S. (2020).** *Hopfield networks is all you need*. International Conference on Learning Representations (ICLR 2021). https://arxiv.org/abs/2008.02217
12. **Behrouz, A., Zhong, P., & Mirrokni, V. (2024).** *Titans: Learning to memorize at test time*. arXiv. https://arxiv.org/abs/2501.00663
13. **Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025).** *Nested learning: The illusion of deep learning architectures (HOPE)*. Advances in Neural Information Processing Systems (NeurIPS 2025).
