# GraphModel Architecture & API

`GraphModel` (`pc_nox.models.graph`) replaces fixed layer stacks with a named, level-ordered graph of predictive-coding **nodes** (the counterpart of layers; individual neurons are called **units**). Branching ("tails"), multi-parent fusion, mixed dense/convolutional/temporal nodes, bidirectionality, skips, activity normalisation, and error highways all compose through a single hashable, JSON-serialisable `GraphModelConfig`.

---

## Core Design

1. **Nodes (`pc_nox/models/graph/nodes/`)** own parameters and map `NodeInputs -> NodePrediction(predictions, pre_activations)`. They know nothing about node names or graph topology.
2. **Energies (`pc_nox/models/graph/energies.py`)** score a node's state against its `NodePrediction` (`"pc"`, `"heteroscedastic_pc"`, `"ce"`, `"meta"`, `"meta_ce"`).
3. **`GraphModel` (`pc_nox/models/graph/model.py`)** gathers each node's inputs by name, evaluates optional `PrecisionHead`s (`precision.py`), sums precision-weighted per-node energies plus regularisation and highway terms, settles states (`settle_scan` or `settle_diffrax`), computes `param_grad` / `param_grad_traced`, and runs `postprocess_params` (e.g. variance weight normalisation). Paired uncertainty modules (`bayesian_heads.py`, `uncertainty.py`) add decoupled epistemic parameter heads, post-settle diagonal Laplace state uncertainty, and multi-particle Active Inference EFE rollouts.
4. **Two-stage validation**: Stage 1 (`GraphModelConfig.__post_init__`) checks names, shapes, DAG acyclicity, strict level increase, and config fields. Stage 2 (`validation.validate_pairings`) checks built node capabilities against energy and wiring requirements before JIT tracing.

### Built-in Node Kinds

| `NodeSpec.kind` | Class | Layout | Memory | Bottom-Up | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `"pcn"` | `PcnNode` | `"flat"` | Static | Yes | Dense linear + bias; parentless mode uses learned `prior`. |
| `"pcn_conv"` | `PcnConvNode` | `"spatial"` | Static | Yes | Direction-aware `Conv2d` (down/same) or `ConvTranspose2d` (up); supports dense parent/child boundaries. |
| `"tpch_control"` | `TpchControlNode` | `"flat"` | Recurrent (+ scalar/vector `alpha`) | Yes | Root temporal node driven by own $t-1$ state and optional `control_input`; supports tPC-E eligibility traces. |
| `"tpch_hidden"` | `TpchHiddenNode` | `"flat"` | Recurrent (+ scalar/vector `alpha`) | Yes | Temporal node reading own $t-1$, parents' $t-1$, and parents' current state; supports tPC-E eligibility traces. |
| `"tpch_obs"` | `TpchObservationNode` | `"flat"` | Static | No | Linear readout $C z_t$ (plus optional outer skip). |
| `"input"` | `InputNode` / `Pcn*` | `"spatial"` | Static | Optional | Weightless clamped data root when unidirectional; builds a bottom-up-only dense/conv node when `bidirectional=True`. |
| `"aux"` | `AuxNode` | `"spatial"` | Static | `"bu"` only | Weightless identity buffer (`pathway="td"` or `"bu"`) for synchronised skips. |

### Registered Activations (`ACT_FN_REGISTRY`)

Every node resolves `td_act_fn` and `bu_act_fn` independently (spec override or config default) from:
`"tanh"`, `"relu"`, `"identity"`, `"gelu"`, `"elu"`, `"silu"`, `"leaky"`.

---

## State & Observation Convention

```python
states_prev: dict[str, Array]   # {name: array} for unclamped nodes (empty {} for purely static graphs)
observation: dict[str, Array]   # {name: array} for clamped nodes (omitted clamped nodes are dropped, or inferred if release=True)
control_input: Optional[Array]  # external input x_t when config.input_size > 0
```

---

## Quick-Start Examples

### 1. Hand-Built Multi-Tail Graph (Dense + Conv)

```python
import equinox as eqx
import jax.random as jr
import optax
from pc_nox.models.graph import GraphModel, GraphModelConfig, NodeSpec
from pc_nox.models.graph.runners import make_train_run

config = GraphModelConfig(
    node_specs=(
        NodeSpec("core", "tpch_control", 32, alpha=0.5),
        NodeSpec("feat", "pcn_conv", (4, 8, 8), parents=("core",)),
        NodeSpec("img", "pcn_conv", (1, 16, 16), parents=("feat",), clamped=True,
                 td_act_fn="identity", options={"td_output_padding": 1}),
        NodeSpec("vec", "tpch_hidden", 16, parents=("core",), alpha=0.5),
        NodeSpec("vec_obs", "tpch_obs", 4, parents=("vec",), clamped=True),
    ),
    td_act_fn="silu",
)

model = GraphModel(config, key=jr.PRNGKey(0))
param_opt = optax.adam(1e-3)
opt_state = param_opt.init(eqx.filter(model, eqx.is_array))
train_run = make_train_run(param_opt, optax.sgd(0.1), n_infer_steps=15, run_length=10)
```

### 2. Using the Spec Builders (`pc_nox.utils.node_specs`)

`node_specs.py` provides composable helpers (`layer_widths`, `make_chain`, `replace_specs`, `set_log_spaced_alphas`, `add_highways`, `add_skips`, `plan_conv_stack`) and full presets (`make_tpch_config` including Stage 1 `leaky_top_layers`/`max_delay`, `make_pcn_classifier_config`, `make_conv_classifier_config`):

```python
from pc_nox.utils.node_specs import make_conv_classifier_config
from pc_nox.models.graph import GraphModel

cfg = make_conv_classifier_config(
    in_shape=(3, 32, 32),
    num_classes=10,
    channels=[16, 16, 32, 32, 64, 64],
    fc_widths=[128],
    highway_every=2,
    skip_span=2,
    bu_skip_via="aux",
    config_kwargs={
        "bidirectional": True,
        "td_act_fn": "silu",
        "bu_act_fn": "silu",
        "activity_norm": "rms",
        "highway_alpha": 0.1,
    },
)
model = GraphModel(cfg, key=jr.PRNGKey(0))
```

### 3. Per-Node Learning Rates (`optim_utils.py`) & Checkpointing

```python
from pc_nox.models.graph.optim_utils import grouped_optimiser

# Name rules beat kind rules; unmatched nodes use scale 1.0
p_opt = grouped_optimiser(cfg, optax.adam, 1e-3, {"kind:pcn_conv": 0.1, "name:y": 0.5})
a_opt = grouped_optimiser(cfg, optax.sgd, 0.1, {"kind:pcn_conv": 0.5}, target="states")

# Save & reload (restores config, weights, optimiser state, activities, metadata)
ckpt_path = model.save_checkpoint(path="checkpoints/run1", opt_state=opt_state, metadata={"epoch": 5})
loaded = GraphModel.load_checkpoint(ckpt_path, optim=p_opt)
```
