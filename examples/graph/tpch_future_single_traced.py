r"""Frame-by-frame training of a multi-timescale Temporal Predictive Coding
hierarchy with tPC-E eligibility traces (`trace_mode="accumulate"`) and a
DELAYED FUTURE-PREDICTION objective (`make_future_train_step_traced`).

Built cleanly with `pc_nox.utils.node_specs` (`make_tpch_specs`, `add_highways`,
`make_config`), using:

- Hierarchical timescale gradient: the lowest `FAST_BOTTOM_LAYERS` hidden layers
  (`h20`, `h21`) and `obs` stay completely non-leaky (`alpha=None`) as crisp
  sensory feature extractors, while every layer above them (`h19` up to `core`)
  carries fixed, per-unit log-spaced leak rates $\alpha_i \in [\alpha_{\min}^{(\ell)}, 1.0]$
  whose maximum leakiness / timescale horizon increases progressively up the
  hierarchy from `MAX_DELAY_BOTTOM` at `h19` to `MAX_DELAY_TOP` at `core`.
- Inner synchronised auxiliary skips (`skip_placement="inner"`) so skip inputs
  enter inside the leaky blend rather than accumulating $1/\alpha$ outside it.
- Recurrent orthogonality regularisation (`orthogonal_penalty=0.05`,
  `orthogonal_scope="rec"`) so unforced recurrent dynamics can sustain a
  lossless 23-step phase trajectory across the 15-frame black gap instead of
  contracting to zero, paired with bounded `tanh` and no RMS activity norm
  (which otherwise erases decay amplitudes during blank frames).
- Accumulate-mode matrix eligibility traces (`trace_mode="accumulate"`),
  carried across frames alongside `states_prev` via `make_future_train_step_traced`.
- `CrossingEnv` with `spawn_interval=23` (a longer silent gap between object
  spawns where non-traced tPC-H fails).

See `pc_nox/models/graph/future_runners.py` and
`docs/experimental_fusions/tpch_tpce.md` for details.
"""

import time
import warnings

# Import chronopix before JAX to avoid os.fork() issues if video/rendering backends spawn helpers
from chronopix.envs.crossing import CrossingEnv
from chronopix.engine import run_discrete

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*os.fork.*")

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from pc_nox.models.graph import GraphModel
from pc_nox.models.graph.future_runners import (
    HorizonRecorders,
    StateHistory,
    make_future_train_step_traced,
    replay_all_horizons,
)
from pc_nox.models.graph.runners import zero_eligibility, zero_states
from pc_nox.utils.node_specs import add_highways, make_config, make_tpch_specs


# ---- Environment ------------------------------------------------------------------------
ENV_WIDTH = 8   # pixels
ENV_HEIGHT = 4  # pixels
ENV_COLOUR_CHANNELS = 1
OBS_WIDTH = ENV_WIDTH * ENV_HEIGHT * ENV_COLOUR_CHANNELS
SPAWN_INTERVAL = 23

# ---- Training schedule ------------------------------------------------------------------
NUM_INFERENCE_STEPS = 60
N_TRAIN_ITERS = 8000
CHECKPOINT_INTERVAL = 1000
RECORD_ENERGIES = True

# ---- Output paths -----------------------------------------------------------------------
PREDICTIONS_RECORDING_DIR = "visual_predictions_raw_future_single_23spawnint_traced"
PREDICTIONS_DIR = "visual_predictions_future_single_23spawnint_traced"
CHECKPOINT_ROOT = "checkpoints/future_single_23spawnint_traced"

# ---- Future prediction ------------------------------------------------------------------
# Forecast this many steps ahead: prediction issued at time t is scored against frame t + FUTURE_HORIZON.
FUTURE_HORIZON = 5
FUTURE_HORIZONS = (FUTURE_HORIZON,)
# Weight-gradient mix: total = PC_LOSS_WEIGHT * (traced PC grad) + FUTURE_LOSS_WEIGHT * (forecast grad).
PC_LOSS_WEIGHT = 1.0
FUTURE_LOSS_WEIGHT = 1.0
SAVE_SEPARATE = False

# ---- Architecture (spec builder parameters) ---------------------------------------------
NUM_HIDDEN = 22
LAYER_WIDTH = OBS_WIDTH  # 32 units across core and hidden chain
# Lowest `FAST_BOTTOM_LAYERS` hidden layer(s) right above `obs` stay non-leaky (alpha=None).
# Every layer above them (`h19` up to `core`) gets fixed log-spaced per-unit alpha_i in
# [alpha_min_l, 1.0], where alpha_min_l ramps geometrically from 1/MAX_DELAY_BOTTOM at `h19`
# up to 1/MAX_DELAY_TOP at `core` (spanning spawn_interval=23).
FAST_BOTTOM_LAYERS = 2   # `h20`, `h21` (+ `obs`) non-leaky; configurable in [0, NUM_HIDDEN + 1]
MAX_DELAY_TOP = 30       # `core`: alpha_i in [1/30 ~= 0.033, 1.0]
MAX_DELAY_BOTTOM = 4     # lowest leaky layer (`h19`): alpha_i in [0.25, 1.0]
HIGHWAY_EVERY = 4        # HEP checkpoints along the hidden chain (plus `core` below)
SKIP_SPAN = 5            # Synchronised auxiliary skip blocks along the hidden chain
SKIP_PLACEMENT = "inner" # Inner skips enter inside pre_td (avoids 1/alpha blowup on leaky nodes)
ORTHOGONAL_PENALTY = 0.05
ORTHOGONAL_SCOPE = "rec"

# ---- Optimisers -------------------------------------------------------------------------
PARAM_OPTIM_NAME = "adamw"
PARAM_LR = 0.001
ACTIVITY_OPTIM_NAME = "adam"
ACTIVITY_LR = 0.01

metadata = {
    "param_optim": {"name": PARAM_OPTIM_NAME, "learning_rate": PARAM_LR},
    "activity_optim": {"name": ACTIVITY_OPTIM_NAME, "learning_rate": ACTIVITY_LR},
    "num_inference_steps": NUM_INFERENCE_STEPS,
    "future_horizons": list(FUTURE_HORIZONS),
    "pc_loss_weight": PC_LOSS_WEIGHT,
    "future_loss_weight": FUTURE_LOSS_WEIGHT,
    "spawn_interval": SPAWN_INTERVAL,
    "fast_bottom_layers": FAST_BOTTOM_LAYERS,
    "max_delay_top": MAX_DELAY_TOP,
    "max_delay_bottom": MAX_DELAY_BOTTOM,
    "skip_placement": SKIP_PLACEMENT,
    "orthogonal_penalty": ORTHOGONAL_PENALTY,
    "orthogonal_scope": ORTHOGONAL_SCOPE,
    "td_act_fn": "tanh",
    "activity_norm": "none",
    "trace_mode": "accumulate",
    "ENV_WIDTH": ENV_WIDTH,
    "ENV_HEIGHT": ENV_HEIGHT,
}


def build_model(key) -> GraphModel:
    """Build the multi-timescale tPC-H/tPC-E GraphModel using `node_specs` utilities."""
    specs = make_tpch_specs(
        obs_dim=OBS_WIDTH,
        num_hidden=NUM_HIDDEN,
        min_width=LAYER_WIDTH,
        width_profile="linear",
        fast_bottom_layers=FAST_BOTTOM_LAYERS,
        max_delay=MAX_DELAY_TOP,
        max_delay_bottom=MAX_DELAY_BOTTOM,
        highway_every=HIGHWAY_EVERY,
        skip_span=SKIP_SPAN,
        skip_via="aux",
        skip_placement=SKIP_PLACEMENT,
    )
    # Connect the top `core` node to `obs`'s top-down error highway as well
    specs = add_highways(specs, ("core",), sources="obs")

    config = make_config(
        specs,
        activity_norm="none",
        highway_alpha=0.1,
        bidirectional=False,
        td_precision=1.0,
        bu_precision=0.001,
        energy="pc",
        td_act_fn="tanh",
        bu_act_fn="tanh",
        orthogonal_penalty=ORTHOGONAL_PENALTY,
        orthogonal_scope=ORTHOGONAL_SCOPE,
        trace_mode="accumulate",
    )
    return GraphModel(config, key=key)


def main(n_train_iters: int = N_TRAIN_ITERS, do_replay: bool = True) -> None:
    env = CrossingEnv(width=ENV_WIDTH, height=ENV_HEIGHT, entry_pos=0.5, spawn_interval=SPAWN_INTERVAL)
    raw_frames = run_discrete(env, n_steps=n_train_iters)

    frames = np.stack(raw_frames)
    if frames.ndim == 4 and frames.shape[-1] in (3, 4):  # Convert RGB(A) to grayscale
        frames = np.mean(frames[..., :3], axis=-1)
    frames = jnp.array(frames, dtype=jnp.float32) / 255.0
    frames = frames.reshape(frames.shape[0], -1)

    key = jr.PRNGKey(0)
    model_key, _ = jr.split(key)
    model = build_model(model_key)

    leaky_nodes = [
        (s.name, min(s.alpha), max(s.alpha))
        for s in model.config.node_specs
        if isinstance(s.alpha, tuple)
    ]
    fast_hidden = [
        s.name for s in model.config.node_specs
        if s.kind == "tpch_hidden" and s.alpha is None
    ]
    print(
        f"Built GraphModel with {len(model.config.node_specs)} nodes "
        f"({len(leaky_nodes)} leaky multi-timescale, {len(fast_hidden)} fast non-leaky hidden: {fast_hidden}; "
        f"trace_mode={model.config.trace_mode!r}, spawn_interval={SPAWN_INTERVAL})"
    )
    if leaky_nodes:
        print(f"  top leaky    {leaky_nodes[0][0]!r}: alpha in [{leaky_nodes[0][1]:.4f}, {leaky_nodes[0][2]:.4f}]")
        if len(leaky_nodes) > 2:
            mid = leaky_nodes[len(leaky_nodes) // 2]
            print(f"  mid leaky    {mid[0]!r}: alpha in [{mid[1]:.4f}, {mid[2]:.4f}]")
        if len(leaky_nodes) > 1:
            print(f"  bottom leaky {leaky_nodes[-1][0]!r}: alpha in [{leaky_nodes[-1][1]:.4f}, {leaky_nodes[-1][2]:.4f}]")

    param_optim = optax.adamw(learning_rate=PARAM_LR)
    param_opt_state = param_optim.init(eqx.filter(model, eqx.is_array))
    activity_optim = optax.adam(learning_rate=ACTIVITY_LR)

    # Initial states and eligibility traces (batched with batch_size=1)
    states_prev = zero_states(model, batch_size=1)
    eligibility_state = zero_eligibility(model, batch_size=1)

    recorders = HorizonRecorders(FUTURE_HORIZONS, PREDICTIONS_RECORDING_DIR, NUM_INFERENCE_STEPS)
    history = StateHistory(model, FUTURE_HORIZONS, batch_size=1)
    train_step = make_future_train_step_traced(
        param_optim,
        activity_optim,
        NUM_INFERENCE_STEPS,
        FUTURE_HORIZONS,
        pc_weight=PC_LOSS_WEIGHT,
        future_weight=FUTURE_LOSS_WEIGHT,
        future_weights=None,
    )

    energies = []
    future_errors = {h: [] for h in FUTURE_HORIZONS}
    persistence_errors = {h: [] for h in FUTURE_HORIZONS}

    start_time = time.perf_counter()
    total_frames_processed = 0

    frames_np = np.asarray(frames)
    for i, frame in enumerate(frames[:n_train_iters]):
        y = {"obs": jnp.reshape(frame, (1, -1))}
        anchors, valid = history.anchors()

        (
            model,
            param_opt_state,
            eligibility_state,
            states_curr,
            y_hat_before,
            y_hat_after,
            energy_before,
            energy_after,
            energy_trace,
            forecasts,
            future_losses,
        ) = train_step(
            model,
            param_opt_state,
            eligibility_state,
            y,
            anchors,
            valid,
            states_prev=states_prev,
            init_direction="td",
            before_init_dir="td",
            return_layerwise=False,
        )
        history.push(states_curr)
        states_prev = states_curr

        energies.append(float(energy_after[0]))
        total_frames_processed += 1

        for h in FUTURE_HORIZONS:
            if i >= h:
                future_errors[h].append(float(future_losses[h][0]))
                persistence_errors[h].append(0.5 * float(np.sum((frames_np[i] - frames_np[i - h]) ** 2)))

        recorders.append(
            frame_number=i,
            y=np.asarray(frame),
            forecasts={h: forecasts[h]["obs"][0] for h in FUTURE_HORIZONS},
            posterior=y_hat_after["obs"][0],
        )

        if i % CHECKPOINT_INTERVAL == 0 or i == (n_train_iters - 1):
            print(f"{i}. VFE before inference: {energy_before}")
            print(f"{i}. VFE after inference: {energy_after}")
            for h in FUTURE_HORIZONS:
                if future_errors[h]:
                    recent = np.mean(future_errors[h][-200:])
                    base = np.mean(persistence_errors[h][-200:])
                    print(f"{i}. t+{h} forecast error (last 200): {recent:.4f}   copy-last-frame baseline: {base:.4f}")
            metadata["last_frame_processed"] = i
            model.save_checkpoint(
                root=CHECKPOINT_ROOT,
                opt_state=param_opt_state,
                activities=states_curr,
                metadata=metadata,
            )
            recorders.flush()

    total_elapsed = time.perf_counter() - start_time
    if total_frames_processed > 0:
        avg_ms_per_frame = (total_elapsed / total_frames_processed) * 1000
        fps = total_frames_processed / total_elapsed
        mins, secs = divmod(total_elapsed, 60)
        print(f"\nProcessed {total_frames_processed} frames in {int(mins)}m {secs:.2f}s")
        print(f"Average speed: {avg_ms_per_frame:.2f} ms/frame ({fps:.2f} FPS)\n")

    if do_replay:
        print("Reconstructing and saving prediction plots (one folder per horizon)...")
        replay_all_horizons(
            raw_root=PREDICTIONS_RECORDING_DIR,
            out_root=PREDICTIONS_DIR,
            horizons=FUTURE_HORIZONS,
            output_shape=(ENV_HEIGHT, ENV_WIDTH),
            total_frames=len(frames),
            save_separate=SAVE_SEPARATE,
            make_videos=True,
        )


if __name__ == "__main__":
    main()
