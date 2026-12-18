r"""Variant 1 — Full Monte Next-Step Prediction (32 layers, DVDBounceEnv, 8,000 steps).

Fully realised default recommended `tPC-H` stack:
  - Deep 32-layer stack (`core` + `h0..h29` + `obs`, constant hidden width 64)
  - Highway Error Propagation (`highway_every=4` + `core`, `highway_alpha=0.1`)
  - Inner synchronised auxiliary skip connections (`skip_span=5`, `skip_placement="inner"`)
  - Recurrent orthogonality regularisation (`orthogonal_penalty=0.05`, `orthogonal_scope="rec"`)
  - Heterogeneous multi-timescale tPC-E eligibility traces (`trace_mode="accumulate"`,
    `fast_bottom_layers=2` keeping lowest hidden layers fast and `h27..core` log-spaced)
  - Full 3-tier Memory Hierarchy:
      1. Orthogonal DPC modulator (`Gain`/FiLM, `adaptive`) on fast layers
      2. Titans + HOPE multi-frequency Continuum Memory System (`(1, 4, 16)`)
      3. Upgraded Whitened-MCAHN (`branch_aware`, `whiten_mode="auto"`, obs anchor refresh)
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_common import parse_bounce_cli, run_bounce_experiment


def main() -> None:
    args = parse_bounce_cli("Variant 1: Full Monte 32-layer Next-Step DVDBounceEnv", default_steps=8000)
    ckpt_interval = 1000 if args.checkpoint_interval is None else args.checkpoint_interval
    run_bounce_experiment(
        "full_nextstep",
        n_train_iters=args.steps,
        seed=args.seed,
        bidirectional=False,
        future_horizons=(),
        output_root=args.output_root,
        save_visuals=not args.no_visuals,
        checkpoint_interval=ckpt_interval,
    )


if __name__ == "__main__":
    main()
