r"""Variant 2 — Full Monte Bidirectional Next-Step Prediction (32 layers, DVDBounceEnv, 8,000 steps).

Identical to Variant 1 (`tpch_difficult_bounce_full_nextstep.py`), with
`bidirectional=True` (`bu_precision=0.001`) enabling dual top-down + bottom-up
pathways across the 32-layer hierarchy, inner skips, HEP, tPC-E traces, and
full 3-tier memory hierarchy.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_common import parse_bounce_cli, run_bounce_experiment


def main() -> None:
    args = parse_bounce_cli("Variant 2: Full Monte 32-layer Bidirectional DVDBounceEnv", default_steps=8000)
    ckpt_interval = 1000 if args.checkpoint_interval is None else args.checkpoint_interval
    run_bounce_experiment(
        "full_bidirectional",
        n_train_iters=args.steps,
        seed=args.seed,
        bidirectional=True,
        bu_precision=0.001,
        future_horizons=(),
        output_root=args.output_root,
        save_visuals=not args.no_visuals,
        checkpoint_interval=ckpt_interval,
    )


if __name__ == "__main__":
    main()
