r"""Variant 3 — Full Monte Convolutional Future Horizon Prediction (t+5, DVDBounceEnv, 8,000 steps).

Identical to Variant 1 (`tpch_difficult_bounce_full_nextstep.py`), trained with
delayed 5-step open-loop forecasting (`future_horizons=(5,)`, `pc_weight=1.0`,
`future_weight=1.0`) alongside global `core` tPC-E traces and the full 3-tier
memory hierarchy.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_common import parse_bounce_cli, run_bounce_experiment


def main() -> None:
    args = parse_bounce_cli("Variant 3: Full Monte Conv tPC-H Future t+5 DVDBounceEnv", default_steps=8000)
    ckpt_interval = 1000 if args.checkpoint_interval is None else args.checkpoint_interval
    run_bounce_experiment(
        "full_future5",
        n_train_iters=args.steps,
        seed=args.seed,
        bidirectional=False,
        future_horizons=(5,),
        pc_weight=1.0,
        future_weight=1.0,
        output_root=args.output_root,
        save_visuals=not args.no_visuals,
        checkpoint_interval=ckpt_interval,
    )


if __name__ == "__main__":
    main()
