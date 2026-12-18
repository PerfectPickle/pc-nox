r"""Variant 2 — Full Monte Convolutional Bidirectional Next-Step Prediction (DVDBounceEnv, 8,000 steps).

Identical to Variant 1 (`tpch_difficult_bounce_full_nextstep.py`), with
`bidirectional=True` (`bu_precision=0.05`) enabling bottom-up strided conv
localisation alongside top-down `ConvTranspose2d` generation, skips, HEP,
global `core` tPC-E traces, the full 3-tier memory hierarchy, and the three
perception-relevant uncertainty pillars (no action/EFE on pure-perception bounce).
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_common import BU_PRECISION, parse_bounce_cli, run_bounce_experiment


def main() -> None:
    args = parse_bounce_cli("Variant 2: Full Monte Conv tPC-H Bidirectional DVDBounceEnv", default_steps=8000)
    ckpt_interval = 1000 if args.checkpoint_interval is None else args.checkpoint_interval
    run_bounce_experiment(
        "full_bidirectional",
        n_train_iters=args.steps,
        seed=args.seed,
        bidirectional=True,
        bu_precision=BU_PRECISION,
        future_horizons=(),
        enable_precision_modulator=not args.no_precision_mod,
        precision_mod_kind=args.precision_kind,
        precision_granularity=args.precision_granularity,
        enable_bayesian_head=not args.no_bayesian_head,
        enable_laplace_uncertainty=not args.no_laplace,
        output_root=args.output_root,
        save_visuals=not args.no_visuals,
        checkpoint_interval=ckpt_interval,
    )


if __name__ == "__main__":
    main()
