r"""Variant 2 (Dense) — Full Monte Dense Bidirectional Next-Step Prediction (DVDBounceEnv, 8,000 steps).

Non-convolutional alternative to `tpch_difficult_bounce_full_bidirectional.py`.
Identical to Dense Variant 1 (`tpch_difficult_bounce_dense_full_nextstep.py`), with
`bidirectional=True` (`bu_precision=0.001`) enabling dual top-down + bottom-up
pathways across the dense `tPC-H` stack, 3-tier memory hierarchy, and Pillars 1–3.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_dense_common import (
    BU_PRECISION,
    parse_dense_bounce_cli,
    run_dense_bounce_experiment,
)


def main() -> None:
    args = parse_dense_bounce_cli("Variant 2 (Dense): Full Monte Dense tPC-H Bidirectional DVDBounceEnv", default_steps=8000)
    ckpt_interval = 1000 if args.checkpoint_interval is None else args.checkpoint_interval
    run_dense_bounce_experiment(
        "full_bidirectional",
        n_train_iters=args.steps,
        seed=args.seed,
        num_hidden=args.num_hidden,
        hidden_width=args.hidden_width,
        n_infer_steps=args.n_infer_steps,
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
