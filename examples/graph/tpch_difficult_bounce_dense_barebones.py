r"""Variant 4 (Dense) — Barebones Dense `tPC-H` Baseline (DVDBounceEnv, 8,000 steps).

Non-convolutional alternative to `tpch_difficult_bounce_barebones.py`.
Uses only dense `TpchControlNode` + `TpchHiddenNode` + `TpchObservationNode`
layers (default 32 layers: `core (64)` + `h0..h29 (64)` + `obs (736)`), with all
recommended addons and all three uncertainty pillars disabled for baseline comparison.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_dense_common import parse_dense_bounce_cli, run_dense_bounce_experiment


def main() -> None:
    args = parse_dense_bounce_cli("Variant 4 (Dense): Barebones Dense tPC-H DVDBounceEnv", default_steps=8000)
    ckpt_interval = 1000 if args.checkpoint_interval is None else args.checkpoint_interval
    run_dense_bounce_experiment(
        "barebones",
        n_train_iters=args.steps,
        seed=args.seed,
        num_hidden=args.num_hidden,
        hidden_width=args.hidden_width,
        n_infer_steps=args.n_infer_steps,
        fast_bottom_layers=None,
        leaky_top_layers=0,
        max_delay_top=None,
        max_delay_bottom=None,
        highway_every=None,
        core_highway=False,
        highway_alpha=0.0,
        skip_span=None,
        orthogonal_penalty=0.0,
        bidirectional=False,
        enable_dpc_modulator=False,
        enable_titans_hope=False,
        enable_wmcahn=False,
        enable_precision_modulator=False,
        enable_bayesian_head=False,
        enable_laplace_uncertainty=False,
        future_horizons=(),
        output_root=args.output_root,
        save_visuals=not args.no_visuals,
        checkpoint_interval=ckpt_interval,
    )


if __name__ == "__main__":
    main()
