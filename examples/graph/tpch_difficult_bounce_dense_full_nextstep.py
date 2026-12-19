r"""Variant 1 (Dense) — Full Monte Dense Next-Step Prediction (DVDBounceEnv, 8,000 steps).

Non-convolutional alternative to `tpch_difficult_bounce_full_nextstep.py`:
  - Dense 32-layer stack (`core (64)` + `h0..h29 (64)` + `obs (736)`, zero conv nodes)
  - Highway Error Propagation (`highway_every=4` + `core`, `highway_alpha=0.1`)
  - Inner synchronised auxiliary skip connections (`skip_span=5`)
  - Recurrent orthogonality regularisation (`orthogonal_penalty=0.05`)
  - Heterogeneous multi-timescale tPC-E eligibility traces (`fast_bottom_layers=2`)
  - Full 3-tier Memory Hierarchy (Orthogonal DPC `gain`, Titans/HOPE CMS, W-MCAHN)
  - Perception-relevant uncertainty pillars (no action/EFE on pure-perception bounce):
      1. Heteroscedastic & attentional precision modulator on `obs`
      2. Online conjugate Bayesian epistemic head on settled `core` transitions
      3. Periodic post-settle Hutchinson GGN Laplace state uncertainty & particle rollout NLL
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_dense_common import parse_dense_bounce_cli, run_dense_bounce_experiment


def main() -> None:
    args = parse_dense_bounce_cli("Variant 1 (Dense): Full Monte Dense tPC-H Next-Step DVDBounceEnv", default_steps=8000)
    ckpt_interval = 1000 if args.checkpoint_interval is None else args.checkpoint_interval
    run_dense_bounce_experiment(
        "full_nextstep",
        n_train_iters=args.steps,
        seed=args.seed,
        num_hidden=args.num_hidden,
        hidden_width=args.hidden_width,
        n_infer_steps=args.n_infer_steps,
        bidirectional=False,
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
