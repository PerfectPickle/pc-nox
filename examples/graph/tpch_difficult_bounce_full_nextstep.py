r"""Variant 1 — Full Monte Convolutional Next-Step Prediction (DVDBounceEnv, 8,000 steps).

Fully realised convolutional `tPC-H` pyramid (`TpchConvNode` + global `core`):
  - 4 spatial `TpchConvNode` layers (`channels=(32, 24, 16, 16)`, automatic strides
    via `top_spatial=4`: `c0 (32, 3, 4) -> c1 (24, 6, 8) -> c2 (16, 12, 16) ->
    c3 (16, 23, 32) -> obs (1, 23, 32)`) + global dense `core (64,)`
  - Highway Error Propagation (`highway_every=2` + `core`, `highway_alpha=0.1`)
  - Outer synchronised auxiliary skips (`skip_span=2`)
  - Mild recurrent orthogonality regularisation (`orthogonal_penalty=0.005`)
  - Log-spaced tPC-E eligibility traces on global `core` (`trace_mode="accumulate"`)
  - Full 3-tier Memory Hierarchy:
      1. Orthogonal DPC modulator (channel-wise FiLM `gain`, `adaptive`) on `c0..c3`
      2. Titans + HOPE multi-frequency Continuum Memory System (`(1, 4, 16)`)
      3. Upgraded Whitened-MCAHN (`branch_aware`, `whiten_mode="auto"`, obs anchor refresh)
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_common import parse_bounce_cli, run_bounce_experiment


def main() -> None:
    args = parse_bounce_cli("Variant 1: Full Monte Conv tPC-H Next-Step DVDBounceEnv", default_steps=8000)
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
