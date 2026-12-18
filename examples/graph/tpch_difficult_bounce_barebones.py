r"""Variant 4 — Barebones 32-Layer tPC-H Baseline (DVDBounceEnv, 8,000 steps).

Same 32-layer shape (`NUM_HIDDEN=30`, `HIDDEN_WIDTH=64`, `OBS_WIDTH=736`) as
Variant 1, with all recommended addons disabled for baseline comparison:
  - No HEP (`highway_every=None`)
  - No skip connections (`skip_span=None`)
  - No recurrent orthogonality regularisation (`orthogonal_penalty=0.0`)
  - No tPC-E leaky eligibility traces (`fast_bottom_layers=None, leaky_top_layers=0`)
  - No Orthogonal DPC modulator (`enable_dpc_modulator=False`)
  - No Titans/HOPE CMS (`enable_titans_hope=False`)
  - No W-MCAHN sequence memory (`enable_wmcahn=False`)
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_common import parse_bounce_cli, run_bounce_experiment


def main() -> None:
    args = parse_bounce_cli("Variant 4: Barebones 32-layer tPC-H DVDBounceEnv", default_steps=8000)
    ckpt_interval = 1000 if args.checkpoint_interval is None else args.checkpoint_interval
    run_bounce_experiment(
        "barebones",
        n_train_iters=args.steps,
        seed=args.seed,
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
        future_horizons=(),
        output_root=args.output_root,
        save_visuals=not args.no_visuals,
        checkpoint_interval=ckpt_interval,
    )


if __name__ == "__main__":
    main()
