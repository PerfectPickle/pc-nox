r"""Comprehensive 4,000-Step Dense (Non-Convolutional) Ablation Sweep across All
Recommended `tPC-H` Features on `DVDBounceEnv` (zero conv nodes, no slow visuals,
detailed structured logs including per-object box/sweep/occluder MSE).

Generates one shared flattened `DVDBounceEnv` trajectory so every ablation sees
the exact same frame sequence, disables slow visual plotting (`save_visuals=False`)
and checkpoints (`checkpoint_interval=0`), and saves per-run `summary.json` +
`metrics.npz` for `analyze_difficult_bounce_ablations.py`.

Included Ablations:
  01_barebones                         : Plain dense tPC-H baseline
  02_plus_orth_rec                     : + recurrent orthogonal regularisation (0.05)
  03_plus_skips_hep                    : + inner aux skips (span=5) + HEP (every=4 + core)
  04_plus_tpce_traces                  : + heterogeneous fast_bottom=2 eligibility traces
  05_plus_orth_dpc_gain                : + Orthogonal DPC modulator (Gain/FiLM, adaptive) [Tier 1]
  06_plus_orth_dpc_lowrank             : + Orthogonal DPC modulator (LowRank, adaptive)
  07_tier1_plus_titans_hope            : Tier 1 (Gain) + Tier 2 Titans/HOPE CMS (1, 4, 16)
  08_tier1_plus_wmcahn                 : Tier 1 (Gain) + Tier 3 Upgraded W-MCAHN
  09_full_3tier_nextstep               : Full Monte 3-Tier Dense Hierarchy (Variant 1)
  10_full_3tier_bidirectional          : Full Monte + Bidirectional (Variant 2)
  11_full_3tier_future5                : Full Monte + Future Horizon t+5 (Variant 3)
  12_full_3tier_plus_prec_mod          : 09 + Pillar 1 heteroscedastic precision modulator
  13_full_3tier_plus_all_uncertainty   : 09 + Pillars 1, 2, 3 (precision + Bayesian head + Laplace/rollouts)
  14_full_3tier_bi_plus_all_uncertainty: 10 + Pillars 1, 2, 3 (bidirectional)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_dense_common import (
    BU_PRECISION,
    FAST_BOTTOM_LAYERS,
    HIDDEN_WIDTH,
    HIGHWAY_ALPHA,
    HIGHWAY_EVERY,
    MAX_DELAY_BOTTOM,
    MAX_DELAY_TOP,
    NUM_HIDDEN,
    ORTHOGONAL_PENALTY,
    SKIP_SPAN,
    generate_dense_bounce_frames,
    run_dense_bounce_experiment,
)

DEFAULT_SWEEP_STEPS = 4000
DEFAULT_OUT_DIR = "outputs/difficult_bounce_dense/ablations"


def build_ablation_suite() -> List[Tuple[str, Dict[str, Any]]]:
    """Return ordered list of `(run_name, kwargs)` spanning the dense ablation ladder."""
    no_unc = dict(
        enable_precision_modulator=False,
        enable_bayesian_head=False,
        enable_laplace_uncertainty=False,
    )
    bare = dict(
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
        **no_unc,
    )
    depth_ops = dict(
        highway_every=HIGHWAY_EVERY,
        core_highway=True,
        highway_alpha=HIGHWAY_ALPHA,
        skip_span=SKIP_SPAN,
        orthogonal_penalty=ORTHOGONAL_PENALTY,
    )
    traced_base = dict(
        **depth_ops,
        fast_bottom_layers=FAST_BOTTOM_LAYERS,
        leaky_top_layers=None,
        max_delay_top=MAX_DELAY_TOP,
        max_delay_bottom=MAX_DELAY_BOTTOM,
        bidirectional=False,
        future_horizons=(),
        **no_unc,
    )

    return [
        ("01_barebones", {**bare}),
        ("02_plus_orth_rec", {**bare, "orthogonal_penalty": ORTHOGONAL_PENALTY}),
        ("03_plus_skips_hep", {**bare, **depth_ops}),
        ("04_plus_tpce_traces", dict(
            **traced_base,
            enable_dpc_modulator=False,
            enable_titans_hope=False,
            enable_wmcahn=False,
        )),
        ("05_plus_orth_dpc_gain", dict(
            **traced_base,
            enable_dpc_modulator=True,
            mod_mode="gain",
            enable_titans_hope=False,
            enable_wmcahn=False,
        )),
        ("06_plus_orth_dpc_lowrank", dict(
            **traced_base,
            enable_dpc_modulator=True,
            mod_mode="low_rank",
            enable_titans_hope=False,
            enable_wmcahn=False,
        )),
        ("07_tier1_plus_titans_hope", dict(
            **traced_base,
            enable_dpc_modulator=True,
            mod_mode="gain",
            enable_titans_hope=True,
            enable_wmcahn=False,
        )),
        ("08_tier1_plus_wmcahn", dict(
            **traced_base,
            enable_dpc_modulator=True,
            mod_mode="gain",
            enable_titans_hope=False,
            enable_wmcahn=True,
        )),
        ("09_full_3tier_nextstep", dict(
            **traced_base,
            enable_dpc_modulator=True,
            mod_mode="gain",
            enable_titans_hope=True,
            enable_wmcahn=True,
        )),
        ("10_full_3tier_bidirectional", dict(
            **{**traced_base, "bidirectional": True},
            bu_precision=BU_PRECISION,
            enable_dpc_modulator=True,
            mod_mode="gain",
            enable_titans_hope=True,
            enable_wmcahn=True,
        )),
        ("11_full_3tier_future5", dict(
            **{**traced_base, "future_horizons": (5,)},
            pc_weight=1.0,
            future_weight=1.0,
            enable_dpc_modulator=True,
            mod_mode="gain",
            enable_titans_hope=True,
            enable_wmcahn=True,
        )),
        ("12_full_3tier_plus_prec_mod", dict(
            **{**traced_base, "enable_precision_modulator": True},
            enable_dpc_modulator=True,
            mod_mode="gain",
            enable_titans_hope=True,
            enable_wmcahn=True,
        )),
        ("13_full_3tier_plus_all_uncertainty", dict(
            **{
                **traced_base,
                "enable_precision_modulator": True,
                "enable_bayesian_head": True,
                "enable_laplace_uncertainty": True,
            },
            enable_dpc_modulator=True,
            mod_mode="gain",
            enable_titans_hope=True,
            enable_wmcahn=True,
        )),
        ("14_full_3tier_bi_plus_all_uncertainty", dict(
            **{
                **traced_base,
                "bidirectional": True,
                "enable_precision_modulator": True,
                "enable_bayesian_head": True,
                "enable_laplace_uncertainty": True,
            },
            bu_precision=BU_PRECISION,
            enable_dpc_modulator=True,
            mod_mode="gain",
            enable_titans_hope=True,
            enable_wmcahn=True,
        )),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="4000-step Dense Ablation Sweep on DVDBounceEnv")
    parser.add_argument("--steps", type=int, default=DEFAULT_SWEEP_STEPS, help="Steps per run (default: 4000)")
    parser.add_argument("--seed", type=int, default=0, help="Shared env + model seed (default: 0)")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR, help="Output directory for ablation logs")
    parser.add_argument("--num-hidden", type=int, default=NUM_HIDDEN, help=f"Number of dense hidden layers (default: {NUM_HIDDEN})")
    parser.add_argument("--hidden-width", type=int, default=HIDDEN_WIDTH, help=f"Dense hidden width (default: {HIDDEN_WIDTH})")
    parser.add_argument("--n-infer-steps", type=int, default=None, help="Override PC settling steps")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of ablation names to run")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs that already have summary.json")
    args = parser.parse_args()

    suite = build_ablation_suite()
    if args.only:
        wanted = set(args.only)
        suite = [(name, kw) for name, kw in suite if name in wanted]
        if not suite:
            raise ValueError(f"No matching ablations found in {args.only!r}")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Generating shared {args.steps}-frame flattened DVDBounceEnv stream (seed={args.seed})...")
    frames = generate_dense_bounce_frames(n_steps=args.steps, seed=args.seed)

    t0 = time.perf_counter()
    summaries: List[Dict[str, Any]] = []
    for idx, (run_name, kwargs) in enumerate(suite, start=1):
        summary_path = out_root / run_name / "summary.json"
        if args.skip_existing and summary_path.exists():
            print(f"\n=== [{idx}/{len(suite)}] Skipping existing {run_name} ===")
            summaries.append(json.loads(summary_path.read_text()))
            continue

        print(f"\n=== [{idx}/{len(suite)}] Running {run_name} ({args.steps} steps) ===")
        s = run_dense_bounce_experiment(
            run_name,
            frames_np=frames,
            n_train_iters=args.steps,
            seed=args.seed,
            num_hidden=args.num_hidden,
            hidden_width=args.hidden_width,
            n_infer_steps=args.n_infer_steps,
            output_root=out_root,
            flat_log_dir=True,
            save_visuals=False,
            save_videos=False,
            checkpoint_interval=0,
            log_interval=max(1, args.steps // 8),
            **kwargs,
        )
        summaries.append(s)
        import jax
        jax.clear_caches()
        gc.collect()

    index_path = out_root / "sweep_index.json"
    index_path.write_text(
        json.dumps({"steps": args.steps, "seed": args.seed, "runs": [s["run_name"] for s in summaries]}, indent=2)
    )
    print(f"\nCompleted {len(summaries)} dense ablation run(s) in {time.perf_counter() - t0:.1f}s -> {out_root}")
    print(f"Run analysis with:\n  python examples/graph/analyze_difficult_bounce_ablations.py --log-dir {out_root}")


if __name__ == "__main__":
    main()
