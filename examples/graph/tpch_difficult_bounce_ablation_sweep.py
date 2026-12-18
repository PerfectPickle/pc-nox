r"""Comprehensive 4,000-Step Ablation Sweep across All Recommended `tPC-H` Features
on `DVDBounceEnv` (32-layer hierarchy, no slow visuals, detailed structured logs).

Generates one shared `DVDBounceEnv` trajectory so every ablation sees the exact
same frame sequence, disables slow visual plotting (`save_visuals=False`) and
heavy periodic checkpoints (`checkpoint_interval=0`), and saves per-run
`summary.json` + `metrics.npz` for `analyze_difficult_bounce_ablations.py`.

Included Ablations (strictly recommended features — omits situational addons):
  01_barebones               : Plain 32-layer tPC-H baseline
  02_plus_orth_rec           : + recurrent orthogonal regularisation (0.05)
  03_plus_skips_hep          : + inner aux skips (span=5) + HEP (every=4 + core)
  04_plus_tpce_traces        : + heterogeneous fast_bottom=2 eligibility traces (accumulate)
  05_plus_orth_dpc_gain      : + Orthogonal DPC modulator (Gain/FiLM, adaptive)  [Full Tier 1]
  06_plus_orth_dpc_lowrank   : + Orthogonal DPC modulator (LowRank K=4, adaptive)
  07_tier1_plus_titans_hope  : Tier 1 (Gain) + Tier 2 Titans/HOPE CMS (1, 4, 16)
  08_tier1_plus_wmcahn       : Tier 1 (Gain) + Tier 3 Upgraded W-MCAHN
  09_full_3tier_nextstep     : Full Monte 3-Tier Hierarchy (Variant 1)
  10_full_3tier_bidirectional: Full Monte + Bidirectional (Variant 2)
  11_full_3tier_future5      : Full Monte + Future Horizon t+5 (Variant 3)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from difficult_bounce_common import (
    FAST_BOTTOM_LAYERS,
    HIGHWAY_ALPHA,
    HIGHWAY_EVERY,
    MAX_DELAY_BOTTOM,
    MAX_DELAY_TOP,
    ORTHOGONAL_PENALTY,
    SKIP_SPAN,
    generate_bounce_frames,
    run_bounce_experiment,
)

DEFAULT_SWEEP_STEPS = 4000
DEFAULT_OUT_DIR = "outputs/difficult_bounce/ablations"


def build_ablation_suite() -> List[Tuple[str, Dict[str, Any]]]:
    """Return ordered list of `(run_name, kwargs)` spanning the ablation ladder."""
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
            bu_precision=0.001,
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
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="4000-step Ablation Sweep on 32-layer DVDBounceEnv")
    parser.add_argument("--steps", type=int, default=DEFAULT_SWEEP_STEPS, help="Steps per run (default: 4000)")
    parser.add_argument("--seed", type=int, default=0, help="Shared env + model seed (default: 0)")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR, help="Output directory for ablation logs")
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

    print(f"Generating shared {args.steps}-frame DVDBounceEnv stream (seed={args.seed})...")
    frames = generate_bounce_frames(n_steps=args.steps, seed=args.seed)

    t0 = time.perf_counter()
    summaries: List[Dict[str, Any]] = []
    for idx, (run_name, kwargs) in enumerate(suite, start=1):
        summary_path = out_root / run_name / "summary.json"
        if args.skip_existing and summary_path.exists():
            print(f"\n=== [{idx}/{len(suite)}] Skipping existing {run_name} ===")
            summaries.append(json.loads(summary_path.read_text()))
            continue

        print(f"\n=== [{idx}/{len(suite)}] Running {run_name} ({args.steps} steps) ===")
        s = run_bounce_experiment(
            run_name,
            frames_np=frames,
            n_train_iters=args.steps,
            seed=args.seed,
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
    index_path.write_text(json.dumps({"steps": args.steps, "seed": args.seed, "runs": [s["run_name"] for s in summaries]}, indent=2))
    print(f"\nCompleted {len(summaries)} ablation run(s) in {time.perf_counter() - t0:.1f}s -> {out_root}")
    print(f"Run analysis with:\n  python examples/graph/analyze_difficult_bounce_ablations.py --log-dir {out_root}")


if __name__ == "__main__":
    main()
