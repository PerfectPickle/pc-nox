r"""Analyse & Compare Detailed Logs from Difficult-Bounce Ablations & Standalone Runs.

Reads `<run_dir>/summary.json` and `<run_dir>/metrics.npz` (auto-detecting both
flat ablation folders `<log_dir>/<run>/summary.json` and standalone variant folders
`<log_dir>/<run>/logs/summary.json`), prints rich comparison tables, and writes:
  - `report.md` (overall accuracy, windowed Q1-Q4 MSE, incremental attribution,
    memory-tier diagnostics, VFE, and runtime speed)
  - `comparison_table.csv`
  - 4 publication-ready comparison plots (headless `Agg` backend):
      1. `learning_curves.png`
      2. `final_comparison.png`
      3. `tier_utilisation.png`
      4. `speed_vs_accuracy.png`
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def discover_runs(log_dirs: List[str]) -> List[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]:
    """Find and load every `(summary, metrics)` pair under `log_dirs`."""
    found: Dict[str, Tuple[Dict[str, Any], Dict[str, np.ndarray]]] = {}
    for root_str in log_dirs:
        root = Path(root_str)
        if not root.exists():
            continue
        candidates = sorted(root.rglob("summary.json"))
        for sp in candidates:
            mp = sp.parent / "metrics.npz"
            if not mp.exists():
                continue
            summary = json.loads(sp.read_text())
            metrics = {k: v for k, v in np.load(mp).items()}
            key = f"{summary.get('run_name', sp.parent.name)} ({summary.get('n_steps', '?')})"
            if sp.parent.name == summary.get("run_name"):
                key = summary["run_name"]
            found[key] = (summary, metrics)
    return list(found.values())


def _rolling_mean(arr: np.ndarray, win: int) -> Tuple[np.ndarray, np.ndarray]:
    if len(arr) <= 2:
        return np.arange(len(arr)), arr
    w = min(win, max(2, len(arr) // 5))
    kernel = np.ones(w, dtype=np.float32) / float(w)
    sm = np.convolve(arr, kernel, mode="valid")
    xs = np.arange(w - 1, len(arr))
    return xs, sm


def _pct_delta(val: float, ref: float) -> str:
    if ref <= 1e-12:
        return "n/a"
    pct = 100.0 * (val - ref) / ref
    return f"{pct:+.1f}%"


def build_tables_and_report(
    runs: List[Tuple[Dict[str, Any], Dict[str, np.ndarray]]],
    out_dir: Path,
) -> str:
    """Compute metrics tables, print concise summary, and save CSV + Markdown."""
    runs = sorted(runs, key=lambda r: (r[0]["run_name"], r[0]["n_steps"]))
    by_name = {s["run_name"]: s for s, _ in runs}
    bare = by_name.get("01_barebones") or by_name.get("barebones")

    # 1. Accuracy & Windowed Progression Table
    lines: List[str] = [
        "# Difficult-Bounce Ablation & Architecture Comparison Report\n",
        f"Total runs analysed: **{len(runs)}**\n",
        "## 1. Accuracy & Windowed Progression\n",
        "| Run | Steps | Mean MSE | Q1 | Q2 | Q3 | Q4 | Final-500 | Box (Prior/Post) | vs Persist | vs Barebones | Future t+5 (Final-500) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    csv_rows: List[Dict[str, Any]] = []

    for s, _ in runs:
        f5_str = "—"
        if "5" in s.get("future_summary", {}):
            fs = s["future_summary"]["5"]
            f5_str = f"{fs['final500_mse']:.5f} (p={fs['final500_persistence_mse']:.5f})"
        vs_pers = _pct_delta(s["final500_mse"], s["final500_persistence_mse"])
        vs_bare = _pct_delta(s["final500_mse"], bare["final500_mse"]) if bare else "—"
        bp = s.get("final500_box_prior_mse")
        ba = s.get("final500_box_post_mse")
        box_str = f"{bp:.3f} / {ba:.4f}" if (bp is not None and ba is not None and np.isfinite(bp) and np.isfinite(ba)) else "—"

        lines.append(
            f"| `{s['run_name']}` | {s['n_steps']} | {s['mean_mse']:.5f} | {s['q1_mse']:.5f} | "
            f"{s['q2_mse']:.5f} | {s['q3_mse']:.5f} | {s['q4_mse']:.5f} | **{s['final500_mse']:.5f}** | "
            f"{box_str} | {vs_pers} | {vs_bare} | {f5_str} |"
        )
        csv_rows.append({
            "run_name": s["run_name"],
            "n_steps": s["n_steps"],
            "param_count": s["param_count"],
            "mean_mse": s["mean_mse"],
            "q1_mse": s["q1_mse"],
            "q2_mse": s["q2_mse"],
            "q3_mse": s["q3_mse"],
            "q4_mse": s["q4_mse"],
            "final500_mse": s["final500_mse"],
            "final500_post_mse": s.get("final500_post_mse", ""),
            "final500_box_prior_mse": bp if bp is not None else "",
            "final500_box_post_mse": ba if ba is not None else "",
            "final500_tier1_mse": s["final500_tier1_mse"],
            "final500_persistence_mse": s["final500_persistence_mse"],
            "future5_final500_mse": s.get("future_summary", {}).get("5", {}).get("final500_mse", ""),
            "tier1_frac": s["tier1_frac"],
            "tier2_frac": s["tier2_frac"],
            "tier3_frac": s["tier3_frac"],
            "wmcahn_hit_rate": s["wmcahn_hit_rate"],
            "wmcahn_final_slots": s["wmcahn_final_slots"],
            "mean_gate": s["mean_gate"],
            "final500_vfe_before": s["final500_vfe_before"],
            "final500_vfe_after": s["final500_vfe_after"],
            "ms_per_frame_avg": s["ms_per_frame_avg"],
            "fps": s["fps"],
            "obs_expected_ambiguity_final500": s.get("uncertainty_summary", {}).get("obs_expected_ambiguity_final500", ""),
            "obs_precision_box_final500": s.get("uncertainty_summary", {}).get("obs_precision_box_final500", ""),
            "obs_precision_bg_final500": s.get("uncertainty_summary", {}).get("obs_precision_bg_final500", ""),
            "obs_precision_occ_final500": s.get("uncertainty_summary", {}).get("obs_precision_occ_final500", ""),
            "param_ig_final500": s.get("uncertainty_summary", {}).get("param_ig_final500", ""),
            "epi_ratio_final500": s.get("uncertainty_summary", {}).get("epi_ratio_final500", ""),
            "laplace_core_entropy_final": s.get("uncertainty_summary", {}).get("laplace_core_entropy_final", ""),
            "rollout_nll_mean": s.get("uncertainty_summary", {}).get("rollout_nll_mean", ""),
        })

    # 2. Incremental Feature Attribution Ladder (supports both conv & legacy dense ablation suites)
    ladder = [
        # Conv ablation suite
        ("01_barebones", "02_barebones_bidirectional", "+ Bidirectional (`bu_precision=0.05`) on Barebones"),
        ("01_barebones", "03_plus_orth_rec", "+ Mild Orth rec reg (0.005)"),
        ("03_plus_orth_rec", "04_plus_skips_hep", "+ Outer Aux Skips + HEP"),
        ("04_plus_skips_hep", "05_plus_tpce_core", "+ Log-spaced tPC-E Core Traces"),
        ("05_plus_tpce_core", "06_plus_orth_dpc_film", "+ Orthogonal DPC (Channel FiLM Gain, adaptive)"),
        ("06_plus_orth_dpc_film", "07_tier1_plus_titans_hope", "+ Tier 2 (Titans/HOPE CMS)"),
        ("06_plus_orth_dpc_film", "08_tier1_plus_wmcahn", "+ Tier 3 (Upgraded W-MCAHN)"),
        ("06_plus_orth_dpc_film", "09_full_3tier_nextstep", "+ Full 3-Tier (T2 + T3)"),
        ("09_full_3tier_nextstep", "10_full_3tier_bidirectional", "+ Bidirectional on Full 3-Tier"),
        ("09_full_3tier_nextstep", "12_full_3tier_plus_prec_mod", "+ Pillar 1 Heteroscedastic Precision Modulator"),
        ("09_full_3tier_nextstep", "13_full_3tier_plus_all_uncertainty", "+ Pillars 1-3 Perception Uncertainty (uni)"),
        ("10_full_3tier_bidirectional", "14_full_3tier_bi_plus_all_uncertainty", "+ Pillars 1-3 Perception Uncertainty (bi)"),
        # Legacy dense ablation suite (kept for backward compatibility)
        ("01_barebones", "02_plus_orth_rec", "+ Orth rec reg (0.05)"),
        ("02_plus_orth_rec", "03_plus_skips_hep", "+ Inner Skips + HEP"),
        ("03_plus_skips_hep", "04_plus_tpce_traces", "+ Heterogeneous tPC-E Traces"),
        ("04_plus_tpce_traces", "05_plus_orth_dpc_gain", "+ Orthogonal DPC (Gain, adaptive)"),
        ("04_plus_tpce_traces", "06_plus_orth_dpc_lowrank", "+ Orthogonal DPC (LowRank K=4, adaptive)"),
        ("05_plus_orth_dpc_gain", "07_tier1_plus_titans_hope", "+ Tier 2 (Titans/HOPE CMS)"),
        ("05_plus_orth_dpc_gain", "08_tier1_plus_wmcahn", "+ Tier 3 (Upgraded W-MCAHN)"),
        ("05_plus_orth_dpc_gain", "09_full_3tier_nextstep", "+ Full 3-Tier (T2 + T3)"),
    ]
    present_ladder = [(a, b, desc) for a, b, desc in ladder if a in by_name and b in by_name]
    if present_ladder:
        lines += [
            "\n## 2. Incremental Feature Attribution (Q4 & Final-500 MSE)\n",
            "| Feature Added | From -> To | Q4 Delta | Final-500 Delta |",
            "| :--- | :--- | :---: | :---: |",
        ]
        for a, b, desc in present_ladder:
            sa, sb = by_name[a], by_name[b]
            q4_d = _pct_delta(sb["q4_mse"], sa["q4_mse"])
            f_d = _pct_delta(sb["final500_mse"], sa["final500_mse"])
            lines.append(
                f"| {desc} | `{a}` -> `{b}` | {sa['q4_mse']:.5f} -> {sb['q4_mse']:.5f} ({q4_d}) | "
                f"{sa['final500_mse']:.5f} -> {sb['final500_mse']:.5f} ({f_d}) |"
            )

    # 3. Memory Tier & Compute Diagnostics Table
    lines += [
        "\n## 3. Memory Tier Utilisation, VFE & Compute Cost\n",
        "| Run | Params | T1 / T2 / T3 Active % | W-MCAHN Hits | Final Slots | Mean Gate | VFE (Bef -> Aft) | ms/frame | FPS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s, _ in runs:
        t_str = f"{100*s['tier1_frac']:.1f}% / {100*s['tier2_frac']:.1f}% / {100*s['tier3_frac']:.1f}%"
        vfe_str = f"{s['final500_vfe_before']:.1f} -> {s['final500_vfe_after']:.1f}"
        lines.append(
            f"| `{s['run_name']}` | {s['param_count']:,} | {t_str} | {100*s['wmcahn_hit_rate']:.1f}% | "
            f"{s['wmcahn_final_slots']} | {s['mean_gate']:.3f} | {vfe_str} | {s['ms_per_frame_avg']:.1f} | {s['fps']:.2f} |"
        )

    # 4. Uncertainty & Attentional Precision Diagnostics Table (when present)
    def _fmt_opt(val: Any, fmt: str = ".3f") -> str:
        if val is None or val == "":
            return "—"
        fval = float(val)
        return format(fval, fmt) if np.isfinite(fval) else "—"

    if any("uncertainty_summary" in s for s, _ in runs):
        lines += [
            "\n## 4. Uncertainty & Attentional Precision Diagnostics\n",
            "| Run | Obs Ambiguity | Prec (box / bg / occ) | Param IG | Epi Ratio | Laplace Core Ent | Rollout NLL |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s, _ in runs:
            us = s.get("uncertainty_summary")
            if not us:
                lines.append(f"| `{s['run_name']}` | — | — | — | — | — | — |")
                continue
            p_str = (
                f"{_fmt_opt(us.get('obs_precision_box_final500'), '.2f')} / "
                f"{_fmt_opt(us.get('obs_precision_bg_final500'), '.2f')} / "
                f"{_fmt_opt(us.get('obs_precision_occ_final500'), '.2f')}"
            )
            lines.append(
                f"| `{s['run_name']}` | {_fmt_opt(us.get('obs_expected_ambiguity_final500'), '.1f')} | "
                f"{p_str} | {_fmt_opt(us.get('param_ig_final500'), '.3f')} | "
                f"{_fmt_opt(us.get('epi_ratio_final500'), '.3f')} | "
                f"{_fmt_opt(us.get('laplace_core_entropy_final'), '.2f')} | "
                f"{_fmt_opt(us.get('rollout_nll_mean'), '.3f')} |"
            )

    report_text = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report_text)

    if csv_rows:
        with (out_dir / "comparison_table.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    return report_text


def make_plots(runs: List[Tuple[Dict[str, Any], Dict[str, np.ndarray]]], out_dir: Path) -> None:
    """Generate 4 comparison figures under `out_dir`."""
    runs = sorted(runs, key=lambda r: (r[0]["run_name"], r[0]["n_steps"]))
    cmap = plt.get_cmap("tab20")

    # 1. Learning curves (smoothed combined MSE + persistence baseline)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    pers_ref = runs[0][1]["persistence_mse"][1:]
    xs_p, sm_p = _rolling_mean(pers_ref, win=150)
    ax.plot(xs_p + 1, sm_p, "k--", linewidth=1.4, alpha=0.75, label="Copy-last-frame baseline")
    for idx, (s, m) in enumerate(runs):
        xs, sm = _rolling_mean(m["combined_mse"][1:], win=150)
        ax.plot(xs + 1, sm, linewidth=1.7, color=cmap(idx % 20), label=s["run_name"])
    ax.set_xlabel("Frame")
    ax.set_ylabel("Rolling Next-Step MSE")
    ax.set_title("Difficult Bounce: Online Learning Curves (Combined Hierarchy)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curves.png", dpi=160)
    plt.close(fig)

    # 2. Q4 & Final-500 MSE Bar Chart
    fig, ax = plt.subplots(figsize=(11, 5))
    names = [s["run_name"] for s, _ in runs]
    x = np.arange(len(names))
    q4s = [s["q4_mse"] for s, _ in runs]
    f500s = [s["final500_mse"] for s, _ in runs]
    w = 0.38
    ax.bar(x - w / 2, q4s, width=w, label="Q4 MSE")
    ax.bar(x + w / 2, f500s, width=w, label="Final-500 MSE")
    ax.axhline(runs[0][0]["final500_persistence_mse"], color="k", linestyle="--", linewidth=1.2, label="Persistence (Final-500)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("MSE (lower is better)")
    ax.set_title("Final Quarter & Final-500 Next-Step MSE by Configuration")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "final_comparison.png", dpi=160)
    plt.close(fig)

    # 3. Tier Utilisation Stacked Bar
    fig, ax = plt.subplots(figsize=(11, 4.8))
    t1 = np.array([100.0 * s["tier1_frac"] for s, _ in runs])
    t2 = np.array([100.0 * s["tier2_frac"] for s, _ in runs])
    t3 = np.array([100.0 * s["tier3_frac"] for s, _ in runs])
    ax.bar(x, t1, label="Tier 1 (Orth-DPC tPC-H)")
    ax.bar(x, t2, bottom=t1, label="Tier 2 (Titans/HOPE CMS)")
    ax.bar(x, t3, bottom=t1 + t2, label="Tier 3 (Upgraded W-MCAHN)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("Active Prediction Share (%)")
    ax.set_title("Active Memory Tier Utilisation Across Runs")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "tier_utilisation.png", dpi=160)
    plt.close(fig)

    # 4. Speed vs Accuracy Pareto Scatter
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ms = [s["ms_per_frame_avg"] for s, _ in runs]
    for idx, (s, _) in enumerate(runs):
        ax.scatter(s["ms_per_frame_avg"], s["final500_mse"], s=75, color=cmap(idx % 20))
        ax.annotate(s["run_name"], (s["ms_per_frame_avg"], s["final500_mse"]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    ax.axhline(runs[0][0]["final500_persistence_mse"], color="k", linestyle="--", linewidth=1.1, label="Persistence")
    ax.set_xlabel("Average ms / frame (lower is faster)")
    ax.set_ylabel("Final-500 MSE (lower is better)")
    ax.set_title("Throughput vs. Accuracy Trade-off")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "speed_vs_accuracy.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse & plot difficult-bounce ablation/variant logs")
    parser.add_argument(
        "--log-dir", nargs="+", default=["outputs/difficult_bounce_conv/ablations"],
        help="One or more directories containing run subdirectories with summary.json + metrics.npz",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: <first_log_dir>/analysis)")
    args = parser.parse_args()

    runs = discover_runs(args.log_dir)
    if not runs:
        raise FileNotFoundError(f"No summary.json + metrics.npz logs found under {args.log_dir!r}")

    out_dir = Path(args.out_dir) if args.out_dir else (Path(args.log_dir[0]) / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    report = build_tables_and_report(runs, out_dir)
    make_plots(runs, out_dir)
    print(report)
    print(f"Saved report.md, comparison_table.csv, and 4 PNG charts -> {out_dir}")


if __name__ == "__main__":
    main()
