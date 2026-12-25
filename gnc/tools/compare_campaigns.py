"""Paired comparison of two GNC campaign directories keyed by case_index.

The two campaigns must share case indices and (for paired-world credibility) the same
sampled physical world parameters. This is the analysis path intended for future
guidance-law comparisons; it is also used now to compare full-sensor and perfect-sensor
runs on their shared case indices.

Run from the repository root:

    .venv\\Scripts\\python.exe -m gnc.tools.compare_campaigns --a <run_dir_A> --b <run_dir_B>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def bootstrap_paired_ci(diff: np.ndarray, fn, n_boot: int = 4000, seed: int = 20261225) -> tuple[float, float]:
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    stats = np.asarray([fn(diff[row]) for row in idx])
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--paired-cases", type=int, default=None, help="restrict to case_index < N")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    out_dir: Path = args.out_dir or args.a
    ra = pd.read_csv(args.a / "results.csv")
    rb = pd.read_csv(args.b / "results.csv")
    if args.paired_cases is not None:
        ra = ra[ra["case_index"] < args.paired_cases]
        rb = rb[rb["case_index"] < args.paired_cases]
    ra = ra.set_index("case_index").sort_index()
    rb = rb.set_index("case_index").sort_index()
    common = ra.index.intersection(rb.index)
    ra, rb = ra.loc[common], rb.loc[common]
    n = len(common)

    # Verify pairing of sampled physical worlds when worlds.csv is available.
    world_checks = []
    wa_path, wb_path = args.a / "worlds.csv", args.b / "worlds.csv"
    if wa_path.exists() and wb_path.exists() and n > 0:
        wa = pd.read_csv(wa_path).set_index("case_index").loc[common]
        wb = pd.read_csv(wb_path).set_index("case_index").loc[common]
        shared = [c for c in wa.columns if c in wb.columns]
        # Sensor-error columns are expected to differ when comparing sensor configurations
        # (for example full vs perfect sensors); physical world columns must match exactly.
        shared_physical = [c for c in shared if not c.startswith("imu_")]
        worst = 0.0
        for col in shared_physical:
            if not np.issubdtype(wa[col].dtype, np.number):
                continue
            d = np.max(np.abs(wa[col].to_numpy(float) - wb[col].to_numpy(float)))
            worst = max(worst, float(d))
            world_checks.append({"column": col, "max_abs_diff": float(d)})
        world_checks_summary = {
            "shared_columns": len(shared_physical),
            "max_abs_diff": worst,
            "physical_columns_compared": len(shared_physical),
            "excluded_sensor_columns": [c for c in shared if c.startswith("imu_")],
        }
    else:
        world_checks_summary = {"shared_columns": 0, "max_abs_diff": None}

    sa = ra["success"].astype(int).to_numpy()
    sb = rb["success"].astype(int).to_numpy()
    diff = sa - sb
    both = int(((sa == 1) & (sb == 1)).sum())
    a_only = int(((sa == 1) & (sb == 0)).sum())
    b_only = int(((sa == 0) & (sb == 1)).sum())
    neither = int(((sa == 0) & (sb == 0)).sum())
    diff_ci = bootstrap_paired_ci(diff, np.mean)

    kpis = [
        "perigee_alt_km", "apogee_alt_km", "perigee_margin_km", "apogee_margin_km",
        "inclination_error_deg", "plane_margin_deg",
        "final_prop_kg", "max_nav_pos_error_m", "max_nav_att_error_deg", "cutoff_time",
    ]
    kpi_out = {}
    for col in kpis:
        if col not in ra.columns or col not in rb.columns:
            continue
        da = ra[col].to_numpy(float) - rb[col].to_numpy(float)
        kpi_out[col] = {
            "mean_diff_A_minus_B": float(np.nanmean(da)),
            "mean_diff_ci95": list(bootstrap_paired_ci(da, np.mean)),
            "median_diff_A_minus_B": float(np.nanmedian(da)),
            "median_A": float(np.nanmedian(ra[col].to_numpy(float))),
            "median_B": float(np.nanmedian(rb[col].to_numpy(float))),
        }

    summary = {
        "n_paired": n,
        "name_a": args.name_a,
        "name_b": args.name_b,
        "run_a": str(args.a),
        "run_b": str(args.b),
        "world_pairing": world_checks_summary,
        "success": {
            "a_success": int(sa.sum()), "a_rate": float(sa.mean()) if n else float("nan"),
            "b_success": int(sb.sum()), "b_rate": float(sb.mean()) if n else float("nan"),
            "paired_rate_diff_A_minus_B": float(diff.mean()) if n else float("nan"),
            "paired_diff_ci95": list(diff_ci),
            "both_success": both, "a_only": a_only, "b_only": b_only, "neither": neither,
        },
        "paired_kpi_differences": kpi_out,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# Paired campaign comparison: {args.name_a} vs {args.name_b}",
        "",
        f"- Paired cases: **{n}**",
        f"- World pairing check: {world_checks_summary['shared_columns']} shared columns, max absolute difference {world_checks_summary['max_abs_diff']}",
        f"- Success {args.name_a}: **{int(sa.sum())}/{n} = {100.0 * (sa.mean() if n else float('nan')):.1f}%**",
        f"- Success {args.name_b}: **{int(sb.sum())}/{n} = {100.0 * (sb.mean() if n else float('nan')):.1f}%**",
        f"- Paired difference ({args.name_a} - {args.name_b}): **{100.0 * (diff.mean() if n else float('nan')):+.1f} percentage points** (bootstrap 95% CI {100.0 * diff_ci[0]:+.1f} to {100.0 * diff_ci[1]:+.1f} pp)",
        f"- Discordant cases: both {both}, {args.name_a} only {a_only}, {args.name_b} only {b_only}, neither {neither}",
        "",
        "## Paired KPI differences (A - B, all paired cases; medians are robust to tail outliers)",
        "",
        "| KPI | median A | median B | median difference | mean difference (bootstrap 95% CI) |",
        "|---|---:|---:|---:|---:|",
    ]
    for col, v in kpi_out.items():
        lines.append(f"| {col} | {v['median_A']:.4g} | {v['median_B']:.4g} | {v['median_diff_A_minus_B']:.4g} | "
                     f"{v['mean_diff_A_minus_B']:.4g} ({v['mean_diff_ci95'][0]:.4g}, {v['mean_diff_ci95'][1]:.4g}) |")
    lines += [
        "",
        "Paired intervals resample cases (the world is the sampling unit). They describe this sampled population and do not remove model-form error or timing-luck effects in terminal cutoff. For future guidance comparisons, verify the world-pairing check reports zero difference before interpreting results.",
    ]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"paired_cases={n} successA={sa.sum()}/{n} successB={sb.sum()}/{n} diff={100.0 * (diff.mean() if n else float('nan')):+.1f}pp "
          f"world_max_diff={world_checks_summary['max_abs_diff']}")
    print(f"wrote {out_dir / 'comparison.json'}, comparison.md")


if __name__ == "__main__":
    main()
