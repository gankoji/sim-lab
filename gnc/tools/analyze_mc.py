"""Summarize a GNC Monte Carlo run directory (results.csv + worlds.csv).

Run from the repository root with the repository environment, for example:

    .venv\\Scripts\\python.exe -m gnc.tools.analyze_mc --run-dir sim_archive/gnc/runs/mc_classical_1024
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(values: np.ndarray, fn, n_boot: int = 2000, seed: int = 12345) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, values.size), replace=True)
    stats = np.asarray([fn(s) for s in samples])
    return (float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975)))


def summarize(df: pd.DataFrame) -> dict:
    n = int(len(df))
    k = int(df["success"].sum())
    lo, hi = wilson_interval(k, n)
    success = df[df["success"] == 1]
    summary: dict = {
        "cases": n,
        "successes": k,
        "success_probability": k / n if n else float("nan"),
        "success_wilson_95ci": [lo, hi],
        "failure_reasons": {str(name or "none_flagged"): int(count) for name, count in df["failure_reason"].fillna("").value_counts().items()},
        "kpis_all_cases": {},
        "kpis_successful_cases": {},
        "top_drivers": {},
    }
    kpi_cols = [
        "perigee_alt_km", "apogee_alt_km", "perigee_margin_km", "apogee_margin_km",
        "inclination_error_deg", "plane_margin_deg",
        "final_prop_kg", "final_rcs_prop_kg", "max_dynamic_pressure_Pa", "max_q_alpha_Pa_rad",
        "max_axial_g", "max_nav_pos_error_m", "max_nav_vel_error_mps", "max_nav_att_error_deg",
        "cutoff_time", "t_end",
    ]
    for col in kpi_cols:
        if col not in df:
            continue
        v = df[col].astype(float).to_numpy()
        summary["kpis_all_cases"][col] = {
            "median": float(np.nanmedian(v)),
            "p05": float(np.nanquantile(v, 0.05)),
            "p95": float(np.nanquantile(v, 0.95)),
            "min": float(np.nanmin(v)),
            "max": float(np.nanmax(v)),
        }
        if len(success):
            vs = success[col].astype(float).to_numpy()
            summary["kpis_successful_cases"][col] = {
                "median": float(np.nanmedian(vs)),
                "p05": float(np.nanquantile(vs, 0.05)),
                "p95": float(np.nanquantile(vs, 0.95)),
                "mean_ci95": list(bootstrap_ci(vs, np.mean)),
            }
    world_cols = [c for c in df.columns if c in {
        "thrust1", "thrust2", "thrust3", "isp1", "isp2", "isp3", "mass_scale", "drag_scale",
        "normal_scale", "density_scale", "cp_shift", "fin_effectiveness", "rcs_torque_scale",
        "wind_east", "tilt_y", "tilt_z", "sep_tipoff", "imu_accel_bias", "imu_gyro_bias",
    }]
    if len(df) > 2:
        drivers = {}
        for col in world_cols:
            x = df[col].astype(float).to_numpy()
            y_success = df["success"].astype(float).to_numpy()
            y_margin = df["perigee_margin_km"].astype(float).to_numpy()
            if np.std(x) == 0 or np.std(y_success) == 0:
                continue
            c_success = float(np.corrcoef(x, y_success)[0, 1])
            c_margin = float(np.corrcoef(x, y_margin)[0, 1]) if np.std(y_margin) > 0 else float("nan")
            drivers[col] = {"corr_success": c_success, "corr_perigee_margin": c_margin}
        summary["top_drivers"] = drivers
    return summary


def make_plots(df: pd.DataFrame, out_dir: Path, summary: dict) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    margin = df["perigee_margin_km"].astype(float).to_numpy()
    ok = df["success"].to_numpy() == 1
    ax[0].hist(margin[ok], bins=25, color="#2a9d8f", alpha=0.85, label="success")
    ax[0].hist(margin[~ok], bins=25, color="#e76f51", alpha=0.65, label="failure")
    ax[0].axvline(0.0, color="black", lw=1, ls="--")
    ax[0].set_xlabel("perigee margin [km]")
    ax[0].set_ylabel("cases")
    ax[0].set_title("Perigee margin distribution")
    ax[0].legend()

    success = df[ok]
    ax[1].scatter(success["perigee_alt_km"], success["apogee_alt_km"], s=12, alpha=0.6, c=success["final_prop_kg"], cmap="viridis")
    ax[1].set_xlabel("perigee altitude [km]")
    ax[1].set_ylabel("apogee altitude [km]")
    ax[1].set_title("Successful insertion states (colour = final propellant kg)")

    apogee = df["apogee_alt_km"].clip(lower=-100, upper=600)
    ax[2].scatter(df["drag_scale"], apogee, c=np.where(ok, "#2a9d8f", "#e76f51"), s=12, alpha=0.7)
    ax[2].set_xlabel("drag multiplier")
    ax[2].set_ylabel("apogee altitude [km] (clipped)")
    ax[2].set_title("Outcome across drag dispersion")
    fig.tight_layout()
    fig.savefig(out_dir / "kpi_summary.png", dpi=140)
    plt.close(fig)

    drivers = summary.get("top_drivers") or {}
    if drivers:
        items = sorted(drivers.items(), key=lambda kv: abs(kv[1]["corr_success"]), reverse=True)[:10]
        names = [k for k, _ in items][::-1]
        vals = [v["corr_success"] for _, v in items][::-1]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.barh(names, vals, color=np.where(np.array(vals) >= 0, "#2a9d8f", "#e76f51"))
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_xlabel("Pearson correlation with mission success")
        ax.set_title("Sensitivity screen (not a causal attribution)")
        fig.tight_layout()
        fig.savefig(out_dir / "sensitivity.png", dpi=140)
        plt.close(fig)


def write_report(df: pd.DataFrame, summary: dict, out_dir: Path) -> None:
    s = summary
    lo, hi = s["success_wilson_95ci"]
    lines = [
        "# GNC Monte Carlo campaign summary",
        "",
        f"- Cases: **{s['cases']}**",
        f"- Mission success: **{s['successes']} / {s['cases']} = {100.0 * s['success_probability']:.1f}%** (Wilson 95% CI {100.0 * lo:.1f}% to {100.0 * hi:.1f}%)",
        "- Guidance: classical staged ascent (corridor guidance, Lambert solver available for targeting checks, two-burn final-stage insertion)",
        "- Mission ends at payload separation after orbit evaluation; sensor-in-the-loop navigation is the default.",
        "",
        "## Failure reasons",
        "",
    ]
    for name, count in sorted(s["failure_reasons"].items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{name or 'none_flagged'}`: {count}")
    lines += [
        "",
        "## KPI quantiles (all cases)",
        "",
        "| KPI | P05 | Median | P95 | Min | Max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for col, q in s["kpis_all_cases"].items():
        lines.append(f"| {col} | {q['p05']:.4g} | {q['median']:.4g} | {q['p95']:.4g} | {q['min']:.4g} | {q['max']:.4g} |")
    lines += ["", "## KPI quantiles (successful cases)", "", "| KPI | P05 | Median | P95 |", "|---|---:|---:|---:|"]
    for col, q in s["kpis_successful_cases"].items():
        lines.append(f"| {col} | {q['p05']:.4g} | {q['median']:.4g} | {q['p95']:.4g} |")
    drivers = s.get("top_drivers") or {}
    if drivers:
        top = sorted(drivers.items(), key=lambda kv: abs(kv[1]["corr_success"]), reverse=True)[:10]
        lines += ["", "## Sensitivity screen (world parameter vs mission success)", "", "| Parameter | corr(success) | corr(perigee margin) |", "|---|---:|---:|"]
        for name, v in top:
            lines.append(f"| {name} | {v['corr_success']:+.3f} | {v['corr_perigee_margin']:+.3f} |")
        lines += ["", "Correlations are a screening aid over the sampled population; they are not causal attributions and assume the catalogue's independent/near-independent draws."]
    lines += [
        "",
        "## Artifacts",
        "",
        "- `results.csv`: one row per case with truth-scored KPIs and failure category.",
        "- `worlds.csv`: sampled world parameters keyed by case index for paired analysis.",
        "- `summary.json`: machine-readable summary.",
        "- `kpi_summary.png`, `sensitivity.png`: plots.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    out_dir: Path = args.run_dir
    results = pd.read_csv(out_dir / "results.csv")
    results["failure_reason"] = results["failure_reason"].astype(object).fillna("").astype(str)
    df = results
    worlds_path = out_dir / "worlds.csv"
    if worlds_path.exists():
        worlds = pd.read_csv(worlds_path)
        df = worlds.merge(results, on="case_index", how="right")
    summary = summarize(df)
    summary["run_dir"] = str(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(df, summary, out_dir)
    if not args.no_plots:
        make_plots(df, out_dir, summary)
    print(f"cases={summary['cases']} success={summary['success_probability']*100:.1f}% "
          f"CI95=[{summary['success_wilson_95ci'][0]*100:.1f}%, {summary['success_wilson_95ci'][1]*100:.1f}%]")
    print(f"wrote {out_dir / 'summary.json'}, report.md" + ("" if args.no_plots else ", plots"))


if __name__ == "__main__":
    main()
