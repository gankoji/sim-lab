"""6-DOF solver & tolerance DoE sweep across swappable scenarios.

Generates (or reuses) an immutable tight-tolerance baseline in baselines/,
then sweeps SciPy ODE solvers across tolerances for the chosen scenario,
saving every run to $SIM_DATA_DIR (default ./sim_archive) and indexing KPIs
in catalog.parquet.

Run from the repository root:
    .venv/bin/python -m experiments.sweep_6dof --list-scenarios
    .venv/bin/python -m experiments.sweep_6dof --scenario hover_slew
    .venv/bin/python -m experiments.sweep_6dof --scenario dzhanibekov_tumble
"""

import argparse
from datetime import datetime, timezone

import numpy as np

from models.quaternions import quat_angle_error
from models.rigid_body_6dof import unpack_state
from sim.runner import SimResult, run_hybrid_sim
from sim.scenarios import Scenario, get_scenario, list_scenarios
from sim.storage import get_data_dir, load_catalog, load_run, save_run


SOLVERS = ["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"]
TOLERANCES = [
    (1e-3, 1e-6),
    (1e-5, 1e-8),
    (1e-7, 1e-10),
]


def compute_kpis(scenario: Scenario, res: SimResult, x_ref: np.ndarray) -> dict[str, float | bool]:
    """Compute trajectory accuracy vs. baseline, conservation drift, and setpoint KPIs."""
    pos_diffs = np.linalg.norm(res.x[:, 0:3] - x_ref[:, 0:3], axis=1)
    rmse_pos = float(np.sqrt(np.mean(pos_diffs ** 2)))

    att_diffs_deg = np.array([
        np.rad2deg(quat_angle_error(q, q_r))
        for q, q_r in zip(res.x[:, 6:10], x_ref[:, 6:10])
    ])
    rmse_att_deg = float(np.sqrt(np.mean(att_diffs_deg ** 2)))

    r_f, _, q_f, _ = unpack_state(res.x[-1])
    final_pos_err = float(np.linalg.norm(r_f - scenario.r_des)) if scenario.r_des is not None else float("nan")
    q_des_final = scenario.q_des
    if q_des_final is None and scenario.attitude_reference is not None:
        q_des_final = scenario.attitude_reference(float(res.t[-1]))
    final_att_err_deg = (
        float(np.rad2deg(quat_angle_error(q_f, q_des_final)))
        if q_des_final is not None
        else float("nan")
    )

    energies = np.array([scenario.model.total_energy(x) for x in res.x])
    energy_drift_j = float(np.max(np.abs(energies - energies[0])))

    sat_force_frac = float(np.mean(np.any(np.abs(res.force_cmd) > np.abs(res.force_act) + 1e-12, axis=1)))
    sat_torque_frac = float(np.mean(np.any(np.abs(res.torque_cmd) > np.abs(res.torque_act) + 1e-12, axis=1)))

    kpis: dict[str, float | bool] = {
        "rmse_pos_m": rmse_pos,
        "rmse_att_deg": rmse_att_deg,
        "final_pos_err_m": final_pos_err,
        "final_att_err_deg": final_att_err_deg,
        "energy_drift_j": energy_drift_j,
        "sat_force_frac": sat_force_frac,
        "sat_torque_frac": sat_torque_frac,
    }
    if scenario.extra_kpis is not None:
        kpis.update(scenario.extra_kpis(res))
    kpis["passed"] = scenario.pass_check(res, kpis)
    return kpis


def run_sweep(
    scenario_name: str = "hover_slew",
    t_end: float | None = None,
    dt_ctrl: float | None = None,
    sweep_id: str | None = None,
) -> None:
    scenario = get_scenario(scenario_name)
    t_final = scenario.t_end if t_end is None else t_end
    dt = scenario.dt_ctrl if dt_ctrl is None else dt_ctrl

    sweep_tag = sweep_id or datetime.now(timezone.utc).strftime(f"{scenario.name}_%Y%m%d_%H%M%S")
    data_dir = get_data_dir()

    print(f"Scenario: {scenario.name} — {scenario.description}")

    # 1. Generate or reuse scenario-specific golden baseline
    baseline_id = f"{scenario.name}_baseline_dt{int(round(dt * 1000))}ms"
    baseline_rel = f"baselines/{baseline_id}.zarr"
    if (data_dir / baseline_rel).exists():
        print(f"Reusing existing golden baseline: {baseline_rel}")
        x_ref = load_run(baseline_rel, data_dir=data_dir)["raw"]["x"]
    else:
        print(f"Generating golden baseline ({baseline_id}) with DOP853 (rtol=1e-11, atol=1e-13)...")
        ref_res = run_hybrid_sim(
            scenario.model,
            scenario.actuators,
            scenario.controller,
            scenario.x0,
            t_end=t_final,
            dt_ctrl=dt,
            method="DOP853",
            rtol=1e-11,
            atol=1e-13,
        )
        x_ref = ref_res.x
        ref_kpis = compute_kpis(scenario, ref_res, x_ref)
        save_run(
            ref_res,
            run_id=baseline_id,
            category="baselines",
            scenario=scenario.name,
            sweep_id=sweep_tag,
            inputs=scenario.inputs,
            kpis=ref_kpis,
            extra_meta={"description": scenario.description, "t_end": t_final},
            data_dir=data_dir,
        )
        print(f"Saved baseline ({ref_res.wall_time_ms:.1f} ms, nfev={ref_res.nfev_total})")

    # 2. Sweep solvers x tolerances
    print(f"\nRunning solver sweep '{sweep_tag}' (t_end={t_final} s, dt_ctrl={dt} s)...")
    header = (
        f"{'Solver':<7} | {'rtol':>6} | {'Time(ms)':>8} | {'nfev':>7} | {'njev':>5} | "
        f"{'Steps':>6} | {'RMSE pos(m)':>11} | {'RMSE att(°)':>11} | {'OK':>3}"
    )
    print(header)
    print("-" * len(header))

    for solver in SOLVERS:
        for rtol, atol in TOLERANCES:
            run_id = f"{scenario.name}_{sweep_tag}_{solver}_rtol{rtol:.0e}"
            res = run_hybrid_sim(
                scenario.model,
                scenario.actuators,
                scenario.controller,
                scenario.x0,
                t_end=t_final,
                dt_ctrl=dt,
                method=solver,
                rtol=rtol,
                atol=atol,
            )
            kpis = compute_kpis(scenario, res, x_ref)
            save_run(
                res,
                run_id=run_id,
                category="runs",
                scenario=scenario.name,
                sweep_id=sweep_tag,
                inputs=scenario.inputs,
                kpis=kpis,
                extra_meta={
                    "description": scenario.description,
                    "t_end": t_final,
                    "baseline_id": baseline_id,
                },
                data_dir=data_dir,
            )
            ok_str = "yes" if kpis["passed"] else "NO"
            print(
                f"{solver:<7} | {rtol:>6.0e} | {res.wall_time_ms:>8.1f} | "
                f"{res.nfev_total:>7d} | {res.njev_total:>5d} | {res.n_ode_steps_total:>6d} | "
                f"{kpis['rmse_pos_m']:>11.2e} | {kpis['rmse_att_deg']:>11.2e} | {ok_str:>3}"
            )

    catalog = load_catalog(data_dir=data_dir)
    print(f"\nArchive ready at {data_dir} ({len(catalog)} total indexed runs in catalog.parquet)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 6-DOF solver/tolerance sweep for a registered scenario.")
    parser.add_argument("--scenario", type=str, default="hover_slew", help="Registered scenario name.")
    parser.add_argument("--list-scenarios", action="store_true", help="List available scenarios and exit.")
    parser.add_argument("--t-end", type=float, default=None, help="Override simulation duration (s).")
    parser.add_argument("--dt-ctrl", type=float, default=None, help="Override control period (s).")
    parser.add_argument("--sweep-id", type=str, default=None, help="Optional sweep identifier.")
    args = parser.parse_args()

    if args.list_scenarios:
        for name in list_scenarios():
            sc = get_scenario(name)
            print(f"  {sc.name:<20} | t_end={sc.t_end:4.1f} s | {sc.description}")
    else:
        run_sweep(
            scenario_name=args.scenario,
            t_end=args.t_end,
            dt_ctrl=args.dt_ctrl,
            sweep_id=args.sweep_id,
        )
