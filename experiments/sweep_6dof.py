"""6-DOF solver & tolerance DoE sweep with golden baseline storage.

Generates an immutable tight-tolerance baseline in baselines/, then sweeps
SciPy ODE solvers across tolerances on the closed-loop 6-DOF maneuver,
saving every run to $SIM_DATA_DIR (default ./sim_archive) and indexing KPIs
in catalog.parquet.

Run from the repository root:
    .venv/bin/python -m experiments.sweep_6dof
"""

import argparse
from datetime import datetime, timezone

import numpy as np

from control.controllers import SixDOFPDController
from models.actuators import FullyActuatedInstantaneous
from models.quaternions import quat_angle_error, quat_from_axis_angle
from models.rigid_body_6dof import RigidBody6DOF, pack_state, unpack_state
from sim.runner import SimResult, run_hybrid_sim
from sim.storage import get_data_dir, load_catalog, load_run, save_run


SOLVERS = ["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"]
TOLERANCES = [
    (1e-3, 1e-6),
    (1e-5, 1e-8),
    (1e-7, 1e-10),
]


def build_scenario():
    """Return consistent 6-DOF vehicle, actuators, controller, and initial state."""
    model = RigidBody6DOF(mass=10.0, inertia=[1.5, 2.0, 2.5], gravity=[0.0, 0.0, -9.81])
    actuators = FullyActuatedInstantaneous(max_force=150.0, max_torque=15.0)

    r_des = np.array([5.0, -3.0, 10.0])
    q_des = quat_from_axis_angle([0.0, 0.0, 1.0], np.deg2rad(45.0))
    controller = SixDOFPDController(
        model,
        r_des=r_des,
        q_des=q_des,
        kp_pos=2.0,
        kd_pos=3.0,
        kp_att=10.0,
        kd_att=6.0,
    )
    x0 = pack_state(
        r=[0.0, 0.0, 0.0],
        v=[0.5, -1.0, 0.0],
        q=quat_from_axis_angle([1.0, 0.5, -0.2], np.deg2rad(110.0)),
        omega=[0.8, -0.6, 0.4],
    )
    inputs = {
        "x0": x0,
        "r_des": r_des,
        "q_des": q_des,
        "mass": model.mass,
        "inertia": model.inertia,
        "gravity": model.gravity,
        "max_force": 150.0,
        "max_torque": 15.0,
    }
    return model, actuators, controller, x0, r_des, q_des, inputs


def compute_kpis(
    res: SimResult,
    x_ref: np.ndarray,
    r_des: np.ndarray,
    q_des: np.ndarray,
) -> dict[str, float | bool]:
    """Compute trajectory accuracy vs. baseline and setpoint tracking KPIs."""
    pos_diffs = np.linalg.norm(res.x[:, 0:3] - x_ref[:, 0:3], axis=1)
    rmse_pos = float(np.sqrt(np.mean(pos_diffs ** 2)))

    att_diffs_deg = np.array([
        np.rad2deg(quat_angle_error(q, q_r))
        for q, q_r in zip(res.x[:, 6:10], x_ref[:, 6:10])
    ])
    rmse_att_deg = float(np.sqrt(np.mean(att_diffs_deg ** 2)))

    r_f, _, q_f, _ = unpack_state(res.x[-1])
    final_pos_err = float(np.linalg.norm(r_f - r_des))
    final_att_err_deg = float(np.rad2deg(quat_angle_error(q_f, q_des)))

    sat_force_frac = float(np.mean(np.any(np.abs(res.force_cmd) > np.abs(res.force_act) + 1e-12, axis=1)))
    sat_torque_frac = float(np.mean(np.any(np.abs(res.torque_cmd) > np.abs(res.torque_act) + 1e-12, axis=1)))

    return {
        "rmse_pos_m": rmse_pos,
        "rmse_att_deg": rmse_att_deg,
        "final_pos_err_m": final_pos_err,
        "final_att_err_deg": final_att_err_deg,
        "sat_force_frac": sat_force_frac,
        "sat_torque_frac": sat_torque_frac,
        "passed": bool(final_pos_err < 0.05 and final_att_err_deg < 1.0),
    }


def run_sweep(t_end: float = 10.0, dt_ctrl: float = 0.02, sweep_id: str | None = None) -> None:
    model, actuators, controller, x0, r_des, q_des, inputs = build_scenario()
    sweep_tag = sweep_id or datetime.now(timezone.utc).strftime("sweep_%Y%m%d_%H%M%S")
    data_dir = get_data_dir()

    # 1. Generate or reuse golden baseline
    baseline_id = f"six_dof_baseline_dt{int(round(dt_ctrl * 1000))}ms"
    baseline_rel = f"baselines/{baseline_id}.zarr"
    if (data_dir / baseline_rel).exists():
        print(f"Reusing existing golden baseline: {baseline_rel}")
        x_ref = load_run(baseline_rel, data_dir=data_dir)["raw"]["x"]
    else:
        print(f"Generating golden baseline ({baseline_id}) with DOP853 (rtol=1e-11, atol=1e-13)...")
        ref_res = run_hybrid_sim(
            model, actuators, controller, x0,
            t_end=t_end, dt_ctrl=dt_ctrl, method="DOP853", rtol=1e-11, atol=1e-13,
        )
        x_ref = ref_res.x
        ref_kpis = compute_kpis(ref_res, x_ref, r_des, q_des)
        save_run(
            ref_res,
            run_id=baseline_id,
            category="baselines",
            sweep_id=sweep_tag,
            inputs=inputs,
            kpis=ref_kpis,
            extra_meta={"scenario": "6dof_pd_maneuver", "t_end": t_end},
            data_dir=data_dir,
        )
        print(f"Saved baseline ({ref_res.wall_time_ms:.1f} ms, nfev={ref_res.nfev_total})")

    # 2. Sweep solvers x tolerances
    print(f"\nRunning solver sweep '{sweep_tag}' (t_end={t_end} s, dt_ctrl={dt_ctrl} s)...")
    header = (
        f"{'Solver':<7} | {'rtol':>6} | {'Time(ms)':>8} | {'nfev':>7} | {'njev':>5} | "
        f"{'Steps':>6} | {'RMSE pos(m)':>11} | {'RMSE att(°)':>11} | {'OK':>3}"
    )
    print(header)
    print("-" * len(header))

    for solver in SOLVERS:
        for rtol, atol in TOLERANCES:
            run_id = f"{sweep_tag}_{solver}_rtol{rtol:.0e}"
            res = run_hybrid_sim(
                model, actuators, controller, x0,
                t_end=t_end, dt_ctrl=dt_ctrl, method=solver, rtol=rtol, atol=atol,
            )
            kpis = compute_kpis(res, x_ref, r_des, q_des)
            save_run(
                res,
                run_id=run_id,
                category="runs",
                sweep_id=sweep_tag,
                inputs=inputs,
                kpis=kpis,
                extra_meta={
                    "scenario": "6dof_pd_maneuver",
                    "t_end": t_end,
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
    parser = argparse.ArgumentParser(description="Run 6-DOF solver/tolerance sweep and archive results.")
    parser.add_argument("--t-end", type=float, default=10.0, help="Simulation duration in seconds.")
    parser.add_argument("--dt-ctrl", type=float, default=0.02, help="Control loop period in seconds.")
    parser.add_argument("--sweep-id", type=str, default=None, help="Optional sweep identifier.")
    args = parser.parse_args()

    run_sweep(t_end=args.t_end, dt_ctrl=args.dt_ctrl, sweep_id=args.sweep_id)
