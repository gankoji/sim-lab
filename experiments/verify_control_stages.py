"""Compare the three staged attitude controllers on optical pointing hardware.

Stages:
  1) EulerPIDController: per-axis SISO PID loops on ZYX Euler errors.
  2) ModelReferenceController: rest-to-rest bang-bang quaternion reference model
     with plant feedback around model outputs (uses a two-command rest-to-rest
     profile: acquire target, then roll about the boresight).
  3) GeometricLQRController: constant-gain geometric LQR on SO(3) error state
     with reference-rate and gyroscopic terms in the linearization.

Run from repository root:
    .venv/bin/python -m experiments.verify_control_stages
"""

import numpy as np

from control.attitude_references import (
    CircularScanReference,
    evaluate_optical_scan_kpis,
    evaluate_performance_kpis,
)
from control.controllers import (
    EulerPIDController,
    GeometricLQRController,
)
from models.optical_sensor import off_axis_angle, target_direction_body
from models.quaternions import (
    quat_angle_error,
    quat_from_axis_angle,
    quat_multiply,
    quat_to_euler_zyx,
)
from sim.runner import run_hybrid_sim
from sim.scenarios import get_scenario


def build_common():
    scenario = get_scenario("camera_star_scan")
    p = scenario.inputs
    reference = CircularScanReference(
        target_direction_inertial=p["target_direction_inertial"],
        scan_half_angle_deg=p["scan_half_angle_deg"],
        scan_period_s=p["scan_period_s"],
        t_point_s=p["t_point_s"],
        t_ramp_s=p["t_ramp_s"],
        roll_reference_inertial=[1.0, 0.0, 0.0],
    )
    return scenario, reference


def summarize_scan(name: str, res, reference: CircularScanReference) -> dict[str, float]:
    k = evaluate_optical_scan_kpis(res.t, res.x, reference)
    k.update(evaluate_performance_kpis(res.t, res.x, res.torque_act, reference))
    k["final_att_err_deg"] = float(
        np.rad2deg(quat_angle_error(res.x[-1, 6:10], reference.sample(float(res.t[-1])).q))
    )
    k["sat_torque_frac"] = float(
        np.mean(np.any(np.abs(res.torque_cmd) > np.abs(res.torque_act) + 1e-12, axis=1))
    )
    print(f"\n[{name}] t_end={res.t[-1]:.1f}s nfev={res.nfev_total} steps={res.n_ode_steps_total}")
    for key in [
        "acq_err_at_t_point_deg",
        "scan_att_err_rms_deg",
        "scan_att_err_max_deg",
        "scan_radius_err_rms_deg",
        "scan_azimuth_err_rms_deg",
        "final_att_err_deg",
        "att_error_linf_deg",
        "att_error_l1_deg_s",
        "att_error_l2_deg_sqrt_s",
        "control_energy_l2_n2m2s",
        "control_effort_l2_nm_sqrt_s",
        "control_effort_l1_nms",
        "peak_torque_nm",
        "sat_torque_frac",
    ]:
        print(f"  {key:<28} = {k[key]:.6g}")
    return k


def run_stage1_classic(scenario, reference):
    controller = EulerPIDController(reference)
    res = run_hybrid_sim(
        scenario.model,
        scenario.actuators,
        controller,
        scenario.x0,
        t_end=scenario.t_end,
        dt_ctrl=scenario.dt_ctrl,
    )
    return summarize_scan("Stage 1 Euler PID", res, reference)


def run_stage2_mrc(scenario, reference):
    mrc_scenario = get_scenario("camera_star_scan_mrc")
    res = run_hybrid_sim(
        mrc_scenario.model,
        mrc_scenario.actuators,
        mrc_scenario.controller,
        mrc_scenario.x0,
        t_end=mrc_scenario.t_end,
        dt_ctrl=mrc_scenario.dt_ctrl,
    )
    return summarize_scan("Stage 2 Model-Reference Continuous Scan", res, reference)


def run_stage3_lqr(scenario, reference):
    design_omega = reference.sample(reference.t_scan_start_s + 0.125 * reference.scan_period_s).omega
    controller = GeometricLQRController(
        scenario.model,
        reference,
        q_diag=[5.0, 5.0, 5.0, 0.6, 0.6, 0.6],
        r_diag=[1.0, 1.0, 1.0],
        design_omega_rad_s=design_omega,
    )
    print(f"\n[Stage 3 LQR] design_omega={design_omega}, K=\n{controller.K}")
    res = run_hybrid_sim(
        scenario.model,
        scenario.actuators,
        controller,
        scenario.x0,
        t_end=scenario.t_end,
        dt_ctrl=scenario.dt_ctrl,
    )
    return summarize_scan("Stage 3 Geometric LQR", res, reference)


if __name__ == "__main__":
    scenario, reference = build_common()
    print("Initial Euler expectation:", np.rad2deg(quat_to_euler_zyx(reference.sample(0.0).q)))
    run_stage1_classic(scenario, reference)
    run_stage2_mrc(scenario, reference)
    run_stage3_lqr(scenario, reference)
