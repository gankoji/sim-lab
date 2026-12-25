"""Verification and demo for the torque-only optical pointing/scan scenario.

Run from the repository root:
    .venv/bin/python -m experiments.verify_optical_pointing
    .venv/bin/python -m experiments.verify_optical_pointing --plot
"""

import argparse

import numpy as np

from control.attitude_references import CircularScanReference
from models.optical_sensor import (
    off_axis_angle,
    pinhole_normalized,
    sensor_azimuth,
    target_direction_body,
)
from models.quaternions import quat_angle_error, quat_to_rotmat
from sim.runner import run_hybrid_sim
from sim.scenarios import get_scenario


def _reference_from_scenario(scenario) -> CircularScanReference:
    p = scenario.inputs
    return CircularScanReference(
        target_direction_inertial=p["target_direction_inertial"],
        scan_half_angle_deg=p["scan_half_angle_deg"],
        scan_period_s=p["scan_period_s"],
        t_point_s=p["t_point_s"],
        t_ramp_s=p["t_ramp_s"],
        roll_reference_inertial=[1.0, 0.0, 0.0],
    )


def check_reference_kinematics(reference: CircularScanReference) -> None:
    """Verify reference attitude maps the inertial target onto the expected sensor circle."""
    test_times = [0.0, reference.t_point_s - 0.5, reference.t_point_s + 0.5 * reference.t_ramp_s, reference.t_point_s + reference.t_ramp_s + 3.0]
    max_target_err = 0.0
    max_omega_err = 0.0
    max_omega_dot_err = 0.0
    h = 1e-5

    for t in test_times:
        sample = reference.sample(t)
        R = quat_to_rotmat(sample.q)
        target = reference.target_direction_inertial
        s_B = target_direction_body(sample.q, target)

        expected_s_B = np.array([
            np.sin(sample.cone_half_angle) * np.cos(sample.scan_phase),
            np.sin(sample.cone_half_angle) * np.sin(sample.scan_phase),
            np.cos(sample.cone_half_angle),
        ])
        max_target_err = max(max_target_err, float(np.linalg.norm(s_B - expected_s_B)))

        R_p = quat_to_rotmat(reference.sample(t + h).q)
        R_m = quat_to_rotmat(reference.sample(t - h).q)
        W = R.T @ ((R_p - R_m) / (2.0 * h))
        omega_num = np.array([W[2, 1], W[0, 2], W[1, 0]])
        max_omega_err = max(max_omega_err, float(np.linalg.norm(omega_num - sample.omega)))

        omega_dot_num = (
            reference.sample(t + h).omega - reference.sample(t - h).omega
        ) / (2.0 * h)
        max_omega_dot_err = max(
            max_omega_dot_err,
            float(np.linalg.norm(omega_dot_num - sample.omega_dot)),
        )

    # Verify fixed pointing before the ramp and constant scan radius/rate afterward.
    pointing_sample = reference.sample(0.0)
    s_B_pointing = target_direction_body(
        pointing_sample.q, reference.target_direction_inertial
    )
    assert np.linalg.norm(s_B_pointing - np.array([0.0, 0.0, 1.0])) < 1e-12

    t_a = reference.t_scan_start_s + 2.0
    t_b = t_a + 0.25 * reference.scan_period_s
    sample_a = reference.sample(t_a)
    sample_b = reference.sample(t_b)
    beta_a = off_axis_angle(target_direction_body(sample_a.q, reference.target_direction_inertial))
    beta_b = off_axis_angle(target_direction_body(sample_b.q, reference.target_direction_inertial))
    psi_a = sensor_azimuth(target_direction_body(sample_a.q, reference.target_direction_inertial))
    psi_b = sensor_azimuth(target_direction_body(sample_b.q, reference.target_direction_inertial))
    dpsi = (psi_b - psi_a + np.pi) % (2.0 * np.pi) - np.pi
    rate_num = dpsi / (t_b - t_a)

    assert max_target_err < 1e-12
    assert max_omega_err < 1e-7
    assert max_omega_dot_err < 1e-6
    assert abs(beta_a - reference.scan_half_angle_rad) < 1e-12
    assert abs(beta_b - reference.scan_half_angle_rad) < 1e-12
    assert abs(rate_num - reference.scan_rate_rad_s) < 1e-9

    print(
        f"[PASS] Reference geometry | target_err={max_target_err:.1e}, "
        f"omega_err={max_omega_err:.1e} rad/s, omega_dot_err={max_omega_dot_err:.1e} rad/s²"
    )


def run_scenario(reference: CircularScanReference, plot: bool = False) -> None:
    scenario = get_scenario("camera_star_scan")
    res = run_hybrid_sim(
        scenario.model,
        scenario.actuators,
        scenario.controller,
        scenario.x0,
        t_end=scenario.t_end,
        dt_ctrl=scenario.dt_ctrl,
    )

    kpis = scenario.extra_kpis(res)
    kpis["final_att_err_deg"] = float(
        np.rad2deg(quat_angle_error(res.x[-1, 6:10], reference.sample(float(res.t[-1])).q))
    )
    passed = scenario.pass_check(res, kpis)

    print("\nScenario: camera_star_scan")
    print(f"  duration={scenario.t_end:.1f} s, dt_ctrl={scenario.dt_ctrl:.3f} s, "
          f"nfev={res.nfev_total}, steps={res.n_ode_steps_total}")
    print(f"  {'acq error at t_point':<28} = {kpis['acq_err_at_t_point_deg']:.4f} deg")
    print(f"  {'steady-scan attitude RMS':<28} = {kpis['scan_att_err_rms_deg']:.4f} deg")
    print(f"  {'steady-scan attitude max':<28} = {kpis['scan_att_err_max_deg']:.4f} deg")
    print(f"  {'scan circle radius RMS':<28} = {kpis['scan_radius_err_rms_deg']:.4f} deg")
    print(f"  {'scan azimuth phase RMS':<28} = {kpis['scan_azimuth_err_rms_deg']:.4f} deg")
    print(f"  {'final attitude error':<28} = {kpis['final_att_err_deg']:.4f} deg")
    print(f"  {'max force command':<28} = {kpis['force_cmd_max_n']:.2e} N")
    print(f"  pass criteria                = {'PASS' if passed else 'FAIL'}")

    assert passed, f"Scenario failed pass criteria: {kpis}"

    # Print a compact sensor-frame view at representative times.
    print("\nSensor-frame target motion (ideal steady radius tan(5°) = "
          f"{np.tan(reference.scan_half_angle_rad):.6f}):")
    print(f"  {'t(s)':>7} | {'off-axis(deg)':>13} | {'azimuth(deg)':>12} | {'x/z':>9} | {'y/z':>9}")
    for t in [0.0, 5.0, 10.0, 12.5, 15.0, 20.0, 30.0, 40.0, 50.0]:
        idx = int(np.argmin(np.abs(res.t - t)))
        q = res.x[idx, 6:10]
        s_B = target_direction_body(q, reference.target_direction_inertial)
        uv = pinhole_normalized(s_B)
        print(
            f"  {res.t[idx]:7.2f} | {np.rad2deg(off_axis_angle(s_B)):13.4f} | "
            f"{np.rad2deg(sensor_azimuth(s_B)):12.3f} | {uv[0]:+9.5f} | {uv[1]:+9.5f}"
        )

    if plot:
        import matplotlib.pyplot as plt

        t = res.t
        uv_hist = np.array([
            pinhole_normalized(target_direction_body(q, reference.target_direction_inertial))
            for q in res.x[:, 6:10]
        ])
        beta_deg = np.array([
            np.rad2deg(off_axis_angle(target_direction_body(q, reference.target_direction_inertial)))
            for q in res.x[:, 6:10]
        ])
        scan_mask = t >= reference.t_scan_start_s
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].plot(uv_hist[:, 0], uv_hist[:, 1], lw=1.2)
        axes[0].scatter(uv_hist[scan_mask, 0][::10], uv_hist[scan_mask, 1][::10], s=8)
        axes[0].set_aspect("equal")
        axes[0].set_title("Target path in sensor plane (normalized x/z, y/z)")
        axes[0].set_xlabel("x/z")
        axes[0].set_ylabel("y/z")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(t, beta_deg)
        axes[1].axhline(reference.scan_half_angle_deg, ls="--", lw=1)
        axes[1].axvline(reference.t_point_s, ls=":", lw=1)
        axes[1].set_title("Target off-axis angle (deg)")
        axes[1].set_xlabel("Time (s)")
        axes[1].grid(True, alpha=0.3)

        axes[2].step(res.t[:-1], res.torque_act[:, 2], where="post", label="tau_z")
        axes[2].step(res.t[:-1], res.torque_act[:, 0], where="post", label="tau_x")
        axes[2].step(res.t[:-1], res.torque_act[:, 1], where="post", label="tau_y")
        axes[2].set_title("Body torque (N·m, ZOH)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("optical_pointing_scan.png", dpi=150)
        print("\nSaved plot to optical_pointing_scan.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify optical pointing and circular scan scenario.")
    parser.add_argument("--plot", action="store_true", help="Save sensor scan trajectory plot.")
    args = parser.parse_args()

    scenario = get_scenario("camera_star_scan")
    reference = _reference_from_scenario(scenario)
    check_reference_kinematics(reference)
    run_scenario(reference, plot=args.plot)
