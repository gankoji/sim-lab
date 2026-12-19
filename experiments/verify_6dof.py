"""End-to-end physics and control verification for the 6-DOF space vehicle.

Run from the repository root:
    .venv/bin/python -m experiments.verify_6dof
    .venv/bin/python -m experiments.verify_6dof --plot
"""

import argparse
import numpy as np
from scipy.integrate import solve_ivp

from control.controllers import ConstantWrenchController, SixDOFPDController, zero_controller
from models.actuators import FullyActuatedInstantaneous
from models.quaternions import (
    quat_angle_error,
    quat_conjugate,
    quat_from_axis_angle,
    quat_multiply,
    quat_to_euler_zyx,
    quat_to_rotmat,
)
from models.rigid_body_6dof import RigidBody6DOF, pack_state, unpack_state
from sim.runner import SimResult, run_hybrid_sim


def check_quaternions() -> None:
    """Verify unit-quaternion rotation properties and 90-deg basis rotation."""
    q = quat_from_axis_angle([0.0, 0.0, 1.0], np.pi / 2.0)  # +90 deg about +Z
    R = quat_to_rotmat(q)

    ortho_err = np.max(np.abs(R.T @ R - np.eye(3)))
    det_err = abs(np.linalg.det(R) - 1.0)
    # Body +X rotated +90 deg about +Z should point along inertial +Y
    rot_err = np.linalg.norm(R @ np.array([1.0, 0.0, 0.0]) - np.array([0.0, 1.0, 0.0]))
    inv_err = np.linalg.norm(quat_multiply(q, quat_conjugate(q)) - np.array([1.0, 0.0, 0.0, 0.0]))

    assert ortho_err < 1e-14 and det_err < 1e-14 and rot_err < 1e-14 and inv_err < 1e-14
    print(f"[PASS] 1. Quaternions       | ortho={ortho_err:.1e}, rot90={rot_err:.1e}")


def check_free_fall() -> None:
    """Verify unforced translation matches analytical parabola r0 + v0*t + 0.5*g*t^2."""
    model = RigidBody6DOF(mass=12.0, inertia=[1.0, 2.0, 3.0], gravity=[0.0, 0.0, -9.81])
    actuators = FullyActuatedInstantaneous()

    r0 = np.array([1.0, -2.0, 50.0])
    v0 = np.array([3.0, 4.0, 10.0])
    q0 = quat_from_axis_angle([1.0, 1.0, 0.0], 0.7)
    w0 = np.array([0.0, 0.0, 0.0])
    x0 = pack_state(r0, v0, q0, w0)

    res = run_hybrid_sim(model, actuators, zero_controller, x0, t_end=3.0, dt_ctrl=0.05)

    t = res.t[:, None]
    r_exact = r0 + v0 * t + 0.5 * model.gravity * (t ** 2)
    v_exact = v0 + model.gravity * t

    pos_err = float(np.max(np.linalg.norm(res.x[:, 0:3] - r_exact, axis=1)))
    vel_err = float(np.max(np.linalg.norm(res.x[:, 3:6] - v_exact, axis=1)))
    e_vals = np.array([model.total_energy(x) for x in res.x])
    e_drift = float(np.max(np.abs(e_vals - e_vals[0])))

    assert pos_err < 1e-8 and vel_err < 1e-8 and e_drift < 1e-6
    print(f"[PASS] 2. Free-fall         | max_pos_err={pos_err:.2e} m, energy_drift={e_drift:.2e} J")


def check_torque_free_tumble() -> None:
    """Verify energy & angular momentum conservation + Dzhanibekov intermediate-axis flip."""
    # Distinct principal inertias: J1 < J2 < J3 -> axis 2 (Y) is the unstable intermediate axis
    model = RigidBody6DOF(mass=5.0, inertia=[1.0, 2.0, 3.0], gravity=[0.0, 0.0, 0.0])
    actuators = FullyActuatedInstantaneous()

    x0 = pack_state(
        r=[0.0, 0.0, 0.0],
        v=[0.0, 0.0, 0.0],
        q=[1.0, 0.0, 0.0, 0.0],
        omega=[0.05, 4.0, 0.0],  # Primarily spinning about intermediate Y axis + small perturbation
    )

    res = run_hybrid_sim(
        model, actuators, zero_controller, x0,
        t_end=15.0, dt_ctrl=0.02, rtol=1e-9, atol=1e-11,
    )

    ke_vals = np.array([model.rotational_ke(x) for x in res.x])
    L_vals = np.array([model.angular_momentum_inertial(x) for x in res.x])

    ke_drift = float(np.max(np.abs(ke_vals - ke_vals[0])))
    L_drift = float(np.max(np.linalg.norm(L_vals - L_vals[0], axis=1)))
    wy_min = float(np.min(res.x[:, 11]))
    flipped = wy_min < -3.0  # Intermediate-axis spin reverses sign!

    assert ke_drift < 1e-6 and L_drift < 1e-6 and flipped
    print(
        f"[PASS] 3. Torque-free tumble| dT={ke_drift:.2e} J, dL={L_drift:.2e} N·m·s, "
        f"min(wy)={wy_min:+.2f} rad/s (flip confirmed)"
    )


def check_hybrid_vs_continuous() -> None:
    """Verify fixed-rate ZOH loop matches a single continuous solve_ivp for constant wrench."""
    model = RigidBody6DOF(mass=8.0, inertia=[1.2, 1.8, 2.4], gravity=[0.0, 0.0, -9.81])
    actuators = FullyActuatedInstantaneous()

    f_const = np.array([4.0, -2.0, 90.0])
    tau_const = np.array([0.3, -0.5, 0.2])
    ctrl = ConstantWrenchController(f_const, tau_const)
    x0 = pack_state([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.1, -0.2, 0.3])

    t_end = 4.0
    res = run_hybrid_sim(model, actuators, ctrl, x0, t_end=t_end, dt_ctrl=0.02, rtol=1e-9, atol=1e-11)
    sol = solve_ivp(
        lambda t, y: model.rhs(t, y, f_const, tau_const),
        (0.0, t_end),
        x0,
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
    )

    x_cont_end = sol.y[:, -1]
    pos_diff = float(np.linalg.norm(res.x[-1, 0:3] - x_cont_end[0:3]))
    ang_diff = quat_angle_error(res.x[-1, 6:10], x_cont_end[6:10])
    max_q_err = float(np.max(res.quat_norm_err))

    assert pos_diff < 1e-6 and ang_diff < 1e-6
    print(
        f"[PASS] 4. Hybrid vs single  | pos_diff={pos_diff:.2e} m, ang_diff={ang_diff:.2e} rad, "
        f"max|‖q‖-1|={max_q_err:.2e}"
    )


def check_closed_loop_6dof() -> SimResult:
    """Verify 6-DOF PD control with gravity feedforward, saturation, and rate sensitivity."""
    model = RigidBody6DOF(mass=10.0, inertia=[1.5, 2.0, 2.5], gravity=[0.0, 0.0, -9.81])
    actuators = FullyActuatedInstantaneous(max_force=150.0, max_torque=15.0)

    r_des = np.array([5.0, -3.0, 10.0])
    q_des = quat_from_axis_angle([0.0, 0.0, 1.0], np.deg2rad(45.0))
    ctrl = SixDOFPDController(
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

    res_50hz = run_hybrid_sim(model, actuators, ctrl, x0, t_end=10.0, dt_ctrl=0.02)
    r_f, v_f, q_f, w_f = unpack_state(res_50hz.x[-1])

    pos_err = float(np.linalg.norm(r_f - r_des))
    vel_err = float(np.linalg.norm(v_f))
    att_err_deg = float(np.rad2deg(quat_angle_error(q_f, q_des)))
    w_err = float(np.linalg.norm(w_f))

    assert pos_err < 1e-2 and vel_err < 1e-2 and att_err_deg < 0.5 and w_err < 1e-2
    print(
        f"[PASS] 5. 6-DOF PD (50 Hz)  | pos_err={pos_err:.2e} m, att_err={att_err_deg:.3f} deg, "
        f"nfev={res_50hz.nfev_total}"
    )

    # Demonstrate discrete control-rate sensitivity
    print("\nControl-rate sensitivity (same gains, t_end=10 s):")
    print(f"  {'Rate':>8} | {'dt (s)':>7} | {'Final pos err (m)':>17} | {'Final att err (deg)':>19} | {'nfev':>7}")
    print("  " + "-" * 68)
    for hz in (50.0, 10.0, 5.0):
        res = run_hybrid_sim(model, actuators, ctrl, x0, t_end=10.0, dt_ctrl=1.0 / hz)
        rf, _, qf, _ = unpack_state(res.x[-1])
        pe = float(np.linalg.norm(rf - r_des))
        ae = float(np.rad2deg(quat_angle_error(qf, q_des)))
        print(f"  {hz:6.0f} Hz | {1.0/hz:7.3f} | {pe:17.4e} | {ae:19.4f} | {res.nfev_total:7d}")

    return res_50hz


def plot_closed_loop(res: SimResult) -> None:
    """Optional visual inspection of the 50 Hz closed-loop 6-DOF maneuver."""
    import matplotlib.pyplot as plt

    eulers_deg = np.rad2deg(np.array([quat_to_euler_zyx(q) for q in res.x[:, 6:10]]))
    t = res.t
    t_u = res.t[:-1]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle("6-DOF Closed-Loop Maneuver (50 Hz ZOH Control + Variable-Step RK45)")

    axes[0, 0].plot(t, res.x[:, 0], label="x")
    axes[0, 0].plot(t, res.x[:, 1], label="y")
    axes[0, 0].plot(t, res.x[:, 2], label="z")
    axes[0, 0].set_title("Inertial Position (m)")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(t, eulers_deg[:, 0], label="roll")
    axes[0, 1].plot(t, eulers_deg[:, 1], label="pitch")
    axes[0, 1].plot(t, eulers_deg[:, 2], label="yaw")
    axes[0, 1].set_title("Attitude Euler ZYX (deg)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].step(t_u, res.force_act[:, 0], where="post", label="Fx")
    axes[1, 0].step(t_u, res.force_act[:, 1], where="post", label="Fy")
    axes[1, 0].step(t_u, res.force_act[:, 2], where="post", label="Fz")
    axes[1, 0].set_title("Body Thruster Force (N)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].step(t_u, res.torque_act[:, 0], where="post", label="tau_x")
    axes[1, 1].step(t_u, res.torque_act[:, 1], where="post", label="tau_y")
    axes[1, 1].step(t_u, res.torque_act[:, 2], where="post", label="tau_z")
    axes[1, 1].set_title("Body Torque (N·m)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("six_dof_maneuver.png", dpi=150)
    print("\nSaved plot to six_dof_maneuver.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify 6-DOF dynamics, hybrid loop, and PD control.")
    parser.add_argument("--plot", action="store_true", help="Save closed-loop trajectory plot.")
    args = parser.parse_args()

    check_quaternions()
    check_free_fall()
    check_torque_free_tumble()
    check_hybrid_vs_continuous()
    res_50hz = check_closed_loop_6dof()

    if args.plot:
        plot_closed_loop(res_50hz)
