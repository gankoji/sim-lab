"""Swappable 6-DOF simulation scenario registry.

Each scenario packages a self-contained plant, actuator model, controller,
initial condition, timing defaults, serializable inputs, and pass criterion
so sweeps and dashboards can switch scenarios by name.
"""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from control.attitude_references import (
    CircularScanReference,
    MultiStarDitherReference,
    evaluate_multistar_dither_kpis,
    evaluate_optical_scan_kpis,
    evaluate_performance_kpis,
)
from control.orbit_control import (
    OrbitAttitudeController,
    OrbitTrackingForceController,
    SpiralOrbitReference,
    evaluate_orbit_kpis,
)
from control.controllers import (
    AttitudeTrackingPDController,
    ContinuousModelReferenceController,
    EulerPIDController,
    GeometricLQRController,
    SixDOFPDController,
    zero_controller,
)
from models.actuators import FullyActuatedInstantaneous
from models.optical_sensor import BORESIGHT_BODY, off_axis_angle, target_direction_body
from models.orbital_spacecraft import TwoBodySpacecraft
from models.quaternions import quat_angle_error, quat_from_axis_angle, quat_multiply
from models.rigid_body_6dof import RigidBody6DOF, pack_state
from models.rocket import MU_EARTH, R_EARTH
from sim.runner import ControllerFn, SimResult


PassCheckFn = Callable[[SimResult, dict[str, float]], bool]


@dataclass
class Scenario:
    """Self-contained specification for a 6-DOF simulation experiment."""

    name: str
    description: str
    model: RigidBody6DOF
    actuators: FullyActuatedInstantaneous
    controller: ControllerFn
    x0: np.ndarray
    t_end: float
    dt_ctrl: float
    r_des: np.ndarray | None
    q_des: np.ndarray | None
    inputs: dict[str, Any]
    pass_check: PassCheckFn
    attitude_reference: Callable[[float], np.ndarray] | None = None
    extra_kpis: Callable[[SimResult], dict[str, float]] | None = None


def _hover_slew() -> Scenario:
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
    return Scenario(
        name="hover_slew",
        description="6-DOF move to [5, -3, 10] m with 110° initial tilt, initial tumble, and 45° yaw target under constant gravity.",
        model=model,
        actuators=actuators,
        controller=controller,
        x0=x0,
        t_end=10.0,
        dt_ctrl=0.02,
        r_des=r_des,
        q_des=q_des,
        inputs={
            "x0": x0,
            "r_des": r_des,
            "q_des": q_des,
            "mass": model.mass,
            "inertia": model.inertia,
            "gravity": model.gravity,
            "max_force": 150.0,
            "max_torque": 15.0,
        },
        pass_check=lambda res, kpis: bool(
            kpis["final_pos_err_m"] < 0.05 and kpis["final_att_err_deg"] < 1.0
        ),
    )


def _detumble_zero_g() -> Scenario:
    model = RigidBody6DOF(mass=10.0, inertia=[1.5, 2.0, 2.5], gravity=[0.0, 0.0, 0.0])
    actuators = FullyActuatedInstantaneous(max_force=50.0, max_torque=10.0)

    r_des = np.array([0.0, 0.0, 0.0])
    q_des = np.array([1.0, 0.0, 0.0, 0.0])
    controller = SixDOFPDController(
        model,
        r_des=r_des,
        q_des=q_des,
        kp_pos=1.0,
        kd_pos=2.0,
        kp_att=12.0,
        kd_att=7.0,
    )
    x0 = pack_state(
        r=[0.0, 0.0, 0.0],
        v=[0.0, 0.0, 0.0],
        q=quat_from_axis_angle([0.4, -0.7, 0.6], np.deg2rad(150.0)),
        omega=[1.8, -1.4, 2.2],
    )
    return Scenario(
        name="detumble_zero_g",
        description="Zero-g spacecraft detumble from fast 3-axis spin (ω₀=[1.8, -1.4, 2.2] rad/s) and 150° attitude offset.",
        model=model,
        actuators=actuators,
        controller=controller,
        x0=x0,
        t_end=10.0,
        dt_ctrl=0.02,
        r_des=r_des,
        q_des=q_des,
        inputs={
            "x0": x0,
            "r_des": r_des,
            "q_des": q_des,
            "mass": model.mass,
            "inertia": model.inertia,
            "gravity": model.gravity,
            "max_force": 50.0,
            "max_torque": 10.0,
        },
        pass_check=lambda res, kpis: bool(
            kpis["final_att_err_deg"] < 1.0 and float(np.linalg.norm(res.x[-1, 10:13])) < 0.02
        ),
    )


def _dzhanibekov_tumble() -> Scenario:
    model = RigidBody6DOF(mass=5.0, inertia=[1.0, 2.0, 3.0], gravity=[0.0, 0.0, 0.0])
    actuators = FullyActuatedInstantaneous()

    x0 = pack_state(
        r=[0.0, 0.0, 0.0],
        v=[0.0, 0.0, 0.0],
        q=[1.0, 0.0, 0.0, 0.0],
        omega=[0.05, 4.0, 0.0],  # Primarily about unstable intermediate Y axis
    )
    return Scenario(
        name="dzhanibekov_tumble",
        description="Unforced torque-free rigid body spinning near intermediate axis (J=[1,2,3]); tests energy conservation and periodic flip.",
        model=model,
        actuators=actuators,
        controller=zero_controller,
        x0=x0,
        t_end=15.0,
        dt_ctrl=0.02,
        r_des=None,
        q_des=None,
        inputs={
            "x0": x0,
            "mass": model.mass,
            "inertia": model.inertia,
            "gravity": model.gravity,
        },
        pass_check=lambda res, kpis: bool(
            kpis["energy_drift_j"] < 1e-3 and float(np.min(res.x[:, 11])) < -3.0
        ),
    )


def _saturated_recovery() -> Scenario:
    model = RigidBody6DOF(mass=10.0, inertia=[1.5, 2.0, 2.5], gravity=[0.0, 0.0, -9.81])
    # Tight thrust margin (120 N vs. 98.1 N weight) and modest torque cap (3 N·m)
    actuators = FullyActuatedInstantaneous(max_force=120.0, max_torque=3.0)

    r_des = np.array([4.0, -2.0, 8.0])
    q_des = np.array([1.0, 0.0, 0.0, 0.0])
    controller = SixDOFPDController(
        model,
        r_des=r_des,
        q_des=q_des,
        kp_pos=1.5,
        kd_pos=2.8,
        kp_att=8.0,
        kd_att=5.0,
    )
    x0 = pack_state(
        r=[0.0, 0.0, 2.0],
        v=[1.5, -1.0, -3.0],
        q=quat_from_axis_angle([0.8, 0.6, 0.0], np.deg2rad(120.0)),
        omega=[1.0, -0.8, 0.5],
    )
    return Scenario(
        name="saturated_recovery",
        description="Constrained recovery from downward velocity and 120° tilt with tight thrust (120 N) and torque (3 N·m) saturation.",
        model=model,
        actuators=actuators,
        controller=controller,
        x0=x0,
        t_end=16.0,
        dt_ctrl=0.02,
        r_des=r_des,
        q_des=q_des,
        inputs={
            "x0": x0,
            "r_des": r_des,
            "q_des": q_des,
            "mass": model.mass,
            "inertia": model.inertia,
            "gravity": model.gravity,
            "max_force": 120.0,
            "max_torque": 3.0,
        },
        pass_check=lambda res, kpis: bool(
            kpis["final_pos_err_m"] < 0.05 and kpis["final_att_err_deg"] < 1.0
        ),
    )


def _optical_scan_components():
    """Shared torque-only satellite, optical sensor target, scan reference, and IC."""
    model = RigidBody6DOF(mass=12.0, inertia=[0.15, 0.20, 0.25], gravity=[0.0, 0.0, 0.0])
    # Three-axis thrusters are available but never commanded by these controllers.
    actuators = FullyActuatedInstantaneous(max_force=5.0, max_torque=0.08)
    target_dir = np.array([0.35, -0.45, 0.82], dtype=float)
    target_dir = target_dir / np.linalg.norm(target_dir)
    reference = CircularScanReference(
        target_direction_inertial=target_dir,
        scan_half_angle_deg=5.0,
        scan_period_s=20.0,
        t_point_s=10.0,
        t_ramp_s=5.0,
        roll_reference_inertial=[1.0, 0.0, 0.0],
    )
    q_point = reference.sample(0.0).q
    q0 = quat_multiply(
        q_point,
        quat_from_axis_angle(np.array([0.4, -0.7, 0.5]), np.deg2rad(60.0)),
    )
    x0 = pack_state(
        r=[0.0, 0.0, 0.0],
        v=[0.0, 0.0, 0.0],
        q=q0,
        omega=[0.15, -0.12, 0.18],
    )
    return model, actuators, target_dir, reference, x0, q_point


def _optical_common_inputs(model, target_dir, reference, x0) -> dict[str, Any]:
    return {
        "x0": x0,
        "r_des": np.array([0.0, 0.0, 0.0]),
        "target_direction_inertial": target_dir,
        "boresight_axis_body": BORESIGHT_BODY,
        "scan_half_angle_deg": reference.scan_half_angle_deg,
        "scan_half_angle_rad": reference.scan_half_angle_rad,
        "scan_period_s": reference.scan_period_s,
        "scan_rate_rad_s": reference.scan_rate_rad_s,
        "t_point_s": reference.t_point_s,
        "t_ramp_s": reference.t_ramp_s,
        "mass": model.mass,
        "inertia": model.inertia,
        "gravity": model.gravity,
        "max_force": 5.0,
        "max_torque": 0.08,
    }


def _scan_extra_kpis(reference: CircularScanReference):
    def extra_kpis(res: SimResult) -> dict[str, float]:
        kpis = evaluate_optical_scan_kpis(res.t, res.x, reference)
        kpis.update(evaluate_performance_kpis(res.t, res.x, res.torque_act, reference))
        kpis["force_cmd_max_n"] = float(np.max(np.abs(res.force_cmd)))
        return kpis

    return extra_kpis


def _scan_pass_check(res, kpis) -> bool:
    return bool(
        kpis["acq_err_at_t_point_deg"] < 0.5
        and kpis["scan_att_err_max_deg"] < 0.5
        and kpis["scan_radius_err_rms_deg"] < 0.2
        and kpis["scan_azimuth_err_rms_deg"] < 0.5
        and kpis["force_cmd_max_n"] < 1e-12
    )


def _camera_star_scan() -> Scenario:
    """Torque-only satellite optical pointing with a smooth circular scan."""
    model, actuators, target_dir, reference, x0, _ = _optical_scan_components()
    kp_att = 0.45
    kd_att = 0.65
    controller = AttitudeTrackingPDController(
        model,
        reference=reference,
        kp_att=kp_att,
        kd_att=kd_att,
        use_feedforward=True,
    )
    inputs = _optical_common_inputs(model, target_dir, reference, x0)
    inputs.update({
        "controller": "attitude_pd_feedforward",
        "kp_att": kp_att,
        "kd_att": kd_att,
        "use_feedforward": True,
    })
    return Scenario(
        name="camera_star_scan",
        description=(
            "Torque-only spacecraft with body +Z optical sensor: acquire an inertial target direction "
            "by 10 s, then smoothly enter a 5° half-angle circular scan (20 s period, 5 s ramp) "
            "so the target traces a uniform circle in the sensor frame while unused thrusters stay at zero."
        ),
        model=model,
        actuators=actuators,
        controller=controller,
        x0=x0,
        t_end=55.0,
        dt_ctrl=0.02,
        r_des=np.array([0.0, 0.0, 0.0]),
        q_des=None,
        inputs=inputs,
        pass_check=_scan_pass_check,
        attitude_reference=lambda t: reference.sample(float(t)).q,
        extra_kpis=_scan_extra_kpis(reference),
    )


def _camera_star_scan_euler_pid() -> Scenario:
    """Stage 1: classic per-axis SISO Euler PID on the optical scan."""
    model, actuators, target_dir, reference, x0, _ = _optical_scan_components()
    kp = [0.62, 0.72, 0.82]
    ki = [0.0, 0.0, 0.0]
    kd = [0.58, 0.68, 0.78]
    controller = EulerPIDController(reference, kp=kp, ki=ki, kd=kd)
    inputs = _optical_common_inputs(model, target_dir, reference, x0)
    inputs.update({
        "controller": "euler_pid",
        "kp": kp,
        "ki": ki,
        "kd": kd,
    })
    return Scenario(
        name="camera_star_scan_euler_pid",
        description=(
            "Stage 1 classic controller: independent roll/pitch/yaw SISO PID loops driven by "
            "wrapped ZYX Euler angle errors on the camera_star_scan task."
        ),
        model=model,
        actuators=actuators,
        controller=controller,
        x0=x0,
        t_end=55.0,
        dt_ctrl=0.02,
        r_des=np.array([0.0, 0.0, 0.0]),
        q_des=None,
        inputs=inputs,
        pass_check=_scan_pass_check,
        attitude_reference=lambda t: reference.sample(float(t)).q,
        extra_kpis=_scan_extra_kpis(reference),
    )


def _camera_star_scan_mrc() -> Scenario:
    """Stage 2: continuous acceleration-limited model-reference scan tracker."""
    model, actuators, target_dir, reference, x0, _ = _optical_scan_components()
    alpha_max = np.array([0.08, 0.08, 0.08]) / np.diag(model.inertia)
    kp_att = [0.35, 0.35, 0.35]
    kd_att = [0.55, 0.55, 0.55]
    model_kp = [4.0, 4.0, 4.0]
    model_kd = [4.0, 4.0, 4.0]

    controller = ContinuousModelReferenceController(
        model,
        reference=reference,
        alpha_max=alpha_max,
        q_initial=x0[6:10],
        kp_att=kp_att,
        kd_att=kd_att,
        model_kp=model_kp,
        model_kd=model_kd,
        dt_ctrl=0.02,
    )

    inputs = _optical_common_inputs(model, target_dir, reference, x0)
    inputs.update({
        "controller": "model_reference_continuous_scan",
        "alpha_max_rad_s2": alpha_max,
        "kp_att": kp_att,
        "kd_att": kd_att,
        "model_kp": model_kp,
        "model_kd": model_kd,
    })
    return Scenario(
        name="camera_star_scan_mrc",
        description=(
            "Stage 2 model-reference control: acceleration-limited unit-inertia reference model "
            "continuously tracks the scan quaternion command (per-axis acceleration limits matched to "
            "the vehicle), with model acceleration feedforward and small plant feedback around model outputs."
        ),
        model=model,
        actuators=actuators,
        controller=controller,
        x0=x0,
        t_end=55.0,
        dt_ctrl=0.02,
        r_des=np.array([0.0, 0.0, 0.0]),
        q_des=None,
        inputs=inputs,
        pass_check=_scan_pass_check,
        attitude_reference=lambda t: reference.sample(float(t)).q,
        extra_kpis=_scan_extra_kpis(reference),
    )


def _camera_star_scan_lqr() -> Scenario:
    """Stage 3: constant-gain geometric LQR on SO(3) error state."""
    model, actuators, target_dir, reference, x0, _ = _optical_scan_components()
    q_diag = [5.0, 5.0, 5.0, 0.6, 0.6, 0.6]
    r_diag = [1.0, 1.0, 1.0]
    design_omega = reference.sample(
        reference.t_scan_start_s + 0.125 * reference.scan_period_s
    ).omega
    controller = GeometricLQRController(
        model,
        reference,
        q_diag=q_diag,
        r_diag=r_diag,
        design_omega_rad_s=design_omega,
    )
    inputs = _optical_common_inputs(model, target_dir, reference, x0)
    inputs.update({
        "controller": "geometric_lqr",
        "q_diag": q_diag,
        "r_diag": r_diag,
        "design_omega_rad_s": design_omega,
        "lqr_gain": controller.K,
    })
    return Scenario(
        name="camera_star_scan_lqr",
        description=(
            "Stage 3 controller: constant-gain geometric LQR on the SO(3) rotation-vector error and "
            "body-rate error, with reference acceleration/gyroscopic feedforward and rate/gyroscopic "
            "terms in the linearized dynamics."
        ),
        model=model,
        actuators=actuators,
        controller=controller,
        x0=x0,
        t_end=55.0,
        dt_ctrl=0.02,
        r_des=np.array([0.0, 0.0, 0.0]),
        q_des=None,
        inputs=inputs,
        pass_check=_scan_pass_check,
        attitude_reference=lambda t: reference.sample(float(t)).q,
        extra_kpis=_scan_extra_kpis(reference),
    )


def _orbital_star_shots_dither() -> Scenario:
    """Orbit transfer + multiple star-shot acquisitions with faster dither."""
    model = TwoBodySpacecraft(mass=12.0, inertia=[0.15, 0.20, 0.25], mu=MU_EARTH)
    actuators = FullyActuatedInstantaneous(max_force=45.0, max_torque=0.08)

    star_dirs = np.array([
        [0.35, -0.45, 0.82],
        [-0.25, -0.70, 0.67],
        [0.65, 0.25, 0.72],
    ], dtype=float)
    reference = MultiStarDitherReference(
        star_directions_inertial=star_dirs,
        scan_half_angle_deg=5.0,
        scan_period_s=12.0,
        t_acquire_s=10.0,
        t_ramp_s=3.0,
        t_dither_s=180.0,
        t_slew_s=12.0,
        t_final_hold_s=8.0,
        roll_reference_inertial=[1.0, 0.0, 0.0],
    )
    t_end = reference.t_total
    orbit_reference = SpiralOrbitReference(
        r_start_m=R_EARTH + 400.0e3,
        r_end_m=R_EARTH + 550.0e3,
        mu=MU_EARTH,
        t_end_s=t_end,
    )

    q_diag = [5.0, 5.0, 5.0, 0.6, 0.6, 0.6]
    r_diag = [1.0, 1.0, 1.0]
    seg0 = reference.dither_segments[0]
    design_omega = reference.sample(
        float(seg0["t_dither_start"]) + 0.125 * reference.scan_period_s
    ).omega
    attitude_controller = GeometricLQRController(
        model,
        reference,
        q_diag=q_diag,
        r_diag=r_diag,
        design_omega_rad_s=design_omega,
    )
    kp_pos = 0.04
    kd_pos = 0.40
    orbit_controller = OrbitTrackingForceController(
        model,
        orbit_reference,
        kp_pos=kp_pos,
        kd_pos=kd_pos,
    )
    controller = OrbitAttitudeController(attitude_controller, orbit_controller)

    r0, v0 = orbit_reference.initial_state()
    q0 = quat_multiply(
        reference.q_centers[0],
        quat_from_axis_angle(np.array([0.4, -0.7, 0.5]), np.deg2rad(60.0)),
    )
    x0 = pack_state(
        r=r0,
        v=v0,
        q=q0,
        omega=[0.15, -0.12, 0.18],
    )

    def extra_kpis(res: SimResult) -> dict[str, float]:
        kpis = evaluate_multistar_dither_kpis(res.t, res.x, reference)
        kpis.update(evaluate_performance_kpis(res.t, res.x, res.torque_act, reference))
        kpis.update(evaluate_orbit_kpis(res.t, res.x, orbit_reference))
        force_norm = np.linalg.norm(res.force_act, axis=1)
        intervals = np.diff(res.t)
        kpis["force_cmd_max_n"] = float(np.max(np.abs(res.force_cmd)))
        kpis["thrust_peak_n"] = float(np.max(force_norm))
        kpis["thrust_impulse_ns"] = float(np.sum(force_norm * intervals))
        kpis["thrust_energy_l2_n2s"] = float(np.sum(force_norm ** 2 * intervals))
        return kpis

    pass_check = lambda res, kpis: bool(
        kpis["star_shot_center_err_max_deg"] < 0.5
        and kpis["dither_radius_err_rms_deg"] < 0.2
        and kpis["dither_azimuth_err_rms_deg"] < 0.5
        and kpis["orbit_target_altitude_err_km"] < 5.0
        and kpis["orbit_final_eccentricity"] < 0.02
    )

    inputs = {
        "x0": x0,
        "star_directions_inertial": star_dirs,
        "scan_half_angle_deg": reference.scan_half_angle_deg,
        "scan_period_s": reference.scan_period_s,
        "scan_rate_rad_s": reference.scan_rate_rad_s,
        "t_acquire_s": reference.t_acquire_s,
        "t_ramp_s": reference.t_ramp_s,
        "t_dither_s": reference.t_dither_s,
        "t_slew_s": reference.t_slew_s,
        "t_final_hold_s": reference.t_final_hold_s,
        "orbit_altitude_start_km": 400.0,
        "orbit_altitude_target_km": 550.0,
        "mu_earth": MU_EARTH,
        "earth_radius_m": R_EARTH,
        "max_force": 45.0,
        "max_torque": 0.08,
        "mass": model.mass,
        "inertia": model.inertia,
        "controller": "geometric_lqr_with_orbit_tracking",
        "q_diag": q_diag,
        "r_diag": r_diag,
        "design_omega_rad_s": design_omega,
        "lqr_gain": attitude_controller.K,
        "orbit_kp_pos": kp_pos,
        "orbit_kd_pos": kd_pos,
    }
    return Scenario(
        name="orbital_star_shots_dither",
        description=(
            "Two-body spacecraft raises from a 400 km circular orbit to a prescribed 550 km circular "
            "orbit while performing three star-shot acquisitions, each with a 5° circular dither at a "
            "faster 12 s period (30°/s) using geometric SO(3) LQR attitude control + orbit-tracking thrust."
        ),
        model=model,
        actuators=actuators,
        controller=controller,
        x0=x0,
        t_end=t_end,
        dt_ctrl=0.1,
        r_des=None,
        q_des=None,
        inputs=inputs,
        pass_check=pass_check,
        attitude_reference=lambda t: reference.sample(float(t)).q,
        extra_kpis=extra_kpis,
    )


SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "hover_slew": _hover_slew,
    "detumble_zero_g": _detumble_zero_g,
    "dzhanibekov_tumble": _dzhanibekov_tumble,
    "saturated_recovery": _saturated_recovery,
    "camera_star_scan": _camera_star_scan,
    "camera_star_scan_euler_pid": _camera_star_scan_euler_pid,
    "camera_star_scan_mrc": _camera_star_scan_mrc,
    "camera_star_scan_lqr": _camera_star_scan_lqr,
    "orbital_star_shots_dither": _orbital_star_shots_dither,
}


def list_scenarios() -> list[str]:
    """Return sorted list of registered scenario names."""
    return sorted(SCENARIOS.keys())


def get_scenario(name: str) -> Scenario:
    """Instantiate a registered scenario by name."""
    if name not in SCENARIOS:
        available = ", ".join(list_scenarios())
        raise KeyError(f"Unknown scenario {name!r}. Available scenarios: {available}")
    return SCENARIOS[name]()
