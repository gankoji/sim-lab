"""Swappable 6-DOF simulation scenario registry.

Each scenario packages a self-contained plant, actuator model, controller,
initial condition, timing defaults, serializable inputs, and pass criterion
so sweeps and dashboards can switch scenarios by name.
"""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from control.controllers import SixDOFPDController, zero_controller
from models.actuators import FullyActuatedInstantaneous
from models.quaternions import quat_from_axis_angle
from models.rigid_body_6dof import RigidBody6DOF, pack_state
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


SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "hover_slew": _hover_slew,
    "detumble_zero_g": _detumble_zero_g,
    "dzhanibekov_tumble": _dzhanibekov_tumble,
    "saturated_recovery": _saturated_recovery,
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
