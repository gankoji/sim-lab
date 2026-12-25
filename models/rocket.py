"""Conventional rocket model: single-axis main thrust with 3-axis torque control.

State vector ``x`` (14 elements, SI units):
    x[0:3]    r      inertial position [m]
    x[3:6]    v      inertial velocity [m/s]
    x[6:10]   q      unit quaternion [qw, qx, qy, qz], body -> inertial
    x[10:13]  omega  body angular velocity [rad/s]
    x[13]     m      total vehicle mass [kg]

Default dynamics are Earth-centered two-body gravity with no atmosphere or
oblateness (Earth is the focus; no J2/drag), plus:
    - main engine thrust along the body +x axis (single axis),
    - throttle in [0, 1] with bounded propellant mass flow,
    - three-axis body torque (e.g. RCS / gimbal actuation) bounded per axis.

Actuator limits are exposed on the model and applied by :meth:`apply_actuators`.
The RHS functions themselves are pure and stateless: they take time, state, and
control commands and return a fresh derivative array.
"""

from __future__ import annotations

import numpy as np

from models.quaternions import (
    quat_derivative,
    quat_normalize,
    quat_to_rotmat,
)

MU_EARTH = 3.986004418e14      # m^3 / s^2
G0 = 9.80665                   # m / s^2
R_EARTH = 6.378137e6           # m, equatorial radius

SLICE_R = slice(0, 3)
SLICE_V = slice(3, 6)
SLICE_Q = slice(6, 10)
SLICE_W = slice(10, 13)
SLICE_M = 13

# Planar equatorial reduction state: [rx, ry, vx, vy, theta, omega_z, m]
PLANAR_SLICE_RX = 0
PLANAR_SLICE_RY = 1
PLANAR_SLICE_VX = 2
PLANAR_SLICE_VY = 3
PLANAR_SLICE_THETA = 4
PLANAR_SLICE_OMEGA = 5
PLANAR_SLICE_M = 6


def pack_state(
    r: np.ndarray,
    v: np.ndarray,
    q: np.ndarray,
    omega: np.ndarray,
    mass: float,
) -> np.ndarray:
    """Pack [r, v, q, omega, m] into a 14-element rocket state."""
    return np.concatenate([
        np.asarray(r, dtype=float),
        np.asarray(v, dtype=float),
        quat_normalize(np.asarray(q, dtype=float)),
        np.asarray(omega, dtype=float),
        np.array([float(mass)], dtype=float),
    ])


def unpack_state(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Unpack a 14-element rocket state into (r, v, q, omega, m)."""
    return x[SLICE_R], x[SLICE_V], x[SLICE_Q], x[SLICE_W], float(x[SLICE_M])


class ConventionalRocket:
    """Single-axis-thrust rocket with 3-axis torque actuation and mass depletion.

    Defaults describe a small orbital-transfer upper stage:
    initial wet mass 1000 kg (350 kg dry + 650 kg propellant), Isp 320 s,
    main-engine thrust 1.5 kN along body +x, inertia diag(350, 2200, 2200)
    kg m^2, and body torque limits (20, 40, 40) N m.
    """

    def __init__(
        self,
        mass_initial: float = 1000.0,
        mass_dry: float = 350.0,
        isp: float = 320.0,
        max_thrust: float = 1500.0,
        max_torque: np.ndarray | list[float] = (20.0, 40.0, 40.0),
        inertia: np.ndarray | list[float] = (350.0, 2200.0, 2200.0),
        mu: float = MU_EARTH,
        g0: float = G0,
    ):
        self.mass_initial = float(mass_initial)
        self.mass_dry = float(mass_dry)
        if not (0.0 < self.mass_dry <= self.mass_initial):
            raise ValueError("Require 0 < mass_dry <= mass_initial.")
        self.isp = float(isp)
        self.max_thrust = float(max_thrust)
        self.max_torque = np.asarray(max_torque, dtype=float).reshape(3)
        if self.max_torque.size != 3 or np.any(self.max_torque < 0.0):
            raise ValueError("max_torque must be a non-negative 3-vector.")
        inertia_arr = np.asarray(inertia, dtype=float)
        if inertia_arr.ndim == 1:
            if inertia_arr.size != 3:
                raise ValueError("inertia must be a 3-vector or 3x3 matrix.")
            self.inertia = np.diag(inertia_arr)
        else:
            if inertia_arr.shape != (3, 3):
                raise ValueError("inertia must be a 3-vector or 3x3 matrix.")
            self.inertia = inertia_arr.copy()
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.mu = float(mu)
        self.g0 = float(g0)

    @property
    def propellant_mass(self) -> float:
        """Usable propellant mass [kg]."""
        return self.mass_initial - self.mass_dry

    @property
    def exhaust_velocity(self) -> float:
        """Effective exhaust velocity Isp * g0 [m/s]."""
        return self.isp * self.g0

    @property
    def max_mass_flow_rate(self) -> float:
        """Propellant mass flow at full throttle [kg/s]."""
        return self.max_thrust / self.exhaust_velocity

    @property
    def max_burn_time(self) -> float:
        """Approximate full-throttle burn time of all usable propellant [s]."""
        return self.propellant_mass / self.max_mass_flow_rate

    def apply_actuators(
        self,
        throttle_cmd: float,
        torque_cmd_body: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Clip throttle to [0, 1] and body torque to symmetric per-axis limits."""
        throttle = float(np.clip(float(throttle_cmd), 0.0, 1.0))
        torque = np.clip(
            np.asarray(torque_cmd_body, dtype=float).reshape(3),
            -self.max_torque,
            self.max_torque,
        )
        return throttle, torque

    def mass_flow_rate(self, throttle: float, mass: float) -> float:
        """Propellant mass flow rate dm/dt [kg/s] (>= 0 means mass decreases)."""
        if mass <= self.mass_dry or throttle <= 0.0:
            return 0.0
        return self.max_thrust * float(throttle) / self.exhaust_velocity

    def thrust_force_body(self, throttle: float, mass: float) -> np.ndarray:
        """Body-frame main-engine thrust [N], along body +x."""
        if mass <= self.mass_dry or throttle <= 0.0:
            return np.zeros(3, dtype=float)
        return np.array([self.max_thrust * float(throttle), 0.0, 0.0], dtype=float)

    def rhs(
        self,
        t: float,
        x: np.ndarray,
        throttle: float,
        torque_body: np.ndarray,
    ) -> np.ndarray:
        """Full 3D rocket derivative x_dot for a given throttle and body torque."""
        r, v, q, omega, mass = unpack_state(np.asarray(x, dtype=float))
        q_unit = quat_normalize(q)
        rot_b_to_i = quat_to_rotmat(q_unit)

        thrust_body = self.thrust_force_body(throttle, mass)
        force_inertial = rot_b_to_i @ thrust_body
        r_norm = float(np.linalg.norm(r))
        gravity = -self.mu * r / (r_norm**3)

        r_dot = v
        v_dot = gravity + force_inertial / mass
        q_dot = quat_derivative(q_unit, omega)
        tau = np.asarray(torque_body, dtype=float).reshape(3)
        omega_dot = self.inertia_inv @ (tau - np.cross(omega, self.inertia @ omega))
        m_dot = -self.mass_flow_rate(throttle, mass)

        return np.concatenate([r_dot, v_dot, q_dot, omega_dot, [m_dot]])

    def rhs_u(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Convenience wrapper for u = [throttle, tau_x, tau_y, tau_z]."""
        u_arr = np.asarray(u, dtype=float).reshape(4)
        return self.rhs(t, x, float(u_arr[0]), u_arr[1:4])

    def planar_rhs(
        self,
        t: float,
        x: np.ndarray,
        throttle: float,
        torque_z: float,
    ) -> np.ndarray:
        """Equatorial-planar reduction of the full rocket model.

        State: ``[rx, ry, vx, vy, theta, omega_z, mass]`` where ``theta`` is the
        inertial angle of the body +x thrust axis and ``omega_z`` is the planar
        angular rate. This is an exact in-plane slice of the 3D dynamics for
        motion in the equatorial plane with zero roll/pitch and zero torques
        about body x/y.
        """
        x_arr = np.asarray(x, dtype=float)
        rx, ry, vx, vy, theta, omega_z, mass = x_arr
        r_norm = float(np.hypot(rx, ry))
        gravity_coeff = -self.mu / (r_norm**3)

        thrust = self.max_thrust * float(throttle) if mass > self.mass_dry else 0.0
        if thrust > 0.0:
            thrust_ax = (thrust / mass) * np.cos(theta)
            thrust_ay = (thrust / mass) * np.sin(theta)
        else:
            thrust_ax = 0.0
            thrust_ay = 0.0

        inertia_zz = float(self.inertia[2, 2])
        omega_z_dot = float(torque_z) / inertia_zz
        m_dot = -self.mass_flow_rate(throttle, mass)

        return np.array(
            [
                vx,
                vy,
                gravity_coeff * rx + thrust_ax,
                gravity_coeff * ry + thrust_ay,
                omega_z,
                omega_z_dot,
                m_dot,
            ],
            dtype=float,
        )

    def planar_rhs_u(
        self,
        t: float,
        x: np.ndarray,
        u: np.ndarray,
    ) -> np.ndarray:
        """Planar wrapper for u = [throttle, torque_z] in physical units."""
        u_arr = np.asarray(u, dtype=float).reshape(2)
        return self.planar_rhs(t, x, float(u_arr[0]), float(u_arr[1]))

    def specific_orbital_energy(self, x: np.ndarray) -> float:
        """Specific mechanical energy v^2/2 - mu/||r|| [J/kg]."""
        r, v, _, _, _ = unpack_state(np.asarray(x, dtype=float))
        return float(0.5 * np.dot(v, v) - self.mu / np.linalg.norm(r))

    def total_energy(self, x: np.ndarray) -> float:
        """Total mechanical energy of the vehicle (translational + rotational + potential)."""
        r, v, _, omega, mass = unpack_state(np.asarray(x, dtype=float))
        translational = 0.5 * mass * np.dot(v, v)
        rotational = 0.5 * float(omega @ (self.inertia @ omega))
        potential = -mass * self.mu / np.linalg.norm(r)
        return translational + rotational + potential
