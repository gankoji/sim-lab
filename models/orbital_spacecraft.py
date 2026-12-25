"""13-state spacecraft with inverse-square two-body gravity + 3-axis force/torque.

Compatible with the existing `sim.runner.run_hybrid_sim` interface:
    rhs(t, x, force_body, torque_body) -> x_dot

State vector (13):
    x[0:3]   r     inertial position (m)
    x[3:6]   v     inertial velocity (m/s)
    x[6:10]  q     unit quaternion body -> inertial
    x[10:13] omega body-frame angular velocity (rad/s)
"""

from __future__ import annotations

import numpy as np

from models.quaternions import quat_derivative, quat_normalize, quat_to_rotmat
from models.rigid_body_6dof import SLICE_Q, SLICE_R, SLICE_V, SLICE_W, unpack_state
from models.rocket import MU_EARTH


class TwoBodySpacecraft:
    """Rigid-body spacecraft in Earth two-body gravity with 3-axis body force/torque."""

    def __init__(
        self,
        mass: float = 12.0,
        inertia: np.ndarray | list[float] = (0.15, 0.20, 0.25),
        mu: float = MU_EARTH,
    ):
        self.mass = float(mass)
        inertia_arr = np.asarray(inertia, dtype=float)
        if inertia_arr.ndim == 1:
            self.inertia = np.diag(inertia_arr)
        else:
            self.inertia = inertia_arr.copy()
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.mu = float(mu)

    def rhs(
        self,
        t: float,
        x: np.ndarray,
        force_body: np.ndarray,
        torque_body: np.ndarray,
    ) -> np.ndarray:
        r, v, q, omega = unpack_state(np.asarray(x, dtype=float))
        q_unit = quat_normalize(q)
        rot_b_to_i = quat_to_rotmat(q_unit)
        r_norm = float(np.linalg.norm(r))

        r_dot = v
        gravity = -self.mu * r / (r_norm ** 3)
        v_dot = gravity + (rot_b_to_i @ np.asarray(force_body, dtype=float)) / self.mass
        q_dot = quat_derivative(q_unit, omega)
        omega_dot = self.inertia_inv @ (
            np.asarray(torque_body, dtype=float) - np.cross(omega, self.inertia @ omega)
        )
        return np.concatenate([r_dot, v_dot, q_dot, omega_dot])

    def translational_ke(self, x: np.ndarray) -> float:
        v = np.asarray(x, dtype=float)[SLICE_V]
        return float(0.5 * self.mass * np.dot(v, v))

    def rotational_ke(self, x: np.ndarray) -> float:
        omega = np.asarray(x, dtype=float)[SLICE_W]
        return float(0.5 * omega @ (self.inertia @ omega))

    def potential_energy(self, x: np.ndarray) -> float:
        r = np.asarray(x, dtype=float)[SLICE_R]
        return float(-self.mass * self.mu / np.linalg.norm(r))

    def total_energy(self, x: np.ndarray) -> float:
        return self.translational_ke(x) + self.rotational_ke(x) + self.potential_energy(x)

    def angular_momentum_inertial(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        q = x_arr[SLICE_Q]
        omega = x_arr[SLICE_W]
        return quat_to_rotmat(q) @ (self.inertia @ omega)
