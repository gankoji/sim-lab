"""6-DOF rigid-body space vehicle dynamics (no aerodynamics, constant gravity).

State vector x (13 elements):
    x[0:3]   r     inertial position [x, y, z] (m)
    x[3:6]   v     inertial velocity [vx, vy, vz] (m/s)
    x[6:10]  q     unit quaternion [qw, qx, qy, qz], body -> inertial
    x[10:13] omega body-frame angular velocity [p, q, r] (rad/s)

Continuous equations of motion:
    r_dot     = v
    v_dot     = g_I + (1 / m) * R(q) @ F_B
    q_dot     = 0.5 * (q ⊗ [0, omega])
    omega_dot = J^-1 @ (tau_B - omega x (J @ omega))
"""

import numpy as np

from models.quaternions import quat_derivative, quat_normalize, quat_to_rotmat


SLICE_R = slice(0, 3)
SLICE_V = slice(3, 6)
SLICE_Q = slice(6, 10)
SLICE_W = slice(10, 13)


def pack_state(
    r: np.ndarray,
    v: np.ndarray,
    q: np.ndarray,
    omega: np.ndarray,
) -> np.ndarray:
    """Pack [r, v, q, omega] into a 13-element state vector (normalizing q)."""
    return np.concatenate([
        np.asarray(r, dtype=float),
        np.asarray(v, dtype=float),
        quat_normalize(np.asarray(q, dtype=float)),
        np.asarray(omega, dtype=float),
    ])


def unpack_state(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack 13-element state vector into (r, v, q, omega)."""
    return x[SLICE_R], x[SLICE_V], x[SLICE_Q], x[SLICE_W]


class RigidBody6DOF:
    """Rigid-body spacecraft with constant gravity and body-frame wrench inputs."""

    def __init__(
        self,
        mass: float = 10.0,
        inertia: np.ndarray | list[float] = (1.5, 2.0, 2.5),
        gravity: np.ndarray | list[float] = (0.0, 0.0, -9.81),
    ):
        self.mass = float(mass)
        inertia_arr = np.asarray(inertia, dtype=float)
        if inertia_arr.ndim == 1:
            self.inertia = np.diag(inertia_arr)
        else:
            self.inertia = inertia_arr.copy()
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.gravity = np.asarray(gravity, dtype=float)

    def rhs(
        self,
        t: float,
        x: np.ndarray,
        force_body: np.ndarray,
        torque_body: np.ndarray,
    ) -> np.ndarray:
        """Compute time derivative x_dot for given body-frame force and torque."""
        _, v, q, omega = unpack_state(x)
        q_unit = quat_normalize(q)
        rot_b_to_i = quat_to_rotmat(q_unit)

        r_dot = v
        v_dot = self.gravity + (rot_b_to_i @ force_body) / self.mass
        q_dot = quat_derivative(q_unit, omega)
        omega_dot = self.inertia_inv @ (torque_body - np.cross(omega, self.inertia @ omega))

        return np.concatenate([r_dot, v_dot, q_dot, omega_dot])

    def translational_ke(self, x: np.ndarray) -> float:
        """Translational kinetic energy: 0.5 * m * ||v||^2."""
        _, v, _, _ = unpack_state(x)
        return float(0.5 * self.mass * np.dot(v, v))

    def rotational_ke(self, x: np.ndarray) -> float:
        """Rotational kinetic energy: 0.5 * omega^T J omega."""
        _, _, _, omega = unpack_state(x)
        return float(0.5 * omega @ (self.inertia @ omega))

    def potential_energy(self, x: np.ndarray) -> float:
        """Gravitational potential energy: -m * g_I · r."""
        r, _, _, _ = unpack_state(x)
        return float(-self.mass * np.dot(self.gravity, r))

    def total_energy(self, x: np.ndarray) -> float:
        """Total mechanical energy (conserved when F_B = 0 and tau_B = 0)."""
        return self.translational_ke(x) + self.rotational_ke(x) + self.potential_energy(x)

    def angular_momentum_inertial(self, x: np.ndarray) -> np.ndarray:
        """Inertial angular momentum: L_I = R(q) @ (J @ omega)."""
        _, _, q, omega = unpack_state(x)
        return quat_to_rotmat(q) @ (self.inertia @ omega)
