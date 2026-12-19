"""Baseline open-loop and closed-loop controllers for the fully-actuated 6-DOF vehicle."""

import numpy as np

from models.quaternions import quat_error, quat_normalize, quat_to_rotmat
from models.rigid_body_6dof import RigidBody6DOF, unpack_state


def zero_controller(t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Open-loop zero force and zero torque."""
    return np.zeros(3), np.zeros(3)


class ConstantWrenchController:
    """Open-loop constant body-frame force and torque."""

    def __init__(self, force_body: np.ndarray, torque_body: np.ndarray):
        self.force_body = np.asarray(force_body, dtype=float)
        self.torque_body = np.asarray(torque_body, dtype=float)

    def __call__(self, t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.force_body, self.torque_body


class SixDOFPDController:
    """Decoupled position + quaternion-attitude PD controller.

    Position law (inertial frame, with gravity feedforward):
        a_des = -kp_pos * (r - r_des) - kd_pos * (v - v_des) - g_I
        F_I   = m * a_des
        F_B   = R(q)^T @ F_I

    Attitude law (body frame, shortest-path quaternion error):
        q_err = q_des^-1 ⊗ q   (with q_err_w >= 0)
        tau_B = -kp_att * q_err_vec - kd_att * omega
    """

    def __init__(
        self,
        model: RigidBody6DOF,
        r_des: np.ndarray | list[float] = (0.0, 0.0, 0.0),
        v_des: np.ndarray | list[float] = (0.0, 0.0, 0.0),
        q_des: np.ndarray | list[float] = (1.0, 0.0, 0.0, 0.0),
        kp_pos: float | np.ndarray = 2.0,
        kd_pos: float | np.ndarray = 3.0,
        kp_att: float | np.ndarray = 8.0,
        kd_att: float | np.ndarray = 5.0,
    ):
        self.model = model
        self.r_des = np.asarray(r_des, dtype=float)
        self.v_des = np.asarray(v_des, dtype=float)
        self.q_des = quat_normalize(np.asarray(q_des, dtype=float))

        self.kp_pos = np.asarray(kp_pos, dtype=float)
        self.kd_pos = np.asarray(kd_pos, dtype=float)
        self.kp_att = np.asarray(kp_att, dtype=float)
        self.kd_att = np.asarray(kd_att, dtype=float)

    def __call__(self, t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r, v, q, omega = unpack_state(x)

        # Translational PD + gravity feedforward, rotated into body frame
        a_des = -self.kp_pos * (r - self.r_des) - self.kd_pos * (v - self.v_des) - self.model.gravity
        force_inertial = self.model.mass * a_des
        force_body = quat_to_rotmat(q).T @ force_inertial

        # Rotational quaternion PD in body frame
        q_err = quat_error(q, self.q_des)
        torque_body = -self.kp_att * q_err[1:] - self.kd_att * omega

        return force_body, torque_body
