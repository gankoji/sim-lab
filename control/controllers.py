"""Baseline open-loop and closed-loop controllers for the fully-actuated 6-DOF vehicle."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_continuous_are

from models.quaternions import (
    quat_conjugate,
    quat_derivative,
    quat_error,
    quat_error_vector,
    quat_from_axis_angle,
    quat_multiply,
    quat_normalize,
    quat_to_euler_zyx,
    quat_to_rotmat,
)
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


class AttitudeTrackingPDController:
    """Quaternion attitude PD controller tracking a time-varying attitude reference.

    The plant is torque-only: force commands are always zero. Attitude error is
    the shortest-path body rotation vector from the desired to actual attitude,
    and rate error is measured against the reference body angular velocity. An
    inverse-dynamics feedforward term can cancel the reference angular
    acceleration and gyroscopic coupling:

        tau_ff = J @ omega_dot_des + omega_des x (J @ omega_des)
        tau_B  = tau_ff - kp_att * (2 * q_err_vec) - kd_att * (omega - omega_des)
    """

    def __init__(
        self,
        model: RigidBody6DOF,
        reference,
        kp_att: float | np.ndarray = 0.4,
        kd_att: float | np.ndarray = 0.6,
        use_feedforward: bool = True,
    ):
        self.model = model
        self.reference = reference
        self.kp_att = np.asarray(kp_att, dtype=float)
        self.kd_att = np.asarray(kd_att, dtype=float)
        self.use_feedforward = bool(use_feedforward)

    def __call__(self, t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, _, q, omega = unpack_state(x)
        ref = self.reference.sample(float(t))

        q_err = quat_error(q, ref.q)
        angle_err_body = 2.0 * q_err[1:]
        rate_err_body = omega - ref.omega

        torque_body = -self.kp_att * angle_err_body - self.kd_att * rate_err_body
        if self.use_feedforward:
            J = self.model.inertia
            torque_body = torque_body + J @ ref.omega_dot + np.cross(ref.omega, J @ ref.omega)

        return np.zeros(3), torque_body


def _wrap_angle(err: np.ndarray) -> np.ndarray:
    """Wrap angle error components to [-pi, pi]."""
    return (np.asarray(err, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


class EulerPIDController:
    """Stage 1: classic per-axis SISO PID loops on ZYX Euler angle errors.

    Each axis independently maps a wrapped Euler-angle error to its body torque
    component. Derivative and integral actions are updated at discrete control
    ticks; force commands are always zero.
    """

    def __init__(
        self,
        reference,
        kp: np.ndarray | list[float] = (0.62, 0.72, 0.82),
        ki: np.ndarray | list[float] = (0.0, 0.0, 0.0),
        kd: np.ndarray | list[float] = (0.58, 0.68, 0.78),
        integral_limit: np.ndarray | list[float] = (0.5, 0.5, 0.5),
    ):
        self.reference = reference
        self.kp = np.asarray(kp, dtype=float)
        self.ki = np.asarray(ki, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.integral_limit = np.asarray(integral_limit, dtype=float)
        self._prev_t: float | None = None
        self._prev_err: np.ndarray | None = None
        self._integral = np.zeros(3, dtype=float)

    def reset(self) -> None:
        self._prev_t = None
        self._prev_err = None
        self._integral = np.zeros(3, dtype=float)

    def __call__(self, t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = float(t)
        if self._prev_t is not None and t < self._prev_t - 1e-12:
            # New simulation run reusing the same controller instance.
            self.reset()
        _, _, q, _ = unpack_state(x)
        ref = self.reference.sample(t)
        eul_des = quat_to_euler_zyx(ref.q)
        eul_act = quat_to_euler_zyx(q)
        err = _wrap_angle(eul_des - eul_act)

        if self._prev_t is None:
            err_rate = np.zeros(3, dtype=float)
            dt = 0.0
        else:
            dt = t - self._prev_t
            if dt <= 0.0:
                err_rate = np.zeros(3, dtype=float)
                dt = 0.0
            else:
                err_rate = _wrap_angle(err - self._prev_err) / dt

        if dt > 0.0:
            self._integral = np.clip(
                self._integral + err * dt,
                -self.integral_limit,
                self.integral_limit,
            )

        torque_body = self.kp * err + self.ki * self._integral + self.kd * err_rate
        self._prev_t = t
        self._prev_err = err.copy()
        return np.zeros(3), torque_body


@dataclass
class _BangBangPlan:
    t_start: float
    t_accel: float
    total_time: float
    q_start: np.ndarray
    q_goal: np.ndarray
    axis: np.ndarray
    a_scalar: float
    alpha_max: np.ndarray


class BangBangQuaternionSlewModel:
    """Ideal unit-inertia rest-to-rest model driven by bang-bang geodesic slews."""

    def __init__(self, q_init: np.ndarray, alpha_max: np.ndarray | list[float]):
        self.q = quat_normalize(np.asarray(q_init, dtype=float))
        self.omega = np.zeros(3, dtype=float)
        self.alpha = np.zeros(3, dtype=float)
        self.alpha_max = np.asarray(alpha_max, dtype=float)
        self.command = self.q.copy()
        self._plan: _BangBangPlan | None = None

    def set_command(self, q_cmd: np.ndarray, t: float) -> None:
        q_cmd = quat_normalize(np.asarray(q_cmd, dtype=float))
        q_err = quat_multiply(quat_conjugate(self.q), q_cmd)
        if q_err[0] < 0.0:
            q_err = -q_err
        v = q_err[1:]
        v_norm = float(np.linalg.norm(v))

        if self._plan is not None and t < self._plan.t_start + self._plan.total_time - 1e-12:
            raise ValueError(
                "Rest-to-rest model reference cannot accept a new command while a slew is active."
            )

        self.command = q_cmd.copy()
        self.q = quat_normalize(self.q)
        if v_norm < 1e-12:
            self.q = q_cmd.copy()
            self.omega = np.zeros(3, dtype=float)
            self.alpha = np.zeros(3, dtype=float)
            self._plan = None
            return

        theta = 2.0 * np.arctan2(v_norm, q_err[0])
        axis = v / v_norm
        ratios = np.where(
            np.abs(axis) > 1e-12,
            self.alpha_max / np.maximum(np.abs(axis), 1e-12),
            np.inf,
        )
        a_scalar = float(np.min(ratios))
        t_accel = float(np.sqrt(theta / a_scalar))
        self._plan = _BangBangPlan(
            t_start=float(t),
            t_accel=t_accel,
            total_time=2.0 * t_accel,
            q_start=self.q.copy(),
            q_goal=q_cmd.copy(),
            axis=axis,
            a_scalar=a_scalar,
            alpha_max=self.alpha_max.copy(),
        )
        self._evaluate_plan(float(t))

    def _evaluate_plan(self, t: float) -> None:
        plan = self._plan
        if plan is None:
            self.omega = np.zeros(3, dtype=float)
            self.alpha = np.zeros(3, dtype=float)
            self.q = quat_normalize(self.command)
            return

        tau = t - plan.t_start
        a = plan.a_scalar
        t_acc = plan.t_accel
        if tau <= 0.0:
            theta = 0.0
            omega_s = 0.0
            alpha_s = a
        elif tau < t_acc:
            theta = 0.5 * a * tau * tau
            omega_s = a * tau
            alpha_s = a
        elif tau < plan.total_time:
            tau2 = tau - t_acc
            theta_acc = 0.5 * a * t_acc * t_acc
            theta = theta_acc + a * t_acc * tau2 - 0.5 * a * tau2 * tau2
            omega_s = a * (t_acc - tau2)
            alpha_s = -a
        else:
            theta = a * t_acc * t_acc
            omega_s = 0.0
            alpha_s = 0.0

        q_rot = quat_from_axis_angle(plan.axis, theta)
        self.q = quat_normalize(quat_multiply(plan.q_start, q_rot))
        self.omega = omega_s * plan.axis
        self.alpha = alpha_s * plan.axis
        if tau >= plan.total_time:
            self.q = plan.q_goal.copy()

    def advance_to(self, t: float) -> None:
        """Sample/evaluate the ideal bang-bang model at tick time t."""
        self._evaluate_plan(float(t))


class ModelReferenceController:
    """Stage 2: bang-bang reference model + plant feedback around model outputs.

    The model uses unit inertia and per-axis acceleration limits `alpha_max`.
    For a quaternion command, it plans a rest-to-rest geodesic bang-bang slew
    using the maximum available acceleration along the shortest-path rotation
    axis. The plant receives model acceleration feedforward plus a PD loop on
    model-plant quaternion and body-rate errors.
    """

    def __init__(
        self,
        model: RigidBody6DOF,
        command_fn,
        q_initial: np.ndarray,
        alpha_max: np.ndarray | list[float],
        kp_att: np.ndarray | list[float] = (0.35, 0.35, 0.35),
        kd_att: np.ndarray | list[float] = (0.55, 0.55, 0.55),
        dt_ctrl: float = 0.02,
    ):
        self.model = model
        self.command_fn = command_fn
        self.dt_ctrl = float(dt_ctrl)
        self.kp_att = np.asarray(kp_att, dtype=float)
        self.kd_att = np.asarray(kd_att, dtype=float)
        self.ref_model = BangBangQuaternionSlewModel(q_initial, alpha_max)
        self._last_t: float | None = None
        self._active_command: np.ndarray | None = None

    def __call__(self, t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = float(t)
        if self._last_t is not None and t < self._last_t - 1e-12:
            # New simulation run reusing the same controller instance.
            self._last_t = None
            self._active_command = None
        _, _, q_plant, omega_plant = unpack_state(x)

        if self._last_t is None:
            self.ref_model = BangBangQuaternionSlewModel(
                q_plant, self.ref_model.alpha_max
            )
        else:
            self.ref_model.advance_to(t)

        q_cmd = quat_normalize(np.asarray(self.command_fn(t), dtype=float))
        if self._active_command is None or float(
            min(np.linalg.norm(q_cmd - self._active_command),
                np.linalg.norm(q_cmd + self._active_command))
        ) > 1e-12:
            self.ref_model.set_command(q_cmd, t)
            self._active_command = q_cmd.copy()
        else:
            self.ref_model.advance_to(t)

        q_m = self.ref_model.q
        omega_m = self.ref_model.omega
        alpha_m = self.ref_model.alpha

        err_att = quat_error_vector(q_plant, q_m)
        err_rate = omega_plant - omega_m

        J = self.model.inertia
        tau_ff = J @ alpha_m + np.cross(omega_m, J @ omega_m)
        tau_fb = -self.kp_att * err_att - self.kd_att * err_rate
        torque_body = tau_ff + tau_fb

        self._last_t = t
        return np.zeros(3), torque_body


def _rk4_model_step(
    q: np.ndarray,
    omega: np.ndarray,
    alpha: np.ndarray,
    dt: float,
    n_substeps: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a unit-inertia quaternion model under constant body acceleration."""
    q_curr = quat_normalize(q)
    w_curr = np.asarray(omega, dtype=float).copy()
    a = np.asarray(alpha, dtype=float)
    h = float(dt) / n_substeps
    for _ in range(n_substeps):
        k1q = quat_derivative(q_curr, w_curr)
        k1w = a
        k2q = quat_derivative(quat_normalize(q_curr + 0.5 * h * k1q), w_curr + 0.5 * h * k1w)
        k2w = a
        k3q = quat_derivative(quat_normalize(q_curr + 0.5 * h * k2q), w_curr + 0.5 * h * k2w)
        k3w = a
        k4q = quat_derivative(quat_normalize(q_curr + h * k3q), w_curr + h * k3w)
        k4w = a
        q_curr = quat_normalize(q_curr + (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q))
        w_curr = w_curr + (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
    return q_curr, w_curr


class ContinuousModelReferenceController:
    """Stage 2: continuous acceleration-limited reference model + plant feedback.

    The ideal model has unit inertia and per-axis acceleration limits `alpha_max`.
    It continuously tracks a quaternion/rate/acceleration reference via a
    saturated quaternion tracking law:

        alpha_raw = omega_dot_ref - Kp_m * Log(q_ref^-1 q_m)
                    + Kd_m * (omega_ref - omega_m)
        alpha_m   = clip(alpha_raw, -alpha_max, +alpha_max)

    The model state is propagated at the discrete control ticks. The plant gets
    model acceleration feedforward plus a small PD loop around model outputs.
    """

    def __init__(
        self,
        model: RigidBody6DOF,
        reference,
        alpha_max: np.ndarray | list[float],
        q_initial: np.ndarray | None = None,
        kp_att: np.ndarray | list[float] = (0.35, 0.35, 0.35),
        kd_att: np.ndarray | list[float] = (0.55, 0.55, 0.55),
        model_kp: float | np.ndarray | list[float] = 4.0,
        model_kd: float | np.ndarray | list[float] = 4.0,
        dt_ctrl: float = 0.02,
    ):
        self.model = model
        self.reference = reference
        self.alpha_max = np.asarray(alpha_max, dtype=float)
        self.kp_att = np.asarray(kp_att, dtype=float)
        self.kd_att = np.asarray(kd_att, dtype=float)
        self.model_kp = np.asarray(model_kp, dtype=float)
        self.model_kd = np.asarray(model_kd, dtype=float)
        self.dt_ctrl = float(dt_ctrl)

        self.q_m = (
            quat_normalize(np.asarray(q_initial, dtype=float))
            if q_initial is not None else None
        )
        self.omega_m = np.zeros(3, dtype=float)
        self.alpha_m = np.zeros(3, dtype=float)
        self._last_t: float | None = None

    def _model_acceleration(self, t: float):
        ref = self.reference.sample(float(t))
        e_att = quat_error_vector(self.q_m, ref.q)
        e_rate = ref.omega - self.omega_m
        alpha_raw = ref.omega_dot - self.model_kp * e_att + self.model_kd * e_rate
        alpha_m = np.clip(alpha_raw, -self.alpha_max, self.alpha_max)
        return alpha_m, ref

    def __call__(self, t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = float(t)
        if self._last_t is not None and t < self._last_t - 1e-12:
            # New simulation run reusing the same controller instance.
            self._last_t = None
            self.q_m = None
            self.omega_m = np.zeros(3, dtype=float)
            self.alpha_m = np.zeros(3, dtype=float)

        _, _, q_plant, omega_plant = unpack_state(x)
        if self._last_t is None:
            self.q_m = quat_normalize(q_plant)
            self.omega_m = np.zeros(3, dtype=float)
            self.alpha_m = np.zeros(3, dtype=float)
        else:
            dt = t - self._last_t
            if dt > 0.0:
                self.q_m, self.omega_m = _rk4_model_step(
                    self.q_m, self.omega_m, self.alpha_m, dt
                )

        self.alpha_m, _ = self._model_acceleration(t)

        q_m = self.q_m
        omega_m = self.omega_m
        alpha_m = self.alpha_m
        err_att = quat_error_vector(q_plant, q_m)
        err_rate = omega_plant - omega_m

        J = self.model.inertia
        tau_ff = J @ alpha_m + np.cross(omega_m, J @ omega_m)
        tau_fb = -self.kp_att * err_att - self.kd_att * err_rate
        torque_body = tau_ff + tau_fb

        self._last_t = t
        return np.zeros(3), torque_body


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=float)


class GeometricLQRController:
    """Stage 3: constant-gain geometric LQR on the SO(3) error state.

    Error state (body frame):
        e_theta = Log(q_des^-1 ⊗ q)   (SO(3) rotation vector, rad)
        e_omega = omega - omega_des   (rad/s)

    The constant gain is solved once from the continuous algebraic Riccati
    equation using the error dynamics linearized about a design operating
    angular rate `design_omega_rad_s` (including reference-rate and gyroscopic
    coupling terms). The controller applies full nonlinear inverse-dynamics
    feedforward plus LQR feedback; force commands are always zero.
    """

    def __init__(
        self,
        model: RigidBody6DOF,
        reference,
        q_diag: np.ndarray | list[float] = (5.0, 5.0, 5.0, 0.6, 0.6, 0.6),
        r_diag: np.ndarray | list[float] = (1.0, 1.0, 1.0),
        design_omega_rad_s: np.ndarray | list[float] = (0.0, 0.0, 0.0),
    ):
        self.model = model
        self.reference = reference
        self.q_diag = np.asarray(q_diag, dtype=float)
        self.r_diag = np.asarray(r_diag, dtype=float)
        self.design_omega_rad_s = np.asarray(design_omega_rad_s, dtype=float)

        J = model.inertia
        J_inv = model.inertia_inv
        w = self.design_omega_rad_s
        A = np.zeros((6, 6), dtype=float)
        A[0:3, 0:3] = -_skew(w)
        A[0:3, 3:6] = np.eye(3)
        A[3:6, 3:6] = -J_inv @ (_skew(w) @ J - _skew(J @ w))
        B = np.zeros((6, 3), dtype=float)
        B[3:6, :] = J_inv
        Q = np.diag(self.q_diag)
        R = np.diag(self.r_diag)
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.solve(R, B.T @ P)
        self.A_lin = A
        self.B_lin = B

    def __call__(self, t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, _, q, omega = unpack_state(x)
        ref = self.reference.sample(float(t))

        e_theta = quat_error_vector(q, ref.q)
        e_omega = omega - ref.omega
        err_state = np.concatenate([e_theta, e_omega])

        J = self.model.inertia
        tau_ff = J @ ref.omega_dot + np.cross(ref.omega, J @ ref.omega)
        u_lqr = -self.K @ err_state
        return np.zeros(3), tau_ff + u_lqr
