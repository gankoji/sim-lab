"""Unit quaternion utilities for 6-DOF rigid-body orientation.

Convention:
- Scalar-first: q = [qw, qx, qy, qz]
- Attitude represents body -> inertial rotation: v_inertial = R(q) @ v_body
"""

import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Return unit-length quaternion."""
    norm = np.linalg.norm(q)
    if norm == 0.0:
        raise ValueError("Cannot normalize zero-norm quaternion.")
    return q / norm


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Return conjugate (inverse for unit quaternions): [qw, -qx, -qy, -qz]."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 ⊗ q2 for scalar-first quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (body -> inertial) to 3x3 rotation matrix R."""
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def quat_derivative(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """Quaternion kinematics: q_dot = 0.5 * (q ⊗ [0, omega_body])."""
    omega_quat = np.array([0.0, omega_body[0], omega_body[1], omega_body[2]], dtype=float)
    return 0.5 * quat_multiply(q, omega_quat)


def quat_from_rotmat(R: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 body -> inertial rotation matrix to a unit quaternion."""
    R = np.asarray(R, dtype=float)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = np.array([
            0.25 * s,
            (R[2, 1] - R[1, 2]) / s,
            (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s,
        ], dtype=float)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([
            (R[2, 1] - R[1, 2]) / s,
            0.25 * s,
            (R[0, 1] + R[1, 0]) / s,
            (R[0, 2] + R[2, 0]) / s,
        ], dtype=float)
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([
            (R[0, 2] - R[2, 0]) / s,
            (R[0, 1] + R[1, 0]) / s,
            0.25 * s,
            (R[1, 2] + R[2, 1]) / s,
        ], dtype=float)
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([
            (R[1, 0] - R[0, 1]) / s,
            (R[0, 2] + R[2, 0]) / s,
            (R[1, 2] + R[2, 1]) / s,
            0.25 * s,
        ], dtype=float)
    return quat_normalize(q)


def quat_error(q: np.ndarray, q_des: np.ndarray) -> np.ndarray:
    """Shortest-path body-frame attitude error: q_err = q_des^-1 ⊗ q.

    When q = q_des ⊗ dq (small body-frame rotation dq ≈ [1, 0.5 * dtheta]),
    q_err_vec ≈ +0.5 * dtheta. Canonicalizing qw >= 0 enforces shortest path.
    """
    q_err = quat_multiply(quat_conjugate(quat_normalize(q_des)), quat_normalize(q))
    if q_err[0] < 0.0:
        q_err = -q_err
    return q_err


def quat_angle_error(q: np.ndarray, q_des: np.ndarray) -> float:
    """Scalar geodesic rotation angle (radians, in [0, pi]) between q and q_des."""
    q_err = quat_error(q, q_des)
    return float(2.0 * np.arctan2(np.linalg.norm(q_err[1:]), q_err[0]))


def quat_log(q: np.ndarray) -> np.ndarray:
    """Rotation vector Log(q) in radians (shortest path), length equal to rotation angle."""
    q_unit = quat_normalize(q)
    if q_unit[0] < 0.0:
        q_unit = -q_unit
    v = q_unit[1:]
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-14:
        return np.zeros(3, dtype=float)
    angle = 2.0 * np.arctan2(v_norm, q_unit[0])
    return (angle / v_norm) * v


def quat_error_vector(q: np.ndarray, q_des: np.ndarray) -> np.ndarray:
    """Body-frame SO(3) rotation-vector error from q_des to q: Log(q_des^-1 ⊗ q)."""
    return quat_log(quat_error(q, q_des))


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Build unit quaternion from rotation axis and angle (radians)."""
    axis = np.asarray(axis, dtype=float)
    axis_norm = np.linalg.norm(axis)
    if axis_norm == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    u = axis / axis_norm
    half = 0.5 * angle_rad
    return np.array([np.cos(half), *(np.sin(half) * u)], dtype=float)


def quat_to_euler_zyx(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion to intrinsic ZYX Euler angles [roll, pitch, yaw] (rad).

    Provided for human-readable logging and plotting only; dynamics never use Euler angles.
    """
    w, x, y, z = quat_normalize(q)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=float)
