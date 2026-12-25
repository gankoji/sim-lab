"""Geometry for a body-fixed optical sensor (pinhole camera) and star target.

Convention:
- Boresight is body +Z. Sensor image x/y axes are body +X/+Y.
- ``target_direction_inertial`` is the unit direction to a far-field target
  (e.g. a star or fixed point in inertial space) from the spacecraft.
- ``direction_body = R(q)^T @ target_direction_inertial`` is the target
  direction expressed in the spacecraft/camera frame.
"""

import numpy as np

from models.quaternions import quat_to_rotmat


BORESIGHT_BODY = np.array([0.0, 0.0, 1.0], dtype=float)


def target_direction_body(q: np.ndarray, target_direction_inertial: np.ndarray) -> np.ndarray:
    """Return unit target direction in the body (sensor) frame."""
    target = np.asarray(target_direction_inertial, dtype=float)
    target = target / np.linalg.norm(target)
    R = quat_to_rotmat(q)
    return R.T @ target


def boresight_inertial(q: np.ndarray, boresight_body: np.ndarray = BORESIGHT_BODY) -> np.ndarray:
    """Return unit sensor boresight direction in the inertial frame."""
    axis = np.asarray(boresight_body, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return quat_to_rotmat(q) @ axis


def off_axis_angle(direction_body: np.ndarray, boresight_body: np.ndarray = BORESIGHT_BODY) -> float:
    """Angle (radians) between target direction and sensor boresight."""
    d = np.asarray(direction_body, dtype=float)
    d = d / np.linalg.norm(d)
    axis = np.asarray(boresight_body, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return float(np.arccos(np.clip(np.dot(d, axis), -1.0, 1.0)))


def sensor_azimuth(direction_body: np.ndarray) -> float:
    """Target azimuth (radians) in the sensor +X/+Y image plane about +Z boresight."""
    d = np.asarray(direction_body, dtype=float)
    return float(np.arctan2(d[1], d[0]))


def pinhole_normalized(direction_body: np.ndarray) -> np.ndarray:
    """Ideal normalized pinhole image coordinates [x/z, y/z] for the +Z boresight."""
    d = np.asarray(direction_body, dtype=float)
    if d[2] <= 1e-9:
        raise ValueError("Target is behind or on the optical focal plane (z <= 0).")
    return np.array([d[0] / d[2], d[1] / d[2]], dtype=float)
