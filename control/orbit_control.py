"""Prescribed two-body orbit transfer reference and tracking force controller."""

from dataclasses import dataclass

import numpy as np

from models.orbit import orbital_elements
from models.quaternions import quat_to_rotmat
from models.rigid_body_6dof import unpack_state
from models.rocket import R_EARTH


@dataclass(frozen=True)
class OrbitReferenceSample:
    t: float
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    radius: float
    phase: float


class SpiralOrbitReference:
    """Smooth quasi-circular equatorial spiral from one radius to another.

    Radius follows a smootherstep from ``r_start_m`` to ``r_end_m`` over
    ``[t_start_s, t_end_s]``; inertial phase advances at the local circular
    rate sqrt(mu / R(t)^3). At t >= t_end_s the reference holds the target
    circular orbit (continuing its phase around Earth).
    """

    def __init__(
        self,
        r_start_m: float,
        r_end_m: float,
        mu: float,
        t_end_s: float,
        t_start_s: float = 0.0,
        n_phase_grid: int = 12001,
    ):
        if t_end_s <= t_start_s:
            raise ValueError("t_end_s must be greater than t_start_s.")
        self.r_start_m = float(r_start_m)
        self.r_end_m = float(r_end_m)
        self.mu = float(mu)
        self.t_start_s = float(t_start_s)
        self.t_end_s = float(t_end_s)

        # Precompute inertial phase by integrating local circular angular rate.
        s_grid = np.linspace(0.0, 1.0, n_phase_grid)
        S = s_grid ** 3 * (10.0 - 15.0 * s_grid + 6.0 * s_grid ** 2)
        r_grid = self.r_start_m + (self.r_end_m - self.r_start_m) * S
        omega_grid = np.sqrt(self.mu / (r_grid ** 3))
        T = self.t_end_s - self.t_start_s
        phi_grid = np.concatenate([
            [0.0],
            np.cumsum(0.5 * (omega_grid[1:] + omega_grid[:-1]) * (T / (n_phase_grid - 1))),
        ])
        self._s_grid = s_grid
        self._phi_grid = phi_grid
        self.phi_end = float(phi_grid[-1])
        self.omega_end = float(omega_grid[-1])

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        r0 = np.array([self.r_start_m, 0.0, 0.0], dtype=float)
        v0 = np.array([0.0, np.sqrt(self.mu / self.r_start_m), 0.0], dtype=float)
        return r0, v0

    def sample(self, t: float) -> OrbitReferenceSample:
        t = float(t)
        T = self.t_end_s - self.t_start_s
        if t <= self.t_start_s:
            s = 0.0
            in_transfer = False
        elif t >= self.t_end_s:
            s = 1.0
            in_transfer = False
        else:
            s = (t - self.t_start_s) / T
            in_transfer = True

        if in_transfer:
            S = s ** 3 * (10.0 - 15.0 * s + 6.0 * s ** 2)
            S_d = 30.0 * s ** 2 * (1.0 - s) ** 2
            S_dd = 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s)
            R = self.r_start_m + (self.r_end_m - self.r_start_m) * S
            R_dot = (self.r_end_m - self.r_start_m) * S_d / T
            R_ddot = (self.r_end_m - self.r_start_m) * S_dd / (T ** 2)
            phi = float(np.interp(s, self._s_grid, self._phi_grid))
        else:
            R = self.r_start_m if t <= self.t_start_s else self.r_end_m
            R_dot = 0.0
            R_ddot = 0.0
            if t <= self.t_start_s:
                phi = float(np.sqrt(self.mu / R ** 3) * (t - self.t_start_s))
            else:
                phi = self.phi_end + self.omega_end * (t - self.t_end_s)

        omega_r = float(np.sqrt(self.mu / R ** 3))
        omega_dot = -1.5 * omega_r * R_dot / R
        c, sphi = float(np.cos(phi)), float(np.sin(phi))
        e_r = np.array([c, sphi, 0.0], dtype=float)
        e_t = np.array([-sphi, c, 0.0], dtype=float)
        r_ref = R * e_r
        v_ref = R_dot * e_r + R * omega_r * e_t
        a_r = R_ddot - R * omega_r ** 2
        a_t = R * omega_dot + 2.0 * R_dot * omega_r
        a_ref = a_r * e_r + a_t * e_t
        return OrbitReferenceSample(
            t=t,
            position=r_ref,
            velocity=v_ref,
            acceleration=a_ref,
            radius=R,
            phase=phi,
        )


class OrbitTrackingForceController:
    """Tracks the prescribed orbit with inertial acceleration feedback."""

    def __init__(
        self,
        model,
        reference: SpiralOrbitReference,
        kp_pos: float = 0.04,
        kd_pos: float = 0.4,
    ):
        self.model = model
        self.reference = reference
        self.kp_pos = float(kp_pos)
        self.kd_pos = float(kd_pos)

    def force_body(self, t: float, x: np.ndarray) -> np.ndarray:
        r, v, q, _ = unpack_state(np.asarray(x, dtype=float))
        ref = self.reference.sample(float(t))
        a_cmd = (
            ref.acceleration
            + self.kp_pos * (ref.position - r)
            + self.kd_pos * (ref.velocity - v)
        )
        gravity = -self.model.mu * r / (np.linalg.norm(r) ** 3)
        force_inertial = self.model.mass * (a_cmd - gravity)
        return quat_to_rotmat(q).T @ force_inertial


class OrbitAttitudeController:
    """Wraps a torque-only attitude controller and adds orbit-tracking thrust."""

    def __init__(self, attitude_controller, orbit_controller: OrbitTrackingForceController):
        self.attitude_controller = attitude_controller
        self.orbit_controller = orbit_controller

    def __call__(self, t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        force_body = self.orbit_controller.force_body(t, x)
        _, torque_body = self.attitude_controller(t, x)
        return force_body, torque_body


def evaluate_orbit_kpis(t: np.ndarray, x: np.ndarray, reference: SpiralOrbitReference) -> dict[str, float]:
    """Final orbital elements relative to the prescribed target orbit + tracking error."""
    t_arr = np.asarray(t, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    r_arr = x_arr[:, 0:3]
    v_arr = x_arr[:, 3:6]
    elems = orbital_elements(r_arr[-1], v_arr[-1], reference.mu)
    a_final = float(elems["a"])
    e_final = float(elems["e"])

    target_radius = reference.r_end_m
    pos_err_sq = []
    for ti, ri in zip(t_arr[::max(1, len(t_arr) // 1200)], r_arr[::max(1, len(t_arr) // 1200)]):
        ref = reference.sample(float(ti))
        pos_err_sq.append(float(np.sum((ri - ref.position) ** 2)))
    rms_pos = float(np.sqrt(np.mean(pos_err_sq))) if pos_err_sq else 0.0
    return {
        "orbit_final_altitude_km": (a_final - R_EARTH) / 1000.0,
        "orbit_target_altitude_km": (target_radius - R_EARTH) / 1000.0,
        "orbit_target_altitude_err_km": abs(a_final - target_radius) / 1000.0,
        "orbit_final_eccentricity": e_final,
        "orbit_tracking_rms_m": rms_pos,
    }
