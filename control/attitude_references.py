"""Smooth attitude reference trajectories for optical pointing experiments.

The circular scan reference points the body +Z optical boresight at an inertial
target direction during an acquisition phase, then smoothly enters a conical
scan: the boresight moves around the target on a cone of half-angle ``alpha``
while the target traces a circle of angular radius ``alpha`` in the sensor
frame at constant scan rate strongly after the ramp.

Reference geometry (all body axes expressed in the R0 fixed-pointing frame):
    R_rel = Rz(phi) @ Ry(-alpha_eff) @ Rz(-phi)
    R_des = R0 @ R_rel
so the inertial target direction in the body/sensor frame is exactly
    s_B = [sin(alpha_eff) cos(phi), sin(alpha_eff) sin(phi), cos(alpha_eff)].
"""

from dataclasses import dataclass

import numpy as np

from models.optical_sensor import off_axis_angle, sensor_azimuth, target_direction_body
from models.quaternions import (
    quat_angle_error,
    quat_conjugate,
    quat_from_axis_angle,
    quat_from_rotmat,
    quat_multiply,
    quat_normalize,
)


@dataclass(frozen=True)
class AttitudeReferenceSample:
    """Desired attitude, body rate/acceleration, and scan geometry at time t."""

    t: float
    q: np.ndarray
    omega: np.ndarray
    omega_dot: np.ndarray
    cone_half_angle: float
    scan_phase: float


def _orthonormal_target_frame(
    target_direction_inertial: np.ndarray,
    roll_reference_inertial: np.ndarray | None,
) -> np.ndarray:
    """Build fixed-pointing R0 = [x_body, y_body, z_body=target] in inertial axes."""
    u = np.asarray(target_direction_inertial, dtype=float)
    u = u / np.linalg.norm(u)

    if roll_reference_inertial is None:
        # Deterministic fallback: use the inertial axis least aligned with u.
        basis = np.eye(3)
        candidates = [b for b in basis if abs(np.dot(b, u)) < 0.9]
        a = candidates[0] if candidates else basis[0]
    else:
        a = np.asarray(roll_reference_inertial, dtype=float)

    x0 = a - np.dot(a, u) * u
    if np.linalg.norm(x0) < 1e-10:
        raise ValueError("roll_reference_inertial must not be parallel to target direction.")
    x0 = x0 / np.linalg.norm(x0)
    y0 = np.cross(u, x0)
    return np.column_stack([x0, y0, u])


def _smootherstep(s: float) -> tuple[float, float, float]:
    """Smootherstep S(s)=s^3(10-15s+6s^2) and its first two derivatives."""
    s = float(np.clip(s, 0.0, 1.0))
    S = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
    S_d = 30.0 * s * s * (1.0 - s) * (1.0 - s)
    S_dd = 60.0 * s * (1.0 - s) * (1.0 - 2.0 * s)
    return S, S_d, S_dd


class CircularScanReference:
    """Point at an inertial target, then smoothly trace a circular scan around it.

    Timeline:
        [0, t_point_s]: hold fixed-pointing attitude at the target.
        [t_point_s, t_point_s + t_ramp_s]: smootherstep ramp of scan cone angle
            and scan angular rate (C2 continuous at both ends).
        [t_point_s + t_ramp_s, inf): steady cone scan at scan_period_s,
            with the target displaying uniform circular motion in the sensor frame.
    """

    def __init__(
        self,
        target_direction_inertial: np.ndarray | list[float],
        scan_half_angle_deg: float = 5.0,
        scan_period_s: float = 20.0,
        t_point_s: float = 10.0,
        t_ramp_s: float = 5.0,
        roll_reference_inertial: np.ndarray | list[float] | None = (1.0, 0.0, 0.0),
    ):
        target = np.asarray(target_direction_inertial, dtype=float)
        target = target / np.linalg.norm(target)
        if scan_period_s <= 0.0 or t_ramp_s <= 0.0 or t_point_s < 0.0:
            raise ValueError("scan_period_s and t_ramp_s must be positive; t_point_s >= 0.")

        self.target_direction_inertial = target
        self.scan_half_angle_rad = float(np.deg2rad(scan_half_angle_deg))
        self.scan_half_angle_deg = float(scan_half_angle_deg)
        self.scan_rate_rad_s = float(2.0 * np.pi / scan_period_s)
        self.scan_period_s = float(scan_period_s)
        self.t_point_s = float(t_point_s)
        self.t_ramp_s = float(t_ramp_s)
        self.t_scan_start_s = float(t_point_s + t_ramp_s)

        R0 = _orthonormal_target_frame(target, roll_reference_inertial)
        self.q_fixed_point = quat_from_rotmat(R0)
        self.R0 = R0
        self.q0 = self.q_fixed_point
        self.roll_reference_inertial = (
            None if roll_reference_inertial is None
            else np.asarray(roll_reference_inertial, dtype=float)
        )

    def sample(self, t: float) -> AttitudeReferenceSample:
        """Evaluate reference attitude, body rate, and body acceleration at t."""
        t = float(t)
        if t <= self.t_point_s:
            s = 0.0
            in_ramp = False
        elif t >= self.t_scan_start_s:
            s = 1.0
            in_ramp = False
        else:
            s = (t - self.t_point_s) / self.t_ramp_s
            in_ramp = True

        S, S_d, S_dd = _smootherstep(s)
        if in_ramp:
            alpha = self.scan_half_angle_rad * S
            alpha_dot = self.scan_half_angle_rad * S_d / self.t_ramp_s
            alpha_ddot = self.scan_half_angle_rad * S_dd / (self.t_ramp_s ** 2)
        else:
            alpha = self.scan_half_angle_rad * S
            alpha_dot = 0.0
            alpha_ddot = 0.0

        if t <= self.t_point_s:
            phi = 0.0
            phi_dot = 0.0
            phi_ddot = 0.0
        elif in_ramp:
            # Integral of smootherstep S(tau) from 0 to s: s^4 * (2.5 - 3s + s^2)
            phi = self.scan_rate_rad_s * self.t_ramp_s * (s ** 4) * (2.5 - 3.0 * s + s * s)
            phi_dot = self.scan_rate_rad_s * S
            phi_ddot = self.scan_rate_rad_s * S_d / self.t_ramp_s
        else:
            phi = self.scan_rate_rad_s * (t - self.t_point_s - 0.5 * self.t_ramp_s)
            phi_dot = self.scan_rate_rad_s
            phi_ddot = 0.0

        # Desired attitude: R_des = R0 @ Rz(phi) @ Ry(-alpha) @ Rz(-phi)
        qz_pos = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), phi)
        qy_neg = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), -alpha)
        qz_neg = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), -phi)
        q_rel = quat_multiply(qz_pos, quat_multiply(qy_neg, qz_neg))
        q_des = quat_normalize(quat_multiply(self.q0, q_rel))

        # Body angular velocity/acceleration from the R0-frame relative rotation.
        c = np.cos(alpha)
        sn = np.sin(alpha)
        cphi = np.cos(phi)
        sphi = np.sin(phi)
        s_B = np.array([sn * cphi, sn * sphi, c], dtype=float)
        e_z = np.array([0.0, 0.0, 1.0], dtype=float)
        n = np.array([sphi, -cphi, 0.0], dtype=float)
        u = s_B - e_z

        omega = u * phi_dot + n * alpha_dot

        s_alpha = np.array([c * cphi, c * sphi, -sn], dtype=float)
        s_phi = np.array([-sn * sphi, sn * cphi, 0.0], dtype=float)
        e_r = np.array([cphi, sphi, 0.0], dtype=float)
        u_dot = alpha_dot * s_alpha + phi_dot * s_phi
        n_dot = phi_dot * e_r
        omega_dot = (
            u_dot * phi_dot + u * phi_ddot + n_dot * alpha_dot + n * alpha_ddot
        )

        return AttitudeReferenceSample(
            t=t,
            q=q_des,
            omega=omega,
            omega_dot=omega_dot,
            cone_half_angle=float(alpha),
            scan_phase=float(phi),
        )


def _slerp_quat(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    """Shortest-path spherical linear interpolation between unit quaternions."""
    q0 = quat_normalize(np.asarray(q0, dtype=float))
    q1 = quat_normalize(np.asarray(q1, dtype=float))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    u = float(np.clip(u, 0.0, 1.0))
    if dot > 1.0 - 1e-9:
        return quat_normalize((1.0 - u) * q0 + u * q1)
    theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    s = np.sin(theta)
    return quat_normalize(
        (np.sin((1.0 - u) * theta) / s) * q0 + (np.sin(u * theta) / s) * q1
    )


class MultiStarDitherReference:
    """Sequence of multiple star-shot acquisitions with circular dither scans.

    Timeline per star shot:
      - Star 0 starts with a fixed center-pointing acquisition hold.
      - Smooth ramp up to a circular dither of half-angle ``scan_half_angle``
        and angular rate ``2*pi / scan_period`` around the star.
      - Steady dither hold.
      - Smooth ramp back down to center pointing.
      - Smooth quaternion slew to the next star center (between shots).
    The final shot ends at center pointing after its dither ramp-down.
    """

    def __init__(
        self,
        star_directions_inertial: np.ndarray | list[list[float]],
        scan_half_angle_deg: float = 5.0,
        scan_period_s: float = 12.0,
        t_acquire_s: float = 10.0,
        t_ramp_s: float = 3.0,
        t_dither_s: float = 180.0,
        t_slew_s: float = 12.0,
        t_final_hold_s: float = 8.0,
        roll_reference_inertial: np.ndarray | list[float] | None = (1.0, 0.0, 0.0),
    ):
        stars = np.asarray(star_directions_inertial, dtype=float)
        if stars.ndim != 2 or stars.shape[1] != 3 or stars.shape[0] == 0:
            raise ValueError("star_directions_inertial must be an array of shape (N, 3).")
        stars = stars / np.linalg.norm(stars, axis=1, keepdims=True)
        if scan_period_s <= 0.0 or t_ramp_s <= 0.0:
            raise ValueError("scan_period_s and t_ramp_s must be positive.")

        self.star_directions_inertial = stars
        self.n_stars = int(stars.shape[0])
        self.scan_half_angle_deg = float(scan_half_angle_deg)
        self.scan_half_angle_rad = float(np.deg2rad(scan_half_angle_deg))
        self.scan_period_s = float(scan_period_s)
        self.scan_rate_rad_s = float(2.0 * np.pi / scan_period_s)
        self.t_acquire_s = float(t_acquire_s)
        self.t_ramp_s = float(t_ramp_s)
        self.t_dither_s = float(t_dither_s)
        self.t_slew_s = float(t_slew_s)
        self.t_final_hold_s = float(t_final_hold_s)
        self.roll_reference_inertial = (
            None if roll_reference_inertial is None
            else np.asarray(roll_reference_inertial, dtype=float)
        )

        self.q_centers: list[np.ndarray] = []
        for k in range(self.n_stars):
            R0 = _orthonormal_target_frame(stars[k], self.roll_reference_inertial)
            qk = quat_from_rotmat(R0)
            if k > 0 and float(np.dot(qk, self.q_centers[-1])) < 0.0:
                qk = -qk
            self.q_centers.append(quat_normalize(qk))

        self.dither_segments: list[dict[str, float | int]] = []
        self.slew_segments: list[dict[str, float | int]] = []
        self.star_center_times: list[float] = []
        t_curr = 0.0
        dither_total = self.t_ramp_s + self.t_dither_s + self.t_ramp_s
        for k in range(self.n_stars):
            if k == 0:
                t_curr = self.t_acquire_s
            seg_start = t_curr
            seg = {
                "star_index": k,
                "t_start": seg_start,
                "t_dither_start": seg_start + self.t_ramp_s,
                "t_dither_end": seg_start + self.t_ramp_s + self.t_dither_s,
                "t_end": seg_start + dither_total,
            }
            self.dither_segments.append(seg)
            self.star_center_times.append(seg_start)
            t_curr = float(seg["t_end"])
            if k < self.n_stars - 1:
                slew = {
                    "star_from": k,
                    "star_to": k + 1,
                    "t_start": t_curr,
                    "t_end": t_curr + self.t_slew_s,
                }
                self.slew_segments.append(slew)
                t_curr = float(slew["t_end"])
        self.t_total = float(t_curr + self.t_final_hold_s)

    def _dither_quaternion(self, k: int, tau: float) -> np.ndarray:
        T = self.t_ramp_s
        t_hold = self.t_dither_s
        if tau <= 0.0:
            return self.q_centers[k].copy()
        if tau < T:
            s = tau / T
            S, _, _ = _smootherstep(s)
            alpha = self.scan_half_angle_rad * S
            phi = self.scan_rate_rad_s * T * (s ** 4) * (2.5 - 3.0 * s + s * s)
        elif tau <= T + t_hold:
            alpha = self.scan_half_angle_rad
            phi = 0.5 * self.scan_rate_rad_s * T + self.scan_rate_rad_s * (tau - T)
        elif tau < 2.0 * T + t_hold:
            u = (tau - T - t_hold) / T
            S, _, _ = _smootherstep(u)
            alpha = self.scan_half_angle_rad * (1.0 - S)
            phi = (
                0.5 * self.scan_rate_rad_s * T
                + self.scan_rate_rad_s * t_hold
                + self.scan_rate_rad_s * T * (u - (u ** 4) * (2.5 - 3.0 * u + u * u))
            )
        else:
            return self.q_centers[k].copy()

        qz_pos = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), phi)
        qy_neg = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), -alpha)
        qz_neg = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), -phi)
        q_rel = quat_multiply(qz_pos, quat_multiply(qy_neg, qz_neg))
        return quat_normalize(quat_multiply(self.q_centers[k], q_rel))

    def quaternion_at(self, t: float) -> np.ndarray:
        t = float(t)
        if t <= 0.0:
            return self.q_centers[0].copy()
        if t >= self.t_total:
            return self.q_centers[-1].copy()
        if t < self.star_center_times[0]:
            return self.q_centers[0].copy()

        for k, seg in enumerate(self.dither_segments):
            if t <= float(seg["t_end"]):
                return self._dither_quaternion(k, t - float(seg["t_start"]))
            if k < len(self.slew_segments):
                slew = self.slew_segments[k]
                if t <= float(slew["t_end"]):
                    u = (t - float(slew["t_start"])) / self.t_slew_s
                    S, _, _ = _smootherstep(u)
                    return _slerp_quat(self.q_centers[k], self.q_centers[k + 1], S)
        return self.q_centers[-1].copy()

    def _omega_at(self, t: float, h: float) -> np.ndarray:
        q_p = self.quaternion_at(t + h)
        q_m = self.quaternion_at(t - h)
        q_0 = self.quaternion_at(t)
        q_dot = (q_p - q_m) / (2.0 * h)
        w_quat = quat_multiply(quat_conjugate(q_0), q_dot)
        return 2.0 * w_quat[1:]

    def _cone_state_at(self, t: float) -> tuple[float, float]:
        for k, seg in enumerate(self.dither_segments):
            if float(seg["t_start"]) <= t <= float(seg["t_end"]):
                tau = t - float(seg["t_start"])
                T = self.t_ramp_s
                t_hold = self.t_dither_s
                if tau < T:
                    s = tau / T
                    S, _, _ = _smootherstep(s)
                    alpha = self.scan_half_angle_rad * S
                    phi = self.scan_rate_rad_s * T * (s ** 4) * (2.5 - 3.0 * s + s * s)
                elif tau <= T + t_hold:
                    alpha = self.scan_half_angle_rad
                    phi = 0.5 * self.scan_rate_rad_s * T + self.scan_rate_rad_s * (tau - T)
                elif tau < 2.0 * T + t_hold:
                    u = (tau - T - t_hold) / T
                    S, _, _ = _smootherstep(u)
                    alpha = self.scan_half_angle_rad * (1.0 - S)
                    phi = (
                        0.5 * self.scan_rate_rad_s * T
                        + self.scan_rate_rad_s * t_hold
                        + self.scan_rate_rad_s * T * (u - (u ** 4) * (2.5 - 3.0 * u + u * u))
                    )
                else:
                    alpha, phi = 0.0, 0.0
                return float(alpha), float(phi)
        return 0.0, 0.0

    def sample(self, t: float) -> AttitudeReferenceSample:
        t = float(t)
        h = 5e-4
        q = self.quaternion_at(t)
        omega = self._omega_at(t, h)
        omega_dot = (self._omega_at(t + h, h) - self._omega_at(t - h, h)) / (2.0 * h)
        alpha, phi = self._cone_state_at(t)
        return AttitudeReferenceSample(
            t=t,
            q=q,
            omega=omega,
            omega_dot=omega_dot,
            cone_half_angle=alpha,
            scan_phase=phi,
        )

    def star_index_at(self, t: float) -> int:
        t = float(t)
        if t < self.star_center_times[0]:
            return 0
        for k, seg in enumerate(self.dither_segments):
            if t <= float(seg["t_end"]):
                return k
            if k < len(self.slew_segments):
                slew = self.slew_segments[k]
                if t <= float(slew["t_end"]):
                    mid = 0.5 * (float(slew["t_start"]) + float(slew["t_end"]))
                    return k if t < mid else k + 1
        return self.n_stars - 1

    def target_direction_at(self, t: float) -> np.ndarray:
        return self.star_directions_inertial[self.star_index_at(t)]


def evaluate_multistar_dither_kpis(
    t: np.ndarray,
    x: np.ndarray,
    reference: MultiStarDitherReference,
) -> dict[str, float]:
    """Optical KPIs across all star-shot acquisitions and steady dither windows."""
    t_arr = np.asarray(t, dtype=float)
    q_arr = np.asarray(x, dtype=float)[:, 6:10]

    center_errors = []
    radius_errs = []
    azimuth_errs = []
    for seg in reference.dither_segments:
        k = int(seg["star_index"])
        star = reference.star_directions_inertial[k]
        idx_center = int(np.argmin(np.abs(t_arr - float(seg["t_start"]))))
        q_c = q_arr[idx_center]
        s_B_c = target_direction_body(q_c, star)
        center_errors.append(float(np.rad2deg(off_axis_angle(s_B_c))))

        mask = (
            (t_arr >= float(seg["t_dither_start"]) - 1e-9)
            & (t_arr <= float(seg["t_dither_end"]) + 1e-9)
        )
        for ti, qi in zip(t_arr[mask], q_arr[mask]):
            ref = reference.sample(float(ti))
            s_B = target_direction_body(qi, star)
            radius_errs.append(float(np.rad2deg(off_axis_angle(s_B))) - reference.scan_half_angle_deg)
            dpsi = (sensor_azimuth(s_B) - ref.scan_phase + np.pi) % (2.0 * np.pi) - np.pi
            azimuth_errs.append(float(np.rad2deg(dpsi)))

    return {
        "star_shot_count": float(reference.n_stars),
        "star_shot_center_err_max_deg": float(np.max(center_errors)),
        "dither_radius_err_rms_deg": float(np.sqrt(np.mean(np.square(radius_errs)))),
        "dither_azimuth_err_rms_deg": float(np.sqrt(np.mean(np.square(azimuth_errs)))),
    }


def _trapezoid(y: np.ndarray, t: np.ndarray) -> float:
    if len(t) < 2:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))


def evaluate_performance_kpis(
    t: np.ndarray,
    x: np.ndarray,
    torque_act: np.ndarray,
    reference: CircularScanReference,
) -> dict[str, float]:
    """Collect temporal error norms and L2/L1 control-effort KPIs.

    Error norms use the geodesic attitude-error magnitude ||e(t)|| in degrees:
        L-inf = max_t ||e(t)||
        L-1   = integral ||e(t)|| dt
        L-2   = sqrt(integral ||e(t)||^2 dt)
    Control effort uses body torque magnitude ||tau(t)||:
        L-2 energy = integral ||tau(t)||^2 dt   [N^2 m^2 s]
        L-2 norm   = sqrt(integral ||tau(t)||^2 dt)
        L-1 effort = integral ||tau(t)|| dt
        peak torque = max_t ||tau(t)||
    """
    t_arr = np.asarray(t, dtype=float)
    q_arr = np.asarray(x, dtype=float)[:, 6:10]
    err_deg = np.array([
        np.rad2deg(quat_angle_error(qi, reference.sample(float(ti)).q))
        for ti, qi in zip(t_arr, q_arr)
    ])
    tau = np.asarray(torque_act, dtype=float)
    tau_norm = np.linalg.norm(tau, axis=1)
    intervals = np.diff(t_arr)
    if len(tau_norm) == len(intervals):
        control_energy = float(np.sum(tau_norm ** 2 * intervals))
        control_l1 = float(np.sum(tau_norm * intervals))
    else:
        control_energy = _trapezoid(tau_norm ** 2, t_arr[:len(tau_norm)])
        control_l1 = _trapezoid(tau_norm, t_arr[:len(tau_norm)])
    return {
        "att_error_linf_deg": float(np.max(err_deg)),
        "att_error_l1_deg_s": _trapezoid(err_deg, t_arr),
        "att_error_l2_deg_sqrt_s": float(np.sqrt(max(_trapezoid(err_deg ** 2, t_arr), 0.0))),
        "control_energy_l2_n2m2s": control_energy,
        "control_effort_l2_nm_sqrt_s": float(np.sqrt(max(control_energy, 0.0))),
        "control_effort_l1_nms": control_l1,
        "peak_torque_nm": float(np.max(tau_norm)) if len(tau_norm) else 0.0,
    }


def evaluate_optical_scan_kpis(t: np.ndarray, x: np.ndarray, reference: CircularScanReference) -> dict[str, float]:
    """Compute acquisition and steady-scan sensor tracking KPIs from a trajectory."""
    t_arr = np.asarray(t, dtype=float)
    q_arr = np.asarray(x, dtype=float)[:, 6:10]
    target = reference.target_direction_inertial

    beta = np.empty(len(t_arr), dtype=float)
    psi = np.empty(len(t_arr), dtype=float)
    att_err = np.empty(len(t_arr), dtype=float)
    phase_err = np.empty(len(t_arr), dtype=float)

    for i, (ti, qi) in enumerate(zip(t_arr, q_arr)):
        ref = reference.sample(float(ti))
        s_B = target_direction_body(qi, target)
        beta[i] = off_axis_angle(s_B)
        psi[i] = sensor_azimuth(s_B)
        att_err[i] = quat_angle_error(qi, ref.q)
        dpsi = (psi[i] - ref.scan_phase + np.pi) % (2.0 * np.pi) - np.pi
        phase_err[i] = abs(dpsi)

    idx_point = int(np.argmin(np.abs(t_arr - reference.t_point_s)))
    scan_mask = t_arr >= reference.t_scan_start_s

    if not np.any(scan_mask):
        scan_att_rms = scan_att_max = radius_rms = azimuth_rms = float("nan")
    else:
        scan_att_rms = float(np.sqrt(np.mean(att_err[scan_mask] ** 2)))
        scan_att_max = float(np.max(att_err[scan_mask]))
        radius_rms = float(np.sqrt(np.mean((beta[scan_mask] - reference.scan_half_angle_rad) ** 2)))
        azimuth_rms = float(np.sqrt(np.mean(phase_err[scan_mask] ** 2)))

    return {
        "acq_err_at_t_point_deg": float(np.rad2deg(beta[idx_point])),
        "scan_att_err_rms_deg": float(np.rad2deg(scan_att_rms)),
        "scan_att_err_max_deg": float(np.rad2deg(scan_att_max)),
        "scan_radius_err_rms_deg": float(np.rad2deg(radius_rms)),
        "scan_azimuth_err_rms_deg": float(np.rad2deg(azimuth_rms)),
    }
