"""Pure two-body orbital-elements utilities (elliptical orbits)."""

from __future__ import annotations

import numpy as np


def specific_energy(r: np.ndarray, v: np.ndarray, mu: float) -> float:
    """Specific orbital energy epsilon = v^2/2 - mu/r [J/kg]."""
    r_arr = np.asarray(r, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    return float(0.5 * np.dot(v_arr, v_arr) - mu / np.linalg.norm(r_arr))


def eccentricity_vector(r: np.ndarray, v: np.ndarray, mu: float) -> np.ndarray:
    """Laplace-Runge-Lenz eccentricity vector (points to periapsis)."""
    r_arr = np.asarray(r, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    r_norm = float(np.linalg.norm(r_arr))
    v_sq = float(np.dot(v_arr, v_arr))
    rv = float(np.dot(r_arr, v_arr))
    return ((v_sq - mu / r_norm) * r_arr - rv * v_arr) / mu


def orbital_elements(r: np.ndarray, v: np.ndarray, mu: float) -> dict[str, float]:
    """Compute classical two-body elements for a bound elliptical orbit.

    Returns a dict with ``energy``, ``a``, ``e``, ``rp`` (periapsis radius),
    and ``ra`` (apoapsis radius). For non-bound states ``a``, ``rp``, and
    ``ra`` are returned as ``nan`` while ``energy`` and ``e`` remain defined.
    """
    r_arr = np.asarray(r, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    energy = specific_energy(r_arr, v_arr, mu)
    e_vec = eccentricity_vector(r_arr, v_arr, mu)
    e = float(np.linalg.norm(e_vec))
    if energy >= 0.0:
        return {
            "energy": energy,
            "a": float("nan"),
            "e": e,
            "rp": float("nan"),
            "ra": float("nan"),
        }
    a = -mu / (2.0 * energy)
    p = a * (1.0 - e * e)
    rp = p / (1.0 + e) if e > 0.0 else a
    ra = p / (1.0 - e) if e < 1.0 else float("inf")
    return {"energy": energy, "a": a, "e": e, "rp": rp, "ra": ra}


def circular_orbit_state(
    radius: float,
    mu: float,
    plane: str = "xy",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (r0, v0) for a prograde circular orbit of given radius.

    ``plane='xy'`` places r0 along +x and v0 along +y (equatorial prograde).
    ``plane='xz'`` places r0 along +x and v0 along +z.
    """
    r0 = np.array([radius, 0.0, 0.0], dtype=float)
    v_c = float(np.sqrt(mu / radius))
    if plane == "xy":
        v0 = np.array([0.0, v_c, 0.0], dtype=float)
    elif plane == "xz":
        v0 = np.array([0.0, 0.0, v_c], dtype=float)
    else:
        raise ValueError("plane must be 'xy' or 'xz'.")
    return r0, v0
