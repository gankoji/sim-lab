"""Track D experiment: earth-orbit raising with a conventional rocket.

Starting from a 400 km circular equatorial orbit, maximize the final osculating
apoapsis radius over a fixed 600 s horizon while sweeping an upper bound on the
terminal orbital eccentricity ``e_f <= e_max``. The vehicle is the
:class:`models.rocket.ConventionalRocket` in its planar equatorial slice:

    - single main-engine thrust axis along body +x (throttle in [0, 1]),
    - z-axis reaction torque (normalized to the model's torque limit),
    - propellant mass depletion at finite Isp,
    - Earth two-body gravity (no atmosphere / oblateness).

The problem is transcribed with ``spectral.ocp.solve_ocp`` on Chebyshev-Gauss-
Lobatto nodes and solved with SLSQP. For each eccentricity cap the optimizer
trades apoapsis gain against orbit circularity; the active cap binds as
``e_f = e_max`` and lower caps force more circular, lower-apoapsis departures.

Run from the repository root::

    .venv\\Scripts\\python.exe -m experiments.ocp.orbit_raising
    .venv\\Scripts\\python.exe -m experiments.ocp.orbit_raising --N 16 --save --plot
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy import __version__ as scipy_version

from models.orbit import eccentricity_vector, orbital_elements
from models.rocket import ConventionalRocket, R_EARTH
from spectral.ocp import OCPProblem, solve_ocp
from spectral.quadrature import cheb

# ---------------------------------------------------------------------------
# Vehicle, orbit, and nondimensionalisation constants
# ---------------------------------------------------------------------------

ROCKET = ConventionalRocket()
R0 = R_EARTH + 400.0e3            # initial 400 km circular orbit radius [m]
MU = ROCKET.mu
V0 = float(np.sqrt(MU / R0))       # circular speed at R0 [m/s]
T0 = R0 / V0                       # orbital time scale [s]
N0 = 1.0 / T0                      # initial mean motion [rad/s]
A_SCALE = V0 / T0                  # acceleration scale [m/s^2]
T_ATT = float(np.sqrt(ROCKET.inertia[2, 2] / ROCKET.max_torque[2]))
ALPHA_THRUST = ROCKET.max_thrust / (ROCKET.mass_initial * A_SCALE)
MDOT_HAT = ROCKET.max_mass_flow_rate / ROCKET.mass_initial
M_DRY_HAT = ROCKET.mass_dry / ROCKET.mass_initial
OMEGA0_HAT = N0 * T_ATT
DEFAULT_HORIZON = 600.0
DEFAULT_E_CAPS = (0.02, 0.04, 0.06, 0.08, 0.12, 0.20)


def scaled_planar_dynamics(t: float, y: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Pure scaled equatorial rocket dynamics for the spectral transcription.

    Scaled state ``y = [rx/R0, ry/R0, vx/V0, vy/V0, theta,
    omega_z*T_att, m/m0]`` and controls ``u = [throttle, tau_z/tau_max_z]``.
    Time is physical seconds.
    """
    rx, ry, vx, vy, theta, omega_hat, m_hat = y
    throttle = float(u[0])
    tau_norm = float(u[1])

    r2 = rx * rx + ry * ry
    r3 = r2 * np.sqrt(r2)
    c = float(np.cos(theta))
    s = float(np.sin(theta))

    thrust_factor = ALPHA_THRUST * throttle / max(float(m_hat), 1e-12)
    ax = (-rx / r3 + thrust_factor * c) / T0
    ay = (-ry / r3 + thrust_factor * s) / T0

    return np.array(
        [
            vx / T0,
            vy / T0,
            ax,
            ay,
            omega_hat / T_ATT,
            tau_norm / T_ATT,
            -MDOT_HAT * throttle,
        ],
        dtype=float,
    )


def scaled_to_physical_state(y: np.ndarray) -> np.ndarray:
    """Map scaled planar state back to SI [rx, ry, vx, vy, theta, omega_z, m]."""
    out = np.asarray(y, dtype=float).copy()
    out[0:2] *= R0
    out[2:4] *= V0
    out[5] /= T_ATT
    out[6] *= ROCKET.mass_initial
    return out


def orbit_elements_from_scaled(y: np.ndarray) -> dict[str, float]:
    """Compute physical orbital elements from a scaled planar state."""
    r = y[0:2] * R0
    v = y[2:4] * V0
    return orbital_elements(r, v, MU)


def initial_scaled_state() -> np.ndarray:
    """Initial circular orbit at periapsis +x, velocity +y, thrust axis +y."""
    return np.array(
        [1.0, 0.0, 0.0, 1.0, 0.5 * np.pi, OMEGA0_HAT, 1.0],
        dtype=float,
    )


def ballistic_initial_guess(N: int, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact circular ballistic orbit as a warm-startable initial guess."""
    _, tau = cheb(N, ascending=True)
    t = 0.5 * horizon * (tau + 1.0)
    phi = N0 * t
    y = np.zeros((N + 1, 7), dtype=float)
    y[:, 0] = np.cos(phi)
    y[:, 1] = np.sin(phi)
    y[:, 2] = -np.sin(phi)
    y[:, 3] = np.cos(phi)
    y[:, 4] = 0.5 * np.pi + phi
    y[:, 5] = OMEGA0_HAT
    y[:, 6] = 1.0
    u = np.zeros((N + 1, 2), dtype=float)
    u[:, 0] = 0.05
    u[:, 1] = 0.0
    return y, u


def build_problem(e_max: float | None, horizon: float) -> OCPProblem:
    """Create pure-function OCP for one eccentricity cap (None = unconstrained)."""

    def terminal_inequality(yf: np.ndarray, tf: float) -> float:
        if e_max is None:
            return 1.0
        # Use e^2 <= e_max^2 to stay smooth at e = 0.
        e = orbit_elements_from_scaled(yf)["e"]
        return float(e_max**2 - e**2)

    def terminal_cost(yf: np.ndarray, tf: float) -> float:
        elems = orbit_elements_from_scaled(yf)
        return -float(elems["ra"] / R0)

    return OCPProblem(
        dynamics=scaled_planar_dynamics,
        running_cost=lambda t, y, u: 0.0,
        x0=initial_scaled_state(),
        t0=0.0,
        tf=float(horizon),
        n_controls=2,
        terminal_cost=terminal_cost,
        terminal_inequalities=terminal_inequality if e_max is not None else None,
        state_bounds=[(None, None)] * 6 + [(M_DRY_HAT, None)],
        control_bounds=[(0.0, 1.0), (-1.0, 1.0)],
    )


# ---------------------------------------------------------------------------
# Model/slice consistency sanity check
# ---------------------------------------------------------------------------

def verify_planar_slice() -> None:
    """Confirm planar RHS is an exact slice of the full 3D rocket RHS."""
    theta = 0.73
    omega_z = 0.004
    mass = 820.0
    throttle = 0.61
    tau_z = 12.5
    r = np.array([R0, 0.0, 0.0])
    v = np.array([0.0, V0, 0.0])
    q = np.array([np.cos(0.5 * theta), 0.0, 0.0, np.sin(0.5 * theta)])
    x_full = np.concatenate([r, v, q, [0.0, 0.0, omega_z], [mass]])
    x_planar = np.array([R0, 0.0, 0.0, V0, theta, omega_z, mass])

    dx_full = ROCKET.rhs(0.0, x_full, throttle, np.array([0.0, 0.0, tau_z]))
    dx_planar = ROCKET.planar_rhs(0.0, x_planar, throttle, tau_z)

    theta_dot_full = 2.0 * (q[0] * dx_full[9] - q[3] * dx_full[6])
    checks = [
        np.allclose(dx_full[0:2], dx_planar[0:2], rtol=1e-12, atol=1e-12),
        np.allclose(dx_full[3:5], dx_planar[2:4], rtol=1e-12, atol=1e-12),
        np.allclose(dx_full[12], dx_planar[5], rtol=1e-12, atol=1e-12),
        np.allclose(theta_dot_full, dx_planar[4], rtol=1e-12, atol=1e-12),
        np.allclose(dx_full[13], dx_planar[6], rtol=1e-12, atol=1e-12),
    ]
    if not all(checks):
        raise AssertionError("Planar rocket slice disagrees with full 3D model.")
    print("[PASS] Planar equatorial slice matches full 3D ConventionalRocket RHS.")


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

def run_orbit_raising(
    N: int = 16,
    horizon: float = DEFAULT_HORIZON,
    e_caps: tuple[float, ...] = DEFAULT_E_CAPS,
    maxiter: int = 500,
    ftol: float = 1e-8,
    verbose: bool = True,
) -> dict:
    """Solve unconstrained orbit raise then sweep terminal eccentricity caps."""
    opts = {"maxiter": maxiter, "ftol": ftol, "disp": False}

    def solve_case(label: str, e_max: float | None, x_init: np.ndarray, u_init: np.ndarray):
        t_start = time.perf_counter()
        res = solve_ocp(
            build_problem(e_max, horizon),
            N,
            x_init=x_init,
            u_init=u_init,
            options=opts,
        )
        wall = time.perf_counter() - t_start
        elems = orbit_elements_from_scaled(res.x[-1])
        final_mass = float(res.x[-1, 6] * ROCKET.mass_initial)
        dv_used = float(ROCKET.exhaust_velocity * np.log(ROCKET.mass_initial / final_mass))
        physical = scaled_to_physical_state(res.x[-1])
        physical_u = res.u.copy()
        physical_u[:, 1] *= ROCKET.max_torque[2]
        return {
            "label": label,
            "e_max": e_max,
            "success": bool(res.success),
            "message": str(res.message),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "wall_time_s": float(wall),
            "constraint_violation": float(res.constraint_violation),
            "cost": float(res.cost),
            "final_e": float(elems["e"]),
            "final_a": float(elems["a"]),
            "final_rp": float(elems["rp"]),
            "final_ra": float(elems["ra"]),
            "final_mass": final_mass,
            "propellant_used": float(ROCKET.mass_initial - final_mass),
            "rocket_dv_used": dv_used,
            "res": res,
            "physical_final": physical,
            "physical_controls": physical_u,
        }

    cases: list[dict] = []
    x_guess, u_guess = ballistic_initial_guess(N, horizon)

    # Unconstrained case establishes a strong warm start for the capped sweep.
    unconstrained = solve_case("unconstrained", None, x_guess, u_guess)
    cases.append(unconstrained)
    x_guess, u_guess = unconstrained["res"].x.copy(), unconstrained["res"].u.copy()

    for e_cap in sorted(e_caps, reverse=True):
        case = solve_case(f"e_max={e_cap:.3f}", float(e_cap), x_guess, u_guess)
        cases.append(case)
        if case["success"]:
            x_guess, u_guess = case["res"].x.copy(), case["res"].u.copy()

    if verbose:
        _print_summary(cases, N, horizon, maxiter, ftol)

    return {
        "N": N,
        "horizon": horizon,
        "maxiter": maxiter,
        "ftol": ftol,
        "cases": cases,
    }


def _print_summary(cases: list[dict], N: int, horizon: float, maxiter: int, ftol: float) -> None:
    print("\n=== Conventional rocket orbit raising: maximize apoapsis vs. eccentricity cap ===")
    print(
        f"Initial orbit: circular, altitude={ (R0 - R_EARTH)/1e3:.1f} km, "
        f"r0={R0/1e3:.1f} km, v0={V0/1e3:.4f} km/s, period={2*np.pi*T0:.1f} s"
    )
    print(
        f"Rocket: m0={ROCKET.mass_initial:.0f} kg, m_dry={ROCKET.mass_dry:.0f} kg, "
        f"Isp={ROCKET.isp:.0f} s, T_max={ROCKET.max_thrust:.0f} N, "
        f"tau_max_z={ROCKET.max_torque[2]:.0f} N m, horizon={horizon:.0f} s, N={N}"
    )
    print(
        f"{'e_cap':>12} | {'ok':>3} | {'e_f':>8} | {'a_alt(km)':>10} | "
        f"{'rp_alt(km)':>10} | {'ra_alt(km)':>10} | {'m_f(kg)':>8} | "
        f"{'dv(m/s)':>8} | {'nit':>4} | {'nfev':>6} | {'viol':>8} | {'wall(s)':>7}"
    )
    print("-" * 127)
    for c in cases:
        a_alt = (c["final_a"] - R_EARTH) / 1e3
        rp_alt = (c["final_rp"] - R_EARTH) / 1e3
        ra_alt = (c["final_ra"] - R_EARTH) / 1e3
        cap_label = "none" if c["e_max"] is None else f"{c['e_max']:.3f}"
        print(
            f"{cap_label:>12} | {str(c['success'])[0]:>3} | {c['final_e']:>8.5f} | "
            f"{a_alt:>10.1f} | {rp_alt:>10.1f} | {ra_alt:>10.1f} | "
            f"{c['final_mass']:>8.1f} | {c['rocket_dv_used']:>8.1f} | "
            f"{c['nit']:>4d} | {c['nfev']:>6d} | "
            f"{c['constraint_violation']:>8.1e} | {c['wall_time_s']:>7.2f}"
        )
    print("\nMetadata:")
    print(f"  git_sha: {_git_sha()}")
    print(
        f"  solver: SLSQP (maxiter={maxiter}, ftol={ftol:g}), "
        f"CGL N={N}, horizon={horizon:g} s"
    )
    print(f"  host: {_host_summary()}")


def _git_sha() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _host_summary() -> str:
    return (
        f"{platform.node()} | {platform.platform()} | "
        f"{platform.processor() or platform.machine()} | "
        f"Python {platform.python_version()}, NumPy {np.__version__}, "
        f"SciPy {scipy_version}"
    )


# ---------------------------------------------------------------------------
# Optional plotting / saving
# ---------------------------------------------------------------------------

def _orbit_polygon(r: np.ndarray, v: np.ndarray, n_pts: int = 260) -> tuple[np.ndarray, np.ndarray] | None:
    elems = orbital_elements(r, v, MU)
    if not np.isfinite(elems["a"]):
        return None
    a = elems["a"]
    e = elems["e"]
    evec = eccentricity_vector(r, v, MU)
    argp = float(np.arctan2(evec[1], evec[0])) if e > 1e-12 else 0.0
    p = a * (1.0 - e * e)
    nu = np.linspace(0.0, 2.0 * np.pi, n_pts)
    rr = p / (1.0 + e * np.cos(nu))
    x = rr * np.cos(argp + nu)
    y = rr * np.sin(argp + nu)
    return x, y


def plot_summary(data: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = data["cases"]
    capped = sorted([c for c in cases if c["e_max"] is not None], key=lambda c: c["e_max"])
    unc = next(c for c in cases if c["e_max"] is None)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # 1) Tradeoff: apoapsis / periapsis altitude and final e vs e cap.
    ax = axes[0]
    caps = [c["e_max"] for c in capped]
    ra_alt = [(c["final_ra"] - R_EARTH) / 1e3 for c in capped]
    rp_alt = [(c["final_rp"] - R_EARTH) / 1e3 for c in capped]
    ef = [c["final_e"] for c in capped]
    ax.plot(caps, ra_alt, "o-", color="tab:blue", label="apoapsis altitude")
    ax.plot(caps, rp_alt, "s-", color="tab:green", label="periapsis altitude")
    ax.axhline((unc["final_ra"] - R_EARTH) / 1e3, color="tab:blue", ls="--", alpha=0.55,
               label="unconstrained apoapsis")
    ax.set_xlabel("eccentricity cap $e_{max}$")
    ax.set_ylabel("altitude [km]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="center right")
    ax2 = ax.twinx()
    ax2.plot(caps, ef, "o:", color="tab:red", label="achieved $e_f$")
    ax2.plot(caps, caps, "k--", lw=0.8, alpha=0.4)
    ax2.set_ylabel("terminal eccentricity $e_f$", color="tab:red")
    ax2.tick_params(axis="y", colors="tab:red")
    ax2.set_ylim(0.0, max(caps) * 1.15)
    ax2.grid(False)

    # 2) Final osculating orbits around Earth for selected cases.
    ax = axes[1]
    earth = plt.Circle((0.0, 0.0), R_EARTH / 1e3, color="tab:blue", alpha=0.18, ec="tab:blue")
    ax.add_patch(earth)
    init_r = R0 / 1e3 * np.cos(np.linspace(0, 2 * np.pi, 260))
    init_y = R0 / 1e3 * np.sin(np.linspace(0, 2 * np.pi, 260))
    ax.plot(init_r, init_y, "--", color="gray", lw=1.0, label="initial 400 km orbit")
    selected = []
    for target in (0.02, 0.08, 0.20):
        match = min(capped, key=lambda c: abs(c["e_max"] - target))
        if match not in selected:
            selected.append(match)
    selected.append(unc)
    palette = ["tab:purple", "#0f766e", "tab:orange", "tab:red"]
    for c, color in zip(selected, palette):
        r = c["physical_final"][0:2]
        v = c["physical_final"][2:4]
        poly = _orbit_polygon(r, v)
        if poly is not None:
            label = "unconstrained" if c["e_max"] is None else f"$e_{{max}}={c['e_max']:.2f}$"
            ax.plot(poly[0] / 1e3, poly[1] / 1e3, color=color, lw=1.4, label=label)
            ax.plot(r[0] / 1e3, r[1] / 1e3, "o", color=color, ms=3.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("inertial x [km]")
    ax.set_ylabel("inertial y [km]")
    ax.set_title("Final osculating orbits (Earth at focus)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    # 3) Representative controls for e_max = 0.08.
    ax = axes[2]
    rep = next((c for c in capped if abs(c["e_max"] - 0.08) < 1e-9), capped[len(capped) // 2])
    t = rep["res"].t
    throttle = rep["res"].u[:, 0]
    torque_nm = rep["physical_controls"][:, 1]
    ax.plot(t, throttle, color="tab:blue", lw=1.6, label="throttle")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("throttle [0, 1]", color="tab:blue")
    ax.tick_params(axis="y", colors="tab:blue")
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(t, torque_nm, color="tab:red", lw=1.4, ls="--", label="$\\tau_z$")
    ax2.set_ylabel("body z torque [N m]", color="tab:red")
    ax2.tick_params(axis="y", colors="tab:red")
    ax2.grid(False)
    ax.set_title(f"Controls, $e_{{max}}={rep['e_max']:.2f}$")

    fig.suptitle("Conventional Rocket Orbit Raising via Pseudospectral OCP", fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_results(data: dict, out_dir: Path) -> dict[str, str]:
    """Save summary JSON + compact trajectories under ``$SIM_DATA_DIR``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_cases = []
    arrays = {}
    for i, c in enumerate(data["cases"]):
        summary_cases.append(
            {
                k: v
                for k, v in c.items()
                if k not in ("res", "physical_final", "physical_controls")
            }
        )
        key = f"case_{i}"
        arrays[f"{key}_t"] = c["res"].t
        arrays[f"{key}_x_scaled"] = c["res"].x
        arrays[f"{key}_u_normalized"] = c["res"].u
        arrays[f"{key}_x_physical_final"] = c["physical_final"]
    arrays["e_caps"] = np.array(
        [np.nan if c["e_max"] is None else c["e_max"] for c in data["cases"]]
    )

    summary = {
        "git_sha": _git_sha(),
        "solver": {
            "name": "SLSQP",
            "maxiter": data["maxiter"],
            "ftol": data["ftol"],
            "N": data["N"],
            "horizon_s": data["horizon"],
        },
        "host": {
            "machine": platform.node(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy_version,
        },
        "rocket": {
            "mass_initial": ROCKET.mass_initial,
            "mass_dry": ROCKET.mass_dry,
            "isp": ROCKET.isp,
            "max_thrust": ROCKET.max_thrust,
            "max_torque": ROCKET.max_torque.tolist(),
            "inertia_diag": np.diag(ROCKET.inertia).tolist(),
            "mu": ROCKET.mu,
        },
        "initial_orbit": {
            "altitude_km": (R0 - R_EARTH) / 1e3,
            "radius_km": R0 / 1e3,
            "circular_speed_km_s": V0 / 1e3,
            "period_s": 2.0 * np.pi * T0,
        },
        "cases": summary_cases,
    }

    json_path = out_dir / "orbit_raising_summary.json"
    npz_path = out_dir / "orbit_raising_trajectories.npz"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(npz_path, **arrays)
    return {"summary": str(json_path), "trajectories": str(npz_path)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track D: conventional rocket orbit raising with eccentricity sweep."
    )
    parser.add_argument("--N", type=int, default=16, help="CGL polynomial degree (default 16).")
    parser.add_argument(
        "--horizon",
        type=float,
        default=DEFAULT_HORIZON,
        help="Fixed horizon in seconds (default 600).",
    )
    parser.add_argument(
        "--e-caps",
        type=str,
        default=",".join(str(x) for x in DEFAULT_E_CAPS),
        help="Comma-separated terminal eccentricity caps.",
    )
    parser.add_argument("--max-iter", type=int, default=500, help="SLSQP maxiter.")
    parser.add_argument("--ftol", type=float, default=1e-8, help="SLSQP ftol.")
    parser.add_argument("--save", action="store_true", help="Save JSON/NPZ under $SIM_DATA_DIR/runs.")
    parser.add_argument("--plot", action="store_true", help="Save summary PNG under the run directory.")
    args = parser.parse_args()

    verify_planar_slice()
    e_caps = tuple(float(s) for s in args.e_caps.split(",") if s.strip())
    data = run_orbit_raising(
        N=args.N,
        horizon=args.horizon,
        e_caps=e_caps,
        maxiter=args.max_iter,
        ftol=args.ftol,
    )

    if args.save or args.plot:
        data_root = Path(os.environ["SIM_DATA_DIR"])
        run_dir = data_root / "runs" / f"orbit_raising_N{args.N}_{int(time.time())}"
        saved = save_results(data, run_dir)
        print(f"\nSaved summary: {saved['summary']}")
        print(f"Saved trajectories: {saved['trajectories']}")
        if args.plot:
            plot_path = run_dir / "orbit_raising_summary.png"
            plot_summary(data, plot_path)
            print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
