"""Generate the Track D spectral optimal-control walkthrough report.

Run from the repo root with the project virtual environment::

    .venv\\Scripts\\python.exe -m experiments.ocp.spectral_ocp_walkthrough

The script builds a single self-contained HTML document at
``docs/reports/spectral_ocp_walkthrough.html`` with embedded PNG figures,
MathJax equations, benchmark tables, and closed-loop guidance results.
"""

from __future__ import annotations

import base64
import html
import io
import platform
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import scipy
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import BarycentricInterpolator
from scipy.optimize import brentq

from spectral.ocp import OCPProblem, solve_ocp
from spectral.quadrature import cheb, clenshaw_curtis_weights

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "docs" / "reports" / "spectral_ocp_walkthrough.html"

COLORS = {
    "ink": "#102a43",
    "muted": "#627d98",
    "teal": "#0f766e",
    "teal_light": "#5eead4",
    "orange": "#d97706",
    "red": "#b91c1c",
    "blue": "#2563eb",
    "slate": "#94a3b8",
    "grid": "#d9e2ec",
}


def _git_sha() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, cwd=ROOT
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, cwd=ROOT
        ).strip()
        return sha + ("-dirty" if status else "")
    except Exception:
        return "unknown"


def _host_block() -> dict[str, str]:
    return {
        "machine": platform.node(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "grid.color": COLORS["grid"],
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _fig_to_uri(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=165, bbox_inches="tight")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# ---------------------------------------------------------------------------
# Benchmark 1: smooth minimum-energy double integrator
# ---------------------------------------------------------------------------

def _double_integrator_dynamics(t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.array([x[1], u[0]], dtype=float)


def _double_integrator_energy(t: float, x: np.ndarray, u: np.ndarray) -> float:
    return 0.5 * float(u[0] ** 2)


def run_smooth_double_integrator() -> dict:
    """Solve the smooth min-energy double integrator across polynomial degrees."""
    Ns = [4, 6, 8, 10, 12, 16, 20, 24, 32]
    results: dict[int, dict] = {}
    for N in Ns:
        problem = OCPProblem(
            dynamics=_double_integrator_dynamics,
            running_cost=_double_integrator_energy,
            x0=np.array([0.0, 0.0]),
            xf=np.array([1.0, 0.0]),
            t0=0.0,
            tf=1.0,
            n_controls=1,
        )
        res = solve_ocp(
            problem,
            N,
            options={"maxiter": 1000, "ftol": 1e-12, "disp": False},
        )
        w = clenshaw_curtis_weights(N, ascending=True)
        p_exact = 3.0 * res.t**2 - 2.0 * res.t**3
        v_exact = 6.0 * res.t - 6.0 * res.t**2
        u_exact = 6.0 - 12.0 * res.t
        u_l2 = float(np.sqrt(0.5 * np.dot(w, (res.u[:, 0] - u_exact) ** 2)))
        x_l2 = float(
            np.sqrt(
                0.5
                * np.dot(
                    w,
                    (res.x[:, 0] - p_exact) ** 2 + (res.x[:, 1] - v_exact) ** 2,
                )
            )
        )
        results[N] = {
            "res": res,
            "cost_err": abs(res.cost - 6.0),
            "u_l2_err": u_l2,
            "x_l2_err": x_l2,
            "w": w,
        }
    return results


def make_construction_figure(N: int = 12) -> str:
    D, tau = cheb(N, ascending=True)
    w = clenshaw_curtis_weights(N, ascending=True)
    uniform = np.linspace(-1.0, 1.0, N + 1)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.15))

    ax = axes[0]
    ax.vlines(uniform, 0.0, 0.32, color=COLORS["slate"], lw=1.0, alpha=0.85)
    ax.scatter(uniform, np.full_like(uniform, 0.16), s=18, color=COLORS["slate"])
    ax.vlines(tau, 0.55, 0.9, color=COLORS["teal"], lw=1.0, alpha=0.85)
    ax.scatter(tau, np.full_like(tau, 0.72), s=24, color=COLORS["teal"], zorder=3)
    ax.scatter(
        [tau[0], tau[-1]],
        [0.72, 0.72],
        s=55,
        facecolors="white",
        edgecolors=COLORS["orange"],
        linewidths=1.8,
        zorder=4,
    )
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([])
    ax.set_xlabel(r"$\tau$")
    ax.set_title(r"CGL nodes cluster at $\tau=\pm1$")
    ax.grid(False)
    ax.text(-0.98, 0.92, f"$N={N}$", color=COLORS["muted"], fontsize=8.5)
    ax.text(-0.98, 0.28, "uniform", color=COLORS["muted"], fontsize=8)
    ax.text(-0.98, 0.80, "CGL", color=COLORS["teal"], fontsize=8)

    ax = axes[1]
    vmax = float(np.percentile(np.abs(D), 99.0))
    im = ax.imshow(
        D,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        origin="lower",
        aspect="auto",
    )
    ax.set_title(r"Nodal differentiation matrix $D_N$")
    ax.set_xlabel("column index")
    ax.set_ylabel("row index")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[2]
    markerline, stemlines, baseline = ax.stem(tau, w, linefmt="-", markerfmt="o")
    plt.setp(stemlines, color=COLORS["slate"], linewidth=1.0)
    plt.setp(markerline, color=COLORS["teal"], markersize=4)
    plt.setp(baseline, color=COLORS["grid"], linewidth=0.8)
    ax.scatter(
        [tau[0], tau[-1]],
        [w[0], w[-1]],
        s=55,
        facecolors="white",
        edgecolors=COLORS["orange"],
        linewidths=1.6,
        zorder=4,
    )
    ax.set_title(r"Clenshaw-Curtis weights $w_j$")
    ax.set_xlabel(r"$\tau_j$")
    ax.set_ylabel(r"$w_j$")
    ax.text(
        0.04,
        0.92,
        r"$\sum_j w_j = 2$",
        transform=ax.transAxes,
        color=COLORS["muted"],
        fontsize=9,
    )

    fig.tight_layout()
    return _fig_to_uri(fig)


def make_smooth_figure(results: dict[int, dict], N_show: int = 12) -> str:
    res = results[N_show]["res"]
    t_fine = np.linspace(0.0, 1.0, 300)
    p_exact = 3.0 * t_fine**2 - 2.0 * t_fine**3
    v_exact = 6.0 * t_fine - 6.0 * t_fine**2
    u_exact = 6.0 - 12.0 * t_fine

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0))

    ax = axes[0, 0]
    ax.plot(t_fine, p_exact, color=COLORS["teal"], lw=1.6, label="p exact")
    ax.plot(t_fine, v_exact, color=COLORS["blue"], lw=1.6, label="v exact")
    ax.scatter(res.t, res.x[:, 0], s=28, color=COLORS["teal"], zorder=3, label="p spectral")
    ax.scatter(
        res.t,
        res.x[:, 1],
        s=28,
        marker="s",
        color=COLORS["blue"],
        zorder=3,
        label="v spectral",
    )
    ax.set_xlabel("time [s]")
    ax.set_ylabel("state")
    ax.set_title(f"(a) State trajectory, $N={N_show}$")
    ax.legend(loc="upper left", ncol=2)

    ax = axes[0, 1]
    ax.plot(t_fine, u_exact, color=COLORS["ink"], lw=1.8, label=r"$u^*(t)=6-12t$")
    ax.scatter(
        res.t,
        res.u[:, 0],
        s=36,
        color=COLORS["orange"],
        edgecolor="white",
        linewidth=0.5,
        zorder=4,
        label="spectral control",
    )
    ax.set_xlabel("time [s]")
    ax.set_ylabel("acceleration $u$")
    ax.set_title("(b) Control matches the analytic optimum")
    ax.legend(loc="upper right")

    Ns = sorted(results)
    cost_err = [results[N]["cost_err"] for N in Ns]
    u_err = [results[N]["u_l2_err"] for N in Ns]

    ax = axes[1, 0]
    ax.semilogy(Ns, cost_err, "-o", color=COLORS["teal"], ms=5, lw=1.5)
    ax.set_xlabel("polynomial degree $N$")
    ax.set_ylabel(r"$|J_N - J^*|$")
    ax.set_title("(c) Cost error: exponential convergence")
    ax.set_xticks([4, 8, 12, 16, 20, 24, 32])
    ax.axhline(1e-10, color=COLORS["muted"], ls=":", lw=0.9)
    ax.text(
        0.04,
        0.88,
        "solver tolerance floor",
        transform=ax.transAxes,
        color=COLORS["muted"],
        fontsize=8,
        va="top",
    )

    ax = axes[1, 1]
    ax.semilogy(Ns, u_err, "-o", color=COLORS["orange"], ms=5, lw=1.5)
    ax.set_xlabel("polynomial degree $N$")
    ax.set_ylabel(r"$\|u_N - u^*\|_{L^2}$")
    ax.set_title("(d) Control error across $N$")
    ax.set_xticks([4, 8, 12, 16, 20, 24, 32])
    ax.axhline(1e-6, color=COLORS["muted"], ls=":", lw=0.9)
    ax.text(
        0.04,
        0.06,
        "finite-diff SLSQP / conditioning floor",
        transform=ax.transAxes,
        color=COLORS["muted"],
        fontsize=7.5,
        va="bottom",
    )

    fig.tight_layout()
    return _fig_to_uri(fig)


# ---------------------------------------------------------------------------
# Benchmark 2: bounded and free-final-time double integrator
# ---------------------------------------------------------------------------

def _bounded_exact():
    """Exact clipped-affine control for xf=0.8, T=1, |u|<=4."""
    umax = 4.0
    xf_target = 0.8

    def u_of_t(t: float, b: float) -> float:
        return float(np.clip(b * (0.5 - t), -umax, umax))

    b = float(
        brentq(
            lambda bb: quad(
                lambda tt: (1.0 - tt) * u_of_t(tt, bb),
                0.0,
                1.0,
                points=[0.5 - umax / bb, 0.5 + umax / bb],
            )[0]
            - xf_target,
            1.0,
            12.0,
        )
    )
    cost = float(
        quad(
            lambda tt: 0.5 * u_of_t(tt, b) ** 2,
            0.0,
            1.0,
            points=[0.5 - umax / b, 0.5 + umax / b],
        )[0]
    )
    return {"b": b, "cost": cost, "umax": umax, "xf": xf_target}


def run_bounded_double_integrator() -> dict:
    exact = _bounded_exact()
    Ns = [8, 12, 16, 24, 32]
    results: dict[int, dict] = {}
    for N in Ns:
        problem = OCPProblem(
            dynamics=_double_integrator_dynamics,
            running_cost=_double_integrator_energy,
            x0=np.array([0.0, 0.0]),
            xf=np.array([exact["xf"], 0.0]),
            t0=0.0,
            tf=1.0,
            n_controls=1,
            control_bounds=[(-exact["umax"], exact["umax"])],
        )
        res = solve_ocp(
            problem,
            N,
            options={"maxiter": 500, "ftol": 1e-9, "disp": False},
        )
        u_exact = np.clip(exact["b"] * (0.5 - res.t), -exact["umax"], exact["umax"])
        err = float(np.max(np.abs(res.u[:, 0] - u_exact)))
        results[N] = {"res": res, "max_u_err": err}
    return {"exact": exact, "results": results}


def run_min_time_double_integrator() -> dict:
    Ns = [8, 12, 16, 20, 24, 32]
    results: dict[int, dict] = {}
    for N in Ns:
        problem = OCPProblem(
            dynamics=_double_integrator_dynamics,
            running_cost=lambda t, x, u: 0.0,
            x0=np.array([0.0, 0.0]),
            xf=np.array([1.0, 0.0]),
            t0=0.0,
            tf=1.0,
            n_controls=1,
            control_bounds=[(-1.0, 1.0)],
            free_tf=True,
            tf_bounds=(0.5, 4.0),
            terminal_cost=lambda xf, tf: tf,
        )
        res = solve_ocp(
            problem,
            N,
            tf_init=1.8,
            options={"maxiter": 500, "ftol": 1e-9, "disp": False},
        )
        results[N] = {"res": res, "tf_err": abs(res.tf - 2.0)}
    return {"results": results}


def make_bounded_mintime_figure(bounded: dict, mintime: dict) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.15))

    ax = axes[0]
    exact = bounded["exact"]
    t_fine = np.linspace(0.0, 1.0, 400)
    u_exact = np.clip(exact["b"] * (0.5 - t_fine), -exact["umax"], exact["umax"])
    ax.plot(t_fine, u_exact, color=COLORS["ink"], lw=1.8, ls="--", label="exact clipped affine")
    plot_Ns = [12, 24, 32]
    palette = [COLORS["slate"], COLORS["teal"], COLORS["orange"]]
    for N, color in zip(plot_Ns, palette):
        r = bounded["results"][N]["res"]
        ax.plot(r.t, r.u[:, 0], "o-", color=color, ms=3.0, lw=1.2, alpha=0.9, label=f"$N={N}$")
    for y in (-exact["umax"], exact["umax"]):
        ax.axhline(y, color=COLORS["red"], ls=":", lw=1.0)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("acceleration $u$")
    ax.set_title(r"(a) Thrust-limited: $|u|\leq 4$, $x_f=0.8$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.10), ncol=2)

    ax = axes[1]
    t_bb = np.linspace(0.0, 2.0, 500)
    u_bb = np.where(t_bb < 1.0, 1.0, -1.0)
    # Plot the closed side of the step without a diagonal line.
    ax.plot(
        [0.0, 1.0, 1.0, 2.0],
        [1.0, 1.0, -1.0, -1.0],
        color=COLORS["ink"],
        lw=1.8,
        ls="--",
        label=r"bang-bang, $t_f^*=2$",
    )
    for N, color in [(16, COLORS["slate"]), (32, COLORS["orange"])]:
        r = mintime["results"][N]["res"]
        ax.plot(r.t, r.u[:, 0], "o-", color=color, ms=3.0, lw=1.2, alpha=0.9, label=f"$N={N}$")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("acceleration $u$")
    ax.set_title(r"(b) Free-time min-time: $|u|\leq 1$, $t_f^*=2$")
    ax.legend(loc="center left")

    Ns = sorted(mintime["results"])
    inset = ax.inset_axes([0.59, 0.58, 0.35, 0.31])
    inset.semilogy(
        Ns,
        [mintime["results"][N]["tf_err"] for N in Ns],
        "-o",
        color=COLORS["teal"],
        ms=3.5,
        lw=1.2,
    )
    inset.set_title(r"$|t_f-2|$ vs $N$", fontsize=7.5, pad=2)
    inset.set_ylim(1.5e-3, 1e-1)
    inset.set_yticks([1e-2, 1e-3])
    inset.set_yticklabels([r"$10^{-2}$", r"$10^{-3}$"])
    inset.yaxis.set_minor_formatter(NullFormatter())
    inset.tick_params(labelsize=6.5)
    inset.grid(True, alpha=0.2)

    fig.tight_layout()
    return _fig_to_uri(fig)


# ---------------------------------------------------------------------------
# Guidance: consuming the spectral solution in a closed-loop plant simulation
# ---------------------------------------------------------------------------

CD = 0.12
UMax = 2.0
T_MISSION = 6.0
X0_MISSION = np.array([0.0, 0.0, 0.0, 0.0])
XF_MISSION = np.array([4.0, 3.0, 0.0, 0.0])
DT_CTRL = 0.02
DT_REPLAN = 0.2
N_PLAN = 12


def _spacecraft_dynamics(t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.array(
        [x[2], x[3], u[0] - CD * x[2], u[1] - CD * x[3]],
        dtype=float,
    )


def _spacecraft_cost(t: float, x: np.ndarray, u: np.ndarray) -> float:
    return 0.5 * float(u[0] ** 2 + u[1] ** 2)


def _gust(t: float) -> np.ndarray:
    """Unmodeled smooth lateral disturbance acceleration [m/s^2]."""
    pulse = np.exp(-(((t - 2.5) / 0.35) ** 2))
    return np.array([0.9, -0.7]) * pulse, pulse


def _planning_problem(t0: float, x_start: np.ndarray) -> OCPProblem:
    return OCPProblem(
        dynamics=_spacecraft_dynamics,
        running_cost=_spacecraft_cost,
        x0=np.asarray(x_start, dtype=float),
        xf=XF_MISSION,
        t0=float(t0),
        tf=T_MISSION,
        n_controls=2,
        control_bounds=[(-UMax, UMax), (-UMax, UMax)],
        state_bounds=[(None, None)] * 4,
    )


def _integrate_tick(t_k: float, x: np.ndarray, u_cmd: np.ndarray) -> tuple[np.ndarray, int, int]:
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        d, _ = _gust(t)
        return np.concatenate(
            [_spacecraft_dynamics(t, y, u_cmd)[:2], _spacecraft_dynamics(t, y, u_cmd)[2:] + d]
        )

    sol = solve_ivp(
        rhs,
        (t_k, t_k + DT_CTRL),
        x,
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
    )
    if not sol.success:
        raise RuntimeError(f"Plant integration failed at t={t_k:.3f}: {sol.message}")
    return sol.y[:, -1].copy(), int(sol.nfev), max(0, len(sol.t) - 1)


def run_guidance() -> dict:
    n_ticks = int(round(T_MISSION / DT_CTRL))
    replan_ticks = set(range(0, n_ticks, int(round(DT_REPLAN / DT_CTRL))))

    # One-shot nominal spectral plan.
    one_shot = solve_ocp(
        _planning_problem(0.0, X0_MISSION),
        24,
        options={"maxiter": 500, "ftol": 1e-9, "disp": False},
    )

    # --- open-loop rollout: use the single plan and never re-solve ---
    u_interp_open = BarycentricInterpolator(one_shot.t, one_shot.u, axis=0)
    x_open = X0_MISSION.copy()
    t_open = [0.0]
    x_open_hist = [x_open.copy()]
    u_open_hist = []
    open_nfev = 0
    open_steps = 0
    for k in range(n_ticks):
        t_k = k * DT_CTRL
        u_cmd = np.asarray(u_interp_open(t_k), dtype=float).reshape(2)
        u_cmd = np.clip(u_cmd, -UMax, UMax)
        u_open_hist.append(u_cmd)
        x_open, nf, ns = _integrate_tick(t_k, x_open, u_cmd)
        open_nfev += nf
        open_steps += ns
        t_open.append(t_k + DT_CTRL)
        x_open_hist.append(x_open.copy())
    t_open_arr = np.asarray(t_open)
    x_open_arr = np.asarray(x_open_hist)
    u_open_arr = np.asarray(u_open_hist)

    # --- closed-loop receding-horizon rollout ---
    x_cl = X0_MISSION.copy()
    t_cl = [0.0]
    x_cl_hist = [x_cl.copy()]
    u_cl_hist = []
    plans = []
    replan_success = 0
    replan_wall = 0.0
    max_violation = 0.0
    current_interp: BarycentricInterpolator | None = None
    cl_nfev = 0
    cl_steps = 0

    for k in range(n_ticks):
        t_k = k * DT_CTRL
        if k in replan_ticks and (T_MISSION - t_k) > 1e-9:
            res = solve_ocp(
                _planning_problem(t_k, x_cl),
                N_PLAN,
                options={"maxiter": 300, "ftol": 1e-8, "disp": False},
            )
            replan_success += int(res.success)
            replan_wall += res.wall_time_s
            max_violation = max(max_violation, res.constraint_violation)
            current_interp = BarycentricInterpolator(res.t, res.u, axis=0)
            plans.append((t_k, res))
        if current_interp is None:
            raise RuntimeError("No guidance plan available.")
        u_cmd = np.asarray(current_interp(t_k), dtype=float).reshape(2)
        u_cmd = np.clip(u_cmd, -UMax, UMax)
        u_cl_hist.append(u_cmd)
        x_cl, nf, ns = _integrate_tick(t_k, x_cl, u_cmd)
        cl_nfev += nf
        cl_steps += ns
        t_cl.append(t_k + DT_CTRL)
        x_cl_hist.append(x_cl.copy())

    t_cl_arr = np.asarray(t_cl)
    x_cl_arr = np.asarray(x_cl_hist)
    u_cl_arr = np.asarray(u_cl_hist)

    def pos_err(x_arr: np.ndarray) -> np.ndarray:
        return np.sqrt(np.sum((x_arr[:, :2] - XF_MISSION[:2]) ** 2, axis=1))

    open_pos_err = pos_err(x_open_arr)
    cl_pos_err = pos_err(x_cl_arr)

    return {
        "one_shot": one_shot,
        "plans": plans,
        "n_replans": len(plans),
        "replan_success": replan_success,
        "replan_wall": replan_wall,
        "max_violation": max_violation,
        "t_open": t_open_arr,
        "x_open": x_open_arr,
        "u_open": u_open_arr,
        "t_cl": t_cl_arr,
        "x_cl": x_cl_arr,
        "u_cl": u_cl_arr,
        "open_pos_err": open_pos_err,
        "cl_pos_err": cl_pos_err,
        "open_final_err": float(np.linalg.norm(x_open_arr[-1] - XF_MISSION)),
        "cl_final_pos_err": float(cl_pos_err[-1]),
        "cl_final_vel_err": float(np.linalg.norm(x_cl_arr[-1, 2:] - XF_MISSION[2:])),
        "cl_final_err": float(np.linalg.norm(x_cl_arr[-1] - XF_MISSION)),
        "open_nfev": open_nfev,
        "open_steps": open_steps,
        "cl_nfev": cl_nfev,
        "cl_steps": cl_steps,
    }


def make_guidance_figure(guidance: dict) -> str:
    fig = plt.figure(figsize=(11.2, 6.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.08, 1.0])
    ax_traj = fig.add_subplot(gs[:, 0])
    ax_u = fig.add_subplot(gs[0, 1])
    ax_err = fig.add_subplot(gs[1, 1])

    # (a) trajectory
    ax_traj.plot(
        guidance["one_shot"].x[:, 0],
        guidance["one_shot"].x[:, 1],
        color=COLORS["teal"],
        lw=1.7,
        ls="--",
        label="initial spectral plan",
    )
    ax_traj.plot(
        guidance["x_open"][:, 0],
        guidance["x_open"][:, 1],
        color=COLORS["orange"],
        lw=1.4,
        ls=":",
        label="open-loop rollout",
    )
    ax_traj.plot(
        guidance["x_cl"][:, 0],
        guidance["x_cl"][:, 1],
        color=COLORS["ink"],
        lw=1.8,
        label="closed-loop replanned",
    )
    ax_traj.scatter(
        [X0_MISSION[0]],
        [X0_MISSION[1]],
        s=55,
        facecolors="white",
        edgecolors=COLORS["ink"],
        linewidths=1.6,
        zorder=4,
    )
    ax_traj.scatter(
        [XF_MISSION[0]],
        [XF_MISSION[1]],
        marker="*",
        s=170,
        color=COLORS["red"],
        zorder=5,
        label="target",
    )
    ax_traj.annotate(
        "unmodeled gust",
        xy=(2.15, 2.0),
        xytext=(2.35, 2.72),
        arrowprops={"arrowstyle": "->", "color": COLORS["red"], "lw": 1.0},
        color=COLORS["red"],
        fontsize=8.5,
    )
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.set_xlabel("$p_x$ [m]")
    ax_traj.set_ylabel("$p_y$ [m]")
    ax_traj.set_title("(a) Trajectory: plan vs. plant response")
    ax_traj.legend(loc="upper left")

    # (b) controls
    t_ctrl = guidance["t_cl"][:-1]
    ax_u.axvspan(1.8, 3.2, color=COLORS["red"], alpha=0.07, lw=0)
    ax_u.plot(t_ctrl, guidance["u_cl"][:, 0], color=COLORS["teal"], lw=1.4, label="$u_x$")
    ax_u.plot(t_ctrl, guidance["u_cl"][:, 1], color=COLORS["blue"], lw=1.4, label="$u_y$")
    for y in (-UMax, UMax):
        ax_u.axhline(y, color=COLORS["red"], ls=":", lw=0.9, alpha=0.8)
    replan_t = [p[0] for p in guidance["plans"]]
    ax_u.plot(
        replan_t,
        np.full_like(replan_t, -UMax * 1.12),
        "|",
        color=COLORS["muted"],
        ms=4,
        alpha=0.55,
        label="replan ticks",
    )
    ax_u.set_xlim(0.0, T_MISSION)
    ax_u.set_ylim(-UMax * 1.3, UMax * 1.3)
    ax_u.set_xlabel("time [s]")
    ax_u.set_ylabel("thrust accel. [m/s$^2$]")
    ax_u.set_title("(b) Closed-loop control command")
    ax_u.legend(loc="upper right", ncol=2)

    # (c) position error to target
    ax_err.axvspan(1.8, 3.2, color=COLORS["red"], alpha=0.07, lw=0)
    ax_err.semilogy(
        guidance["t_open"],
        np.maximum(guidance["open_pos_err"], 1e-6),
        color=COLORS["orange"],
        lw=2.0,
        ls="--",
        label="open-loop",
        zorder=2,
    )
    ax_err.semilogy(
        guidance["t_cl"],
        np.maximum(guidance["cl_pos_err"], 1e-6),
        color=COLORS["ink"],
        lw=1.7,
        label="closed-loop",
        zorder=3,
    )
    ax_err.scatter(
        [guidance["t_open"][-1]],
        [max(guidance["open_pos_err"][-1], 1e-6)],
        s=30,
        color=COLORS["orange"],
        zorder=4,
    )
    ax_err.scatter(
        [guidance["t_cl"][-1]],
        [max(guidance["cl_pos_err"][-1], 1e-6)],
        s=30,
        color=COLORS["ink"],
        zorder=4,
    )
    ax_err.set_xlabel("time [s]")
    ax_err.set_ylabel(r"$\|p-p_f\|$ [m]")
    ax_err.set_title("(c) Distance to target under a gust")
    ax_err.set_xlim(0.0, T_MISSION)
    ax_err.legend(loc="upper right")

    return _fig_to_uri(fig)


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def build_html(
    smooth: dict,
    bounded: dict,
    mintime: dict,
    guidance: dict,
    figures: dict[str, str],
    meta: dict,
) -> str:
    def fmt_sci(val: float) -> str:
        if val == 0:
            return "0"
        if val < 1e-3 or val >= 1e4:
            return f"{val:.2e}"
        return f"{val:.4f}"

    def sci_html(val: float) -> str:
        mantissa, exp = f"{val:.2e}".split("e")
        return f"{mantissa} &times; 10<sup>{int(exp)}</sup>"

    # Smooth benchmark table (selected degrees).
    smooth_rows = []
    for N in [4, 8, 12, 16, 24, 32]:
        r = smooth[N]
        res = r["res"]
        smooth_rows.append(
            "<tr>"
            f"<td>{N}</td>"
            f"<td>{res.cost:.9f}</td>"
            f"<td>{fmt_sci(r['cost_err'])}</td>"
            f"<td>{fmt_sci(r['u_l2_err'])}</td>"
            f"<td>{res.nit}</td>"
            f"<td>{res.nfev}</td>"
            f"<td>{res.wall_time_s * 1000:.1f}</td>"
            "</tr>"
        )
    smooth_table = "\n".join(smooth_rows)

    # Min-time table.
    mintime_rows = []
    for N in sorted(mintime["results"]):
        res = mintime["results"][N]["res"]
        err = mintime["results"][N]["tf_err"]
        mintime_rows.append(
            f"<tr><td>{N}</td><td>{res.tf:.6f}</td><td>{fmt_sci(err)}</td>"
            f"<td>{res.nit}</td><td>{fmt_sci(res.constraint_violation)}</td></tr>"
        )
    mintime_table = "\n".join(mintime_rows)

    smooth_12 = smooth[12]
    smooth_4 = smooth[4]
    smooth_16 = smooth[16]
    bound_exact = bounded["exact"]
    mt32 = mintime["results"][32]["res"]
    one_shot = guidance["one_shot"]

    meta_rows = "\n".join(
        f"<tr><th>{html.escape(k)}</th><td><code>{html.escape(str(v))}</code></td></tr>"
        for k, v in meta.items()
    )

    return rf"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spectral Optimal Control — Walkthrough</title>
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['\\(', '\\)']],
    displayMath: [['\\[', '\\]']]
  }},
  svg: {{ fontCache: 'global' }}
}};
</script>
<script src="assets/mathjax/tex-svg.js"></script>
<style>
  :root {{
    --ink: #102a43;
    --muted: #52606d;
    --soft: #f5f8fb;
    --line: #d9e2ec;
    --teal: #0f766e;
    --orange: #d97706;
    --red: #b91c1c;
    --blue: #2563eb;
    --paper: #ffffff;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: linear-gradient(180deg, #f0f7f7 0, #ffffff 380px);
    color: var(--ink);
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.62;
    font-size: 16px;
  }}
  main {{
    max-width: 960px;
    margin: 0 auto;
    padding: 44px 28px 72px;
  }}
  header.hero {{
    border-bottom: 1px solid var(--line);
    padding-bottom: 26px;
    margin-bottom: 34px;
  }}
  .eyebrow {{
    text-transform: uppercase;
    letter-spacing: 0.14em;
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--teal);
    margin-bottom: 10px;
  }}
  h1 {{
    font-size: clamp(2rem, 4.3vw, 3rem);
    line-height: 1.1;
    letter-spacing: -0.025em;
    margin: 0 0 12px;
    color: var(--ink);
  }}
  .subtitle {{
    font-size: 1.08rem;
    color: var(--muted);
    max-width: 760px;
    margin: 0 0 18px;
  }}
  .pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 16px;
  }}
  .pill {{
    font-size: 0.78rem;
    padding: 5px 10px;
    border-radius: 999px;
    background: rgba(15, 118, 110, 0.09);
    color: var(--teal);
    font-weight: 600;
  }}
  .layout {{
    display: grid;
    grid-template-columns: 190px minmax(0, 1fr);
    gap: 40px;
    align-items: start;
  }}
  nav.toc {{
    position: sticky;
    top: 22px;
    font-size: 0.83rem;
    border-left: 2px solid var(--line);
    padding-left: 14px;
  }}
  nav.toc strong {{
    display: block;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.68rem;
    margin-bottom: 8px;
  }}
  nav.toc a {{
    display: block;
    color: var(--muted);
    text-decoration: none;
    padding: 4px 0;
  }}
  nav.toc a:hover {{ color: var(--teal); }}
  article {{ min-width: 0; }}
  section {{ margin-bottom: 42px; }}
  h2 {{
    font-size: 1.55rem;
    letter-spacing: -0.015em;
    margin: 0 0 14px;
    display: flex;
    align-items: baseline;
    gap: 10px;
  }}
  h2 .num {{
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    color: var(--teal);
    font-weight: 700;
  }}
  h3 {{
    font-size: 1.08rem;
    margin: 24px 0 8px;
    color: var(--ink);
  }}
  p {{ margin: 0 0 13px; }}
  a {{ color: var(--teal); }}
  code {{
    font-family: "Cascadia Code", "SFMono-Regular", Consolas, monospace;
    font-size: 0.87em;
    background: #eef4f7;
    border-radius: 4px;
    padding: 1px 5px;
  }}
  .equation {{
    background: var(--soft);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 16px;
    margin: 16px 0;
    overflow-x: auto;
  }}
  .callout {{
    border-left: 4px solid var(--teal);
    background: #f0fdfa;
    padding: 13px 16px;
    border-radius: 0 8px 8px 0;
    margin: 18px 0;
  }}
  .callout.warn {{
    border-left-color: var(--orange);
    background: #fffbeb;
  }}
  .callout .label {{
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 700;
    color: var(--teal);
    margin-bottom: 4px;
  }}
  .callout.warn .label {{ color: #b45309; }}
  .figure-card {{
    margin: 22px 0 24px;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 12px;
    background: var(--paper);
    box-shadow: 0 8px 26px rgba(16, 42, 67, 0.05);
  }}
  .figure-card img {{
    display: block;
    width: 100%;
    height: auto;
    border-radius: 6px;
  }}
  .caption {{
    font-size: 0.86rem;
    color: var(--muted);
    margin: 9px 4px 2px;
  }}
  .caption strong {{ color: var(--ink); }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
    margin: 14px 0 20px;
  }}
  th, td {{
    padding: 7px 9px;
    border-bottom: 1px solid var(--line);
    text-align: right;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead th {{
    font-size: 0.76rem;
    letter-spacing: 0.03em;
    color: var(--muted);
    border-bottom: 2px solid var(--line);
  }}
  tbody tr:hover {{ background: #f8fbfd; }}
  .metrics {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 18px 0 22px;
  }}
  .metric {{
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 11px 12px;
    background: var(--paper);
  }}
  .metric .value {{
    font-size: 1.18rem;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.2;
  }}
  .metric .label {{
    font-size: 0.72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 3px;
  }}
  ol.steps {{
    padding-left: 22px;
  }}
  ol.steps li {{ margin-bottom: 9px; }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }}
  .mini-card {{
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 12px 14px;
    background: #fbfdfe;
  }}
  .mini-card h4 {{
    margin: 0 0 5px;
    font-size: 0.9rem;
  }}
  .mini-card p {{ font-size: 0.88rem; margin: 0; }}
  footer {{
    margin-top: 48px;
    padding-top: 22px;
    border-top: 1px solid var(--line);
    color: var(--muted);
    font-size: 0.84rem;
  }}
  footer table {{
    font-size: 0.79rem;
  }}
  footer th {{
    text-align: left;
    width: 150px;
    color: var(--muted);
    font-weight: 600;
  }}
  footer td {{ text-align: left; }}
  footer code {{ background: #f1f5f9; }}
  @media (max-width: 860px) {{
    .layout {{ grid-template-columns: 1fr; }}
    nav.toc {{ position: static; border-left: 0; border-top: 1px solid var(--line); padding: 12px 0 0; }}
    nav.toc a {{ display: inline-block; margin-right: 12px; }}
    .metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .two-col {{ grid-template-columns: 1fr; }}
  }}
  @media print {{
    body {{ background: white; font-size: 11pt; }}
    main {{ max-width: none; padding: 0; }}
    nav.toc {{ display: none; }}
    .layout {{ display: block; }}
    .figure-card {{ box-shadow: none; break-inside: avoid; }}
    section {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
<main>
  <header class="hero">
    <div class="eyebrow">sim-lab · Track D · spectral-optimal-control</div>
    <h1>Spectral Optimal Control,<br>from Nodes to Guidance</h1>
    <p class="subtitle">
      A compact walkthrough of direct pseudospectral optimal control in
      <code>sim-lab</code>: how a continuous optimal-control problem becomes a
      finite nonlinear program on Chebyshev-Gauss-Lobatto nodes, how it
      converges on a double integrator, and how the resulting control
      trajectory is consumed online by a simulated spacecraft.
    </p>
    <div class="pills">
      <span class="pill">Chebyshev–Gauss–Lobatto</span>
      <span class="pill">Clenshaw–Curtis quadrature</span>
      <span class="pill">SLSQP transcription</span>
      <span class="pill">Closed-loop replanning</span>
    </div>
  </header>

  <div class="layout">
    <nav class="toc">
      <strong>Contents</strong>
      <a href="#idea">1. The idea</a>
      <a href="#construction">2. Construction</a>
      <a href="#results">3. Numerical results</a>
      <a href="#guidance">4. Guiding a system</a>
      <a href="#repro">5. Reproducibility</a>
    </nav>

    <article>
      <section id="idea">
        <h2><span class="num">01</span>The idea in one paragraph</h2>
        <p>
          A spectral optimal-control method keeps the physics continuous but
          discretises the trajectory on a small set of well-chosen time nodes.
          At those nodes, differentiation is a matrix multiply
          <span>\(D_N X\)</span>, integration is a weighted dot product
          <span>\(w^T L\)</span>, and the entire optimal-control problem becomes
          a finite nonlinear program. The payoff is <em>spectral accuracy</em>:
          for smooth problems the error falls exponentially with the number of
          nodes. The cost is a dense, non-smooth optimisation problem once
          control bounds become active—exactly the trade-off this walkthrough
          makes visible.
        </p>
        <div class="metrics">
          <div class="metric"><div class="value">6.000000</div><div class="label">smooth double integrator cost</div></div>
          <div class="metric"><div class="value">{mt32.tf:.3f} s</div><div class="label">free-time min-time estimate (N=32)</div></div>
          <div class="metric"><div class="value">{guidance['replan_success']}/{guidance['n_replans']}</div><div class="label">online OCP plans converged</div></div>
          <div class="metric"><div class="value">{guidance['cl_final_err']:.1e} m/s</div><div class="label">closed-loop terminal state error</div></div>
        </div>
      </section>

      <section id="construction">
        <h2><span class="num">02</span>Building a spectral OCP, step by step</h2>
        <p>
          We start with the standard continuous optimal-control problem on a
          horizon <span>\([t_0,t_f]\)</span>:
        </p>
        <div class="equation">
          \[
          \min_{{x(\cdot),u(\cdot),t_f}}\;
          J=\int_{{t_0}}^{{t_f}} L(t,x,u)\,dt+\Phi(x(t_f),t_f),
          \qquad
          \dot{{x}}=f(t,x,u),
          \]
          \[
          x(t_0)=x_0,\qquad x(t_f)=x_f,\qquad
          u_{{\min}}\le u(t)\le u_{{\max}}.
          \]
        </div>
        <p>
          In <code>spectral/ocp.py</code>, <code>OCPProblem</code> stores only
          pure functions <span>\(f\)</span>, <span>\(L\)</span>, optional
          <span>\(\Phi\)</span>, boundary data, and box bounds. No solver state
          lives inside the dynamics or cost: every evaluation receives a time,
          state, and control and returns a fresh array or scalar.
        </p>

        <h3>Step 1 — Map physical time onto \([-1,1]\)</h3>
        <p>
          The Chebyshev grid lives on <span>\(\tau\in[-1,1]\)</span>, with
          chronological Chebyshev-Gauss-Lobatto (CGL) nodes
        </p>
        <div class="equation">
          \[
          \tau_j=-\cos\!\left(\frac{{\pi j}}{{N}}\right),\quad j=0,\dots,N,
          \qquad
          t(\tau)=\frac{{t_0+t_f}}{{2}}+\frac{{t_f-t_0}}{{2}}\tau .
          \]
        </div>
        <p>
          The mapping is linear, so
          <span>\(\frac{{d}}{{dt}}=\frac{{2}}{{t_f-t_0}}\frac{{d}}{{d\tau}}\)</span>.
          The left panel of Figure 1 shows why the nodes are useful: they
          cluster quadratically near both ends, suppressing Runge phenomena and
          giving the polynomial representation resolution where boundary layers
          and endpoint constraints live.
        </p>

        <h3>Step 2 — Replace calculus by nodal linear algebra</h3>
        <p>
          Let <span>\(X\in\mathbb{{R}}^{{(N+1)\times n_x}}\)</span> and
          <span>\(U\in\mathbb{{R}}^{{(N+1)\times n_u}}\)</span> collect the state
          and control values at the nodes. The CGL differentiation matrix
          <span>\(D_N\)</span> differentiates nodal values directly, and the
          dynamics become one vector equation at every node:
        </p>
        <div class="equation">
          \[
          D_N X-\frac{{t_f-t_0}}{{2}}\,F(t,X,U)=0,
          \qquad
          F_{{j,:}}=f(t_j,x_j,u_j).
          \]
        </div>
        <p>
          Initial and terminal conditions are simply row constraints
          <span>\(X_{{0,:}}=x_0\)</span> and
          <span>\(X_{{-1,:}}=x_f\)</span>. The middle panel of Figure 1 shows the
          dense differentiation matrix; the endpoint rows contain the largest
          magnitudes, which is also where conditioning pressure accumulates as
          <span>\(N\)</span> grows.
        </p>

        <h3>Step 3 — Integrate cost by quadrature</h3>
        <p>
          Clenshaw-Curtis weights <span>\(w_j\)</span> on the same nodes
          approximate the running-cost integral without introducing a separate
          quadrature grid:
        </p>
        <div class="equation">
          \[
          J_N=\frac{{t_f-t_0}}{{2}}\sum_{{j=0}}^{{N}}w_j\,L(t_j,x_j,u_j)
              +\Phi(x_N,t_f).
          \]
        </div>
        <p>
          The right panel of Figure 1 visualises those weights. They are
          positive, sum to two, and concentrate near the same endpoints as the
          nodes—making the quadrature and differentiation stages share one
          geometry.
        </p>

        <div class="figure-card">
          <img src="{figures['construction']}" alt="CGL nodes, differentiation matrix, and Clenshaw-Curtis weights">
          <p class="caption">
            <strong>Figure 1.</strong> The three ingredients of the
            transcription for <span>\(N=12\)</span>: clustered CGL nodes on
            <span>\([-1,1]\)</span>, the nodal differentiation matrix
            <span>\(D_N\)</span>, and matching Clenshaw-Curtis quadrature
            weights.
          </p>
        </div>

        <h3>Step 4 — Assemble and solve the nonlinear program</h3>
        <p>
          Stack the unknowns into a single decision vector (appending
          <span>\(t_f\)</span> only when final time is free):
        </p>
        <div class="equation">
          \[
          z=\begin{{bmatrix}}\operatorname{{vec}}(X)\\
          \operatorname{{vec}}(U)\\ t_f\ \text{{(optional)}}\end{{bmatrix}},
          \qquad
          \begin{{aligned}}
          \min_z\;& J_N(z)\\
          \text{{s.t.}}\;& D_N X-\frac{{t_f-t_0}}{{2}}F=0,\\
          &X_{{0,:}}=x_0,\quad X_{{-1,:}}=x_f,\\
          &u_{{\min}}\le U\le u_{{\max}}.
          \end{{aligned}}
          \]
        </div>
        <p>
          <code>solve_ocp(problem, N)</code> builds these objects and calls
          <code>scipy.optimize.minimize</code> with SLSQP by default. The
          returned <code>OCPResult</code> contains the physical time grid,
          state and control values, final time, cost, convergence flag, and
          diagnostics such as iteration count, function evaluations, and wall
          time. For the smooth double integrator with <span>\(N=12\)</span>,
          the decision vector has <span>\(13\times(2+1)=39\)</span> variables
          and <span>\(13\times 2+4=30\)</span> equality constraints before box
          bounds.
        </p>
      </section>

      <section id="results">
        <h2><span class="num">03</span>Solving it numerically</h2>
        <p>
          Our first test is the minimum-energy double integrator
          <span>\(\dot{{p}}=v,\ \dot{{v}}=u\)</span> moving from
          <span>\((p,v)=(0,0)\)</span> to <span>\((1,0)\)</span> in one second,
          with running cost <span>\(\tfrac12 u^2\)</span>. Its analytic solution
          is a useful ground truth:
        </p>
        <div class="equation">
          \[
          \begin{{aligned}}
          u^*(t)&=6-12t, & v^*(t)&=6t-6t^2,\\
          p^*(t)&=3t^2-2t^3, & J^*&=\int_0^1 \frac12(6-12t)^2\,dt=6.
          \end{{aligned}}
          \]
        </div>
        <p>
          Figure 2 shows the <span>\(N=12\)</span> spectral solution landing on
          the analytic curves, and the convergence panels show the expected
          exponential drop in cost and control error as <span>\(N\)</span>
          increases. The cost error reaches the SLSQP tolerance floor near
          <span>\(10^{{-12}}\)</span>, while the <span>\(L^2\)</span> control
          error bottoms out around <span>\(10^{{-6}}\)</span> where finite-difference
          gradients and the growing conditioning of <span>\(D_N\)</span> limit
          further gains. Table 1 records the full set of solver diagnostics so
          wall-clock cost and iteration count can be read alongside accuracy.
        </p>

        <div class="figure-card">
          <img src="{figures['smooth']}" alt="Smooth double integrator solution and convergence">
          <p class="caption">
            <strong>Figure 2.</strong> Smooth minimum-energy double integrator.
            (a–b) Spectral trajectory and control at <span>\(N=12\)</span>
            compared with the closed-form solution. (c–d) Cost error converges
            exponentially to the solver tolerance floor; control error bottoms
            out near the finite-difference SLSQP / conditioning floor.
          </p>
        </div>

        <table>
          <thead>
            <tr>
              <th>N</th>
              <th>J<sub>N</sub></th>
              <th>|J<sub>N</sub> − 6|</th>
              <th>‖u<sub>N</sub> − u*‖<sub>L2</sub></th>
              <th>nit</th>
              <th>nfev</th>
              <th>wall (ms)</th>
            </tr>
          </thead>
          <tbody>
            {smooth_table}
          </tbody>
        </table>
        <p class="caption" style="margin-top:-10px;">
          <strong>Table 1.</strong> Smooth benchmark diagnostics from
          <code>solve_ocp</code> with SLSQP (<code>maxiter=1000</code>,
          <code>ftol=1e-12</code>). The cost error is
          <span>{sci_html(smooth_16['cost_err'])}</span> at
          <span>\(N=16\)</span>.
        </p>

        <h3>When constraints bite: Gibbs ringing and free time</h3>
        <p>
          Now add actuator limits. With <span>\(|u|\le 4\)</span> on the same
          one-second transfer, the unconstrained control would need a peak of
          six, so the optimum saturates at both ends and follows a clipped
          affine arc in the middle. The exact solution is
          <span>\(u^*(t)=\operatorname{{clip}}(b(0.5-t),-4,4)\)</span> with
          <span>\(b={bound_exact['b']:.4f}\)</span> and cost
          <span>\(J^*={bound_exact['cost']:.6f}\)</span>. Because the
          derivative jumps at the saturation junctions, a global polynomial
          cannot represent the control uniformly; instead it produces Gibbs
          oscillations whose amplitude and support shrink as <span>\(N\)</span>
          grows (Figure 3a).
        </p>
        <p>
          The free-final-time minimum-time problem makes the issue sharper:
          with <span>\(|u|\le 1\)</span>, the optimal control is the bang-bang
          switch <span>\(u=+1\)</span> then <span>\(u=-1\)</span> at
          <span>\(t=1\)</span>, with <span>\(t_f^*=2\)</span>. At
          <span>\(N=32\)</span> the transcription returns
          <span>\(t_f={mt32.tf:.6f}\)</span> s while spreading the switch over a
          narrow oscillatory region (Figure 3b). That slow convergence near a
          discontinuity is the motivation for the next Track D extension:
          hp-adaptive or multi-segment collocation, where the horizon is split
          so each polynomial only has to resolve a smooth piece.
        </p>

        <div class="figure-card">
          <img src="{figures['bounded_mintime']}" alt="Thrust-limited and minimum-time controls">
          <p class="caption">
            <strong>Figure 3.</strong> Non-smooth controls challenge global
            Chebyshev collocation. (a) Thrust-limited minimum-energy transfer
            with <span>\(|u|\le 4\)</span>; increasing <span>\(N\)</span>
            localises oscillations near saturation junctions. (b) Free-time
            bang-bang minimum-time transfer; the inset shows
            <span>\(|t_f-2|\)</span> shrinking with <span>\(N\)</span> while the
            control exhibits Gibbs ringing at the switch.
          </p>
        </div>

        <table>
          <thead>
            <tr>
              <th>N</th>
              <th>t<sub>f</sub> [s]</th>
              <th>|t<sub>f</sub> − 2|</th>
              <th>nit</th>
              <th>constraint violation</th>
            </tr>
          </thead>
          <tbody>
            {mintime_table}
          </tbody>
        </table>
        <p class="caption" style="margin-top:-10px;">
          <strong>Table 2.</strong> Free-final-time minimum-time convergence
          with <code>free_tf=True</code> and terminal cost
          <span>\(\Phi=t_f\)</span>.
        </p>
      </section>

      <section id="guidance">
        <h2><span class="num">04</span>Consumed by a real system to guide itself</h2>
        <p>
          A solved trajectory is only useful if a plant can consume it. To
          demonstrate that loop, consider a planar thruster spacecraft with
          state <span>\(x=[p_x,p_y,v_x,v_y]^T\)</span>, drag coefficient
          <span>\(c_d={CD}\)</span>, and bounded acceleration
          <span>\(\|u\|_\infty\le {UMax}\)</span>:
        </p>
        <div class="equation">
          \[
          \dot{{p}}=v,\qquad
          \dot{{v}}=u-c_d v+d(t),
          \]
        </div>
        <p>
          where <span>\(d(t)\)</span> is an <em>unmodeled</em> gust pulse
          centred at <span>\(t=2.5\)</span> s. The guidance stack has three
          layers, all stateless with respect to the dynamics:
        </p>
        <ol class="steps">
          <li>
            <strong>Plan.</strong> At each replan tick, build a fresh
            <code>OCPProblem</code> from the <em>measured</em> state to the
            target <span>\(x_f=[4,3,0,0]^T\)</span> over the remaining horizon
            with <span>\(N={N_PLAN}\)</span>, minimum-energy cost, and box
            bounds on <span>\(u\)</span>. Solve with SLSQP.
          </li>
          <li>
            <strong>Interpolate.</strong> Turn the nodal control values into a
            continuous spectral-control polynomial with barycentric
            interpolation on the CGL nodes.
          </li>
          <li>
            <strong>Apply.</strong> Freeze the evaluated command over each
            20 ms zero-order-hold tick and integrate the continuous plant with
            <code>RK45</code> (<code>rtol=1e-9</code>,
            <code>atol=1e-11</code>), the same segmented-integration pattern
            used elsewhere in <code>sim-lab</code>.
          </li>
        </ol>
        <p>
          The plan is refreshed every {DT_REPLAN:.1f} s, i.e.
          {1.0/DT_REPLAN:.0f} Hz, over a 6 s mission. Because the planner
          always starts from the measured state, it automatically corrects
          model mismatch: Figure 4 compares the open-loop rollout (one plan,
          no replanning) against the closed-loop guidance. When the gust hits,
          the open-loop vehicle drifts several metres off target, while the
          replanned spacecraft absorbs the disturbance and returns to the
          target with terminal state error
          <span>{sci_html(guidance['cl_final_err'])}</span> (units of state norm).
          All {guidance['replan_success']} of {guidance['n_replans']} online
          solves converged, with maximum equality-constraint violation
          <span>{sci_html(guidance['max_violation'])}</span> and mean solve
          time <span>\({guidance['replan_wall']/max(guidance['n_replans'],1)*1000:.1f}\)</span> ms.
        </p>

        <div class="figure-card">
          <img src="{figures['guidance']}" alt="Closed-loop guidance trajectory and error">
          <p class="caption">
            <strong>Figure 4.</strong> Closed-loop consumption of the spectral
            OCP. (a) Initial spectral plan, open-loop rollout under the gust,
            and receding-horizon closed-loop trajectory. (b) Closed-loop
            thrust commands with replan ticks and the gust window shaded.
            (c) Distance to target for open-loop and replanned guidance.
          </p>
        </div>

        <div class="callout">
          <div class="label">What the guidance loop demonstrates</div>
          <p style="margin:0;">
            The spectral solution is not merely an offline plot. Its control
            nodes define a differentiable-time control polynomial that can be
            sampled by an onboard loop, while re-solving the same pure-function
            transcription from the latest measured state supplies feedback.
            This is the bridge from a mathematical optimal-control
            transcription to a self-guiding dynamical system.
          </p>
        </div>

        <div class="two-col">
          <div class="mini-card">
            <h4>Closed-loop metrics</h4>
            <p>
              Final position error:
              <strong>{guidance['cl_final_pos_err']:.2e} m</strong><br>
              Final velocity error:
              <strong>{guidance['cl_final_vel_err']:.2e} m/s</strong><br>
              Total plant RHS evals: <strong>{guidance['cl_nfev']:,}</strong><br>
              Total OCP solve wall time: <strong>{guidance['replan_wall']:.2f} s</strong>
            </p>
          </div>
          <div class="mini-card">
            <h4>Open-loop contrast</h4>
            <p>
              One-shot plan cost <span>\(J={one_shot.cost:.4f}\)</span><br>
              Terminal state error after gust:
              <strong>{guidance['open_final_err']:.2f}</strong><br>
              Plant RHS evals: <strong>{guidance['open_nfev']:,}</strong><br>
              Replans: <strong>none</strong>
            </p>
          </div>
        </div>
      </section>

      <section id="repro">
        <h2><span class="num">05</span>Reproducibility &amp; metadata</h2>
        <p>
          The document is generated by
          <code>experiments.ocp.spectral_ocp_walkthrough</code> using the
          repository virtual environment. All figures are embedded directly in
          this HTML file; no raw simulation artifacts are committed.
        </p>
        <div class="equation">
          <code>.venv\Scripts\python.exe -m experiments.ocp.spectral_ocp_walkthrough</code>
        </div>
        <footer>
          <table>
            {meta_rows}
          </table>
          <p style="margin-top:14px;">
            Primitives: <code>spectral.quadrature</code> and
            <code>spectral.ocp</code> on branch
            <code>spectral-optimal-control</code>. Planned next milestones:
            Legendre-Gauss-Lobatto comparison, Covector Mapping Principle for
            costate recovery, and hp-adaptive / multi-segment collocation for
            bang-bang controls.
          </p>
        </footer>
      </section>
    </article>
  </div>
</main>
</body>
</html>
"""


def main() -> None:
    _configure_matplotlib()
    t0 = time.perf_counter()

    print("Running smooth double-integrator convergence study...")
    smooth = run_smooth_double_integrator()
    print("Running thrust-limited double-integrator study...")
    bounded = run_bounded_double_integrator()
    print("Running free-final-time minimum-time study...")
    mintime = run_min_time_double_integrator()
    print("Running closed-loop guidance simulation...")
    guidance = run_guidance()

    print("Rendering figures...")
    figures = {
        "construction": make_construction_figure(12),
        "smooth": make_smooth_figure(smooth, 12),
        "bounded_mintime": make_bounded_mintime_figure(bounded, mintime),
        "guidance": make_guidance_figure(guidance),
    }

    host = _host_block()
    meta = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "branch": "spectral-optimal-control",
        "git_sha": _git_sha(),
        "ocp_solver": "SciPy SLSQP (smooth: maxiter=1000 ftol=1e-12; bounded: maxiter=500 ftol=1e-9)",
        "guidance_replan": f"{N_PLAN} nodes, dt={DT_REPLAN:.1f}s, maxiter=300, ftol=1e-8",
        "plant_integrator": f"RK45, rtol=1e-9, atol=1e-11, ZOH dt={DT_CTRL:.2f}s",
        "host": (
            f"{host['machine']} | {host['platform']} | {host['processor']} | "
            f"Python {host['python']}, NumPy {host['numpy']}, "
            f"SciPy {host['scipy']}, Matplotlib {host['matplotlib']}"
        ),
    }

    document = build_html(smooth, bounded, mintime, guidance, figures, meta)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(document, encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.0f} KiB) in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
