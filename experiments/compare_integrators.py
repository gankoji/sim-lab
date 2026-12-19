import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from models.model_vanderpol import VanDerPolModel
from models.model_pendulum import PendulumModel


SOLVERS = [
    ("RK23", "explicit"),
    ("RK45", "explicit"),
    ("DOP853", "explicit"),
    ("Radau", "implicit"),
    ("BDF", "implicit"),
    ("LSODA", "hybrid"),
]

TOLERANCES = [
    (1e-3, 1e-6),
    (1e-5, 1e-8),
    (1e-7, 1e-10),
]


def run_benchmark(model):
    # High-accuracy reference solution ("ground truth")
    ref_solver = "Radau" if "Van der Pol" in model.name else "DOP853"
    ref_sol = solve_ivp(
        model.rhs,
        model.t_span,
        model.y0,
        method=ref_solver,
        t_eval=model.t_eval,
        rtol=1e-11,
        atol=1e-13,
        jac=model.jac if ref_solver == "Radau" else None,
    )
    y_ref = ref_sol.y

    results = []
    for method, family in SOLVERS:
        for rtol, atol in TOLERANCES:
            t0 = time.perf_counter()
            kwargs = {"method": method, "t_eval": model.t_eval, "rtol": rtol, "atol": atol}
            if method in ("Radau", "BDF"):
                kwargs["jac"] = model.jac

            sol = solve_ivp(model.rhs, model.t_span, model.y0, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if not sol.success:
                print(f"[FAIL] {model.name} | {method} | rtol={rtol:.0e}: {sol.message}")
                continue

            rmse = float(np.sqrt(np.mean((sol.y - y_ref) ** 2)))
            max_edrift = None
            edrift_trace = None
            if model.energy(sol.y) is not None:
                e_trace = model.energy(sol.y)
                edrift_trace = e_trace - e_trace[0]
                max_edrift = float(np.max(np.abs(edrift_trace)))

            results.append({
                "method": method,
                "family": family,
                "rtol": rtol,
                "time_ms": elapsed_ms,
                "nfev": sol.nfev,
                "njev": sol.njev,
                "rmse": rmse,
                "max_edrift": max_edrift,
                "edrift_trace": edrift_trace,
                "t": sol.t,
            })

    return results


def print_table(model_name, results):
    print(f"\n=== {model_name} ===")
    print(f"{'Solver':<8} | {'Type':<8} | {'rtol':>7} | {'Time (ms)':>9} | {'nfev':>7} | {'RMSE':>10} | {'Max |dE|':>10}")
    print("-" * 78)
    for r in results:
        de_str = f"{r['max_edrift']:10.2e}" if r["max_edrift"] is not None else "       N/A"
        print(
            f"{r['method']:<8} | {r['family']:<8} | {r['rtol']:>7.0e} | "
            f"{r['time_ms']:>9.2f} | {r['nfev']:>7d} | {r['rmse']:>10.2e} | {de_str}"
        )


def plot_kpis(vdp_res, pend_res):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Explicit vs. Implicit Integrator KPIs", fontsize=14, fontweight="bold")

    colors = {"explicit": "tab:blue", "implicit": "tab:orange", "hybrid": "tab:green"}
    markers = {"RK23": "o", "RK45": "s", "DOP853": "^", "Radau": "D", "BDF": "v", "LSODA": "P"}

    def scatter_pareto(ax, results, x_key, y_key, xlabel, ylabel, title):
        seen = set()
        for r in results:
            label = f"{r['method']} ({r['family']})" if r["method"] not in seen else None
            seen.add(r["method"])
            ax.scatter(
                r[x_key],
                r[y_key],
                c=colors[r["family"]],
                marker=markers[r["method"]],
                s=70,
                alpha=0.85,
                label=label,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend(fontsize=8)

    # Top-left: Van der Pol Pareto (RHS Evals vs RMSE)
    scatter_pareto(
        axes[0, 0], vdp_res, "nfev", "rmse",
        "RHS Evaluations (nfev)", "RMSE vs. Reference",
        "Van der Pol (Stiff, μ=100): Work vs. Accuracy",
    )

    # Top-right: Van der Pol Wall-Clock Time vs RMSE
    scatter_pareto(
        axes[0, 1], vdp_res, "time_ms", "rmse",
        "Wall-Clock Time (ms)", "RMSE vs. Reference",
        "Van der Pol (Stiff, μ=100): Time vs. Accuracy",
    )

    # Bottom-left: Pendulum Pareto (RHS Evals vs RMSE)
    scatter_pareto(
        axes[1, 0], pend_res, "nfev", "rmse",
        "RHS Evaluations (nfev)", "RMSE vs. Reference",
        "Undamped Pendulum: Work vs. Accuracy",
    )

    # Bottom-right: Pendulum Energy Drift trace at rtol=1e-5
    ax_e = axes[1, 1]
    for r in pend_res:
        if r["rtol"] == 1e-5 and r["edrift_trace"] is not None:
            ax_e.plot(
                r["t"], r["edrift_trace"],
                label=r["method"],
                color=colors[r["family"]],
                alpha=0.85,
            )
    ax_e.set_xlabel("Time (s)")
    ax_e.set_ylabel("Energy Drift  E(t) - E(0)  (J)")
    ax_e.set_title("Undamped Pendulum: Energy Drift (rtol=1e-5)")
    ax_e.grid(True, ls="--", alpha=0.4)
    ax_e.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("integrator_kpis.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    vdp = VanDerPolModel(mu=100.0)
    pend = PendulumModel()

    vdp_results = run_benchmark(vdp)
    pend_results = run_benchmark(pend)

    print_table(vdp.name, vdp_results)
    print_table(pend.name, pend_results)
    plot_kpis(vdp_results, pend_results)
