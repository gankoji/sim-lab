"""Track C, Benchmark 2: 1D Periodic Advection-Diffusion via Fourier Method of Lines & IMEX.

Solves on periodic [0, 2*pi):
    u_t + c * u_x = nu * u_xx,   u(x, 0) = exp(sin(x))

Exact solution in Fourier space:
    u_hat_k(t) = u_hat_k(0) * exp((-i * c * k - nu * k^2) * t)

Demonstrates three core PDE/ODE phenomena:
  1. Exponential spatial convergence on smooth periodic initial data (pure advection)
  2. O(N^2) diffusion stiffness: explicit RK45 step-choking as N grows (lambda_max = -nu*(N/2)^2)
  3. IMEX Crank-Nicolson / Heun in Fourier space: unconditionally stable for diffusion
     with O(N) diagonal implicit solves and verified 2nd-order temporal accuracy O(dt^2)

Run from the repository root:
    .venv/bin/python -m experiments.spectral_mol
    .venv/bin/python -m experiments.spectral_mol --plot
"""

import argparse
import time

import numpy as np
from scipy.integrate import solve_ivp

from spectral.fourier import fourier_diff, fourier_grid
from spectral.metrics import l2_error, linf_error


TWO_PI = 2.0 * np.pi


def exact_solution(x: np.ndarray, t: float, c: float, nu: float, n_ref: int = 256) -> np.ndarray:
    """Compute exact advection-diffusion solution for u0(x) = exp(sin(x)) on grid x.

    Uses a well-resolved reference FFT (n_ref=256 resolves exp(sin(x)) to ~1e-16),
    propagates each Fourier mode analytically, and evaluates at the requested points x.
    """
    x_ref, k_ref = fourier_grid(n_ref, L=TWO_PI)
    u0_hat = np.fft.fft(np.exp(np.sin(x_ref)))
    u_t_hat = u0_hat * np.exp((-1j * c * k_ref - nu * (k_ref ** 2)) * t)

    # Exact trigonometric interpolation onto arbitrary points x (exact subsample when N | n_ref)
    if len(x) <= n_ref and n_ref % len(x) == 0:
        stride = n_ref // len(x)
        if np.allclose(x, x_ref[::stride]):
            return np.fft.ifft(u_t_hat).real[::stride]

    return (np.exp(1j * np.outer(x, k_ref)) @ u_t_hat / n_ref).real


def mol_rhs_physical(t: float, u: np.ndarray, c: float, nu: float) -> np.ndarray:
    """Method-of-Lines RHS in physical space using FFT spectral derivatives."""
    rhs = -c * fourier_diff(u, order=1, L=TWO_PI)
    if nu != 0.0:
        rhs = rhs + nu * fourier_diff(u, order=2, L=TWO_PI)
    return rhs


def fourier_linear_operator_matrix(N: int, c: float, nu: float) -> np.ndarray:
    """Dense N x N physical-space Jacobian of (-c * d/dx + nu * d^2/dx^2) for implicit solve_ivp."""
    _, k = fourier_grid(N, L=TWO_PI)
    ik = 1j * k
    if N % 2 == 0:
        ik[N // 2] = 0.0
    eigvals = -c * ik - nu * (k ** 2)
    # Apply diag(eigvals) to identity columns via FFT/IFFT
    F_eye = np.fft.fft(np.eye(N), axis=0)
    return np.fft.ifft(eigvals[:, None] * F_eye, axis=0).real


def solve_mol_ivp(
    N: int,
    t_end: float,
    c: float,
    nu: float,
    method: str = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> dict:
    """Integrate advection-diffusion via SciPy solve_ivp (Method of Lines)."""
    x, _ = fourier_grid(N, L=TWO_PI)
    u0 = np.exp(np.sin(x))

    kwargs = {"method": method, "rtol": rtol, "atol": atol}
    if method in ("Radau", "BDF"):
        J_mat = fourier_linear_operator_matrix(N, c, nu)
        kwargs["jac"] = lambda t, y: J_mat

    t0 = time.perf_counter()
    sol = solve_ivp(lambda t, y: mol_rhs_physical(t, y, c, nu), (0.0, t_end), u0, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not sol.success:
        raise RuntimeError(f"{method} failed for N={N}: {sol.message}")

    u_num = sol.y[:, -1]
    u_true = exact_solution(x, t_end, c, nu)
    return {
        "x": x,
        "u_num": u_num,
        "u_true": u_true,
        "l2_err": l2_error(u_num, u_true, domain_length=TWO_PI),
        "linf_err": linf_error(u_num, u_true),
        "nfev": int(sol.nfev),
        "njev": int(getattr(sol, "njev", 0)),
        "steps": len(sol.t) - 1,
        "time_ms": elapsed_ms,
    }


def solve_imex_cn_heun(
    N: int,
    t_end: float,
    dt: float,
    c: float,
    nu: float,
) -> dict:
    """2nd-order IMEX (Crank-Nicolson diffusion + Heun advection) in Fourier space.

    Advection N(u_hat) = -i*c*k * u_hat is treated explicitly (CFL ~ O(1/N)).
    Diffusion L(u_hat) = -nu*k^2 * u_hat is treated implicitly via Crank-Nicolson:
      denom = 1 - 0.5 * dt * L   (diagonal -> O(N) elementwise division, no matrices!)
    """
    x, k = fourier_grid(N, L=TWO_PI)
    ik = 1j * k
    if N % 2 == 0:
        ik[N // 2] = 0.0

    L_op = -nu * (k ** 2)
    N_op = -c * ik

    n_steps = int(round(t_end / dt))
    dt_exact = t_end / n_steps

    num_cn = 1.0 + 0.5 * dt_exact * L_op
    den_cn = 1.0 - 0.5 * dt_exact * L_op

    t0 = time.perf_counter()
    u_hat = np.fft.fft(np.exp(np.sin(x)))

    for _ in range(n_steps):
        n0 = N_op * u_hat
        # Predictor: explicit Euler for advection, implicit CN for diffusion
        u_star = (num_cn * u_hat + dt_exact * n0) / den_cn
        n1 = N_op * u_star
        # Corrector: Heun/trapezoidal for advection, implicit CN for diffusion
        u_hat = (num_cn * u_hat + 0.5 * dt_exact * (n0 + n1)) / den_cn

    u_num = np.fft.ifft(u_hat).real
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    u_true = exact_solution(x, t_end, c, nu)

    return {
        "x": x,
        "u_num": u_num,
        "u_true": u_true,
        "l2_err": l2_error(u_num, u_true, domain_length=TWO_PI),
        "linf_err": linf_error(u_num, u_true),
        "nfev": 2 * n_steps,
        "steps": n_steps,
        "time_ms": elapsed_ms,
        "dt": dt_exact,
    }


def run_benchmark() -> dict:
    """Run all three parts of Benchmark 2 and print structured tables."""
    # Part 1: Pure advection spatial convergence
    print("=== Part 1 — Pure Advection (c=1.0, ν=0.0, t=1.0): Spatial Convergence ===")
    print(f"{'N':>4} | {'L2 Error':>10} | {'Linf Error':>10} | {'nfev':>6} | {'Time(ms)':>8}")
    print("-" * 49)
    adv_rows = []
    for N in [8, 16, 32, 64]:
        res = solve_mol_ivp(N, t_end=1.0, c=1.0, nu=0.0, method="DOP853", rtol=1e-13, atol=1e-15)
        adv_rows.append((N, res))
        print(
            f"{N:>4d} | {res['l2_err']:>10.2e} | {res['linf_err']:>10.2e} | "
            f"{res['nfev']:>6d} | {res['time_ms']:>8.2f}"
        )
    assert adv_rows[-1][1]["l2_err"] < 1e-12, "Pure advection should converge spectrally!"

    # Part 2: Advection-Diffusion O(N^2) stiffness scaling (RK45 vs. BDF vs. Radau vs. IMEX)
    c, nu, t_end = 1.0, 0.1, 1.0
    ns = [16, 32, 64, 128, 256]
    print(f"\n=== Part 2 — Advection-Diffusion Stiffness (c={c}, ν={nu}, t={t_end}) ===")
    print(
        f"{'Method':<10} | {'N':>4} | {'|λ_max|':>8} | {'Steps':>6} | {'nfev':>7} | "
        f"{'Time(ms)':>8} | {'L2 Error':>10}"
    )
    print("-" * 71)

    stiff_results: dict[str, list[tuple[int, dict]]] = {"RK45": [], "BDF": [], "Radau": [], "IMEX-CN": []}
    for N in ns:
        lam_max = nu * ((N / 2.0) ** 2)
        for method in ("RK45", "BDF", "Radau"):
            res = solve_mol_ivp(N, t_end=t_end, c=c, nu=nu, method=method, rtol=1e-6, atol=1e-8)
            stiff_results[method].append((N, res))
            print(
                f"{method:<10} | {N:>4d} | {lam_max:>8.1f} | {res['steps']:>6d} | "
                f"{res['nfev']:>7d} | {res['time_ms']:>8.2f} | {res['l2_err']:>10.2e}"
            )

        # Fixed-dt IMEX (dt=0.005 stays well inside advection CFL for N <= 256)
        imex = solve_imex_cn_heun(N, t_end=t_end, dt=0.005, c=c, nu=nu)
        stiff_results["IMEX-CN"].append((N, imex))
        print(
            f"{'IMEX-CN':<10} | {N:>4d} | {lam_max:>8.1f} | {imex['steps']:>6d} | "
            f"{imex['nfev']:>7d} | {imex['time_ms']:>8.2f} | {imex['l2_err']:>10.2e}"
        )

    # Confirm explicit RK45 steps scale roughly O(N^2) between N=64 and N=256
    rk_64 = stiff_results["RK45"][2][1]["steps"]
    rk_256 = stiff_results["RK45"][4][1]["steps"]
    assert rk_256 > 10 * rk_64, f"Expected O(N^2) step growth for RK45, got {rk_64} -> {rk_256}"

    # Part 3: Temporal order verification of IMEX-CN-Heun (expected O(dt^2))
    print("\n=== Part 3 — IMEX-CN-Heun Temporal Convergence (N=64, c=1.0, ν=0.1, t=1.0) ===")
    print(f"{'dt (s)':>8} | {'Steps':>6} | {'L2 Error':>10} | {'Observed Order p':>16}")
    print("-" * 50)
    dts = [0.04, 0.02, 0.01, 0.005, 0.0025]
    imex_conv = []
    prev_err = None
    for dt in dts:
        res = solve_imex_cn_heun(64, t_end=1.0, dt=dt, c=1.0, nu=0.1)
        order_str = "       -" if prev_err is None else f"{np.log2(prev_err / res['l2_err']):16.2f}"
        print(f"{dt:>8.4f} | {res['steps']:>6d} | {res['l2_err']:>10.2e} | {order_str}")
        if prev_err is not None:
            order = float(np.log2(prev_err / res["l2_err"]))
            imex_conv.append((dt, res["l2_err"], order))
        prev_err = res["l2_err"]

    assert imex_conv[-1][2] > 1.95, f"Expected 2nd-order IMEX convergence, got {imex_conv[-1][2]:.2f}"
    print("\n[PASS] Benchmark 2 verified: spectral spatial accuracy, O(N^2) RK45 stiffness, O(dt^2) IMEX.")

    return {"stiff_results": stiff_results, "imex_conv": imex_conv}


def plot_benchmark(data: dict) -> None:
    """Save 3-panel stiffness & IMEX convergence figure."""
    import matplotlib.pyplot as plt

    stiff = data["stiff_results"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Track C Benchmark 2: Fourier Method of Lines & IMEX Stiffness", fontweight="bold")

    colors = {"RK45": "tab:blue", "BDF": "tab:orange", "Radau": "tab:red", "IMEX-CN": "tab:green"}
    markers = {"RK45": "o", "BDF": "v", "Radau": "D", "IMEX-CN": "s"}

    # Panel 1: Steps vs N (showing O(N^2) explosion for explicit RK45)
    for name, rows in stiff.items():
        ns = [n for n, _ in rows]
        steps = [r["steps"] for _, r in rows]
        axes[0].loglog(ns, steps, label=name, color=colors[name], marker=markers[name])
    ns_ref = np.array([32, 256], dtype=float)
    axes[0].loglog(ns_ref, 0.05 * ns_ref ** 2, "k--", alpha=0.5, label="O(N²) slope")
    axes[0].set_xlabel("Grid Size N")
    axes[0].set_ylabel("Time Steps")
    axes[0].set_title("Diffusion Stiffness: Steps vs. N")
    axes[0].grid(True, which="both", ls="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    # Panel 2: Wall-Clock Time vs N
    for name, rows in stiff.items():
        ns = [n for n, _ in rows]
        times = [r["time_ms"] for _, r in rows]
        axes[1].loglog(ns, times, label=name, color=colors[name], marker=markers[name])
    axes[1].set_xlabel("Grid Size N")
    axes[1].set_ylabel("Wall-Clock Time (ms)")
    axes[1].set_title("Runtime Scaling vs. N")
    axes[1].grid(True, which="both", ls="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    # Panel 3: Exact vs IMEX-CN solution snapshot at t=1.0
    sample = stiff["IMEX-CN"][2][1]  # N=64
    axes[2].plot(sample["x"], np.exp(np.sin(sample["x"])), "--", color="gray", label="u(x, 0)")
    axes[2].plot(sample["x"], sample["u_true"], color="black", lw=2, label="Exact u(x, 1)")
    axes[2].plot(sample["x"], sample["u_num"], "o", ms=3, color="tab:green", label="IMEX-CN (N=64)")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("u(x, t)")
    axes[2].set_title("Advection-Diffusion Profile (t=1.0 s)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("spectral_mol_stiffness.png", dpi=150)
    print("Saved plot to spectral_mol_stiffness.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track C Benchmark 2: Fourier MOL advection-diffusion & IMEX.")
    parser.add_argument("--plot", action="store_true", help="Save stiffness & profile figure.")
    args = parser.parse_args()

    out = run_benchmark()
    if args.plot:
        plot_benchmark(out)
