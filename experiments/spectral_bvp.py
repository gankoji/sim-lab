"""Track C, Benchmark 1: 1D Steady Poisson / Helmholtz BVP via Weighted Residuals.

Solves:
    -u''(x) + lam * u(x) = f(x)   on [-1, 1],   u(-1) = u(1) = 0

Compares three Method of Weighted Residuals (MWR) discretizations of degree N:
  1. Collocation    (pseudospectral at interior Chebyshev-Gauss-Lobatto nodes)
  2. Galerkin       (Chebyshev-Shen basis phi_k = T_k - T_{k+2}, weak L2 form)
  3. Least-Squares  (minimizes ||-u'' + lam*u - f||_2 via QR over Shen basis)

Demonstrates:
  - Case A (Smooth):        exponential/spectral convergence down to ~1e-14
  - Case B (Discontinuous): algebraic drop (Gibbs effect) for f(x) = sign(x)
  - Operator conditioning:  O(N^4) for strong-form operators vs. O(N^2-N^3) weak form

Run from the repository root:
    .venv/bin/python -m experiments.spectral_bvp
    .venv/bin/python -m experiments.spectral_bvp --plot
"""

import argparse
from typing import Callable

import numpy as np

from spectral.chebyshev import (
    cheb_lobatto,
    cheb_polys_and_derivs,
    clenshaw_curtis_weights,
    shen_dirichlet_basis,
)
from spectral.fourier import dealias_23, fourier_diff, fourier_grid
from spectral.metrics import SpectralResult, condition_number, l2_error, linf_error


def _gauss_legendre_rule(n_pts: int, split_zero: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [-1, 1], optionally split at x = 0."""
    xi, wi = np.polynomial.legendre.leggauss(n_pts)
    if not split_zero:
        return xi, wi
    # Map [-1, 1] -> [-1, 0] and [0, 1] so discontinuous integrands at x=0 are exact
    x_left = 0.5 * (xi - 1.0)
    x_right = 0.5 * (xi + 1.0)
    w_half = 0.5 * wi
    return np.concatenate([x_left, x_right]), np.concatenate([w_half, w_half])


def verify_primitives() -> None:
    """Quick sanity checks for Chebyshev and Fourier core primitives."""
    # 1. Chebyshev recurrence derivatives match Lobatto differentiation matrix D
    N = 16
    D, x = cheb_lobatto(N)
    T, dT, d2T = cheb_polys_and_derivs(x, N)
    err_d1 = float(np.max(np.abs(D @ T - dT)))
    err_d2 = float(np.max(np.abs((D @ D) @ T - d2T)))
    assert err_d1 < 1e-11 and err_d2 < 1e-9

    # 2. Clenshaw-Curtis quadrature exactness on x^6 (integral on [-1,1] = 2/7)
    w_cc = clenshaw_curtis_weights(N)
    quad_err = abs(float(np.sum(w_cc * (x ** 6))) - 2.0 / 7.0)
    assert quad_err < 1e-14

    # 3. Fourier spectral derivative on smooth periodic function exp(sin(x))
    xf, _ = fourier_grid(32)
    u = np.exp(np.sin(xf))
    du_exact = np.cos(xf) * u
    du_num = fourier_diff(u, order=1)
    f_err = linf_error(du_num, du_exact)
    assert f_err < 1e-12

    # 4. Fourier 2/3-rule dealiasing zeroes high modes while keeping low modes intact
    u_hat = np.ones(24, dtype=complex)
    filtered = dealias_23(u_hat)
    assert filtered[0] == 1.0 and filtered[12] == 0.0

    print(
        f"[PASS] Primitives | cheb_D1={err_d1:.1e}, cc_quad={quad_err:.1e}, "
        f"fourier_d1={f_err:.1e}"
    )


def solve_collocation(
    N: int,
    lam: float,
    f_rhs: Callable[[np.ndarray], np.ndarray],
    x_eval: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Pseudospectral collocation: (-D^2_int + lam*I) u_int = f_int."""
    D, x = cheb_lobatto(N)
    D2 = D @ D
    A = -D2[1:N, 1:N] + lam * np.eye(N - 1)
    b = f_rhs(x[1:N])

    u_nodal = np.zeros(N + 1, dtype=float)
    u_nodal[1:N] = np.linalg.solve(A, b)

    # Convert nodal polynomial to Chebyshev modes to evaluate cleanly on x_eval
    T_lob, _, _ = cheb_polys_and_derivs(x, N)
    coeffs = np.linalg.solve(T_lob, u_nodal)
    T_eval, _, _ = cheb_polys_and_derivs(x_eval, N)
    return T_eval @ coeffs, condition_number(A)


def solve_galerkin(
    N: int,
    lam: float,
    f_rhs: Callable[[np.ndarray], np.ndarray],
    x_eval: np.ndarray,
    split_zero: bool = False,
) -> tuple[np.ndarray, float]:
    """Chebyshev-Galerkin in weak L2 form: integral(u'v' + lam*u*v) = integral(f*v)."""
    x_q, w_q = _gauss_legendre_rule(N + 4, split_zero=split_zero)
    Phi_q, dPhi_q, _ = shen_dirichlet_basis(x_q, N)

    K = (dPhi_q.T * w_q) @ dPhi_q
    M = (Phi_q.T * w_q) @ Phi_q
    A = K + lam * M
    b = Phi_q.T @ (w_q * f_rhs(x_q))

    c = np.linalg.solve(A, b)
    Phi_eval, _, _ = shen_dirichlet_basis(x_eval, N)
    return Phi_eval @ c, condition_number(A)


def solve_least_squares(
    N: int,
    lam: float,
    f_rhs: Callable[[np.ndarray], np.ndarray],
    x_eval: np.ndarray,
    split_zero: bool = False,
) -> tuple[np.ndarray, float]:
    """Least-Squares Weighted Residual: minimize ||-u'' + lam*u - f||_L2 via QR."""
    x_q, w_q = _gauss_legendre_rule(N + 4, split_zero=split_zero)
    Phi_q, _, d2Phi_q = shen_dirichlet_basis(x_q, N)

    # Weighted residual operator: sqrt(w_q) * (L * Phi_q)
    sqrt_w = np.sqrt(w_q)
    L_mat = (-d2Phi_q + lam * Phi_q) * sqrt_w[:, None]
    rhs_w = f_rhs(x_q) * sqrt_w

    c, *_ = np.linalg.lstsq(L_mat, rhs_w, rcond=None)
    Phi_eval, _, _ = shen_dirichlet_basis(x_eval, N)
    return Phi_eval @ c, condition_number(L_mat)


def run_bvp_benchmark(ns: list[int]) -> list[SpectralResult]:
    """Run Smooth Helmholtz and Discontinuous Poisson benchmarks across N."""
    cases = [
        {
            "name": "smooth_helmholtz",
            "title": "Case A — Smooth Helmholtz: -u'' + 2u = f,  u(x) = exp(x)·sin(πx)",
            "lam": 2.0,
            "split_zero": False,
            "u_exact": lambda x: np.exp(x) * np.sin(np.pi * x),
            "f_rhs": lambda x: (
                -np.exp(x) * ((1.0 - np.pi**2) * np.sin(np.pi * x) + 2.0 * np.pi * np.cos(np.pi * x))
                + 2.0 * np.exp(x) * np.sin(np.pi * x)
            ),
        },
        {
            "name": "discontinuous_poisson",
            "title": "Case B — Discontinuous Poisson: -u'' = sign(x),  u(x) = 0.5·x·(1 - |x|)",
            "lam": 0.0,
            "split_zero": True,
            "u_exact": lambda x: 0.5 * x * (1.0 - np.abs(x)),
            "f_rhs": lambda x: np.sign(x),
        },
    ]

    methods = [
        ("Collocation", lambda N, c, xe: solve_collocation(N, c["lam"], c["f_rhs"], xe)),
        ("Galerkin", lambda N, c, xe: solve_galerkin(N, c["lam"], c["f_rhs"], xe, split_zero=c["split_zero"])),
        ("LeastSquares", lambda N, c, xe: solve_least_squares(N, c["lam"], c["f_rhs"], xe, split_zero=c["split_zero"])),
    ]

    all_results: list[SpectralResult] = []

    for case in cases:
        x_eval, w_eval = _gauss_legendre_rule(120, split_zero=case["split_zero"])
        u_true = case["u_exact"](x_eval)

        print(f"\n=== {case['title']} ===")
        print(f"{'Method':<13} | {'N':>3} | {'L2 Error':>10} | {'Linf Error':>10} | {'cond(A)':>10}")
        print("-" * 58)

        for method_name, solver_fn in methods:
            for N in ns:
                u_num, cond = solver_fn(N, case, x_eval)
                res = SpectralResult(
                    method=method_name,
                    case=case["name"],
                    N=N,
                    l2_err=l2_error(u_num, u_true, weights=w_eval),
                    linf_err=linf_error(u_num, u_true),
                    cond=cond,
                )
                all_results.append(res)
                print(
                    f"{res.method:<13} | {res.N:>3d} | {res.l2_err:>10.2e} | "
                    f"{res.linf_err:>10.2e} | {res.cond:>10.2e}"
                )

    return all_results


def plot_results(results: list[SpectralResult]) -> None:
    """Save 3-panel convergence & conditioning summary plot."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Track C Benchmark 1: Chebyshev Weighted-Residual Methods", fontweight="bold")

    styles = {
        "Collocation": ("tab:blue", "o"),
        "Galerkin": ("tab:orange", "s"),
        "LeastSquares": ("tab:green", "^"),
    }

    for ax, case_name, title in [
        (axes[0], "smooth_helmholtz", "Smooth f(x): Exponential Convergence"),
        (axes[1], "discontinuous_poisson", "Discontinuous f(x)=sign(x): Algebraic Drop"),
    ]:
        for m_name, (color, marker) in styles.items():
            sub = [r for r in results if r.case == case_name and r.method == m_name]
            ax.semilogy(
                [r.N for r in sub],
                [r.l2_err for r in sub],
                label=m_name,
                color=color,
                marker=marker,
            )
        ax.set_xlabel("Polynomial Degree N")
        ax.set_ylabel("L2 Error")
        ax.set_title(title)
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend(fontsize=8)

    ax_c = axes[2]
    for m_name, (color, marker) in styles.items():
        sub = [r for r in results if r.case == "smooth_helmholtz" and r.method == m_name]
        ax_c.loglog(
            [r.N for r in sub],
            [r.cond for r in sub],
            label=m_name,
            color=color,
            marker=marker,
        )
    ax_c.set_xlabel("Polynomial Degree N")
    ax_c.set_ylabel("Condition Number κ(A)")
    ax_c.set_title("Operator Conditioning vs. N")
    ax_c.grid(True, which="both", ls="--", alpha=0.4)
    ax_c.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("spectral_bvp_convergence.png", dpi=150)
    print("\nSaved plot to spectral_bvp_convergence.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track C Benchmark 1: 1D Chebyshev BVP comparison.")
    parser.add_argument("--plot", action="store_true", help="Save convergence and conditioning figure.")
    args = parser.parse_args()

    verify_primitives()
    results = run_bvp_benchmark(ns=[4, 8, 12, 16, 20, 24, 32, 48])

    if args.plot:
        plot_results(results)
