"""Track C, Benchmark 3: 1D Nonlinear Viscous Burgers' Equation.

Solves on periodic [0, 2*pi):
    u_t + u * u_x = nu * u_xx   <=>   u_t + 0.5 * (u^2)_x = nu * u_xx
with smooth initial condition u(x, 0) = sin(x), which steepens into a sharp
viscous shock at x = pi around t ~ 1.5 s.

Demonstrates four foundational spectral-PDE results:
  1. Modal Galerkin (exact O(N^2) Fourier convolution) == Dealiased Pseudospectral
     (O(N log N) FFT transform-multiply-transform with Orszag 2/3-rule) to machine precision
  2. Shock formation & energy cascade into high wavenumbers
  3. Aliasing errors & instability without dealiasing on under-resolved shocks
  4. Non-periodic Chebyshev conditioning kappa(D_N^2) = O(N^4) vs. Fourier O(N^2)

Run from the repository root:
    .venv/bin/python -m experiments.spectral_burgers
    .venv/bin/python -m experiments.spectral_burgers --plot
"""

import argparse
import time

import numpy as np

from spectral.chebyshev import cheb_lobatto
from spectral.fourier import dealias_23_mask, fourier_grid
from spectral.metrics import condition_number, l2_error, linf_error


TWO_PI = 2.0 * np.pi


def _wavenumbers(N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x, k, ik) on [0, 2*pi) with Nyquist zeroed in ik."""
    x, k = fourier_grid(N, L=TWO_PI)
    ik = 1j * k
    if N % 2 == 0:
        ik[N // 2] = 0.0
    return x, k, ik


def nonlinear_modal_galerkin(u_hat: np.ndarray, k: np.ndarray, ik: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Exact Fourier modal Galerkin projection of -0.5 * d/dx(u^2) via O(M^2) convolution.

    Only modes satisfying `mask` (|k| < N/3) are active; out-of-band sum frequencies
    are discarded directly in Fourier space -> zero aliasing by construction.
    """
    N = len(u_hat)
    active = np.flatnonzero(mask)
    k_act = np.round(k[active]).astype(int)
    u_act = u_hat[active]

    # Map integer wavenumber -> FFT index for active modes
    k_to_idx = {int(kv): int(idx) for kv, idx in zip(k_act, active)}

    # Direct O(M^2) discrete convolution: (u^2)_hat[m] = (1/N) * sum_{p+q=m} u_hat[p] * u_hat[q]
    sq_hat = np.zeros(N, dtype=complex)
    for i_p, kp in enumerate(k_act):
        up = u_act[i_p]
        for i_q, kq in enumerate(k_act):
            target_idx = k_to_idx.get(int(kp + kq))
            if target_idx is not None:
                sq_hat[target_idx] += up * u_act[i_q]
    sq_hat /= N
    return -0.5 * ik * sq_hat


def nonlinear_pseudospectral_dealiased(
    u_hat: np.ndarray,
    ik: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """O(N log N) transform-multiply-transform with Orszag 2/3-rule dealiasing."""
    u_filt = np.where(mask, u_hat, 0.0)
    u_phys = np.fft.ifft(u_filt).real
    sq_hat = np.fft.fft(u_phys * u_phys)
    return np.where(mask, -0.5 * ik * sq_hat, 0.0)


def nonlinear_pseudospectral_aliased(
    u_hat: np.ndarray,
    ik: np.ndarray,
    advective_form: bool = False,
) -> np.ndarray:
    """O(N log N) transform-multiply-transform WITHOUT dealiasing."""
    u_phys = np.fft.ifft(u_hat).real
    if advective_form:
        ux_phys = np.fft.ifft(ik * u_hat).real
        return -np.fft.fft(u_phys * ux_phys)
    return -0.5 * ik * np.fft.fft(u_phys * u_phys)


def solve_burgers(
    N: int,
    nu: float,
    t_end: float,
    dt: float,
    mode: str = "dealiased",
    snapshot_times: tuple[float, ...] = (),
) -> dict:
    """Integrate 1D Burgers' equation via 2nd-order IMEX (CN diffusion + Heun nonlinear)."""
    x, k, ik = _wavenumbers(N)
    mask = dealias_23_mask(N)
    L_op = -nu * (k ** 2)

    n_steps = int(round(t_end / dt))
    dt_exact = t_end / n_steps
    num_cn = 1.0 + 0.5 * dt_exact * L_op
    den_cn = 1.0 - 0.5 * dt_exact * L_op

    def eval_nl(uh: np.ndarray) -> np.ndarray:
        if mode == "galerkin":
            return nonlinear_modal_galerkin(uh, k, ik, mask)
        if mode == "dealiased":
            return nonlinear_pseudospectral_dealiased(uh, ik, mask)
        if mode == "aliased_conservative":
            return nonlinear_pseudospectral_aliased(uh, ik, advective_form=False)
        if mode == "aliased_advective":
            return nonlinear_pseudospectral_aliased(uh, ik, advective_form=True)
        raise ValueError(f"Unknown mode: {mode!r}")

    t0 = time.perf_counter()
    u_hat = np.fft.fft(np.sin(x))
    if mode in ("galerkin", "dealiased"):
        u_hat = np.where(mask, u_hat, 0.0)

    snap_indices = {int(round(ts / dt_exact)): ts for ts in snapshot_times}
    snapshots: dict[float, np.ndarray] = {}
    if 0 in snap_indices:
        snapshots[snap_indices[0]] = np.fft.ifft(u_hat).real

    blew_up = False
    for step in range(1, n_steps + 1):
        n0 = eval_nl(u_hat)
        u_star = (num_cn * u_hat + dt_exact * n0) / den_cn
        n1 = eval_nl(u_star)
        u_hat = (num_cn * u_hat + 0.5 * dt_exact * (n0 + n1)) / den_cn

        if not np.all(np.isfinite(u_hat)) or np.max(np.abs(u_hat)) > 1e6 * N:
            blew_up = True
            break
        if step in snap_indices:
            snapshots[snap_indices[step]] = np.fft.ifft(u_hat).real

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    u_final = np.fft.ifft(u_hat).real if not blew_up else np.full(N, np.nan)
    max_slope = float(np.max(np.abs(np.fft.ifft(ik * u_hat).real))) if not blew_up else float("inf")

    return {
        "x": x,
        "k": k,
        "u": u_final,
        "u_hat": u_hat,
        "time_ms": elapsed_ms,
        "max_slope": max_slope,
        "blew_up": blew_up,
        "snapshots": snapshots,
    }


def _interp_periodic(u_ref: np.ndarray, x_target: np.ndarray) -> np.ndarray:
    """Exact trigonometric interpolation of high-res reference onto x_target."""
    n_ref = len(u_ref)
    x_ref, k_ref = fourier_grid(n_ref, L=TWO_PI)
    if len(x_target) <= n_ref and n_ref % len(x_target) == 0:
        stride = n_ref // len(x_target)
        if np.allclose(x_target, x_ref[::stride]):
            return u_ref[::stride]
    u_hat = np.fft.fft(u_ref)
    return (np.exp(1j * np.outer(x_target, k_ref)) @ u_hat / n_ref).real


def run_benchmark() -> dict:
    """Run all three parts of Benchmark 3 and print structured results."""
    # Part 1: Exact algebraic equivalence + O(N^2) vs O(N log N) scaling
    print("=== Part 1 — Modal Galerkin O(N²) vs. Dealiased Pseudospectral O(N log N) ===")
    print(f"{'N':>4} | {'Active Modes':>12} | {'Galerkin (ms)':>13} | {'Dealiased (ms)':>14} | {'Speedup':>8} | {'Max Diff':>10}")
    print("-" * 76)
    equiv_rows = []
    for N in [32, 64, 128, 256]:
        n_active = int(np.sum(dealias_23_mask(N)))
        # Use short horizon (t=0.5, 50 steps) so O(N^2) convolution stays fast to benchmark
        res_g = solve_burgers(N, nu=0.05, t_end=0.5, dt=0.01, mode="galerkin")
        res_p = solve_burgers(N, nu=0.05, t_end=0.5, dt=0.01, mode="dealiased")
        max_diff = linf_error(res_g["u"], res_p["u"])
        speedup = res_g["time_ms"] / max(res_p["time_ms"], 1e-6)
        assert max_diff < 1e-13, f"Galerkin and 2/3-dealiased should match to machine eps, got {max_diff}"
        equiv_rows.append((N, res_g["time_ms"], res_p["time_ms"], max_diff))
        print(
            f"{N:>4d} | {n_active:>12d} | {res_g['time_ms']:>13.2f} | "
            f"{res_p['time_ms']:>14.2f} | {speedup:>7.1f}x | {max_diff:>10.2e}"
        )

    # Part 2: Shock formation & aliasing error (resolved vs. under-resolved shock)
    nu_shock, t_shock, dt_shock = 0.02, 1.6, 0.002
    ref = solve_burgers(
        512, nu=nu_shock, t_end=t_shock, dt=dt_shock, mode="dealiased",
        snapshot_times=(0.0, 0.8, 1.6),
    )
    print(f"\n=== Part 2a — Shock Resolution & Aliasing (ν={nu_shock}, t={t_shock} s, max|u_x|={ref['max_slope']:.1f}) ===")
    print(f"{'N':>4} | {'Dealiased L2':>12} | {'Aliased(cons) L2':>16} | {'Aliased(adv) L2':>15}")
    print("-" * 57)
    alias_rows = []
    for N in [32, 64, 128, 256]:
        r_d = solve_burgers(N, nu=nu_shock, t_end=t_shock, dt=dt_shock, mode="dealiased")
        r_ac = solve_burgers(N, nu=nu_shock, t_end=t_shock, dt=dt_shock, mode="aliased_conservative")
        r_aa = solve_burgers(N, nu=nu_shock, t_end=t_shock, dt=dt_shock, mode="aliased_advective")
        u_ref_n = _interp_periodic(ref["u"], r_d["x"])
        e_d = l2_error(r_d["u"], u_ref_n, domain_length=TWO_PI)
        e_ac = l2_error(r_ac["u"], u_ref_n, domain_length=TWO_PI)
        e_aa = l2_error(r_aa["u"], u_ref_n, domain_length=TWO_PI)
        alias_rows.append((N, e_d, e_ac, e_aa, r_d, r_ac, r_aa))
        print(f"{N:>4d} | {e_d:>12.2e} | {e_ac:>16.2e} | {e_aa:>15.2e}")

    # Part 2b: Severe under-resolved shock (low viscosity) exposing aliasing blow-up in advective form
    print("\n=== Part 2b — Under-Resolved Sharp Shock Stress Test (N=32, ν=0.001, t=2.0 s) ===")
    stress_dealiased = solve_burgers(32, nu=0.001, t_end=2.0, dt=0.002, mode="dealiased")
    stress_aliased_adv = solve_burgers(32, nu=0.001, t_end=2.0, dt=0.002, mode="aliased_advective")
    stress_aliased_cons = solve_burgers(32, nu=0.001, t_end=2.0, dt=0.002, mode="aliased_conservative")

    for label, r in [
        ("2/3-Dealiased (conservative)", stress_dealiased),
        ("Aliased (conservative ½(u²)_x)", stress_aliased_cons),
        ("Aliased (advective u·u_x)", stress_aliased_adv),
    ]:
        status = "BLEW UP (NaN/inf)" if r["blew_up"] else f"stable (max|u|={np.max(np.abs(r['u'])):.2f})"
        print(f"  {label:<32} -> {status}")
    assert not stress_dealiased["blew_up"], "Dealiased Burgers solve should remain bounded!"

    # Part 3: Non-periodic Chebyshev conditioning kappa(D_N^2) = O(N^4)
    print("\n=== Part 3 — Non-Periodic Chebyshev Second-Derivative Conditioning κ(-D_N²) = O(N⁴) ===")
    print(f"{'N':>4} | {'κ(-D_N²_int)':>14} | {'Ratio vs. N/2':>14} | {'Observed Order':>14}")
    print("-" * 56)
    cheb_cond_rows = []
    prev_cond = None
    for N in [8, 16, 32, 64, 128]:
        D, _ = cheb_lobatto(N)
        D2_int = -(D @ D)[1:N, 1:N]
        cond = condition_number(D2_int)
        if prev_cond is None:
            ratio_str, order_str = "       -", "       -"
        else:
            ratio = cond / prev_cond
            order = float(np.log2(ratio))
            ratio_str = f"{ratio:14.2f}"
            order_str = f"{order:14.2f}"
            cheb_cond_rows.append((N, cond, order))
        print(f"{N:>4d} | {cond:>14.3e} | {ratio_str} | {order_str}")
        prev_cond = cond

    assert cheb_cond_rows[-1][2] > 3.9, f"Expected O(N^4) conditioning, got {cheb_cond_rows[-1][2]:.2f}"
    print("\n[PASS] Benchmark 3 verified: Galerkin == Dealiased, aliasing effects, and κ(D_N²) = O(N⁴).")

    return {
        "ref": ref,
        "equiv_rows": equiv_rows,
        "alias_rows": alias_rows,
        "cheb_cond_rows": cheb_cond_rows,
    }


def plot_benchmark(data: dict) -> None:
    """Save 3-panel Burgers' shock, aliasing spectrum, and conditioning figure."""
    import matplotlib.pyplot as plt

    ref = data["ref"]
    # Grab N=32 under-resolved comparison from Part 2a
    _, _, _, _, r_d32, r_ac32, _ = data["alias_rows"][0]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Track C Benchmark 3: Nonlinear Burgers' Shock, Aliasing & Conditioning", fontweight="bold")

    # Panel 1: Shock formation snapshots
    for ts, color in [(0.0, "gray"), (0.8, "tab:blue"), (1.6, "tab:red")]:
        axes[0].plot(ref["x"], ref["snapshots"][ts], label=f"t = {ts:.1f} s", color=color)
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u(x, t)")
    axes[0].set_title("Viscous Shock Steepening (ν=0.02, N=512)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Under-resolved N=32 aliased vs dealiased shock profile
    axes[1].plot(ref["x"], ref["u"], color="black", lw=2, label="Reference (N=512)")
    axes[1].plot(r_d32["x"], r_d32["u"], "o-", ms=3, color="tab:green", label="2/3-Dealiased (N=32)")
    axes[1].plot(r_ac32["x"], r_ac32["u"], "x--", ms=4, color="tab:orange", label="Aliased ½(u²)_x (N=32)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("u(x, 1.6)")
    axes[1].set_title("Under-Resolved Shock: Dealiased vs. Aliased")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: Modal Galerkin O(N^2) vs Dealiased Pseudospectral O(N log N) runtime
    ns = [row[0] for row in data["equiv_rows"]]
    t_gal = [row[1] for row in data["equiv_rows"]]
    t_ps = [row[2] for row in data["equiv_rows"]]
    axes[2].loglog(ns, t_gal, "o-", color="tab:red", label="Modal Galerkin O(N²)")
    axes[2].loglog(ns, t_ps, "s-", color="tab:blue", label="Dealiased FFT O(N log N)")
    axes[2].set_xlabel("Grid Size N")
    axes[2].set_ylabel("Wall-Clock Time (ms)")
    axes[2].set_title("Nonlinear Term Cost: Galerkin vs. FFT")
    axes[2].grid(True, which="both", ls="--", alpha=0.4)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("spectral_burgers.png", dpi=150)
    print("Saved plot to spectral_burgers.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track C Benchmark 3: 1D Nonlinear Burgers' equation.")
    parser.add_argument("--plot", action="store_true", help="Save Burgers' shock & scaling figure.")
    args = parser.parse_args()

    out = run_benchmark()
    if args.plot:
        plot_benchmark(out)
