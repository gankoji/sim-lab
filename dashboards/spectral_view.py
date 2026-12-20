"""Interactive Track C (Spectral & Weighted-Residual Lab) view for dashboards/app.py.

Reuses the exact solvers from experiments/spectral_{bvp,mol,burgers}.py so there
is zero duplicated numerical code between CLI benchmarks and the browser UI.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from experiments.spectral_burgers import _interp_periodic, solve_burgers
from experiments.spectral_bvp import (
    _gauss_legendre_rule,
    solve_collocation,
    solve_galerkin,
    solve_least_squares,
)
from experiments.spectral_mol import exact_solution, solve_imex_cn_heun, solve_mol_ivp
from spectral.chebyshev import cheb_lobatto
from spectral.metrics import condition_number, l2_error, linf_error


TWO_PI = 2.0 * np.pi


@st.cache_data(show_spinner=False)
def _run_bvp_sweep(case_key: str, lam: float, ns: tuple[int, ...]) -> dict:
    """Compute BVP convergence & conditioning across N for all 3 MWR methods."""
    if case_key == "smooth":
        split_zero = False
        u_exact = lambda x: np.exp(x) * np.sin(np.pi * x)
        f_rhs = lambda x: (
            -np.exp(x) * ((1.0 - np.pi**2) * np.sin(np.pi * x) + 2.0 * np.pi * np.cos(np.pi * x))
            + lam * np.exp(x) * np.sin(np.pi * x)
        )
    else:
        split_zero = True
        u_exact = lambda x: 0.5 * x * (1.0 - np.abs(x))
        f_rhs = lambda x: np.sign(x)

    x_eval, w_eval = _gauss_legendre_rule(120, split_zero=split_zero)
    order = np.argsort(x_eval)
    x_eval, w_eval = x_eval[order], w_eval[order]
    u_true = u_exact(x_eval)

    methods = {
        "Collocation": lambda N: solve_collocation(N, lam, f_rhs, x_eval),
        "Galerkin": lambda N: solve_galerkin(N, lam, f_rhs, x_eval, split_zero=split_zero),
        "LeastSquares": lambda N: solve_least_squares(N, lam, f_rhs, x_eval, split_zero=split_zero),
    }

    records: dict[str, dict[str, list]] = {
        m: {"N": [], "l2": [], "linf": [], "cond": [], "profiles": {}}
        for m in methods
    }
    for m_name, fn in methods.items():
        for N in ns:
            u_num, cond = fn(N)
            records[m_name]["N"].append(N)
            records[m_name]["l2"].append(l2_error(u_num, u_true, weights=w_eval))
            records[m_name]["linf"].append(linf_error(u_num, u_true))
            records[m_name]["cond"].append(cond)
            records[m_name]["profiles"][N] = u_num

    return {"x_eval": x_eval, "u_true": u_true, "records": records}


def _render_bvp_tab() -> None:
    st.markdown(
        "**Benchmark 1 — 1D Steady BVP (`−u'' + λ u = f`, `u(±1) = 0`):** "
        "Compare three Method of Weighted Residuals discretizations on Chebyshev polynomials. "
        "Switch between smooth and discontinuous forcing to see **exponential (spectral) convergence** "
        "collapse into **algebraic convergence**, and compare **O(N⁴)** strong-form conditioning against **O(N²)** weak-form Galerkin."
    )

    c1, c2, c3 = st.columns([2, 1, 1])
    case_choice = c1.radio(
        "Forcing function f(x)",
        ["Smooth Helmholtz: u(x) = exp(x)·sin(πx)", "Discontinuous Poisson: f(x) = sign(x)"],
        horizontal=True,
    )
    is_smooth = case_choice.startswith("Smooth")
    lam = c2.slider("Helmholtz λ", 0.0, 10.0, 2.0 if is_smooth else 0.0, 0.5, disabled=not is_smooth)
    if not is_smooth:
        lam = 0.0

    ns = (4, 8, 12, 16, 20, 24, 32, 48)
    n_inspect = c3.select_slider("Inspect degree N", options=list(ns), value=12)

    data = _run_bvp_sweep("smooth" if is_smooth else "discontinuous", float(lam), ns)
    recs = data["records"]

    # Headline metrics at inspected N
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Galerkin L₂ (N={n_inspect})", f"{recs['Galerkin']['l2'][ns.index(n_inspect)]:.2e}")
    m2.metric(f"Collocation L₂ (N={n_inspect})", f"{recs['Collocation']['l2'][ns.index(n_inspect)]:.2e}")
    m3.metric(f"Galerkin κ(A) (N={n_inspect})", f"{recs['Galerkin']['cond'][ns.index(n_inspect)]:.1e}")
    m4.metric(f"Collocation κ(A) (N={n_inspect})", f"{recs['Collocation']['cond'][ns.index(n_inspect)]:.1e}")

    colors = {"Collocation": "#1f77b4", "Galerkin": "#ff7f0e", "LeastSquares": "#2ca02c"}

    # Row 1: Convergence + Conditioning
    fig_conv = make_subplots(
        rows=1, cols=2,
        subplot_titles=("L₂ Error vs. Polynomial Degree N", "Operator Condition Number κ(A) vs. N"),
    )
    for m_name, color in colors.items():
        r = recs[m_name]
        fig_conv.add_trace(
            go.Scatter(x=r["N"], y=r["l2"], mode="lines+markers", name=m_name, line=dict(color=color), legendgroup=m_name),
            row=1, col=1,
        )
        fig_conv.add_trace(
            go.Scatter(x=r["N"], y=r["cond"], mode="lines+markers", name=m_name, line=dict(color=color), legendgroup=m_name, showlegend=False),
            row=1, col=2,
        )

    fig_conv.update_yaxes(type="log", title_text="L₂ Error", row=1, col=1)
    fig_conv.update_xaxes(title_text="Degree N", row=1, col=1)
    fig_conv.update_xaxes(type="log", title_text="Degree N", row=1, col=2)
    fig_conv.update_yaxes(type="log", title_text="κ(A)", row=1, col=2)
    fig_conv.update_layout(height=400)
    st.plotly_chart(fig_conv, width="stretch")

    # Row 2: Live profile & pointwise error at selected N
    x_eval = data["x_eval"]
    u_true = data["u_true"]
    fig_prof = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"Solution Profile u(x) at N = {n_inspect}", f"Pointwise Error |u_N(x) − u_exact(x)| at N = {n_inspect}"),
    )
    fig_prof.add_trace(
        go.Scatter(x=x_eval, y=u_true, mode="lines", name="Exact u(x)", line=dict(color="black", width=2.5, dash="dot")),
        row=1, col=1,
    )
    for m_name, color in colors.items():
        u_num = recs[m_name]["profiles"][n_inspect]
        err = np.maximum(np.abs(u_num - u_true), 1e-16)
        fig_prof.add_trace(
            go.Scatter(x=x_eval, y=u_num, mode="lines", name=m_name, line=dict(color=color), legendgroup=f"p_{m_name}"),
            row=1, col=1,
        )
        fig_prof.add_trace(
            go.Scatter(x=x_eval, y=err, mode="lines", name=m_name, line=dict(color=color), legendgroup=f"p_{m_name}", showlegend=False),
            row=1, col=2,
        )
    fig_prof.update_xaxes(title_text="x")
    fig_prof.update_yaxes(title_text="u(x)", row=1, col=1)
    fig_prof.update_yaxes(type="log", title_text="|error|", row=1, col=2)
    fig_prof.update_layout(height=380)
    st.plotly_chart(fig_prof, width="stretch")

    if is_smooth:
        st.info(
            "**Takeaway:** On smooth `f(x)`, all three methods converge exponentially to machine precision (`~10⁻¹⁵`) "
            "by `N = 20`. Weak-form Galerkin keeps `κ(A) = O(N²)`, whereas strong-form Collocation scales as `O(N⁴)`."
        )
    else:
        st.info(
            "**Takeaway:** Because `f(x) = sign(x)` jumps at `x = 0`, spectral convergence drops to algebraic. "
            "Galerkin & Least-Squares integrate smoothly across the jump (`O(N⁻²·⁵)`), while pointwise Collocation degrades to `O(N⁻¹)`."
        )


@st.cache_data(show_spinner=False)
def _run_mol_sweep(c: float, nu: float, t_end: float, dt_imex: float, ns: tuple[int, ...]) -> dict:
    results: dict[str, list[dict]] = {"RK45": [], "BDF": [], "Radau": [], "IMEX-CN": []}
    for N in ns:
        for method in ("RK45", "BDF", "Radau"):
            r = solve_mol_ivp(N, t_end=t_end, c=c, nu=nu, method=method, rtol=1e-6, atol=1e-8)
            r["N"] = N
            results[method].append(r)
        imex = solve_imex_cn_heun(N, t_end=t_end, dt=dt_imex, c=c, nu=nu)
        imex["N"] = N
        results["IMEX-CN"].append(imex)
    return results


def _render_mol_tab() -> None:
    st.markdown(
        "**Benchmark 2 — 1D Periodic Advection–Diffusion (`u_t + c·u_x = ν·u_xx`):** "
        "Fourier spectral derivatives convert the PDE into an ODE system (Method of Lines) whose largest "
        "diffusion eigenvalue grows as `|λ_max| = ν·(N/2)² = O(N²)`. Watch explicit `RK45` step-choke as `N` grows, "
        "while diagonal Fourier **IMEX-CN** treats diffusion implicitly in `O(N)` with zero matrix solves."
    )

    c1, c2, c3, c4 = st.columns(4)
    c_val = c1.slider("Advection c", 0.0, 3.0, 1.0, 0.25)
    nu_val = c2.slider("Diffusion ν", 0.01, 0.30, 0.10, 0.01)
    t_end = c3.slider("End time t (s)", 0.2, 2.0, 1.0, 0.2)
    dt_imex = c4.select_slider("IMEX dt (s)", options=[0.02, 0.01, 0.005, 0.0025], value=0.005)

    ns = (16, 32, 64, 128, 256)
    res = _run_mol_sweep(float(c_val), float(nu_val), float(t_end), float(dt_imex), ns)

    # Headline cards at N=256
    rk_256 = res["RK45"][-1]
    bdf_256 = res["BDF"][-1]
    imex_256 = res["IMEX-CN"][-1]
    lam_256 = nu_val * (128.0 ** 2)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("|λ_max| at N=256", f"{lam_256:,.0f}")
    m2.metric("RK45 (N=256)", f"{rk_256['steps']:,} steps", delta=f"{rk_256['time_ms']:.1f} ms", delta_color="off")
    m3.metric("BDF (N=256)", f"{bdf_256['steps']:,} steps", delta=f"{bdf_256['time_ms']:.1f} ms", delta_color="off")
    m4.metric("IMEX-CN (N=256)", f"{imex_256['steps']:,} steps", delta=f"{imex_256['time_ms']:.2f} ms", delta_color="off")

    colors = {"RK45": "#1f77b4", "BDF": "#ff7f0e", "Radau": "#d62728", "IMEX-CN": "#2ca02c"}

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Steps vs. Grid Size N (O(N²) Choking)", "Wall-Clock Time vs. N (ms)", f"Profile u(x, t={t_end:.1f} s) at N=64"),
    )
    for name, color in colors.items():
        rows = res[name]
        xs = [r["N"] for r in rows]
        fig.add_trace(
            go.Scatter(x=xs, y=[r["steps"] for r in rows], mode="lines+markers", name=name, line=dict(color=color), legendgroup=name),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=xs, y=[r["time_ms"] for r in rows], mode="lines+markers", name=name, line=dict(color=color), legendgroup=name, showlegend=False),
            row=1, col=2,
        )

    # Profile snapshot at N=64
    sample = res["IMEX-CN"][2]
    x64 = sample["x"]
    fig.add_trace(
        go.Scatter(x=x64, y=np.exp(np.sin(x64)), mode="lines", name="Initial u(x, 0)", line=dict(color="gray", dash="dot")),
        row=1, col=3,
    )
    fig.add_trace(
        go.Scatter(x=x64, y=sample["u_true"], mode="lines", name="Exact u(x, t)", line=dict(color="black", width=2)),
        row=1, col=3,
    )
    fig.add_trace(
        go.Scatter(x=x64, y=sample["u_num"], mode="markers", name="IMEX-CN (N=64)", marker=dict(color="#2ca02c", size=5)),
        row=1, col=3,
    )

    fig.update_xaxes(type="log", title_text="Grid Size N", row=1, col=1)
    fig.update_yaxes(type="log", title_text="Time Steps", row=1, col=1)
    fig.update_xaxes(type="log", title_text="Grid Size N", row=1, col=2)
    fig.update_yaxes(type="log", title_text="Wall Time (ms)", row=1, col=2)
    fig.update_xaxes(title_text="x", row=1, col=3)
    fig.update_yaxes(title_text="u(x, t)", row=1, col=3)
    fig.update_layout(height=440)
    st.plotly_chart(fig, width="stretch")


@st.cache_data(show_spinner=False)
def _run_burgers_case(N: int, nu: float, t_end: float, dt: float) -> dict:
    ref = solve_burgers(512, nu=max(nu, 0.005), t_end=t_end, dt=min(dt, 0.002), mode="dealiased")
    r_deal = solve_burgers(N, nu=nu, t_end=t_end, dt=dt, mode="dealiased")
    r_al_cons = solve_burgers(N, nu=nu, t_end=t_end, dt=dt, mode="aliased_conservative")
    r_al_adv = solve_burgers(N, nu=nu, t_end=t_end, dt=dt, mode="aliased_advective")

    # Quick Chebyshev O(N^4) reference table
    cheb_ns = [8, 16, 32, 64, 128]
    cheb_conds = []
    for nc in cheb_ns:
        D, _ = cheb_lobatto(nc)
        cheb_conds.append(condition_number(-(D @ D)[1:nc, 1:nc]))

    return {
        "ref": ref,
        "dealiased": r_deal,
        "aliased_cons": r_al_cons,
        "aliased_adv": r_al_adv,
        "cheb_ns": cheb_ns,
        "cheb_conds": cheb_conds,
    }


def _render_burgers_tab() -> None:
    st.markdown(
        "**Benchmark 3 — 1D Nonlinear Viscous Burgers' Equation (`u_t + ½(u²)_x = ν·u_xx`):** "
        "Drag `N` down and viscosity `ν` toward `0.001` to watch a sharp shock outrun the grid, "
        "triggering **aliasing energy pile-up and blow-up** in the unfiltered conservative pseudospectral scheme "
        "while **Orszag 2/3-rule dealiasing** (= exact Modal Galerkin at `O(N log N)` speed) stays bounded."
    )

    c1, c2, c3 = st.columns(3)
    N = c1.select_slider("Grid Size N", options=[16, 24, 32, 48, 64, 128], value=32)
    nu = c2.select_slider("Viscosity ν", options=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05], value=0.01)
    t_end = c3.slider("Time t (s)", 0.2, 2.0, 1.6, 0.2)

    data = _run_burgers_case(int(N), float(nu), float(t_end), dt=0.002)
    ref = data["ref"]
    r_d = data["dealiased"]
    r_ac = data["aliased_cons"]
    r_aa = data["aliased_adv"]

    u_ref_n = _interp_periodic(ref["u"], r_d["x"]) if not ref["blew_up"] else None

    # Headline status cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Shock max |u_x| (ref)", f"{ref['max_slope']:.1f}" if not ref["blew_up"] else "N/A")
    if r_d["blew_up"]:
        m2.metric("2/3-Dealiased", "BLEW UP")
    else:
        err_d = l2_error(r_d["u"], u_ref_n, domain_length=TWO_PI) if (u_ref_n is not None and nu >= 0.005) else float("nan")
        m2.metric("2/3-Dealiased", f"max|u|={np.max(np.abs(r_d['u'])):.2f}", delta=f"L₂={err_d:.2e}" if np.isfinite(err_d) else "bounded", delta_color="off")

    if r_ac["blew_up"]:
        m3.metric("Aliased ½(u²)_x", "BLEW UP (NaN)")
    else:
        err_ac = l2_error(r_ac["u"], u_ref_n, domain_length=TWO_PI) if (u_ref_n is not None and nu >= 0.005) else float("nan")
        m3.metric("Aliased ½(u²)_x", f"max|u|={np.max(np.abs(r_ac['u'])):.2f}", delta=f"L₂={err_ac:.2e}" if np.isfinite(err_ac) else "bounded", delta_color="off")

    if r_aa["blew_up"]:
        m4.metric("Aliased u·u_x", "BLEW UP (NaN)")
    else:
        m4.metric("Aliased u·u_x", f"max|u|={np.max(np.abs(r_aa['u'])):.2f}")

    # Plot 1: Physical-space shock profile | Plot 2: Fourier modal energy spectrum |u_hat(k)|
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"Physical Profile u(x, t={t_end:.1f} s) at N={N}, ν={nu}", "Fourier Spectrum |û_k| / N (Log Scale)"),
    )
    if not ref["blew_up"] and nu >= 0.005:
        fig.add_trace(
            go.Scatter(x=ref["x"], y=ref["u"], mode="lines", name="Reference (N=512)", line=dict(color="black", width=2)),
            row=1, col=1,
        )

    for label, r_obj, color, dash in [
        ("2/3-Dealiased", r_d, "#2ca02c", "solid"),
        ("Aliased ½(u²)_x", r_ac, "#d62728", "dash"),
        ("Aliased u·u_x", r_aa, "#ff7f0e", "dot"),
    ]:
        if r_obj["blew_up"]:
            continue
        fig.add_trace(
            go.Scatter(
                x=r_obj["x"], y=r_obj["u"], mode="lines+markers",
                name=label, line=dict(color=color, dash=dash), marker=dict(size=4),
                legendgroup=label,
            ),
            row=1, col=1,
        )
        pos_k = r_obj["k"] >= 0
        k_pos = r_obj["k"][pos_k]
        amp = np.maximum(np.abs(r_obj["u_hat"][pos_k]) / N, 1e-16)
        sort_idx = np.argsort(k_pos)
        fig.add_trace(
            go.Scatter(
                x=k_pos[sort_idx], y=amp[sort_idx], mode="lines+markers",
                name=label, line=dict(color=color, dash=dash), marker=dict(size=4),
                legendgroup=label, showlegend=False,
            ),
            row=1, col=2,
        )

    # Mark Orszag 2/3 cutoff wavenumber
    fig.add_vline(x=N / 3.0, line_dash="dash", line_color="gray", annotation_text="2/3 cutoff", row=1, col=2)
    fig.update_xaxes(title_text="x", row=1, col=1)
    fig.update_yaxes(title_text="u(x, t)", row=1, col=1)
    fig.update_xaxes(title_text="Wavenumber k", row=1, col=2)
    fig.update_yaxes(type="log", title_text="|û_k| / N", row=1, col=2)
    fig.update_layout(height=450)
    st.plotly_chart(fig, width="stretch")

    if r_ac["blew_up"]:
        st.error(
            f"**Aliasing instability triggered (`N={N}, ν={nu}`):** The unfiltered conservative scheme `½(u²)_x` "
            "folded unresolved high-wavenumber shock energy back into low modes and blew up (`NaN`), while the "
            "**2/3-dealiased** scheme remained bounded."
        )

    with st.expander("Non-Periodic Chebyshev Conditioning: κ(−D_N²) = O(N⁴)"):
        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(x=data["cheb_ns"], y=data["cheb_conds"], mode="lines+markers", name="κ(−D_N²_int)"))
        ref_n = np.array(data["cheb_ns"], dtype=float)
        fig_c.add_trace(go.Scatter(x=ref_n, y=0.02 * (ref_n ** 4), mode="lines", name="O(N⁴) slope", line=dict(dash="dash", color="gray")))
        fig_c.update_xaxes(type="log", title_text="Chebyshev Degree N")
        fig_c.update_yaxes(type="log", title_text="Condition Number κ")
        fig_c.update_layout(height=300, margin=dict(t=20))
        st.plotly_chart(fig_c, width="stretch")


def render_spectral_lab() -> None:
    """Top-level entry point for the Track C Spectral & Weighted-Residual Lab."""
    st.title("sim-lab — Track C: Spectral & Weighted-Residual Lab")
    tab1, tab2, tab3 = st.tabs([
        "1. Chebyshev BVP (Galerkin vs. Collocation)",
        "2. Fourier MOL & IMEX Stiffness",
        "3. Nonlinear Burgers' Shock & Aliasing",
    ])
    with tab1:
        _render_bvp_tab()
    with tab2:
        _render_mol_tab()
    with tab3:
        _render_burgers_tab()
