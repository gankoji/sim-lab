"""Interactive Streamlit + Plotly dashboard for sim-lab run archives.

Reads scalar KPIs from $SIM_DATA_DIR/catalog.parquet and loads raw Zarr
trajectories on demand.

Launch from the repository root:
    .venv/bin/python -m streamlit run dashboards/app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboards.spectral_view import render_spectral_lab
from models.quaternions import quat_angle_error, quat_to_euler_zyx, quat_to_rotmat
from sim.scenarios import SCENARIOS, get_scenario
from sim.storage import get_data_dir, load_catalog, load_run


st.set_page_config(page_title="sim-lab Explorer", layout="wide")


KPI_META: dict[str, dict[str, str]] = {
    "nfev": {
        "label": "RHS Evaluations (nfev)",
        "help": "Total calls to the continuous ODE f(t, x, u). Hardware-independent measure of computational work; lower is cheaper.",
    },
    "wall_time_ms": {
        "label": "Wall-Clock Time (ms)",
        "help": "Elapsed runtime on the host machine. Captures real-world speed (including Python/solver overhead), but depends on hardware.",
    },
    "n_ode_steps": {
        "label": "Accepted ODE Steps",
        "help": "Total adaptive steps taken across all ZOH segments. For 500 control ticks, ~500 means the solver crossed each tick in a single step.",
    },
    "njev": {
        "label": "Jacobian Evaluations (njev)",
        "help": "Finite-difference Jacobian evaluations required by implicit solvers (Radau, BDF). Spikes on short ZOH segments due to restarts.",
    },
    "dt_ctrl": {
        "label": "Control Period dt_ctrl (s)",
        "help": "Fixed discrete interval between Zero-Order Hold actuator updates (1 / f_ctrl).",
    },
    "rmse_pos_m": {
        "label": "Position RMSE vs. Baseline (m)",
        "help": "RMS 3D position deviation from the tight-tolerance golden baseline across all ticks. Measures numerical integration accuracy.",
    },
    "rmse_att_deg": {
        "label": "Attitude RMSE vs. Baseline (°)",
        "help": "RMS geodesic angle error vs. the golden baseline (2 · arctan2(‖q_vec‖, q_w)). Measures rotational integration accuracy.",
    },
    "final_pos_err_m": {
        "label": "Final Position Error (m)",
        "help": "Distance ‖r(t_end) − r_des‖ from target setpoint at t_end. Reflects closed-loop controller convergence rather than solver error.",
    },
    "final_att_err_deg": {
        "label": "Final Attitude Error (°)",
        "help": "Remaining geodesic angle to target attitude q_des at t_end. Reflects closed-loop attitude convergence.",
    },
    "acq_err_at_t_point_deg": {
        "label": "Acquisition Error at t_point (°)",
        "help": "Optical-sensor off-axis angle between boresight and inertial target direction at the end of the acquisition hold, just before the scan ramp begins.",
    },
    "scan_att_err_max_deg": {
        "label": "Steady-Scan Max Attitude Error (°)",
        "help": "Peak geodesic attitude error relative to the time-varying circular-scan reference after the ramp completes.",
    },
    "scan_radius_err_rms_deg": {
        "label": "Scan Circle Radius RMS Error (°)",
        "help": "RMS deviation of the target off-axis angle from the commanded scan half-angle during steady scanning; quantifies sensor-frame circle radius predictability.",
    },
    "scan_azimuth_err_rms_deg": {
        "label": "Scan Azimuth Phase RMS Error (°)",
        "help": "RMS phase error of the target azimuth in the sensor image plane relative to the commanded scan phase (uniform circular motion).",
    },
    "force_cmd_max_n": {
        "label": "Max Force Command (N)",
        "help": "Largest thruster force command in the run. Zero confirms a torque-only attitude-control experiment.",
    },
    "att_error_linf_deg": {
        "label": "Attitude Error L∞ (deg)",
        "help": "Maximum time-domain geodesic attitude error magnitude over the run: max_t ||e(t)||.",
    },
    "att_error_l1_deg_s": {
        "label": "Attitude Error L1 (deg·s)",
        "help": "Time-integrated absolute attitude error: ∫ ||e(t)|| dt. Lower is better.",
    },
    "att_error_l2_deg_sqrt_s": {
        "label": "Attitude Error L2 (deg·s^½)",
        "help": "Time-domain L2 norm of attitude error: sqrt(∫ ||e(t)||² dt). Lower is better.",
    },
    "control_energy_l2_n2m2s": {
        "label": "Control Energy L2² (N²m²s)",
        "help": "Integral quadratic control energy: ∫ ||τ(t)||² dt.",
    },
    "control_effort_l2_nm_sqrt_s": {
        "label": "Control Effort L2 (N·m·s^½)",
        "help": "L2 norm of body torque effort: sqrt(∫ ||τ(t)||² dt).",
    },
    "control_effort_l1_nms": {
        "label": "Control Effort L1 (N·m·s)",
        "help": "Time-integrated control effort: ∫ ||τ(t)|| dt.",
    },
    "peak_torque_nm": {
        "label": "Peak Torque ||τ||∞ (N·m)",
        "help": "Maximum body torque magnitude applied during the run.",
    },
    "center_acq_err_deg": {
        "label": "Model-Ref Center Acquisition Error (°)",
        "help": "Attitude error versus the center pointing command just before the rest-to-rest dither sequence begins.",
    },
    "settled_att_err_max_deg": {
        "label": "Model-Ref Max Settled Error (°)",
        "help": "Maximum settled attitude error across the center hold and all four discrete dither waypoints.",
    },
    "dither_radius_err_rms_deg": {
        "label": "Dither Radius RMS Error (°)",
        "help": "RMS error of the optical target off-axis angle from the commanded dither half-angle during steady dither windows.",
    },
    "dither_azimuth_err_rms_deg": {
        "label": "Dither Azimuth Phase RMS Error (°)",
        "help": "RMS phase error of the target azimuth in the sensor plane relative to the commanded circular dither phase.",
    },
    "star_shot_center_err_max_deg": {
        "label": "Max Star-Shot Center Error (°)",
        "help": "Worst optical boresight pointing error at the center acquisition instant of each star shot.",
    },
    "orbit_final_altitude_km": {
        "label": "Final Achieved Orbit Altitude (km)",
        "help": "Semi-major axis altitude of the final osculating orbit after the orbit transfer.",
    },
    "orbit_target_altitude_err_km": {
        "label": "Target Orbit Altitude Error (km)",
        "help": "Absolute difference between final semi-major-axis altitude and the prescribed target altitude.",
    },
    "orbit_final_eccentricity": {
        "label": "Final Orbit Eccentricity",
        "help": "Osculating eccentricity of the final orbit; target is circular (near zero).",
    },
    "orbit_tracking_rms_m": {
        "label": "Orbit Tracking RMS Error (m)",
        "help": "RMS position deviation from the prescribed spiral orbit transfer trajectory.",
    },
    "thrust_peak_n": {
        "label": "Peak Thrust Force (N)",
        "help": "Maximum applied body-frame thruster force magnitude during the orbit transfer.",
    },
    "thrust_impulse_ns": {
        "label": "Thrust Impulse (N·s)",
        "help": "Integrated thrust magnitude ∫ ||F(t)|| dt over the mission.",
    },
    "att_err_at_t10_deg": {
        "label": "Model-Ref Error at 10 s (°)",
        "help": "Legacy KPI: attitude error of the plant versus the rest-to-rest reference-model command at t=10 s.",
    },
    "att_err_at_t20_deg": {
        "label": "Model-Ref Error at 20 s (°)",
        "help": "Attitude error of the plant versus the rest-to-rest reference-model command at t=20 s after the +45° boresight roll slew.",
    },
    "offaxis_err_at_t10_deg": {
        "label": "Target Off-Axis at 10 s (°)",
        "help": "Optical sensor off-axis angle to the inertial target at t=10 s.",
    },
    "offaxis_err_at_t20_deg": {
        "label": "Target Off-Axis at 20 s (°)",
        "help": "Optical sensor off-axis angle to the inertial target at t=20 s after the boresight roll.",
    },
    "max_quat_norm_err": {
        "label": "Max Quaternion Norm Drift |‖q‖ − 1|",
        "help": "Peak unit-norm drift accumulated over a single ZOH segment prior to boundary renormalization.",
    },
    "energy_drift_j": {
        "label": "Max Energy Drift |E(t) − E(0)| (J)",
        "help": "Maximum mechanical energy drift across the run. Conserved (~0 J) for unforced conservative scenarios like dzhanibekov_tumble.",
    },
}


def kpi_label(col: str) -> str:
    return KPI_META.get(col, {}).get("label", col)


def kpi_help(col: str) -> str:
    return KPI_META.get(col, {}).get("help", "")


def _fmt_val(col: str, val: float) -> str:
    if col in ("nfev", "njev", "n_ode_steps"):
        return f"{int(val):,}"
    if col == "wall_time_ms":
        return f"{val:.1f} ms"
    if col == "dt_ctrl":
        return f"{val:.3f} s"
    return f"{val:.2e}"


@st.cache_data(show_spinner=False)
def cached_catalog() -> pd.DataFrame:
    return load_catalog()


@st.cache_data(show_spinner=False)
def cached_run(rel_path: str) -> dict:
    return load_run(rel_path)


def render_pareto_tab(df: pd.DataFrame) -> None:
    """Tab 1: Interactive KPI Pareto scatter, narrative guidance, and catalog table."""
    st.markdown(
        "**How to read this view:** Each point is a simulation run comparing **computational cost** (X-axis) "
        "against **accuracy or tracking error** (Y-axis). **Lower-left is better** — less work for smaller error "
        "against the tight-tolerance golden baseline."
    )

    x_options = [c for c in ["nfev", "wall_time_ms", "n_ode_steps", "njev", "dt_ctrl"] if c in df.columns]
    y_options = [
        c for c in [
            "rmse_pos_m", "rmse_att_deg", "energy_drift_j",
            "final_pos_err_m", "final_att_err_deg", "max_quat_norm_err",
            "acq_err_at_t_point_deg", "scan_att_err_max_deg",
            "scan_radius_err_rms_deg", "scan_azimuth_err_rms_deg",
            "att_err_at_t10_deg", "att_err_at_t20_deg",
            "offaxis_err_at_t10_deg", "offaxis_err_at_t20_deg",
            "center_acq_err_deg", "settled_att_err_max_deg",
            "dither_radius_err_rms_deg", "dither_azimuth_err_rms_deg",
            "star_shot_center_err_max_deg", "orbit_final_altitude_km",
            "orbit_target_altitude_err_km", "orbit_final_eccentricity",
            "orbit_tracking_rms_m", "thrust_peak_n", "thrust_impulse_ns",
            "att_error_linf_deg", "att_error_l1_deg_s", "att_error_l2_deg_sqrt_s",
            "control_energy_l2_n2m2s", "control_effort_l2_nm_sqrt_s",
            "control_effort_l1_nms", "peak_torque_nm",
        ]
        if c in df.columns
    ]

    default_y_idx = 0
    if "rmse_pos_m" in y_options and (df["rmse_pos_m"].fillna(0) == 0).all() and "rmse_att_deg" in y_options:
        default_y_idx = y_options.index("rmse_att_deg")

    col_x, col_y, col_log = st.columns([2, 2, 1])
    x_col = col_x.selectbox("X-Axis (Cost)", x_options, index=0, format_func=kpi_label)
    y_col = col_y.selectbox("Y-Axis (Error / KPI)", y_options, index=default_y_idx, format_func=kpi_label)
    log_scale = col_log.checkbox("Log axes", value=True)

    # Narrative captions explaining the two currently selected KPIs
    cap_x, cap_y = st.columns(2)
    cap_x.caption(f"**X — {kpi_label(x_col)}:** {kpi_help(x_col)}")
    cap_y.caption(f"**Y — {kpi_label(y_col)}:** {kpi_help(y_col)}")

    # Dynamic headline KPI cards across non-baseline sweep runs (fall back to all filtered if only baselines)
    eval_df = df[df["category"] == "runs"] if (df["category"] == "runs").any() else df
    if not eval_df.empty:
        m1, m2, m3, m4 = st.columns(4)
        n_passed = int(eval_df["passed"].sum()) if "passed" in eval_df.columns else len(eval_df)
        m1.metric("Runs Passed", f"{n_passed} / {len(eval_df)}")

        valid_y = eval_df.dropna(subset=[y_col])
        if not valid_y.empty:
            best_y = valid_y.loc[valid_y[y_col].idxmin()]
            m2.metric(
                f"Best {kpi_label(y_col).split(' (')[0]}",
                _fmt_val(y_col, best_y[y_col]),
                delta=f"{best_y['solver']} (rtol={best_y['rtol']:.0e})",
                delta_color="off",
            )
        else:
            m2.metric(f"Best {kpi_label(y_col).split(' (')[0]}", "N/A")

        valid_x = eval_df.dropna(subset=[x_col])
        if not valid_x.empty:
            best_x = valid_x.loc[valid_x[x_col].idxmin()]
            m3.metric(
                f"Lowest {kpi_label(x_col).split(' (')[0]}",
                _fmt_val(x_col, best_x[x_col]),
                delta=f"{best_x['solver']} (rtol={best_x['rtol']:.0e})",
                delta_color="off",
            )
        else:
            m3.metric(f"Lowest {kpi_label(x_col).split(' (')[0]}", "N/A")

        fastest = eval_df.loc[eval_df["wall_time_ms"].idxmin()]
        m4.metric(
            "Fastest Wall Time",
            f"{fastest['wall_time_ms']:.1f} ms",
            delta=f"{fastest['solver']} (rtol={fastest['rtol']:.0e})",
            delta_color="off",
        )

    plot_df = df.dropna(subset=[x_col, y_col]).copy()
    if log_scale:
        # Exclude exact-zero rows (such as the baseline vs. itself) when using log axes
        plot_df = plot_df[(plot_df[x_col] > 0) & (plot_df[y_col] > 0)]

    if plot_df.empty:
        st.info("No positive values to plot on log axes. Uncheck 'Log axes' or broaden filters.")
    else:
        plot_df["rtol_label"] = plot_df["rtol"].map(lambda v: f"rtol={v:.0e}")
        hover_cols = [
            c for c in ["scenario", "rtol_label", "wall_time_ms", "nfev", "njev", "n_ode_steps", "host_machine", "git_sha"]
            if c in plot_df.columns
        ]
        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            color="solver",
            symbol="scenario" if "scenario" in plot_df.columns and plot_df["scenario"].nunique() > 1 else "category",
            hover_name="run_id",
            hover_data=hover_cols,
            labels={x_col: kpi_label(x_col), y_col: kpi_label(y_col)},
            log_x=log_scale,
            log_y=log_scale,
            title=f"{kpi_label(y_col)} vs. {kpi_label(x_col)}",
            height=460,
        )
        fig.update_traces(marker=dict(size=11, opacity=0.88))
        st.plotly_chart(fig, width="stretch")

    # Contextual insight note for implicit/multistep restart behavior when present
    if "njev" in eval_df.columns and (eval_df["njev"] > 0).any():
        st.info(
            "**Reading ZOH solver trade-offs:** Because fixed-rate control restarts the ODE solver at every "
            "control tick, single-step explicit RK solvers (`RK45`, `DOP853`) cross smooth segments in ~1 step, "
            "while multistep (`BDF`, `LSODA`) and implicit (`Radau`, `BDF`) methods pay restart and Jacobian "
            "overhead (`njev ≥ number of ticks`)."
        )

    with st.expander("KPI Glossary — What Each Metric Means"):
        for col, meta in KPI_META.items():
            if col in df.columns:
                st.markdown(f"- **{meta['label']}** (`{col}`): {meta['help']}")

    display_cols = [
        c for c in [
            "run_id", "scenario", "category", "solver", "rtol", "dt_ctrl",
            "wall_time_ms", "nfev", "njev", "n_ode_steps",
            "rmse_pos_m", "rmse_att_deg", "energy_drift_j", "final_pos_err_m",
            "passed", "host_machine", "git_sha",
        ]
        if c in df.columns
    ]
    st.subheader("Indexed Runs")
    st.dataframe(df[display_cols], width="stretch", hide_index=True)


def render_timeseries_tab(selected_rows: pd.DataFrame) -> None:
    """Tab 2: Multi-run trajectory, attitude, actuator ZOH, and delta-vs-reference overlays."""
    if selected_rows.empty:
        st.info("Select one or more runs in the sidebar to inspect trajectories.")
        return

    mode = st.radio(
        "View mode",
        ["States & ZOH Actuators", "Difference vs. Reference Run"],
        horizontal=True,
    )

    loaded = {row["run_id"]: cached_run(row["rel_path"]) for _, row in selected_rows.iterrows()}

    if mode == "Difference vs. Reference Run":
        run_ids = list(loaded.keys())
        ref_id = st.selectbox("Reference run", run_ids, index=0)
        ref = loaded[ref_id]
        t_ref = ref["time"]["t"]
        x_ref = ref["raw"]["x"]

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Position Error ‖r(t) − r_ref(t)‖ (m)", "Attitude Error vs. Reference (deg)"),
        )
        for rid, data in loaded.items():
            if rid == ref_id:
                continue
            t = data["time"]["t"]
            x = data["raw"]["x"]
            if len(t) != len(t_ref) or not np.allclose(t, t_ref):
                st.warning(f"Skipping {rid}: time grid does not match {ref_id}.")
                continue
            pos_err = np.linalg.norm(x[:, 0:3] - x_ref[:, 0:3], axis=1)
            att_err = np.array([
                np.rad2deg(quat_angle_error(q, qr))
                for q, qr in zip(x[:, 6:10], x_ref[:, 6:10])
            ])
            fig.add_trace(go.Scatter(x=t, y=pos_err, name=rid, legendgroup=rid), row=1, col=1)
            fig.add_trace(go.Scatter(x=t, y=att_err, name=rid, legendgroup=rid, showlegend=False), row=1, col=2)

        log_err = st.checkbox("Log error scale", value=True)
        if log_err:
            fig.update_yaxes(type="log")
        fig.update_xaxes(title_text="Time (s)")
        fig.update_layout(height=440)
        st.plotly_chart(fig, width="stretch")
        return

    # Standard multi-panel state + ZOH actuator view
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Inertial Position r (m)",
            "Attitude Euler ZYX (deg)",
            "Body Thruster Force F_B (N, ZOH)",
            "Body Torque τ_B (N·m, ZOH)",
        ),
    )

    dash_styles = ["solid", "dash", "dot", "dashdot"]
    axis_colors = {"x": "#1f77b4", "y": "#ff7f0e", "z": "#2ca02c"}
    euler_labels = [("roll", "x"), ("pitch", "y"), ("yaw", "z")]

    for idx, (rid, data) in enumerate(loaded.items()):
        dash = dash_styles[idx % len(dash_styles)]
        t = data["time"]["t"]
        t_u = data["time"]["t_u"]
        x = data["raw"]["x"]
        f_act = data["raw"]["force_act"]
        tau_act = data["raw"]["torque_act"]
        eulers_deg = np.rad2deg(np.array([quat_to_euler_zyx(q) for q in x[:, 6:10]]))

        for axis_i, axis_name in enumerate(("x", "y", "z")):
            line_style = dict(color=axis_colors[axis_name], dash=dash)
            fig.add_trace(
                go.Scatter(
                    x=t, y=x[:, axis_i],
                    name=f"{rid} ({axis_name})",
                    line=line_style,
                    legendgroup=f"{rid}_{axis_name}",
                ),
                row=1, col=1,
            )
            e_name, c_key = euler_labels[axis_i]
            fig.add_trace(
                go.Scatter(
                    x=t, y=eulers_deg[:, axis_i],
                    name=f"{rid} ({e_name})",
                    line=dict(color=axis_colors[c_key], dash=dash),
                    showlegend=False,
                ),
                row=1, col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x=t_u, y=f_act[:, axis_i],
                    name=f"{rid} (F{axis_name})",
                    line=dict(color=axis_colors[axis_name], dash=dash, shape="hv"),
                    showlegend=False,
                ),
                row=2, col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=t_u, y=tau_act[:, axis_i],
                    name=f"{rid} (τ{axis_name})",
                    line=dict(color=axis_colors[axis_name], dash=dash, shape="hv"),
                    showlegend=False,
                ),
                row=2, col=2,
            )

    fig.update_xaxes(title_text="Time (s)", row=2)
    fig.update_layout(height=680, legend=dict(orientation="h", yanchor="bottom", y=-0.22))
    st.plotly_chart(fig, width="stretch")


def render_replay_3d_tab(selected_rows: pd.DataFrame) -> None:
    """Tab 3: 3D trajectory viewport with scrubbed body-frame orientation triad."""
    if selected_rows.empty:
        st.info("Select at least one run in the sidebar to inspect 3D replay.")
        return

    run_ids = selected_rows["run_id"].tolist()
    primary_id = st.selectbox("Primary replay run", run_ids, index=0)
    primary_rel = selected_rows.loc[selected_rows["run_id"] == primary_id, "rel_path"].iloc[0]
    data = cached_run(primary_rel)

    t = data["time"]["t"]
    x = data["raw"]["x"]
    f_act = data["raw"]["force_act"]
    tau_act = data["raw"]["torque_act"]
    r_des = data["inputs"].get("r_des")

    step_idx = st.slider(
        "Time step",
        min_value=0,
        max_value=len(t) - 1,
        value=0,
        format=f"tick %d / {len(t) - 1}",
    )

    pos = x[step_idx, 0:3]
    vel = x[step_idx, 3:6]
    quat = x[step_idx, 6:10]
    omega = x[step_idx, 10:13]
    euler_deg = np.rad2deg(quat_to_euler_zyx(quat))
    rot = quat_to_rotmat(quat)

    # Scale body triad length cleanly to trajectory span
    span = float(np.max(np.ptp(x[:, 0:3], axis=0)))
    axis_len = max(0.8, 0.14 * span)

    fig = go.Figure()

    # Optional faint traces for other selected runs
    for _, row in selected_rows.iterrows():
        if row["run_id"] == primary_id:
            continue
        other_x = cached_run(row["rel_path"])["raw"]["x"]
        fig.add_trace(go.Scatter3d(
            x=other_x[:, 0], y=other_x[:, 1], z=other_x[:, 2],
            mode="lines",
            line=dict(width=2, dash="dot"),
            opacity=0.45,
            name=row["run_id"],
        ))

    # Full primary trajectory
    fig.add_trace(go.Scatter3d(
        x=x[:, 0], y=x[:, 1], z=x[:, 2],
        mode="lines",
        line=dict(color="#1f77b4", width=4),
        name=f"{primary_id} path",
    ))

    # Start & target markers
    fig.add_trace(go.Scatter3d(
        x=[x[0, 0]], y=[x[0, 1]], z=[x[0, 2]],
        mode="markers",
        marker=dict(size=6, color="gray"),
        name="Start r₀",
    ))
    if r_des is not None:
        r_des_arr = np.asarray(r_des, dtype=float)
        fig.add_trace(go.Scatter3d(
            x=[r_des_arr[0]], y=[r_des_arr[1]], z=[r_des_arr[2]],
            mode="markers",
            marker=dict(size=7, color="gold", symbol="diamond"),
            name="Target r_des",
        ))

    # Current spacecraft position
    fig.add_trace(go.Scatter3d(
        x=[pos[0]], y=[pos[1]], z=[pos[2]],
        mode="markers",
        marker=dict(size=8, color="white", line=dict(color="black", width=2)),
        name=f"Vehicle (t={t[step_idx]:.2f} s)",
    ))

    # Body-frame orientation triad (+X red, +Y green, +Z blue)
    for col_i, (label, color) in enumerate([("Body +X", "#e63946"), ("Body +Y", "#2a9d8f"), ("Body +Z", "#457b9d")]):
        tip = pos + axis_len * rot[:, col_i]
        fig.add_trace(go.Scatter3d(
            x=[pos[0], tip[0]],
            y=[pos[1], tip[1]],
            z=[pos[2], tip[2]],
            mode="lines",
            line=dict(color=color, width=6),
            name=label,
        ))

    fig.update_layout(
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Z (m)",
            aspectmode="data",
        ),
        height=560,
        margin=dict(l=0, r=0, t=30, b=0),
    )

    col_3d, col_info = st.columns([3, 1])
    col_3d.plotly_chart(fig, width="stretch")

    u_idx = min(step_idx, len(f_act) - 1)
    with col_info:
        st.markdown(f"### Live State (`t = {t[step_idx]:.2f} s`)")
        st.code(
            f"r (m)     = [{pos[0]:+6.2f}, {pos[1]:+6.2f}, {pos[2]:+6.2f}]\n"
            f"v (m/s)   = [{vel[0]:+6.2f}, {vel[1]:+6.2f}, {vel[2]:+6.2f}]\n"
            f"rpy (deg) = [{euler_deg[0]:+6.1f}, {euler_deg[1]:+6.1f}, {euler_deg[2]:+6.1f}]\n"
            f"ω (rad/s) = [{omega[0]:+6.2f}, {omega[1]:+6.2f}, {omega[2]:+6.2f}]\n"
            f"F_B (N)   = [{f_act[u_idx, 0]:+6.1f}, {f_act[u_idx, 1]:+6.1f}, {f_act[u_idx, 2]:+6.1f}]\n"
            f"τ_B (N·m) = [{tau_act[u_idx, 0]:+6.2f}, {tau_act[u_idx, 1]:+6.2f}, {tau_act[u_idx, 2]:+6.2f}]",
            language="text",
        )
        st.caption(f"Solver: `{data['meta'].get('solver')}` | `rtol={data['meta'].get('rtol'):.0e}`")


def main() -> None:
    with st.sidebar:
        st.header("sim-lab Navigation")
        lab_mode = st.radio(
            "Workspace",
            ["Track A: 6-DOF Vehicle Explorer", "Track C: Spectral PDE Lab"],
            index=0,
        )
        st.divider()

    if lab_mode == "Track C: Spectral PDE Lab":
        render_spectral_lab()
        return

    st.title("sim-lab — 6-DOF Run Explorer")

    with st.sidebar:
        st.header("Archive & Filters")
        st.caption(f"Data dir: `{get_data_dir()}`")
        if st.button("Reload catalog"):
            cached_catalog.clear()
            cached_run.clear()

        df = cached_catalog()
        if df.empty:
            st.warning("No runs found in catalog.parquet yet. Run `python3 -m experiments.sweep_6dof` first.")
            return

        if "scenario" not in df.columns:
            df = df.copy()
            df["scenario"] = "hover_slew"
        else:
            df = df.copy()
            df["scenario"] = df["scenario"].fillna("hover_slew").replace("", "hover_slew")

        scenario_options = sorted(df["scenario"].unique())
        scenarios = st.multiselect(
            "Scenario",
            options=scenario_options,
            default=scenario_options[:1],
        )
        if len(scenarios) == 1 and scenarios[0] in SCENARIOS:
            st.caption(get_scenario(scenarios[0]).description)

        categories = st.multiselect(
            "Category",
            options=sorted(df["category"].unique()),
            default=sorted(df["category"].unique()),
        )
        sweeps = st.multiselect(
            "Sweep ID",
            options=sorted(df[df["scenario"].isin(scenarios)]["sweep_id"].unique()),
            default=sorted(df[df["scenario"].isin(scenarios)]["sweep_id"].unique()),
        )
        solvers = st.multiselect(
            "Solver",
            options=sorted(df["solver"].unique()),
            default=sorted(df["solver"].unique()),
        )
        machines = st.multiselect(
            "Host Machine",
            options=sorted(df["host_machine"].unique()),
            default=sorted(df["host_machine"].unique()),
        )

        filtered = df[
            df["scenario"].isin(scenarios)
            & df["category"].isin(categories)
            & df["sweep_id"].isin(sweeps)
            & df["solver"].isin(solvers)
            & df["host_machine"].isin(machines)
        ].reset_index(drop=True)

        st.divider()
        st.caption(f"Showing {len(filtered)} of {len(df)} runs")

        all_ids = filtered["run_id"].tolist()
        # Pick a sensible default set (baseline + one RK45 + one BDF if present)
        default_ids = [
            rid for rid in all_ids
            if "baseline" in rid or "RK45_rtol1e-05" in rid or "BDF_rtol1e-03" in rid
        ][:3]
        if not default_ids:
            default_ids = all_ids[:2]

        selected_ids = st.multiselect("Runs for trajectory / 3D views", options=all_ids, default=default_ids)
        selected_rows = filtered[filtered["run_id"].isin(selected_ids)]

    tab_pareto, tab_ts, tab_3d = st.tabs([
        "1. Pareto & KPI Catalog",
        "2. Time-Series & Error Overlay",
        "3. 3D Trajectory & Attitude Replay",
    ])

    with tab_pareto:
        render_pareto_tab(filtered)
    with tab_ts:
        render_timeseries_tab(selected_rows)
    with tab_3d:
        render_replay_3d_tab(selected_rows)


if __name__ == "__main__":
    main()
