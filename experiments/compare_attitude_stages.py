"""Generate side-by-side comparison report and vehicle animation for attitude stages.

Reads the archived golden baselines for:
  - camera_star_scan_euler_pid      (Stage 1: Euler PID)
  - camera_star_scan_mrc            (Stage 2: continuous model-reference tracker)
  - camera_star_scan_lqr            (Stage 3: geometric SO(3) LQR)

Outputs under $SIM_DATA_DIR/reports/ (default ./sim_archive/reports/):
  - attitude_stage_comparison.html  interactive Plotly comparison + KPIs + playable 3D animation
  - attitude_stage_comparison.png   static comparison grid
  - attitude_stage_kpis.png         static L-inf/L1/L2 and control-effort KPI bars
  - attitude_stage_animation.gif    lightweight movie-like 3D attitude animation

Run from repository root:
    .venv/bin/python -m experiments.compare_attitude_stages
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from models.optical_sensor import off_axis_angle, pinhole_normalized, target_direction_body
from models.quaternions import quat_angle_error, quat_to_euler_zyx, quat_to_rotmat
from sim.scenarios import get_scenario
from sim.storage import get_data_dir, load_catalog, load_run


STAGES = [
    ("camera_star_scan_euler_pid", "Stage 1: Euler PID", "#1f77b4"),
    ("camera_star_scan_mrc", "Stage 2: MR Continuous Scan", "#ff7f0e"),
    ("camera_star_scan_lqr", "Stage 3: SO(3) LQR", "#2ca02c"),
]


def _trapezoid(y: np.ndarray, t: np.ndarray) -> float:
    if len(t) < 2:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))

CUBE_LOCAL = np.array(
    [[x, y, z] for x in (-0.11, 0.11) for y in (-0.09, 0.09) for z in (-0.15, 0.15)],
    dtype=float,
)
CUBE_FACES = np.array([
    [0, 1, 3], [0, 3, 2],
    [4, 6, 7], [4, 7, 5],
    [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6],
    [0, 2, 6], [0, 6, 4],
    [1, 5, 7], [1, 7, 3],
], dtype=int)


def _load_stage_baseline(scenario_name: str, data_dir: Path) -> dict:
    catalog = load_catalog(data_dir=data_dir)
    rows = catalog[(catalog["scenario"] == scenario_name) & (catalog["category"] == "baselines")]
    if rows.empty:
        rows = catalog[catalog["scenario"] == scenario_name]
    if rows.empty:
        raise RuntimeError(f"No archived runs found for scenario {scenario_name!r}.")
    row = rows.sort_values("timestamp_utc").iloc[-1]
    run = load_run(row["rel_path"], data_dir=data_dir)
    scenario = get_scenario(scenario_name)

    t = run["time"]["t"]
    t_u = run["time"]["t_u"]
    x = run["raw"]["x"]
    q = x[:, 6:10]
    omega = x[:, 10:13]
    tau_cmd = run["raw"]["torque_cmd"]
    tau_act = run["raw"]["torque_act"]
    inputs = run["inputs"]
    target = np.asarray(inputs["target_direction_inertial"], dtype=float)
    max_torque = float(inputs.get("max_torque", 0.08))

    q_des_fn = scenario.attitude_reference
    if q_des_fn is None:
        q_des_fn = lambda tt: scenario.q_des

    att_err_deg = np.array([
        np.rad2deg(quat_angle_error(qi, q_des_fn(float(ti))))
        for ti, qi in zip(t, q)
    ])
    euler_deg = np.rad2deg(np.array([quat_to_euler_zyx(qi) for qi in q]))
    omega_norm = np.linalg.norm(omega, axis=1)

    s_B = np.array([target_direction_body(qi, target) for qi in q])
    offaxis_deg = np.rad2deg(np.array([off_axis_angle(si) for si in s_B]))
    uv = np.array([pinhole_normalized(si) for si in s_B])

    tau_norm = np.linalg.norm(tau_act, axis=1)
    # cumulative ∫||τ||² dt using left-tick ZOH intervals
    intervals = np.diff(t)
    control_energy = float(np.sum(tau_norm ** 2 * intervals))
    control_l1 = float(np.sum(tau_norm * intervals))
    if len(tau_norm) == len(intervals):
        cum_eff = np.concatenate([[0.0], np.cumsum(tau_norm ** 2 * intervals)])
    else:
        cum_eff = np.concatenate([[0.0], np.cumsum(tau_norm ** 2 * intervals[:len(tau_norm)])])
    perf = {
        "att_error_linf_deg": float(np.max(att_err_deg)),
        "att_error_l1_deg_s": _trapezoid(att_err_deg, t),
        "att_error_l2_deg_sqrt_s": float(np.sqrt(max(_trapezoid(att_err_deg ** 2, t), 0.0))),
        "control_energy_l2_n2m2s": control_energy,
        "control_effort_l2_nm_sqrt_s": float(np.sqrt(max(control_energy, 0.0))),
        "control_effort_l1_nms": control_l1,
        "peak_torque_nm": float(np.max(tau_norm)),
    }

    return {
        "scenario": scenario_name,
        "t": t,
        "t_u": t_u,
        "q": q,
        "omega": omega,
        "omega_norm": omega_norm,
        "tau_act": tau_act,
        "tau_cmd": tau_cmd,
        "tau_norm": tau_norm,
        "cum_eff": cum_eff,
        "att_err_deg": att_err_deg,
        "euler_deg": euler_deg,
        "offaxis_deg": offaxis_deg,
        "uv": uv,
        "target": target,
        "max_torque": max_torque,
        "scan_half_angle_deg": float(inputs.get("scan_half_angle_deg", 5.0)),
        "kpis": run["kpis"],
        "perf": perf,
        "meta": run["meta"],
    }


def _make_comparison_figure(stages: dict) -> go.Figure:
    fig = make_subplots(
        rows=4,
        cols=3,
        subplot_titles=(
            "Body torque τx (N·m)", "Body torque τy (N·m)", "Body torque τz (N·m)",
            "Torque magnitude ||τ|| (N·m)", "Control energy L2²: ∫||τ||² dt (N²m²s)",
            "Body angular rate magnitude ||ω|| (rad/s)",
            "Euler roll (deg)", "Euler pitch (deg)", "Euler yaw (deg)",
            "Attitude error vs command/reference (deg)", "Optical target off-axis angle (deg)",
            "Target path in sensor plane (x/z, y/z)",
        ),
        vertical_spacing=0.075,
        horizontal_spacing=0.07,
    )

    for stage_idx, (scenario_name, label, color) in enumerate(STAGES):
        s = stages[scenario_name]
        t = s["t"]
        t_u = s["t_u"]
        show_legend = True
        common = dict(line=dict(color=color, width=1.8), legendgroup=scenario_name, name=label)
        for col, comp in enumerate(("x", "y", "z"), start=1):
            fig.add_trace(
                go.Scatter(x=t_u, y=s["tau_act"][:, col - 1], showlegend=show_legend and col == 1, **common),
                row=1, col=col,
            )
            # component saturation limits
            lim = s["max_torque"]
            fig.add_trace(
                go.Scatter(
                    x=[t_u[0], t_u[-1]], y=[lim, lim], mode="lines",
                    line=dict(color="rgba(120,120,120,0.55)", dash="dot", width=1),
                    showlegend=False, hoverinfo="skip",
                ),
                row=1, col=col,
            )
            fig.add_trace(
                go.Scatter(
                    x=[t_u[0], t_u[-1]], y=[-lim, -lim], mode="lines",
                    line=dict(color="rgba(120,120,120,0.55)", dash="dot", width=1),
                    showlegend=False, hoverinfo="skip",
                ),
                row=1, col=col,
            )

        fig.add_trace(
            go.Scatter(x=t_u, y=s["tau_norm"], showlegend=False, **common), row=2, col=1
        )
        fig.add_trace(
            go.Scatter(x=t, y=s["cum_eff"], showlegend=False, **common), row=2, col=2
        )
        fig.add_trace(
            go.Scatter(x=t, y=s["omega_norm"], showlegend=False, **common), row=2, col=3
        )
        for col in range(3):
            fig.add_trace(
                go.Scatter(x=t, y=s["euler_deg"][:, col], showlegend=False, **common),
                row=3, col=col + 1,
            )
        fig.add_trace(
            go.Scatter(x=t, y=s["att_err_deg"], showlegend=False, **common), row=4, col=1
        )
        fig.add_trace(
            go.Scatter(x=t, y=s["offaxis_deg"], showlegend=False, **common), row=4, col=2
        )
        fig.add_trace(
            go.Scatter(
                x=s["uv"][:, 0], y=s["uv"][:, 1], mode="lines", showlegend=False, **common
            ),
            row=4, col=3,
        )

    # Reference 5-degree scan circle in sensor plane.
    s0 = stages[STAGES[0][0]]
    alpha = np.deg2rad(s0["scan_half_angle_deg"])
    theta = np.linspace(0.0, 2.0 * np.pi, 181)
    fig.add_trace(
        go.Scatter(
            x=np.tan(alpha) * np.cos(theta),
            y=np.tan(alpha) * np.sin(theta),
            mode="lines",
            line=dict(color="rgba(90,90,90,0.65)", dash="dot", width=1),
            name=f"{s0['scan_half_angle_deg']:.0f}° scan circle",
            hoverinfo="skip",
        ),
        row=4, col=3,
    )
    fig.add_trace(
        go.Scatter(x=[0.0], y=[0.0], mode="markers", marker=dict(color="black", size=5),
                   name="Optical axis", showlegend=False),
        row=4, col=3,
    )

    fig.update_xaxes(title_text="Time (s)", row=4)
    fig.update_yaxes(title_text="deg", row=4, col=1)
    fig.update_yaxes(title_text="deg", row=4, col=2)
    fig.update_yaxes(title_text="y/z", row=4, col=3)
    fig.update_xaxes(title_text="x/z", row=4, col=3)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, row=4, col=3)
    fig.update_layout(
        title=(
            "Attitude controller stage comparison — torque/control effort, attitude/rates, "
            "and optical sensor target motion"
        ),
        height=1450,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.015),
        margin=dict(l=55, r=25, t=95, b=45),
    )
    return fig


def _make_kpi_figure(stages: dict) -> go.Figure:
    short_labels = ["Stage 1\nEuler PID", "Stage 2\nMR Scan", "Stage 3\nSO(3) LQR"]
    colors = [color for _, _, color in STAGES]
    panels = [
        ("Attitude error L∞ (deg)", "att_error_linf_deg", "max_t ||e(t)||"),
        ("Attitude error L1 (deg·s)", "att_error_l1_deg_s", "∫ ||e(t)|| dt"),
        ("Attitude error L2 (deg·s^½)", "att_error_l2_deg_sqrt_s", "√∫ ||e(t)||² dt"),
        ("Control energy L2² (N²m²s)", "control_energy_l2_n2m2s", "∫ ||τ||² dt"),
        ("Control effort L1 (N·m·s)", "control_effort_l1_nms", "∫ ||τ|| dt"),
        ("Peak torque ||τ||∞ (N·m)", "peak_torque_nm", "max_t ||τ(t)||"),
    ]
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[f"{title}  [{desc}]" for title, _, desc in panels],
        vertical_spacing=0.18,
        horizontal_spacing=0.09,
    )
    for idx, (_, key, _) in enumerate(panels):
        row, col = idx // 3 + 1, idx % 3 + 1
        vals = [stages[name]["perf"][key] for name, _, _ in STAGES]
        if key.startswith("att_error"):
            texts = [f"{v:.4g}" for v in vals]
        elif key == "control_energy_l2_n2m2s":
            texts = [f"{v:.4g}" for v in vals]
        else:
            texts = [f"{v:.4g}" for v in vals]
        fig.add_trace(
            go.Bar(
                x=short_labels, y=vals, marker_color=colors,
                text=texts, textposition="outside",
                hovertemplate="%{x}<br>%{y:.6g}<extra></extra>",
                showlegend=False,
            ),
            row=row, col=col,
        )
    fig.update_yaxes(type="log", row=1)
    fig.update_layout(
        title="Performance norm KPIs — lower is better (all three on the 55 s continuous circular-scan task)",
        height=680,
        template="plotly_white",
        margin=dict(l=60, r=25, t=90, b=45),
    )
    return fig


def _scene_setup(fig: go.Figure, stage_idx: int, target: np.ndarray, alpha_rad: float) -> None:
    row, col = 1, stage_idx + 1
    u = target / np.linalg.norm(target)

    # Orthonormal basis around target for ideal scan cone circle.
    a = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(a, u)) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    e1 = a - np.dot(a, u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    th = np.linspace(0.0, 2.0 * np.pi, 181)
    cone = (
        np.cos(alpha_rad) * u[None, :]
        + np.sin(alpha_rad) * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])
    )
    fig.add_trace(
        go.Scatter3d(
            x=cone[:, 0], y=cone[:, 1], z=cone[:, 2], mode="lines",
            line=dict(color="rgba(120,120,120,0.55)", dash="dot", width=2),
            name="Scan cone", showlegend=(stage_idx == 0), hoverinfo="skip",
        ),
        row=row, col=col,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[0.0, 1.15 * u[0]], y=[0.0, 1.15 * u[1]], z=[0.0, 1.15 * u[2]],
            mode="lines+markers",
            line=dict(color="rgba(190,140,0,0.55)", width=3),
            marker=dict(size=4, color=["rgba(190,140,0,0.5)", "gold"], symbol="diamond"),
            name="Inertial target", showlegend=(stage_idx == 0), hoverinfo="skip",
        ),
        row=row, col=col,
    )


def _make_animation_figure(stages: dict, frame_step_s: float = 0.2) -> go.Figure:
    labels = [label for _, label, _ in STAGES]
    fig = make_subplots(
        rows=1,
        cols=3,
        specs=[[{"type": "scene"}, {"type": "scene"}, {"type": "scene"}]],
        subplot_titles=labels,
        horizontal_spacing=0.01,
    )

    dyn_trace_indices = []  # per stage: dict of trace indices for cube/bore/axes
    for stage_idx, (scenario_name, label, color) in enumerate(STAGES):
        s = stages[scenario_name]
        target = s["target"]
        alpha_rad = np.deg2rad(s["scan_half_angle_deg"])
        _scene_setup(fig, stage_idx, target, alpha_rad)
        row, col = 1, stage_idx + 1

        # Satellite body cube (Mesh3d) initialized at t=0 orientation.
        R0 = quat_to_rotmat(s["q"][0])
        verts0 = CUBE_LOCAL @ R0.T
        cube_idx = len(fig.data)
        fig.add_trace(
            go.Mesh3d(
                x=verts0[:, 0], y=verts0[:, 1], z=verts0[:, 2],
                i=CUBE_FACES[:, 0], j=CUBE_FACES[:, 1], k=CUBE_FACES[:, 2],
                color=color, opacity=0.72, flatshading=True, name=f"{label} body",
                showlegend=False, hoverinfo="skip",
            ),
            row=row, col=col,
        )
        axis_indices = {}
        for axis_name, axis_color in (("x", "#d62728"), ("y", "#2ca02c"), ("z", "#1f77b4")):
            idx = len(fig.data)
            axis_indices[axis_name] = idx
            fig.add_trace(
                go.Scatter3d(
                    x=[0.0, 0.0], y=[0.0, 0.0], z=[0.0, 0.0], mode="lines",
                    line=dict(color=axis_color, width=4), showlegend=False, hoverinfo="skip",
                ),
                row=row, col=col,
            )
        b0 = R0 @ np.array([0.0, 0.0, 1.0])
        bore_idx = len(fig.data)
        fig.add_trace(
            go.Scatter3d(
                x=[0.0, b0[0]], y=[0.0, b0[1]], z=[0.0, b0[2]], mode="lines",
                line=dict(color=color, width=8), showlegend=False, hoverinfo="skip",
            ),
            row=row, col=col,
        )
        dyn_trace_indices.append({
            "cube": cube_idx,
            "axes": axis_indices,
            "bore": bore_idx,
        })

    # Fixed scene ranges/cameras.
    scene_layout = {}
    for i in range(1, 4):
        key = "scene" if i == 1 else f"scene{i}"
        scene_layout[key] = dict(
            xaxis=dict(range=[-1.15, 1.15], showbackground=False, title=""),
            yaxis=dict(range=[-1.15, 1.15], showbackground=False, title=""),
            zaxis=dict(range=[-1.15, 1.15], showbackground=False, title=""),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.45, y=1.45, z=1.05)),
        )

    max_t = max(stages[name]["t"][-1] for name, _, _ in STAGES)
    frame_times = np.arange(0.0, max_t + 1e-9, frame_step_s)
    frames = []
    for ft in frame_times:
        frame_data = []
        trace_ids = []
        for stage_idx, (scenario_name, label, color) in enumerate(STAGES):
            s = stages[scenario_name]
            t = s["t"]
            idx = int(np.argmin(np.abs(t - ft)))
            # Hold stage 2 at its final pose once its shorter run ends.
            q = s["q"][idx]
            R = quat_to_rotmat(q)
            verts = CUBE_LOCAL @ R.T
            record = dyn_trace_indices[stage_idx]
            frame_data.append(go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2]))
            trace_ids.append(record["cube"])
            for axis_i, axis_name in enumerate(("x", "y", "z")):
                tip = 0.42 * R[:, axis_i]
                frame_data.append(go.Scatter3d(x=[0.0, tip[0]], y=[0.0, tip[1]], z=[0.0, tip[2]]))
                trace_ids.append(record["axes"][axis_name])
            b = R @ np.array([0.0, 0.0, 1.0])
            frame_data.append(go.Scatter3d(x=[0.0, b[0]], y=[0.0, b[1]], z=[0.0, b[2]]))
            trace_ids.append(record["bore"])
        frames.append(go.Frame(data=frame_data, traces=trace_ids, name=f"{ft:.2f}"))

    fig.frames = frames
    fig.update_layout(
        title="Vehicle attitude animation — body +X/+Y/+Z triad, body +Z optical boresight, target and 5° scan cone",
        height=560,
        template="plotly_white",
        margin=dict(l=0, r=0, t=80, b=55),
        **scene_layout,
        updatemenus=[dict(
            type="buttons",
            direction="left",
            x=0.0, y=1.10, xanchor="left", yanchor="top",
            pad=dict(r=10, t=0),
            showactive=False,
            buttons=[
                dict(
                    label="▶ Play",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=90, redraw=True),
                        transition=dict(duration=0),
                        fromcurrent=True,
                    )],
                ),
                dict(
                    label="❚❚ Pause",
                    method="animate",
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        transition=dict(duration=0),
                        mode="immediate",
                    )],
                ),
            ],
        )],
        sliders=[dict(
            active=0,
            steps=[
                dict(
                    label=f.name,
                    method="animate",
                    args=[[f.name], dict(
                        mode="immediate",
                        frame=dict(duration=60, redraw=True),
                        transition=dict(duration=0),
                    )],
                )
                for f in frames
            ],
            x=0.0, y=-0.02, len=1.0,
            currentvalue=dict(prefix="t = ", suffix=" s", font=dict(size=13)),
            pad=dict(t=20),
        )],
    )
    return fig


def _write_combined_html(
    path: Path,
    fig_compare: go.Figure,
    fig_kpis: go.Figure,
    fig_anim: go.Figure,
    stages: dict,
) -> None:
    compare_div = fig_compare.to_html(full_html=False, include_plotlyjs=False, div_id="compare-figure")
    kpi_div = fig_kpis.to_html(full_html=False, include_plotlyjs=False, div_id="kpi-figure")
    anim_div = fig_anim.to_html(full_html=False, include_plotlyjs=False, div_id="animation-figure")

    rows = []
    for scenario_name, label, color in STAGES:
        s = stages[scenario_name]
        k = s["kpis"]
        p = s["perf"]
        final_att = k.get("final_att_err_deg", float("nan"))
        rows.append(
            f'<tr><td><span style="color:{color};font-weight:700">■</span> {label}</td>'
            f'<td>{scenario_name}</td><td>{s["t"][-1]:.1f} s</td>'
            f'<td>{p["att_error_linf_deg"]:.4g}</td>'
            f'<td>{p["att_error_l1_deg_s"]:.4g}</td>'
            f'<td>{p["att_error_l2_deg_sqrt_s"]:.4g}</td>'
            f'<td>{p["control_energy_l2_n2m2s"]:.4g}</td>'
            f'<td>{p["control_effort_l2_nm_sqrt_s"]:.4g}</td>'
            f'<td>{p["control_effort_l1_nms"]:.4g}</td>'
            f'<td>{p["peak_torque_nm"]:.4g}</td>'
            f'<td>{final_att:.4g}</td></tr>'
        )
    table = (
        "<table><thead><tr><th>Controller</th><th>Scenario</th><th>Duration</th>"
        "<th>Error L∞ (°)</th><th>Error L1 (°·s)</th><th>Error L2 (°·s^½)</th>"
        "<th>Control energy L2² (N²m²s)</th><th>Control effort L2 (N·m·s^½)</th>"
        "<th>Control effort L1 (N·m·s)</th><th>Peak ||τ|| (N·m)</th>"
        "<th>Final att err (°)</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Attitude Control Stage Comparison</title>
<script>{get_plotlyjs()}</script>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         margin: 0; padding: 24px 30px 40px; background: #f7f9fc; color: #1c2330; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; }}
  p.sub {{ margin: 0 0 18px; color: #4a5568; }}
  .card {{ background: white; border-radius: 10px; padding: 16px 18px;
           box-shadow: 0 1px 5px rgba(20,30,50,0.08); margin-bottom: 20px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #e6ebf2; text-align: left; }}
  th {{ color: #4a5568; font-weight: 600; background: #f5f7fb; }}
  code {{ background: #eef2f8; padding: 1px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<h1>Optical Attitude Control — Stage Comparison</h1>
<p class="sub">Overlaid archived baselines on the same 55 s continuous circular-scan task: torque effort, attitude/rates, sensor-frame motion, performance norm KPIs, and playable 3D vehicle animation.</p>
<div class="card"><h2>Summary &amp; Performance Norms</h2>{table}</div>
<div class="card"><h2>Performance Norm KPIs</h2>{kpi_div}</div>
<div class="card"><h2>Comparison Plots</h2>{compare_div}</div>
<div class="card"><h2>Vehicle Attitude Animation</h2>{anim_div}</div>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _save_static_png(path: Path, stages: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 3, figsize=(17, 13), constrained_layout=True)
    ax = axes.ravel()
    for scenario_name, label, color in STAGES:
        s = stages[scenario_name]
        t, tu = s["t"], s["t_u"]
        for col in range(3):
            axes[0, col].plot(tu, s["tau_act"][:, col], color=color, lw=1.3, label=label)
            lim = s["max_torque"]
            axes[0, col].axhline(lim, color="gray", ls=":", lw=0.8)
            axes[0, col].axhline(-lim, color="gray", ls=":", lw=0.8)
            axes[0, col].set_ylabel("N·m")
        axes[0, 0].set_title("τx"); axes[0, 1].set_title("τy"); axes[0, 2].set_title("τz")
        axes[1, 0].plot(tu, s["tau_norm"], color=color, lw=1.4, label=label)
        axes[1, 1].plot(t, s["cum_eff"], color=color, lw=1.4)
        axes[1, 2].plot(t, s["omega_norm"], color=color, lw=1.4)
        axes[1, 0].set_title("||τ||"); axes[1, 1].set_title("∫||τ||² dt"); axes[1, 2].set_title("||ω||")
        for col in range(3):
            axes[2, col].plot(t, s["euler_deg"][:, col], color=color, lw=1.3)
        axes[2, 0].set_title("Roll (deg)"); axes[2, 1].set_title("Pitch (deg)"); axes[2, 2].set_title("Yaw (deg)")
        axes[3, 0].plot(t, s["att_err_deg"], color=color, lw=1.3)
        axes[3, 1].plot(t, s["offaxis_deg"], color=color, lw=1.3)
        axes[3, 2].plot(s["uv"][:, 0], s["uv"][:, 1], color=color, lw=1.3, label=label)
    axes[3, 0].set_title("Attitude error vs cmd/ref (deg)")
    axes[3, 1].set_title("Target off-axis angle (deg)")
    axes[3, 2].set_title("Target path in sensor plane")
    axes[3, 2].set_aspect("equal", adjustable="box")
    for a in axes[3]:
        a.set_xlabel("time (s)" if a is not axes[3, 2] else "x/z")
    for a in axes.ravel():
        a.grid(True, alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Attitude Controller Stage Comparison", y=1.015)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_kpi_png(path: Path, stages: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short_labels = ["Stage 1\nEuler PID", "Stage 2\nMR Scan", "Stage 3\nSO(3) LQR"]
    colors = [color for _, _, color in STAGES]
    panels = [
        ("Attitude error L∞ (deg)", "att_error_linf_deg"),
        ("Attitude error L1 (deg·s)", "att_error_l1_deg_s"),
        ("Attitude error L2 (deg·s^½)", "att_error_l2_deg_sqrt_s"),
        ("Control energy L2² (N²m²s)", "control_energy_l2_n2m2s"),
        ("Control effort L1 (N·m·s)", "control_effort_l1_nms"),
        ("Peak torque ||τ||∞ (N·m)", "peak_torque_nm"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.5), constrained_layout=True)
    for ax, (title, key) in zip(axes.ravel(), panels):
        vals = [stages[name]["perf"][key] for name, _, _ in STAGES]
        bars = ax.bar(short_labels, vals, color=colors, alpha=0.9)
        if key.startswith("att_error"):
            ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, v, f"{v:.3g}",
                ha="center", va="bottom", fontsize=8,
            )
    fig.suptitle("Performance Norm KPIs — lower is better (same 55 s scan task)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_gif(path: Path, stages: dict, stride_s: float = 0.4, fps: int = 8) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(12.5, 4.2), constrained_layout=True)
    axes = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    max_t = max(stages[name]["t"][-1] for name, _, _ in STAGES)
    frame_times = np.arange(0.0, max_t + 1e-9, stride_s)
    handles = []

    for ax, (scenario_name, label, color) in zip(axes, STAGES):
        s = stages[scenario_name]
        target = s["target"] / np.linalg.norm(s["target"])
        alpha = np.deg2rad(s["scan_half_angle_deg"])
        a = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(a, target)) > 0.9:
            a = np.array([0.0, 1.0, 0.0])
        e1 = a - np.dot(a, target) * target
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(target, e1)
        th = np.linspace(0, 2 * np.pi, 121)
        cone = np.cos(alpha) * target[None, :] + np.sin(alpha) * (
            np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :]
        )
        ax.plot(cone[:, 0], cone[:, 1], cone[:, 2], ls=":", color="gray", lw=1)
        ax.plot([0, 1.15 * target[0]], [0, 1.15 * target[1]], [0, 1.15 * target[2]],
                color="goldenrod", lw=1.2)
        ax.scatter([1.15 * target[0]], [1.15 * target[1]], [1.15 * target[2]],
                   color="gold", marker="D", s=25)
        ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_zlim(-1.15, 1.15)
        ax.set_box_aspect((1, 1, 1))
        ax.set_title(label, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        # dynamic lines: body triad (thin RGB) + boresight (thick stage color)
        lx, = ax.plot([], [], [], color="#d62728", lw=1.2)
        ly, = ax.plot([], [], [], color="#2ca02c", lw=1.2)
        lz, = ax.plot([], [], [], color="#1f77b4", lw=1.2)
        lb, = ax.plot([], [], [], color=color, lw=2.5)
        handles.append((s, lx, ly, lz, lb))

    def update(frame_idx):
        ft = frame_times[frame_idx]
        artists = []
        for s, lx, ly, lz, lb in handles:
            idx = int(np.argmin(np.abs(s["t"] - ft)))
            R = quat_to_rotmat(s["q"][idx])
            for line, scale, col in ((lx, 0.42, 0), (ly, 0.42, 1), (lz, 0.42, 2)):
                tip = scale * R[:, col]
                line.set_data_3d([0, tip[0]], [0, tip[1]], [0, tip[2]])
                artists.append(line)
            b = R[:, 2]
            lb.set_data_3d([0, b[0]], [0, b[1]], [0, b[2]])
            artists.append(lb)
        fig.suptitle(f"Attitude comparison — t = {ft:5.1f} s", fontsize=11)
        return artists

    anim = FuncAnimation(fig, update, frames=len(frame_times), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare archived attitude controller stage baselines.")
    parser.add_argument("--data-dir", type=str, default=None, help="Override $SIM_DATA_DIR.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: <data_dir>/reports).")
    parser.add_argument("--no-png", action="store_true", help="Skip static PNG output.")
    parser.add_argument("--no-gif", action="store_true", help="Skip GIF animation output.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else get_data_dir()
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    stages = {
        name: _load_stage_baseline(name, data_dir)
        for name, _, _ in STAGES
    }

    fig_compare = _make_comparison_figure(stages)
    fig_kpis = _make_kpi_figure(stages)
    fig_anim = _make_animation_figure(stages)
    html_path = out_dir / "attitude_stage_comparison.html"
    _write_combined_html(html_path, fig_compare, fig_kpis, fig_anim, stages)
    print(f"Wrote {html_path}")

    if not args.no_png:
        png_path = out_dir / "attitude_stage_comparison.png"
        _save_static_png(png_path, stages)
        print(f"Wrote {png_path}")
        kpi_png_path = out_dir / "attitude_stage_kpis.png"
        _save_kpi_png(kpi_png_path, stages)
        print(f"Wrote {kpi_png_path}")
    if not args.no_gif:
        gif_path = out_dir / "attitude_stage_animation.gif"
        _save_gif(gif_path, stages)
        print(f"Wrote {gif_path}")


if __name__ == "__main__":
    main()
