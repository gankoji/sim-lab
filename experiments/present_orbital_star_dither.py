"""Report + animation for the orbit-transfer + multi-star-shot dither scenario.

Reads the archived baseline for ``orbital_star_shots_dither`` and generates
under $SIM_DATA_DIR/reports/:
  - orbital_star_dither_report.html
  - orbital_star_dither_overview.png
  - orbital_star_dither_animation.gif

Run from repository root:
    .venv/bin/python -m experiments.present_orbital_star_dither
"""

import argparse
import base64
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from models.optical_sensor import off_axis_angle, pinhole_normalized, target_direction_body
from models.quaternions import quat_angle_error, quat_to_rotmat
from models.rocket import R_EARTH
from sim.scenarios import get_scenario
from sim.storage import get_data_dir, load_catalog, load_run


SCENARIO_NAME = "orbital_star_shots_dither"
STAR_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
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


def _load_baseline(data_dir: Path):
    catalog = load_catalog(data_dir=data_dir)
    rows = catalog[(catalog["scenario"] == SCENARIO_NAME) & (catalog["category"] == "baselines")]
    if rows.empty:
        rows = catalog[catalog["scenario"] == SCENARIO_NAME]
    if rows.empty:
        raise RuntimeError(f"No archived run found for {SCENARIO_NAME!r}. Run the sweep first.")
    row = rows.sort_values("timestamp_utc").iloc[-1]
    run = load_run(row["rel_path"], data_dir=data_dir)
    scenario = get_scenario(SCENARIO_NAME)
    multi_ref = scenario.controller.attitude_controller.reference
    orbit_ref = scenario.controller.orbit_controller.reference
    return run, scenario, multi_ref, orbit_ref


def _prepare_series(run, scenario, multi_ref, orbit_ref) -> dict:
    t = run["time"]["t"]
    t_u = run["time"]["t_u"]
    x = run["raw"]["x"]
    q = x[:, 6:10]
    omega = x[:, 10:13]
    r = x[:, 0:3]
    v = x[:, 3:6]
    tau_act = run["raw"]["torque_act"]
    force_act = run["raw"]["force_act"]
    tau_norm = np.linalg.norm(tau_act, axis=1)
    force_norm = np.linalg.norm(force_act, axis=1)
    r_norm = np.linalg.norm(r, axis=1)
    alt_km = (r_norm - R_EARTH) / 1000.0

    orbit_target_alt_km = (orbit_ref.r_end_m - R_EARTH) / 1000.0
    pos_errors = np.zeros(len(t))
    ref_alt = np.zeros(len(t))
    for i, ti in enumerate(t):
        ref_s = orbit_ref.sample(float(ti))
        pos_errors[i] = float(np.linalg.norm(r[i] - ref_s.position))
        ref_alt[i] = (ref_s.radius - R_EARTH) / 1000.0

    q_des_fn = scenario.attitude_reference
    att_err_deg = np.array([
        np.rad2deg(quat_angle_error(qi, q_des_fn(float(ti))))
        for ti, qi in zip(t, q)
    ])

    star_idx = np.array([multi_ref.star_index_at(float(ti)) for ti in t], dtype=int)
    star_dirs = multi_ref.star_directions_inertial
    target_active = star_dirs[star_idx]
    offaxis_deg = np.zeros(len(t))
    sensor_xy = np.full((len(t), 2), np.nan)
    for i in range(len(t)):
        s_B = target_direction_body(q[i], target_active[i])
        offaxis_deg[i] = np.rad2deg(off_axis_angle(s_B))
        if s_B[2] > 1e-6:
            sensor_xy[i] = pinhole_normalized(s_B)

    return {
        "t": t,
        "t_u": t_u,
        "q": q,
        "omega": omega,
        "r": r,
        "v": v,
        "alt_km": alt_km,
        "ref_alt_km": ref_alt,
        "orbit_target_alt_km": orbit_target_alt_km,
        "pos_errors_m": pos_errors,
        "att_err_deg": att_err_deg,
        "star_idx": star_idx,
        "star_dirs": star_dirs,
        "offaxis_deg": offaxis_deg,
        "sensor_xy": sensor_xy,
        "tau_norm": tau_norm,
        "force_norm": force_norm,
        "tau_act": tau_act,
        "force_act": force_act,
        "kpis": run["kpis"],
        "inputs": run["inputs"],
        "max_force": float(run["inputs"].get("max_force", 45.0)),
        "max_torque": float(run["inputs"].get("max_torque", 0.08)),
    }


def _save_overview_png(path: Path, data: dict, multi_ref, orbit_ref) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    t = data["t"]
    t_u = data["t_u"]
    r = data["r"]
    fig, axes = plt.subplots(3, 3, figsize=(17, 14), constrained_layout=True)
    ax = axes.ravel()

    # 1. Orbit in Earth-centered inertial X-Y [Mm].
    e_mm = R_EARTH / 1e6
    r0_mm = orbit_ref.r_start_m / 1e6
    r1_mm = orbit_ref.r_end_m / 1e6
    ax[0].add_patch(Circle((0, 0), e_mm, color="#2a6f97", alpha=0.28, label="Earth"))
    th = np.linspace(0, 2 * np.pi, 400)
    ax[0].plot(r0_mm * np.cos(th), r0_mm * np.sin(th), "--", color="#4c78a8", lw=1.3,
               label=f"Initial orbit ({orbit_ref.r_start_m / 1e3 - R_EARTH / 1e3:.0f} km)")
    ax[0].plot(r1_mm * np.cos(th), r1_mm * np.sin(th), "--", color="#e45756", lw=1.3,
               label=f"Target orbit ({orbit_ref.r_end_m / 1e3 - R_EARTH / 1e3:.0f} km)")
    ax[0].plot(r[:, 0] / 1e6, r[:, 1] / 1e6, color="#2ca02c", lw=2.2, label="Actual transfer")
    ax[0].scatter(r[0, 0] / 1e6, r[0, 1] / 1e6, color="black", s=35, zorder=5)
    ax[0].scatter(r[-1, 0] / 1e6, r[-1, 1] / 1e6, color="goldenrod", marker="D", s=45, zorder=5)
    ax[0].set_aspect("equal", adjustable="box")
    ax[0].set_xlim(-7.5, 7.5); ax[0].set_ylim(-7.5, 7.5)
    ax[0].set_title("Transfer orbit in inertial X-Y (Mm)")
    ax[0].set_xlabel("x (Mm)"); ax[0].set_ylabel("y (Mm)")
    ax[0].legend(fontsize=7, loc="upper right")

    # 2. Altitude.
    ax[1].plot(t, data["alt_km"], color="#2ca02c", lw=1.8, label="Actual altitude")
    ax[1].plot(t, data["ref_alt_km"], "--", color="#4c78a8", lw=1.3, label="Prescribed ref")
    ax[1].axhline(data["orbit_target_alt_km"], color="#e45756", ls=":", lw=1.2, label="Target")
    ax[1].set_title("Orbit altitude (km)")
    ax[1].set_xlabel("time (s)")
    ax[1].legend(fontsize=7)

    # 3. Position tracking error.
    ax[2].semilogy(t, np.maximum(data["pos_errors_m"], 1e-6), color="#9467bd", lw=1.4)
    ax[2].set_title("Orbit position tracking error (m)")
    ax[2].set_xlabel("time (s)")

    # 4. Thrust force magnitude.
    ax[3].plot(t_u, data["force_norm"], color="#d62728", lw=1.2)
    ax[3].axhline(data["max_force"], color="gray", ls=":", lw=1)
    ax[3].set_title("Thrust force ||F_B|| (N)")
    ax[3].set_xlabel("time (s)")

    # 5. Torque magnitude.
    ax[4].plot(t_u, data["tau_norm"], color="#1f77b4", lw=1.2)
    ax[4].axhline(np.sqrt(3.0) * data["max_torque"], color="gray", ls=":", lw=1)
    ax[4].set_title("Torque magnitude ||τ_B|| (N·m)")
    ax[4].set_xlabel("time (s)")

    # 6. Attitude error vs multi-star reference.
    ax[5].semilogy(t, np.maximum(data["att_err_deg"], 1e-7), color="#ff7f0e", lw=1.2)
    ax[5].set_title("Attitude error vs multi-star reference (deg)")
    ax[5].set_xlabel("time (s)")

    # 7. Optical target off-axis angle.
    ax[6].plot(t, data["offaxis_deg"], color="#2ca02c", lw=1.1)
    ax[6].axhline(multi_ref.scan_half_angle_deg, color="gray", ls=":", lw=1)
    for seg in multi_ref.dither_segments:
        ax[6].axvspan(seg["t_dither_start"], seg["t_dither_end"], color="gray", alpha=0.08)
        ax[6].text(0.5 * (seg["t_dither_start"] + seg["t_dither_end"]),
                   multi_ref.scan_half_angle_deg + 2.0,
                   f"Star {int(seg['star_index']) + 1}", ha="center", fontsize=8)
    ax[6].set_title("Optical target off-axis angle (deg)")
    ax[6].set_xlabel("time (s)")

    # 8. Sensor-plane path.
    alpha = multi_ref.scan_half_angle_rad
    th = np.linspace(0, 2 * np.pi, 181)
    ax[7].plot(np.tan(alpha) * np.cos(th), np.tan(alpha) * np.sin(th),
               color="gray", ls=":", lw=1)
    for k in range(multi_ref.n_stars):
        mask = data["star_idx"] == k
        ax[7].plot(data["sensor_xy"][mask, 0], data["sensor_xy"][mask, 1],
                   color=STAR_COLORS[k % len(STAR_COLORS)], lw=0.9, label=f"Star {k + 1}")
    ax[7].set_aspect("equal", adjustable="box")
    ax[7].set_title(f"Target path in sensor plane (dither period {multi_ref.scan_period_s:.0f} s)")
    ax[7].set_xlabel("x/z"); ax[7].set_ylabel("y/z")
    ax[7].legend(fontsize=7)

    # 9. Body angular rates.
    ax[8].plot(t, data["omega"][:, 0], lw=1.0, label="p")
    ax[8].plot(t, data["omega"][:, 1], lw=1.0, label="q")
    ax[8].plot(t, data["omega"][:, 2], lw=1.0, label="r")
    ax[8].set_title("Body angular velocity components (rad/s)")
    ax[8].set_xlabel("time (s)")
    ax[8].legend(fontsize=7, ncol=3)

    for a in axes.ravel():
        a.grid(True, alpha=0.25)
    fig.suptitle("Orbit Transfer + Multiple Star Shots + Faster Dither", fontsize=15)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _orbit_circle_xy(radius_m: float, n: int = 360) -> tuple[np.ndarray, np.ndarray]:
    th = np.linspace(0.0, 2.0 * np.pi, n)
    return radius_m * np.cos(th), radius_m * np.sin(th)


def _make_animation_figure(data: dict, multi_ref, orbit_ref) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=3,
        specs=[[{"type": "scene"}, {"type": "xy"}, {"type": "xy"}]],
        subplot_titles=(
            "Satellite attitude, stars & dither",
            "Orbit transfer around Earth",
            "Sensor-plane target motion",
        ),
        horizontal_spacing=0.06,
    )

    # --- static 3D stars/cones ---
    star_dirs = multi_ref.star_directions_inertial
    alpha = multi_ref.scan_half_angle_rad
    for k, sdir in enumerate(star_dirs):
        u = sdir / np.linalg.norm(sdir)
        a = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(a, u)) > 0.9:
            a = np.array([0.0, 1.0, 0.0])
        e1 = a - np.dot(a, u) * u
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        th = np.linspace(0, 2 * np.pi, 121)
        cone = (
            np.cos(alpha) * u[None, :]
            + np.sin(alpha) * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])
        )
        fig.add_trace(
            go.Scatter3d(
                x=cone[:, 0], y=cone[:, 1], z=cone[:, 2], mode="lines",
                line=dict(color="rgba(130,130,130,0.45)", dash="dot", width=2),
                showlegend=False, hoverinfo="skip",
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter3d(
                x=[1.12 * u[0]], y=[1.12 * u[1]], z=[1.12 * u[2]],
                mode="markers+text", text=[f"Star {k + 1}"], textposition="top center",
                marker=dict(size=6, color="gold", symbol="diamond"),
                showlegend=False, hoverinfo="skip",
            ),
            row=1, col=1,
        )

    dyn = {}
    # dynamic scene traces
    R0 = quat_to_rotmat(data["q"][0])
    verts0 = CUBE_LOCAL @ R0.T
    dyn["cube"] = len(fig.data)
    fig.add_trace(
        go.Mesh3d(
            x=verts0[:, 0], y=verts0[:, 1], z=verts0[:, 2],
            i=CUBE_FACES[:, 0], j=CUBE_FACES[:, 1], k=CUBE_FACES[:, 2],
            color="#ff7f0e", opacity=0.72, flatshading=True, showlegend=False, hoverinfo="skip",
        ),
        row=1, col=1,
    )
    for axis_name, axis_color in (("x", "#d62728"), ("y", "#2ca02c"), ("z", "#1f77b4")):
        dyn[f"axis_{axis_name}"] = len(fig.data)
        fig.add_trace(
            go.Scatter3d(
                x=[0.0, 0.0], y=[0.0, 0.0], z=[0.0, 0.0], mode="lines",
                line=dict(color=axis_color, width=4), showlegend=False, hoverinfo="skip",
            ),
            row=1, col=1,
        )
    dyn["boresight"] = len(fig.data)
    b0 = R0 @ np.array([0.0, 0.0, 1.0])
    fig.add_trace(
        go.Scatter3d(
            x=[0.0, b0[0]], y=[0.0, b0[1]], z=[0.0, b0[2]], mode="lines",
            line=dict(color="#ff7f0e", width=8), showlegend=False, hoverinfo="skip",
        ),
        row=1, col=1,
    )
    u0 = star_dirs[0] / np.linalg.norm(star_dirs[0])
    dyn["active_star_line"] = len(fig.data)
    fig.add_trace(
        go.Scatter3d(
            x=[0.0, 1.12 * u0[0]], y=[0.0, 1.12 * u0[1]], z=[0.0, 1.12 * u0[2]],
            mode="lines", line=dict(color="rgba(200,150,0,0.6)", width=3),
            showlegend=False, hoverinfo="skip",
        ),
        row=1, col=1,
    )

    # --- static orbit panel ---
    th = np.linspace(0, 2 * np.pi, 361)
    fig.add_trace(
        go.Scatter(
            x=R_EARTH * np.cos(th) / 1e6, y=R_EARTH * np.sin(th) / 1e6,
            fill="toself", fillcolor="rgba(42,111,151,0.25)",
            line=dict(color="rgba(42,111,151,0.0)"), showlegend=False, hoverinfo="skip",
        ),
        row=1, col=2,
    )
    x0c, y0c = _orbit_circle_xy(orbit_ref.r_start_m)
    x1c, y1c = _orbit_circle_xy(orbit_ref.r_end_m)
    fig.add_trace(
        go.Scatter(x=x0c / 1e6, y=y0c / 1e6, mode="lines",
                   line=dict(color="#4c78a8", dash="dash", width=1.5),
                   name="Initial orbit", showlegend=False, hoverinfo="skip"),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=x1c / 1e6, y=y1c / 1e6, mode="lines",
                   line=dict(color="#e45756", dash="dash", width=1.5),
                   name="Target orbit", showlegend=False, hoverinfo="skip"),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=data["r"][:, 0] / 1e6, y=data["r"][:, 1] / 1e6, mode="lines",
                   line=dict(color="rgba(44,160,44,0.35)", width=2),
                   showlegend=False, hoverinfo="skip"),
        row=1, col=2,
    )
    dyn["orbit_trail"] = len(fig.data)
    fig.add_trace(
        go.Scatter(x=[data["r"][0, 0] / 1e6], y=[data["r"][0, 1] / 1e6], mode="lines",
                   line=dict(color="#2ca02c", width=3), showlegend=False, hoverinfo="skip"),
        row=1, col=2,
    )
    dyn["sat_marker"] = len(fig.data)
    fig.add_trace(
        go.Scatter(x=[data["r"][0, 0] / 1e6], y=[data["r"][0, 1] / 1e6],
                   mode="markers", marker=dict(size=9, color="#2ca02c", line=dict(color="white", width=1.5)),
                   showlegend=False, hoverinfo="skip"),
        row=1, col=2,
    )

    # --- static sensor panel ---
    r_circle = np.tan(alpha)
    fig.add_trace(
        go.Scatter(x=r_circle * np.cos(th), y=r_circle * np.sin(th), mode="lines",
                   line=dict(color="rgba(100,100,100,0.65)", dash="dot", width=1),
                   showlegend=False, hoverinfo="skip"),
        row=1, col=3,
    )
    fig.add_trace(
        go.Scatter(x=[0.0], y=[0.0], mode="markers",
                   marker=dict(size=5, color="black"), showlegend=False, hoverinfo="skip"),
        row=1, col=3,
    )
    dyn["sensor_marker"] = len(fig.data)
    xy0 = data["sensor_xy"][0]
    fig.add_trace(
        go.Scatter(x=[xy0[0]], y=[xy0[1]], mode="markers",
                   marker=dict(size=10, color="#ff7f0e", line=dict(color="white", width=1.2)),
                   showlegend=False, hoverinfo="skip"),
        row=1, col=3,
    )
    dyn["sensor_trail"] = len(fig.data)
    fig.add_trace(
        go.Scatter(x=[], y=[], mode="lines",
                   line=dict(color="#ff7f0e", width=1.2), showlegend=False, hoverinfo="skip"),
        row=1, col=3,
    )

    scene_layout = dict(
        xaxis=dict(range=[-1.15, 1.15], showbackground=False, title=""),
        yaxis=dict(range=[-1.15, 1.15], showbackground=False, title=""),
        zaxis=dict(range=[-1.15, 1.15], showbackground=False, title=""),
        aspectmode="cube",
        camera=dict(eye=dict(x=1.45, y=1.45, z=1.05)),
    )
    fig.update_xaxes(range=[-7.5, 7.5], title_text="x (Mm)", row=1, col=2)
    fig.update_yaxes(range=[-7.5, 7.5], title_text="y (Mm)", scaleanchor="x", scaleratio=1, row=1, col=2)
    r_lim = 0.13
    fig.update_xaxes(range=[-r_lim, r_lim], title_text="x/z", row=1, col=3)
    fig.update_yaxes(range=[-r_lim, r_lim], title_text="y/z", scaleanchor="x", scaleratio=1, row=1, col=3)

    frame_step = 2.5
    frame_times = np.arange(0.0, data["t"][-1] + 1e-9, frame_step)
    frames = []
    for ft in frame_times:
        idx = int(np.argmin(np.abs(data["t"] - ft)))
        q = data["q"][idx]
        R = quat_to_rotmat(q)
        verts = CUBE_LOCAL @ R.T
        k_star = int(multi_ref.star_index_at(float(ft)))
        u = star_dirs[k_star] / np.linalg.norm(star_dirs[k_star])
        b = R[:, 2]
        xy = data["sensor_xy"][idx]

        frame_data = []
        trace_ids = []
        frame_data.append(go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2]))
        trace_ids.append(dyn["cube"])
        for axis_i, axis_name in enumerate(("x", "y", "z")):
            tip = 0.42 * R[:, axis_i]
            frame_data.append(go.Scatter3d(x=[0.0, tip[0]], y=[0.0, tip[1]], z=[0.0, tip[2]]))
            trace_ids.append(dyn[f"axis_{axis_name}"])
        frame_data.append(go.Scatter3d(x=[0.0, b[0]], y=[0.0, b[1]], z=[0.0, b[2]]))
        trace_ids.append(dyn["boresight"])
        frame_data.append(go.Scatter3d(
            x=[0.0, 1.12 * u[0]], y=[0.0, 1.12 * u[1]], z=[0.0, 1.12 * u[2]]
        ))
        trace_ids.append(dyn["active_star_line"])

        frame_data.append(go.Scatter(
            x=data["r"][:idx + 1, 0] / 1e6, y=data["r"][:idx + 1, 1] / 1e6
        ))
        trace_ids.append(dyn["orbit_trail"])
        frame_data.append(go.Scatter(
            x=[data["r"][idx, 0] / 1e6], y=[data["r"][idx, 1] / 1e6]
        ))
        trace_ids.append(dyn["sat_marker"])

        frame_data.append(go.Scatter(
            x=[xy[0]], y=[xy[1]],
            marker=dict(color=STAR_COLORS[k_star % len(STAR_COLORS)]),
        ))
        trace_ids.append(dyn["sensor_marker"])
        # Sensor trail: last 4 seconds of valid samples.
        trail_mask = (data["t"][:idx + 1] >= ft - 4.0) & np.isfinite(data["sensor_xy"][:idx + 1, 0])
        frame_data.append(go.Scatter(
            x=data["sensor_xy"][:idx + 1, 0][trail_mask],
            y=data["sensor_xy"][:idx + 1, 1][trail_mask],
        ))
        trace_ids.append(dyn["sensor_trail"])

        frames.append(go.Frame(data=frame_data, traces=trace_ids, name=f"{ft:.1f}"))

    fig.frames = frames
    fig.update_layout(
        title="Orbit transfer + 3 star shots with 12 s-period dither — vehicle, orbit, and sensor view",
        height=560,
        template="plotly_white",
        margin=dict(l=0, r=0, t=80, b=50),
        scene=scene_layout,
        updatemenus=[dict(
            type="buttons", direction="left", x=0.0, y=1.11, xanchor="left", yanchor="top",
            pad=dict(r=10, t=0), showactive=False,
            buttons=[
                dict(label="▶ Play", method="animate",
                     args=[None, dict(frame=dict(duration=90, redraw=True),
                                      transition=dict(duration=0), fromcurrent=True)]),
                dict(label="❚❚ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                                        transition=dict(duration=0), mode="immediate")]),
            ],
        )],
        sliders=[dict(
            active=0,
            steps=[
                dict(label=f.name, method="animate",
                     args=[[f.name], dict(mode="immediate",
                                          frame=dict(duration=60, redraw=True),
                                          transition=dict(duration=0))])
                for f in frames
            ],
            x=0.0, y=-0.02, len=1.0,
            currentvalue=dict(prefix="t = ", suffix=" s", font=dict(size=13)),
        )],
    )
    return fig


def _save_gif(path: Path, data: dict, multi_ref, orbit_ref) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle

    fig = plt.figure(figsize=(15.0, 4.6), constrained_layout=True)
    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    ax_orb = fig.add_subplot(1, 3, 2)
    ax_sen = fig.add_subplot(1, 3, 3)

    star_dirs = multi_ref.star_directions_inertial
    alpha = multi_ref.scan_half_angle_rad
    for k, sdir in enumerate(star_dirs):
        u = sdir / np.linalg.norm(sdir)
        a = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(a, u)) > 0.9:
            a = np.array([0.0, 1.0, 0.0])
        e1 = a - np.dot(a, u) * u
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        th = np.linspace(0, 2 * np.pi, 81)
        cone = np.cos(alpha) * u[None, :] + np.sin(alpha) * (
            np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :]
        )
        ax3d.plot(cone[:, 0], cone[:, 1], cone[:, 2], ls=":", color="gray", lw=0.8)
        ax3d.scatter([1.12 * u[0]], [1.12 * u[1]], [1.12 * u[2]], color="gold", marker="D", s=28)
        ax3d.text(1.12 * u[0], 1.12 * u[1], 1.12 * u[2], f" S{k + 1}", fontsize=8)
    ax3d.set_xlim(-1.15, 1.15); ax3d.set_ylim(-1.15, 1.15); ax3d.set_zlim(-1.15, 1.15)
    ax3d.set_box_aspect((1, 1, 1)); ax3d.set_xticks([]); ax3d.set_yticks([]); ax3d.set_zticks([])
    ax3d.set_title("Vehicle attitude & target star", fontsize=10)
    lx, = ax3d.plot([], [], [], color="#d62728", lw=1.1)
    ly, = ax3d.plot([], [], [], color="#2ca02c", lw=1.1)
    lz, = ax3d.plot([], [], [], color="#1f77b4", lw=1.1)
    lb, = ax3d.plot([], [], [], color="#ff7f0e", lw=2.5)
    lt, = ax3d.plot([], [], [], color="goldenrod", lw=1.0, ls="--")

    th = np.linspace(0, 2 * np.pi, 361)
    ax_orb.add_patch(Circle((0, 0), R_EARTH / 1e6, color="#2a6f97", alpha=0.28))
    ax_orb.plot(orbit_ref.r_start_m * np.cos(th) / 1e6, orbit_ref.r_start_m * np.sin(th) / 1e6,
                "--", color="#4c78a8", lw=1)
    ax_orb.plot(orbit_ref.r_end_m * np.cos(th) / 1e6, orbit_ref.r_end_m * np.sin(th) / 1e6,
                "--", color="#e45756", lw=1)
    ax_orb.plot(data["r"][:, 0] / 1e6, data["r"][:, 1] / 1e6, color="#2ca02c", alpha=0.3, lw=1)
    ax_orb.set_xlim(-7.5, 7.5); ax_orb.set_ylim(-7.5, 7.5)
    ax_orb.set_aspect("equal", adjustable="box")
    ax_orb.set_title("Orbit transfer around Earth", fontsize=10)
    ax_orb.set_xlabel("x (Mm)"); ax_orb.set_ylabel("y (Mm)")
    trail_orb, = ax_orb.plot([], [], color="#2ca02c", lw=2.2)
    sat_pt, = ax_orb.plot([], [], "o", color="#2ca02c", ms=6)

    r_circle = np.tan(alpha)
    ax_sen.plot(r_circle * np.cos(th), r_circle * np.sin(th), ":", color="gray", lw=1)
    ax_sen.plot([0], [0], "k.", ms=4)
    ax_sen.set_xlim(-0.13, 0.13); ax_sen.set_ylim(-0.13, 0.13)
    ax_sen.set_aspect("equal", adjustable="box")
    ax_sen.set_title("Sensor-plane target motion", fontsize=10)
    ax_sen.set_xlabel("x/z"); ax_sen.set_ylabel("y/z")
    sen_pt, = ax_sen.plot([], [], "o", color="#ff7f0e", ms=6)
    sen_trail, = ax_sen.plot([], [], color="#ff7f0e", lw=0.9)

    stride_s = 3.0
    frame_times = np.arange(0.0, data["t"][-1] + 1e-9, stride_s)

    def update(i):
        ft = frame_times[i]
        idx = int(np.argmin(np.abs(data["t"] - ft)))
        R = quat_to_rotmat(data["q"][idx])
        for line, col in ((lx, 0), (ly, 1), (lz, 2)):
            tip = 0.42 * R[:, col]
            line.set_data_3d([0, tip[0]], [0, tip[1]], [0, tip[2]])
        b = R[:, 2]
        lb.set_data_3d([0, b[0]], [0, b[1]], [0, b[2]])
        k_star = int(multi_ref.star_index_at(float(ft)))
        u = star_dirs[k_star] / np.linalg.norm(star_dirs[k_star])
        lt.set_data_3d([0, 1.12 * u[0]], [0, 1.12 * u[1]], [0, 1.12 * u[2]])
        trail_orb.set_data(data["r"][:idx + 1, 0] / 1e6, data["r"][:idx + 1, 1] / 1e6)
        sat_pt.set_data([data["r"][idx, 0] / 1e6], [data["r"][idx, 1] / 1e6])
        xy = data["sensor_xy"][idx]
        if np.isfinite(xy[0]):
            sen_pt.set_data([xy[0]], [xy[1]])
        trail_mask = (data["t"][:idx + 1] >= ft - 4.0) & np.isfinite(data["sensor_xy"][:idx + 1, 0])
        sen_trail.set_data(data["sensor_xy"][:idx + 1, 0][trail_mask],
                           data["sensor_xy"][:idx + 1, 1][trail_mask])
        fig.suptitle(f"Orbit transfer + star shots + dither — t = {ft:5.1f} s — Star {k_star + 1}", fontsize=11)
        return lx, ly, lz, lb, lt, trail_orb, sat_pt, sen_pt, sen_trail

    anim = FuncAnimation(fig, update, frames=len(frame_times), blit=False)
    anim.save(path, writer=PillowWriter(fps=8))
    plt.close(fig)


def _write_report(
    path: Path,
    overview_png: Path,
    fig_anim: go.Figure,
    data: dict,
    multi_ref,
    orbit_ref,
) -> None:
    k = data["kpis"]
    anim_html = fig_anim.to_html(full_html=False, include_plotlyjs=False, div_id="orbit-dither-animation")
    img_b64 = base64.b64encode(overview_png.read_bytes()).decode("ascii")
    rows = [
        ("Star shots", [
            ("Count", f"{k.get('star_shot_count', multi_ref.n_stars):.0f}"),
            ("Max star-shot center error", f"{k.get('star_shot_center_err_max_deg', float('nan')):.4f}°"),
            ("Dither radius RMS error", f"{k.get('dither_radius_err_rms_deg', float('nan')):.4f}°"),
            ("Dither azimuth RMS error", f"{k.get('dither_azimuth_err_rms_deg', float('nan')):.4f}°"),
            ("Dither half-angle / period", f"{multi_ref.scan_half_angle_deg:.1f}° / {multi_ref.scan_period_s:.1f} s"),
            ("Dither angular rate", f"{np.rad2deg(multi_ref.scan_rate_rad_s):.1f}°/s"),
        ]),
        ("Orbit transfer", [
            ("Initial orbit altitude", f"{orbit_ref.r_start_m / 1e3 - R_EARTH / 1e3:.1f} km"),
            ("Target orbit altitude", f"{orbit_ref.r_end_m / 1e3 - R_EARTH / 1e3:.1f} km"),
            ("Final achieved altitude", f"{k.get('orbit_final_altitude_km', float('nan')):.3f} km"),
            ("Target altitude error", f"{k.get('orbit_target_altitude_err_km', float('nan')):.4f} km"),
            ("Final eccentricity", f"{k.get('orbit_final_eccentricity', float('nan')):.3e}"),
            ("Orbit tracking RMS error", f"{k.get('orbit_tracking_rms_m', float('nan')):.3f} m"),
            ("Peak thrust / impulse", f"{k.get('thrust_peak_n', float('nan')):.2f} N / {k.get('thrust_impulse_ns', float('nan')):.1f} N·s"),
        ]),
        ("Attitude & control norms", [
            ("Attitude error L∞", f"{k.get('att_error_linf_deg', float('nan')):.4g}°"),
            ("Attitude error L1", f"{k.get('att_error_l1_deg_s', float('nan')):.4g}°·s"),
            ("Attitude error L2", f"{k.get('att_error_l2_deg_sqrt_s', float('nan')):.4g}°·s^½"),
            ("Torque control energy L2²", f"{k.get('control_energy_l2_n2m2s', float('nan')):.4g} N²m²s"),
            ("Torque effort L1", f"{k.get('control_effort_l1_nms', float('nan')):.4g} N·m·s"),
            ("Peak torque", f"{k.get('peak_torque_nm', float('nan')):.4g} N·m"),
        ]),
    ]
    tables = ""
    for title, items in rows:
        trs = "".join(f"<tr><td>{name}</td><td>{val}</td></tr>" for name, val in items)
        tables += f'<div class="kpi-card"><h3>{title}</h3><table>{trs}</table></div>'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Orbit Transfer + Star Shots + Dither</title>
<script>{get_plotlyjs()}</script>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         margin: 0; padding: 24px 30px 40px; background: #f7f9fc; color: #1c2330; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; }}
  p.sub {{ margin: 0 0 18px; color: #4a5568; }}
  .card {{ background: white; border-radius: 10px; padding: 16px 18px;
           box-shadow: 0 1px 5px rgba(20,30,50,0.08); margin-bottom: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }}
  .kpi-card {{ background: white; border-radius: 10px; padding: 12px 16px;
               box-shadow: 0 1px 5px rgba(20,30,50,0.08); }}
  .kpi-card h3 {{ margin: 0 0 8px; font-size: 15px; color: #2b4a6f; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  td {{ padding: 5px 6px; border-bottom: 1px solid #e6ebf2; }}
  td:last-child {{ text-align: right; font-variant-numeric: tabular-nums; }}
  img {{ max-width: 100%; height: auto; border-radius: 6px; }}
</style>
</head>
<body>
<h1>Orbit Transfer + Multiple Star Shots + Faster Dither</h1>
<p class="sub">Two-body satellite raising from {orbit_ref.r_start_m / 1e3 - R_EARTH / 1e3:.0f} km to {orbit_ref.r_end_m / 1e3 - R_EARTH / 1e3:.0f} km circular orbit while taking {multi_ref.n_stars} star-shot acquisitions, each with a {multi_ref.scan_half_angle_deg:.0f}° circular dither at a faster {multi_ref.scan_period_s:.0f} s period ({np.rad2deg(multi_ref.scan_rate_rad_s):.0f}°/s).</p>
<div class="kpi-grid">{tables}</div>
<div class="card"><h2>Overview</h2><img src="data:image/png;base64,{img_b64}" alt="Overview plots"/></div>
<div class="card"><h2>Playable 3D Vehicle / Orbit / Sensor Animation</h2>{anim_html}</div>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build orbital star-shot dither report and animation.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else get_data_dir()
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    run, scenario, multi_ref, orbit_ref = _load_baseline(data_dir)
    data = _prepare_series(run, scenario, multi_ref, orbit_ref)

    overview_path = out_dir / "orbital_star_dither_overview.png"
    _save_overview_png(overview_path, data, multi_ref, orbit_ref)
    print(f"Wrote {overview_path}")

    fig_anim = _make_animation_figure(data, multi_ref, orbit_ref)
    html_path = out_dir / "orbital_star_dither_report.html"
    _write_report(html_path, overview_path, fig_anim, data, multi_ref, orbit_ref)
    print(f"Wrote {html_path}")

    if not args.no_gif:
        gif_path = out_dir / "orbital_star_dither_animation.gif"
        _save_gif(gif_path, data, multi_ref, orbit_ref)
        print(f"Wrote {gif_path}")


if __name__ == "__main__":
    main()
