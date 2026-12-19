"""Hybrid simulation runner: fixed-rate control + variable-step continuous plant.

Outer loop ticks at fixed period dt_ctrl:
  1. Sample state x(t_k)
  2. Evaluate discrete controller -> (force_cmd, torque_cmd)
  3. Map through actuators -> (force_body, torque_body)
  4. Integrate continuous rigid-body ODE over [t_k, t_{k+1}] via solve_ivp
     holding actuator outputs constant (Zero-Order Hold)
  5. Record quaternion norm drift and renormalize q at the boundary
"""

from dataclasses import dataclass
import time
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from models.actuators import FullyActuatedInstantaneous
from models.quaternions import quat_normalize
from models.rigid_body_6dof import RigidBody6DOF, SLICE_Q


ControllerFn = Callable[[float, np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass
class SimResult:
    """Logged time history and solver metrics at every discrete control tick."""

    t: np.ndarray              # shape (N,)
    x: np.ndarray              # shape (N, 13)
    force_cmd: np.ndarray      # shape (N - 1, 3)
    torque_cmd: np.ndarray     # shape (N - 1, 3)
    force_act: np.ndarray      # shape (N - 1, 3)
    torque_act: np.ndarray     # shape (N - 1, 3)
    quat_norm_err: np.ndarray  # shape (N,) | ||q|| - 1 | before renormalization
    nfev_total: int
    njev_total: int
    nlu_total: int
    n_ode_steps_total: int
    wall_time_ms: float
    solver: str
    rtol: float
    atol: float
    dt_ctrl: float


def run_hybrid_sim(
    model: RigidBody6DOF,
    actuators: FullyActuatedInstantaneous,
    controller: ControllerFn,
    x0: np.ndarray,
    t_end: float,
    dt_ctrl: float,
    method: str = "RK45",
    rtol: float = 1e-7,
    atol: float = 1e-9,
) -> SimResult:
    """Run fixed-rate control loop with variable-step ODE integration between ticks."""
    n_steps = int(round(t_end / dt_ctrl))
    t_grid = np.linspace(0.0, n_steps * dt_ctrl, n_steps + 1)

    x_hist = np.zeros((n_steps + 1, len(x0)), dtype=float)
    f_cmd_hist = np.zeros((n_steps, 3), dtype=float)
    tau_cmd_hist = np.zeros((n_steps, 3), dtype=float)
    f_act_hist = np.zeros((n_steps, 3), dtype=float)
    tau_act_hist = np.zeros((n_steps, 3), dtype=float)
    q_err_hist = np.zeros(n_steps + 1, dtype=float)

    x_curr = np.asarray(x0, dtype=float).copy()
    q_err_hist[0] = abs(np.linalg.norm(x_curr[SLICE_Q]) - 1.0)
    x_curr[SLICE_Q] = quat_normalize(x_curr[SLICE_Q])
    x_hist[0] = x_curr

    nfev_total = 0
    njev_total = 0
    nlu_total = 0
    n_ode_steps_total = 0

    t_wall_start = time.perf_counter()

    for k in range(n_steps):
        t_k = float(t_grid[k])
        t_next = float(t_grid[k + 1])

        # 1. Fixed-rate control update
        f_cmd, tau_cmd = controller(t_k, x_curr)
        f_act, tau_act = actuators.apply(f_cmd, tau_cmd)

        f_cmd_hist[k] = f_cmd
        tau_cmd_hist[k] = tau_cmd
        f_act_hist[k] = f_act
        tau_act_hist[k] = tau_act

        # 2. Variable-step continuous integration under Zero-Order Hold
        sol = solve_ivp(
            lambda t, y: model.rhs(t, y, f_act, tau_act),
            (t_k, t_next),
            x_curr,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"Integrator failed at step {k} (t={t_k:.4f}s): {sol.message}")

        nfev_total += int(sol.nfev)
        njev_total += int(getattr(sol, "njev", 0))
        nlu_total += int(getattr(sol, "nlu", 0))
        n_ode_steps_total += max(0, len(sol.t) - 1)

        x_next = sol.y[:, -1].copy()

        # 3. Track drift and keep quaternion on unit sphere
        q_err_hist[k + 1] = abs(np.linalg.norm(x_next[SLICE_Q]) - 1.0)
        x_next[SLICE_Q] = quat_normalize(x_next[SLICE_Q])

        x_curr = x_next
        x_hist[k + 1] = x_curr

    wall_time_ms = (time.perf_counter() - t_wall_start) * 1000.0

    return SimResult(
        t=t_grid,
        x=x_hist,
        force_cmd=f_cmd_hist,
        torque_cmd=tau_cmd_hist,
        force_act=f_act_hist,
        torque_act=tau_act_hist,
        quat_norm_err=q_err_hist,
        nfev_total=nfev_total,
        njev_total=njev_total,
        nlu_total=nlu_total,
        n_ode_steps_total=n_ode_steps_total,
        wall_time_ms=wall_time_ms,
        solver=method,
        rtol=rtol,
        atol=atol,
        dt_ctrl=dt_ctrl,
    )
