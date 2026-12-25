"""Lightweight direct pseudospectral optimal-control transcription.

A problem is described by pure functions (dynamics, running cost, optional
terminal cost/constraints) in :class:`OCPProblem`.  :func:`solve_ocp` discretises
it on Chebyshev-Gauss-Lobatto nodes ordered chronologically from ``t0`` to
``tf`` and solves the resulting nonlinear program with
``scipy.optimize.minimize`` (SLSQP by default).

Decision-vector layout ``z`` (row-major):

``[vec(X), vec(U), (tf)]``

where ``X`` has shape ``(N + 1, n_states)``, ``U`` has shape
``(N + 1, n_controls)``, and the scalar ``tf`` is appended only when
``free_tf=True``.  Physical time is mapped from ``tau in [-1, 1]`` via::

    t(tau) = 0.5 * (t0 + tf) + 0.5 * (tf - t0) * tau

The collocation constraints are::

    D @ X - 0.5 * (tf - t0) * F(t, X, U) = 0

at every node, and the running cost is integrated with Clenshaw-Curtis weights::

    J = 0.5 * (tf - t0) * sum_i w_i L(t_i, x_i, u_i) + Phi(x_f, tf)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from .quadrature import cheb, clenshaw_curtis_weights

DynamicsFn = Callable[[float, np.ndarray, np.ndarray], np.ndarray]
RunningCostFn = Callable[[float, np.ndarray, np.ndarray], float]
TerminalCostFn = Callable[[np.ndarray, float], float]
TerminalConstraintFn = Callable[[np.ndarray, float], np.ndarray]


@dataclass
class OCPProblem:
    """Pure-function description of a continuous-time optimal-control problem.

    Function contracts (all functions must be side-effect free):

    * ``dynamics(t, x, u) -> np.ndarray`` of shape ``(n_states,)``.
    * ``running_cost(t, x, u) -> float`` for the integrand ``L``.
    * ``terminal_cost(x_f, tf) -> float`` for optional terminal cost ``Phi``.
    * ``terminal_constraints(x_f, tf) -> np.ndarray | float`` for optional
      equality constraints enforced to zero.
    * ``terminal_inequalities(x_f, tf) -> np.ndarray | float`` for optional
      inequality constraints enforced as ``g(x_f, tf) >= 0``.

    Attributes
    ----------
    dynamics, running_cost:
        Required pure functions evaluated node-by-node at scalar time ``t``.
    t0, tf:
        Fixed time interval ``[t0, tf]``.  When ``free_tf=True``, ``tf`` is
        ignored by the transcription and the optimiser's decision vector owns
        the final time (use ``tf_init``/``problem.tf`` as an initial guess).
    x0, xf:
        Optional initial and terminal state boundary conditions.  ``x0`` is
        enforced at node 0 and ``xf`` at the terminal node.
    n_controls:
        Control dimension (state dimension is inferred from ``x0`` or
        ``x_init``/``xf``).
    state_bounds, control_bounds:
        Optional per-component ``(lower, upper)`` box bounds.  Use ``None`` for
        an unbounded side, e.g. ``[(-10.0, 10.0), (None, None)]`` for two states.
    free_tf, tf_bounds:
        If ``free_tf=True``, append ``tf`` to the decision vector with optional
        ``(lower, upper)`` bounds.  The lower bound defaults to ``t0 + 1e-8``
        to keep the time mapping well defined.
    """

    dynamics: DynamicsFn
    running_cost: RunningCostFn
    x0: np.ndarray | None = None
    xf: np.ndarray | None = None
    t0: float = 0.0
    tf: float | None = None
    n_controls: int = 1
    terminal_cost: TerminalCostFn | None = None
    terminal_constraints: TerminalConstraintFn | None = None
    terminal_inequalities: TerminalConstraintFn | None = None
    state_bounds: Sequence[tuple[float | None, float | None]] | None = None
    control_bounds: Sequence[tuple[float | None, float | None]] | None = None
    free_tf: bool = False
    tf_bounds: tuple[float | None, float | None] | None = None


@dataclass
class OCPResult:
    """Structured result returned by :func:`solve_ocp`."""

    t: np.ndarray
    x: np.ndarray
    u: np.ndarray
    tf: float
    cost: float
    success: bool
    message: str
    n_nodes: int
    nit: int
    nfev: int
    wall_time_s: float
    njev: int = 0
    constraint_violation: float = float("nan")
    raw: OptimizeResult | None = field(default=None, repr=False)


def _normalize_bounds(
    bounds: Sequence[tuple[float | None, float | None]] | None,
    size: int,
    name: str,
) -> list[tuple[float | None, float | None]]:
    """Validate per-component bounds and return length-``size`` list."""
    if bounds is None:
        return [(None, None)] * size
    if len(bounds) != size:
        raise ValueError(f"{name} must have length {size}, got {len(bounds)}.")
    out: list[tuple[float | None, float | None]] = []
    for lo, hi in bounds:
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"Invalid {name}: lower bound {lo} > upper bound {hi}.")
        out.append((lo, hi))
    return out


def _node_values(
    fn,
    t: np.ndarray,
    X: np.ndarray,
    U: np.ndarray,
    out_dim: int | None = None,
) -> np.ndarray:
    """Evaluate a pure node-wise function over all nodes (no shared state)."""
    n_nodes = len(t)
    vals = []
    for i in range(n_nodes):
        val = np.asarray(fn(float(t[i]), X[i], U[i]), dtype=float)
        if out_dim is not None:
            val = val.reshape(out_dim)
        vals.append(val)
    return np.asarray(vals, dtype=float)


def solve_ocp(
    problem: OCPProblem,
    N: int,
    *,
    method: str = "SLSQP",
    options: dict | None = None,
    x_init: np.ndarray | None = None,
    u_init: np.ndarray | None = None,
    tf_init: float | None = None,
) -> OCPResult:
    """Transcribe and solve ``problem`` on ``N + 1`` CGL nodes.

    Parameters
    ----------
    problem:
        Pure-function OCP definition.
    N:
        Polynomial degree (``N + 1`` collocation nodes).
    method:
        ``scipy.optimize.minimize`` method (default ``"SLSQP"``).
    options:
        Optional optimiser options merged over sane defaults
        (``maxiter=500``, ``ftol=1e-9``, ``disp=False``).
    x_init, u_init:
        Optional initial guesses of shape ``(N + 1, n_states)`` and
        ``(N + 1, n_controls)``.  By default states are linearly interpolated
        between ``x0`` and ``xf`` (or held at ``x0``) and controls are zero.
    tf_init:
        Optional initial guess for ``tf`` when ``problem.free_tf`` is true.
        Falls back to ``problem.tf`` if provided, otherwise ``t0 + 1.0``.
    """
    if N < 1:
        raise ValueError("N must be >= 1.")
    if problem.free_tf and problem.tf_bounds is None:
        tf_bounds: tuple[float | None, float | None] = (problem.t0 + 1e-8, None)
    elif problem.free_tf:
        tf_bounds = problem.tf_bounds
    else:
        tf_bounds = (None, None)

    n_nodes = N + 1
    D, tau = cheb(N, ascending=True)
    w = clenshaw_curtis_weights(N, ascending=True)

    x0_arr = None if problem.x0 is None else np.asarray(problem.x0, dtype=float)
    xf_arr = None if problem.xf is None else np.asarray(problem.xf, dtype=float)
    x_init_arr = None if x_init is None else np.asarray(x_init, dtype=float)

    # Infer dimensions from explicit initial guesses or boundary states.
    if x_init_arr is not None:
        if x_init_arr.ndim != 2:
            raise ValueError("x_init must be a 2-D array of shape (N + 1, n_states).")
        nx = x_init_arr.shape[1]
    elif x0_arr is not None:
        nx = len(x0_arr) if x0_arr.ndim == 1 else 0
    elif xf_arr is not None:
        nx = len(xf_arr) if xf_arr.ndim == 1 else 0
    else:
        raise ValueError("Provide at least one of x0, xf, or x_init to infer n_states.")
    if nx < 1:
        raise ValueError("State vectors must be 1-D with at least one state.")
    nu = int(problem.n_controls)
    if nu < 1:
        raise ValueError("n_controls must be >= 1.")

    if not problem.free_tf:
        if problem.tf is None:
            raise ValueError("problem.tf is required when free_tf=False.")
        tf_fixed = float(problem.tf)
        if tf_fixed <= problem.t0:
            raise ValueError("problem.tf must be greater than problem.t0.")
    else:
        tf_fixed = float("nan")

    if x0_arr is not None and x0_arr.shape != (nx,):
        raise ValueError(f"x0 must have shape ({nx},).")
    if xf_arr is not None and xf_arr.shape != (nx,):
        raise ValueError(f"xf must have shape ({nx},).")

    state_box = _normalize_bounds(problem.state_bounds, nx, "state_bounds")
    control_box = _normalize_bounds(problem.control_bounds, nu, "control_bounds")

    # Decision vector layout: vec(X) | vec(U) | [tf]
    n_x = n_nodes * nx
    n_u = n_nodes * nu
    z_size = n_x + n_u + (1 if problem.free_tf else 0)

    bounds: list[tuple[float | None, float | None]] = []
    for _ in range(n_nodes):
        bounds.extend(state_box)
    for _ in range(n_nodes):
        bounds.extend(control_box)
    if problem.free_tf:
        bounds.append(tf_bounds)

    # Initial guess.
    if x_init_arr is None:
        X0 = np.empty((n_nodes, nx), dtype=float)
        if xf_arr is not None and x0_arr is not None:
            s = 0.5 * (tau + 1.0)
            X0 = x0_arr[None, :] + s[:, None] * (xf_arr - x0_arr)[None, :]
        else:
            base = x0_arr if x0_arr is not None else xf_arr
            X0[:] = base
    else:
        X0 = x_init_arr
        if X0.shape != (n_nodes, nx):
            raise ValueError(f"x_init must have shape ({n_nodes}, {nx}).")

    if u_init is None:
        U0 = np.zeros((n_nodes, nu), dtype=float)
    else:
        U0 = np.asarray(u_init, dtype=float)
        if U0.shape != (n_nodes, nu):
            raise ValueError(f"u_init must have shape ({n_nodes}, {nu}).")

    z0_parts = [X0.ravel(), U0.ravel()]
    if problem.free_tf:
        if tf_init is None:
            tf_init = problem.tf if problem.tf is not None else problem.t0 + 1.0
        z0_parts.append(np.array([float(tf_init)]))
    z0 = np.concatenate(z0_parts)

    def unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        X = z[:n_x].reshape(n_nodes, nx)
        U = z[n_x : n_x + n_u].reshape(n_nodes, nu)
        tf = float(z[-1]) if problem.free_tf else tf_fixed
        t = 0.5 * (problem.t0 + tf) + 0.5 * (tf - problem.t0) * tau
        return X, U, tf, t

    def objective(z: np.ndarray) -> float:
        X, U, tf, t = unpack(z)
        L_vals = _node_values(problem.running_cost, t, X, U, out_dim=()).reshape(n_nodes)
        cost = 0.5 * (tf - problem.t0) * float(np.dot(w, L_vals))
        if problem.terminal_cost is not None:
            cost += float(problem.terminal_cost(X[-1].copy(), tf))
        return cost

    def equality_constraints(z: np.ndarray) -> np.ndarray:
        X, U, tf, t = unpack(z)
        F = _node_values(problem.dynamics, t, X, U, out_dim=nx)
        parts = [(D @ X - 0.5 * (tf - problem.t0) * F).ravel()]
        if x0_arr is not None:
            parts.append(X[0] - x0_arr)
        if xf_arr is not None:
            parts.append(X[-1] - xf_arr)
        if problem.terminal_constraints is not None:
            extra = np.asarray(problem.terminal_constraints(X[-1].copy(), tf), dtype=float)
            parts.append(extra.ravel())
        return np.concatenate(parts)

    def inequality_constraints(z: np.ndarray) -> np.ndarray:
        X, _, tf, _ = unpack(z)
        extra = np.asarray(problem.terminal_inequalities(X[-1].copy(), tf), dtype=float)
        return extra.ravel()

    opt_options = {"maxiter": 500, "ftol": 1e-9, "disp": False}
    if options:
        opt_options.update(options)

    constraints: list[dict] = [{"type": "eq", "fun": equality_constraints}]
    if problem.terminal_inequalities is not None:
        constraints.append({"type": "ineq", "fun": inequality_constraints})
    t_start = time.perf_counter()
    raw = minimize(
        objective,
        z0,
        method=method,
        bounds=bounds,
        constraints=constraints,
        options=opt_options,
    )
    wall_time_s = time.perf_counter() - t_start

    X, U, tf, t = unpack(raw.x)
    final_cost = objective(raw.x)
    violation = float(np.max(np.abs(equality_constraints(raw.x)))) if z_size else 0.0
    if problem.terminal_inequalities is not None:
        ineq_violation = float(np.max(np.maximum(0.0, -inequality_constraints(raw.x))))
        violation = max(violation, ineq_violation)

    return OCPResult(
        t=t,
        x=X.copy(),
        u=U.copy(),
        tf=tf,
        cost=final_cost,
        success=bool(raw.success),
        message=str(raw.message),
        n_nodes=n_nodes,
        nit=int(getattr(raw, "nit", 0)),
        nfev=int(getattr(raw, "nfev", 0)),
        wall_time_s=float(wall_time_s),
        njev=int(getattr(raw, "njev", 0)),
        constraint_violation=violation,
        raw=raw,
    )
