# Pseudospectral Optimal Control Experiments (Track D)

Planned benchmarks built on `spectral.quadrature` and `spectral.ocp`
(Chebyshev-Gauss-Lobatto collocation with Clenshaw-Curtis quadrature, solved
via `scipy.optimize.minimize(..., method="SLSQP")` by default).

Run experiment scripts as modules from the repository root using the repo
virtual environment, e.g.:

```powershell
# Windows
.\.venv\Scripts\python.exe -m experiments.ocp.<script_name>
```

```bash
# POSIX
.venv/bin/python -m experiments.ocp.<script_name>
```

Any saved benchmark data should resolve paths from
`pathlib.Path(os.environ["SIM_DATA_DIR"])` and record `git_sha`, solver
settings, and a `host` metadata block. Do not commit raw `.h5`, `.zarr`, or
large `.parquet` outputs.

## Walkthrough Report

Generate the illustrated walkthrough (embedded figures + MathJax equations):

```powershell
.\.venv\Scripts\python.exe -m experiments.ocp.spectral_ocp_walkthrough
```

Output: `docs/reports/spectral_ocp_walkthrough.html` (with local MathJax assets
under `docs/reports/assets/mathjax/`). It covers the transcription steps,
smooth/bounded/free-time double-integrator benchmarks, and a closed-loop
receding-horizon guidance simulation consuming the spectral control.

## Planned Benchmarks

1. **Minimum-Energy Double Integrator**
   - Smooth analytical baseline: `x_dot = v`, `v_dot = u`, `u*(t) = 6 - 12t`,
     `J* = 6.0`.
   - Thrust-limited variant `|u| <= 4` to observe Gibbs ringing vs. `N`.

2. **Minimum-Time Double Integrator**
   - Free final time `tf`, control bound `|u| <= 1`.
   - Bang-bang optimal solution `tf* = 2.0`; discontinuity motivates
     hp-adaptive / multi-segment collocation.

3. **Quadrature Comparison**
   - Chebyshev + Clenshaw-Curtis vs. Legendre-Gauss-Lobatto (LGL): convergence
     rate, operator conditioning, and dual/costate mapping (Covector Mapping
     Principle).
   - LGL primitives are stubbed in `spectral/quadrature.py`
     (`legendre_gauss_lobatto`, `lgl_weights`) for future implementation.

4. **Conventional Rocket Orbit Raising (`orbit_raising.py`)**
   - Vehicle: `models/rocket.py` (`ConventionalRocket`) — single-axis main
     thrust along body +x, 3-axis torque limits, mass depletion, Earth
     two-body gravity (planar equatorial slice used in the experiment).
   - Starts from a 400 km circular orbit, maximizes final osculating apoapsis
     over a 600 s horizon, and sweeps the terminal eccentricity constraint
     `e_f <= e_max`.
   - Run:
     ```powershell
     .\.venv\Scripts\python.exe -m experiments.ocp.orbit_raising
     .\.venv\Scripts\python.exe -m experiments.ocp.orbit_raising --save --plot
     ```
     `--save`/`--plot` write summary JSON, trajectories NPZ, and a PNG under
     `$SIM_DATA_DIR/runs/`.
