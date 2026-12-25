# sim-lab: Dynamic Systems Simulation Lab

A hobby-level laboratory for modeling dynamic systems and environments using modern software engineering, data pipelines, GPU acceleration, and interactive browser-based visualization.

## Environment

Use the repository virtual environment (`.venv/`, Git-ignored) for all commands from the repo root:

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m experiments.<script>
```

```bash
# POSIX
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m experiments.<script>
```

## Repository Structure

```text
sim-lab/
├── models/                 # First-principles plants, quaternions & actuators
│   ├── quaternions.py
│   ├── rigid_body_6dof.py
│   ├── actuators.py
│   ├── model_pendulum.py
│   ├── model_vanderpol.py
│   ├── orbit.py
│   └── rocket.py
├── control/                # Open-loop & closed-loop controllers (PD, PID, LQR, observers)
│   └── controllers.py
├── sim/                    # Simulation runners, scenario registry & Zarr/Parquet archive
│   ├── runner.py
│   ├── scenarios.py
│   └── storage.py
├── experiments/            # Verification suites, integrator benchmarks, DoE harnesses
│   ├── compare_integrators.py
│   ├── ocp/                # Track D pseudospectral OCP benchmarks
│   ├── spectral_burgers.py
│   ├── spectral_bvp.py
│   ├── spectral_mol.py
│   ├── sweep_6dof.py
│   └── verify_6dof.py
├── spectral/               # Spectral, pseudospectral & weighted-residual primitives
│   ├── chebyshev.py
│   ├── fourier.py
│   └── metrics.py
├── dashboards/             # Interactive browser UIs (Streamlit + Plotly)
│   ├── app.py              # Track A (6-DOF) + Track C (Spectral) lab switcher
│   └── spectral_view.py    # Interactive Track C Benchmarks 1–3 view
├── gnc/                    # C++20 three-stage launch-vehicle GNC + Monte Carlo lab (spec, core, campaigns)
├── native/cpp/             # Native C++20 port (zero dependency, CMake + CTest)
│   ├── include/simlab/     # Linear algebra, Chebyshev primitives, models, integrators
│   ├── src/
│   ├── experiments/        # Track B integrator benchmark + Track C BVP benchmark
│   └── tests/
├── docs/                   # Guiding docs, architecture decisions, roadmap & reports
│   ├── ARCHITECTURE.md
│   ├── ROADMAP.md
│   └── reports/
│       ├── 6dof_solver_sweep.md
│       └── spectral_ocp_walkthrough.html
└── sim_archive/            # Data directory (Git-ignored; resolved via $SIM_DATA_DIR)
    ├── baselines/          # Immutable, versioned golden reference runs
    ├── runs/               # Ephemeral parameter sweeps (safe to prune)
    └── catalog.parquet     # Append-only index of every run's KPIs & metadata
```
