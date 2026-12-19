# sim-lab: Dynamic Systems Simulation Lab

A hobby-level laboratory for modeling dynamic systems and environments using modern software engineering, data pipelines, GPU acceleration, and interactive browser-based visualization.

## Repository Structure

```text
sim-lab/
├── models/                 # First-principles plants, quaternions & actuators
│   ├── quaternions.py
│   ├── rigid_body_6dof.py
│   ├── actuators.py
│   ├── model_pendulum.py
│   └── model_vanderpol.py
├── control/                # Open-loop & closed-loop controllers (PD, PID, LQR, observers)
│   └── controllers.py
├── sim/                    # Simulation runners (hybrid ZOH + variable-step ODE)
│   └── runner.py
├── experiments/            # Verification suites, integrator benchmarks, DoE harnesses
│   ├── compare_integrators.py
│   └── verify_6dof.py
├── docs/                   # Guiding docs, architecture decisions, roadmap
│   ├── ARCHITECTURE.md
│   └── ROADMAP.md
├── spectral/               # (Planned) Spectral, pseudospectral & weighted residual solvers
├── dashboards/             # (Planned) Browser UIs (Streamlit / Plotly Dash / Trame)
└── sim_archive/            # Data directory (Git-ignored; resolved via $SIM_DATA_DIR)
    ├── baselines/          # Immutable, versioned golden reference runs
    ├── runs/               # Ephemeral parameter sweeps (safe to prune)
    └── catalog.parquet     # Append-only index of every run's KPIs & metadata
```
