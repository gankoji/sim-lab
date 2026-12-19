# sim-lab: Dynamic Systems Simulation Lab

A hobby-level laboratory for modeling dynamic systems and environments using modern software engineering, data pipelines, GPU acceleration, and interactive browser-based visualization.

## Repository Structure

```text
sim-lab/
├── models/                 # First-principles plants & reference ODE/DAE models
├── controllers/            # Continuous & discrete controllers (PID, LQR, observers)
├── experiments/            # Sweep scripts, integrator benchmarks, DoE harnesses
│   └── compare_integrators.py
├── spectral/               # Spectral, pseudospectral & weighted residual solvers
├── dashboards/             # Browser UIs (Streamlit / Plotly Dash / Trame)
├── docs/                   # Guiding docs, architecture decisions, roadmap
└── sim_archive/            # Data directory (Git-ignored; resolved via $SIM_DATA_DIR)
    ├── baselines/          # Immutable, versioned golden reference runs
    ├── runs/               # Ephemeral parameter sweeps (safe to prune)
    └── catalog.parquet     # Append-only index of every run's KPIs & metadata
```
