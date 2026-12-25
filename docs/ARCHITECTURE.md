# Architecture, Guiding Principles & Tech Choices

## Core Guiding Principles

1. **Decouple Problem from Algorithm:** Define dynamic models once as pure
   mathematical contracts ($\dot{x} = f(t, x, u, p)$) so integrators can be
   swapped without rewriting model code.
2. **Pure Functions Inside RHS (No Mutable State):** Never store running
   integrals, filter states, or clock ticks inside `rhs()`. Adaptive integrators
   take and reject trial steps, which silently corrupts mutable state.
3. **Never Lose a Baseline:** Separate ephemeral sweep outputs (`runs/`) from
   immutable golden references (`baselines/`). Store precomputed scalar KPIs
   alongside metadata so regression checks never require loading gigabytes of
   raw trajectories.
4. **Hardware-Aware Benchmarking:** Because work moves between a desktop and a
   laptop, always log `host` hardware metadata alongside wall-clock times, and
   lean heavily on hardware-independent metrics (RHS evaluations, Jacobian
   factorizations, accepted/rejected steps).
5. **Path Portability:** Never hard-code absolute paths. Store relative paths in
   `catalog.parquet` and resolve them at runtime via
   `pathlib.Path(os.environ["SIM_DATA_DIR"]) / rel_path`.

## Tech Stack Decisions

| Layer                              | Current Choice                                            | Rationale & Future Off-Ramps                                                                                                                                  |
| :--------------------------------- | :-------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Orchestration & Prototyping**    | Python (`.venv`, NumPy, SciPy, SymPy)                     | Universal glue language; SymPy derives EOMs symbolically to avoid hand-algebra bugs.                                                                          |
| **Native / Systems-Language Off-Ramp** | C++20 (`native/cpp/`, zero external deps)             | Independent implementations of integrators, spectral primitives & models for cross-language validation and portable native benchmarking (`simlab_integrator_compare`, `simlab_spectral_bvp`). |
| **GPU Batching & Autodiff**        | JAX + Diffrax (Phase 3)                                   | Pure-function `ODETerm` + `diffeqsolve`, exact Jacobians via autodiff, and `vmap` across thousands of parallel runs.                                          |
| **Rigid-Body Physics (Optional)**  | MuJoCo / MJX                                              | Generalized coordinates (no joint drift), smooth convex-optimization contacts, and JAX/XLA GPU acceleration (preferred over PyBullet for active development). |
| **Raw Trajectory Storage**         | HDF5 (`.h5`) — or Zarr v3 if scaling                      | Single-file local archives for heterogeneous nested arrays + metadata. Chunk along the primary read axis.                                                     |
| **Tabular Metrics & Indexing**     | Apache Parquet (`catalog.parquet`)                        | Fast columnar filtering across thousands of runs (Polars/DuckDB/Pandas).                                                                                      |
| **Multi-Machine Sync**             | Git + DVC (recommended) or Syncthing/Cloud                | Avoid live-writing HDF5 inside a synced folder; write to temp first, then move closed files.                                                                  |
| **Interactive Visualization**      | Streamlit (prototypes) → Plotly Dash (linked multi-panel) | Three-panel layout: control sidebar, time/FFT comparison canvas, and synchronized 2D/3D replay viewport.                                                      |
| **Standards / Co-Sim (Reference)** | FMI 3.0 (Model Exchange / CS) & SSP                       | Align internal event/clock designs with FMI 3.0 concepts (synchronous clocks, event mode).                                                                    |

## Data Hierarchy Inside Baseline Files (`.h5` / `.zarr`)

Treat every saved baseline as a self-describing container:

- `/meta`: Git commit SHA, solver name/version, `rtol`/`atol`, timestamp,
  physical constants, and `host` block (machine name, CPU, GPU, Python & library
  versions).
- `/inputs`: Frozen initial conditions, lookup tables, forcing profiles.
- `/time`: Shared time vectors and units (CF-style attributes where applicable).
- `/outputs/raw`: Full state trajectories ($x(t)$, $\dot{x}(t)$, forces).
- `/outputs/kpis`: Precomputed scalars (RMSE vs. reference, peak load, settling
  time, max energy drift $\Delta E / E_0$).

## Model, Control & Multi-Clock Contract

- **Plant Interface:**
  `rhs(t: float, y: np.ndarray, u: np.ndarray) ->
  np.ndarray` (optionally
  Jacobian $J$, mass matrix $M$, and zero-crossing event functions
  $g(t, x, p) = 0$).
- **Continuous Feedback:** Wrap stateless controllers inside
  `closed_loop_rhs(t, y)`. For stateful continuous controllers (PID integral,
  observers, lead-lag), **augment the state vector** $y =
  [x_{\text{plant}}, x_{\text{ctrl}}]^T$.
- **Digital Control (ZOH):** Use **segmented integration** over $[t_k,
  t_{k+1}]$ with control input `u_held` frozen during each segment. Update
  discrete controller states only cleanly at $t_{k+1}$.
- **Multi-Clock Domains:** Generalize segmented integration into a **next-event
  scheduler**: advance to $t_{\text{event}} = \min_i
  t_{\text{next}, i}$, integrate smoothly over $[t_{\text{now}},
  t_{\text{event}}]$, then fire only matching clocks in deterministic order
  (`sensors -> estimators -> controllers -> actuators`).
