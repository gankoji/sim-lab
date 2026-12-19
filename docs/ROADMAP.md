# Project Roadmap & Milestones

## Track A: Multibody Simulation Lab (Main Project) Target system

options: Double/triple pendulum with joint friction & end-stops, quarter-car
suspension with nonlinear bump stops, or planar 2-link arm with digital PID.

- [ ] **Phase 1: First-Principles Core & Storage**
  - Derive equations of motion symbolically with SymPy.
  - Implement self-describing run outputs (HDF5/Parquet + `manifest.json` with
    Git SHA and `host` block).
  - Create baseline directory layout (`baselines/`, `runs/`, `catalog.parquet`).
- [ ] **Phase 2: Automated Solver DoE Sweep**
  - Generate tight-tolerance ground truth reference (`rtol=1e-11`, `atol=1e-13`,
    Radau/DOP853).
  - Run grid or Latin Hypercube sweep across explicit (`RK45`) vs. implicit
    (`Radau`, `BDF`) integrators and log-spaced tolerances.
  - Log wall-clock time, RHS evals, Jacobian factorizations, RMSE, max energy
    drift $\Delta E / E_0$, and pass/fail stability flag.
- [ ] **Phase 3: GPU Batch Acceleration Benchmark**
  - Port ODE RHS to JAX + Diffrax.
  - Use `jax.vmap` to sweep batch sizes $N = 1, 10, 100, 1000, 5000$ initial
    conditions.
  - Plot CPU vs. GPU wall-clock time vs. batch size to identify the crossover
    point.
- [ ] **Phase 4: Interactive Browser Dashboard**
  - Build a Streamlit or Plotly Dash app reading `catalog.parquet` and opening
    `.h5` / `.zarr` files on demand.
  - Include three views: Pareto front scatter (time/work vs. accuracy,
    filterable by `host.machine`, with per-KPI narrative/glossary),
    time-series/FFT overlay, and 2D/3D scrubbed replay.
- [ ] **Phase 5: Swappable Scenario Registry (`sim/scenarios.py`)**
  - Decouple scenario setup (plant parameters, actuators, controller, initial
    state `x0`, setpoints, `t_end`, `dt_ctrl`, pass criteria) from sweep scripts
    into a clean `Scenario` dataclass + named registry (e.g., `hover_slew`,
    `detumble_zero_g`, `dzhanibekov_tumble`, `saturated_recovery`).
  - Support CLI selection (`python3 -m experiments.sweep_6dof --scenario <name>`)
    and log `scenario` as a first-class column in `catalog.parquet` so the
    dashboard can filter and compare across scenarios cleanly.
  - Optional later step: load scenario overrides from declarative YAML/TOML
    files or launch scenarios directly from the dashboard sidebar.

## Track B: Integrator Comparison & Controls Harness (Sibling Project)

- [ ] Compare explicit vs. implicit methods on standard stress tests:
  - Dahlquist test equation ($\dot{y} = \lambda y$) — empirical stability
    boundaries in the complex $h\lambda$-plane.
  - Van der Pol oscillator ($\mu = 100, 1000$) — stiff limit cycle step-choking
    vs. BDF/Radau.
  - Undamped pendulum / Kepler two-body — long-horizon energy conservation
    ($\Delta E / E_0$).
- [ ] Extend harness to controlled systems:
  - Continuous stateless & augmented-state feedback.
  - Digital ZOH controller via segmented integration.
  - Multi-clock next-event scheduler (e.g., 1 kHz inner loop, 100 Hz outer loop,
    20 Hz sensor).

## Track C: Spectral, Pseudospectral & Weighted Residual Branch (`spectral-residual`)

- [ ] **Core Primitives:** Fourier FFT differentiation + 2/3-rule dealiasing;
      Chebyshev Gauss-Lobatto nodes, differentiation matrix $D_N$,
      Clenshaw-Curtis weights; unified residual harness logging $L^2$ error,
      $L^\infty$ error, and operator condition number $\kappa$.
- [ ] **Benchmark 1 — 1D Steady Poisson / Helmholtz BVP:** Compare Chebyshev
      Galerkin, Collocation, and Least-Squares Residual. Observe exponential
      convergence on smooth $f(x)$ vs. algebraic drop (Gibbs phenomenon) on
      discontinuous $f(x)$.
- [ ] **Benchmark 2 — 1D Periodic Linear Advection / Heat Equation:** Combine
      Fourier spectral/pseudospectral in space with Track B ODE integrators in
      time (Method of Lines); observe $O(N^2)$ diffusion stiffness and test IMEX
      schemes.
- [ ] **Benchmark 3 — 1D Nonlinear Burgers' Equation:** Compare modal Galerkin
      vs. pseudospectral transform-multiply-transform; observe shock formation,
      aliasing errors without dealiasing, and $\kappa(D_N^2) = O(N^4)$
      conditioning.
