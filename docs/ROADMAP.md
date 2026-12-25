# Project Roadmap & Milestones

> **Current Sequencing:**
> 1. **Track C** (Spectral, Pseudospectral & Weighted Residual Methods) — **Complete**
> 2. **Track B** (Integrator Comparison & Controls Harness) — **Active next**
> 3. **Track D** (Spectral / Pseudospectral Optimal Control) — **Scaffolded**
> 4. **Track A Remainder & Sub-Tracks** (GPU batching, Multi-Vehicle Runner, Higher-Fidelity Environments, High-Fidelity Physical Plant & Sensors) — **Deferred until after Track B**

## Track A: 6-DOF Flight & Multibody Simulation Lab (Main Project)

Current primary plant: 6-DOF rigid-body space vehicle (additional candidate
systems: double/triple pendulum with joint friction & end-stops, quarter-car
suspension with nonlinear bump stops, planar 2-link arm with digital PID).

- [x] **Phase 1: First-Principles Core & Storage**
  - Implemented 13-state quaternion 6-DOF rigid-body dynamics (`models/rigid_body_6dof.py`),
    instantaneous actuators (`models/actuators.py`), and baseline PD controller.
  - Implemented self-describing run outputs (Zarr v3 + `catalog.parquet` with
    Git SHA and `host` block) under `$SIM_DATA_DIR` (`baselines/`, `runs/`).
  - *(Future option: derive multibody EOMs symbolically with SymPy.)*
- [x] **Phase 2: Automated Solver DoE Sweep**
  - Generated tight-tolerance golden baselines (`rtol=1e-11`, `atol=1e-13`, `DOP853`).
  - Swept explicit (`RK23`, `RK45`, `DOP853`), implicit (`Radau`, `BDF`), and
    hybrid (`LSODA`) solvers across log-spaced tolerances (`experiments/sweep_6dof.py`).
  - Logged wall-clock time, `nfev`, `njev`, `nlu`, accepted ODE steps, RMSE,
    energy drift, and pass/fail status.
- [ ] **Phase 3: GPU Batch Acceleration Benchmark** *(Deferred until after Track B)*
  - Port ODE RHS to JAX + Diffrax.
  - Use `jax.vmap` to sweep batch sizes `N = 1, 10, 100, 1000, 5000` initial
    conditions.
  - Plot CPU vs. GPU wall-clock time vs. batch size to identify the crossover
    point.
- [x] **Phase 4: Interactive Browser Dashboard**
  - Built Streamlit + Plotly app (`dashboards/app.py`) reading `catalog.parquet`
    and loading `.zarr` archives on demand.
  - Includes Pareto front scatter with per-KPI narratives/glossary, multi-run
    time-series & error overlays, and 3D scrubbed trajectory/attitude replay.
- [x] **Phase 5: Swappable Scenario Registry (`sim/scenarios.py`)**
  - Decoupled scenario setup (plant parameters, actuators, controller, initial
    state `x0`, setpoints, `t_end`, `dt_ctrl`, pass criteria) into a `Scenario`
    dataclass + named registry (`hover_slew`, `detumble_zero_g`,
    `dzhanibekov_tumble`, `saturated_recovery`).
  - Added `--scenario` CLI selection, top-level `scenario` column in
    `catalog.parquet`, and scenario sidebar filtering in the dashboard.
  - Optional later step: load scenario overrides from declarative YAML/TOML
    files or launch scenarios directly from the dashboard sidebar.

### Track A Planned Sub-Tracks *(Deferred until after Track B)*

- [ ] **Sub-Track A1: Multi-Vehicle Simulation Runner**
  - Extend `sim/runner.py` (and the Track B multi-clock scheduler) to simulate
    multiple vehicles simultaneously within a shared simulation loop and archive
    schema.
  - Support independent fleets as well as coupled interactions (relative state
    sensing, formation flying, proximity/collision checks, shared environment).
- [ ] **Sub-Track A2: Higher-Fidelity Environment Models**
  - Replace constant gravity / vacuum assumptions with modular, swappable
    environment models:
    - Gravity: central-body inverse-square (`−μ r / ‖r‖³`), `J₂` oblateness /
      spherical harmonics.
    - Atmosphere & Aerodynamics: altitude-dependent density profiles (e.g.,
      exponential / US Standard Atmosphere), drag, lift, aerodynamic moments,
      and wind/gust disturbances.
    - Space perturbations: solar radiation pressure (SRP) and gravity-gradient
      torques.
- [ ] **Sub-Track A3: High-Fidelity Physical Plant, Sensors & Actuators**
  - Model detailed onboard hardware subsystems rather than ideal full-state
    feedback and ideal wrenches:
    - **Sensors:** 6-axis IMU (bias, white noise, bias instability/random walk,
      scale factor, misalignment, quantization), star tracker / sun sensor, and
      onboard imagers/cameras (pinhole projection, FOV, frame-rate clock,
      feature/centroid noise).
    - **Actuators & Propulsion:** Individual thruster layouts with lever arms
      (`τ = Σ r_i × F_i`) and control allocation/mixing, 1st-order valve/spool
      lag, minimum impulse bit (MIB) / PWM firing, propellant mass & inertia
      depletion (`ṁ = −‖F‖ / (I_sp · g₀)`), and reaction wheel momentum
      saturation.
    - **Estimation Loop:** Feed noisy, multi-rate sensor outputs into state
      estimators (EKF / MEKF for quaternion attitude) closing the loop.

## Track B: Integrator Comparison & Controls Harness (Sibling Project)

- [x] **Native C++20 portable benchmark (`native/cpp/`):** Zero-dependency port
      of Van der Pol (`mu=100`) and undamped pendulum benchmarks with fixed RK4,
      adaptive Dormand-Prince RK45 (FSAL + quartic dense output) and adaptive
      2-stage Radau IIA (order 3, L-stable, step doubling + Newton); logs
      `nfev`/`njev`/accepted/rejected steps, RMSE, energy drift and host/git
      metadata as JSON. RK45 closely matches SciPy's `nfev` on both models.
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

## Track C: Spectral, Pseudospectral & Weighted Residual Methods

- [x] **Core Primitives (`spectral/`):** Fourier FFT differentiation + 2/3-rule
      dealiasing (`spectral/fourier.py`); Chebyshev Gauss-Lobatto nodes,
      differentiation matrix `D_N`, Clenshaw-Curtis weights, and Shen Dirichlet
      basis (`spectral/chebyshev.py`); unified residual harness logging `L₂`
      error, `L∞` error, and operator condition number `κ`
      (`spectral/metrics.py`).
- [x] **Benchmark 1 — 1D Steady Poisson / Helmholtz BVP (`experiments/spectral_bvp.py`):**
      Compare Chebyshev Galerkin, Collocation, and Least-Squares Residual.
      Observe exponential convergence on smooth `f(x)` vs. algebraic drop
      (Gibbs phenomenon) on discontinuous `f(x)`, plus `O(N⁴)` vs. `O(N²)`
      operator conditioning. Also ported to zero-dependency C++20
      (`native/cpp/experiments/spectral_bvp.cpp`) with matching numeric tables.
- [x] **Benchmark 2 — 1D Periodic Linear Advection / Heat Equation (`experiments/spectral_mol.py`):**
      Combine Fourier spectral/pseudospectral in space with ODE integrators in
      time (Method of Lines); verify exponential spatial convergence, `O(N²)`
      diffusion stiffness (`RK45` vs. `BDF`/`Radau`), and 2nd-order diagonal
      Fourier IMEX (`IMEX-CN-Heun`, `O(Δt²)`).
- [x] **Benchmark 3 — 1D Nonlinear Burgers' Equation (`experiments/spectral_burgers.py`):**
      Verify exact equivalence between modal Galerkin (`O(N²)`) and
      2/3-dealiased pseudospectral FFT (`O(N log N)`), observe shock formation
      and aliasing blow-up without dealiasing, and verify `κ(D_N²) = O(N⁴)`
      conditioning.

## Track D: Spectral / Pseudospectral Optimal Control (`spectral-optimal-control`)

- [x] **Illustrated walkthrough (`experiments/ocp/spectral_ocp_walkthrough.py`):**
      Generates `docs/reports/spectral_ocp_walkthrough.html` with embedded
      figures, equations, convergence tables, and a closed-loop
      receding-horizon guidance demo consuming the spectral control.
- [x] **Core primitives & direct transcription scaffold:**
      `spectral/quadrature.py` exposes Chebyshev-Gauss-Lobatto `cheb(N)`
      (default `+1 -> -1`, optional ascending `-1 -> +1` for time-domain OCPs),
      matching Clenshaw-Curtis weights, and stubs for future LGL nodes/weights.
      `spectral/ocp.py` provides a pure-function `OCPProblem` +
      `solve_ocp(...)` transcription using `scipy.optimize.minimize` (SLSQP
      default) with time mapping onto `tau in [-1, 1]`, collocation equality
      constraints, quadrature running cost, optional terminal cost/constraints,
      box bounds on states/controls, and optional free final time `tf`.
      Benchmark scaffolding and plan live in `experiments/ocp/`.
- [ ] **Benchmark 1 — Minimum-Energy Double Integrator:**
      Validate the smooth analytical baseline `u*(t) = 6 - 12t`, `J* = 6.0`;
      add a thrust-limited `|u| <= 4` variant to observe Gibbs ringing vs. `N`.
- [ ] **Benchmark 2 — Minimum-Time Double Integrator:**
      Free final time `tf` with `|u| <= 1`, targeting the bang-bang solution
      `tf* = 2.0`; motivate hp-adaptive / multi-segment collocation for
      discontinuous controls.
- [ ] **Benchmark 3 — Quadrature Comparison:**
      Compare Chebyshev + Clenshaw-Curtis against Legendre-Gauss-Lobatto (LGL)
      for convergence rate, conditioning, and dual/costate estimation via the
      Covector Mapping Principle. Implement `legendre_gauss_lobatto` /
      `lgl_weights` in `spectral/quadrature.py`.
- [x] **Benchmark 4 — Conventional Rocket Orbit Raising (`experiments/ocp/orbit_raising.py`):**
      Added `models/rocket.py` (`ConventionalRocket`: body +x main thrust,
      3-axis torque limits, mass depletion, Earth two-body gravity) and pure
      orbital-element helpers (`models/orbit.py`). Maximizes final apoapsis from
      a 400 km circular orbit over a fixed horizon while sweeping terminal
      eccentricity caps `e_f <= e_max`, using the planar equatorial rocket
      slice; verifies planar/full-model consistency and logs solver/host
      metadata.
- [ ] **Future extension — hp-adaptive / multi-segment collocation:**
      Split the horizon into multiple LGL/CGL segments with per-segment degree
      and mesh refinement to resolve bang-bang switches and boundary layers.
