# sim-lab GNC: Three-Stage Launch Vehicle GNC and Monte Carlo Lab

C++20 implementation of the launch-vehicle GNC program specified in [`docs/SPEC.md`](docs/SPEC.md).

The current build is an end-to-end **Phase 1 walking skeleton with a substantial Phase 2/4 slice**: a three-stage, fin/RCS-controlled 6-DOF vehicle flies from a rotating-Earth launch pad to a low Earth orbit, using an Eigen3-based IMU/GNSS/star-tracker error-state Kalman filter, adaptive DOPRI5 truth integration with dense-output sensor sampling, a common autopilot and actuator allocation, classical staged 3D plane-targeting guidance, payload separation, orbit scoring, and a deterministic multi-threaded Monte Carlo runner. A 1024-case classical campaign and a 512-case perfect-sensor comparison have been run; see [`docs/CAMPAIGNS.md`](docs/CAMPAIGNS.md) and [`docs/STATUS.md`](docs/STATUS.md).

A first **spectral insertion guidance law** is implemented and closed-loop: stages 1-2 currently use the classical corridor, while stage 3 solves a three-phase Chebyshev-collocation finite-thrust OCP (burn 1, coast, burn 2 to a circular target orbit) with Ipopt/MUMPS, using apogee feedback and event-triggered replanning. A 64-case paired hybrid campaign scored 58/64 = 90.6% vs 63/64 = 98.4% classical, with significant solver fallback; full-ascent spectral guidance (stages 1-3 in one OCP), tuned comparison, 3D inclined scenarios, and a clean head-to-head campaign are still outstanding.

## Layout

```text
gnc/
├── CMakeLists.txt
├── cmake/FindIpopt.cmake     # Ipopt + MUMPS discovery (conda-forge/micromamba layout)
├── apps/
│   ├── ascent_demo.cpp       # one nominal/selected-world flight with KPI printout
│   └── mc_demo.cpp           # deterministic Monte Carlo batch + CSV/manifest output
├── docs/
│   ├── SPEC.md               # accepted system specification (target architecture)
│   ├── STATUS.md             # what is implemented, verification evidence, gaps
│   └── CAMPAIGNS.md          # overnight baseline campaign results
├── include/simlab/gnc/
│   ├── math.hpp              # Vec3, Mat3, quaternion, orbital elements
│   ├── vehicle.hpp           # stages, vehicle/world parameters, truth plant
│   ├── adaptive.hpp          # DOPRI5(4) adaptive integrator + dense output
│   ├── navigation.hpp        # Eigen3 15-state error-state Kalman filter
│   ├── guidance.hpp          # classical staged ascent/insertion guidance
│   ├── spectral_guidance.hpp # closed-loop multi-phase spectral insertion law (Ipopt)
│   ├── lambert.hpp           # universal-variable zero-rev Lambert solver
│   ├── sim.hpp               # scenario, multi-rate simulator, KPIs
│   ├── rng.hpp               # keyed PCG32 streams + counter-based normal noise
│   └── montecarlo.hpp        # world sampling and worker-pool runner
├── src/                      # implementations
├── tests/
│   ├── test_gnc.cpp          # CTest suite
│   └── ipopt_smoke.cpp       # Ipopt/MUMPS link-and-solve smoke test
└── tools/
    ├── setup_ipopt.ps1       # micromamba/conda-forge Ipopt environment helper
    ├── analyze_mc.py         # summary statistics, report, matplotlib plots
    └── compare_campaigns.py  # paired A/B campaign comparison
```

## Build and test

Requires CMake >= 3.20, a C++20 compiler, Eigen 3.4.0, and Ipopt with a sparse symmetric-indefinite linear solver (MUMPS is what the verified Windows build uses).

- **Eigen 3.4.0** is fetched by CMake FetchContent with a pinned SHA-256 on the first configure (network required once; point `FETCHCONTENT_SOURCE_DIR_EIGEN` at a local checkout for offline builds). Eigen supplies dense matrix algebra and the 15x15 covariance solvers; it is not the sparse indefinite linear solver Ipopt needs.
- **Ipopt + MUMPS** is discovered by `cmake/FindIpopt.cmake` from `IPOPT_ROOT`, `$env:IPOPT_ROOT`, or `CMAKE_PREFIX_PATH`. On Windows the easy route is the provided micromamba helper, which creates a self-contained conda-forge environment outside the repository:

```powershell
# creates %LOCALAPPDATA%\simlab-deps\ipopt\env with ipopt 3.14.20 + MUMPS + MKL
.\gnc\tools\setup_ipopt.ps1
$ipoptRoot = "$env:LOCALAPPDATA\simlab-deps\ipopt\env"

cmake -S gnc -B gnc/build -G "Visual Studio 18 2026" -A x64 -DIPOPT_ROOT="$ipoptRoot"
cmake --build gnc/build --config Release --parallel
ctest --test-dir gnc/build -C Release --output-on-failure
```

On POSIX, an equivalent `micromamba create -p .deps/ipopt -c conda-forge ipopt=3.14.20` (or a system/vcpkg Ipopt with MUMPS/HSL) works with `-DIPOPT_ROOT=$PWD/.deps/ipopt`. `GNC_WITH_IPOPT=OFF` remains available for building only the simulator and classical comparator, but Ipopt is **on by default** and required by the default build. Ipopt-linked binaries need the Ipopt/MUMPS/MKL runtime DLLs on `PATH` when launched outside CTest; CTest adds the discovered runtime directory automatically. The `gnc_ipopt_smoke` test links and solves a constrained quadratic NLP through Ipopt/MUMPS to verify the full dependency stack.

The build embeds the current Git SHA (with a `-dirty` marker when the `gnc/` tree has changes). Eigen3 and Ipopt/MUMPS are integrated; the first spectral guidance transcription is the remaining caller of Ipopt. See `docs/STATUS.md`.

## Run a flight

```powershell
# ideal navigation, nominal vehicle/world
.\gnc\build\Release\gnc_ascent_demo.exe

# sensor-in-the-loop navigation on sampled dispersed world case 0
.\gnc\build\Release\gnc_ascent_demo.exe --nav --world-case 0

# write a downsampled trajectory CSV
.\gnc\build\Release\gnc_ascent_demo.exe --trace "$env:TEMP\gnc_trace.csv"

# perfect sensors (still through the navigation filter)
.\gnc\build\Release\gnc_ascent_demo.exe --nav --perfect-sensors --world-case 0

# spectral insertion law (stages 1-2 classical, stage 3 three-phase Ipopt OCP)
.\gnc\build\Release\gnc_ascent_demo.exe --guidance spectral
.\gnc\build\Release\gnc_ascent_demo.exe --nav --world-case 0 --guidance spectral
```

Spectral runs need the Ipopt/MUMPS runtime DLL directory on `PATH` (for example `$env:LOCALAPPDATA\simlab-deps\ipopt\env\Library\bin`). Nominal spectral result: perigee ~225.9 km, apogee ~269.0 km, one Ipopt solve (Solved_To_Acceptable_Level, ~0.7 s), final stage-3 propellant ~12.49 kg, no classical fallback. The solver adapts in closed loop via burn-1 apogee feedback and a burn-2 solve at actual apogee when the planned second burn is non-trivial.

Nominal ideal-navigation result for the notional vehicle in this revision: perigee **227.51 km**, apogee **304.79 km**, eccentricity **0.0058**, inclination error **0.0000 deg**, payload separated at **750.6 s**, final stage-3 propellant **11.53 kg**, RCS propellant **7.95 kg**. The target set is perigee >= 220 km, apogee within 300 +/- 80 km, and inclination within **2.0 deg** of the equatorial target plane. A 1024-case dispersed campaign reaches this set in **1009 cases (98.5%, Wilson 95% CI 97.6%-99.1%)** at about 16 cases/s on 8 threads. All 15 failures are late low-energy third-stage cases that exhaust propellant before reaching the insertion box.

## Monte Carlo

```powershell
# 1024 cases, 8 worker threads, deterministic master seed
.\gnc\build\Release\gnc_mc_demo.exe --cases 1024 --workers 8 --seed 20261225 `
  --out sim_archive\gnc\runs\mc_classical_1024

# paired perfect-sensor comparison uses the same master seed and case indices
.\gnc\build\Release\gnc_mc_demo.exe --cases 512 --workers 8 --seed 20261225 --perfect-sensors `
  --out sim_archive\gnc\runs\mc_classical_perfect_sensors_512

# spectral insertion guidance (hybrid; Ipopt/MUMPS runtime on PATH); ~230 s for 64 cases on 8 workers
.\gnc\build\Release\gnc_mc_demo.exe --cases 64 --workers 8 --seed 20261225 --guidance spectral `
  --out sim_archive\gnc\runs\mc_spectral_insertion_64

# analyze with the repository Python environment
.\.venv\Scripts\python.exe -m gnc.tools.analyze_mc --run-dir sim_archive\gnc\runs\mc_classical_1024

# paired comparison of two campaigns over shared case indices (future guidance A/B path)
.\.venv\Scripts\python.exe -m gnc.tools.compare_campaigns `
  --a sim_archive\gnc\runs\mc_classical_1024 --b sim_archive\gnc\runs\mc_classical_perfect_sensors_512 `
  --name-a full_sensors --name-b perfect_sensors --paired-cases 512
```

Each run directory contains `results.csv` (one KPI row per case), `worlds.csv` (all sampled physical parameters, keyed by case index for paired analysis), and `manifest.json` (scenario, seed, case count, worker count, wall time, Git SHA, compiler, thread count, guidance and vehicle identifiers). `analyze_mc.py` adds `summary.json`, `report.md`, `kpi_summary.png`, and `sensitivity.png`.

Determinism properties:

- World draws are generated from `(master_seed, case_index, stream=world)` and do not depend on worker count, scheduling order, or guidance identity.
- Sensor noise uses counter-based keyed normals indexed by `(seed, case, stream, sample, component)`, so the same sample index has the same noise value independent of trajectory or solve history.
- The test suite checks bitwise equality of single-case replay and equality of outcomes across worker counts.
- Reference runs do not use wall-clock deadlines to change outcomes; wall time is measured and stored.

Raw campaign data goes to `sim_archive/` (Git-ignored) via the explicit `--out` path. Portable summary reports live in `docs/`.

## Baseline vehicle (notional)

| Component | Dry kg | Propellant kg | Isp s | Thrust N | Notes |
|---|---:|---:|---:|---:|---|
| Stage 1 | 55 | 720 | 255 | 20,000 | fins while effective, RCS roll/residual, thrust to depletion |
| Stage 2 | 24 | 320 | 295 | 8,000 | fins while effective, automatic residual RCS, thrust to depletion |
| Stage 3 | 7 | 240 | 325 | 3,700 | RCS, two-burn insertion (burn 1, coast to apogee, burn 2) |
| Payload | 12 | - | - | - | the existing small spacecraft; separation removes upper stage and RCS propellant |

RCS propellant: 8 kg (Isp 220 s, 80 N m per axis, 1.4 m effective lever). Liftoff mass: 1,386 kg. Geometry, aero and distribution numbers are notional and documented in `include/simlab/gnc/vehicle.hpp` and `include/simlab/gnc/montecarlo.hpp`. The 80 N m RCS authority (raised from 24 N m) and adaptive/state-guard work removed the previous control-divergence tail.

## Current limitations

See `docs/STATUS.md` for the complete list. The most important are:

- only the equatorial, planar-target scenario is implemented;
- classical guidance is a corridor + two-burn baseline, not yet a tuned, handoff-optimised Lambert/PEG comparator; the Lambert solver is implemented and unit-tested but not yet used for terminal insertion;
- no spectral guidance implementation yet;
- aero/propulsion/actuator models are simplified (no finite tail-off, servo lag, MIB/PWM, or RCS translation disturbance);
- the spectral law currently covers stage-3 insertion only (stages 1-2 remain classical); its first 64-case hybrid campaign scored 90.6% vs 98.4% classical, with 29/87 solve failures and fallback in 14 cases. Full-ascent spectral guidance, solver robustness/warm-starting, and deterministic solver timing headroom are next;
- the classical 1024-case baseline success rate is 98.5%; all 15 failures are low-energy third-stage cases exhausting propellant, with a late-burn apogee runaway mode that needs a dedicated low-energy insertion law;
- truth integration is adaptive within each 20 ms control interval (DOPRI5 + dense output) rather than stepping freely across multiple command intervals; event transitions are still dispatched at control-tick boundaries;
- no fault-injection campaigns, resume/shards, inclined/RAAN target scenarios, or full-ascent spectral guidance yet; Ipopt/MUMPS is linked and now called by the stage-3 spectral insertion law.
