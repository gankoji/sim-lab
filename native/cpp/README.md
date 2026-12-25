# sim-lab Native C++20 Port

A zero-dependency C++20 exploration of the same numerical systems built in Python.
It exists to validate the algorithms across language/tooling stacks, compare native
performance, and keep the models/integrators independent of the Python runtime.

## Layout

```text
native/cpp/
├── CMakeLists.txt
├── include/simlab/
│   ├── linalg.hpp        # Dense matrix, LU, Householder QR, Jacobi SVD, cond(A)
│   ├── chebyshev.hpp     # Lobatto D_N, Clenshaw-Curtis, Shen basis, Gauss-Legendre
│   ├── models.hpp        # ODE model contract + Van der Pol / pendulum
│   ├── integrators.hpp   # Fixed RK4, adaptive DOPRI5, adaptive Radau IIA (2-stage)
│   └── host.hpp          # Git SHA + host/compiler metadata
├── src/                  # Implementations of the above
├── experiments/
│   ├── integrator_compare.cpp   # Track B: explicit vs. implicit integrators
│   └── spectral_bvp.cpp         # Track C Benchmark 1: Chebyshev BVP methods
└── tests/
    └── test_primitives.cpp      # CTest smoke/accuracy checks
```

## Build

Requires CMake >= 3.20 and a C++20 compiler (MSVC, GCC, or Clang). No external
libraries are fetched.

```powershell
# Windows (MSVC generator; Release binaries land in native/cpp/build/Release/)
cmake -S native/cpp -B native/cpp/build
cmake --build native/cpp/build --config Release --parallel
```

```bash
# POSIX (single-config generators can use -DCMAKE_BUILD_TYPE=Release)
cmake -S native/cpp -B native/cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/cpp/build --parallel
```

Lakehouse-style run artifacts should still resolve paths from
`os.environ["SIM_DATA_DIR"]` in Python; from the native binaries pass an explicit
`--json` path whenever results need archiving, e.g.:

```powershell
native\cpp\build\Release\simlab_integrator_compare.exe --json "$env:SIM_DATA_DIR\runs\native_cpp\integrator_compare.json"
native\cpp\build\Release\simlab_spectral_bvp.exe --json "$env:SIM_DATA_DIR\runs\native_cpp\spectral_bvp.json"
ctest --test-dir native/cpp/build -C Release --output-on-failure
```

## Experiments

### 1. `simlab_integrator_compare` — Track B integrator comparison

Runs the Van der Pol oscillator (`mu = 100`, `t in [0, 200]`) and the undamped
pendulum (`theta0 = 1.2`, `t in [0, 60]`) with:

- **RK4 (fixed step)** — classical fourth-order explicit Runge-Kutta. Default
  `--rk4-dt 0.005`; `dt = 0.01` is deliberately unstable on `mu = 100` Van der Pol
  (the report marks non-finite runs as `FAILED` instead of printing NaNs).
- **RK45 (adaptive explicit)** — Dormand-Prince 5(4) with FSAL and Shampine quartic
  dense output, matching SciPy `RK45`'s tableau/coefficients. Validated against
  SciPy: `nfev` is within ~0.3% (e.g. pendulum 1460 / 3752 / 9782 native vs.
  1460 / 3734 / 9770 in Python across `rtol = 1e-3 / 1e-5 / 1e-7`).
- **Radau2 (adaptive implicit)** — 2-stage Radau IIA (order 3, L-stable, stiffly
  accurate) with Newton iteration using the analytical Jacobian and step-doubling
  error control. It is a compact L-stable implicit solver, intentionally lower
  order than SciPy's 3-stage Radau IIA (order 5), so its RMSE is larger at equal
  tolerance while its RHS-evaluation count is far below RK45 on the stiff problem.

Each row logs wall-clock time, `nfev`, `njev`, Newton linear solves (`nlu` in
JSON), accepted/rejected steps, RMSE against a tight DOPRI5 reference, and
`Max|dE|` for the conservative pendulum. The printed header and `--json` output
include `git_sha`, host/compiler metadata, and solver tolerances.

### 2. `simlab_spectral_bvp` — Track C Benchmark 1

Ports `experiments/spectral_bvp.py` to C++ with hand-written dense linear algebra
(LU solve, Householder QR least squares, one-sided Jacobi SVD for `cond(A)`) and
a from-scratch Gauss-Legendre rule (Newton iteration on Legendre polynomials).
Chebyshev-Gauss-Lobatto differentiation, Clenshaw-Curtis weights, Chebyshev
polynomial recurrences, and the Shen Dirichlet basis follow `spectral/chebyshev.py`.

The output table agrees with the Python experiment to printed precision on both
smooth Helmholtz (exponential convergence) and discontinuous Poisson (`sign(x)`,
algebraic drop + Gibbs behavior) cases, including the `O(N^4)` vs. lower-order
conditioning of strong vs. weak forms.
