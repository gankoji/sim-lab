# Agent Instructions for `sim-lab`

When assisting in this repository, follow these conventions:

- **Execution:** Always run scripts as modules from the repo root using the repo virtual environment: `.venv\Scripts\python.exe -m experiments.<script>` on Windows (`.venv/bin/python -m experiments.<script>` on POSIX). Do not use the system Python, and do not add `sys.path` manipulation boilerplate to experiment scripts.
- **Environment:** Project dependencies are pinned in `requirements.txt` and installed in `.venv/` (Git-ignored). Recreate with `python -m venv .venv` and install via `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- **Data Storage:** Always resolve data paths from `os.environ["SIM_DATA_DIR"]` using `pathlib.Path`. Never commit raw `.h5`, `.zarr`, or large `.parquet` sweep artifacts to Git.
- **Metadata:** Every generated baseline or benchmark run must record `git_sha`, solver configuration (`solver`, `rtol`, `atol`), and a `host` block (machine identifier, CPU, GPU, Python & library versions).
- **Numerical Hygiene:**
  - Never introduce mutable state (running integrals, tick counters, cached inputs) inside ODE `rhs()` functions.
  - Handle discrete controller updates and step-input discontinuities via segmented integration / the next-event scheduler, not `if t >= next_tick` checks inside `rhs()`.
  - When debugging failed DoE runs, check in order: (1) contact stiffness/damping/geometry smoothing, (2) redundant constraints/singular Jacobians, (3) adaptive step headroom (`h_min`).
- **Benchmarking:** Always track hardware-independent metrics (RHS evals, Jacobian evals, accepted/rejected steps, energy drift) alongside wall-clock time.
 
