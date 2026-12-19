# 6-DOF Solver & Tolerance Sweep Report

**Sweep ID:** `initial_solver_sweep`  
**Script:** `python3 -m experiments.sweep_6dof --sweep-id initial_solver_sweep`  
**Baseline:** `baselines/six_dof_baseline_dt20ms.zarr` (`DOP853`, `rtol = 10⁻¹¹`, `atol = 10⁻¹³`)  
**Archive:** `$SIM_DATA_DIR/catalog.parquet` (default `./sim_archive/catalog.parquet`, 19 indexed runs)

---

## Host & Metadata

| Field | Value |
| :--- | :--- |
| **Git SHA** | `f642170-dirty` |
| **Machine** | `Jacobs-MacBook-Pro.local` (`Darwin 27.3.0`, `arm64`) |
| **CPU / GPU** | Apple M3 Pro (11 cores, integrated GPU) |
| **Python / SciPy / NumPy** | Python `3.15.2`, SciPy `1.18.1`, NumPy `2.5.5`, Zarr `3.4.2` |

---

## Scenario Summary

* **Plant:** Fully-actuated 6-DOF rigid-body space vehicle (`mass = 10 kg`, `J = diag(1.5, 2.0, 2.5) kg·m²`, constant gravity `g_I = [0, 0, −9.81] m/s²`, no aerodynamics).
* **Actuators:** Instantaneous 3-axis body force + 3-axis body torque under Zero-Order Hold (`max_force = 150 N`, `max_torque = 15 N·m`).
* **Controller:** Decoupled inertial position PD + gravity feedforward (`kp_pos = 2.0`, `kd_pos = 3.0`) and shortest-path quaternion attitude PD (`kp_att = 10.0`, `kd_att = 6.0`).
* **Maneuver:** `r₀ = [0, 0, 0] → [5, −3, 10] m` with initial velocity `[0.5, −1.0, 0] m/s`, `110°` initial attitude offset + initial tumble `ω₀ = [0.8, −0.6, 0.4] rad/s` → target `45°` yaw.
* **Timing:** `t_end = 10.0 s`, fixed control period `dt_ctrl = 0.02 s` (`50 Hz`, `500` ZOH integration segments).

---

## Results Table

All 18 sweep runs converged to the target setpoint (`passed = yes`; final position error `≈ 1.33 × 10⁻³ m`, final attitude error `≈ 0.002°`). RMSE metrics are measured across all `501` control ticks against the `DOP853` (`rtol = 10⁻¹¹`) golden baseline.

| Solver | Family | `rtol` | `atol` | Wall Time (ms) | `nfev` | `njev` | ODE Steps | RMSE Pos (m) | RMSE Att (°) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RK23` | explicit | `1e-3` | `1e-6` | 79.8 | 3,127 | 0 | 709 | `6.92e-07` | `3.97e-07` |
| `RK23` | explicit | `1e-5` | `1e-8` | 99.6 | 4,042 | 0 | 1,014 | `8.16e-07` | `6.52e-07` |
| `RK23` | explicit | `1e-7` | `1e-10` | 139.2 | 5,953 | 0 | 1,651 | `7.01e-08` | `5.94e-08` |
| `RK45` | explicit | `1e-3` | `1e-6` | 95.5 | 4,012 | 0 | 502 | `2.94e-12` | `1.72e-11` |
| `RK45` | explicit | `1e-5` | `1e-8` | 97.1 | 4,060 | 0 | 510 | `1.53e-12` | `7.82e-12` |
| `RK45` | explicit | `1e-7` | `1e-10` | 229.0 | 6,652 | 0 | 942 | `5.43e-13` | `3.73e-12` |
| `DOP853` | explicit | `1e-3` | `1e-6` | 170.6 | 7,024 | 0 | 502 | `9.49e-16` | `1.60e-14` |
| `DOP853` | explicit | `1e-5` | `1e-8` | 160.0 | 7,024 | 0 | 502 | `9.49e-16` | `1.60e-14` |
| `DOP853` | explicit | `1e-7` | `1e-10` | 155.7 | 7,024 | 0 | 502 | `9.49e-16` | `1.60e-14` |
| `Radau` | implicit | `1e-3` | `1e-6` | 330.7 | 4,542 | 500 | 506 | `6.87e-09` | `1.36e-07` |
| `Radau` | implicit | `1e-5` | `1e-8` | 392.4 | 6,733 | 500 | 819 | `3.33e-10` | `2.24e-09` |
| `Radau` | implicit | `1e-7` | `1e-10` | 417.0 | 8,125 | 508 | 1,011 | `3.27e-12` | `1.74e-11` |
| `BDF` | implicit | `1e-3` | `1e-6` | 349.9 | 4,198 | 500 | 1,599 | `8.55e-03` | `6.35e-02` |
| `BDF` | implicit | `1e-5` | `1e-8` | 477.3 | 7,196 | 500 | 3,098 | `4.56e-04` | `2.96e-03` |
| `BDF` | implicit | `1e-7` | `1e-10` | 733.7 | 12,886 | 500 | 5,934 | `1.29e-05` | `3.87e-05` |
| `LSODA` | hybrid | `1e-3` | `1e-6` | 63.1 | 2,296 | 0 | 890 | `6.97e-03` | `4.90e-02` |
| `LSODA` | hybrid | `1e-5` | `1e-8` | 100.3 | 4,336 | 0 | 1,833 | `1.60e-04` | `7.63e-04` |
| `LSODA` | hybrid | `1e-7` | `1e-10` | 154.6 | 7,243 | 0 | 3,237 | `1.59e-06` | `8.02e-06` |

---

## Key Takeaways

1. **Single-step explicit RK solvers (`RK45`, `DOP853`) are the clear winners for smooth, segmented ZOH dynamics.**
   * Because the plant is non-stiff and each control segment is only `20 ms`, `RK45` (`rtol = 10⁻³`) crosses almost every segment in a single step (`502` steps across `500` ticks) in `95.5 ms` with `2.94 × 10⁻¹² m` position RMSE and `1.72 × 10⁻¹¹°` attitude RMSE.
   * `DOP853` spans every segment in 1 step at all three tolerances (`502` steps, `7,024` RHS evals), matching the golden baseline to floating-point precision (`9.49 × 10⁻¹⁶ m`, `1.60 × 10⁻¹⁴°`).

2. **Multistep methods (`BDF`, `LSODA`) pay a heavy restart penalty across ZOH boundaries.**
   * Segmented integration restarts `solve_ivp` at every discrete control update so step discontinuities stay out of the ODE solver. Multistep methods lose their history on every restart and must ramp up from order 1 on every `20 ms` tick—requiring 3×–12× more steps while producing 6–9 orders of magnitude larger error than `RK45`.

3. **Implicit solvers (`Radau`, `BDF`) incur a Jacobian evaluation per control tick.**
   * Both record `njev ≥ 500` (at least one finite-difference Jacobian factorization per ZOH segment), making them 3×–7× slower in wall-clock time here. Implicit methods only pay off once stiff dynamics (e.g., fast actuator loops, high-stiffness contact, or flexible modes) enter the continuous plant.

4. **Numerical-hygiene lesson caught during the sweep:**
   * Computing small geodesic attitude errors with `2 · arccos(q_w)` hit a `~2 × 10⁻⁷°` floating-point floor near `q_w ≈ 1`. Switching `quat_angle_error` in `models/quaternions.py` to `2 · arctan2(‖q_vec‖, q_w)` restored full double-precision accuracy (`1.60 × 10⁻¹⁴°`).

---

## Practical Default Going Forward

* **Interactive exploration & sweeps:** `RK45` (`rtol = 10⁻⁵`, `atol = 10⁻⁸`) — fast (`< 100 ms`), ~1 step/tick, `10⁻¹² m` accuracy.
* **Golden baselines:** `DOP853` (`rtol = 10⁻¹¹`, `atol = 10⁻¹³`).
