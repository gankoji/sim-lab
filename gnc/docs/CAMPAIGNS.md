# Baseline GNC Campaign Results (2026-12-25, hardened build)

These are campaigns from the C++20 implementation after the adaptive-integration and numerical-hardening pass. Raw artifacts (CSV, JSON, plots) live under the Git-ignored `sim_archive/gnc/runs/` directory; the summaries below are portable.

**These are not guidance-method comparison results.** Only the classical staged baseline exists. The spectral law is a Phase 3 item and fails explicitly if requested.

## Reference nominal flight

Ideal navigation, nominal vehicle/world, `gnc_ascent_demo.exe`:

- Target set: perigee >= 220 km, apogee within 300 +/- 80 km, inclination within 2 deg of the equatorial plane, equatorial launch.
- Perigee: **227.51 km**; apogee: **304.79 km**; eccentricity **0.0058**; inclination error **0.0000 deg**.
- Events: stage 1 depletion 90.0 s, stage 2 ignition 90.9 s, stage 2 depletion 206.6 s, stage 3 ignition 207.5 s, stage 3 cutoff 750.0 s, payload separation 750.6 s, orbit evaluation 760.6 s.
- Propellant remaining at cutoff: stage 3 **11.53 kg**, RCS **7.95 kg**.
- Max dynamic pressure **18.2 kPa**; max q-alpha **1.39 kPa rad**; max axial load **9.80 g**; max thrust-axis error **12.2 deg**.
- Adaptive integration: **38,110 accepted / 61 rejected steps**, 267,055 RHS evaluations including truth-plant evaluations used to synthesize IMU specific force. No navigation filter resets.

## Campaign A: full sensors, 1024 worlds

- Command: `gnc_mc_demo.exe --cases 1024 --workers 8 --seed 20261225 --out sim_archive\gnc\runs\mc_classical_1024`
- Wall time: **62.3 s** on 8 worker threads (host reports 24 logical CPUs), **16.4 cases/s**.
- Manifest: `simlab_gnc_campaign_v1`, scenario `equatorial_leo_220x300`, vehicle `notional_small_launcher_v1` (GLOW 1,386 kg, RCS 80 N m/axis), master seed 20261225, DOPRI5 adaptive dense-output integrator (`rtol=1e-9`, `atol=1e-10`), control 20 ms, sensor 10 ms, MSVC 19.52, C++20, Git SHA recorded with `-dirty`.

### Outcomes

| Outcome | Cases |
|---|---:|
| Mission success | **1009 / 1024 = 98.5%** (Wilson 95% CI 97.6%-99.1%) |
| Final-stage propellant exhausted before target | 15 |
| No final cutoff / crashed / non-finite / state-guard trip | 0 |

All 15 failures are low-energy third-stage cases: the third stage begins with apogee near 170 km and perigee deeply negative, spends its burn raising perigee first, and then sees apogee grow rapidly past the target once perigee becomes positive, running out of propellant before a valid insertion. They are guidance-physics edge cases, not numerical divergence. The target set now includes the plane-error tolerance, so these successes also satisfy inclination within 2 deg.

### KPI quantiles, successful cases (P05 / median / P95)

| KPI | P05 | Median | P95 |
|---|---:|---:|---:|
| Perigee altitude [km] | 223.0 | 225.9 | 228.6 |
| Apogee altitude [km] | 298.4 | 304.4 | 305.6 |
| Perigee margin [km] | 2.97 | 5.91 | 8.63 |
| Apogee margin [km] | 74.4 | 75.7 | 79.5 |
| Inclination error [deg] | 0.0159 | 0.111 | 0.310 |
| Plane margin [deg] | 1.69 | 1.89 | 1.98 |
| Final stage-3 propellant at cutoff [kg] | 9.93 | 12.21 | 14.57 |
| RCS propellant remaining [kg] | 5.97 | 6.99 | 7.67 |
| Max dynamic pressure [Pa] | 16,450 | 18,110 | 20,250 |
| Max q-alpha [Pa rad] | 673 | 1,413 | 2,268 |
| Max axial load [g] | 9.23 | 9.90 | 10.63 |
| Max navigation position error [m] | 1.08 | 1.97 | 3.38 |
| Max navigation velocity error [m/s] | 0.129 | 0.178 | 0.270 |
| Max navigation attitude error [deg] | 0.41 | 0.88 | 1.86 |
| Final cutoff time [s] | 584 | 751 | 1,357 |

Across all 1024 cases (including failures), extrema are: navigation position 5.29 m, velocity 1.09 m/s, attitude 3.37 deg, inclination error 0.483 deg, max axial load 16.09 g. No case trips the non-finite/state-blow-up guard and none invokes a navigation filter reset. Median adaptive work is 37,815 accepted and 69 rejected steps per case; the maximum rejection count is 98. Maximum cutoff/evaluation time is about 2,800 s.

### Sensitivity screen

With only 15 failures, binary-success correlations are not informative and should not be interpreted. The analyzer reports weak correlations (|r| <= 0.11): drag multiplier +0.10, mass scale -0.08, density multiplier +0.08, centre-of-pressure shift -0.06, stage-3 thrust +0.05, RCS torque scale -0.05. A useful sensitivity study needs a larger population or deliberately stressed catalogues.

## Campaign B: per-case perfect sensors, 512 worlds

- Command: same seed and case indices with `--perfect-sensors`, 512 cases, 8 workers: 30.2 s, 17.0 cases/s, success **502 / 512 = 98.0%** (Wilson 95% CI 96.4%-98.9%). All 10 failures are stage-3 propellant exhaustion.
- Paired with the first 512 cases of Campaign A: full-sensor success **502/512 = 98.0%**, perfect-sensor success **502/512 = 98.0%**; both succeed in 502 cases, neither in 10, with **zero discordant pairs**. Physical world parameters match exactly across the paired runs (26 shared physical columns, max difference 0.0).
- Median navigation errors: perfect sensors max position **0.213 m** / attitude **0.289 deg** vs. full sensors **2.03 m** / **0.90 deg**. All-case perfect-sensor extrema are 1.43 m position and 0.324 deg attitude (velocity errors are correspondingly smaller; see the run's `report.md`).
- With the plane-aware cutoff margin and RCS authority fix, the earlier paired timing-luck inversion disappeared: both sensor modes land on the same success/failure classification in all 512 paired worlds. This still does not prove sensor error has no effect on individual insertion states, only that it no longer flips the success classification on this population.

## Campaign C (preliminary): spectral insertion guidance, 64 worlds

- Command: `gnc_mc_demo.exe --cases 64 --workers 8 --seed 20261225 --guidance spectral --out sim_archive\gnc\runs\mc_spectral_insertion_64`
- This is a **hybrid** law: the common classical corridor guides stages 1-2; stage 3 uses the new three-phase Chebyshev collocation OCP solved online with Ipopt/MUMPS (burn 1, coast, burn 2 targeting a 260 km circular orbit in the target plane).
- Wall time: 229.8 s on 8 workers (0.28 cases/s); Ipopt solves dominate runtime.
- Success: **58/64 = 90.6%** (Wilson 95% CI 81.0%-95.6%), vs **63/64 = 98.4%** for the common classical law on the same 64 worlds. Paired difference -7.8 pp (case-bootstrap 95% CI -15.6 to -1.6 pp); discordant: both 58, classical-only 5, spectral-only 0, neither 1.
- All 6 spectral failures were stage-3 propellant exhaustion. Solver diagnostics: **87 attempts, 58 successes, 29 failures**. **50 cases had no classical fallback ticks**; 14 cases used the classical fallback at least part of the time (so some of the 58 "successes" are hybrid fallback successes, not pure spectral successes).
- Median final stage-3 propellant across paired cases: 13.01 kg (spectral) vs 12.27 kg (classical); median apogee 261.8 km vs 304.6 km. The spectral terminal target is more circular/lower-apogee and can save propellant when it converges, but this population is too small and the fallback rate too high to claim a robust performance advantage.
- Solver timing under concurrency: median cumulative solve time per case 21.9 s and largest single solve 33.7 s with 8 workers; a nominal single-flight solve is ~0.75 s. Reducing solver iterations/warm-starting and controlling nested MKL/OpenMP threading is a priority for larger spectral campaigns.
- This is the first genuine paired guidance comparison, but it is **not yet a fair final comparator**: stages 1-2 are shared/classical, fallback contaminates success, the classical law is not handoff-tuned, and no tuning/evaluation split is in place.

Raw artifacts: `sim_archive/gnc/runs/mc_spectral_insertion_64` (including `comparison.md`, `comparison.json` against the classical 1024-case campaign restricted to the first 64 paired worlds).

## Stress campaigns: verifying the state guard is not hiding divergence

The uncertainty catalogue was scaled uniformly by a stress factor (all dispersion/noise sigmas multiplied, means unchanged) to check whether the state guard was merely terminating cases that would otherwise diverge numerically.

| Campaign | Cases | Success | Failures | State-guard trips / non-finite | Filter resets |
|---|---:|---:|---|---:|---:|
| Baseline (1x) | 1024 | 1009 (98.5%) | 15 propellant exhaustion | 0 | 0 |
| 2x uncertainty stress | 512 | 404 (78.9%) | 107 propellant exhaustion, 1 no cutoff | 0 | 0 |
| 3x uncertainty stress | 256 | 129 (50.4%) | 118 propellant exhaustion, 7 ground impact, 2 no cutoff | 0 | 0 |

At 2x dispersion, failures are physical margin exhaustion; max navigation errors are 6.1 m / 2.89 m/s / 8.0 deg, and load peaks (q-alpha up to 5.65 kPa rad, axial load up to 18.5 g) remain finite. At 3x, combined extreme aero/thrust/wind/sensor tails genuinely exceed control authority in some worlds, producing re-entry or propellant exhaustion with finite states, not non-finite blow-up. Across all three campaigns there are no state-guard terminations and no filter resets, so the baseline robustness is not an artifact of post-hoc termination. Raw stress artifacts are in `sim_archive/gnc/runs/mc_classical_stress2_512` and `mc_classical_stress3_256`.

## Reproducing and extending

```powershell
# one-time Ipopt/MUMPS environment (outside the repository)
.\gnc\tools\setup_ipopt.ps1
$ipoptRoot = "$env:LOCALAPPDATA\simlab-deps\ipopt\env"

cmake -S gnc -B gnc/build -G "Visual Studio 18 2026" -A x64 -DIPOPT_ROOT="$ipoptRoot"
cmake --build gnc/build --config Release --parallel
ctest --test-dir gnc/build -C Release --output-on-failure
.\gnc\build\Release\gnc_tests.exe
.\gnc\build\Release\gnc_mc_demo.exe --cases 1024 --workers 8 --seed 20261225 --out sim_archive\gnc\runs\mc_classical_1024
.\.venv\Scripts\python.exe -m gnc.tools.analyze_mc --run-dir sim_archive\gnc\runs\mc_classical_1024

# paired comparison of two campaign directories (future guidance A/B path)
.\.venv\Scripts\python.exe -m gnc.tools.compare_campaigns `
  --a sim_archive\gnc\runs\mc_classical_1024 --b sim_archive\gnc\runs\mc_classical_perfect_sensors_512 `
  --name-a full_sensors --name-b perfect_sensors --paired-cases 512
```

The first configure downloads Eigen 3.4.0 once through FetchContent. Worker-count determinism and bitwise single-case replay are covered by the unit tests; world/sensor streams are keyed by case index and sample index rather than scheduling order.

## What these campaigns do and do not establish

They establish that the full truth -> adaptive dense-output sensors -> Eigen ESKF -> guidance -> autopilot/allocation -> propulsion/aero -> events -> orbit-scoring pipeline runs end to end, is reproducible per case, and is now numerically robust on this population: no non-finite states, no state-guard trips, no filter resets, and no target-box misses. The 15 remaining failures are a specific low-energy insertion edge case.

They do not establish guidance-method superiority, a properly tuned classical comparator, or flight reliability. The spectral law currently covers the stage-3 insertion phases only (stages 1-2 remain classical) and its 64-case hybrid campaign has a 90.6% success rate with a 33% per-solve failure rate (29/87) and 14/64 cases using fallback. Next steps: extend the multi-phase spectral OCP to stages 1-3 (full remaining ascent), improve convergence/warm-starting and deterministic timing, add a low-energy insertion branch, implement finite-burn Lambert/PEG targeting for the classical comparator, and run a properly sized, paired, tuning-separated comparison without fallback contamination.
