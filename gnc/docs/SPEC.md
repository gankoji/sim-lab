# Three-Stage Launch Vehicle GNC and Monte Carlo Comparison

**System specification — draft v0.1 (2026-12-25)**

This document fixes the system boundary, execution model, modeling contracts, comparison rules, and delivery gates. It is a system-level specification; vehicle numbers, coefficients, gains, limits, and distribution parameters live in versioned configuration/catalogue data, not in code.

## 1. Purpose and scope

Build a three-stage launch vehicle simulation with a complete guidance, navigation, and control loop, and use it to compare guidance methods across a shared population of uncertain flight worlds.

The mission begins with either a launch from a specified site or an arbitrary initial vehicle state, and ends after orbital-insertion cutoff, engine tail-off, orbit verification, and payload separation. The payload is the existing 12 kg spacecraft; its attitude control after separation is outside scope.

The guidance comparison is:

- **Classical:** one classical guidance method per stage, with design-time-optimized handoff conditions.
- **Spectral:** multi-phase pseudospectral optimal-control guidance, solved offline for the reference trajectory and re-solved in flight at defined guidance opportunities.

The comparison is not "open-loop optimal trajectory versus autonomous guidance." Both methods are closed loop, receive the same information at the same times, and command the same autopilot.

## 2. Fixed decisions

| Area | Decision |
|---|---|
| Implementation | **C++20** for truth simulation, onboard GNC, event scheduling, uncertainty sampling, and Monte Carlo execution. CMake + CTest. New targets live alongside `native/cpp` without changing its existing benchmark targets. |
| Dependencies | Eigen3 for fixed-size linear algebra. Ipopt (with a pinned linear solver) is the default sparse NLP backend for spectral guidance and is required in the solver-enabled build. The simulator and classical guidance must build and run without Ipopt. Analysis and reporting remain Python, using the existing scientific stack. |
| Truth fidelity | Rigid-body 6-DOF, rigid component mass properties, rotating Earth, two-body gravity plus J2, US Standard Atmosphere 1976, component-build-up aerodynamics with tabulated coefficients and fins, mean wind plus precomputed turbulence/gusts. |
| Vehicle control | Stages 1 and 2 use fins while they have control authority and automatically hand over to RCS when they do not. Stage 3 uses RCS. No gimbaled engines in the baseline. |
| Navigation | IMU + GNSS + star tracker, with an error-state Kalman filter. GNSS outage is a fault/stress case. Star tracker is unavailable in the atmosphere. |
| Starting conditions | Both launch-site launches (geodetic site, epoch, azimuth) and direct ECI-state starts with a selected stage and propellant load. |
| Mission boundary | Orbit insertion after cutoff and tail-off, then payload separation. No post-separation payload operations. |
| Execution scale | CPU thread pool across independent cases first. GPU batching is deferred. |
| Reference reproducibility | Outcomes depend on deterministic seeds and deterministic solver budgets, never on worker count or wall-clock time. Wall time is measured and reported, not used to decide fallback in reference runs. |
| Model validity | Coefficients and distributions are notional until a source is recorded. Results are comparative and conditional on the catalogued models. |

## 3. System architecture

Four separately testable layers exist.

1. **Truth plant:** environment, vehicle, propulsion, aerodynamics, actuators, separation, and sensors' physical outputs. Driven only by applied commands and sampled world parameters.
2. **Onboard GNC:** navigation filter, mass bookkeeping, guidance law, autopilot, control allocation, and actuator modulation. Its only inputs are measurements, onboard model data, flight phase, target set, and its own prior commands/state.
3. **Flight runtime:** fixed clocks, guidance opportunities, event queue, zero-order-hold commands, discrete events, and data recording. Shared by every guidance law.
4. **Experiment runtime:** scenario and uncertainty catalogues, deterministic sampling, worker pool, checkpoints, compact result shards, and statistical analysis.

Information boundary is a structural requirement, not a convention:

- Onboard code is a separate library/namespace and cannot include truth-model headers.
- `WorldParameters`, true stage masses, true engine parameters, true aero perturbations, and true state are never members of guidance inputs.
- Nominal onboard models may differ from the catalogue's central values. Guidance also does not receive the sampled actual wind/turbulence, only the published forecast.
- Tests must fail if truth data is passed across the boundary.

## 4. Execution and numerical contracts

- The C++ core uses a stateless right-hand side `f(t, x, u, p)` and no mutable state inside dynamics.
- Integration is segmented at state/plant discontinuities and applied-command changes: ignition, cutoff, staging, jettison, fin/RCS transitions that alter dynamics, RCS pulse edges, and autopilot updates. Sensor clocks and navigation updates that do not alter applied commands do not split truth integration; sensors sample truth through the integrator's dense output.
- Adaptive explicit Runge-Kutta with dense output is the baseline truth integrator. Tolerances are scenario data. A tighter-tolerance/high-order reference mode verifies ordinary campaign runs. Fixed-step or implicit methods remain swappable for verification.
- Events are detected outside RHS evaluation. Root events (for example propellant exhaustion) are located to a declared time tolerance; scheduled events occur at their exact logical time. Simultaneous events execute in a fixed order.
- Autopilot and telemetry commands are held constant between ticks. Actuator response (servo lag, engine spool/tail-off, valve lag, pulse edges) remains continuous or event-driven inside the truth model.
- Staging, jettison, and separation are discrete plant-configuration changes, optionally with a modeled state jump (separation impulse and tip-off). The post-jettison mass properties exclude the spent component.
- Fast-math is off for reference builds. Reference outcomes are bitwise repeatable for a fixed executable and host configuration; cross-platform repeatability is required to stated numerical tolerances, with seeds and manifests preserved.

## 5. Truth model

### 5.1 Frames, time, and environment

- Inertial frame: Earth-centred, z along the spin axis, mean-equator axes. Earth-fixed frame rotates by a scenario-provided initial rotation angle plus constant Earth rate times mission elapsed time. Calendar/EOP, precession, nutation, polar motion, and tidal variations are excluded.
- Launch sites use WGS-84 geodetic latitude, longitude, and altitude mapped to Earth-fixed position and inertial velocity through Earth rotation.
- Gravity is Earth point mass plus J2 as a function of inertial position. Gravity-model selection is explicit in metadata.
- Atmosphere co-rotates with Earth. Air-relative velocity includes Earth rotation and wind. Density, temperature, and pressure follow US Standard Atmosphere 1976 to its upper validity range; above it the configured negligible-density tail applies.
- Mean wind is a scenario forecast profile. Turbulence and discrete gusts are represented as continuous deterministic functions of time for each world (for example precomputed filtered random profiles or random Fourier modes). No stochastic filter state is advanced inside the dynamics RHS.

### 5.2 Vehicle and staging

- A vehicle is an ordered stack of components: stages, payload, and optional jettisonable elements. Each has mass, dry/inert propellant, centre of mass, inertia, geometry, and attachment/separation data.
- Total mass, CG, and inertia are derived from component states about the instantaneous total CG using parallel-axis transfers. Propellant depletion and jettison change them. Thrust offset, aero-centre offset, and fin locations are measured relative to the instantaneous CG.
- Baseline staging is cold staging: cutoff, separation, short coast, next-stage ignition. Separation impulse and tip-off are sampled world parameters. A stage depleted before commanded cutoff hands over at the resulting off-nominal state.
- Active-stage main thrust lies along the stage thrust axis with sampled fixed misalignment and a configurable throttling envelope. Finite start, throttle slew, shutdown, and residual tail-off impulse are modeled. Actual mass flow follows actual thrust and sampled Isp/efficiency, subject to available propellant.
- Stage 3 carries separate RCS propellant. RCS consumption changes vehicle mass, CG, and inertia. Remaining RCS propellant is a mission reserve.

### 5.3 Aerodynamics

- Aerodynamic loads use body-axis axial and normal force coefficients, centre-of-pressure location, and fin increments. Coefficients are tables of Mach, angle of attack, sideslip, and per-fin deflection where applicable, interpolated continuously.
- Fins are individual surfaces with hinge positions/axes, deflection limits, rate limits, servo dynamics, hinge moments, and loss of effectiveness at low dynamic pressure or high local incidence. Roll, pitch, and yaw moments come from summed fin and body loads.
- Loads include thrust, axial/lateral aero force, moments, and a quasi-steady structural load proxy. Slosh, bending, plume interaction, base-flow changes, and detailed thermal response are excluded and recorded as model-form limitations.
- Aero models and their tables are versioned data with a source/status field (`notional` or validated reference).

### 5.4 Actuators

- Fins: common attitude controller requests body torque; allocation maps it to fin deflections subject to position and rate limits with lag.
- RCS: individual thrusters with position, direction, thrust, Isp, minimum impulse bit, minimum on-time, off-time, and valve lag. Allocation/modulation produces individual on/off firings as timed events. RCS force also acts on translation.
- Main engines: throttle and on/off commands pass through spool, slew, and tail-off dynamics. Engine thrust is not measured by GNC.
- Fin-to-RCS handover uses estimated available control-authority margin, with hysteresis or controlled overlap to avoid gaps. Altitude or dynamic pressure alone is not the handover criterion. Handover logic is common to all guidance laws.

## 6. Onboard GNC

### 6.1 Sensors and navigation

- **IMU:** body specific force and angular rate at the IMU clock, with sampled turn-on bias, bias random walk, white noise, scale-factor and misalignment errors, quantization, and saturation. Saturation and clipping are truth effects, not unclipped inputs to the filter.
- **GNSS:** position/velocity fixes at the GNSS clock with sampled noise/bias and scenario-specified dropouts and latency. No attitude output.
- **Star tracker:** attitude measurements at its clock with sampled noise/bias, unavailable below the configured atmospheric altitude and inside Earth/Sun exclusion regions. Occultation uses truth geometry for sensor availability; the filter receives only measurements.
- **Filter:** error-state Kalman filter with inertial position/velocity error, attitude error, gyro bias, and accelerometer bias. GNSS updates position/velocity; star tracker updates attitude. Initial alignment error is sampled and represented in the initial covariance. Filter gains/tuning are fixed in the GNC configuration and shared by all laws.
- Navigation outputs are timestamped estimates with covariance and validity. Truth state is used only to score navigation KPIs and generate measurements.
- Logged consistency diagnostics are computed against truth for evaluation only: position/velocity/attitude error, NIS, and NEES where defined.

### 6.2 Onboard models and mass bookkeeping

- GNC owns nominal stage/engine/aero tables and a published environment forecast. These are explicitly onboard model data.
- Propellant used is tracked from commanded throttle, engine on-time, and nominal mass flow, including nominal tail-off. The estimate is corrected by commanded stage cutoff/jettison events, not by true remaining mass.
- Guidance and cutoff decisions use estimated mass and nominal propulsion. Under-thrust and low-Isp worlds therefore appear as trajectory/energy deficits, not as known truth parameters.

### 6.3 Guidance interface

At a guidance opportunity, a law receives only: current time, flight phase and active stage, navigation estimate/covariance/validity, onboard vehicle/mass estimate, target set, published forecast, guidance opportunity index/deadline, and its own persistent plan/state. It returns:

- desired inertial direction of the body thrust axis and a roll reference about it,
- throttle command within the onboard envelope,
- an optional terminal cutoff predicate/plan for evaluation between opportunities,
- validity status: normal, holding a prior valid plan, or infeasible/fallback.

The common autopilot converts attitude reference and throttle into actuator commands. Guidance never commands fin or individual RCS valves directly. A cutoff request is executed by the engine/autopilot, and the achieved post-tail-off state is what gets scored.

### 6.4 Autopilot and allocation

- The autopilot tracks the commanded thrust-axis direction and roll reference, with attitude-error feedback and rate damping/feedforward. Gains may be scheduled by stage, configuration, and flight regime, but the same autopilot is used by every guidance law.
- The autopilot produces body torque and throttle requests. The allocator mixes fins and RCS according to the stage configuration and available authority, enforces limits, and feeds the RCS pulse modulator.
- Attitude references, saturation behavior, minimum pulse widths, and handover are common-mode; differences in attitude performance therefore come from guidance demands, navigation errors, world disturbances, and actuator capability, not separate inner-loop tuning.
- Loss of attitude authority, inability to track within declared limits, or RCS depletion is recorded as a control failure with the first violating time and causality chain.

### 6.5 Clocks and opportunities

Baseline rates are configuration data. The initial values are:

| Function | Baseline clock |
|---|---:|
| IMU sampling and strapdown propagation | 100 Hz |
| GNSS | 10 Hz |
| Star tracker (when available) | 10 Hz |
| Autopilot and allocation | 50 Hz |
| Guidance opportunity | 1 Hz plus all phase events (ignition, staging, handover, terminal-phase entry) |

Cutoff predicates are evaluated at every autopilot tick, so cutoff timing is not limited to the guidance clock. Guidance opportunities and their deadlines are generated by the runtime, not by a guidance law; both laws receive the same timestamps.

Each spectral solve has a deterministic budget (iteration and work-unit limits). Exceeding the budget triggers that law's fallback and is logged. Measured wall-clock solve time is recorded separately and compared with the real-time slot, but does not alter reference-run outcomes. A separate hard-wall-clock stress mode may abort a solve in real time; it is labeled non-bit-reproducible and is never mixed into reference results.

## 7. Guidance laws

### 7.1 Classical staged guidance

- **Stage 1:** gravity-turn steering with pitch kick and angle-of-attack/load-relief feedback.
- **Stage 2:** linear-tangent steering toward a handoff state, with closed-loop correction to that state.
- **Stage 3:** Lambert-based finite-burn insertion guidance (or powered-explicit guidance where it is the documented classical comparator), with periodic retargeting and a velocity-to-go cutoff condition. The current navigation estimate initializes each target update.
- Classical handoff states and tuning parameters are designed offline on design worlds using the common vehicle model. They are frozen before evaluation runs.
- Lambert targeting targets the same orbital set as the spectral law. The insertion point along the target orbit is chosen by a documented criterion, and finite-burn targeting accounts for burn time and tail-off via iteration.

### 7.2 Spectral guidance

- Transcription uses multiple pseudospectral phases (CGL or LGL with phase-local scaling; final choice recorded after convergence comparison). Phase boundaries include remaining stage burns, staging/coast intervals, and any refined segments needed for thrust switching or load-constraint arcs.
- The online guidance model is three-DOF translation with mass depletion, stage events, thrust direction/throttle controls, nominal gravity/J2 forecast, and nominal aerodynamic/wind forecast. Attitude tracking lag is represented only through declared direction-rate/attitude feasibility limits and margin; the six-DOF autopilot remains in the loop.
- Path constraints include dynamic pressure, angle-of-attack/load-relief bounds, axial/lateral load limits, propellant limits, and stage feasibility. Terminal constraints express the orbital target set with free insertion phase, generally via nonsingular orbit elements. The objective maximizes final usable propellant (equivalently minimizes ascent propellant) subject to the constraints.
- The offline six-DOF spectral solution is the nominal reference and a feasibility check on attitude and actuator demands. It is not the online guidance law and does not see dispersions.
- The online law starts from the offline nominal plan and re-solves at guidance opportunities after shifting/warm-starting from the current navigation estimate and onboard mass. A solve is accepted only if it converges and passes residual, constraint, and independent propagation checks.
- If a solve is rejected, over budget, or infeasible, the law keeps the prior plan shifted forward and tracks it until the next opportunity, logging fallback and retrying. A terminal plan evaluated infeasibly is never silently relaxed into a load-limit violation. Persistent inability to recover is a guidance failure and a mission failure unless the last valid plan still meets the insertion box.
- All spectral solves report iterations, RHS/constraint evaluations, NLP status, constraint violation before/after propagation, warm-start source, and deterministic work used.

### 7.3 Fair-comparison protocol

- Scenario, world sample (including all physical and sensor parameters), target set, sensor measurements model, navigation, autopilot, allocation, clocks, and opportunity schedule are identical across laws. Random streams are keyed independently of guidance law.
- Tuning worlds and evaluation worlds are disjoint. Classical handoff design and spectral weighting/mesh/budget choices use only the tuning set. No tuning on evaluation seeds is allowed.
- The classical and spectral laws may use different internal models and algorithms; both are restricted to onboard data and measurements available at the opportunity.
- Computation is a reported performance dimension. The deterministic solver budget is fixed before comparison and is the same for every spectral run.

## 8. Missions, scenarios, and target sets

- **Pad start:** site geodetic coordinates, launch epoch rotation angle, azimuth/pitch initial guidance state, vehicle configuration, and wind forecast. Launch epoch and azimuth are chosen so the target plane is reachable without a dogleg in the baseline scenarios.
- **State start:** inertial position/velocity, attitude/rates, active stage index and component propellant loads, and remaining mission phases. It is used for upper-stage-start studies and verification.
- **Target set:** bounds on insertion orbit expressed internally with nonsingular elements (semi-major axis or energy, eccentricity-vector components, inclination/plane terms, RAAN where non-singular). Insertion phase/argument of latitude is free. Perigee/apogee altitude bounds may be specified and are evaluated from the same state. Scoring uses inertial position/velocity after cutoff and tail-off, propagated as configured to the evaluation epoch.
- Initial scenario family: (1) equatorial verification case, (2) mid-inclination LEO from a mid-latitude site, (3) polar/sun-synchronous LEO from a high-latitude site. Exact sites, targets, tolerances, and insertion evaluation times are data fixed in Phase 0.
- Insertion is scored on the truth state. Navigation estimates do not affect the pass/fail orbit check.

## 9. Uncertainty and faults

- A versioned uncertainty catalogue defines each uncertain quantity: identifier, unit, owning model, nominal and distribution (including truncation/positivity), correlations, sampling clock, and source/status.
- Mission-fixed quantities (masses, inertias, CG offsets, thrust/Isp, aero multipliers and centre-of-pressure shift, fin/RCS parameters, sensor biases/scale/misalignment, initial-state errors, separation impulse/tip-off, atmospheric multipliers) are sampled once per world and held for the flight.
- Dynamic quantities (bias random walks, measurement noise, turbulence/timed disturbances) are deterministic time functions or per-sample draws from keyed streams. True parameters remain fixed; GNC never receives a refreshed truth value.
- Correlations are declared explicitly (for example common mode on aero multipliers or mass properties); independent marginal draws are not assumed where correlation exists. Truncation and physical limits are enforced at sampling.
- Faults are a separate catalogue from continuous uncertainty: GNSS outage/latency, stuck or biased sensor, star-tracker occultation/dropout, fin/RCS stuck or failed, engine underperformance beyond the continuous envelope, and valve/pulse faults, each with occurrence rule and effect. Fault-injection campaigns are reported separately from the continuous-distribution baseline.
- The Monte Carlo result is conditional on the catalog and model forms. Model-form error is documented as a limitation and is not converted into a fabricated probability distribution.

## 10. Monte Carlo runner and data products

- **Determinism:** every random draw is derived from a campaign master seed and a key containing scenario identity, case index, stream identity, and sample index. Guidance identity is not in the key. Draws never depend on thread count, execution order, solve success, or wall time. The RNG algorithm and normal/uniform transforms are fixed and covered by known-answer tests.
- **Paired worlds:** a case is a (scenario, world seed) instance. Every guidance law compared in a campaign runs the same case with the same physical parameters and identically keyed measurement streams. Sampling designs (pseudorandom, stratified/LHS, randomized QMC) retain this pairing and are declared in the manifest.
- **Sampling plan:** pilot runs estimate per-case cost and KPI dispersion. Campaign sample counts are chosen from the required confidence/tail resolution in the analysis plan, not fixed in advance. Resampling/sequential extension adds new indices; it does not reuse or alter earlier worlds.
- **Worker model:** thread pool over independent cases, with one owned world/GNC/output context per case. Solver internal threading (including Ipopt linear-solver threads) is pinned to one for reference runs so that parallel cases provide the parallelism without oversubscription or nondeterministic reductions.
- **Failure containment:** a case returning NaN, exceeding a deterministic event/work cap, or failing integration is recorded with first-failure time and category; it does not terminate the batch. Wall-clock kill timeouts are allowed only in exploratory mode and are flagged.
- **Outputs:** (1) immutable campaign manifest with scenario, catalogue, vehicle, guidance, solver, and build hashes; master seed and sampling plan; git SHA plus dirty-source hash, compiler/flags, dependency versions, CPU/host, and RNG identity; (2) one compact row per (case, guidance law) with all KPIs, event times, flags, work counters, and failure category; (3) the sampled world-parameter table for paired analysis; (4) trajectories only for a declared retention policy (for example first K cases, selected seeds, and capped failure traces), stored compressed.
- **Sharding and resume:** workers write completed shards and a completion marker; a campaign resumes by skipping completed case indices. Merged tables are produced without changing rows. C++ writes self-describing columnar or delimited shards; Python tooling converts/aggregates to Parquet for analysis and dashboards. Raw trajectories and large tables are never committed.
- **Analysis:** performed outside the C++ runner. Reports paired differences, empirical CDFs/quantiles with confidence intervals, success probabilities with binomial/bootstrap intervals, worst-case margins, failure-cause frequencies, and sensitivity/variance attribution. If failure probability is very small, that is stated rather than extrapolated from too few samples.

## 11. KPIs and mission success

All KPIs are computed from truth unless explicitly an onboard quantity; both are kept where useful.

- **Insertion:** errors in semi-major axis/perigee and apogee radius, eccentricity-vector magnitude/direction, inclination and plane/RAAN terms; target-set pass/fail after tail-off. Classical element errors are also reported for familiarity.
- **Reserves:** remaining final-stage propellant against requirement, RCS propellant remaining against requirement, stage depletion/cutoff shortfalls at handover. Lower-stage leftover propellant is reported but is not an orbital reserve after jettison.
- **Loads and environment:** maximum dynamic pressure, angle of attack/product of dynamic pressure and angle of attack, axial and lateral load factor, peak fin hinge moment, and exceedance magnitudes/durations versus limits.
- **Control:** attitude error during powered flight, fin/RCS saturation and duty fractions, handover transient, RCS translation disturbance, cutoff/tail-off timing error, and loss-of-authority events.
- **Navigation:** position/velocity/attitude estimation error at phase boundaries and peaks, GNSS outage intervals and time since aiding, NIS/NEES consistency, filter reset/divergence flags.
- **Guidance execution:** outer-loop command errors, cutoff performance, number of opportunities and solves, solve work and wall-time percentiles versus slot, nonconvergence/rejection rate, fallback count/duration, and final-plan constraint margins.
- **Mission success:** conjunction of insertion-box satisfaction, no load-limit exceedance, attitude/control within declared limits, and propellant reserves met, through payload separation. Each component is also reported as a signed normalized margin so a single pass/fail does not hide the failure mechanism. First violating time and cause are recorded.

## 12. Verification requirements

| Subsystem | Required evidence before its phase gate |
|---|---|
| Truth plant | Vacuum conservation of energy/angular momentum with aero/thrust off; symmetry and stage-bookkeeping tests; aero interpolation smoothness and finite-load checks; event timing and jettison mass/CG/inertia checks; solution convergence under tighter integration tolerance and a second integrator; RHS purity checks. |
| Sensors/navigation | Known-answer measurement statistics; deterministic per-device streams; frame/unit tests; ESKF NEES/NIS coverage on representative linear/Gaussian and full-flight cases; truth-boundary compilation/tests; outage behavior. |
| Control/allocation | Envelope stability/tracking checks; fin saturation and servo limits; RCS pulse timing, MIB/minimum-on compliance; authority-margin handover with no gap or chatter; loss-of-authority detection. |
| Guidance | Lambert targeting against independently propagated two-body/J2 trajectories, including finite-burn correction; cutoff achieved in nominal closed loop; spectral convergence with node/phase refinement, independent feasibility propagation, constraint satisfaction, and documented solver-budget behavior; fallback tests. |
| Monte Carlo runtime | Identical case results across worker counts and resumed runs; paired-world identity across guidance laws; seed-sensitivity/known-answer RNG tests; sampling/correlation recovery tests; synthetic confidence-interval coverage; manifest and shard integrity. |
| Analysis | KPI definitions unit-tested against representative trajectories; paired statistics validated on synthetic populations; tail-probability reporting uses only supported sample counts and intervals. |

## 13. Delivery phases and gates

| Phase | Deliverable | Gate |
|---|---|---|
| **0. Specification and baseline data** | This specification accepted; Phase 0 vehicle/mission sizing package; scenario and target-set definitions; versioned vehicle, atmosphere/aero, and uncertainty catalogue skeletons; KPI formulas; build/dependency decision record (including Ipopt integration). | Notional vehicle closes a nominal three-stage insertion with reserves; all configurable quantities have an owner, unit, and source/status field; target and success definitions are unambiguous. |
| **1. C++ walking skeleton** | Multi-stage 6-DOF plant, rotating Earth, basic atmosphere/aero, events, ideal navigation/control, classical guidance, one pad scenario and one state-start check. | One deterministic three-stage flight inserts into the equatorial verification orbit; conservation and mass-property tests pass. |
| **2. Closed-loop GNC** | Full environment/aero/actuators, sensors and ESKF, mass bookkeeping, autopilot/allocation/handover, multi-rate runtime, two additional scenario families. | Sensor-in-the-loop flights complete across the nominal envelope; filter consistency and truth-boundary gates pass; handover is gap-free; baseline clocks and budgets are benchmarked. |
| **3. Guidance comparison readiness** | Tuned classical staged guidance; multi-phase spectral transcription, Ipopt solve path, offline reference, online replanning with fallback, deterministic budgets. | Both laws pass nominal and dispersed smoke cases; Lambert and spectral verification gates pass; tuning/evaluation seed split and fair-opportunity checks are in place. |
| **4. Monte Carlo runtime** | Deterministic sampler, paired-world runner, worker pool, resumable shards, manifests, KPI rows, retention policy, analysis checks. (Thin version starts after Phase 1 so it can support tuning.) | Runtime verification and synthetic statistical tests pass; pilot benchmarks establish per-case work and campaign sizing. |
| **5. Comparative campaigns** | Tuning-set calibration; held-out nominal, guidance-only, full-GNC, full-catalogue, and fault-injection campaigns; sensitivity and failure-cause analysis; report/dashboard inputs. | Pre-registered comparisons are answered with intervals and tail/margin evidence; results replay from manifest and seeds; limitations and model-form caveats are reported alongside conclusions. |

## 14. Deferred and out of scope

- Slosh, flexible-body bending, detailed plume/shock/base-flow aerodynamics, thermal protection sizing, and structural finite-element loads.
- Higher-order gravity, third-body effects, relativity, precession/nutation/EOP, and long-term orbit propagation; J2-level fidelity only for ascent and insertion scoring.
- Gimbaled/TVC engines, air-breathing stages, reusable recovery, launch-abort/rescue, and range safety.
- Optical-only ascent navigation, terrain/landmark navigation, and GNSS-denied navigation beyond outage stress cases.
- Payload attitude control and operations after separation.
- Online six-DOF spectral guidance in the inner loop, real-time flight certification, GPU kernels, and replacement of the Python analysis stack.
- Any claim that comparison results validate real vehicle reliability; the study validates the method and quantifies behaviour within the stated models and catalogue.

## 15. Configuration fixed before implementation proceeds

The following are intentionally data, but must be frozen in Phase 0: vehicle mass/thrust/propellant/inertia baseline and stage geometry; site coordinates and scenarios; target element tolerances and evaluation epoch; structural/aero/attitude limits; fin and RCS actuator parameters; sensor error magnitudes; initial uncertainty catalogue distributions/correlations; autopilot gains and clocks; spectral mesh degrees, solver budgets, and phase-boundary strategy after the Phase 3 convergence study.

Changes to these after evaluation campaigns begin create a new catalogue/scenario version and a new campaign; they are never edited in place.
