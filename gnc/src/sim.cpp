#include "simlab/gnc/sim.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "simlab/gnc/adaptive.hpp"
#include "simlab/gnc/rng.hpp"
#include "simlab/gnc/spectral_guidance.hpp"

namespace simlab::gnc {

namespace {

Vec3 gravity(Vec3 r) {
    const double rn = norm(r);
    if (rn < 1.0) return {};
    Vec3 g = r * (-kMuEarth / (rn * rn * rn));
    if (rn > 0.5 * kReEarth) {
        const double k = -1.5 * kJ2 * kMuEarth * kReEarth * kReEarth / std::pow(rn, 5);
        const double z2r2 = (r.z * r.z) / (rn * rn);
        g += Vec3{r.x * k * (1.0 - 5.0 * z2r2), r.y * k * (1.0 - 5.0 * z2r2), r.z * k * (3.0 - 5.0 * z2r2)};
    }
    return g;
}

double quat_angle(const Quat& a_in, const Quat& b_in) {
    Quat a = normalized(a_in), b = normalized(b_in);
    const double d = std::clamp(std::abs(a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z), 0.0, 1.0);
    return 2.0 * std::acos(d);
}

Vec3 attitude_error_body(const Quat& q_est, Vec3 desired_body_x_inertial) {
    const Vec3 b_x = rotate(q_est, Vec3{1.0, 0.0, 0.0});
    const Vec3 d = normalized(desired_body_x_inertial);
    Vec3 axis_w = cross(b_x, d);
    const double s = norm(axis_w);
    const double c = std::clamp(dot(b_x, d), -1.0, 1.0);
    const double angle = std::atan2(s, c);
    if (angle < 1e-12) return {0.0, 0.0, 0.0};
    // Near-antiparallel references are dominated by noise in the cross product and
    // otherwise flip the commanded rotation axis each tick. Use a fixed body-yaw
    // recovery rotation (~180 deg) instead; the residual error is corrected on the
    // next control tick.
    if (c < -0.984807753012208) return {0.0, 0.0, kPi};
    const Vec3 axis_b = rotate_inv(q_est, axis_w / s);
    return axis_b * angle;
}

bool finite_truth(const TruthState& s) {
    return std::isfinite(s.r.x) && std::isfinite(s.r.y) && std::isfinite(s.r.z) &&
           std::isfinite(s.v.x) && std::isfinite(s.v.y) && std::isfinite(s.v.z) &&
           std::isfinite(s.q.w) && std::isfinite(s.q.x) && std::isfinite(s.q.y) && std::isfinite(s.q.z) &&
           std::isfinite(s.omega.x) && std::isfinite(s.omega.y) && std::isfinite(s.omega.z) &&
           std::isfinite(s.active_prop) && std::isfinite(s.rcs_prop);
}

NavState nav_from_truth(double t, const TruthState& s) {
    NavState n;
    n.t = t; n.r = s.r; n.v = s.v; n.q = s.q; n.omega = s.omega; n.valid = true;
    return n;
}

}  // namespace

SimResult simulate(const Scenario& scenario, const VehicleSpec& vehicle, const WorldParams& world,
                   std::uint64_t master_seed, std::uint64_t case_index, GuidanceLaw law) {
    SimResult result;
    result.scenario_id = scenario.id;
    result.guidance = law == GuidanceLaw::Classical ? "classical" : "spectral";
    result.target_perigee_alt = scenario.guidance.target_perigee_alt;
    result.target_apogee_alt = scenario.guidance.target_apogee_alt;
    result.target_inclination_deg = scenario.guidance.target_inclination * 180.0 / kPi;
    result.inclination_tolerance_deg = scenario.guidance.inclination_tolerance * 180.0 / kPi;
#ifndef GNC_HAS_IPOPT
    if (law != GuidanceLaw::Classical) {
        result.failure_reason = "spectral_requires_ipopt";
        return result;
    }
#endif

    Plant plant(vehicle, world);
    SpectralGuidance spectral(vehicle, scenario.guidance);
    const double dt_ctrl = scenario.control_dt;
    AdaptiveOptions aopts;
    aopts.rtol = scenario.adaptive_rtol;
    aopts.atol = scenario.adaptive_atol;
    aopts.max_step = dt_ctrl;

    TruthState truth;
    const double cs = std::cos(scenario.launch_gmst), sn = std::sin(scenario.launch_gmst);
    const Mat3 rz = [&] { Mat3 m = Mat3::identity(); m(0, 0) = cs; m(0, 1) = -sn; m(1, 0) = sn; m(1, 1) = cs; return m; }();
    const Vec3 r0 = rz * Vec3{kReEarth + scenario.pad_altitude, 0.0, 0.0};
    truth.r = r0;
    truth.v = cross(Vec3{0.0, 0.0, kEarthRate}, r0);
    truth.q = normalized(quat_from_rotvec(Vec3{0.0, world.initial_tilt_y, world.initial_tilt_z}));
    truth.omega = Vec3{world.initial_omega[0], world.initial_omega[1], world.initial_omega[2]};
    truth.active_prop = plant.fully_fueled_prop(0);
    truth.rcs_prop = vehicle.rcs_prop_mass * world.mass_scale;
    std::array<double, kTruthDim> y = truth.to_array();

    // Nominal reference inertias for the common autopilot (onboard model, nominal masses).
    std::array<Vec3, 3> Iref{};
    {
        WorldParams nominal_world;
        nominal_world.mass_scale = 1.0;
        for (int stage = 0; stage < vehicle.stage_count; ++stage) {
            Plant np(vehicle, nominal_world);
            np.active_stage = stage;
            for (int i = 0; i < vehicle.stage_count; ++i) np.attached[static_cast<std::size_t>(i)] = (i >= stage);
            TruthState ns;
            ns.active_prop = vehicle.stages[static_cast<std::size_t>(stage)].prop_mass;
            ns.rcs_prop = vehicle.rcs_prop_mass;
            Iref[static_cast<std::size_t>(stage)] = np.mass_properties(ns).inertia;
        }
    }

    ErrorStateKalmanFilter ekf;
    NavState nav;
    if (world.use_navigation) {
        ekf.initialize(0.0, truth.r, truth.v, truth.q, truth.omega, 3.0, 0.3, 0.002, 0.08, 2e-4,
                       1e-5, 1e-7, std::max(world.imu_accel_noise, 1e-4), std::max(world.imu_gyro_noise, 1e-6));
        nav = ekf.state();
    } else {
        nav = nav_from_truth(0.0, truth);
    }
    NavState last_good_nav = nav;
    bool have_gnss = false, have_star = false;
    Vec3 last_gnss_p{}, last_gnss_v{};
    Quat last_star_q = Quat::identity();

    Vec3 ba_true = world.use_sensors ? Vec3{world.imu_accel_bias, world.imu_accel_bias, world.imu_accel_bias} : Vec3{};
    Vec3 bg_true = world.use_sensors ? Vec3{world.imu_gyro_bias, world.imu_gyro_bias, world.imu_gyro_bias} : Vec3{};

    ActuatorCommand applied{};
    GuidanceOutput guidance_out{};
    Vec3 desired_dir = normalized(truth.r);
    double sep_timer = -1.0, ign_timer = -1.0;
    bool stage_depleted_logged = false;
    bool cutoff_latched = false;
    bool cutoff_event_logged = false;
    bool sep_done = !scenario.payload_separation;
    double sep_timer_after_cutoff = scenario.payload_separation_delay;
    double final_prop_at_cutoff = 0.0, final_rcs_at_cutoff = 0.0;
    double next_trace_t = 0.0;
    long long sensor_step = 0;

    result.nav_used = world.use_navigation;

    auto log_event = [&](double time, const char* name) {
        result.events.push_back(EventRecord{time, name});
    };
    log_event(0.0, "launch");

    double t = 0.0;
    bool terminated = false;
    while (t < scenario.max_time - 1e-12 && !terminated) {
        TruthState cur = TruthState::from_array(y);

        // --- Guidance and autopilot at the control tick (50 Hz baseline) ---
        result.control_ticks++;
        if (law == GuidanceLaw::Classical) {
            guidance_out = classical_guidance(t, plant.active_stage, nav, scenario.guidance);
        } else {
            guidance_out = spectral.command(t, plant.active_stage, nav);
        }
        desired_dir = guidance_out.desired_thrust_direction;
        if (!cutoff_latched && plant.active_stage == 2 && plant.attached[2] && cur.active_prop > 0.0 &&
            guidance_out.cutoff_request) {
            cutoff_latched = true;
        }
        double throttle = 0.0;
        if (plant.active_stage < vehicle.stage_count && plant.attached[static_cast<std::size_t>(plant.active_stage)]) {
            if (plant.active_stage < 2) throttle = 1.0;
            else if (!cutoff_latched) throttle = guidance_out.throttle;
        }
        Vec3 torque{};
        if (plant.active_stage < vehicle.stage_count) {
            const Vec3 I = Iref[static_cast<std::size_t>(plant.active_stage)];
            const double wn = scenario.autopilot_omega_n, zeta = scenario.autopilot_zeta;
            const Vec3 err = attitude_error_body(nav.q, desired_dir);
            const Vec3 kp{wn * wn * I.x, wn * wn * I.y, wn * wn * I.z};
            const Vec3 kd{2.0 * zeta * wn * I.x, 2.0 * zeta * wn * I.y, 2.0 * zeta * wn * I.z};
            torque = {kp.x * err.x - kd.x * nav.omega.x,
                      kp.y * err.y - kd.y * nav.omega.y,
                      kp.z * err.z - kd.z * nav.omega.z};
        }
        applied.throttle = throttle;
        applied.torque_body = torque;

        if (cutoff_latched && !cutoff_event_logged) {
            cutoff_event_logged = true;
            result.cutoff_time = t;
            final_prop_at_cutoff = cur.active_prop;
            final_rcs_at_cutoff = cur.rcs_prop;
            log_event(t, "stage3_cutoff");
        }

        // --- Choose the integration interval (next control tick or evaluation time) ---
        double t1 = std::min(t + dt_ctrl, scenario.max_time);
        double eval_at = std::numeric_limits<double>::infinity();
        if (cutoff_event_logged) {
            const double sep_delay = scenario.payload_separation ? scenario.payload_separation_delay : 0.0;
            eval_at = result.cutoff_time + sep_delay + scenario.orbit_evaluation_delay;
            if (eval_at <= t + 1e-12) {
                result.orbit_eval_time = t;
                result.t_end = t;
                terminated = true;
                break;
            }
            t1 = std::min(t1, eval_at);
        }
        const double dt = t1 - t;

        // --- Adaptive truth integration with dense output ---
        const AdaptiveResult ar = integrate_adaptive(plant, t, y, t1, applied, aopts);
        result.rhs_evals += ar.nfev;
        result.adaptive_accepted_steps += ar.accepted;
        result.adaptive_rejected_steps += ar.rejected;
        if (ar.h_min > 0.0) {
            result.adaptive_min_step = result.adaptive_min_step > 0.0 ? std::min(result.adaptive_min_step, ar.h_min) : ar.h_min;
        }
        result.adaptive_max_step = std::max(result.adaptive_max_step, ar.h_max);
        if (!ar.success) {
            result.failure_reason = "integration_failure: " + ar.message;
            result.t_end = ar.t_reached;
            terminated = true;
            break;
        }

        // --- Sensors and navigation over (t, t1], sampled from dense output ---
        if (world.use_navigation) {
            const int n_sensor = std::max(1, static_cast<int>(std::llround(dt / scenario.sensor_dt)));
            const double hs = dt / static_cast<double>(n_sensor);
            const TruthState truth_start = TruthState::from_array(y);
            const double sigma_a = std::max(world.imu_accel_noise, 1e-4);
            const double sigma_g = std::max(world.imu_gyro_noise, 1e-6);
            for (int k = 1; k <= n_sensor; ++k) {
                const double ts0 = t + (k - 1) * hs;
                const double ts1 = (k == n_sensor) ? t1 : t + k * hs;
                const StateVec y_ts0 = (k == 1) ? y : dense_eval(ar, ts0, aopts);
                const StateVec y_ts1 = (k == n_sensor) ? ar.y : dense_eval(ar, ts1, aopts);
                const TruthState tr0 = TruthState::from_array(y_ts0);
                TruthState tr1 = TruthState::from_array(y_ts1);
                tr1.q = normalized(tr1.q);

                // IMU sample at the start of the sensor interval.
                const auto dy_imu = plant.derivative(ts0, y_ts0, applied);
                result.rhs_evals++;
                const Vec3 a_total{dy_imu[3], dy_imu[4], dy_imu[5]};
                const Vec3 f_true = rotate_inv(tr0.q, a_total - gravity(tr0.r));
                Vec3 f_meas = f_true + ba_true;
                Vec3 w_meas = tr0.omega + bg_true;
                if (world.use_sensors) {
                    const std::uint64_t si = static_cast<std::uint64_t>(sensor_step);
                    for (int i = 0; i < 3; ++i) {
                        f_meas[static_cast<std::size_t>(i)] += world.imu_accel_noise * keyed_normal(master_seed, case_index, 10, si, static_cast<std::uint64_t>(i));
                        w_meas[static_cast<std::size_t>(i)] += world.imu_gyro_noise * keyed_normal(master_seed, case_index, 10, si, static_cast<std::uint64_t>(3 + i));
                    }
                }
                ekf.predict(hs, f_meas, w_meas);

                // GNSS fix at ts1 when the sensor clock lands on a GNSS epoch.
                const double gnss_float = ts1 / scenario.gnss_dt;
                const long long gnss_index = std::llround(gnss_float);
                if (gnss_index > 0 && std::abs(gnss_float - static_cast<double>(gnss_index)) < 1e-6) {
                    Vec3 p_meas = tr1.r, v_meas = tr1.v;
                    if (world.use_sensors) {
                        const std::uint64_t si = static_cast<std::uint64_t>(gnss_index);
                        for (int i = 0; i < 3; ++i) {
                            p_meas[static_cast<std::size_t>(i)] += world.gnss_pos_noise * keyed_normal(master_seed, case_index, 20, si, static_cast<std::uint64_t>(i));
                            v_meas[static_cast<std::size_t>(i)] += world.gnss_vel_noise * keyed_normal(master_seed, case_index, 20, si, static_cast<std::uint64_t>(3 + i));
                        }
                    }
                    last_gnss_p = p_meas; last_gnss_v = v_meas; have_gnss = true;
                    ekf.update_gnss(p_meas, v_meas, std::max(world.gnss_pos_noise, 0.05), std::max(world.gnss_vel_noise, 0.005));
                }

                // Star tracker at ts1 when in the exo-atmospheric visibility region.
                const double star_float = ts1 / scenario.star_dt;
                const long long star_index = std::llround(star_float);
                const double altitude_ts1 = norm(tr1.r) - kReEarth;
                if (star_index > 0 && std::abs(star_float - static_cast<double>(star_index)) < 1e-6 &&
                    altitude_ts1 > scenario.star_min_altitude) {
                    Quat q_meas = tr1.q;
                    if (world.use_sensors) {
                        const std::uint64_t si = static_cast<std::uint64_t>(star_index);
                        Vec3 nv;
                        for (int i = 0; i < 3; ++i) nv[static_cast<std::size_t>(i)] = world.star_noise * keyed_normal(master_seed, case_index, 30, si, static_cast<std::uint64_t>(i));
                        q_meas = normalized(tr1.q * quat_from_rotvec(nv));
                    }
                    last_star_q = q_meas; have_star = true;
                    ekf.update_star(q_meas, std::max(world.star_noise, 1e-4));
                }

                // Filter health: if the covariance/state is no longer trustworthy, reset
                // from the most recent external measurements (never from truth).
                bool healthy = ekf.healthy();
                if (healthy) {
                    const NavState candidate = ekf.state();
                    if (candidate.valid) {
                        nav = candidate;
                        last_good_nav = candidate;
                    } else {
                        healthy = false;
                    }
                }
                if (!healthy) {
                    const Vec3 p0 = have_gnss ? last_gnss_p : last_good_nav.r;
                    const Vec3 v0 = have_gnss ? last_gnss_v : last_good_nav.v;
                    const Quat q0 = have_star ? last_star_q : last_good_nav.q;
                    const Vec3 w0 = last_good_nav.omega;
                    ekf.initialize(ts1, p0, v0, q0, w0, 25.0, 2.5, 0.05, 0.20, 2e-3, 1e-5, 1e-7, sigma_a, sigma_g);
                    nav = ekf.state();
                    last_good_nav = nav;
                    result.nav_reset_count++;
                    log_event(ts1, "navigation_filter_reset");
                }
                ++sensor_step;
            }
        }

        y = ar.y;
        cur = TruthState::from_array(y);
        cur.q = normalized(cur.q);
        cur.active_prop = std::max(0.0, cur.active_prop);
        cur.rcs_prop = std::max(0.0, cur.rcs_prop);
        y = cur.to_array();
        const double t_next = t1;

        // --- Stage depletion, separation, and ignition timers ---
        if (plant.active_stage < 2) {
            const bool active_attached = plant.attached[static_cast<std::size_t>(plant.active_stage)];
            if (active_attached && !stage_depleted_logged && cur.active_prop <= 1e-8) {
                cur.active_prop = 0.0; y[13] = 0.0;
                stage_depleted_logged = true;
                sep_timer = vehicle.stages[static_cast<std::size_t>(plant.active_stage)].separation_delay;
                log_event(t_next, plant.active_stage == 0 ? "stage1_depletion" : "stage2_depletion");
            }
            if (active_attached && sep_timer >= 0.0) {
                sep_timer -= dt;
                if (sep_timer <= 0.0) {
                    sep_timer = -1.0;
                    const int old = plant.active_stage;
                    plant.attached[static_cast<std::size_t>(old)] = false;
                    log_event(t_next, old == 0 ? "stage1_separation" : "stage2_separation");
                    if (world.separation_tipoff != 0.0) {
                        cur.omega += Vec3{0.0, world.separation_tipoff, world.separation_tipoff};
                        y = cur.to_array();
                    }
                    ign_timer = vehicle.stages[static_cast<std::size_t>(old)].ignition_delay;
                }
            } else if (ign_timer >= 0.0) {
                ign_timer -= dt;
                if (ign_timer <= 0.0) {
                    ign_timer = -1.0;
                    const int next_stage = plant.active_stage + 1;
                    plant.active_stage = next_stage;
                    cur.active_prop = plant.fully_fueled_prop(next_stage);
                    y[13] = cur.active_prop;
                    y[14] = cur.rcs_prop;
                    stage_depleted_logged = false;
                    log_event(t_next, next_stage == 1 ? "stage2_ignition" : "stage3_ignition");
                }
            }
        }

        if (plant.active_stage == 2 && !cutoff_latched && plant.attached[2] && cur.active_prop <= 1e-8) {
            cur.active_prop = 0.0; y[13] = 0.0;
            cutoff_latched = true;
            cutoff_event_logged = true;
            result.prop_exhausted_final = true;
            result.cutoff_time = t_next;
            final_prop_at_cutoff = 0.0;
            final_rcs_at_cutoff = cur.rcs_prop;
            log_event(t_next, "stage3_propellant_exhausted");
            log_event(t_next, "stage3_cutoff");
        }

        // --- Post-cutoff payload separation and orbit evaluation clock ---
        if (cutoff_event_logged) {
            if (!sep_done) {
                sep_timer_after_cutoff -= dt;
                if (sep_timer_after_cutoff <= 1e-12) {
                    sep_done = true;
                    if (scenario.payload_separation) {
                        plant.attached = {false, false, false};
                        plant.active_stage = 3;
                        cur.active_prop = 0.0;
                        cur.rcs_prop = 0.0;
                        y[13] = 0.0; y[14] = 0.0;
                        applied = {};
                        result.payload_separated = true;
                        result.separation_time = t_next;
                        log_event(t_next, "payload_separation");
                    }
                }
            }
            const double sep_time = scenario.payload_separation ? scenario.payload_separation_delay : 0.0;
            const double eval_target = result.cutoff_time + sep_time + scenario.orbit_evaluation_delay;
            if (t_next >= eval_target - 1e-9) {
                result.orbit_eval_time = t_next;
                result.t_end = t_next;
                terminated = true;
            }
        }

        // In non-navigation mode the "estimated" state is the truth state used as an
        // ideal-navigation oracle; update it after events before the next control tick.
        if (!world.use_navigation) nav = nav_from_truth(t_next, cur);
        else nav.t = t_next;

        // --- Diagnostics and KPIs (truth-scored) ---
        const MassProperties mp = plant.mass_properties(cur);
        const double rn = norm(cur.r);
        const double alt = rn - kReEarth;
        const Vec3 east = normalized(cross(Vec3{0.0, 0.0, 1.0}, cur.r));
        const Vec3 v_b = rotate_inv(cur.q, cur.v - cross(Vec3{0.0, 0.0, kEarthRate}, cur.r) - east * world.wind_east);
        const double speed = norm(v_b);
        const double qbar = 0.5 * plant.density(alt) * speed * speed;
        const double alpha_sin = speed > 1e-3 ? std::sqrt(v_b.y * v_b.y + v_b.z * v_b.z) / speed : 0.0;
        const double alpha = std::asin(std::clamp(alpha_sin, 0.0, 1.0));
        result.max_dynamic_pressure = std::max(result.max_dynamic_pressure, qbar);
        result.max_q_alpha = std::max(result.max_q_alpha, qbar * std::abs(alpha));
        const Vec3 thrust_axis = rotate(cur.q, Vec3{1.0, 0.0, 0.0});
        const double axis_angle = std::acos(std::clamp(dot(thrust_axis, desired_dir), -1.0, 1.0));
        if (applied.throttle > 0.0) result.max_thrust_axis_error = std::max(result.max_thrust_axis_error, axis_angle);
        if (plant.active_stage < vehicle.stage_count && applied.throttle > 0.0) {
            const auto& st = vehicle.stages[static_cast<std::size_t>(plant.active_stage)];
            const double thrust = st.thrust * world.thrust_scale[static_cast<std::size_t>(plant.active_stage)] * applied.throttle;
            result.max_axial_g = std::max(result.max_axial_g, (thrust + qbar * vehicle.aero.ref_area * vehicle.aero.cd) / (mp.mass * kG0));
        }
        double nav_pos_err = 0.0, nav_vel_err = 0.0, nav_att_err = 0.0;
        if (world.use_navigation) {
            nav_pos_err = norm(nav.r - cur.r);
            nav_vel_err = norm(nav.v - cur.v);
            nav_att_err = quat_angle(nav.q, cur.q);
            if (std::isfinite(nav_pos_err)) result.max_nav_pos_error = std::max(result.max_nav_pos_error, nav_pos_err);
            if (std::isfinite(nav_vel_err)) result.max_nav_vel_error = std::max(result.max_nav_vel_error, nav_vel_err);
            if (std::isfinite(nav_att_err)) result.max_nav_att_error = std::max(result.max_nav_att_error, nav_att_err);
        }
        if (scenario.record_trace && t_next >= next_trace_t) {
            TraceSample tr;
            tr.t = t_next; tr.r = cur.r; tr.v = cur.v; tr.q = cur.q; tr.mass = mp.mass; tr.throttle = applied.throttle;
            tr.qbar = qbar; tr.dynamic_pressure_alpha = qbar * std::abs(alpha);
            tr.nav_pos_error = nav_pos_err; tr.nav_vel_error = nav_vel_err; tr.nav_att_error = nav_att_err;
            tr.thrust_axis_error = axis_angle; tr.stage = plant.active_stage;
            result.trace.push_back(tr);
            next_trace_t += scenario.trace_dt;
        }

        // --- State guard: contain non-finite or explosively diverging trajectories ---
        const double state_speed = norm(cur.v);
        const double state_rate = norm(cur.omega);
        const bool nonfinite_state = !finite_truth(cur) || !std::isfinite(qbar) || !std::isfinite(result.rhs_evals + 0.0);
        const bool blowup_state = state_speed > 1.0e5 || state_rate > 100.0 || rn > 1.0e9 || mp.mass <= 0.0;
        if (nonfinite_state || blowup_state) {
            result.failure_reason = nonfinite_state ? "nonfinite_state" : "state_blowup_guard";
            result.t_end = t_next;
            log_event(t_next, "state_guard_trip");
            terminated = true;
        } else if (alt < -100.0 || rn < 0.9 * kReEarth) {
            result.crashed = true;
            result.failure_reason = "trajectory_terminated_below_surface";
            result.t_end = t_next;
            terminated = true;
        }
        t = t_next;
    }

    if (!terminated && t >= scenario.max_time - 1e-9) {
        result.t_end = t;
    }
    if (result.failure_reason.empty() && !cutoff_event_logged && result.t_end <= 0.0) {
        result.failure_reason = "no_final_cutoff_within_time_limit";
    }
    if (result.t_end == 0.0) result.t_end = t;
    if (result.failure_reason.empty() && !cutoff_event_logged) result.failure_reason = "no_final_cutoff_within_time_limit";

    const TruthState final_state = TruthState::from_array(y);
    result.orbit = orbital_elements(final_state.r, final_state.v, kMuEarth);
    if (result.orbit.valid) {
        result.perigee_alt = result.orbit.perigee_radius - kReEarth;
        result.apogee_alt = result.orbit.apogee_radius - kReEarth;
        result.perigee_margin = result.perigee_alt - scenario.guidance.target_perigee_alt;
        result.apogee_margin = scenario.guidance.apogee_band_halfwidth - std::abs(result.apogee_alt - scenario.guidance.target_apogee_alt);
        result.inclination_error_deg = (result.orbit.i - scenario.guidance.target_inclination) * 180.0 / kPi;
        result.plane_margin_deg = result.inclination_tolerance_deg - std::abs(result.inclination_error_deg);
        const Vec3 h = cross(final_state.r, final_state.v);
        const Vec3 evec = cross(final_state.v, h) / kMuEarth - normalized(final_state.r);
        result.ecc_vec_error = norm(evec);
    }
    result.final_propellant = final_prop_at_cutoff;
    result.final_rcs_propellant = final_rcs_at_cutoff;
    result.orbit_achieved = result.orbit.valid && result.perigee_margin >= 0.0 && result.apogee_margin >= 0.0 &&
                            result.plane_margin_deg >= 0.0;
    result.success = result.orbit_achieved && !result.prop_exhausted_final && !result.crashed &&
                     cutoff_event_logged && (!scenario.payload_separation || result.payload_separated) &&
                     result.failure_reason.empty();
    if (result.success) {
        result.failure_reason.clear();
    } else if (result.failure_reason.empty()) {
        if (result.prop_exhausted_final) result.failure_reason = "final_stage_propellant_exhausted_before_target";
        else if (!cutoff_event_logged) result.failure_reason = "no_final_cutoff_within_time_limit";
        else if (!result.orbit_achieved) result.failure_reason = "orbit_insertion_outside_target_set";
    }
    if (law == GuidanceLaw::Spectral) {
        const SpectralStats& ss = spectral.stats();
        result.spectral_attempts = ss.attempts;
        result.spectral_successes = ss.successes;
        result.spectral_failures = ss.failures;
        result.spectral_fallback_commands = ss.fallback_commands;
        result.spectral_fallback_after_valid_plan = ss.fallback_after_valid_plan;
        result.spectral_total_solve_ms = ss.total_solve_ms;
        result.spectral_max_solve_ms = ss.max_solve_ms;
        result.spectral_last_terminal_violation = ss.last_terminal_violation;
        result.spectral_final_mass_kg = ss.last_final_mass_kg;
        result.spectral_last_status = ss.last_status;
    }
    return result;
}

}  // namespace simlab::gnc
