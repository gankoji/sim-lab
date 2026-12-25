#include "simlab/gnc/montecarlo.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <thread>

#include "simlab/gnc/rng.hpp"

namespace simlab::gnc {

namespace {
double trunc3(Rng& rng) { return std::clamp(rng.normal(), -3.0, 3.0); }
}

UncertaintyConfig scale_uncertainty(const UncertaintyConfig& unc, double factor) {
    UncertaintyConfig s = unc;
    s.thrust_sigma *= factor;
    for (double& v : s.thrust_stage_extra_sigma) v *= factor;
    s.isp_sigma *= factor;
    s.mass_log_sigma *= factor;
    s.drag_sigma *= factor;
    s.normal_sigma *= factor;
    s.density_sigma *= factor;
    s.cp_shift_sigma *= factor;
    s.fin_sigma *= factor;
    s.rcs_torque_sigma *= factor;
    s.wind_sigma *= factor;
    s.misalignment_sigma *= factor;
    s.initial_tilt_sigma *= factor;
    s.initial_rate_sigma *= factor;
    s.separation_tipoff_sigma *= factor;
    s.imu_accel_bias_sigma *= factor;
    s.imu_gyro_bias_sigma *= factor;
    s.imu_accel_noise *= factor;
    s.imu_gyro_noise *= factor;
    s.gnss_pos_noise *= factor;
    s.gnss_vel_noise *= factor;
    s.star_noise *= factor;
    return s;
}

WorldParams sample_world(std::uint64_t master_seed, std::uint64_t case_index,
                         const UncertaintyConfig& unc, bool perfect_sensors) {
    Rng rng = Rng::from_key(master_seed, case_index, 1);
    WorldParams w;
    const double common_thrust = unc.thrust_sigma * trunc3(rng);
    for (int i = 0; i < 3; ++i) {
        w.thrust_scale[static_cast<std::size_t>(i)] =
            std::clamp(1.0 + common_thrust + unc.thrust_stage_extra_sigma[static_cast<std::size_t>(i)] * trunc3(rng), 0.7, 1.3);
        w.isp_scale[static_cast<std::size_t>(i)] = std::clamp(1.0 + unc.isp_sigma * trunc3(rng), 0.8, 1.2);
    }
    w.mass_scale = std::exp(unc.mass_log_sigma * trunc3(rng));
    w.drag_scale = std::max(0.2, 1.0 + unc.drag_sigma * trunc3(rng));
    w.normal_scale = std::max(0.2, 1.0 + unc.normal_sigma * trunc3(rng));
    w.density_scale = std::max(0.3, 1.0 + unc.density_sigma * trunc3(rng));
    w.cp_shift = unc.cp_shift_sigma * trunc3(rng);
    w.fin_effectiveness = std::max(0.2, 1.0 + unc.fin_sigma * trunc3(rng));
    w.rcs_torque_scale = std::max(0.5, 1.0 + unc.rcs_torque_sigma * trunc3(rng));
    w.wind_east = unc.wind_sigma * trunc3(rng);
    for (int i = 0; i < 3; ++i) {
        w.engine_misalign_y[static_cast<std::size_t>(i)] = unc.misalignment_sigma * trunc3(rng);
        w.engine_misalign_z[static_cast<std::size_t>(i)] = unc.misalignment_sigma * trunc3(rng);
    }
    w.initial_tilt_y = unc.initial_tilt_sigma * trunc3(rng);
    w.initial_tilt_z = unc.initial_tilt_sigma * trunc3(rng);
    for (int i = 0; i < 3; ++i) w.initial_omega[static_cast<std::size_t>(i)] = unc.initial_rate_sigma * trunc3(rng);
    w.separation_tipoff = unc.separation_tipoff_sigma * trunc3(rng);

    w.use_navigation = true;
    w.use_sensors = !perfect_sensors;
    if (perfect_sensors) {
        w.imu_accel_bias = 0.0; w.imu_gyro_bias = 0.0;
        w.imu_accel_noise = 0.0; w.imu_gyro_noise = 0.0;
        w.gnss_pos_noise = 0.0; w.gnss_vel_noise = 0.0; w.star_noise = 0.0;
    } else {
        w.imu_accel_bias = unc.imu_accel_bias_sigma * trunc3(rng);
        w.imu_gyro_bias = unc.imu_gyro_bias_sigma * trunc3(rng);
        w.imu_accel_noise = unc.imu_accel_noise;
        w.imu_gyro_noise = unc.imu_gyro_noise;
        w.gnss_pos_noise = unc.gnss_pos_noise;
        w.gnss_vel_noise = unc.gnss_vel_noise;
        w.star_noise = unc.star_noise;
    }
    return w;
}

MonteCarloResultSet run_monte_carlo(const Scenario& scenario, const VehicleSpec& vehicle,
                                    const UncertaintyConfig& unc, int cases, std::uint64_t master_seed,
                                    int workers, GuidanceLaw law, bool perfect_sensors) {
    MonteCarloResultSet out;
    out.master_seed = master_seed;
    out.runs.resize(static_cast<std::size_t>(std::max(0, cases)));
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int nworkers = std::max(1, std::min(cases, workers > 0 ? workers : std::max(1, hw)));
    out.workers = nworkers;
    std::atomic<int> next{0};
    std::mutex err_mutex;
    std::vector<std::string> errors;
    const auto t0 = std::chrono::steady_clock::now();

    Scenario local = scenario;
    local.record_trace = false;  // trajectories are opt-in, never part of bulk MC rows
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(nworkers));
    for (int wi = 0; wi < nworkers; ++wi) {
        threads.emplace_back([&]() {
            for (;;) {
                const int idx = next.fetch_add(1);
                if (idx >= cases) break;
                try {
                    const WorldParams w = sample_world(master_seed, static_cast<std::uint64_t>(idx), unc, perfect_sensors);
                    out.runs[static_cast<std::size_t>(idx)] =
                        simulate(local, vehicle, w, master_seed, static_cast<std::uint64_t>(idx), law);
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(err_mutex);
                    errors.push_back(std::string("case ") + std::to_string(idx) + ": " + e.what());
                    SimResult& r = out.runs[static_cast<std::size_t>(idx)];
                    r.scenario_id = local.id;
                    r.guidance = law == GuidanceLaw::Classical ? "classical" : "spectral_placeholder";
                    r.success = false;
                    r.failure_reason = "exception";
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    const auto t1 = std::chrono::steady_clock::now();
    out.wall_seconds = std::chrono::duration<double>(t1 - t0).count();
    return out;
}

void write_results_csv(const std::string& path, const std::vector<SimResult>& runs) {
    std::ofstream f(path);
    f << std::setprecision(12);
    f << "case_index,scenario_id,guidance,success,orbit_achieved,payload_separated,crashed,prop_exhausted_final,"
         "failure_reason,t_end,cutoff_time,separation_time,orbit_eval_time,a_km,e,i_deg,raan_deg,perigee_alt_km,apogee_alt_km,"
         "perigee_margin_km,apogee_margin_km,target_perigee_alt_km,target_apogee_alt_km,inclination_error_deg,"
         "plane_margin_deg,target_inclination_deg,inclination_tolerance_deg,final_prop_kg,final_rcs_prop_kg,"
         "max_dynamic_pressure_Pa,max_q_alpha_Pa_rad,max_axial_g,max_thrust_axis_error_deg,"
         "max_nav_pos_error_m,max_nav_vel_error_mps,max_nav_att_error_deg,rhs_evals,control_ticks,"
         "integrator,adaptive_accepted_steps,adaptive_rejected_steps,adaptive_min_step_ms,adaptive_max_step_ms,nav_reset_count,"
         "spectral_attempts,spectral_successes,spectral_failures,spectral_fallback_commands,spectral_fallback_after_valid_plan,"
         "spectral_total_solve_ms,spectral_max_solve_ms,spectral_last_terminal_violation,spectral_final_mass_kg,spectral_last_status\n";
    int idx = 0;
    for (const auto& r : runs) {
        f << idx++ << ',' << r.scenario_id << ',' << r.guidance << ',' << (r.success ? 1 : 0) << ','
          << (r.orbit_achieved ? 1 : 0) << ',' << (r.payload_separated ? 1 : 0) << ',' << (r.crashed ? 1 : 0) << ','
          << (r.prop_exhausted_final ? 1 : 0) << ',' << r.failure_reason << ',' << r.t_end << ',' << r.cutoff_time << ','
          << r.separation_time << ',' << r.orbit_eval_time << ',' << r.orbit.a / 1000.0 << ',' << r.orbit.e << ','
          << r.orbit.i * 180.0 / kPi << ',' << r.orbit.raan * 180.0 / kPi << ',' << r.perigee_alt / 1000.0 << ','
          << r.apogee_alt / 1000.0 << ',' << r.perigee_margin / 1000.0 << ',' << r.apogee_margin / 1000.0 << ','
          << r.target_perigee_alt / 1000.0 << ',' << r.target_apogee_alt / 1000.0 << ',' << r.inclination_error_deg << ','
          << r.plane_margin_deg << ',' << r.target_inclination_deg << ',' << r.inclination_tolerance_deg << ',' << r.final_propellant << ','
          << r.final_rcs_propellant << ',' << r.max_dynamic_pressure << ',' << r.max_q_alpha << ',' << r.max_axial_g << ','
          << r.max_thrust_axis_error * 180.0 / kPi << ',' << r.max_nav_pos_error << ',' << r.max_nav_vel_error << ','
          << r.max_nav_att_error * 180.0 / kPi << ',' << r.rhs_evals << ',' << r.control_ticks << ','
          << r.integrator << ',' << r.adaptive_accepted_steps << ',' << r.adaptive_rejected_steps << ','
          << r.adaptive_min_step * 1000.0 << ',' << r.adaptive_max_step * 1000.0 << ',' << r.nav_reset_count << ','
          << r.spectral_attempts << ',' << r.spectral_successes << ',' << r.spectral_failures << ','
          << r.spectral_fallback_commands << ',' << r.spectral_fallback_after_valid_plan << ',' << r.spectral_total_solve_ms << ','
          << r.spectral_max_solve_ms << ',' << r.spectral_last_terminal_violation << ',' << r.spectral_final_mass_kg << ','
          << r.spectral_last_status << '\n';
    }
}

void write_worlds_csv(const std::string& path, int cases, std::uint64_t master_seed,
                      const UncertaintyConfig& unc, bool perfect_sensors) {
    std::ofstream f(path);
    f << std::setprecision(12);
    f << "case_index,thrust1,thrust2,thrust3,isp1,isp2,isp3,mass_scale,drag_scale,normal_scale,density_scale,cp_shift,"
         "fin_effectiveness,rcs_torque_scale,wind_east,mis_y1,mis_z1,mis_y2,mis_z2,mis_y3,mis_z3,tilt_y,tilt_z,"
         "wx0,wy0,wz0,sep_tipoff,imu_accel_bias,imu_gyro_bias\n";
    for (int i = 0; i < cases; ++i) {
        const WorldParams w = sample_world(master_seed, static_cast<std::uint64_t>(i), unc, perfect_sensors);
        const auto& s = w.thrust_scale;
        const auto& q = w.isp_scale;
        const auto& my = w.engine_misalign_y;
        const auto& mz = w.engine_misalign_z;
        f << i << ',' << s[0] << ',' << s[1] << ',' << s[2] << ',' << q[0] << ',' << q[1] << ',' << q[2] << ','
          << w.mass_scale << ',' << w.drag_scale << ',' << w.normal_scale << ',' << w.density_scale << ',' << w.cp_shift << ','
          << w.fin_effectiveness << ',' << w.rcs_torque_scale << ',' << w.wind_east << ',' << my[0] << ',' << mz[0] << ','
          << my[1] << ',' << mz[1] << ',' << my[2] << ',' << mz[2] << ',' << w.initial_tilt_y << ',' << w.initial_tilt_z << ','
          << w.initial_omega[0] << ',' << w.initial_omega[1] << ',' << w.initial_omega[2] << ',' << w.separation_tipoff << ','
          << w.imu_accel_bias << ',' << w.imu_gyro_bias << '\n';
    }
}

}  // namespace simlab::gnc
