#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "simlab/gnc/guidance.hpp"
#include "simlab/gnc/navigation.hpp"
#include "simlab/gnc/vehicle.hpp"

namespace simlab::gnc {

enum class GuidanceLaw { Classical, Spectral };

struct Scenario {
    std::string id = "equatorial_leo_220x300";
    GuidanceConfig guidance{};
    double pad_altitude = 0.0;
    double launch_gmst = 0.0;       // rad
    double control_dt = 0.02;       // 50 Hz autopilot; guidance runs at the same tick
    double sensor_dt = 0.01;        // 100 Hz IMU; truth is sampled from adaptive dense output
    double gnss_dt = 0.1;
    double star_dt = 0.1;
    double star_min_altitude = 80.0e3;
    double payload_separation_delay = 0.6;
    double orbit_evaluation_delay = 10.0;
    double max_time = 3600.0;
    bool payload_separation = true;
    bool record_trace = false;
    double trace_dt = 0.5;

    // Autopilot design point (common across all guidance laws).
    double autopilot_omega_n = 6.0;
    double autopilot_zeta = 0.9;

    // Adaptive truth integration (Dormand-Prince 5(4) with dense output).
    double adaptive_rtol = 1.0e-9;
    double adaptive_atol = 1.0e-10;
};

struct TraceSample {
    double t = 0.0;
    Vec3 r{}, v{};
    Quat q{};
    double mass = 0.0;
    double throttle = 0.0;
    double qbar = 0.0;
    double dynamic_pressure_alpha = 0.0;
    double nav_pos_error = 0.0;
    double nav_vel_error = 0.0;
    double nav_att_error = 0.0;
    double thrust_axis_error = 0.0;  // rad
    int stage = 0;
};

struct EventRecord {
    double t = 0.0;
    std::string name;
};

struct SimResult {
    std::string scenario_id;
    std::string guidance = "classical";
    bool success = false;
    bool orbit_achieved = false;
    bool nav_used = false;
    bool payload_separated = false;
    bool crashed = false;
    bool prop_exhausted_final = false;
    std::string failure_reason;
    double t_end = 0.0;
    double cutoff_time = 0.0;
    double separation_time = 0.0;
    double orbit_eval_time = 0.0;

    OrbitElements orbit{};
    double perigee_alt = 0.0;
    double apogee_alt = 0.0;
    double ecc_vec_error = 0.0;
    double target_perigee_alt = 0.0;
    double target_apogee_alt = 0.0;
    double perigee_margin = 0.0;
    double apogee_margin = 0.0;
    double target_inclination_deg = 0.0;
    double inclination_tolerance_deg = 0.0;
    double inclination_error_deg = 0.0;
    double plane_margin_deg = 0.0;

    double final_propellant = 0.0;
    double final_rcs_propellant = 0.0;
    double max_dynamic_pressure = 0.0;
    double max_q_alpha = 0.0;
    double max_axial_g = 0.0;
    double max_thrust_axis_error = 0.0;
    double max_nav_pos_error = 0.0;
    double max_nav_vel_error = 0.0;
    double max_nav_att_error = 0.0;
    long long rhs_evals = 0;
    long long control_ticks = 0;
    long long adaptive_accepted_steps = 0;
    long long adaptive_rejected_steps = 0;
    double adaptive_min_step = 0.0;
    double adaptive_max_step = 0.0;
    int nav_reset_count = 0;
    std::string integrator = "dopri5_adaptive";
    long long spectral_attempts = 0;
    long long spectral_successes = 0;
    long long spectral_failures = 0;
    long long spectral_fallback_commands = 0;
    long long spectral_fallback_after_valid_plan = 0;
    double spectral_total_solve_ms = 0.0;
    double spectral_max_solve_ms = 0.0;
    double spectral_last_terminal_violation = 0.0;
    double spectral_final_mass_kg = 0.0;
    std::string spectral_last_status;
    std::vector<EventRecord> events;
    std::vector<TraceSample> trace;
};

SimResult simulate(const Scenario& scenario, const VehicleSpec& vehicle, const WorldParams& world,
                   std::uint64_t master_seed = 1, std::uint64_t case_index = 0,
                   GuidanceLaw law = GuidanceLaw::Classical);

}  // namespace simlab::gnc
