#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "simlab/gnc/sim.hpp"

namespace simlab::gnc {

struct UncertaintyConfig {
    double thrust_sigma = 0.012;
    std::array<double, 3> thrust_stage_extra_sigma{0.006, 0.008, 0.010};
    double isp_sigma = 0.006;
    double mass_log_sigma = 0.015;
    double drag_sigma = 0.10;
    double normal_sigma = 0.10;
    double density_sigma = 0.05;
    double cp_shift_sigma = 0.15;       // m
    double fin_sigma = 0.08;
    double rcs_torque_sigma = 0.05;
    double wind_sigma = 8.0;            // m/s
    double misalignment_sigma = 0.0003; // rad per axis/stage
    double initial_tilt_sigma = 0.001;  // rad per axis
    double initial_rate_sigma = 2.0e-4; // rad/s per axis
    double separation_tipoff_sigma = 0.002; // rad/s
    double imu_accel_bias_sigma = 0.03;
    double imu_gyro_bias_sigma = 5.0e-4;
    double imu_accel_noise = 0.02;
    double imu_gyro_noise = 1.0e-5;
    double gnss_pos_noise = 1.5;
    double gnss_vel_noise = 0.08;
    double star_noise = 5.0e-4;
};

// Scale every dispersion/noise magnitude by `factor` while keeping all means/nominals
// fixed. Used for stress campaigns that probe whether the state guard is masking a
// real divergence mode.
UncertaintyConfig scale_uncertainty(const UncertaintyConfig& unc, double factor);

WorldParams sample_world(std::uint64_t master_seed, std::uint64_t case_index,
                         const UncertaintyConfig& unc, bool perfect_sensors = false);

struct MonteCarloResultSet {
    std::vector<SimResult> runs;
    std::uint64_t master_seed = 0;
    int workers = 1;
    double wall_seconds = 0.0;
};

MonteCarloResultSet run_monte_carlo(const Scenario& scenario, const VehicleSpec& vehicle,
                                    const UncertaintyConfig& unc, int cases, std::uint64_t master_seed,
                                    int workers, GuidanceLaw law = GuidanceLaw::Classical,
                                    bool perfect_sensors = false);

void write_results_csv(const std::string& path, const std::vector<SimResult>& runs);
void write_worlds_csv(const std::string& path, int cases, std::uint64_t master_seed,
                      const UncertaintyConfig& unc, bool perfect_sensors = false);

}  // namespace simlab::gnc
