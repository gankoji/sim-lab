#pragma once

#include <array>
#include <string>
#include <vector>

#include "simlab/gnc/guidance.hpp"
#include "simlab/gnc/vehicle.hpp"

namespace simlab::gnc {

struct SpectralStats {
    long long attempts = 0;
    long long successes = 0;
    long long failures = 0;
    long long fallback_commands = 0;
    long long fallback_after_valid_plan = 0;
    double total_solve_ms = 0.0;
    double max_solve_ms = 0.0;
    double last_solve_ms = 0.0;
    std::string last_status = "not_run";
    double last_terminal_violation = 0.0;
    double last_duration_burn1 = 0.0;
    double last_duration_coast = 0.0;
    double last_duration_burn2 = 0.0;
    double last_final_mass_kg = 0.0;
};

// Closed-loop spectral guidance law. The current implementation solves a
// three-phase pseudospectral (Chebyshev-Gauss-Lobatto collocation) finite-thrust
// orbital-insertion problem on the final stage with Ipopt:
//   phase 0: burn 1 to apogee capture
//   phase 1: ballistic coast to apogee
//   phase 2: burn 2 to a circular target orbit
// States are inertial position/velocity and mass; controls are unit thrust
// directions during the burn phases. The objective maximizes final mass.
// Replanning is event/period driven; a retained plan or the classical law is the
// fallback when a solve fails or exceeds its deterministic iteration budget.
class SpectralGuidance {
public:
    SpectralGuidance(const VehicleSpec& vehicle, const GuidanceConfig& config);

    // Called at every control tick. Stages 1-2 currently use the common classical
    // ascent guidance; stage 3 uses the spectral insertion plan.
    GuidanceOutput command(double t, int active_stage, const NavState& nav);

    const SpectralStats& stats() const { return stats_; }
    bool has_valid_plan() const { return plan_valid_; }

private:
    struct Plan {
        bool valid = false;
        double start_time = 0.0;
        int n_phases = 0;
        std::array<int, 3> burn{0, 0, 0};  // 1 = powered phase, 0 = coast
        std::array<double, 3> duration{0.0, 0.0, 0.0};
        std::array<std::vector<Vec3>, 3> dirs;
        double final_mass_kg = 0.0;
        double terminal_violation = 0.0;
        double burn1_apogee_alt = 0.0;  // planned osculating apogee at end of burn 1

        double total_duration() const { return duration[0] + duration[1] + duration[2]; }
    };

    bool solve_plan(double t, const NavState& nav, const std::array<int, 3>& phase_types,
                    int n_phases, Plan& out_plan, SpectralStats& stats, std::string& status_text);

    VehicleSpec vehicle_;
    GuidanceConfig config_;
    SpectralStats stats_;
    Plan plan_;
    bool plan_valid_ = false;
    bool stage3_seen_ = false;
    bool burn2_mode_ = false;
    bool burn1_done_ = false;
    bool have_last_ = false;
    double last_t_ = 0.0;
    double last_throttle_ = 0.0;
    double prop_est_ = 0.0;
    double rcs_est_ = 0.0;
    double next_replan_time_ = 0.0;
    double last_replan_time_ = -1e9;
    bool last_was_classical_fallback_ = false;
};

}  // namespace simlab::gnc
