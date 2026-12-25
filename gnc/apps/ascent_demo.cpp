#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include "simlab/gnc/montecarlo.hpp"
#include "simlab/gnc/sim.hpp"

using namespace simlab::gnc;

int main(int argc, char** argv) {
    Scenario sc;
    sc.record_trace = true;
    sc.trace_dt = 0.5;
    VehicleSpec v = VehicleSpec::notional_small_launcher();
    WorldParams w;
    w.use_navigation = false;  // ideal-navigation walking-skeleton run

    std::string trace_path;
    double scale = 1.0;
    bool nav = false;
    int world_case = -1;
    bool perfect = false;
    GuidanceLaw law = GuidanceLaw::Classical;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--trace" && i + 1 < argc) trace_path = argv[++i];
        else if (a == "--mass-scale" && i + 1 < argc) scale = std::atof(argv[++i]);
        else if (a == "--nav") nav = true;
        else if (a == "--world-case" && i + 1 < argc) world_case = std::atoi(argv[++i]);
        else if (a == "--perfect-sensors") perfect = true;
        else if (a == "--guidance" && i + 1 < argc) {
            const std::string g = argv[++i];
            law = (g == "spectral") ? GuidanceLaw::Spectral : GuidanceLaw::Classical;
        }
    }
    if (nav) {
        WorldParams sampled = sample_world(20261225ULL, static_cast<std::uint64_t>(world_case < 0 ? 0 : world_case), UncertaintyConfig{}, perfect);
        sampled.use_navigation = true;
        w = sampled;
    }
    // Simple one-parameter scan is useful while sizing the notional vehicle.
    if (scale != 1.0) {
        w.thrust_scale = {scale, scale, scale};
        w.mass_scale = 1.0;
    }

    const SimResult r = simulate(sc, v, w, 1, 0, law);
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "scenario:              " << r.scenario_id << "\n";
    std::cout << "success:               " << (r.success ? "yes" : "no") << " (" << r.failure_reason << ")\n";
    std::cout << "t_end / cutoff [s]:    " << r.t_end << " / " << r.cutoff_time << "\n";
    std::cout << "payload separated:     " << (r.payload_separated ? "yes" : "no") << " at " << r.separation_time << " s\n";
    std::cout << "perigee / apogee [km]: " << r.perigee_alt / 1000.0 << " / " << r.apogee_alt / 1000.0 << "\n";
    std::cout << "eccentricity / i [deg]:" << r.orbit.e << " / " << r.orbit.i * 180.0 / kPi << "\n";
    std::cout << "perigee margin [km]:   " << r.perigee_margin / 1000.0 << "\n";
    std::cout << "apogee margin [km]:    " << r.apogee_margin / 1000.0 << "\n";
    std::cout << "inclination err/limit: " << r.inclination_error_deg << " / " << r.inclination_tolerance_deg << " deg\n";
    std::cout << "final prop / RCS [kg]: " << r.final_propellant << " / " << r.final_rcs_propellant << "\n";
    std::cout << "max q / q-alpha:       " << r.max_dynamic_pressure << " Pa / " << r.max_q_alpha << " Pa rad\n";
    std::cout << "max axial g:           " << r.max_axial_g << "\n";
    std::cout << "max thrust axis err:   " << r.max_thrust_axis_error * 180.0 / kPi << " deg\n";
    std::cout << "max nav pos/vel err:   " << r.max_nav_pos_error << " m / " << r.max_nav_vel_error << " m/s\n";
    std::cout << "RHS evals / ticks:     " << r.rhs_evals << " / " << r.control_ticks << "\n";
    std::cout << "adaptive steps:        " << r.adaptive_accepted_steps << " accepted, " << r.adaptive_rejected_steps
              << " rejected, h in [" << r.adaptive_min_step * 1000.0 << ", " << r.adaptive_max_step * 1000.0 << "] ms\n";
    std::cout << "nav filter resets:     " << r.nav_reset_count << "\n";
    if (law == GuidanceLaw::Spectral) {
        std::cout << "spectral solves:       " << r.spectral_successes << "/" << r.spectral_attempts
                  << " succeeded, " << r.spectral_failures << " failed, fallback ticks " << r.spectral_fallback_commands << "\n";
        std::cout << "spectral solve time:   total " << r.spectral_total_solve_ms << " ms, max " << r.spectral_max_solve_ms << " ms\n";
        std::cout << "spectral last status:  " << r.spectral_last_status << " (terminal violation "
                  << r.spectral_last_terminal_violation << ", planned final mass " << r.spectral_final_mass_kg << " kg)\n";
    }
    std::cout << "events:\n";
    for (const auto& e : r.events) std::cout << "  " << std::setw(8) << std::setprecision(2) << e.t << "  " << e.name << "\n";

    if (!trace_path.empty()) {
        std::ofstream f(trace_path);
        f << std::setprecision(10);
        f << "t,rx,ry,rz,vx,vy,vz,mass,throttle,qbar,q_alpha,alt_km,speed_mps,stage,thrust_axis_err_deg,"
             "nav_pos_err_m,nav_vel_err_mps,nav_att_err_deg\n";
        for (const auto& s : r.trace) {
            f << s.t << ',' << s.r.x << ',' << s.r.y << ',' << s.r.z << ',' << s.v.x << ',' << s.v.y << ',' << s.v.z << ','
              << s.mass << ',' << s.throttle << ',' << s.qbar << ',' << s.dynamic_pressure_alpha << ','
              << (norm(s.r) - kReEarth) / 1000.0 << ',' << norm(s.v) << ',' << s.stage << ','
              << s.thrust_axis_error * 180.0 / kPi << ',' << s.nav_pos_error << ',' << s.nav_vel_error << ','
              << s.nav_att_error * 180.0 / kPi << '\n';
        }
    }
    return r.success ? 0 : 1;
}
