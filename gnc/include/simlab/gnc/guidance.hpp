#pragma once

#include "simlab/gnc/navigation.hpp"

namespace simlab::gnc {

struct GuidanceConfig {
    double vertical_time = 4.0;          // s of vertical rise
    double kick_duration = 4.0;          // s of initial pitch kick while dynamic pressure is low
    double kick_angle = 0.18;            // rad toward east (about 10 deg)
    double target_perigee_alt = 220.0e3; // m
    double target_apogee_alt = 300.0e3;  // m, centre of the target band
    double apogee_band_halfwidth = 80.0e3;
    double target_inclination = 0.0;        // rad, equatorial verification target
    double target_raan = 0.0;               // rad, inertial target plane node
    double inclination_tolerance = 0.03490658503988659; // rad (2 deg) plane-error allowance
    double insertion_steering_altitude = 55.0e3;  // above this, stage 3 steers for orbital insertion
    double cutoff_perigee_margin = 2500.0; // m above the scored perigee threshold before cutoff
};

struct GuidanceOutput {
    Vec3 desired_thrust_direction{1.0, 0.0, 0.0};  // inertial unit vector (body +x)
    double throttle = 1.0;
    bool cutoff_request = false;
};

GuidanceOutput classical_guidance(double t, int active_stage, const NavState& nav, const GuidanceConfig& cfg);

}  // namespace simlab::gnc
