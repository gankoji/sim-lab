#include "simlab/gnc/guidance.hpp"

#include <algorithm>
#include <cmath>

#include "simlab/gnc/vehicle.hpp"

namespace simlab::gnc {

namespace {
// Notional pitch-down corridor: desired flight-path angle (from local horizontal)
// as a function of altitude. Steering is air-relative and becomes horizontal above 65 km.
double ascent_gamma_from_altitude(double altitude_m) {
    static constexpr double alt_km[] = {0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 75.0, 90.0, 110.0};
    static constexpr double gamma_deg[] = {88.0, 85.0, 82.0, 79.0, 76.0, 70.0, 64.0, 57.0, 49.0, 35.0, 20.0, 0.0};
    constexpr int n = 12;
    const double h = altitude_m / 1000.0;
    if (h <= alt_km[0]) return gamma_deg[0] * kPi / 180.0;
    if (h >= alt_km[n - 1]) return 0.0;
    int hi = 1;
    while (hi < n && h > alt_km[hi]) ++hi;
    const double w = (h - alt_km[hi - 1]) / (alt_km[hi] - alt_km[hi - 1]);
    return ((1.0 - w) * gamma_deg[hi - 1] + w * gamma_deg[hi]) * kPi / 180.0;
}

Vec3 corridor_direction(const Vec3& r, const Vec3& v, const Vec3& up, const Vec3& east, double altitude) {
    const Vec3 v_rel = v - cross(Vec3{0.0, 0.0, kEarthRate}, r);
    Vec3 h = v_rel - up * dot(v_rel, up);
    h = norm(h) > 1.0 ? normalized(h) : east;
    const double gamma = ascent_gamma_from_altitude(altitude);
    return normalized(h * std::cos(gamma) + up * std::sin(gamma));
}

Vec3 target_plane_normal(const GuidanceConfig& cfg) {
    const double si = std::sin(cfg.target_inclination), ci = std::cos(cfg.target_inclination);
    return normalized(Vec3{si * std::sin(cfg.target_raan), -si * std::cos(cfg.target_raan), ci});
}

// Add a bounded out-of-plane thrust component that drives the cross-track inertial
// velocity (v . n_target) to zero. This turns the planar ascent corridor/two-burn
// insertion into a 3D plane-targeting law without changing the nominal planar path.
Vec3 steer_toward_target_plane(Vec3 base_dir, const Vec3& v, const GuidanceConfig& cfg,
                               double gain, double max_deflection_rad) {
    const Vec3 n = target_plane_normal(cfg);
    const double speed = std::max(norm(v), 100.0);
    const double tan_max = std::tan(max_deflection_rad);
    const double comp = std::clamp(-gain * dot(v, n) / speed, -tan_max, tan_max);
    base_dir = normalized(base_dir);
    const Vec3 corrected = normalized(base_dir + n * comp);
    const double angle = std::acos(std::clamp(dot(base_dir, corrected), -1.0, 1.0));
    if (angle <= max_deflection_rad || angle < 1e-12) return corrected;
    // Clip to the maximum allowed deflection in the plane of base_dir and corrected.
    const Vec3 axis = normalized(cross(base_dir, corrected));
    return normalized(base_dir * std::cos(max_deflection_rad) + cross(axis, base_dir) * std::sin(max_deflection_rad));
}
}  // namespace

GuidanceOutput classical_guidance(double t, int active_stage, const NavState& nav, const GuidanceConfig& cfg) {
    GuidanceOutput out;
    const Vec3 r = nav.r;
    const Vec3 v = nav.v;
    const double rn = std::max(norm(r), 1.0);
    const Vec3 up = r / rn;
    Vec3 east = cross(Vec3{0.0, 0.0, 1.0}, up);
    east = norm(east) > 1e-8 ? normalized(east) : Vec3{0.0, 1.0, 0.0};
    const double altitude = rn - kReEarth;

    if (active_stage == 0) {
        const Vec3 v_rel = v - cross(Vec3{0.0, 0.0, kEarthRate}, r);
        if (t < cfg.vertical_time) {
            out.desired_thrust_direction = up;
        } else if (t < cfg.vertical_time + cfg.kick_duration) {
            // Pitch kick while dynamic pressure is still low; this seeds the horizontal
            // velocity that lets gravity bend the flight path.
            const double s = (t - cfg.vertical_time) / cfg.kick_duration;
            const double angle = cfg.kick_angle * (s * s * (3.0 - 2.0 * s));
            out.desired_thrust_direction = normalized(up * std::cos(angle) + east * std::sin(angle));
        } else {
            // Follow an altitude-scheduled pitch corridor in air-relative flight with a
            // small out-of-plane correction toward the target orbital plane.
            out.desired_thrust_direction = steer_toward_target_plane(
                corridor_direction(r, v, up, east, altitude), v, cfg, 0.8, 0.035);
        }
        return out;
    }

    if (active_stage == 1) {
        out.desired_thrust_direction = steer_toward_target_plane(
            corridor_direction(r, v, up, east, altitude), v, cfg, 0.8, 0.05);
        return out;
    }

    // Final stage below the insertion altitude: climb at zero angle of attack. RCS
    // cannot trim large aerodynamic angles, so low-altitude steering follows the
    // air-relative velocity until the vehicle is effectively out of the atmosphere.
    if (altitude < cfg.insertion_steering_altitude) {
        const Vec3 v_rel = v - cross(Vec3{0.0, 0.0, kEarthRate}, r);
        out.desired_thrust_direction = steer_toward_target_plane(normalized(v_rel), v, cfg, 0.3, 0.01);
        return out;
    }

    // Final stage in near-vacuum: two-burn insertion. Burn 1 raises apogee to the
    // target altitude; the vehicle coasts to apogee; burn 2 raises perigee and cuts
    // off on the estimated osculating target set. Insertion phase is free.
    const Vec3 horiz = normalized(v - up * dot(v, up));
    const OrbitElements el = orbital_elements(r, v, kMuEarth);
    const Vec3 prograde_rel = normalized(v - cross(Vec3{0.0, 0.0, kEarthRate}, r));
    if (!el.valid) {
        out.desired_thrust_direction = steer_toward_target_plane(prograde_rel, v, cfg, 1.0, 0.35);
        return out;
    }
    const double apo_alt = el.apogee_radius - kReEarth;
    const double peri_alt = el.perigee_radius - kReEarth;
    const double v_rad = dot(v, up);
    const bool plane_ok = std::abs(el.i - cfg.target_inclination) <= 0.5 * cfg.inclination_tolerance;

    // Final cutoff: target box satisfied, with the plane error inside half the scored
    // tolerance so coast/J2/estimation effects keep the payload inside the full box.
    if (peri_alt >= cfg.target_perigee_alt + cfg.cutoff_perigee_margin &&
        std::abs(apo_alt - cfg.target_apogee_alt) <= cfg.apogee_band_halfwidth && plane_ok) {
        out.cutoff_request = true;
        out.throttle = 0.0;
        out.desired_thrust_direction = steer_toward_target_plane(horiz, v, cfg, 1.0, 0.35);
        return out;
    }

    // Burn 1: raise apogee to the target altitude, with bounded plane correction.
    const double apo_capture = cfg.target_apogee_alt - 2000.0;
    if (apo_alt < apo_capture) {
        out.throttle = 1.0;
        out.desired_thrust_direction = steer_toward_target_plane(prograde_rel, v, cfg, 1.0, 0.35);
        return out;
    }

    // Coast to apogee before burn 2. Ignite when descending through/near apogee, or
    // within 5 km of apogee radius with small radial velocity. Requiring proximity
    // to apogee (not just small radial velocity) prevents an early burn-2 ignition
    // on low-energy arcs from raising apogee instead of perigee.
    const bool passed_apogee = v_rad <= 0.0;
    const bool close_to_apogee = v_rad <= 30.0 && (el.apogee_radius - rn) <= 5000.0;
    const bool near_apogee = passed_apogee || close_to_apogee;
    if (!near_apogee) {
        out.throttle = 0.0;
        out.desired_thrust_direction = steer_toward_target_plane(prograde_rel, v, cfg, 1.0, 0.35);
        return out;
    }

    // Burn 2: horizontal-dominant thrust with gentle apogee regulation and plane
    // targeting. If the orbit is already inside the altitude box but the plane is
    // still outside tolerance, this burn continues until both are satisfied.
    out.throttle = 1.0;
    const double err = (cfg.target_apogee_alt - apo_alt) / 100.0e3;
    const double k = std::clamp(0.5 * err, -0.5, 0.5);
    out.desired_thrust_direction = steer_toward_target_plane(normalized(horiz + up * k), v, cfg, 1.0, 0.35);
    return out;
}

}  // namespace simlab::gnc
