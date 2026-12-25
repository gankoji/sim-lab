#include <cmath>
#include <cstdlib>
#include <iostream>

#include "simlab/gnc/adaptive.hpp"
#include "simlab/gnc/lambert.hpp"
#include "simlab/gnc/math.hpp"
#include "simlab/gnc/montecarlo.hpp"
#include "simlab/gnc/navigation.hpp"
#include "simlab/gnc/rng.hpp"
#include "simlab/gnc/sim.hpp"
#include "simlab/gnc/vehicle.hpp"

using namespace simlab::gnc;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}
void check_near(double a, double b, double tol, const char* what) {
    if (!(std::abs(a - b) <= tol)) {
        std::cerr << "FAIL: " << what << " got " << a << " expected " << b << " tol " << tol << "\n";
        ++failures;
    }
}
}  // namespace

int main() {
    // Quaternion rotations preserve vector norms and rotate +x as expected.
    {
        const Quat q = quat_from_rotvec(Vec3{0.0, 0.0, kPi / 2.0});
        const Vec3 v = rotate(q, Vec3{1.0, 0.0, 0.0});
        check_near(v.x, 0.0, 1e-12, "rot90 x->y x");
        check_near(v.y, 1.0, 1e-12, "rot90 x->y y");
        Vec3 back = rotate_inv(q, v);
        check_near(back.x, 1.0, 1e-12, "rotate inverse");
    }
    // Circular orbit elements.
    {
        const Vec3 r{kReEarth + 250.0e3, 0.0, 0.0};
        const double vc = std::sqrt(kMuEarth / norm(r));
        const auto el = orbital_elements(r, Vec3{0.0, vc, 0.0}, kMuEarth);
        check(el.valid, "circular orbit valid");
        check_near(el.e, 0.0, 1e-10, "circular e");
        check_near((el.perigee_radius - kReEarth) / 1000.0, 250.0, 1e-6, "circular perigee");
        check_near(el.i, 0.0, 1e-12, "equatorial inclination");
    }
    // Lambert solver on a circular-orbit arc.
    {
        const double R = kReEarth + 270.0e3;
        const double vc = std::sqrt(kMuEarth / R);
        const double theta = 0.70;
        const Vec3 r1{R, 0.0, 0.0};
        const Vec3 r2{R * std::cos(theta), R * std::sin(theta), 0.0};
        const double tof = theta / std::sqrt(kMuEarth / (R * R * R));
        const LambertResult l = lambert_solve(r1, r2, tof, kMuEarth, true);
        check(l.converged, "lambert circular arc converged");
        check_near(l.v1.x, 0.0, 1.0, "lambert circular v1 radial");
        check_near(l.v1.y, vc, 2.0, "lambert circular v1 tangential");
    }
    // Mass properties and jettison bookkeeping.
    {
        VehicleSpec v = VehicleSpec::notional_small_launcher();
        WorldParams w;
        Plant p(v, w);
        TruthState s;
        s.active_prop = p.fully_fueled_prop(0);
        s.rcs_prop = v.rcs_prop_mass;
        const MassProperties wet = p.mass_properties(s);
        double expected = v.payload_mass + v.rcs_prop_mass;
        for (int i = 0; i < 3; ++i) expected += v.stages[static_cast<std::size_t>(i)].dry_mass + v.stages[static_cast<std::size_t>(i)].prop_mass;
        check_near(wet.mass, expected, 1e-9, "wet mass sum");
        // Burn out stage 1 (propellant gone, dry stage still attached), then jettison it.
        s.active_prop = 0.0;
        const MassProperties burned_out = p.mass_properties(s);
        p.attached[0] = false;
        p.active_stage = 1;
        s.active_prop = p.fully_fueled_prop(1);
        const MassProperties after = p.mass_properties(s);
        check_near(burned_out.mass - after.mass, v.stages[0].dry_mass, 1e-9, "stage1 jettison mass");
        check(after.inertia.y > 0.0 && after.inertia.x > 0.0, "positive inertia");
    }
    // Atmosphere and actuator allocation.
    {
        VehicleSpec v = VehicleSpec::notional_small_launcher();
        WorldParams w;
        Plant p(v, w);
        check(p.density(0.0) > p.density(10000.0), "density decreases");
        check(p.density(200000.0) == 0.0, "vacuum above table");
        TruthState s;
        s.r = {kReEarth + 8000.0, 0.0, 0.0};
        s.v = {300.0, 100.0, 0.0};
        s.q = Quat::identity();
        s.active_prop = p.fully_fueled_prop(0);
        s.rcs_prop = v.rcs_prop_mass;
        const MassProperties mp = p.mass_properties(s);
        ActuatorCommand cmd;
        cmd.torque_body = {0.0, 20.0, -20.0};
        const auto a = p.allocate_actuators(s, mp, cmd);
        check(a.fin_torque_body.y + a.rcs_torque_body.y != 0.0, "allocator produces pitch/yaw torque");
        check_near(a.fin_torque_body.x, 0.0, 1e-12, "fins do not produce roll torque");
    }
    // Deterministic sampling and common random numbers.
    {
        UncertaintyConfig unc;
        const WorldParams a = sample_world(77, 3, unc);
        const WorldParams b = sample_world(77, 3, unc);
        const WorldParams c = sample_world(77, 4, unc);
        check(a.thrust_scale[0] == b.thrust_scale[0] && a.wind_east == b.wind_east, "world replay deterministic");
        check(a.thrust_scale[0] != c.thrust_scale[0] || a.wind_east != c.wind_east, "different case differs");
        check(keyed_normal(9, 2, 10, 100, 1) == keyed_normal(9, 2, 10, 100, 1), "keyed normal deterministic");
        check(keyed_normal(9, 2, 10, 100, 1) != keyed_normal(9, 3, 10, 100, 1), "keyed stream depends on case");
    }
    // ESKF stays sane on a static perfect measurement.
    {
        ErrorStateKalmanFilter f;
        f.initialize(0.0, Vec3{kReEarth, 0.0, 0.0}, Vec3{0.0, 7800.0, 0.0}, Quat::identity(), Vec3{}, 1.0, 0.1,
                     0.01, 0.1, 0.001, 0.0, 0.0, 0.01, 1e-5);
        for (int i = 0; i < 10; ++i) f.predict(0.01, Vec3{}, Vec3{});
        const double tr0 = f.covariance()(0, 0);
        check(f.update_gnss(Vec3{kReEarth, 0.0, 0.0}, Vec3{0.0, 7800.0, 0.0}, 1.0, 0.1), "gnss update succeeds");
        check(f.covariance()(0, 0) <= tr0 + 1e-12, "gnss update reduces position variance");
        check(f.update_star(Quat::identity(), 0.001), "star update succeeds");
        const NavState s = f.state();
        check(s.valid && std::abs(norm(s.v) - 7800.0) < 1.0, "filter state finite");
    }

    // Vacuum two-body/J2 propagation with no thrust or aero: axial angular momentum
    // is conserved by an axisymmetric gravity field.
    {
        VehicleSpec v = VehicleSpec::notional_small_launcher();
        WorldParams w;
        w.density_scale = 0.0;
        Plant p(v, w);
        p.active_stage = 3;
        p.attached = {false, false, false};
        TruthState s;
        s.r = {kReEarth + 250.0e3, 0.0, 0.0};
        s.v = {0.0, std::sqrt(kMuEarth / norm(s.r)) + 40.0, 0.0};
        s.q = Quat::identity();
        s.active_prop = 0.0; s.rcs_prop = 0.0;
        auto y = s.to_array();
        const double hz0 = s.r.x * s.v.y - s.r.y * s.v.x;
        const double dt = 0.1;
        ActuatorCommand zero{};
        for (int i = 0; i < 2000; ++i) {
            const auto f0 = p.derivative(i * dt, y, zero);
            std::array<double, kTruthDim> y2{}, y3{}, y4{};
            for (int k = 0; k < kTruthDim; ++k) y2[static_cast<std::size_t>(k)] = y[static_cast<std::size_t>(k)] + 0.5 * dt * f0[static_cast<std::size_t>(k)];
            const auto f1 = p.derivative(i * dt, y2, zero);
            for (int k = 0; k < kTruthDim; ++k) y3[static_cast<std::size_t>(k)] = y[static_cast<std::size_t>(k)] + 0.5 * dt * f1[static_cast<std::size_t>(k)];
            const auto f2 = p.derivative(i * dt, y3, zero);
            for (int k = 0; k < kTruthDim; ++k) y4[static_cast<std::size_t>(k)] = y[static_cast<std::size_t>(k)] + dt * f2[static_cast<std::size_t>(k)];
            const auto f3 = p.derivative(i * dt, y4, zero);
            for (int k = 0; k < kTruthDim; ++k) y[static_cast<std::size_t>(k)] += (dt / 6.0) * (f0[static_cast<std::size_t>(k)] + 2.0 * f1[static_cast<std::size_t>(k)] + 2.0 * f2[static_cast<std::size_t>(k)] + f3[static_cast<std::size_t>(k)]);
        }
        const TruthState sf = TruthState::from_array(y);
        const double hz1 = sf.r.x * sf.v.y - sf.r.y * sf.v.x;
        check(std::abs(hz1 - hz0) / std::abs(hz0) < 1e-9, "axisymmetric gravity conserves h_z");
    }
    // Adaptive DOPRI5 with dense output on a vacuum orbit: conservation, step
    // adaptivity and dense-output consistency against a separate integration.
    {
        VehicleSpec v = VehicleSpec::notional_small_launcher();
        WorldParams w;
        w.density_scale = 0.0;
        Plant p(v, w);
        p.active_stage = 3;
        p.attached = {false, false, false};
        TruthState s;
        s.r = {kReEarth + 250.0e3, 0.0, 0.0};
        s.v = {0.0, std::sqrt(kMuEarth / norm(s.r)) + 40.0, 0.0};
        s.q = Quat::identity();
        s.active_prop = 0.0; s.rcs_prop = 0.0;
        const auto y0 = s.to_array();
        const double hz0 = s.r.x * s.v.y - s.r.y * s.v.x;
        AdaptiveOptions opts;
        opts.rtol = 1e-10; opts.atol = 1e-10; opts.max_step = 30.0;
        ActuatorCommand zero{};
        const AdaptiveResult long_run = integrate_adaptive(p, 0.0, y0, 600.0, zero, opts);
        const TruthState sf = TruthState::from_array(long_run.y);
        const double hz1 = sf.r.x * sf.v.y - sf.r.y * sf.v.x;
        check(long_run.success, "adaptive DOPRI5 vacuum propagation succeeds");
        check(std::abs(hz1 - hz0) / std::abs(hz0) < 1e-8, "DOPRI5 conserves axial angular momentum");
        check(long_run.accepted >= 20 && long_run.accepted < 200, "DOPRI5 adapts step size below max_step cap");
        check(long_run.h_max <= 30.0 + 1e-12 && long_run.h_min > 0.0, "DOPRI5 reported step range valid");
        const AdaptiveResult half_run = integrate_adaptive(p, 0.0, y0, 300.0, zero, opts);
        const StateVec dense_mid = dense_eval(long_run, 300.0, opts);
        const double dense_pos_err = std::sqrt(std::pow(dense_mid[0] - half_run.y[0], 2) +
                                                std::pow(dense_mid[1] - half_run.y[1], 2) +
                                                std::pow(dense_mid[2] - half_run.y[2], 2));
        check(dense_pos_err < 0.05, "DOPRI5 dense output matches separate integration");
    }
    // Nominal closed-loop ascent with navigation and sensors.
    {
        Scenario sc;
        const VehicleSpec v = VehicleSpec::notional_small_launcher();
        const WorldParams w = sample_world(20261225ULL, 0, UncertaintyConfig{});
        const SimResult a = simulate(sc, v, w, 20261225ULL, 0);
        const SimResult b = simulate(sc, v, w, 20261225ULL, 0);
        check(a.success, "nominal dispersed case reaches target orbit");
        check(a.payload_separated, "nominal case separates payload");
        check(a.events.size() >= 8, "nominal event sequence populated");
        check(a.perigee_alt > 220.0e3 && a.apogee_alt > 220.0e3 && a.apogee_alt < 380.0e3, "nominal orbit inside target box");
        check(a.max_nav_pos_error < 25.0 && a.max_nav_att_error < 0.1, "navigation stays bounded");
        check(a.rhs_evals == b.rhs_evals && a.perigee_alt == b.perigee_alt && a.max_nav_pos_error == b.max_nav_pos_error,
              "single-case replay is bitwise deterministic");
    }
#ifdef GNC_HAS_IPOPT
    // Closed-loop spectral insertion guidance (stages 1-2 classical corridor, stage 3
    // multi-phase pseudospectral OCP through Ipopt/MUMPS).
    {
        Scenario sc;
        const VehicleSpec v = VehicleSpec::notional_small_launcher();
        WorldParams w;  // ideal navigation, nominal world
        w.use_navigation = false;
        const SimResult r = simulate(sc, v, w, 1, 0, GuidanceLaw::Spectral);
        check(r.success, "spectral guidance reaches target orbit");
        check(r.payload_separated, "spectral mission separates payload");
        check(r.spectral_attempts >= 1 && r.spectral_successes >= 1, "spectral Ipopt solve succeeds");
        check(r.spectral_fallback_commands == 0, "spectral nominal run needs no classical fallback");
        check(r.perigee_alt > 220.0e3 && r.apogee_alt > 220.0e3 && r.apogee_alt < 380.0e3, "spectral orbit inside target box");
        check(std::abs(r.inclination_error_deg) < 2.0, "spectral plane inside tolerance");
    }
#endif
    // Monte Carlo outcomes do not depend on worker count.
    {
        Scenario sc;
        const VehicleSpec v = VehicleSpec::notional_small_launcher();
        const UncertaintyConfig unc;
        const auto r1 = run_monte_carlo(sc, v, unc, 3, 998877ULL, 1);
        const auto r4 = run_monte_carlo(sc, v, unc, 3, 998877ULL, 3);
        bool same = true;
        for (std::size_t i = 0; i < r1.runs.size(); ++i) {
            same = same && r1.runs[i].perigee_alt == r4.runs[i].perigee_alt &&
                   r1.runs[i].final_propellant == r4.runs[i].final_propellant &&
                   r1.runs[i].success == r4.runs[i].success;
        }
        check(same, "worker count does not change case outcomes");
    }

    if (failures == 0) std::cout << "all gnc tests passed\n";
    return failures == 0 ? 0 : 1;
}
