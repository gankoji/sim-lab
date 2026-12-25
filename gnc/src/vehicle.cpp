#include "simlab/gnc/vehicle.hpp"

#include <algorithm>
#include <cmath>

namespace simlab::gnc {

VehicleSpec VehicleSpec::notional_small_launcher() {
    VehicleSpec v;
    v.stage_count = 3;
    v.stages[0] = StageSpec{55.0, 720.0, 255.0, 20000.0, 4.0, 4.0, 18.0, 2600.0, 2600.0, 40.0, 500.0, 500.0, 0.6, 0.25, true};
    v.stages[1] = StageSpec{24.0, 320.0, 295.0, 8000.0, 7.0, 7.0, 6.0, 420.0, 420.0, 12.0, 80.0, 80.0, 0.6, 0.25, true};
    v.stages[2] = StageSpec{7.0, 240.0, 325.0, 3700.0, 9.0, 9.0, 1.2, 38.0, 38.0, 2.0, 5.0, 5.0, 0.6, 0.25, false};
    v.payload_mass = 12.0;
    v.payload_x = 10.5;
    v.payload_inertia = {0.15, 0.20, 0.25};
    v.rcs_prop_mass = 8.0;
    v.rcs_x = 10.0;
    v.rcs_isp = 220.0;
    v.rcs_torque_max = 80.0;
    v.rcs_lever = 1.4;
    v.max_engine_misalignment = 0.001;
    v.fins = FinSpec{0.80, 2.4, 0.45, 0.5};
    v.aero = AeroSpec{0.9, 0.45, 0.35, 1.4};
    return v;
}

TruthState TruthState::from_array(const std::array<double, kTruthDim>& y) {
    TruthState s;
    s.r = {y[0], y[1], y[2]};
    s.v = {y[3], y[4], y[5]};
    s.q = normalized(Quat{y[6], y[7], y[8], y[9]});
    s.omega = {y[10], y[11], y[12]};
    s.active_prop = y[13];
    s.rcs_prop = y[14];
    return s;
}

std::array<double, kTruthDim> TruthState::to_array() const {
    return {r.x, r.y, r.z, v.x, v.y, v.z, q.w, q.x, q.y, q.z,
            omega.x, omega.y, omega.z, active_prop, rcs_prop, 0.0};
}

Plant::Plant(const VehicleSpec& v, const WorldParams& w) : vehicle(v), world(w) {
    active_stage = 0;
    attached = {false, false, false};
    for (int i = 0; i < std::min(3, vehicle.stage_count); ++i) attached[static_cast<std::size_t>(i)] = true;
}

double Plant::fully_fueled_prop(int stage) const {
    return vehicle.stages[static_cast<std::size_t>(stage)].prop_mass * world.mass_scale;
}

double Plant::dry_mass(int stage) const {
    return vehicle.stages[static_cast<std::size_t>(stage)].dry_mass * world.mass_scale;
}

MassProperties Plant::mass_properties(const TruthState& s) const {
    struct Comp { double m; double x; Vec3 own; };
    std::array<Comp, 10> comps{};
    int n = 0;
    const double ms = world.mass_scale;
    comps[static_cast<std::size_t>(n++)] = {vehicle.payload_mass * ms, vehicle.payload_x,
                                             Vec3{vehicle.payload_inertia[0], vehicle.payload_inertia[1], vehicle.payload_inertia[2]} * ms};
    if (s.rcs_prop > 0.0)
        comps[static_cast<std::size_t>(n++)] = {s.rcs_prop, vehicle.rcs_x, Vec3{}};
    for (int i = 0; i < std::min(3, vehicle.stage_count); ++i) {
        if (!attached[static_cast<std::size_t>(i)]) continue;
        const auto& st = vehicle.stages[static_cast<std::size_t>(i)];
        comps[static_cast<std::size_t>(n++)] = {st.dry_mass * ms, st.dry_x,
                                                 Vec3{st.dry_inertia_xx, st.dry_inertia_yy, st.dry_inertia_zz} * ms};
        double prop = 0.0;
        if (i == active_stage) prop = std::max(0.0, s.active_prop);
        else if (i > active_stage) prop = st.prop_mass * ms;
        if (prop > 0.0) {
            const double frac = st.prop_mass > 0.0 ? prop / (st.prop_mass * ms) : 0.0;
            comps[static_cast<std::size_t>(n++)] = {prop, st.tank_x,
                                                     Vec3{st.prop_inertia_xx, st.prop_inertia_yy, st.prop_inertia_zz} * ms * frac};
        }
    }
    MassProperties mp;
    for (int i = 0; i < n; ++i) mp.mass += comps[static_cast<std::size_t>(i)].m;
    if (mp.mass <= 0.0) return mp;
    double mx = 0.0;
    for (int i = 0; i < n; ++i) mx += comps[static_cast<std::size_t>(i)].m * comps[static_cast<std::size_t>(i)].x;
    mp.cg_x = mx / mp.mass;
    Vec3 I{};
    for (int i = 0; i < n; ++i) {
        const auto& c = comps[static_cast<std::size_t>(i)];
        const double d = c.x - mp.cg_x;
        I.x += c.own.x;
        I.y += c.own.y + c.m * d * d;
        I.z += c.own.z + c.m * d * d;
    }
    mp.inertia = I;
    return mp;
}

double Plant::density(double altitude_m) const {
    static constexpr double alt_km[] = {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 100, 110, 120, 150};
    static constexpr double rho[] = {1.225, 0.7364, 0.4135, 0.1948, 0.08891, 0.04008, 0.01841, 0.008463, 0.003996,
                                     0.001966, 0.001027, 5.68e-4, 3.097e-4, 1.632e-4, 8.283e-5, 4.0e-5, 1.846e-5,
                                     8.0e-6, 3.416e-6, 5.604e-7, 9.708e-8, 2.222e-8, 2.076e-9};
    constexpr int n = static_cast<int>(sizeof(alt_km) / sizeof(alt_km[0]));
    const double h = altitude_m / 1000.0;
    if (h <= alt_km[0]) return rho[0] * world.density_scale;
    if (h >= alt_km[n - 1]) return 0.0;
    int hi = 1;
    while (hi < n && h > alt_km[hi]) ++hi;
    const double h0 = alt_km[hi - 1], h1 = alt_km[hi];
    const double w = (h - h0) / (h1 - h0);
    return std::exp((1.0 - w) * std::log(rho[hi - 1]) + w * std::log(rho[hi])) * world.density_scale;
}

double Plant::speed_of_sound(double altitude_m) const {
    const double h = std::clamp(altitude_m, 0.0, 100000.0);
    if (h < 11000.0) return 340.3 - 0.0041 * h;
    if (h < 25000.0) return 295.1;
    if (h < 47000.0) return 295.1 + 0.0015 * (h - 25000.0);
    return 300.0;
}

ActuatorState Plant::allocate_actuators(const TruthState& s, const MassProperties& mp,
                                        const ActuatorCommand& cmd) const {
    ActuatorState out;
    const Vec3 v_air = cross(Vec3{0.0, 0.0, kEarthRate}, s.r);
    const Vec3 east = normalized(cross(Vec3{0.0, 0.0, 1.0}, s.r));
    const Vec3 v_rel_i = s.v - v_air - east * world.wind_east;
    const Vec3 v_b = rotate_inv(s.q, v_rel_i);
    const double speed = norm(v_b);
    const double altitude = norm(s.r) - kReEarth;
    const double rho = density(altitude);
    const double qbar = 0.5 * rho * speed * speed;

    Vec3 desired = cmd.torque_body;
    if (!(desired.x == desired.x) || !(desired.y == desired.y) || !(desired.z == desired.z)) desired = {};
    Vec3 fin_t{};
    Vec3 fin_f{};
    const double lever = vehicle.fins.x - mp.cg_x;
    if (active_stage < 2 && std::abs(lever) > 0.05 && qbar > 0.0) {
        const double cap = qbar * vehicle.fins.area * vehicle.fins.cl_delta * world.fin_effectiveness;
        const double authority = cap * vehicle.fins.delta_max * std::abs(lever);
        out.fin_authority = authority;
        if (authority > 1e-9) {
            Vec3 lat = clamp_norm(Vec3{0.0, desired.y, desired.z}, authority);
            fin_t = {0.0, lat.y, lat.z};
            fin_f = {0.0, fin_t.z / lever, -fin_t.y / lever};
        }
    }
    Vec3 rcs_des = {desired.x, desired.y - fin_t.y, desired.z - fin_t.z};
    const double rcs_cap = vehicle.rcs_torque_max * world.rcs_torque_scale;
    Vec3 rcs_t = {std::clamp(rcs_des.x, -rcs_cap, rcs_cap),
                  std::clamp(rcs_des.y, -rcs_cap, rcs_cap),
                  std::clamp(rcs_des.z, -rcs_cap, rcs_cap)};
    double flow = 0.0;
    if (s.rcs_prop > 0.0) {
        flow = (std::abs(rcs_t.x) + std::abs(rcs_t.y) + std::abs(rcs_t.z)) /
               (vehicle.rcs_lever * vehicle.rcs_isp * kG0);
    } else {
        rcs_t = {};
        flow = 0.0;
    }
    out.fin_torque_body = fin_t;
    out.fin_force_body = fin_f;
    out.rcs_torque_body = rcs_t;
    out.rcs_prop_flow = flow;
    return out;
}

std::array<double, kTruthDim> Plant::derivative(double /*t*/, const std::array<double, kTruthDim>& y,
                                                const ActuatorCommand& cmd) const {
    TruthState s = TruthState::from_array(y);
    s.active_prop = std::max(0.0, s.active_prop);
    s.rcs_prop = std::max(0.0, s.rcs_prop);
    const MassProperties mp = mass_properties(s);
    const ActuatorState act = allocate_actuators(s, mp, cmd);

    const double rn = norm(s.r);
    const double alt = rn - kReEarth;
    Vec3 g = s.r * (-kMuEarth / (rn * rn * rn));
    if (rn > kReEarth * 0.5) {
        const double k = -1.5 * kJ2 * kMuEarth * kReEarth * kReEarth / std::pow(rn, 5);
        const double z2r2 = (s.r.z * s.r.z) / (rn * rn);
        g += Vec3{s.r.x * k * (1.0 - 5.0 * z2r2), s.r.y * k * (1.0 - 5.0 * z2r2), s.r.z * k * (3.0 - 5.0 * z2r2)};
    }

    const Vec3 east = normalized(cross(Vec3{0.0, 0.0, 1.0}, s.r));
    const Vec3 v_rel_i = s.v - cross(Vec3{0.0, 0.0, kEarthRate}, s.r) - east * world.wind_east;
    const Vec3 v_b = rotate_inv(s.q, v_rel_i);
    const double speed = norm(v_b);
    const double rho = density(alt);
    const double qbar = 0.5 * rho * speed * speed;

    Vec3 force_b = act.fin_force_body;
    Vec3 torque_b = act.fin_torque_body;
    const double lever_cp = (vehicle.aero.x_cp + world.cp_shift) - mp.cg_x;
    if (qbar > 1e-8 && speed > 0.1) {
        const Vec3 r_cp{lever_cp, 0.0, 0.0};
        const Vec3 v_cp = v_b + cross(s.omega, r_cp);
        const Vec3 vhat = v_cp / std::max(norm(v_cp), 0.1);
        Vec3 f_aero = vhat * (-qbar * vehicle.aero.ref_area * vehicle.aero.cd * world.drag_scale);
        Vec3 lat_vel{0.0, v_cp.y, v_cp.z};
        f_aero += lat_vel * (-qbar * vehicle.aero.ref_area * vehicle.aero.cn * world.normal_scale / std::max(speed, 1.0));
        force_b += f_aero;
        torque_b += cross(r_cp, f_aero);
    }

    double thrust_mag = 0.0;
    double isp_eff = 0.0;
    Vec3 engine_force_b{};
    if (active_stage >= 0 && active_stage < vehicle.stage_count &&
        attached[static_cast<std::size_t>(active_stage)] && s.active_prop > 0.0) {
        const auto& st = vehicle.stages[static_cast<std::size_t>(active_stage)];
        const double throttle = std::clamp(cmd.throttle, 0.0, 1.0);
        thrust_mag = st.thrust * world.thrust_scale[static_cast<std::size_t>(active_stage)] * throttle;
        isp_eff = st.isp * world.isp_scale[static_cast<std::size_t>(active_stage)];
        const Vec3 dir = normalized(Vec3{1.0, world.engine_misalign_y[static_cast<std::size_t>(active_stage)],
                                         world.engine_misalign_z[static_cast<std::size_t>(active_stage)]});
        engine_force_b = dir * thrust_mag;
        force_b += engine_force_b;
        const double lever_eng = (vehicle.fins.x + 0.25) - mp.cg_x;
        torque_b += cross(Vec3{lever_eng, 0.0, 0.0}, engine_force_b);
    }
    torque_b += act.rcs_torque_body;

    const Vec3 force_i = rotate(s.q, force_b);
    const Vec3 a = g + force_i / mp.mass;
    const Vec3 I = mp.inertia;
    const Vec3 gyro = cross(s.omega, Vec3{I.x * s.omega.x, I.y * s.omega.y, I.z * s.omega.z});
    const Vec3 alpha{(torque_b.x - gyro.x) / std::max(I.x, 1e-6),
                     (torque_b.y - gyro.y) / std::max(I.y, 1e-6),
                     (torque_b.z - gyro.z) / std::max(I.z, 1e-6)};
    const Quat qd = quat_dot(s.q, s.omega);

    double prop_dot = 0.0;
    if (thrust_mag > 0.0 && isp_eff > 0.0) prop_dot = -thrust_mag / (isp_eff * kG0);

    std::array<double, kTruthDim> dy{};
    dy[0] = s.v.x; dy[1] = s.v.y; dy[2] = s.v.z;
    dy[3] = a.x; dy[4] = a.y; dy[5] = a.z;
    dy[6] = qd.w; dy[7] = qd.x; dy[8] = qd.y; dy[9] = qd.z;
    dy[10] = alpha.x; dy[11] = alpha.y; dy[12] = alpha.z;
    dy[13] = prop_dot;
    dy[14] = -act.rcs_prop_flow;
    dy[15] = 0.0;
    return dy;
}

}  // namespace simlab::gnc
