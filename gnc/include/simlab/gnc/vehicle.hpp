#pragma once

#include <array>

#include "simlab/gnc/math.hpp"

namespace simlab::gnc {

constexpr double kMuEarth = 3.986004418e14;
constexpr double kReEarth = 6378137.0;
constexpr double kJ2 = 1.08262668e-3;
constexpr double kEarthRate = 7.2921150e-5;
constexpr double kG0 = 9.80665;

struct StageSpec {
    double dry_mass = 0.0;        // kg
    double prop_mass = 0.0;       // kg
    double isp = 300.0;           // s
    double thrust = 1000.0;       // N at full throttle
    double dry_x = 0.0;           // body-x station of dry-stage CG, m from datum
    double tank_x = 0.0;          // body-x station of propellant CG, m
    double dry_inertia_xx = 1.0;  // kg m^2 of dry stage about its own CG
    double dry_inertia_yy = 10.0;
    double dry_inertia_zz = 10.0;
    double prop_inertia_xx = 0.5; // kg m^2 of full propellant about its own CG
    double prop_inertia_yy = 2.0;
    double prop_inertia_zz = 2.0;
    double separation_delay = 0.6; // s from engine stop to jettison
    double ignition_delay = 0.25;  // s from jettison to next ignition
    bool burns_to_depletion = true;
};

struct FinSpec {
    double area = 0.18;          // m^2 per controlled axis reference area
    double cl_delta = 2.0;       // per rad
    double delta_max = 0.30;     // rad
    double x = 9.6;              // body-x station of fin centre of pressure, m
};

struct AeroSpec {
    double ref_area = 0.9;       // m^2
    double cd = 0.45;
    double cn = 1.8;             // weathercock normal-force coefficient
    double x_cp = 8.8;           // body-x station of aerodynamic centre, m
};

struct VehicleSpec {
    int stage_count = 3;
    std::array<StageSpec, 3> stages{};
    double payload_mass = 12.0;
    double payload_x = 0.5;
    std::array<double, 3> payload_inertia{0.15, 0.20, 0.25};
    double rcs_prop_mass = 8.0;
    double rcs_x = 0.8;
    double rcs_isp = 220.0;
    double rcs_torque_max = 20.0;  // N m per axis
    double rcs_lever = 1.2;        // effective moment arm for propellant accounting, m
    double max_engine_misalignment = 0.001;  // rad, world perturbed
    FinSpec fins;
    AeroSpec aero;

    static VehicleSpec notional_small_launcher();
};

struct WorldParams {
    std::array<double, 3> thrust_scale{1.0, 1.0, 1.0};
    std::array<double, 3> isp_scale{1.0, 1.0, 1.0};
    double mass_scale = 1.0;
    double drag_scale = 1.0;
    double normal_scale = 1.0;
    double density_scale = 1.0;
    double cp_shift = 0.0;            // m added to aero x_cp
    double fin_effectiveness = 1.0;
    double rcs_torque_scale = 1.0;
    double wind_east = 0.0;           // m/s, co-rotating wind magnitude
    std::array<double, 3> engine_misalign_y{0.0, 0.0, 0.0}; // rad
    std::array<double, 3> engine_misalign_z{0.0, 0.0, 0.0};
    // Sensor/error switches. Zero noise/bias gives the ideal-navigation limit.
    bool use_navigation = true;
    bool use_sensors = true;
    double imu_accel_bias = 0.0;
    double imu_gyro_bias = 0.0;
    double imu_accel_noise = 0.0;
    double imu_gyro_noise = 0.0;
    double gnss_pos_noise = 0.0;
    double gnss_vel_noise = 0.0;
    double star_noise = 0.0;
    double initial_tilt_y = 0.0;      // rad, rotation about body y
    double initial_tilt_z = 0.0;      // rad, rotation about body z
    std::array<double, 3> initial_omega{0.0, 0.0, 0.0};
    double separation_tipoff = 0.0;   // rad/s per axis
};

// Integrated truth vector: [r(3), v(3), q(4), omega(3), active_prop, rcs_prop]
constexpr int kTruthDim = 16;

struct TruthState {
    Vec3 r, v, omega;
    Quat q;
    double active_prop = 0.0;
    double rcs_prop = 0.0;

    static TruthState from_array(const std::array<double, kTruthDim>& y);
    std::array<double, kTruthDim> to_array() const;
};

struct MassProperties {
    double mass = 0.0;
    double cg_x = 0.0;
    Vec3 inertia{0.0, 0.0, 0.0};  // diagonal in body axes about total CG
};

struct ActuatorCommand {
    double throttle = 0.0;  // 0..1, clipped by engine model
    Vec3 torque_body{0.0, 0.0, 0.0};
};

struct ActuatorState {
    Vec3 fin_torque_body{0.0, 0.0, 0.0};
    Vec3 rcs_torque_body{0.0, 0.0, 0.0};
    Vec3 fin_force_body{0.0, 0.0, 0.0};
    double fin_authority = 0.0;  // N m available on pitch/yaw
    double rcs_prop_flow = 0.0;  // kg/s
};

struct Plant {
    VehicleSpec vehicle;
    WorldParams world;
    int active_stage = 0;
    std::array<bool, 3> attached{false, false, false};

    Plant(const VehicleSpec& v, const WorldParams& w);

    double fully_fueled_prop(int stage) const;
    double dry_mass(int stage) const;
    MassProperties mass_properties(const TruthState& s) const;
    double density(double altitude_m) const;
    double speed_of_sound(double altitude_m) const;
    ActuatorState allocate_actuators(const TruthState& s, const MassProperties& mp,
                                     const ActuatorCommand& cmd) const;
    std::array<double, kTruthDim> derivative(double t, const std::array<double, kTruthDim>& y,
                                             const ActuatorCommand& cmd) const;
    std::array<double, kTruthDim> derivative_impulse(double t, const std::array<double, kTruthDim>& y,
                                                     const ActuatorCommand& cmd) const;
};

}  // namespace simlab::gnc
