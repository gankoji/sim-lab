#pragma once

#include <Eigen/Dense>

#include "simlab/gnc/math.hpp"

namespace simlab::gnc {

struct NavState {
    double t = 0.0;
    Vec3 r{}, v{}, omega{}, gyro_bias{}, accel_bias{};
    Quat q = Quat::identity();
    Vec3 pos_sigma{}, vel_sigma{};
    double last_nis = 0.0;
    int last_innovation_dim = 0;
    bool valid = false;
};

// 15-state error-state Kalman filter:
// [dp(3), dv(3), dtheta_body(3), dba(3), dbg(3)]
//
// Linear algebra uses Eigen3. Covariance updates use the Joseph form followed by
// symmetrisation and an eigenvalue floor, so round-off or extreme measurement
// histories cannot leave the covariance indefinite or divergent.
class ErrorStateKalmanFilter {
public:
    static constexpr int kN = 15;
    using Mat = Eigen::Matrix<double, kN, kN>;
    using Vec = Eigen::Matrix<double, kN, 1>;
    using Mat6xN = Eigen::Matrix<double, 6, kN>;
    using Vec6 = Eigen::Matrix<double, 6, 1>;

    void initialize(double t, Vec3 r, Vec3 v, Quat q, Vec3 omega, double sigma_pos, double sigma_vel,
                    double sigma_att, double sigma_ba, double sigma_bg, double sigma_ba_rw, double sigma_bg_rw,
                    double sigma_accel_noise, double sigma_gyro_noise);
    void predict(double dt, Vec3 f_meas_body, Vec3 omega_meas_body);
    bool update_gnss(Vec3 pos_meas, Vec3 vel_meas, double sigma_pos, double sigma_vel);
    bool update_star(Quat q_meas, double sigma_att);
    NavState state() const;

    const Mat& covariance() const { return P_; }
    double max_covariance_diagonal() const { return P_.diagonal().maxCoeff(); }
    bool healthy() const;
    // Reset covariance to a broad, measurements-compatible prior without reading truth.
    void inflate_covariance(double sigma_pos, double sigma_vel, double sigma_att, double sigma_ba, double sigma_bg);

private:
    bool apply_update(const Mat6xN& H, int rows, const Vec6& residual, const Vec6& Rdiag);
    void inject(const Vec& dx);
    bool regularize_covariance(bool clamp_eigenvalues = true);

    double t_ = 0.0;
    Vec3 r_{}, v_{}, omega_{}, bg_{}, ba_{};
    Quat q_ = Quat::identity();
    Mat P_ = Mat::Zero();
    double sigma_ba_rw_ = 0.0, sigma_bg_rw_ = 0.0, sigma_a_ = 0.0, sigma_g_ = 0.0;
    double last_nis_ = 0.0;
    int last_innovation_dim_ = 0;
    int updates_since_eigen_floor_ = 0;
};

}  // namespace simlab::gnc
