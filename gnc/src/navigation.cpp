#include "simlab/gnc/navigation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "simlab/gnc/vehicle.hpp"

namespace simlab::gnc {

namespace {
constexpr double kCovFloor = 1e-14;
constexpr double kCovCeiling = 1e12;

Eigen::Matrix3d mat3_to_eigen(const Mat3& m) {
    Eigen::Matrix3d r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r(i, j) = m(i, j);
    return r;
}

Eigen::Matrix3d skew_eigen(Vec3 v) {
    Eigen::Matrix3d s;
    s << 0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0;
    return s;
}

Eigen::Vector3d vec3_to_eigen(Vec3 v) { return Eigen::Vector3d(v.x, v.y, v.z); }
Vec3 eigen_to_vec3(const Eigen::Vector3d& v) { return Vec3{v(0), v(1), v(2)}; }

bool finite_vec3(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
}  // namespace

void ErrorStateKalmanFilter::initialize(double t, Vec3 r, Vec3 v, Quat q, Vec3 omega,
                                        double sigma_pos, double sigma_vel, double sigma_att,
                                        double sigma_ba, double sigma_bg, double sigma_ba_rw,
                                        double sigma_bg_rw, double sigma_accel_noise,
                                        double sigma_gyro_noise) {
    t_ = t; r_ = r; v_ = v; q_ = normalized(q); omega_ = omega; bg_ = {}; ba_ = {};
    sigma_ba_rw_ = sigma_ba_rw; sigma_bg_rw_ = sigma_bg_rw;
    sigma_a_ = sigma_accel_noise; sigma_g_ = sigma_gyro_noise;
    P_.setZero();
    for (int i = 0; i < 3; ++i) {
        P_(i, i) = sigma_pos * sigma_pos;
        P_(3 + i, 3 + i) = sigma_vel * sigma_vel;
        P_(6 + i, 6 + i) = sigma_att * sigma_att;
        P_(9 + i, 9 + i) = sigma_ba * sigma_ba;
        P_(12 + i, 12 + i) = sigma_bg * sigma_bg;
    }
    last_nis_ = 0.0;
    last_innovation_dim_ = 0;
    updates_since_eigen_floor_ = 0;
}

void ErrorStateKalmanFilter::predict(double dt, Vec3 f_meas_body, Vec3 omega_meas_body) {
    const Vec3 f = f_meas_body - ba_;
    const Vec3 w = omega_meas_body - bg_;
    const Mat3 R = quat_to_mat(q_);
    const double rn = std::max(norm(r_), 1.0);
    const Vec3 g = r_ * (-kMuEarth / (rn * rn * rn));
    const Vec3 a_i = g + R * f;

    r_ += v_ * dt + a_i * (0.5 * dt * dt);
    v_ += a_i * dt;
    q_ = normalized(q_ * quat_from_rotvec(w * dt));
    omega_ = w;
    t_ += dt;

    Mat F = Mat::Zero();
    for (int i = 0; i < 3; ++i) {
        F(i, 3 + i) = 1.0;
        F(6 + i, 12 + i) = -1.0;
    }
    const double r3 = rn * rn * rn;
    const double r5 = r3 * rn * rn;
    Eigen::Matrix3d G = -kMuEarth * (Eigen::Matrix3d::Identity() / r3 - 3.0 * (vec3_to_eigen(r_) * vec3_to_eigen(r_).transpose()) / r5);
    const Eigen::Matrix3d Re = mat3_to_eigen(R);
    const Eigen::Matrix3d Rf = Re * skew_eigen(f);
    const Eigen::Matrix3d Wx = skew_eigen(w);

    F.block<3, 3>(3, 0) = G;
    F.block<3, 3>(3, 6) = -Rf;
    F.block<3, 3>(3, 9) = -Re;
    F.block<3, 3>(6, 6) = -Wx;

    Mat Phi = Mat::Identity() + F * dt;
    Mat Pn = Phi * P_ * Phi.transpose();
    for (int i = 0; i < 3; ++i) {
        Pn(i, i) += 1e-12;
        Pn(3 + i, 3 + i) += (sigma_a_ * dt) * (sigma_a_ * dt);
        Pn(6 + i, 6 + i) += (sigma_g_ * dt) * (sigma_g_ * dt);
        Pn(9 + i, 9 + i) += sigma_ba_rw_ * sigma_ba_rw_ * dt;
        Pn(12 + i, 12 + i) += sigma_bg_rw_ * sigma_bg_rw_ * dt;
    }
    Pn = 0.5 * (Pn + Pn.transpose());
    P_ = Pn;
    // Predictive covariance propagation preserves positive semidefiniteness in exact
    // arithmetic; a cheap symmetry/diagonal check is sufficient at IMU rate. The full
    // eigenvalue floor runs only after measurement updates.
    if (!regularize_covariance(false)) {
        P_ = Mat::Identity() * 1e6;
    }
}

bool ErrorStateKalmanFilter::regularize_covariance(bool clamp_eigenvalues) {
    if (!P_.allFinite()) return false;
    P_ = 0.5 * (P_ + P_.transpose());
    bool abnormal_diagonal = false;
    for (int i = 0; i < kN; ++i) {
        if (!std::isfinite(P_(i, i)) || P_(i, i) > kCovCeiling) return false;
        if (P_(i, i) < kCovFloor) abnormal_diagonal = true;
    }
    if (!clamp_eigenvalues) {
        for (int i = 0; i < kN; ++i) if (P_(i, i) < kCovFloor) P_(i, i) = kCovFloor;
        return true;
    }
    // Full symmetric eigensolve is comparatively expensive; run it only when the
    // diagonal is abnormal or periodically as a numerical hygiene pass. Joseph-form
    // updates are already positive semidefinite in exact arithmetic.
    ++updates_since_eigen_floor_;
    if (!abnormal_diagonal && updates_since_eigen_floor_ < 64) {
        for (int i = 0; i < kN; ++i) if (P_(i, i) < kCovFloor) P_(i, i) = kCovFloor;
        return true;
    }
    updates_since_eigen_floor_ = 0;
    Eigen::SelfAdjointEigenSolver<Mat> es(P_);
    if (es.info() != Eigen::Success) return false;
    Eigen::Matrix<double, kN, 1> ev = es.eigenvalues();
    bool changed = false;
    for (int i = 0; i < kN; ++i) {
        if (!std::isfinite(ev(i))) return false;
        if (ev(i) < kCovFloor) { ev(i) = kCovFloor; changed = true; }
        if (ev(i) > kCovCeiling) { ev(i) = kCovCeiling; changed = true; }
    }
    if (changed) {
        P_ = es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
        P_ = 0.5 * (P_ + P_.transpose());
    }
    return P_.allFinite();
}

void ErrorStateKalmanFilter::inject(const Vec& dx) {
    r_ += Vec3{dx(0), dx(1), dx(2)};
    v_ += Vec3{dx(3), dx(4), dx(5)};
    q_ = normalized(q_ * quat_from_rotvec(Vec3{dx(6), dx(7), dx(8)}));
    ba_ += Vec3{dx(9), dx(10), dx(11)};
    bg_ += Vec3{dx(12), dx(13), dx(14)};
}

bool ErrorStateKalmanFilter::apply_update(const Mat6xN& H, int rows, const Vec6& residual, const Vec6& Rdiag) {
    Eigen::Matrix<double, 6, 6> S = H * P_ * H.transpose();
    for (int k = 0; k < 6; ++k) {
        if (k < rows) S(k, k) += Rdiag(k) * Rdiag(k) + 1e-16;
        else S(k, k) = 1.0;
    }
    for (int k = 0; k < 6; ++k)
        for (int l = 0; l < k; ++l) S(k, l) = S(l, k) = 0.5 * (S(k, l) + S(l, k));
    Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt(S);
    if (ldlt.info() != Eigen::Success || !S.allFinite()) return false;
    const Vec dx = P_ * H.transpose() * ldlt.solve(residual);

    // Normalised innovation squared before injection, for consistency diagnostics.
    const Vec6 SinvRes = ldlt.solve(residual);
    last_nis_ = residual.head(rows).dot(SinvRes.head(rows));
    last_innovation_dim_ = rows;

    // K = P H^T S^-1, computed as (S^-1 H P)^T since P is symmetric.
    const Eigen::Matrix<double, 6, kN> HP = H * P_;
    const Eigen::Matrix<double, 6, kN> S_inv_HP = ldlt.solve(HP);
    const Eigen::Matrix<double, kN, 6> K = S_inv_HP.transpose();
    const Mat IKH = Mat::Identity() - K * H;
    Eigen::Matrix<double, 6, 6> R = Eigen::Matrix<double, 6, 6>::Zero();
    for (int k = 0; k < rows; ++k) R(k, k) = Rdiag(k) * Rdiag(k);
    Mat Pn = IKH * P_ * IKH.transpose() + K * R * K.transpose();
    P_ = 0.5 * (Pn + Pn.transpose());
    if (!regularize_covariance()) return false;
    inject(dx);
    return finite_vec3(r_) && finite_vec3(v_) && finite_vec3(ba_) && finite_vec3(bg_) &&
           std::isfinite(q_.w) && std::isfinite(q_.x) && std::isfinite(q_.y) && std::isfinite(q_.z);
}

bool ErrorStateKalmanFilter::update_gnss(Vec3 pos_meas, Vec3 vel_meas, double sigma_pos, double sigma_vel) {
    Mat6xN H = Mat6xN::Zero();
    H.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
    H.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity();
    const Vec3 dp = pos_meas - r_;
    const Vec3 dv = vel_meas - v_;
    Vec6 res;
    res << dp.x, dp.y, dp.z, dv.x, dv.y, dv.z;
    Vec6 R;
    R << sigma_pos, sigma_pos, sigma_pos, sigma_vel, sigma_vel, sigma_vel;
    return apply_update(H, 6, res, R);
}

bool ErrorStateKalmanFilter::update_star(Quat q_meas, double sigma_att) {
    Quat dq = conj(q_) * q_meas;
    if (dq.w < 0.0) dq = {-dq.w, -dq.x, -dq.y, -dq.z};
    const double n = std::sqrt(dq.w * dq.w + dq.x * dq.x + dq.y * dq.y + dq.z * dq.z);
    if (!(n > 0.0)) return false;
    dq.w /= n; dq.x /= n; dq.y /= n; dq.z /= n;
    const double sgn = dq.w >= 0.0 ? 1.0 : -1.0;
    const double scale = 2.0 * sgn;
    Mat6xN H = Mat6xN::Zero();
    H.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity();
    Vec6 res = Vec6::Zero();
    res << scale * dq.x, scale * dq.y, scale * dq.z, 0.0, 0.0, 0.0;
    Vec6 R = Vec6::Ones();
    R.head<3>().setConstant(sigma_att);
    return apply_update(H, 3, res, R);
}

bool ErrorStateKalmanFilter::healthy() const {
    if (!finite_vec3(r_) || !finite_vec3(v_) || !finite_vec3(omega_) || !finite_vec3(ba_) || !finite_vec3(bg_)) return false;
    if (!std::isfinite(q_.w) || !std::isfinite(q_.x) || !std::isfinite(q_.y) || !std::isfinite(q_.z)) return false;
    if (!P_.allFinite() || P_.diagonal().maxCoeff() > 1e10) return false;
    return P_.diagonal().minCoeff() > -1e-10;
}

void ErrorStateKalmanFilter::inflate_covariance(double sigma_pos, double sigma_vel, double sigma_att,
                                               double sigma_ba, double sigma_bg) {
    P_.setZero();
    for (int i = 0; i < 3; ++i) {
        P_(i, i) = sigma_pos * sigma_pos;
        P_(3 + i, 3 + i) = sigma_vel * sigma_vel;
        P_(6 + i, 6 + i) = sigma_att * sigma_att;
        P_(9 + i, 9 + i) = sigma_ba * sigma_ba;
        P_(12 + i, 12 + i) = sigma_bg * sigma_bg;
    }
}

NavState ErrorStateKalmanFilter::state() const {
    NavState s;
    s.t = t_; s.r = r_; s.v = v_; s.q = normalized(q_); s.omega = omega_ - bg_;
    s.gyro_bias = bg_; s.accel_bias = ba_;
    s.pos_sigma = {std::sqrt(std::max(0.0, P_(0, 0))), std::sqrt(std::max(0.0, P_(1, 1))), std::sqrt(std::max(0.0, P_(2, 2)))};
    s.vel_sigma = {std::sqrt(std::max(0.0, P_(3, 3))), std::sqrt(std::max(0.0, P_(4, 4))), std::sqrt(std::max(0.0, P_(5, 5)))};
    s.last_nis = last_nis_;
    s.last_innovation_dim = last_innovation_dim_;
    s.valid = healthy();
    return s;
}

}  // namespace simlab::gnc
