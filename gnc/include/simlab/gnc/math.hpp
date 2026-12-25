#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace simlab::gnc {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    constexpr Vec3() = default;
    constexpr Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    double& operator[](std::size_t i) { return i == 0 ? x : (i == 1 ? y : z); }
    double operator[](std::size_t i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

constexpr Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
constexpr Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
constexpr Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
constexpr Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
constexpr Vec3 operator*(double s, Vec3 a) { return a * s; }
constexpr Vec3 operator/(Vec3 a, double s) { return {a.x / s, a.y / s, a.z / s}; }
inline Vec3& operator+=(Vec3& a, Vec3 b) { a = a + b; return a; }
inline Vec3& operator-=(Vec3& a, Vec3 b) { a = a - b; return a; }
inline Vec3& operator*=(Vec3& a, double s) { a = a * s; return a; }
constexpr double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
constexpr Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm2(Vec3 a) { return dot(a, a); }
inline double norm(Vec3 a) { return std::sqrt(norm2(a)); }
inline Vec3 normalized(Vec3 a) {
    const double n = norm(a);
    return n > 0.0 ? a / n : Vec3{1.0, 0.0, 0.0};
}
inline Vec3 clamp_norm(Vec3 a, double max_norm) {
    const double n = norm(a);
    return n > max_norm ? a * (max_norm / n) : a;
}

struct Mat3 {
    std::array<double, 9> m{};  // row-major
    double& operator()(int r, int c) { return m[static_cast<std::size_t>(3 * r + c)]; }
    double operator()(int r, int c) const { return m[static_cast<std::size_t>(3 * r + c)]; }
    static Mat3 identity() { Mat3 a; a.m = {1, 0, 0, 0, 1, 0, 0, 0, 1}; return a; }
    static Mat3 diagonal(Vec3 d) { Mat3 a; a.m = {d.x, 0, 0, 0, d.y, 0, 0, 0, d.z}; return a; }
};

inline Vec3 operator*(const Mat3& a, Vec3 v) {
    return {a(0, 0) * v.x + a(0, 1) * v.y + a(0, 2) * v.z,
            a(1, 0) * v.x + a(1, 1) * v.y + a(1, 2) * v.z,
            a(2, 0) * v.x + a(2, 1) * v.y + a(2, 2) * v.z};
}
inline Mat3 operator*(const Mat3& a, const Mat3& b) {
    Mat3 c;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += a(i, k) * b(k, j);
            c(i, j) = s;
        }
    return c;
}
inline Mat3 transpose(const Mat3& a) {
    Mat3 t;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) t(i, j) = a(j, i);
    return t;
}
inline Mat3 skew(Vec3 v) {
    Mat3 a;
    a.m = {0, -v.z, v.y, v.z, 0, -v.x, -v.y, v.x, 0};
    return a;
}

struct Quat {
    double w = 1.0, x = 0.0, y = 0.0, z = 0.0;
    static Quat identity() { return {}; }
};

inline Quat operator*(const Quat& a, const Quat& b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
inline Quat conj(const Quat& q) { return {q.w, -q.x, -q.y, -q.z}; }
inline Quat normalized(const Quat& q) {
    const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return n > 0.0 ? Quat{q.w / n, q.x / n, q.y / n, q.z / n} : Quat::identity();
}
inline Mat3 quat_to_mat(const Quat& q_in) {
    const Quat q = normalized(q_in);
    const double xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const double xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const double wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    Mat3 r;
    r.m = {1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
           2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
           2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)};
    return r;
}
inline Quat quat_from_rotvec(Vec3 v) {
    const double a = norm(v);
    if (a < 1e-12) return normalized(Quat{1.0, 0.5 * v.x, 0.5 * v.y, 0.5 * v.z});
    const double s = std::sin(0.5 * a) / a;
    return {std::cos(0.5 * a), v.x * s, v.y * s, v.z * s};
}
inline Vec3 rotate(const Quat& q, Vec3 v) { return quat_to_mat(q) * v; }
inline Vec3 rotate_inv(const Quat& q, Vec3 v) { return transpose(quat_to_mat(q)) * v; }
inline Quat quat_dot(const Quat& q, Vec3 omega_body) {
    return {0.5 * (-q.x * omega_body.x - q.y * omega_body.y - q.z * omega_body.z),
            0.5 * (q.w * omega_body.x + q.y * omega_body.z - q.z * omega_body.y),
            0.5 * (q.w * omega_body.y - q.x * omega_body.z + q.z * omega_body.x),
            0.5 * (q.w * omega_body.z + q.x * omega_body.y - q.y * omega_body.x)};
}
inline Quat quat_from_two_vectors(Vec3 a, Vec3 b) {
    a = normalized(a); b = normalized(b);
    const double c = dot(a, b);
    if (c > 1.0 - 1e-14) return Quat::identity();
    if (c < -1.0 + 1e-14) {
        Vec3 axis = cross(a, Vec3{0.0, 0.0, 1.0});
        if (norm2(axis) < 1e-12) axis = cross(a, Vec3{0.0, 1.0, 0.0});
        return quat_from_rotvec(normalized(axis) * kPi);
    }
    const Vec3 axis = cross(a, b);
    return normalized(Quat{1.0 + c, axis.x, axis.y, axis.z});
}

struct OrbitElements {
    double a = 0.0;
    double e = 0.0;
    double i = 0.0;
    double raan = 0.0;
    double argp = 0.0;
    double nu = 0.0;
    double perigee_radius = 0.0;
    double apogee_radius = 0.0;
    double specific_energy = 0.0;
    bool valid = false;
};

inline OrbitElements orbital_elements(Vec3 r, Vec3 v, double mu) {
    OrbitElements o;
    const double rn = norm(r), vn2 = norm2(v);
    if (rn < 1.0) return o;
    const double energy = 0.5 * vn2 - mu / rn;
    const Vec3 h = cross(r, v);
    const double hn = norm(h);
    const Vec3 evec = (cross(v, h) / mu) - (r / rn);
    const double e = norm(evec);
    o.specific_energy = energy;
    o.e = e;
    if (energy >= 0.0 || hn < 1e-9) {
        o.valid = false;
        return o;
    }
    o.a = -mu / (2.0 * energy);
    o.perigee_radius = o.a * (1.0 - e);
    o.apogee_radius = o.a * (1.0 + e);
    o.i = std::acos(std::clamp(h.z / hn, -1.0, 1.0));
    const Vec3 nvec{-h.y, h.x, 0.0};
    const double nn = norm(nvec);
    if (nn > 1e-12) {
        o.raan = std::atan2(nvec.y, nvec.x);
        if (o.raan < 0.0) o.raan += kTwoPi;
        o.argp = std::atan2(dot(cross(nvec, evec), h) / hn, dot(nvec, evec));
        if (o.argp < 0.0) o.argp += kTwoPi;
    }
    if (e > 1e-10) {
        o.nu = std::atan2(dot(cross(evec, r), h) / hn, dot(evec, r));
        if (o.nu < 0.0) o.nu += kTwoPi;
    }
    o.valid = true;
    return o;
}

}  // namespace simlab::gnc
