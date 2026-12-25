#include "simlab/gnc/lambert.hpp"

#include <algorithm>
#include <cmath>

namespace simlab::gnc {

namespace {
void stumpff(double z, double& C, double& S) {
    if (z > 1e-8) {
        const double sq = std::sqrt(z);
        C = (1.0 - std::cos(sq)) / z;
        S = (sq - std::sin(sq)) / (sq * z);
    } else if (z < -1e-8) {
        const double sq = std::sqrt(-z);
        C = (std::cosh(sq) - 1.0) / (-z);
        S = (std::sinh(sq) - sq) / (sq * (-z));
    } else {
        C = 0.5 - z / 24.0 + z * z / 720.0;
        S = 1.0 / 6.0 - z / 120.0 + z * z / 5040.0;
    }
}
}  // namespace

LambertResult lambert_solve(Vec3 r1, Vec3 r2, double tof, double mu, bool prograde) {
    LambertResult res;
    if (tof <= 0.0 || mu <= 0.0) return res;
    const double r1n = norm(r1), r2n = norm(r2);
    if (r1n < 1.0 || r2n < 1.0) return res;
    double cos_dnu = std::clamp(dot(r1, r2) / (r1n * r2n), -1.0, 1.0);
    double dnu = std::acos(cos_dnu);
    if (!prograde) dnu = kTwoPi - dnu;
    // The universal-variable formulation below is for the short way (A > 0).
    double sin_dnu = std::sin(dnu);
    if (std::abs(sin_dnu) < 1e-8) sin_dnu = sin_dnu >= 0.0 ? 1e-8 : -1e-8;
    const double denom = 1.0 - cos_dnu;
    if (denom < 1e-12) return res;
    const double A = sin_dnu * std::sqrt(r1n * r2n / denom);

    auto F = [&](double z) {
        double C, S;
        stumpff(z, C, S);
        if (C <= 0.0) return -1e300;
        const double y = r1n + r2n + A * (z * S - 1.0) / std::sqrt(C);
        if (y < 0.0) return -1e300;
        return std::pow(y / C, 1.5) * S + A * std::sqrt(y) - std::sqrt(mu) * tof;
    };

    double lo = -4.0 * kPi * kPi, hi = 4.0 * kPi * kPi;
    double flo = F(lo), fhi = F(hi);
    if (!(flo == flo) || !(fhi == fhi) || flo > 0.0 || fhi < 0.0) {
        // Scan for a sign change if the endpoint bracket failed.
        bool found = false;
        double prev_z = lo, prev_f = flo;
        for (int i = 1; i <= 200; ++i) {
            const double z = lo + (hi - lo) * static_cast<double>(i) / 200.0;
            const double f = F(z);
            if (f == f || f == f) {
                if (prev_f <= 0.0 && f >= 0.0) { lo = prev_z; hi = z; flo = prev_f; fhi = f; found = true; break; }
                prev_z = z; prev_f = f;
            }
        }
        if (!found) return res;
    }
    for (int it = 0; it < 100; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double fm = F(mid);
        res.iterations = it + 1;
        if (std::abs(fm) < 1e-7 || (hi - lo) < 1e-10) { lo = hi = mid; break; }
        if (fm < 0.0) { lo = mid; flo = fm; } else { hi = mid; fhi = fm; }
    }
    const double z = 0.5 * (lo + hi);
    double C, S;
    stumpff(z, C, S);
    const double y = r1n + r2n + A * (z * S - 1.0) / std::sqrt(C);
    if (y <= 0.0) return res;
    const double f = 1.0 - y / r1n;
    const double g = A * std::sqrt(y / mu);
    const double gdot = 1.0 - y / r2n;
    if (std::abs(g) < 1e-12) return res;
    res.v1 = (r2 - r1 * f) / g;
    res.v2 = (r2 * gdot - r1) / g;
    res.z = z;
    res.converged = std::abs(F(z)) < 1e-4 || (hi - lo) < 1e-9;
    return res;
}

}  // namespace simlab::gnc
