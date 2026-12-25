#pragma once

#include "simlab/gnc/math.hpp"

namespace simlab::gnc {

struct LambertResult {
    Vec3 v1{};
    Vec3 v2{};
    double z = 0.0;
    double iterations = 0;
    bool converged = false;
};

// Universal-variable zero-revolution Lambert solver. The transfer angle is the
// short-way angle (< pi); `prograde` selects the direction about the reference z axis
// only for assigning the transfer geometry (inputs are inertial vectors).
LambertResult lambert_solve(Vec3 r1, Vec3 r2, double tof, double mu, bool prograde = true);

}  // namespace simlab::gnc
