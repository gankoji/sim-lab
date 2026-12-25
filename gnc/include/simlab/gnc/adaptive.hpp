#pragma once

#include <array>
#include <string>
#include <vector>

#include "simlab/gnc/vehicle.hpp"

namespace simlab::gnc {

using StateVec = std::array<double, kTruthDim>;

struct AdaptiveOptions {
    double rtol = 1e-9;
    double atol = 1e-10;
    double min_step = 1e-10;
    double max_step = 0.02;
};

// Quartic dense-output polynomial for one accepted Dormand-Prince step.
struct DensePolynomial {
    double t0 = 0.0;
    double h = 0.0;
    StateVec y0{};
    StateVec y1{};
    std::array<std::array<double, 4>, kTruthDim> q{};

    StateVec eval(double t, double rtol, double atol) const;
};

struct AdaptiveResult {
    bool success = true;
    std::string message;
    StateVec y{};
    double t_reached = 0.0;
    std::vector<DensePolynomial> segments;
    long long nfev = 0;
    long long accepted = 0;
    long long rejected = 0;
    double h_min = 0.0;
    double h_max = 0.0;
};

// Integrate the truth plant from t0 to t1 with a held actuator command using
// Dormand-Prince 5(4), FSAL, adaptive error control and Shampine quartic dense output.
AdaptiveResult integrate_adaptive(const Plant& plant, double t0, const StateVec& y0, double t1,
                                  const ActuatorCommand& cmd, const AdaptiveOptions& opts);

StateVec dense_eval(const AdaptiveResult& result, double t, const AdaptiveOptions& opts);

}  // namespace simlab::gnc
