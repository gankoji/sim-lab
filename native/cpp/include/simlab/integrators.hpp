#pragma once

#include <string>
#include <vector>

#include "simlab/models.hpp"

namespace simlab {

struct SolverStats {
    long long nfev = 0;
    long long njev = 0;
    long long nlu = 0;
    long long naccepted = 0;
    long long nrejected = 0;
};

struct Solution {
    std::vector<double> t;                     // accepted step timestamps
    std::vector<std::vector<double>> y;        // accepted step states
    std::vector<std::vector<double>> y_eval;   // solution sampled on model.t_eval
    SolverStats stats;
    double wall_ms = 0.0;
    bool success = true;
    std::string message;
};

/// Fixed-step classical 4th-order Runge-Kutta. Samples t_eval via cubic Hermite interpolation.
Solution rk4_fixed(const OdeModel& model, double dt);

/// Adaptive Dormand-Prince 5(4) with FSAL and Shampine quartic dense output.
Solution dopri5_adaptive(const OdeModel& model, double rtol, double atol);

/// Adaptive 2-stage Radau IIA (order 3, L-stable) with step-doubling error control.
Solution radau2_adaptive(const OdeModel& model, double rtol, double atol);

}  // namespace simlab
