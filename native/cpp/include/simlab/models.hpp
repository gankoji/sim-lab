#pragma once

#include <functional>
#include <string>
#include <vector>

#include "simlab/linalg.hpp"

namespace simlab {

using RHS = std::function<std::vector<double>(double, const std::vector<double>&)>;
using Jacobian = std::function<Matrix(double, const std::vector<double>&)>;
using Energy = std::function<double(const std::vector<double>&)>;

struct OdeModel {
    std::string name;
    int dim = 0;
    std::vector<double> y0;
    double t0 = 0.0;
    double t1 = 1.0;
    std::vector<double> t_eval;
    RHS rhs;
    Jacobian jac;
    Energy energy;  // empty => non-conservative / no drift check
};

/// Stiff Van der Pol oscillator: y'' - mu (1 - y1^2) y' + y1 = 0.
OdeModel make_vanderpol(double mu = 100.0);

/// Undamped simple pendulum: theta'' + (g/L) sin(theta) = 0.
OdeModel make_pendulum(double g = 9.81, double L = 1.0, double m = 1.0, double theta0 = 1.2);

}  // namespace simlab
