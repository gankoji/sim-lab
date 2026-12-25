#include "simlab/models.hpp"

#include <cmath>

namespace simlab {

namespace {

std::vector<double> linspace(double a, double b, int n) {
    std::vector<double> out(static_cast<std::size_t>(n > 0 ? n : 0), 0.0);
    if (n <= 0) return out;
    if (n == 1) {
        out[0] = a;
        return out;
    }
    const double step = (b - a) / static_cast<double>(n - 1);
    for (int i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = a + step * i;
    return out;
}

}  // namespace

OdeModel make_vanderpol(double mu) {
    OdeModel m;
    m.name = "Van der Pol (Stiff)";
    m.dim = 2;
    m.y0 = {2.0, 0.0};
    m.t0 = 0.0;
    m.t1 = 2.0 * mu;
    m.t_eval = linspace(m.t0, m.t1, 1000);
    m.rhs = [mu](double, const std::vector<double>& y) {
        const double y1 = y[0];
        const double y2 = y[1];
        return std::vector<double>{y2, mu * (1.0 - y1 * y1) * y2 - y1};
    };
    m.jac = [mu](double, const std::vector<double>& y) {
        const double y1 = y[0];
        const double y2 = y[1];
        Matrix j(2, 2, 0.0);
        j(0, 0) = 0.0;
        j(0, 1) = 1.0;
        j(1, 0) = -2.0 * mu * y1 * y2 - 1.0;
        j(1, 1) = mu * (1.0 - y1 * y1);
        return j;
    };
    // Non-conservative system: energy left empty so drift checks are skipped.
    return m;
}

OdeModel make_pendulum(double g, double L, double mass, double theta0) {
    OdeModel m;
    m.name = "Undamped Pendulum";
    m.dim = 2;
    m.y0 = {theta0, 0.0};
    m.t0 = 0.0;
    m.t1 = 60.0;
    m.t_eval = linspace(m.t0, m.t1, 1200);
    m.rhs = [g, L](double, const std::vector<double>& y) {
        return std::vector<double>{y[1], -(g / L) * std::sin(y[0])};
    };
    m.jac = [g, L](double, const std::vector<double>& y) {
        Matrix j(2, 2, 0.0);
        j(0, 0) = 0.0;
        j(0, 1) = 1.0;
        j(1, 0) = -(g / L) * std::cos(y[0]);
        j(1, 1) = 0.0;
        return j;
    };
    m.energy = [g, L, mass](const std::vector<double>& y) {
        const double theta = y[0];
        const double omega = y[1];
        const double kinetic = 0.5 * mass * (L * omega) * (L * omega);
        const double potential = mass * g * L * (1.0 - std::cos(theta));
        return kinetic + potential;
    };
    return m;
}

}  // namespace simlab
