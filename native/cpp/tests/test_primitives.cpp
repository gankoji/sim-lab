#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "simlab/chebyshev.hpp"
#include "simlab/integrators.hpp"
#include "simlab/linalg.hpp"
#include "simlab/models.hpp"

using namespace simlab;

namespace {

int failures = 0;

void check(bool ok, const std::string& name) {
    if (ok) {
        std::cout << "[PASS] " << name << "\n";
    } else {
        std::cout << "[FAIL] " << name << "\n";
        ++failures;
    }
}

void test_linalg() {
    Matrix A(2, 2, 0.0);
    A(0, 0) = 4.0;
    A(0, 1) = 1.0;
    A(1, 0) = 1.0;
    A(1, 1) = 3.0;
    const std::vector<double> b = {1.0, 2.0};
    const std::vector<double> x = solve_linear(A, b);
    auto res = matvec(A, x);
    double err = 0.0;
    for (std::size_t i = 0; i < b.size(); ++i) err = std::max(err, std::abs(res[i] - b[i]));
    check(err < 1e-14, "solve_linear residual");

    // Overdetermined least squares: best-fit line y = a + b*x
    Matrix L(4, 2, 0.0);
    const double xs[4] = {0.0, 1.0, 2.0, 3.0};
    const double ys[4] = {1.0, 3.0, 5.0, 7.0};
    for (int i = 0; i < 4; ++i) {
        L(static_cast<std::size_t>(i), 0) = 1.0;
        L(static_cast<std::size_t>(i), 1) = xs[i];
    }
    const std::vector<double> coef = least_squares(L, std::vector<double>(ys, ys + 4));
    check(std::abs(coef[0] - 1.0) < 1e-12 && std::abs(coef[1] - 2.0) < 1e-12, "least_squares exact line");

    Matrix D = Matrix::identity(3);
    D(0, 0) = 1.0;
    D(1, 1) = 2.0;
    D(2, 2) = 4.0;
    const double cond = condition_number(D);
    check(std::abs(cond - 4.0) < 1e-12, "condition_number diagonal");

    // 5x5 Hilbert matrix has kappa_2 ~ 4.7660725e5.
    Matrix H(5, 5, 0.0);
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t j = 0; j < 5; ++j) H(i, j) = 1.0 / static_cast<double>(i + j + 1);
    const double hcond = condition_number(H);
    check(std::abs(hcond - 476607.250282) / 476607.25 < 1e-4, "condition_number Hilbert(5)");
}

void test_chebyshev() {
    const int N = 16;
    ChebLobatto lob = cheb_lobatto(N);
    ChebPolyTable tab = cheb_polys_and_derivs(lob.x, N);
    const Matrix DT = matmul(lob.D, tab.T);
    const Matrix D2 = matmul(lob.D, lob.D);
    const Matrix D2T = matmul(D2, tab.T);
    double e1 = 0.0, e2 = 0.0;
    for (std::size_t i = 0; i < DT.rows; ++i) {
        for (std::size_t j = 0; j < DT.cols; ++j) {
            e1 = std::max(e1, std::abs(DT(i, j) - tab.dT(i, j)));
            e2 = std::max(e2, std::abs(D2T(i, j) - tab.d2T(i, j)));
        }
    }
    check(e1 < 1e-11 && e2 < 1e-9, "Chebyshev D1/D2 match recurrence derivatives");

    const std::vector<double> w = clenshaw_curtis_weights(N);
    double integral = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) integral += w[i] * std::pow(lob.x[i], 6);
    check(std::abs(integral - 2.0 / 7.0) < 1e-14, "Clenshaw-Curtis exactness x^6");

    const Quadrature gl = gauss_legendre_rule(10, true);
    double sum = 0.0;
    for (double wi : gl.w) sum += wi;
    check(std::abs(sum - 2.0) < 1e-13, "Gauss-Legendre split-zero weights sum to 2");

    const ShenBasis sb = shen_dirichlet_basis(lob.x, N);
    double boundary = 0.0;
    for (std::size_t k = 0; k < sb.Phi.cols; ++k) {
        boundary = std::max(boundary, std::abs(sb.Phi(0, k)));
        boundary = std::max(boundary, std::abs(sb.Phi(N, k)));
    }
    check(boundary < 1e-13, "Shen basis vanishes at Dirichlet boundaries");
}

void test_integrators() {
    OdeModel decay;
    decay.name = "decay";
    decay.dim = 1;
    decay.y0 = {1.0};
    decay.t0 = 0.0;
    decay.t1 = 1.0;
    for (int i = 0; i <= 10; ++i) decay.t_eval.push_back(0.1 * i);
    decay.rhs = [](double, const std::vector<double>& y) {
        return std::vector<double>{-y[0]};
    };
    decay.jac = [](double, const std::vector<double>&) {
        Matrix j(1, 1, 0.0);
        j(0, 0) = -1.0;
        return j;
    };

    const Solution rk = dopri5_adaptive(decay, 1e-8, 1e-10);
    double err_dopri = 0.0;
    for (std::size_t k = 0; k < decay.t_eval.size(); ++k) {
        const double exact = std::exp(-decay.t_eval[k]);
        err_dopri = std::max(err_dopri, std::abs(rk.y_eval[k][0] - exact));
    }
    check(rk.success && err_dopri < 1e-6, "DOPRI5 exponential decay accuracy");

    const Solution radau = radau2_adaptive(decay, 1e-8, 1e-10);
    double err_radau = 0.0;
    for (std::size_t k = 0; k < decay.t_eval.size(); ++k) {
        const double exact = std::exp(-decay.t_eval[k]);
        err_radau = std::max(err_radau, std::abs(radau.y_eval[k][0] - exact));
    }
    check(radau.success && err_radau < 1e-5, "Radau IIA exponential decay accuracy");

    const Solution rk4 = rk4_fixed(decay, 0.01);
    double err_rk4 = 0.0;
    for (std::size_t k = 0; k < decay.t_eval.size(); ++k) {
        const double exact = std::exp(-decay.t_eval[k]);
        err_rk4 = std::max(err_rk4, std::abs(rk4.y_eval[k][0] - exact));
    }
    check(rk4.success && err_rk4 < 1e-8, "RK4 exponential decay accuracy");

    // Stiff decay: y' = -1000 y over long span; implicit Radau must stay stable with large steps.
    OdeModel stiff;
    stiff.name = "stiff_decay";
    stiff.dim = 1;
    stiff.y0 = {1.0};
    stiff.t0 = 0.0;
    stiff.t1 = 5.0;
    for (int i = 0; i <= 50; ++i) stiff.t_eval.push_back(0.1 * i);
    stiff.rhs = [](double, const std::vector<double>& y) { return std::vector<double>{-1000.0 * y[0]}; };
    stiff.jac = [](double, const std::vector<double>&) {
        Matrix j(1, 1, 0.0);
        j(0, 0) = -1000.0;
        return j;
    };
    const Solution stiff_sol = radau2_adaptive(stiff, 1e-4, 1e-6);
    check(stiff_sol.success && std::abs(stiff_sol.y_eval.back()[0]) < 1e-3, "Radau IIA stiff stability");
}

}  // namespace

int main() {
    try {
        test_linalg();
        test_chebyshev();
        test_integrators();
    } catch (const std::exception& e) {
        std::cout << "[FAIL] Uncaught exception: " << e.what() << "\n";
        return 1;
    }
    if (failures == 0) std::cout << "All tests passed.\n";
    else std::cout << failures << " test(s) failed.\n";
    return failures == 0 ? 0 : 1;
}
