// Native C++ port of Track C, Benchmark 1: 1D steady Poisson / Helmholtz BVP
// via Chebyshev weighted-residual methods (collocation, Galerkin, least-squares).

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "simlab/chebyshev.hpp"
#include "simlab/host.hpp"
#include "simlab/linalg.hpp"

using namespace simlab;

namespace {

struct SpectralResult {
    std::string method;
    std::string case_name;
    int N = 0;
    double l2_err = 0.0;
    double linf_err = 0.0;
    double cond = 0.0;
};

using ScalarFn = double (*)(double);

double l2_error(const std::vector<double>& u, const std::vector<double>& exact, const std::vector<double>& w) {
    double sum = 0.0;
    for (std::size_t i = 0; i < u.size(); ++i) {
        const double d = u[i] - exact[i];
        sum += w[i] * d * d;
    }
    return std::sqrt(sum);
}

double linf_error(const std::vector<double>& u, const std::vector<double>& exact) {
    double m = 0.0;
    for (std::size_t i = 0; i < u.size(); ++i) m = std::max(m, std::abs(u[i] - exact[i]));
    return m;
}

std::vector<double> eval_fn(const std::vector<double>& x, ScalarFn f) {
    std::vector<double> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = f(x[i]);
    return y;
}

void verify_primitives() {
    const int N = 16;
    ChebLobatto lob = cheb_lobatto(N);
    ChebPolyTable tab = cheb_polys_and_derivs(lob.x, N);

    const Matrix DT = matmul(lob.D, tab.T);
    Matrix D2 = matmul(lob.D, lob.D);
    const Matrix D2T = matmul(D2, tab.T);
    double err_d1 = 0.0, err_d2 = 0.0;
    for (std::size_t i = 0; i < DT.rows; ++i) {
        for (std::size_t j = 0; j < DT.cols; ++j) {
            err_d1 = std::max(err_d1, std::abs(DT(i, j) - tab.dT(i, j)));
            err_d2 = std::max(err_d2, std::abs(D2T(i, j) - tab.d2T(i, j)));
        }
    }
    if (!(err_d1 < 1e-11 && err_d2 < 1e-9)) {
        throw std::runtime_error("Chebyshev primitive check failed");
    }

    const std::vector<double> wcc = clenshaw_curtis_weights(N);
    double quad = 0.0;
    for (std::size_t i = 0; i < wcc.size(); ++i) {
        const double x6 = std::pow(lob.x[i], 6);
        quad += wcc[i] * x6;
    }
    const double quad_err = std::abs(quad - 2.0 / 7.0);
    if (!(quad_err < 1e-14)) throw std::runtime_error("Clenshaw-Curtis check failed");

    // Gauss-Legendre exactness on x^8 (degree 8 < 2*8 - 1? use n=8 integrates degree 15).
    const Quadrature gl = gauss_legendre_rule(8);
    double gl_int = 0.0;
    for (std::size_t i = 0; i < gl.x.size(); ++i) gl_int += gl.w[i] * std::pow(gl.x[i], 8);
    if (std::abs(gl_int - 2.0 / 9.0) > 1e-14) throw std::runtime_error("Gauss-Legendre check failed");

    std::cout << "[PASS] Primitives | cheb_D1=" << std::scientific << std::setprecision(1) << err_d1
              << ", cc_quad=" << quad_err << ", gl_quad=" << std::abs(gl_int - 2.0 / 9.0) << "\n";
}

std::vector<double> solve_collocation(
    int N,
    double lam,
    ScalarFn f_rhs,
    const std::vector<double>& x_eval,
    double& cond) {
    ChebLobatto lob = cheb_lobatto(N);
    const Matrix D2 = matmul(lob.D, lob.D);
    const std::size_t M = static_cast<std::size_t>(N) - 1;
    Matrix A(M, M, 0.0);
    std::vector<double> b(M, 0.0);
    for (std::size_t i = 0; i < M; ++i) {
        b[i] = f_rhs(lob.x[i + 1]);
        for (std::size_t j = 0; j < M; ++j) {
            A(i, j) = -D2(i + 1, j + 1) + (i == j ? lam : 0.0);
        }
    }
    const std::vector<double> u_int = solve_linear(A, b);
    std::vector<double> u_nodal(static_cast<std::size_t>(N) + 1, 0.0);
    for (std::size_t i = 0; i < M; ++i) u_nodal[i + 1] = u_int[i];

    const ChebPolyTable T_lob = cheb_polys_and_derivs(lob.x, N);
    const std::vector<double> coeffs = solve_linear(T_lob.T, u_nodal);
    const ChebPolyTable T_eval = cheb_polys_and_derivs(x_eval, N);
    const std::vector<double> u_num = matvec(T_eval.T, coeffs);
    cond = condition_number(A);
    return u_num;
}

std::vector<double> solve_galerkin(
    int N,
    double lam,
    ScalarFn f_rhs,
    const std::vector<double>& x_eval,
    bool split_zero,
    double& cond) {
    const Quadrature q = gauss_legendre_rule(N + 4, split_zero);
    const ShenBasis basis = shen_dirichlet_basis(q.x, N);
    const std::size_t M = static_cast<std::size_t>(N) - 1;

    Matrix K(M, M, 0.0), Mmass(M, M, 0.0);
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < M; ++j) {
            double k_ij = 0.0, m_ij = 0.0;
            for (std::size_t qq = 0; qq < q.x.size(); ++qq) {
                k_ij += q.w[qq] * basis.dPhi(qq, i) * basis.dPhi(qq, j);
                m_ij += q.w[qq] * basis.Phi(qq, i) * basis.Phi(qq, j);
            }
            K(i, j) = k_ij;
            Mmass(i, j) = m_ij;
        }
    }
    Matrix A(M, M, 0.0);
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t j = 0; j < M; ++j)
            A(i, j) = K(i, j) + lam * Mmass(i, j);

    std::vector<double> b(M, 0.0);
    for (std::size_t qq = 0; qq < q.x.size(); ++qq) {
        const double fq = f_rhs(q.x[qq]);
        for (std::size_t i = 0; i < M; ++i) b[i] += basis.Phi(qq, i) * q.w[qq] * fq;
    }
    const std::vector<double> c = solve_linear(A, b);
    const ShenBasis eval_basis = shen_dirichlet_basis(x_eval, N);
    const std::vector<double> u_num = matvec(eval_basis.Phi, c);
    cond = condition_number(A);
    return u_num;
}

std::vector<double> solve_least_squares(
    int N,
    double lam,
    ScalarFn f_rhs,
    const std::vector<double>& x_eval,
    bool split_zero,
    double& cond) {
    const Quadrature q = gauss_legendre_rule(N + 4, split_zero);
    const ShenBasis basis = shen_dirichlet_basis(q.x, N);
    const std::size_t M = static_cast<std::size_t>(N) - 1;
    const std::size_t nq = q.x.size();

    Matrix L(nq, M, 0.0);
    std::vector<double> rhs_w(nq, 0.0);
    for (std::size_t qq = 0; qq < nq; ++qq) {
        const double sw = std::sqrt(q.w[qq]);
        rhs_w[qq] = f_rhs(q.x[qq]) * sw;
        for (std::size_t i = 0; i < M; ++i) {
            L(qq, i) = (-basis.d2Phi(qq, i) + lam * basis.Phi(qq, i)) * sw;
        }
    }
    const std::vector<double> c = least_squares(L, rhs_w);
    const ShenBasis eval_basis = shen_dirichlet_basis(x_eval, N);
    const std::vector<double> u_num = matvec(eval_basis.Phi, c);
    cond = condition_number(L);
    return u_num;
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: simlab_spectral_bvp [--json PATH]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    const HostInfo host = collect_host_info();
    std::cout << "=== Host & Metadata ===\n";
    std::cout << "Git SHA   : " << host.git_sha << "\n";
    std::cout << "Machine   : " << host.machine << "\n";
    std::cout << "OS / Arch : " << host.os << " / " << host.arch << "\n";
    std::cout << "CPU       : " << host.cpu << " (" << host.logical_cpus << " logical CPUs)\n";
    std::cout << "Compiler  : " << host.compiler << "\n";
    std::cout << "GPU       : " << host.gpu << "\n\n";

    verify_primitives();

    struct Case {
        std::string name;
        std::string title;
        double lam;
        bool split_zero;
        double (*u_exact)(double);
        double (*f_rhs)(double);
    };

    const Case cases[] = {
        {
            "smooth_helmholtz",
            "Case A - Smooth Helmholtz: -u'' + 2u = f,  u(x) = exp(x)*sin(pi*x)",
            2.0,
            false,
            [](double x) { return std::exp(x) * std::sin(std::numbers::pi * x); },
            [](double x) {
                const double s = std::sin(std::numbers::pi * x);
                const double c = std::cos(std::numbers::pi * x);
                const double ex = std::exp(x);
                const double pi_v = std::numbers::pi;
                return -ex * ((1.0 - pi_v * pi_v) * s + 2.0 * pi_v * c) + 2.0 * ex * s;
            },
        },
        {
            "discontinuous_poisson",
            "Case B - Discontinuous Poisson: -u'' = sign(x),  u(x) = 0.5*x*(1 - |x|)",
            0.0,
            true,
            [](double x) { return 0.5 * x * (1.0 - std::abs(x)); },
            [](double x) { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); },
        },
    };

    const std::vector<int> ns = {4, 8, 12, 16, 20, 24, 32, 48};
    std::vector<SpectralResult> all_results;

    for (const Case& cs : cases) {
        const Quadrature eval_q = gauss_legendre_rule(120, cs.split_zero);
        const std::vector<double> u_true = eval_fn(eval_q.x, cs.u_exact);

        std::cout << "\n=== " << cs.title << " ===\n";
        std::cout << std::left << std::setw(13) << "Method" << " | " << std::right << std::setw(3) << "N"
                  << " | " << std::setw(10) << "L2 Error" << " | " << std::setw(10) << "Linf Error"
                  << " | " << std::setw(10) << "cond(A)" << "\n";
        std::cout << std::string(58, '-') << "\n";

        struct MethodEntry {
            std::string name;
            std::vector<double> (*solve_fn)(
                int, double, ScalarFn, const std::vector<double>&, bool, double&);
            bool pass_split;
        };
        const MethodEntry methods[] = {
            {"Collocation",
             [](int N, double lam, ScalarFn f, const std::vector<double>& xe, bool, double& cond) {
                 return solve_collocation(N, lam, f, xe, cond);
             },
             false},
            {"Galerkin",
             [](int N, double lam, ScalarFn f, const std::vector<double>& xe, bool split, double& cond) {
                 return solve_galerkin(N, lam, f, xe, split, cond);
             },
             true},
            {"LeastSquares",
             [](int N, double lam, ScalarFn f, const std::vector<double>& xe, bool split, double& cond) {
                 return solve_least_squares(N, lam, f, xe, split, cond);
             },
             true},
        };

        for (const auto& method : methods) {
            for (int N : ns) {
                double cond = 0.0;
                const std::vector<double> u_num =
                    method.solve_fn(N, cs.lam, cs.f_rhs, eval_q.x, method.pass_split && cs.split_zero, cond);
                SpectralResult r;
                r.method = method.name;
                r.case_name = cs.name;
                r.N = N;
                r.l2_err = l2_error(u_num, u_true, eval_q.w);
                r.linf_err = linf_error(u_num, u_true);
                r.cond = cond;
                all_results.push_back(r);
                std::cout << std::left << std::setw(13) << r.method << " | " << std::right << std::setw(3) << N
                          << " | " << std::scientific << std::setprecision(2) << std::setw(10) << r.l2_err
                          << " | " << std::setw(10) << r.linf_err << " | " << std::setw(10) << r.cond << "\n";
            }
        }
    }

    if (!json_path.empty()) {
        std::ofstream out(json_path);
        if (!out) {
            std::cerr << "Error: could not open JSON output path: " << json_path << "\n";
            return 1;
        }
        out << std::setprecision(17);
        out << "{\n";
        out << "  \"git_sha\": \"" << host.git_sha << "\",\n";
        out << "  \"host\": {\n";
        out << "    \"machine\": \"" << host.machine << "\",\n";
        out << "    \"os\": \"" << host.os << "\",\n";
        out << "    \"arch\": \"" << host.arch << "\",\n";
        out << "    \"cpu\": \"" << host.cpu << "\",\n";
        out << "    \"compiler\": \"" << host.compiler << "\",\n";
        out << "    \"gpu\": \"" << host.gpu << "\",\n";
        out << "    \"logical_cpus\": " << host.logical_cpus << "\n";
        out << "  },\n";
        out << "  \"solver\": {\"name\": \"simlab_spectral_bvp\", \"rtol\": null, \"atol\": null},\n";
        out << "  \"results\": [\n";
        for (std::size_t i = 0; i < all_results.size(); ++i) {
            const auto& r = all_results[i];
            out << "    {\"method\": \"" << r.method << "\", \"case\": \"" << r.case_name
                << "\", \"N\": " << r.N << ", \"l2_err\": " << r.l2_err
                << ", \"linf_err\": " << r.linf_err << ", \"cond\": " << r.cond << "}";
            out << (i + 1 < all_results.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
        std::cout << "\nWrote JSON results to " << json_path << "\n";
    }
    return 0;
}
