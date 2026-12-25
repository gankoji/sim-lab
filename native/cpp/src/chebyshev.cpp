#include "simlab/chebyshev.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace simlab {

ChebLobatto cheb_lobatto(int N) {
    if (N < 0) throw std::invalid_argument("cheb_lobatto: N must be >= 0");
    ChebLobatto out;
    if (N == 0) {
        out.D = Matrix(1, 1, 0.0);
        out.x = {1.0};
        return out;
    }
    const std::size_t n = static_cast<std::size_t>(N) + 1;
    out.x.resize(n);
    for (std::size_t j = 0; j < n; ++j)
        out.x[j] = std::cos(std::numbers::pi * static_cast<double>(j) / static_cast<double>(N));

    std::vector<double> c(n, 1.0);
    c[0] = 2.0;
    c[N] = 2.0;
    for (std::size_t j = 0; j < n; ++j) c[j] *= ((j % 2 == 0) ? 1.0 : -1.0);

    Matrix D(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double dX = out.x[i] - out.x[j];
            if (i == j) dX += 1.0;
            D(i, j) = (c[i] / c[j]) / dX;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        double row_sum = 0.0;
        for (std::size_t j = 0; j < n; ++j) row_sum += D(i, j);
        D(i, i) -= row_sum;
    }
    out.D = std::move(D);
    return out;
}

std::vector<double> clenshaw_curtis_weights(int N) {
    if (N < 0) throw std::invalid_argument("clenshaw_curtis_weights: N must be >= 0");
    if (N == 0) return {2.0};
    const std::size_t n = static_cast<std::size_t>(N) + 1;
    const int M = N;
    std::vector<double> theta(n, 0.0);
    for (std::size_t j = 0; j < n; ++j)
        theta[j] = std::numbers::pi * static_cast<double>(j) / static_cast<double>(M);

    std::vector<double> w(n, 0.0);
    std::vector<double> v(static_cast<std::size_t>(M > 1 ? M - 1 : 0), 1.0);
    if (M % 2 == 0) {
        w[0] = 1.0 / (static_cast<double>(M) * M - 1.0);
        w[N] = w[0];
        for (int k = 1; k < M / 2; ++k) {
            const double denom = 4.0 * k * k - 1.0;
            for (int j = 1; j < M; ++j)
                v[static_cast<std::size_t>(j - 1)] -= 2.0 * std::cos(2.0 * k * theta[j]) / denom;
        }
        for (int j = 1; j < M; ++j)
            v[static_cast<std::size_t>(j - 1)] -= std::cos(M * theta[j]) / (static_cast<double>(M) * M - 1.0);
    } else {
        w[0] = 1.0 / (static_cast<double>(M) * M);
        w[N] = w[0];
        for (int k = 1; k <= (M - 1) / 2; ++k) {
            const double denom = 4.0 * k * k - 1.0;
            for (int j = 1; j < M; ++j)
                v[static_cast<std::size_t>(j - 1)] -= 2.0 * std::cos(2.0 * k * theta[j]) / denom;
        }
    }
    for (int j = 1; j < M; ++j)
        w[static_cast<std::size_t>(j)] = 2.0 * v[static_cast<std::size_t>(j - 1)] / static_cast<double>(M);
    return w;
}

ChebPolyTable cheb_polys_and_derivs(const std::vector<double>& x, int max_deg) {
    if (max_deg < 0) throw std::invalid_argument("cheb_polys_and_derivs: max_deg must be >= 0");
    const std::size_t n_pts = x.size();
    const std::size_t n_cols = static_cast<std::size_t>(max_deg) + 1;
    ChebPolyTable out{Matrix(n_pts, n_cols, 0.0), Matrix(n_pts, n_cols, 0.0), Matrix(n_pts, n_cols, 0.0)};

    for (std::size_t i = 0; i < n_pts; ++i) out.T(i, 0) = 1.0;
    if (max_deg >= 1) {
        for (std::size_t i = 0; i < n_pts; ++i) {
            out.T(i, 1) = x[i];
            out.dT(i, 1) = 1.0;
        }
    }
    for (int k = 1; k < max_deg; ++k) {
        const std::size_t kk = static_cast<std::size_t>(k);
        for (std::size_t i = 0; i < n_pts; ++i) {
            const double xi = x[i];
            out.T(i, kk + 1) = 2.0 * xi * out.T(i, kk) - out.T(i, kk - 1);
            out.dT(i, kk + 1) = 2.0 * xi * out.dT(i, kk) + 2.0 * out.T(i, kk) - out.dT(i, kk - 1);
            out.d2T(i, kk + 1) = 2.0 * xi * out.d2T(i, kk) + 4.0 * out.dT(i, kk) - out.d2T(i, kk - 1);
        }
    }
    return out;
}

ShenBasis shen_dirichlet_basis(const std::vector<double>& x, int N) {
    if (N < 2) throw std::invalid_argument("shen_dirichlet_basis: N must be >= 2");
    ChebPolyTable tab = cheb_polys_and_derivs(x, N);
    const std::size_t n_pts = x.size();
    const std::size_t M = static_cast<std::size_t>(N) - 1;
    ShenBasis out{Matrix(n_pts, M, 0.0), Matrix(n_pts, M, 0.0), Matrix(n_pts, M, 0.0)};
    for (std::size_t i = 0; i < n_pts; ++i) {
        for (std::size_t k = 0; k < M; ++k) {
            out.Phi(i, k) = tab.T(i, k) - tab.T(i, k + 2);
            out.dPhi(i, k) = tab.dT(i, k) - tab.dT(i, k + 2);
            out.d2Phi(i, k) = tab.d2T(i, k) - tab.d2T(i, k + 2);
        }
    }
    return out;
}

Quadrature gauss_legendre_rule(int n_pts, bool split_zero) {
    if (n_pts < 1) throw std::invalid_argument("gauss_legendre_rule: n_pts must be >= 1");
    const int n = n_pts;
    std::vector<double> x(static_cast<std::size_t>(n), 0.0);
    std::vector<double> w(static_cast<std::size_t>(n), 0.0);
    const int m = (n + 1) / 2;

    for (int i = 0; i < m; ++i) {
        double z = std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 100; ++iter) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / static_cast<double>(j);
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            const double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) <= 1e-15) break;
        }
        x[static_cast<std::size_t>(i)] = -z;
        x[static_cast<std::size_t>(n - 1 - i)] = z;
        const double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[static_cast<std::size_t>(i)] = wi;
        w[static_cast<std::size_t>(n - 1 - i)] = wi;
    }

    if (!split_zero) return {std::move(x), std::move(w)};

    std::vector<double> xs(static_cast<std::size_t>(2 * n));
    std::vector<double> ws(static_cast<std::size_t>(2 * n));
    for (int i = 0; i < n; ++i) {
        xs[static_cast<std::size_t>(i)] = 0.5 * (x[static_cast<std::size_t>(i)] - 1.0);
        ws[static_cast<std::size_t>(i)] = 0.5 * w[static_cast<std::size_t>(i)];
        xs[static_cast<std::size_t>(n + i)] = 0.5 * (x[static_cast<std::size_t>(i)] + 1.0);
        ws[static_cast<std::size_t>(n + i)] = 0.5 * w[static_cast<std::size_t>(i)];
    }
    return {std::move(xs), std::move(ws)};
}

}  // namespace simlab
