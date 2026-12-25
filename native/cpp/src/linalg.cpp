#include "simlab/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

namespace simlab {

Matrix Matrix::identity(std::size_t n) {
    Matrix m(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) m(i, i) = 1.0;
    return m;
}

Matrix transpose(const Matrix& a) {
    Matrix out(a.cols, a.rows, 0.0);
    for (std::size_t i = 0; i < a.rows; ++i)
        for (std::size_t j = 0; j < a.cols; ++j)
            out(j, i) = a(i, j);
    return out;
}

Matrix matmul(const Matrix& a, const Matrix& b) {
    if (a.cols != b.rows) throw std::invalid_argument("matmul: dimension mismatch");
    Matrix out(a.rows, b.cols, 0.0);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t k = 0; k < a.cols; ++k) {
            const double aik = a(i, k);
            if (aik == 0.0) continue;
            for (std::size_t j = 0; j < b.cols; ++j)
                out(i, j) += aik * b(k, j);
        }
    }
    return out;
}

std::vector<double> matvec(const Matrix& a, const std::vector<double>& x) {
    if (a.cols != x.size()) throw std::invalid_argument("matvec: dimension mismatch");
    std::vector<double> out(a.rows, 0.0);
    for (std::size_t i = 0; i < a.rows; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < a.cols; ++j) sum += a(i, j) * x[j];
        out[i] = sum;
    }
    return out;
}

std::vector<double> solve_linear(Matrix a, std::vector<double> b) {
    if (a.rows != a.cols) throw std::invalid_argument("solve_linear: matrix must be square");
    if (b.size() != a.rows) throw std::invalid_argument("solve_linear: rhs size mismatch");
    const std::size_t n = a.rows;

    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot = k;
        double pivot_abs = std::abs(a(k, k));
        for (std::size_t i = k + 1; i < n; ++i) {
            const double v = std::abs(a(i, k));
            if (v > pivot_abs) {
                pivot_abs = v;
                pivot = i;
            }
        }
        if (pivot_abs < 1e-300) throw std::runtime_error("solve_linear: singular matrix");
        if (pivot != k) {
            for (std::size_t j = 0; j < n; ++j) std::swap(a(k, j), a(pivot, j));
            std::swap(b[k], b[pivot]);
        }
        const double diag = a(k, k);
        for (std::size_t i = k + 1; i < n; ++i) {
            const double factor = a(i, k) / diag;
            a(i, k) = factor;
            for (std::size_t j = k + 1; j < n; ++j) a(i, j) -= factor * a(k, j);
            b[i] -= factor * b[k];
        }
    }

    std::vector<double> x(n, 0.0);
    for (std::size_t ii = n; ii > 0; --ii) {
        const std::size_t i = ii - 1;
        double sum = b[i];
        for (std::size_t j = i + 1; j < n; ++j) sum -= a(i, j) * x[j];
        x[i] = sum / a(i, i);
    }
    return x;
}

std::vector<double> least_squares(Matrix a, std::vector<double> b) {
    const std::size_t m = a.rows;
    const std::size_t n = a.cols;
    if (m < n) throw std::invalid_argument("least_squares: requires rows >= cols");
    if (b.size() != m) throw std::invalid_argument("least_squares: rhs size mismatch");

    for (std::size_t k = 0; k < n; ++k) {
        double norm_sq = 0.0;
        for (std::size_t i = k; i < m; ++i) norm_sq += a(i, k) * a(i, k);
        const double norm_x = std::sqrt(norm_sq);
        if (norm_x == 0.0) continue;
        const double alpha = (a(k, k) >= 0.0) ? -norm_x : norm_x;

        std::vector<double> v(m - k, 0.0);
        v[0] = a(k, k) - alpha;
        for (std::size_t i = k + 1; i < m; ++i) v[i - k] = a(i, k);
        double vtv = 0.0;
        for (double vi : v) vtv += vi * vi;
        if (vtv == 0.0) continue;
        const double beta = 2.0 / vtv;

        for (std::size_t j = k; j < n; ++j) {
            double dot = 0.0;
            for (std::size_t i = k; i < m; ++i) dot += v[i - k] * a(i, j);
            const double f = beta * dot;
            for (std::size_t i = k; i < m; ++i) a(i, j) -= f * v[i - k];
        }
        double dot_b = 0.0;
        for (std::size_t i = k; i < m; ++i) dot_b += v[i - k] * b[i];
        const double fb = beta * dot_b;
        for (std::size_t i = k; i < m; ++i) b[i] -= fb * v[i - k];

        a(k, k) = alpha;
        for (std::size_t i = k + 1; i < m; ++i) a(i, k) = 0.0;
    }

    Matrix r(n, n, 0.0);
    std::vector<double> y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) r(i, j) = a(i, j);
        y[i] = b[i];
    }
    return solve_linear(r, y);
}

std::vector<double> singular_values(Matrix a) {
    if (a.rows < a.cols) throw std::invalid_argument("singular_values: requires rows >= cols");
    const std::size_t m = a.rows;
    const std::size_t n = a.cols;
    const double tol = 1e-15;

    for (int sweep = 0; sweep < 100; ++sweep) {
        bool changed = false;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (std::size_t i = 0; i < m; ++i) {
                    const double ap = a(i, p);
                    const double aq = a(i, q);
                    alpha += ap * ap;
                    beta += aq * aq;
                    gamma += ap * aq;
                }
                if (alpha == 0.0 || beta == 0.0) continue;
                if (std::abs(gamma) <= tol * std::sqrt(alpha * beta)) continue;
                changed = true;
                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double sign = (zeta >= 0.0) ? 1.0 : -1.0;
                const double t = sign / (std::abs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = c * t;
                for (std::size_t i = 0; i < m; ++i) {
                    const double ap = a(i, p);
                    const double aq = a(i, q);
                    a(i, p) = c * ap - s * aq;
                    a(i, q) = s * ap + c * aq;
                }
            }
        }
        if (!changed) break;
    }

    std::vector<double> sv(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        double sum = 0.0;
        for (std::size_t i = 0; i < m; ++i) sum += a(i, j) * a(i, j);
        sv[j] = std::sqrt(sum);
    }
    std::sort(sv.begin(), sv.end(), std::greater<double>());
    return sv;
}

double condition_number(const Matrix& a) {
    if (a.rows == 0 || a.cols == 0) return std::numeric_limits<double>::infinity();
    std::vector<double> sv;
    if (a.rows >= a.cols) {
        sv = singular_values(a);
    } else {
        sv = singular_values(transpose(a));
    }
    if (sv.empty() || sv.back() == 0.0) return std::numeric_limits<double>::infinity();
    return sv.front() / sv.back();
}

}  // namespace simlab
