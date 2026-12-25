#pragma once

#include <cstddef>
#include <vector>

namespace simlab {

/// Dense row-major matrix of doubles.
struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<double> data;

    Matrix() = default;
    Matrix(std::size_t r, std::size_t c, double fill = 0.0)
        : rows(r), cols(c), data(r * c, fill) {}

    double& operator()(std::size_t i, std::size_t j) { return data[i * cols + j]; }
    double operator()(std::size_t i, std::size_t j) const { return data[i * cols + j]; }

    static Matrix identity(std::size_t n);
};

Matrix transpose(const Matrix& a);
Matrix matmul(const Matrix& a, const Matrix& b);
std::vector<double> matvec(const Matrix& a, const std::vector<double>& x);

/// Solve A x = b via LU with partial pivoting. Throws std::runtime_error on singular A.
std::vector<double> solve_linear(Matrix a, std::vector<double> b);

/// Solve min ||A x - b||_2 for (possibly overdetermined) full-column-rank A via Householder QR.
std::vector<double> least_squares(Matrix a, std::vector<double> b);

/// Singular values of A (m >= n) in descending order, via one-sided Jacobi SVD.
std::vector<double> singular_values(Matrix a);

/// 2-norm condition number kappa(A) = sigma_max / sigma_min.
double condition_number(const Matrix& a);

}  // namespace simlab
