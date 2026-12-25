#pragma once

#include <vector>

#include "simlab/linalg.hpp"

namespace simlab {

struct ChebLobatto {
    Matrix D;                 // (N+1) x (N+1) differentiation matrix
    std::vector<double> x;    // nodes ordered +1 -> -1: cos(pi*j/N)
};

/// Chebyshev-Gauss-Lobatto differentiation matrix and nodes on [-1, 1].
ChebLobatto cheb_lobatto(int N);

/// Clenshaw-Curtis quadrature weights on the N+1 Chebyshev-Gauss-Lobatto nodes.
std::vector<double> clenshaw_curtis_weights(int N);

struct ChebPolyTable {
    Matrix T;   // rows = points, cols = k = 0..max_deg
    Matrix dT;
    Matrix d2T;
};

/// Evaluate T_k(x), T_k'(x), T_k''(x) for k = 0..max_deg via exact recurrences.
ChebPolyTable cheb_polys_and_derivs(const std::vector<double>& x, int max_deg);

struct ShenBasis {
    Matrix Phi;
    Matrix dPhi;
    Matrix d2Phi;
};

/// Chebyshev-Shen homogeneous Dirichlet basis phi_k(x) = T_k(x) - T_{k+2}(x).
ShenBasis shen_dirichlet_basis(const std::vector<double>& x, int N);

struct Quadrature {
    std::vector<double> x;
    std::vector<double> w;
};

/// Gauss-Legendre nodes/weights on [-1, 1]; optionally split at x = 0.
Quadrature gauss_legendre_rule(int n_pts, bool split_zero = false);

}  // namespace simlab
