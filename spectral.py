import numpy as np


def cheb(N: int):
    """Chebyshev-Gauss-Lobatto differentiation matrix D and nodes x on [-1, 1]."""
    if N == 0:
        return np.array([[0.0]]), np.array([1.0])
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2.0, np.ones(N - 1), 2.0]) * ((-1.0) ** np.arange(N + 1))
    X = np.tile(x, (N + 1, 1))
    dX = X - X.T
    D = (c[:, None] / c[None, :]) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return D, x


def clenshaw_curtis_weights(N: int):
    """Quadrature weights on Chebyshev-Gauss-Lobatto nodes for L2 error."""
    theta = np.pi * np.arange(N + 1) / N
    w = np.zeros(N + 1)
    ii = np.arange(1, N)
    v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = 1.0 / (N**2 - 1)
        w[N] = w[0]
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
        v -= np.cos(N * theta[ii]) / (N**2 - 1)
    else:
        w[0] = 1.0 / (N**2)
        w[N] = w[0]
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
    w[ii] = 2.0 * v / N
    return w


# Exact solution: u(x) = exp(x) * sin(pi * x)
def u_exact(x):
    return np.exp(x) * np.sin(np.pi * x)


def f_rhs(x):
    return -np.exp(x) * (
        (1 - np.pi**2) * np.sin(np.pi * x) + 2 * np.pi * np.cos(np.pi * x)
    )


print(f"{'N':>4} | {'L2 Error':>12} | {'Linf Error':>12} | {'cond(-D2_int)':>14}")
print("-" * 52)
for N in [4, 8, 12, 16, 20, 24, 32, 48]:
    D, x = cheb(N)
    D2 = D @ D

    # Enforce homogeneous Dirichlet BCs u(-1) = u(1) = 0 by stripping boundary rows/cols
    A = -D2[1:N, 1:N]
    b = f_rhs(x[1:N])

    u_num = np.zeros(N + 1)
    u_num[1:N] = np.linalg.solve(A, b)

    err = u_num - u_exact(x)
    w = clenshaw_curtis_weights(N)
    l2_err = np.sqrt(np.sum(w * err**2))
    linf_err = np.max(np.abs(err))
    cond = np.linalg.cond(A)

    print(f"{N:>4} | {l2_err:>12.3e} | {linf_err:>12.3e} | {cond:>14.3e}")
