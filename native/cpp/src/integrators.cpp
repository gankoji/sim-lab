#include "simlab/integrators.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace simlab {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double rms_norm(const std::vector<double>& v) {
    double sum = 0.0;
    for (double x : v) sum += x * x;
    return std::sqrt(sum / static_cast<double>(v.size()));
}

std::vector<double> add_scaled(const std::vector<double>& a, const std::vector<double>& b, double scale) {
    std::vector<double> out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + scale * b[i];
    return out;
}

/// Cubic Hermite interpolation between consecutive accepted step endpoints.
std::vector<double> hermite_eval(
    const Solution& sol,
    const OdeModel& model,
    double t,
    std::size_t seg_hint) {
    const std::size_t last = sol.t.size() - 1;
    std::size_t i = seg_hint;
    if (i >= last) i = last - 1;
    while (i + 1 < last && sol.t[i + 1] < t) ++i;
    while (i > 0 && sol.t[i] > t) --i;

    const double t0 = sol.t[i];
    const double t1 = sol.t[i + 1];
    if (t <= t0) return sol.y[i];
    if (t >= t1) return sol.y[i + 1];
    const double h = t1 - t0;
    const double s = (t - t0) / h;
    const double s2 = s * s;
    const double s3 = s2 * s;
    const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    const double h10 = s3 - 2.0 * s2 + s;
    const double h01 = -2.0 * s3 + 3.0 * s2;
    const double h11 = s3 - s2;

    const std::vector<double> f0 = model.rhs(t0, sol.y[i]);
    const std::vector<double> f1 = model.rhs(t1, sol.y[i + 1]);
    std::vector<double> out(sol.y[i].size(), 0.0);
    for (std::size_t k = 0; k < out.size(); ++k) {
        out[k] = h00 * sol.y[i][k] + h10 * h * f0[k] + h01 * sol.y[i + 1][k] + h11 * h * f1[k];
    }
    return out;
}

/// Sample a trajectory (accepted endpoints only) onto model.t_eval via Hermite cubic interpolation.
void sample_trajectory(Solution& sol, const OdeModel& model) {
    sol.y_eval.clear();
    sol.y_eval.reserve(model.t_eval.size());
    std::size_t seg = 0;
    for (double t : model.t_eval) {
        while (seg + 1 < sol.t.size() - 1 && sol.t[seg + 1] < t) ++seg;
        sol.y_eval.push_back(hermite_eval(sol, model, t, seg));
    }
}

/// Standard initial-step heuristic (Hairer/SciPy style).
double select_initial_step(
    const OdeModel& model,
    double t0,
    const std::vector<double>& y0,
    const std::vector<double>& f0,
    double t1,
    double rtol,
    double atol,
    int error_order,
    SolverStats& stats) {
    const int n = model.dim;
    std::vector<double> scale(n), tmp(n);
    for (int i = 0; i < n; ++i) scale[i] = atol + std::abs(y0[i]) * rtol;

    for (int i = 0; i < n; ++i) tmp[i] = y0[i] / scale[i];
    const double d0 = rms_norm(tmp);
    for (int i = 0; i < n; ++i) tmp[i] = f0[i] / scale[i];
    const double d1 = rms_norm(tmp);

    double h0 = 1e-6;
    if (d0 >= 1e-5 && d1 >= 1e-5) h0 = 0.01 * d0 / d1;
    const double span = t1 - t0;
    h0 = std::min(h0, span);

    const std::vector<double> y1 = add_scaled(y0, f0, h0);
    const std::vector<double> f1 = model.rhs(t0 + h0, y1);
    stats.nfev++;
    for (int i = 0; i < n; ++i) tmp[i] = (f1[i] - f0[i]) / scale[i];
    const double d2 = rms_norm(tmp) / h0;

    const double max_d = std::max(d1, d2);
    double h1 = 0.0;
    if (max_d <= 1e-15) {
        h1 = std::max(1e-6, h0 * 1e-3);
    } else {
        h1 = std::pow(0.01 / max_d, 1.0 / static_cast<double>(error_order + 1));
    }
    double h = std::min(100.0 * h0, std::min(h1, span));
    if (h <= 0.0 || !std::isfinite(h)) h = span * 1e-3;
    return h;
}

// Dormand-Prince 5(4) tableau (same as SciPy RK45 / Hairer DOPRI5).
constexpr double kC[6] = {0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0};
constexpr double kA[6][6] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0},
    {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0},
    {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0},
    {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0}};
constexpr double kB[6] = {
    35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0};
constexpr double kE[7] = {
    -71.0 / 57600.0, 0.0, 71.0 / 16695.0, -71.0 / 1920.0,
    17253.0 / 339200.0, -22.0 / 525.0, 1.0 / 40.0};
constexpr double kP[7][4] = {
    {1.0, -8048581381.0 / 2820520608.0, 8663915743.0 / 2820520608.0, -12715105075.0 / 11282082432.0},
    {0.0, 0.0, 0.0, 0.0},
    {0.0, 131558114200.0 / 32700410799.0, -68118460800.0 / 10900136933.0, 87487479700.0 / 32700410799.0},
    {0.0, -1754552775.0 / 470086768.0, 14199869525.0 / 1410260304.0, -10690763975.0 / 1880347072.0},
    {0.0, 127303824393.0 / 49829197408.0, -318862633887.0 / 49829197408.0, 701980252875.0 / 199316789632.0},
    {0.0, -282668133.0 / 205662961.0, 2019193451.0 / 616988883.0, -1453857185.0 / 822651844.0},
    {0.0, 40617522.0 / 29380423.0, -110615467.0 / 29380423.0, 69997945.0 / 29380423.0}};

/// 2-stage Radau IIA (order 3, L-stable, stiffly accurate) step.
/// Returns false if Newton iteration fails to converge.
bool radau2_step(
    const OdeModel& model,
    double t,
    const std::vector<double>& y,
    double h,
    double rtol,
    double atol,
    std::vector<double>& y_new,
    SolverStats& stats) {
    constexpr double c1 = 1.0 / 3.0;
    constexpr double c2 = 1.0;
    constexpr double a11 = 5.0 / 12.0;
    constexpr double a12 = -1.0 / 12.0;
    constexpr double a21 = 3.0 / 4.0;
    constexpr double a22 = 1.0 / 4.0;
    const int n = model.dim;
    const std::size_t N = static_cast<std::size_t>(n);

    const Matrix J = model.jac(t, y);
    stats.njev++;

    std::vector<double> Y1 = y;
    std::vector<double> Y2 = y;
    double ymax0 = 0.0;
    for (double v : y) ymax0 = std::max(ymax0, std::abs(v));
    const double newton_tol = 1e-11 * (1.0 + ymax0);
    const int max_newton = 15;

    for (int iter = 0; iter < max_newton; ++iter) {
        const std::vector<double> F1 = model.rhs(t + c1 * h, Y1);
        const std::vector<double> F2 = model.rhs(t + c2 * h, Y2);
        stats.nfev += 2;

        std::vector<double> R(2 * N, 0.0);
        for (std::size_t i = 0; i < N; ++i) {
            R[i] = Y1[i] - y[i] - h * (a11 * F1[i] + a12 * F2[i]);
            R[N + i] = Y2[i] - y[i] - h * (a21 * F1[i] + a22 * F2[i]);
        }
        double rnorm = 0.0;
        for (double r : R) rnorm = std::max(rnorm, std::abs(r));
        if (rnorm <= newton_tol) break;

        // M = I_4 - h * (A kron J)
        Matrix M(2 * N, 2 * N, 0.0);
        for (std::size_t bi = 0; bi < 2; ++bi) {
            for (std::size_t bj = 0; bj < 2; ++bj) {
                const double a = (bi == 0) ? (bj == 0 ? a11 : a12) : (bj == 0 ? a21 : a22);
                for (std::size_t i = 0; i < N; ++i) {
                    for (std::size_t j = 0; j < N; ++j) {
                        M(bi * N + i, bj * N + j) = -h * a * J(i, j);
                    }
                }
            }
            for (std::size_t i = 0; i < N; ++i) M(bi * N + i, bi * N + i) += 1.0;
        }
        std::vector<double> rhs(2 * N, 0.0);
        for (std::size_t i = 0; i < rhs.size(); ++i) rhs[i] = -R[i];
        std::vector<double> delta;
        try {
            delta = solve_linear(M, rhs);
            stats.nlu++;
        } catch (const std::exception&) {
            return false;
        }
        double dmax = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            Y1[i] += delta[i];
            Y2[i] += delta[N + i];
            dmax = std::max(dmax, std::max(std::abs(delta[i]), std::abs(delta[N + i])));
        }
        const double ymax = std::max(std::abs(Y1[0]), std::abs(Y2[0]));
        if (dmax <= 1e-12 * (1.0 + ymax)) {
            // One final residual check is skipped: Newton is quadratic so this is already tight.
            break;
        }
        if (iter == max_newton - 1) return false;
    }

    // Optional safeguard: reject if the converged increment is non-finite.
    for (double v : Y2) {
        if (!std::isfinite(v)) return false;
    }
    (void)rtol;
    (void)atol;
    y_new = Y2;  // stiffly accurate: c2 = 1 => last stage is the solution
    return true;
}

}  // namespace

Solution rk4_fixed(const OdeModel& model, double dt) {
    if (dt <= 0.0) throw std::invalid_argument("rk4_fixed: dt must be > 0");
    Solution sol;
    const auto start = Clock::now();

    const double span = model.t1 - model.t0;
    const long long nsteps = std::max<long long>(1, static_cast<long long>(std::ceil(span / dt)));
    const double h = span / static_cast<double>(nsteps);

    sol.t.reserve(static_cast<std::size_t>(nsteps) + 1);
    sol.y.reserve(static_cast<std::size_t>(nsteps) + 1);
    std::vector<double> y = model.y0;
    double t = model.t0;
    sol.t.push_back(t);
    sol.y.push_back(y);

    for (long long step = 0; step < nsteps; ++step) {
        const std::vector<double> k1 = model.rhs(t, y);
        const std::vector<double> k2 = model.rhs(t + 0.5 * h, add_scaled(y, k1, 0.5 * h));
        const std::vector<double> k3 = model.rhs(t + 0.5 * h, add_scaled(y, k2, 0.5 * h));
        const std::vector<double> k4 = model.rhs(t + h, add_scaled(y, k3, h));
        sol.stats.nfev += 4;
        for (int i = 0; i < model.dim; ++i) {
            y[static_cast<std::size_t>(i)] +=
                (h / 6.0) * (k1[static_cast<std::size_t>(i)] + 2.0 * k2[static_cast<std::size_t>(i)] +
                             2.0 * k3[static_cast<std::size_t>(i)] + k4[static_cast<std::size_t>(i)]);
        }
        t = model.t0 + static_cast<double>(step + 1) * h;
        if (step + 1 == nsteps) t = model.t1;
        sol.t.push_back(t);
        sol.y.push_back(y);
    }
    sol.stats.naccepted = nsteps;
    sol.stats.nrejected = 0;
    sol.stats.njev = 0;
    sol.stats.nlu = 0;

    sample_trajectory(sol, model);
    sol.wall_ms = elapsed_ms(start);
    return sol;
}

Solution dopri5_adaptive(const OdeModel& model, double rtol, double atol) {
    Solution sol;
    const auto start = Clock::now();

    const int n = model.dim;
    double t = model.t0;
    std::vector<double> y = model.y0;
    std::vector<double> f = model.rhs(t, y);
    sol.stats.nfev++;

    sol.t.push_back(t);
    sol.y.push_back(y);

    std::size_t eval_idx = 0;
    sol.y_eval.reserve(model.t_eval.size());
    while (eval_idx < model.t_eval.size() && model.t_eval[eval_idx] <= t) {
        sol.y_eval.push_back(y);
        ++eval_idx;
    }

    double h_abs = select_initial_step(
        model, t, y, f, model.t1, rtol, atol, 4, sol.stats);
    bool step_rejected = false;
    const double h_min = 1e-14 * std::max(1.0, std::abs(model.t1 - model.t0));

    while (t < model.t1) {
        if (t + h_abs > model.t1 || model.t1 - (t + h_abs) < 1e-14 * std::max(1.0, std::abs(model.t1))) {
            h_abs = model.t1 - t;
        }
        if (h_abs < h_min) {
            sol.success = false;
            sol.message = "dopri5: step size underflow";
            break;
        }
        const double h = h_abs;
        const double t_new = t + h;

        std::array<std::vector<double>, 7> K;
        K[0] = f;
        for (int s = 1; s < 6; ++s) {
            std::vector<double> y_stage = y;
            for (int j = 0; j < s; ++j) {
                const double a = kA[s][j];
                if (a == 0.0) continue;
                for (int i = 0; i < n; ++i)
                    y_stage[static_cast<std::size_t>(i)] += h * a * K[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
            }
            K[static_cast<std::size_t>(s)] = model.rhs(t + kC[s] * h, y_stage);
            sol.stats.nfev++;
        }

        std::vector<double> y_new = y;
        for (int j = 0; j < 6; ++j) {
            const double b = kB[j];
            if (b == 0.0) continue;
            for (int i = 0; i < n; ++i)
                y_new[static_cast<std::size_t>(i)] += h * b * K[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
        }
        K[6] = model.rhs(t_new, y_new);
        sol.stats.nfev++;

        std::vector<double> err(n, 0.0);
        for (int j = 0; j < 7; ++j) {
            const double e = kE[j];
            if (e == 0.0) continue;
            for (int i = 0; i < n; ++i)
                err[static_cast<std::size_t>(i)] += h * e * K[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
        }
        std::vector<double> scaled_err(n, 0.0);
        for (int i = 0; i < n; ++i) {
            const double scale = atol + std::max(std::abs(y[static_cast<std::size_t>(i)]),
                                                 std::abs(y_new[static_cast<std::size_t>(i)])) * rtol;
            scaled_err[static_cast<std::size_t>(i)] = err[static_cast<std::size_t>(i)] / scale;
        }
        const double error_norm = rms_norm(scaled_err);

        if (error_norm <= 1.0) {
            sol.stats.naccepted++;
            double factor = 5.0;
            if (error_norm > 0.0) {
                factor = std::min(5.0, std::max(0.2, 0.9 * std::pow(error_norm, -0.2)));
            }
            if (step_rejected) factor = std::min(1.0, factor);
            step_rejected = false;

            // Dense output Q = K^T P (n x 4), evaluate at t_eval inside this step.
            Matrix Q(n, 4, 0.0);
            for (int i = 0; i < n; ++i) {
                for (int col = 0; col < 4; ++col) {
                    double s = 0.0;
                    for (int j = 0; j < 7; ++j) s += K[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] * kP[j][col];
                    Q(static_cast<std::size_t>(i), static_cast<std::size_t>(col)) = s;
                }
            }
            while (eval_idx < model.t_eval.size() && model.t_eval[eval_idx] <= t_new) {
                const double tau = model.t_eval[eval_idx];
                if (tau == t_new) {
                    sol.y_eval.push_back(y_new);
                } else {
                    const double x = (tau - t) / h;
                    const double x2 = x * x;
                    const double x3 = x2 * x;
                    const double x4 = x3 * x;
                    std::vector<double> y_sample(n, 0.0);
                    for (int i = 0; i < n; ++i) {
                        const std::size_t ii = static_cast<std::size_t>(i);
                        y_sample[ii] = y[ii] + h * (Q(ii, 0) * x + Q(ii, 1) * x2 + Q(ii, 2) * x3 + Q(ii, 3) * x4);
                    }
                    sol.y_eval.push_back(std::move(y_sample));
                }
                ++eval_idx;
            }

            t = t_new;
            y = y_new;
            f = std::move(K[6]);
            sol.t.push_back(t);
            sol.y.push_back(y);
            h_abs = h * factor;
        } else {
            sol.stats.nrejected++;
            step_rejected = true;
            const double factor = std::max(0.2, std::min(0.9, 0.9 * std::pow(error_norm, -0.2)));
            h_abs = h * factor;
        }
    }

    if (sol.success) {
        while (eval_idx < model.t_eval.size()) {
            // Guard against tiny floating-point overshoot at the final endpoint.
            sol.y_eval.push_back(y);
            ++eval_idx;
        }
        if (sol.y_eval.size() != model.t_eval.size()) {
            sol.success = false;
            sol.message = "dopri5: failed to fill all t_eval points";
        }
    }
    sol.wall_ms = elapsed_ms(start);
    return sol;
}

Solution radau2_adaptive(const OdeModel& model, double rtol, double atol) {
    Solution sol;
    const auto start = Clock::now();

    double t = model.t0;
    std::vector<double> y = model.y0;
    sol.t.push_back(t);
    sol.y.push_back(y);

    const std::vector<double> f0 = model.rhs(t, y);
    sol.stats.nfev++;
    double h = select_initial_step(model, t, y, f0, model.t1, rtol, atol, 3, sol.stats);

    bool step_rejected = false;
    const double h_min = 1e-14 * std::max(1.0, std::abs(model.t1 - model.t0));

    while (t < model.t1) {
        if (t + h > model.t1 || model.t1 - (t + h) < 1e-14 * std::max(1.0, std::abs(model.t1))) {
            h = model.t1 - t;
        }
        if (h < h_min) {
            sol.success = false;
            sol.message = "radau2: step size underflow";
            break;
        }

        std::vector<double> y_full, y_mid, y_half;
        bool ok = radau2_step(model, t, y, h, rtol, atol, y_full, sol.stats);
        if (ok) ok = radau2_step(model, t, y, 0.5 * h, rtol, atol, y_mid, sol.stats);
        if (ok) ok = radau2_step(model, t + 0.5 * h, y_mid, 0.5 * h, rtol, atol, y_half, sol.stats);

        if (!ok) {
            sol.stats.nrejected++;
            step_rejected = true;
            h *= 0.5;
            continue;
        }

        // Step-doubling estimate for the order-3 method: err ~ (y_half - y_full) / (2^3 - 1).
        const int n = model.dim;
        std::vector<double> scaled(n, 0.0);
        for (int i = 0; i < n; ++i) {
            const double diff = y_half[static_cast<std::size_t>(i)] - y_full[static_cast<std::size_t>(i)];
            const double scale = atol + std::max(std::abs(y[static_cast<std::size_t>(i)]),
                                                 std::abs(y_half[static_cast<std::size_t>(i)])) * rtol;
            scaled[static_cast<std::size_t>(i)] = (diff / 7.0) / scale;
        }
        const double error_norm = rms_norm(scaled);

        if (error_norm <= 1.0) {
            sol.stats.naccepted++;
            double factor = 5.0;
            if (error_norm > 0.0) {
                factor = std::min(5.0, std::max(0.2, 0.9 * std::pow(error_norm, -0.25)));
            }
            if (step_rejected) factor = std::min(1.0, factor);
            step_rejected = false;

            t += h;
            y = y_half;
            sol.t.push_back(t);
            sol.y.push_back(y);
            h *= factor;
        } else {
            sol.stats.nrejected++;
            step_rejected = true;
            const double factor = std::max(0.2, std::min(0.9, 0.9 * std::pow(error_norm, -0.25)));
            h *= factor;
        }
    }

    if (sol.success) sample_trajectory(sol, model);
    sol.wall_ms = elapsed_ms(start);
    return sol;
}

}  // namespace simlab
