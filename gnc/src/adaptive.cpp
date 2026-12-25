#include "simlab/gnc/adaptive.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace simlab::gnc {

namespace {
// Dormand-Prince 5(4) tableau (same as SciPy RK45 / Hairer DOPRI5).
constexpr double kC[6] = {0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0};
constexpr double kA[6][6] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0},
    {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0},
    {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0},
    {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0}};
constexpr double kB[6] = {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0};
constexpr double kE[7] = {-71.0 / 57600.0, 0.0, 71.0 / 16695.0, -71.0 / 1920.0,
                          17253.0 / 339200.0, -22.0 / 525.0, 1.0 / 40.0};
constexpr double kP[7][4] = {
    {1.0, -8048581381.0 / 2820520608.0, 8663915743.0 / 2820520608.0, -12715105075.0 / 11282082432.0},
    {0.0, 0.0, 0.0, 0.0},
    {0.0, 131558114200.0 / 32700410799.0, -68118460800.0 / 10900136933.0, 87487479700.0 / 32700410799.0},
    {0.0, -1754552775.0 / 470086768.0, 14199869525.0 / 1410260304.0, -10690763975.0 / 1880347072.0},
    {0.0, 127303824393.0 / 49829197408.0, -318862633887.0 / 49829197408.0, 701980252875.0 / 199316789632.0},
    {0.0, -282668133.0 / 205662961.0, 2019193451.0 / 616988883.0, -1453857185.0 / 822651844.0},
    {0.0, 40617522.0 / 29380423.0, -110615467.0 / 29380423.0, 69997945.0 / 29380423.0}};

inline double safe_mul(double a, double b) { return a == 0.0 ? 0.0 : a * b; }

StateVec sanitize(StateVec y) {
    const double qn = std::sqrt(y[6] * y[6] + y[7] * y[7] + y[8] * y[8] + y[9] * y[9]);
    if (qn > 0.0 && std::isfinite(qn)) {
        for (int i = 6; i <= 9; ++i) y[static_cast<std::size_t>(i)] /= qn;
    }
    y[13] = std::max(0.0, y[13]);
    y[14] = std::max(0.0, y[14]);
    return y;
}

bool all_finite(const StateVec& y) {
    for (double v : y) if (!std::isfinite(v)) return false;
    return true;
}
}  // namespace

StateVec DensePolynomial::eval(double t, double rtol, double atol) const {
    (void)rtol;
    (void)atol;
    if (t <= t0) return sanitize(y0);
    if (t >= t0 + h) return sanitize(y1);
    const double x = (t - t0) / h;
    const double x2 = x * x, x3 = x2 * x, x4 = x3 * x;
    StateVec out{};
    for (int i = 0; i < kTruthDim; ++i) {
        const auto ii = static_cast<std::size_t>(i);
        out[ii] = y0[ii] + h * (q[ii][0] * x + q[ii][1] * x2 + q[ii][2] * x3 + q[ii][3] * x4);
    }
    return sanitize(out);
}

AdaptiveResult integrate_adaptive(const Plant& plant, double t0, const StateVec& y0, double t1,
                                  const ActuatorCommand& cmd, const AdaptiveOptions& opts) {
    AdaptiveResult res;
    res.t_reached = t0;
    res.y = sanitize(y0);
    if (!all_finite(res.y)) {
        res.success = false;
        res.message = "adaptive: non-finite initial state";
        return res;
    }
    if (t1 <= t0) return res;
    res.h_min = std::numeric_limits<double>::infinity();
    res.h_max = 0.0;

    double t = t0;
    StateVec y = res.y;
    StateVec f = plant.derivative(t, y, cmd);
    res.nfev++;
    if (!all_finite(f)) {
        res.success = false;
        res.message = "adaptive: non-finite initial derivative";
        return res;
    }

    const double h_guess = std::min(opts.max_step, t1 - t0);
    double h_abs = std::max(opts.min_step, std::min(t1 - t, h_guess));
    int reject_streak = 0;
    bool last_rejected = false;
    long long total_attempts = 0;

    while (t < t1) {
        const double remaining = t1 - t;
        const double snap = 1e-11 * std::max(1.0, std::abs(t1));
        if (remaining <= snap) { t = t1; res.t_reached = t1; break; }
        if (h_abs > remaining || remaining - h_abs < snap) h_abs = remaining;
        if (h_abs < opts.min_step) {
            res.success = false;
            res.message = "adaptive: step size underflow";
            break;
        }
        if (++total_attempts > 100000) {
            res.success = false;
            res.message = "adaptive: attempt limit exceeded";
            break;
        }
        const double h = h_abs;
        const double t_new = t + h;
        std::array<StateVec, 7> K;
        K[0] = f;
        bool stage_finite = true;
        for (int s = 1; s < 6; ++s) {
            StateVec ys = y;
            for (int j = 0; j < s; ++j) {
                const double a = kA[s][j];
                if (a == 0.0) continue;
                for (int i = 0; i < kTruthDim; ++i)
                    ys[static_cast<std::size_t>(i)] += h * a * K[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
            }
            K[static_cast<std::size_t>(s)] = plant.derivative(t + kC[s] * h, ys, cmd);
            res.nfev++;
            if (!all_finite(K[static_cast<std::size_t>(s)])) { stage_finite = false; break; }
        }
        if (!stage_finite) {
            res.rejected++;
            reject_streak++;
            last_rejected = true;
            h_abs = h * 0.2;
            if (h_abs < opts.min_step || reject_streak > 40) {
                res.success = false;
                res.message = "adaptive: non-finite stage derivative";
                break;
            }
            continue;
        }
        StateVec y_new = y;
        for (int j = 0; j < 6; ++j) {
            const double b = kB[j];
            if (b == 0.0) continue;
            for (int i = 0; i < kTruthDim; ++i)
                y_new[static_cast<std::size_t>(i)] += h * b * K[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
        }
        y_new = sanitize(y_new);
        K[6] = plant.derivative(t_new, y_new, cmd);
        res.nfev++;
        if (!all_finite(K[6]) || !all_finite(y_new)) {
            res.rejected++;
            reject_streak++;
            last_rejected = true;
            h_abs = h * 0.2;
            if (h_abs < opts.min_step || reject_streak > 40) {
                res.success = false;
                res.message = "adaptive: non-finite endpoint derivative";
                break;
            }
            continue;
        }

        double err_sq = 0.0;
        for (int i = 0; i < kTruthDim; ++i) {
            double e = 0.0;
            for (int j = 0; j < 7; ++j) e += safe_mul(kE[j], K[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]);
            e *= h;
            const double scale = opts.atol + opts.rtol * std::max(std::abs(y[static_cast<std::size_t>(i)]),
                                                                  std::abs(y_new[static_cast<std::size_t>(i)]));
            const double se = e / std::max(scale, 1e-300);
            err_sq += se * se;
        }
        const double error_norm = std::sqrt(err_sq / static_cast<double>(kTruthDim));
        // A propellant clamp inside the step is an event-like discontinuity; reject and
        // isolate it rather than trusting the polynomial over the crossing.
        const bool prop_clamped = (y[13] > 1e-10 && y_new[13] <= 1e-12) || (y[14] > 1e-10 && y_new[14] <= 1e-12);
        // Shrink onto a propellant-depletion event until it is isolated to a few
        // microseconds, then accept the event step. The rest of the interval is
        // integrated with the corresponding mass flow already at zero.
        const bool isolated_event = prop_clamped && std::isfinite(error_norm) && error_norm <= 1.0 && h <= 1e-5;

        if (!std::isfinite(error_norm) || error_norm > 1.0 || (prop_clamped && !isolated_event)) {
            res.rejected++;
            reject_streak++;
            last_rejected = true;
            double factor = 0.2;
            if (std::isfinite(error_norm) && error_norm > 0.0 && !prop_clamped)
                factor = std::max(0.2, std::min(0.9, 0.9 * std::pow(error_norm, -0.2)));
            h_abs = h * factor;
            if (h_abs < opts.min_step || reject_streak > 80) {
                res.success = false;
                res.message = prop_clamped ? "adaptive: step size underflow at propellant depletion event"
                                           : "adaptive: step size underflow from error control";
                break;
            }
            continue;
        }

        // Accept. Build dense output Q = K^T P for this step.
        DensePolynomial poly;
        poly.t0 = t;
        poly.h = h;
        poly.y0 = y;
        poly.y1 = y_new;
        for (int i = 0; i < kTruthDim; ++i) {
            for (int col = 0; col < 4; ++col) {
                double s = 0.0;
                for (int j = 0; j < 7; ++j) s += K[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] * kP[j][col];
                poly.q[static_cast<std::size_t>(i)][static_cast<std::size_t>(col)] = s;
            }
        }
        res.segments.push_back(poly);
        res.accepted++;
        res.h_min = std::min(res.h_min, h);
        res.h_max = std::max(res.h_max, h);
        reject_streak = 0;
        t = t_new;
        y = y_new;
        f = K[6];
        res.t_reached = t;
        res.y = y;

        double factor = 5.0;
        if (error_norm > 0.0) factor = std::min(5.0, std::max(0.2, 0.9 * std::pow(error_norm, -0.2)));
        if (last_rejected) factor = std::min(1.0, factor);
        last_rejected = false;
        h_abs = h * factor;
        if (h_abs > opts.max_step) h_abs = opts.max_step;
    }
    if (res.success) res.t_reached = t;
    if (res.accepted == 0) res.h_min = 0.0;
    return res;
}

StateVec dense_eval(const AdaptiveResult& result, double t, const AdaptiveOptions& opts) {
    if (result.segments.empty()) return result.y;
    if (t <= result.segments.front().t0) return sanitize(result.segments.front().y0);
    for (const auto& seg : result.segments) {
        if (t <= seg.t0 + seg.h + 1e-12) return seg.eval(t, opts.rtol, opts.atol);
    }
    return sanitize(result.segments.back().y1);
}

}  // namespace simlab::gnc
