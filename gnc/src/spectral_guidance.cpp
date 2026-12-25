#include "simlab/gnc/spectral_guidance.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

#ifdef GNC_HAS_IPOPT
#include <IpIpoptApplication.hpp>
#include <IpTNLP.hpp>
#endif

namespace simlab::gnc {

namespace {

constexpr int kN = 16;  // Chebyshev-Gauss-Lobatto nodes per phase

bool env_flag(const char* name) {
#ifdef _MSC_VER
    char* value = nullptr;
    std::size_t length = 0;
    const bool present = (_dupenv_s(&value, &length, name) == 0 && value != nullptr);
    std::free(value);
    return present;
#else
    return std::getenv(name) != nullptr;
#endif
}

struct Chebyshev {
    int n = kN;
    std::vector<double> x;
    std::vector<double> bw;
    std::vector<double> D;  // n*n row-major

    Chebyshev() {
        x.resize(static_cast<std::size_t>(n));
        bw.resize(static_cast<std::size_t>(n));
        D.assign(static_cast<std::size_t>(n * n), 0.0);
        for (int j = 0; j < n; ++j) {
            x[static_cast<std::size_t>(j)] = -std::cos(kPi * static_cast<double>(j) / static_cast<double>(n - 1));
            const double delta = (j == 0 || j == n - 1) ? 0.5 : 1.0;
            bw[static_cast<std::size_t>(j)] = ((j % 2) == 0 ? 1.0 : -1.0) * delta;
        }
        auto c = [&](int j) { return (j == 0 || j == n - 1) ? 2.0 : 1.0; };
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < n; ++j) {
                if (i == j) continue;
                const double sign = ((i + j) % 2 == 0) ? 1.0 : -1.0;
                // Ascending CGL nodes x_j = -cos(pi j/(N-1)): the negative sign
                // matches this ordering (D*x = +1, D*x^2 = 2x).
                const double v = -(c(i) / c(j)) * sign / (x[static_cast<std::size_t>(j)] - x[static_cast<std::size_t>(i)]);
                D[static_cast<std::size_t>(i * n + j)] = v;
                sum += v;
            }
            D[static_cast<std::size_t>(i * n + i)] = -sum;
        }
    }
    double d(int i, int j) const { return D[static_cast<std::size_t>(i * n + j)]; }
};

const Chebyshev& cheb() {
    static const Chebyshev c;
    return c;
}

template <typename F>
Vec3 interpolate_cheb(const std::vector<Vec3>& values, double tau, F component) {
    const auto& c = cheb();
    for (int j = 0; j < c.n; ++j) {
        if (std::abs(tau - c.x[static_cast<std::size_t>(j)]) < 1e-12) return values[static_cast<std::size_t>(j)];
    }
    double num[3] = {0.0, 0.0, 0.0}, den = 0.0;
    for (int j = 0; j < c.n; ++j) {
        const double xj = c.x[static_cast<std::size_t>(j)];
        const double w = c.bw[static_cast<std::size_t>(j)] / (tau - xj);
        const Vec3 v = values[static_cast<std::size_t>(j)];
        num[0] += w * v.x; num[1] += w * v.y; num[2] += w * v.z;
        den += w;
    }
    (void)component;
    if (std::abs(den) < 1e-15) return values.front();
    return Vec3{num[0] / den, num[1] / den, num[2] / den};
}

Vec3 target_plane_normal(const GuidanceConfig& cfg) {
    const double si = std::sin(cfg.target_inclination), ci = std::cos(cfg.target_inclination);
    return normalized(Vec3{si * std::sin(cfg.target_raan), -si * std::cos(cfg.target_raan), ci});
}

bool target_orbit_condition(const NavState& nav, const GuidanceConfig& cfg) {
    const OrbitElements el = orbital_elements(nav.r, nav.v, kMuEarth);
    if (!el.valid) return false;
    const double peri_alt = el.perigee_radius - kReEarth;
    const double apo_alt = el.apogee_radius - kReEarth;
    const bool plane_ok = std::abs(el.i - cfg.target_inclination) <= 0.5 * cfg.inclination_tolerance;
    return peri_alt >= cfg.target_perigee_alt + cfg.cutoff_perigee_margin &&
           std::abs(apo_alt - cfg.target_apogee_alt) <= cfg.apogee_band_halfwidth && plane_ok;
}

struct ProblemData {
    int N = kN;
    int P = 1;
    std::array<int, 3> burn{0, 0, 0};
    std::array<int, 3> offT{0, 0, 0};
    std::array<int, 3> offX{0, 0, 0};
    std::array<int, 3> offD{-1, -1, -1};
    int nvars = 0;
    int rowInitial = 0;
    int rowColloc = 0;
    int rowCont = 0;
    int rowTerm = 0;
    int rowNorm = 0;
    int rowAlt = 0;
    int ncons = 0;

    // Normalized constants.
    double alpha = 0.0;   // thrust acceleration scale T*TU/(M0*VU)
    double beta = 0.0;    // mass flow scale mdot*TU/M0
    double Rgoal = 1.0;
    double Rmin = 0.5;
    double mmin = 0.0;
    Vec3 n_t{0.0, 0.0, 1.0};
    double Tmin = 0.001;
    double Tmax = 6.0;
    std::array<double, 7> x0n{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0};

    int colX(int p, int i, int k) const { return offX[static_cast<std::size_t>(p)] + i * 7 + k; }
    int colD(int p, int i, int k) const { return offD[static_cast<std::size_t>(p)] + i * 3 + k; }
    int rowCollocAt(int p, int i, int k) const { return rowColloc + (p * N + i) * 7 + k; }
    int rowContAt(int q, int k) const { return rowCont + q * 7 + k; }
    int rowNormAt(int p, int i) const {
        int idx = 0;
        for (int q = 0; q < p; ++q) if (burn[static_cast<std::size_t>(q)]) idx += N;
        return rowNorm + idx + i;
    }
    int rowAltAt(int p, int i) const { return rowAlt + p * N + i; }
};

void build_layout(ProblemData& d) {
    int cursor = 3;
    for (int p = 0; p < 3; ++p) d.offT[static_cast<std::size_t>(p)] = p;
    for (int p = 0; p < d.P; ++p) {
        d.offX[static_cast<std::size_t>(p)] = cursor;
        cursor += d.N * 7;
        if (d.burn[static_cast<std::size_t>(p)]) {
            d.offD[static_cast<std::size_t>(p)] = cursor;
            cursor += d.N * 3;
        } else {
            d.offD[static_cast<std::size_t>(p)] = -1;
        }
    }
    d.nvars = cursor;
    d.rowInitial = 0;
    d.rowColloc = 7;
    d.rowCont = d.rowColloc + d.P * d.N * 7;
    d.rowTerm = d.rowCont + (d.P - 1) * 7;
    d.rowNorm = d.rowTerm + 5;
    int burn_count = 0;
    for (int p = 0; p < d.P; ++p) burn_count += d.burn[static_cast<std::size_t>(p)];
    d.rowAlt = d.rowNorm + burn_count * d.N;
    d.ncons = d.rowAlt + d.P * d.N;
}

void eval_constraints(const ProblemData& d, const double* x, double* g) {
    const int N = d.N;
    // Initial state.
    for (int k = 0; k < 7; ++k) g[k] = x[d.colX(0, 0, k)] - d.x0n[static_cast<std::size_t>(k)];

    // Collocation defects.
    for (int p = 0; p < d.P; ++p) {
        const double Tn = x[d.offT[static_cast<std::size_t>(p)]];
        for (int i = 0; i < N; ++i) {
            const int base = d.colX(p, i, 0);
            const Vec3 r{x[base], x[base + 1], x[base + 2]};
            const Vec3 v{x[base + 3], x[base + 4], x[base + 5]};
            const double m = x[base + 6];
            const double rn = std::max(norm(r), 1e-6);
            const Vec3 grav = r * (-1.0 / (rn * rn * rn));
            Vec3 dir{0.0, 0.0, 0.0};
            if (d.burn[static_cast<std::size_t>(p)]) {
                const int db = d.colD(p, i, 0);
                dir = Vec3{x[db], x[db + 1], x[db + 2]};
            }
            const Vec3 acc = grav + dir * (d.burn[static_cast<std::size_t>(p)] ? d.alpha / std::max(m, 1e-6) : 0.0);
            for (int k = 0; k < 7; ++k) {
                double sum = 0.0;
                for (int j = 0; j < N; ++j) sum += cheb().d(i, j) * x[d.colX(p, j, k)];
                double f = 0.0;
                if (k < 3) f = v[static_cast<std::size_t>(k)];
                else if (k < 6) f = acc[static_cast<std::size_t>(k - 3)];
                else f = d.burn[static_cast<std::size_t>(p)] ? -d.beta : 0.0;
                g[d.rowCollocAt(p, i, k)] = sum - 0.5 * Tn * f;
            }
        }
    }

    // Phase continuity.
    for (int p = 0; p + 1 < d.P; ++p) {
        for (int k = 0; k < 7; ++k) {
            g[d.rowContAt(p, k)] = x[d.colX(p + 1, 0, k)] - x[d.colX(p, N - 1, k)];
        }
    }

    // Terminal circular orbit in the target plane at the last node of the last phase.
    const int last = d.P - 1;
    const int b = d.colX(last, N - 1, 0);
    const Vec3 rf{x[b], x[b + 1], x[b + 2]};
    const Vec3 vf{x[b + 3], x[b + 4], x[b + 5]};
    const double rfn = norm(rf);
    g[d.rowTerm + 0] = rfn - d.Rgoal;
    g[d.rowTerm + 1] = dot(vf, vf) - 1.0 / d.Rgoal;
    g[d.rowTerm + 2] = dot(rf, vf);
    g[d.rowTerm + 3] = dot(rf, d.n_t);
    g[d.rowTerm + 4] = dot(vf, d.n_t);

    // Unit thrust directions.
    for (int p = 0; p < d.P; ++p) {
        if (!d.burn[static_cast<std::size_t>(p)]) continue;
        for (int i = 0; i < N; ++i) {
            const int db = d.colD(p, i, 0);
            const Vec3 dir{x[db], x[db + 1], x[db + 2]};
            g[d.rowNormAt(p, i)] = dot(dir, dir) - 1.0;
        }
    }

    // Minimum radius path constraints.
    for (int p = 0; p < d.P; ++p) {
        for (int i = 0; i < N; ++i) {
            const int base = d.colX(p, i, 0);
            const Vec3 r{x[base], x[base + 1], x[base + 2]};
            g[d.rowAltAt(p, i)] = norm(r) - d.Rmin;
        }
    }
}

template <typename Emit>
void enumerate_jacobian(const ProblemData& d, const double* x, Emit&& emit) {
    const int N = d.N;
    // Initial state.
    for (int k = 0; k < 7; ++k) emit(k, d.colX(0, 0, k), 1.0);

    // Collocation.
    for (int p = 0; p < d.P; ++p) {
        const int Tcol = d.offT[static_cast<std::size_t>(p)];
        const double Tn = x[Tcol];
        const bool is_burn = d.burn[static_cast<std::size_t>(p)] != 0;
        for (int i = 0; i < N; ++i) {
            const int base = d.colX(p, i, 0);
            const Vec3 r{x[base], x[base + 1], x[base + 2]};
            const Vec3 v{x[base + 3], x[base + 4], x[base + 5]};
            const double m = std::max(x[base + 6], 1e-6);
            const double rn = std::max(norm(r), 1e-6);
            const double r2 = rn * rn, r3 = r2 * rn, r5 = r3 * r2;
            Vec3 dir{0.0, 0.0, 0.0};
            if (is_burn) {
                const int db = d.colD(p, i, 0);
                dir = Vec3{x[db], x[db + 1], x[db + 2]};
            }
            for (int k = 0; k < 7; ++k) {
                const int row = d.rowCollocAt(p, i, k);
                for (int j = 0; j < N; ++j) emit(row, d.colX(p, j, k), cheb().d(i, j));
                if (k < 3) {
                    emit(row, d.colX(p, i, 3 + k), -0.5 * Tn);
                    emit(row, Tcol, -0.5 * x[d.colX(p, i, 3 + k)]);
                } else if (k < 6) {
                    const int kk = k - 3;
                    const double grav_k = -r[static_cast<std::size_t>(kk)] / r3;
                    const double acc_k = grav_k + (is_burn ? d.alpha * dir[static_cast<std::size_t>(kk)] / m : 0.0);
                    for (int l = 0; l < 3; ++l) {
                        const double delta = (l == kk) ? 1.0 : 0.0;
                        const double dgrav = -delta / r3 + 3.0 * r[static_cast<std::size_t>(kk)] * r[static_cast<std::size_t>(l)] / r5;
                        emit(row, d.colX(p, i, l), -0.5 * Tn * dgrav);
                    }
                    if (is_burn) {
                        emit(row, d.colX(p, i, 6), -0.5 * Tn * (-d.alpha * dir[static_cast<std::size_t>(kk)] / (m * m)));
                        emit(row, d.colD(p, i, kk), -0.5 * Tn * (d.alpha / m));
                    }
                    emit(row, Tcol, -0.5 * acc_k);
                } else {
                    if (is_burn) emit(row, Tcol, 0.5 * d.beta);
                }
            }
        }
    }

    // Continuity.
    for (int p = 0; p + 1 < d.P; ++p) {
        for (int k = 0; k < 7; ++k) {
            emit(d.rowContAt(p, k), d.colX(p + 1, 0, k), 1.0);
            emit(d.rowContAt(p, k), d.colX(p, N - 1, k), -1.0);
        }
    }

    // Terminal constraints.
    {
        const int last = d.P - 1;
        const int b = d.colX(last, N - 1, 0);
        const Vec3 rf{x[b], x[b + 1], x[b + 2]};
        const Vec3 vf{x[b + 3], x[b + 4], x[b + 5]};
        const double rfn = std::max(norm(rf), 1e-6);
        for (int l = 0; l < 3; ++l) {
            emit(d.rowTerm + 0, b + l, rf[static_cast<std::size_t>(l)] / rfn);
            emit(d.rowTerm + 1, b + 3 + l, 2.0 * vf[static_cast<std::size_t>(l)]);
            emit(d.rowTerm + 2, b + l, vf[static_cast<std::size_t>(l)]);
            emit(d.rowTerm + 2, b + 3 + l, rf[static_cast<std::size_t>(l)]);
            emit(d.rowTerm + 3, b + l, d.n_t[static_cast<std::size_t>(l)]);
            emit(d.rowTerm + 4, b + 3 + l, d.n_t[static_cast<std::size_t>(l)]);
        }
    }

    // Direction norms.
    for (int p = 0; p < d.P; ++p) {
        if (!d.burn[static_cast<std::size_t>(p)]) continue;
        for (int i = 0; i < N; ++i) {
            const int row = d.rowNormAt(p, i);
            for (int k = 0; k < 3; ++k) emit(row, d.colD(p, i, k), 2.0 * x[d.colD(p, i, k)]);
        }
    }

    // Altitude path constraints.
    for (int p = 0; p < d.P; ++p) {
        for (int i = 0; i < N; ++i) {
            const int base = d.colX(p, i, 0);
            const Vec3 r{x[base], x[base + 1], x[base + 2]};
            const double rn = std::max(norm(r), 1e-6);
            for (int l = 0; l < 3; ++l) emit(d.rowAltAt(p, i), base + l, r[static_cast<std::size_t>(l)] / rn);
        }
    }
}

#ifdef GNC_HAS_IPOPT

// Reference solves must be deterministic and MC workers must not oversubscribe
// the machine through nested BLAS/OpenMP threads. Configure the math runtime once,
// before the first MKL/MUMPS call, and keep all solver-internal threading at one.
void configure_solver_threads_once() {
    static const bool configured = [] {
#ifdef _WIN32
        _putenv_s("MKL_NUM_THREADS", "1");
        _putenv_s("MKL_DYNAMIC", "FALSE");
        _putenv_s("MKL_THREADING_LAYER", "SEQUENTIAL");
        _putenv_s("OMP_NUM_THREADS", "1");
        _putenv_s("KMP_NUM_THREADS", "1");
#else
        setenv("MKL_NUM_THREADS", "1", 1);
        setenv("MKL_DYNAMIC", "FALSE", 1);
        setenv("MKL_THREADING_LAYER", "SEQUENTIAL", 1);
        setenv("OMP_NUM_THREADS", "1", 1);
        setenv("KMP_NUM_THREADS", "1", 1);
#endif
        return true;
    }();
    (void)configured;
}

class InsertionTNLP final : public Ipopt::TNLP {
public:
    InsertionTNLP(const ProblemData& data, const std::vector<double>& guess)
        : d_(data), x_init_(guess), x_sol_(guess) {
        const auto& c = cheb();
        for (int i = 0; i < d_.N; ++i) {
            for (int j = 0; j < d_.N; ++j) {
                if (c.d(i, j) != 0.0) nnz_ += 1;  // one component, multiplied below
            }
        }
        nnz_ = 0;
        std::vector<int> r, cc;
        auto collector = [&](int row, int col, double) { r.push_back(row); cc.push_back(col); };
        std::vector<double> dummy(static_cast<std::size_t>(d_.nvars), 0.5);
        for (int p = 0; p < d_.P; ++p) dummy[static_cast<std::size_t>(d_.offT[static_cast<std::size_t>(p)])] = 0.1;
        for (int p = 0; p < d_.P; ++p) {
            const int b = d_.colX(p, 0, 0); dummy[static_cast<std::size_t>(b)] = 1.0; dummy[static_cast<std::size_t>(b + 1)] = 0.0; dummy[static_cast<std::size_t>(b + 2)] = 0.0;
            dummy[static_cast<std::size_t>(b + 3)] = 0.0; dummy[static_cast<std::size_t>(b + 4)] = 1.0; dummy[static_cast<std::size_t>(b + 5)] = 0.0;
            dummy[static_cast<std::size_t>(b + 6)] = 0.5;
            if (d_.burn[static_cast<std::size_t>(p)]) {
                const int db = d_.colD(p, 0, 0); dummy[static_cast<std::size_t>(db)] = 1.0; dummy[static_cast<std::size_t>(db + 1)] = 0.0; dummy[static_cast<std::size_t>(db + 2)] = 0.0;
            }
        }
        enumerate_jacobian(d_, dummy.data(), collector);
        rows_ = std::move(r); cols_ = std::move(cc);
        nnz_ = rows_.size();
    }

    bool get_nlp_info(Ipopt::Index& n, Ipopt::Index& m, Ipopt::Index& nnz_jac_g,
                      Ipopt::Index& nnz_h_lag, IndexStyleEnum& index_style) override {
        n = d_.nvars; m = d_.ncons; nnz_jac_g = static_cast<Ipopt::Index>(nnz_); nnz_h_lag = 0;
        index_style = TNLP::C_STYLE;
        return true;
    }

    bool get_bounds_info(Ipopt::Index n, Ipopt::Number* x_l, Ipopt::Number* x_u,
                         Ipopt::Index m, Ipopt::Number* g_l, Ipopt::Number* g_u) override {
        (void)n; (void)m;
        for (int v = 0; v < d_.nvars; ++v) { x_l[v] = -5.0; x_u[v] = 5.0; }
        for (int p = 0; p < d_.P; ++p) {
            x_l[d_.offT[static_cast<std::size_t>(p)]] = d_.Tmin;
            x_u[d_.offT[static_cast<std::size_t>(p)]] = d_.Tmax;
            for (int i = 0; i < d_.N; ++i) {
                for (int k = 0; k < 7; ++k) {
                    x_l[d_.colX(p, i, k)] = -5.0;
                    x_u[d_.colX(p, i, k)] = 5.0;
                }
                x_l[d_.colX(p, i, 6)] = d_.mmin;
                x_u[d_.colX(p, i, 6)] = 1.0;
                if (d_.burn[static_cast<std::size_t>(p)]) {
                    for (int k = 0; k < 3; ++k) {
                        x_l[d_.colD(p, i, k)] = -1.0;
                        x_u[d_.colD(p, i, k)] = 1.0;
                    }
                }
            }
        }
        for (int c = 0; c < d_.ncons; ++c) { g_l[c] = 0.0; g_u[c] = 0.0; }
        for (int c = d_.rowAlt; c < d_.ncons; ++c) { g_l[c] = 0.0; g_u[c] = 1e19; }
        return true;
    }

    bool get_starting_point(Ipopt::Index n, bool init_x, Ipopt::Number* x, bool init_z,
                            Ipopt::Number* z_L, Ipopt::Number* z_U, Ipopt::Index m,
                            bool init_lambda, Ipopt::Number* lambda) override {
        (void)n; (void)m;
        (void)z_L; (void)z_U; (void)lambda;
        if (init_x) for (int i = 0; i < d_.nvars; ++i) x[i] = x_init_[static_cast<std::size_t>(i)];
        (void)init_z; (void)init_lambda;
        return true;
    }

    bool eval_f(Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Number& obj_value) override {
        (void)n; (void)new_x;
        obj_value = -x[d_.colX(d_.P - 1, d_.N - 1, 6)];
        return true;
    }

    bool eval_grad_f(Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Number* grad_f) override {
        (void)n; (void)new_x;
        for (int i = 0; i < d_.nvars; ++i) grad_f[i] = 0.0;
        grad_f[d_.colX(d_.P - 1, d_.N - 1, 6)] = -1.0;
        return true;
    }

    bool eval_g(Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Index m, Ipopt::Number* g) override {
        (void)n; (void)new_x; (void)m;
        eval_constraints(d_, x, g);
        return true;
    }

    bool eval_jac_g(Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Index m,
                    Ipopt::Index nele_jac, Ipopt::Index* iRow, Ipopt::Index* jCol,
                    Ipopt::Number* values) override {
        (void)n; (void)new_x; (void)m; (void)nele_jac;
        if (values == nullptr) {
            for (std::size_t i = 0; i < rows_.size(); ++i) { iRow[i] = rows_[i]; jCol[i] = cols_[i]; }
        } else {
            std::size_t idx = 0;
            enumerate_jacobian(d_, x, [&](int, int, double val) { values[idx++] = val; });
        }
        return true;
    }

    bool eval_h(Ipopt::Index, const Ipopt::Number*, bool, Ipopt::Number, Ipopt::Index,
                const Ipopt::Number*, bool, Ipopt::Index, Ipopt::Index*, Ipopt::Index*,
                Ipopt::Number*) override {
        return false;  // limited-memory Hessian approximation
    }

    void finalize_solution(Ipopt::SolverReturn, Ipopt::Index n, const Ipopt::Number* x,
                           const Ipopt::Number*, const Ipopt::Number*, Ipopt::Index,
                           const Ipopt::Number*, const Ipopt::Number*, Ipopt::Number,
                           const Ipopt::IpoptData*, Ipopt::IpoptCalculatedQuantities*) override {
        x_sol_.assign(x, x + n);
        have_solution_ = true;
    }

    const std::vector<double>& solution() const { return x_sol_; }
    bool have_solution() const { return have_solution_; }

private:
    ProblemData d_;
    std::vector<double> x_init_;
    std::vector<double> x_sol_;
    std::vector<int> rows_, cols_;
    std::size_t nnz_ = 0;
    bool have_solution_ = false;
};

std::string status_name(Ipopt::ApplicationReturnStatus s) {
    switch (s) {
        case Ipopt::Solve_Succeeded: return "Solve_Succeeded";
        case Ipopt::Solved_To_Acceptable_Level: return "Solved_To_Acceptable_Level";
        case Ipopt::Infeasible_Problem_Detected: return "Infeasible_Problem_Detected";
        case Ipopt::Maximum_Iterations_Exceeded: return "Maximum_Iterations_Exceeded";
        case Ipopt::Maximum_CpuTime_Exceeded: return "Maximum_CpuTime_Exceeded";
        case Ipopt::Maximum_WallTime_Exceeded: return "Maximum_WallTime_Exceeded";
        case Ipopt::Restoration_Failed: return "Restoration_Failed";
        case Ipopt::Invalid_Number_Detected: return "Invalid_Number_Detected";
        case Ipopt::Not_Enough_Degrees_Of_Freedom: return "Not_Enough_Degrees_Of_Freedom";
        default: return "Ipopt_status_" + std::to_string(static_cast<int>(s));
    }
}
#endif  // GNC_HAS_IPOPT

struct GuessSample {
    double t = 0.0;
    Vec3 r{}, v{};
    double m = 0.0;
    double throttle = 0.0;
};

struct GuessTrajectory {
    bool ok = false;
    std::string error;
    std::array<int, 3> burn{0, 0, 0};
    int P = 0;
    std::array<double, 3> start{0.0, 0.0, 0.0};
    std::array<double, 3> duration{0.0, 0.0, 0.0};
    std::vector<GuessSample> samples;
};

// Forward-simulate the common classical insertion heuristic in the 3DOF nominal
// guidance model. It only produces initial guesses/fallbacks for the spectral law;
// the closed-loop plan itself is optimized by Ipopt.
bool simulate_guess(const VehicleSpec& vehicle, const GuidanceConfig& cfg, const NavState& nav,
                    double mass_kg, double prop_kg, const std::array<int, 3>& burn, int P,
                    GuessTrajectory& out) {
    const auto& st = vehicle.stages[2];
    const double thrust = st.thrust;
    const double isp = st.isp;
    const double mdot = thrust / (isp * kG0);
    const double m_dry = mass_kg - prop_kg;
    double m = mass_kg;
    Vec3 r = nav.r, v = nav.v;
    double t = 0.0;
    const double dt = 1.0;
    out.samples.clear();
    out.samples.push_back({0.0, r, v, m, 1.0});
    if (P != 1 && P != 3) { out.error = "unsupported_phase_count"; return false; }

    auto deriv = [&](const Vec3& rr, const Vec3& vv, const Vec3& dir, double thr) {
        const double rn = std::max(norm(rr), 1.0);
        const Vec3 g = rr * (-kMuEarth / (rn * rn * rn));
        return g + dir * (thrust * thr / std::max(m, 1.0));
    };

    bool finished = false;
    for (int step = 0; step < 6000 && !finished; ++step) {
        NavState ns;
        ns.r = r; ns.v = v; ns.valid = true;
        GuidanceOutput go = classical_guidance(0.0, 2, ns, cfg);
        Vec3 dir = normalized(go.desired_thrust_direction);
        bool cutoff = go.cutoff_request;
        double thr = (P == 1) ? 1.0 : go.throttle;
        if (cutoff) { finished = true; break; }
        double prop_left = m - m_dry;
        if (prop_left <= 1e-6) { finished = true; break; }
        const double thr_used = std::clamp(thr, 0.0, 1.0);
        // RK4 over one second with constant direction/throttle.
        const Vec3 k1r = v, k1v = deriv(r, v, dir, thr_used);
        const Vec3 r2 = r + k1r * (0.5 * dt), v2 = v + k1v * (0.5 * dt);
        const Vec3 k2r = v2, k2v = deriv(r2, v2, dir, thr_used);
        const Vec3 r3 = r + k2r * (0.5 * dt), v3 = v + k2v * (0.5 * dt);
        const Vec3 k3r = v3, k3v = deriv(r3, v3, dir, thr_used);
        const Vec3 r4 = r + k3r * dt, v4 = v + k3v * dt;
        const Vec3 k4r = v4, k4v = deriv(r4, v4, dir, thr_used);
        r += (k1r + k2r * 2.0 + k3r * 2.0 + k4r) * (dt / 6.0);
        v += (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (dt / 6.0);
        m -= mdot * thr_used * dt;
        if (m < m_dry) m = m_dry;
        t += dt;
        out.samples.push_back({t, r, v, m, thr_used});
        if (norm(r) - kReEarth < 40.0e3 && t > 30.0) { out.error = "guess_trajectory_reentered"; return false; }
        if (t > 3500.0) { out.error = "guess_trajectory_timeout"; return false; }
        (void)thr;
    }
    out.samples.back().throttle = 0.0;
    out.burn = burn;
    out.P = P;
    const double t_end = t;
    if (P == 1) {
        if (t_end < 2.0) { out.error = "guess_burn_too_short"; return false; }
        out.burn = {1, 0, 0};
        out.start = {0.0, 0.0, 0.0};
        out.duration = {t_end, 0.0, 0.0};
        out.ok = true;
        return true;
    }
    // P == 3: detect throttle transitions 1 -> 0 -> 1 using recorded samples.
    double t1 = -1.0, t2 = -1.0;
    bool in_coast = false;
    for (const auto& s : out.samples) {
        if (s.t <= 1.0) continue;
        if (!in_coast && t1 < 0.0 && s.throttle <= 0.5) { t1 = s.t; in_coast = true; }
        else if (in_coast && t2 < 0.0 && s.throttle >= 0.5) { t2 = s.t; }
    }
    if (t1 < 2.0 || t2 < t1 + 2.0 || t_end < t2 + 2.0) {
        out.error = "guess_phases_not_found";
        return false;
    }
    out.burn = {1, 0, 1};
    out.start = {0.0, t1, t2};
    out.duration = {t1, t2 - t1, t_end - t2};
    out.ok = true;
    return true;
}

void sample_at(const GuessTrajectory& tr, double t, Vec3& r, Vec3& v, double& m) {
    if (tr.samples.empty()) return;
    if (t <= tr.samples.front().t) { r = tr.samples.front().r; v = tr.samples.front().v; m = tr.samples.front().m; return; }
    if (t >= tr.samples.back().t) { r = tr.samples.back().r; v = tr.samples.back().v; m = tr.samples.back().m; return; }
    auto it = std::lower_bound(tr.samples.begin(), tr.samples.end(), t,
                               [](const GuessSample& s, double value) { return s.t < value; });
    if (it == tr.samples.begin()) { r = it->r; v = it->v; m = it->m; return; }
    const auto& b = *it;
    const auto& a = *(it - 1);
    const double w = (b.t > a.t) ? (t - a.t) / (b.t - a.t) : 0.0;
    r = a.r * (1.0 - w) + b.r * w;
    v = a.v * (1.0 - w) + b.v * w;
    m = a.m * (1.0 - w) + b.m * w;
}

}  // namespace

SpectralGuidance::SpectralGuidance(const VehicleSpec& vehicle, const GuidanceConfig& config)
    : vehicle_(vehicle), config_(config) {}

GuidanceOutput SpectralGuidance::command(double t, int active_stage, const NavState& nav) {
    GuidanceOutput out;
    out.desired_thrust_direction = normalized(nav.v);
    out.throttle = 1.0;

    // Stages 1-2 use the common classical ascent corridor for now. Only the final
    // stage runs the spectral insertion problem.
    if (active_stage < 2) {
        out = classical_guidance(t, active_stage, nav, config_);
        have_last_ = true;
        last_t_ = t;
        last_throttle_ = out.throttle;
        return out;
    }
    const auto& st3 = vehicle_.stages[2];
    const double mdot3 = st3.thrust / (st3.isp * kG0);
    if (!stage3_seen_) {
        stage3_seen_ = true;
        burn2_mode_ = false;
        burn1_done_ = false;
        prop_est_ = st3.prop_mass;
        rcs_est_ = vehicle_.rcs_prop_mass;
        plan_valid_ = false;
        last_replan_time_ = -1e9;
        next_replan_time_ = t;
        have_last_ = false;
        last_t_ = t;
        last_throttle_ = 0.0;
    }
    const double dt_prev = std::max(0.0, t - last_t_);
    if (have_last_ && last_throttle_ > 0.0) {
        prop_est_ = std::max(0.0, prop_est_ - mdot3 * last_throttle_ * dt_prev);
    }
    last_t_ = t;

    auto set_fallback = [&](bool count) {
        out = classical_guidance(t, 2, nav, config_);
        if (count) stats_.fallback_commands++;
        last_throttle_ = out.throttle;
        have_last_ = true;
        return out;
    };

    // A margin-tightened target orbit already satisfies the insertion box: no more
    // thrust is needed.
    if (target_orbit_condition(nav, config_)) {
        out.desired_thrust_direction = normalized(nav.v);
        out.throttle = 0.0;
        out.cutoff_request = true;
        last_throttle_ = 0.0;
        have_last_ = true;
        return out;
    }

    const OrbitElements el = orbital_elements(nav.r, nav.v, kMuEarth);
    const double apo_alt = el.valid ? (el.apogee_radius - kReEarth) : 1e30;
    const Vec3 up = normalized(nav.r);
    const double v_rad = dot(nav.v, up);
    const bool at_apogee = v_rad <= 0.0 ||
                           (el.valid && v_rad <= 30.0 && (el.apogee_radius - norm(nav.r)) <= 5000.0);

    if (!burn2_mode_ && plan_valid_ && plan_.n_phases == 3 && !burn1_done_) {
        // Burn-1 apogee feedback: terminate the burn when the osculating apogee
        // reaches the apogee predicted at the end of the optimized first burn. This
        // corrects thrust/mass dispersion during the long first burn even though the
        // plan itself was optimized on nominal onboard parameters.
        if (apo_alt >= plan_.burn1_apogee_alt - 1000.0) burn1_done_ = true;
        const double elapsed = t - plan_.start_time;
        if (elapsed > 1.6 * plan_.duration[0] + 120.0) burn1_done_ = true;  // safety guard
    }

    // Decide whether a new insertion solve is needed at this tick.
    const bool in_coast = plan_valid_ && plan_.n_phases == 3 && burn1_done_ && !burn2_mode_;
    bool need_solve = false;
    bool at_burn2_event = false;
    int solve_P = burn2_mode_ ? 1 : 3;
    std::array<int, 3> solve_burn = burn2_mode_ ? std::array<int, 3>{1, 0, 0} : std::array<int, 3>{1, 0, 1};

    if (!burn2_mode_) {
        if (!plan_valid_) {
            need_solve = (t >= next_replan_time_ - 1e-9);
        } else if (in_coast) {
            // If the optimized second burn is trivial (<3 s), execute it directly
            // from the retained three-phase plan instead of solving a near-empty
            // terminal-burn problem. Otherwise solve the terminal burn at actual
            // apogee crossing from the navigation state.
            if (at_apogee && plan_.duration[2] <= 3.0) {
                plan_.start_time = t - plan_.duration[0] - plan_.duration[1];
            } else if (at_apogee) {
                at_burn2_event = true;
                burn2_mode_ = true;
                solve_P = 1;
                solve_burn = {1, 0, 0};
                plan_valid_ = false;
                next_replan_time_ = t;
                need_solve = true;
            }
        }
    } else {
        // Burn-2 mode: solve a single-burn terminal problem, with periodic replans
        // during the burn and retries after a failure/expiry.
        solve_P = 1;
        solve_burn = {1, 0, 0};
        if (plan_valid_ && plan_.n_phases == 1) {
            const double elapsed = t - plan_.start_time;
            if (elapsed >= plan_.duration[0] - 1e-9) {
                plan_valid_ = false;
                next_replan_time_ = t;
            }
        }
        need_solve = !plan_valid_ || (t >= next_replan_time_ - 1e-9);
    }

    if (stats_.failures >= 3) need_solve = false;  // deterministic cap; classical fallback remains
    if (need_solve && prop_est_ > 0.5 && t >= next_replan_time_ - 1e-9) {
        stats_.attempts++;
        Plan new_plan;
        const auto t0 = std::chrono::steady_clock::now();
        std::string status_text;
        const bool ok = solve_plan(t, nav, solve_burn, solve_P, new_plan, stats_, status_text);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.last_solve_ms = ms;
        stats_.total_solve_ms += ms;
        stats_.max_solve_ms = std::max(stats_.max_solve_ms, ms);
        stats_.last_status = status_text;
        if (env_flag("GNC_SPECTRAL_DEBUG")) {
            std::fprintf(stderr, "SPECTRAL t=%.2f P=%d ok=%d status=%s ms=%.1f dur=(%.1f,%.1f,%.1f) mf=%.2f tv=%.2e\n",
                         t, solve_P, ok ? 1 : 0, status_text.c_str(), ms,
                         stats_.last_duration_burn1, stats_.last_duration_coast, stats_.last_duration_burn2,
                         stats_.last_final_mass_kg, stats_.last_terminal_violation);
        }
        if (ok) {
            new_plan.start_time = t;
            new_plan.valid = true;
            plan_ = new_plan;
            plan_valid_ = true;
            stats_.successes++;
            last_replan_time_ = t;
            if (solve_P == 3) {
                burn2_mode_ = false;
                burn1_done_ = false;
                next_replan_time_ = 1e30;  // event-driven: burn-1 apogee feedback, then apogee crossing
            } else {
                burn2_mode_ = true;
                next_replan_time_ = t + 15.0;  // periodic closed-loop terminal-burn replans
            }
        } else {
            stats_.failures++;
            if (plan_valid_) {
                stats_.fallback_after_valid_plan++;
                next_replan_time_ = t + 10.0;  // retained plan continues
            } else {
                next_replan_time_ = t + 10.0;  // classical fallback until the next attempt
            }
            if (at_burn2_event) {
                plan_valid_ = false;
                burn2_mode_ = true;
            }
        }
    }

    // Re-check burn-1 completion if a new three-phase plan was just installed.
    if (!burn2_mode_ && plan_valid_ && plan_.n_phases == 3 && !burn1_done_) {
        if (apo_alt >= plan_.burn1_apogee_alt - 1000.0) burn1_done_ = true;
    }

    // Execute the active plan.
    if (!burn2_mode_ && plan_valid_ && plan_.n_phases == 3) {
        if (!burn1_done_) {
            const double elapsed = t - plan_.start_time;
            const double dur = std::max(plan_.duration[0], 1e-6);
            const double tau = -1.0 + 2.0 * std::clamp(elapsed / dur, 0.0, 1.0);
            if (!plan_.dirs[0].empty()) out.desired_thrust_direction = normalized(interpolate_cheb(plan_.dirs[0], tau, 0));
            out.throttle = 1.0;
        } else {
            const double elapsed = t - plan_.start_time;
            const double coast_end = plan_.duration[0] + plan_.duration[1];
            if (elapsed >= coast_end - 1e-9) {
                const double local = elapsed - coast_end;
                const double d2 = std::max(plan_.duration[2], 1e-6);
                if (local > d2 + 0.5) {
                    plan_valid_ = false;
                    next_replan_time_ = t;
                    return set_fallback(true);
                }
                const double tau = -1.0 + 2.0 * std::clamp(local / d2, 0.0, 1.0);
                if (!plan_.dirs[2].empty()) out.desired_thrust_direction = normalized(interpolate_cheb(plan_.dirs[2], tau, 0));
                out.throttle = 1.0;
            } else {
                // Coast toward actual apogee. The terminal burn will be solved from the
                // navigation state when the apogee crossing is detected.
                out.throttle = 0.0;
                Vec3 d = normalized(nav.v);
                if (plan_.dirs[2].size() > 0) d = plan_.dirs[2].front();
                out.desired_thrust_direction = normalized(d);
            }
        }
        last_throttle_ = out.throttle;
        have_last_ = true;
        return out;
    }
    if (burn2_mode_ && plan_valid_ && plan_.n_phases == 1) {
        const double elapsed = t - plan_.start_time;
        const double dur = std::max(plan_.duration[0], 1e-6);
        const double tau = -1.0 + 2.0 * std::clamp(elapsed / dur, 0.0, 1.0);
        if (!plan_.dirs[0].empty()) out.desired_thrust_direction = normalized(interpolate_cheb(plan_.dirs[0], tau, 0));
        out.throttle = 1.0;
        last_throttle_ = out.throttle;
        have_last_ = true;
        return out;
    }

    // No usable plan: common classical insertion law is the deterministic fallback.
    return set_fallback(true);
}

bool SpectralGuidance::solve_plan(double t, const NavState& nav, const std::array<int, 3>& phase_types,
                                  int n_phases, Plan& out_plan, SpectralStats& stats,
                                  std::string& status_text) {
    (void)t;
#ifndef GNC_HAS_IPOPT
    (void)nav; (void)phase_types; (void)n_phases; (void)out_plan; (void)stats;
    status_text = "GNC_WITH_IPOPT_OFF";
    return false;
#else
    configure_solver_threads_once();
    const auto& st3 = vehicle_.stages[2];
    const double thrust = st3.thrust;
    const double isp = st3.isp;
    const double mdot = thrust / (isp * kG0);
    const double m_dry_total = vehicle_.payload_mass + st3.dry_mass + rcs_est_;
    const double mass0 = m_dry_total + std::max(prop_est_, 0.0);
    if (prop_est_ < 2.0 || mass0 <= 0.0) {
        status_text = "insufficient_propellant_estimate";
        return false;
    }

    ProblemData d;
    d.N = kN;
    d.P = n_phases;
    d.burn = phase_types;
    build_layout(d);
    const double DU = kReEarth + 300.0e3;
    const double TU = std::sqrt(DU * DU * DU / kMuEarth);
    const double VU = DU / TU;
    d.alpha = thrust * TU / (mass0 * VU);
    d.beta = mdot * TU / mass0;
    d.mmin = m_dry_total / mass0;
    const double target_alt = 0.5 * (config_.target_perigee_alt + config_.target_apogee_alt);
    d.Rgoal = (kReEarth + target_alt) / DU;
    d.Rmin = (kReEarth + 50.0e3) / DU;
    d.n_t = target_plane_normal(config_);
    d.x0n = {nav.r.x / DU, nav.r.y / DU, nav.r.z / DU,
             nav.v.x / VU, nav.v.y / VU, nav.v.z / VU, 1.0};

    // Build a dynamically consistent initial guess from the common insertion heuristic.
    GuessTrajectory tr;
    NavState nav0 = nav;
    if (!simulate_guess(vehicle_, config_, nav0, mass0, prop_est_, phase_types, n_phases, tr)) {
        status_text = "guess_failed:" + tr.error;
        return false;
    }

    std::vector<double> xg(static_cast<std::size_t>(d.nvars), 0.0);
    for (int p = 0; p < n_phases; ++p) {
        xg[static_cast<std::size_t>(d.offT[static_cast<std::size_t>(p)])] =
            std::clamp(tr.duration[static_cast<std::size_t>(p)] / TU, d.Tmin, d.Tmax);
        for (int i = 0; i < kN; ++i) {
            const double tau = cheb().x[static_cast<std::size_t>(i)];
            const double tq = tr.start[static_cast<std::size_t>(p)] +
                              0.5 * (tau + 1.0) * tr.duration[static_cast<std::size_t>(p)];
            Vec3 r, v; double m;
            sample_at(tr, tq, r, v, m);
            const int b = d.colX(p, i, 0);
            xg[static_cast<std::size_t>(b + 0)] = r.x / DU;
            xg[static_cast<std::size_t>(b + 1)] = r.y / DU;
            xg[static_cast<std::size_t>(b + 2)] = r.z / DU;
            xg[static_cast<std::size_t>(b + 3)] = v.x / VU;
            xg[static_cast<std::size_t>(b + 4)] = v.y / VU;
            xg[static_cast<std::size_t>(b + 5)] = v.z / VU;
            xg[static_cast<std::size_t>(b + 6)] = std::clamp(m / mass0, d.mmin, 1.0);
            if (d.burn[static_cast<std::size_t>(p)]) {
                NavState ns;
                ns.r = r; ns.v = v; ns.valid = true;
                GuidanceOutput go = classical_guidance(0.0, 2, ns, config_);
                Vec3 dir = normalized(go.desired_thrust_direction);
                if (!(norm(dir) > 0.5)) dir = normalized(v);
                const int db = d.colD(p, i, 0);
                xg[static_cast<std::size_t>(db + 0)] = dir.x;
                xg[static_cast<std::size_t>(db + 1)] = dir.y;
                xg[static_cast<std::size_t>(db + 2)] = dir.z;
            }
        }
    }
    // Initial state must be the current navigation state exactly.
    for (int k = 0; k < 7; ++k) xg[static_cast<std::size_t>(d.colX(0, 0, k))] = d.x0n[static_cast<std::size_t>(k)];

    Ipopt::SmartPtr<Ipopt::IpoptApplication> app = IpoptApplicationFactory();
    app->Options()->SetIntegerValue("print_level", 0);
    app->Options()->SetStringValue("sb", "yes");
    app->Options()->SetStringValue("linear_solver", "mumps");
    app->Options()->SetStringValue("hessian_approximation", "limited-memory");
    app->Options()->SetStringValue("mu_strategy", "adaptive");
    app->Options()->SetNumericValue("tol", 1e-7);
    app->Options()->SetNumericValue("acceptable_tol", 1e-5);
    app->Options()->SetIntegerValue("max_iter", 500);
    app->Options()->SetIntegerValue("print_frequency_iter", 10000);
    const Ipopt::ApplicationReturnStatus init_status = app->Initialize();
    if (init_status != Ipopt::Solve_Succeeded) {
        status_text = "ipopt_initialize_failed";
        return false;
    }
    Ipopt::SmartPtr<InsertionTNLP> nlp = new InsertionTNLP(d, xg);
    const Ipopt::ApplicationReturnStatus status = app->OptimizeTNLP(nlp);
    status_text = status_name(status);
    if (!nlp->have_solution()) return false;
    const auto& xs = nlp->solution();
    const bool status_ok = (status == Ipopt::Solve_Succeeded || status == Ipopt::Solved_To_Acceptable_Level);

    // Independent feasibility checks on the returned primal vector.
    std::vector<double> gc(static_cast<std::size_t>(d.ncons), 0.0);
    eval_constraints(d, xs.data(), gc.data());
    double term_viol = 0.0;
    for (int k = 0; k < 5; ++k) term_viol = std::max(term_viol, std::abs(gc[static_cast<std::size_t>(d.rowTerm + k)]));
    double norm_viol = 0.0;
    for (int p = 0; p < n_phases; ++p)
        if (d.burn[static_cast<std::size_t>(p)])
            for (int i = 0; i < kN; ++i) norm_viol = std::max(norm_viol, std::abs(gc[static_cast<std::size_t>(d.rowNormAt(p, i))]));
    double alt_viol = 0.0;
    for (int c = d.rowAlt; c < d.ncons; ++c) alt_viol = std::max(alt_viol, std::max(0.0, -gc[static_cast<std::size_t>(c)]));
    const double final_mass_norm = xs[static_cast<std::size_t>(d.colX(n_phases - 1, kN - 1, 6))];
    double burn_seconds = 0.0;
    for (int p = 0; p < n_phases; ++p)
        if (d.burn[static_cast<std::size_t>(p)]) burn_seconds += xs[static_cast<std::size_t>(d.offT[static_cast<std::size_t>(p)])] * TU;
    const double prop_used = mdot * burn_seconds;
    const bool feasible = std::isfinite(final_mass_norm) && final_mass_norm >= d.mmin - 2e-4 &&
                          prop_used <= prop_est_ + 1.0 && term_viol < 2e-4 && norm_viol < 2e-4 && alt_viol < 2e-3;
    stats.last_terminal_violation = term_viol;
    if (!(status_ok && feasible)) {
        status_text += feasible ? "" : "_rejected_infeasible";
        return false;
    }

    out_plan = Plan{};
    out_plan.n_phases = n_phases;
    out_plan.burn = phase_types;
    out_plan.final_mass_kg = final_mass_norm * mass0;
    out_plan.terminal_violation = term_viol;
    for (int p = 0; p < n_phases; ++p) {
        out_plan.duration[static_cast<std::size_t>(p)] =
            xs[static_cast<std::size_t>(d.offT[static_cast<std::size_t>(p)])] * TU;
        if (d.burn[static_cast<std::size_t>(p)]) {
            out_plan.dirs[static_cast<std::size_t>(p)].resize(kN);
            for (int i = 0; i < kN; ++i) {
                const int db = d.colD(p, i, 0);
                out_plan.dirs[static_cast<std::size_t>(p)][static_cast<std::size_t>(i)] =
                    normalized(Vec3{xs[static_cast<std::size_t>(db)], xs[static_cast<std::size_t>(db + 1)], xs[static_cast<std::size_t>(db + 2)]});
            }
        }
    }
    if (n_phases == 3) {
        const int b = d.colX(0, kN - 1, 0);
        const Vec3 rb{xs[static_cast<std::size_t>(b)] * DU, xs[static_cast<std::size_t>(b + 1)] * DU, xs[static_cast<std::size_t>(b + 2)] * DU};
        const Vec3 vb{xs[static_cast<std::size_t>(b + 3)] * VU, xs[static_cast<std::size_t>(b + 4)] * VU, xs[static_cast<std::size_t>(b + 5)] * VU};
        const OrbitElements elp = orbital_elements(rb, vb, kMuEarth);
        if (elp.valid) out_plan.burn1_apogee_alt = elp.apogee_radius - kReEarth;
    }
    stats.last_duration_burn1 = out_plan.duration[0];
    stats.last_duration_coast = n_phases == 3 ? out_plan.duration[1] : 0.0;
    stats.last_duration_burn2 = n_phases == 3 ? out_plan.duration[2] : out_plan.duration[0];
    stats.last_final_mass_kg = out_plan.final_mass_kg;
    return true;
#endif
}

}  // namespace simlab::gnc
