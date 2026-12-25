// Native C++ port of Track B: explicit vs. implicit integrator comparison.
// Models: stiff Van der Pol (mu=100) and undamped pendulum (energy drift).

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simlab/host.hpp"
#include "simlab/integrators.hpp"
#include "simlab/models.hpp"

using namespace simlab;

namespace {

struct RunResult {
    std::string solver;
    std::string family;
    bool fixed_step = false;
    double rtol = 0.0;
    double atol = 0.0;
    double dt = 0.0;
    double wall_ms = 0.0;
    long long nfev = 0;
    long long njev = 0;
    long long nlu = 0;
    long long naccepted = 0;
    long long nrejected = 0;
    double rmse = 0.0;
    bool has_edrift = false;
    double max_edrift = 0.0;
    bool success = true;
};

double compute_rmse(
    const std::vector<std::vector<double>>& y,
    const std::vector<std::vector<double>>& y_ref,
    int dim) {
    double sum_sq = 0.0;
    long long count = 0;
    for (std::size_t k = 0; k < y.size() && k < y_ref.size(); ++k) {
        for (int i = 0; i < dim; ++i) {
            const double d = y[k][static_cast<std::size_t>(i)] - y_ref[k][static_cast<std::size_t>(i)];
            sum_sq += d * d;
            ++count;
        }
    }
    return count > 0 ? std::sqrt(sum_sq / static_cast<double>(count)) : 0.0;
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

RunResult finalize_result(
    const OdeModel& model,
    const Solution& sol,
    const std::vector<std::vector<double>>& y_ref,
    const std::string& solver,
    const std::string& family,
    bool fixed_step,
    double rtol,
    double atol,
    double dt) {
    RunResult r;
    r.solver = solver;
    r.family = family;
    r.fixed_step = fixed_step;
    r.rtol = rtol;
    r.atol = atol;
    r.dt = dt;
    r.wall_ms = sol.wall_ms;
    r.nfev = sol.stats.nfev;
    r.njev = sol.stats.njev;
    r.nlu = sol.stats.nlu;
    r.naccepted = sol.stats.naccepted;
    r.nrejected = sol.stats.nrejected;
    r.success = sol.success;
    if (r.success) {
        for (const auto& state : sol.y_eval) {
            for (double v : state) {
                if (!std::isfinite(v)) r.success = false;
            }
        }
    }
    if (r.success) {
        r.rmse = compute_rmse(sol.y_eval, y_ref, model.dim);
        if (model.energy) {
            r.has_edrift = true;
            const double e0 = model.energy(sol.y_eval.front());
            double max_drift = 0.0;
            for (const auto& state : sol.y_eval) {
                max_drift = std::max(max_drift, std::abs(model.energy(state) - e0));
            }
            r.max_edrift = max_drift;
        }
    }
    return r;
}

void print_host(const HostInfo& h) {
    std::cout << "=== Host & Metadata ===\n";
    std::cout << "Git SHA   : " << h.git_sha << "\n";
    std::cout << "Machine   : " << h.machine << "\n";
    std::cout << "OS / Arch : " << h.os << " / " << h.arch << "\n";
    std::cout << "CPU       : " << h.cpu << " (" << h.logical_cpus << " logical CPUs)\n";
    std::cout << "Compiler  : " << h.compiler << "\n";
    std::cout << "GPU       : " << h.gpu << "\n";
}

void print_table(const std::string& model_name, const std::vector<RunResult>& results) {
    std::cout << "\n=== " << model_name << " ===\n";
    std::cout << std::left << std::setw(8) << "Solver" << " | " << std::setw(8) << "Type" << " | "
              << std::right << std::setw(7) << "rtol" << " | " << std::setw(7) << "atol" << " | "
              << std::setw(9) << "Time (ms)" << " | " << std::setw(7) << "nfev" << " | "
              << std::setw(5) << "njev" << " | " << std::setw(6) << "acc" << " | "
              << std::setw(5) << "rej" << " | " << std::setw(10) << "RMSE" << " | "
              << std::setw(10) << "Max|dE|" << "\n";
    std::cout << std::string(118, '-') << "\n";
    for (const auto& r : results) {
        std::ostringstream rtol_s, atol_s;
        if (r.fixed_step) {
            rtol_s << "fixed";
            atol_s << "dt=" << std::setprecision(2) << r.dt;
        } else {
            rtol_s << std::scientific << std::setprecision(0) << r.rtol;
            atol_s << std::scientific << std::setprecision(0) << r.atol;
        }
        std::cout << std::left << std::setw(8) << r.solver << " | " << std::setw(8) << r.family << " | "
                  << std::right << std::setw(7) << rtol_s.str() << " | " << std::setw(7) << atol_s.str() << " | "
                  << std::fixed << std::setprecision(2) << std::setw(9) << r.wall_ms << " | "
                  << std::setw(7) << r.nfev << " | " << std::setw(5) << r.njev << " | "
                  << std::setw(6) << r.naccepted << " | " << std::setw(5) << r.nrejected << " | ";
        if (!r.success) {
            std::cout << std::setw(10) << "FAILED" << " | " << std::setw(10) << "N/A" << "\n";
        } else {
            std::ostringstream rmse_s, de_s;
            rmse_s << std::scientific << std::setprecision(2) << r.rmse;
            if (r.has_edrift) de_s << std::scientific << std::setprecision(2) << r.max_edrift;
            else de_s << "N/A";
            std::cout << std::setw(10) << rmse_s.str() << " | " << std::setw(10) << de_s.str() << "\n";
        }
    }
}

void write_json(
    const std::string& path,
    const HostInfo& host,
    const std::vector<std::pair<std::string, std::vector<RunResult>>>& all_models) {
    std::ofstream out(path);
    if (!out) {
        std::cerr << "Error: could not open JSON output path: " << path << "\n";
        return;
    }
    out << std::setprecision(17);
    out << "{\n";
    out << "  \"git_sha\": \"" << json_escape(host.git_sha) << "\",\n";
    out << "  \"host\": {\n";
    out << "    \"machine\": \"" << json_escape(host.machine) << "\",\n";
    out << "    \"os\": \"" << json_escape(host.os) << "\",\n";
    out << "    \"arch\": \"" << json_escape(host.arch) << "\",\n";
    out << "    \"cpu\": \"" << json_escape(host.cpu) << "\",\n";
    out << "    \"compiler\": \"" << json_escape(host.compiler) << "\",\n";
    out << "    \"gpu\": \"" << json_escape(host.gpu) << "\",\n";
    out << "    \"logical_cpus\": " << host.logical_cpus << "\n";
    out << "  },\n";
    out << "  \"models\": [\n";
    for (std::size_t m_idx = 0; m_idx < all_models.size(); ++m_idx) {
        const auto& [model_name, results] = all_models[m_idx];
        out << "    {\n";
        out << "      \"name\": \"" << json_escape(model_name) << "\",\n";
        out << "      \"runs\": [\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            out << "        {";
            out << "\"solver\": \"" << r.solver << "\", ";
            out << "\"family\": \"" << r.family << "\", ";
            if (r.fixed_step) {
                out << "\"fixed_step\": true, \"dt\": " << r.dt << ", ";
            } else {
                out << "\"fixed_step\": false, \"rtol\": " << r.rtol << ", \"atol\": " << r.atol << ", ";
            }
            out << "\"success\": " << (r.success ? "true" : "false") << ", ";
            out << "\"wall_ms\": " << r.wall_ms << ", ";
            out << "\"nfev\": " << r.nfev << ", ";
            out << "\"njev\": " << r.njev << ", ";
            out << "\"nlu\": " << r.nlu << ", ";
            out << "\"naccepted\": " << r.naccepted << ", ";
            out << "\"nrejected\": " << r.nrejected << ", ";
            out << "\"rmse\": " << r.rmse << ", ";
            if (r.has_edrift) out << "\"max_edrift\": " << r.max_edrift;
            else out << "\"max_edrift\": null";
            out << "}";
            if (i + 1 < results.size()) out << ",";
            out << "\n";
        }
        out << "      ]\n";
        out << "    }" << (m_idx + 1 < all_models.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    std::cout << "\nWrote JSON results to " << path << "\n";
}

std::vector<RunResult> run_model_benchmark(
    const OdeModel& model,
    double ref_rtol,
    double ref_atol,
    double rk4_dt,
    const std::vector<std::pair<double, double>>& tolerances) {
    const Solution ref = dopri5_adaptive(model, ref_rtol, ref_atol);
    if (!ref.success) {
        throw std::runtime_error("Reference DOPRI5 solve failed for " + model.name + ": " + ref.message);
    }

    std::vector<RunResult> results;

    const Solution rk4 = rk4_fixed(model, rk4_dt);
    results.push_back(finalize_result(
        model, rk4, ref.y_eval, "RK4", "explicit", true, 0.0, 0.0, rk4_dt));

    for (const auto& [rtol, atol] : tolerances) {
        const Solution rk = dopri5_adaptive(model, rtol, atol);
        results.push_back(finalize_result(
            model, rk, ref.y_eval, "RK45", "explicit", false, rtol, atol, 0.0));
    }
    for (const auto& [rtol, atol] : tolerances) {
        const Solution radau = radau2_adaptive(model, rtol, atol);
        results.push_back(finalize_result(
            model, radau, ref.y_eval, "Radau2", "implicit", false, rtol, atol, 0.0));
    }
    return results;
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_path;
    double rk4_dt = 0.005;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg == "--rk4-dt" && i + 1 < argc) {
            rk4_dt = std::stod(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: simlab_integrator_compare [--json PATH] [--rk4-dt DT]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    const HostInfo host = collect_host_info();
    print_host(host);

    const std::vector<std::pair<double, double>> tolerances = {
        {1e-3, 1e-6}, {1e-5, 1e-8}, {1e-7, 1e-10}};

    const OdeModel vdp = make_vanderpol(100.0);
    const OdeModel pend = make_pendulum();

    std::vector<std::pair<std::string, std::vector<RunResult>>> all_models;

    const auto vdp_results = run_model_benchmark(vdp, 1e-11, 1e-13, rk4_dt, tolerances);
    print_table(vdp.name + " (mu=100)", vdp_results);
    all_models.push_back({vdp.name, vdp_results});

    const auto pend_results = run_model_benchmark(pend, 1e-12, 1e-14, rk4_dt, tolerances);
    print_table(pend.name, pend_results);
    all_models.push_back({pend.name, pend_results});

    if (!json_path.empty()) {
        write_json(json_path, host, all_models);
    }
    return 0;
}
