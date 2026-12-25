#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

#include "simlab/gnc/montecarlo.hpp"

using namespace simlab::gnc;

int main(int argc, char** argv) {
    Scenario sc;
    VehicleSpec v = VehicleSpec::notional_small_launcher();
    UncertaintyConfig unc;
    int cases = 64;
    int workers = 0;
    std::uint64_t seed = 20261225ULL;
    bool perfect_sensors = false;
    double stress_factor = 1.0;
    GuidanceLaw law = GuidanceLaw::Classical;
    std::string out_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cases" && i + 1 < argc) cases = std::atoi(argv[++i]);
        else if (a == "--workers" && i + 1 < argc) workers = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--perfect-sensors") perfect_sensors = true;
        else if (a == "--stress-factor" && i + 1 < argc) stress_factor = std::atof(argv[++i]);
        else if (a == "--guidance" && i + 1 < argc) {
            const std::string g = argv[++i];
            law = (g == "spectral") ? GuidanceLaw::Spectral : GuidanceLaw::Classical;
        }
    }
    if (stress_factor != 1.0) unc = scale_uncertainty(unc, stress_factor);
    const MonteCarloResultSet set = run_monte_carlo(sc, v, unc, cases, seed, workers, law, perfect_sensors);
    int ok = 0, orbit = 0, sep = 0, exhausted = 0, crashed = 0;
    double min_peri = 1e30, max_peri = -1e30, sum_peri = 0.0, min_apo = 1e30, max_apo = -1e30;
    for (const auto& r : set.runs) {
        ok += r.success ? 1 : 0;
        orbit += r.orbit_achieved ? 1 : 0;
        sep += r.payload_separated ? 1 : 0;
        exhausted += r.prop_exhausted_final ? 1 : 0;
        crashed += r.crashed ? 1 : 0;
        if (r.orbit.valid) {
            min_peri = std::min(min_peri, r.perigee_alt / 1000.0);
            max_peri = std::max(max_peri, r.perigee_alt / 1000.0);
            sum_peri += r.perigee_alt / 1000.0;
            min_apo = std::min(min_apo, r.apogee_alt / 1000.0);
            max_apo = std::max(max_apo, r.apogee_alt / 1000.0);
        }
    }
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "cases=" << cases << " workers=" << set.workers << " wall=" << set.wall_seconds << " s"
              << " (" << (set.wall_seconds > 0 ? cases / set.wall_seconds : 0.0) << " cases/s)\n";
    std::cout << "success=" << ok << "/" << cases << " orbit=" << orbit << " separated=" << sep
              << " prop_exhausted=" << exhausted << " crashed=" << crashed << "\n";
    if (cases > 0) {
        std::cout << "perigee alt range [km]: " << min_peri << " .. " << max_peri << " (mean " << sum_peri / cases << ")\n";
        std::cout << "apogee alt range [km]:  " << min_apo << " .. " << max_apo << "\n";
    }
    if (!out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
        write_results_csv(out_dir + "/results.csv", set.runs);
        write_worlds_csv(out_dir + "/worlds.csv", cases, seed, unc, perfect_sensors);
        std::ofstream mf(out_dir + "/manifest.json");
        const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm tm_buf{};
#ifdef _WIN32
        gmtime_s(&tm_buf, &now);
#else
        gmtime_r(&now, &tm_buf);
#endif
        char time_buf[32]{};
        std::strftime(time_buf, sizeof(time_buf), "%Y-%m-%dT%H:%M:%SZ", &tm_buf);
        mf << std::setprecision(12);
        mf << "{\n"
           << "  \"schema\": \"simlab_gnc_campaign_v1\",\n"
           << "  \"created_utc\": \"" << time_buf << "\",\n"
           << "  \"git_sha\": \"" << GNC_GIT_SHA << "\",\n"
#ifdef _MSC_VER
           << "  \"compiler\": \"MSVC " << _MSC_FULL_VER << "\",\n"
#elif defined(__clang__)
           << "  \"compiler\": \"Clang " << __clang_version__ << "\",\n"
#elif defined(__GNUC__)
           << "  \"compiler\": \"GCC " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__ << "\",\n"
#else
           << "  \"compiler\": \"unknown\",\n"
#endif
           << "  \"cpp_standard\": " << __cplusplus << ",\n"
           << "  \"hardware_concurrency\": " << std::thread::hardware_concurrency() << ",\n"
           << "  \"scenario\": \"" << sc.id << "\",\n"
           << "  \"guidance\": \"" << (law == GuidanceLaw::Spectral ? "spectral_insertion_stage3" : "classical_staged") << "\",\n"
           << "  \"vehicle\": \"notional_small_launcher_v1\",\n"
           << "  \"vehicle_glow_kg\": " << 1386.0 << ",\n"
           << "  \"target_perigee_alt_km\": " << sc.guidance.target_perigee_alt / 1000.0 << ",\n"
           << "  \"target_apogee_alt_km\": " << sc.guidance.target_apogee_alt / 1000.0 << ",\n"
           << "  \"apogee_band_halfwidth_km\": " << sc.guidance.apogee_band_halfwidth / 1000.0 << ",\n"
           << "  \"target_inclination_deg\": " << sc.guidance.target_inclination * 180.0 / kPi << ",\n"
           << "  \"inclination_tolerance_deg\": " << sc.guidance.inclination_tolerance * 180.0 / kPi << ",\n"
           << "  \"cases\": " << cases << ",\n"
           << "  \"master_seed\": " << seed << ",\n"
           << "  \"workers\": " << set.workers << ",\n"
           << "  \"wall_seconds\": " << set.wall_seconds << ",\n"
           << "  \"perfect_sensors\": " << (perfect_sensors ? "true" : "false") << ",\n"
           << "  \"uncertainty_stress_factor\": " << stress_factor << ",\n"
           << "  \"use_navigation_filter\": true,\n"
           << "  \"integrator\": \"dopri5_adaptive_dense_output\",\n"
           << "  \"adaptive_rtol\": " << sc.adaptive_rtol << ",\n"
           << "  \"adaptive_atol\": " << sc.adaptive_atol << ",\n"
           << "  \"control_dt\": " << sc.control_dt << ",\n"
           << "  \"sensor_dt\": " << sc.sensor_dt << ",\n"
           << "  \"rng\": \"PCG32 keyed via splitmix64; counter-based keyed normals for sensor noise\",\n"
           << "  \"outputs\": [\"results.csv\", \"worlds.csv\", \"manifest.json\"]\n"
           << "}\n";
        std::cout << "wrote " << out_dir << "/results.csv, worlds.csv and manifest.json\n";
    }
    return 0;
}
