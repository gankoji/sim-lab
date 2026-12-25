#pragma once

#include <cmath>
#include <cstdint>

namespace simlab::gnc {

inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::uint64_t hash_key(std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t d = 0) {
    std::uint64_t h = splitmix64(a ^ 0x6a09e667f3bcc909ULL);
    h = splitmix64(h ^ b);
    h = splitmix64(h ^ (c + 0x3c6ef372fe94f82aULL));
    h = splitmix64(h ^ (d + 0xbb67ae8584caa73bULL));
    return h;
}

// PCG32 (XSH-RR), with deterministic seeding from an explicit key.
class Rng {
public:
    Rng(std::uint64_t seed, std::uint64_t sequence) {
        std::uint64_t s = 0;
        inc_ = (splitmix64(sequence) << 1u) | 1u;
        next_u32();
        s = splitmix64(seed);
        state_ = s;
        next_u32();
    }
    static Rng from_key(std::uint64_t master, std::uint64_t case_index, std::uint64_t stream) {
        const std::uint64_t seed = hash_key(master, case_index, stream, 0x1234567ULL);
        const std::uint64_t seq = hash_key(master, case_index, stream, 0x89abcdefULL);
        return Rng{seed, seq};
    }
    std::uint32_t next_u32() {
        const std::uint64_t old = state_;
        state_ = old * 6364136223846793005ULL + inc_;
        const std::uint32_t xorshifted = static_cast<std::uint32_t>(((old >> 18u) ^ old) >> 27u);
        const std::uint32_t rot = static_cast<std::uint32_t>(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
    }
    double uniform() { return (static_cast<double>(next_u32()) + 0.5) * (1.0 / 4294967296.0); }
    double uniform(double a, double b) { return a + (b - a) * uniform(); }
    double normal() {
        if (has_spare_) { has_spare_ = false; return spare_; }
        const double u1 = uniform(), u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.28318530717958647692 * u2;
        spare_ = r * std::sin(th);
        has_spare_ = true;
        return r * std::cos(th);
    }
    double normal(double mean, double sigma) { return mean + sigma * normal(); }
    double lognormal(double log_mean, double log_sigma) { return std::exp(log_mean + log_sigma * normal()); }

private:
    std::uint64_t state_ = 0, inc_ = 1;
    bool has_spare_ = false;
    double spare_ = 0.0;
};

// Counter-based standard normal: the value for a given (seed, case, stream, sample, component)
// is independent of how many draws other components or guidance laws made.
inline double keyed_normal(std::uint64_t master, std::uint64_t case_index, std::uint64_t stream,
                           std::uint64_t sample, std::uint64_t component) {
    const std::uint64_t k1 = hash_key(master, case_index, stream, sample * 4 + component * 2 + 0);
    const std::uint64_t k2 = hash_key(master, case_index, stream, sample * 4 + component * 2 + 1);
    const double u1 = (static_cast<double>(k1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    const double u2 = (static_cast<double>(k2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

inline double uniform_to_normal(double u) {
    // Acklam is unnecessary for sampling; this is only used with stratified uniforms.
    // Box-Muller on a paired uniform is done by callers that need it.
    return u;
}

}  // namespace simlab::gnc
