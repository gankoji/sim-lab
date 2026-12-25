#include "simlab/host.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace simlab {

namespace {

std::string env_or(const char* name, const char* fallback) {
#if defined(_WIN32)
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        std::string out(buf);
        std::free(buf);
        if (!out.empty()) return out;
    }
    return fallback;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? std::string(v) : std::string(fallback);
#endif
}

std::string run_capture(const std::string& command) {
#if defined(_WIN32)
    FILE* pipe = _popen((command + " 2>NUL").c_str(), "r");
#else
    FILE* pipe = popen((command + " 2>/dev/null").c_str(), "r");
#endif
    if (pipe == nullptr) return {};
    std::string out;
    std::array<char, 256> buf{};
    while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr) out += buf.data();
#if defined(_WIN32)
    _pclose(pipe);
#else
    pclose(pipe);
#endif
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    return out;
}

std::string compiler_string() {
    std::ostringstream os;
#if defined(_MSC_VER)
    os << "MSVC " << _MSC_FULL_VER;
#elif defined(__clang__)
    os << "Clang " << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__;
#elif defined(__GNUC__)
    os << "GCC " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__;
#else
    os << "unknown";
#endif
    os << " (C++" << __cplusplus << ")";
    return os.str();
}

std::string arch_string() {
#if defined(_M_X64) || defined(__x86_64__)
    return "x86_64";
#elif defined(_M_ARM64) || defined(__aarch64__)
    return "arm64";
#elif defined(_M_IX86) || defined(__i386__)
    return "x86";
#else
    return "unknown";
#endif
}

std::string git_sha_string() {
    std::string sha = run_capture("git rev-parse --short HEAD");
    if (sha.empty()) return "unknown";
    const std::string status = run_capture("git status --porcelain");
    if (!status.empty()) sha += "-dirty";
    return sha;
}

}  // namespace

HostInfo collect_host_info() {
    HostInfo h;
#if defined(_WIN32)
    h.machine = env_or("COMPUTERNAME", "unknown");
    h.os = "Windows";
    h.cpu = env_or("PROCESSOR_IDENTIFIER", "unknown");
    h.logical_cpus = std::stoi(env_or("NUMBER_OF_PROCESSORS", "0"));
#else
    char hostname[256] = {0};
    if (gethostname(hostname, sizeof(hostname) - 1) == 0) h.machine = hostname;
    else h.machine = env_or("HOSTNAME", "unknown");
    h.os = "POSIX";
    h.cpu = env_or("PROCESSOR_IDENTIFIER", "unknown");
    h.logical_cpus = static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));
#endif
    h.arch = arch_string();
    h.compiler = compiler_string();
    h.gpu = "none (CPU-only build)";
    h.git_sha = git_sha_string();
    return h;
}

}  // namespace simlab
