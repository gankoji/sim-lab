#pragma once

#include <string>

namespace simlab {

struct HostInfo {
    std::string machine;
    std::string os;
    std::string arch;
    std::string cpu;
    std::string compiler;
    std::string gpu;
    int logical_cpus = 0;
    std::string git_sha;
};

HostInfo collect_host_info();

}  // namespace simlab
