# Locate Ipopt and its sparse symmetric-indefinite linear solver stack.
#
# Supported layouts:
#   * conda-forge / micromamba environment: <root>/Library/{include/coin-or,lib,bin}
#   * conventional POSIX install:            <root>/{include/coin-or,lib}
#
# Set IPOPT_ROOT (CMake cache variable or environment variable) to the environment
# prefix, or put it on CMAKE_PREFIX_PATH. Override IPOPT_LINEAR_SOLVER_LIBRARIES if
# your Ipopt build uses a different linear solver stack (for example HSL or SPRAL).

set(_ipopt_hints
  "${IPOPT_ROOT}"
  "$ENV{IPOPT_ROOT}"
  ${CMAKE_PREFIX_PATH}
)

find_path(IPOPT_INCLUDE_DIR
  NAMES IpIpoptApplication.hpp
  HINTS ${_ipopt_hints}
  PATH_SUFFIXES include/coin-or Library/include/coin-or include/ipopt include
)

find_library(IPOPT_LIBRARY
  NAMES ipopt ipopt-3 libipopt
  HINTS ${_ipopt_hints}
  PATH_SUFFIXES lib Library/lib lib64
)
find_library(IPOPT_MUMPS_LIBRARY
  NAMES dmumps libdmumps
  HINTS ${_ipopt_hints}
  PATH_SUFFIXES lib Library/lib lib64
)
find_library(IPOPT_MUMPS_COMMON_LIBRARY
  NAMES mumps_common libmumps_common
  HINTS ${_ipopt_hints}
  PATH_SUFFIXES lib Library/lib lib64
)
find_library(IPOPT_PORD_LIBRARY
  NAMES pord libpord
  HINTS ${_ipopt_hints}
  PATH_SUFFIXES lib Library/lib lib64
)

find_path(IPOPT_RUNTIME_DIR
  NAMES ipopt-3.dll ipopt.dll
  HINTS ${_ipopt_hints}
  PATH_SUFFIXES Library/bin bin lib
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Ipopt
  REQUIRED_VARS IPOPT_INCLUDE_DIR IPOPT_LIBRARY IPOPT_MUMPS_LIBRARY IPOPT_MUMPS_COMMON_LIBRARY
)

if(Ipopt_FOUND AND NOT TARGET Ipopt::Ipopt)
  add_library(Ipopt::Ipopt INTERFACE IMPORTED)
  set_target_properties(Ipopt::Ipopt PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${IPOPT_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "${IPOPT_LIBRARY};${IPOPT_MUMPS_LIBRARY};${IPOPT_MUMPS_COMMON_LIBRARY};${IPOPT_PORD_LIBRARY}"
  )
endif()

mark_as_advanced(IPOPT_INCLUDE_DIR IPOPT_LIBRARY IPOPT_MUMPS_LIBRARY IPOPT_MUMPS_COMMON_LIBRARY
                 IPOPT_PORD_LIBRARY IPOPT_RUNTIME_DIR)
