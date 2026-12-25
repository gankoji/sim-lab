cmake_minimum_required(VERSION 3.20)
project(simlab_gnc LANGUAGES CXX)

if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  add_compile_options(/W3 /permissive- /Zc:__cplusplus /fp:precise)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -fno-fast-math)
endif()

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

option(GNC_WITH_IPOPT "Build GNC with the Ipopt nonlinear solver" ON)

include(FetchContent)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084F71F9BDE545EE7FA6D00288B264A2B7AC3607B974E54D13E7162C1C72
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(eigen)

add_library(simlab_gnc STATIC
  src/vehicle.cpp
  src/adaptive.cpp
  src/navigation.cpp
  src/guidance.cpp
  src/lambert.cpp
  src/spectral_guidance.cpp
  src/sim.cpp
  src/montecarlo.cpp
)
target_include_directories(simlab_gnc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(simlab_gnc PUBLIC Eigen3::Eigen)

# Reproducibility metadata: commit plus a dirty-tree marker scoped to this project.
execute_process(
  COMMAND git rev-parse HEAD
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  OUTPUT_VARIABLE GNC_GIT_SHA
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
execute_process(
  COMMAND git status --porcelain -- .
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  OUTPUT_VARIABLE GNC_DIRTY
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
)
if(NOT GNC_GIT_SHA)
  set(GNC_GIT_SHA "unknown")
endif()
if(GNC_DIRTY)
  string(APPEND GNC_GIT_SHA "-dirty")
endif()
target_compile_definitions(simlab_gnc PUBLIC GNC_GIT_SHA="${GNC_GIT_SHA}")

find_package(Threads REQUIRED)
target_link_libraries(simlab_gnc PUBLIC Threads::Threads)

if(GNC_WITH_IPOPT)
  find_package(Ipopt REQUIRED)
  target_link_libraries(simlab_gnc PUBLIC Ipopt::Ipopt)
  target_compile_definitions(simlab_gnc PUBLIC GNC_HAS_IPOPT=1)
  message(STATUS "GNC Ipopt: ${IPOPT_LIBRARY} (runtime: ${IPOPT_RUNTIME_DIR})")
endif()

add_executable(gnc_ascent_demo apps/ascent_demo.cpp)
target_link_libraries(gnc_ascent_demo PRIVATE simlab_gnc)

add_executable(gnc_mc_demo apps/mc_demo.cpp)
target_link_libraries(gnc_mc_demo PRIVATE simlab_gnc)

enable_testing()
add_executable(gnc_tests tests/test_gnc.cpp)
target_link_libraries(gnc_tests PRIVATE simlab_gnc)
add_test(NAME gnc_tests COMMAND gnc_tests)

if(GNC_WITH_IPOPT)
  add_executable(gnc_ipopt_smoke tests/ipopt_smoke.cpp)
  target_link_libraries(gnc_ipopt_smoke PRIVATE simlab_gnc)
  add_test(NAME gnc_ipopt_smoke COMMAND gnc_ipopt_smoke)
  if(IPOPT_RUNTIME_DIR AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
    set_tests_properties(gnc_ipopt_smoke gnc_tests PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${IPOPT_RUNTIME_DIR}")
  endif()
endif()
