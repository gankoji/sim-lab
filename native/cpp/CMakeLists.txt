cmake_minimum_required(VERSION 3.20)
project(simlab_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  add_compile_options(/W3 /permissive- /Zc:__cplusplus)
else()
  add_compile_options(-Wall -Wextra)
endif()

add_library(simlab STATIC
  src/linalg.cpp
  src/chebyshev.cpp
  src/models.cpp
  src/integrators.cpp
  src/host.cpp
)
target_include_directories(simlab PUBLIC include)

add_executable(simlab_integrator_compare experiments/integrator_compare.cpp)
target_link_libraries(simlab_integrator_compare PRIVATE simlab)

add_executable(simlab_spectral_bvp experiments/spectral_bvp.cpp)
target_link_libraries(simlab_spectral_bvp PRIVATE simlab)

enable_testing()
add_executable(simlab_tests tests/test_primitives.cpp)
target_link_libraries(simlab_tests PRIVATE simlab)
add_test(NAME simlab_tests COMMAND simlab_tests)
