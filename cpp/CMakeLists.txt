cmake_minimum_required(VERSION 3.16)
project(dual_quaternion_rt CXX)

# Export compile_commands.json for clangd (VS Code go-to-definition / IntelliSense)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Override with -DEIGEN3_INCLUDE_DIR=<path containing Eigen/> if needed
set(EIGEN3_INCLUDE_DIR "D:/20200102/to_liuhui_20200330/eigen-3.4.1" CACHE PATH "Path to Eigen3 root (directory containing Eigen/)")

add_library(dq_rt STATIC
    src/geometry_utils.cpp
    src/data_io.cpp
    src/config.cpp)
target_include_directories(dq_rt PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${EIGEN3_INCLUDE_DIR})

add_executable(dq_main src/main.cpp)
target_link_libraries(dq_main PRIVATE dq_rt)

enable_testing()

add_executable(test_init test/test_init.cpp)
target_link_libraries(test_init PRIVATE dq_rt)
add_test(NAME test_init COMMAND test_init)

add_executable(test_optimize test/test_optimize.cpp)
target_link_libraries(test_optimize PRIVATE dq_rt)
add_test(NAME test_optimize COMMAND test_optimize)

add_executable(test_units test/test_units.cpp)
target_link_libraries(test_units PRIVATE dq_rt)
add_test(NAME test_units COMMAND test_units)
