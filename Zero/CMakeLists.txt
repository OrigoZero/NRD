# This software contains source code provided by NVIDIA Corporation.
#
# The Zero fork's build of NRD: the library as a static archive without ShaderMake or embedded shader bytecode
# (the shaders reach the engine as generated WGSL), and the host tools that read the library's own tables.
#
#   cmake -S Zero -B <build dir> -G Ninja -DZERO_MATHLIB_DIR=<MathLib checkout>
#
# ZERO_MATHLIB_DIR is a checkout of OrigoZero/MathLib at the commit named in Zero/mathlib.pin.
cmake_minimum_required(VERSION 3.20)
project(NRDZero LANGUAGES CXX)

set(ZERO_MATHLIB_DIR "" CACHE PATH "OrigoZero/MathLib checkout")
if(NOT EXISTS "${ZERO_MATHLIB_DIR}/ml.h")
    message(FATAL_ERROR "ZERO_MATHLIB_DIR must name a MathLib checkout (ml.h not found in '${ZERO_MATHLIB_DIR}')")
endif()

set(NRD_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")

# NRD reads its configuration as "Shaders/NRDConfig.hlsli", a generated file that version control ignores.
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/ZeroNRDConfig.hlsli" "${NRD_ROOT}/Shaders/NRDConfig.hlsli" COPYONLY)

add_library(nrd_zero STATIC
    "${NRD_ROOT}/Source/InstanceImpl.cpp"
    "${NRD_ROOT}/Source/Reblur.cpp"
    "${NRD_ROOT}/Source/Reference.cpp"
    "${NRD_ROOT}/Source/Relax.cpp"
    "${NRD_ROOT}/Source/Sigma.cpp"
    "${NRD_ROOT}/Source/Timer.cpp"
    "${NRD_ROOT}/Source/Wrapper.cpp"
)
target_include_directories(nrd_zero
    PUBLIC
        "${NRD_ROOT}/Include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${ZERO_MATHLIB_DIR}"
)
target_compile_definitions(nrd_zero
    PUBLIC
        NRD_STATIC_LIBRARY=1
    PRIVATE
        NRD_EMBEDS_SPIRV_SHADERS=0
        NRD_EMBEDS_DXIL_SHADERS=0
        NRD_EMBEDS_DXBC_SHADERS=0
        SPIRV_SREG_OFFSET=0
        SPIRV_BREG_OFFSET=2
        SPIRV_UREG_OFFSET=3
        SPIRV_TREG_OFFSET=20
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
)
target_compile_features(nrd_zero PUBLIC cxx_std_17)
if(CMAKE_SYSTEM_NAME STREQUAL "WASI")
    # WebAssembly: MathLib runs its SSE through SIMDe on SIMD128 (ZERO_SIMDE_DIR holds the directory "simde")
    set(ZERO_SIMDE_DIR "" CACHE PATH "include directory that holds simde/ (SIMDe 0.8.2)")
    if(NOT EXISTS "${ZERO_SIMDE_DIR}/simde/x86/sse4.2.h")
        message(FATAL_ERROR "ZERO_SIMDE_DIR must name the include directory of SIMDe (simde/x86/sse4.2.h not found in '${ZERO_SIMDE_DIR}')")
    endif()
    target_include_directories(nrd_zero PUBLIC "${ZERO_SIMDE_DIR}")
    target_compile_options(nrd_zero PUBLIC -msimd128 -fno-exceptions)
endif()
if(NOT MSVC)
    # the options of the upstream CMake for Clang and GCC
    target_compile_options(nrd_zero PRIVATE -Wextra -Werror -Wno-missing-field-initializers)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_compile_options(nrd_zero PRIVATE -mssse3)
    endif()
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "WASI")
    add_executable(nrd_dump "${CMAKE_CURRENT_SOURCE_DIR}/Tools/nrd_dump.cpp")
    target_link_libraries(nrd_dump PRIVATE nrd_zero)
    target_compile_definitions(nrd_dump PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# The planner: NRD asked for the plan of a denoiser, as data (Zero/plugin/README.md)
execute_process(COMMAND git -C "${NRD_ROOT}" rev-parse --short=10 HEAD OUTPUT_VARIABLE ZERO_FORK_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT ZERO_FORK_REVISION)
    set(ZERO_FORK_REVISION "unknown")
endif()
add_library(nrd_shim STATIC "${CMAKE_CURRENT_SOURCE_DIR}/plugin/shim/nrd_shim.cpp")
target_link_libraries(nrd_shim PUBLIC nrd_zero)
target_include_directories(nrd_shim PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/plugin/shim")
target_compile_definitions(nrd_shim PRIVATE ZERO_NRD_FORK_REVISION="${ZERO_FORK_REVISION}")
add_executable(nrd_plan_cli "${CMAKE_CURRENT_SOURCE_DIR}/plugin/shim/nrd_plan_cli.cpp")
target_compile_definitions(nrd_plan_cli PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(nrd_plan_cli PRIVATE nrd_shim)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "WASI")
    add_executable(test_shim "${CMAKE_CURRENT_SOURCE_DIR}/plugin/shim/test_shim.cpp")
    target_link_libraries(test_shim PRIVATE nrd_zero)
    target_include_directories(test_shim PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/plugin/shim" "${ZERO_MATHLIB_DIR}" "${NRD_ROOT}/Include")
    target_compile_definitions(test_shim PRIVATE ZERO_NRD_FORK_REVISION="${ZERO_FORK_REVISION}" NRD_STATIC_LIBRARY=1 _CRT_SECURE_NO_WARNINGS)
    enable_testing()
    add_test(NAME planner COMMAND test_shim REBLUR_SPECULAR)
    add_test(NAME planner_diffuse COMMAND test_shim REBLUR_DIFFUSE)
    add_test(NAME planner_sigma COMMAND test_shim SIGMA_SHADOW)
endif()
