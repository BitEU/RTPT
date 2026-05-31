cmake_minimum_required(VERSION 3.28)
project(RTPT LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 120)  # SM 120 = RTX 50xx (Blackwell)

# ── Find CUDA ──────────────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)

# ── Find OptiX ─────────────────────────────────────────────────────────────────
# Set OPTIX_ROOT to your install dir if cmake can't find it automatically
# e.g.: cmake -DOPTIX_ROOT="C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0" ..
set(OPTIX_ROOT "" CACHE PATH "Root of OptiX SDK install (contains include/optix.h)")
if(NOT OPTIX_ROOT)
    # Common default install paths
    foreach(ver "9.1.0" "9.0.0" "8.1.0" "8.0.0")
        set(_candidate "C:/ProgramData/NVIDIA Corporation/OptiX SDK ${ver}")
        if(EXISTS "${_candidate}/include/optix.h")
            set(OPTIX_ROOT "${_candidate}")
            break()
        endif()
    endforeach()
endif()
if(NOT EXISTS "${OPTIX_ROOT}/include/optix.h")
    message(FATAL_ERROR "OptiX not found. Pass -DOPTIX_ROOT=<path> to cmake.")
endif()
message(STATUS "OptiX found at: ${OPTIX_ROOT}")

# ── Find OpenGL + GLFW ─────────────────────────────────────────────────────────
find_package(OpenGL REQUIRED)

# GLFW via FetchContent so user doesn't need to install it separately
include(FetchContent)
FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
)
set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glfw)

# glad (OpenGL loader) — single-file, committed to cmake/
add_library(glad STATIC cmake/glad.c)
target_include_directories(glad PUBLIC cmake/)
# Match rtpt's CRT (/MD) — otherwise LNK4098 LIBCMT vs MSVCRT
set_property(TARGET glad PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

# ── Compile OptiX-IR shaders ───────────────────────────────────────────────────
# Use --optix-ir (binary), not -ptx (text). With -ptx, nvcc 13.x still runs
# ptxas as a validation pass, and ptxas chokes on OptiX intrinsics like
# _optix_get_launch_index_x / _optix_trace_typed_32, which are placeholders
# resolved by OptiX's JIT at runtime. OptiX-IR bypasses ptxas entirely.
set(OPTIXIR_OUTPUT "${CMAKE_BINARY_DIR}/optix_programs.optixir")
set(PTX_EMBEDDED "${CMAKE_BINARY_DIR}/ptx_embedded.h")

# OptiX 9.1's embedded libNVVM only understands NVVM IR ≤114 (CUDA 12.x).
# CUDA 13.x emits IR 115 and is rejected at optixModuleCreate time. So we
# explicitly use the 12.9 nvcc for OptiX-IR generation; the rtpt executable
# itself still links against the default (13.3) CUDA runtime.
set(OPTIX_NVCC_TOOLKIT "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9"
    CACHE PATH "CUDA toolkit used ONLY for compiling OptiX shaders (must be 12.x for OptiX 9.1)")
find_program(NVCC_EXECUTABLE nvcc
    HINTS "${OPTIX_NVCC_TOOLKIT}/bin"
    NO_DEFAULT_PATH
    REQUIRED
)

# CUDA 12.9 is incompatible with the VS 2026 (v14.51) STL ("STL1002").
# Use the v143 toolset (any 14.4x — VS 2022-era) for the .cu compilation only.
# Auto-pick the newest 14.4x install found.
file(GLOB _vs_msvc_dirs LIST_DIRECTORIES true
    "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.4*")
list(SORT _vs_msvc_dirs ORDER DESCENDING)
list(GET _vs_msvc_dirs 0 _v143_root)
set(OPTIX_HOST_CCBIN "${_v143_root}/bin/Hostx64/x64/cl.exe"
    CACHE FILEPATH "Host MSVC for OptiX shader compilation (must be v143 toolset)")
if(NOT EXISTS "${OPTIX_HOST_CCBIN}")
    message(FATAL_ERROR "v143 cl.exe not found at ${OPTIX_HOST_CCBIN}. "
        "Install the 'MSVC v143' individual component in the VS Installer.")
endif()

# Derive the toolset version (e.g. "14.44.35207") so vcvarsall -vcvars_ver can pick it.
get_filename_component(_v143_ver "${_v143_root}" NAME)
string(REGEX MATCH "^[0-9]+\\.[0-9]+" OPTIX_HOST_TOOLSET_VER "${_v143_ver}")

set(VCVARSALL "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Auxiliary/Build/vcvarsall.bat"
    CACHE FILEPATH "vcvarsall.bat for activating the v143 environment")

# Emit a wrapper .bat so the custom command stays readable.
set(OPTIX_NVCC_WRAPPER "${CMAKE_BINARY_DIR}/optix_nvcc.bat")
file(WRITE "${OPTIX_NVCC_WRAPPER}"
"@echo off\r\n"
"call \"${VCVARSALL}\" x64 -vcvars_ver=${OPTIX_HOST_TOOLSET_VER} >nul\r\n"
"if errorlevel 1 exit /b %errorlevel%\r\n"
"\"${NVCC_EXECUTABLE}\" %*\r\n"
)

message(STATUS "OptiX shader compiler: ${NVCC_EXECUTABLE}")
message(STATUS "OptiX shader host cl:  ${OPTIX_HOST_CCBIN}")
message(STATUS "OptiX host toolset ver: ${OPTIX_HOST_TOOLSET_VER}")
add_custom_command(
    OUTPUT "${OPTIXIR_OUTPUT}"
    COMMAND cmd /c "${OPTIX_NVCC_WRAPPER}"
        --optix-ir
        --use_fast_math
        -lineinfo
        -std=c++20
        -arch=sm_120
        -ccbin "${OPTIX_HOST_CCBIN}"
        -I "${OPTIX_ROOT}/include"
        -I "${CMAKE_SOURCE_DIR}/include"
        -I "${CUDAToolkit_INCLUDE_DIRS}"
        -o "${OPTIXIR_OUTPUT}"
        "${CMAKE_SOURCE_DIR}/shaders/optix_programs.cu"
    DEPENDS "${CMAKE_SOURCE_DIR}/shaders/optix_programs.cu"
            "${CMAKE_SOURCE_DIR}/include/shared.h"
            "${CMAKE_SOURCE_DIR}/include/math_util.h"
    COMMENT "Compiling OptiX-IR"
    VERBATIM
)

# Embed the binary OptiX-IR blob as a C byte array
add_custom_command(
    OUTPUT "${PTX_EMBEDDED}"
    COMMAND "${CMAKE_COMMAND}"
        -DPTX_FILE=${OPTIXIR_OUTPUT}
        -DOUT_FILE=${PTX_EMBEDDED}
        -P "${CMAKE_SOURCE_DIR}/cmake/embed_ptx.cmake"
    DEPENDS "${OPTIXIR_OUTPUT}"
    COMMENT "Embedding OptiX-IR into header"
    VERBATIM
)
add_custom_target(embed_ptx DEPENDS "${PTX_EMBEDDED}")

# ── Main executable ────────────────────────────────────────────────────────────
add_executable(rtpt
    src/main.cpp
    src/renderer.cpp
    src/scene.cpp
    src/display.cpp
    shaders/tonemap.cu          # regular CUDA — compiled by CMake's CUDA language (uses CUDA 13.3)
)
add_dependencies(rtpt embed_ptx)

target_include_directories(rtpt PRIVATE
    include/
    "${OPTIX_ROOT}/include"
    "${CMAKE_BINARY_DIR}"          # for ptx_embedded.h
    cmake/                         # for glad
)

target_link_libraries(rtpt PRIVATE
    CUDA::cuda_driver
    CUDA::cudart
    OpenGL::GL
    glfw
    glad
)

target_compile_options(rtpt PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W3 /O2>
)

# NOMINMAX: prevent <windows.h> from defining min/max macros that break std::max
# GLFW_INCLUDE_NONE: prevent GLFW from including <GL/gl.h>; glad provides GL symbols
# WIN32_LEAN_AND_MEAN: trim <windows.h>
target_compile_definitions(rtpt PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    GLFW_INCLUDE_NONE
)
target_compile_definitions(glad PUBLIC GLFW_INCLUDE_NONE)
