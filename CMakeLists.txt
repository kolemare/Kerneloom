cmake_minimum_required(VERSION 3.21)

project(Kerneloom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KL_ENABLE_CUDA "Enable CUDA backend" OFF)
option(KL_ENABLE_ROCM "Enable ROCm backend" OFF)
option(KL_ENABLE_ONEDNN "Enable oneDNN comparisons in CPU tests" OFF)
option(KL_BUILD_APP "Build Kerneloom application binary" ON)
option(KL_BUILD_TESTS "Build Kerneloom tests" OFF)

set(KL_DEFAULT_CPU ON)
if((KL_ENABLE_CUDA OR KL_ENABLE_ROCM) AND NOT (KL_ENABLE_CUDA AND KL_ENABLE_ROCM)
        AND NOT (KL_BUILD_TESTS AND KL_ENABLE_ONEDNN))
    set(KL_DEFAULT_CPU OFF)
endif()
option(KL_ENABLE_CPU "Enable CPU compute kernels" ${KL_DEFAULT_CPU})

if(NOT (KL_ENABLE_CPU OR KL_ENABLE_CUDA OR KL_ENABLE_ROCM))
    message(FATAL_ERROR "Enable at least one compute backend.")
endif()

if(KL_BUILD_TESTS AND KL_ENABLE_ONEDNN AND NOT KL_ENABLE_CPU)
    message(FATAL_ERROR "The oneDNN test suites require KL_ENABLE_CPU=ON.")
endif()

if(KL_ENABLE_CUDA OR KL_ENABLE_ROCM)
    set(KL_ARCHITECTURES_FILE "${CMAKE_CURRENT_SOURCE_DIR}/architectures.cfg")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KL_ARCHITECTURES_FILE}")
    file(READ "${KL_ARCHITECTURES_FILE}" KL_ARCHITECTURES)

    if(KL_ENABLE_CUDA AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
        string(JSON CMAKE_CUDA_ARCHITECTURES GET "${KL_ARCHITECTURES}" cuda)
    endif()

    if(KL_ENABLE_ROCM AND NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        string(JSON CMAKE_HIP_ARCHITECTURES GET "${KL_ARCHITECTURES}" rocm)
    endif()
endif()

list(APPEND CMAKE_MODULE_PATH
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake"
)

file(GLOB_RECURSE KL_SOURCES CONFIGURE_DEPENDS
    src/core/*.cpp
    src/backend/*.cpp
    src/cnn/*.cpp
    src/data/*.cpp
    src/ops/*.cpp
    src/third_party/*.cpp
)

if(KL_ENABLE_CPU)
    file(GLOB_RECURSE KL_CPU_SOURCES CONFIGURE_DEPENDS src/kernels/cpu/*.cpp)
    list(APPEND KL_SOURCES ${KL_CPU_SOURCES})
    list(APPEND KL_BACKEND_DEFINITIONS KL_ENABLE_CPU)
endif()

if(KL_ENABLE_CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    enable_language(CUDA)
    list(APPEND KL_BACKEND_DEFINITIONS KL_ENABLE_CUDA)

    file(GLOB_RECURSE KL_CUDA_SOURCES CONFIGURE_DEPENDS
        src/backend/cuda/*.cu
        src/kernels/cuda/*.cu
    )

    list(APPEND KL_SOURCES
        ${KL_CUDA_SOURCES}
    )
endif()

if(KL_ENABLE_ROCM)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_EXTENSIONS OFF)
    enable_language(HIP)
    list(APPEND KL_BACKEND_DEFINITIONS KL_ENABLE_ROCM)

    file(GLOB_RECURSE KL_ROCM_SOURCES CONFIGURE_DEPENDS
        src/backend/rocm/*.hip
        src/kernels/rocm/*.hip
    )

    list(APPEND KL_SOURCES
        ${KL_ROCM_SOURCES}
    )
endif()

add_library(kerneloom_lib
    ${KL_SOURCES}
)

target_compile_definitions(kerneloom_lib PUBLIC ${KL_BACKEND_DEFINITIONS})

target_include_directories(kerneloom_lib PUBLIC
    include
    third_party
)

if(KL_BUILD_APP)
    add_executable(kerneloom
        tests/manual/test_training.cpp
    )

    target_link_libraries(kerneloom PRIVATE
        kerneloom_lib
    )
endif()

if(KL_BUILD_TESTS)
    enable_testing()

    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)

    add_subdirectory(third_party/googletest)
    add_subdirectory(tests)
endif()
