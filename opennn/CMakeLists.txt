# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

option(OpenNN_BUILD_VISION "Build vision/seq layers, networks, and datasets" ON)
option(OpenNN_BUILD_SHARED "Build OpenNN as a shared library (DLL) instead of static" OFF)
option(OpenNN_INSTALL "Generate install rules for the OpenNN library" ON)
option(OpenNN_PROFILE_RESPONSE "Collect response repair timings and evaluation counts" OFF)
set_property(SOURCE response_optimization/feasibility_repair_system.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS "$<$<BOOL:${OpenNN_PROFILE_RESPONSE}>:OPENNN_PROFILE_RESPONSE>")
if(MSVC)
    set(_opennn_lto_default OFF)
else()
    set(_opennn_lto_default ON)
endif()
option(OpenNN_ENABLE_LTO "Enable interprocedural optimization/LTO for release builds"
    ${_opennn_lto_default})
option(OpenNN_ENABLE_MKL "Use Intel MKL as Eigen BLAS/LAPACK backend" OFF)
option(OpenNN_FETCH_MKL
    "Download Intel's static MKL when OpenNN_ENABLE_MKL is ON and no installation is given (Linux x86-64)" ON)
set(OpenNN_CPU_TARGET "NATIVE" CACHE STRING
    "CPU instruction target: NATIVE preserves maximum local throughput; PORTABLE builds distributable binaries")
set_property(CACHE OpenNN_CPU_TARGET PROPERTY STRINGS NATIVE PORTABLE)
string(TOUPPER "${OpenNN_CPU_TARGET}" OpenNN_CPU_TARGET)
set(OpenNN_CPU_TARGET "${OpenNN_CPU_TARGET}" CACHE STRING "CPU instruction target" FORCE)
if(NOT OpenNN_CPU_TARGET STREQUAL "NATIVE" AND NOT OpenNN_CPU_TARGET STREQUAL "PORTABLE")
    message(FATAL_ERROR "OpenNN_CPU_TARGET must be NATIVE or PORTABLE, not '${OpenNN_CPU_TARGET}'")
endif()
set(OpenNN_MKL_ROOT "" CACHE PATH "Intel MKL root prefix (e.g. /opt/intel/oneapi/mkl/latest or extracted /usr prefix)")
# AUTO uses an installed oneDNN, otherwise builds it from source where that is
# supported (x86-64, not macOS), otherwise the built-in implementation.
# ON fails instead of falling back; OFF uses the built-in implementation.
set(OpenNN_ENABLE_ONEDNN "AUTO" CACHE STRING
    "Use oneDNN optimized CPU recurrent primitives: AUTO, ON or OFF")
set_property(CACHE OpenNN_ENABLE_ONEDNN PROPERTY STRINGS AUTO ON OFF)
set(OpenNN_ONEDNN_ROOT "" CACHE PATH "oneDNN prefix (for example /usr or an extracted package root/usr)")
option(OpenNN_FETCH_ONEDNN "Download and build oneDNN when no installation is found" ON)
option(OpenNN_DISABLE_CUDA "Disable CUDA even if the toolkit is found" OFF)
option(OpenNN_REQUIRE_CUDA "Fail configuration unless CUDA is enabled" OFF)
option(OpenNN_ENABLE_NCCL "Link NCCL for data-parallel training on several GPUs (CUDA builds)" OFF)
set(OpenNN_NCCL_ROOT "" CACHE PATH "NCCL prefix holding include/nccl.h (empty: system and CUDA paths)")

list(PREPEND CMAKE_MODULE_PATH
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/core/cuda")

include(FetchContent)
include(CheckLanguage)

if(APPLE)
    find_package(OpenNNLibomp REQUIRED)
else()
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(NOT OpenMP_CXX_FOUND)
        message(FATAL_ERROR
            "OpenNN requires OpenMP C++ support. Install the OpenMP development "
            "runtime for the selected compiler, or select a C++ compiler with "
            "OpenMP support.")
    endif()
endif()

if(NOT OpenNN_DISABLE_CUDA)
    check_language(CUDA)
endif()

if(CMAKE_CUDA_COMPILER AND NOT OpenNN_DISABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING
            "CUDA compute capabilities to target (default: native)")
    endif()

    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_package(CUDNN 9.0 REQUIRED)
    set(OPENNN_HAS_CUDA ON)

    FetchContent_Declare(
        cudnn_frontend
        GIT_REPOSITORY https://github.com/NVIDIA/cudnn-frontend.git
        GIT_TAG v1.27.0
        GIT_SHALLOW TRUE)
    set(CUDNN_FRONTEND_BUILD_SAMPLES OFF CACHE BOOL "" FORCE)
    set(CUDNN_FRONTEND_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CUDNN_FRONTEND_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(cudnn_frontend)
    set(CUDNN_FRONTEND_INCLUDE_DIR "${cudnn_frontend_SOURCE_DIR}/include")

    option(OpenNN_WITH_FLASH_ATTENTION "Build FlashAttention-2 kernels" OFF)
    set(OpenNN_FLASH_ATTENTION_HEAD_DIMS "32;64;128" CACHE STRING
        "Head dimensions to build FlashAttention-2 kernels for")
    set(OpenNN_FLASH_ATTENTION_SOURCE_DIR "" CACHE PATH
        "Existing flash-attention checkout (empty: fetch it)")
    set(OpenNN_CUTLASS_INCLUDE_DIR "" CACHE PATH
        "CUTLASS include directory, the one holding cutlass/cutlass.h (empty: no CUTLASS kernels)")

    if(OpenNN_WITH_FLASH_ATTENTION)
        add_subdirectory(core/cuda)
    endif()
else()
    set(OPENNN_HAS_CUDA OFF)
endif()

if(OpenNN_REQUIRE_CUDA AND NOT OPENNN_HAS_CUDA)
    message(FATAL_ERROR "OpenNN_REQUIRE_CUDA requires a CUDA compiler and OpenNN_DISABLE_CUDA=OFF")
endif()

if(OpenNN_ENABLE_NCCL AND NOT OPENNN_HAS_CUDA)
    message(FATAL_ERROR "OpenNN_ENABLE_NCCL requires a CUDA build")
endif()

FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 5.0.1
    GIT_SHALLOW TRUE)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_CMAKE_PACKAGE ON CACHE BOOL "" FORCE)

find_package(Eigen3 5.0 CONFIG QUIET)
if(NOT Eigen3_FOUND)
    FetchContent_MakeAvailable(eigen)
endif()

if(OpenNN_CHECK_HEADERS AND NOT MSVC)
    add_test(NAME opennn_header_isolation
        COMMAND "${PROJECT_SOURCE_DIR}/tools/check_headers.sh"
                "${CMAKE_CXX_COMPILER}"
                "${PROJECT_SOURCE_DIR}"
                "$<TARGET_PROPERTY:Eigen3::Eigen,INTERFACE_INCLUDE_DIRECTORIES>")
endif()

file(GLOB_RECURSE CPP_SOURCES CONFIGURE_DEPENDS "*.cpp")
file(GLOB_RECURSE HEADER_FILES CONFIGURE_DEPENDS "*.h")
list(FILTER CPP_SOURCES EXCLUDE REGEX "-DESKTOP-[^/\\\\]*\\.cpp$")
list(FILTER HEADER_FILES EXCLUDE REGEX "-DESKTOP-[^/\\\\]*\\.h$")
list(FILTER HEADER_FILES EXCLUDE REGEX "/core/cuda/flash_attention_shim/")

if(NOT OpenNN_BUILD_VISION)
    set(_opennn_vision_pattern
        ".*/(convolutional_layer|pooling_layer|pooling_layer_3d|normalization_layer_3d|grouped_query_attention_layer|flatten_layer|embedding_layer|multihead_attention_layer|detection_layer|detection_v8_layer|detection_v8_operator|onnx_loader|safetensors_loader|yolo_dataset(_io)?|segmentation_dataset)\\.cpp$")
    list(FILTER CPP_SOURCES EXCLUDE REGEX "${_opennn_vision_pattern}")
endif()

if(OpenNN_BUILD_SHARED)
    set(_opennn_lib_type SHARED)

    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
else()
    set(_opennn_lib_type STATIC)
endif()

add_library(opennn ${_opennn_lib_type} ${CPP_SOURCES} ${HEADER_FILES})
add_library(OpenNN::opennn ALIAS opennn)

if(OpenNN_ENABLE_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT OPENNN_LTO_OK LANGUAGES CXX)
    if(OPENNN_LTO_OK)
        set_property(TARGET opennn PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
        if(NOT OpenNN_BUILD_SHARED AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            # A Clang LTO archive contains LLVM bitcode. Consumers need the
            # compiler's LTO link flags even when their own objects are native,
            # including a Debug consumer of an installed Release archive.
            target_link_options(opennn INTERFACE
                ${CMAKE_CXX_COMPILE_OPTIONS_IPO} ${CMAKE_CXX_LINK_OPTIONS_IPO})
        endif()
    else()
        message(STATUS "OpenNN: IPO/LTO is not supported by this toolchain.")
    endif()
endif()

if(OpenNN_BUILD_SHARED)
    set_target_properties(opennn PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR})
endif()

if(OpenNN_BUILD_SHARED AND WIN32)
    set_target_properties(opennn PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

if(NOT OpenNN_BUILD_VISION)
    target_compile_definitions(opennn PUBLIC OPENNN_NO_VISION)

    set_target_properties(opennn PROPERTIES OUTPUT_NAME "opennn_core")
endif()

target_compile_features(opennn PUBLIC cxx_std_20)

set(ZLIB_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZLIB_BUILD_STATIC ON CACHE BOOL "" FORCE)
set(ZLIB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(ZLIB_INSTALL ${OpenNN_INSTALL} CACHE BOOL "" FORCE)
FetchContent_Declare(
    opennn_zlib
    URL https://github.com/madler/zlib/releases/download/v1.3.2/zlib-1.3.2.tar.gz
        https://zlib.net/fossils/zlib-1.3.2.tar.gz
    URL_HASH SHA256=bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(opennn_zlib)
target_link_libraries(opennn PUBLIC
    $<BUILD_INTERFACE:ZLIB::ZLIBSTATIC>
    $<INSTALL_INTERFACE:ZLIB::ZLIBSTATIC>)

include(ExternalProject)

# Dependencies built by ExternalProject are separate CMake runs that inherit
# nothing from this one: without the toolchain file, cross-compiling OpenNN
# would build them for the host.
set(_opennn_subbuild_toolchain_args)
if(CMAKE_CROSSCOMPILING AND CMAKE_TOOLCHAIN_FILE)
    list(APPEND _opennn_subbuild_toolchain_args
        "-DCMAKE_TOOLCHAIN_FILE:FILEPATH=${CMAKE_TOOLCHAIN_FILE}")
endif()

set(_opennn_jpeg_install_dir
    ${CMAKE_BINARY_DIR}/_deps/opennn_libjpeg_turbo-install)
set(_opennn_jpeg_include_dir
    ${_opennn_jpeg_install_dir}/${CMAKE_INSTALL_INCLUDEDIR})
set(_opennn_jpeg_lib_dir
    ${_opennn_jpeg_install_dir}/${CMAKE_INSTALL_LIBDIR})
if(MSVC OR (WIN32 AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC"))
    set(_opennn_jpeg_library ${_opennn_jpeg_lib_dir}/jpeg-static.lib)
else()
    set(_opennn_jpeg_library
        ${_opennn_jpeg_lib_dir}/${CMAKE_STATIC_LIBRARY_PREFIX}jpeg${CMAKE_STATIC_LIBRARY_SUFFIX})
endif()
file(MAKE_DIRECTORY ${_opennn_jpeg_include_dir} ${_opennn_jpeg_lib_dir})

set(_opennn_jpeg_cmake_args
    ${_opennn_subbuild_toolchain_args}
    -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}
    -DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER}
    -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
    -DCMAKE_INSTALL_INCLUDEDIR=${CMAKE_INSTALL_INCLUDEDIR}
    -DCMAKE_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}
    -DENABLE_SHARED=OFF
    -DENABLE_STATIC=ON
    -DWITH_JAVA=OFF
    -DWITH_SIMD=OFF
    -DWITH_TESTS=OFF
    -DWITH_TOOLS=OFF
    -DWITH_TURBOJPEG=OFF)
if(MSVC)
    list(APPEND _opennn_jpeg_cmake_args -DWITH_CRT_DLL=ON)
    if(DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
        list(APPEND _opennn_jpeg_cmake_args
            "-DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=${CMAKE_MSVC_RUNTIME_LIBRARY}")
    endif()
endif()
if(OpenNN_BUILD_SHARED)
    list(APPEND _opennn_jpeg_cmake_args -DCMAKE_POSITION_INDEPENDENT_CODE=ON)
endif()

ExternalProject_Add(
    opennn_libjpeg_turbo_ep
    URL https://github.com/libjpeg-turbo/libjpeg-turbo/archive/refs/tags/3.1.4.tar.gz
    URL_HASH SHA256=3a581ad5a3060cee69487aae0bc71a1f3be94b89f92215e32b43742ec4a5055c
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    INSTALL_DIR ${_opennn_jpeg_install_dir}
    CMAKE_ARGS ${_opennn_jpeg_cmake_args}
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --config $<CONFIG>
    INSTALL_COMMAND
        ${CMAKE_COMMAND} --install <BINARY_DIR> --config $<CONFIG> --component include
        COMMAND ${CMAKE_COMMAND} --install <BINARY_DIR> --config $<CONFIG> --component lib
    BUILD_BYPRODUCTS ${_opennn_jpeg_library})
add_library(opennn_jpeg STATIC IMPORTED GLOBAL)
add_dependencies(opennn_jpeg opennn_libjpeg_turbo_ep)
set_target_properties(opennn_jpeg PROPERTIES
    IMPORTED_LOCATION ${_opennn_jpeg_library}
    INTERFACE_INCLUDE_DIRECTORIES ${_opennn_jpeg_include_dir})
add_dependencies(opennn opennn_libjpeg_turbo_ep)
target_link_libraries(opennn PUBLIC
    $<BUILD_INTERFACE:opennn_jpeg>
    $<INSTALL_INTERFACE:OpenNN::jpeg>)

target_include_directories(opennn PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(opennn PUBLIC Eigen3::Eigen)

# Restrict Eigen to its MPL-2.0 subset. OpenNN includes only Core, Dense, LU, QR
# and Cholesky, which are MPL-2.0, plus unsupported/Eigen/CXX11/Tensor, which is
# Apache-2.0. It uses no Sparse or OrderingMethods module, which are the parts
# carrying LGPL-derived code. The define makes that a build-time guarantee, so an
# LGPL-licensed Eigen module can never be pulled in by accident.
target_compile_definitions(opennn PUBLIC EIGEN_MPL2_ONLY)

# Parallel std algorithms. MSVC implements them in its own runtime; libstdc++
# declares them (so __cpp_lib_parallel_algorithm is defined either way) but
# resolves them through TBB at link time. Only advertise them when they will
# actually link, so parallel_algorithms.h can fall back to the serial calls.
if(MSVC)
    target_compile_definitions(opennn PUBLIC OPENNN_HAS_PARALLEL_ALGORITHMS)
else()
    find_package(TBB QUIET)
    if(TBB_FOUND)
        target_compile_definitions(opennn PUBLIC OPENNN_HAS_PARALLEL_ALGORITHMS)
        target_link_libraries(opennn PUBLIC TBB::tbb)
        message(STATUS "OpenNN: parallel std algorithms enabled (TBB found).")
    else()
        message(STATUS "OpenNN: TBB not found, std algorithms run serially.")
    endif()
endif()

set(_opennn_mkl_bundled OFF)

if(OpenNN_ENABLE_MKL)

    if(NOT OpenNN_MKL_ROOT)
        if(DEFINED ENV{MKLROOT})
            set(OpenNN_MKL_ROOT "$ENV{MKLROOT}")
        elseif(DEFINED ENV{ONEAPI_ROOT} AND EXISTS "$ENV{ONEAPI_ROOT}/mkl/latest")
            set(OpenNN_MKL_ROOT "$ENV{ONEAPI_ROOT}/mkl/latest")
        endif()
    endif()

    # Given no installation, Linux x86-64 downloads the static libraries; the
    # MSVC and MinGW cases still need one (MKL has no MSVC OpenMP layer, and
    # its Windows archives are MSVC-built).
    if(NOT OpenNN_MKL_ROOT AND OpenNN_FETCH_MKL
       AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
       AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        include(OpenNNFetchMKL)
        target_compile_definitions(opennn PUBLIC EIGEN_USE_MKL_ALL)
        target_link_libraries(opennn PUBLIC
            $<BUILD_INTERFACE:opennn_mkl>
            $<INSTALL_INTERFACE:OpenNN::mkl>)
        set(_opennn_mkl_bundled ON)
        message(STATUS
            "OpenNN: MKL ${OpenNN_MKL_VERSION} backend, static with GNU OpenMP threading (downloaded)")
    else()
        if(NOT DEFINED MKL_LINK)
            set(MKL_LINK sdl)
        endif()
        if(NOT DEFINED MKL_INTERFACE)
            set(MKL_INTERFACE lp64)
        endif()
        find_package(MKL CONFIG REQUIRED
            HINTS "${OpenNN_MKL_ROOT}" "${OpenNN_MKL_ROOT}/lib/cmake/mkl")
        target_compile_definitions(opennn PUBLIC EIGEN_USE_MKL_ALL)
        target_link_libraries(opennn PUBLIC MKL::MKL)
        message(STATUS "OpenNN: MKL backend via MKLConfig.cmake (${MKL_ROOT})")
    endif()
endif()

set(OpenNN_ONEDNN_FOUND OFF CACHE INTERNAL "oneDNN was found and linked")
set(_opennn_onednn_system OFF)
set(_opennn_onednn_bundled OFF)

# oneDNN builds and runs well on x86-64. macOS keeps the built-in path: its
# OpenMP is a separate libomp and its CPUs are mostly ARM, where oneDNN's
# recurrent kernels have not been measured.
set(_opennn_onednn_fetchable OFF)
if(NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
    set(_opennn_onednn_fetchable ON)
endif()

if(NOT OpenNN_ENABLE_ONEDNN STREQUAL "OFF")
    find_package(OpenNNOneDNN QUIET)

    if(OpenNNOneDNN_FOUND)
        target_compile_definitions(opennn PRIVATE OPENNN_HAS_ONEDNN)
        target_include_directories(opennn SYSTEM PRIVATE "${OpenNN_ONEDNN_INCLUDE_DIR}")
        target_link_libraries(opennn PUBLIC OpenNN::oneDNN)
        set(OpenNN_ONEDNN_FOUND ON CACHE INTERNAL "oneDNN was found and linked")
        set(_opennn_onednn_system ON)
        message(STATUS "OpenNN: oneDNN CPU recurrent backend (${OpenNN_ONEDNN_LIBRARY})")

        # Two OpenMP runtimes in one process is a different measurement, not a
        # faster one: a TBB-threaded oneDNN beside OpenNN's libgomp gives each
        # its own pool over the same cores. The library that ships beside an
        # MKL install is usually the TBB one, so this is worth saying out loud
        # rather than leaving to whoever reads a profile later.
        if(UNIX AND NOT APPLE)
            execute_process(
                COMMAND ldd "${OpenNN_ONEDNN_LIBRARY}"
                OUTPUT_VARIABLE _opennn_onednn_deps
                ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
            if(_opennn_onednn_deps MATCHES "libtbb")
                message(WARNING
                    "OpenNN: this oneDNN is TBB-threaded while OpenNN uses OpenMP. "
                    "Both will size a thread pool to the same cores. Prefer an "
                    "OpenMP build of oneDNN, or set OpenNN_ONEDNN_ROOT to one.")
            endif()
        endif()
    elseif(OpenNN_FETCH_ONEDNN AND _opennn_onednn_fetchable)
        include(OpenNNFetchOneDNN)
        target_compile_definitions(opennn PRIVATE OPENNN_HAS_ONEDNN)
        target_include_directories(opennn SYSTEM PRIVATE "${_opennn_onednn_include_dir}")
        add_dependencies(opennn opennn_onednn_ep)
        target_link_libraries(opennn PUBLIC
            $<BUILD_INTERFACE:opennn_onednn>
            $<INSTALL_INTERFACE:OpenNN::dnnl>)
        set(OpenNN_ONEDNN_FOUND ON CACHE INTERNAL "oneDNN was found and linked")
        set(_opennn_onednn_bundled ON)
        message(STATUS
            "OpenNN: oneDNN ${OpenNN_ONEDNN_VERSION} CPU recurrent backend, built from source")
    elseif(OpenNN_ENABLE_ONEDNN STREQUAL "ON")
        message(FATAL_ERROR
            "OpenNN_ENABLE_ONEDNN=ON but oneDNN was not found and cannot be built here "
            "(OpenNN_FETCH_ONEDNN=${OpenNN_FETCH_ONEDNN}, ${CMAKE_SYSTEM_NAME} "
            "${CMAKE_SYSTEM_PROCESSOR}). Set OpenNN_ONEDNN_ROOT to the oneDNN installation prefix.")
    else()
        message(STATUS
            "OpenNN: oneDNN not found; CPU recurrent layers use the built-in path. "
            "Set OpenNN_ONEDNN_ROOT to enable it.")
    endif()
endif()

if(APPLE)
    target_compile_options(opennn PUBLIC
        $<BUILD_INTERFACE:-fexperimental-library>)
    target_link_options(opennn PUBLIC
        $<BUILD_INTERFACE:-fexperimental-library>)
    target_compile_options(opennn PRIVATE -Xpreprocessor -fopenmp)
    target_include_directories(opennn SYSTEM PUBLIC
        $<BUILD_INTERFACE:${LIBOMP_INCLUDE_DIR}>)
    target_link_libraries(opennn PUBLIC OpenNN::libomp)
else()
    # MSVC's plain -openmp is OpenMP 2.0 and rejects `#pragma omp simd` with
    # C7660, which stops the whole build the first time a kernel uses one.
    # -openmp:experimental is the same runtime plus the OpenMP 3/4 constructs,
    # and it replaces -openmp rather than joining it - so the imported target's
    # interface flag is patched too, or the plain one would arrive after this
    # one on every command line and win.
    if(MSVC)
        target_compile_options(opennn PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-openmp:experimental>")
        set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_COMPILE_OPTIONS
            "$<$<COMPILE_LANGUAGE:CXX>:-openmp:experimental>")
    else()
        target_compile_options(opennn PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>")
    endif()

    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_link_options(opennn PUBLIC -fopenmp)
        target_link_libraries(opennn PUBLIC gomp pthread)
    else()
        target_link_libraries(opennn PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
    target_compile_options(opennn PRIVATE -Wno-interference-size)
endif()

target_compile_options(opennn PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Wswitch-enum -Wno-unused-parameter>
    $<$<COMPILE_LANG_AND_ID:CXX,Clang>:-Wno-deprecated-declarations -Wno-global-constructors -Wno-exit-time-destructors>
    $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4 /w14061>
)

if(OPENNN_HAS_CUDA)
    target_compile_definitions(opennn PUBLIC OPENNN_HAS_CUDA)
    file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS "*.cu" "*.cuh")
    list(FILTER CUDA_SOURCES EXCLUDE REGEX "/flash_attention_shim/")
    # Hopper's tiles are compiled apart, for sm_90a alone (below).
    list(FILTER CUDA_SOURCES EXCLUDE REGEX "/cutlass_relu_head_sm90\\.cu$")
    target_sources(opennn PRIVATE ${CUDA_SOURCES})
    target_link_libraries(opennn PUBLIC
        CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::nvrtc CUDA::cuda_driver
        CUDNN::cudnn)
    target_compile_options(opennn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    if(MSVC)

        target_compile_options(opennn PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
    endif()

    if(NOT CUDNN_FRONTEND_INCLUDE_DIR)
        message(FATAL_ERROR
            "OpenNN with OPENNN_HAS_CUDA=ON requires the cuDNN frontend headers "
            "(cudnn_frontend.h). Install from https://github.com/NVIDIA/cudnn-frontend "
            "and set CUDNN_FRONTEND_INCLUDE_DIR.")
    endif()

    target_include_directories(opennn SYSTEM PRIVATE ${CUDNN_FRONTEND_INCLUDE_DIR})

    # CUTLASS is optional and header-only. Without it the narrow-contraction
    # dense forward, the fp32 linear forward, the fused ReLU and one-output
    # layer pair and the fp32 folded convolution compile to stubs that decline
    # every shape, and cuBLASLt and cuDNN run everything. With it, each runs on
    # CUTLASS where it serves the shape and, but for the first, times faster.
    if(OpenNN_CUTLASS_INCLUDE_DIR)
        if(NOT EXISTS "${OpenNN_CUTLASS_INCLUDE_DIR}/cutlass/cutlass.h")
            message(FATAL_ERROR
                "OpenNN_CUTLASS_INCLUDE_DIR is set but cutlass/cutlass.h is not under it: "
                "${OpenNN_CUTLASS_INCLUDE_DIR}")
        endif()
        target_include_directories(opennn SYSTEM PRIVATE ${OpenNN_CUTLASS_INCLUDE_DIR})
        set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/core/cuda/cutlass_narrow_gemm.cu
                            ${CMAKE_CURRENT_SOURCE_DIR}/core/cuda/cutlass_conv.cu
                            ${CMAKE_CURRENT_SOURCE_DIR}/core/cuda/cutlass_linear.cu
                     APPEND PROPERTY COMPILE_DEFINITIONS OPENNN_HAS_CUTLASS)
        message(STATUS "OpenNN: CUTLASS kernels enabled (${OpenNN_CUTLASS_INCLUDE_DIR})")

        # Hopper's tiles for the fused ReLU and one-output layers use sm_90a's
        # warpgroup MMA and TMA, so their source is compiled for that
        # architecture alone, whatever CMAKE_CUDA_ARCHITECTURES holds, and
        # cutlass_linear.cu offers them on a compute capability 9.0 device alone.
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0)
            add_library(opennn_hopper OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/core/cuda/cutlass_relu_head_sm90.cu)
            set_target_properties(opennn_hopper PROPERTIES
                CUDA_ARCHITECTURES 90a
                CUDA_SEPARABLE_COMPILATION OFF)
            target_compile_features(opennn_hopper PRIVATE cuda_std_20)
            target_include_directories(opennn_hopper PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
            target_include_directories(opennn_hopper SYSTEM PRIVATE ${OpenNN_CUTLASS_INCLUDE_DIR})
            target_compile_options(opennn_hopper PRIVATE
                --expt-relaxed-constexpr
                $<$<BOOL:${MSVC}>:-Xcompiler=/Zc:preprocessor>)
            target_link_libraries(opennn_hopper PRIVATE CUDA::cudart)
            target_sources(opennn PRIVATE $<TARGET_OBJECTS:opennn_hopper>)
            set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/core/cuda/cutlass_linear.cu
                         APPEND PROPERTY COMPILE_DEFINITIONS OPENNN_HAS_HOPPER_KERNELS)
            message(STATUS "OpenNN: Hopper (sm_90a) CUTLASS kernels enabled")
        endif()
    else()
        message(STATUS "OpenNN: CUTLASS kernels disabled (set OpenNN_CUTLASS_INCLUDE_DIR to enable them)")
    endif()

    # NCCL is optional. Without it a data-parallel launch (OPENNN_WORLD_SIZE
    # above 1) stops with a message, and single-process training is unchanged.
    if(OpenNN_ENABLE_NCCL)
        find_path(NCCL_INCLUDE_DIR nccl.h
            HINTS ${OpenNN_NCCL_ROOT} ${CUDAToolkit_INCLUDE_DIRS}
            PATH_SUFFIXES include)
        find_library(NCCL_LIBRARY nccl
            HINTS ${OpenNN_NCCL_ROOT} ${CUDAToolkit_LIBRARY_DIR}
            PATH_SUFFIXES lib lib64)
        if(NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
            message(FATAL_ERROR
                "OpenNN_ENABLE_NCCL=ON but NCCL was not found: install it (libnccl-dev) "
                "or set OpenNN_NCCL_ROOT.")
        endif()
        target_include_directories(opennn SYSTEM PRIVATE ${NCCL_INCLUDE_DIR})
        target_link_libraries(opennn PRIVATE ${NCCL_LIBRARY})
        set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/core/distributed.cpp
                     APPEND PROPERTY COMPILE_DEFINITIONS OPENNN_HAS_NCCL)
        message(STATUS "OpenNN: NCCL enabled (${NCCL_LIBRARY})")
    endif()

    set_property(
        SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/network/operators/attention_operator.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS HAVE_CUDNN_FRONTEND)

    if(TARGET opennn_flash_attention)
        target_link_libraries(opennn PRIVATE opennn_flash_attention)
        target_compile_definitions(opennn PUBLIC
            $<BUILD_INTERFACE:OPENNN_HAS_FLASH_ATTENTION>)
    endif()
endif()

if(MSVC)
    target_compile_options(opennn PRIVATE
        # The cudnn-frontend graph API instantiates enough templates in one
        # translation unit to pass COFF's section limit: attention_operator.cpp
        # stopped fitting at frontend v1.27.0 with "fatal error C1128". The
        # limit is an object file format detail, not a sign of anything wrong
        # with the code, and raising it costs nothing.
        $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:/bigobj>>
    )
    if(OpenNN_CPU_TARGET STREQUAL "NATIVE")
        target_compile_options(opennn PUBLIC
            $<BUILD_INTERFACE:$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:DEBUG>>>:/arch:AVX2>>)
    endif()
elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(opennn PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:DEBUG>>:-O0 -g>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:DEBUG>>>:-O3>
    )
    if(OpenNN_CPU_TARGET STREQUAL "NATIVE")
        target_compile_options(opennn PUBLIC
            $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:-mcpu=apple-m1>>)
    endif()
else()
    target_compile_options(opennn PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:DEBUG>>:-O0 -g>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:DEBUG>>>:-O3>
    )
    if(OpenNN_CPU_TARGET STREQUAL "NATIVE")
        target_compile_options(opennn PUBLIC
            $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:-march=native>>)
    endif()

    if(WIN32)
        target_compile_options(opennn PUBLIC
            $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:-mno-avx>>
        )
    endif()
endif()

target_compile_definitions(opennn PUBLIC
    $<$<NOT:$<CONFIG:Debug>>:EIGEN_NO_DEBUG>
)

target_compile_definitions(opennn PUBLIC
    EIGEN_MAX_ALIGN_BYTES=64
    EIGEN_USE_THREADS
)

target_precompile_headers(opennn PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CURRENT_SOURCE_DIR}/core/pch.h>
)

if(MSVC AND OPENNN_HAS_CUDA)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/network/operators/attention_operator.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/network/operators/batch_norm_operator.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/network/operators/convolution_operator.cpp
        PROPERTIES SKIP_PRECOMPILE_HEADERS ON
    )
endif()

if(NOT MSVC)
    target_compile_options(opennn PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-fno-math-errno -fno-trapping-math>
    )
endif()

if(OpenNN_INSTALL)
    include(CMakePackageConfigHelpers)

    install(FILES
        ${PROJECT_SOURCE_DIR}/LICENSE.txt
        ${PROJECT_SOURCE_DIR}/LICENSING.md
        ${PROJECT_SOURCE_DIR}/THIRD_PARTY_NOTICES.txt
        ${PROJECT_SOURCE_DIR}/README.md
        DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/OpenNN)
    ExternalProject_Get_Property(opennn_libjpeg_turbo_ep SOURCE_DIR)
    install(FILES ${SOURCE_DIR}/LICENSE.md ${SOURCE_DIR}/README.ijg
        DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/OpenNN/libjpeg-turbo)
    if(eigen_SOURCE_DIR)
        install(FILES
            ${eigen_SOURCE_DIR}/COPYING.MPL2
            ${eigen_SOURCE_DIR}/COPYING.APACHE
            ${eigen_SOURCE_DIR}/COPYING.BSD
            ${eigen_SOURCE_DIR}/COPYING.MINPACK
            ${eigen_SOURCE_DIR}/COPYING.README
            DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/OpenNN/Eigen)
    endif()
    if(OPENNN_HAS_CUDA)
        install(FILES
            ${cudnn_frontend_SOURCE_DIR}/LICENSE.txt
            ${cudnn_frontend_SOURCE_DIR}/LICENSE-MIT.txt
            ${cudnn_frontend_SOURCE_DIR}/LICENSING.md
            ${cudnn_frontend_SOURCE_DIR}/NOTICE
            ${cudnn_frontend_SOURCE_DIR}/THIRD_PARTY_LICENSES.txt
            DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/OpenNN/cudnn-frontend)
    endif()
    # Which CPU backends the package carries: bundled, system or off.
    set(_opennn_onednn_kind off)
    if(_opennn_onednn_bundled)
        set(_opennn_onednn_kind bundled)
    elseif(_opennn_onednn_system)
        set(_opennn_onednn_kind system)
    endif()
    set(_opennn_mkl_kind off)
    if(_opennn_mkl_bundled)
        set(_opennn_mkl_kind bundled)
    elseif(OpenNN_ENABLE_MKL)
        set(_opennn_mkl_kind system)
    endif()
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/build-info-$<CONFIG>.json"
        CONTENT "{\n  \"version\": \"${PROJECT_VERSION}\",\n  \"compiler\": \"${CMAKE_CXX_COMPILER_ID}\",\n  \"compiler_version\": \"${CMAKE_CXX_COMPILER_VERSION}\",\n  \"configuration\": \"$<CONFIG>\",\n  \"cpu_target\": \"${OpenNN_CPU_TARGET}\",\n  \"cuda\": \"${OPENNN_HAS_CUDA}\",\n  \"shared\": \"${OpenNN_BUILD_SHARED}\",\n  \"lto\": \"${OpenNN_ENABLE_LTO}\",\n  \"onednn\": \"${_opennn_onednn_kind}\",\n  \"mkl\": \"${_opennn_mkl_kind}\"\n}\n")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/build-info-$<CONFIG>.json"
        DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/OpenNN RENAME build-info.json)

    # The FlashAttention-2 kernels go with it: a static opennn carries the calls
    # into them, so an installed one needs the archive that defines them.
    set(_opennn_install_targets opennn)
    if(TARGET opennn_flash_attention)
        list(APPEND _opennn_install_targets opennn_flash_attention)
    endif()
    install(TARGETS ${_opennn_install_targets}
        EXPORT OpenNNTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/opennn
        FILES_MATCHING PATTERN "*.h"
        PATTERN "network_internal.h" EXCLUDE
        PATTERN "yolo_dataset_internal.h" EXCLUDE
        PATTERN "*-DESKTOP-*.h" EXCLUDE
        PATTERN "flash_attention_shim" EXCLUDE)

    install(DIRECTORY ${_opennn_jpeg_install_dir}/${CMAKE_INSTALL_INCLUDEDIR}/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    # Upstream JPEG exports contain absolute build-machine paths. Ship the
    # archive with our own relocatable imported target instead of those exports.
    install(FILES ${_opennn_jpeg_library}
        DESTINATION ${CMAKE_INSTALL_LIBDIR})
    get_filename_component(_opennn_jpeg_filename "${_opennn_jpeg_library}" NAME)

    # A static opennn carries the calls into the oneDNN it built, so the archive
    # is installed too -- renamed, so it cannot shadow a system libdnnl.
    set(_opennn_dnnl_filename
        ${CMAKE_STATIC_LIBRARY_PREFIX}opennn_dnnl${CMAKE_STATIC_LIBRARY_SUFFIX})
    if(_opennn_onednn_bundled)
        install(FILES ${_opennn_onednn_library}
            DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RENAME ${_opennn_dnnl_filename})
        install(FILES
            ${_opennn_onednn_source_dir}/LICENSE
            ${_opennn_onednn_source_dir}/THIRD-PARTY-PROGRAMS
            DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/OpenNN/oneDNN)
    endif()

    # Downloaded MKL goes with a static opennn for the same reason, in its own
    # directories so it cannot shadow an installed MKL. Its public headers are
    # needed too: EIGEN_USE_MKL_ALL makes Eigen include mkl.h.
    if(_opennn_mkl_bundled)
        foreach(part ${_opennn_mkl_parts})
            install(FILES ${_opennn_mkl_lib_dir}/libmkl_${part}.a
                DESTINATION ${CMAKE_INSTALL_LIBDIR}/opennn-mkl)
        endforeach()
        install(DIRECTORY ${_opennn_mkl_include_dir}/
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/opennn-mkl)
        install(FILES ${_opennn_mkl_license}
            DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/OpenNN/oneMKL)
    endif()

    install(EXPORT OpenNNTargets
        FILE OpenNNTargets.cmake
        NAMESPACE OpenNN::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/OpenNN)

    set(_opennn_needs_openmp OFF)
    if(NOT APPLE AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(_opennn_needs_openmp ON)
    endif()
    set(_opennn_needs_cudnn OFF)
    if(OPENNN_HAS_CUDA AND CUDNN_FOUND)
        set(_opennn_needs_cudnn ON)
    endif()

    set(_opennn_needs_mkl OFF)
    if(OpenNN_ENABLE_MKL AND MKL_FOUND)
        set(_opennn_needs_mkl ON)
    endif()

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/OpenNNConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/OpenNNConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/OpenNN
        PATH_VARS CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_INCLUDEDIR)

    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/OpenNNConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion)

    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/OpenNNConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/OpenNNConfigVersion.cmake
        ${CMAKE_CURRENT_SOURCE_DIR}/core/cuda/FindCUDNN.cmake
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindOpenNNLibomp.cmake
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindOpenNNOneDNN.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/OpenNN)
endif()
