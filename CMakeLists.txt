cmake_minimum_required(VERSION 3.16)

project(MixFormerV2_RKNNRuntime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ============================================================
# OpenCV
# ============================================================

find_package(
    OpenCV REQUIRED
    COMPONENTS
        core
        imgproc
        highgui
        videoio
)

set(
    RKNN_RUNTIME_ROOT
    ""
    CACHE PATH
    "Path to RKNN Runtime package"
)

if(
    NOT RKNN_RUNTIME_ROOT
    AND DEFINED ENV{RKNN_RUNTIME_ROOT}
)
    set(
        RKNN_RUNTIME_ROOT
        "$ENV{RKNN_RUNTIME_ROOT}"
    )
endif()

if(NOT RKNN_RUNTIME_ROOT)
    set(
        RKNN_RUNTIME_ROOT
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rknn"
    )
endif()

# ============================================================
# Find RKNN header
# ============================================================

find_path(
    RKNN_INCLUDE_DIR
    NAMES
        rknn_api.h

    PATHS
        "${RKNN_RUNTIME_ROOT}/include"
        /usr/include
        /usr/local/include

    NO_DEFAULT_PATH
)

# ============================================================
# Find RKNN runtime library
# ============================================================

find_library(
    RKNN_RUNTIME_LIBRARY

    NAMES
        rknnrt

    PATHS
        "${RKNN_RUNTIME_ROOT}/lib"
        "${RKNN_RUNTIME_ROOT}/lib64"
        /lib
        /usr/lib
        /usr/local/lib
        /usr/lib/aarch64-linux-gnu

    NO_DEFAULT_PATH
)

# ============================================================
# Validate RKNN Runtime
# ============================================================

if(
    NOT RKNN_INCLUDE_DIR
    OR NOT RKNN_RUNTIME_LIBRARY
)
    message(
        FATAL_ERROR
        "\n"
        "RKNN Runtime C API was not found.\n"
        "\n"
        "Expected:\n"
        "  rknn_api.h\n"
        "  librknnrt.so\n"
        "\n"
        "Default project location:\n"
        "  third_party/rknn/include/rknn_api.h\n"
        "  third_party/rknn/lib/librknnrt.so\n"
        "\n"
        "Or configure with:\n"
        "  -DRKNN_RUNTIME_ROOT=/path/to/rknn/runtime\n"
    )
endif()

# ============================================================
# Print detected dependencies
# ============================================================

message(
    STATUS
    "OpenCV version: ${OpenCV_VERSION}"
)

message(
    STATUS
    "RKNN Runtime root: ${RKNN_RUNTIME_ROOT}"
)

message(
    STATUS
    "RKNN include directory: ${RKNN_INCLUDE_DIR}"
)

message(
    STATUS
    "RKNN runtime library: ${RKNN_RUNTIME_LIBRARY}"
)

# ============================================================
# Executable
# ============================================================

add_executable(
    main

    src/main.cpp
    src/mixformer.cpp
)

# ============================================================
# Include directories
# ============================================================

target_include_directories(
    main

    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
        ${RKNN_INCLUDE_DIR}
)

# ============================================================
# Libraries
# ============================================================

target_link_libraries(
    main

    PRIVATE
        ${OpenCV_LIBS}
        ${RKNN_RUNTIME_LIBRARY}
        pthread
        dl
)

# ============================================================
# Runtime library search path
# ============================================================

set_target_properties(
    main

    PROPERTIES
        BUILD_RPATH
            "${RKNN_RUNTIME_ROOT}/lib;${RKNN_RUNTIME_ROOT}/lib64"

        INSTALL_RPATH
            "${RKNN_RUNTIME_ROOT}/lib;${RKNN_RUNTIME_ROOT}/lib64"
)

# ============================================================
# Compiler warnings
# ============================================================

target_compile_options(
    main

    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)
