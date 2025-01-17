cmake_minimum_required(VERSION 3.16)
project(SHDeploy VERSION 1.0.0.4 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
# Options
include(cmake/options.cmake)

# Version info
set(VERSIONINFO_RC "${PROJECT_SOURCE_DIR}/VersionInfo.rc")
configure_file("${PROJECT_SOURCE_DIR}/VersionInfo.rc.in" "${VERSIONINFO_RC}")
set(CMAKE_TOOLCHAIN_FILE /home/workspace/env/vcpkg/scripts/buildsystems/vcpkg.cmake)

# Common dependencies and settings
include(cmake/common.cmake)

# CUDA support
if(ENABLE_GPU)
    include(cmake/cuda.cmake)
endif()


# Op
include(cmake/op.cmake)

# TensorRT
if(ENABLE_TENSORRT)
    include(cmake/tensorrt.cmake)
endif()

# OpenVINO
if(ENABLE_OPENVINO)
    include(cmake/openvino.cmake)
endif()

# Encryption
if(ENABLE_ENCRYPTION)
    include(cmake/encryption.cmake)
endif()

# Build targets
include(cmake/targets.cmake)

# Status messages
include(cmake/status.cmake)



