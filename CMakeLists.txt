cmake_minimum_required(VERSION 3.12)
project(SHDeploy VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
option(ENABLE_GPU "cuda" ON)
option(ENABLE_TENOSRRT "tensort" ON)
option(ENABLE_OPENVINO "openvino" OFF)
option(ENABLE_LIB "lib" ON)
option(ENABLE_EXECUTE_LOG "log" ON)
message(ENABLE_GPU: ${ENABLE_GPU})

message(ENABLE_EXECUTE_LOG : ${ENABLE_EXECUTE_LOG})
if(ENABLE_GPU)
# find_package(CUDA REQUIRED)
# message(${CUDA_LIBRARIES})
add_definitions(-DENABLE_GPU)
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 14)
message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}, version: "
"${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}"
${CUDA_LIBRARIES})
endif()
if(ENABLE_LIB)
add_definitions(-DENABLE_LIB)
endif()

if(ENABLE_EXECUTE_LOG)
add_definitions(-DENABLE_EXECUTE_LOG)
endif()

if(ENABLE_TENOSRRT)
add_definitions(-DENABLE_GPU)
add_definitions(-DENABLE_TENOSRRT)
endif()

configure_file("${PROJECT_SOURCE_DIR}/SHDeploy/common/config.h.in" "${PROJECT_SOURCE_DIR}/SHDeploy/common/config.h")

set(SRC_ALL "")
include_directories(${PROJECT_SOURCE_DIR}/SHDeploy)
file(GLOB_RECURSE  SRC_COMMON ${PROJECT_SOURCE_DIR}/SHDeploy/common/*.cpp)
list(APPEND SRC_ALL ${SRC_COMMON})
find_package(spdlog CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
set(CUDA_LIB_PATH "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.7/lib/x64")
file(GLOB CUDA_LIBS "${CUDA_LIB_PATH}/*.lib")

add_executable(SHDeploy ${PROJECT_SOURCE_DIR}/test/logtest.cpp ${SRC_ALL})

target_link_libraries(SHDeploy  spdlog::spdlog fmt::fmt ${CUDA_LIBS})
set_target_properties (
        SHDeploy
        PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON)
set_target_properties(SHDeploy PROPERTIES CUDA_ARCHITECTURES "35;50;72;80;86")
message("=======================")
message("ENABLE_GPU:"${ENABLE_GPU})
message("ENABLE_OPENVINO:"${ENABLE_OPENVINO})
message("ENABLE_TENOSRRT:"${ENABLE_TENOSRRT})
message("ENABLE_LIB:"${ENABLE_LIB})
message("ENABLE_EXECUTE_LOG:"${ENABLE_EXECUTE_LOG})
message("=======================")
