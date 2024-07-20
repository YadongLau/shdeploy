cmake_minimum_required(VERSION 3.20)
project(SHDeploy VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
option(ENABLE_GPU "cuda" ON)
option(ENABLE_TENOSRRT "tensort" ON)
option(ENABLE_OPENVINO "openvino" OFF)
option(ENABLE_LIB "lib" ON)
option(ENABLE_EXECUTE_LOG "log" ON)
message(ENABLE_GPU: ${ENABLE_GPU})
message(ENABLE_EXECUTE_LOG : ${ENABLE_EXECUTE_LOG})

set(LIB_ALL "")

if(ENABLE_GPU)
add_definitions(-DENABLE_GPU)
enable_language(CUDA)
include_directories( ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
set(CMAKE_CUDA_STANDARD 14)
message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}, version: "
"${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}"
)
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
include_directories(${PROJECT_SOURCE_DIR})
file(GLOB_RECURSE  SRC_COMMON ${PROJECT_SOURCE_DIR}/SHDeploy/*.cpp)

list(APPEND SRC_ALL ${SRC_COMMON})
find_package(spdlog CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(OpenMP REQUIRED)
include_directories("D:/workspace/env/opencv-4.8.0/opencv-4.8.0/build/install/include")
include_directories("D:/workspace/env/opencv-4.8.0/opencv-4.8.0/build/install/include/opencv2")
file(GLOB OpenCV_LIBS "D:/workspace/env/opencv-4.8.0/opencv-4.8.0/build/install/x64/vc16/lib/*.lib")
# include_directories("D:/workspace/env/opencv5/opencv5/include")
# include_directories("D:/workspace/env/opencv5/opencv5/include/opencv2")
# file(GLOB OpenCV_LIBS "D:/workspace/env/opencv5/opencv5/lib/Release/*.lib")
if(ENABLE_TENOSRRT)
include_directories("D:/workspace/env/TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8/TensorRT-8.6.1.6/include")
set(TENSORRT_LIB_PATH "D:/workspace/env/TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8/TensorRT-8.6.1.6/lib")
file(GLOB TENOSRT_LIBS "${TENSORRT_LIB_PATH}/*.lib")
list(APPEND LIB_ALL ${TENOSRT_LIBS})
endif()

if(ENABLE_LIB)
add_library(SHDeploy SHARED ${SRC_ALL})
SET_TARGET_PROPERTIES(SHDeploy PROPERTIES CLEAN_DIRECT_OUTPUT 1)
target_link_libraries(SHDeploy  ${LIB_ALL} ${OpenCV_LIBS} yaml-cpp::yaml-cpp spdlog::spdlog cudart)
set_target_properties (
        SHDeploy
        PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON)
set_target_properties(SHDeploy PROPERTIES CUDA_ARCHITECTURES "35;50;72;80;86")
endif()

add_executable(SHDeploy_EXE ${PROJECT_SOURCE_DIR}/test/logtest.cpp ${SRC_ALL})

target_link_libraries(SHDeploy_EXE  ${LIB_ALL} ${OpenCV_LIBS} yaml-cpp::yaml-cpp spdlog::spdlog OpenMP::OpenMP_CXX cudart)
set_target_properties (
        SHDeploy_EXE
        PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON)
set_target_properties(SHDeploy_EXE PROPERTIES CUDA_ARCHITECTURES "35;50;72;80;86")
message("=======================")
message("ENABLE_GPU:"${ENABLE_GPU})
message("ENABLE_OPENVINO:"${ENABLE_OPENVINO})
message("ENABLE_TENOSRRT:"${ENABLE_TENOSRRT})
message("ENABLE_LIB:"${ENABLE_LIB})
message("ENABLE_EXECUTE_LOG:"${ENABLE_EXECUTE_LOG})
message("=======================")
