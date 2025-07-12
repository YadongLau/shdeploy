# Common dependencies
#add cmake toolchain
find_package(spdlog CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(OpenMP REQUIRED)
set(OpenCV_DIR D:/workspace/env/opencv480/build/x64/vc16/lib)
message(STATUS "OpenCV_DIR: ${OpenCV_DIR}")
find_package(OpenCV REQUIRED)

# Source files
set(SRC_ALL "")
file(GLOB SRC_COMMON ${PROJECT_SOURCE_DIR}/SHDeploy/common/*.cpp)
file(GLOB SRC_INFER ${PROJECT_SOURCE_DIR}/SHDeploy/*.cpp)
list(APPEND SRC_ALL ${SRC_COMMON} ${SRC_INFER})

# Common libraries
set(LIB_ALL "")
list(APPEND LIB_ALL 
    ${OpenCV_LIBS}
    yaml-cpp::yaml-cpp 
    spdlog::spdlog
    OpenMP::OpenMP_CXX
)

# Include directories
include_directories(${PROJECT_SOURCE_DIR}) 