cmake_minimum_required(VERSION 3.0.0)
message(${CMAKE_VERSION})
project(SHDeploy_CLR)

set (CMAKE_EXPORT_COMPILE_COMMANDS ON)
set (CMAKE_CXX_STANDARD 17)
message(${PROJECT_SOURCE_DIR})
set(LIB_ALL "")
set(SRC_ALL "")
include_directories(${PROJECT_SOURCE_DIR}/clr)
include_directories(D:/workspace/project/shdeploy)
file(GLOB_RECURSE SRC_ALL "${PROJECT_SOURCE_DIR}/clr/*.cpp")
list(APPEND LIB_ALL "D:/workspace/project/shdeploy/build/Release/SHDeploy.lib")


include_directories("D:/workspace/env/opencv-4.8.0/opencv-4.8.0/build/install/include")
include_directories("D:/workspace/env/opencv-4.8.0/opencv-4.8.0/build/install/include/opencv2")
file(GLOB OpenCV_LIBS "D:/workspace/env/opencv-4.8.0/opencv-4.8.0/build/install/x64/vc16/lib/*.lib")

find_package(glog CONFIG REQUIRED)
# Set the C++/CLR flag
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /clr")
message(${CMAKE_CXX_FLAGS})
add_library(SHDeploy_CLR SHARED ${SRC_ALL})
SET_TARGET_PROPERTIES(SHDeploy_CLR PROPERTIES CLEAN_DIRECT_OUTPUT 1)
target_link_libraries(SHDeploy_CLR  ${LIB_ALL} ${OpenCV_LIBS} )