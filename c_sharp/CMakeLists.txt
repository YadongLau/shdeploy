cmake_minimum_required(VERSION 3.0.0)
message(${CMAKE_VERSION})
project(SHDeploy_CLR VERSION 2.0.0.1)

set (CMAKE_EXPORT_COMPILE_COMMANDS ON)
set (CMAKE_CXX_STANDARD 17)

set(VERSIONINFO_RC "${PROJECT_SOURCE_DIR}/VersionInfo.rc")
configure_file("${PROJECT_SOURCE_DIR}/VersionInfo.rc.in" "${VERSIONINFO_RC}")

message(${PROJECT_SOURCE_DIR})
set(LIB_ALL "")
set(SRC_ALL "")
include_directories(${PROJECT_SOURCE_DIR}/clr)
include_directories(D:/workspace/Deploy/shdeploy)
file(GLOB_RECURSE SRC_ALL "${PROJECT_SOURCE_DIR}/clr/*.cpp")

list(APPEND LIB_ALL "D:/workspace/Deploy/shdeploy/out/build/Visual Studio Community 2019 Release - x86_amd64/Release/SHDeploy.lib")

set(OpenCV_DIR "D:/workspace/env/opencv480/build/x64/vc16/lib")
find_package(OpenCV REQUIRED)


# Set the C++/CLR flag
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /clr")
message(${CMAKE_CXX_FLAGS})
message(${SRC_ALL})
add_library(SHDeploy_CLR SHARED ${SRC_ALL} ${VERSIONINFO_RC})
SET_TARGET_PROPERTIES(SHDeploy_CLR PROPERTIES CLEAN_DIRECT_OUTPUT 1)
target_link_libraries(SHDeploy_CLR  ${LIB_ALL} ${OpenCV_LIBS})