cmake_minimum_required(VERSION 3.0.0)
project(SHDeploy VERSION 0.1.0 LANGUAGES C CXX)

message(${PROJECT_SOURCE_DIR})
set(SRC_ALL "")
include_directories(${PROJECT_SOURCE_DIR}/SHDeploy)
file(GLOB_RECURSE  SRC_COMMON ${PROJECT_SOURCE_DIR}/SHDeploy/common/*.cpp)
list(APPEND SRC_ALL ${SRC_COMMON})
find_package(spdlog CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)


add_executable(SHDeploy ${PROJECT_SOURCE_DIR}/test/logtest.cpp ${SRC_ALL})
target_link_libraries(SHDeploy  spdlog::spdlog fmt::fmt)

