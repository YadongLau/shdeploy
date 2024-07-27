cmake_minimum_required(VERSION 3.22)
project(SHDeploy VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
option(ENABLE_GPU "cuda" ON)
option(ENABLE_TENOSRRT "tensort" ON)
option(ENABLE_OPENVINO "openvino" ON)
option(ENABLE_LIB "lib" ON)
option(ENABLE_EXECUTE_LOG "log" ON)
message(ENABLE_GPU: ${ENABLE_GPU})
message(ENABLE_EXECUTE_LOG : ${ENABLE_EXECUTE_LOG})

# set(OpenCV_DIR "C:/Users/Administrator/Desktop/LKS/software/Opencv480/Release/lib")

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

if(ENABLE_OPENVINO)
	add_definitions(-DENABLE_OPENVINO)
endif()
configure_file("${PROJECT_SOURCE_DIR}/SHDeploy/common/config.h.in" "${PROJECT_SOURCE_DIR}/SHDeploy/common/config.h")

set(SRC_ALL "")
	include_directories(${PROJECT_SOURCE_DIR})
file(GLOB_RECURSE  SRC_COMMON ${PROJECT_SOURCE_DIR}/SHDeploy/common/*.cpp)
file(GLOB  SRC_INTERFACE ${PROJECT_SOURCE_DIR}/SHDeploy/*.cpp)

if(ENABLE_TENOSRRT)
	file(GLOB_RECURSE TRT_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/trt/*cpp)
	list(APPEND SRC_ALL ${TRT_SRC})
endif()
if(ENABLE_OPENVINO)
	file(GLOB_RECURSE OV_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/ov/*cpp)
	list(APPEND SRC_ALL ${OV_SRC})
endif()
list(APPEND SRC_ALL ${SRC_COMMON})
list(APPEND SRC_ALL ${SRC_INTERFACE})
find_package(spdlog CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(OpenMP REQUIRED)
find_package(OpenCV CONFIG REQUIRED)
if(ENABLE_OPENVINO)
  find_package(OpenVINO  REQUIRED  COMPONENTS Runtime ONNX)
endif()
if(ENABLE_TENOSRRT)
	include_directories("C:/Users/Administrator/Desktop/LKS/software/TensorRT/include")
	set(TENSORRT_LIB_PATH "C:/Users/Administrator/Desktop/LKS/software/TensorRT/lib")
	file(GLOB TENOSRT_LIBS "${TENSORRT_LIB_PATH}/*.lib")
	list(APPEND LIB_ALL ${TENOSRT_LIBS})
endif()

if(ENABLE_GPU)
	list(APPEND LIB_ALL cudart)
endif()
if(ENABLE_OPENVINO)
if(OpenVINO_Frontend_ONNX_FOUND)
	message("OpenVINO_Frontend_ONNX_FOUND:${OpenVINO_Frontend_ONNX_FOUND}")
	list(APPEND LIB_ALL openvino::frontend::onnx)
endif()
	list(APPEND LIB_ALL openvino::runtime )
endif()
message(${LIB_ALL})
if(ENABLE_LIB)
	add_library(SHDeploy SHARED ${SRC_ALL})
	SET_TARGET_PROPERTIES(SHDeploy PROPERTIES CLEAN_DIRECT_OUTPUT 1)
	target_link_libraries(SHDeploy  PRIVATE ${LIB_ALL} ${OpenCV_LIBS} yaml-cpp::yaml-cpp spdlog::spdlog OpenMP::OpenMP_CXX)
	if(ENABLE_GPU)
		set_target_properties (
				SHDeploy
				PROPERTIES
				CUDA_SEPARABLE_COMPILATION ON
				CUDA_RESOLVE_DEVICE_SYMBOLS ON)
		set_target_properties(SHDeploy PROPERTIES CUDA_ARCHITECTURES "35;50;72;80;86")
	endif()
endif()

add_executable(SHDeploy_EXE ${PROJECT_SOURCE_DIR}/test/det_test.cpp ${SRC_ALL})

target_link_libraries(SHDeploy_EXE  PRIVATE ${LIB_ALL} ${OpenCV_LIBS} yaml-cpp::yaml-cpp spdlog::spdlog OpenMP::OpenMP_CXX )
if(ENABLE_GPU)
	set_target_properties (
			SHDeploy_EXE
			PROPERTIES
			CUDA_SEPARABLE_COMPILATION ON
			CUDA_RESOLVE_DEVICE_SYMBOLS ON)
	set_target_properties(SHDeploy_EXE PROPERTIES CUDA_ARCHITECTURES "35;50;72;80;86")
endif()
 
message("=======================")
message("ENABLE_GPU:"${ENABLE_GPU})
message("ENABLE_OPENVINO:"${ENABLE_OPENVINO})
message("ENABLE_TENOSRRT:"${ENABLE_TENOSRRT})
message("ENABLE_LIB:"${ENABLE_LIB})
message("ENABLE_EXECUTE_LOG:"${ENABLE_EXECUTE_LOG})
message("LIB_ALL:"${LIB_ALL})

message("=======================")
