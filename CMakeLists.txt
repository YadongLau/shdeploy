cmake_minimum_required(VERSION 3.22)
project(SHDeploy VERSION 1.0.0.3 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
option(ENABLE_GPU "cuda" ON)
option(ENABLE_TENOSRRT "tensort" ON)
option(ENABLE_OPENVINO "openvino" ON)
option(ENABLE_LIB "lib" ON)
option(ENABLE_EXECUTE_LOG "log" ON)
option(ENABLE_ENCRYPTION "encryption" ON)

message(ENABLE_GPU: ${ENABLE_GPU})
message(ENABLE_EXECUTE_LOG : ${ENABLE_EXECUTE_LOG})
set(SHDEPLOY_RAW_MODEL_POSTFIX ".sh")	
set(SHDEPLOY_CONFIG_POSTFIX ".shconfig")

set(VERSIONINFO_RC "${PROJECT_SOURCE_DIR}/VersionInfo.rc")
configure_file("${PROJECT_SOURCE_DIR}/VersionInfo.rc.in" "${VERSIONINFO_RC}")

set(OpenCV_DIR "D:/workspace/env/OpenCV480/Release/lib")
set(TensorRT_DIR "D:/workspace/env/TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8/TensorRT-8.6.1.6")
set(LIB_ALL "")
set(SRC_ALL "")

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
	set(SHDEPLOY_T_MODEL_POSTFIX ".sht")	
	add_definitions(-DENABLE_GPU)
	add_definitions(-DENABLE_TENOSRRT)
endif()

if(ENABLE_ENCRYPTION)
	add_definitions(-DENABLE_ENCRYPTION)
endif()

if(ENABLE_OPENVINO)
	add_definitions(-DENABLE_OPENVINO)
endif()
configure_file("${PROJECT_SOURCE_DIR}/SHDeploy/common/config.h.in" "${PROJECT_SOURCE_DIR}/SHDeploy/common/config.h")

include_directories(${PROJECT_SOURCE_DIR})
file(GLOB  SRC_COMMON ${PROJECT_SOURCE_DIR}/SHDeploy/common/*.cpp)
file(GLOB  SRC_INFER ${PROJECT_SOURCE_DIR}/SHDeploy/*.cpp)

list(APPEND SRC_ALL ${SRC_COMMON})
list(APPEND SRC_ALL ${SRC_INFER})

if(ENABLE_TENOSRRT)
	file(GLOB_RECURSE TRT_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/trt/*cpp)
	# file(GLOB_RECURSE TRT_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/trt/*cu)
	list(APPEND SRC_ALL ${TRT_SRC})
endif()
if(ENABLE_OPENVINO)
	file(GLOB_RECURSE OV_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/ov/*cpp)
	list(APPEND SRC_ALL ${OV_SRC})
endif()
find_package(spdlog CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(OpenMP REQUIRED)
find_package(OpenCV REQUIRED)
if(ENABLE_OPENVINO)
  find_package(OpenVINO  REQUIRED  COMPONENTS Runtime ONNX)
endif()
if(ENABLE_TENOSRRT)
	include_directories("${TensorRT_DIR}/include")
	set(TENSORRT_LIB_PATH "${TensorRT_DIR}/lib")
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


if(ENABLE_ENCRYPTION)
	file(GLOB_RECURSE ENCRYPTION_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/common/encryption/*cpp)
	list(APPEND SRC_ALL ${ENCRYPTION_SRC})
	list(APPEND LIB_ALL OpenSSL::SSL OpenSSL::Crypto)
	find_package(pybind11 CONFIG)
	find_package(OpenSSL REQUIRED)
	list(APPEND LIB_ALL OpenSSL::SSL OpenSSL::Crypto)
	message(ENCRYPTION_SRC ${ENCRYPTION_SRC})
	pybind11_add_module(SHDeployEncryption ${PROJECT_SOURCE_DIR}/SHDeploy/common/log.cpp ${PROJECT_SOURCE_DIR}/SHDeploy/common/pybind/encryption.cpp ${ENCRYPTION_SRC})
	target_link_libraries(SHDeployEncryption  PRIVATE  OpenSSL::SSL OpenSSL::Crypto spdlog::spdlog)

endif()
message(${LIB_ALL})
message(${SRC_ALL})
if(ENABLE_LIB)
	add_library(SHDeploy SHARED ${SRC_ALL} ${VERSIONINFO_RC})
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

add_executable(SHDeploy_EXE ${PROJECT_SOURCE_DIR}/test/logtest.cpp ${SRC_ALL})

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
