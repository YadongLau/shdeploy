set(SHDEPLOY_T_MODEL_POSTFIX ".sht")

set(TensorRT_DIR "/home/workspace/env/TensorRT-8.6.1.6")
include_directories("${TensorRT_DIR}/include")
set(TENSORRT_LIB_PATH "${TensorRT_DIR}/lib")
if(WIN32)
    file(GLOB TENSORRT_LIBS "${TENSORRT_LIB_PATH}/*.lib")
else()
    file(GLOB TENSORRT_LIBS "${TENSORRT_LIB_PATH}/*.so")
endif()
list(APPEND LIB_ALL ${TENSORRT_LIBS})

file(GLOB_RECURSE TRT_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/trt/*cpp)
list(APPEND SRC_ALL ${TRT_SRC}) 