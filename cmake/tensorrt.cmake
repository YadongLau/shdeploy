add_definitions(-DENABLE_TENSORRT)
set(SHDEPLOY_T_MODEL_POSTFIX ".sht")

set(TensorRT_DIR "D:/workspace/env/TensorRT-8.6.1.6.Windows10.x86_64.cuda-11.8/TensorRT-8.6.1.6")
include_directories("${TensorRT_DIR}/include")
set(TENSORRT_LIB_PATH "${TensorRT_DIR}/lib")
file(GLOB TENSORRT_LIBS "${TENSORRT_LIB_PATH}/*.lib")
list(APPEND LIB_ALL ${TENSORRT_LIBS})

file(GLOB_RECURSE TRT_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/trt/*cpp)
list(APPEND SRC_ALL ${TRT_SRC}) 