add_definitions(-DENABLE_OPENVINO)
find_package(OpenVINO REQUIRED COMPONENTS Runtime ONNX)

if(OpenVINO_Frontend_ONNX_FOUND)
    list(APPEND LIB_ALL openvino::frontend::onnx)
endif()
list(APPEND LIB_ALL openvino::runtime)

file(GLOB_RECURSE OV_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/ov/*cpp)
list(APPEND SRC_ALL ${OV_SRC}) 