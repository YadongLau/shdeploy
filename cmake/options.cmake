# Build options
option(ENABLE_GPU "Enable CUDA support" ON)
option(ENABLE_TENSORRT "Enable TensorRT backend" ON)
option(ENABLE_OPENVINO "Enable OpenVINO backend" OFF)
option(ENABLE_ENCRYPTION "Enable encryption support" ON)
option(ENABLE_LIB "Build as shared library" ON)
option(ENABLE_EXEC "Build as executable" OFF)
option(ENABLE_EXECUTE_LOG "Enable execution logging" ON)
option(ENABLE_PYTHON "Enable python support" OFF)
# Model extensions
set(SHDEPLOY_RAW_MODEL_POSTFIX ".sh")
set(SHDEPLOY_CONFIG_POSTFIX ".shconfig") 
if(ENABLE_GPU)
    add_definitions(-DENABLE_GPU)
endif()

if(ENABLE_LIB)
    add_definitions(-DENABLE_LIB)
endif()

if(ENABLE_PYTHON)
    add_definitions(-DENABLE_PYTHON)
endif()

if(ENABLE_EXECUTE_LOG)
    add_definitions(-DENABLE_EXECUTE_LOG)
endif()

if(ENABLE_TENSORRT)
    add_definitions(-DENABLE_TENSORRT)
endif()

if(ENABLE_OPENVINO)
    add_definitions(-DENABLE_OPENVINO)
endif()

if(ENABLE_ENCRYPTION)
    add_definitions(-DENABLE_ENCRYPTION)
endif()
