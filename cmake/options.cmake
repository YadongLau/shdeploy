# Build options
option(ENABLE_GPU "Enable CUDA support" ON)
option(ENABLE_TENSORRT "Enable TensorRT backend" ON)
option(ENABLE_OPENVINO "Enable OpenVINO backend" ON)
option(ENABLE_ENCRYPTION "Enable encryption support" ON)
option(ENABLE_LIB "Build as shared library" ON)
option(ENABLE_EXECUTE_LOG "Enable execution logging" ON)
option(ENABLE_PYTHON "Enable python support" ON)
# Model extensions
set(SHDEPLOY_RAW_MODEL_POSTFIX ".sh")
set(SHDEPLOY_CONFIG_POSTFIX ".shconfig") 