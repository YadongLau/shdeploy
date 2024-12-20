find_package(OpenSSL REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

file(GLOB_RECURSE ENCRYPTION_SRC ${PROJECT_SOURCE_DIR}/SHDeploy/common/encryption/*cpp)
list(APPEND SRC_ALL ${ENCRYPTION_SRC})
list(APPEND LIB_ALL OpenSSL::SSL OpenSSL::Crypto)

if(ENABLE_PYTHON)
# Python binding module
pybind11_add_module(SHDeployEncryption 
    ${PROJECT_SOURCE_DIR}/SHDeploy/common/log.cpp 
    ${PROJECT_SOURCE_DIR}/SHDeploy/common/pybind/encryption.cpp 
    ${ENCRYPTION_SRC}
)
    target_link_libraries(SHDeployEncryption PRIVATE
        OpenSSL::SSL 
        OpenSSL::Crypto 
        spdlog::spdlog
    ) 
endif()
