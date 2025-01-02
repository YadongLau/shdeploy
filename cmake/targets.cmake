# Configure header
configure_file("${PROJECT_SOURCE_DIR}/SHDeploy/common/config.h.in" "${PROJECT_SOURCE_DIR}/SHDeploy/common/config.h")


# Shared library with staic and dynamic link
if(ENABLE_LIB)
    add_library(SHDeploy SHARED ${SRC_ALL} ${VERSIONINFO_RC})
    add_library(SHDeploy_STATIC STATIC ${SRC_ALL} ${VERSIONINFO_RC})
    set_target_properties(SHDeploy PROPERTIES CLEAN_DIRECT_OUTPUT 1)
    target_link_libraries(SHDeploy PRIVATE ${LIB_ALL})
    target_link_libraries(SHDeploy_STATIC PRIVATE ${LIB_ALL})
    if(ENABLE_PYTHON)
        find_package(pybind11 CONFIG REQUIRED)
        pybind11_add_module(PySHDeploy  ${PROJECT_SOURCE_DIR}/SHDeploy/common/pybind/shinfer.cpp)
        target_link_libraries(PySHDeploy PRIVATE SHDeploy ${LIB_ALL}) 
    endif()
    if(ENABLE_GPU)
        set_target_properties(SHDeploy PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON
            CUDA_ARCHITECTURES "35;50;72;80;86"
        )
        set_target_properties(SHDeploy_STATIC PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        CUDA_ARCHITECTURES "35;50;72;80;86"
    )
    endif()
endif()




# Executable
if(ENABLE_EXEC)
    add_executable(SHDeploy_EXE ${PROJECT_SOURCE_DIR}/test/logtest.cpp ${SRC_ALL})
    target_link_libraries(SHDeploy_EXE PRIVATE ${LIB_ALL})

if(ENABLE_GPU)
    set_target_properties(SHDeploy_EXE PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        CUDA_ARCHITECTURES "35;50;72;80;86"
    )
    endif() 
endif()

message(STATUS "LIB_ALL: ${LIB_ALL}")
