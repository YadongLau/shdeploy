# 收集所有Op相关的源文件
file(GLOB_RECURSE OP_CPU_SRC 
    ${PROJECT_SOURCE_DIR}/SHDeploy/op/core/cpu/*.cpp
    ${PROJECT_SOURCE_DIR}/SHDeploy/op/core/OpReorder.cpp
)

# 添加到总的源文件列表
list(APPEND SRC_ALL ${OP_CPU_SRC})

# 如果启用GPU支持
if(ENABLE_GPU)
    # 收集CUDA相关的源文件
    file(GLOB_RECURSE OP_CUDA_SRC 
        ${PROJECT_SOURCE_DIR}/SHDeploy/op/core/gpu/cuda/*.cu
    )
    
    # 设置CUDA文件的编译选项
    set_source_files_properties(${OP_CUDA_SRC} PROPERTIES LANGUAGE CUDA)
    
    # 添加到总的源文件列表
    list(APPEND SRC_ALL ${OP_CUDA_SRC})
    
    # 为CUDA文件设置特定的编译标志
    if(MSVC)
        set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -Xcompiler="/wd4819")
    else()
        set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -std=c++14)
    endif()
endif()

# 添加Op相关的头文件路径
include_directories(
    ${PROJECT_SOURCE_DIR}/SHDeploy/op
    ${PROJECT_SOURCE_DIR}/SHDeploy/op/core
)

message(STATUS "Op CPU sources: ${OP_CPU_SRC}")
if(ENABLE_GPU)
    message(STATUS "Op CUDA sources: ${OP_CUDA_SRC}")
endif() 