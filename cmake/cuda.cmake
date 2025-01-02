if(WIN32)
set(CMAKE_CUDA_COMPILER "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.x/bin/nvcc.exe")  # Windows路径
else()
set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")  # Linux路径
endif()

enable_language(CUDA) 
include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
set(CMAKE_CUDA_STANDARD 14)
find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})
link_directories(${CUDA_TOOLKIT_ROOT_DIR}/lib64)
message(STATUS "CUDA_TOOLKIT_ROOT_DIR: ${CUDA_TOOLKIT_ROOT_DIR}")
# 判断是windows还是linux
if(WIN32)
message(STATUS "windows")
    list(APPEND LIB_ALL cudart) 
else()
message(STATUS "linux")
    list(APPEND LIB_ALL cudart) 
endif()
