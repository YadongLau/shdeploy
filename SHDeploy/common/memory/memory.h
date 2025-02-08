#ifndef SHDEPLOY_COMMON_MEMORY_H
#define SHDEPLOY_COMMON_MEMORY_H

#include "SHDeploy/common/common.h"
#ifdef ENABLE_GPU
#include <cuda_runtime_api.h>
#endif
namespace SHDeploy {

// template for allocator
template <Device D>
class Allocator;

// template for free
template <Device D>
class Free;

// template for memcpy
template <Device D>
class Memcpy;


// specialization for CPU
template <>
class Allocator<Device::CPU> {
 public:
  void operator()(void **ptr, size_t size, bool pinned_memory) const {
    // std::cout << "Allocator<Device::CPU>::operator() size: " << size << ", pinned_memory: " << pinned_memory << std::endl;
    if(pinned_memory){
      #ifdef ENABLE_GPU
      SHDASSERT(cudaHostAlloc(ptr, size, cudaHostAllocDefault) == cudaSuccess, "error : host memory allocation failed");
      return;
      #else
      SHDWARNING << "pinned memory is not supported, please compile with -DWITH_GPU=ON, will use malloc instead" << std::endl;
      #endif
    }
    *ptr = malloc(size);
    SHDASSERT(*ptr != nullptr, "error : host memory allocation failed");
  }
};

template <>
class Free<Device::CPU> {
 public:
  void operator()(void *ptr, bool pinned_memory) const {
    if(pinned_memory){
      #ifdef ENABLE_GPU
      SHDASSERT(cudaFreeHost(ptr) == cudaSuccess, "error : host memory free failed");
      #else
      SHDWARNING << "pinned memory is not supported, please compile with -DWITH_GPU=ON, will use free instead" << std::endl;
      #endif
    }else{
      free(ptr);
    }
  }
};

template <>
class Memcpy<Device::CPU> {
 public:
  void operator()(void *dst, const void *src, size_t size, bool pinned_memory = false, cudaStream_t stream = nullptr) const {
    if(pinned_memory){
      #ifdef ENABLE_GPU
      SHDASSERT(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToHost, stream) == cudaSuccess, "error : gpu memory copy failed");
      return;
      #else
      SHDWARNING << "pinned memory is not supported, please compile with -DWITH_GPU=ON, will use memcpy instead" << std::endl;
      #endif
    }
    std::memcpy(dst, src, size);
  }
};

// specialization for GPU
#ifdef ENABLE_GPU

template <>
class Allocator<Device::CUDA> {
 public:
  void operator()(void **ptr, size_t size) const {
    // std::cout << "Allocator<Device::CUDA>::operator() size: " << size << std::endl;
    SHDASSERT(cudaMalloc(ptr, size) == cudaSuccess, "error : gpu memory allocation failed");
  }

  void operator()(void **ptr, size_t channels, size_t width, size_t height, size_t elem_size, size_t &pitch) const {
    std::cout << "Allocator<Device::CUDA>::operator() channels: " << channels << " width: " << width << " height: " << height << " elem_size: " << elem_size << std::endl;
    SHDASSERT(cudaMallocPitch(ptr, &pitch, width * elem_size * channels, height) == cudaSuccess,
              "error : gpu memory allocation failed");
  }
};


template <>
class Free<Device::CUDA> {
 public:
  void operator()(void *ptr) const { cudaFree(ptr); }
};


template <>
class Memcpy<Device::CUDA> {
 public:
  void operator()(void *dst, const void *src, size_t size, cudaMemcpyKind cpkind, cudaStream_t stream = nullptr) const {
    if (stream == nullptr) {
      SHDASSERT(cudaMemcpy(dst, src, size, cpkind) == cudaSuccess,
                "error : gpu memory copy failed");
    } else {
      SHDASSERT(cudaMemcpyAsync(dst, src, size, cpkind, stream) == cudaSuccess,
                "error : gpu memory async copy failed");
    }
  }

  void operator()(void *dst, const void *src, size_t d_pitch, size_t s_pitch, size_t width, size_t height,
                  size_t elem_size, cudaMemcpyKind cpkind,cudaStream_t stream = nullptr) const {
    std::cout << "Memcpy<Device::CUDA>::operator() d_pitch: " << d_pitch << " s_pitch: " << s_pitch << " width: " << width << " height: " << height << " elem_size: " << elem_size << std::endl;
    if (stream == nullptr) {

      SHDASSERT(cudaMemcpy2D(dst, d_pitch, src, s_pitch, width * elem_size, height, cpkind) == cudaSuccess,
                "error : gpu memory 2d copy failed");
    } else {
      SHDASSERT(cudaMemcpy2DAsync(dst, d_pitch, src, s_pitch, width * elem_size, height, cpkind, stream) == cudaSuccess,
                "error : gpu memory 2d async copy failed");
    }
  }
};
#endif
}
#endif // SHDEPLOY_COMMON_MEMORY_H