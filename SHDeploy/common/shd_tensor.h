#ifndef SHD_TENSOR_H
#define SHD_TENSOR_H
#include <iostream>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "log.h"
#ifdef ENABLE_GPU
#include <cuda_runtime_api.h>
#endif
namespace SHDeploy {

enum class DataType {
  BOOL,
  UINT8,
  UINT8C3,
  INT8,
  INT8C3,
  INT16,
  INT16C3,
  INT32,
  INT32C3,
  INT64,
  INT64C3,
  FP16,
  FP16C3,
  FP32,
  FP32C3,
  FP64,
  FP64C3
};

enum class Device { CPU, GPU, ROCKCHIP, SOPHGO };

// CHW, HWC
enum class LayoutType { BCHW, BHWC };

template <typename EnumType>
struct EnumString;

template <>
struct EnumString<DataType> {
  static std::string ToString(DataType dt) {
    switch (dt) {
      case DataType::BOOL:
        return "DataType::BOOL";
      case DataType::UINT8:
        return "DataType::UINT8";
      case DataType::UINT8C3:
        return "DataType::UINT8C3";
      case DataType::INT8:
        return "DataType::INT8";
      case DataType::INT8C3:
        return "DataType::INT8C3";
      case DataType::INT16:
        return "DataType::INT16";
      case DataType::INT16C3:
        return "DataType::INT16C3";
      case DataType::INT32:
        return "DataType::INT32";
      case DataType::INT32C3:
        return "DataType::INT32C3";
      case DataType::INT64:
        return "DataType::INT64";
      case DataType::FP16:
        SHDASSERT(false, "Unexpected data type: FP16");
        return "DataType::FP16";
      case DataType::FP32:
        return "DataType::FP32";
      case DataType::FP64:
        return "DataType::FP64";
      default:
        SHDASSERT(false, "Unknown DataType");
        return "Unknown";
    }
  }
};

template <>
struct EnumString<Device> {
  static std::string ToString(Device device) {
    switch (device) {
      case Device::CPU:
        return "Device::CPU";
      case Device::GPU:
        return "Device::GPU";
      case Device::ROCKCHIP:
        return "Device::ROCKCHIP";
      case Device::SOPHGO:
        return "Device::SOPHGO";
      default:
        return "Unknown Device";
    }
  }
};

template <>
struct EnumString<LayoutType> {
  static std::string ToString(LayoutType layout) {
    switch (layout) {
      case LayoutType::BCHW:
        return "LayoutType::BCHW";
      case LayoutType::BHWC:
        return "LayoutType::BHWC";
      default:
        return "Unknown LayoutType";
    }
  }
};

// override << operator for DataType, Device, LayoutType
template <typename T>
std::enable_if_t<
    std::is_same_v<T, DataType> ||
    std::is_same_v<T, Device> ||
    std::is_same_v<T, LayoutType>,
    std::ostream&
> operator<<(std::ostream& out, const T& enum_val) {
    out << EnumString<T>::ToString(enum_val);
    return out;
}

// override Str function for DataType, Device, LayoutType
template <typename T>
std::enable_if_t<
    std::is_same_v<T, DataType> ||
    std::is_same_v<T, Device> ||
    std::is_same_v<T, LayoutType>,
    std::string
> Str(const T& enum_val) {
    return EnumString<T>::ToString(enum_val);
}

DataType MatDepthToDataType(int mat_depth);

int32_t GetDataTypeSize(DataType dt);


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
    std::cout << "Allocator<Device::CPU>::operator() size: " << size << ", pinned_memory: " << pinned_memory << std::endl;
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
class Allocator<Device::GPU> {
 public:
  void operator()(void **ptr, size_t size) const {
    std::cout << "Allocator<Device::GPU>::operator() size: " << size << std::endl;
    SHDASSERT(cudaMalloc(ptr, size) == cudaSuccess, "error : gpu memory allocation failed");
  }

  void operator()(void **ptr, size_t channels, size_t width, size_t height, size_t elem_size, size_t &pitch) const {
    std::cout << "Allocator<Device::GPU>::operator() channels: " << channels << " width: " << width << " height: " << height << " elem_size: " << elem_size << std::endl;
    SHDASSERT(cudaMallocPitch(ptr, &pitch, width * elem_size * channels, height) == cudaSuccess,
              "error : gpu memory allocation failed");
  }
};


template <>
class Free<Device::GPU> {
 public:
  void operator()(void *ptr) const { cudaFree(ptr); }
};


template <>
class Memcpy<Device::GPU> {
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
    std::cout << "Memcpy<Device::GPU>::operator() d_pitch: " << d_pitch << " s_pitch: " << s_pitch << " width: " << width << " height: " << height << " elem_size: " << elem_size << std::endl;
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

class SHDTensor {
 public:
  SHDTensor();
  ~SHDTensor();
  void SetData(const std::vector<size_t> &tensor_shape,
               const DataType &data_type, const Device &device = Device::CPU);
  void CopyFromMat(const cv::Mat &mat, const Device &device = Device::CPU);
  void Reshape(const std::vector<size_t> &tensor_shape);
#ifdef ENABLE_GPU
  void SetData(const std::vector<size_t> &tensor_shape,
               const DataType &data_type, const Device &device,
               bool pinned_memory = true, int device_id = -1);
  void CopyFromMat(const cv::Mat &mat, const Device &device,
                      bool pinned_memory = true,cudaStream_t stream = nullptr, int device_id = -1);
  void To(const Device &device, cudaStream_t stream = nullptr,
          int device_id = -1);
#endif
  std::vector<size_t> Shape() const;
  size_t Height() const;
  size_t Width() const;
  size_t Channels() const;
  size_t Batch() const;
  size_t Numele() const;
  size_t Nbytes() const;
  DataType Dtype() const;
  size_t DtypeSize() const;
  LayoutType Layout() const;
  void *HostData();
  const void *HostData() const;
  void *ExternData();
  const void *ExternData() const;
  void SetName(const std::string &name);
  std::string GetName() const;
  explicit SHDTensor(const std::string &tensor_name);
  explicit SHDTensor(const char *tensor_name);
  SHDTensor(const SHDTensor &other);
  SHDTensor(SHDTensor &&other);
  SHDTensor &operator=(const SHDTensor &other);
  SHDTensor &operator=(SHDTensor &&other);
  size_t DPitch() const;
  size_t HPitch();
 private:
  void SetExternalData(const std::vector<size_t> &new_shape,
                       const DataType &data_type,
                       const Device &new_device = Device::CPU,
                       bool pinned_memory = true, int new_device_id = -1);
  void Free();
  void ReAlloc(size_t nbytes, bool is_pinned_memory = false,size_t channels = 0, size_t width = 0, size_t height = 0, size_t elem_size = 0);
  bool Is2DData()const;
  
  std::string name_ = "UNKNOWN_NAME";
  LayoutType layout_ = LayoutType::BCHW;
  std::vector<size_t> host_shape_ = {0};
  std::vector<size_t> external_shape_ = {0};
  bool is_pinned_memory_ = false;
  DataType dtype_ = DataType::INT8;
  void *host_data_ptr_ = nullptr;
  void *external_data_ptr_ = nullptr;
  Device device_ = Device::CPU;
  int device_id_ = -1;
  size_t host_nbytes_allocated_ = 0;
  size_t external_nbytes_allocated_ = 0;
  size_t d_pitch_ = 0;
  size_t h_pitch_ = 0;
};
}  // namespace SHDeploy
#endif  // SHD_TENSOR_H