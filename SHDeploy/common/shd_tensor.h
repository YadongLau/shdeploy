#ifndef SDP_TENSOR_H
#define SDP_TENSOR_H
#include <iostream>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "utils.h"
#ifdef ENABLE_GPU
#include <cuda_runtime_api.h>
#endif
namespace SHDeploy {

enum class DataType {
  BOOL,
  UINT8,
  INT8,
  INT16,
  INT32,
  INT64,
  FP16,
  FP32,
  FP64
};
enum class Device { CPU, GPU, RKNPU };

std::ostream &operator<<(std::ostream &out, const DataType &dt);

std::string Str(const DataType &dt);
std::string Str(const Device &device);

int32_t DataType2Size(const DataType &dt);

template <typename PlainType>
struct TypeToDataType {
  static const DataType dtype;
};

class HostAllocator {
 public:
  void operator()(void **ptr, size_t size) const;
};

class HostFree {
 public:
  void operator()(void *ptr) const;
};

#ifdef ENABLE_GPU

class DeviceAllocator {
 public:
  void operator()(void **ptr, size_t size) const;
};

class DeviceFree {
 public:
  void operator()(void *ptr) const;
};

class DeviceHostAllocator {
 public:
  void operator()(void **ptr, size_t size) const;
};

class DeviceHostFree {
 public:
  void operator()(void *ptr) const;
};

#endif

class SDPTensor {
 public:
  SDPTensor();
  ~SDPTensor();

  void SetData(const std::vector<int64_t> &tensor_shape,
               const DataType &data_type, void *data_buffer,
               const Device &device = Device::CPU, int device_id = -1);
#ifdef ENABLE_GPU
  void to(const Device &device, bool pinned_memory = true,
          cudaStream_t stream = nullptr);
  void to(const Device &device, int device_id = -1,
          cudaStream_t stream = nullptr);
#endif
  int Numele() const;

  int Nbtyes() const;

  void *data();

  const void *data() const;

  std::vector<int64_t> Shape() const;

  explicit SDPTensor(const std::string &tensor_name);

  explicit SDPTensor(const char *tensor_name);

  SDPTensor(const SDPTensor &other);

  SDPTensor(SDPTensor &&other);

  SDPTensor &operator=(const SDPTensor &other);

  SDPTensor &operator=(SDPTensor &&other);

 private:
  void SetExternalData(const std::vector<int64_t> &new_shape,
                       const DataType &data_type, void *data_buffer,
                       const Device &new_device = Device::CPU,
                       int new_device_id = -1);
  void Free();
  void ReAlloc(size_t nbytes, bool is_pinned_memory);
  std::string name_ = "";
  std::vector<int64_t> shape_ = {0};
  bool is_pinned_memory_ = false;
  DataType dtype_ = DataType::INT8;
  void *cpu_data_ptr_ = nullptr;
  void *external_data_ptr_ = nullptr;
  Device device_ = Device::CPU;
  int device_id_ = -1;
  size_t nbytes_allocated_ = 0;
};

}  // namespace SHDeploy

#endif  // SDP_TENSOR_H