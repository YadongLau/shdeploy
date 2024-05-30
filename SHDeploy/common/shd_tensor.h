#ifndef SHD_TENSOR_H
#define SHD_TENSOR_H
#include <iostream>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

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

class SHDTensor {
 public:
  SHDTensor();
  ~SHDTensor();
  void SetData(const std::vector<int64_t> &tensor_shape,
               const DataType &data_type, const Device &device = Device::CPU);
  void Reshape(const std::vector<int64_t> &tensor_shape);
#ifdef ENABLE_GPU
  void SetData(const std::vector<int64_t> &tensor_shape,
               const DataType &data_type, const Device &device = Device::CPU,
               bool pinned_memory = true, int device_id = -1);
  void To(const Device &device, cudaStream_t stream = nullptr,
          int device_id = -1);
#endif

  int Numele() const;

  int Nbytes() const;

  void *HostData();

  const void *HostData() const;

  void *ExternData();
  const void *ExternData() const;

  std::vector<int64_t> Shape() const;

  void SetName(const std::string &name);
  std::string GetName() const;

  explicit SHDTensor(const std::string &tensor_name);

  explicit SHDTensor(const char *tensor_name);

  SHDTensor(const SHDTensor &other);

  SHDTensor(SHDTensor &&other);

  SHDTensor &operator=(const SHDTensor &other);

  SHDTensor &operator=(SHDTensor &&other);

 private:
  void SetExternalData(const std::vector<int64_t> &new_shape,
                       const DataType &data_type,
                       const Device &new_device = Device::CPU,
                       bool pinned_memory = true, int new_device_id = -1);
  void Free();
  void ReAlloc(size_t nbytes, bool is_pinned_memory = false);
  std::string name_ = "";
  std::vector<int64_t> host_shape_ = {0};
  std::vector<int64_t> external_shape_ = {0};
  bool is_pinned_memory_ = false;
  DataType dtype_ = DataType::INT8;
  void *host_data_ptr_ = nullptr;
  void *external_data_ptr_ = nullptr;
  Device device_ = Device::CPU;
  int device_id_ = -1;
  size_t host_nbytes_allocated_ = 0;
  size_t external_nbytes_allocated_ = 0;
};

}  // namespace SHDeploy

#endif  // SHD_TENSOR_H