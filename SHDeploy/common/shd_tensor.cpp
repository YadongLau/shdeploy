#include "shd_tensor.h"

#include "log.h"

namespace SHDeploy {

std::ostream &operator<<(std::ostream &out, const DataType &dt) {
  switch (dt) {
    case DataType::BOOL:
      out << "DataType::BOOL";
      break;
    case DataType::UINT8:
      out << "DataType::UINT8";
      break;
    case DataType::INT8:
      out << "DataType::INT8";
      break;
    case DataType::INT16:
      out << "DataType::INT8";
      break;
    case DataType::INT32:
      out << "DataType::INT32";
      break;
    case DataType::INT64:
      out << "DataType::INT64";
      break;
    case DataType::FP16:
      SHDASSERT(false, "Unexpected data type: %s", Str(DataType::FP16).c_str());
      // out << "DataType::FP16";
      break;
    case DataType::FP32:
      out << "DataType::FP32";
      break;
    case DataType::FP64:
      out << "DataType::FP64";
      break;
    default:
      break;
  }
  return out;
}

std::string Str(const DataType &dt) {
  std::string out;
  switch (dt) {
    case DataType::BOOL:
      out = "DataType::BOOL";
      break;
    case DataType::UINT8:
      out = "DataType::UINT8";
      break;
    case DataType::INT8:
      out = "DataType::INT8";
      break;
    case DataType::INT16:
      out = "DataType::INT16";
      break;
    case DataType::INT32:
      out = "DataType::INT32";
      break;
    case DataType::INT64:
      out = "DataType::INT64";
      break;
    case DataType::FP16:
      SHDASSERT(false, "Unexpected data type: %s", Str(dt).c_str());
      // out = "DataType::FP16";
      break;
    case DataType::FP32:
      out = "DataType::FP32";
      break;
    case DataType::FP64:
      out = "DataType::FP64";
      break;
    default:
      break;
  }
  return out;
}

std::string Str(const Device &device) {
  std::string out;
  switch (device) {
    case Device::CPU:
      out = "Device::CPU";
      break;
    case Device::GPU:
      out = "Device::GPU";
      break;
    case Device::RKNPU:
      out = "Device::RKNPU";
      break;
    default:
      break;
  }
  return out;
}

int32_t DataType2Size(const DataType &dt) {
  if (dt == DataType::BOOL) {
    return sizeof(bool);
  } else if (dt == DataType::UINT8) {
    return sizeof(uint8_t);
  } else if (dt == DataType::INT8) {
    return sizeof(int8_t);
  } else if (dt == DataType::INT16) {
    return sizeof(int16_t);
  } else if (dt == DataType::INT32) {
    return sizeof(int32_t);
  } else if (dt == DataType::INT64) {
    return sizeof(int64_t);
  } else if (dt == DataType::FP16) {
    SHDASSERT(false, "Unexpected data type: %s", Str(dt).c_str());
    // return sizeof(float16_t);
  } else if (dt == DataType::FP32) {
    return sizeof(float);
  } else if (dt == DataType::FP64) {
    return sizeof(double);
  } else {
    SHDASSERT(false, "Unexpected data type: %s", Str(dt).c_str());
  }
}

void HostAllocator::operator()(void **ptr, size_t size) const {
  *ptr = malloc(size);
  SHDASSERT(*ptr != nullptr, "error : host memory allocated error");
}

void HostFree::operator()(void *ptr) const { free(ptr); }

#ifdef ENABLE_GPU

void DeviceAllocator::operator()(void **ptr, size_t size) const {
  SHDASSERT(cudaMalloc(ptr, size) == cudaSuccess,
            "error : gpu memory allocated");
}

void DeviceHostAllocator::operator()(void **ptr, size_t size) const {
  SHDASSERT(cudaMallocHost(ptr, size) == cudaSuccess,
            "error : cudahost allocate memory ");
}

void DeviceFree::operator()(void *ptr) const { cudaFree(ptr); }

void DeviceHostFree::operator()(void *ptr) const { cudaFreeHost(ptr); }
#endif

SHDTensor::SHDTensor() {}

SHDTensor::~SHDTensor() {}

void SHDTensor::SetData(const std::vector<int64_t> &tensor_shape,
                        const DataType &data_type, void *data_buffer,
                        const Device &device, int device_id) {
  SetExternalData(tensor_shape, data_type, data_buffer, device, device_id);
}

void SHDTensor::SetExternalData(const std::vector<int64_t> &new_shape,
                                const DataType &data_type, void *data_buffer,
                                const Device &new_device, int new_device_id) {
  cpu_data_ptr_ = data_buffer;
  dtype_ = data_type;
  shape_.assign(new_shape.begin(), new_shape.end());
  device_ = new_device;
  device_id_ = new_device_id;
}

void SHDTensor::Free() {
  if (external_data_ptr_ != nullptr) {
    if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
      DeviceFree()(external_data_ptr_);
#endif
    } else {
      if (is_pinned_memory_) {
#ifdef ENABLE_GPU
        DeviceHostFree()(cpu_data_ptr_);
#endif
      } else {
        if (cpu_data_ptr_ != nullptr) {
          HostFree()(cpu_data_ptr_);
        }
      }
    }
    cpu_data_ptr_ = nullptr;
    external_data_ptr_ = nullptr;
  }
}

void SHDTensor::ReAlloc(size_t nbytes, bool is_pinned_memory) {
  if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
    size_t original_nbytes = Nbtyes();
    if (nbytes > original_nbytes) {
      if (external_data_ptr_ != nullptr) {
        DeviceFree()(external_data_ptr_);
      }
      DeviceAllocator()(&external_data_ptr_, nbytes);
    }
#else
    SHDASSERT(false,
              "The allocator didn't compile under "
              "-ENABLE_GPU=ON,"
              "so this is an unexpected problem happend.");
#endif
  } else {
    if (is_pinned_memory_) {
      if (is_pinned_memory) {
#ifdef ENABLE_GPU
        size_t original_nbytes = Nbtyes();
        if (nbytes > original_nbytes) {
          if (cpu_data_ptr_ != nullptr) {
            DeviceHostFree()(cpu_data_ptr_);
          }
          DeviceHostAllocator()(&cpu_data_ptr_, nbytes);
        }
#else
        SHDASSERT(false,
                  "The allocator didn't compile under "
                  "-DWITH_GPU=ON,"
                  "so this is an unexpected problem happend.");
#endif
      } else {
        DeviceHostFree()(cpu_data_ptr_);
      }
    }
    cpu_data_ptr_ = realloc(cpu_data_ptr_, nbytes);
  }
}

#ifdef ENABLE_GPU

void SHDTensor::to(const Device &device, bool pinned_memory,
                   cudaStream_t stream) {
  SHDASSERT(device_ == Device::GPU, "Only support GPU");
  SHDASSERT(external_data_ptr_ != nullptr,
            "device memory is null, can't transfer to %s", Str(device).c_str())
  if (cpu_data_ptr_ == nullptr) {
    if (!is_pinned_memory_ && pinned_memory) {
      DeviceHostAllocator()(&cpu_data_ptr_, Nbtyes());
      is_pinned_memory_ = pinned_memory;
    } else {
      HostAllocator()(&cpu_data_ptr_, Nbtyes());
    }
  }
  SHDASSERT(cudaMemcpyAsync(cpu_data_ptr_, external_data_ptr_, Nbtyes(),
                            cudaMemcpyDeviceToHost) == cudaSuccess,
            "error cuda memory");
  device_ = device;
}

void SHDTensor::to(const Device &device, int device_id, cudaStream_t stream) {
  SHDASSERT(device == Device::GPU, "Only support GPU");
  if (device_ != Device::GPU && device == Device::GPU) {
    if (external_data_ptr_ != nullptr) {
      DeviceAllocator()(&external_data_ptr_, Nbtyes());
    }
    SHDASSERT(cudaMemcpyAsync(external_data_ptr_, cpu_data_ptr_, Nbtyes(),
                              cudaMemcpyHostToDevice, stream) == cudaSuccess,
              "error cuda memory");
    device_ = device;
  }
}
#endif

int SHDTensor::Nbtyes() const { return Numele() * DataType2Size(dtype_); }

void *SHDTensor::data() {
  if (device_ == Device::CPU) {
    return cpu_data_ptr_;
  } else {
    return external_data_ptr_;
  }
}

const void *SHDTensor::data() const {
  if (device_ == Device::CPU) {
    return cpu_data_ptr_;
  } else {
    return external_data_ptr_;
  }
}

std::vector<int64_t> SHDTensor::Shape() const { return shape_; }

SHDTensor::SHDTensor(const std::string &tensor_name) { name_ = tensor_name; }

SHDTensor::SHDTensor(const char *tensor_name) { name_ = tensor_name; }

SHDTensor::SHDTensor(const SHDTensor &other)
    : name_(other.name_), device_(other.device_), device_id_(other.device_id_) {
  if (device_ == Device::CPU) {
    if (other.cpu_data_ptr_ == nullptr) {
      Free();
    } else {
      ReAlloc(other.Nbtyes(), is_pinned_memory_);
      std::memcpy(cpu_data_ptr_, other.cpu_data_ptr_, other.Nbtyes());
    }
  } else {
    if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
      if (other.external_data_ptr_ == nullptr) {
        Free();
      } else {
        ReAlloc(other.Nbtyes(), is_pinned_memory_);
        SHDASSERT(cudaMemcpyAsync(external_data_ptr_, cpu_data_ptr_, Nbtyes(),
                                  cudaMemcpyDeviceToDevice) == cudaSuccess,
                  "error cuda memory");
      }
#endif
    }
  }
  is_pinned_memory_ = other.is_pinned_memory_;
  shape_ = other.shape_;
  dtype_ = other.dtype_;
}

SHDTensor::SHDTensor(SHDTensor &&other)
    : cpu_data_ptr_{other.cpu_data_ptr_},
      external_data_ptr_(external_data_ptr_),
      shape_(std::move(other.shape_)),
      name_(std::move(other.name_)),
      dtype_(other.dtype_),
      device_(other.device_),
      device_id_(other.device_id_) {
  other.name_ = "";
  other.cpu_data_ptr_ = nullptr;
  other.external_data_ptr_ = nullptr;
}

SHDTensor &SHDTensor::operator=(const SHDTensor &other) {
  name_ = other.name_;
  device_ = other.device_;
  device_id_ = other.device_id_;
  if (device_ == Device::CPU) {
    if (other.cpu_data_ptr_ == nullptr) {
      Free();
    } else {
      ReAlloc(other.Nbtyes(), is_pinned_memory_);
      std::memcpy(cpu_data_ptr_, other.cpu_data_ptr_, other.Nbtyes());
    }
  } else {
    if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
      if (other.external_data_ptr_ == nullptr) {
        Free();
      } else {
        ReAlloc(other.Nbtyes(), is_pinned_memory_);
        SHDASSERT(cudaMemcpyAsync(external_data_ptr_, cpu_data_ptr_, Nbtyes(),
                                  cudaMemcpyDeviceToDevice) == cudaSuccess,
                  "error cuda memory");
      }
#endif
    }
  }
  return *this;
}
SHDTensor &SHDTensor::operator=(SHDTensor &&other) {
  if (&other != this) {
    Free();
    cpu_data_ptr_ = other.cpu_data_ptr_;
    external_data_ptr_ = other.external_data_ptr_;
    shape_ = std::move(other.shape_);
    name_ = std::move(other.name_);
    dtype_ = other.dtype_;
    device_ = other.device_;
    device_id_ = other.device_id_;
    other.name_ = "";
    other.cpu_data_ptr_ = nullptr;
    other.external_data_ptr_ = nullptr;
  }
  return *this;
}

int SHDTensor::Numele() const {
  return std::accumulate(shape_.begin(), shape_.end(), 1,
                         std::multiplies<int>());
}

}  // namespace SHDeploy