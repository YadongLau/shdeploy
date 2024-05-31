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

SHDTensor::~SHDTensor() { Free(); }

void SHDTensor::SetData(const std::vector<int64_t> &tensor_shape,
                        const DataType &data_type, const Device &device) {
  // std::cout << "SetData" << std::endl;
  SetExternalData(tensor_shape, data_type, device, false, -1);
}

void SHDTensor::SetData(const std::vector<int64_t> &tensor_shape,
                        const DataType &data_type, const Device &device,
                        bool pinned_memory, int device_id) {
  // std::cout << "SetData" << std::endl;
  SetExternalData(tensor_shape, data_type, device, pinned_memory, device_id);
  // std::cout << "SetData end" << std::endl;
}

void SHDTensor::Reshape(const std::vector<int64_t> &tensor_shape) {
  host_shape_.assign(tensor_shape.begin(), tensor_shape.end());
  if (device_ == Device::GPU) {
    external_shape_.assign(tensor_shape.begin(), tensor_shape.end());
  }
  ReAlloc(Nbytes(), is_pinned_memory_);
}

void SHDTensor::SetExternalData(const std::vector<int64_t> &new_shape,
                                const DataType &data_type,
                                const Device &new_device, bool pinned_memory,
                                int new_device_id) {
  // std::cout << "tensor name :" << name_ << std::endl;
  dtype_ = data_type;
  device_ = new_device;
  host_shape_.assign(new_shape.begin(), new_shape.end());
  ReAlloc(Nbytes(), pinned_memory);
  is_pinned_memory_ = pinned_memory;
  if (new_device == Device::GPU) {
#ifdef ENABLE_GPU
    // std::cout << "SetExternalData GPU" << std::endl;
    external_shape_.assign(new_shape.begin(), new_shape.end());
    for (int i = 0; i < external_shape_.size(); i++) {
      // std::cout << "external_shape_ [" << i << "]:" << external_shape_[i]
      // << std::endl;
    }
    // std::cout << "Nbytes:" << Nbytes() << std::endl;
    device_id_ = new_device_id;
    ReAlloc(Nbytes(), pinned_memory);
#endif
  }
  // std::cout << name_ << "SetExternalData Finish" << std::endl;
}

void SHDTensor::Free() {
  // Device Memory Free
  if (external_data_ptr_ != nullptr) {
    if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
      DeviceFree()(external_data_ptr_);
#else
      SHDASSERT(false,
                "The DeviceFree didn't compile under "
                "-ENABLE_GPU=ON,"
                "so this is an unexpected problem happend.");
#endif
    }
  }

  // Host Memory Free
  if (host_data_ptr_ != nullptr) {
    if (is_pinned_memory_) {
#ifdef ENABLE_GPU
      DeviceHostFree()(host_data_ptr_);
#else
      SHDASSERT(false,
                "The DeviceHostFree didn't compile under "
                "-ENABLE_GPU=ON,"
                "so this is an unexpected problem happend.");
#endif
    } else {
      HostFree()(host_data_ptr_);
    }
  }
  host_data_ptr_ = nullptr;
  external_data_ptr_ = nullptr;
  host_nbytes_allocated_ = 0;
  external_nbytes_allocated_ = 0;
}

void SHDTensor::ReAlloc(size_t nbytes, bool is_pinned_memory) {
  // Device GPU memory Allocate
  if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
    // std::cout << "external_nbytes_allocated_ : " <<
    // external_nbytes_allocated_
    //           << ";nbytes:" << nbytes << std::endl;
    if (nbytes > external_nbytes_allocated_) {
      if (external_data_ptr_ != nullptr) {
        DeviceFree()(external_data_ptr_);
      }
      // std::cout << "DeviceAllocator : " << name_ << ":" << nbytes <<
      // std::endl;
      DeviceAllocator()(&external_data_ptr_, nbytes);
      external_nbytes_allocated_ = nbytes;
    }
#else
    SHDASSERT(false,
              "The allocator didn't compile under "
              "-ENABLE_GPU=ON,"
              "so this is an unexpected problem happend.");
#endif
  }
  // std::cout << "cpu_nbytes_allocated_ : " << host_nbytes_allocated_
  //           << ";nbytes:" << nbytes << std::endl;
  // Device cpu memory Allocate

  if (is_pinned_memory) {
#ifdef ENABLE_GPU
    if (is_pinned_memory_) {
      if (nbytes > host_nbytes_allocated_) {
        if (host_data_ptr_ != nullptr) {
          DeviceHostFree()(host_data_ptr_);
        }
        // std::cout << "DeviceHostAllocator : " << nbytes << std::endl;
        DeviceHostAllocator()(&host_data_ptr_, nbytes);
      }

    } else {
      if (host_data_ptr_ != nullptr) {
        HostFree()(host_data_ptr_);
      }
      // std::cout << "DeviceHostAllocator : " << nbytes << std::endl;
      DeviceHostAllocator()(&host_data_ptr_, nbytes);
    }
    host_nbytes_allocated_ = nbytes;

  }
#else
    SHDASSERT(false,
              "The allocator didn't compile under "
              "-DWITH_GPU=ON,"
              "so this is an unexpected problem happend.");
#endif
  else {
    if (nbytes > host_nbytes_allocated_) {
      host_data_ptr_ = realloc(host_data_ptr_, nbytes);
      host_nbytes_allocated_ = nbytes;
    }
  }
  is_pinned_memory_ = is_pinned_memory;
}

#ifdef ENABLE_GPU

void SHDTensor::To(const Device &device, cudaStream_t stream, int device_id) {
  // std::cout << "TO" << std::endl;
  int nbytes = Nbytes();
  // std::cout << "nbytes :" << nbytes << std::endl;

  if (nbytes == 0) {
    return;
  }
  device_ = device;
  ReAlloc(nbytes, is_pinned_memory_);

  if (device == Device::GPU) {
    // std::cout << "copy from cpu to gpu" << std::endl;
    SHDASSERT(cudaMemcpyAsync(external_data_ptr_, host_data_ptr_, nbytes,
                              cudaMemcpyHostToDevice, stream) == cudaSuccess,
              "error cuda memory");
  } else {
    // std::cout << "copy from gpu to cpu" << std::endl;

    SHDASSERT(cudaMemcpyAsync(host_data_ptr_, external_data_ptr_, nbytes,
                              cudaMemcpyDeviceToHost, stream) == cudaSuccess,
              "error cuda memory");
  }
}

#endif

int SHDTensor::Nbytes() const { return Numele() * DataType2Size(dtype_); }
void *SHDTensor::HostData() { return host_data_ptr_; }

const void *SHDTensor::HostData() const { return host_data_ptr_; }

void *SHDTensor::ExternData() { return external_data_ptr_; }

const void *SHDTensor::ExternData() const { return external_data_ptr_; }

std::vector<int64_t> SHDTensor::Shape() const {
  if (device_ == Device::CPU) {
    return host_shape_;
  } else {
    return external_shape_;
  }
}

void SHDTensor::SetName(const std::string &name) { name_ = name; }

std::string SHDTensor::GetName() const { return name_; }

SHDTensor::SHDTensor(const std::string &tensor_name) { name_ = tensor_name; }

SHDTensor::SHDTensor(const char *tensor_name) { name_ = tensor_name; }

SHDTensor::SHDTensor(SHDTensor &&other)
    : host_data_ptr_{other.host_data_ptr_},
      external_data_ptr_(other.external_data_ptr_),
      host_shape_(std::move(other.host_shape_)),
      external_shape_(std::move(other.external_shape_)),
      is_pinned_memory_(other.is_pinned_memory_),
      host_nbytes_allocated_(other.host_nbytes_allocated_),
      external_nbytes_allocated_(other.external_nbytes_allocated_),
      name_(std::move(other.name_)),
      dtype_(other.dtype_),
      device_(other.device_),
      device_id_(other.device_id_) {
  // std::cout << "move construct" << std::endl;
  other.name_ = "";
  other.host_data_ptr_ = nullptr;
  other.external_data_ptr_ = nullptr;
}
SHDTensor &SHDTensor::operator=(SHDTensor &&other) {
  // std::cout << "move =" << std::endl;

  if (&other != this) {
    Free();
    host_data_ptr_ = other.host_data_ptr_;
    external_data_ptr_ = other.external_data_ptr_;
    host_nbytes_allocated_ = other.host_nbytes_allocated_;
    external_nbytes_allocated_ = other.external_nbytes_allocated_;
    host_shape_ = std::move(other.host_shape_);
    external_shape_ = std::move(other.external_shape_);
    name_ = std::move(other.name_);
    dtype_ = other.dtype_;
    device_ = other.device_;
    device_id_ = other.device_id_;
    is_pinned_memory_ = is_pinned_memory_;
    other.name_ = "";
    other.host_data_ptr_ = nullptr;
    other.external_data_ptr_ = nullptr;
  }
  return *this;
}
SHDTensor::SHDTensor(const SHDTensor &other)
    : name_(other.name_), device_(other.device_), device_id_(other.device_id_) {
  // std::cout << "deep copy" << std::endl;
  if (device_ == Device::CPU) {
    if (other.host_data_ptr_ == nullptr) {
      Free();
    } else {
      ReAlloc(other.Nbytes(), is_pinned_memory_);
      std::memcpy(host_data_ptr_, other.host_data_ptr_, other.Nbytes());
    }
  } else {
    if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
      if (other.external_data_ptr_ == nullptr) {
        Free();
      } else {
        ReAlloc(other.Nbytes(), is_pinned_memory_);
        SHDASSERT(
            cudaMemcpyAsync(external_data_ptr_, other.external_data_ptr_,
                            Nbytes(), cudaMemcpyDeviceToDevice) == cudaSuccess,
            "error cuda memory");
        std::memcpy(host_data_ptr_, other.host_data_ptr_, other.Nbytes());
      }
#endif
    }
  }
  host_nbytes_allocated_ = other.host_nbytes_allocated_;
  external_nbytes_allocated_ = other.external_nbytes_allocated_;
  is_pinned_memory_ = other.is_pinned_memory_;
  host_shape_ = other.host_shape_;
  external_shape_ = other.external_shape_;
  dtype_ = other.dtype_;
}
SHDTensor &SHDTensor::operator=(const SHDTensor &other) {
  // std::cout << "deep =" << std::endl;

  name_ = other.name_;
  device_ = other.device_;
  device_id_ = other.device_id_;
  if (device_ == Device::CPU) {
    if (other.host_data_ptr_ == nullptr) {
      Free();
    } else {
      ReAlloc(other.Nbytes(), is_pinned_memory_);
      std::memcpy(host_data_ptr_, other.host_data_ptr_, other.Nbytes());
    }
  } else {
    if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
      if (other.external_data_ptr_ == nullptr) {
        Free();
      } else {
        ReAlloc(other.Nbytes(), is_pinned_memory_);
        SHDASSERT(
            cudaMemcpyAsync(external_data_ptr_, other.external_data_ptr_,
                            Nbytes(), cudaMemcpyDeviceToDevice) == cudaSuccess,
            "error cuda memory");
        std::memcpy(host_data_ptr_, other.host_data_ptr_, other.Nbytes());
      }
#endif
    }
  }
  host_nbytes_allocated_ = other.host_nbytes_allocated_;
  external_nbytes_allocated_ = other.external_nbytes_allocated_;
  is_pinned_memory_ = other.is_pinned_memory_;
  host_shape_ = other.host_shape_;
  external_shape_ = other.external_shape_;
  dtype_ = other.dtype_;
  return *this;
}

int SHDTensor::Numele() const {
  if (device_ == Device::CPU) {
    return std::accumulate(host_shape_.begin(), host_shape_.end(), 1,
                           std::multiplies<int>());
  } else {
    return std::accumulate(external_shape_.begin(), external_shape_.end(), 1,
                           std::multiplies<int>());
  }
}

}  // namespace SHDeploy