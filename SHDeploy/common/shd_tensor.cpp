#include "shd_tensor.h"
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
      SDPASSERT(false, "Unexpected data type: %s", Str(DataType::FP16).c_str());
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
      SDPASSERT(false, "Unexpected data type: %s", Str(dt).c_str());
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
    SDPASSERT(false, "Unexpected data type: %s", Str(dt).c_str());
    // return sizeof(float16_t);
  } else if (dt == DataType::FP32) {
    return sizeof(float);
  } else if (dt == DataType::FP64) {
    return sizeof(double);
  } else {
    SDPASSERT(false, "Unexpected data type: %s", Str(dt).c_str());
  }
}

void HostAllocator::operator()(void **ptr, size_t size) const {
  *ptr = malloc(size);
  SDPASSERT(*ptr != nullptr, "error : host memory allocated error");
}

void HostFree::operator()(void *ptr) const { free(ptr); }

#ifdef ENABLE_GPU

void DeviceAllocator::operator()(void **ptr, size_t size) const {
  SDPASSERT(cudaMalloc(ptr, size) == cudaSuccess,
            "error : gpu memory allocated");
}

void DeviceHostAllocator::operator()(void **ptr, size_t size) const {
  SDPASSERT(cudaMallocHost(ptr, size) == cudaSuccess,
            "error : cudahost allocate memory ");
}

void DeviceFree::operator()(void *ptr) const { cudaFree(ptr); }

void DeviceHostFree::operator()(void *ptr) const { cudaFreeHost(ptr); }
#endif

void SDPTensor::SetData(const std::vector<int64_t> &tensor_shape,
                        const DataType &data_type, void *data_buffer,
                        const Device &device, int device_id) {
  SetExternalData(tensor_shape, data_type, data_buffer, device, device_id);
}

void SDPTensor::SetExternalData(const std::vector<int64_t> &new_shape,
                                const DataType &data_type, void *data_buffer,
                                const Device &new_device, int new_device_id) {
  cpu_data_ptr = data_buffer;
  dtype_ = data_type;
  shape_.assign(new_shape.begin(), new_shape.end());
  device_ = new_device;
  device_id_ = new_device_id;
}

#ifdef ENABLE_GPU

void SDPTensor::to(const Device &device, bool pinned_memory = true,
                   cudaStream_t stream) {
  SDPASSERT(device_ == Device::GPU, "Only support GPU");
  SDPASSERT(external_data_ptr != nullptr,
            "device memory is null, can't transfer to %s", Str(device).c_str())
  if (cpu_data_ptr == nullptr) {
    if (!is_pinned_memory_ && pinned_memory) {
      DeviceHostAllocator()(&cpu_data_ptr, Nbtyes());
      is_pinned_memory_ = pinned_memory;
    } else {
      HostAllocator()(&cpu_data_ptr, Nbtyes());
    }
  }
  SDPASSERT(cudaMemcpyAsync(cpu_data_ptr, external_data_ptr, Nbtyes(),
                            cudaMemcpyDeviceToHost) == cudaSuccess,
            "error cuda memory");
  device_ = device;
}

void SDPTensor::to(const Device &device, int device_id, cudaStream_t stream) {
  SDPASSERT(device == Device::GPU, "Only support GPU");
  if (device_ != Device::GPU && device == Device::GPU) {
    if (external_data_ptr != nullptr) {
      DeviceAllocator()(&external_data_ptr, Nbtyes());
    }
    SDPASSERT(cudaMemcpyAsync(external_data_ptr, cpu_data_ptr, Nbtyes(),
                              cudaMemcpyHostToDevice, stream) == cudaSuccess,
              "error cuda memory");
    device_ = device;
  }
}
#endif

int SDPTensor::Nbtyes() const { return Numele() * DataType2Size(dtype_); }

void *SDPTensor::data() {
  if (device_ == Device::CPU) {
    return cpu_data_ptr;
  } else {
    return external_data_ptr;
  }
}

const void *SDPTensor::data() const {
  if (device_ == Device::CPU) {
    return cpu_data_ptr;
  } else {
    return external_data_ptr;
  }
}

std::vector<int64_t> SDPTensor::Shape() const { return shape_; }

int SDPTensor::Numele() const {
  return std::accumulate(shape_.begin(), shape_.end(), 1,
                         std::multiplies<int>());
}

}  // namespace SHDeploy