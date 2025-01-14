#include "shd_tensor.h"

namespace SHDeploy {

DataType MatDepthToDataType(int mat_depth) { 
  switch (mat_depth) {
    case CV_8U: return DataType::UINT8;
    case CV_8S: return DataType::INT8;
    case CV_8UC3: return DataType::UINT8C3;
    case CV_8SC3: return DataType::INT8C3;
    case CV_16S: return DataType::INT16;
    case CV_16SC3: return DataType::INT16C3;
    case CV_32S: return DataType::INT32;
    case CV_32SC3: return DataType::INT32C3;
    case CV_32F: return DataType::FP32;
    case CV_32FC3: return DataType::FP32C3;
    case CV_64F: return DataType::FP64;
    case CV_64FC3: return DataType::FP64C3;
    default: SHDASSERT(false, "Unexpected data type: %d", mat_depth);
  }
}

int32_t GetDataTypeSize(DataType dt){
    switch (dt) {
      case DataType::BOOL:  return sizeof(bool);
      case DataType::UINT8: return sizeof(uint8_t);
      case DataType::UINT8C3: return sizeof(uint8_t) * 3;
      case DataType::INT8:  return sizeof(int8_t);
      case DataType::INT8C3: return sizeof(int8_t) * 3;
      case DataType::INT16: return sizeof(int16_t);
      case DataType::INT16C3: return sizeof(int16_t) * 3;
      case DataType::INT32: return sizeof(int32_t);
      case DataType::INT32C3: return sizeof(int32_t) * 3;
      case DataType::INT64: return sizeof(int64_t);
      case DataType::INT64C3: return sizeof(int64_t) * 3;
      case DataType::FP32:  return sizeof(float);
      case DataType::FP32C3: return sizeof(float) * 3;
      case DataType::FP64:  return sizeof(double);
      case DataType::FP64C3: return sizeof(double) * 3;
      case DataType::FP16:  
          SHDASSERT(false, "FP16 not supported");
          return 0;
      default:
          SHDASSERT(false, "Unknown DataType");
          return 0;
  }
}

SHDTensor::SHDTensor() = default;

SHDTensor::~SHDTensor() { Free(); }

void SHDTensor::SetData(const std::vector<int64_t> &tensor_shape,
                        const DataType &data_type, const Device &device) {
  SetExternalData(tensor_shape, data_type, device, false, -1);
}
void SHDTensor::CopyFromMat(const cv::Mat &mat, const Device &device) {
  std::vector<int64_t> shape = {mat.rows, mat.cols, mat.channels()};
  SetExternalData(shape,MatDepthToDataType(mat.depth()), device, false, -1);
  std::memcpy(host_data_ptr_, mat.data, Nbytes());
  layout_ = LayoutType::HWC;
}
#ifdef ENABLE_GPU

void SHDTensor::SetData(const std::vector<int64_t> &tensor_shape,
                        const DataType &data_type, const Device &device,
                        bool pinned_memory, int device_id) {
  SetExternalData(tensor_shape, data_type, device, pinned_memory, device_id);
}

void SHDTensor::CopyFromMat(const cv::Mat &mat, const Device &device,
                            bool pinned_memory, cudaStream_t stream,
                            int device_id) {
  std::vector<int64_t> shape = {mat.rows, mat.cols, mat.channels()};
  SetExternalData(shape, MatDepthToDataType(mat.depth()), device, pinned_memory,
                  device_id);
  layout_ = LayoutType::HWC;
  cv::Mat aligned_mat;
  if (!mat.isContinuous()) {
    aligned_mat = cv::Mat(mat.rows, mat.cols, mat.type());
    mat.copyTo(aligned_mat);
  } else {
    aligned_mat = mat;
  }
#ifdef ENABLE_GPU
  if (device == Device::GPU) {
    SHDeploy::Memcpy<Device::GPU>()(ExternData(), aligned_mat.data, pitch_,  aligned_mat.step,
                      aligned_mat.cols , aligned_mat.rows,
                      aligned_mat.elemSize(), cudaMemcpyHostToDevice, stream);
  }
#endif
}
#endif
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
  dtype_ = data_type;
  device_ = new_device;
  host_shape_.assign(new_shape.begin(), new_shape.end());
  ReAlloc(Nbytes(), pinned_memory);
  is_pinned_memory_ = pinned_memory;
  if (new_device == Device::GPU) {
#ifdef ENABLE_GPU
    external_shape_.assign(new_shape.begin(), new_shape.end());
    device_id_ = new_device_id;
    // according to shape, decide whether to cudaMallocPitch
    if(external_shape_.size() == 3){
      //BCHW
      ReAlloc(Nbytes(), pinned_memory, external_shape_[2], external_shape_[1], external_shape_[0], DtypeSize());
    }else{
      ReAlloc(Nbytes(), pinned_memory);
    }
#endif

  }

}

void SHDTensor::Free() {
  // Device Memory Free
  if (external_data_ptr_ != nullptr) {
    if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
      SHDeploy::Free<Device::GPU>()(external_data_ptr_);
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
      SHDeploy::Free<Device::CPU>()(host_data_ptr_, is_pinned_memory_);
#else
      SHDASSERT(false,
                "The DeviceHostFree didn't compile under "
                "-ENABLE_GPU=ON,"
                "so this is an unexpected problem happend.");
#endif
    } else {
      SHDeploy::Free<Device::CPU>()(host_data_ptr_, is_pinned_memory_);
    }
  }
  host_data_ptr_ = nullptr;
  external_data_ptr_ = nullptr;
  host_nbytes_allocated_ = 0;
  external_nbytes_allocated_ = 0;
}

void SHDTensor::ReAlloc(size_t nbytes, bool is_pinned_memory, size_t channels, size_t width, size_t height, size_t elem_size) {
  if (device_ == Device::GPU) {
#ifdef ENABLE_GPU
    if (nbytes > external_nbytes_allocated_) {
      if (external_data_ptr_ != nullptr) {
        SHDeploy::Free<Device::GPU>()(external_data_ptr_);
      }
      if(channels > 0 && width > 0 && height > 0 && elem_size > 0){
        SHDeploy::Allocator<Device::GPU>()(&external_data_ptr_, channels, width, height, elem_size, pitch_);
      }else{
        SHDeploy::Allocator<Device::GPU>()(&external_data_ptr_, nbytes);
      }
      external_nbytes_allocated_ = nbytes;
    }
#else
    SHDASSERT(false,
              "The allocator didn't compile under "
              "-ENABLE_GPU=ON,"
              "so this is an unexpected problem happend.");
#endif
  }

  if (nbytes > host_nbytes_allocated_) {
    if (host_data_ptr_ != nullptr) {
      SHDeploy::Free<Device::CPU>()(host_data_ptr_, is_pinned_memory_);
    }
    SHDeploy::Allocator<Device::CPU>()(&host_data_ptr_, nbytes, is_pinned_memory);
  }
  host_nbytes_allocated_ = nbytes;
  is_pinned_memory_ = is_pinned_memory;
}

#ifdef ENABLE_GPU

void SHDTensor::To(const Device &device, cudaStream_t stream, int device_id) {
  int nbytes = Nbytes();

  if (nbytes == 0) {
    return;
  }
  device_ = device;
  ReAlloc(nbytes, is_pinned_memory_);

  if (device == Device::GPU) {
    SHDeploy::Memcpy<Device::GPU>()(external_data_ptr_, host_data_ptr_, nbytes, cudaMemcpyHostToDevice, stream);
  } else {
    if(external_shape_.size() > 3){
      if(external_shape_[1] > 1 ||external_shape_[2] > 1||external_shape_[3] > 1 ){
            SHDeploy::Memcpy<Device::GPU>()(host_data_ptr_, external_data_ptr_, external_shape_[2],pitch_, 
                      external_shape_[2] , external_shape_[1],
                      external_shape_[3] * DtypeSize(), cudaMemcpyDeviceToHost, stream);
      }
    }else{
      SHDeploy::Memcpy<Device::GPU>()(host_data_ptr_, external_data_ptr_, nbytes, cudaMemcpyDeviceToHost, stream);
    }
  }
}

#endif

int SHDTensor::Nbytes() const { 
   return Numele() * DtypeSize(); }

DataType SHDTensor::Dtype() const { return dtype_; }

int32_t SHDTensor::DtypeSize() const { 
  return GetDataTypeSize(dtype_);
}

LayoutType SHDTensor::Layout() const { return layout_; }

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
      device_id_(other.device_id_),
      layout_(other.layout_),
      pitch_(other.pitch_) {
  other.name_ = "";
  other.host_data_ptr_ = nullptr;
  other.external_data_ptr_ = nullptr;
}
SHDTensor &SHDTensor::operator=(SHDTensor &&other) {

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
    layout_ = other.layout_;
    pitch_ = other.pitch_;
    other.name_ = "";
    other.host_data_ptr_ = nullptr;
    other.external_data_ptr_ = nullptr;
  }
  return *this;
}
size_t SHDTensor::Pitch() const { return pitch_; }
SHDTensor::SHDTensor(const SHDTensor &other)
    : name_(other.name_), device_(other.device_), device_id_(other.device_id_), layout_(other.layout_), pitch_(other.pitch_) {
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
  layout_ = other.layout_;
  pitch_ = other.pitch_;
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