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

// void SHDTensor::SetData(const std::vector<size_t> &tensor_shape,
//                         const DataType &data_type, const LayoutType &layout, const Device &device) {
//   layout_ = layout;
//   SetExternalData(tensor_shape, data_type, device);
// }

// void SHDTensor::CopyFromMat(const cv::Mat &mat, const Device &device) {
//   std::vector<size_t> shape = {1, static_cast<size_t>(mat.rows), static_cast<size_t>(mat.cols), static_cast<size_t>(mat.channels())};
//   layout_ = LayoutType::BHWC;
//   SetExternalData(shape,MatDepthToDataType(mat.depth()), device);
//   SHDeploy::Memcpy<Device::CPU>()(host_data_ptr_, mat.data, Nbytes());
// }

// #ifdef ENABLE_GPU

void SHDTensor::SetData(const std::vector<size_t> &tensor_shape,
                        const DataType &data_type, const LayoutType &layout, const Device &device,
                        bool pinned_memory, int device_id) {
  layout_ = layout;
  SetExternalData(tensor_shape, data_type, device, pinned_memory, device_id);
}

void SHDTensor::CopyFromMat(const cv::Mat &mat, const Device &device,
                            bool pinned_memory, cudaStream_t stream,
                            int device_id) {
  std::vector<size_t> shape = {1, static_cast<size_t>(mat.rows), static_cast<size_t>(mat.cols), static_cast<size_t>(mat.channels())};
  layout_ = LayoutType::BHWC;
  SetExternalData(shape, MatDepthToDataType(mat.depth()), device, pinned_memory,
                  device_id);
  cv::Mat aligned_mat;
  if (!mat.isContinuous()) {
    aligned_mat = cv::Mat(mat.rows, mat.cols, mat.type());
    mat.copyTo(aligned_mat);
  } else {
    aligned_mat = mat;
  }
  SHDeploy::Memcpy<Device::CPU>()(host_data_ptr_, aligned_mat.data, Nbytes());
#ifdef ENABLE_GPU
  if (device == Device::CUDA) {
    SHDeploy::Memcpy<Device::CUDA>()(ExternData(), host_data_ptr_, Nbytes(), cudaMemcpyHostToDevice, stream);
  }
#endif
}
// #endif
void SHDTensor::Reshape(const std::vector<size_t> &tensor_shape) {
  host_shape_.assign(tensor_shape.begin(), tensor_shape.end());
  if (device_ == Device::CUDA) {
    external_shape_.assign(tensor_shape.begin(), tensor_shape.end());
  }
  if(Is2DData()){
      //BCHW
      ReAlloc(Nbytes(), is_pinned_memory_,Channels(), Width(), Height(), DtypeSize());
    }else{
      ReAlloc(Nbytes(), is_pinned_memory_);
    }
}

void SHDTensor::SetExternalData(const std::vector<size_t> &new_shape,
                                const DataType &data_type,
                                const Device &new_device, bool pinned_memory,
                                int new_device_id) {
  dtype_ = data_type;
  device_ = new_device;
  is_pinned_memory_ = pinned_memory;
  host_shape_.assign(new_shape.begin(), new_shape.end());
  
  if(new_device == Device::CPU){
    ReAlloc(Nbytes(), pinned_memory);
  }
  else if (new_device == Device::CUDA) {
#ifdef ENABLE_GPU
    external_shape_.assign(new_shape.begin(), new_shape.end());
    device_id_ = new_device_id;
    //TODO:
    // according to shape, decide whether to cudaMallocPitch
    // if(Is2DData()){
    //   //BCHW
    //   ReAlloc(Nbytes(), pinned_memory,Channels(), Width(), Height(), DtypeSize());
    // }else{
    //   ReAlloc(Nbytes(), pinned_memory);
    // }
    ReAlloc(Nbytes(), pinned_memory);
#endif

  }

}

void SHDTensor::Free() {
  // Device Memory Free
  if (external_data_ptr_ != nullptr) {
    if (device_ == Device::CUDA) {
#ifdef ENABLE_GPU
      SHDeploy::Free<Device::CUDA>()(external_data_ptr_);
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

// CUDA : allocate CPU -> allocate GPU
// CPU : allocate CPU
void SHDTensor::ReAlloc(size_t nbytes, bool is_pinned_memory, size_t channels, size_t width, size_t height, size_t elem_size) {
  // std::cout << "ReAlloc: " << nbytes << ", is_pinned_memory: " << is_pinned_memory << ", channels: " << channels << ", width: " << width << ", height: " << height << ", elem_size: " << elem_size << std::endl;
  
  if (device_ == Device::CUDA) {
#ifdef ENABLE_GPU
    if (nbytes > external_nbytes_allocated_) {
      if (external_data_ptr_ != nullptr) {
        SHDeploy::Free<Device::CUDA>()(external_data_ptr_);
      }
      std::cout << "ReAlloc GPU: " << nbytes << std::endl;
      SHDeploy::Allocator<Device::CUDA>()(&external_data_ptr_, nbytes);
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
    std::cout << "ReAlloc CPU: " << nbytes << std::endl;
    SHDeploy::Allocator<Device::CPU>()(&host_data_ptr_, nbytes, is_pinned_memory);
    host_nbytes_allocated_ = nbytes;
    is_pinned_memory_ = is_pinned_memory;
  }
}



// void SHDTensor::ReAlloc(size_t nbytes, bool is_pinned_memory, size_t channels, size_t width, size_t height, size_t elem_size) {
//   // std::cout << "ReAlloc: " << nbytes << ", is_pinned_memory: " << is_pinned_memory << ", channels: " << channels << ", width: " << width << ", height: " << height << ", elem_size: " << elem_size << std::endl;

//   if (device_ == Device::CUDA) {
// #ifdef ENABLE_GPU
//     if (nbytes > external_nbytes_allocated_) {
//       if (external_data_ptr_ != nullptr) {
//         SHDeploy::Free<Device::CUDA>()(external_data_ptr_);
//       }
//       //TODO:
//       // according to shape, decide whether to cudaMallocPitch
//       // if(Is2DData()){
//       //   SHDeploy::Allocator<Device::CUDA>()(&external_data_ptr_, Channels(), Width(), Height(), elem_size, d_pitch_);
//       // }else{
//       //   SHDeploy::Allocator<Device::CUDA>()(&external_data_ptr_, nbytes);
//       // }
//       std::cout << "ReAlloc: " << nbytes << std::endl;
//       SHDeploy::Allocator<Device::CUDA>()(&external_data_ptr_, nbytes);
//       external_nbytes_allocated_ = nbytes;
//     }
// #else
//     SHDASSERT(false,
//               "The allocator didn't compile under "
//               "-ENABLE_GPU=ON,"
//               "so this is an unexpected problem happend.");
// #endif
//   }
//   else if (device_ == Device::CPU) {
//     if (nbytes > host_nbytes_allocated_) {
//       if (host_data_ptr_ != nullptr) {
//         SHDeploy::Free<Device::CPU>()(host_data_ptr_, is_pinned_memory_);
//     }
//     SHDeploy::Allocator<Device::CPU>()(&host_data_ptr_, nbytes, is_pinned_memory);
//     host_nbytes_allocated_ = nbytes;
//     is_pinned_memory_ = is_pinned_memory;
//   }
// }
// }

bool SHDTensor::Is2DData() const {
    bool host_2d = (host_shape_.size() == 3 || 
           (host_shape_.size() == 4 && host_shape_[0] == 1));
    bool external_2d = (external_shape_.size() == 3 || 
           (external_shape_.size() == 4 && external_shape_[0] == 1));
    return host_2d || external_2d;
  }

#ifdef ENABLE_GPU

void SHDTensor::To(const Device &device, cudaStream_t stream, int device_id) {
  int nbytes = Nbytes();
  if (nbytes == 0) {
    return;
  }
  Device src_device = device_;
  Device dst_device = device;
  if(src_device == Device::CUDA){
    if(dst_device == Device::CPU){
      // std::cout << "CUDA To CPU" << std::endl;
      host_shape_.assign(external_shape_.begin(), external_shape_.end());
      ReAlloc(nbytes, is_pinned_memory_);
      SHDeploy::Memcpy<Device::CUDA>()(host_data_ptr_, external_data_ptr_, nbytes, cudaMemcpyDeviceToHost, stream);
    }
  }
  if(dst_device == Device::CUDA){
    external_shape_.assign(host_shape_.begin(), host_shape_.end());
    ReAlloc(nbytes, is_pinned_memory_);
    SHDeploy::Memcpy<Device::CUDA>()(external_data_ptr_, host_data_ptr_, nbytes, cudaMemcpyHostToDevice, stream);
  }
  // if(dst_device == Device::CPU){
  //   host_shape_.assign(external_shape_.begin(), external_shape_.end());
  //   //TODO:   
  //   // according to shape, decide whether to cudaMallocPitch
  //   // if(Is2DData()){
  //   //   ReAlloc(nbytes, is_pinned_memory_, Channels(), Width(), Height(), DtypeSize());
  //   //   SHDeploy::Memcpy<Device::CUDA>()(host_data_ptr_, external_data_ptr_, HPitch(),DPitch(), 
  //   //               Width() ,Height(),
  //   //               DtypeSize() * Channels(), cudaMemcpyDeviceToHost, stream);
  //   // }else{
  //   //   ReAlloc(nbytes, is_pinned_memory_);
  //   //   SHDeploy::Memcpy<Device::CUDA>()(host_data_ptr_, external_data_ptr_, nbytes, cudaMemcpyDeviceToHost, stream);
  //   // }
  //   ReAlloc(nbytes, is_pinned_memory_);
  //   SHDeploy::Memcpy<Device::CUDA>()(host_data_ptr_, external_data_ptr_, nbytes, cudaMemcpyDeviceToHost, stream);
  // }
  // else if (dst_device == Device::CUDA) {
  //   external_shape_.assign(host_shape_.begin(), host_shape_.end());
  //   // if(Is2DData()){
  //   //   ReAlloc(nbytes, is_pinned_memory_, Channels(), Width(), Height(), DtypeSize());
  //   //   SHDeploy::Memcpy<Device::CUDA>()(external_data_ptr_, host_data_ptr_,DPitch(), HPitch(), 
  //   //               Width() ,Height(),
  //   //               DtypeSize() * Channels(), cudaMemcpyHostToDevice, stream);
  //   // }else{
  //   //  ReAlloc(nbytes, is_pinned_memory_);
  //   // SHDeploy::Memcpy<Device::CUDA>()(external_data_ptr_, host_data_ptr_, nbytes, cudaMemcpyHostToDevice, stream);
  //   //}
  //   ReAlloc(nbytes, is_pinned_memory_);
  //   SHDeploy::Memcpy<Device::CUDA>()(external_data_ptr_, host_data_ptr_, nbytes, cudaMemcpyHostToDevice, stream);
  // } 
}

#endif

Device SHDTensor::GetDevice() const { return device_; }

std::vector<size_t> SHDTensor::Shape() const {
  if (device_ == Device::CPU) {
    return host_shape_;
  } else {
    return external_shape_;
  }
}

size_t SHDTensor::Height() const {
    if(Is2DData()){
        auto layout = GetLayout();
        if(layout == LayoutType::BCHW){
            return Shape()[2];
        }else if(layout == LayoutType::BHWC){
            return Shape()[1];
        }
    }
    return 0;
}

size_t SHDTensor::Width() const {
    if(Is2DData()){
        auto layout = GetLayout();
        if(layout == LayoutType::BCHW){
            return Shape()[3];
        }else if(layout == LayoutType::BHWC){
            return Shape()[2];
        }
    }
    return 0;
}

size_t SHDTensor::Channels() const {
    if(Is2DData()){
        auto layout = GetLayout();
        if(layout == LayoutType::BCHW){
            return Shape()[1];
        }else if(layout == LayoutType::BHWC){
            return Shape()[3];
        }
    }
    return 0;
}

size_t SHDTensor::Batch() const {
    if(Is2DData()){
        auto layout = GetLayout();
        if(layout == LayoutType::BCHW){
            return Shape()[0];
        }else if(layout == LayoutType::BHWC){
            return Shape()[0];
        }
    }
    return 0;
}

size_t SHDTensor::Numele() const {
  size_t numele = 1;
  for(auto shape_item : Shape()){
    numele *= shape_item;
  }
  return numele;
}

size_t SHDTensor::Nbytes() const { 
   return Numele() * DtypeSize(); 
   }

DataType SHDTensor::Dtype() const { return dtype_; }

size_t SHDTensor::DtypeSize() const { 
  return GetDataTypeSize(dtype_);
}

LayoutType SHDTensor::GetLayout() const { return layout_; }

void SHDTensor::SetLayout(LayoutType layout) { 
  LayoutType old_layout = layout_;
  LayoutType new_layout = layout;
  layout_ = layout;
  if(old_layout != new_layout){
    if(old_layout == LayoutType::BCHW && new_layout == LayoutType::BHWC){
     std::vector<size_t> new_shape = {Shape()[0], Shape()[2], Shape()[3], Shape()[1]};
     Reshape(new_shape);
    }else if(old_layout == LayoutType::BHWC && new_layout == LayoutType::BCHW){
      std::vector<size_t> new_shape = {Shape()[0], Shape()[3], Shape()[1], Shape()[2]};
      Reshape(new_shape);
    }
  }
}

void *SHDTensor::HostData() { return host_data_ptr_; }

const void *SHDTensor::HostData() const { return host_data_ptr_; }

void *SHDTensor::ExternData() { return external_data_ptr_; }

const void *SHDTensor::ExternData() const { return external_data_ptr_; }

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
      d_pitch_(other.d_pitch_),
      h_pitch_(other.h_pitch_) {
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
    d_pitch_ = other.d_pitch_;
    h_pitch_ = other.h_pitch_;
    other.name_ = "";
    other.host_data_ptr_ = nullptr;
    other.external_data_ptr_ = nullptr;
  }
  return *this;
}
size_t SHDTensor::DPitch() const { 
  return d_pitch_;
}
size_t SHDTensor::HPitch() {
  if (h_pitch_ == 0 ){
    h_pitch_ = Width() * DtypeSize() * Channels();
  }
  return h_pitch_;
}
SHDTensor::SHDTensor(const SHDTensor &other)
    : name_(other.name_), device_(other.device_), device_id_(other.device_id_), layout_(other.layout_), d_pitch_(other.d_pitch_), h_pitch_(other.h_pitch_) {
  if (device_ == Device::CPU) {
    if (other.host_data_ptr_ == nullptr) {
      Free();
    } else {
      ReAlloc(other.Nbytes(), is_pinned_memory_);
      std::memcpy(host_data_ptr_, other.host_data_ptr_, other.Nbytes());
    }
  } else {
    if (device_ == Device::CUDA) {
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
    if (device_ == Device::CUDA) {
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
  d_pitch_ = other.d_pitch_;
  h_pitch_ = other.h_pitch_;
  return *this;
}




}  // namespace SHDeploy