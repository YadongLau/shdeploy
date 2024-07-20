#include "common.h"

namespace SHDeploy {
DataType TrtType2DataType(const nvinfer1::DataType& dtype) {
  if (dtype == nvinfer1::DataType::kFLOAT) {
    return DataType::FP32;
  } else if (dtype == nvinfer1::DataType::kHALF) {
    return DataType::FP16;
  } else if (dtype == nvinfer1::DataType::kINT8) {
    return DataType::INT8;
  } else if (dtype == nvinfer1::DataType::kINT32) {
    return DataType::INT32;
  }
  return DataType::BOOL;
}
TrtTensor::TrtTensor(const std::string& name, const nvinfer1::Dims& dim,
                     const nvinfer1::DataType& dtype) {
  std::vector<int64_t> tensor_shape(dim.d, dim.d + dim.nbDims);
  dims_ = dim;
  dtype_ = dtype;
  tensor_.SetName(name);
  tensor_.SetData(tensor_shape, TrtType2DataType(dtype), Device::GPU, true, -1);
}
void TrtTensor::Reshape(const std::vector<int64_t>& shape) {
  tensor_.Reshape(shape);
}
void TrtTensor::To(const Device& device, cudaStream_t stream) {
  tensor_.To(device, stream);
}
void* TrtTensor::HostData() { return tensor_.HostData(); }

void* TrtTensor::DeviceData() { return tensor_.ExternData(); }

int TrtTensor::GetEleNum() { return tensor_.Numele(); }

int TrtTensor::GetNbytes() { return tensor_.Nbytes(); }

int TrtTensor::GetMinBatchSize() { return min_batch_size_; }

int TrtTensor::GetOptBatchSize() { return opt_batch_size_; }

int TrtTensor::GetMaxBatchSize() { return max_batch_size_; }

std::string TrtTensor::GetName() { return tensor_.GetName(); }

nvinfer1::Dims TrtTensor::GetDims() { return dims_; }

std::string TrtTensor::String() {
  std::string str = "";
  str += "name: " + tensor_.GetName() + "\n";
  str += "dim: \n";
  for (int i = 0; i < dims_.nbDims; i++) {
    str += std::to_string(dims_.d[i]) + " ";
  }
  str += "\n";
  str += "min_batch_size :" + std::to_string(min_batch_size_) + "\n";
  str += "opt_batch_size :" + std::to_string(opt_batch_size_) + "\n";
  str += "max_batch_size :" + std::to_string(max_batch_size_) + "\n";

  return str;
}

TrtTensor::TrtTensor(TrtTensor&& other)
    : tensor_(std::move(other.tensor_)),
      dims_(other.dims_),
      dtype_(other.dtype_),
      min_batch_size_(other.min_batch_size_),
      opt_batch_size_(other.opt_batch_size_),
      max_batch_size_(other.max_batch_size_) {}

TrtTensor& TrtTensor::operator=(TrtTensor&& other) {
  if (&other != this) {
    tensor_ = std::move(other.tensor_);
    dims_ = other.dims_;
    dtype_ = other.dtype_;
    min_batch_size_ = other.min_batch_size_;
    opt_batch_size_ = other.opt_batch_size_;
    max_batch_size_ = other.max_batch_size_;
  }
  return *this;
}

std::string PredictorParam::String() {
  std::string str = "";
  str += "model_name: " + model_name + "\n";
  str += "model_path: \n";
  for (auto& path : model_path) {
    str += "\t" + path + "\n";
  }
  str += "config_path: \n";
  for (auto& path : config_path) {
    str += "\t" + path + "\n";
  }
  str += "hw_device: " + Str(hw_device) + "\n";
  return str;
}

}  // namespace SHDeploy
