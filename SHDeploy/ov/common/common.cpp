#include "common.h"
namespace SHDeploy {
DataType OVType2DataType(const ov::element::Type& dtype) {
  if (dtype == ov::element::f32) {
    return DataType::FP32;
  } else if (dtype == ov::element::f16) {
    return DataType::FP16;
  } else if (dtype == ov::element::f64) {
    return DataType::FP64;
  } else if (dtype == ov::element::u8) {
    return DataType::UINT8;
  } else if (dtype == ov::element::i8) {
    return DataType::INT8;
  } else if (dtype == ov::element::i32) {
    return DataType::INT32;
  } else if (dtype == ov::element::i64) {
    return DataType::INT64;
  } else if (dtype == ov::element::boolean) {
    return DataType::BOOL;
  } else {
    SHDASSERT(
        false,
        "%s check the data type! support type : f32,f16,i8,i32,i64,boolean",
        dtype.get_type_name());
  }
  return DataType::FP32;
}

OVTensor::OVTensor(const std::string& name, const ov::PartialShape& shape,
                   const ov::element::Type& dtype) {
  shape_.resize(shape.size());
  partial_shape_ = shape;
  dtype_ = dtype;
  for (int i = 0; i < shape.size(); i++) {
    auto dim = shape[i];
    shape_[i] = dim.get_length();
  }
  tensor_.SetName(name);
  tensor_.SetData(shape_, OVType2DataType(dtype), LayoutType::BCHW , Device::CPU);
}

void OVTensor::Reshape(const std::vector<size_t>& shape) {
  tensor_.Reshape(shape);
}

void* OVTensor::HostData() { return tensor_.HostData(); }

int OVTensor::GetEleNum() { return tensor_.Numele(); }

int OVTensor::GetNbytes() { return tensor_.Nbytes(); }

ov::element::Type OVTensor::GetDtype() { return dtype_; }

std::string OVTensor::GetName() { return tensor_.GetName(); }

std::vector<size_t> OVTensor::GetShape() { return shape_; }

ov::PartialShape OVTensor::GetGetPartialShape() { return partial_shape_; }

std::string OVTensor::String() {
  std::string str = "\n";
  str += "name: " + tensor_.GetName() + "\n";
  str += "shape: \n";
  for (int i = 0; i < partial_shape_.size(); i++) {
    str += std::to_string(partial_shape_[i].get_length()) + " ";
  }
  str += "dtype: " + dtype_.get_type_name();
  return str;
}

OVTensor::OVTensor(OVTensor&& other)
    : tensor_(std::move(other.tensor_)),
      partial_shape_(other.partial_shape_),
      dtype_(other.dtype_),
      shape_(other.shape_) {}

OVTensor& OVTensor::operator=(OVTensor&& other) {
  if (&other != this) {
    tensor_ = std::move(other.tensor_);
    partial_shape_ = other.partial_shape_;
    dtype_ = other.dtype_;
    shape_ = other.shape_;
  }
  return *this;
}

}  // namespace SHDeploy