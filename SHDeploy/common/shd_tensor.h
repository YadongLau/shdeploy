#ifndef SHD_TENSOR_H
#define SHD_TENSOR_H
#include <iostream>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>
#include "log.h"
#include "common.h"
#include "memory/memory.h"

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

template <DataType dt>
struct DataTypeTraits{};
// 特化各种数据类型
template<> struct DataTypeTraits<DataType::BOOL>   { using type = bool; };
template<> struct DataTypeTraits<DataType::UINT8>  { using type = uint8_t; };
template<> struct DataTypeTraits<DataType::UINT8C3>{ using type = uint8_t; };
template<> struct DataTypeTraits<DataType::INT8>   { using type = int8_t; };
template<> struct DataTypeTraits<DataType::INT8C3> { using type = int8_t; };
template<> struct DataTypeTraits<DataType::INT16>  { using type = int16_t; };
template<> struct DataTypeTraits<DataType::INT16C3>{ using type = int16_t; };
template<> struct DataTypeTraits<DataType::INT32>  { using type = int32_t; };
template<> struct DataTypeTraits<DataType::INT32C3>{ using type = int32_t; };
template<> struct DataTypeTraits<DataType::INT64>  { using type = int64_t; };
template<> struct DataTypeTraits<DataType::INT64C3>{ using type = int64_t; };
template<> struct DataTypeTraits<DataType::FP32>   { using type = float; };
template<> struct DataTypeTraits<DataType::FP32C3> { using type = float; };
template<> struct DataTypeTraits<DataType::FP64>   { using type = double; };
template<> struct DataTypeTraits<DataType::FP64C3> { using type = double; };




// CHW, HWC
enum class LayoutType { BCHW, BHWC };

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
    std::is_same_v<T, LayoutType>,
    std::string
> Str(const T& enum_val) {
    return EnumString<T>::ToString(enum_val);
}

DataType MatDepthToDataType(int mat_depth);

int32_t GetDataTypeSize(DataType dt);



class SHDTensor {
 public:
  SHDTensor();
  ~SHDTensor();
  // void SetData(const std::vector<size_t> &tensor_shape,
  //              const DataType &data_type, const LayoutType &layout, const Device &device = Device::CPU);
  // void CopyFromMat(const cv::Mat &mat, const Device &device = Device::CPU);
  void Reshape(const std::vector<size_t> &tensor_shape);
// #ifdef ENABLE_GPU
  void SetData(const std::vector<size_t> &tensor_shape,
               const DataType &data_type, const LayoutType &layout, const Device &device,
               bool pinned_memory = true, int device_id = -1);
  void CopyFromMat(const cv::Mat &mat, const Device &device,
                      bool pinned_memory = true,cudaStream_t stream = nullptr, int device_id = -1);
  void To(const Device &device, cudaStream_t stream = nullptr,
          int device_id = -1);
// #endif
  Device GetDevice() const;
  std::vector<size_t> Shape() const;
  size_t Height() const;
  size_t Width() const;
  size_t Channels() const;
  size_t Batch() const;
  size_t Numele() const;
  size_t Nbytes() const;
  DataType Dtype() const;
  size_t DtypeSize() const;
  LayoutType GetLayout() const;
  void SetLayout(LayoutType layout);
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