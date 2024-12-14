#ifndef OV_COMMON_H
#define OV_COMMON_H
#include <openvino/openvino.hpp>

#include "SHDeploy/common/common.h"
#include "SHDeploy/common/config.h"
#include "SHDeploy/common/error_handle.h"
#include "SHDeploy/common/log.h"
#include "SHDeploy/common/shd_tensor.h"
namespace SHDeploy {

DataType OVType2DataType(const ov::element::Type& dtype);
enum class OVQuantType {
  FP32 = 0,
  FP16 = 1,
  INT8 = 2,
};

class OVTensor {
 public:
  OVTensor() {};
  OVTensor(const std::string& name, const ov::PartialShape& shape,
           const ov::element::Type& dtype);
  void Reshape(const std::vector<int64_t>& shape);
  void* HostData();
  int GetEleNum();
  int GetNbytes();
  ov::element::Type GetDtype();
  std::string GetName();
  std::vector<int64_t> GetShape();
  ov::PartialShape GetGetPartialShape();
  std::string String();
  ~OVTensor() {};
  OVTensor(OVTensor&& other);
  OVTensor& OVTensor::operator=(OVTensor&& other);

 private:
  SHDTensor tensor_;
  std::vector<int64_t> shape_;
  ov::PartialShape partial_shape_;
  ov::element::Type dtype_;
};
}  // namespace SHDeploy

#endif
