#ifndef TRT_GENERAL_CLS_H
#define TRT_GENERAL_CLS_H
#include "SHDeploy/trt/trt_backend_impl.h"
#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_Resize.h"

namespace SHDeploy {

class TrtGeneralCls : public TrtBackendImpl {
 public:
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(ClsPredictorOutput& res);

 private:
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationResize op_;
  SHDTensor input_tensor_mat_;
  TrtClsYamlParser config_;
};

}  // namespace SHDeploy
#endif