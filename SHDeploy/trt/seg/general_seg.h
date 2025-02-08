#ifndef TRT_GENERAL_SEG_H
#define TRT_GENERAL_SEG_H
#include "SHDeploy/trt/trt_backend_impl.h"
#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_Resize.h"
namespace SHDeploy {

class TrtGeneralSeg : public TrtBackendImpl {
 public:
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(SegPredictorOutput& res);

 private:
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationResize op_;
  SHDTensor input_tensor_mat_;
  TrtSegYamlParser config_;
  std::vector<std::pair<int, int>> input_shape_list_;
  float threshold_ = 0.5f;
};

}  // namespace SHDeploy
#endif