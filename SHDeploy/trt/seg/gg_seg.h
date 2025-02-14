#ifndef TRT_GG_SEG_H
#define TRT_GG_SEG_H
#include "SHDeploy/trt/trt_backend_impl.h"
#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_LetterBox.h"

namespace SHDeploy {

class TrtGGSeg : public TrtBackendImpl {
 public:
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(SegPredictorOutput& res);

 private:
  struct ScalinRatio {
    int top;
    int bottom;
    int left;
    int right;
    double ratio;
  } get_ratio = {0};
  SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationLetterBox op_;
  SHDTensor input_tensor_mat_;
  ScalinRatio BorderBox(const cv::Mat& image, cv::Mat& out_image,
                        const cv::Size& new_shape = cv::Size(640, 640),
                        const cv::Scalar& color = cv::Scalar(114, 114, 114));
  bool UnBorderBox(const cv::Mat& mask, cv::Mat& out_image,
                   const ScalinRatio& padding);
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  TrtSegYamlParser config_;
  std::vector<std::pair<int, int>> input_shape_list_;
  float threshold_ = 0.5f;
  ScalinRatio ratio_;
};

}  // namespace SHDeploy
#endif