#ifndef TRT_GENERAL_CLS_H
#define TRT_GENERAL_CLS_H
#include "SHDeploy/trt/trt_backend_impl.h"
namespace SHDeploy {

class TrtGeneralSeg : public TrtBackendImpl {
 public:
  ~TrtGeneralSeg() {};
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(SegPredictorOutput& res);

 private:
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  TrtSegYamlParser config_;
  std::vector<std::pair<int, int>> input_shape_list_;
  float threshold_ = 0.5f;
};

}  // namespace SHDeploy
#endif