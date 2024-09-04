#ifndef TRT_FASTFLOW_H
#define TRT_FASTFLOW_H
#include "SHDeploy/trt/trt_backend_impl.h"
namespace SHDeploy {

class TrtFastFlow : public TrtBackendImpl {
 public:
  ~TrtFastFlow() {};
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(SegPredictorOutput& res);

 private:
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  TrtUnsupervisedYamlParser config_;
  std::vector<std::pair<int, int>> input_shape_list_;
};

}  // namespace SHDeploy
#endif