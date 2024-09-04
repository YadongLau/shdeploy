#ifndef OV_FASTFLOW_H
#define OV_FASTFLOW_H
#include "SHDeploy/ov/ov_backend_impl.h"
namespace SHDeploy {

class OVFastFlow : public OVBackendImpl {
 public:
  ~OVFastFlow() {};
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(SegPredictorOutput& res);

 private:
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  OVUnsupervisedYamlParser config_;
  std::vector<std::pair<int, int>> input_shape_list_;
};

}  // namespace SHDeploy
#endif