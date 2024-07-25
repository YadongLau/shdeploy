#ifndef OV_GENERAL_SEG_H
#define OV_GENERAL_SEG_H
#include "SHDeploy/ov/ov_backend_impl.h"
namespace SHDeploy {

class OVGeneralSeg : public OVBackendImpl {
 public:
  ~OVGeneralSeg() {};
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(SegPredictorOutput& res);

 private:
  bool InitPostprocess();
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  OVSegYamlParser config_;
  std::vector<std::pair<int, int>> input_shape_list_;
};

}  // namespace SHDeploy
#endif