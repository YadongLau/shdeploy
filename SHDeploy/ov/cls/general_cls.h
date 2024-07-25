#ifndef OV_GENERAL_CLS_H
#define OV_GENERAL_CLS_H
#include "SHDeploy/ov/ov_backend_impl.h"
namespace SHDeploy {

class OVGeneralCls : public OVBackendImpl {
 public:
  ~OVGeneralCls() {};
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(ClsPredictorOutput& res);

 private:
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  OVClsYamlParser config_;
};

}  // namespace SHDeploy
#endif