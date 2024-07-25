#ifndef TRT_GENERAL_CLS_H
#define TRT_GENERAL_CLS_H
#include "SHDeploy/trt/trt_backend_impl.h"
namespace SHDeploy {

class TrtGeneralCls : public TrtBackendImpl {
 public:
  ~TrtGeneralCls() {};
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(ClsPredictorOutput& res);

 private:
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  TrtClsYamlParser config_;
};

}  // namespace SHDeploy
#endif