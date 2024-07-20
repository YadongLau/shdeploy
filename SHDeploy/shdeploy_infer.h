#ifndef SHDEPLOY_INFER_H
#define SHDEPLOY_INFER_H
#include <memory>

#include "common/common.h"
namespace SHDeploy {
class SHDEPLOY_DECL SHDeployInfer {
 public:
  SHDeployInfer();
  ~SHDeployInfer();
  // setup
  bool SetUp(const std::string model_dir,
             HWDevice hw_device = HWDevice::NVIDIA_GPU);
  // infer
  bool Process(const PredictorInput input);
  bool Process(const BatchPredictorInput batch_input);
  // get res
  bool GetRes(ClsPredictorOutput& res);
  bool GetRes(SegPredictorOutput& res);
  bool GetRes(DetPredictorOutput& res);
  bool GetRes(InsSegPredictiorOutput& res);
  bool GetBatchRes(std::vector<ClsPredictorOutput>& res);
  bool GetBatchRes(std::vector<SegPredictorOutput>& res);
  bool GetBatchRes(std::vector<DetPredictorOutput>& res);
  bool GetBatchRes(std::vector<InsSegPredictiorOutput>& res);
  SHDeployInfer(SHDeployInfer&& other);
  SHDeployInfer& operator=(SHDeployInfer&& other);
  SHDeployInfer(const SHDeployInfer&) = delete;
  SHDeployInfer& operator=(const SHDeployInfer&) = delete;

 private:
  class SHDeployInferImpl_;
  std::unique_ptr<SHDeployInferImpl_> impl_ptr_ = nullptr;
};
}  // namespace SHDeploy
#endif  // SHDEPLOY_INFER_H