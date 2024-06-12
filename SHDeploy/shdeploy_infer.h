#ifndef SHDEPLOY_INFER_H
#define SHDEPLOY_INFER_H
#include <memory>

#include "common/common.h"

namespace SHDeploy {
class SHDEPLOY_DECL SHDeployInfer {
 public:
  SHDeployInfer();
  ~SHDeployInfer();
  // 初始化
  bool SetUp(const PredictorParam& param);
  // 推理
  bool Process(const PredictorInput input);
  bool Process(const BatchPredictorInput batch_input);
  // 获取结果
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