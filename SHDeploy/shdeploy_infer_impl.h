#ifndef SHDEPLOY_INFER_IMPL_H
#define SHDEPLOY_INFER_IMPL_H
#include "common/common.h"

namespace SHDeploy {
class SHDeployInferImpl {
 public:
  SHDeployInferImpl();
  SHDeployInferImpl(const std::string& modelName);
  virtual bool SetUp(const PredictorParam& param);
  virtual bool Process(const PredictorInput input);
  virtual bool Process(const BatchPredictorInput batch_input);
  virtual bool GetRes(ClsPredictorOutput& res);
  virtual bool GetRes(SegPredictorOutput& res);
  virtual bool GetRes(DetPredictorOutput& res);
  virtual bool GetRes(InsSegPredictiorOutput& res);
  virtual bool GetRes(OBBPredictorOutput& res);
  virtual bool GetBatchRes(std::vector<ClsPredictorOutput>& res);
  virtual bool GetBatchRes(std::vector<SegPredictorOutput>& res);
  virtual bool GetBatchRes(std::vector<DetPredictorOutput>& res);
  virtual bool GetBatchRes(std::vector<InsSegPredictiorOutput>& res);
  virtual ~SHDeployInferImpl();
};

}  // namespace SHDeploy
#endif  // SHDEPLOY_INFER_IMPL_H