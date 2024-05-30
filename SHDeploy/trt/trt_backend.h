#ifndef TRTBACKEDN_H
#define TRTBACKEDN_H
#include <memory>

#include "SHDeploy/shdeploy_infer_impl.h"

namespace SHDeploy {
class TrtBackend : public SHDeployInferImpl {
 public:
  TrtBackend();
  TrtBackend(const std::string& modelName);
  ~TrtBackend();
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool Process(const BatchPredictorInput batch_input);
  bool GetRes(ClsPredictorOutput& res);
  bool GetRes(SegPredictorOutput& res);
  bool GetRes(DetPredictorOutput& res);
  bool GetRes(InsSegPredictiorOutput& res);
  bool GetBatchRes(std::vector<ClsPredictorOutput>& res);
  bool GetBatchRes(std::vector<SegPredictorOutput>& res);
  bool GetBatchRes(std::vector<DetPredictorOutput>& res);
  bool GetBatchRes(std::vector<InsSegPredictiorOutput>& res);

 private:
  class TrtImpl_;
  std::unique_ptr<TrtImpl_> trtBackend_impl_;
};

}  // namespace SHDeploy
#endif  // TRTBACKEDN_H