#ifndef OV_BACKEDN_H
#define OV_BACKEDN_H
#include <memory>

#include "SHDeploy/shdeploy_infer_impl.h"
namespace SHDeploy {
class OVBackend : public SHDeployInferImpl {
 public:
  OVBackend();
  OVBackend(const std::string& modelName);
  ~OVBackend();
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool Process(const BatchPredictorInput batch_input);
  bool GetRes(ClsPredictorOutput& res);
  bool GetRes(SegPredictorOutput& res);
  bool GetRes(DetPredictorOutput& res);
  bool GetRes(InsSegPredictiorOutput& res);
  bool GetRes(OBBPredictorOutput& res);
  bool GetBatchRes(std::vector<ClsPredictorOutput>& res);
  bool GetBatchRes(std::vector<SegPredictorOutput>& res);
  bool GetBatchRes(std::vector<DetPredictorOutput>& res);
  bool GetBatchRes(std::vector<InsSegPredictiorOutput>& res);

 private:
  class OVImpl_;
  mutable std::mutex mutex_;

  std::unique_ptr<OVImpl_> ovBackend_impl_;
};
}  // namespace SHDeploy

#endif  // OV_BACKEDN_H