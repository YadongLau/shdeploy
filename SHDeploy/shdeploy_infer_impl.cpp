#include "shdeploy_infer_impl.h"
namespace SHDeploy {
SHDeployInferImpl::SHDeployInferImpl() {}

SHDeployInferImpl::SHDeployInferImpl(const std::string& modelName) {}

bool SHDeployInferImpl::SetUp(const PredictorParam& param) { return false; }
bool SHDeployInferImpl::Process(const PredictorInput input) { return false; }
bool SHDeployInferImpl::Process(const BatchPredictorInput batch_input) {
  return false;
}
bool SHDeployInferImpl::GetRes(ClsPredictorOutput& res) { return false; }
bool SHDeployInferImpl::GetRes(SegPredictorOutput& res) { return false; }
bool SHDeployInferImpl::GetRes(DetPredictorOutput& res) { return false; }
bool SHDeployInferImpl::GetRes(InsSegPredictiorOutput& res) { return false; }
bool SHDeployInferImpl::GetRes(OBBPredictorOutput& res) { return false; }
bool SHDeployInferImpl::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  return false;
}
bool SHDeployInferImpl::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  return false;
}
bool SHDeployInferImpl::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  return false;
}
bool SHDeployInferImpl::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  return false;
}
SHDeployInferImpl::~SHDeployInferImpl() = default;
}  // namespace SHDeploy