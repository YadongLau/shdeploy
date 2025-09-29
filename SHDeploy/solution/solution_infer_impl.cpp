#include "solution_infer_impl.h"

namespace SHDeploy {
namespace Solution {

SolutionInferImpl::SolutionInferImpl() {}
SolutionInferImpl::~SolutionInferImpl() = default;
bool SolutionInferImpl::SetUp(const PredictorParam& param) { return false; }
bool SolutionInferImpl::Process(const PredictorInput input) { return false; }
bool SolutionInferImpl::Process(const BatchPredictorInput batch_input) {
  return false;
}
bool SolutionInferImpl::GetRes(CustomPredictorOutput& res) { return false; }
bool SolutionInferImpl::GetBatchRes(std::vector<CustomPredictorOutput>& res) {
  return false;
}

}  // namespace Solution
}
