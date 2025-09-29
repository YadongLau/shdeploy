#include "solution_infer.h"
#include "solution_infer_impl.h"
namespace SHDeploy {
namespace Solution {

class SolutionInfer::SolutionInferImpl_ {
 public:
  SolutionInferImpl_(const std::string& solution_name) {
    impl_ = std::unique_ptr<SolutionInferImpl>(
        SolutionModelFactory::GetInstance()->CreateSolutionModel(solution_name));
  }
  ~SolutionInferImpl_() = default;
  std::unique_ptr<SolutionInferImpl> impl_;
};
SolutionInfer::SolutionInfer() {}
SolutionInfer::SolutionInfer(const std::string& solution_name) {
  impl_ = std::make_unique<SolutionInferImpl_>(solution_name);
}
SolutionInfer::~SolutionInfer() = default;
bool SolutionInfer::SetUp(const PredictorParam& param) {
  return impl_->impl_->SetUp(param);
}
bool SolutionInfer::Process(const PredictorInput input) {
  return impl_->impl_->Process(input);
}
bool SolutionInfer::Process(const BatchPredictorInput batch_input) {
  return impl_->impl_->Process(batch_input);
}
bool SolutionInfer::GetRes(CustomPredictorOutput& res) {
  return impl_->impl_->GetRes(res);
}
bool SolutionInfer::GetBatchRes(std::vector<CustomPredictorOutput>& res) {
  return impl_->impl_->GetBatchRes(res);
}
}
}
