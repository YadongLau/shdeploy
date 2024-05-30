#include "trt_backend.h"

#include "trt_backend_impl.h"

namespace SHDeploy {

class TrtBackend::TrtImpl_ {
 public:
  TrtImpl_(const std::string& model_name) {
    impl_ = std::unique_ptr<TrtBackendImpl>(
        TrtModelFactory::GetInstance()->CreateTrtModel(model_name));
  };
  ~TrtImpl_() = default;
  std::unique_ptr<TrtBackendImpl> impl_;
};

TrtBackend::TrtBackend() {}
TrtBackend::TrtBackend(const std::string& modelName) {}
TrtBackend::~TrtBackend() {}
bool TrtBackend::SetUp(const PredictorParam& param) {
  trtBackend_impl_ = std::make_unique<TrtImpl_>(param.model_name);
  return trtBackend_impl_->impl_->SetUp(param);
}
bool TrtBackend::Process(const PredictorInput input) {
  return trtBackend_impl_->impl_->Process(input);
}
bool TrtBackend::Process(const BatchPredictorInput batch_input) {
  return trtBackend_impl_->impl_->Process(batch_input);
}
bool TrtBackend::GetRes(ClsPredictorOutput& res) {
  return trtBackend_impl_->impl_->GetRes(res);
}
bool TrtBackend::GetRes(SegPredictorOutput& res) {
  return trtBackend_impl_->impl_->GetRes(res);
}
bool TrtBackend::GetRes(DetPredictorOutput& res) {
  return trtBackend_impl_->impl_->GetRes(res);
  ;
}
bool TrtBackend::GetRes(InsSegPredictiorOutput& res) {
  return trtBackend_impl_->impl_->GetRes(res);
  ;
}
bool TrtBackend::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  return trtBackend_impl_->impl_->GetBatchRes(res);
}
bool TrtBackend::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  return trtBackend_impl_->impl_->GetBatchRes(res);
}
bool TrtBackend::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  return trtBackend_impl_->impl_->GetBatchRes(res);
}
bool TrtBackend::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  return trtBackend_impl_->impl_->GetBatchRes(res);
}
}  // namespace SHDeploy