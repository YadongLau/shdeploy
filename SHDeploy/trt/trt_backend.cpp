#include "trt_backend.h"

#include "trt_backend_impl.h"

namespace SHDeploy {

class TrtBackend::TrtImpl_ {
 public:
  TrtImpl_(const std::string& model_name) {
    impl_ = std::unique_ptr<TrtBackendImpl>(
        TrtModelFactory::GetInstance()->CreateTrtModel(model_name));
    impl_->StreamInit();
  };
  ~TrtImpl_() = default;
  std::unique_ptr<TrtBackendImpl> impl_;
};

TrtBackend::TrtBackend() {}
TrtBackend::TrtBackend(const std::string& modelName) {}
TrtBackend::~TrtBackend() = default;
bool TrtBackend::SetUp(const PredictorParam& param) {
  trtBackend_impl_ = std::make_unique<TrtImpl_>(param.model_name);
  return trtBackend_impl_->impl_->SetUp(param);
}
bool TrtBackend::Process(const PredictorInput input) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->Process(input);
}
bool TrtBackend::Process(const BatchPredictorInput batch_input) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->Process(batch_input);
}
bool TrtBackend::GetRes(ClsPredictorOutput& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->GetRes(res);
}
bool TrtBackend::GetRes(SegPredictorOutput& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->GetRes(res);
}
bool TrtBackend::GetRes(DetPredictorOutput& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->GetRes(res);
}
bool TrtBackend::GetRes(InsSegPredictiorOutput& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->GetRes(res);
}
bool TrtBackend::GetRes(OBBPredictorOutput& res) {  
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->GetRes(res); }
bool TrtBackend::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->GetBatchRes(res);
}
bool TrtBackend::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->GetBatchRes(res);
}
bool TrtBackend::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->GetBatchRes(res);
}
bool TrtBackend::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return trtBackend_impl_->impl_->GetBatchRes(res);
}
}  // namespace SHDeploy