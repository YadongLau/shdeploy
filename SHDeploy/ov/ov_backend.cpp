#include "ov_backend.h"

#include "ov_backend_impl.h"
namespace SHDeploy {

class OVBackend::OVImpl_ {
 public:
  OVImpl_(const std::string& model_name) {
    impl_ = std::unique_ptr<OVBackendImpl>(
        OVModelFactory::GetInstance()->CreateOVModel(model_name));
    SHDASSERT(nullptr != impl_, "model name : %s is not found", model_name);
    SHDINFO << "load model :" << model_name << " success" << std::endl;
  };
  ~OVImpl_() = default;
  std::unique_ptr<OVBackendImpl> impl_;
};
OVBackend::OVBackend() {}
OVBackend::OVBackend(const std::string& modelName) {}
OVBackend::~OVBackend() {}
bool OVBackend::SetUp(const PredictorParam& param) {
  ovBackend_impl_ = std::make_unique<OVImpl_>(param.model_name);
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->SetUp(param);
}
bool OVBackend::Process(const PredictorInput input) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->Process(input);
}
bool OVBackend::Process(const BatchPredictorInput batch_input) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->Process(batch_input);
}
bool OVBackend::GetRes(ClsPredictorOutput& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->GetRes(res);
}
bool OVBackend::GetRes(SegPredictorOutput& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->GetRes(res);
}
bool OVBackend::GetRes(DetPredictorOutput& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->GetRes(res);
}
bool OVBackend::GetRes(InsSegPredictiorOutput& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->GetRes(res);
}
bool OVBackend::GetRes(OBBPredictorOutput& res) { 
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->GetRes(res);
}
bool OVBackend::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->GetBatchRes(res);
}
bool OVBackend::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->GetBatchRes(res);
}
bool OVBackend::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->GetBatchRes(res);
}
bool OVBackend::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  std::lock_guard<std::mutex> lock(mutex_);
  return ovBackend_impl_->impl_->GetBatchRes(res);
}
}  // namespace SHDeploy