#include "ov_backend.h"

#include "ov_backend_impl.h"
namespace SHDeploy {

class OVBackend::OVImpl_ {
 public:
  OVImpl_(const std::string& model_name) {
    impl_ = std::unique_ptr<OVBackendImpl>(
        OVModelFactory::GetInstance()->CreateOVModel(model_name));
    SHDASSERT(nullptr != impl_, "model name : %s is not found",model_name);
    SHDINFO << "load model :"<<model_name <<" success"<<std::endl;
  };
  ~OVImpl_() = default;
  std::unique_ptr<OVBackendImpl> impl_;
};
OVBackend::OVBackend() {}
OVBackend::OVBackend(const std::string& modelName) {}
OVBackend::~OVBackend() {}
bool OVBackend::SetUp(const PredictorParam& param) {
  ovBackend_impl_ = std::make_unique<OVImpl_>(param.model_name);
  return ovBackend_impl_->impl_->SetUp(param);
}
bool OVBackend::Process(const PredictorInput input) {
  return ovBackend_impl_->impl_->Process(input);
}
bool OVBackend::Process(const BatchPredictorInput batch_input) {
  return ovBackend_impl_->impl_->Process(batch_input);
}
bool OVBackend::GetRes(ClsPredictorOutput& res) {
  return ovBackend_impl_->impl_->GetRes(res);
}
bool OVBackend::GetRes(SegPredictorOutput& res) {
  return ovBackend_impl_->impl_->GetRes(res);
}
bool OVBackend::GetRes(DetPredictorOutput& res) {
  return ovBackend_impl_->impl_->GetRes(res);
  ;
}
bool OVBackend::GetRes(InsSegPredictiorOutput& res) {
  return ovBackend_impl_->impl_->GetRes(res);
  ;
}
bool OVBackend::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  return ovBackend_impl_->impl_->GetBatchRes(res);
}
bool OVBackend::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  return ovBackend_impl_->impl_->GetBatchRes(res);
}
bool OVBackend::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  return ovBackend_impl_->impl_->GetBatchRes(res);
}
bool OVBackend::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  return ovBackend_impl_->impl_->GetBatchRes(res);
}
}  // namespace SHDeploy