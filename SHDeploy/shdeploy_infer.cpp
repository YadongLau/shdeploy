#include "shdeploy_infer.h"

#include "common/log.h"

#ifdef ENABLE_TENOSRRT
#include "trt/trt_backend.h"
#endif
#include "shdeploy_infer_impl.h"

namespace SHDeploy {
class SHDeployInfer::SHDeployInferImpl_ {
 public:
  SHDeployInferImpl_() {}
  SHDeployInferImpl_(const std::string& model_name) {
    SHDINFO << "model_name: " << model_name << std::endl;
    if (model_name.find("TRT_") != std::string::npos) {
#ifdef ENABLE_TENOSRRT
      impl_ = std::make_unique<TrtBackend>(model_name);
#else
      std::cout << "tensorrt is not supported" << std::endl;
#endif
    } else if (model_name.find("OV_") != std::string::npos) {
#ifdef ENABLE_OPENVINO
      impl_ = std::make_unique<OpenVINOBackend>(model_name);
#else
      std::cout << "openvino is not supported" << std::endl;
#endif
    }
    SHDASSERT(impl_ != nullptr, "Unexpected Model type: %s",
              model_name.c_str());
  };
  ~SHDeployInferImpl_() = default;
  std::unique_ptr<SHDeployInferImpl> impl_ = nullptr;
};

SHDeployInfer::SHDeployInfer()
    : impl_ptr_(std::make_unique<SHDeployInferImpl_>()) {}
SHDeployInfer::~SHDeployInfer() = default;
bool SHDeployInfer::SetUp(const PredictorParam& param) {
  impl_ptr_ = std::make_unique<SHDeployInferImpl_>(param.model_name);
  return impl_ptr_->impl_->SetUp(param);
}
bool SHDeployInfer::Process(const PredictorInput input) {
  return impl_ptr_->impl_->Process(input);
}
bool SHDeployInfer::Process(const BatchPredictorInput batch_input) {
  return impl_ptr_->impl_->Process(batch_input);
}
bool SHDeployInfer::GetRes(ClsPredictorOutput& res) {
  return impl_ptr_->impl_->GetRes(res);
}
bool SHDeployInfer::GetRes(SegPredictorOutput& res) {
  return impl_ptr_->impl_->GetRes(res);
}
bool SHDeployInfer::GetRes(DetPredictorOutput& res) {
  return impl_ptr_->impl_->GetRes(res);
}
bool SHDeployInfer::GetRes(InsSegPredictiorOutput& res) {
  return impl_ptr_->impl_->GetRes(res);
}
bool SHDeployInfer::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  return impl_ptr_->impl_->GetBatchRes(res);
}
bool SHDeployInfer::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  return impl_ptr_->impl_->GetBatchRes(res);
}
bool SHDeployInfer::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  return impl_ptr_->impl_->GetBatchRes(res);
}
bool SHDeployInfer::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  return impl_ptr_->impl_->GetBatchRes(res);
}
SHDeployInfer::SHDeployInfer(SHDeployInfer&& other) {
  impl_ptr_ = std::move(other.impl_ptr_);
  other.impl_ptr_ = nullptr;
}
SHDeployInfer& SHDeployInfer::operator=(SHDeployInfer&& other) {
  if (&other != this) {
    impl_ptr_ = std::move(other.impl_ptr_);
    other.impl_ptr_ = nullptr;
  }
  return *this;
}
}  // namespace SHDeploy