#include "shdeploy_infer.h"
#ifdef ENABLE_TENOSRRT
#include "trt/trt_backend.h"
#endif
#include "shdeploy_infer_impl.h"

namespace SHDeploy {
class SHDeployInfer::SHDeployInferImpl_ {
 public:
  SHDeployInferImpl_() {}
  SHDeployInferImpl_(const std::string& model_name) {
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
  };
  ~SHDeployInferImpl_() = default;
  std::unique_ptr<SHDeployInferImpl> impl_;
};

SHDeployInfer::SHDeployInfer()
    : sdpInfer_impl_ptr_(std::make_unique<SHDeployInferImpl_>()) {}
SHDeployInfer::~SHDeployInfer() = default;
bool SHDeployInfer::SetUp(const PredictorParam& param) {
  sdpInfer_impl_ptr_ = std::make_unique<SHDeployInferImpl_>(param.model_name);
  return sdpInfer_impl_ptr_->impl_->SetUp(param);
}
bool SHDeployInfer::Process(const PredictorInput input) {
  return sdpInfer_impl_ptr_->impl_->Process(input);
}
bool SHDeployInfer::Process(const BatchPredictorInput batch_input) {
  return sdpInfer_impl_ptr_->impl_->Process(batch_input);
}
bool SHDeployInfer::GetRes(ClsPredictorOutput& res) {
  return sdpInfer_impl_ptr_->impl_->GetRes(res);
}
bool SHDeployInfer::GetRes(SegPredictorOutput& res) {
  return sdpInfer_impl_ptr_->impl_->GetRes(res);
}
bool SHDeployInfer::GetRes(DetPredictorOutput& res) {
  return sdpInfer_impl_ptr_->impl_->GetRes(res);
}
bool SHDeployInfer::GetRes(InsSegPredictiorOutput& res) {
  return sdpInfer_impl_ptr_->impl_->GetRes(res);
}
bool SHDeployInfer::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  return sdpInfer_impl_ptr_->impl_->GetBatchRes(res);
}
bool SHDeployInfer::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  return sdpInfer_impl_ptr_->impl_->GetBatchRes(res);
}
bool SHDeployInfer::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  return sdpInfer_impl_ptr_->impl_->GetBatchRes(res);
}
bool SHDeployInfer::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  return sdpInfer_impl_ptr_->impl_->GetBatchRes(res);
}
SHDeployInfer::SHDeployInfer(SHDeployInfer&& other) {
  sdpInfer_impl_ptr_ = std::move(other.sdpInfer_impl_ptr_);
  other.sdpInfer_impl_ptr_ = nullptr;
}
SHDeployInfer& SHDeployInfer::operator=(SHDeployInfer&& other) {
  if (&other != this) {
    sdpInfer_impl_ptr_ = std::move(other.sdpInfer_impl_ptr_);
    other.sdpInfer_impl_ptr_ = nullptr;
  }
  return *this;
}
}  // namespace SHDeploy