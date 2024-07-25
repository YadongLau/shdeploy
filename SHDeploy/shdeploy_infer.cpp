#include "shdeploy_infer.h"

#include "common/log.h"
#include "common/task_option.h"
#include "shdeploy_infer_impl.h"


#ifdef ENABLE_TENOSRRT
#include "trt/trt_backend.h"
#endif
#ifdef ENABLE_OPENVINO
#include "ov/ov_backend.h"
#endif

namespace SHDeploy {
class SHDeployInfer::SHDeployInferImpl_ {
 public:
  SHDeployInferImpl_() {}
  SHDeployInferImpl_(PredictorParam& param) {
    SHDINFO << "SetUP" << std::endl;
    BaseYamlParser config = BaseYamlParser(param.config_path[0]);
    std::string task_type = config.model_opt.model_type;
    std::string model_name = config.model_opt.model_name;
    std::string model_path = param.model_path[0];
    param.model_name = model_name;
    // TODO: Strategy Pattern
    if (param.hw_device == HWDevice::NVIDIA_GPU) {
#ifdef ENABLE_TENOSRRT
      impl_ = std::make_unique<TrtBackend>(model_name);
      if (std::filesystem::exists(model_path + ".trt")) {
        param.model_path[0] += ".trt";
      } else {
        param.model_path[0] += ".onnx";
      }
#else
      SHDASSERT(false, "Unexpected HWDevice: %s", Str(param.hw_device).c_str());
#endif
    } else if (param.hw_device == HWDevice::INTEL_CPU) {
#ifdef ENABLE_OPENVINO
      impl_ = std::make_unique<OVBackend>(model_name);
      param.model_path[0] += ".onnx";

#else
      SHDASSERT(false, "Unexpected HWDevice: %s", Str(param.hw_device).c_str());
#endif
    }
    SHDINFO << param.String() << std::endl;
  };
  ~SHDeployInferImpl_() = default;
  std::unique_ptr<SHDeployInferImpl> impl_ = nullptr;
};

SHDeployInfer::SHDeployInfer()
    : impl_ptr_(std::make_unique<SHDeployInferImpl_>()) {}
SHDeployInfer::~SHDeployInfer() = default;
bool SHDeployInfer::SetUp(const std::string model_dir, HWDevice hw_device) {
  PredictorParam param;
  param.config_path.emplace_back(model_dir + "/config.yaml");
  param.model_path.emplace_back(model_dir + "/model");
  param.hw_device = hw_device;
  impl_ptr_ = std::make_unique<SHDeployInferImpl_>(param);
  for (auto& model_path : param.model_path) {
    SHDASSERT(std::filesystem::exists(model_path), "model path not exist: %s",
              model_path.c_str());
  }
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