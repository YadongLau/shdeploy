#include "shdeploy_infer.h"

#include "common/error_handle.h"
#include "common/log.h"
#include "common/task_option.h"
#include "shdeploy_infer_impl.h"
#ifdef ENABLE_TENSORRT
#include "trt/trt_backend.h"
#endif
#ifdef ENABLE_OPENVINO
#include "ov/ov_backend.h"
#endif

namespace SHDeploy {
class BackendFactory {
 public:
  static std::unique_ptr<SHDeployInferImpl> CreateBackend(
      const std::string& model_name, HWDevice hw_device,
      const std::string& model_path, PredictorParam& param) {
    if (hw_device == HWDevice::NVIDIA_GPU) {
#ifdef ENABLE_TENOSRRT
      return std::make_unique<TrtBackend>(model_name);
#else
      SHDASSERT(false, "Unexpected HWDevice: %s", Str(hw_device).c_str());
#endif
    } else if (hw_device == HWDevice::INTEL_CPU) {
#ifdef ENABLE_OPENVINO
      return std::make_unique<OVBackend>(model_name);
#else
      SHDASSERT(false, "Unexpected HWDevice: %s", Str(hw_device).c_str());
#endif
    }
    return nullptr;
  }
};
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
#ifdef ENABLE_TENSORRT
      impl_ = std::make_unique<TrtBackend>(model_name);
      if (std::filesystem::exists(model_path +
                                  TO_STRING(SHDEPLOY_T_MODEL_POSTFIX))) {
        param.model_path[0] += TO_STRING(SHDEPLOY_T_MODEL_POSTFIX);
      } else if (std::filesystem::exists(model_path + ".trt")) {
        // version compatibility
        param.model_path[0] += ".trt";
      } else {
        if (std::filesystem::exists(model_path +
                                    TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX))) {
          param.model_path[0] += TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
        } else {
          // version compatibility
          param.model_path[0] += ".onnx";
        }
      }
#else
      SHDASSERT(false, "Unexpected HWDevice: %s", Str(param.hw_device).c_str());
#endif
    } else if (param.hw_device == HWDevice::INTEL_CPU) {
#ifdef ENABLE_OPENVINO
      impl_ = std::make_unique<OVBackend>(model_name);
      if (std::filesystem::exists(model_path +
                                  TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX))) {
        param.model_path[0] += TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
      } else {
        // version compatibility
        param.model_path[0] += ".onnx";
      }
#else
      SHDASSERT(false, "Unexpected HWDevice: %s", Str(param.hw_device).c_str());
#endif
    }
    SHDINFO << param.String() << std::endl;
  };
  ~SHDeployInferImpl_() = default;
  std::unique_ptr<SHDeployInferImpl> impl_;
};

SHDeployInfer::SHDeployInfer() = default;
SHDeployInfer::~SHDeployInfer() = default;
bool SHDeployInfer::SetUp(const std::string model_dir, HWDevice hw_device) {
  return HandleException([&]() {
    PredictorParam param;
    std::string config_path =
        model_dir + "/config" + TO_STRING(SHDEPLOY_CONFIG_POSTFIX);
    if (std::filesystem::exists(config_path)) {
      param.config_path.emplace_back(config_path);
    } else {
      // version compatibility
      param.config_path.emplace_back(model_dir + "/config.yaml");
    }
    param.model_path.emplace_back(model_dir + "/model");
    param.hw_device = hw_device;

    impl_ptr_ = std::make_unique<SHDeployInferImpl_>(param);
    // check model path
    for (const auto& model_path : param.model_path) {
      if (!std::filesystem::exists(model_path)) {
        SHDASSERT(false, "model path not exist: %s", model_path.c_str());
      }
    }
    if (!impl_ptr_->impl_->SetUp(param)) {
      return false;
    }
    // warm up
    SHDINFO << "warm up" << std::endl;

    PredictorInput warm_up;
    for (int i = 0; i < 10; i++) {
      warm_up.img = cv::Mat::zeros(512, 512, CV_8UC3);
      impl_ptr_->impl_->Process(warm_up);
    }
    SHDINFO << "warm up finish" << std::endl;

    return true;
  });
}

bool SHDeployInfer::Process(const PredictorInput input) {
  return HandleException([&]() { return impl_ptr_->impl_->Process(input); });
}
bool SHDeployInfer::Process(const BatchPredictorInput batch_input) {
  return HandleException(
      [&]() { return impl_ptr_->impl_->Process(batch_input); });
}
bool SHDeployInfer::GetRes(ClsPredictorOutput& res) {
  return HandleException([&]() { return impl_ptr_->impl_->GetRes(res); });
}
bool SHDeployInfer::GetRes(SegPredictorOutput& res) {
  return HandleException([&]() { return impl_ptr_->impl_->GetRes(res); });
}
bool SHDeployInfer::GetRes(DetPredictorOutput& res) {
  return HandleException([&]() { return impl_ptr_->impl_->GetRes(res); });
}
bool SHDeployInfer::GetRes(InsSegPredictiorOutput& res) {
  return HandleException([&]() { return impl_ptr_->impl_->GetRes(res); });
}
bool SHDeployInfer::GetRes(OBBPredictorOutput& res) {  return HandleException([&]() { return impl_ptr_->impl_->GetRes(res); }); }
bool SHDeployInfer::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  return HandleException([&]() { return impl_ptr_->impl_->GetBatchRes(res); });
}
bool SHDeployInfer::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  return HandleException([&]() { return impl_ptr_->impl_->GetBatchRes(res); });
}
bool SHDeployInfer::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  return HandleException([&]() { return impl_ptr_->impl_->GetBatchRes(res); });
}
bool SHDeployInfer::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  return HandleException([&]() { return impl_ptr_->impl_->GetBatchRes(res); });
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