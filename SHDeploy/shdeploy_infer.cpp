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
  std::unique_ptr<SHDeployInferImpl> impl_ = nullptr;
};

SHDeployInfer::SHDeployInfer()
    : impl_ptr_(std::make_unique<SHDeployInferImpl_>()) {}
SHDeployInfer::~SHDeployInfer() = default;
bool SHDeployInfer::SetUp(const std::string model_dir, HWDevice hw_device) {
  PredictorParam param;
  if (std::filesystem::exists(model_dir + "/config" +
                              TO_STRING(SHDEPLOY_CONFIG_POSTFIX))) {
    param.config_path.emplace_back(model_dir + "/config" +
                                   TO_STRING(SHDEPLOY_CONFIG_POSTFIX));
  } else {
    // version compatibility
    param.config_path.emplace_back(model_dir + "/config" + ".yaml");
  }
  param.model_path.emplace_back(model_dir + "/model");
  param.hw_device = hw_device;
  impl_ptr_ = std::make_unique<SHDeployInferImpl_>(param);
  for (auto& model_path : param.model_path) {
    SHDASSERT(std::filesystem::exists(model_path), "model path not exist: %s",
              model_path.c_str());
  }
  if (!impl_ptr_->impl_->SetUp(param)) {
    return false;
  }
  // warm up
  for (int i = 0; i < 10; i++) {
    PredictorInput warm_up;
    warm_up.img = cv::Mat::zeros(512, 512, CV_8UC3);
    impl_ptr_->impl_->Process(warm_up);
  }
  SHDINFO << "warm up finish" << std::endl;

  return true;
}

bool SHDeployInfer::Process(const PredictorInput input) {
  try {
    return impl_ptr_->impl_->Process(input);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
}
bool SHDeployInfer::Process(const BatchPredictorInput batch_input) {
  try {
    return impl_ptr_->impl_->Process(batch_input);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
}
bool SHDeployInfer::GetRes(ClsPredictorOutput& res) {
  try {
    return impl_ptr_->impl_->GetRes(res);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
}
bool SHDeployInfer::GetRes(SegPredictorOutput& res) {
  try {
    return impl_ptr_->impl_->GetRes(res);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
}
bool SHDeployInfer::GetRes(DetPredictorOutput& res) {
  try {
    return impl_ptr_->impl_->GetRes(res);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
}
bool SHDeployInfer::GetRes(InsSegPredictiorOutput& res) {
  try {
    return impl_ptr_->impl_->GetRes(res);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
}
bool SHDeployInfer::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  try {
    return impl_ptr_->impl_->GetBatchRes(res);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
}
bool SHDeployInfer::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  try {
    return impl_ptr_->impl_->GetBatchRes(res);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
}
bool SHDeployInfer::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  try {
    return impl_ptr_->impl_->GetBatchRes(res);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
}
bool SHDeployInfer::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  try {
    return impl_ptr_->impl_->GetBatchRes(res);
  } catch (const std::exception& e) {
    SHDERROR << e.what() << std::endl;
  }
  return false;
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