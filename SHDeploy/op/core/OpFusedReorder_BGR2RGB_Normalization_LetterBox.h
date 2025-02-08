#ifndef SHDEPLOY_OP_CORE_OPFUSEDREORDER_BGR2RGB_NORMALIZATION_LETTERBOX_H
#define SHDEPLOY_OP_CORE_OPFUSEDREORDER_BGR2RGB_NORMALIZATION_LETTERBOX_H

#include "SHDeploy/op/preprocess.h"

namespace SHDeploy {
namespace Op {

struct OpFusedReorderBGR2RGBNormalizationLetterBoxParam : public OpParam {
  LayoutType src_layout;
  LayoutType dst_layout;
  std::vector<float> means;
  std::vector<float> stds;
  void* dev_means;
  void* dev_stds;
  bool cuda_alloced = false;
  int dst_height;
  int dst_width;
  float scale = 1.0;
  uint8_t pad_value;
  ~OpFusedReorderBGR2RGBNormalizationLetterBoxParam() {
    if (cuda_alloced) {
      SHDeploy::Free<Device::CUDA>()(dev_means);
      SHDeploy::Free<Device::CUDA>()(dev_stds);
    }
  }
};

// using OpFusedReorderBGR2RGBNormalizationLetterBoxImpl = bool (*)(const
// SHDTensor& input, SHDTensor& output,
// OpFusedReorderBGR2RGBNormalizationLetterBoxParam& param);
bool OpFusedReorderBGR2RGBNormalizationLetterBox_cuda_impl(
    const SHDTensor& input, SHDTensor& output,
    OpFusedReorderBGR2RGBNormalizationLetterBoxParam& param,
    cudaStream_t stream);
bool OpFusedReorderBGR2RGBNormalizationLetterBox_cpu_impl(
    const SHDTensor& input, SHDTensor& output,
    OpFusedReorderBGR2RGBNormalizationLetterBoxParam& param);
class OpFusedReorderBGR2RGBNormalizationLetterBox : public PreprocessOp {
 public:
  bool Run(const SHDTensor& input, SHDTensor& output,
           cudaStream_t stream = nullptr) override {
    return DISPATCH_DEVICE_IMPL(
        OpFusedReorderBGR2RGBNormalizationLetterBox_cuda_impl, input, output,
        *param_, stream);
  }
  void SetParam(std::shared_ptr<OpParam> param) override {
    param_ = std::dynamic_pointer_cast<
        OpFusedReorderBGR2RGBNormalizationLetterBoxParam>(param);
  }
  std::shared_ptr<OpParam> GetParam() override {
    return std::dynamic_pointer_cast<OpParam>(param_);
  }

 private:
  std::shared_ptr<OpFusedReorderBGR2RGBNormalizationLetterBoxParam> param_;
};

}  // namespace Op
}  // namespace SHDeploy

#endif