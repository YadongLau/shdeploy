#ifndef SHDEPLOY_OP_CORE_OPFUSEDREORDER_BGR2RGB_NORMALIZATION_Resize_H
#define SHDEPLOY_OP_CORE_OPFUSEDREORDER_BGR2RGB_NORMALIZATION_Resize_H

#include "SHDeploy/op/preprocess.h"

namespace SHDeploy {
namespace Op {

struct OpFusedReorderBGR2RGBNormalizationResizeParam : public OpParam {
  LayoutType src_layout = LayoutType::BHWC;
  LayoutType dst_layout = LayoutType::BCHW;
  std::vector<float> means;
  std::vector<float> stds;
  void* dev_means;
  void* dev_stds;
  int dst_height;
  int dst_width;
  bool cuda_alloced = false;
  ~OpFusedReorderBGR2RGBNormalizationResizeParam() {
    if (cuda_alloced) {
      SHDeploy::Free<Device::CUDA>()(dev_means);
      SHDeploy::Free<Device::CUDA>()(dev_stds);
    }
  }
};

using OpFusedReorderBGR2RGBNormalizationResizeImpl =
    bool (*)(const SHDTensor& input, SHDTensor& output,
             OpFusedReorderBGR2RGBNormalizationResizeParam& param);
bool OpFusedReorderBGR2RGBNormalizationResize_cuda_impl(
    const SHDTensor& input, SHDTensor& output,
    OpFusedReorderBGR2RGBNormalizationResizeParam& param, cudaStream_t stream);
bool OpFusedReorderBGR2RGBNormalizationResize_cpu_impl(
    const SHDTensor& input, SHDTensor& output,
    OpFusedReorderBGR2RGBNormalizationResizeParam& param);
class OpFusedReorderBGR2RGBNormalizationResize : public PreprocessOp {
 public:
  bool Run(const SHDTensor& input, SHDTensor& output,
           cudaStream_t stream = nullptr) override {
    return DISPATCH_DEVICE_IMPL(
        OpFusedReorderBGR2RGBNormalizationResize_cuda_impl, input, output,
        *param_, stream);
  }
  void SetParam(std::shared_ptr<OpParam> param) override {
    param_ = std::dynamic_pointer_cast<
        OpFusedReorderBGR2RGBNormalizationResizeParam>(param);
  }

 private:
  std::shared_ptr<OpFusedReorderBGR2RGBNormalizationResizeParam> param_;
};

}  // namespace Op
}  // namespace SHDeploy

#endif