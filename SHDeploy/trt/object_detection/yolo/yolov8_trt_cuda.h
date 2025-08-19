#ifndef TRT_YOLOV8DET_CUDA_H
#define TRT_YOLOV8DET_CUDA_H
#include "SHDeploy/trt/trt_backend_impl.h"
#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_LetterBox.h"

namespace SHDeploy {

class TrtYOLOV8DetCUDA : public TrtBackendImpl {
 public:
  ~TrtYOLOV8DetCUDA();
  bool LoadModel(const std::string& model_path);
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(DetPredictorOutput& res);

 private:
  bool NMSPlugin();
  SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationLetterBox op_;
  SHDTensor input_tensor_mat_;
  TrtDetYamlParser config_;
  std::vector<std::pair<int, int>> input_shape_list_;
  std::vector<float> scales_;
};

}  // namespace SHDeploy
#endif

