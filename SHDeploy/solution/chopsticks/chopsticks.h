#ifndef CHOPSTICKS_H
#define CHOPSTICKS_H

#include "SHDeploy/solution/solution_infer_impl.h"
#include "SHDeploy/trt/common/common.h"
#include "SHDeploy/trt/object_detection/yolo/yolov8.h"
#include "SHDeploy/trt/seg/general_seg.h"
#include "SHDeploy/solution/solution_option.h"
#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_Resize.h"
#include "SHDeploy/op/core/OpTypeCast.h"
#include "SHDeploy/op/core/OpMaskToBBox.h"
#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_LetterBox_By_Multi_ROI.h"

namespace SHDeploy {
namespace Solution {

class Chopsticks : public SolutionInferImpl {
  /*
  input:
    img: cv::Mat
  process:
    seg->get_mask->get_bounding_box
    ->cropfromBoundingBox
    ->yolo->get_yolo_res
    ->backtoOriginalSize
    ->get_res
  output:
    res: CustomPredictorOutput
  */
 public:
  ~Chopsticks();
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool Process(const BatchPredictorInput batch_input);
  bool GetRes(CustomPredictorOutput& res);
  bool GetBatchRes(std::vector<CustomPredictorOutput>& res);
 private:
  bool GetSegChopsticksRes(SegPredictorOutput& res);
  bool GetHeadTailDetRes(DetPredictorOutput& res);
  bool GetDefectDetResByROI(DetPredictorOutput& res, const std::vector<Op::ROI>& rois);
  std::vector<std::vector<Op::ROI>> SildeWidowsRoiHorizontal(const std::vector<Op::ROI>& rois,int slide_patch_num,int overlap_pixel = 20);
  cudaStream_t stream_ = nullptr;
  SHDTensor input_tensor_mat_;
  std::vector<std::pair<int, int>> input_shape_list_;
  ChopsticksYamlParser config_;
  ChopsticksOption option_;
  std::shared_ptr<TrtGeneralSeg> seg_chopsticks_;
  TrtSegYamlParser seg_chopsticks_config_;
  // 预处理
  SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationResize seg_chopsticks_op_;
  // 将int32转换为uint8
  SHDTensor uint8_res; 
  SHDeploy::Op::OpTypeCast int32_to_uint8_type_cast_op_;
  // maskToBBox
  SHDTensor bbox_res;
  SHDeploy::Op::OpMaskToBBox mask_to_bbox_op_;
  std::vector<Op::ROI> rois_;
  std::vector<std::vector<Op::ROI>> all_slide_rois_;
  std::vector<DetPredictorOutput> defect_det_res_;

  std::shared_ptr<TrtYOLOV8Det> head_tail_det_;
  TrtDetYamlParser head_tail_det_config_;
  SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationLetterBox head_tail_det_op_;

  std::shared_ptr<TrtYOLOV8Det> defect_det_;
  TrtDetYamlParser defect_det_config_;
  SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROI defect_det_op_;

};
}//namespace Solution
}//namespace SHDeploy
#endif

