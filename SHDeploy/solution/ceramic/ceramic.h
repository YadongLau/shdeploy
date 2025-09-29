#ifndef CERAMIC_H
#define CERAMIC_H

#include "SHDeploy/solution/solution_infer_impl.h"
#include "SHDeploy/trt/common/common.h"
#include "SHDeploy/trt/object_detection/yolo/yolov8.h"
#include "SHDeploy/solution/solution_option.h"
#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_LetterBox.h"
#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_LetterBox_By_Multi_ROI.h"

namespace SHDeploy {
namespace Solution {

// CeramicOption和CeramicYamlParser现在定义在solution_option.h中

// 网格ROI结构（简化版）
struct GridROI {
  cv::Rect roi;           // 在原图中的区域
  int grid_row;           // 网格行索引
  int grid_col;           // 网格列索引
  int tile_id;            // 网格tile ID
};

class Ceramic : public SolutionInferImpl {
  /*
  陶瓷缺陷检测流程（简化版）:
  input:
    img: cv::Mat (动态尺寸大图)
  process:
    1. GridSplitWholeImage -> 直接对整张图像进行自适应网格分割
    2. defect_detector (batch) -> 批量检测所有网格的缺陷
    3. CoordinateMapping -> 自动映射结果到原图坐标
  output:
    res: CustomPredictorOutput (包含缺陷检测和网格信息)
  
  特点:
    - 支持任意输入尺寸
    - 10%重叠率避免边界遗漏
    - 自动调整网格数量确保tile不会太小
    - 单模型简化部署
  */
 public:
  ~Ceramic();
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool Process(const BatchPredictorInput batch_input);
  bool GetRes(CustomPredictorOutput& res);
  bool GetBatchRes(std::vector<CustomPredictorOutput>& res);

 private:
  // 内部处理方法
  bool GetDefectDetRes(DetPredictorOutput& res);
  bool GetSingleGridDefectDetRes(DetPredictorOutput& res, const GridROI& grid_roi, size_t grid_idx);
  bool GridSplitWholeImage(int img_width, int img_height, std::vector<GridROI>& grid_rois);
  bool BatchInferGridROIs(const std::vector<GridROI>& grid_rois);
  int CalculateOptimalGridSize(int img_width, int img_height, int& actual_rows, int& actual_cols);

  // CUDA资源
  cudaStream_t stream_ = nullptr;
  SHDTensor input_tensor_mat_;
  std::vector<std::pair<int, int>> input_shape_list_;
  
  // 配置和选项
  CeramicYamlParser config_;
  CeramicOption option_;
  
  // 缺陷检测器（支持batch推理）
  std::shared_ptr<TrtYOLOV8Det> defect_detector_;
  TrtDetYamlParser defect_detector_config_;
  SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROI defect_detector_op_;
  
  // 结果存储
  std::vector<GridROI> grid_rois_;
  DetPredictorOutput defect_det_res_;
  
  // 网格配置信息
  int actual_grid_rows_;
  int actual_grid_cols_;
  
  // 批处理相关
  int max_batch_size_ = 16; // 最大支持4x4=16个tile的batch推理（自适应调整）
};

} // namespace Solution
} // namespace SHDeploy

#endif // CERAMIC_H
