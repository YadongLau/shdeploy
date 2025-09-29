#include "ceramic.h"
#include "SHDeploy/common/log.h"
#include <iomanip>

namespace SHDeploy {
namespace Solution {

Ceramic::~Ceramic() = default;

bool Ceramic::SetUp(const PredictorParam& param) {
  SHDINFO << "\n=== 开始初始化陶瓷检测器 ===" << std::endl;
  
  config_ = CeramicYamlParser(param.config_path[0]);
  SHDINFO << "Solution配置: " << config_.String() << std::endl;
  option_ = config_.task_opt;
  
  SHDINFO << "网格配置: " << option_.grid_rows << "x" << option_.grid_cols << std::endl;
  SHDINFO << "重叠百分比: " << option_.grid_overlap_percent << "%" << std::endl;
  SHDINFO << "最小tile尺寸: " << option_.min_tile_size << std::endl;
  SHDINFO << "自动调整网格: " << (option_.auto_adjust_grid ? "是" : "否") << std::endl;
  SHDINFO << "缺陷置信度阈值: " << option_.defect_conf_threshold << std::endl;
  
  // 初始化CUDA流
  SHDINFO << "正在创建CUDA流..." << std::endl;
  cudaStreamCreate(&stream_);
  SHDINFO << "CUDA流创建完成" << std::endl;
  
  // 模型初始化
  SHDINFO << "\n=== 开始初始化模型 ===" << std::endl;
  for (auto &[key, value] : option_.model_dir) {
    SHDINFO << "初始化模型: " << key << " 路径: " << value << std::endl;
    PredictorParam model_param;
    std::string config_path = value + "/config" + TO_STRING(SHDEPLOY_CONFIG_POSTFIX);
    if (std::filesystem::exists(config_path)) {
      model_param.config_path.emplace_back(config_path);
      SHDINFO << "使用配置文件: " << config_path << std::endl;
    } else {
      // 版本兼容性
      model_param.config_path.emplace_back(value + "/config.yaml");
      SHDINFO << "使用兼容配置文件: " << value + "/config.yaml" << std::endl;
    }
    model_param.model_path.emplace_back(value + "/model");
    
    // 模型文件路径处理
    if (std::filesystem::exists(model_param.model_path[0] + TO_STRING(SHDEPLOY_T_MODEL_POSTFIX))) {
      model_param.model_path[0] += TO_STRING(SHDEPLOY_T_MODEL_POSTFIX);
      SHDINFO << "使用模型文件: " << model_param.model_path[0] << std::endl;
    } else if (std::filesystem::exists(model_param.model_path[0] + ".trt")) {
      model_param.model_path[0] += ".trt";
      SHDINFO << "使用模型文件: " << model_param.model_path[0] << std::endl;
    } else {
      if (std::filesystem::exists(model_param.model_path[0] + TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX))) {
        model_param.model_path[0] += TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
        SHDINFO << "使用模型文件: " << model_param.model_path[0] << std::endl;
      } else {
        model_param.model_path[0] += ".onnx";
        SHDINFO << "使用模型文件: " << model_param.model_path[0] << std::endl;
      }
    }
    
    if (key == "defect_detector") {
      SHDINFO << "正在初始化缺陷检测器..." << std::endl;
      // 缺陷检测器初始化（支持batch推理）
      defect_detector_config_ = TrtDetYamlParser(model_param.config_path[0]);
      SHDINFO << "缺陷检测器配置: \n" << defect_detector_config_.String() << std::endl;
      
      defect_detector_ = std::make_shared<TrtYOLOV8Det>();
      SHDINFO << "正在加载模型..." << std::endl;
      defect_detector_->LoadModel(model_param.model_path[0]);
      defect_detector_->SetUp(model_param);
      SHDINFO << "正在初始化IO..." << std::endl;
      defect_detector_->InitIO();
      SHDINFO << "缺陷检测器初始化完成" << std::endl;
      
      // 缺陷检测预处理算子（支持多ROI batch处理）
      Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROIParam defect_op_param;
      defect_op_param.dst_height = defect_detector_config_.opt.input_opt.height;
      defect_op_param.dst_width = defect_detector_config_.opt.input_opt.width;
      defect_op_param.pad_value = 114;
      defect_op_param.means = {0.f, 0.f, 0.f};
      defect_op_param.stds = {255.f, 255.f, 255.f};
      defect_detector_op_.SetParam(std::make_shared<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROIParam>(defect_op_param));
      
      SHDINFO << "预处理算子配置: 目标尺寸=" << defect_op_param.dst_width << "x" << defect_op_param.dst_height << std::endl;
    }
  }
  
  // 初始化输入张量
  SHDINFO << "正在初始化输入张量..." << std::endl;
  input_tensor_mat_.SetData({1, 4096, 4096, 3}, SHDeploy::DataType::INT8, 
                           SHDeploy::LayoutType::BHWC, SHDeploy::Device::CUDA, true, -1);
  SHDINFO << "输入张量初始化完成: 4096x4096x3" << std::endl;
  
  SHDINFO << "\n=== 陶瓷检测器初始化完成 ===" << std::endl;
  return true;
}

bool Ceramic::Process(const PredictorInput input) {
  SHDINFO << "\n=== 开始处理输入图像 ===" << std::endl;
  SHDINFO << "输入图像尺寸: " << input.img.cols << "x" << input.img.rows << std::endl;
  SHDINFO << "图像通道数: " << input.img.channels() << std::endl;
  SHDINFO << "图像数据类型: " << input.img.type() << std::endl;
  
  // 获取输入图像尺寸
  input_shape_list_.clear();
  input_shape_list_.emplace_back(std::pair<int, int>(input.img.rows, input.img.cols));
  
  // 将图像数据拷贝到GPU
  SHDINFO << "正在将图像数据拷贝到GPU..." << std::endl;
  input_tensor_mat_.CopyFromMat(input.img, SHDeploy::Device::CUDA, true, stream_, -1);
  SHDINFO << "图像数据拷贝完成" << std::endl;
  
  // 第一阶段：直接网格分割整张图像
  SHDINFO << "\n=== 第一阶段：网格分割 ===" << std::endl;
  grid_rois_.clear();
  if (!GridSplitWholeImage(input.img.cols, input.img.rows, grid_rois_)) {
    SHDERROR << "Failed to split image into grids" << std::endl;
    return false;
  }
  
  // 第二阶段：逐个网格缺陷检测
  SHDINFO << "\n=== 第二阶段：逐个网格缺陷检测 ===" << std::endl;
  if (!grid_rois_.empty()) {
    if (!BatchInferGridROIs(grid_rois_)) {
      SHDERROR << "Failed to infer grid ROIs" << std::endl;
      return false;
    }
  } else {
    SHDWARNING << "网格列表为空，跳过推理" << std::endl;
  }
  
  SHDINFO << "\n=== 图像处理完成 ===" << std::endl;
  return true;
}

bool Ceramic::Process(const BatchPredictorInput batch_input) {
  // 暂时不支持batch输入
  SHDERROR << "Batch input not supported for Ceramic solution yet" << std::endl;
  return false;
}

bool Ceramic::GetRes(CustomPredictorOutput& res) {
  res.det_res.clear();
  
  // 添加缺陷检测结果
  res.det_res["defect_detector"].push_back(defect_det_res_);
  
  // 添加网格信息（用于调试和可视化）
  DetPredictorOutput grid_info;
  for (const auto& grid_roi : grid_rois_) {
    DetInstance grid_inst;
    grid_inst.x = grid_roi.roi.x;
    grid_inst.y = grid_roi.roi.y;
    grid_inst.w = grid_roi.roi.width;
    grid_inst.h = grid_roi.roi.height;
    grid_inst.score = 1.0f;
    grid_inst.id = grid_roi.grid_row * actual_grid_cols_ + grid_roi.grid_col;
    grid_info.instances.push_back(grid_inst);
  }
  res.det_res["grid_info"].push_back(grid_info);
  
  // 添加网格配置信息
  DetPredictorOutput grid_config;
  DetInstance config_inst;
  config_inst.x = actual_grid_rows_;      // 实际使用的行数
  config_inst.y = actual_grid_cols_;      // 实际使用的列数
  config_inst.w = input_shape_list_[0].second;  // 原图宽度
  config_inst.h = input_shape_list_[0].first;   // 原图高度
  config_inst.score = option_.grid_overlap_percent / 100.0f;  // 重叠百分比
  config_inst.id = grid_rois_.size();     // 实际生成的网格数量
  grid_config.instances.push_back(config_inst);
  res.det_res["grid_config"].push_back(grid_config);
  
  return true;
}

bool Ceramic::GetBatchRes(std::vector<CustomPredictorOutput>& res) {
  // 暂时不支持批量结果
  return false;
}

int Ceramic::CalculateOptimalGridSize(int img_width, int img_height, int& actual_rows, int& actual_cols) {
  actual_rows = option_.grid_rows;
  actual_cols = option_.grid_cols;
  
  if (!option_.auto_adjust_grid) {
    return 0;  // 使用配置的固定值
  }
  
  // 自动调整网格大小，确保tile不会太小
  while (true) {
    int tile_width = img_width / actual_cols;
    int tile_height = img_height / actual_rows;
    
    if (tile_width >= option_.min_tile_size && tile_height >= option_.min_tile_size) {
      break;  // 尺寸合适
    }
    
    // 如果tile太小，减少网格数量
    if (tile_width < option_.min_tile_size && actual_cols > 1) {
      actual_cols--;
    }
    if (tile_height < option_.min_tile_size && actual_rows > 1) {
      actual_rows--;
    }
    
    // 防止无限循环
    if (actual_rows == 1 && actual_cols == 1) {
      break;
    }
  }
  
  SHDINFO << "Auto-adjusted grid from " << option_.grid_rows << "x" << option_.grid_cols 
          << " to " << actual_rows << "x" << actual_cols << " (tile size: " 
          << img_width/actual_cols << "x" << img_height/actual_rows << ")" << std::endl;
  
  return actual_rows * actual_cols;
}

bool Ceramic::GridSplitWholeImage(int img_width, int img_height, std::vector<GridROI>& grid_rois) {
  grid_rois.clear();
  
  // 计算最优网格配置
  int optimal_rows, optimal_cols;
  CalculateOptimalGridSize(img_width, img_height, optimal_rows, optimal_cols);
  
  actual_grid_rows_ = optimal_rows;
  actual_grid_cols_ = optimal_cols;
  
  SHDINFO << "Using optimal grid: " << optimal_rows << "x" << optimal_cols 
          << " for image " << img_width << "x" << img_height << std::endl;
  
  // 计算基础网格尺寸（不含重叠）
  int base_grid_width = img_width / optimal_cols;
  int base_grid_height = img_height / optimal_rows;
  
  // 计算重叠像素数（基于百分比）
  int overlap_width = base_grid_width * option_.grid_overlap_percent / 100;
  int overlap_height = base_grid_height * option_.grid_overlap_percent / 100;
  
  // 计算实际网格尺寸（含重叠）
  int actual_grid_width = base_grid_width + overlap_width;
  int actual_grid_height = base_grid_height + overlap_height;
  
  SHDINFO << "Grid size: " << actual_grid_width << "x" << actual_grid_height 
          << " (overlap: " << option_.grid_overlap_percent << "%)" << std::endl;
  
  cv::Rect parent_roi(0, 0, img_width, img_height);
  
  // 生成网格
  for (int row = 0; row < optimal_rows; ++row) {
    for (int col = 0; col < optimal_cols; ++col) {
      GridROI grid_roi;
      
      // 计算网格在原图中的位置
      int start_x = col * base_grid_width - overlap_width / 2;
      int start_y = row * base_grid_height - overlap_height / 2;
      
      // 边界检查
      start_x = std::max(0, start_x);
      start_y = std::max(0, start_y);
      
      int end_x = start_x + actual_grid_width;
      int end_y = start_y + actual_grid_height;
      
      // 处理右边界和下边界
      end_x = std::min(img_width, end_x);
      end_y = std::min(img_height, end_y);
      
      // 如果是最后一行/列，确保覆盖到边界（但要避免超出图像边界）
      if (col == optimal_cols - 1) {
        end_x = img_width;
      }
      if (row == optimal_rows - 1) {
        end_y = img_height;
      }
      
      // 最终边界检查，确保网格不超出图像边界
      end_x = std::min(img_width, end_x);
      end_y = std::min(img_height, end_y);
      
      grid_roi.roi = cv::Rect(start_x, start_y, end_x - start_x, end_y - start_y);
      grid_roi.grid_row = row;
      grid_roi.grid_col = col;
      grid_roi.tile_id = row * optimal_cols + col;
      
      // 添加详细的网格信息日志
      SHDINFO << "  网格[" << row << "," << col << "] ID:" << grid_roi.tile_id 
              << " 位置:(" << start_x << "," << start_y << ") 尺寸:(" 
              << (end_x - start_x) << "x" << (end_y - start_y) << ")" << std::endl;
      
      grid_rois.push_back(grid_roi);
    }
  }
  
  SHDINFO << "Generated " << grid_rois.size() << " grid tiles with " 
          << option_.grid_overlap_percent << "% overlap" << std::endl;
  
  return true;
}

bool Ceramic::BatchInferGridROIs(const std::vector<GridROI>& grid_rois) {
  if (grid_rois.empty()) {
    SHDINFO << "=== 网格列表为空，跳过推理 ===" << std::endl;
    return true;
  }
  
  SHDINFO << "=== 开始逐个网格推理 ===" << std::endl;
  SHDINFO << "总共需要处理 " << grid_rois.size() << " 个网格" << std::endl;
  
  // 清空之前的结果
  defect_det_res_.instances.clear();
  
  // 逐个处理每个网格
  for (size_t grid_idx = 0; grid_idx < grid_rois.size(); ++grid_idx) {
    const GridROI& grid_roi = grid_rois[grid_idx];
    
    SHDINFO << "\n--- 处理网格 " << (grid_idx + 1) << "/" << grid_rois.size() << " ---" << std::endl;
    SHDINFO << "网格位置: (" << grid_roi.roi.x << "," << grid_roi.roi.y 
            << ") 尺寸: " << grid_roi.roi.width << "x" << grid_roi.roi.height << std::endl;
    SHDINFO << "网格索引: 行" << grid_roi.grid_row << " 列" << grid_roi.grid_col << std::endl;
    
    // 准备单个ROI数据
    std::vector<Op::ROI> single_roi_list;
    Op::ROI roi;
    roi.min_x = grid_roi.roi.x;
    roi.min_y = grid_roi.roi.y;
    roi.max_x = grid_roi.roi.x + grid_roi.roi.width;
    roi.max_y = grid_roi.roi.y + grid_roi.roi.height;
    single_roi_list.push_back(roi);
    
    SHDINFO << "ROI坐标: min(" << roi.min_x << "," << roi.min_y 
            << ") max(" << roi.max_x << "," << roi.max_y << ")" << std::endl;
    
    // 执行单个网格推理
    auto op_param = std::dynamic_pointer_cast<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROIParam>(
        defect_detector_op_.GetParam());
    op_param->SetROIs(single_roi_list);
    
    SHDINFO << "开始执行模型推理..." << std::endl;
    defect_detector_op_.Run(input_tensor_mat_, defect_detector_->GetInputTensors()[0].GetSHDTensor(), stream_);
    defect_detector_->GetContext()->enqueueV3(stream_);
    
    // 同步等待推理完成
    cudaStreamSynchronize(stream_);
    SHDINFO << "模型推理完成" << std::endl;
    
    // 获取单个网格的检测结果
    DetPredictorOutput single_grid_res;
    if (GetSingleGridDefectDetRes(single_grid_res, grid_roi, grid_idx)) {
      SHDINFO << "网格 " << (grid_idx + 1) << " 检测到 " << single_grid_res.instances.size() << " 个缺陷" << std::endl;
      
      // 将结果添加到总结果中
      for (const auto& inst : single_grid_res.instances) {
        defect_det_res_.instances.push_back(inst);
      }
    } else {
      SHDERROR << "获取网格 " << (grid_idx + 1) << " 检测结果失败" << std::endl;
    }
  }
  
  SHDINFO << "\n=== 逐个网格推理完成 ===" << std::endl;
  SHDINFO << "总共检测到 " << defect_det_res_.instances.size() << " 个缺陷" << std::endl;
  
  return true;
}

bool Ceramic::GetDefectDetRes(DetPredictorOutput& res) {
  // 这个方法现在只是返回已经处理好的结果
  res = defect_det_res_;
  return true;
}

bool Ceramic::GetSingleGridDefectDetRes(DetPredictorOutput& res, const GridROI& grid_roi, size_t grid_idx) {
  // 获取缺陷检测器输出
  for (auto &out_tensor : defect_detector_->GetOutputTensors()) {
    out_tensor.To(SHDeploy::Device::CPU, stream_);
  }
  
  res.instances.clear();
  
  // 获取LetterBox变换参数
  auto op_param = std::dynamic_pointer_cast<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxByMultiROIParam>(
      defect_detector_op_.GetParam());
  
  // 获取当前网格的变换参数
  float scale = op_param->scales[0];  // 当前网格的缩放比例
  float offset_x = op_param->offset_xs[0];  // X方向偏移
  float offset_y = op_param->offset_ys[0];  // Y方向偏移
  
  // 获取输出数据
  int* det_num = static_cast<int*>(defect_detector_->GetOutputTensors()[0].HostData());
  
  SHDINFO << "--- 解析网格 " << (grid_idx + 1) << " 检测结果 ---" << std::endl;
  SHDINFO << "检测数量: " << det_num[0] << std::endl;
  SHDINFO << "置信度阈值: " << option_.defect_conf_threshold << std::endl;
  SHDINFO << "LetterBox参数: scale=" << scale << " offset_x=" << offset_x << " offset_y=" << offset_y << std::endl;
  float* bboxes = static_cast<float*>(defect_detector_->GetOutputTensors()[1].HostData());
  float* scores = static_cast<float*>(defect_detector_->GetOutputTensors()[2].HostData());
  int* classes = static_cast<int*>(defect_detector_->GetOutputTensors()[3].HostData());
  
  int tile_defects = 0;
  for (int i = 0; i < det_num[0]; ++i) {
    float score = scores[i];
    SHDINFO << "目标 " << (i + 1) << ": 置信度=" << std::fixed << std::setprecision(6) << score;
    
    if (score < option_.defect_conf_threshold) {
      SHDINFO << " (低于阈值，跳过)" << std::endl;
      continue;
    }
    SHDINFO << " (通过阈值)" << std::endl;
    
    DetInstance ins;
    
    // 获取模型输出的原始坐标（在LetterBox后的1440x1440图像中）
    float model_x0 = bboxes[i * 4];
    float model_y0 = bboxes[i * 4 + 1];
    float model_x1 = bboxes[i * 4 + 2];
    float model_y1 = bboxes[i * 4 + 3];
    
    SHDINFO << "  模型输出坐标: (" << model_x0 << "," << model_y0 << "," << model_x1 << "," << model_y1 << ")" << std::endl;
    
    // 反向LetterBox变换：从模型输出坐标变换到ROI坐标
    float roi_x0 = (model_x0 - offset_x) / scale;
    float roi_y0 = (model_y0 - offset_y) / scale;
    float roi_x1 = (model_x1 - offset_x) / scale;
    float roi_y1 = (model_y1 - offset_y) / scale;
    
    SHDINFO << "  ROI内坐标: (" << roi_x0 << "," << roi_y0 << "," << roi_x1 << "," << roi_y1 << ")" << std::endl;
    
    // 映射到原图坐标
    float abs_x0 = grid_roi.roi.x + roi_x0;
    float abs_y0 = grid_roi.roi.y + roi_y0;
    float abs_x1 = grid_roi.roi.x + roi_x1;
    float abs_y1 = grid_roi.roi.y + roi_y1;
    
    SHDINFO << "  原图坐标: (" << abs_x0 << "," << abs_y0 << "," << abs_x1 << "," << abs_y1 << ")" << std::endl;
    
    // 边界检查 - 使用实际图像尺寸
    auto shape = input_tensor_mat_.Shape();
    int ori_w = static_cast<int>(shape[2]);  // 实际图像宽度
    int ori_h = static_cast<int>(shape[1]);  // 实际图像高度
    
    SHDINFO << "  原图尺寸: " << ori_w << "x" << ori_h << std::endl;
    
    // 确保坐标在有效范围内
    abs_x0 = std::max(std::min(abs_x0, (float)(ori_w - 1)), 0.f);
    abs_y0 = std::max(std::min(abs_y0, (float)(ori_h - 1)), 0.f);
    abs_x1 = std::max(std::min(abs_x1, (float)(ori_w - 1)), 0.f);
    abs_y1 = std::max(std::min(abs_y1, (float)(ori_h - 1)), 0.f);
    
    // 确保宽度和高度为正数
    float width = abs_x1 - abs_x0;
    float height = abs_y1 - abs_y0;
    
    // 如果尺寸太小，设置最小尺寸
    if (width < 1.0f) width = 1.0f;
    if (height < 1.0f) height = 1.0f;
    
    ins.score = score;
    ins.id = classes[i];
    ins.x = abs_x0;
    ins.y = abs_y0;
    ins.w = width;
    ins.h = height;
    
    res.instances.push_back(ins);
    tile_defects++;
    
    SHDINFO << "  ✓ 缺陷 " << tile_defects << ": 最终坐标(" << (int)abs_x0 << "," << (int)abs_y0
            << ") 尺寸(" << (int)ins.w << "x" << (int)ins.h << ") 置信度="
            << std::fixed << std::setprecision(3) << score << " 类别=" << ins.id << std::endl;
  }
  
  if (tile_defects == 0) {
    SHDINFO << "  ✓ 该网格区域无缺陷" << std::endl;
  }
  
  return true;
}

// 移除了MapGridResultsToOriginal方法，坐标映射直接在GetDefectDetRes中处理

// 注册陶瓷检测solution
REGISTER_SOLUTIONMODEL("Ceramic", Ceramic);

} // namespace Solution
} // namespace SHDeploy
