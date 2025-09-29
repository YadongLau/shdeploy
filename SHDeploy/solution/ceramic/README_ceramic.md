# Ceramic Solution 陶瓷缺陷检测

## 概述

陶瓷缺陷检测Solution是一个专门用于大尺寸陶瓷表面缺陷检测的解决方案，采用分阶段检测策略实现高精度检测。

**模型需求**: 2个 | **检测策略**: 网格分割 | **batch支持**: 2×2=4个tile | **注册名**: "Ceramic"

## 检测流程

```
输入大图 → 陶瓷区域检测 → 3×3网格分割 → 批量缺陷检测 → 结果映射融合 → 输出结果
```

### 第一阶段：陶瓷区域检测
- 使用YOLO检测器定位图像中的陶瓷区域
- 支持多个陶瓷区域同时检测
- 可配置置信度阈值过滤低质量检测

### 第二阶段：网格分割
- 将每个陶瓷区域均匀分割成2×2的4个子区域（可配置）
- 支持自定义网格行列数
- 智能处理边界情况，确保完整覆盖

### 第三阶段：批量缺陷检测  
- 将所有网格子区域打包成batch进行推理
- 利用GPU并行计算能力，提升检测效率
- 支持最大4个子区域的批量处理（2x2配置）

### 第四阶段：结果映射
- 将网格内的检测结果映射回原始大图坐标
- 自动处理坐标变换和边界检查
- 支持多种缺陷类型的分类结果

## 配置说明

### Solution配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| grid_rows | int | 2 | 网格行数 |
| grid_cols | int | 2 | 网格列数 |
| grid_overlap_pixel | int | 20 | 网格重叠像素 |
| region_conf_threshold | float | 0.5 | 陶瓷区域检测阈值 |
| defect_conf_threshold | float | 0.3 | 缺陷检测阈值 |

## 模型需求

| 模型名称 | 类型 | 功能 | 输入要求 | 输出 |
|---------|------|------|----------|------|
| `region_detector` | 检测模型 | 陶瓷区域定位 | 640×640×3 | 区域边界框 |
| `defect_detector` | 检测模型 | 缺陷检测 | 512×512×3 | 缺陷边界框 |

## 目录结构要求

```
project/
├── ceramic_detection_config.yaml              # 主配置文件
└── models/
    ├── region_detector_model/                  # 区域检测模型目录
    │   ├── config.yaml                        # 区域检测配置
    │   ├── model.trt (或 model.onnx)          # 模型文件
    │   └── ...
    └── defect_detector_model/                  # 缺陷检测模型目录
        ├── config.yaml                        # 缺陷检测配置
        ├── model.trt (或 model.onnx)          # 模型文件
        └── ...
```

### 各模型配置文件

#### 1. 区域检测配置 (region_detector_model/config.yaml)
```yaml
model:
  name: "yolov8_ceramic_region"
  input:
    height: 640
    width: 640
    channels: 3
  output:
    max_det: 100
  conf_threshold: 0.5
  iou_threshold: 0.5
```

#### 2. 缺陷检测配置 (defect_detector_model/config.yaml)
```yaml
model:
  name: "yolov8_ceramic_defect"
  input:
    height: 512
    width: 512
    channels: 3
  output:
    max_det: 50
  conf_threshold: 0.3
  iou_threshold: 0.4
  batch_size: 4  # 支持2x2=4个tile batch推理
```

## 使用示例

### C++代码示例

```cpp
#include "SHDeploy/solution/solution_infer.h"

// 创建陶瓷检测Solution
SHDeploy::Solution::SolutionInfer ceramic_infer("Ceramic");

// 设置配置
PredictorParam param;
param.config_path.push_back("ceramic_detection_config.yaml");
ceramic_infer.SetUp(param);

// 处理图像
PredictorInput input;
input.input_mat = cv::imread("ceramic_image.jpg");
ceramic_infer.Process(input);

// 获取结果
CustomPredictorOutput result;
ceramic_infer.GetRes(result);

// 访问检测结果
auto& region_results = result.det_res["region_detector"][0];
auto& defect_results = result.det_res["defect_detector"][0];
auto& grid_info = result.det_res["grid_info"][0];
```

### 配置文件示例

```yaml
solution:
  grid_rows: 2
  grid_cols: 2
  grid_overlap_pixel: 20
  region_conf_threshold: 0.5
  defect_conf_threshold: 0.3
  model_dir:
    region_detector: "/path/to/ceramic_region_model"
    defect_detector: "/path/to/ceramic_defect_model"
```

## 性能特点

### 优势
- **高效批处理**：利用batch推理减少GPU调用开销
- **自适应网格**：根据陶瓷区域大小智能分割
- **精确映射**：自动处理坐标变换，确保结果准确性
- **灵活配置**：支持多种参数调整，适应不同场景

### 适用场景
- 大尺寸陶瓷瓦片检测
- 陶瓷表面裂纹、污点、缺块检测
- 工业质检流水线
- 建筑材料质量控制

## 输出结果

检测结果包含三部分：

1. **region_detector**: 陶瓷区域检测结果
   - instances: DetInstance列表
   - 每个实例包含边界框、置信度、类别ID

2. **defect_detector**: 缺陷检测结果
   - instances: DetInstance列表  
   - 坐标已映射到原图坐标系
   - 包含缺陷类型分类信息

3. **grid_info**: 网格分割信息（调试用）
   - instances: 网格区域边界框
   - 用于可视化和调试网格分割效果

## 注意事项

1. **内存使用**: 大图处理需要足够的GPU内存
2. **网格尺寸**: 确保分割后的网格不小于64×64像素
3. **模型兼容**: 两个检测模型都必须是YOLO格式
4. **批处理限制**: 当前最大支持4个网格的batch推理
5. **坐标精度**: 坐标映射时会进行边界检查，确保结果在图像范围内

## 扩展建议

- 支持更大的网格配置（如3×3、5×5）
- 添加重叠区域的NMS处理
- 支持多尺度检测策略
- 增加检测结果的置信度校准
