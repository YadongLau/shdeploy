# Chopsticks Solution 筷子缺陷检测

## 概述
筷子缺陷检测Solution是一个专门用于筷子表面缺陷检测的完整解决方案，采用分阶段检测策略实现高精度检测。

## 检测流程

```
输入图像 → 筷子分割 → 滑动窗口切分 → 头尾检测 → 缺陷检测(batch) → 结果融合
```

### 阶段1：筷子区域分割
- 使用分割模型识别图像中的筷子区域
- 生成筷子的mask掩码
- 将mask转换为边界框(BBox)

### 阶段2：头尾检测  
- 对整个筷子区域进行头尾检测
- 识别筷子的头部和尾部位置
- 为后续缺陷检测提供上下文信息

### 阶段3：滑动窗口缺陷检测
- 将筷子区域按滑动窗口策略分割
- 批量检测每个窗口内的缺陷
- 支持多个滑动窗口的并行处理

## 模型需求

| 模型名称 | 类型 | 功能 | 输入要求 | 输出 |
|---------|------|------|----------|------|
| `seg_chopsticks` | 分割模型 | 筷子区域分割 | H×W×3 图像 | 分割mask |
| `head_tail_det` | 检测模型 | 头尾检测 | 640×640×3 | 头尾边界框 |
| `defect_det` | 检测模型 | 缺陷检测 | 512×512×3 | 缺陷边界框 |

## 目录结构要求

```
project/
├── chopsticks_detection_config.yaml          # 主配置文件
└── models/
    ├── seg_chopsticks_model/                  # 分割模型目录
    │   ├── config.yaml                        # 分割模型配置
    │   ├── model.trt (或 model.onnx)          # 模型文件
    │   └── ...
    ├── head_tail_det_model/                   # 头尾检测模型目录
    │   ├── config.yaml                        # 头尾检测配置
    │   ├── model.trt (或 model.onnx)          # 模型文件
    │   └── ...
    └── defect_det_model/                      # 缺陷检测模型目录
        ├── config.yaml                        # 缺陷检测配置
        ├── model.trt (或 model.onnx)          # 模型文件
        └── ...
```

## 配置说明

### 主配置文件 (chopsticks_detection_config.yaml)

```yaml
solution:
  # 滑动窗口参数
  slide_patch_num: 5              # 滑动窗口数量
  slide_overlap_pixel: 20         # 滑动窗口重叠像素数
  
  # 模型路径配置
  model_dir:
    seg_chopsticks: "/path/to/seg_chopsticks_model"     
    head_tail_det: "/path/to/head_tail_det_model"       
    defect_det: "/path/to/defect_det_model"             
```

### 各模型配置文件

#### 1. 分割模型配置 (seg_chopsticks_model/config.yaml)
```yaml
model:
  name: "unet_chopsticks_seg"
  input:
    height: 512
    width: 512
    channels: 3
  output:
    classes: 2  # 背景 + 筷子
```

#### 2. 头尾检测配置 (head_tail_det_model/config.yaml)
```yaml
model:
  name: "yolov8_chopsticks_head_tail"
  input:
    height: 640
    width: 640
    channels: 3
  output:
    max_det: 100
  conf_threshold: 0.5
  iou_threshold: 0.5
```

#### 3. 缺陷检测配置 (defect_det_model/config.yaml)
```yaml
model:
  name: "yolov8_chopsticks_defect"
  input:
    height: 512
    width: 512
    channels: 3
  output:
    max_det: 50
  conf_threshold: 0.3
  iou_threshold: 0.4
  batch_size: 5  # 支持5个滑动窗口batch推理
```

## 使用示例

### C++代码
```cpp
#include "SHDeploy/solution/solution_infer.h"

// 创建筷子检测Solution
SHDeploy::Solution::SolutionInfer chopsticks_infer("Chopsticks");

// 设置配置（只需要主配置文件）
SHDeploy::PredictorParam param;
param.config_path.push_back("chopsticks_detection_config.yaml");
chopsticks_infer.SetUp(param);

// 处理图像
SHDeploy::PredictorInput input;
input.img = cv::imread("chopsticks_image.jpg");
chopsticks_infer.Process(input);

// 获取结果
SHDeploy::CustomPredictorOutput result;
chopsticks_infer.GetRes(result);

// 访问检测结果
auto& seg_results = result.seg_res["seg_chopsticks"];       // 分割结果
auto& head_tail_results = result.det_res["head_tail_det"];  // 头尾检测结果
auto& defect_results = result.det_res["defect_det"];        // 缺陷检测结果
```

## 技术特点

### 核心算法
- **滑动窗口策略**：适合条状物体的缺陷检测
- **多阶段pipeline**：分割→头尾→缺陷的完整流程
- **批量推理**：支持5个滑动窗口的batch处理

### 性能优化
- **算子融合**：预处理算子融合减少内存拷贝
- **CUDA流**：异步GPU计算
- **内存复用**：高效的张量内存管理

### 适用场景
- 筷子质量检测
- 条状木制品缺陷检测
- 类似长条状物体的表面检测

## 输出结果结构

```cpp
CustomPredictorOutput result;
├── seg_res["seg_chopsticks"]     // 分割结果
│   └── vector<SegPredictorOutput> (mask数据)
├── det_res["head_tail_det"]      // 头尾检测结果  
│   └── vector<DetPredictorOutput> (头尾边界框)
├── det_res["defect_det"]         // 缺陷检测结果
│   └── vector<DetPredictorOutput> (缺陷边界框，按滑动窗口分组)
└── det_res["slide_rois"]         // 滑动窗口信息(调试用)
    └── vector<DetPredictorOutput> (窗口位置信息)
```

## 注意事项

1. **模型兼容性**：所有模型必须是TensorRT格式或兼容的ONNX格式
2. **内存需求**：大图处理需要足够的GPU内存
3. **配置依赖**：每个模型目录下必须有独立的config.yaml
4. **路径管理**：确保所有模型路径在主配置文件中正确指定

## 常见问题

**Q: 为什么需要3个模型？**
A: 分阶段检测提高精度，分割确定区域，头尾提供上下文，缺陷做精细检测。

**Q: 可以减少模型数量吗？**  
A: 可以，但会影响检测精度。最少需要2个模型：分割+缺陷检测。

**Q: 滑动窗口参数如何调整？**
A: `slide_patch_num`控制窗口数量，`slide_overlap_pixel`控制重叠度，根据筷子长度和缺陷大小调整。
