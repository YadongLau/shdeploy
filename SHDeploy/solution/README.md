# SHDeploy Solutions 解决方案概览

## 📋 已注册的Solutions

| Solution名称 | 模型数量 | 检测对象 | 核心算法 | 状态 |
|-------------|----------|----------|----------|------|
| [Chopsticks](./chopsticks/README.md) | 3个 | 筷子缺陷 | 分割+滑动窗口 | ✅ 已实现 |
| [Ceramic](./ceramic/README_ceramic.md) | 2个 | 陶瓷缺陷 | 区域检测+网格分割 | ✅ 已实现 |

## 🏗️ Solution架构设计

### 工厂模式注册
```cpp
// 注册新solution
REGISTER_SOLUTIONMODEL("SolutionName", SolutionClass);

// 使用solution
SHDeploy::Solution::SolutionInfer infer("SolutionName");
```

### 统一接口
所有solution都继承 `SolutionInferImpl` 基类：
```cpp
class SolutionInferImpl {
    virtual bool SetUp(const PredictorParam& param);
    virtual bool Process(const PredictorInput input);
    virtual bool GetRes(CustomPredictorOutput& res);
};
```

### 分层配置结构
```
主配置文件 (solution_config.yaml)
├── Solution级别参数 (grid_rows, slide_patch_num等)
└── 模型目录映射 (model_dir)
    ├── model1: "/path/to/model1_dir"
    ├── model2: "/path/to/model2_dir"  
    └── ...

每个模型目录下:
├── config.yaml      # 模型专用配置
├── model.trt        # TensorRT模型文件
└── model.onnx       # ONNX模型文件(备选)
```

## 📚 Solution详细信息

### 🥢 Chopsticks (筷子检测)

**核心特点**：
- **检测策略**：分割→头尾→缺陷的3阶段pipeline
- **分割算法**：滑动窗口策略，适合条状物体
- **模型数量**：3个（分割、头尾检测、缺陷检测）
- **batch支持**：支持5个滑动窗口batch推理

**配置参数**：
```yaml
solution:
  slide_patch_num: 5        # 滑动窗口数量
  slide_overlap_pixel: 20   # 窗口重叠像素
  model_dir:
    seg_chopsticks: "/path/to/seg_model"
    head_tail_det: "/path/to/head_tail_model"  
    defect_det: "/path/to/defect_model"
```

**适用场景**：筷子、木条、铅笔等长条状物体的缺陷检测

### 🏺 Ceramic (陶瓷检测)

**核心特点**：
- **检测策略**：区域检测→网格分割→批量缺陷检测的4阶段pipeline
- **分割算法**：网格分割策略，适合大面积平面物体
- **模型数量**：2个（区域检测、缺陷检测）
- **batch支持**：支持2×2=4个网格tile的batch推理

**配置参数**：
```yaml
solution:
  grid_rows: 2                      # 网格行数(可配置1-N)
  grid_cols: 2                      # 网格列数(可配置1-N)
  grid_overlap_pixel: 20            # 网格重叠像素
  region_conf_threshold: 0.5        # 区域检测阈值
  defect_conf_threshold: 0.3        # 缺陷检测阈值
  model_dir:
    region_detector: "/path/to/region_model"
    defect_detector: "/path/to/defect_model"
```

**适用场景**：陶瓷、瓷砖、玻璃等大面积平面物体的缺陷检测

## 🛠️ 开发新Solution指南

### 步骤1：继承基类
```cpp
class NewSolution : public SolutionInferImpl {
public:
    bool SetUp(const PredictorParam& param) override;
    bool Process(const PredictorInput input) override;
    bool GetRes(CustomPredictorOutput& res) override;
};
```

### 步骤2：添加配置支持
在 `solution_option.h` 中添加：
```cpp
struct NewSolutionOption {
    // 你的配置参数
    std::map<std::string, std::string> model_dir;
    std::string String() { /* ... */ }
};

class NewSolutionYamlParser : public _BaseYamlParser<NewSolutionOption> {
    // YAML解析逻辑
};
```

### 步骤3：注册Solution
```cpp
REGISTER_SOLUTIONMODEL("NewSolution", NewSolution);
```

### 步骤4：更新构建配置
在 `cmake/solution.cmake` 中添加：
```cmake
file(GLOB SOLUTION_NEWSOLUTION_SOURCES
    "${SOLUTION_DIR}/newsolution/*.cpp"
)
list(APPEND SRC_ALL ${SOLUTION_NEWSOLUTION_SOURCES})
```

### 步骤5：创建文档
创建 `SHDeploy/solution/newsolution/README.md`，包含：
- 功能概述和检测流程
- 模型需求和配置说明  
- 目录结构要求
- 使用示例代码
- 适用场景说明

## 🔍 快速查看Solution信息

### 方法1：查看README文档
```bash
# 查看特定solution
cat SHDeploy/solution/chopsticks/README.md
cat SHDeploy/solution/ceramic/README_ceramic.md

# 查看solution概览
cat SHDeploy/solution/README.md
```

### 方法2：使用分析工具
```bash
# 安装Python分析工具
python tools/list_solutions.py

# 快速查看指定solution
python tools/list_solutions.py --quick Chopsticks
python tools/list_solutions.py --quick Ceramic
```

### 方法3：代码中的标准化注释
每个solution头文件都包含标准化注释：
```cpp
/*
Solution: SolutionName
Models: N个
  - model1: 功能描述
  - model2: 功能描述
Config: solution_config.yaml
Usage: SolutionInfer("SolutionName")
Directory: SHDeploy/solution/solutionname/
*/
```

## 📊 Solution对比

| 特性 | Chopsticks | Ceramic | 备注 |
|------|------------|---------|------|
| **检测对象** | 条状物体 | 面状物体 | 不同的物理特征 |
| **分割策略** | 滑动窗口 | 网格分割 | 适应不同形状 |
| **检测阶段** | 3阶段 | 4阶段 | 复杂度不同 |
| **模型数量** | 3个 | 2个 | 根据需求确定 |
| **batch大小** | 5个窗口 | 4个网格 | 并行处理能力 |
| **配置复杂度** | 中等 | 简单 | 参数数量不同 |

## 🎯 最佳实践

1. **命名规范**：Solution名称采用PascalCase，目录采用小写
2. **文档标准**：每个solution必须有README文档
3. **配置模板**：提供完整的配置文件示例
4. **测试代码**：提供对应的测试程序
5. **性能基准**：记录典型场景下的性能数据

这样的文档体系确保了项目的可维护性和可扩展性！
