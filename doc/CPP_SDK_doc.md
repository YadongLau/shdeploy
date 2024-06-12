# C++ SHDeploy AI推理SDK 文档

# C++ 接口调用使用文档

## 概述

本文档描述了如何使用`SHDeploy`命名空间中的`SHDeployInfer`类进行深度学习模型的推理。

## 基础环境

*   OpenCV4.8.0
    

## 接口列表

### 类和结构体定义

*   `SHDeployInfer`：推理类，用于模型加载、推理和结果获取。
    
*   `PredictorParam`：推理参数，包含模型名称、模型路径和配置路径。
    
*   `PredictorInput`：单张图片输入和阈值（对语义分割任务有效）参数。
    
*   `PredictorBatchInput`：批量图片输入。
    
*   `ClsPredictorOutput`：分类推理输出。
    
*   `DetInstance`：检测推理输出的单个实例。
    
*   `InsSegInstance`：实例分割推理输出的单个实例。
    
*   `SegPredictorOutput`：语义分割推理输出。
    
*   `DetPredictorOutput`：检测推理输出。
    
*   `InsSegPredictiorOutput`：实例分割推理输出。
    

### 构造函数和析构函数

*   `SHDeployInfer()`：构造函数，创建一个推理对象。
    
*   `~SHDeployInfer()`：析构函数，释放资源。
    

### 删除拷贝构造和拷贝复制

*   `SHDeployInfer(const SHDeployInfer&) = delete`
    
*   `SHDeployInfer& operator=(const SHDeployInfer&) = delete`
    

### 成员函数

*   `bool SetUp(const PredictorParam& param)`：初始化推理环境，加载模型和配置。
    
*   `bool Process(const PredictorInput input)`：对单张图片进行推理。
    
*   `bool Process(const BatchPredictorInput batch_input)`：对一批图片进行推理。
    
*   `bool GetRes(ClsPredictorOutput& res)`：获取分类推理结果。
    
*   `bool GetRes(SegPredictorOutput& res)`：获取语义分割推理结果。
    
*   `bool GetRes(DetPredictorOutput& res)`：获取检测推理结果。
    
*   `bool GetRes(InsSegPredictiorOutput& res)`：获取实例分割推理结果。
    
*   `bool GetBatchRes(std::vector<ClsPredictorOutput>& res)`：批量获取分类推理结果。
    
*   `bool GetBatchRes(std::vector<SegPredictorOutput>& res)`：批量获取语义分割推理结果。
    
*   `bool GetBatchRes(std::vector<DetPredictorOutput>& res)`：批量获取检测推理结果。
    
*   `bool GetBatchRes(std::vector<InsSegPredictiorOutput>& res)`：批量获取实例分割推理结果。
    

## 支持的硬件及模型列表

### Nvidia GPU:

*   **TRT\_GeneralCls : 通用分类接口**
    
*   **TRT\_GeneralSeg** **: 通用语义分割接口**
    
*   **TRT\_YOLOV5Det : YOLOv5目标检测**
    
*   **TRT\_YOLOV8Det : YOLOv8目标检测**
    

> **TRT\_\* 接口模型初次加载.onnx模型后需要一段初始化时间（几分钟）会生成.trt模型，下次加载.trt模型即可，**

### Intel :

### 瑞芯微 :

### 算能TPU:

## 配置文件说明：

    input:
      width: 512
      height: 512
      batch_size: 1
      means:
       - 0
       - 0
       - 0
      stds:
       - 1
       - 1
       - 1
    model:
      class_num: 1
    trt:
      pinned_memory: true
      quant: 0
      workspace_size: 30
      min_batch_size: 1
      opt_batch_size: 1
      max_batch_size: 1
    

    input:
      width: 512
      height: 512
      batch_size: 1
      means:
       - 0
       - 0
       - 0
      stds:
       - 1
       - 1
       - 1
    model:
      class_num: 1
      max_bbox_num: 50
      nms_threshold: 0.5
      bbox_threshold: 0.05
    trt:
      pinned_memory: true
      quant: 0
      workspace_size: 30
      min_batch_size: 1
      opt_batch_size: 1
      max_batch_size: 1
    

## 示例代码

### 分类

    #include <SHDeploy/SHDeployInfer.h>
    #include <opencv2/opencv.hpp>
    #include <iostream>
    
    int main() {
        // 创建推理对象
        SHDeploy::SHDeployInfer infer;
    
        // 设置推理参数
        SHDeploy::PredictorParam param;
        param.model_name = "TRT_GeneralCls";
        param.config_path.push_back("path/to/config/config.yaml");
        param.model_path.push_back("path/to/model/model.");
    
        // 准备输入图片
        SHDeploy::PredictorInput input;
        input.img = cv::imread("path/to/image/test.jpg");
    
        // 初始化推理环境
        infer.SetUp(param);
    
        // 进行推理
        SHDeploy::ClsPredictorOutput res;
        infer.SetUp(param);
        infer.Process(input);
        infer.GetRes(res);
    
        std::cout << "res : id:" << res.id << " score :" << res.score << std::endl;
    
        getchar();
        return 0;
    }

### 语义分割

    #include <SHDeploy/SHDeployInfer.h>
    #include <opencv2/opencv.hpp>
    #include <iostream>
    
    int main() {
        // 创建推理对象
        SHDeploy::SHDeployInfer infer;
    
        // 设置推理参数
        SHDeploy::PredictorParam param;
        param.model_name = "TRT_GeneralSeg";
        param.config_path.push_back("path/to/config/config.yaml");
        param.model_path.push_back("path/to/model/model.");
    
        // 准备输入图片
        SHDeploy::PredictorInput input;
        input.img = cv::imread("path/to/image/test.jpg");
    
        // 初始化推理环境
        infer.SetUp(param);
    
        // 进行推理
        SHDeploy::SegPredictorOutput res;
        infer.SetUp(param);
        infer.Process(input);
        infer.GetRes(res);
    
        // 可视化推理结果
        for (int i = 0; i < res.mask.size(); ++i) {
          cv::imwrite("seg_vis_" + std::to_string(i) + ".jpg", res.mask[i] * 100);
        }
        getchar();
        return 0;
    }

### 目标检测

    #include <SHDeploy/SHDeployInfer.h>
    #include <opencv2/opencv.hpp>
    #include <iostream>
    
    int main() {
        // 创建推理对象
        SHDeploy::SHDeployInfer infer;
    
        // 设置推理参数
        SHDeploy::PredictorParam param;
        param.model_name = "TRT_YOLOV8Det";
        param.config_path.push_back("path/to/config/config.yaml");
        param.model_path.push_back("path/to/model/model.");
    
        // 准备输入图片
        SHDeploy::PredictorInput input;
        input.img = cv::imread("path/to/image/test.jpg");
    
        // 初始化推理环境
        infer.SetUp(param);
    
        // 进行推理
        SHDeploy::DetPredictorOutput res;
        infer.SetUp(param);
        infer.Process(input);
        infer.GetRes(res);
    
        // 可视化推理结果
        auto vis_img = input.img.clone();
        for (auto& bbox : res.instances) {
            cv::rectangle(vis_img, cv::Rect{bbox.x, bbox.y, bbox.w, bbox.h},
                          cv::Scalar(0, 255, 0), 1);
            cv::putText(vis_img, std::to_string(bbox.id) + ":" + std::to_string(bbox.score),
                        cv::Point(bbox.x, bbox.y), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 255, 0), 1);
        }
        cv::imwrite("vis.jpg", vis_img);
    
        getchar();
        return 0;
    }