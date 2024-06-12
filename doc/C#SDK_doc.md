# C# SHDeploy AI推理SDK 文档

# C# 接口调用使用文档

## 概述

本文档描述了如何使用`SHDeployCS`命名空间中的类进行深度学习模型的推理。

## 环境准备

*   确保已经安装了.NET环境和OpenCV的Sharp版本。
    

## 接口列表

### 枚举定义

*   `ErrorInfo`：定义了推理过程中可能遇到的错误信息。
    
    *       **SUCCESS ： 成功**
        
    *       **FAILED\_INPUT\_FILE, ：配置或模型文件有误**
        
    *       **FAILED\_UNSUPPORT\_MODEL,：不支持的模型**
        
    *       **FAILED\_UNSUPPORT\_HARDWARE,：不支持的硬件**
        
    *       **FAILED\_LOAD\_MODEL,：加载模型有误**
        
    *       **FAILED\_DATA\_NULL,：数据为空**
        
    *       **FAILED\_DATA\_FORMAT,：数据格式有误**
        
    *       **FAILED\_MODEL\_INFER,：模型推理出错**
        
    *       **FAILED\_GET\_RESULT,：获取结果出错**
        
    *       **FAILED\_OTHER：其他错误**
        

### 结构体定义

*   `PredictorConfig`：推理配置参数，包含模型名称、模型路径和配置路径。
    
*   `ClsPredictorOutput`：分类推理输出。
    
*   `DetInstance`：检测推理输出的单个实例。
    
*   `DetPredictorOutput`：目标检测推理输出。
    
*   `SegPredictorOutput`：分割推理输出。
    
*   `InsSegInstance`：实例分割输出的单个实例。
    
*   `InsSegPredictorOutput`：实例分割推理输出。
    

### 类定义

*   `SHCLSPredictor`：分类推理类
    
    *   `Setup` 初始化推理环境，加载模型和配置
        
    *   `Process`**支持BitMap和byte\[\]输入**
        
*   `SHDetPredictor`：目标检测推理类
    
    *   `Setup`初始化推理环境，加载模型和配置    
        
    *   `Process`**支持BitMap和byte\[\]输入**
        
*   `SHSegPredictor`：语义分割推理类
    
    *   `Setup`初始化推理环境，加载模型和配置
        
    *   `Process`支**持BitMap和byte\[\]输入**
        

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

    static void ClsDemo()
    {
        // 创建配置对象并设置参数
        SHDeployCS.PredictorConfig config = new SHDeployCS.PredictorConfig();
        SHDeployCS.SHCLSPredictor cls = new SHDeployCS.SHCLSPredictor();
        config.model_name = "TRT_GeneralCls";
        config.config_paths.Add("path/to/config/config.yaml");
        config.model_paths.Add("path/to/config/model.");
    
        // 设置推理配置
        cls.Setup(config);
    
        // 创建输入图片对象
        Bitmap input = new Bitmap("path/to/image/test.jpg");
        SHDeployCS.ClsPredictorOutput res = new SHDeployCS.ClsPredictorOutput();
        //warm up
        for (int i = 0; i < 10; i++)
        {
            cls.Process(input, ref res);
        }
        int total_num = 100;
        Stopwatch sw = Stopwatch.StartNew();
        // 进行多次推理以评估性能
        for (int i = 0; i <total_num; i++)
        {
            cls.Process(input, ref res);
        }
        sw.Stop();
        Console.WriteLine("Cls total Time: " + sw.ElapsedMilliseconds / (float)(total_num) + "ms");
    
        // 输出结果
        Console.WriteLine("Res : id :" + res.id + " score : " + res.score);
    }

### 语义分割

    static void ClsDemo()
    {
        // 创建配置对象并设置参数
        SHDeployCS.PredictorConfig config = new SHDeployCS.PredictorConfig();
        SHDeployCS.SHSegPredictor cls = new SHDeployCS.SHSegPredictor();
        config.model_name = "TRT_GeneralSeg";
        config.config_paths.Add("path/to/config/config.yaml");
        config.model_paths.Add("path/to/config/model.");
    
        // 设置推理配置
        cls.Setup(config);
    
        // 创建输入图片对象
        Bitmap input = new Bitmap("path/to/image/test.jpg");
        SHDeployCS.SegPredictorOutput res = new SHDeployCS.SegPredictorOutput();
        //warm up
        for (int i = 0; i < 10; i++)
        {
            cls.Process(input, ref res);
        }
        int total_num = 100;
        Stopwatch sw = Stopwatch.StartNew();
        // 进行多次推理以评估性能
        for (int i = 0; i <total_num; i++)
        {
            cls.Process(input, ref res,0.5f);
        }
        sw.Stop();
        Console.WriteLine("Seg total Time: " + sw.ElapsedMilliseconds / (float)(total_num) + "ms");
    
            // 输出结果
         for(int i = 0;i < res.mask.Count; i++)
         {
             var mat = OpenCvSharp.Extensions.BitmapConverter.ToMat(res.mask[i]);
             Cv2.ImWrite("vis_seg_" + i + ".jpg", mat * 100);
         }
    }

### 目标检测

    static void DetDemo()
    {
        // 创建配置对象并设置参数
        SHDeployCS.PredictorConfig config = new SHDeployCS.PredictorConfig();
        SHDeployCS.SHDetPredictor det = new SHDeployCS.SHDetPredictor();
        config.model_name = "TRT_YOLOV8Det";
        config.config_paths.Add("path/to/config/config.yaml");
        config.model_paths.Add("path/to/config/model.");
    
        // 设置推理配置
        det.Setup(config);
    
        // 创建输入图片对象
        Bitmap input = new Bitmap("path/to/image/test.jpg");
    
        // 进行多次推理以评估性能
        SHDeployCS.DetPredictorOutput res = new SHDeployCS.DetPredictorOutput();
        for (int i = 0; i < 10; i++)
        {
            det.Process(input, ref res);
        }
        int total_num = 100;
        Stopwatch sw = Stopwatch.StartNew();
        for (int i = 0; i < total_num; i++)
        {
            det.Process(input, ref res);
        }
        sw.Stop();
        Console.WriteLine("det demo total Time: " + sw.ElapsedMilliseconds / (float)(total_num) + "ms");
        // 绘制并保存结果
        Mat res_mat = Cv2.ImRead("path/to/image/test.jpg");
        // 绘制检测框和标签
        for (int i = 0; i < res.instances.Count; i++)
        {
            Rect rect = new Rect((int)res.instances[i].x, (int)res.instances[i].y, (int)res.instances[i].w, (int)res.instances[i].h);
            Cv2.Rectangle(res_mat, rect, new Scalar(255), 1);
            string test_info = res.instances[i].id.ToString() + " :" + res.instances[i].score.ToString();
            Cv2.PutText(res_mat, test_info, new OpenCvSharp.Point((int)res.instances[i].x, (int)res.instances[i].y), HersheyFonts.HersheyComplex, 1, new Scalar(0), 1);
        }
        Cv2.ImWrite("res.jpg", res_mat);
    }