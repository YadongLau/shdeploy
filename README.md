# SHDeploy

# SHDeploy深度学习高性能部署工具库

**概述**

SHDeploy深度学习高性能部署工具库是一个专为深度学习模型推理速度优化而设计的集成库，它结合了业界领先的TensorRT，OpenVINO，RKNN，TVM，ONNXRuntime，以实现在Nvidia、Intel、瑞芯微等硬件平台上的高效模型部署和推理。

**开发环境与规范**
1. Opencv-4.8.0
2. TensorRT-8.6.1.6
3. vcpkg(Windows 环境配置工具)
4. 代码规范(Google C++) 规范化工具(Clang-Format)


**集成组件详述**

#### HPOP(自研):

*   **简介**：HPOP(High Performance OPerator)高性能算子，利用各种硬件的高性能开发工具和指令集进编写高性能算子，优化深度学习模型推理pipeline的性能，以获得最佳的性能表现。

*   **使用场景**：某些场景下，标准的深度学习框架提供的算子可能无法满足需求，需要自行设计和实现一些定制的高性能算子。在模型中存在一些计算密集型的部分，无法通过现有的框架或库进行有效优化，此时自行研发高性能算子可以提供更好的性能。

#### TensorRT

*   **简介**：TensorRT是一个专为Nvidia GPU设计的推理框架，能够将训练好的模型转换为TensorRT格式，并通过其推理引擎加速模型在Nvidia GPU上的运行。

*   **使用场景**：适用于需要在Nvidia GPU平台上提高模型推理速度的场景。

#### OpenVINO

*   **简介**：OpenVINO是Intel提供的深度学习模型优化和推理工具套件，专为Intel硬件平台优化，能够提高模型在Intel平台上的推理速度。

*   **使用场景**：适用于需要在Intel硬件平台上提高模型推理速度的场景。

#### RKNN

*   **简介**：RKNN是瑞芯微Rockchip提供的深度学习模型优化和推理工具套件，专为瑞芯微硬件平台优化，能够提高模型在瑞芯微l平台上的推理速度。

*   **使用场景**：适用于需要在瑞芯微硬件平台上提高模型推理速度的场景。

#### TVM

*   **简介**：TVM 是一个开源的深度学习编译器，用于将深度学习模型部署到各种硬件后端。它旨在为在不同硬件平台上高效部署深度学习模型提供统一的基础架构。TVM 支持广泛的硬件加速器，包括 CPU、GPU 和专用加速器如 FPGA 和 TPU。

*   **使用场景**：TVM 支持在各种硬件平台上部署，包括 x86 CPU、NVIDIA GPU、ARM CPU 和自定义的硬件加速器。

#### ONNXRuntime

*   **简介**：ONNXRuntime是一个高性能的推理引擎，专门用于在各种硬件平台上执行深度学习模型的推理。它是基于ONNX（Open Neural Network Exchange）规范构建的，可以轻松地在不同的深度学习框架之间转换模型，并在不同的硬件加速器上进行推理。

*   **使用场景**：需要快速部署，对于性能没有要求，ONNXRuntime支持在各种硬件平台上进行部署，包括CPU、GPU和专用加速器等。

#### 原理与架构

*   **编译推理框架**：以上框架广义上可以均称为深度学习编译器，采用编译推理框架，包含前端、中端优化以及编译后端。

*   **前端**：负责模型的输入处理和初步转换，将模型转换为计算图表示。

*   **中端优化**：进行图优化、算子融合、量化、剪枝等操作，以提高模型的推理效率。

*   **后端**：将优化后的模型映射到具体的硬件上，生成可在目标硬件上运行的高效代码。

实现框架

![image](assets/img/1.png)

开发架构

    SHDeploy/ # 项目的根目录
    │   
    ├── SHDeploy/
    │   ├── include
    │   │   └── common
    │   │   └── trt #tensorRT
    │   │   └── ov  #openVINO
    │   │   └── ort #ONNXruntime
    │   │   └── tvm # TVM
    │   │   └── rknn # RKNN
    │   │   └── shdeploy_Infer_impl.h
    │   │   └── shdeploy_Infer.h
    │   └── src
    ├── Benchmark/  # benchmark
    ├── Docs/  # 存放项目文档
    ├── c_sharp/ # c_sharp 接口
    ├── python/ # python 接口
    ├── README.md 
    └── .gitignore

**设计模型：**

1.  **PIMPL模式：**

**用途：**

1.  **封装实现细节：** 在深度学习模型部署工具库中，PIMPL模式用于封装与不同硬件平台（如Nvidia、Intel、瑞芯微）相关的复杂实现细节，使得高层接口保持简洁和稳定。

2.  **减少编译依赖：** 由于深度学习库通常包含大量的模板代码和复杂的依赖关系，PIMPL模式可以减少编译时的依赖，提高编译速度。

3.  **提高接口稳定性：** 在深度学习领域，API的变化可能会非常频繁，PIMPL模式可以保护用户接口的稳定性，即使底层实现发生变化。

**原因：**

*   **抽象：** 提供一个抽象层，允许库的使用者不必关心底层实现。

*   **性能：** 避免不必要的编译，特别是当底层实现改变时，用户代码不需要重新编译。

*   **可维护性：** 将实现细节与接口分离，使得维护和更新底层代码更加容易。

1.  **工厂注册模式**

**用途：**

1.  **动态创建对象：** 工厂注册模式允许SHDeploy在运行时动态创建与不同硬件平台相关的推理引擎对象，而不需要在编译时确定。

2.  **扩展性：** 允许在不修改现有代码的情况下添加对新硬件平台的支持。

3.  **解耦：** 用户代码与具体的推理引擎实现解耦，用户只需要通过工厂接口来获取所需的推理引擎实例。

**原因：**

*   **灵活性：** 工厂注册模式提供了一种灵活的方式来创建对象，而不需要知道具体的类名。

*   **注册机制：** 通过注册机制，可以在运行时添加新的推理引擎实现，而不需要修改核心代码。

*   **单一职责原则：** 工厂类负责创建对象，而具体的推理引擎类负责其业务逻辑，符合单一职责原则。

1.  **策略模式（Strategy）**：

**用途：**定义一系列算法，由统一的接口调用，硬件平台的变化不会影响接口的使用，保持接口透明性

**原因：**SHDeploy可能包含多种硬件的模型优化或部署策略，策略模式允许用户在运行时选择和切换不同的策略

    #ifndef SHDEPLOY_INFER_H
    #define SHDEPLOY_INFER_H
    #include <memory>
    #include "SHDeploy/common/common.h"
    
    // PIMPL 实现
    namespace SHDeploy {
    class SHDeploy_DECL pxDeployInfer {
     public:
      SHDeployInfer(const std::string& modelName);
      ~SHDeployInfer();
      bool Setup(const PredictorParam& predictor_param);
      bool Process(const PredictorInput predictor_input);
      bool Process(const FramesInput predictor_input);
      bool Process(const BatchPredictorInput bacth_predictor_input);
      bool GetRes(ClsPredictorOutput& cls_predictor_output);
      bool GetRes(SegPredictorOutput& seg_predictor_output);
      bool GetRes(DetPredictorOutput& det_predictor_output);
      bool GetRes(InsDetPredictiorOutput& ins_det_predictor_output);
     private:
      class SHDeployInferImpl_;
      std::unique_ptr<SHDeployInferImpl_> pxDeployInfer_impl_;
    };
    
    }  // namespace SHDeploy
    #endif  // SHDeploy_INFER_H
    
    #include "shdeploy_Infer.h"
    #ifdef ENABLE_OPENVINO
    #include "pxDeploy/ov/openvino_backend.h"
    #endif
    #ifdef ENABLE_TENOSRRT
    #include "SHDeploy/trt/trt_backend.h"
    #endif


​    

    namespace SHDeploy {
    // PIMPL 实现
    class SHDeployInfer::SHDeployInferImpl_ {
     public:
      // 简单的策略模式
      SHDeployInferImpl_(const std::string &model_name) {
        if (model_name.find("trt_") != std::string::npos) {
    #ifdef ENABLE_TENOSRRT
          impl_ = std::make_unique<TrtBackend>(model_name);
    #else
          std::cout << "tensorrt is not supported" << std::endl;
    #endif
        } else if (model_name.find("ov_") != std::string::npos) {
    #ifdef ENABLE_OPENVINO
          impl_ = std::make_unique<OpenVINOBackend>(model_name);
    #else
          std::cout << "openvino is not supported" << std::endl;
    #endif
        }
      };
      ~SHDeployInferImpl_()=default;
      std::unique_ptr<SHDeployInferrImpl> impl_;
    
    };
    
    // 工厂模式 注册
    class TrtModelFactory {
     public:
      static TrtModelFactory* GetInstance() {
        static TrtModelFactory instance;
        return &instance;
      }
      int RegisterTrtModel(std::string name,
                           std::function<TrtBackendImpl*()> func) {
        std::cout << "REGISTER : " << name << std::endl;
        m_models_[name] = func;
        return 0;
      }
      TrtBackendImpl* CreateTrtModel(std::string name) {
        if (m_models_.find(name) != m_models_.end()) {
          auto func = m_models_[name];
          if (func) {
            return func();
          }
        }
        return NULL;
      }
    
     private:
      TrtModelFactory() = default;
      TrtModelFactory(const TrtModelFactory&) = delete;
      TrtModelFactory(TrtModelFactory&&) = delete;
      std::unordered_map<std::string, std::function<TrtBackendImpl*()>> m_models_;
    };
    #define REGISTER_TRTMODEL(NAME, CLASS)                             \
      TrtBackendImpl* Create##CLASS##Product() { return new CLASS(); } \
      int CLASS##TrtModelRegistered =                                  \
          (TrtModelFactory::GetInstance())                             \
              ->RegisterTrtModel(NAME, Create##CLASS##Product)
    } 

C++ 接口与调用示例

TODO:

1.  Image Convertor

2.  Log

C# 接口与调用示例

TODO：

1.  Image Convertor

2.  Log

3.  CLR