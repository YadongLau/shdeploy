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

## C++ 接口与调用示例

[C++ 接口与调用示例](./doc/CPP_SDK_doc.md)

## C# 接口与调用示例

[C# 接口与调用示例](./doc/C_sharp_SDK_doc.md)
