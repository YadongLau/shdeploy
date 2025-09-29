# SHDeploy - Deep Learning Inference Deployment Library

## Project Overview

SHDeploy is a C++ deep learning inference deployment library that provides a unified interface for running machine learning models across different hardware backends. It's designed for industrial computer vision applications, particularly defect detection and quality control scenarios.

## Quick Start

### Core Architecture
- **Main Interface**: `SHDeployInfer` class in `shdeploy_infer.h/.cpp`
- **Backend Pattern**: Abstract interface with TensorRT/OpenVINO implementations
- **Task Support**: Classification, Detection, Segmentation, Instance Segmentation, OBB
- **Device Dispatch**: Automatic routing to CPU/GPU operations

### Key Directories

```
SHDeploy/
├── common/           # Core utilities (tensor, config, logging, error handling)
├── trt/              # TensorRT backend with task-specific implementations
├── ov/               # OpenVINO backend with task-specific implementations
├── op/               # Operation framework with device dispatch and CUDA kernels
├── flow/             # Workflow/pipeline management using TaskFlow
├── solution/         # Pre-built industrial inspection solutions
└── (Root)            # Main inference interface and public API
```

## Technology Stack

### Core Technologies
- **Language**: C++17 with modern features (smart pointers, templates, move semantics)
- **Computer Vision**: OpenCV (extensive image processing)
- **Configuration**: YAML-CPP for configuration management
- **Build System**: CMake with feature flags

### Deep Learning Backends
- **NVIDIA GPU**: TensorRT integration (requires ENABLE_TENSORRT)
- **Intel CPU**: OpenVINO integration (requires ENABLE_OPENVINO)
- **Model Formats**: ONNX, TensorRT (.trt), encrypted models

### Additional Libraries
- **Task Parallelism**: TaskFlow library for workflow management
- **Python Integration**: Pybind11 bindings (requires ENABLE_PYTHON)
- **Security**: Optional model encryption/decryption (requires ENABLE_ENCRYPTION)

## Build Configuration

### Key CMake Options
```cmake
ENABLE_TENSORRT=ON      # Enable NVIDIA GPU support
ENABLE_OPENVINO=ON      # Enable Intel CPU support
ENABLE_PYTHON=ON        # Build Python bindings
ENABLE_ENCRYPTION=ON    # Enable model encryption
ENABLE_GPU=ON          # General GPU support
ENABLE_LIB=ON          # Build as library
```

### Dependencies
- **Required**: OpenCV, YAML-CPP
- **Backend-specific**: TensorRT, OpenVINO
- **Optional**: CUDA toolkit, Pybind11, encryption libraries

## Code Architecture Patterns

### Factory Pattern
```cpp
// Backend factory for hardware abstraction
class BackendFactory {
    static std::unique_ptr<SHDeployInferImpl> CreateBackend(
        HWDevice hw_device, const std::string& model_path, ...);
};
```

### PIMPL Pattern
```cpp
// Implementation hiding for ABI stability
class SHDeployInfer {
private:
    class SHDeployInferImpl_;
    std::unique_ptr<SHDeployInferImpl_> impl_ptr_;
};
```

### Device Dispatch System
```cpp
// Automatic operation routing based on tensor device
template <typename Registry, typename... Args>
auto Dispatch(const Registry& registry, const char* name, Args&&... args);
```

## Solution Framework

### Pre-built Solutions
- **Chopsticks**: 3-model pipeline for chopstick defect detection
- **Ceramic**: 2-model pipeline for ceramic tile defect detection

### Solution Development
```cpp
// Create new solution by inheriting base class
class NewSolution : public SolutionInferImpl {
    bool SetUp(const PredictorParam& param) override;
    bool Process(const PredictorInput input) override;
    bool GetRes(CustomPredictorOutput& res) override;
};

// Register solution
REGISTER_SOLUTIONMODEL("SolutionName", SolutionClass);
```

## Development Workflow

### 1. Understanding the Codebase
- Start with `shdeploy_infer.h` for public API
- Check `common/common.h` for data structures and enums
- Review solution implementations for practical examples

### 2. Adding New Operations
```cpp
// Register device-specific implementations
REGISTER_DEVICE_IMPL(my_operation, CUDA, my_operation_cuda);
REGISTER_DEVICE_IMPL(my_operation, CPU, my_operation_cpu);
```

### 3. Backend Implementation
- Inherit from `SHDeployInferImpl`
- Implement virtual methods for specific task types
- Follow existing backend patterns in `trt/` or `ov/`

### 4. Testing and Validation
- Use built-in warm-up testing during setup
- Check tensor device consistency automatically
- Validate model paths and configurations during initialization

## Key File Locations

### Core API
- `shdeploy_infer.h` - Main inference interface
- `shdeploy_infer_impl.h` - Backend abstraction interface
- `common/common.h` - Data structures and enums

### Configuration
- `common/task_option.h` - Configuration parsing
- `common/config.h.in` - CMake configuration template

### Backends
- `trt/trt_backend.h` - TensorRT backend
- `ov/ov_backend.h` - OpenVINO backend

### Operations
- `op/op.h` - Device dispatch system
- `op/core/gpu/cuda/` - CUDA kernel implementations

### Solutions
- `solution/README.md` - Solution catalog
- `solution/solution_infer.h` - Solution base interface

## Development Guidelines

### Code Style
- Follow existing naming conventions (camelCase for methods, PascalCase for classes)
- Use modern C++ features consistently
- Implement proper exception handling with `HandleException`
- Maintain thread safety with mutex protection where needed

### Performance Considerations
- Leverage batch processing for better throughput
- Use warm-up to initialize models before inference
- Prefer move semantics for large objects
- Implement device-specific optimizations in CUDA kernels

### Error Handling
- Use provided logging system (`SHDINFO`, `SHDERROR`, etc.)
- Implement proper exception handling with `HandleException`
- Validate model paths and configurations during setup
- Provide meaningful error messages for debugging

## Current Branch Context

**Branch**: `0819-fix_cuda_preprocess`
- Focus: CUDA preprocessing alignment fixes
- Recent commits show version updates to 2.0.0.3
- Branch includes coordinate validation for segmentation model outputs
- Contains untracked files in `solution/` directory

## Important Notes

- The project uses PIMPL pattern for ABI stability
- All backends support the same unified interface
- Solutions provide pre-built pipelines for common industrial scenarios
- Python bindings enable easy integration with Python workflows
- Model encryption support protects intellectual property
- Device dispatch system automatically routes operations to appropriate hardware