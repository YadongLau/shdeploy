#ifndef CLR_COMMON_H
#define CLR_COMMON_H
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#include <iostream>

#using < system.drawing.dll>
namespace SHDeployCS {

public
enum class ErrorInfo {
  SUCCESS,
  FAILED_INPUT_FILE,
  FAILED_UNSUPPORT_MODEL,
  FAILED_UNSUPPORT_HARDWARE,
  FAILED_LOAD_MODEL,
  FAILED_DATA_NULL,
  FAILED_DATA_FORMAT,
  FAILED_MODEL_INFER,
  FAILED_GET_RESULT,
  FAILED_OTHER
};
public
enum class HWDevice { NVIDIA_GPU, INTEL_CPU };

// 配置参数
public
ref struct PredictorConfig {
  System::String ^ model_dir;
  HWDevice hw_device;
};

// 分类输出
public
ref struct ClsPredictorOutput {
  int id;
  float score;
};

public
ref struct DetInstance {
  int id;
  int x;
  int y;
  int w;
  int h;
  float score;
};

public
ref struct OBBInstance {
  int id;
  int x;
  int y;
  int w;
  int h;
  float score;
  float angle;
};



// 目标检测检测输出
public
ref struct DetPredictorOutput {
  System::Collections::Generic::List<DetInstance ^> ^ instances;
  DetPredictorOutput() {
    instances = gcnew System::Collections::Generic::List<DetInstance ^>;
  }
};


// 旋转目标检测检测输出
public
ref struct OBBPredictorOutput {
  System::Collections::Generic::List<OBBInstance ^> ^ instances;
  OBBPredictorOutput() {
    instances = gcnew System::Collections::Generic::List<OBBInstance ^>;
  }
};


// 分割输出
public
ref struct SegPredictorOutput {
  System::Collections::Generic::List<System::Drawing::Bitmap ^> ^ mask;
  SegPredictorOutput() {
    mask = gcnew System::Collections::Generic::List<System::Drawing::Bitmap ^>;
  }
};

public
ref struct InsSegInstance {
  int id;
  int x;
  int y;
  int w;
  int h;
  float score;
  System::Drawing::Bitmap ^ mask;
};

// 实例分割
public
ref struct InsSegPredictorOutput {
  System::Collections::Generic::List<InsSegInstance ^> ^ instances;
  InsSegPredictorOutput() {
    instances = gcnew System::Collections::Generic::List<InsSegInstance ^>;
  }
};
}  // namespace SHDeployCS
#endif  // CLR_COMMON_H