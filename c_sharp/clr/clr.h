#ifndef CLR_H
#define CLR_H
#include "SHDeploy/shdeploy_infer.h"
#include "common/common.h"
namespace SHDeployCS {

public
ref class SHBasePredictor {
 protected:
  SHDeploy::SHDeployInfer *predictor_ptr_;
  // bool verbose_;

 public:
  SHBasePredictor() : predictor_ptr_(nullptr) {}
  ~SHBasePredictor() { delete predictor_ptr_; }
  virtual ErrorInfo Setup(PredictorConfig ^ config);
  // virtual ErrorInfo SetLogPath(System::String ^ log_path);
  // virtual ErrorInfo SetVerbose(bool value);
  // virtual ErrorInfo GetVerbose();
};

public
ref class SHCLSPredictor : public SHBasePredictor {
 public:
  ErrorInfo Process(System::Drawing::Bitmap ^ input,
                    ClsPredictorOutput ^ % res);
  ErrorInfo Process(array<System::Byte> ^ input, int width, int height,
                    int channels, ClsPredictorOutput ^ % res);
};

public
ref class SHDetPredictor : public SHBasePredictor {
 public:
  ErrorInfo Process(System::Drawing::Bitmap ^ input,
                    DetPredictorOutput ^ % res);
  ErrorInfo Process(array<System::Byte> ^ input, int width, int height,
                    int channels, DetPredictorOutput ^ % res);
};

public
ref class SHSegPredictor : public SHBasePredictor {
 public:
  ErrorInfo Process(System::Drawing::Bitmap ^ input, SegPredictorOutput ^ % res,
                    float threshold);
  ErrorInfo Process(array<System::Byte> ^ input, int width, int height,
                    int channels, SegPredictorOutput ^ % res, float threshold);
};

public
ref class SHInsSegPredictor : public SHBasePredictor {
 public:
  ErrorInfo Process(System::Drawing::Bitmap ^ input,
                    InsSegPredictorOutput ^ % res, float threshold);
  ErrorInfo Process(array<System::Byte> ^ input, int width, int height,
                    int channels, InsSegPredictorOutput ^ % res,
                    float threshold);
};
}  // namespace SHDeployCS

#endif  // CLR_H