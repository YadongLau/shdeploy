#ifndef CLR_H
#define CLR_H
#include "SHDeploy/common/encryption/include/encrypt.h"
#include "SHDeploy/common/encryption/include/decrypt.h"
#include "common/common.h"
namespace SHDeployCS {

public
ref class SHBasePredictor {
 protected:
  SHDeploy::SHDeployInfer* predictor_ptr_;
  std::vector<std::pair<int, int>>* input_shape_list_;
  Object ^ locker_ = gcnew Object();
  // bool verbose_;

 public:
  SHBasePredictor();
  ~SHBasePredictor() {
    delete predictor_ptr_;
    delete input_shape_list_;
  }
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
ref class SHOBBPredictor : public SHBasePredictor {
 public:
  ErrorInfo Process(System::Drawing::Bitmap ^ input,
                    OBBPredictorOutput ^ % res);
  ErrorInfo Process(array<System::Byte> ^ input, int width, int height,
                    int channels, OBBPredictorOutput ^ % res);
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
ref class SHUnsupervisedPredictor : public SHBasePredictor {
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

public
ref class SHDecryptor {
 public:
  ErrorInfo DecryptFromFile(System::String ^ input,
                               array<System::Byte> ^% output);
};

}  // namespace SHDeployCS

#endif  // CLR_H