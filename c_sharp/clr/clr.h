#ifndef CLR_H
#define CLR_H
#include "common/common.h"

public
ref class SHBasePredictor {
 protected:
  void *predictor_ptr_;
  void *logger;
  bool verbose_;

 public:
  SHBasePredictor() : predictor_ptr_(nullptr), verbose_(true) {}
  ~SHBasePredictor() { delete predictor_ptr_; }
  virtual ErrorInfo Setup(PredictorConfig config) {
    return ErrorInfo::SUCCESS;
  };
  virtual ErrorInfo SetLogPath(System::String ^ log_path);
  virtual ErrorInfo SetVerbose(bool value);
  virtual ErrorInfo GetVerbose();
};

public
ref class SHCLSPredictor : public SHBasePredictor {
 public:
  ErrorInfo Process(System::Drawing::Bitmap ^ input, ClsPredictorOutput ^ % res,
                    float threshold);
  ErrorInfo Process(byte *input, ClsPredictorOutput ^ % res, float threshold);
};

public
ref class SHDetPredictor : public SHBasePredictor {
 public:
  ErrorInfo Process(System::Drawing::Bitmap ^ input,
                    DetPredictorOutput ^ % res);
  ErrorInfo Process(byte *input, DetPredictorOutput ^ % res);
};

public
ref class SHSegPredictor : public SHBasePredictor {
 public:
  ErrorInfo Process(System::Drawing::Bitmap ^ input,
                    SegPredictorOutput ^ % res);
  ErrorInfo Process(byte *input, SegPredictorOutput ^ % res);
};

public
ref class SHInsSegPredictor : public SHBasePredictor {
 public:
  ErrorInfo Process(System::Drawing::Bitmap ^ input,
                    InsSegPredictorOutput ^ % res);
  ErrorInfo Process(byte *input, InsSegPredictorOutput ^ % res);
};

#endif  // CLR_H