#include "clr.h"

ErrorInfo SHBasePredictor::SetLogPath(System::String ^ log_path) {
  return ErrorInfo();
}

ErrorInfo SHBasePredictor::SetVerbose(bool value) { return ErrorInfo(); }

ErrorInfo SHBasePredictor::GetVerbose() { return ErrorInfo(); }

ErrorInfo SHCLSPredictor::Process(System::Drawing::Bitmap ^ input,
                                  ClsPredictorOutput ^ % res, float threshold) {
  return ErrorInfo();
}

ErrorInfo SHCLSPredictor::Process(byte *input, ClsPredictorOutput ^ % res,
                                  float threshold) {
  return ErrorInfo();
}

ErrorInfo SHDetPredictor::Process(System::Drawing::Bitmap ^ input,
                                  DetPredictorOutput ^ % res) {
  return ErrorInfo();
}

ErrorInfo SHDetPredictor::Process(byte *input, DetPredictorOutput ^ % res) {
  return ErrorInfo();
}

ErrorInfo SHSegPredictor::Process(System::Drawing::Bitmap ^ input,
                                  SegPredictorOutput ^ % res) {
  return ErrorInfo();
}

ErrorInfo SHSegPredictor::Process(byte *input, SegPredictorOutput ^ % res) {
  return ErrorInfo();
}

ErrorInfo SHInsSegPredictor::Process(System::Drawing::Bitmap ^ input,
                                     InsSegPredictorOutput ^ % res) {
  return ErrorInfo();
}

ErrorInfo SHInsSegPredictor::Process(byte *input,
                                     InsSegPredictorOutput ^ % res) {
  return ErrorInfo();
}
