#ifndef SHDEPLOY_COMMON_H
#define SHDEPLOY_COMMON_H
#include <opencv2/opencv.hpp>

#include "utils.h"

namespace SHDeploy {

SHDEPLOY_DECL struct PredictorParam {
  std::string model_name = "";
  std::vector<std::string> model_path;
  std::vector<std::string> config_path;
};
/*
 the performance misalignment of between multi size batch infer and single
 is inevitable
*/
SHDEPLOY_DECL struct PredictorBatchInput {
  std::vector<cv::Mat> imgs;
  float score_threshold = 0.5;
};

SHDEPLOY_DECL struct PredictorInput {
  cv::Mat img;
  float score_threshold = 0.5;
};

SHDEPLOY_DECL struct BatchPredictorInput {
  std::vector<cv::Mat> img;
  float score_threshold = 0.5;
};

SHDEPLOY_DECL struct ClsPredictorOutput {
  int id;
  float score;
};
SHDEPLOY_DECL struct DetInstance {
  int id;
  float score;
  int x;
  int y;
  int w;
  int h;
};
SHDEPLOY_DECL struct InsSegInstance {
  int id;
  float score;
  int x;
  int y;
  int w;
  int h;
  cv::Mat mask;
};
SHDEPLOY_DECL struct SegPredictorOutput {
  cv::Mat labelMap;
  cv::Mat scoreMap;
};
SHDEPLOY_DECL struct DetPredictorOutput {
  std::vector<DetInstance> instances;
};
SHDEPLOY_DECL struct InsSegPredictiorOutput {
  std::vector<InsSegInstance> instances;
};

}  // namespace SHDeploy
#endif  // SHDEPLOY_COMMON_H