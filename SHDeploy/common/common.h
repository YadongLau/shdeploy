#ifndef SHDEPLOY_COMMON_H
#define SHDEPLOY_COMMON_H
#include <opencv2/opencv.hpp>

#include "utils.h"

namespace SHDeploy {

struct PredictorParam {
  std::vector<std::string> model_path;
  std::vector<std::string> config_path;
};
/*
 the performance misalignment of between multi size batch infer and single
 is inevitable
*/
struct PredictorBatchInput {
  std::vector<cv::Mat> imgs;
  float score_threshold = 0.5;
};

struct PredictorInput {
  cv::Mat img;
  float score_threshold = 0.5;
};

struct BatchPredictorInput {
  std::vector<cv::Mat> img;
  float score_threshold = 0.5;
};

struct ClsPredictorOutput {
  int id;
  float score;
};
struct DetInstance {
  int id;
  float score;
  int bbox_ltx;
  int bbox_lty;
  int bbox_rbx;
  int bbox_rby;
};
struct InsSegInstance {
  int id;
  float score;
  int bbox_ltx;
  int bbox_lty;
  int bbox_rbx;
  int bbox_rby;
  cv::Mat mask;
};
struct SegPredictorOutput {
  cv::Mat labelMap;
  cv::Mat scoreMap;
};
struct DetPredictorOutput {
  std::vector<DetInstance> instances;
};
struct InsSegPredictiorOutput {
  std::vector<InsSegInstance> instances;
};

}  // namespace SHDeploy
#endif  // SHDEPLOY_COMMON_H