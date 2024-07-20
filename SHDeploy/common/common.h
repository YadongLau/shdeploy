#ifndef SHDEPLOY_COMMON_H
#define SHDEPLOY_COMMON_H
#include <opencv2/opencv.hpp>

#include "utils.h"

namespace SHDeploy {
enum class HWDevice { NVIDIA_GPU, INTEL_CPU, AMD_CPU };
std::string Str(const HWDevice &hw_device);
struct PredictorParam {
  std::string model_name = "";
  std::vector<std::string> model_path;
  std::vector<std::string> config_path;
  HWDevice hw_device = HWDevice::NVIDIA_GPU;
  std::string String();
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
  int x;
  int y;
  int w;
  int h;
};
struct InsSegInstance {
  int id;
  float score;
  int x;
  int y;
  int w;
  int h;
  cv::Mat mask;
};
struct SegPredictorOutput {
  std::vector<cv::Mat> mask;
};
struct DetPredictorOutput {
  std::vector<DetInstance> instances;
};
struct InsSegPredictiorOutput {
  std::vector<InsSegInstance> instances;
};

}  // namespace SHDeploy
#endif  // SHDEPLOY_COMMON_H