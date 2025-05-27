#ifndef OV_YOLOV8OBB_H
#define OV_YOLOV8OBB_H
#include "SHDeploy/ov/ov_backend_impl.h"
namespace SHDeploy {

class OVYOLOV8OBB : public OVBackendImpl {
 public:
  ~OVYOLOV8OBB() {};
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(OBBPredictorOutput& res);

 private:
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  float LetterBox(const cv::Mat& image, cv::Mat& out_image,
                  const cv::Size& new_shape, int stride,
                  const cv::Scalar& color, bool fixed_shape = false,
                  bool scale_up = true);
  OVDetYamlParser config_;
  std::vector<std::pair<int, int>> input_shape_list_;
  std::vector<float> scales_;
};

}  // namespace SHDeploy
#endif