#ifndef TRT_YOLOV8DET_CPU_H
#define TRT_YOLOV8DET_CPU_H
#include "SHDeploy/trt/trt_backend_impl.h"

namespace SHDeploy {

class TrtYOLOV8DetCPU : public TrtBackendImpl {
 public:
  ~TrtYOLOV8DetCPU();
  bool LoadModel(const std::string& model_path);
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool GetRes(DetPredictorOutput& res);

 private:
  bool NMSPlugin();
  bool PreProcess(cv::Mat& img);
  bool BlobFromImg(const cv::Mat& img, float* blob);
  float LetterBox(const cv::Mat& image, cv::Mat& out_image,
                  const cv::Size& new_shape = cv::Size(640, 640),
                  int stride = 32,
                  const cv::Scalar& color = cv::Scalar(114, 114, 114),
                  bool fixed_shape = false, bool scale_up = true);
  TrtDetYamlParser config_;
  std::vector<std::pair<int, int>> input_shape_list_;
  std::vector<float> scales_;
  int pad_left_ = 0, pad_top_ = 0, pad_right_ = 0, pad_bottom_ = 0;
};

}  // namespace SHDeploy
#endif

