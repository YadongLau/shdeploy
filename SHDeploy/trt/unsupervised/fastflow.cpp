#include "fastflow.h"

namespace SHDeploy {

bool TrtFastFlow::SetUp(const PredictorParam& param) {
  cudaStreamCreate(&stream_);
  config_ = TrtUnsupervisedYamlParser(param.config_path[0]);
  trt_opt_ = config_.trt_opt;
  const std::string model_path = param.model_path[0];
  const char* model_postfix = strrchr(model_path.c_str(), '.');
  std::string model_postfix_str(model_postfix);
  if (model_postfix_str == std::string(".onnx")) {
    LoadONNX(model_path);
    BuildEngine();
    SaveTrtSerialized(model_path);
  } else if (model_postfix_str == std::string(".trt")) {
    LoadTrt(model_path);
  }
  InitIO();
  SHDASSERT(input_tensors_[0].GetDims().d[2] == config_.opt.input_opt.height &&
                input_tensors_[0].GetDims().d[3] == config_.opt.input_opt.width,
            "input(%d,%d): height or width can't match this model(%d,%d)",
            config_.opt.input_opt.height, config_.opt.input_opt.width,
            input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]);
  return true;
}

bool TrtFastFlow::Process(const PredictorInput input) {
  input_shape_list_.clear();
  nvinfer1::Dims4 inputDims = {
      input_tensors_[0].GetDims().d[0], input_tensors_[0].GetDims().d[1],
      input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]};
  context_->setInputShape(input_tensors_[0].GetName().c_str(), inputDims);
  cv::Mat in = input.img;
  config_.opt.task_opt.threshold = input.score_threshold != -1.f
                                       ? input.score_threshold
                                       : config_.opt.task_opt.threshold;
  input_shape_list_.emplace_back(
      std::pair<int, int>(input.img.rows, input.img.cols));
  PreProcess(in);
  BlobFromImg(in, (float*)input_tensors_[0].HostData());

  input_tensors_[0].To(Device::GPU, stream_);

  context_->setTensorAddress(input_tensors_[0].GetName().c_str(),
                             input_tensors_[0].DeviceData());
  context_->setTensorAddress(output_tensors_[0].GetName().c_str(),
                             output_tensors_[0].DeviceData());

  context_->enqueueV3(stream_);

  output_tensors_[0].To(Device::CPU, stream_);
  return true;
}

bool TrtFastFlow::GetRes(SegPredictorOutput& res) {
  cudaStreamSynchronize(stream_);
  float* h_out1 = reinterpret_cast<float*>(output_tensors_[0].HostData());
  int class_num = config_.opt.task_opt.class_num;
  int det_w = output_tensors_[0].GetDims().d[3];
  int det_h = output_tensors_[0].GetDims().d[2];
  int ori_w = input_shape_list_[0].second;
  int ori_h = input_shape_list_[0].first;
  res.mask.resize(class_num);
  cv::Mat mask = cv::Mat(det_h, det_w, CV_32FC1, h_out1);
  res.mask.resize(1);
  float alpha = 1.f / (config_.opt.task_opt.max - config_.opt.task_opt.min);
  float beta = alpha * (-config_.opt.task_opt.pixel_threshold) + 0.5;
  float threshold = config_.opt.task_opt.threshold;
  mask.convertTo(mask, CV_32F, alpha, beta);
  res.mask[0] = (mask >= threshold) / 255;
  res.mask[0].convertTo(res.mask[0], CV_8UC1);
  cv::resize(res.mask[0], res.mask[0], {ori_w, ori_h}, 0, 0, cv::INTER_NEAREST);
  return true;
}
bool TrtFastFlow::PreProcess(cv::Mat& img) {
  cv::resize(img, img,
             {
                 config_.opt.input_opt.width,
                 config_.opt.input_opt.height,
             });
  cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
  return false;
}
bool TrtFastFlow::BlobFromImg(const cv::Mat& img, float* blob) {
  int channels = 3;
  int img_h = img.rows;
  int img_w = img.cols;
#pragma omp parallel for num_threads(channels)
  for (int c = 0; c < channels; c++) {
    for (size_t h = 0; h < img_h; h++) {
      for (size_t w = 0; w < img_w; w++) {
        blob[c * img_w * img_h + h * img_w + w] =
            (((float)img.at<cv::Vec3b>(h, w)[c]) -
             config_.opt.input_opt.means[c]) /
            config_.opt.input_opt.stds[c];
      }
    }
  }
  return true;
}
REGISTER_TRTMODEL("FastFlow", TrtFastFlow);
}  // namespace SHDeploy
