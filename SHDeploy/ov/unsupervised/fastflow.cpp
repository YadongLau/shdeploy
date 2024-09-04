#include "fastflow.h"
namespace SHDeploy {

bool OVFastFlow::SetUp(const PredictorParam& param) {
  config_ = OVUnsupervisedYamlParser(param.config_path[0]);
  ov_opt_ = config_.ov_opt;
  const std::string model_path = param.model_path[0];
  LoadONNX(model_path);
  InitIO();
  InitPreprocess(config_.opt.input_opt.means, config_.opt.input_opt.stds);
  InitProperties();
  InitIO();
  compiled_model_ = core_.compile_model(raw_model_, "CPU", properties_);
  request_ = compiled_model_.create_infer_request();
  SHDASSERT(input_tensors_[0].GetShape()[1] == config_.opt.input_opt.height &&
                input_tensors_[0].GetShape()[2] == config_.opt.input_opt.width,
            "input(%d,%d): height or width can't match this model(%d,%d)",
            config_.opt.input_opt.height, config_.opt.input_opt.width,
            input_tensors_[0].GetShape()[1], input_tensors_[0].GetShape()[2]);
  return true;
}

bool OVFastFlow::Process(const PredictorInput input) {
  input_shape_list_.clear();
  SHDASSERT(!input.img.empty(), "input img is empty");
  cv::Mat in = input.img;
  config_.opt.task_opt.threshold = input.score_threshold != -1.f
                                       ? input.score_threshold
                                       : config_.opt.task_opt.threshold;
  input_shape_list_.emplace_back(
      std::pair<int, int>(input.img.rows, input.img.cols));
  PreProcess(in);
  ov::Tensor ov_input_tensor(input_tensors_[0].GetDtype(),
                             input_tensors_[0].GetGetPartialShape().get_shape(),
                             in.data);
  request_.set_tensor(input_tensors_[0].GetName(), ov_input_tensor);
  request_.start_async();
}
bool OVFastFlow::GetRes(SegPredictorOutput& res) {
  request_.wait();
  auto output_tensor = request_.get_tensor(output_tensors_[0].GetName());
  int ori_w = input_shape_list_[0].second;
  int ori_h = input_shape_list_[0].first;
  int det_w = output_tensors_[0].GetShape()[3];
  int det_h = output_tensors_[0].GetShape()[2];
  cv::Mat mask = cv::Mat(det_h, det_w, CV_32F, output_tensor.data<float>());
  int class_num = config_.opt.task_opt.class_num;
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

bool OVFastFlow::PreProcess(cv::Mat& img) {
  cv::resize(
      img, img,
      cv::Size(config_.opt.input_opt.width, config_.opt.input_opt.height), 0,
      0);
  return true;
}

bool OVFastFlow::BlobFromImg(const cv::Mat& img, float* blob) { return false; }
REGISTER_OVMODEL("FastFlow", OVFastFlow);

}  // namespace SHDeploy