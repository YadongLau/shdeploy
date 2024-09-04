#include "general_seg.h"
namespace SHDeploy {

bool OVGeneralSeg::SetUp(const PredictorParam& param) {
  config_ = OVSegYamlParser(param.config_path[0]);
  ov_opt_ = config_.ov_opt;
  const std::string model_path = param.model_path[0];
  LoadONNX(model_path);
  InitIO();
  InitPreprocess(config_.opt.input_opt.means, config_.opt.input_opt.stds);
  InitPostprocess();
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

bool OVGeneralSeg::Process(const PredictorInput input) {
  input_shape_list_.clear();
  SHDASSERT(!input.img.empty(), "input img is empty");
  cv::Mat in = input.img;
  input_shape_list_.emplace_back(
      std::pair<int, int>(input.img.rows, input.img.cols));
  PreProcess(in);
  ov::Tensor ov_input_tensor(input_tensors_[0].GetDtype(),
                             input_tensors_[0].GetGetPartialShape().get_shape(),
                             in.data);
  request_.set_tensor(input_tensors_[0].GetName(), ov_input_tensor);
  request_.start_async();
}
bool OVGeneralSeg::GetRes(SegPredictorOutput& res) {
  request_.wait();
  auto output_tensor = request_.get_tensor(output_tensors_[0].GetName());
  int ori_w = input_shape_list_[0].second;
  int ori_h = input_shape_list_[0].first;
  int det_w = output_tensors_[0].GetShape()[3];
  int det_h = output_tensors_[0].GetShape()[2];
  cv::Mat mask = cv::Mat(det_h, det_w, CV_8UC1, output_tensor.data<int8_t>());
  int class_num = config_.opt.task_opt.class_num + 1;
  res.mask.resize(class_num);

#pragma omp parallel for num_threads(class_num)
  for (int c = 0; c < class_num; c++) {
    res.mask[c] = (mask == c) / 255;
    res.mask[c].convertTo(res.mask[c], CV_8UC1);
    cv::resize(res.mask[c], res.mask[c], {ori_w, ori_h}, 0, 0,
               cv::INTER_NEAREST);
  }
  return true;
}

bool OVGeneralSeg::InitPostprocess() {
  ov::preprocess::PrePostProcessor ppp(raw_model_);
  ov::preprocess::OutputInfo& output = ppp.output(output_tensors_[0].GetName());
  output.tensor().set_element_type(ov::element::u8);
  output.postprocess().convert_element_type(ov::element::u8);
  raw_model_ = ppp.build();
  return true;
}

bool OVGeneralSeg::PreProcess(cv::Mat& img) {
  cv::resize(
      img, img,
      cv::Size(config_.opt.input_opt.width, config_.opt.input_opt.height), 0,
      0);
  return true;
}

bool OVGeneralSeg::BlobFromImg(const cv::Mat& img, float* blob) {
  return false;
}
REGISTER_OVMODEL("GeneralSeg", OVGeneralSeg);

}  // namespace SHDeploy