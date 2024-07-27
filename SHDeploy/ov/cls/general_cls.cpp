#include "general_cls.h"
namespace SHDeploy {

bool OVGeneralCls::SetUp(const PredictorParam& param) {
  config_ = OVClsYamlParser(param.config_path[0]);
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

bool OVGeneralCls::Process(const PredictorInput input) {
  SHDASSERT(!input.img.empty(), "input img is empty");
  cv::Mat in = input.img;
  PreProcess(in);
  ov::Tensor ov_input_tensor(input_tensors_[0].GetDtype(),
                             input_tensors_[0].GetGetPartialShape().get_shape(),
                             in.data);
  request_.set_tensor(input_tensors_[0].GetName(), ov_input_tensor);
  request_.start_async();
  return true;
}
bool OVGeneralCls::GetRes(ClsPredictorOutput& res) {
  request_.wait();
  auto output_tensor = request_.get_tensor(output_tensors_[0].GetName());
  auto output_data = output_tensor.data<float>();
  res.id = std::distance(
      output_data,
      std::max_element(output_data,
                       output_data + output_tensors_[0].GetShape()[1]));
  res.score = output_data[res.id];
  return true;
}

bool OVGeneralCls::PreProcess(cv::Mat& img) {
  cv::resize(
      img, img,
      cv::Size(config_.opt.input_opt.width, config_.opt.input_opt.height), 0,
      0);
  return true;
}

bool OVGeneralCls::BlobFromImg(const cv::Mat& img, float* blob) {
  return false;
}
REGISTER_OVMODEL("GeneralCls", OVGeneralCls);

}  // namespace SHDeploy