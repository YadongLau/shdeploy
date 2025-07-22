#include "gg_seg.h"

namespace SHDeploy {
bool TrtGGSeg::SetUp(const PredictorParam& param) {
  config_ = TrtSegYamlParser(param.config_path[0]);
  trt_opt_ = config_.trt_opt;
  const std::string model_path = param.model_path[0];
  LoadModel(model_path);
  InitIO();
  Op::OpFusedReorderBGR2RGBNormalizationLetterBoxParam op_param;
  op_param.dst_height = config_.opt.input_opt.height;
  op_param.dst_width = config_.opt.input_opt.width;
  op_param.pad_value = 114;
  op_param.means = {0.f,0.f,0.f};
  op_param.stds = {255.f,255.f,255.f};
  op_.SetParam(std::make_shared<SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationLetterBoxParam>(op_param));
  input_tensor_mat_.SetData({1,2048,2048,3},SHDeploy::DataType::INT8,SHDeploy::LayoutType::BHWC,SHDeploy::Device::CUDA,true,-1);
  SHDASSERT(input_tensors_[0].GetDims().d[2] == config_.opt.input_opt.height &&
                input_tensors_[0].GetDims().d[3] == config_.opt.input_opt.width,
            "input(%d,%d): height or width can't match this model(%d,%d)",
            config_.opt.input_opt.height, config_.opt.input_opt.width,
            input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]);
  return true;
}

bool TrtGGSeg::Process(const PredictorInput input) {

  input_shape_list_.clear();
  threshold_ = input.score_threshold;
  input_shape_list_.emplace_back(
      std::pair<int, int>(input.img.rows, input.img.cols));
  input_tensor_mat_.CopyFromMat(input.img, SHDeploy::Device::CUDA,true,*stream_,-1);
  op_.Run(input_tensor_mat_,input_tensors_[0].GetSHDTensor(),*stream_);
  context_->enqueueV3(*stream_);
  output_tensors_[0].To(Device::CPU, *stream_);
  return true;
}

bool TrtGGSeg::GetRes(SegPredictorOutput& res) {
  cudaStreamSynchronize(*stream_);
  int32_t* h_out1 = reinterpret_cast<int32_t*>(output_tensors_[0].HostData());
  int class_num = config_.opt.task_opt.class_num + 1;
  int det_w = output_tensors_[0].GetDims().d[3];
  int det_h = output_tensors_[0].GetDims().d[2];
  int ori_w = input_shape_list_[0].second;
  int ori_h = input_shape_list_[0].first;
  res.mask.resize(class_num);   
  res.label = config_.opt.task_opt.label;
  cv::Mat mask = cv::Mat(det_h, det_w, CV_32SC1, h_out1);
  UnBorderBox(mask, mask, ratio_);
  for (int c = 0; c < class_num; c++) {
    res.mask[c] = (mask == c) / 255;
    res.mask[c].convertTo(res.mask[c], CV_8UC1);
    cv::resize(res.mask[c], res.mask[c], {ori_w, ori_h}, 0, 0,
               cv::INTER_NEAREST);
  }
  return true;
}

bool TrtGGSeg::UnBorderBox(const cv::Mat& mask, cv::Mat& out_image,
                           const ScalinRatio& padding) {
  auto op_param = std::dynamic_pointer_cast<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxParam>(op_.GetParam());
  cv::Mat tmp = mask(cv::Rect(op_param->pad_left, op_param->pad_top,
                              mask.cols - op_param->pad_left - op_param->pad_right,
                              mask.rows - op_param->pad_top - op_param->pad_bottom));
  double temp_h = static_cast<double>(tmp.rows);
  double temp_w = static_cast<double>(tmp.cols);
  double scale = op_param->scale;

  cv::resize(
      tmp, tmp,
      {static_cast<int>(temp_w / scale), static_cast<int>(temp_h / scale)}, 0,
      0, cv::INTER_NEAREST);
  cv::resize(tmp, out_image,
             {input_shape_list_[0].second, input_shape_list_[0].first}, 0, 0,
             cv::INTER_NEAREST);
  return true;
}

REGISTER_TRTMODEL("GGSeg", TrtGGSeg);
}  // namespace SHDeploy
