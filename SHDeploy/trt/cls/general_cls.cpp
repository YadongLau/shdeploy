#include "general_cls.h"

namespace SHDeploy {

bool TrtGeneralCls::SetUp(const PredictorParam& param) {
  config_ = TrtClsYamlParser(param.config_path[0]);
  trt_opt_ = config_.trt_opt;
  const std::string model_path = param.model_path[0];
  LoadModel(model_path);
  InitIO();
  Op::OpFusedReorderBGR2RGBNormalizationResizeParam op_param;
  op_param.dst_height = config_.opt.input_opt.height;
  op_param.dst_width = config_.opt.input_opt.width;
  op_param.means = {0.f,0.f,0.f};
  op_param.stds = {255.f,255.f,255.f};
  op_.SetParam(std::make_shared<SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationResizeParam>(op_param));
  input_tensor_mat_.SetData({1,2048,2048,3},SHDeploy::DataType::INT8,SHDeploy::LayoutType::BHWC,SHDeploy::Device::CUDA,true,-1);
  nvinfer1::Dims4 inputDims = {
    input_tensors_[0].GetDims().d[0], input_tensors_[0].GetDims().d[1],
    input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]};
  context_->setInputShape(input_tensors_[0].GetName().c_str(), inputDims);
  context_->setTensorAddress(input_tensors_[0].GetName().c_str(),
  input_tensors_[0].DeviceData());
  context_->setTensorAddress(output_tensors_[0].GetName().c_str(),
  output_tensors_[0].DeviceData());
  SHDASSERT(input_tensors_[0].GetDims().d[2] == config_.opt.input_opt.height &&
                input_tensors_[0].GetDims().d[3] == config_.opt.input_opt.width,
            "input(%d,%d): height or width can't match this model(%d,%d)",
            config_.opt.input_opt.height, config_.opt.input_opt.width,
            input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]);
  return true;
}

bool TrtGeneralCls::Process(const PredictorInput input) {

  input_tensor_mat_.CopyFromMat(input.img, SHDeploy::Device::CUDA,true,*stream_,-1);
  op_.Run(input_tensor_mat_,input_tensors_[0].GetSHDTensor(),*stream_);  
  context_->enqueueV3(*stream_);
  output_tensors_[0].To(Device::CPU, *stream_);
  return true;
}

bool TrtGeneralCls::GetRes(ClsPredictorOutput& res) {
  cudaStreamSynchronize(*stream_);
  float* output_data = static_cast<float*>(output_tensors_[0].HostData());
  res.id = std::distance(
      output_data,
      std::max_element(output_data,
                       output_data + output_tensors_[0].GetEleNum()));
  res.score = output_data[res.id];
  return true;
}

bool TrtGeneralCls::PreProcess(cv::Mat& img) {
  cv::resize(img, img,
             {
                 config_.opt.input_opt.width,
                 config_.opt.input_opt.height,
             });
  cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
  return false;
}
bool TrtGeneralCls::BlobFromImg(const cv::Mat& img, float* blob) {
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
REGISTER_TRTMODEL("GeneralCls", TrtGeneralCls);
}  // namespace SHDeploy
