#include "general_seg.h"

namespace SHDeploy {

bool TrtGeneralSeg::SetUp(const PredictorParam& param) {
  config = TrtSegYamlParser(param.config_path[0]);
  trt_opt_ = config.trt_opt;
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
  return true;
}

bool TrtGeneralSeg::Process(const PredictorInput input) {
  nvinfer1::Dims4 inputDims = {1, 3, config.opt.input_opt.height,
                               config.opt.input_opt.width};
  context_->setInputShape(input_tensors_[0].GetName().c_str(), inputDims);

  cv::Mat in = input.img;
  PreProcess(in);
  BlobFromImg(in, (float*)input_tensors_[0].HostData());

  input_tensors_[0].To(Device::GPU, stream_);

  context_->setTensorAddress(input_tensors_[0].GetName().c_str(),
                             input_tensors_[0].DeviceData());
  context_->setTensorAddress(output_tensors_[0].GetName().c_str(),
                             output_tensors_[0].DeviceData());

  context_->enqueueV3(stream_);

  output_tensors_[0].To(Device::CPU, stream_);
}

bool TrtGeneralSeg::GetRes(SegPredictorOutput& res) {
  cudaStreamSynchronize(stream_);
  int64_t* h_out1 = static_cast<int64_t*>(output_tensors_[0].HostData());

  res.labelMap = cv::Mat(output_tensors_[0].GetDims().d[2],
                         output_tensors_[0].GetDims().d[3], CV_8UC1, h_out1);
  //   int maxid = 0;
  //   for (int i = 0; i < output_tensors_[0].GetEleNum(); ++i) {
  //     if (h_out1[i] > h_out1[maxid]) {
  //       maxid = i;
  //     }
  //   }
  //   res.id = maxid;
  //   res.score = h_out1[maxid];
  return true;
}

bool TrtGeneralSeg::PreProcess(cv::Mat& img) {
  cv::resize(img, img,
             {
                 config.opt.input_opt.width,
                 config.opt.input_opt.height,
             });
  cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
  return false;
}
bool TrtGeneralSeg::BlobFromImg(const cv::Mat& img, float* blob) {
  int channels = 3;
  int img_h = img.rows;
  int img_w = img.cols;
#pragma omp parallel for
  for (int c = 0; c < channels; c++) {
    for (size_t h = 0; h < img_h; h++) {
      for (size_t w = 0; w < img_w; w++) {
        blob[c * img_w * img_h + h * img_w + w] =
            (((float)img.at<cv::Vec3b>(h, w)[c] / 255.0) -
             config.opt.input_opt.means[c]) /
            config.opt.input_opt.stds[c];
      }
    }
  }
  return true;
}
REGISTER_TRTMODEL("TRT_GeneralSeg", TrtGeneralSeg);
}  // namespace SHDeploy
