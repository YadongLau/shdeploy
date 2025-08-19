#include "yolov8_trt_cpu.h"
#include <opencv2/opencv.hpp>

namespace SHDeploy {
TrtYOLOV8DetCPU::~TrtYOLOV8DetCPU() = default;

bool TrtYOLOV8DetCPU::LoadModel(const std::string& model_path) {
  if (FILE_POSTFIX(model_path) == TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX) ||
      FILE_POSTFIX(model_path) == ".onnx") {
    LoadONNX(model_path);
    NMSPlugin();
    BuildEngine();
    SaveTrtSerialized(model_path);
  } else if (FILE_POSTFIX(model_path) == TO_STRING(SHDEPLOY_T_MODEL_POSTFIX) ||
             FILE_POSTFIX(model_path) == ".trt") {
      if (!LoadTrt(model_path)) {
        SHDWARNING << "load t model failed, will try regenerating t file again"
                    << std::endl;
        std::string base_path = model_path.substr(0, model_path.size() - FILE_POSTFIX(model_path).length());
        std::string model_path2;
        if (std::filesystem::exists(base_path +
                                    TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX))) {
          model_path2 = base_path + TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
        } else if (std::filesystem::exists(base_path + ".onnx")) {
          model_path2 = base_path + ".onnx";
        } else {
          SHDERROR << "Can't find model: " << base_path << std::endl;
          return false;
        }
        LoadONNX(model_path2);
        NMSPlugin();
        BuildEngine();
        SaveTrtSerialized(model_path2);
      }
  }
  return true;
}

bool TrtYOLOV8DetCPU::SetUp(const PredictorParam& param) {
  config_ = TrtDetYamlParser(param.config_path[0]);
  trt_opt_ = config_.trt_opt;
  const std::string model_path = param.model_path[0];
  LoadModel(model_path);
  InitIO();
  SHDASSERT(input_tensors_[0].GetDims().d[2] == config_.opt.input_opt.height &&
                input_tensors_[0].GetDims().d[3] == config_.opt.input_opt.width,
            "input(%d,%d): height or width can't match this model(%d,%d)",
            config_.opt.input_opt.height, config_.opt.input_opt.width,
            input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]);
  return true;
}

bool TrtYOLOV8DetCPU::PreProcess(cv::Mat& img) {
  float inv_scale = LetterBox(img, img,
                              {config_.opt.input_opt.width,
                               config_.opt.input_opt.height},
                              32, cv::Scalar(114,114,114), true);
  scales_.emplace_back(inv_scale);
  cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
  return true;
}

float TrtYOLOV8DetCPU::LetterBox(const cv::Mat& image, cv::Mat& out_image,
                              const cv::Size& new_shape, int stride,
                              const cv::Scalar& color, bool fixed_shape,
                              bool scale_up) {
  cv::Size shape = image.size();
  float r = std::min((float)new_shape.height / (float)shape.height,
                     (float)new_shape.width / (float)shape.width);
  if (!scale_up) {
    r = std::min(r, 1.0f);
  }
  int new_unpad_w = (int)std::round((float)shape.width * r);
  int new_unpad_h = (int)std::round((float)shape.height * r);

  cv::Mat tmp;
  if (shape.width != new_unpad_w || shape.height != new_unpad_h) {
    cv::resize(image, tmp, cv::Size(new_unpad_w, new_unpad_h), 0, 0,
               cv::INTER_LINEAR);
  } else {
    tmp = image;
  }

  float dw = new_shape.width - new_unpad_w;
  float dh = new_shape.height - new_unpad_h;

  if (!fixed_shape) {
    dw = (float)((int)dw % stride);
    dh = (float)((int)dh % stride);
  }

  dw /= 2.0f;
  dh /= 2.0f;

  int top = int(std::round(dh - 0.1f));
  int bottom = int(std::round(dh + 0.1f));
  int left = int(std::round(dw - 0.1f));
  int right = int(std::round(dw + 0.1f));

  pad_left_ = left; pad_top_ = top; pad_right_ = right; pad_bottom_ = bottom;

  cv::copyMakeBorder(tmp, out_image, top, bottom, left, right,
                     cv::BORDER_CONSTANT, color);

  return 1.0f / r;
}

bool TrtYOLOV8DetCPU::BlobFromImg(const cv::Mat& img, float* blob) {
  const int img_h = img.rows;
  const int img_w = img.cols;
  const float mean0 = config_.opt.input_opt.means[0];
  const float mean1 = config_.opt.input_opt.means[1];
  const float mean2 = config_.opt.input_opt.means[2];
  const float std0 = config_.opt.input_opt.stds[0];
  const float std1 = config_.opt.input_opt.stds[1];
  const float std2 = config_.opt.input_opt.stds[2];
  for (int h = 0; h < img_h; ++h) {
    const cv::Vec3b* row = img.ptr<cv::Vec3b>(h);
    for (int w = 0; w < img_w; ++w) {
      const cv::Vec3b& pix = row[w];
      const size_t base = static_cast<size_t>(h) * img_w + w;
      blob[0 * img_w * img_h + base] = (static_cast<float>(pix[0]) - mean0) / std0;
      blob[1 * img_w * img_h + base] = (static_cast<float>(pix[1]) - mean1) / std1;
      blob[2 * img_w * img_h + base] = (static_cast<float>(pix[2]) - mean2) / std2;
    }
  }
  return true;
}

bool TrtYOLOV8DetCPU::Process(const PredictorInput input) {
  input_shape_list_.clear();
  scales_.clear();
  input_shape_list_.emplace_back(
      std::pair<int, int>(input.img.rows, input.img.cols));

  cv::Mat cpu_img = input.img;
  PreProcess(cpu_img);
  BlobFromImg(cpu_img, (float*)input_tensors_[0].HostData());
  input_tensors_[0].To(Device::CUDA, *stream_);

  context_->enqueueV3(*stream_);
  for (auto& out_tensor : output_tensors_) {
    out_tensor.To(Device::CPU, *stream_);
  }
  return true;
}

bool TrtYOLOV8DetCPU::GetRes(DetPredictorOutput& res) {
  cudaStreamSynchronize(*stream_);
  res.instances.clear();
  int det_w = input_tensors_[0].GetDims().d[3];
  int det_h = input_tensors_[0].GetDims().d[2];
  int ori_w = input_shape_list_[0].second;
  int ori_h = input_shape_list_[0].first;
  const int x_offset = pad_left_;
  const int y_offset = pad_top_;
  int* det_num = static_cast<int*>(output_tensors_[0].HostData());
  float* bboxes = static_cast<float*>(output_tensors_[1].HostData());
  float* scores = static_cast<float*>(output_tensors_[2].HostData());
  int* classes = static_cast<int*>(output_tensors_[3].HostData());
  for (int i = 0; i < det_num[0]; i++) {
    DetInstance ins;
    float score = scores[i];
    float x0 = (bboxes[i * 4] - x_offset) * scales_[0];
    float y0 = (bboxes[i * 4 + 1] - y_offset) * scales_[0];
    float x1 = (bboxes[i * 4 + 2] - x_offset) * scales_[0];
    float y1 = (bboxes[i * 4 + 3] - y_offset) * scales_[0];
    x0 = std::max(std::min(x0, (float)(ori_w - 1)), 0.f);
    y0 = std::max(std::min(y0, (float)(ori_h - 1)), 0.f);
    x1 = std::max(std::min(x1, (float)(ori_w - 1)), 0.f);
    y1 = std::max(std::min(y1, (float)(ori_h - 1)), 0.f);
    ins.score = score;
    ins.id = classes[i];
    ins.x = x0;
    ins.y = y0;
    ins.w = x1 - x0;
    ins.h = y1 - y0;
    res.instances.push_back(ins);
  }
  return true;
}

bool TrtYOLOV8DetCPU::NMSPlugin() {
  auto previous_output = network_->getOutput(0);
  network_->unmarkOutput(*previous_output);

  nvinfer1::Dims3* strides = new nvinfer1::Dims3(1, 1, 1);
  nvinfer1::Dims3* starts = new nvinfer1::Dims3(0, 0, 0);
  auto add_shuffle = network_->addShuffle(*previous_output);
  add_shuffle->setSecondTranspose({0, 2, 1});

  auto bs = add_shuffle->getOutput(0)->getDimensions().d[0];
  auto numBoxes = add_shuffle->getOutput(0)->getDimensions().d[1];
  auto temp = add_shuffle->getOutput(0)->getDimensions().d[2];
  nvinfer1::Dims3* shapes = new nvinfer1::Dims3(bs, numBoxes, 4);
  auto boxes = network_->addSlice(*add_shuffle->getOutput(0), *starts, *shapes,
                                  *strides);
  numBoxes = temp - 4;
  starts->d[2] = 4;
  shapes->d[2] = numBoxes;
  auto scores = network_->addSlice(*add_shuffle->getOutput(0), *starts, *shapes,
                                   *strides);

  initLibNvInferPlugins(&TrtLogger, "");
  auto registry =
      nvinfer1::getBuilderPluginRegistry(nvinfer1::EngineCapability::kDEFAULT);
  auto creator = registry->getPluginCreator("EfficientNMS_TRT", "1");
  std::vector<nvinfer1::PluginField> fc;
  int pdata1[] = {-1};
  int pdata2[] = {config_.opt.task_opt.max_bbox_num};
  float pdata3[] = {config_.opt.task_opt.bbox_threshold};
  float pdata4[] = {config_.opt.task_opt.nms_threshold};
  int pdata5[] = {1};
  int pdata6[] = {0};
  fc.push_back(nvinfer1::PluginField("background_class", pdata1,
                                     nvinfer1::PluginFieldType::kINT32));
  fc.push_back(nvinfer1::PluginField("max_output_boxes", pdata2,
                                     nvinfer1::PluginFieldType::kINT32));
  fc.push_back(nvinfer1::PluginField("score_threshold", pdata3,
                                     nvinfer1::PluginFieldType::kFLOAT32));
  fc.push_back(nvinfer1::PluginField("iou_threshold", pdata4,
                                     nvinfer1::PluginFieldType::kFLOAT32));
  fc.push_back(nvinfer1::PluginField("box_coding", pdata5,
                                     nvinfer1::PluginFieldType::kINT32));
  fc.push_back(nvinfer1::PluginField("score_activation", pdata6,
                                     nvinfer1::PluginFieldType::kINT32));
  auto fc2 = new nvinfer1::PluginFieldCollection();
  fc2->fields = fc.data();
  fc2->nbFields = fc.size();
  auto nmsLayer = creator->createPlugin("nms_layer", fc2);
  std::vector<nvinfer1::ITensor*> layerInputs = {boxes->getOutput(0),
                                                 scores->getOutput(0)};

  auto layer = network_->addPluginV2(layerInputs.data(), 2, *nmsLayer);
  layer->getOutput(0)->setName("num");
  layer->getOutput(1)->setName("boxes");
  layer->getOutput(2)->setName("scores");
  layer->getOutput(3)->setName("classes");
  for (int i = 0; i < 4; ++i) {
    network_->markOutput(*layer->getOutput(i));
  }
  nmsLayer->destroy();
  return true;
}
REGISTER_TRTMODEL("YOLOV8DetCPU", TrtYOLOV8DetCPU);
}  // namespace SHDeploy


