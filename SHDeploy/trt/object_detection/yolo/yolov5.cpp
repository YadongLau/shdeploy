#include "yolov5.h"

namespace SHDeploy {
bool TrtYOLOV5Det::LoadModel(const std::string& model_path) {
  const char* model_postfix = strrchr(model_path.c_str(), '.');
  std::string model_postfix_str(model_postfix);
  if (model_postfix_str == TO_STRING(SHDEPLOY_T_MODEL_POSTFIX)) {
    LoadONNX(model_path);
    NMSPlugin();
    BuildEngine();
    SaveTrtSerialized(model_path);
  } else if (model_postfix_str == TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX)) {
    if (!LoadTrt(model_path)) {
      std::string onnx_model_path(
          model_path, 0, model_path.size() - model_postfix_str.length());
      onnx_model_path = onnx_model_path + TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
      if (std::filesystem::exists(onnx_model_path)) {
        LoadONNX(onnx_model_path);
        NMSPlugin();
        BuildEngine();
        SaveTrtSerialized(onnx_model_path);
      } else {
        SHDERROR << "Can't find  model: " << onnx_model_path << std::endl;
        return false;
      }
    }
  }
}

bool TrtYOLOV5Det::SetUp(const PredictorParam& param) {
  cudaStreamCreate(&stream_);
  config_ = TrtDetYamlParser(param.config_path[0]);
  trt_opt_ = config_.trt_opt;
  const std::string model_path = param.model_path[0];
  const char* model_postfix = strrchr(model_path.c_str(), '.');
  std::string model_postfix_str(model_postfix);
  if (model_postfix_str == TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX)) {
    LoadONNX(model_path);
    NMSPlugin();
    BuildEngine();
    SaveTrtSerialized(model_path);
  } else if (model_postfix_str == TO_STRING(SHDEPLOY_T_MODEL_POSTFIX)) {
    if (!LoadTrt(model_path)) {
      std::string onnx_model_path(
          model_path, 0, model_path.size() - model_postfix_str.length());
      onnx_model_path = onnx_model_path + TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
      if (std::filesystem::exists(onnx_model_path)) {
        LoadONNX(onnx_model_path);
        NMSPlugin();
        BuildEngine();
        SaveTrtSerialized(onnx_model_path);
      } else {
        SHDERROR << "Can't find model: " << onnx_model_path << std::endl;
        return false;
      }
    }
  }
  InitIO();
  SHDASSERT(input_tensors_[0].GetDims().d[2] == config_.opt.input_opt.height &&
                input_tensors_[0].GetDims().d[3] == config_.opt.input_opt.width,
            "input(%d,%d): height or width can't match this model(%d,%d)",
            config_.opt.input_opt.height, config_.opt.input_opt.width,
            input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]);
  return true;
}

bool TrtYOLOV5Det::Process(const PredictorInput input) {
  input_shape_list_.clear();
  scales_.clear();
  input_shape_list_.emplace_back(
      std::pair<int, int>(input.img.rows, input.img.cols));
  nvinfer1::Dims4 inputDims = {
      input_tensors_[0].GetDims().d[0], input_tensors_[0].GetDims().d[1],
      input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]};
  context_->setInputShape(input_tensors_[0].GetName().c_str(), inputDims);

  cv::Mat in = input.img;
  PreProcess(in);
  BlobFromImg(in, (float*)input_tensors_[0].HostData());

  input_tensors_[0].To(Device::GPU, stream_);

  for (int input_idx = 0; input_idx < input_tensors_.size(); ++input_idx) {
    context_->setTensorAddress(input_tensors_[input_idx].GetName().c_str(),
                               input_tensors_[input_idx].DeviceData());
  }
  for (int output_idx = 0; output_idx < output_tensors_.size(); ++output_idx) {
    context_->setTensorAddress(output_tensors_[output_idx].GetName().c_str(),
                               output_tensors_[output_idx].DeviceData());
  }

  context_->enqueueV3(stream_);

  for (auto& out_tensor : output_tensors_) {
    out_tensor.To(Device::CPU, stream_);
  }
  return true;
}

bool TrtYOLOV5Det::GetRes(DetPredictorOutput& res) {
  /*
   ouput_tensors:
                  num_det,
                  bboxes,
                  scores,
                  classes
  */
  cudaStreamSynchronize(stream_);
  res.instances.clear();
  int det_w = input_tensors_[0].GetDims().d[3];
  int det_h = input_tensors_[0].GetDims().d[2];
  int ori_w = input_shape_list_[0].second;
  int ori_h = input_shape_list_[0].first;
  int x_offset = (det_w * scales_[0] - ori_w) / 2;
  int y_offset = (det_h * scales_[0] - ori_h) / 2;
  int* det_num = static_cast<int*>(output_tensors_[0].HostData());
  float* bboxes = static_cast<float*>(output_tensors_[1].HostData());
  float* scores = static_cast<float*>(output_tensors_[2].HostData());
  int* classes = static_cast<int*>(output_tensors_[3].HostData());
  for (int i = 0; i < det_num[0]; i++) {
    DetInstance ins;
    float score = scores[i];
    float x0 = bboxes[i * 4] * scales_[0] - x_offset;
    float y0 = bboxes[i * 4 + 1] * scales_[0] - y_offset;
    float x1 = bboxes[i * 4 + 2] * scales_[0] - x_offset;
    float y1 = bboxes[i * 4 + 3] * scales_[0] - y_offset;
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

bool TrtYOLOV5Det::PreProcess(cv::Mat& img) {
  scales_.emplace_back(LetterBox(
      img, img, {config_.opt.input_opt.width, config_.opt.input_opt.height}, 32,
      {
          114,
          114,
          114,
      },
      true));
  cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
  return false;
}
float TrtYOLOV5Det::LetterBox(const cv::Mat& image, cv::Mat& out_image,
                              const cv::Size& new_shape, int stride,
                              const cv::Scalar& color, bool fixed_shape,
                              bool scale_up) {
  cv::Size shape = image.size();
  float r = std::min((float)new_shape.height / (float)shape.height,
                     (float)new_shape.width / (float)shape.width);
  if (!scale_up) {
    r = std::min(r, 1.0f);
  }
  int new_unpad[2]{(int)std::round((float)shape.width * r),
                   (int)std::round((float)shape.height * r)};

  cv::Mat tmp;
  if (shape.width != new_unpad[0] || shape.height != new_unpad[1]) {
    cv::resize(image, tmp, cv::Size(new_unpad[0], new_unpad[1]));
  } else {
    tmp = image.clone();
  }

  float dw = new_shape.width - new_unpad[0];
  float dh = new_shape.height - new_unpad[1];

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
  cv::copyMakeBorder(tmp, out_image, top, bottom, left, right,
                     cv::BORDER_CONSTANT, color);

  return 1.0f / r;
}
bool TrtYOLOV5Det::BlobFromImg(const cv::Mat& img, float* blob) {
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
bool TrtYOLOV5Det::NMSPlugin() {
  nvinfer1::ITensor* previous_output = network_->getOutput(0);
  network_->unmarkOutput(*previous_output);
  // output [1,8400,85]
  // slice boxes, obj_score, class_score
  nvinfer1::Dims3* strides = new nvinfer1::Dims3(1, 1, 1);
  nvinfer1::Dims3* starts = new nvinfer1::Dims3(0, 0, 0);
  auto bs = previous_output->getDimensions().d[0];
  auto numBoxes = previous_output->getDimensions().d[1];
  auto temp = previous_output->getDimensions().d[2];

  // [0,0,0],[1,8400,4],[1,1,1]
  nvinfer1::Dims3* shapes = new nvinfer1::Dims3(bs, numBoxes, 4);
  auto boxes = network_->addSlice(*previous_output, *starts, *shapes, *strides);
  int32_t numClasses = temp - 5;
  starts->d[2] = 4;
  shapes->d[2] = 1;
  // [0,0,4],[1,8400,1],[1,1,1]
  auto objScore =
      network_->addSlice(*previous_output, *starts, *shapes, *strides);
  starts->d[2] = 5;
  shapes->d[2] = numClasses;
  // [0,0,5],[1,8400,80],[1,1,1]
  auto scores =
      network_->addSlice(*previous_output, *starts, *shapes, *strides);
  // scores = obj_scores * class_scores => [bs, num_boxes,nc]
  auto updateScores =
      network_->addElementWise(*objScore->getOutput(0), *scores->getOutput(0),
                               nvinfer1::ElementWiseOperation::kPROD);
  /*
          "plugin_version": "1",
          "background_class" : -1, # no background class
          "max_output_boxes" : detections_per_img,
          "score_threshold" : score_thresh,
          "iou_threshold" : nms_thresh,
          "score_activation" : False,
          "box_coding" : 1,
  */
  /*
        new parameter:
        "plugin_version": "1",
        "background_class": -1,  # no background class
        "max_output_boxes": detections_per_img,
        "score_threshold": score_thresh,
        "iou_threshold": nms_thresh,
        "score_activation": False,
        "box_coding": 1,
  */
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
                                                 updateScores->getOutput(0)};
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
REGISTER_TRTMODEL("YOLOV5Det", TrtYOLOV5Det);
}  // namespace SHDeploy
