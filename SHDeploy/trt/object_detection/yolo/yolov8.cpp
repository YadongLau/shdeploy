#include "yolov8.h"

namespace SHDeploy {
TrtYOLOV8Det::~TrtYOLOV8Det() = default;

bool TrtYOLOV8Det::LoadModel(const std::string& model_path) {
  if (FILE_POSTFIX(model_path) == TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX) ||
      FILE_POSTFIX(model_path) == ".onnx") {
    LoadONNX(model_path);
    NMSPlugin();
    BuildEngine();
    SaveTrtSerialized(model_path);
  } else if (FILE_POSTFIX(model_path) == TO_STRING(SHDEPLOY_T_MODEL_POSTFIX) ||
             FILE_POSTFIX(model_path) == ".trt") {
    if (!LoadTrt(model_path)) {
      std::string onnx_model_path(
          model_path, 0, model_path.size() - FILE_POSTFIX(model_path).length());
      onnx_model_path = onnx_model_path + TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
      if (std::filesystem::exists(onnx_model_path)) {
        LoadONNX(onnx_model_path);
        NMSPlugin();
        BuildEngine();
        SaveTrtSerialized(onnx_model_path);
      } else {
        SHDERROR << "Can't find onnx model: " << onnx_model_path << std::endl;
        return false;
      }
    }
  }
}

bool TrtYOLOV8Det::SetUp(const PredictorParam& param) {
  config_ = TrtDetYamlParser(param.config_path[0]);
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
  nvinfer1::Dims4 inputDims = {
  input_tensors_[0].GetDims().d[0], input_tensors_[0].GetDims().d[1],
  input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]};

  context_->setInputShape(input_tensors_[0].GetName().c_str(), inputDims); 

  for (int input_idx = 0; input_idx < input_tensors_.size(); ++input_idx) {
    context_->setTensorAddress(input_tensors_[input_idx].GetName().c_str(),
                              input_tensors_[input_idx].DeviceData());
  }

  for (int output_idx = 0; output_idx < output_tensors_.size(); ++output_idx) {
    context_->setTensorAddress(output_tensors_[output_idx].GetName().c_str(),
                              output_tensors_[output_idx].DeviceData());
  }
  SHDASSERT(input_tensors_[0].GetDims().d[2] == config_.opt.input_opt.height &&
                input_tensors_[0].GetDims().d[3] == config_.opt.input_opt.width,
            "input(%d,%d): height or width can't match this model(%d,%d)",
            config_.opt.input_opt.height, config_.opt.input_opt.width,
            input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]);
  return true;
}

bool TrtYOLOV8Det::Process(const PredictorInput input) {
  input_shape_list_.clear();
  scales_.clear();
  input_shape_list_.emplace_back(
      std::pair<int, int>(input.img.rows, input.img.cols));
  input_tensor_mat_.CopyFromMat(input.img, SHDeploy::Device::CUDA,true,*stream_,-1);
  op_.Run(input_tensor_mat_,input_tensors_[0].GetSHDTensor(),*stream_);
  context_->enqueueV3(*stream_);
  for (auto& out_tensor : output_tensors_) {
    out_tensor.To(Device::CPU, *stream_);
  }
  return true;
}

bool TrtYOLOV8Det::GetRes(DetPredictorOutput& res) {
  /*
   ouput_tensors:
                  num_det,
                  bboxes,
                  scores,
                  classes
  */
 
  auto op_param = std::dynamic_pointer_cast<Op::OpFusedReorderBGR2RGBNormalizationLetterBoxParam>(op_.GetParam());
  if(op_param){
    scales_.emplace_back(op_param->scale);
  }
  cudaStreamSynchronize(*stream_);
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

bool TrtYOLOV8Det::PreProcess(cv::Mat& img) {
  scales_.emplace_back(LetterBox(
      img, img, {config_.opt.input_opt.width, config_.opt.input_opt.height}, 32,
      {
          114,
          114,
          114,
      },
      true));
  cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
  return true;
}

float TrtYOLOV8Det::LetterBox(const cv::Mat& image, cv::Mat& out_image,
                              const cv::Size& new_shape, int stride,
                              const cv::Scalar& color, bool fixed_shape,
                              bool scale_up) {
  cv::Size shape = image.size();
  float r = std::min((float)new_shape.height / (float)shape.height,
                     (float)new_shape.width / (float)shape.width);

  if (!scale_up) {
    r = std::min(r, 1.0f);
  }
  int unpad_width = (int)std::round((float)shape.width * r);
  int unpad_height = (int)std::round((float)shape.height * r);

  cv::Mat tmp;

  if (shape.width != unpad_width || shape.height != unpad_height) {
    cv::resize(image, tmp, cv::Size(unpad_width, unpad_height));
  } else {
    tmp = image.clone();
  }

  float dw = new_shape.width - unpad_width;
  float dh = new_shape.height - unpad_height;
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

bool TrtYOLOV8Det::BlobFromImg(const cv::Mat& img, float* blob) {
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
bool TrtYOLOV8Det::NMSPlugin() {
  auto previous_output = network_->getOutput(0);
  network_->unmarkOutput(*previous_output);

  nvinfer1::Dims3* strides = new nvinfer1::Dims3(1, 1, 1);
  nvinfer1::Dims3* starts = new nvinfer1::Dims3(0, 0, 0);
  auto add_shuffle = network_->addShuffle(*previous_output);
  add_shuffle->setSecondTranspose({0, 2, 1});

  auto bs = add_shuffle->getOutput(0)->getDimensions().d[0];
  auto numBoxes = add_shuffle->getOutput(0)->getDimensions().d[1];
  auto temp = add_shuffle->getOutput(0)->getDimensions().d[2];
  // std::cout << "bs :" << bs << ","
  //           << "numBoxes: " << numBoxes << ","
  //           << "temp:" << temp << std::endl;
  nvinfer1::Dims3* shapes = new nvinfer1::Dims3(bs, numBoxes, 4);
  auto boxes = network_->addSlice(*add_shuffle->getOutput(0), *starts, *shapes,
                                  *strides);
  numBoxes = temp - 4;
  starts->d[2] = 4;
  shapes->d[2] = numBoxes;
  auto scores = network_->addSlice(*add_shuffle->getOutput(0), *starts, *shapes,
                                   *strides);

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
REGISTER_TRTMODEL("YOLOV8Det", TrtYOLOV8Det);
}  // namespace SHDeploy
