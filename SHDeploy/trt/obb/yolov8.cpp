#include "yolov8.h"

namespace SHDeploy {
TrtYOLOV8OBB::~TrtYOLOV8OBB() = default;

bool TrtYOLOV8OBB::LoadModel(const std::string& model_path) {
  if (FILE_POSTFIX(model_path) == TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX) ||
      FILE_POSTFIX(model_path) == ".onnx") {
    LoadONNX(model_path);
    BuildEngine();
    SaveTrtSerialized(model_path);
  } else if (FILE_POSTFIX(model_path) == TO_STRING(SHDEPLOY_T_MODEL_POSTFIX) ||
             FILE_POSTFIX(model_path) == ".trt") {
      if (!LoadTrt(model_path)) {
        SHDWARNING << "load t model failed, will try regenerating t file again"
                    << std::endl;
        std::string base_path = model_path.substr(0, model_path.size() - FILE_POSTFIX(model_path).length());
        std::string model_path;
        if (std::filesystem::exists(base_path +
                                    TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX))) {
          model_path = base_path + TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
        } else if (std::filesystem::exists(base_path + ".onnx")) {
          model_path = base_path + ".onnx";
        } else {
          SHDERROR << "Can't find model: " << base_path << std::endl;
          return false;
        }
        LoadONNX(model_path);
        BuildEngine();
        SaveTrtSerialized(model_path);
      }
  }
}

bool TrtYOLOV8OBB::SetUp(const PredictorParam& param) {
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

  SHDASSERT(input_tensors_[0].GetDims().d[2] == config_.opt.input_opt.height &&
                input_tensors_[0].GetDims().d[3] == config_.opt.input_opt.width,
            "input(%d,%d): height or width can't match this model(%d,%d)",
            config_.opt.input_opt.height, config_.opt.input_opt.width,
            input_tensors_[0].GetDims().d[2], input_tensors_[0].GetDims().d[3]);
  return true;
}

bool TrtYOLOV8OBB::Process(const PredictorInput input) {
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

bool TrtYOLOV8OBB::GetRes(OBBPredictorOutput& res) {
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
  int out_w = output_tensors_[0].GetDims().d[2];
  int out_h = output_tensors_[0].GetDims().d[1];
  cv::Mat detection_outputs =
      cv::Mat(out_h, out_w, CV_32F, output_tensors_[0].HostData());
  std::vector<int> class_list;
  std::vector<float> confidence_list;
  std::vector<cv::RotatedRect> box_list;
  for (int i = 0; i < detection_outputs.cols; ++i) {
    const cv::Mat classes_scores =
        detection_outputs.col(i).rowRange(4, detection_outputs.rows - 1 );
    cv::Point class_id;
    double score;
    cv::minMaxLoc(classes_scores, nullptr, &score, nullptr,
                  &class_id);  // Find the class with the highest score

    // Check if the detection meets the confidence threshold
    if (score > config_.opt.task_opt.bbox_threshold) {
      class_list.push_back(class_id.y);
      confidence_list.push_back(score);

      const float x = detection_outputs.at<float>(0, i);
      const float y = detection_outputs.at<float>(1, i);
      const float w = detection_outputs.at<float>(2, i);
      const float h = detection_outputs.at<float>(3, i);
      const float angle = detection_outputs.at<float>(detection_outputs.rows - 1, i) / 3.14 / 2  * 360;
      cv::RotatedRect box;
      box.center.x = x;
      box.center.y = y;
      box.size.width = static_cast<int>(w);
      box.size.height = static_cast<int>(h);
      box.angle = static_cast<float>(angle);
      box_list.push_back(box);
    }
  }

  // Apply Non-Maximum Suppression (NMS) to filter overlapping bounding boxes
  std::vector<int> NMS_result;
  cv::dnn::NMSBoxes(box_list, confidence_list,
                    config_.opt.task_opt.bbox_threshold,
                    config_.opt.task_opt.nms_threshold, NMS_result);
  for (int i = 0; i < NMS_result.size(); ++i) {
    OBBInstance ins;
    const unsigned short id = NMS_result[i];
    ins.id = class_list[id];
    ins.score = confidence_list[id];
    ins.x = box_list[id].center.x * scales_[0] - x_offset;
    ins.y = box_list[id].center.y * scales_[0] - y_offset;
    ins.w = box_list[id].size.width * scales_[0];
    ins.h = box_list[id].size.height * scales_[0];
    ins.angle = box_list[id].angle;
    res.instances.emplace_back(ins);
  }
  return true;
}

REGISTER_TRTMODEL("YOLOV8OBB", TrtYOLOV8OBB);
}  // namespace SHDeploy
