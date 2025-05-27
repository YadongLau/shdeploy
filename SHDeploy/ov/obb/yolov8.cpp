#include "yolov8.h"
#include <cmath>
namespace SHDeploy {

bool OVYOLOV8OBB::SetUp(const PredictorParam& param) {
  config_ = OVDetYamlParser(param.config_path[0]);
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

bool OVYOLOV8OBB::Process(const PredictorInput input) {
  input_shape_list_.clear();
  scales_.clear();
  SHDASSERT(!input.img.empty(), "input img is empty");
  cv::Mat in = input.img;

  input_shape_list_.emplace_back(
      std::pair<int, int>(input.img.rows, input.img.cols));
  PreProcess(in);
  ov::Tensor ov_input_tensor(input_tensors_[0].GetDtype(),
                             input_tensors_[0].GetGetPartialShape().get_shape(),
                             in.data);
  request_.set_tensor(input_tensors_[0].GetName(), ov_input_tensor);
  request_.infer();
  return true;
}
bool OVYOLOV8OBB::GetRes(OBBPredictorOutput& res) {
  res.instances.clear();
  // request_.wait();
  auto output_tensor = request_.get_tensor(output_tensors_[0].GetName());
  int ori_w = input_shape_list_[0].second;
  int ori_h = input_shape_list_[0].first;
  int det_w = input_tensors_[0].GetShape()[2];
  int det_h = input_tensors_[0].GetShape()[1];

  int x_offset = (det_w * scales_[0] - ori_w) / 2;
  int y_offset = (det_h * scales_[0] - ori_h) / 2;

  int out_w = output_tensors_[0].GetShape()[2];
  int out_h = output_tensors_[0].GetShape()[1];
  cv::Mat detection_outputs =
      cv::Mat(out_h, out_w, CV_32F, output_tensor.data<float>());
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

bool OVYOLOV8OBB::PreProcess(cv::Mat& img) {
  scales_.emplace_back(LetterBox(
      img, img, {config_.opt.input_opt.width, config_.opt.input_opt.height}, 32,
      {114, 114, 114}, true));
  return true;
}

bool OVYOLOV8OBB::BlobFromImg(const cv::Mat& img, float* blob) { return false; }
float OVYOLOV8OBB::LetterBox(const cv::Mat& image, cv::Mat& out_image,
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
REGISTER_OVMODEL("YOLOV8OBB", OVYOLOV8OBB);

}  // namespace SHDeploy