#include "task_option.h"

namespace SHDeploy {

void BaseYamlParser::Parse() {
  ParseInputOption();
  ParseModelOption();
};
void ClsYamlParser::Parse() {
  ParseInputOption();
  ParseModelOption();
  SHDASSERT(GetConfig()["model"], "Missing 'model' configuration");
  const YAML::Node& model_node = GetConfig()["model"];
  SHDASSERT(model_node["class_num"],
            "Missing 'model: class_num' configuration");
  this->task_opt.class_num = model_node["class_num"].as<int>();
};
void SegYamlParser::Parse() {
  ParseInputOption();
  ParseModelOption();
  SHDASSERT(GetConfig()["model"], "Missing 'model' configuration");
  const YAML::Node& model_node = GetConfig()["model"];
  SHDASSERT(model_node["class_num"],
            "Missing 'model: class_num' configuration");
  SHDASSERT(model_node["labels"],
            "Missing 'model: labels' configuration");
  SHDASSERT(model_node["threshold"],
            "Missing 'model: threshold' configuration");
  task_opt.class_num = model_node["class_num"].as<int>();
  task_opt.threshold = model_node["threshold"].as<float>();
  task_opt.label = model_node["labels"].as<std::vector<std::string>>();
};
void DetYamlParser::Parse() {
  ParseInputOption();
  ParseModelOption();
  SHDASSERT(GetConfig()["model"], "Missing 'model' configuration");
  const YAML::Node& model_node = GetConfig()["model"];
  SHDASSERT(model_node["class_num"],
            "Missing 'model: class_num' configuration");
  SHDASSERT(model_node["max_bbox_num"],
            "Missing 'model: max_bbox_num' configuration");
  SHDASSERT(model_node["nms_threshold"],
            "Missing 'model: nms_threshold' configuration");
  SHDASSERT(model_node["bbox_threshold"],
            "Missing 'model: bbox_threshold' configuration");
  task_opt.class_num = model_node["class_num"].as<int>();
  task_opt.max_bbox_num = model_node["max_bbox_num"].as<int>();
  task_opt.nms_threshold = model_node["nms_threshold"].as<float>();
  task_opt.bbox_threshold = model_node["bbox_threshold"].as<float>();
}
void TwoStageDetYamlParser::Parse() {
  ParseInputOption();
  ParseModelOption();
  SHDASSERT(GetConfig()["model"], "Missing 'model' configuration");
  const YAML::Node& model_node = GetConfig()["model"];
  SHDASSERT(model_node["proposal_roi_num"],
            "Missing 'model: proposal_roi_num' configuration");
  SHDASSERT(model_node["proposal_roi_nms_score_threshold"],
            "Missing 'model: proposal_roi_nms_score_threshold' configuration");
  SHDASSERT(model_node["proposal_roi_nms_iou_threshold"],
            "Missing 'model: proposal_roi_nms_iou_threshold' configuration");
  SHDASSERT(model_node["class_num"],
            "Missing 'model: class_num' configuration");
  SHDASSERT(model_node["max_bbox_num"],
            "Missing 'model: max_bbox_num' configuration");
  SHDASSERT(model_node["nms_threshold"],
            "Missing 'model: nms_threshold' configuration");
  SHDASSERT(model_node["bbox_threshold"],
            "Missing 'model: bbox_threshold' configuration");
  task_opt.proposal_roi_num = model_node["proposal_roi_num"].as<int>();
  task_opt.proposal_roi_nms_score_threshold =
      model_node["proposal_roi_nms_score_threshold"].as<int>();
  task_opt.proposal_roi_nms_iou_threshold =
      model_node["proposal_roi_nms_iou_threshold"].as<int>();
  task_opt.base_option.class_num = model_node["class_num"].as<int>();
  task_opt.base_option.max_bbox_num =
      model_node["max_bbox_num"].as<int>();
  task_opt.base_option.nms_threshold =
      model_node["nms_threshold"].as<float>();
  task_opt.base_option.bbox_threshold =
      model_node["bbox_threshold"].as<float>();
}
void UnsupervisedYamlParser::Parse() {
  ParseInputOption();
  ParseModelOption();
  SHDASSERT(GetConfig()["model"], "Missing 'model' configuration");
  const YAML::Node& model_node = GetConfig()["model"];
  SHDASSERT(model_node["min"], "Missing 'model: min' configuration");
  SHDASSERT(model_node["max"], "Missing 'model: max' configuration");
  SHDASSERT(model_node["image_threshold"],
            "Missing 'model: image_threshold' configuration");
  SHDASSERT(model_node["pixel_threshold"],
            "Missing 'model: pixel_threshold' configuration");
  SHDASSERT(model_node["class_num"],
            "Missing 'model: class_num' configuration");
  SHDASSERT(model_node["threshold"],
            "Missing 'model: threshold' configuration");
  task_opt.min = model_node["min"].as<float>();
  task_opt.max = model_node["max"].as<float>();
  task_opt.image_threshold = model_node["image_threshold"].as<float>();
  task_opt.pixel_threshold = model_node["pixel_threshold"].as<float>();
  task_opt.class_num = model_node["class_num"].as<int>();
  task_opt.threshold = model_node["threshold"].as<float>();
}
}  // namespace SHDeploy
