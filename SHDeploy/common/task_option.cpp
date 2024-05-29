#include "task_option.h"

namespace SHDeploy {
void ClsYamlParser::Parse() {
  this->ParseInputOption();
  SHDASSERT(GetConfig()["model"], "Missing 'model' configuration");
  const YAML::Node& model_node = GetConfig()["model"];
  SHDASSERT(model_node["class_num"],
            "Missing 'model: class_num' configuration");
  SHDASSERT(model_node["threshold"],
            "Missing 'model: threshold' configuration");

  this->task_opt.class_num = model_node["class_num"].as<int>();
  this->task_opt.threshold = model_node["threshold"].as<float>();
};
void SegYamlParser::Parse() {
  this->ParseInputOption();
  SHDASSERT(GetConfig()["model"], "Missing 'model' configuration");
  const YAML::Node& model_node = GetConfig()["model"];
  SHDASSERT(model_node["class_num"],
            "Missing 'model: class_num' configuration");
  SHDASSERT(model_node["threshold"],
            "Missing 'model: threshold' configuration");
  this->task_opt.class_num = model_node["class_num"].as<int>();
  this->task_opt.threshold = model_node["threshold"].as<float>();
};
void DetYamlParser::Parse() {
  this->ParseInputOption();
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
  this->task_opt.class_num = model_node["class_num"].as<int>();
  this->task_opt.max_bbox_num = model_node["max_bbox_num"].as<int>();
  this->task_opt.nms_threshold = model_node["nms_threshold"].as<float>();
  this->task_opt.bbox_threshold = model_node["bbox_threshold"].as<float>();
}
void TwoStageDetYamlParser::Parse() {
  this->ParseInputOption();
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
  this->task_opt.proposal_roi_num = model_node["proposal_roi_num"].as<int>();
  this->task_opt.proposal_roi_nms_score_threshold =
      model_node["proposal_roi_nms_score_threshold"].as<int>();
  this->task_opt.proposal_roi_nms_iou_threshold =
      model_node["proposal_roi_nms_iou_threshold"].as<int>();
  this->task_opt.base_option.class_num = model_node["class_num"].as<int>();
  this->task_opt.base_option.max_bbox_num =
      model_node["max_bbox_num"].as<int>();
  this->task_opt.base_option.nms_threshold =
      model_node["nms_threshold"].as<float>();
  this->task_opt.base_option.bbox_threshold =
      model_node["bbox_threshold"].as<float>();
}
}  // namespace SHDeploy
