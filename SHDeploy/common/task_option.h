#ifndef SHD_TASK_OPTION_H
#define SHD_TASK_OPTION_H
#include <yaml-cpp/yaml.h>

#include <iostream>
#include <string>
#include <vector>

#include "log.h"
namespace SHDeploy {
struct InputOption {
  int width;
  int height;
  int batch_size;
  std::vector<float> means;
  std::vector<float> stds;
  std::string String() {
    std::string str = "";
    str += "width: " + std::to_string(width) + "\n";
    str += "height: " + std::to_string(height) + "\n";
    str += "batch_size: " + std::to_string(batch_size) + "\n";
    str += "means: ";
    for (auto mean : means) {
      str += std::to_string(mean) + " ";
    }
    str += "\n";
    str += "stds: ";
    for (auto std : stds) {
      str += std::to_string(std) + " ";
    }
    str += "\n";
    return str;
  }
};
struct ClsOption {
  int class_num;
  float threshold = 0.5f;
  std::string String() {
    std::string str = "";
    str += "class_num: " + std::to_string(class_num) + "\n";
    str += "threshold: " + std::to_string(threshold) + "\n";
    return str;
  }
};
struct SegOption {
  int class_num;
  float threshold = 0.5f;
  std::string String() {
    std::string str = "";
    str += "class_num: " + std::to_string(class_num) + "\n";
    str += "threshold: " + std::to_string(threshold) + "\n";
    return str;
  }
};
struct DetOption {
  int class_num;
  int max_bbox_num = 100;
  float nms_threshold = 0.5f;
  float bbox_threshold = 0.5f;
  std::string String() {
    std::string str = "";
    str += "class_num: " + std::to_string(class_num) + "\n";
    str += "max_bbox_num: " + std::to_string(max_bbox_num) + "\n";
    str += "nms_threshold: " + std::to_string(nms_threshold) + "\n";
    str += "bbox_threshold: " + std::to_string(bbox_threshold) + "\n";
    return str;
  }
};

struct TwoStageDetOption {
  int proposal_roi_num = 1000;
  int proposal_roi_nms_score_threshold = 0.5f;
  float proposal_roi_nms_iou_threshold = 0.7f;
  DetOption base_option;
  std::string String() {
    std::string str = "";
    str += "proposal_roi_num: " + std::to_string(proposal_roi_num) + "\n";
    str += "proposal_roi_nms_score_threshold: " +
           std::to_string(proposal_roi_nms_score_threshold) + "\n";
    str += "proposal_roi_nms_iou_threshold: " +
           std::to_string(proposal_roi_nms_iou_threshold) + "\n";
    str += base_option.String() + "\n";
    return str;
  }
};

template <class T>
class BaseYamlParser {
 public:
  BaseYamlParser() {}
  BaseYamlParser(std::string yaml_path) {
    try {
      config = YAML::LoadFile(yaml_path);
    } catch (const YAML::Exception& e) {
      SHDASSERT(false, "Error loading YAML file: %s", yaml_path.c_str());
    }
  }
  YAML::Node GetConfig() { return config; }
  std::string String() { return input_opt.String() + task_opt.String(); }
  InputOption input_opt;
  T task_opt;

 protected:
  YAML::Node config;
  void ParseInputOption();
};

template <class T>
inline void BaseYamlParser<T>::ParseInputOption() {
  SHDASSERT(config["input"], "Missing 'input' configuration");
  const YAML::Node& input_node = config["input"];
  SHDASSERT(input_node["width"], "Missing 'input : width' configuration");
  SHDASSERT(input_node["height"], "Missing 'input : height' configuration");
  SHDASSERT(input_node["batch_size"],
            "Missing 'input : batch_size' configuration");
  SHDASSERT(input_node["means"], "Missing 'input : means' configuration");
  SHDASSERT(input_node["stds"], "Missing 'input : stds' configuration");
  input_opt.width = config["input"]["width"].as<int>();
  input_opt.height = config["input"]["height"].as<int>();
  input_opt.batch_size = config["input"]["batch_size"].as<int>();
  input_opt.means = config["input"]["means"].as<std::vector<float>>();
  input_opt.stds = config["input"]["stds"].as<std::vector<float>>();
}

class ClsYamlParser : public BaseYamlParser<ClsOption> {
 public:
  ClsYamlParser() {}
  ClsYamlParser(std::string yaml_path) : BaseYamlParser<ClsOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};

class SegYamlParser : public BaseYamlParser<SegOption> {
 public:
  SegYamlParser() {}
  SegYamlParser(std::string yaml_path) : BaseYamlParser<SegOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};

class DetYamlParser : public BaseYamlParser<DetOption> {
 public:
  DetYamlParser() {}
  DetYamlParser(std::string yaml_path) : BaseYamlParser<DetOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};
class TwoStageDetYamlParser : public BaseYamlParser<TwoStageDetOption> {
 public:
  TwoStageDetYamlParser() {}
  TwoStageDetYamlParser(std::string yaml_path)
      : BaseYamlParser<TwoStageDetOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};

}  // namespace SHDeploy
#endif  // SHD_TASK_OPTION_H
