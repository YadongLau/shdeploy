#ifndef SHD_TASK_OPTION_H
#define SHD_TASK_OPTION_H
#include <yaml-cpp/yaml.h>

#include <iostream>
#include <string>
#include <vector>

#include "log.h"
#ifdef ENABLE_ENCRYPTION
#include "SHDeploy/common/encryption/include/decrypt.h"
#endif
namespace SHDeploy {
//  placeholder for task-unrelated
struct _emptyOption {};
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

struct ModelOption {
  std::string model_type;
  std::string model_name;
  std::string String() {
    std::string str = "";
    str += "model_type: " + model_type + "\n";
    str += "model_name: " + model_name + "\n";
    return str;
  }
};

struct ClsOption {
  int class_num;
  std::string String() {
    std::string str = "";
    str += "class_num: " + std::to_string(class_num) + "\n";
    return str;
  }
};

struct SegOption {
  int class_num;
  float threshold = 0.5f;
  std::vector<std::string> label;
  std::string String() {
    std::string str = "";
    str += "class_num: " + std::to_string(class_num) + "\n";
    str += "threshold: " + std::to_string(threshold) + "\n";
    str += "label: ";
    for (auto label : label) {
      str += label + " ";
    }
    str += "\n";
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

struct UnsupervisedOption {
  float min;
  float max;
  float image_threshold;
  float pixel_threshold;
  int class_num;
  float threshold = 0.5f;

  std::string String() {
    std::string str = "";
    str += "min: " + std::to_string(min) + "\n";
    str += "max: " + std::to_string(max) + "\n";
    str += "image_threshold: " + std::to_string(image_threshold) + "\n";
    str += "pixel_threshold: " + std::to_string(pixel_threshold) + "\n";
    str += "class_num: " + std::to_string(class_num) + "\n";
    str += "threshold: " + std::to_string(threshold) + "\n";
    return str;
  }
};

template <class T>
class _BaseYamlParser {
 public:
  _BaseYamlParser() {}
  _BaseYamlParser(std::string yaml_path) {
    try {
      #ifdef ENABLE_ENCRYPTION
        // version compatibility
        if(FILE_POSTFIX(yaml_path) == ".yaml"){
          config = YAML::LoadFile(yaml_path);
        }else{
          std::string decrypted_str = encryption::DecryptFromFile(yaml_path);
          std::istringstream isst_data(decrypted_str);
          config = YAML::Load(isst_data);
        }
      #endif 
    } catch (const YAML::Exception& e) {
      SHDASSERT(false, "Error loading YAML file: %s", yaml_path.c_str());
    }
  }
  YAML::Node GetConfig() { return config; }
  std::string String() { return input_opt.String() + task_opt.String(); }
  InputOption input_opt;
  ModelOption model_opt;
  T task_opt;

 protected:
  YAML::Node config;
  void ParseInputOption();
  void ParseModelOption();
};

template <class T>
inline void _BaseYamlParser<T>::ParseInputOption() {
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

template <class T>
inline void _BaseYamlParser<T>::ParseModelOption() {
  SHDASSERT(config["model"], "Missing 'model' configuration");
  const YAML::Node& model_node = config["model"];
  SHDASSERT(model_node["model_type"],
            "Missing 'model : model_type' configuration");
  SHDASSERT(model_node["model_name"],
            "Missing 'model : model_name' configuration");
  model_opt.model_type = config["model"]["model_type"].as<std::string>();
  model_opt.model_name = config["model"]["model_name"].as<std::string>();
}

class BaseYamlParser : public _BaseYamlParser<_emptyOption> {
 public:
  BaseYamlParser() {}
  BaseYamlParser(std::string yaml_path)
      : _BaseYamlParser<_emptyOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};

class ClsYamlParser : public _BaseYamlParser<ClsOption> {
 public:
  ClsYamlParser() {}
  ClsYamlParser(std::string yaml_path) : _BaseYamlParser<ClsOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};

class SegYamlParser : public _BaseYamlParser<SegOption> {
 public:
  SegYamlParser() {}
  SegYamlParser(std::string yaml_path) : _BaseYamlParser<SegOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};

class DetYamlParser : public _BaseYamlParser<DetOption> {
 public:
  DetYamlParser() {}
  DetYamlParser(std::string yaml_path) : _BaseYamlParser<DetOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};
class TwoStageDetYamlParser : public _BaseYamlParser<TwoStageDetOption> {
 public:
  TwoStageDetYamlParser() {}
  TwoStageDetYamlParser(std::string yaml_path)
      : _BaseYamlParser<TwoStageDetOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};

class UnsupervisedYamlParser : public _BaseYamlParser<UnsupervisedOption> {
 public:
  UnsupervisedYamlParser() {}
  UnsupervisedYamlParser(std::string yaml_path)
      : _BaseYamlParser<UnsupervisedOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse();
};

}  // namespace SHDeploy
#endif  // SHD_TASK_OPTION_H
