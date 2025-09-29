#ifndef SOLUTION_OPTION_H
#define SOLUTION_OPTION_H

#include "SHDeploy/common/task_option.h"

namespace SHDeploy {
namespace Solution {

struct ChopsticksOption {
  // 新增滑动窗口选项
  int slide_patch_num = 5;
  int slide_overlap_pixel = 20;
  // model option : for each model file, model config
  std::map<std::string, std::string> model_dir;
  std::string String() {
    std::string str = "";
    str += "slide_patch_num: " + std::to_string(slide_patch_num) + "\n";
    str += "slide_overlap_pixel: " + std::to_string(slide_overlap_pixel) + "\n";
    str += "model_dir: \n";
    for (auto& [key, value] : model_dir) {
      str += "  " + key + ": " + value + "\n";
    }
    return str;
  }
};

class ChopsticksYamlParser : public _BaseYamlParser<ChopsticksOption> {
 public:
  ChopsticksYamlParser() {}
  ChopsticksYamlParser(std::string yaml_path) 
      : _BaseYamlParser<ChopsticksOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse() {
    ParseChopsticksOption();
  }
  void ParseChopsticksOption() {
    SHDASSERT(config["solution"], "Missing 'solution' configuration");
    const YAML::Node& solution_node = config["solution"];
    SHDASSERT(solution_node["slide_patch_num"], 
              "Missing 'solution : slide_patch_num' configuration");
    SHDASSERT(solution_node["slide_overlap_pixel"], 
              "Missing 'solution : slide_overlap_pixel' configuration");
    
    task_opt.slide_overlap_pixel = solution_node["slide_overlap_pixel"].as<int>();
    task_opt.slide_patch_num = solution_node["slide_patch_num"].as<int>();
    
    if (solution_node["model_dir"]) {
      const YAML::Node& model_dir_node = solution_node["model_dir"];
      if (model_dir_node.IsMap()) {
        for (const auto& it : model_dir_node) {
          std::string key = it.first.as<std::string>();
          std::string value = it.second.as<std::string>();
          task_opt.model_dir[key] = value;
        }
      }
    }
  }
};

// 陶瓷检测选项配置
struct CeramicOption {
  // 网格分割参数
  int grid_rows = 2;
  int grid_cols = 2;
  int grid_overlap_percent = 10;  // 重叠百分比，默认10%
  int min_tile_size = 256;        // 最小tile尺寸限制
  bool auto_adjust_grid = true;   // 是否自动调整网格数量
  
  // 缺陷检测阈值  
  float defect_conf_threshold = 0.3f;
  
  // 模型配置
  std::map<std::string, std::string> model_dir;
  
  std::string String() {
    std::string str = "";
    str += "grid_rows: " + std::to_string(grid_rows) + "\n";
    str += "grid_cols: " + std::to_string(grid_cols) + "\n";
    str += "grid_overlap_percent: " + std::to_string(grid_overlap_percent) + "%\n";
    str += "min_tile_size: " + std::to_string(min_tile_size) + "\n";
    str += "auto_adjust_grid: " + std::string(auto_adjust_grid ? "true" : "false") + "\n";
    str += "defect_conf_threshold: " + std::to_string(defect_conf_threshold) + "\n";
    str += "model_dir: \n";
    for (auto& [key, value] : model_dir) {
      str += "  " + key + ": " + value + "\n";
    }
    return str;
  }
};

// 陶瓷检测YAML配置解析器
class CeramicYamlParser : public _BaseYamlParser<CeramicOption> {
 public:
  CeramicYamlParser() {}
  CeramicYamlParser(std::string yaml_path) 
      : _BaseYamlParser<CeramicOption>(yaml_path) {
    Parse();
  }

 protected:
  void Parse() {
    ParseCeramicOption();
  }
  
  void ParseCeramicOption() {
    SHDASSERT(config["solution"], "Missing 'solution' configuration");
    const YAML::Node& solution_node = config["solution"];
    
    if (solution_node["grid_rows"]) {
      task_opt.grid_rows = solution_node["grid_rows"].as<int>();
    }
    if (solution_node["grid_cols"]) {
      task_opt.grid_cols = solution_node["grid_cols"].as<int>();
    }
    if (solution_node["grid_overlap_percent"]) {
      task_opt.grid_overlap_percent = solution_node["grid_overlap_percent"].as<int>();
    }
    if (solution_node["min_tile_size"]) {
      task_opt.min_tile_size = solution_node["min_tile_size"].as<int>();
    }
    if (solution_node["auto_adjust_grid"]) {
      task_opt.auto_adjust_grid = solution_node["auto_adjust_grid"].as<bool>();
    }
    if (solution_node["defect_conf_threshold"]) {
      task_opt.defect_conf_threshold = solution_node["defect_conf_threshold"].as<float>();
    }
    
    if (solution_node["model_dir"]) {
      const YAML::Node& model_dir_node = solution_node["model_dir"];
      if (model_dir_node.IsMap()) {
        for (const auto& it : model_dir_node) {
          std::string key = it.first.as<std::string>();
          std::string value = it.second.as<std::string>();
          task_opt.model_dir[key] = value;
        }
      }
    }
  }
};

}
}


#endif

