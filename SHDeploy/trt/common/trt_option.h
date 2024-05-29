#ifndef TRT_OPTION_H
#define TRT_OPTION_H
#include "SHDeploy/common/task_option.h"
namespace SHDeploy {
enum class TrtQuantType {
  FP32 = 0,
  FP16 = 1,
  INT8 = 2,
};

struct TrtOption {
  bool pinned_memory;
  TrtQuantType quant;
  int workspace_size;
  std::string String() {
    std::string str = "";
    str += "pinned_memory: " + std::to_string(pinned_memory) + "\n";
    str += "TrtQuantType: " + std::to_string(static_cast<int>(quant)) + "\n";
    str += "workspace_size: " + std::to_string(workspace_size) + "\n";
    return str;
  }
};
template <class T>
class TrtYamlParser {
 public:
  TrtYamlParser(std::string yaml_path) {
    opt = T(yaml_path);
    Parse();
  };
  std::string String() {
    std::string str = opt.String();
    str += trt_opt.String();
    return str;
  }
  TrtOption trt_opt;

 protected:
  void Parse();
  T opt;
};
template <class T>
inline void TrtYamlParser<T>::Parse() {
  SHDASSERT(opt.GetConfig()["trt"], "Missing 'trt' configuration");
  const YAML::Node& trt_node = opt.GetConfig()["trt"];
  SHDASSERT(trt_node["pinned_memory"],
            "Missing 'trt :pinned_memory ' configuration");
  SHDASSERT(trt_node["quant"], "Missing 'trt :quant ' configuration");
  SHDASSERT(trt_node["workspace_size"],
            "Missing 'trt :workspace_size ' configuration");

  trt_opt.pinned_memory = trt_node["pinned_memory"].as<bool>();
  trt_opt.quant = static_cast<TrtQuantType>(trt_node["quant"].as<int>());
  trt_opt.workspace_size = trt_node["workspace_size"].as<int>();
}
typedef TrtYamlParser<ClsYamlParser> TrtClsYamlParser;
typedef TrtYamlParser<SegYamlParser> TrtSegYamlParser;
typedef TrtYamlParser<DetYamlParser> TrtDetYamlParser;
typedef TrtYamlParser<TwoStageDetYamlParser> TrtTwoStageDetYamlParser;

}  // namespace SHDeploy
#endif