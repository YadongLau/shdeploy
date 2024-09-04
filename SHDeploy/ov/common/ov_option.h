#ifndef TRT_OPTION_H
#define TRT_OPTION_H
#include "SHDeploy/common/task_option.h"
namespace SHDeploy {
struct OVOption {
  int num_threads;
  int num_streams;
  std::string affinity;
  std::string performode_mode;
  std::string String() {
    std::string str = "";
    str += "num_threads: " + std::to_string(num_threads) + "\n";
    str += "num_streams: " + std::to_string(num_streams) + "\n";
    str += "affinity: " + affinity + "\n";
    str += "performode_mode: " + performode_mode + "\n";
    return str;
  }
};
template <class T>
class OVYamlParser {
 public:
  OVYamlParser() {};
  OVYamlParser(std::string yaml_path) {
    opt = T(yaml_path);
    Parse();
  };
  std::string String() {
    std::string str = opt.String();
    str += ov_opt.String();
    return str;
  }
  OVOption ov_opt;
  T opt;

 protected:
  void Parse();
};
template <class T>
inline void OVYamlParser<T>::Parse() {
  SHDASSERT(opt.GetConfig()["ov"], "Missing 'ov' configuration");
  const YAML::Node& ov_node = opt.GetConfig()["ov"];
  SHDASSERT(ov_node["num_threads"], "Missing 'ov :num_threads ' configuration");
  SHDASSERT(ov_node["num_streams"], "Missing 'ov :quant ' configuration");
  SHDASSERT(ov_node["affinity"], "Missing 'ov :affinity ' configuration");
  SHDASSERT(ov_node["performode_mode"],
            "Missing 'ov :performode_mode ' configuration");
  ov_opt.num_threads = ov_node["num_threads"].as<int>();
  ov_opt.num_streams = ov_node["num_streams"].as<int>();
  ov_opt.affinity = ov_node["affinity"].as<std::string>();
  ov_opt.performode_mode = ov_node["performode_mode"].as<std::string>();
}
typedef OVYamlParser<ClsYamlParser> OVClsYamlParser;
typedef OVYamlParser<SegYamlParser> OVSegYamlParser;
typedef OVYamlParser<DetYamlParser> OVDetYamlParser;
typedef OVYamlParser<TwoStageDetYamlParser> OVTwoStageDetYamlParser;
typedef OVYamlParser<UnsupervisedYamlParser> OVUnsupervisedYamlParser;

}  // namespace SHDeploy
#endif