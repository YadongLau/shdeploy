#include "common.h"
namespace SHDeploy {
std::string Str(const HWDevice& hw_device) {
  std::string out;
  switch (hw_device) {
    case HWDevice::NVIDIA_GPU:
      out = "HWDevice::NVIDIA GPU";
      break;
    case HWDevice::INTEL_CPU:
      out = "Device::INTEL CPU";
      break;
    case HWDevice::AMD_CPU:
      out = "Device::AMD CPU";
      break;
    default:
      break;
  }
  return out;
}

std::string PredictorParam::String() {
  std::string str = "";
  str += "model_name: " + model_name + "\n";
  str += "model_path: \n";
  for (auto& path : model_path) {
    str += "\t" + path + "\n";
  }
  str += "config_path: \n";
  for (auto& path : config_path) {
    str += "\t" + path + "\n";
  }
  str += "hw_device: " + Str(hw_device) + "\n";
  return str;
}

}  // namespace SHDeploy