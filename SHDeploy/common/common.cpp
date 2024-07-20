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
}  // namespace SHDeploy