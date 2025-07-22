#ifndef SHDEPLOY_COMMON_H
#define SHDEPLOY_COMMON_H
#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/types.hpp>
#include "utils.h"

namespace SHDeploy {
  
template <typename EnumType>
struct EnumString;

enum class Device { CPU = 0, CUDA = 1, ROCKCHIP = 2, SOPHGO = 3, MAX_DEVICE_TYPES = 4 };

enum class HWDevice { NVIDIA_GPU = 0, INTEL_CPU = 1, AMD_CPU = 2 };

// 设备信息
struct DeviceInfo {
    Device device;
    int index;
    DeviceInfo(Device d = Device::CPU, int idx = 0) 
        : device(d), index(idx) {}
        
    bool operator==(const DeviceInfo& other) const {
        return device == other.device && index == other.index;
    }
};

template <>
struct EnumString<Device> {
  static std::string ToString(Device device) {
    switch (device) {
      case Device::CPU:
        return "Device::CPU";
      case Device::CUDA:
        return "Device::CUDA";
      case Device::ROCKCHIP:
        return "Device::ROCKCHIP";
      case Device::SOPHGO:
        return "Device::SOPHGO";
      default:
        return "Unknown Device";
    }
  }
};

template <>
struct EnumString<HWDevice> {
  static std::string ToString(HWDevice device) {
    switch (device) {
      case HWDevice::NVIDIA_GPU:
        return "HWDevice::NVIDIA_GPU";
      case HWDevice::INTEL_CPU:
        return "HWDevice::INTEL_CPU";
      case HWDevice::AMD_CPU:
        return "HWDevice::AMD_CPU";
      default:
        return "Unknown HWDevice";
    }
  }
};

template <>
struct EnumString<DeviceInfo> {
  static std::string ToString(const DeviceInfo& device) {
   switch(device.device){
    case Device::CPU:
      return "CPU";
    case Device::CUDA:
      return "CUDA:" + std::to_string(device.index);
    default:
      return "Unknown";
   }
  }
};

// override << operator for  Device, HWDevice, DeviceInfo
template <typename T>
std::enable_if_t<
    std::is_same_v<T, Device> ||
    std::is_same_v<T, HWDevice> ||
    std::is_same_v<T, DeviceInfo>,
    std::ostream&
> operator<<(std::ostream& out, const T& enum_val) {
    out << EnumString<T>::ToString(enum_val);
    return out;
}

// override Str function for  Device, HWDevice, DeviceInfo
template <typename T>
std::enable_if_t<
    std::is_same_v<T, Device> ||
    std::is_same_v<T, HWDevice> ||
    std::is_same_v<T, DeviceInfo>,
    std::string
> Str(const T& enum_val) {
    return EnumString<T>::ToString(enum_val);
}

struct PredictorParam {
  std::string model_name = "";
  std::vector<std::string> model_path;
  std::vector<std::string> config_path;
  HWDevice hw_device = HWDevice::NVIDIA_GPU;
  std::string String() {
    std::string str = "";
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
  };
};
/*
 the performance misalignment of between multi size batch infer and single
 is inevitable
*/
struct PredictorBatchInput {
  std::vector<cv::Mat> imgs;
  float score_threshold = 0.5;
};

struct PredictorInput {
  cv::Mat img;
  float score_threshold = -1;
};

struct BatchPredictorInput {
  std::vector<cv::Mat> img;
  float score_threshold = 0.5;
};

struct ClsPredictorOutput {
  int id;
  float score;
};
struct DetInstance {
  int id;
  float score;
  int x;
  int y;
  int w;
  int h;
};
struct OBBInstance{
  int id;
  float score;
  int x; // center x
  int y; // center y
  int w; 
  int h;
  float angle;
};
struct InsSegInstance {
  int id;
  float score;
  int x;
  int y;
  int w;
  int h;
  cv::Mat mask;
};
struct SegInstance {
  using BBRect = cv::Point2f[4];
  int id;
  std::string label;
  float score = 0.f;
  BBRect bbrect;
  std::vector<cv::Point> points;
};

struct SegPredictorOutput {
  std::vector<cv::Mat> mask;
  std::vector<std::string> label;
  void GetInstance(std::vector<SegInstance>& instances);
};
struct DetPredictorOutput {
  std::vector<DetInstance> instances;
};
struct OBBPredictorOutput {
  std::vector<OBBInstance> instances;
};
struct InsSegPredictiorOutput {
  std::vector<InsSegInstance> instances;
};

}  // namespace SHDeploy
#endif  // SHDEPLOY_COMMON_H