#ifndef SHDEPLOY_OP_OP_H
#define SHDEPLOY_OP_OP_H

#include "SHDeploy/common/shd_tensor.h"
namespace SHDeploy {
namespace Op{

/*
    SHOp: SHine OPerator
*/





// declare DeviceRegistry
template <typename F, F f>
class DeviceRegistry;

// specialize DeviceRegistry for function pointer
template <typename F, F f>
class DeviceRegistry {
public:
    using FunctionType = F;

    static const int MAX_DEVICE_TYPES = 
        static_cast<int>(Device::MAX_DEVICE_TYPES);

    void Register(Device device, FunctionType function) {
        funcs_[static_cast<int>(device)] = function;
    }

    FunctionType Find(Device device) const {
        return funcs_[static_cast<int>(device)];
    }

    static DeviceRegistry& instance() {
        static DeviceRegistry inst;
        return inst;
    }

private:
    DeviceRegistry() {
        std::fill_n(funcs_, MAX_DEVICE_TYPES, nullptr);
    }
    FunctionType funcs_[MAX_DEVICE_TYPES];
};

inline DeviceInfo GetTensorDevice(const SHDTensor& tensor) {
    return DeviceInfo(tensor.GetDevice(), -1);
}


inline std::string GetDeviceStr(const DeviceInfo& device_info) {
  std::string str = EnumString<Device>::ToString(device_info.device);
  
  if (device_info.index != -1) {
    str.push_back(':');
    str.append(std::to_string(device_info.index));
  }
  return str;
}

template<typename First, typename... Rest>
DeviceInfo GetFirstTensorDevice(const First& first, const Rest&... rest) {
    if constexpr (std::is_same_v<std::decay_t<First>, SHDTensor>) {
        return GetTensorDevice(first);
    } else {
        if constexpr (sizeof...(Rest) > 0) {
            return GetFirstTensorDevice(rest...);
        } else {
            return DeviceInfo();
        }
    }
}

template<typename T>
std::pair<int, DeviceInfo> CheckDeviceConsistency(
    const DeviceInfo& target, int idx, const T& arg) {
    if constexpr (std::is_same_v<std::decay_t<T>, SHDTensor>) {
        DeviceInfo dev = GetTensorDevice(arg);
        return dev == target ? 
            std::make_pair(idx + 1, dev) : 
            std::make_pair(idx, dev);
    }
    return std::make_pair(idx + 1, target);
}

template<typename First, typename... Rest>
std::pair<int, DeviceInfo> CheckDeviceConsistency(
    const DeviceInfo& target, int idx,
    const First& first, const Rest&... rest) {
    auto result = CheckDeviceConsistency(target, idx, first);
    if (result.first == idx) {
        return result;
    }
    return CheckDeviceConsistency(target, result.first, rest...);
}

// dispatch function for device
template <typename Registry, typename... Args>
auto Dispatch(const Registry& registry, 
             const char* name, 
             Args&&... args) {
    auto device_info = GetFirstTensorDevice(std::forward<Args>(args)...);
    auto inconsist = CheckDeviceConsistency(
        device_info, 0, std::forward<Args>(args)...);
    
    SHDASSERT(inconsist.first >= int(sizeof...(Args)), 
              "%s: at param %d, inconsistent device: %s vs %s\n",
              name, inconsist.first,
              GetDeviceStr(inconsist.second).c_str(),
              GetDeviceStr(device_info).c_str());
    
    auto f_ptr = registry.Find(device_info.device);
    
    SHDASSERT(f_ptr != nullptr,
              "%s: implementation for device %s not found.\n",
              name, GetDeviceStr(device_info).c_str());
    
    return f_ptr(std::forward<Args>(args)...);
}

#define DEVICE_REGISTRY(key) \
    DeviceRegistry<decltype(&(key)), key>::instance()

#define REGISTER_DEVICE_IMPL(key, device, value) \
    struct key##_##device##_registerer { \
        key##_##device##_registerer() { \
            DEVICE_REGISTRY(key).Register(Device::device, value); \
        } \
    }; \
    static key##_##device##_registerer _##key##_##device##_registerer;

#define DISPATCH_DEVICE_IMPL(key, ...) \
    Dispatch(DEVICE_REGISTRY(key), #key, __VA_ARGS__)

}

struct OpParam {
    virtual ~OpParam() = default;
};
}
#endif