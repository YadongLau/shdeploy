#include "SHDeploy/op/preprocess.h"
// namespace SHDeploy {
// // 主模板声明
// template <typename F, F f>
// class DeviceRegistry;

// // 特化， 用于函数指针
// template <typename F, F f>
// class DeviceRegistry {
// public:
//     // 定义函数指针类型
//     using FunctionType = F;

//     // 定义最大设备类型数
//     static const int MAX_DEVICE_TYPES = 
//         static_cast<int>(Device::MAX_DEVICE_TYPES);

//     // 注册函数
//     void Register(Device device, FunctionType function) {
//         funcs_[static_cast<int>(device)] = function;
//     }

//     // 查找函数
//     FunctionType Find(Device device) const {
//         return funcs_[static_cast<int>(device)];
//     }

//     // 获取单例
//     static DeviceRegistry& instance() {
//         static DeviceRegistry inst;
//         return inst;
//     }

// private:
//     // 构造函数初始化函数指针数组
//     DeviceRegistry() {
//         std::fill_n(funcs_, MAX_DEVICE_TYPES, nullptr);
//     }
    
//     // 存储不同设备的函数实现
//     FunctionType funcs_[MAX_DEVICE_TYPES];
// };

// // 获取Tensor的设备信息
// inline DeviceInfo GetTensorDevice(const SHDTensor& tensor) {
//     return DeviceInfo(tensor.GetDevice(), -1);
// }

// // 获取第一个Tensor的设备信息
// template<typename First, typename... Rest>
// Device GetFirstTensorDevice(const First& first, const Rest&... rest) {
//     if constexpr (std::is_same_v<std::decay_t<First>, SHDTensor>) {
//         return GetTensorDevice(first);
//     } else {
//         if constexpr (sizeof...(Rest) > 0) {
//             return GetFirstTensorDevice(rest...);
//         } else {
//             return Device();
//         }
//     }
// }

// // 检查设备一致性
// template<typename T>
// std::pair<int, Device> CheckDeviceConsistency(
//     const Device& target, int idx, const T& arg) {
//     if constexpr (std::is_same_v<std::decay_t<T>, SHDTensor>) {
//         Device dev = GetTensorDevice(arg);
//         return dev == target ? 
//             std::make_pair(idx + 1, dev) : 
//             std::make_pair(idx, dev);
//     }
//     return std::make_pair(idx + 1, target);
// }

// template<typename First, typename... Rest>
// std::pair<int, Device> CheckDeviceConsistency(
//     const Device& target, int idx,
//     const First& first, const Rest&... rest) {
//     auto result = CheckDeviceConsistency(target, idx, first);
//     if (result.first == idx) {
//         return result;
//     }
//     return CheckDeviceConsistency(target, result.first, rest...);
// }

// // 设备分派函数
// template <typename Registry, typename... Args>
// auto Dispatch(const Registry& registry, 
//              const char* name, 
//              Args&&... args) {
//     auto device = GetFirstTensorDevice(std::forward<Args>(args)...);
    
//     auto inconsist = CheckDeviceConsistency(
//         device, 0, std::forward<Args>(args)...);
    
//     SHDASSERT(inconsist.first >= int(sizeof...(Args)), 
//               "%s: at param %d, inconsistent device: %s vs %s\n",
//               name, inconsist.first,
//               GetDeviceStr(inconsist.second).c_str(),
//               GetDeviceStr(device).c_str());
    
//     auto f_ptr = registry.Find(device.type);
    
//     SHDASSERT(f_ptr != nullptr,
//               "%s: implementation for device %s not found.\n",
//               name, GetDeviceStr(device).c_str());
    
//     return f_ptr(std::forward<Args>(args)...);
// }

// // 辅助宏
// #define DEVICE_REGISTRY(key) \
//     DeviceRegistry<decltype(&(key)), key>::instance()

// #define REGISTER_DEVICE_IMPL(key, device, value) \
//     struct key##_##device##_registerer { \
//         key##_##device##_registerer() { \
//             DEVICE_REGISTRY(key).Register(Device::device, value); \
//         } \
//     }; \
//     static key##_##device##_registerer _##key##_##device##_registerer;

// #define DISPATCH_DEVICE_IMPL(key, ...) \
//     Dispatch(DEVICE_REGISTRY(key), #key, __VA_ARGS__)

// // 算子参数基类
// struct OpParam {
//     virtual ~OpParam() = default;
//     virtual bool Validate() const = 0;
// };

// // Resize参数
// struct ResizeParam : public OpParam {
//     int target_height;
//     int target_width;
//     std::string interpolation;
    
//     bool Validate() const override {
//         return target_height > 0 && target_width > 0;
//     }
// };

// // Normalize参数
// struct NormalizeParam : public OpParam {
//     std::vector<float> mean;
//     std::vector<float> std;
//     bool to_rgb;
    
//     bool Validate() const override {
//         return mean.size() == std.size() && !mean.empty();
//     }
// };

// // 预处理算子基类
// class PreprocessOp {
// public:
//     virtual ~PreprocessOp() = default;
//     virtual bool Run(SHDTensor& input, SHDTensor& output) = 0;
//     virtual void SetParam(std::shared_ptr<OpParam> param) = 0;
// };


// // Resize实现函数类型
// using ResizeImpl = bool (*)(const SHDTensor& input,
//                            SHDTensor& output,
//                            const ResizeParam& param);

// // 声明统一接口
// bool resize_impl(const SHDTensor& input,
//                 SHDTensor& output,
//                 const ResizeParam& param);

// // Resize算子类
// class ResizeOp : public PreprocessOp {
// public:
//     bool Run(SHDTensor& input, SHDTensor& output) override {
//         if (!param_ || !param_->Validate()) {
//             return false;
//         }
//         return resize_impl(input, output, 
//                          *static_cast<ResizeParam*>(param_.get()));
//     }
    
//     void SetParam(std::shared_ptr<OpParam> param) override {
//         param_ = param;
//     }

// private:
//     std::shared_ptr<OpParam> param_;
// };

// // CPU实现
// bool resize_cpu(const SHDTensor& input,
//                 SHDTensor& output,
//                 const ResizeParam& param) {
   
//     return true;
// }

// // CUDA实现
// bool resize_cuda(const SHDTensor& input,
//                  SHDTensor& output,
//                  const ResizeParam& param) {
// #ifdef ENABLE_GPU
//     return true;
// #else
//     return false;
// #endif
// }

// // 注册设备实现
// REGISTER_DEVICE_IMPL(resize_impl, CPU, resize_cpu);
// REGISTER_DEVICE_IMPL(resize_impl, GPU, resize_cuda);

// // 统一接口实现
// bool resize_impl(const SHDTensor& input,
//                 SHDTensor& output,
//                 const ResizeParam& param) {
//     return DISPATCH_DEVICE_IMPL(resize_impl, 
//                                input, output, param);
// }

// } // namespace SHDeploy


int main() {
   
    return 0;
}