#ifndef SHD_ERROR_HANDLE_H
#define SHD_ERROR_HANDLE_H

#include <exception>
#include <memory>
#include <opencv2/opencv.hpp>

#include "config.h"
#include "log.h"

// #ifdef ENABLE_GPU

// #include <cuda_runtime.h>
// #include <cuda_runtime_api.h>

// // 添加CUDA错误检查辅助函数
// inline std::string GetCudaErrorString(cudaError_t error) {
//   return std::string(cudaGetErrorString(error));
// }

// // CUDA错误检查宏
// #define CHECK_CUDA_ERROR(val) \
//   do { \
//     if (val != cudaSuccess) { \
//       SHDERROR << "CUDA错误 " << GetCudaErrorString(val) << " at " <<
//       __FILE__ \
//                << ":" << __LINE__ << std::endl; \
//       return false; \
//     } \
//   } while (0)
// #endif
// #ifdef ENABLE_GPU
// // CUDA错误检查并抛出的宏
// #define CUDA_CHECK_THROW(val) \
//   do {                        \
//     cudaError_t err = (val);  \
//     if (err != cudaSuccess) { \
//       throw err;              \
//     }                         \
//   } while (0)
// #endif

// #endif

namespace SHDeploy {

// handle void return type
template <typename Func>
bool InvokeAndReturnTrue(
    Func&& func,
    std::enable_if_t<std::is_void_v<std::invoke_result_t<Func>>>* = nullptr) {
  std::forward<Func>(func)();
  return true;
}

// handle bool return type
template <typename Func>
bool InvokeAndReturnTrue(
    Func&& func,
    std::enable_if_t<std::is_same_v<std::invoke_result_t<Func>, bool>>* =
        nullptr) {
  return std::forward<Func>(func)();
}

// handle other return type
template <typename Func>
bool InvokeAndReturnTrue(
    Func&& func,
    std::enable_if_t<!std::is_void_v<std::invoke_result_t<Func>> &&
                     !std::is_same_v<std::invoke_result_t<Func>, bool>>* =
        nullptr) {
  std::forward<Func>(func)();
  return true;
}

template <typename Func>
bool HandleException(Func&& func) {
  try {
    return InvokeAndReturnTrue(std::forward<Func>(func));
  }
  // #ifdef ENABLE_GPU
  //   catch (const cudaError_t& e) {
  //     SHDERROR << "CUDA error: " << GetCudaErrorString(e) << std::endl;
  //     return false;
  //   }
  // #endif
  catch (const cv::Exception& e) {
    SHDERROR << "OpenCV error: " << e.what() << std::endl;
    return false;
  } catch (const std::bad_alloc& e) {
    SHDERROR << "Memory allocation failed: " << e.what() << std::endl;
    return false;
  } catch (const std::exception& e) {
    SHDERROR << "Exception: " << e.what() << std::endl;
    return false;
  }
}

template <typename Func>
bool HandleException(Func&& func, const char* operation) noexcept {
  try {
    return InvokeAndReturnTrue(std::forward<Func>(func));
  }
  // #ifdef ENABLE_GPU
  //   catch (const cudaError_t& e) {
  //     SHDERROR << "CUDA error: " << GetCudaErrorString(e) << std::endl;
  //     return false;
  //   }
  // #endif
  catch (const std::bad_alloc& e) {
    SHDERROR << operation << " Memory allocation failed: " << e.what() << std::endl;
    return false;
  } catch (const cv::Exception& e) {
    SHDERROR << operation << " OpenCV error: " << e.what() << std::endl;
    return false;
  } catch (const std::exception& e) {
    SHDERROR << operation << " Exception: " << e.what() << std::endl;
    return false;
  } catch (...) {
    SHDERROR << operation << " Unknown exception" << std::endl;
    return false;
  }
}

}  // namespace SHDeploy

#endif  // SHD_ERROR_HANDLE_H