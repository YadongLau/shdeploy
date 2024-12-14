#ifndef SHD_ERROR_HANDLE_H
#define SHD_ERROR_HANDLE_H

#include <exception>
#include <memory>
#include <opencv2/opencv.hpp>

#include "log.h"
namespace SHDeploy {

// 处理 void 返回类型
template <typename Func>
bool InvokeAndReturnTrue(
    Func&& func,
    std::enable_if_t<std::is_void_v<std::invoke_result_t<Func>>>* = nullptr) {
  std::forward<Func>(func)();
  return true;
}

// 处理 bool 返回类型
template <typename Func>
bool InvokeAndReturnTrue(
    Func&& func,
    std::enable_if_t<std::is_same_v<std::invoke_result_t<Func>, bool>>* =
        nullptr) {
  return std::forward<Func>(func)();
}

// 处理其他返回类型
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
  } catch (const cv::Exception& e) {
    SHDERROR << " OpenCV错误: " << e.what() << std::endl;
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
  } catch (const std::bad_alloc& e) {
    SHDERROR << operation << " 内存分配失败: " << e.what() << std::endl;
    return false;
  } catch (const cv::Exception& e) {
    SHDERROR << operation << " OpenCV错误: " << e.what() << std::endl;
    return false;
  } catch (const std::exception& e) {
    SHDERROR << operation << " 异常: " << e.what() << std::endl;
    return false;
  } catch (...) {
    SHDERROR << operation << " 未知异常" << std::endl;
    return false;
  }
}

}  // namespace SHDeploy

#endif  // SHD_ERROR_HANDLE_H