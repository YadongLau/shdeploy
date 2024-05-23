#ifndef SHD_UTILS_H
#define SHD_UTILS_H

#include <stdio.h>

#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "config.h"
#include "log.h"

#pragma warning(disable : 4996)

#if defined(_WIN32)
#ifdef ENABLE_LIB
#define SHDEPLOY_DECL __declspec(dllexport)
#else
#define SHDEPLOY_DECL __declspec(dllimport)
#endif  // ENABLE_LIB
#else
#define SHDEPLOY_DECL __attribute__((visibility("default")))
#endif  // _WIN32

namespace SHDeploy {
#ifndef __REL_FILE__
#define __REL_FILE__ __FILE__
#endif
#define SDPERROR            \
  LogExecute::GetInstance() \
      << __REL_FILE__ << "(" << __LINE__ << ")::" << __FUNCTION__ << "\t"

#define SDPWARNING          \
  LogExecute::GetInstance() \
      << __REL_FILE__ << "(" << __LINE__ << ")::" << __FUNCTION__ << "\t"

#define SDPINFO             \
  LogExecute::GetInstance() \
      << __REL_FILE__ << "(" << __LINE__ << ")::" << __FUNCTION__ << "\t"

#define SDPASSERT(condition, format, ...)                       \
  if (!(condition)) {                                           \
    int n = std::snprintf(nullptr, 0, format, ##__VA_ARGS__);   \
    std::vector<char> buffer(n + 1);                            \
    std::snprintf(buffer.data(), n + 1, format, ##__VA_ARGS__); \
    SDPERROR << buffer.data() << std::endl;                     \
    std::abort();                                               \
  }
}  // namespace SHDeploy

#endif  // SHD_UTILS_H