#ifndef SHD_LOG_H
#define SHD_LOG_H
#include <stdlib.h>

#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

#include "spdlog/sinks/basic_file_sink.h"
#include "spdlog/sinks/rotating_file_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include "spdlog/spdlog.h"

namespace SHDeploy {
#ifndef __REL_FILE__
#define __REL_FILE__ \
  (strrchr(__FILE__, '\\') ? strrchr(__FILE__, '\\') + 1 : __FILE__)
#endif
#define SHDERROR                              \
  LogExecute::GetInstance(spdlog::level::err) \
      // << __REL_FILE__ << "(" << __LINE__ << ")::" << __FUNCTION__ << "\t"

#define SHDWARNING                             \
  LogExecute::GetInstance(spdlog::level::warn) \
      // << __REL_FILE__ << "(" << __LINE__ << ")::" << __FUNCTION__ << "\t"

#define SHDINFO                                \
  LogExecute::GetInstance(spdlog::level::info) \
      // << __REL_FILE__ << "(" << __LINE__ << ")::" << __FUNCTION__ << "\t"

#define SHDASSERT(condition, format, ...)                       \
  if (!(condition)) {                                           \
    int n = std::snprintf(nullptr, 0, format, ##__VA_ARGS__);   \
    std::vector<char> buffer(n + 1);                            \
    std::snprintf(buffer.data(), n + 1, format, ##__VA_ARGS__); \
    SHDERROR << buffer.data() << std::endl;                     \
    std::abort();                                               \
  }
class LogExecute {
 public:
  spdlog::level::level_enum log_level_;
  static LogExecute &GetInstance(spdlog::level::level_enum level) {
    static LogExecute instance;
    instance.log_level_ = level;
    return instance;
  }
  template <typename T>
  LogExecute &operator<<(const T &val) {
#ifdef ENABLE_EXECUTE_LOG
    std::lock_guard<std::mutex> lock(write_mutex_);
    std::stringstream ss;
    ss << val;
    line_ += ss.str();
    return *this;
#else
    return *this;
#endif
  }
  LogExecute &operator<<(std::ostream &(*os)(std::ostream &));
  ~LogExecute();

 private:
  LogExecute();
  std::shared_ptr<spdlog::logger> console_logger_;
  std::shared_ptr<spdlog::logger> file_logger_;
  std::string line_;
  std::string prefix_;
  std::mutex write_mutex_;  // 用于保证写入操作的线程安全
};
class SHDLogger {
 public:
  SHDLogger(const std::string &log_name, const std::string &file_path,
            int max_file_size = 1048576, int max_files = 10);
  ~SHDLogger();
  SHDLogger(SHDLogger &&other) noexcept { logger_ = std::move(other.logger_); }
  SHDLogger &operator=(const SHDLogger &&other) {
    this->logger_ = std::move(other.logger_);
    return *this;
  }
  void Info(const std::string &warn);
  void Warn(const std::string &warn);
  void Error(const std::string &error);

 private:
  std::shared_ptr<spdlog::logger> logger_;
};
}  // namespace SHDeploy
#endif  // SHD_LOG_H