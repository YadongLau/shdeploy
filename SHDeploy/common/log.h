#ifndef SDP_LOG_H
#define SDP_LOG_H
#include <stdlib.h>

#include <cstdio>
#include <fstream>
#include <sstream>

#include "spdlog/sinks/basic_file_sink.h"
#include "spdlog/sinks/rotating_file_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include "spdlog/spdlog.h"

namespace SHDeploy {

class LogExecute {
 public:
  static bool enable_info;
  static bool enable_warning;
  static LogExecute &GetInstance() {
    static LogExecute instance;
    return instance;
  }
  LogExecute();
  template <typename T>
  LogExecute &operator<<(const T &val) {
#ifdef ENABLE_EXECUTE_LOG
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
  std::shared_ptr<spdlog::logger> console_logger_;
  std::shared_ptr<spdlog::logger> file_logger_;
  std::string line_;
  std::string prefix_;
};

class SDPLogger {
 public:
  SDPLogger(const std::string &log_name, const std::string &file_path,
            int max_file_size = 1048576, int max_files = 10);
  ~SDPLogger();
  SDPLogger(SDPLogger &&other) noexcept { logger_ = std::move(other.logger_); }
  SDPLogger &operator=(const SDPLogger &&other) {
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
#endif  // SDP_LOG_H