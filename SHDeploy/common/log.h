#ifndef SDP_LOG_H
#define SDP_LOG_H
#include "spdlog/sinks/rotating_file_sink.h"
#include "spdlog/spdlog.h"

namespace SHDeploy {
class SDPLogger {
public:
  //   SDPLogger(){};
  SDPLogger(const std::string &log_name, const std::string &file_path,
            int max_file_size = 1048576, int max_files = 10);
  ~SDPLogger();
  SDPLogger(SDPLogger &&other) noexcept { logger_ = std::move(other.logger_); }
  SDPLogger &operator=(const SDPLogger &&other) {
    this->logger_ = std::move(other.logger_);
    return *this;
  }
  void Info(const std::string &info);
  void Warn(const std::string &warn);
  void Error(const std::string &error);

private:
  std::shared_ptr<spdlog::logger> logger_;
};
} // namespace SHDeploy
#endif // SDP_LOG_H