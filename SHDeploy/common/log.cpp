#include "log.h"
namespace SHDeploy {

SHDLogger::~SHDLogger() {}

SHDLogger::SHDLogger(const std::string &log_name, const std::string &file_path,
                     int max_file_size, int max_files) {
  logger_ =
      spdlog::rotating_logger_mt(log_name, file_path, max_file_size, max_files);
  logger_->set_pattern("[%n]> [%l] %Y-%m-%d %H:%M:%S.%e [%P thread%t] : %v");
}

void SHDLogger::Info(const std::string &info) { logger_->info(info); }
void SHDLogger::Warn(const std::string &warn) { logger_->warn(warn); }
void SHDLogger::Error(const std::string &error) { logger_->error(error); }

LogExecute::LogExecute() {
  console_logger_ = spdlog::stdout_color_mt("console");
  file_logger_ = spdlog::rotating_logger_mt("excute", "logs/execute_log.txt",
                                            1048576 * 50, 1000);
  file_logger_->flush_on(spdlog::level::info);
  console_logger_->flush_on(spdlog::level::info);
  console_logger_->set_pattern("[%l] %Y-%m-%d %H:%M:%S.%e [thread%t] : %v");
  file_logger_->set_pattern("[%l] %Y-%m-%d %H:%M:%S.%e [thread%t] : %v");
}

LogExecute &LogExecute::operator<<(std::ostream &(*os)(std::ostream &)) {
  std::lock_guard<std::mutex> lock(write_mutex_);
#ifdef ENABLE_EXECUTE_LOG
  if (log_level_ == spdlog::level::level_enum::info) {
    file_logger_->info(line_);
    console_logger_->info(line_);
  } else if (log_level_ == spdlog::level::level_enum::warn) {
    file_logger_->warn(line_);
    console_logger_->warn(line_);
  } else if (log_level_ == spdlog::level::level_enum::err) {
    file_logger_->error(line_);
    console_logger_->error(line_);
  }
#endif
  line_ = "";
  return *this;
}
LogExecute::~LogExecute() {
#ifdef ENABLE_EXECUTE_LOG
  if (line_ != "") {
    console_logger_->info(line_);
    file_logger_->info(line_);
  }
  line_ = "";
#endif
}
}  // namespace SHDeploy