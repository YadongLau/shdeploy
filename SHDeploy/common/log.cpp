#include "log.h"
namespace SHDeploy {

SDPLogger::~SDPLogger() {}

SDPLogger::SDPLogger(const std::string &log_name, const std::string &file_path,
                     int max_file_size, int max_files) {
  logger_ =
      spdlog::rotating_logger_mt(log_name, file_path, max_file_size, max_files);
  logger_->set_pattern("[%n]>%Y-%m-%d %H:%M:%S.%e [%P thread%t] : %v");
}

void SDPLogger::Info(const std::string &info) { logger_->info(info); }
void SDPLogger::Warn(const std::string &warn) { logger_->warn(warn); }
void SDPLogger::Error(const std::string &error) { logger_->error(error); }

LogExecute::LogExecute() {
  console_logger_ = spdlog::stdout_color_mt("console");
  file_logger_ = spdlog::basic_logger_mt("excute", "logs/execute_log.txt");
  console_logger_->set_pattern("%Y-%m-%d %H:%M:%S.%e [%P thread%t] : %v");
  file_logger_->set_pattern("%Y-%m-%d %H:%M:%S.%e [%P thread%t] : %v");
}

LogExecute &LogExecute::operator<<(std::ostream &(*os)(std::ostream &)) {
#ifdef ENABLE_EXECUTE_LOG
  console_logger_->info(line_);
  file_logger_->info(line_);
  line_ = "";
#else
  return *this;
#endif
  return *this;
}
LogExecute::~LogExecute() {
#ifdef ENABLE_EXECUTE_LOG
  if (line_ != "") {
    console_logger_->info(line_);
    file_logger_->info(line_);
  }

#endif
}
}  // namespace SHDeploy