#include "log.h"
SHDeploy::SDPLogger::~SDPLogger() {}

SHDeploy::SDPLogger::SDPLogger(const std::string &log_name,
                               const std::string &file_path, int max_file_size,
                               int max_files) {

  logger_ =
      spdlog::rotating_logger_mt(log_name, file_path, max_file_size, max_files);
  logger_->set_pattern("[%n]>%Y-%m-%d %H:%M:%S.%e [%P thread%t] : %v");
  logger_->set_level(spdlog::level::debug);
}

void SHDeploy::SDPLogger::Info(const std::string &info) { logger_->info(info); }

void SHDeploy::SDPLogger::Warn(const std::string &warn) { logger_->warn(warn); }

void SHDeploy::SDPLogger::Error(const std::string &error) {
  logger_->error(error);
}
