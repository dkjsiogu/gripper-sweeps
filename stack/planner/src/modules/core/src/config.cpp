#include "vision/core/config.hpp"

#include <stdexcept>
#include <system_error>

namespace vision {

std::filesystem::path executable_dir() {
  std::error_code ec;
  const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (ec) return std::filesystem::current_path();
  return exe.parent_path();
}

std::filesystem::path default_config_path(const std::string& name) {
  return (executable_dir() / ".." / "config" / name).lexically_normal();
}

cv::FileStorage open_config(const std::filesystem::path& path) {
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error("配置文件不存在: " + path.string());
  }
  cv::FileStorage fs(path.string(), cv::FileStorage::READ);
  if (!fs.isOpened()) {
    throw std::runtime_error("配置文件打不开或格式不对: " + path.string());
  }
  return fs;
}

}  // namespace vision
