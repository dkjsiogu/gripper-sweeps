#pragma once

#include <filesystem>
#include <optional>
#include <string>

#include <opencv2/core/persistence.hpp>

// 配置文件用 OpenCV 自带的 YAML (cv::FileStorage), 不额外引入第三方库。
namespace vision {

/// 当前程序所在目录
std::filesystem::path executable_dir();

/// 默认配置文件路径: <程序目录>/../config/<name>  (与安装/部署布局一致)
std::filesystem::path default_config_path(const std::string& name);

/// 打开 YAML 配置文件, 失败时抛 std::runtime_error
cv::FileStorage open_config(const std::filesystem::path& path);

/// 读取可选配置项: 节点不存在时返回 std::nullopt
template <typename T>
std::optional<T> read_optional(const cv::FileNode& node) {
  if (node.empty() || node.isNone()) return std::nullopt;
  T value{};
  node >> value;
  return value;
}

/// 读取配置项, 不存在时返回 fallback
template <typename T>
T read_or(const cv::FileNode& node, T fallback) {
  return read_optional<T>(node).value_or(std::move(fallback));
}

}  // namespace vision
