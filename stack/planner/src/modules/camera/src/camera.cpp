#include "vision/camera/camera.hpp"

#include "backends.hpp"
#include "vision/core/config.hpp"

namespace vision {
namespace {

/// 读 "名字: 值" 的映射, 值可以是字符串或数字, 保持文件里的顺序
FeatureList read_features(const cv::FileNode& node, const std::string& where) {
  FeatureList list;
  if (node.empty() || node.isNone()) return list;
  if (!node.isMap()) throw CameraError(where + " 应该是 \"名字: 值\" 的映射");
  for (auto it = node.begin(); it != node.end(); ++it) {
    const cv::FileNode f = *it;
    std::string value;
    if (f.isString()) {
      value = static_cast<std::string>(f);
    } else if (f.isInt()) {
      value = std::to_string(static_cast<int>(f));
    } else if (f.isReal()) {
      value = std::to_string(static_cast<double>(f));
    } else {
      throw CameraError(where + " 里的 " + f.name() + " 的值只能是字符串或数字");
    }
    list.emplace_back(f.name(), value);
  }
  return list;
}

}  // namespace

CameraConfig CameraConfig::from_yaml(const cv::FileNode& node) {
  if (node.empty()) throw CameraError("配置文件里没有 camera 这一节");

  CameraConfig c;
  c.backend = read_or<std::string>(node["backend"], c.backend);
  c.device_id = read_or<std::string>(node["device_id"], "");
  c.pixel_format = read_or<std::string>(node["pixel_format"], "");
  c.width = read_or<int>(node["width"], 0);
  c.height = read_or<int>(node["height"], 0);
  if (auto v = read_optional<int>(node["exposure_auto"])) c.exposure_auto = (*v != 0);
  c.exposure_us = read_optional<double>(node["exposure_us"]);
  if (auto v = read_optional<int>(node["gain_auto"])) c.gain_auto = (*v != 0);
  c.gain_db = read_optional<double>(node["gain_db"]);
  c.frame_rate = read_optional<double>(node["frame_rate"]);
  c.usb_mode = read_or<std::string>(node["usb_mode"], c.usb_mode);

  c.features = read_features(node["features"], "features");

  const cv::FileNode depth = node["depth"];
  if (!depth.empty()) {
    c.depth.enable = read_or<int>(depth["enable"], 1) != 0;
    c.depth.width = read_or<int>(depth["width"], c.depth.width);
    c.depth.height = read_or<int>(depth["height"], c.depth.height);
    c.depth.options = read_features(depth["options"], "depth.options");
  }
  c.buffer_count = read_or<int>(node["buffer_count"], c.buffer_count);
  c.timeout_ms = read_or<int>(node["timeout_ms"], c.timeout_ms);
  return c;
}

std::vector<CameraInfo> list_cameras(const std::string& backend) {
#ifdef VISION_HAS_ARAVIS
  if (backend == "aravis") return detail::list_aravis_cameras();
#endif
#ifdef VISION_HAS_REALSENSE
  if (backend == "realsense") return detail::list_realsense_cameras();
#endif
  throw CameraError("未知的相机后端 (或编译时没有启用): " + backend);
}

std::unique_ptr<ICamera> create_camera(const CameraConfig& config, std::shared_ptr<Allocator> allocator) {
  if (!allocator) allocator = host_allocator();
#ifdef VISION_HAS_ARAVIS
  if (config.backend == "aravis") return detail::make_aravis_camera(config, std::move(allocator));
#endif
#ifdef VISION_HAS_REALSENSE
  if (config.backend == "realsense") return detail::make_realsense_camera(config);
#endif
  throw CameraError("未知的相机后端 (或编译时没有启用): " + config.backend);
}

}  // namespace vision
