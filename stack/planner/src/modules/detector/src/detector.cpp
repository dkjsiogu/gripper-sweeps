#include "vision/detector/detector.hpp"

#include <stdexcept>
#include <vector>

#include <opencv2/calib3d.hpp>

#include "vision/core/config.hpp"
#include "vision/detector/block_detector.hpp"

namespace vision::detector {

std::unique_ptr<IDetector> make_detector(const cv::FileNode& config) {
  if (config.empty()) throw std::runtime_error("配置里没有 detector 一节");
  const auto backend = read_or<std::string>(config["backend"], "blocks");
  if (backend == "blocks") return BlockDetector::from_yaml(config);
  throw std::runtime_error("不认识的识别器: " + backend + " (可选: blocks)");
}

cv::Point3f deproject(const Intrinsics& k, cv::Point2f pixel, float depth_mm) {
  double x = (pixel.x - k.cx) / k.fx;
  double y = (pixel.y - k.cy) / k.fy;
  if (k.has_distortion()) {
    const std::vector<cv::Point2d> in{{pixel.x, pixel.y}};
    std::vector<cv::Point2d> out;
    cv::undistortPoints(in, out, k.camera_matrix(), k.dist);
    x = out[0].x;
    y = out[0].y;
  }
  return {static_cast<float>(x * depth_mm), static_cast<float>(y * depth_mm), depth_mm};
}

cv::Point2f project(const Intrinsics& k, const cv::Point3f& p) {
  if (!k.has_distortion()) {
    return {static_cast<float>(k.fx * p.x / p.z + k.cx), static_cast<float>(k.fy * p.y / p.z + k.cy)};
  }
  std::vector<cv::Point2f> out;
  cv::projectPoints(std::vector<cv::Point3f>{p}, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), k.camera_matrix(), k.dist,
                    out);
  return out[0];
}

}  // namespace vision::detector
