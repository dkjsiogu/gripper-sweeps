#include "vision/core/frame_io.hpp"

#include <stdexcept>
#include <vector>

#include <opencv2/core/persistence.hpp>
#include <opencv2/imgcodecs.hpp>

namespace vision {
namespace {

std::filesystem::path sibling(const std::filesystem::path& path, const std::string& suffix) {
  return path.parent_path() / (path.stem().string() + suffix);
}

}  // namespace

std::filesystem::path depth_path(const std::filesystem::path& path) { return sibling(path, "_depth.png"); }

void save_frame(const Frame& frame, const std::filesystem::path& path) {
  if (frame.empty()) throw std::runtime_error("保存失败: 空的一帧");
  if (!cv::imwrite(path.string(), frame.image)) throw std::runtime_error("保存失败: " + path.string());
  if (frame.has_depth() && !cv::imwrite(depth_path(path).string(), frame.depth)) {
    throw std::runtime_error("保存失败: " + depth_path(path).string());
  }
  if (frame.intrinsics.valid()) {
    const auto& k = frame.intrinsics;
    cv::FileStorage fs(sibling(path, ".yml").string(), cv::FileStorage::WRITE);
    fs << "width" << k.width << "height" << k.height << "fx" << k.fx << "fy" << k.fy << "cx" << k.cx << "cy" << k.cy
       << "dist" << std::vector<double>(k.dist.begin(), k.dist.end());
  }
}

Frame load_frame(const std::filesystem::path& path) {
  Frame f;
  f.image = cv::imread(path.string(), cv::IMREAD_COLOR);
  if (f.image.empty()) throw std::runtime_error("读不了图片: " + path.string());
  if (std::filesystem::exists(depth_path(path))) {
    f.depth = cv::imread(depth_path(path).string(), cv::IMREAD_UNCHANGED);
    if (f.depth.type() != CV_16UC1 || f.depth.size() != f.image.size()) {
      throw std::runtime_error("深度图要是 16 位、和彩色图一样大: " + depth_path(path).string());
    }
  }
  const auto yml = sibling(path, ".yml");
  if (std::filesystem::exists(yml)) {
    cv::FileStorage fs(yml.string(), cv::FileStorage::READ);
    auto& k = f.intrinsics;
    fs["width"] >> k.width;
    fs["height"] >> k.height;
    fs["fx"] >> k.fx;
    fs["fy"] >> k.fy;
    fs["cx"] >> k.cx;
    fs["cy"] >> k.cy;
    std::vector<double> dist;
    fs["dist"] >> dist;
    for (std::size_t i = 0; i < dist.size() && i < k.dist.size(); ++i) k.dist[i] = dist[i];
  }
  return f;
}

}  // namespace vision
