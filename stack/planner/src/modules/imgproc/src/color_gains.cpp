#include "vision/imgproc/color_gains.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace vision {

ColorGains::ColorGains(const cv::Vec3d& bgr) : gains_(bgr) {
  identity_ = true;
  for (int c = 0; c < 3; ++c) {
    if (!(gains_[c] > 0.0) || gains_[c] > 4.0) throw std::invalid_argument("color_gains: 每个增益要在 (0, 4] 之间");
    if (std::abs(gains_[c] - 1.0) > 1e-6) identity_ = false;
  }
  if (identity_) return;
  lut_.create(1, 256, CV_8UC3);
  auto* p = lut_.ptr<cv::Vec3b>();
  for (int i = 0; i < 256; ++i) {
    for (int c = 0; c < 3; ++c) p[i][c] = cv::saturate_cast<uchar>(std::lround(i * gains_[c]));
  }
}

ColorGains ColorGains::from_yaml(const cv::FileNode& node) {
  if (node.empty()) return {};
  std::vector<double> v;
  node >> v;
  if (v.size() != 3) throw std::invalid_argument("color_gains: 要写成 [b, g, r] 三个数");
  return ColorGains(cv::Vec3d(v[0], v[1], v[2]));
}

void ColorGains::apply(cv::Mat& image) const {
  if (identity_ || image.empty() || image.type() != CV_8UC3) return;
  cv::LUT(image, lut_, image);
}

}  // namespace vision
