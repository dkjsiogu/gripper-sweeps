#pragma once

// 深度对齐的公用部分 (CPU / CUDA 两种实现都用)

#include <stdexcept>
#include <vector>

#include <opencv2/calib3d.hpp>

#include "vision/core/frame.hpp"

namespace vision::detail {

/// 一个深度像素最多覆盖多少个彩色像素 (每个方向)。超过说明点离相机近得不正常, 直接丢掉。
inline constexpr int kAlignMaxSpan = 32;

inline bool same(const Intrinsics& a, const Intrinsics& b) {
  return a.width == b.width && a.height == b.height && a.fx == b.fx && a.fy == b.fy && a.cx == b.cx &&
         a.cy == b.cy && a.dist == b.dist;
}

inline bool same(const Extrinsics& a, const Extrinsics& b) {
  return a.rotation == b.rotation && a.translation == b.translation;
}

inline void check_align_inputs(const RawDepth& depth, const Intrinsics& color) {
  if (depth.empty() || depth.width <= 0 || depth.height <= 0) throw std::runtime_error("深度图为空");
  if (!depth.intrinsics.valid()) throw std::runtime_error("深度图没有内参, 无法对齐");
  if (!color.valid()) throw std::runtime_error("彩色图没有内参, 无法对齐深度");
  if (depth.intrinsics.width != depth.width || depth.intrinsics.height != depth.height) {
    throw std::runtime_error("深度图尺寸和它的内参不一致");
  }
}

/// 深度图像素角点 ((w+1) x (h+1) 个, 角点 (i, j) 在像素坐标 (i - 0.5, j - 0.5)) 的射线方向,
/// 已经转到彩色相机坐标系: R * (x, y, 1)。乘上深度再加平移就是彩色相机坐标系里的三维点。
inline std::vector<cv::Vec3f> build_depth_rays(const RawDepth& depth) {
  const Intrinsics& in = depth.intrinsics;
  const int w = depth.width;
  const int h = depth.height;

  std::vector<cv::Point2f> corners;
  corners.reserve(static_cast<std::size_t>(w + 1) * (h + 1));
  for (int j = 0; j <= h; ++j) {
    for (int i = 0; i <= w; ++i) corners.emplace_back(i - 0.5f, j - 0.5f);
  }
  std::vector<cv::Point2f> normalized(corners.size());
  if (in.has_distortion()) {
    const cv::Mat dist(1, 5, CV_64F, const_cast<double*>(in.dist.data()));
    cv::undistortPoints(corners, normalized, cv::Mat(in.camera_matrix()), dist);
  } else {
    for (std::size_t k = 0; k < corners.size(); ++k) {
      normalized[k] = {static_cast<float>((corners[k].x - in.cx) / in.fx),
                       static_cast<float>((corners[k].y - in.cy) / in.fy)};
    }
  }

  const auto& R = depth.to_color.rotation;
  std::vector<cv::Vec3f> rays(corners.size());
  for (std::size_t k = 0; k < corners.size(); ++k) {
    const float x = normalized[k].x;
    const float y = normalized[k].y;
    rays[k] = {R[0] * x + R[1] * y + R[2], R[3] * x + R[4] * y + R[5], R[6] * x + R[7] * y + R[8]};
  }
  return rays;
}

}  // namespace vision::detail
