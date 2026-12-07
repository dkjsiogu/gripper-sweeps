#include "vision/task/hand_eye.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace vision::task {

HandEye HandEye::from_yaml(const cv::FileNode& node) {
  const cv::FileNode m = node["matrix"];
  if (m.empty() || m.isNone()) {
    throw std::runtime_error("还没做手眼标定: config/picker.yaml 里没有 hand_eye.matrix");
  }
  if (!m.isSeq() || m.size() != 12) {
    throw std::runtime_error("hand_eye.matrix 要写 12 个数 (3 行 x 4 列, 按行)");
  }
  cv::Matx34d a;
  for (int i = 0; i < 12; ++i) a.val[i] = static_cast<double>(m[i]);
  const cv::FileNode c = node["correction"];
  if (c.empty() || c.isNone()) return HandEye(a);
  if (!c.isSeq() || c.size() != 12) throw std::runtime_error("hand_eye.correction 要写 12 个数 (X 的 6 个, Y 的 6 个)");
  cv::Matx<double, 2, 6> k;
  for (int i = 0; i < 12; ++i) k.val[i] = static_cast<double>(c[i]);
  return HandEye(a, k);
}

cv::Vec<double, 6> HandEye::basis(double x, double y) {
  const double u = (x - 60) / 60, v = (y - 75) / 75;
  return {1, u, v, u * u, u * v, v * v};
}

control::Position HandEye::affine(const cv::Point3d& p) const {
  const cv::Vec3d g = m_ * cv::Vec4d(p.x, p.y, p.z, 1);
  return {g[0], g[1], g[2]};
}

HandEye HandEye::fit(const std::vector<cv::Point3d>& camera_mm, const std::vector<control::Position>& gantry_mm) {
  if (camera_mm.size() != gantry_mm.size()) throw std::invalid_argument("相机点和龙门点的个数不一样");
  const int n = static_cast<int>(camera_mm.size());
  if (n < 4) throw std::invalid_argument("手眼标定至少要 4 个点, 现在只有 " + std::to_string(n) + " 个");

  // 点要 "立体" 地分布: 都在一个平面上的话, 垂直于这个平面的方向 (高度) 怎么换算就定不下来。
  // 去掉中心后做 SVD, 最小的奇异值对应最 "薄" 的方向, 换算成这个方向上的均方根厚度
  cv::Point3d mean(0, 0, 0);
  for (const auto& p : camera_mm) mean += p;
  mean *= 1.0 / n;
  cv::Mat centered(n, 3, CV_64F);
  for (int i = 0; i < n; ++i) {
    centered.at<double>(i, 0) = camera_mm[i].x - mean.x;
    centered.at<double>(i, 1) = camera_mm[i].y - mean.y;
    centered.at<double>(i, 2) = camera_mm[i].z - mean.z;
  }
  cv::Mat w;
  cv::SVD::compute(centered, w, cv::SVD::NO_UV);
  const double thinnest = w.at<double>(2) / std::sqrt(static_cast<double>(n));
  if (thinnest < 5) {
    char msg[160];
    std::snprintf(msg, sizeof msg, "标定点几乎在同一个平面上 (最薄的方向只有 %.1f mm 厚): 要在不同高度各取几个点",
                  thinnest);
    throw std::invalid_argument(msg);
  }

  // 每个点一行 [x y z 1], 最小二乘解 M * X = Y, X (4x3) 转置就是 3x4 的换算矩阵
  cv::Mat M(n, 4, CV_64F), Y(n, 3, CV_64F);
  for (int i = 0; i < n; ++i) {
    M.at<double>(i, 0) = camera_mm[i].x;
    M.at<double>(i, 1) = camera_mm[i].y;
    M.at<double>(i, 2) = camera_mm[i].z;
    M.at<double>(i, 3) = 1;
    Y.at<double>(i, 0) = gantry_mm[i].x;
    Y.at<double>(i, 1) = gantry_mm[i].y;
    Y.at<double>(i, 2) = gantry_mm[i].z;
  }
  cv::Mat X;
  cv::solve(M, Y, X, cv::DECOMP_SVD);
  cv::Matx34d a;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) a(r, c) = X.at<double>(c, r);
  }
  return HandEye(a);
}

control::Position HandEye::to_gantry(const cv::Point3d& p) const {
  control::Position g = affine(p);
  if (corrected_) {
    const cv::Vec2d d = c_ * basis(g.x, g.y);
    g.x += d[0];
    g.y += d[1];
  }
  return g;
}

double HandEye::rms_error(const std::vector<cv::Point3d>& camera_mm,
                          const std::vector<control::Position>& gantry_mm) const {
  if (camera_mm.empty() || camera_mm.size() != gantry_mm.size()) return 0;
  double sum = 0;
  for (std::size_t i = 0; i < camera_mm.size(); ++i) {
    const control::Position g = to_gantry(camera_mm[i]);
    const double dx = g.x - gantry_mm[i].x, dy = g.y - gantry_mm[i].y, dz = g.z - gantry_mm[i].z;
    sum += dx * dx + dy * dy + dz * dz;
  }
  return std::sqrt(sum / static_cast<double>(camera_mm.size()));
}

}  // namespace vision::task
