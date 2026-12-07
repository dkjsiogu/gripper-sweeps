#include "vision/detector/table.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace vision::detector {
namespace {

/// 方向朝着相机: 相机看着桌面 (桌面在光轴前方), 所以指向相机的法向量 z 分量是负的
void face_camera(cv::Vec3d& n, double& d) {
  if (d < 0) {
    n = -n;
    d = -d;
  }
}

/// 一堆点的最小二乘平面: 过质心, 法向量是协方差最小的特征向量
bool least_squares(const std::vector<cv::Vec3d>& pts, cv::Vec3d& n, double& d) {
  if (pts.size() < 3) return false;
  cv::Vec3d m(0, 0, 0);
  for (const auto& p : pts) m += p;
  m /= static_cast<double>(pts.size());
  cv::Matx33d cov = cv::Matx33d::zeros();
  for (const auto& p : pts) {
    const cv::Vec3d q = p - m;
    cov += q * q.t();
  }
  cv::Mat values, vectors;
  cv::eigen(cov, values, vectors);  // 特征值从大到小, 最后一行是最小的
  n = cv::Vec3d(vectors.at<double>(2, 0), vectors.at<double>(2, 1), vectors.at<double>(2, 2));
  d = -n.dot(m);
  face_camera(n, d);
  return true;
}

}  // namespace

TablePlane::TablePlane(const cv::Vec3d& normal, double camera_height) {
  const double len = cv::norm(normal);
  if (len < 1e-9 || camera_height <= 0) return;
  n_ = normal / len;
  if (n_[2] > 0) n_ = -n_;
  d_ = camera_height;
  // 桌面 x 轴 = 相机 x 轴投到桌面上; 相机 x 轴正好垂直桌面时 (不会出现) 改用 y 轴
  cv::Vec3d axis(1, 0, 0);
  if (std::abs(n_.dot(axis)) > 0.9) axis = cv::Vec3d(0, 1, 0);
  e1_ = cv::normalize(axis - n_.dot(axis) * n_);
  e2_ = n_.cross(e1_);
  valid_ = true;
}

double TablePlane::tilt_deg() const { return std::asin(std::clamp(-n_[2], -1.0, 1.0)) * 180 / CV_PI; }

cv::Point3d TablePlane::to_table(const cv::Point3d& camera) const {
  const cv::Vec3d q = cv::Vec3d(camera) + d_ * n_;  // 减去原点 (原点 = -d * n)
  return {q.dot(e1_), q.dot(e2_), q.dot(n_)};
}

cv::Point3d TablePlane::to_camera(const cv::Point3d& t) const {
  const cv::Vec3d p = t.x * e1_ + t.y * e2_ + (t.z - d_) * n_;
  return {p[0], p[1], p[2]};
}

cv::Matx33d TablePlane::homography(const cv::Matx33d& k, double z) const {
  // 点 = x * e1 + y * e2 + (z - d) * n, 投影 = K * 点 -> 三列分别是 e1, e2, (z - d) * n
  const cv::Vec3d c = (z - d_) * n_;
  const cv::Matx33d m(e1_[0], e2_[0], c[0],  //
                      e1_[1], e2_[1], c[1],  //
                      e1_[2], e2_[2], c[2]);
  return k * m;
}

TablePlane TablePlane::fit(const std::vector<cv::Point3f>& points, const TablePlane& hint,
                           const PlaneFitOptions& options) {
  if (points.size() < 50) return {};

  // RANSAC 只在最多 2000 个点上打分 (够用而且快), 精修用全部的点
  std::mt19937 rng(20261116);  // 固定种子: 同样的输入得到同样的结果
  std::vector<cv::Vec3d> sample;
  const std::size_t want = std::min<std::size_t>(2000, points.size());
  sample.reserve(want);
  for (std::size_t i = 0; i < want; ++i) {
    const auto& p = points[rng() % points.size()];
    sample.emplace_back(p.x, p.y, p.z);
  }
  auto inliers = [&](const cv::Vec3d& n, double d) {
    int count = 0;
    for (const auto& p : sample) count += std::abs(n.dot(p) + d) < options.inlier_mm;
    return count;
  };

  cv::Vec3d best_n;
  double best_d = 0;
  int best = 0;
  if (hint.valid()) {
    best_n = hint.n_;
    best_d = hint.d_;
    best = inliers(best_n, best_d);
  }
  std::uniform_int_distribution<std::size_t> pick(0, sample.size() - 1);
  for (int it = 0; it < options.iterations; ++it) {
    const cv::Vec3d& a = sample[pick(rng)];
    const cv::Vec3d& b = sample[pick(rng)];
    const cv::Vec3d& c = sample[pick(rng)];
    cv::Vec3d n = (b - a).cross(c - a);
    const double len = cv::norm(n);
    if (len < 1e-6) continue;
    n /= len;
    double d = -n.dot(a);
    face_camera(n, d);
    // 桌面要比较正对相机 (光轴至少斜着往下 17 度), 这样墙和积木的侧面不会被当成桌面
    if (std::abs(n[2]) < 0.3) continue;
    const int count = inliers(n, d);
    if (count > best) {
      best = count;
      best_n = n;
      best_d = d;
    }
  }
  if (best < options.min_inliers * static_cast<double>(sample.size())) return {};

  // 精修两遍, 第二遍收紧阈值 (第一遍的平面已经很准了, 收紧能去掉贴着桌面的东西)
  for (const double threshold : {options.inlier_mm, options.inlier_mm * 0.6}) {
    std::vector<cv::Vec3d> on_plane;
    on_plane.reserve(points.size());
    for (const auto& p : points) {
      const cv::Vec3d q(p.x, p.y, p.z);
      if (std::abs(best_n.dot(q) + best_d) < threshold) on_plane.push_back(q);
    }
    if (!least_squares(on_plane, best_n, best_d)) return {};
  }
  return TablePlane(best_n, best_d);
}

}  // namespace vision::detector
