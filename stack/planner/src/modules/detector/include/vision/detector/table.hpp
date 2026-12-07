#pragma once

// 桌面 (托盘底面) 平面, 以及以它为基准的桌面坐标系。
//
//   桌面坐标 (mm): 原点 = 相机光心在桌面上的垂足 (正下方那一点)
//                  x = 相机 x 轴投到桌面上 (画面向右)
//                  y = 水平离开相机的方向 (画面里往远处)
//                  z = 离桌面的高度 (向上为正)
//
// 相机不动时这个坐标系也不动, 所以积木的大小、形状、高度在这里都是真实的毫米, 不受透视影响。

#include <vector>

#include <opencv2/core.hpp>

namespace vision::detector {

struct PlaneFitOptions {
  double inlier_mm = 3;       ///< 离平面多近算在平面上
  int iterations = 200;       ///< RANSAC 试多少次
  double min_inliers = 0.15;  ///< 平面上的点至少占多少, 少了就算没找到桌面
};

class TablePlane {
 public:
  TablePlane() = default;
  /// normal: 桌面法向量 (相机坐标系, 会被归一化, 指向哪边都行); camera_height: 相机光心离桌面多高 (mm)
  TablePlane(const cv::Vec3d& normal, double camera_height);

  bool valid() const { return valid_; }
  /// 桌面法向量, 指向相机那一侧 (相机坐标系)
  const cv::Vec3d& normal() const { return n_; }
  double camera_height() const { return d_; }
  /// 光轴往下倾斜多少度: 0 = 水平看, 90 = 正对着桌面
  double tilt_deg() const;

  /// 相机坐标系里的点离桌面多高 (mm), 桌面以下为负
  double height(const cv::Point3d& p) const { return n_.dot(cv::Vec3d(p)) + d_; }
  cv::Point3d to_table(const cv::Point3d& camera) const;
  cv::Point3d to_camera(const cv::Point3d& table) const;

  /// 高度为 z 的水平面上的桌面坐标 (x, y) -> 图像像素的单应矩阵。k 是那张图的内参 (针孔, 没有畸变)
  cv::Matx33d homography(const cv::Matx33d& k, double z) const;

  /// 从相机坐标系里的一堆点 (mm) 找出最大的平面: RANSAC 找, 再用平面上的点最小二乘精修。
  /// hint 有效时先试它 (相机不动, 平面基本不变)。找不到时返回无效的 TablePlane
  static TablePlane fit(const std::vector<cv::Point3f>& points, const TablePlane& hint,
                        const PlaneFitOptions& options = {});
  static TablePlane fit(const std::vector<cv::Point3f>& points) { return fit(points, TablePlane()); }

 private:
  cv::Vec3d n_{0, 0, -1};  ///< 法向量 (指向相机)
  cv::Vec3d e1_{1, 0, 0};  ///< 桌面 x 轴
  cv::Vec3d e2_{0, -1, 0}; ///< 桌面 y 轴
  double d_ = 0;           ///< 相机离桌面高度
  bool valid_ = false;
};

}  // namespace vision::detector
