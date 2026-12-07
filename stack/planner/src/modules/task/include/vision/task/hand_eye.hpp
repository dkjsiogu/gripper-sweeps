#pragma once

// 手眼标定: 相机坐标 (mm) -> 龙门坐标 (mm)。
//
// 相机固定在桌子上方, 不跟着夹爪动。换算用 3x4 仿射变换 p_gantry = A * p_camera + t。
// 比 "旋转 + 平移" 多出来的自由度, 正好吸收龙门各轴的比例误差 (每毫米步数标得不准) 和轴不完全垂直。
//
// 标定方法: 夹爪夹一个容易识别的标记, 龙门走到十几个不同的位置 (要有不同的高度)。
// 每个位置记下 "相机看到的标记位置" 和 "龙门报告的位置", 交给 fit() 拟合, 结果写进 config/picker.yaml。
//
// 再加一层 XY 修正 (可选, hand_eye.correction): 仿射换算之后 X、Y 各加一个二次多项式
//   dx = c0 + c1 u + c2 v + c3 u^2 + c4 u v + c5 v^2,  u = (x - 60) / 60, v = (y - 75) / 75  (x, y = 仿射换算的结果)
// 用 place_calib 标: 夹爪夹一块积木放到托盘上各处, 每次看积木在哪 (不用看夹爪)。吸收镜头/深度在画面边上的误差、
// 识别出来的顶面中心的系统偏差, 托盘最里面 (离相机远) 也准

#include <vector>

#include <opencv2/core.hpp>

#include "vision/control/gantry.hpp"

namespace vision::task {

class HandEye {
 public:
  explicit HandEye(const cv::Matx34d& matrix) : m_(matrix) {}
  HandEye(const cv::Matx34d& matrix, const cv::Matx<double, 2, 6>& correction)
      : m_(matrix), c_(correction), corrected_(true) {}

  /// hand_eye 一节: matrix 是按行写的 12 个数; correction (可选) 是 X 的 6 个系数再 Y 的 6 个。
  /// 没有这一节 (还没标定) 时抛 std::runtime_error
  static HandEye from_yaml(const cv::FileNode& node);

  /// 最小二乘拟合。少于 4 个点, 或者点几乎在同一个平面上 (没换高度) 时抛 std::invalid_argument
  static HandEye fit(const std::vector<cv::Point3d>& camera_mm, const std::vector<control::Position>& gantry_mm);

  control::Position to_gantry(const cv::Point3d& camera_mm) const;

  /// 拟合误差: 每个点换算后离龙门位置多远, 取均方根 (mm)
  double rms_error(const std::vector<cv::Point3d>& camera_mm, const std::vector<control::Position>& gantry_mm) const;

  const cv::Matx34d& matrix() const { return m_; }
  bool corrected() const { return corrected_; }
  const cv::Matx<double, 2, 6>& correction() const { return c_; }
  /// 只用仿射部分 (不加 XY 修正)
  control::Position affine(const cv::Point3d& camera_mm) const;
  /// XY 修正的 6 个基函数在 (x, y) 处的值
  static cv::Vec<double, 6> basis(double x, double y);

 private:
  cv::Matx34d m_;
  cv::Matx<double, 2, 6> c_ = cv::Matx<double, 2, 6>::zeros();
  bool corrected_ = false;
};

}  // namespace vision::task
