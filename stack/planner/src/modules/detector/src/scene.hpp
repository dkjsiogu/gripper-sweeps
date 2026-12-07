#pragma once

// 一帧缩小后的数据。识别的每一步都在它上面算。

#include <vector>

#include <opencv2/core.hpp>

#include "vision/detector/table.hpp"

namespace vision::detector {

struct Scene {
  cv::Matx33d k;     ///< 内参 (针孔模型, 没有畸变)
  double scale = 1;  ///< 缩小了几倍
  cv::Mat color;     ///< BGR8
  cv::Mat lab;       ///< CV_32FC3 CIE Lab, 先模糊过 (压噪声)
  /// CV_32FC2 色调方向 = (a, b) / max(彩度, 12)。同一块积木亮面暗面的色调差不多, 灰白色接近 (0, 0)
  cv::Mat hue;
  cv::Mat depth;   ///< CV_32F 离相机的距离 (mm), 0 = 测不到
  cv::Mat height;  ///< CV_32F 离桌面的高度 (mm), NaN = 测不到。set_table() 之后才有

  // 可选空托盘背景差分结果 (set_background 后有效, 未启用时为空)
  cv::Mat bg_depth;   ///< CV_32F 缩小后的空托盘深度 (mm), 0 = 测不到
  cv::Mat bg_lab;     ///< CV_32FC3 缩小且模糊后的空托盘 CIE Lab
  cv::Mat bg_fg;      ///< CV_8U 255 = 深度明确比空托盘更靠近相机的新增物体 (不受颜色限制, 救回红/橙积木)
  cv::Mat bg_static;  ///< CV_8U 255 = 与空托盘深度一致的静止背景 (底面/墙/斜坡/螺丝/悬空停靠推子)

  bool has_background() const { return !bg_depth.empty(); }

  /// color (BGR8) 和 depth (CV_16U, mm) 是对齐的、没有畸变的原图, k 是它们的内参
  static Scene build(const cv::Mat& color, const cv::Mat& depth, const cv::Matx33d& k, int downscale);

  /// 按与 Scene::build 完全一致的规则缩小 16 位深度图与计算模糊 Lab (供空托盘底图预处理复用)
  static cv::Mat shrink_depth_map(const cv::Mat& depth_16u, int downscale, cv::Size size);
  static cv::Mat color_to_lab(const cv::Mat& color_bgr, int downscale, cv::Size size);

  /// 每隔 step 个像素取一个有深度的点 (相机坐标系, mm), 拟合桌面用
  std::vector<cv::Point3f> sample_points(int step) const;

  /// 算出每个像素离桌面的高度
  void set_table(const TablePlane& table);

  /// 结合空托盘背景深度/颜色与悬空推子掩膜, 计算 bg_fg 和 bg_static
  void set_background(const cv::Mat& bg_depth_s, const cv::Mat& bg_lab_s, const cv::Mat& bg_overhang_dil,
                      const cv::Mat& bg_over_min, const cv::Mat& bg_over_max, float min_height, float wall_height);

  /// 白/灰无彩色托盘下按底面中位色做光照色偏校正后重算 hue:
  /// 冷/暖光下白积木、白墙原本带着环境色偏 (a, b) 会和同色相彩色积木撞成同一色调; 减去底面光照偏色后所有白色归回 (0, 0)
  void neutralize_hue(const cv::Vec3f& floor_lab);

  /// mask (和 lab 一样大) 里的像素的颜色: Lab 三个分量各取中位数。比平均稳, 混进来一些反光、侧面、阴影的像素也不怕。
  /// count 返回像素数, 没有像素时返回 (0, 0, 0)
  cv::Vec3f median_lab(const cv::Mat& mask, int* count = nullptr) const;
  cv::Vec3f median_lab(const cv::Rect& box, const cv::Mat& mask, int* count = nullptr) const;

  /// 这里的像素坐标 -> 原图的像素坐标
  cv::Point2f to_frame(const cv::Point2f& p) const {
    return {static_cast<float>((p.x + 0.5) * scale - 0.5), static_cast<float>((p.y + 0.5) * scale - 0.5)};
  }
};

}  // namespace vision::detector
