#pragma once

// 托盘。识别器靠它做三件事:
//   - 颜色: 托盘的底面、墙、凸起都是同一种塑料, 积木里没有这个颜色, 所以 "颜色不像托盘" 就是 "是积木"
//     最直接的证据 (深度测不到的地方也能用)。只看 Lab 的 (a, b), 而且先按亮度缩放到底面的平均亮度:
//     影子里的托盘 a、b 跟着 L 一起变小, 缩放回来还是托盘色
//   - 范围: 托盘 (连墙) 在桌面上占的地方。底面中心不在这里面的东西 (托盘外面的桌子、架子、地板) 不管。
//     深度缺一大块时 (夹爪挡住了红外投射器) 量出来的范围会缩, 所以图里被托盘色围住的也算 (covers)。
//     被一排积木隔开的墙 (图里和底面断开了) 也算: 不然积木靠墙排一排, 托盘的范围就缩到积木前面去了
//   - 曝光: 整个底面的颜色 (中位数)。相机自动曝光把整帧调亮调暗时, 底面跟着一起变, 认颜色时拿它换算回来。
//     不按位置分开算: 底面上到处是积木和墙的影子, 积木顶面却照不到这些影子。实测按积木旁边的底面换算,
//     颜色反而差得更多 (docs/detector.md "光线")
//
// 每帧都重新找一遍: 曝光、白平衡、灯光变了也跟得上。

#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "scene.hpp"
#include "vision/detector/table.hpp"

namespace vision::detector {

class Tray {
 public:
  /// color_distance: 颜色离托盘色几个标准差以内算托盘色。桌面上的像素太少 (没看到托盘) 时返回空
  static std::optional<Tray> find(const Scene& scene, const TablePlane& table, float color_distance);

  /// 每个像素的颜色离托盘色有几个标准差 (马氏距离), CV_32F, 和 scene 一样大
  const cv::Mat& distance() const { return distance_; }
  cv::Vec2f mean() const { return mean_; }
  /// 色调向量 (见 Scene::hue, 可以是一片的平均) 和托盘是同一个色调: 彩色托盘在光照变化时色调不变
  bool same_hue(cv::Vec2f hue) const;
  /// 托盘本身是低饱和白/灰色时, 判断一块区域的中位 Lab 是否也属于同色系的白/灰托盘表面 (避免色相角误吞蓝色积木, 同时滤除亮角白壁)
  bool neutral_like(const cv::Vec3f& lab) const;
  /// 托盘本身是低饱和白/灰无彩色塑料 (需要深度辅助分割白色/黑色积木)
  bool is_neutral() const;
  cv::Vec2f sigma() const { return sigma_; }

  /// 托盘 (连墙) 在桌面上的范围: 凸多边形, 桌面坐标 (mm)。看到的托盘太少时为空, 不限制范围
  const std::vector<cv::Point2f>& outline() const { return outline_; }
  /// 桌面上的点 (x, y) 在不在托盘里 (允许出去 margin mm: 角落被积木挡住时, 看到的范围会少一个角)
  bool contains(cv::Point2f p, float margin) const;
  /// 点 (x, y) 离托盘外边界有多深 (mm, 正 = 在内部, 负 = 在外面; outline 为空时返回正大值)
  float inside_distance(cv::Point2f p) const;
  /// 图里的这个像素 (scene 的尺寸) 在托盘色那一大片里 (连同被它围住的积木)。不靠深度: 深度缺一大块时也认得出托盘
  bool covers(cv::Point2f pixel) const;
  /// 托盘里不超过 tallest (mm) 高的东西在图里可能出现的地方 (CV_8U, 和 scene 一样大)
  cv::Mat view(const Scene& scene, const TablePlane& table, float tallest) const;

  /// 整个底面的颜色 (Lab 各分量的中位数): 这一帧的曝光
  cv::Vec3f floor_color() const { return floor_color_; }

 private:
  cv::Vec2f mean_, sigma_;
  cv::Mat distance_;
  cv::Vec3f floor_color_;
  std::vector<cv::Point2f> outline_;
  cv::Mat filled_;  ///< 托盘色最大的一片, 里面的洞填满 (CV_8U, scene 的尺寸)
};

}  // namespace vision::detector
