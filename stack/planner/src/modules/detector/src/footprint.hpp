#pragma once

// 从一块东西的剪影求它的顶面 (桌面坐标系里的真实形状) 和特征。
//
// 原理: 积木是竖直的柱体 (方块、长条、六棱柱、立着的圆柱和三棱柱)。相机斜着往下看,
// 它在图像里的剪影 = 顶面 + 看得见的侧面。把剪影沿视线投到两个水平面上:
//   投到桌面高度 (z = 0):    = 顶面往远处 (背离相机) 拖长了一截
//   投到顶面高度 (z = 高度): = 顶面往近处 (朝着相机) 拖长了一截
// 两者的交集正好就是顶面 (柱体是凸的就严格成立)。只要剪影完整、高度大致对, 不需要分清哪部分是顶面、
// 哪部分是侧面, 也不需要每个像素都有深度。高度差 1 mm, 顶面边缘大约偏 1 mm。

#include <vector>

#include <opencv2/core.hpp>

#include "scene.hpp"
#include "vision/detector/detector.hpp"
#include "vision/detector/table.hpp"

namespace vision::detector {

struct Footprint {
  std::vector<cv::Point2f> hull;  ///< 顶面轮廓 (凸包), 桌面坐标 (mm)
  float top = 0;                  ///< 顶面高度 (mm)
  float area = 0;                 ///< 顶面面积 (mm²)
  /// 顶面占 "剪影投到顶面高度" 的比例: 完整的积木 0.4~0.9; 只有一个侧面或一个顶面时接近 0
  float consistency = 0;
  /// 交集分成了几块 (像样的, 至少是最大那块的 1/10)。一块积木只有 1 块; 两块积木被当成一块时是 2 块
  int pieces = 0;

  bool empty() const { return hull.size() < 3; }
  cv::Point2f center() const;  ///< 顶面中心 (面积重心), 桌面坐标
};

/// 一块剪影: mask 是它的外接框里的掩码 (CV_8U), offset 是外接框在 scene 图像里的左上角
struct Silhouette {
  cv::Mat mask;
  cv::Point offset;
};

/// 剪影 + 顶面高度 -> 顶面。
/// hiders (和 scene 一样大, 可以为空): 别的东西的像素。积木的底边被前面的东西挡住时, 只用看得见的剪影
/// 量出的顶面会被截短一截 (长条看成方块); 把挡在它下面的东西也当成它的底边, 量出的是 "最多可能有多大"
Footprint top_face(const Silhouette& s, const Scene& scene, const TablePlane& table, float top,
                   const cv::Mat& hiders = cv::Mat());

/// 直接把已经确认落在顶面高度的像素 (如白托盘上的白积木侧面因深度阴影缺失、只剩顶面深度时) 投到 z = top 平面求顶面轮廓
Footprint direct_top_face(const Silhouette& s, const Scene& scene, const TablePlane& table, float top);

/// 剪影里在顶面上的那部分: 去掉深度明确说比顶面低 (top - 3 mm 以下) 的像素 (侧面、底面), 没深度的留着。
/// 只看得见顶面的积木 (底边被挡住) 用它量顶面: 看得见的那一点侧面投到顶面高度上, 会把顶面往外拉长
Silhouette top_part(const Silhouette& s, const Scene& scene, float top);

/// 深度量出的顶面高度
struct TopHeight {
  float height = 0;  ///< 剪影里有深度的像素中最高的那一簇的平均 (mm), NaN = 没有深度
  int samples = 0;   ///< 剪影里有深度的像素数
  /// 其中落在顶面那一簇里的比例。看得见侧面时远小于 1; 接近 1 说明只看得见顶面 (侧面被前面的东西挡住了)
  float share = 0;
};
TopHeight measure_top(const Silhouette& s, const Scene& scene);

/// 顶上的棱: 三角块 (三棱柱侧躺, 斜面朝上)、侧躺的圆柱, 最高的一圈像素不是一整个面, 而是沿着棱的一条细带。
/// 平顶的积木 (方块、长条、立着的柱子) 最高的那一圈就是整个顶面, 不算有棱
struct Ridge {
  bool found = false;
  cv::Point2f center;     ///< 那条带的中心, 桌面坐标 (mm)
  cv::Point2f direction;  ///< 棱的方向 (单位向量, 桌面坐标)
  float length = 0;       ///< 带有多长 (mm, 按均匀分布从标准差换算)
  float width = 0;        ///< 带有多宽 (mm)
  float drop = 0;         ///< 离棱一半远的地方 (两边的斜面上) 比棱低多少 (mm, 中位数)
};

/// 剪影里最高的那些像素 (90% 分位往下 3 mm) 投到那个高度上, 看它是整个面还是细长一条, 两边是不是斜着低下去。top: 深度量的顶面高度 (NaN = 不量)。
/// face: 同一块的顶面 (比它窄很多才算棱)
Ridge measure_ridge(const Silhouette& s, const Scene& scene, const TablePlane& table, float top, const Footprint& face);

/// 量特征: 顶面的形状 + 顶面的颜色 (剪影里落在顶面上的像素的平均 Lab)
Features measure(const Footprint& face, const Silhouette& s, const Scene& scene, const TablePlane& table);

}  // namespace vision::detector
