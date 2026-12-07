#pragma once

// 同一个颜色、差不多一样高、挨在一起的几块积木, 分块时会连成一个区域 (颜色没变化, 深度也没有明显的台阶)。
// 拆开它们只靠两条几何事实, 不靠凹口有多深之类的阈值:
//
//   1. 积木都是凸的柱体。两个不重叠的凸体之间一定有一个平面把它们隔开 (分离轴定理), 柱体的侧面是竖直的,
//      这个平面可以取竖直的, 俯视下就是一条直线: 一块积木上的每个点 (顶面、侧面) 都在这条线的同一边。
//      所以在俯视图里找一条直线, 把顶面上的点分成两份, 让两份各自的凸包面积加起来最小。
//      一块积木 (凸的) 怎么切都省不下面积; 两块拼成的形状 (L 形、中间有缝) 从两块之间切开, 省下的正好是两块之间的空当。
//   2. 省下的那块空当 (在两份的凸包之外、整体的凸包之内) 要确认是空的: 相机看那里 (顶面高度) 的视线一直穿下去,
//      看到的是更低的东西 (底面、侧面)。被前面更高的东西挡住、没有深度的地方不算: 遮挡也会让一块积木看上去缺一块。
//      一块积木从中间切一刀, 刀口落在它自己的顶面上, 一点都不空。
//
// 切成两份以后, 区域里每个有深度的像素按它的三维点在线的哪一边分 (侧面上的点也在本块那一边), 没深度的跟着旁边的像素走。

#include <optional>

#include <opencv2/core.hpp>

#include "footprint.hpp"
#include "scene.hpp"
#include "vision/detector/table.hpp"

namespace vision::detector {

/// 俯视下把一个区域分成两块的直线
struct Cut {
  cv::Point2d normal;  ///< 直线的法向 (桌面坐标系, 单位向量)
  double offset = 0;   ///< 直线: normal · p = offset。normal · p < offset 的是第一块
  double whole = 0;    ///< 整个区域顶面上的点的凸包面积 (mm²)
  double parts[2] = {0, 0};  ///< 切开后两份的凸包面积 (mm²)
  double empty = 0;    ///< 省下的面积里, 确认是空的有多少 (mm²)
  double occupied = 0; ///< 省下的面积里, 确认有东西的有多少 (mm²)
  double chord = 0;    ///< 直线穿过整体凸包的长度 (mm)
  /// 空当平均有多宽 (mm): 确认是空的面积 / 直线穿过的长度
  double gap() const { return chord > 0 ? empty / chord : 0; }
  int side(const cv::Point2d& p) const { return normal.dot(p) < offset ? 0 : 1; }
};

/// 两块积木之间的空当平均至少这么宽 (mm) 才算两块。
/// 一块积木切一刀, 刀口在顶面上, 确认是空的只有两头出了顶面边缘的几格 (平均远小于 1 mm);
/// 两块错开 s mm 并排贴紧, 空当平均就是 s mm。取 2 格 (2 mm) 远离前者
constexpr double kMinGap = 2;

/// 区域 (剪影 s, 深度量的顶面高度 top) 顶面上的点最好怎么切成两份。
/// min_area: 每一份的凸包至少这么大 (mm², 一块积木的顶面最小多大)。点太少、怎么切都分不出两份像样的时返回空
std::optional<Cut> find_cut(const Silhouette& s, const Scene& scene, const TablePlane& table, float top,
                            float min_area);

/// 按 cut 把剪影的像素分成两份: 返回和 s.mask 一样大的 CV_8U, 0 = 不是这个区域, 1 = 第一块, 2 = 第二块。
/// 每一份只留最大的一片连在一起的, 零碎的给另一份
cv::Mat split_pixels(const Silhouette& s, const Scene& scene, const TablePlane& table, const Cut& cut);

}  // namespace vision::detector
