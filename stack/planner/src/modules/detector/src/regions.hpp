#pragma once

// 从像素到 "一块一块的东西":
//   find_objects()   哪些像素是东西 (颜色不像托盘, 或者明显高出桌面又不是托盘色)
//   split_regions()  分块: 色调相同的像素连在一起, 深度有台阶的地方断开
//   boundaries()     相邻的两块之间的边界, 以及边界两边深度有没有台阶 (合并时用)

#include <vector>

#include <opencv2/core.hpp>

#include "scene.hpp"
#include "tray.hpp"
#include "vision/detector/block_detector.hpp"
#include "vision/detector/table.hpp"

namespace vision::detector {

/// CV_8U, 255 = 是东西。结合颜色距离 + 深度 (白/灰托盘上额外用深度滞后阈值分割白色与黑色积木, 自动避开托盘外墙)
cv::Mat find_objects(const Scene& scene, const Tray& tray, const TablePlane& table,
                     const BlockDetectorOptions& options);

/// CV_32S 标签图: 0 = 不是东西, 其他 = 区域编号 (不连续)
cv::Mat split_regions(const Scene& scene, const cv::Mat& objects);

/// 两个区域 a < b 之间的边界
struct Boundary {
  int a = 0, b = 0;
  int length = 0;    ///< 边界有多长 (像素对)
  int compared = 0;  ///< 两边都有深度、比较过的像素对
  int steps = 0;     ///< 其中深度差出台阶的 (前面的东西挡住后面的东西)

  /// 深度证明这是两个东西 (比较过的足够多, 而且不少地方有台阶)
  bool separated() const { return compared >= 6 && steps * 4 > compared; }
};
std::vector<Boundary> boundaries(const cv::Mat& labels, const cv::Mat& depth);

/// 区域 b 并进了 a: b 的边界都归 a (和 a 原来的边界加在一起), a 和 b 之间的边界没了
void fold(std::vector<Boundary>& edges, int a, int b);

}  // namespace vision::detector
