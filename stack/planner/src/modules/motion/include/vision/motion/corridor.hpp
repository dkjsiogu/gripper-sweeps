#pragma once

// 走廊: 一段移动 (起点 -> 终点, XY 走直线, 左右最多偏 band) 允许的空间, 切成几个 "盒子"。
// 沿路径的坐标 s (从起点量, 0 ~ length), 每个盒子 = 一段 s 区间 + 这一段里 Z 最多能下到多少 (z_hi)。
// 相邻两个盒子有重叠, 轨迹在重叠的地方换盒子: 两个相邻采样点总在同一个盒子里, 所以中间的直线段也在走廊里。
//
// 三串阶梯 (每串按自己的剖面切): 起始 roll 固定 (起点的深度一直放得下的那一段) -> roll 随便转 (按 "从起始角转到目标角
// 扫过的扇形" 算) -> 目标 roll 固定 (终点的深度一直放得下的那一段)。两头的深度在中间都放得下时两串重叠, 在重叠处转;
// roll 一样就没有中间那串。第一个盒子一定装得下起点, 最后一个一定装得下终点。

#include <string>
#include <vector>

#include "vision/motion/scene.hpp"
#include "vision/motion/types.hpp"

namespace vision::motion {

struct Box {
  double s_lo = 0, s_hi = 0;  ///< 沿路径的范围 (mm)
  double z_hi = 0;            ///< Z 最多下到这里 (向下为正)
  bool roll_fixed = false;    ///< roll 在这个盒子里不能转
  double roll = 0;            ///< roll_fixed 时的角度
};

struct CorridorParams {
  double band = 1.0;        ///< 左右最多偏离直线多少 (mm)
  double ds = 0.5;          ///< 剖面采样间隔 (mm)
  double margin_z = 2.0;    ///< 竖直方向离障碍至少多远 (mm)。世界模型 (积木高度、底面) 的误差要算进去
  double margin_xy = 1.5;   ///< 夹爪轮廓往外扩多少 (mm)
  double overlap = 3.0;     ///< 相邻盒子重叠多长 (mm)。要大于一步 (dt) 走过的距离的一半
  double level_tol = 1.5;   ///< 剖面高低差在这以内的并成一个盒子 (mm)
  double min_box = 3.0;     ///< 盒子最短多长 (mm), 更短的并到旁边
  int max_boxes = 10;
};

struct Corridor {
  Vec2 p0;               ///< 起点 XY
  Vec2 dir{1, 0};        ///< 路径方向 (单位向量)
  double length = 0;     ///< 路径长度 (mm)
  double band = 1;
  std::vector<Box> boxes;
  std::string error;     ///< 空 = 成功

  bool ok() const { return error.empty() && !boxes.empty(); }
  /// 沿路径坐标 (s, 横向偏移 l) -> 龙门 XY
  Vec2 xy(double s, double l) const { return p0 + s * dir + l * Vec2{-dir.y, dir.x}; }
  /// 盒子 b 包不包括 (s, l, z, r) (容差 tol; roll 的容差 roll_tol, 负数 = 同 tol)
  bool contains(std::size_t b, double s, double l, double z, double r, double tol = 1e-3, double roll_tol = -1) const;
};

/// 起点 start (当前位置, Z 和 roll 就是现在的) -> 终点 goal 的走廊。field 里不要有夹着的那块积木; 要去夹的那块要在里面。
/// zmin: Z 的最上限 (行程的 0)。失败时 error 说明原因 (例如路上有东西比 Z 最高处还高)
Corridor make_corridor(const HeightField& field, const Effector& effector, const Pose& start, const Pose& goal,
                       double zmin, const CorridorParams& params);

}  // namespace vision::motion
