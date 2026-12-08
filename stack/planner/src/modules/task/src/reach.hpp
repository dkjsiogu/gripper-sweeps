#pragma once

// 三维避让和走路 (叠放用)。
// 模型: 积木 = 从托盘底面到它顶面的柱体 (顶面轮廓); 夹爪 = 几个长方体 (两根手指 + 本体), 跟着 roll 转。
// 指尖越低, 能碰到的东西越多 (积木都是从底面往上长的), 所以:
//   抓取位置上夹爪不碰东西 => 从平移高度竖直下去、抓完竖直抬起来也不碰;
//   水平移动都放在平移高度 (最高, 最空)。平移高度上 "夹爪中点能到哪" 是一张二维图, 在上面找路,
//   指尖低于旁边高块时的 "从侧面套进去" 就是这张图上绕出来的路, 不用单独写。

#include <optional>
#include <utility>
#include <vector>

namespace vision::task::reach {

struct Pt {
  double x = 0, y = 0;
};
using Poly = std::vector<Pt>;

/// 凸包 (逆时针)
Poly hull(Poly pts);
/// 两个凸多边形有没有重叠
bool overlap(const Poly& a, const Poly& b);
/// 沿各边法向看两个凸多边形最多分开多少 (负的 = 重叠这么深)
double separation(const Poly& a, const Poly& b);

/// 地上的一个东西: 轮廓 (龙门 XY) 从托盘底面到 top
struct Solid {
  Poly poly;
  double top = 0;
  double margin = 0;  ///< 轮廓不可靠要多躲开的 (mm)
};

/// 跟着夹爪走的一块: poly 相对夹爪中点 (龙门 XY, 已经按 roll 转过), z0..z1 相对指尖
struct Part {
  Poly poly;
  double z0 = 0, z1 = 0;
  double side = 0;  ///< 水平方向要留的间隙 (mm)
  double down = 0;  ///< 从高东西上面过时, 底下要留的间隙 (mm)
};

/// 夹爪中点在 c、指尖高 tip 时碰到的第一个东西 (下标); 不碰返回 -1
int hits(const std::vector<Part>& parts, Pt c, double tip, const std::vector<Solid>& solids);
/// 指尖高 tip, 夹爪中点从 a 直线走到 b 碰到的第一个东西; 不碰返回 -1
int sweeps(const std::vector<Part>& parts, Pt a, Pt b, double tip, const std::vector<Solid>& solids);

/// 夹爪中点让某一块和某个东西碰到的那些位置: 几条带子 lo < n . c < hi 的交 (凸多边形)
struct Strip {
  double nx, ny, lo, hi;
};
struct Region {
  std::vector<Strip> strips;
  int solid = 0;
};

/// shift 为零时用夹爪中点查询，否则用指令坐标查询。
std::vector<Region> build_regions(const std::vector<Part>& parts, Pt shift, double tip, const std::vector<Solid>& solids);
int hits_regions(const std::vector<Region>& regs, Pt c);
int sweeps_regions(const std::vector<Region>& regs, Pt a, Pt b);

/// 平移高度上的可达图。坐标是龙门指令坐标; 夹爪中点 = 指令 + shift (roll 偏心)
class Map {
 public:
  Map(std::vector<Region> regions, Pt travel);
  Map(std::vector<Part> parts, Pt shift, double tip, std::vector<Solid> solids, Pt travel);

  /// 从 start 到 goal 的路 (指令坐标, 不含 start, 含 goal), 尽量少拐; 走不到返回空
  std::optional<std::vector<Pt>> path(Pt start, Pt goal);
  /// 只问走不走得到 (比 path 省)
  bool reachable(Pt start, Pt goal);

 private:
  bool free_segment(Pt a, Pt b) const;
  bool blocked_at(Pt c) const;
  void build();
  /// 从 start 出发的树上, 能直接走到 goal 的最近的格子; 没有返回 -1
  int entry(Pt start, Pt goal);

  std::vector<Region> regions_;
  Pt travel_;
  bool built_ = false;
  Pt built_from_;
  int nx_ = 0, ny_ = 0;
  double sx_ = 1, sy_ = 1;
  std::vector<int> parent_;  ///< 从 start 出发的最短路树; -1 = 到不了
};

}  // namespace vision::task::reach
