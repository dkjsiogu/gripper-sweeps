#pragma once

// 避障用的场景模型:
//   HeightField  托盘上每个位置 (1 mm 一格) 最高的东西的顶面在龙门 Z 的多少 (Z 向下为正, 所以数越小越高)
//   Effector     夹爪的形状: 几个部件, 每个部件一个水平轮廓 (随 roll 转) 和最低点在参考点下面多深
//   clearance()  两者一叠: 夹爪参考点沿一条直线走时, 每个位置 Z 最多能下到多少
//
// 参考点 = 合拢时的指尖 (和固件、手眼标定里的 "夹爪 Z" 一致)。部件的 depth 是它最低点相对参考点往下多少 mm:
//   张开的手指  -open_rise (手指是摆着张开的, 张开时指尖比合拢时高)
//   合拢的手指  0
//   夹着的积木  +(指尖到积木底面的距离)  (积木底面比指尖低)
//   夹爪本体    -finger_length (手指根部以上都是本体, 决定最多能下到积木顶面以下多深)

#include <string>
#include <vector>

#include "vision/motion/types.hpp"

namespace vision::motion {

/// 高度场: 龙门 XY 平面上的网格, 每格存这里最高的表面的龙门 Z。网格外面当成无限高 (不能去),
/// 所以网格要比 "参考点能去的范围 + 夹爪最远伸出去的距离" 大
class HeightField {
 public:
  HeightField() = default;
  /// [x0, x1] × [y0, y1] (mm), 每格 res mm, 开始时整个都是平的底面 floor_z
  HeightField(double x0, double y0, double x1, double y1, double res, double floor_z);

  double x0() const { return x0_; }
  double y0() const { return y0_; }
  double res() const { return res_; }
  int nx() const { return nx_; }
  int ny() const { return ny_; }

  /// 第 (i, j) 格 (x = x0 + (i + 0.5) res)。网格外 = 无限高 (返回 -1e9)
  double cell(int i, int j) const {
    if (i < 0 || j < 0 || i >= nx_ || j >= ny_) return -1e9;
    return top_[static_cast<std::size_t>(j) * nx_ + i];
  }
  /// (x, y) 所在那一格
  double at(double x, double y) const;
  int index_x(double x) const;
  int index_y(double y) const;

  /// 底面是一个斜面: z = a + bx·x + by·y (托盘不平时用标定出来的平面)。已经加上去的东西不变
  void set_floor_plane(double a, double bx, double by);
  /// 凸多边形里面的格子: 顶面至少高到 top_z (取更高的那个)。积木、墙、投放口的圈都这样加
  void raise_polygon(const std::vector<Vec2>& poly, double top_z);
  /// 凸多边形里面的格子: 顶面 = 底面 - height (高出底面 height mm)
  void raise_polygon_above_floor(const std::vector<Vec2>& poly, double height);
  /// 底面 (不算加上去的东西) 在 (x, y) 的 Z
  double floor_at(double x, double y) const { return floor_a_ + floor_bx_ * x + floor_by_ * y; }

 private:
  double x0_ = 0, y0_ = 0, res_ = 1;
  int nx_ = 0, ny_ = 0;
  double floor_a_ = 0, floor_bx_ = 0, floor_by_ = 0;
  std::vector<float> top_;
};

/// 夹爪的一个部件
struct Part {
  std::string name;
  std::vector<Vec2> outline;  ///< 凸多边形, 夹爪坐标系 (mm): u = 手指合拢方向, v = 垂直方向, 原点 = 参考点
  double depth = 0;           ///< 最低点在参考点下面多深 (mm, 往下为正)
};

/// 夹爪的尺寸 (mm)。默认值是 11-17 量的旧夹爪, 新夹爪要重新量 (见 docs/v2_design.md 第 6 节)
struct GripperGeometry {
  double open_gap = 52;          ///< 张开时两指内侧的距离
  double closed_gap = 16.6;      ///< 合拢 (空着) 时两指内侧的距离
  double finger_thickness = 8;   ///< 手指沿 u 的厚度
  double finger_width = 15;      ///< 手指沿 v 的宽度
  double finger_length = 30;     ///< 指尖到夹爪本体最低处 (本体比指尖高这么多)
  double open_rise = 17;         ///< 张开时指尖比合拢时高多少 (手指摆着张开)
  double body_radius = 22;       ///< 夹爪本体的水平半径
  double roll_offset = 30;       ///< 合拢方向在龙门坐标里的角度 = R - roll_offset (固件: R=30 沿 X, R=120 沿 Y)
};

/// 夹爪现在的样子 (一组部件)。roll 时整个绕参考点转
struct Effector {
  std::vector<Part> parts;
  double roll_offset = 30;

  /// 张开 (去夹的路上)
  static Effector open(const GripperGeometry& g);
  /// 合拢, 没夹东西
  static Effector closed(const GripperGeometry& g);
  /// 夹着一块积木: 积木沿 u 宽 width、沿 v 长 length, 底面在指尖下面 below mm
  static Effector holding(const GripperGeometry& g, double width, double length, double below);
};

/// 夹爪的 "影子": 相对参考点所在格子的一组格子, 每格记罩在它上面的部件里最低的那个有多深。
/// roll 在 [roll_lo, roll_hi] 里任意转都算进去 (扫过的扇形)
struct Footprint {
  std::vector<int> di, dj;
  std::vector<float> depth;
  std::size_t size() const { return di.size(); }
};

/// margin: 部件轮廓再往外扩多少 (mm)。为了参考点在格子里任意位置都罩得住, 还会再多扩 res·√2
Footprint rasterize(const Effector& effector, double roll_lo, double roll_hi, double res, double margin);

/// 沿一条直线的 "Z 最多能下到多少" 剖面: zmax[i] 对应 s = i * ds (s 从 p0 量起)
struct Profile {
  double ds = 0.5;
  double length = 0;
  std::vector<double> zmax;
  double s(std::size_t i) const { return double(i) * ds; }
};

/// 参考点沿 p0 -> p1 (以及左右偏 band mm 以内) 走的时候, 每一处 Z 最多能多深: 罩住的每一格的顶面 - 部件深度, 取最小, 再减 margin
Profile clearance(const HeightField& field, const Footprint& fp, Vec2 p0, Vec2 p1, double band, double ds,
                  double margin);

}  // namespace vision::motion
