#pragma once

// motion 模块的基础类型。坐标都是龙门坐标 (下位机标定后的), 和 control 模块一致:
//   X, Y   mm (CoreXY, 两条皮带 A = X+Y, B = X-Y)
//   Z      mm, 向下为正, 0 在最上面。Z 指的是夹爪的参考点 = 合拢时指尖的高度
//   R      roll, 度 (舵机角度 0 ~ 180)。手指合拢方向在龙门坐标里的角度 = R - Effector::roll_offset
// 不依赖 OpenCV / control, 电脑上就能编译测试。

#include <array>
#include <cmath>
#include <vector>

namespace vision::motion {

enum Axis : int { kX = 0, kY = 1, kZ = 2, kR = 3 };
constexpr int kAxes = 4;

struct Vec2 {
  double x = 0, y = 0;
};
inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(double k, Vec2 a) { return {k * a.x, k * a.y}; }
inline double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
inline double norm(Vec2 a) { return std::hypot(a.x, a.y); }

/// 一个位姿 (X, Y, Z, R)。可以按轴下标访问
struct Pose {
  double x = 0, y = 0, z = 0, r = 0;
  double operator[](int i) const { return i == kX ? x : i == kY ? y : i == kZ ? z : r; }
  double& operator[](int i) { return i == kX ? x : i == kY ? y : i == kZ ? z : r; }
  Vec2 xy() const { return {x, y}; }
};

/// 一个轴的运动状态: 位置、速度、加速度 (mm, mm/s, mm/s^2; roll 是度)
struct AxisState {
  double p = 0, v = 0, a = 0;
};

/// 四个轴的运动状态
struct State {
  std::array<AxisState, kAxes> ax{};

  Pose pose() const { return {ax[kX].p, ax[kY].p, ax[kZ].p, ax[kR].p}; }
  /// 停在 pose
  static State rest(const Pose& pose) {
    State s;
    for (int i = 0; i < kAxes; ++i) s.ax[i].p = pose[i];
    return s;
  }
  bool at_rest(double v_tol = 1e-3, double a_tol = 1e-2) const {
    for (const auto& a : ax)
      if (std::abs(a.v) > v_tol || std::abs(a.a) > a_tol) return false;
    return true;
  }
};

/// 运动能力 (约束)。默认值 = 现在的固件 (robot_def.h): XY 150 mm/s 800 mm/s^2, Z 24 mm/s 100 mm/s^2。
/// jerk 固件没有 (梯形速度曲线 = 无穷大 jerk), 这里按 "加速度 40~50 ms 从 0 到最大" 取
struct Limits {
  std::array<double, kAxes> vmax{150, 150, 24, 300};
  std::array<double, kAxes> amax{800, 800, 100, 3000};
  std::array<double, kAxes> jmax{20000, 20000, 2000, 60000};
  /// CoreXY 单条皮带 (|vx + vy|, |vx - vy|) 的上限。速度 = 固件 MOVE 用的 0.95 × 电机最高转速对应的 166.7 mm/s;
  /// 加速度 = 固件 "斜着走时单条皮带最多是 X/Y 的 √2 倍"
  double belt_v = 158, belt_a = 1131, belt_j = 28000;
  /// 行程 (含): 每个轴 [lo, hi]
  Pose lo{0, 0, 0, 0};
  Pose hi{147.5, 150, 26, 180};
};

/// 一条轨迹: 每 dt 一个点 (位置、速度、加速度), 相邻两点之间 jerk 不变 (MPC 的离散化是精确的, 所以中间任意时刻都能精确算出来)。
/// knots[0] 是起点, 最后一个点停在终点
struct Trajectory {
  double dt = 0.025;
  std::vector<State> knots;

  bool empty() const { return knots.empty(); }
  double duration() const { return knots.size() < 2 ? 0 : dt * double(knots.size() - 1); }
  const State& back() const { return knots.back(); }

  /// t 时刻的状态 (t 超出范围时取两头)
  State at(double t) const {
    if (knots.empty()) return {};
    if (t <= 0) return knots.front();
    const double kf = t / dt;
    const auto k = static_cast<std::size_t>(kf);
    if (k + 1 >= knots.size()) return knots.back();
    const double tau = t - double(k) * dt;
    State s;
    for (int i = 0; i < kAxes; ++i) {
      const AxisState& a0 = knots[k].ax[i];
      const double j = (knots[k + 1].ax[i].a - a0.a) / dt;
      s.ax[i].p = a0.p + a0.v * tau + a0.a * tau * tau / 2 + j * tau * tau * tau / 6;
      s.ax[i].v = a0.v + a0.a * tau + j * tau * tau / 2;
      s.ax[i].a = a0.a + j * tau;
    }
    return s;
  }
};

}  // namespace vision::motion
