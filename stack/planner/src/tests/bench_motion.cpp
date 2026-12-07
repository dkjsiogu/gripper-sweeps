// 节拍对比: 一个积木一个来回 (投放口 -> 积木 -> 夹 -> 投放口 -> 放), 演示场景同 test_motion。
//   一段一段做: 先抬够、再转、再平移、再下 (同样的速度/加速度/jerk 限幅, 每段 S 曲线), 和现在固件 MOVE 的做法一样
//   轨迹 MPC:   motion::Planner 的最短时间轨迹 (各轴同时动, 避障)
// 夹/放各 0.6 s (GRIPPER_ACTION_MS)。最后再把 Z 的限幅换成假设的更快值看看 Z 是不是瓶颈。

#include <cstdio>
#include <string>
#include <vector>

#include "vision/motion/executor.hpp"
#include "vision/motion/planner.hpp"
#include "vision/motion/scene.hpp"

using namespace vision::motion;

namespace {

constexpr double kFloor = 30, kGrip = 0.6;

std::vector<Vec2> square(double cx, double cy, double w, double h) {
  return {{cx - w / 2, cy - h / 2}, {cx + w / 2, cy - h / 2}, {cx + w / 2, cy + h / 2}, {cx - w / 2, cy + h / 2}};
}

HeightField field(bool with_target, bool neighbor) {
  HeightField f(-60, -60, 220, 220, 1.0, kFloor);
  f.raise_polygon_above_floor(square(127.5, 70, 5, 190), 14);
  if (with_target) f.raise_polygon_above_floor(square(60, 75, 20, 20), 20);
  f.raise_polygon_above_floor(square(40, 30, 20, 20), 20);
  f.raise_polygon_above_floor(square(90, 125, 20, 20), 20);
  if (neighbor) f.raise_polygon_above_floor(square(100, 73, 20, 20), 20);
  return f;
}

struct Seg {
  double seq = 0, mpc = 0, plan_ms = 0;
  TrackStats track;
  bool ok = false;
};

Seg run(const Planner& planner, const State& from, const Pose& to, const HeightField& f, const Effector& e) {
  Seg s;
  const Plan p = planner.plan(from, to, f, e);
  s.ok = p.ok;
  if (!p.ok) {
    std::printf("  规划失败: %s\n", p.error.c_str());
    return s;
  }
  s.seq = p.nominal_time;
  s.mpc = p.traj.duration();
  s.plan_ms = p.plan_ms;
  s.track = simulate_tracking(p.traj);
  return s;
}

void table(const char* title, const Limits& lim) {
  std::printf("\n== %s (Z %.0f mm/s, %.0f mm/s²) ==\n", title, lim.vmax[kZ], lim.amax[kZ]);
  const Planner planner(lim, {});
  GripperGeometry g;
  const Pose drop{147.5, 70.2, 0, 120};
  const Pose grasp{60, 75, kFloor - 8, 120};
  const Pose grasp_rot{60, 75, kFloor - 8, 60};  // 积木转了: roll 要转 60°
  std::printf("  %-34s %9s %9s %8s %9s %18s\n", "段", "一段一段", "MPC", "快", "规划", "跟踪误差 XY/Z (mm)");
  auto row = [&](const char* name, const Seg& s) {
    if (!s.ok) return;
    std::printf("  %-34s %8.2fs %8.2fs %7.0f%% %7.1fms %10.2f / %.2f\n", name, s.seq, s.mpc, 100 * (1 - s.mpc / s.seq),
                s.plan_ms, std::max(s.track.max_err[kX], s.track.max_err[kY]), s.track.max_err[kZ]);
  };
  for (bool neighbor : {false, true})
    for (bool rot : {false, true}) {
      const Pose gp = rot ? grasp_rot : grasp;
      const Seg a = run(planner, State::rest(drop), gp, field(true, neighbor), Effector::open(g));
      const Seg b = run(planner, State::rest(gp), drop, field(false, neighbor), Effector::holding(g, 20, 20, 8));
      const std::string tag = std::string(neighbor ? "路上有积木" : "路上只有墙") + (rot ? ", 转 60°" : "");
      row(("去夹 (" + tag + ")").c_str(), a);
      row(("送回 (" + tag + ")").c_str(), b);
      if (a.ok && b.ok)
        std::printf("  %-34s %8.2fs %8.2fs %7.0f%%\n", ("一个来回 (含夹/放 2×0.6 s)"), a.seq + b.seq + 2 * kGrip,
                    a.mpc + b.mpc + 2 * kGrip, 100 * (1 - (a.mpc + b.mpc + 2 * kGrip) / (a.seq + b.seq + 2 * kGrip)));
    }
}

}  // namespace

int main() {
  Limits lim;
  lim.hi = {147.5, 150, kFloor, 180};
  table("现在的限幅", lim);
  Limits fast = lim;
  fast.vmax[kZ] = 100, fast.amax[kZ] = 800, fast.jmax[kZ] = 20000;  // 假设: 齿条 + M2006 能跑到的 [待测]
  table("假设 Z 换快 (齿条, 待测)", fast);
  std::printf("\n(旧系统还多一趟 \"去看\": 每块 +1.4 s 走过去 + 0.3 s 等稳/识别; 新框架连续识别, 没有这一趟)\n");
  return 0;
}
