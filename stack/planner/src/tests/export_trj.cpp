// 把几段典型移动按上位机真正会发的样子 (Executor + format_trj, 每 10 ms 一个周期) 写成文件, 给固件的仿真 (control/gcc/simtest/sim.c) 用。
// 不是测试, 是工具:  export_trj <输出目录>
// 每个文件: 第一行 "# start x y z r flank" (flank: D/U/?), 之后每行 "<发送时刻 ms> TRJ k x y z r vx vy vz vr f"。
// 场景的布局和 test_motion 的演示场景一样, 只是托盘底在 Z=26 (现在固件的 Z 行程 0 ~ 26), 所以积木 14 mm、墙 10 mm 高。

#include <cstdio>
#include <string>
#include <vector>

#include "vision/motion/executor.hpp"
#include "vision/motion/planner.hpp"
#include "vision/motion/scene.hpp"

using namespace vision::motion;

namespace {

constexpr double kFloor = 26;

std::vector<Vec2> square(double cx, double cy, double w, double h) {
  return {{cx - w / 2, cy - h / 2}, {cx + w / 2, cy - h / 2}, {cx + w / 2, cy + h / 2}, {cx - w / 2, cy + h / 2}};
}

HeightField field(bool with_target, bool neighbor) {
  HeightField f(-60, -60, 220, 220, 1.0, kFloor);
  f.raise_polygon_above_floor(square(127.5, 70, 5, 190), 10);
  if (with_target) f.raise_polygon_above_floor(square(60, 75, 20, 20), 14);
  f.raise_polygon_above_floor(square(40, 30, 20, 20), 14);
  f.raise_polygon_above_floor(square(90, 125, 20, 20), 14);
  if (neighbor) f.raise_polygon_above_floor(square(100, 73, 20, 20), 14);
  return f;
}

struct Retarget {
  double at = -1;
  Pose goal;
};

bool export_one(const std::string& dir, const char* name, const Planner& planner, const Pose& start, Flank flank,
                const Pose& goal, const HeightField& f, const Effector& e, Retarget re = {}) {
  Executor ex(planner);
  if (!ex.begin(0, State::rest(start), goal, f, e, flank)) {
    std::printf("%-14s 规划失败: %s\n", name, ex.last_plan().error.c_str());
    return false;
  }
  const std::string path = dir + "/" + name + ".trj";
  FILE* out = std::fopen(path.c_str(), "w");
  if (!out) return false;
  const char fc = flank == Flank::Down ? 'D' : flank == Flank::Up ? 'U' : '?';
  std::fprintf(out, "# start %.2f %.2f %.2f %.2f %c\n", start.x, start.y, start.z, start.r, fc);
  int lines = 0, changes = 0, last_down = -1;
  for (double t = 0; !ex.finished() && t < 20; t += 0.01) {
    if (re.at >= 0 && t >= re.at - 1e-9) {
      if (!ex.retarget(re.goal, f, e)) std::printf("%-14s 换目标失败: %s\n", name, ex.last_plan().error.c_str());
      re.at = -1;
    }
    for (const Knot& k : ex.poll(t)) {
      std::fprintf(out, "%d %s\n", int(t * 1000 + 0.5), format_trj(k).c_str());
      const int down = (k.flags & kTrjDown) ? 1 : 0;
      if (last_down >= 0 && down != last_down) ++changes;
      last_down = down;
      ++lines;
    }
  }
  std::fclose(out);
  std::printf("%-14s %3d 个点 %.2f s, 开头换面等 %d 个点, 齿面标志变了 %d 次, 走完贴%s面 -> %s\n", name, lines,
              ex.reference().duration(), ex.dwell_steps(), changes, ex.final_flank() == Flank::Down ? "下" : "上",
              path.c_str());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : ".";
  Limits lim;
  lim.hi = {147.5, 150, kFloor, 180};
  const Planner planner(lim, {});
  GripperGeometry g;
  const Pose drop{147.5, 70.2, 0, 120};
  const Pose grasp{60, 75, kFloor - 8, 120};
  const Pose grasp_rot{60, 75, kFloor - 8, 60};
  const Effector open = Effector::open(g), held = Effector::holding(g, 20, 20, 8);
  bool ok = true;
  // 投放口 -> 去夹 (Z 从顶上往下, 一开始贴哪面不知道)
  ok &= export_one(dir, "approach", planner, drop, Flank::Unknown, grasp, field(true, false), open);
  // 夹着积木 (roll 60) -> 越过旁边的积木和墙 -> 投放口 (roll 120)。刚夹完贴着下面那面: 开头原地等换面
  ok &= export_one(dir, "lift", planner, grasp_rot, Flank::Down, drop, field(false, true), held);
  // 同上, 但夹爪合拢的时候已经换好面了
  ok &= export_one(dir, "lift_pretaken", planner, grasp_rot, Flank::Up, drop, field(false, true), held);
  // 去夹, 走到 0.9 s 时 (开头换面等完了, 正在走) 腕部相机修正目标
  ok &= export_one(dir, "retarget", planner, drop, Flank::Unknown, grasp, field(true, false), open,
                   {0.9, {62, 71, kFloor - 8, 100}});
  // 夹着积木在托盘里越过另一块 (抬、走、下): Z 往上 -> 停一下 -> 往下, 中间换面的时间短
  ok &= export_one(dir, "hop", planner, {25, 75, kFloor - 8, 120}, Flank::Up, {95, 75, kFloor - 8, 120},
                   field(true, false), held);
  return ok ? 0 : 1;
}
