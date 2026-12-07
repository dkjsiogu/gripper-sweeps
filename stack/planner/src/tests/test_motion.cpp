// 轨迹 MPC (motion 模块) 的测试: 不要硬件, 电脑上就能跑。
//   - S 曲线时间公式
//   - 高度场 / 夹爪形状 / 剖面
//   - 最短时间规划: 速度/加速度/jerk/皮带不超限 (按 1 ms 细采样连续轨迹检查), 不碰东西 (直接拿高度场查, 不经过走廊),
//     起点终点对、比 "一段一段做完" 快, 夹着积木越墙时边抬边走
//   - 正在动的时候换目标 (滚动优化的起点不是静止的)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "vision/motion/executor.hpp"
#include "vision/motion/planner.hpp"
#include "vision/motion/scene.hpp"

namespace {

using namespace vision::motion;

int g_failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "通过" : "失败", what.c_str());
  if (!ok) ++g_failures;
}

std::string fmt(double v, int prec = 2) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.*f", prec, v);
  return buf;
}

std::vector<Vec2> square(double cx, double cy, double w, double h) {
  return {{cx - w / 2, cy - h / 2}, {cx + w / 2, cy - h / 2}, {cx + w / 2, cy + h / 2}, {cx - w / 2, cy + h / 2}};
}

/// 演示场景 (旧托盘的布局, Z 按 "指尖碰底面在 Z=30" 算): 托盘墙在 X=125~130 (投放口那一侧), 投放口 (147.5, 70.2)
constexpr double kFloor = 30;
HeightField demo_field(bool with_target, bool neighbor_on_path) {
  HeightField f(-60, -60, 220, 220, 1.0, kFloor);
  f.raise_polygon_above_floor(square(127.5, 70, 5, 190), 14);  // 墙
  if (with_target) f.raise_polygon_above_floor(square(60, 75, 20, 20), 20);  // 要夹的那块
  f.raise_polygon_above_floor(square(40, 30, 20, 20), 20);
  f.raise_polygon_above_floor(square(90, 125, 20, 20), 20);
  if (neighbor_on_path) f.raise_polygon_above_floor(square(100, 73, 20, 20), 20);
  return f;
}

Limits demo_limits() {
  Limits l;
  l.hi = {147.5, 150, kFloor, 180};
  return l;
}

struct Check {
  double max_v[kAxes] = {}, max_a[kAxes] = {}, max_belt_v = 0, max_belt_a = 0;
  double worst_clearance = 1e9;  // 参考点离 "最多能到的深度" 还剩多少 (负 = 碰了)
  double worst_at = 0;
};

/// 按 1 ms 采样检查连续轨迹: 限幅, 和高度场的间隙 (不加余量, 只算夹爪轮廓本身)
Check check(const Trajectory& tr, const HeightField& f, const Effector& e) {
  Check c;
  for (double t = 0; t <= tr.duration() + 1e-9; t += 0.001) {
    const State s = tr.at(t);
    for (int i = 0; i < kAxes; ++i) {
      c.max_v[i] = std::max(c.max_v[i], std::abs(s.ax[i].v));
      c.max_a[i] = std::max(c.max_a[i], std::abs(s.ax[i].a));
    }
    c.max_belt_v = std::max({c.max_belt_v, std::abs(s.ax[kX].v + s.ax[kY].v), std::abs(s.ax[kX].v - s.ax[kY].v)});
    c.max_belt_a = std::max({c.max_belt_a, std::abs(s.ax[kX].a + s.ax[kY].a), std::abs(s.ax[kX].a - s.ax[kY].a)});
    const Footprint fp = rasterize(e, s.ax[kR].p, s.ax[kR].p, f.res(), 0.0);
    const Profile p = clearance(f, fp, {s.ax[kX].p, s.ax[kY].p}, {s.ax[kX].p, s.ax[kY].p}, 0, 1, 0);
    const double room = p.zmax[0] - s.ax[kZ].p;
    if (room < c.worst_clearance) c.worst_clearance = room, c.worst_at = t;
  }
  return c;
}

void print_plan(const Plan& p) {
  std::printf("    %s: %d 步 = %s s (保守分配 %d 步), 盒子 %zu 个, 改分配 %d 轮, 解 %d 次 (内点法共 %d 次迭代), 用时 %s ms (走廊 %s)\n",
              p.ok ? "成功" : p.error.c_str(), p.steps, fmt(p.traj.duration()).c_str(), p.nominal_steps,
              p.corridor.boxes.size(), p.iterations, p.qp_solves, p.ipm_iterations, fmt(p.plan_ms, 1).c_str(), fmt(p.corridor_ms, 1).c_str());
  for (std::size_t b = 0; b < p.corridor.boxes.size(); ++b) {
    const Box& x = p.corridor.boxes[b];
    std::printf("      盒子 %zu: s %6.1f ~ %6.1f  Z <= %6.2f  %s\n", b, x.s_lo, x.s_hi, x.z_hi,
                x.roll_fixed ? ("roll 固定 " + fmt(x.roll, 0)).c_str() : "roll 随便转");
  }
  std::string tr;
  for (int k : p.transitions) tr += " " + std::to_string(k);
  std::printf("      换盒子的步:%s\n", tr.c_str());
}

void test_scurve() {
  std::printf("S 曲线最短时间\n");
  // 加速度、速度都到上限: d/v + v/a + a/j
  expect(std::abs(scurve_time(100, 100, 1000, 20000) - (1.0 + 0.1 + 0.05)) < 1e-9, "长距离 = d/v + v/a + a/j");
  // 很短: 只有 jerk 段, T = 4 (d/(2j))^(1/3)
  const double d = 0.001, j = 20000;
  expect(std::abs(scurve_time(d, 100, 1000, j) - 4 * std::cbrt(d / (2 * j))) < 1e-9, "很短 = 4·(d/2j)^(1/3)");
  // 连续: 在两种情况的边界上两边一样
  const double v = 100, a = 1000;
  const double d_full = v * (v / a + a / j);
  expect(std::abs(scurve_time(d_full * (1 - 1e-9), v, a, j) - scurve_time(d_full * (1 + 1e-9), v, a, j)) < 1e-6,
         "刚好加到最高速的距离两边连续");
}

void test_scene() {
  std::printf("高度场 / 夹爪 / 剖面\n");
  HeightField f(-50, -50, 150, 150, 1.0, 30);  // 比路径大一圈: 场外算 "挡住"
  f.raise_polygon_above_floor(square(50, 50, 20, 20), 20);
  expect(std::abs(f.at(50, 50) - 10) < 1e-6 && std::abs(f.at(10, 10) - 30) < 1e-6, "积木顶面 Z=10, 底面 Z=30");
  GripperGeometry g;
  g.roll_offset = 30;
  // 合拢的空夹爪 (手指在 ±8.3 ~ 16.3 mm), roll=30 -> 沿 X 合拢; 正对积木中心, 手指压在积木顶上: 最多到 10
  const Effector closed = Effector::closed(g);
  Footprint fp = rasterize(closed, 30, 30, 1.0, 0);
  Profile p = clearance(f, fp, {50, 50}, {50, 50}, 0, 1, 0);
  expect(std::abs(p.zmax[0] - 10) < 1e-6, "合拢的手指在积木正上方: Z 最多到积木顶面 (" + fmt(p.zmax[0]) + ")");
  // 张开 (内侧 ±26): 手指落在积木两边的底面上, 指尖比参考点高 17 -> Z 最多 30 + 17 = 47; 本体 (高 30) 压积木顶 -> 10 + 30 = 40
  const Effector open = Effector::open(g);
  fp = rasterize(open, 30, 30, 1.0, 0);
  p = clearance(f, fp, {50, 50}, {50, 50}, 0, 1, 0);
  expect(std::abs(p.zmax[0] - 40) < 1e-6, "张开跨在积木上: 夹爪本体决定最深 40 (" + fmt(p.zmax[0]) + ")");
  // 沿 X 走过积木: 剖面在积木那里变浅
  fp = rasterize(closed, 30, 30, 1.0, 0);
  p = clearance(f, fp, {0, 50}, {100, 50}, 0, 0.5, 0);
  expect(p.zmax.front() > 29 && *std::min_element(p.zmax.begin(), p.zmax.end()) < 10.5, "剖面: 积木上方变浅");
}

void test_plans() {
  std::printf("最短时间规划 (演示场景)\n");
  const Limits lim = demo_limits();
  PlannerOptions opt;
  const Planner planner(lim, opt);
  GripperGeometry g;
  const Pose drop{147.5, 70.2, 0, 120};
  const Pose grasp{60, 75, kFloor - 8, 120};  // 指尖离底面 8 mm

  {
    std::printf("  去夹 (张开, 投放口 -> 积木)\n");
    const HeightField f = demo_field(true, false);
    const Effector e = Effector::open(g);
    const Plan p = planner.plan(State::rest(drop), grasp, f, e);
    print_plan(p);
    expect(p.ok, "规划成功");
    if (p.ok) {
      const Check c = check(p.traj, f, e);
      expect(c.worst_clearance > -1e-6, "不碰东西 (最小间隙 " + fmt(c.worst_clearance) + " mm, t=" + fmt(c.worst_at) + ")");
      expect(c.max_v[kZ] <= lim.vmax[kZ] * 1.001 && c.max_a[kZ] <= lim.amax[kZ] * 1.001,
             "Z 速度 " + fmt(c.max_v[kZ]) + " 加速度 " + fmt(c.max_a[kZ]) + " 不超限");
      expect(c.max_belt_v <= lim.belt_v * 1.001 && c.max_belt_a <= lim.belt_a * 1.001,
             "皮带速度 " + fmt(c.max_belt_v) + " 加速度 " + fmt(c.max_belt_a) + " 不超限");
      const State end = p.traj.back();
      expect(std::abs(end.ax[kX].p - grasp.x) < 1e-6 && std::abs(end.ax[kZ].p - grasp.z) < 1e-6 && end.at_rest(),
             "停在夹取位置");
    }
  }
  for (bool neighbor : {false, true}) {
    std::printf("  夹着积木去投放口 (%s)\n", neighbor ? "路上有一块 20 mm 高的积木" : "路上只有托盘墙");
    const HeightField f = demo_field(false, neighbor);
    const Effector e = Effector::holding(g, 20, 20, 8);
    const Plan p = planner.plan(State::rest(grasp), drop, f, e);
    print_plan(p);
    expect(p.ok, "规划成功");
    if (!p.ok) continue;
    const Check c = check(p.traj, f, e);
    expect(c.worst_clearance > -1e-6, "不碰东西 (最小间隙 " + fmt(c.worst_clearance) + " mm, t=" + fmt(c.worst_at) + ")");
    expect(c.max_v[kZ] <= lim.vmax[kZ] * 1.001 && c.max_belt_v <= lim.belt_v * 1.001, "不超速");
    // 边抬边走: 抬到墙的高度之前 XY 已经开始走了
    double t_xy = -1, t_z_done = -1;
    for (double t = 0; t <= p.traj.duration(); t += 0.005) {
      const State s = p.traj.at(t);
      if (t_xy < 0 && std::hypot(s.ax[kX].p - grasp.x, s.ax[kY].p - grasp.y) > 1.0) t_xy = t;
      if (t_z_done < 0 && s.ax[kZ].p <= (neighbor ? 0.5 : 6.0)) t_z_done = t;
    }
    expect(t_xy >= 0 && t_xy < t_z_done, "XY 在 Z 抬够之前就开始走 (XY 开始 " + fmt(t_xy) + " s, Z 抬够 " +
                                             fmt(t_z_done) + " s)");
    expect(p.steps < p.nominal_steps, "比一段一段做完快 (" + std::to_string(p.steps) + " < " +
                                          std::to_string(p.nominal_steps) + " 步)");
  }
}

void test_retarget() {
  std::printf("走到一半换目标\n");
  const Limits lim = demo_limits();
  const Planner planner(lim, {});
  GripperGeometry g;
  const HeightField f = demo_field(true, false);
  const Effector e = Effector::open(g);
  const Pose drop{147.5, 70.2, 0, 120};
  const Plan p1 = planner.plan(State::rest(drop), {60, 75, 22, 120}, f, e);
  expect(p1.ok, "第一段规划成功");
  if (!p1.ok) return;
  const State mid = p1.traj.at(0.4);
  const Pose goal2{62, 71, 22, 100};  // 腕部相机看到积木其实在旁边 2~4 mm、转了 20°
  const Plan p2 = planner.plan(mid, goal2, f, e);
  print_plan(p2);
  expect(p2.ok, "从正在动的状态 (" + fmt(std::hypot(mid.ax[kX].v, mid.ax[kY].v), 0) + " mm/s) 重新规划成功");
  if (!p2.ok) return;
  const State s0 = p2.traj.knots.front();
  expect(std::abs(s0.ax[kX].v - mid.ax[kX].v) < 1e-9 && std::abs(s0.ax[kZ].a - mid.ax[kZ].a) < 1e-9,
         "新轨迹从当前的速度、加速度接着走 (不跳)");
  const Check c = check(p2.traj, f, e);
  expect(c.worst_clearance > -1e-6, "不碰东西 (最小间隙 " + fmt(c.worst_clearance) + ")");
  expect(c.max_belt_v <= lim.belt_v * 1.001 && c.max_v[kR] <= lim.vmax[kR] * 1.001, "不超速");
  const double total = 0.4 + p2.traj.duration();
  expect(total < p1.traj.duration() + 0.3,
         "换目标几乎不多花时间 (" + fmt(total) + " s vs 原来 " + fmt(p1.traj.duration()) + " s)");

  // 腕部相机随时可能给修正: 沿第一段每 50 ms 换一次目标 (Executor, 上位机每 10 ms 一个周期) 都要接得上、不碰、停在新目标。
  // 离新目标太近刹不住的时候 Executor 会沿原来的轨迹多走几个点再接 (规划器的走廊是 "当前点 -> 目标" 一条线段, 冲过头规划不出来)。
  // 两个场景: 上面的演示场景, 和现在的托盘 (底在 Z=26, 积木 14 mm、墙 10 mm 高; 固件仿真的 export_trj 用的就是它)
  auto sweep = [&](const char* name, const Limits& l, const HeightField& field, const Pose& start, const Pose& goal,
                   const Pose& goal_b) {
    const Planner pl(l, {});
    Executor probe(pl);
    if (!probe.begin(0, State::rest(start), goal, field, e, Flank::Down)) {
      expect(false, std::string(name) + ": 第一段规划失败 " + probe.last_plan().error);
      return;
    }
    const double dur = probe.end_time();
    int tries = 0, fails = 0, delayed = 0, max_delay = 0;
    double worst_ms = 0, worst_extra = 0;
    std::string first;
    for (double at = 0.05; at < dur - 0.3; at += 0.05) {
      ++tries;
      Executor ex(pl);
      ex.begin(0, State::rest(start), goal, field, e, Flank::Down);
      std::vector<State> sent;
      bool ok = true, done = false;
      for (double t = 0; t < 10 && !ex.finished(); t += 0.01) {
        if (!done && t >= at - 1e-9) {
          done = true;
          ok = ex.retarget(goal_b, field, e);
          worst_ms = std::max(worst_ms, ex.last_plan().plan_ms);
          if (!ok) break;
          if (ex.splice_delay() > 0) ++delayed;
          max_delay = std::max(max_delay, ex.splice_delay());
        }
        for (const Knot& k : ex.poll(t)) sent.push_back(k.state);
      }
      std::string why = ok ? "" : ex.last_plan().error;
      if (ok) {
        const Trajectory ref{pl.options().dt, sent};
        const State end = ref.back();
        if (check(ref, field, e).worst_clearance < -1e-6) ok = false, why = "碰了";
        else if (std::abs(end.ax[kX].p - goal_b.x) > 1e-6 || std::abs(end.ax[kY].p - goal_b.y) > 1e-6 ||
                 std::abs(end.ax[kR].p - goal_b.r) > 1e-6 || !end.at_rest())
          ok = false, why = "没停在新目标";
        worst_extra = std::max(worst_extra, ref.duration() - dur);
      }
      if (!ok && fails++ == 0) first = ", 第一次失败在 " + fmt(at) + " s: " + why;
    }
    expect(fails == 0, std::string(name) + ": 沿途每 50 ms 换目标都接得上、不碰、停在新目标 (" + std::to_string(tries - fails) +
                           "/" + std::to_string(tries) + ", 规划最慢 " + fmt(worst_ms, 1) + " ms; " +
                           std::to_string(delayed) + " 次要沿原轨迹多走 (最多 " + std::to_string(max_delay) +
                           " 个点), 比原来最多多花 " + fmt(worst_extra) + " s)" + first);
  };
  sweep("演示场景", lim, f, drop, {60, 75, 22, 120}, goal2);
  Limits l26 = lim;
  l26.hi.z = 26;
  HeightField f26(-60, -60, 220, 220, 1.0, 26);
  f26.raise_polygon_above_floor(square(127.5, 70, 5, 190), 10);
  f26.raise_polygon_above_floor(square(60, 75, 20, 20), 14);
  f26.raise_polygon_above_floor(square(40, 30, 20, 20), 14);
  f26.raise_polygon_above_floor(square(90, 125, 20, 20), 14);
  sweep("现在的托盘", l26, f26, drop, {60, 75, 18, 120}, {62, 71, 18, 100});
}


void test_executor() {
  std::printf("滚动执行: 每 50 ms 发点, 走到 0.4 s 时腕部相机修正目标, 单片机跟踪仿真\n");
  const Limits lim = demo_limits();
  const Planner planner(lim, {});
  GripperGeometry g;
  const HeightField f = demo_field(true, false);
  const Effector e = Effector::open(g);
  const Pose drop{147.5, 70.2, 0, 120};
  const Pose goal2{62, 71, 22, 100};
  Executor ex(planner, 0.1);
  expect(ex.begin(0, State::rest(drop), {60, 75, 22, 120}, f, e), "开始");
  std::vector<Knot> sent;
  bool retargeted = false;
  double t = 0;
  for (; t < 5 && (sent.empty() || sent.back().t < ex.end_time() - 1e-9); t += 0.05) {
    if (!retargeted && t >= 0.4) {
      retargeted = ex.retarget(goal2, f, e);
      expect(retargeted, "换目标成功 (规划 " + fmt(ex.last_plan().plan_ms, 1) + " ms)");
    }
    for (const Knot& k : ex.poll(t)) sent.push_back(k);
  }
  bool contiguous = true;
  for (std::size_t i = 0; i < sent.size(); ++i) contiguous = contiguous && sent[i].index == static_cast<int>(i);
  expect(contiguous && !sent.empty(), "轨迹点序号连续 (" + std::to_string(sent.size()) + " 个)");
  // 发出去的点拼起来就是参考轨迹: 不超限、不碰、停在新目标
  Trajectory ref{0.025, {}};
  for (const Knot& k : sent) ref.knots.push_back(k.state);
  const Check c = check(ref, f, e);
  expect(c.worst_clearance > -1e-6 && c.max_belt_v <= lim.belt_v * 1.001 && c.max_belt_a <= lim.belt_a * 1.001 &&
             c.max_v[kZ] <= lim.vmax[kZ] * 1.001 && c.max_a[kZ] <= lim.amax[kZ] * 1.001,
         "拼接后的轨迹不超限、不碰 (间隙 " + fmt(c.worst_clearance) + " mm)");
  const State end = ref.back();
  expect(std::abs(end.ax[kX].p - goal2.x) < 1e-6 && std::abs(end.ax[kR].p - goal2.r) < 1e-6 && end.at_rest(),
         "停在新目标, 总共 " + fmt(ref.duration()) + " s");
  const TrackStats ts = simulate_tracking(ref);
  std::printf("    跟踪误差 (仿真, 电机滞后/间隙是估计值): X %.2f  Y %.2f  Z %.2f mm  roll %.2f°; 停下 0.2 s 后 X %.3f Y %.3f Z %.3f\n",
              ts.max_err[kX], ts.max_err[kY], ts.max_err[kZ], ts.max_err[kR], ts.final_err[kX], ts.final_err[kY],
              ts.final_err[kZ]);
  expect(ts.max_err[kX] < 3 && ts.max_err[kY] < 3 && ts.max_err[kZ] < 1.5, "跟踪误差在固件的跟随误差限以内 (XY 3, Z 1.5 mm)");
}

/// 规划不挡着发点: 在副本上 retarget (从后面第 earliest 个点接), 再 adopt 换进来; 规划太慢 (接的点已经发了) 就不换
void test_adopt() {
  std::printf("在副本上换目标 (Executor::adopt)\n");
  const Planner planner(demo_limits(), {});
  GripperGeometry g;
  const HeightField f = demo_field(true, false);
  const Effector e = Effector::open(g);
  const Pose drop{147.5, 70.2, 0, 120};
  const Pose goal2{62, 71, 22, 100};
  Executor ex(planner, 0.25);
  ex.begin(0, State::rest(drop), {60, 75, 22, 120}, f, e, Flank::Down);
  ex.poll(0.6);  // 发到 0.85 s 的点
  const int sent = ex.sent();
  Executor copy = ex;
  expect(copy.retarget(goal2, f, e, sent + 5), "副本上从第 " + std::to_string(sent + 5) + " 个点 (5 个点以后) 接新目标");
  const std::vector<State> before = ex.reference().knots;
  ex.poll(0.65);  // 规划的时候又发了 2 个点 (没到接的点)
  expect(ex.adopt(copy), "接的点还没发: 换进来");
  const std::vector<State>& after = ex.reference().knots;
  bool same = true;
  for (int i = 0; i <= sent + 5; ++i) same = same && after[i].ax[kX].p == before[i].ax[kX].p;
  expect(same && std::abs(after.back().ax[kX].p - goal2.x) < 1e-6 && after.back().ax[kR].p == goal2.r,
         "接的点之前不变, 停在新目标");
  expect(!ex.adopt(copy), "同一个结果再换一次: 不行 (这边已经换过了)");
  Executor slow = ex;
  slow.retarget({60, 75, 22, 120}, f, e, ex.sent() + 1);
  ex.poll(0.8);  // 规划太慢: 接的点已经发了
  expect(!ex.adopt(slow), "接的点已经发出去了: 不换, 照旧走");
}

}  // namespace

int main() {
  test_scurve();
  test_scene();
  test_plans();
  test_retarget();
  test_executor();
  test_adopt();
  std::printf(g_failures ? "\n有 %d 项失败\n" : "\n全部通过\n", g_failures);
  return g_failures ? 1 : 0;
}
