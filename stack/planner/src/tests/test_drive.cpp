// 执行层测试: MotionDriver (motion 规划 -> Gantry 的 TRJ 轨迹流) 在模拟下位机上走一个来回 (去夹 -> 夹 -> 抬到投放口 -> 放),
// Z 齿条贴哪面的记忆 (原地预先换面、中间被 MOVE 动过就不知道), 走着换目标, 取消, 卡住, 上位机程序退出。
// 模拟下位机按真实时间、真机的限幅走 (XY 150 mm/s, Z 24 mm/s), 跟踪用固件的方法 (Hermite + 前馈 + KP × 误差), 没有齿条间隙。
// 不需要硬件。

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#include "vision/control/gantry.hpp"
#include "vision/control/sim.hpp"
#include "vision/drive/motion_driver.hpp"
#include "vision/motion/planner.hpp"

namespace {

using namespace vision;
using Clock = std::chrono::steady_clock;
using Reason = control::GantryError::Reason;
using motion::Effector;
using motion::Flank;
using motion::HeightField;
using motion::Pose;
using motion::Vec2;

int g_failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "通过" : "失败", what.c_str());
  if (!ok) ++g_failures;
}

template <typename Fn>
std::optional<Reason> failure(Fn&& fn) {
  try {
    fn();
  } catch (const control::GantryError& e) {
    std::printf("    (%s: %s)\n", control::to_string(e.reason()), e.what());
    return e.reason();
  }
  return std::nullopt;
}

std::string fmt(double v, int prec = 2) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.*f", prec, v);
  return buf;
}

double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::vector<Vec2> square(double cx, double cy, double w, double h) {
  return {{cx - w / 2, cy - h / 2}, {cx + w / 2, cy - h / 2}, {cx + w / 2, cy + h / 2}, {cx - w / 2, cy + h / 2}};
}

/// 现在的托盘 (和 test_motion / export_trj 一样): 底在 Z=26, 墙 10 mm, 积木 14 mm (顶在 Z=12)
HeightField tray(bool with_target) {
  HeightField f(-60, -60, 220, 220, 1.0, 26);
  f.raise_polygon_above_floor(square(127.5, 70, 5, 190), 10);
  if (with_target) f.raise_polygon_above_floor(square(60, 75, 20, 20), 14);
  f.raise_polygon_above_floor(square(40, 30, 20, 20), 14);
  f.raise_polygon_above_floor(square(90, 125, 20, 20), 14);
  return f;
}

double dist(const control::Position& a, const Pose& b) { return std::sqrt(std::pow(a.x - b.x, 2) + std::pow(a.y - b.y, 2) + std::pow(a.z - b.z, 2)); }

/// 停的位置离参考轨迹 (发出去的点) 最近有多远
double off_path(const control::Position& p, const motion::Trajectory& ref) {
  double best = 1e9;
  for (double t = 0; t <= ref.duration() + 1e-9; t += 0.001) best = std::min(best, dist(p, ref.at(t).pose()));
  return best;
}

/// 模拟下位机 (真机的限幅和行程) + 标定好的 Gantry + 规划器 + 执行层
struct Rig {
  std::unique_ptr<control::SimGantry> sim;
  std::unique_ptr<control::Gantry> gantry;
  motion::Planner planner;
  std::unique_ptr<drive::MotionDriver> driver;

  explicit Rig(drive::DriverOptions o = {}) : planner(motion::Limits{}, motion::PlannerOptions{}) {
    control::SimConfig sc;
    sc.travel = {147.5, 150, 26};  // 固件现在的行程 (Z 11-22 改成 26)
    sc.time_scale = 50;            // 上线、标定、夹爪、roll 快 50 倍; 三轴按真实时间
    sc.online_s = 10;
    sc.calib_s = 40;
    auto setup = control::make_sim_gantry(sc);
    sim = std::move(setup.sim);
    control::GantryOptions go;
    go.travel = sc.travel;
    go.reply_timeout_ms = 200;
    go.move_timeout_s = 8;
    gantry = std::make_unique<control::Gantry>(std::move(setup.link), go);
    gantry->ready();
    driver = std::make_unique<drive::MotionDriver>(*gantry, planner, o);
  }
};

const Pose kDrop{147.5, 70.2, 0, 120};  // 投放口上方
const Pose kTarget{60, 75, 18, 120};    // 积木 (60, 75), 张开的手指下到 Z=18

void test_cycle() {
  std::printf("1. 一个来回: 去夹 -> 夹 (同时换齿面) -> 抬到投放口 -> 放 (同时换齿面) -> 去夹下一块\n");
  Rig rig;
  control::Gantry& g = *rig.gantry;
  drive::MotionDriver& d = *rig.driver;
  motion::GripperGeometry geo;
  const HeightField with = tray(true), without = tray(false);
  g.move_to({kDrop.x, kDrop.y, kDrop.z});
  g.roll(kDrop.r);

  auto t0 = Clock::now();
  const bool started = d.start(kTarget, with, Effector::open(geo));
  expect(started, "去夹: 规划成功 (" + fmt(d.stats().plan_ms, 1) + " ms)");
  const double planned = d.reference().duration();
  d.wait();
  double took = seconds_since(t0);
  drive::DriverStats st = d.stats();
  const control::Position at = rig.sim->position();
  expect(dist(at, kTarget) < 0.06 && std::abs(g.status().roll - kTarget.r) < 0.01,
         "到了 (" + fmt(at.x) + ", " + fmt(at.y) + ", " + fmt(at.z) + "), " + fmt(took) + " s (参考 " + fmt(planned) +
             " s, 开头原地换面 " + std::to_string(st.dwell) + " 个点)");
  expect(st.dwell == 26 && st.points == static_cast<int>(d.reference().knots.size()),
         "一开始不知道贴哪面: 原地等 26 个点 (0.65 s) 换面; 点全发了 (" + std::to_string(st.points) + " 个)");
  expect(st.min_queued >= 8 && st.max_gap < 0.04,
         "单片机缓存里一直有 " + std::to_string(st.min_queued) + " 个点以上, 发点最长隔 " + fmt(st.max_gap * 1000, 1) +
             " ms (超过 50 ms 单片机就减速)");
  expect(took < planned + 0.15, "比参考轨迹多花 " + fmt((took - planned) * 1000, 0) + " ms");
  expect(d.flank() == Flank::Down, "走完以后知道 Z 贴着往下那面");

  // 夹: 夹爪合拢的同时把 Z 换到往上那面, 抬的时候开头不用等
  auto grab = g.start_grab();
  d.pretake(Flank::Up);
  grab.wait();
  t0 = Clock::now();
  expect(d.start(kDrop, without, Effector::holding(geo, 20, 20, 8)), "抬到投放口: 规划成功");
  d.wait();
  took = seconds_since(t0);
  st = d.stats();
  expect(st.dwell == 0 && dist(rig.sim->position(), kDrop) < 0.06,
         "夹的时候已经换好面: 开头不等, " + fmt(took) + " s 到投放口 (规划 " + fmt(st.plan_ms, 0) + " ms + 参考 " +
             fmt(d.reference().duration()) + " s)");

  // 放: 张开的同时换到往下那面
  auto place = g.start_release();
  d.pretake(Flank::Down);
  place.wait();
  const Pose next{30, 100, 18, 30};
  expect(d.move(next, without, Effector::open(geo)) && d.stats().dwell == 0 && dist(rig.sim->position(), next) < 0.06,
         "放的时候已经换好面: 去下一块 (30, 100) 开头不等, roll 120 -> 30");
  expect(d.flank() == Flank::Down, "贴着往下那面");

  // 中间被 MOVE 动过: 不知道贴哪面了
  g.move_to({30, 100, 10});
  expect(d.flank() == Flank::Unknown, "中间来了一条 MOVE: 不知道贴哪面了 (axes_epoch 变了)");
  expect(d.move(kDrop, without, Effector::closed(geo)) && d.stats().dwell == 26, "下一段开头又原地等着换面");
  expect(failure([&] { g.start_trajectory([] {
                         control::TrajectoryPoint p;
                         p.position = {10, 10, 0};
                         return p;
                       }()); }) == Reason::BadArgument,
         "第 0 个点不在现在的位置上: 下位机不接受");
}

void test_retarget() {
  std::printf("2. 走着换目标 (腕部相机修正: 积木其实在旁边 2~4 mm, 转了 20°)\n");
  Rig rig;
  control::Gantry& g = *rig.gantry;
  drive::MotionDriver& d = *rig.driver;
  motion::GripperGeometry geo;
  const HeightField f = tray(true);
  g.move_to({kDrop.x, kDrop.y, kDrop.z});
  g.roll(kDrop.r);
  d.pretake(Flank::Down);
  const auto t0 = Clock::now();
  d.start(kTarget, f, Effector::open(geo));
  const double before = d.reference().duration();
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  const Pose goal2{62, 71, 18, 100};
  const bool ok = d.retarget(goal2, f, Effector::open(geo));
  const drive::DriverStats st = d.stats();
  expect(ok, "0.5 s 时换目标: 成功 (规划 " + fmt(st.plan_ms, 1) + " ms, 从 " +
                 std::to_string(static_cast<int>(std::ceil(d.options().plan_budget / 0.025))) + " 个点以后接, 为了刹得住又多走 " +
                 std::to_string(st.splice_delay) + " 个点)");
  d.wait();
  const double took = seconds_since(t0);
  const control::Position at = rig.sim->position();
  expect(dist(at, goal2) < 0.06 && std::abs(g.status().roll - goal2.r) < 0.01,
         "停在新目标 (" + fmt(at.x) + ", " + fmt(at.y) + ", " + fmt(at.z) + "), roll " + fmt(g.status().roll) + ", " +
             fmt(took) + " s (原来 " + fmt(before) + " s, 换完 " + fmt(d.reference().duration()) + " s)");
  expect(d.stats().max_gap < 0.04, "规划的时候发点没停: 最长隔 " + fmt(d.stats().max_gap * 1000, 1) + " ms");
  expect(!d.retarget(kTarget, f, Effector::open(geo)), "走完了再换: 返回 false (要用 start)");

  // 规划比预留的时间慢 (plan_budget = 0: 规划的时候接的点就发出去了): 按实际用的时间多留一点重新规划一次
  drive::DriverOptions o;
  o.plan_budget = 0;
  drive::MotionDriver slow(g, rig.planner, o);
  g.move_to({kDrop.x, kDrop.y, kDrop.z});
  slow.pretake(Flank::Down);
  slow.start(kTarget, f, Effector::open(geo));
  std::this_thread::sleep_for(std::chrono::milliseconds(250));  // 早一点换: 晚了 (手指已经在积木两边) 规划器转不了 roll
  const bool ok2 = slow.retarget(goal2, f, Effector::open(geo));
  const drive::DriverStats s2 = slow.stats();
  slow.wait();
  expect(ok2 && s2.retargets == 1 && s2.retarget_misses == 0 && dist(rig.sim->position(), goal2) < 0.06,
         "plan_budget = 0: 还是换成了 (规划 " + fmt(s2.plan_ms, 1) + " ms, 重新规划 " + std::to_string(s2.retarget_late) +
             " 次, 成功 " + std::to_string(s2.retargets) + " 没成 " + std::to_string(s2.retarget_misses) + "), 停在 (" +
             fmt(rig.sim->position().x) + ", " + fmt(rig.sim->position().y) + ")");
}

void test_faults() {
  std::printf("3. 取消、卡住、上位机程序退出、上一段还没发完\n");
  Rig rig;
  control::Gantry& g = *rig.gantry;
  motion::GripperGeometry geo;
  const HeightField f = tray(false);
  g.move_to({kDrop.x, kDrop.y, kDrop.z});
  g.roll(kDrop.r);
  const Pose far{20, 20, 5, 120};

  // 取消: 不再发点, 单片机沿收到的轨迹减速停下
  drive::MotionDriver& d = *rig.driver;
  d.pretake(Flank::Down);
  d.start(far, f, Effector::closed(geo));
  expect(failure([&] { d.start(far, f, Effector::closed(geo)); }) == Reason::BadArgument,
         "上一段还在发点时 start: 拒绝 (走着换目标用 retarget)");
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  auto t0 = Clock::now();
  d.cancel();
  const auto why = failure([&] { d.wait(); });
  const control::Position stop = rig.sim->position();
  const double off = off_path(stop, d.reference());
  expect(why == Reason::Halted && off < 0.5 && !g.axes_busy(),
         "0.4 s 时 cancel(): wait 抛 Halted (" + fmt(seconds_since(t0)) + " s 后), 停在轨迹上 (离参考 " + fmt(off) + " mm)");
  expect(d.flank() == Flank::Unknown, "没走完: 不知道贴哪面");

  // 卡住
  expect(d.start(kDrop, f, Effector::closed(geo)), "从停下的地方接着走 (回投放口)");
  std::this_thread::sleep_for(std::chrono::milliseconds(800));  // 开头原地换面 0.65 s, 然后在走
  rig.sim->jam(true);
  t0 = Clock::now();
  const auto jammed = failure([&] { d.wait(); });
  expect(jammed == Reason::Stuck, "走着的时候卡住了: 跟随误差超限, wait 抛 Stuck (" + fmt(seconds_since(t0) * 1000, 0) + " ms 后)");
  rig.sim->jam(false);

  // 上位机程序退出 (driver 析构): 不再发点, 单片机沿轨迹停下
  const control::Position p0 = rig.sim->position();
  {
    drive::MotionDriver d2(g, rig.planner);
    d2.start(far, f, Effector::closed(geo));
    std::this_thread::sleep_for(std::chrono::milliseconds(900));  // 开头原地换面 0.65 s, 然后在走
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(800));
  const control::Position p1 = rig.sim->position();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const control::Position p2 = rig.sim->position();
  const control::GantryStatus s = g.status();
  expect(std::hypot(p2.x - p1.x, p2.y - p1.y) < 1e-3 && std::hypot(p1.x - p0.x, p1.y - p0.y) > 1 && !(s.busy & control::kBusyAxes),
         "driver 析构: 单片机沿轨迹停下 (FAIL TRJ), 不再动");
}

}  // namespace

int main() {
  const auto t0 = Clock::now();
  try {
    test_cycle();
    test_retarget();
    test_faults();
  } catch (const std::exception& e) {
    std::printf("  [失败] 意外的异常: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n有 %d 项失败" : "\n全部通过", g_failures);
  std::printf(" (%.1f 秒)\n", seconds_since(t0));
  return g_failures ? 1 : 0;
}
