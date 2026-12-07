#include "vision/task/sorter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>

#include "vision/core/config.hpp"
#include "vision/core/logger.hpp"
#include "vision/drive/motion_driver.hpp"
#include "vision/motion/planner.hpp"

namespace vision::task {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// 龙门要去的点 = 积木顶面中心 - pad_shift: roll 偏心补偿, 再加上计划里夹爪中点的偏移 (Step::aim_x/aim_y)
std::pair<double, double> pad_shift(const Gripper& g, const Step& s) {
  const auto [x, y] = g.roll_shift(s.roll);
  return {x - s.aim_x, y - s.aim_y};
}

/// 读一个固定长度的数组 (例如 [x, y, z]); 没写返回空
std::vector<double> read_numbers(const cv::FileNode& node, std::size_t count, const std::string& what) {
  if (node.empty() || node.isNone()) return {};
  if (!node.isSeq() || node.size() != count) {
    throw std::runtime_error(what + " 要写成 " + std::to_string(count) + " 个数的数组");
  }
  std::vector<double> v;
  for (const auto& x : node) v.push_back(static_cast<double>(x));
  return v;
}

std::string text(const control::Position& p) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "(%.1f, %.1f, %.1f)", p.x, p.y, p.z);
  return buf;
}

double distance_xy(const control::Position& a, const control::Position& b) { return std::hypot(a.x - b.x, a.y - b.y); }

/// 两次看到的同一类积木离得比这个近 (mm) 就当是同一块 (没夹到时积木常被推开几毫米)
constexpr double kSameBlock = 12;
/// 夹起来又滑掉的积木 (三角块从手指中间滑出来) 一般落在原地这么远 (mm) 以内
constexpr double kSlidOut = 40;

/// 不回拍照点、直接接着抓的下一块, 离这一轮 (上次看过以后) 抓走的每一块都要这么远 (mm):
/// 手指合拢时碰得到的、滑掉的落点都在这以内, 远处的积木还在上次看到的地方
constexpr double kBlindGap = 50;

bool same(const Target& a, const Target& b) { return a.label == b.label && distance_xy(a.top, b.top) < 1e-6; }

/// 抓走 picked 以后再看: 它是不是其实没被带走, 只是被挤开、滑掉了, 还在附近。
/// taken: 上次看过以后抓走的全部 (包括 picked); before: 上次看到的全部; now: 现在看到的。返回附近那个可疑的东西
std::optional<Target> slid_out(const Target& picked, const std::vector<Target>& taken, const std::vector<Target>& before,
                               const std::vector<Target>& now) {
  auto near = [](const Target& a, const Target& b, double d) { return distance_xy(a.top, b.top) < d; };
  auto was_taken = [&](const Target& b) {
    return std::any_of(taken.begin(), taken.end(), [&](const Target& t) { return same(t, b); });
  };
  for (const auto& n : now) {
    if (!near(n, picked, kSlidOut)) continue;
    // 抓之前就在 (别的积木原地没动或者被碰开一点; 原来被挡着看不全的, 露出来以后中心会挪得多一点)
    const bool known = std::any_of(before.begin(), before.end(), [&](const Target& b) {
      return !was_taken(b) && near(n, b, b.visible ? kSameBlock : 2 * kSameBlock);
    });
    if (known) continue;
    // 新冒出来的: 和抓的那块同一类, 或者旁边原来的一块不见了 (滑下来的和它挨着, 被当成了一块)
    if (n.label == picked.label) return n;
    const bool merged = std::any_of(before.begin(), before.end(), [&](const Target& b) {
      if (was_taken(b) || !near(b, n, kSlidOut)) return false;
      return std::none_of(now.begin(), now.end(), [&](const Target& m) { return near(m, b, kSameBlock); });
    });
    if (merged) return n;
  }
  return std::nullopt;
}

/// 抓走 picked 以后再看: 远处新冒出来一块同一类的 (夹起来以后甩出去了, 落得比 kSlidOut 还远)。
/// 只在这一类的块数没有少够时才问 (见 Sorter::run)。返回离 picked 最远的那块 (最不可能是原来被挡住、现在露出来的)
std::optional<Target> flung(const Target& picked, const std::vector<Target>& taken, const std::vector<Target>& before,
                            const std::vector<Target>& now) {
  auto was_taken = [&](const Target& b) {
    return std::any_of(taken.begin(), taken.end(), [&](const Target& t) { return same(t, b); });
  };
  std::optional<Target> out;
  for (const auto& n : now) {
    if (n.label != picked.label) continue;
    const bool known = std::any_of(before.begin(), before.end(), [&](const Target& b) {
      return !was_taken(b) && distance_xy(n.top, b.top) < (b.visible ? kSameBlock : 2 * kSameBlock);
    });
    if (!known && (!out || distance_xy(n.top, picked.top) > distance_xy(out->top, picked.top))) out = n;
  }
  return out;
}

/// MPC 轨迹流规划与执行的上下文 (只在 Sorter::run 且启用 use_mpc 时创建)
struct MpcContext {
  const SorterConfig& cfg;
  control::Gantry& gantry;
  motion::GripperGeometry geo;
  motion::Limits limits;
  motion::Planner planner;
  drive::MotionDriver driver;
  double ecc_x = 0;   ///< R = default_roll 时 Roll 轴到指尖中点的龙门 X 偏心 (mm)
  double ecc_y = 0;   ///< R = default_roll 时 Roll 轴到指尖中点的龙门 Y 偏心 (mm)
  double ecc_u = 0;   ///< 同一偏心矢量转到夹爪局部坐标系 (u = 合拢方向, v = 垂直方向)
  double ecc_v = 0;

  static motion::GripperGeometry make_geo(const SorterConfig& c) {
    motion::GripperGeometry g;
    g.open_gap = c.gripper.open > 0 ? c.gripper.open : 44.0;
    g.closed_gap = c.gripper.closed;
    g.finger_thickness = c.gripper.finger;
    g.finger_width = c.gripper.finger_width;
    g.finger_length = c.gripper.finger_length;
    g.open_rise = c.gripper.open_rise;
    g.body_radius = c.gripper.body_radius;
    g.roll_offset = c.gripper.roll_offset;
    return g;
  }

  static motion::Limits make_limits(const SorterConfig& c, const control::Position& travel) {
    motion::Limits lim;
    const auto& ml = c.mpc_limits;
    lim.vmax = {ml.xy_vel, ml.xy_vel, ml.z_vel, ml.r_vel};
    lim.amax = {ml.xy_acc, ml.xy_acc, ml.z_acc, ml.r_acc};
    lim.jmax = {ml.xy_acc * 25.0, ml.xy_acc * 25.0, ml.z_acc * 20.0, ml.r_acc * 20.0};
    lim.belt_v = ml.xy_vel * (158.0 / 150.0);
    lim.belt_a = ml.xy_acc * std::sqrt(2.0);
    lim.belt_j = lim.jmax[0] * std::sqrt(2.0);
    lim.lo = {0, 0, 0, 0};
    lim.hi = {travel.x, travel.y, travel.z, control::kRollRange};
    return lim;
  }

  static drive::DriverOptions make_driver_opt(const SorterConfig& c) {
    drive::DriverOptions o;
    o.drive_roll = c.gripper.use_roll;
    o.gap = c.z_gap;
    return o;
  }

  static motion::PlannerOptions make_planner_opt() {
    motion::PlannerOptions o;
    o.corridor.ds = 1.0;  // 1 mm 剖面步长: Orin 上带 90° Roll 旋转时规划提速约 4 倍, 同时保持保守安全包络
    return o;
  }

  MpcContext(const SorterConfig& c, control::Gantry& g)
      : cfg(c),
        gantry(g),
        geo(make_geo(c)),
        limits(make_limits(c, g.options().travel)),
        planner(limits, make_planner_opt()),
        driver(g, planner, make_driver_opt(c)) {
    if (c.gripper.use_roll) {
      ecc_x = c.gripper.roll_ecc_x;
      ecc_y = c.gripper.roll_ecc_y;
      const double phi0 = (c.gripper.default_roll - c.gripper.roll_offset) * kPi / 180.0;
      ecc_u = ecc_x * std::cos(phi0) + ecc_y * std::sin(phi0);
      ecc_v = -ecc_x * std::sin(phi0) + ecc_y * std::cos(phi0);
    }
  }

  /// 给 Effector 加上局部偏心 (ecc_u, ecc_v), 与 build_field() 里的 (+ecc_x, +ecc_y) 配对:
  /// 使得 4 轴 MPC 走廊在任意 Roll 角度和连续旋转扫掠过程中碰撞包络完全精确
  motion::Effector with_ecc(motion::Effector e) const {
    if (ecc_u == 0 && ecc_v == 0) return e;
    for (auto& part : e.parts) {
      for (auto& p : part.outline) {
        p.x += ecc_u;
        p.y += ecc_v;
      }
    }
    return e;
  }

  motion::Effector empty_effector(bool is_open) const {
    return with_ecc(is_open ? motion::Effector::open(geo) : motion::Effector::closed(geo));
  }

  /// 张开 gap mm 的空夹爪 (0 = 默认全开; 见 Step::open_gap)
  motion::Effector open_effector(double gap) const {
    if (gap <= 0) return empty_effector(true);
    motion::GripperGeometry g = geo;
    g.open_gap = std::clamp(gap, geo.closed_gap, geo.open_gap);
    return with_ecc(motion::Effector::open(g));
  }

  /// 构建托盘避障高度场 (exclude: 正在搬运的那一块积木不放进障碍里; override_for/override_val: 实时修正某块位置)
  motion::HeightField build_field(const std::vector<Target>& seen, const std::vector<Step>& taken,
                                  const std::vector<Obstacle>& obstacles, const Target* exclude = nullptr,
                                  const Target* override_for = nullptr, const Target* override_val = nullptr) const {
    const double pad = 70.0;
    const double gx0 = -pad, gy0 = -pad;
    const double gx1 = limits.hi.x + pad, gy1 = limits.hi.y + pad;
    motion::HeightField f(gx0, gy0, gx1, gy1, 1.5, cfg.table_z);

    // 托盘四面墙 (全部平移 +ecc, 与 with_ecc(Effector) 配对实现精确偏心旋转避障)
    if (!cfg.tray.empty() && cfg.wall_height > 0) {
      const double wall_z = cfg.table_z - cfg.wall_height;
      const double tx0 = cfg.tray.x0 + ecc_x, tx1 = cfg.tray.x1 + ecc_x;
      const double ty0 = cfg.tray.y0 + ecc_y, ty1 = cfg.tray.y1 + ecc_y;
      auto wall = [&](double x0, double y0, double x1, double y1) {
        if (x1 > x0 && y1 > y0) f.raise_polygon({{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}, wall_z);
      };
      wall(gx0, gy0, tx0, gy1);
      wall(tx1, gy0, gx1, gy1);
      wall(tx0, gy0, tx1, ty0);
      wall(tx0, ty1, tx1, gy1);
    }

    // 眼睛看到的凸起/障碍点
    for (const auto& o : obstacles) {
      if (o.height <= 3.0) continue;
      const double r = 1.5, ox = o.top.x + ecc_x, oy = o.top.y + ecc_y;
      f.raise_polygon({{ox - r, oy - r}, {ox + r, oy - r}, {ox + r, oy + r}, {ox - r, oy + r}}, o.top.z);
    }

    // 托盘上还没抓走的积木
    auto was_taken = [&](const Target& t) {
      return std::any_of(taken.begin(), taken.end(), [&](const Step& s) { return same(s.target, t); });
    };
    for (const auto& raw_t : seen) {
      if (exclude && same(raw_t, *exclude)) continue;
      if (was_taken(raw_t)) continue;
      const Target& t = (override_for && override_val && same(raw_t, *override_for)) ? *override_val : raw_t;
      std::vector<motion::Vec2> poly;
      if (t.footprint.size() >= 3) {
        poly.reserve(t.footprint.size());
        for (const auto& p : t.footprint) poly.push_back({p.x + ecc_x, p.y + ecc_y});
      } else {
        const double h = 10.0, tx = t.top.x + ecc_x, ty = t.top.y + ecc_y;
        poly = {{tx - h, ty - h}, {tx + h, ty - h}, {tx + h, ty + h}, {tx - h, ty + h}};
      }
      f.raise_polygon(poly, t.top.z);
    }
    return f;
  }

  /// 夹着目标积木时的 Effector (估计沿 u 的宽、沿 v 的长、以及伸出指尖以下的长度 below)
  motion::Effector holding_effector(const Step& s, double grip_z) const {
    const double roll = (cfg.gripper.use_roll && s.roll >= 0) ? s.roll : cfg.gripper.default_roll;
    const double phi = cfg.gripper.use_roll ? (roll - geo.roll_offset) * kPi / 180.0
                                            : (cfg.gripper.axis == 'y' ? kPi / 2 : 0.0);
    const double c = std::cos(phi), sn = std::sin(phi);
    double w = 20.0, l = 20.0;
    if (s.target.footprint.size() >= 3) {
      double u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
      for (const auto& p : s.target.footprint) {
        const double u = p.x * c + p.y * sn;
        const double v = -p.x * sn + p.y * c;
        u0 = std::min(u0, u), u1 = std::max(u1, u);
        v0 = std::min(v0, v), v1 = std::max(v1, v);
      }
      w = u1 - u0;
      l = v1 - v0;
    }
    w = std::clamp(w, geo.closed_gap, geo.open_gap);
    l = std::clamp(l, 10.0, 80.0);
    const double below = s.target.height > 0 ? std::max(0.0, s.target.height - (grip_z - s.target.top.z))
                                             : std::max(0.0, cfg.table_z - grip_z);
    return with_ecc(motion::Effector::holding(geo, w, l, below));
  }

  /// 执行一段 MPC 轨迹。规划失败返回 false (由调用方走降级回退); 硬件卡住/故障直接抛出 GantryError
  bool move(motion::Pose goal, const motion::HeightField& field, const motion::Effector& eff, const char* what,
            bool carrying = false) {
    goal.x = std::clamp(goal.x, limits.lo.x, limits.hi.x);
    goal.y = std::clamp(goal.y, limits.lo.y, limits.hi.y);
    goal.z = std::clamp(goal.z, limits.lo.z, limits.hi.z);
    goal.r = std::clamp(goal.r, limits.lo.r, limits.hi.r);
    if (!driver.start(goal, field, eff)) {
      log::warn("MPC 规划失败 (", what, "): ", driver.last_plan().error, " -> 回退安全直线");
      return false;
    }
    try {
      driver.wait();
    } catch (const control::GantryError& e) {
      if (carrying && e.reason() == control::GantryError::Reason::Stuck) {
        throw control::GantryError(
            control::GantryError::Reason::Stuck,
            std::string("夹住以后抬不起来, 已经停下 (手指可能勾住了墙或者别的积木, 先人工看一下): ") + e.what());
      }
      throw;
    }
    const drive::DriverStats st = driver.stats();
    log::info("MPC ", what, ": 规划 ", static_cast<int>(std::lround(st.plan_ms)), " ms, ", st.points, " 点 (换面 ",
              st.dwell, " 点)");
    return true;
  }

  /// MPC 接近目标, 并在起飞前 (静止零延迟) 和运动中途接入腕部相机实时闭环修正 (MotionDriver::retarget)。
  /// 成功落地返回 true, 规划失败返回 false (由调用方回退悬停+竖直下)
  bool approach_with_servo(Step& s, const Target& seen_key, double& cmd_x, double& cmd_y, double target_roll,
                           const std::vector<Target>& seen, const std::vector<Step>& taken,
                           const std::vector<Obstacle>& obstacles, IWristEye* wrist) {
    const auto& ws = cfg.wrist_servo;
    const auto [shift_x, shift_y] = pad_shift(cfg.gripper, s);
    const Target orig_target = s.target;
    const int need = std::max(1, ws.confirm_frames);

    // 1. 起飞前静止精修 (0 速度 = 0 延迟误差, 仅耗时 ~30~80 ms; 若当前位置看不到则立即跳过飞过去再中途精修)
    if (wrist && ws.enabled && wrist->ready()) {
      const control::GantryStatus st0 = gantry.status();
      if (st0.state == control::GantryState::Ready &&
          std::hypot(st0.velocity.x, st0.velocity.y) < 3.0) {
        std::uint64_t pre_seq = 0;
        std::vector<std::pair<double, double>> pre_pts;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(130);
        while (static_cast<int>(pre_pts.size()) < need && std::chrono::steady_clock::now() < deadline) {
          if (wrist->fresh_frame_age_s(pre_seq) >= 0.0) {
            const WristMeasurement m = wrist->measure(s.target, st0.position, st0.roll, pre_seq);
            if (!m.valid) break;  // 当前视角看不到 (在视野外或被挡) -> 不等, 马上起飞让中途精修接管
            if (std::hypot(m.x - orig_target.top.x, m.y - orig_target.top.y) <= ws.max_shift_mm) {
              pre_pts.emplace_back(m.x, m.y);
            }
          } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
          }
        }
        bool ok = static_cast<int>(pre_pts.size()) >= need;
        for (int i = 1; ok && i < need; ++i) {
          if (std::hypot(pre_pts[i].first - pre_pts[0].first, pre_pts[i].second - pre_pts[0].second) > 2.0) ok = false;
        }
        if (ok) {
          double rx = 0, ry = 0;
          for (const auto& q : pre_pts) {
            rx += q.first;
            ry += q.second;
          }
          rx /= need;
          ry /= need;
          const double ddx = rx - s.target.top.x, ddy = ry - s.target.top.y;
          if (std::hypot(ddx, ddy) >= ws.min_update_mm) {
            s.target.top.x = rx;
            s.target.top.y = ry;
            for (auto& fp : s.target.footprint) {
              fp.x += ddx;
              fp.y += ddy;
            }
            cmd_x = std::clamp(rx - shift_x, limits.lo.x, limits.hi.x);
            cmd_y = std::clamp(ry - shift_y, limits.lo.y, limits.hi.y);
            char msg[160];
            std::snprintf(msg, sizeof msg, "腕部起飞前精修 (静止零延迟): 偏移 (%+.1f, %+.1f) mm -> 目标 (%.1f, %.1f)",
                          rx - orig_target.top.x, ry - orig_target.top.y, rx, ry);
            log::info(msg);
          }
        }
      }
    }

    const motion::HeightField init_field = build_field(seen, taken, obstacles, nullptr, &seen_key, &s.target);
    const motion::Effector eff = open_effector(s.open_gap);
    const double safe_z = std::clamp(cfg.pick.travel_z, limits.lo.z, limits.hi.z);
    const double final_z = std::clamp(s.grip_z, limits.lo.z, limits.hi.z);
    const double final_r = std::clamp(target_roll, limits.lo.r, limits.hi.r);

    // 阶段 1: 全程在安全顶部高度 (travel_z = 0, 高出所有积木 ~38 mm) 做 MPC 水平平移 + 腕部中途 retarget 精修!
    // 绝不斜插扎进密集积木堆 (四连杆宽指身和螺母斜飞极易扫倒旁边积木), 且 Z=0 全程给腕部相机最优无遮挡视野
    motion::Pose hover_goal{std::clamp(cmd_x, limits.lo.x, limits.hi.x), std::clamp(cmd_y, limits.lo.y, limits.hi.y),
                            safe_z, final_r};
    if (!driver.start(hover_goal, init_field, eff)) {
      log::warn("MPC 规划失败 (高空平移至目标上方): ", driver.last_plan().error, " -> 回退安全直线");
      return false;
    }

    // 2. 运动中途实时闭环精修 (按 V4L2 单调时钟帧年龄精确对齐曝光瞬间龙门位姿) + 腕部近景形状复核 (三传感器融合)
    if (wrist && wrist->ready()) {
      Target live_target = s.target;
      double cur_x = s.target.top.x, cur_y = s.target.top.y;
      std::uint64_t frame_seq = 0;
      bool shape_refined = false;
      std::vector<std::pair<double, double>> recent;
      auto last_retarget = std::chrono::steady_clock::now() - std::chrono::milliseconds(ws.retarget_cooldown_ms);

      while (driver.sending()) {
        const double age_s = wrist->fresh_frame_age_s(frame_seq);
        if (age_s >= 0.0) {
          const auto pose = driver.pose_at(age_s);
          if (pose) {
            // 高空平移飞过目标时顺带做一次腕部去畸变近景形状复核 (不依赖 XY 伺服开关, 耗时 < 1 ms)
            if (!shape_refined) {
              if (wrist->refine_target(s.target, {pose->x, pose->y, pose->z}, 0.62f)) {
                live_target.label = s.target.label;
                live_target.shape = s.target.shape;
                live_target.shape_conf = s.target.shape_conf;
                shape_refined = true;
              } else if (s.target.shape_conf >= 0.85f && !s.target.shape.empty()) {
                // 已确认进入无遮挡视野并复核一致后不再重复推理
                std::uint64_t tmp_seq = 0;
                const WristShapeResult wr = wrist->classify_target(live_target, {pose->x, pose->y, pose->z}, tmp_seq);
                if (wr.valid) shape_refined = true;
              }
            }
            if (ws.enabled) {
              const WristMeasurement m = wrist->measure(live_target, {pose->x, pose->y, pose->z}, pose->r, frame_seq);
              if (m.valid && std::hypot(m.x - orig_target.top.x, m.y - orig_target.top.y) <= ws.max_shift_mm) {
                recent.emplace_back(m.x, m.y);
                if (static_cast<int>(recent.size()) > need) recent.erase(recent.begin());
                bool consistent = static_cast<int>(recent.size()) >= need;
                for (int i = 1; consistent && i < need; ++i) {
                  if (std::hypot(recent[i].first - recent[0].first, recent[i].second - recent[0].second) > 2.5) {
                    consistent = false;
                  }
                }
                if (consistent) {
                  double rx = 0, ry = 0;
                  for (const auto& q : recent) {
                    rx += q.first;
                    ry += q.second;
                  }
                  rx /= need;
                  ry /= need;
                  const double delta = std::hypot(rx - cur_x, ry - cur_y);
                  const auto now = std::chrono::steady_clock::now();
                  const bool cooled =
                      std::chrono::duration_cast<std::chrono::milliseconds>(now - last_retarget).count() >=
                      ws.retarget_cooldown_ms;
                  if (delta >= ws.min_update_mm && cooled && driver.remaining_s() >= 0.16) {
                    const double new_cmd_x = std::clamp(rx - shift_x, limits.lo.x, limits.hi.x);
                    const double new_cmd_y = std::clamp(ry - shift_y, limits.lo.y, limits.hi.y);
                    Target shifted = live_target;
                    const double ddx = rx - cur_x, ddy = ry - cur_y;
                    shifted.top.x += ddx;
                    shifted.top.y += ddy;
                    for (auto& fp : shifted.footprint) {
                      fp.x += ddx;
                      fp.y += ddy;
                    }
                    const motion::HeightField upd_field =
                        build_field(seen, taken, obstacles, nullptr, &seen_key, &shifted);
                    const motion::Pose new_goal{new_cmd_x, new_cmd_y, safe_z, final_r};
                    if (driver.retarget(new_goal, upd_field, eff)) {
                      const drive::DriverStats rs = driver.stats();
                      char msg[160];
                      std::snprintf(msg, sizeof msg,
                                    "腕部实时精修: 偏移 (%+.1f, %+.1f) mm -> 新目标 (%.1f, %.1f) (规划 %.0f ms)",
                                    rx - orig_target.top.x, ry - orig_target.top.y, rx, ry, rs.plan_ms);
                      log::info(msg);
                      cur_x = rx;
                      cur_y = ry;
                      cmd_x = new_cmd_x;
                      cmd_y = new_cmd_y;
                      live_target = shifted;
                      s.target = shifted;
                      last_retarget = now;
                      recent.clear();
                    }
                  }
                }
              }
            } else {
              // 没开 XY 伺服时也要推进 frame_seq 避免重复读同一帧
              std::uint64_t dummy = frame_seq;
              (void)wrist->classify_target(live_target, {pose->x, pose->y, pose->z}, dummy);
              frame_seq = dummy;
            }
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }

    driver.wait();
    if (wrist) wrist->clear_overlay();
    const drive::DriverStats st = driver.stats();
    log::info("MPC 高空平移到目标上方: 规划 ", static_cast<int>(std::lround(st.plan_ms)), " ms, ", st.points,
              " 点 (换面 ", st.dwell, " 点",
              st.retargets > 0 ? ", 腕部精修 " + std::to_string(st.retargets) + " 次)" : ")");

    // 阶段 2: 到正上方后纯竖直快速下压到夹取深度 (0 -> 50 mm 仅 0.55 s, 零侧向扫碰)
    const double land_x = std::clamp(cmd_x, limits.lo.x, limits.hi.x);
    const double land_y = std::clamp(cmd_y, limits.lo.y, limits.hi.y);
    const motion::HeightField plunge_field = build_field(seen, taken, obstacles, nullptr, &seen_key, &s.target);
    if (!move({land_x, land_y, final_z, final_r}, plunge_field, eff, "竖直下压去夹")) {
      gantry.move_to({land_x, land_y, final_z});
    }
    return true;
  }

  /// 纯竖直快速抬回安全顶高 (travel_z), 再高空 MPC 平移送往投放口 (同时由腕部相机判空)。
  /// 返回: 1 = 正常送到投放口, 0 = 规划失败需回退, -1 = 腕部检测到空夹已中止送投 (调用方可原地重抓)
  int carry_with_grasp_check(const Step& s, double pick_x, double pick_y, const motion::Pose& drop_pose,
                             const motion::HeightField& field, const motion::Effector& eff, IWristEye* wrist,
                             bool allow_abort) {
    const double safe_z = std::clamp(cfg.pick.travel_z, limits.lo.z, limits.hi.z);
    const double lift_x = std::clamp(pick_x, limits.lo.x, limits.hi.x);
    const double lift_y = std::clamp(pick_y, limits.lo.y, limits.hi.y);
    const double hold_r = std::clamp(drop_pose.r, limits.lo.r, limits.hi.r);

    // 阶段 1: 先纯竖直抬出积木堆到安全顶部 (0.55 s, 绝不带积木斜拖撞倒周围积木)
    if (!move({lift_x, lift_y, safe_z, hold_r}, field, eff, "竖直抬起", true)) {
      try {
        gantry.move_to({lift_x, lift_y, safe_z});
      } catch (const control::GantryError& e) {
        if (e.reason() == control::GantryError::Reason::Stuck) {
          throw control::GantryError(
              control::GantryError::Reason::Stuck,
              std::string("夹住以后抬不起来, 已经停下 (手指可能勾住了墙或者别的积木, 先人工看一下): ") + e.what());
        }
        throw;
      }
    }

    // 阶段 2: 高空水平送往投放口, 同时拉开距离后由腕部相机判空
    motion::Pose goal{std::clamp(drop_pose.x, limits.lo.x, limits.hi.x),
                      std::clamp(drop_pose.y, limits.lo.y, limits.hi.y),
                      std::clamp(drop_pose.z, limits.lo.z, limits.hi.z), hold_r};
    if (!driver.start(goal, field, eff)) {
      log::warn("MPC 规划失败 (高空送到投放口): ", driver.last_plan().error, " -> 回退安全直线");
      return 0;
    }

    bool aborted_empty = false;
    const auto& ws = cfg.wrist_servo;
    const double total_xy = std::hypot(goal.x - pick_x, goal.y - pick_y);
    const double check_dist = std::min(ws.grasp_check_dist_mm, std::max(14.0, 0.65 * total_xy));
    if (wrist && ws.check_grasp && wrist->ready() && total_xy >= 18.0) {
      std::uint64_t seq = 0;
      int empty_streak = 0;
      bool holding_confirmed = false;
      const int need_empty = std::max(1, ws.empty_confirm_frames);

      while (driver.sending() && !holding_confirmed) {
        const auto pose = driver.pose_at(0.0);
        if (pose && std::hypot(pose->x - pick_x, pose->y - pick_y) >= check_dist) {
          const GraspCheck gc = wrist->check_grasp(s.target, pose->r, cfg.gripper, seq);
          if (gc == GraspCheck::Holding) {
            holding_confirmed = true;
            log::info("腕部判空: 已确认夹住 ", s.target.label);
            break;
          }
          if (gc == GraspCheck::Empty) {
            if (++empty_streak >= need_empty) {
              if (allow_abort) {
                log::warn("腕部判空: 连续 ", empty_streak, " 帧未在指间看到 ", s.target.label,
                          " -> 立即中止送投并原地重抓");
                driver.cancel();
                aborted_empty = true;
              } else {
                log::warn("腕部判空: 重抓后仍未在指间看到 ", s.target.label);
              }
              break;
            }
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
    }

    try {
      driver.wait();
    } catch (const control::GantryError& e) {
      if (aborted_empty && e.reason() == control::GantryError::Reason::Halted) {
        if (wrist) wrist->clear_overlay();
        return -1;
      }
      if (e.reason() == control::GantryError::Reason::Stuck) {
        throw control::GantryError(
            control::GantryError::Reason::Stuck,
            std::string("夹住以后抬不起来, 已经停下 (手指可能勾住了墙或者别的积木, 先人工看一下): ") + e.what());
      }
      throw;
    }
    if (wrist) wrist->clear_overlay();
    const drive::DriverStats st = driver.stats();
    log::info("MPC 抬升并送到投放口: 规划 ", static_cast<int>(std::lround(st.plan_ms)), " ms, ", st.points,
              " 点 (换面 ", st.dwell, " 点)");
    return 1;
  }
};

}  // namespace

SorterConfig SorterConfig::from_yaml(const cv::FileNode& task, const cv::FileNode& bins, int slots) {
  SorterConfig c;
  if (const auto p = read_numbers(task["park"], 3, "task.park"); !p.empty()) c.park = {p[0], p[1], p[2]};
  if (const auto p = read_numbers(task["floor"], 4, "task.floor"); !p.empty()) c.floor = {p[0], p[1], p[2], p[3]};
  c.floor_cut = read_or<double>(task["floor_cut"], c.floor_cut);
  c.max_push_moves = read_or<int>(task["push_moves"], c.max_push_moves);
  if (const cv::FileNode l = task["look"]; !l.empty() && !l.isNone()) {
    if (!l.isSeq()) throw std::runtime_error("task.look 写成 [[x, y, z], ...] (拍照点)");
    for (const auto& n : l) {
      const auto v = read_numbers(n, 3, "task.look 的每一项");
      c.look.push_back({v[0], v[1], v[2]});
    }
  }
  const auto a = read_numbers(task["work_area"], 4, "task.work_area");
  if (a.empty()) throw std::runtime_error("picker.yaml 里要写 task.work_area (只抓这个范围里的积木)");
  c.work_area = {std::min(a[0], a[2]), std::min(a[1], a[3]), std::max(a[0], a[2]), std::max(a[1], a[3])};
  if (const auto t = read_numbers(task["tray"], 4, "task.tray"); !t.empty()) {
    c.tray = {std::min(t[0], t[2]), std::min(t[1], t[3]), std::max(t[0], t[2]), std::max(t[1], t[3])};
  }
  c.wall_height = read_or<double>(task["wall_height"], c.wall_height);
  const auto d = read_numbers(task["drop"], 3, "task.drop");
  if (d.empty()) throw std::runtime_error("picker.yaml 里要写 task.drop (在哪里松开夹爪, 积木掉进储物盒)");
  c.drop = {d[0], d[1], d[2]};
  c.table_z = read_or<double>(task["table_z"], c.table_z);
  c.grip_depth = read_or<double>(task["grip_depth"], c.grip_depth);
  c.max_failures = read_or<int>(task["max_failures"], c.max_failures);
  c.max_picks = read_or<int>(task["max_picks"], c.max_picks);
  c.use_mpc = read_or<int>(task["use_mpc"], c.use_mpc ? 1 : 0) != 0;

  if (const cv::FileNode zg = task["z_gap"]; !zg.empty()) {
    c.z_gap.gap = read_or<double>(zg["gap"], c.z_gap.gap);
    c.z_gap.vmax = read_or<double>(zg["vmax"], c.z_gap.vmax);
    c.z_gap.amax = read_or<double>(zg["amax"], c.z_gap.amax);
    c.z_gap.margin = read_or<double>(zg["margin"], c.z_gap.margin);
    c.z_gap.min_move = read_or<double>(zg["min_move"], c.z_gap.min_move);
  }
  if (const cv::FileNode ml = task["mpc_limits"]; !ml.empty()) {
    c.mpc_limits.xy_vel = read_or<double>(ml["xy_vel"], c.mpc_limits.xy_vel);
    c.mpc_limits.z_vel = read_or<double>(ml["z_vel"], c.mpc_limits.z_vel);
    c.mpc_limits.r_vel = read_or<double>(ml["r_vel"], c.mpc_limits.r_vel);
    c.mpc_limits.xy_acc = read_or<double>(ml["xy_acc"], c.mpc_limits.xy_acc);
    c.mpc_limits.z_acc = read_or<double>(ml["z_acc"], c.mpc_limits.z_acc);
    c.mpc_limits.r_acc = read_or<double>(ml["r_acc"], c.mpc_limits.r_acc);
  }
  if (const cv::FileNode ws = task["wrist_servo"]; !ws.empty()) {
    c.wrist_servo.enabled = read_or<int>(ws["enabled"], c.wrist_servo.enabled ? 1 : 0) != 0;
    c.wrist_servo.max_shift_mm = read_or<double>(ws["max_shift_mm"], c.wrist_servo.max_shift_mm);
    c.wrist_servo.min_update_mm = read_or<double>(ws["min_update_mm"], c.wrist_servo.min_update_mm);
    c.wrist_servo.confirm_frames = read_or<int>(ws["confirm_frames"], c.wrist_servo.confirm_frames);
    c.wrist_servo.retarget_cooldown_ms = read_or<int>(ws["retarget_cooldown_ms"], c.wrist_servo.retarget_cooldown_ms);
    c.wrist_servo.check_grasp = read_or<int>(ws["check_grasp"], c.wrist_servo.check_grasp ? 1 : 0) != 0;
    c.wrist_servo.grasp_check_dist_mm = read_or<double>(ws["grasp_check_dist_mm"], c.wrist_servo.grasp_check_dist_mm);
    c.wrist_servo.empty_confirm_frames = read_or<int>(ws["empty_confirm_frames"], c.wrist_servo.empty_confirm_frames);
  }

  if (const cv::FileNode g = task["gripper"]; !g.empty()) {
    const auto axis = read_or<std::string>(g["axis"], "x");
    if (axis != "x" && axis != "y") throw std::runtime_error("task.gripper.axis 写 x 或 y (手指沿哪个方向张开)");
    c.gripper.axis = axis[0];
    c.gripper.open = read_or<double>(g["open"], c.gripper.open);
    c.gripper.closed = read_or<double>(g["closed"], c.gripper.closed);
    c.gripper.finger = read_or<double>(g["finger"], c.gripper.finger);
    c.gripper.finger_width = read_or<double>(g["finger_width"], c.gripper.finger_width);
    c.gripper.finger_length = read_or<double>(g["finger_length"], c.gripper.finger_length);
    c.gripper.body_radius = read_or<double>(g["body_radius"], c.gripper.body_radius);
    c.gripper.clearance = read_or<double>(g["clearance"], c.gripper.clearance);
    c.gripper.max_width = read_or<double>(g["max_width"], c.gripper.max_width);
    c.gripper.max_skew = read_or<double>(g["max_skew"], c.gripper.max_skew);
    c.gripper.max_ridge_skew = read_or<double>(g["max_ridge_skew"], c.gripper.max_ridge_skew);
    c.gripper.regrasp_skew = read_or<double>(g["regrasp_skew"], c.gripper.regrasp_skew);
    c.gripper.max_push = std::max(0.0, read_or<double>(g["max_push"], c.gripper.max_push));
    c.gripper.max_block_width = read_or<double>(g["max_block_width"], c.gripper.max_block_width);
    c.gripper.open_margin = read_or<double>(g["open_margin"], c.gripper.open_margin);
    if (const cv::FileNode op = g["open_pulses"]; !op.empty() && !op.isNone()) {
      // [脉宽, 内缝, 脉宽, 内缝, ...]
      if (!op.isSeq() || op.size() % 2 != 0) throw std::runtime_error("task.gripper.open_pulses 写成 [脉宽, 内缝, 脉宽, 内缝, ...]");
      for (std::size_t k = 0; k + 1 < op.size(); k += 2) {
        const double pulse = static_cast<double>(op[static_cast<int>(k)]);
        const double gap = static_cast<double>(op[static_cast<int>(k + 1)]);
        if (pulse < control::kGripperPulseMin || pulse > control::kGripperPulseMax || gap <= 0) {
          throw std::runtime_error("task.gripper.open_pulses: 脉宽要在 " + std::to_string(control::kGripperPulseMin) +
                                   " ~ " + std::to_string(control::kGripperPulseMax) + " ms, 内缝 > 0");
        }
        c.gripper.open_pulses.push_back({pulse, gap});
      }
    }
    if (const cv::FileNode hs = g["profile_heights"]; !hs.empty() && !hs.isNone()) {
      // profile_heights: [h, ...]; finger_profile: [张开宽度, 指尖低多少, 每个 h 处多伸出多少..., 下一行 ...]
      const cv::FileNode pr = g["finger_profile"];
      if (!hs.isSeq() || hs.size() < 1 || pr.empty() || !pr.isSeq() || pr.size() % (hs.size() + 2) != 0) {
        throw std::runtime_error("task.gripper.finger_profile 每行写 [张开宽度, 指尖低多少, 和 profile_heights 一样多的外伸量]");
      }
      for (std::size_t k = 0; k < hs.size(); ++k) {
        const double h = static_cast<double>(hs[static_cast<int>(k)]);
        if (k > 0 && h <= c.gripper.profile_heights.back()) throw std::runtime_error("task.gripper.profile_heights 要从小到大");
        c.gripper.profile_heights.push_back(h);
      }
      const std::size_t n = hs.size() + 2;
      for (std::size_t r = 0; r < pr.size() / n; ++r) {
        std::vector<double> row;
        for (std::size_t k = 0; k < n; ++k) row.push_back(static_cast<double>(pr[static_cast<int>(r * n + k)]));
        if (!c.gripper.profile.empty() && row[0] <= c.gripper.profile.back()[0]) {
          throw std::runtime_error("task.gripper.finger_profile 按张开宽度从小到大写");
        }
        c.gripper.profile.push_back(std::move(row));
      }
    }
    c.gripper.deep_width = read_or<double>(g["deep_width"], c.gripper.deep_width);
    c.gripper.open_rise = read_or<double>(g["open_rise"], c.gripper.open_rise);
    c.gripper.reach = read_or<int>(g["reach"], c.gripper.reach ? 1 : 0) != 0;
    c.gripper.no_touch = read_or<int>(g["no_touch"], c.gripper.no_touch ? 1 : 0) != 0;
    c.gripper.finger_mount = read_or<double>(g["finger_mount"], c.gripper.finger_mount);
    c.gripper.body_side = read_or<double>(g["body_side"], c.gripper.body_side);
    c.gripper.over_tip = read_or<double>(g["over_tip"], c.gripper.over_tip);
    c.gripper.over_body = read_or<double>(g["over_body"], c.gripper.over_body);
    c.gripper.carry_side = read_or<double>(g["carry_side"], c.gripper.carry_side);
    c.gripper.carry_over = read_or<double>(g["carry_over"], c.gripper.carry_over);
    if (const cv::FileNode bb = g["body_boxes"]; !bb.empty() && !bb.isNone()) {
      if (!bb.isSeq() || bb.size() % 7) throw std::runtime_error("task.gripper.body_boxes: 每 7 个数一个长方体");
      std::vector<double> row;
      for (const auto& n : bb) {
        row.push_back(static_cast<double>(n));
        if (row.size() == 7) c.gripper.body_boxes.push_back(row), row.clear();
      }
    }
    c.gripper.hover_margin = read_or<double>(g["hover_margin"], c.gripper.hover_margin);
    c.gripper.use_roll = read_or<int>(g["use_roll"], c.gripper.use_roll ? 1 : 0) != 0;
    c.gripper.roll_offset = read_or<double>(g["roll_offset"], c.gripper.roll_offset);
    c.gripper.default_roll = read_or<double>(g["default_roll"], c.gripper.default_roll);
    c.gripper.roll_ecc_x = read_or<double>(g["roll_ecc_x"], c.gripper.roll_ecc_x);
    c.gripper.roll_ecc_y = read_or<double>(g["roll_ecc_y"], c.gripper.roll_ecc_y);
  }

  // bins 不写或者写 auto: 自动分格子
  c.bins = Bins(slots);
  if (bins.empty() || bins.isNone() || (bins.isString() && static_cast<std::string>(bins) == "auto")) return c;
  if (!bins.isSeq()) throw std::runtime_error("bins 写 auto (自动分格子), 或者列出每一类放哪一格");
  std::vector<Bin> fixed;
  for (const auto& node : bins) {
    Bin b;
    b.label = read_or<std::string>(node["label"], "");
    b.slot = read_or<int>(node["box"], 0);
    if (b.label.empty() || b.slot < 1 || b.slot > slots) {
      throw std::runtime_error("bins 里每一项都要写 label 和 box (储物盒格号, 1 ~ " + std::to_string(slots) + ")");
    }
    fixed.push_back(b);
  }
  c.bins = Bins(std::move(fixed), slots);
  return c;
}

Sorter::Sorter(control::Gantry& gantry, IEye& eye, SorterConfig config)
    : gantry_(gantry), eye_(eye), cfg_(std::move(config)) {
  if (cfg_.table_z == cfg_.pick.travel_z) {
    throw std::invalid_argument("托盘底面 table_z 和平移高度 travel_z 一样: 分不出哪边是下");
  }
}

void Sorter::park() {
  const control::Position now = gantry_.status().position;
  if (cfg_.gripper.use_roll && (now.z - cfg_.pick.travel_z) * cfg_.down() > 5.0) {
    gantry_.move_to({now.x, now.y, cfg_.pick.travel_z});
  }
  if (cfg_.gripper.use_roll) gantry_.roll(cfg_.gripper.default_roll);
  control::travel(gantry_, cfg_.park, cfg_.pick);
}

void Sorter::prepare() {
  if (prepared_) return;
  log::info("等下位机就绪 (上电后它会自己标定)");
  gantry_.ready();
  open_ = false;

  // 启动安全复位: 无论龙门上次停在什么高度/角度, 先竖直把 Z 抬到最上面 (travel_z), 再在高处回正 Roll 并回到停靠原点
  {
    const control::GantryStatus st0 = gantry_.status();
    if (std::fabs(st0.position.z - cfg_.pick.travel_z) > 0.5) {
      log::info("启动安全复位: 先把 Z 从 ", st0.position.z, " mm 竖直抬回顶部 ", cfg_.pick.travel_z, " mm");
      gantry_.move_to({st0.position.x, st0.position.y, cfg_.pick.travel_z});
    }
    if (cfg_.gripper.use_roll && (st0.roll < 0 || std::fabs(st0.roll - cfg_.gripper.default_roll) > 1.5)) {
      gantry_.roll(cfg_.gripper.default_roll);
    }
    if (distance_xy(st0.position, cfg_.park) > 1.0) {
      log::info("启动安全复位: 高处回停靠原点 ", text(cfg_.park));
      gantry_.move_to({cfg_.park.x, cfg_.park.y, cfg_.pick.travel_z});
    }
  }
  prepared_ = true;
}

void Sorter::go_look() {
  const control::Position now = gantry_.status().position;
  const control::Position* best = &cfg_.park;
  for (const auto& l : cfg_.look) {
    if (distance_xy(now, l) < distance_xy(now, *best)) best = &l;
  }
  if (cfg_.gripper.use_roll && (now.z - cfg_.pick.travel_z) * cfg_.down() > 5.0) {
    gantry_.move_to({now.x, now.y, cfg_.pick.travel_z});
  }
  if (cfg_.gripper.use_roll) gantry_.roll(cfg_.gripper.default_roll);
  control::travel(gantry_, *best, cfg_.pick);
}

void Sorter::approach(const Step& s, const std::vector<Target>& seen, const std::vector<Obstacle>& obstacles) {
  const double down = cfg_.down();
  const Gripper& g = cfg_.gripper;
  const control::Position tr = gantry_.options().travel;
  const auto [shift_x, shift_y] = pad_shift(g, s);
  const double gx = std::clamp(s.target.top.x - shift_x, 0.0, tr.x);
  const double gy = std::clamp(s.target.top.y - shift_y, 0.0, tr.y);
  const double clamped_z = std::clamp(s.grip_z, 0.0, tr.z);
  const control::Position grip{gx, gy, clamped_z};
  const control::Position now0 = gantry_.status().position;
  if (g.use_roll && s.roll >= 0) {
    if ((now0.z - cfg_.pick.travel_z) * down > 5.0) gantry_.move_to({now0.x, now0.y, cfg_.pick.travel_z});
    gantry_.roll(s.roll);
  }
  auto higher = [&](double a, double b) { return (b - a) * down > 0; };  // a 比 b 高
  if (g.open_rise <= 0) {  // 不知道张开的指尖有多高: 老办法
    control::travel(gantry_, grip, cfg_.pick);
    return;
  }
  // 最高的顶面 (包括要夹的这块、认不出来的、看不全的, 还有托盘的墙和凸起)
  double top = cfg_.table_z;
  for (const auto& t : seen) {
    if (higher(t.top.z, top)) top = t.top.z;
  }
  for (const auto& o : obstacles) {
    if (higher(o.top.z, top)) top = o.top.z;
  }
  // 张开的指尖比所有顶面高 hover_margin 时, 龙门的 Z
  double hover = top - down * (g.hover_margin - g.open_rise);
  if (higher(hover, cfg_.pick.travel_z)) hover = cfg_.pick.travel_z;  // 不能比平移高度还高
  const control::Position now = gantry_.status().position;
  if (higher(now.z, hover) || std::fabs(now.z - hover) < 0.01) {
    // 现在已经够高: 斜着直接去。路上 Z 在 now.z 和终点之间, 都不低于 hover (终点低于 hover 时分两段)
    if (higher(grip.z, hover) || std::fabs(grip.z - hover) < 0.01) {
      gantry_.move_to(grip);
    } else {
      gantry_.move_to({grip.x, grip.y, hover});
      gantry_.move_to(grip);
    }
  } else {
    control::travel(gantry_, grip, cfg_.pick);  // 现在比 hover 还低 (不该发生): 先抬起来
  }
}

void Sorter::lift(const control::Position& to) {
  try {
    gantry_.move_to(to);
  } catch (const control::GantryError& e) {
    // 夹着东西往上抬却跟不上轨迹: 手指勾住了托盘墙、压在别的积木上、夹进了缝里。不能重试强拉, 直接停在原地报错
    if (e.reason() == control::GantryError::Reason::Stuck) {
      throw control::GantryError(control::GantryError::Reason::Stuck,
                                 std::string("夹住以后抬不起来, 已经停下 (手指可能勾住了墙或者别的积木, 先人工看一下): ") +
                                     e.what());
    }
    throw;
  }
}

SortReport Sorter::run() {
  SortReport report;
  int misses_in_row = 0;
  Bins bins = cfg_.bins;  // 自动分格子时, 抓的过程中一类一类定下来
  auto tell = [&](SortProgress::Stage stage, auto&& fill) {
    if (!observer_) return;
    SortProgress p;
    p.stage = stage;
    p.report = &report;
    p.bins = &bins;
    fill(p);
    try {
      observer_(p);
    } catch (const std::exception& e) {
      log::warn("显示分拣进度出错 (不影响分拣): ", e.what());
    } catch (...) {
      log::warn("显示分拣进度出错 (不影响分拣)");
    }
  };
  auto tell_step = [&](SortProgress::Stage stage, const Step& s, std::string note = {}) {
    tell(stage, [&](SortProgress& p) {
      p.step = &s;
      p.note = std::move(note);
    });
  };
  // 夹爪判断不了夹没夹到: 上次看过以后抓走的, 下一次看的时候确认它们不在原地、也没滑到旁边
  std::vector<Step> taken;
  std::vector<Target> seen;  // 上次看到的全部
  std::vector<Obstacle> obstacles;  // 上次看到的墙、凸起
  std::vector<Step> queue;   // 上次看完的计划里还没抓的 (按先后)
  // 这一次运行里确认夹到过 (而且之后没再失手): 才敢不看就接着抓。手眼标定偏了时一块块看着试, 早点停下
  bool trusted = false;
  // 没夹到的积木不再试: 同一个姿势再夹多半还是一样, 每夹一次把它推开一点、拧一点,
  // 手指压在积木顶上时 Z 还往下走, 会把夹爪压歪 (真机上发生过)
  std::vector<Target> given_up;
  auto gave_up = [&](const Target& t) {
    return std::any_of(given_up.begin(), given_up.end(), [&](const Target& g) {
      return g.label == t.label && distance_xy(g.top, t.top) < kSameBlock;
    });
  };
  // 拖过的 (见 Step::drag_x): 上一次拖的 (拖之前和打算拖到的样子), 和已经拖到了的 (拖一次还抓不了就不再拖)
  struct Dragged {
    Target from, to;
  };
  std::vector<Dragged> dragged_last;
  std::vector<Target> drag_done;
  // 下一块不用回去看就能抓: 离这一轮抓走的都远, 合拢时也碰不到别人
  auto blind_ok = [&](const Step& next) {
    if (!trusted || next.crowded || !next.target.visible) return false;
    if (cfg_.max_picks > 0 && report.picked >= cfg_.max_picks) return false;
    return std::none_of(taken.begin(), taken.end(),
                        [&](const Step& t) { return distance_xy(t.target.top, next.target.top) < kBlindGap; });
  };

  if (!prepared_) tell(SortProgress::Stage::Waiting, [](SortProgress&) {});
  prepare();

  std::unique_ptr<MpcContext> mpc;
  if (cfg_.use_mpc && gantry_.options().onboard_move && cfg_.down() > 0) {
    mpc = std::make_unique<MpcContext>(cfg_, gantry_);
    log::info("已启用 MPC 轨迹流规划 (roll=", cfg_.gripper.use_roll ? "开" : "关",
              ", z_gap=", cfg_.z_gap.gap, " mm, v_z=", cfg_.mpc_limits.z_vel, " mm/s)");
  }

  auto move_to_look = [&] {
    if (!mpc) {
      go_look();
      return;
    }
    const control::GantryStatus st = gantry_.status();
    if (cfg_.gripper.use_roll && st.position.z > cfg_.pick.travel_z + 5.0) {
      gantry_.move_to({st.position.x, st.position.y, cfg_.pick.travel_z});
    }
    const control::Position now = st.position;
    const control::Position* best = &cfg_.park;
    for (const auto& l : cfg_.look) {
      if (distance_xy(now, l) < distance_xy(now, *best)) best = &l;
    }
    const motion::HeightField field = mpc->build_field(seen, taken, obstacles);
    const motion::Pose goal{best->x, best->y, best->z, cfg_.gripper.default_roll};
    if (!mpc->move(goal, field, mpc->empty_effector(open_), "去拍照点")) go_look();
  };

  auto move_to_park = [&] {
    if (!mpc) {
      park();
      return;
    }
    const control::GantryStatus st = gantry_.status();
    if (cfg_.gripper.use_roll && st.position.z > cfg_.pick.travel_z + 5.0) {
      gantry_.move_to({st.position.x, st.position.y, cfg_.pick.travel_z});
    }
    const motion::HeightField field = mpc->build_field(seen, taken, obstacles);
    const motion::Pose goal{cfg_.park.x, cfg_.park.y, cfg_.park.z, cfg_.gripper.default_roll};
    if (!mpc->move(goal, field, mpc->empty_effector(open_), "回停车点")) park();
  };

  // 下去夹的那一段 (抓和拖一样): 在高处转好 roll、张开到这一块要的宽度、下到夹的位置。
  // wrist: 腕部相机伸缩 (下去的路上按看到的修正位置); 拖的时候不用 (它会往积木中心修, 拖要的就是偏开中心)
  auto descend = [&](Step& s, const Target& key, double& cmd_x, double& cmd_y, double target_roll, IWristEye* wrist) {
    // 严禁在 Z 较低时转动 Roll (否则手指侧扫会把托盘上的积木直接推飞):
    // 必须在高 Z (travel_z 附近) 先把 Roll 转到位, 与张开夹爪和 Z 预换齿面并行完成, 下降全程 Roll 保持不动!
    std::optional<control::Gantry::Pending> pre_roll;
    if (mpc && cfg_.gripper.use_roll) {
      const control::GantryStatus st_now = gantry_.status();
      const bool need_turn = st_now.roll < 0 || std::fabs(st_now.roll - target_roll) > 1.5;
      if (need_turn) {
        if (st_now.position.z > cfg_.pick.travel_z + 5.0) {
          gantry_.move_to({st_now.position.x, st_now.position.y, cfg_.pick.travel_z});
        }
        pre_roll = gantry_.start_roll(target_roll);
      }
    }
    // 下去之前张开到这一块要的宽度 (少张开时手指才下得去; 投放后是全开的, 要再发一次)
    if ((!open_ || open_pulse_ != s.open_pulse) && cfg_.pick.open_before_descend) {
      if (s.open_pulse > 0) log::info("少张开到 ", s.open_gap, " mm (脉宽 ", s.open_pulse, " ms) 再下去");
      if (mpc) {
        auto rel = gantry_.start_release(s.open_pulse);
        mpc->driver.pretake(motion::Flank::Down);
        rel.wait();
      } else {
        gantry_.release(s.open_pulse);  // 夹爪动作要三轴停着
      }
      open_ = true;
      open_pulse_ = s.open_pulse;
    }
    if (pre_roll) pre_roll->wait();
    if (mpc) {
      if (!mpc->approach_with_servo(s, key, cmd_x, cmd_y, target_roll, seen, taken, obstacles, wrist)) {
        // 紧贴邻居/宽积木时 1 段走廊可能被余量拦下: 先 MPC 飞到上方悬停并转好 roll, 再竖直快下
        const motion::HeightField field = mpc->build_field(seen, taken, obstacles);
        const motion::Effector eff = mpc->open_effector(s.open_gap);
        const double hover_z = std::clamp(s.target.top.z - cfg_.gripper.hover_margin, 0.0, s.grip_z);
        if (mpc->move({cmd_x, cmd_y, hover_z, target_roll}, field, eff, "悬停到目标上方")) {
          gantry_.move_to({cmd_x, cmd_y, s.grip_z});
        } else {
          approach(s, seen, obstacles);
        }
      }
    } else {
      approach(s, seen, obstacles);
    }
  };

  while (true) {
    if (queue.empty() || !blind_ok(queue.front())) {
      tell(SortProgress::Stage::Looking, [](SortProgress&) {});
      move_to_look();
      const std::vector<Target> before = std::move(seen);
      seen = eye_.look();
      obstacles = eye_.obstacles();
      Plan p = plan(cfg_, seen, bins, obstacles);

      std::vector<Target> taken_targets;
      for (const auto& t : taken) taken_targets.push_back(t.target);
      // 每一类抓走几块就该少几块: 少得不够 (多出来的) 说明有的没带走, 可能甩到了远处
      std::map<std::string, int> surplus;
      for (const auto& t : seen) ++surplus[t.label];
      for (const auto& t : before) --surplus[t.label];
      for (const auto& t : taken) ++surplus[t.target.label];
      bool stop = false;
      for (const auto& u : taken) {
        const auto still_there = std::find_if(seen.begin(), seen.end(), [&](const Target& t) {
          return t.label == u.target.label && distance_xy(t.top, u.target.top) < kSameBlock;
        });
        std::optional<Target> slid =
            still_there == seen.end() ? slid_out(u.target, taken_targets, before, seen) : std::nullopt;
        bool far = false;
        if (still_there == seen.end() && !slid && surplus[u.target.label] > 0) {
          slid = flung(u.target, taken_targets, before, seen);
          far = slid.has_value();
        }
        if (still_there == seen.end() && !slid) {
          misses_in_row = 0;
          trusted = true;
          continue;
        }
        --surplus[u.target.label];
        std::string why;
        if (slid) {
          // 夹起来以后滑掉了、甩出去了, 落成了别的样子: 照常按新的样子计划 (能抓就再抓, 不能抓会说为什么)
          if (far) {
            log::warn(u.target.label, " 没带走: 这一类没有少, 远处多了一块 ", text(slid->top),
                      ", 多半是夹起来又甩出去了");
            why = "flung";
          } else {
            log::warn(u.target.label, " 没带走: 原地旁边多了一块 ", slid->label.empty() ? "不认识的" : slid->label,
                      " ", text(slid->top), ", 多半是夹起来又滑掉了");
            why = "slid";
          }
        } else {
          log::warn(u.target.label, " 还在原地, 上次没夹到, 这一块不再试");
          given_up.push_back(*still_there);
          why = "still";
        }
        trusted = false;
        --report.picked;
        if (--report.per_label[u.target.label] == 0) report.per_label.erase(u.target.label);
        ++report.missed;
        tell(SortProgress::Stage::Missed, [&](SortProgress& sp) {
          sp.missed = &u.target;
          sp.note = why;
        });
        if (++misses_in_row >= cfg_.max_failures) {
          report.stop_reason = "连续 " + std::to_string(misses_in_row) + " 次没夹到, 先检查手眼标定和 grip_depth";
          report.too_many_misses = true;
          stop = true;
          break;
        }
      }
      taken.clear();
      if (stop) break;
      // 上次拖的: 离打算拖到的地方近 = 拖到了; 还在原地 = 胶垫没夹住它, 不再试 (同一个姿势再拖多半还是一样)
      for (const auto& d : dragged_last) {
        const Target* closest = nullptr;
        for (const auto& t : seen) {
          if (t.label != d.from.label) continue;
          if (!closest || distance_xy(t.top, d.to.top) < distance_xy(closest->top, d.to.top)) closest = &t;
        }
        if (closest && distance_xy(closest->top, d.to.top) < distance_xy(closest->top, d.from.top) &&
            distance_xy(closest->top, d.to.top) < kSameBlock) {
          log::info(d.from.label, " 拖到了 ", text(closest->top));
          drag_done.push_back(*closest);
        } else if (closest && distance_xy(closest->top, d.from.top) < kSameBlock) {
          log::warn(d.from.label, " 拖完还在原地 ", text(closest->top), ": 胶垫没夹住它, 这一块不再试");
          given_up.push_back(*closest);
          tell(SortProgress::Stage::Missed, [&](SortProgress& sp) {
            sp.missed = &d.from;
            sp.note = "drag";
          });
        }
      }
      dragged_last.clear();
      // 放弃了的挪到不抓的里面; 拖过一次了还要拖的也不再拖 (拖到的地方也抓不了, 多半是被旁边的挡着)
      for (auto it = p.steps.begin(); it != p.steps.end();) {
        const bool dragged_before = it->drag() && std::any_of(drag_done.begin(), drag_done.end(), [&](const Target& d) {
          return d.label == it->target.label && distance_xy(d.top, it->target.top) < kSameBlock;
        });
        if (gave_up(it->target)) {
          p.skipped.push_back({it->target, "上次没夹到, 不再试"});
          it = p.steps.erase(it);
        } else if (dragged_before) {
          p.skipped.push_back({it->target, "已经拖过一次, 还是抓不了"});
          it = p.steps.erase(it);
        } else {
          ++it;
        }
      }
      tell(SortProgress::Stage::Planned, [&](SortProgress& sp) {
        sp.seen = &seen;
        sp.plan = &p;
      });
      if (p.steps.empty()) {
        report.left = p.skipped;
        report.stop_reason = p.skipped.empty() ? "托盘上没有积木了"
                                               : "托盘上还有 " + std::to_string(p.skipped.size()) + " 块, 都抓不了";
        for (const auto& k : p.skipped) log::info("不抓 ", k.target.label, " ", text(k.target.top), ": ", k.reason);
        break;
      }
      if (cfg_.max_picks > 0 && report.picked >= cfg_.max_picks) {
        report.stop_reason = "抓够 " + std::to_string(cfg_.max_picks) + " 块了";
        break;
      }
      queue = std::move(p.steps);
    } else {
      log::info("下一块离刚才抓的都远, 不回去看, 直接去抓");
    }

    Step s = queue.front();
    queue.erase(queue.begin());
    const control::Position tr = gantry_.options().travel;
    if (cfg_.down() > 0 && s.grip_z > tr.z) {
      log::info("夹取深度 Z ", s.grip_z, " 超过 Z 行程上限 ", tr.z, ", 自动限幅到 ", tr.z);
      s.grip_z = tr.z;
    }
    const auto [shift_x, shift_y] = pad_shift(cfg_.gripper, s);
    double cmd_x = std::clamp(s.target.top.x - shift_x, 0.0, tr.x);
    double cmd_y = std::clamp(s.target.top.y - shift_y, 0.0, tr.y);
    const Target orig_seen_target = s.target;  // 保留 seen 中的原始坐标, 用于 build_field(exclude) 和 taken 匹配
    if (s.drag()) {
      // 拖 (见 Step::drag_x): 夹住够得着的那一边, 贴着底面直线平移, 松开, 竖直抬起来, 回去重新看
      const double target_roll = (cfg_.gripper.use_roll && s.roll >= 0) ? s.roll : cfg_.gripper.default_roll;
      log::info("拖 ", s.target.label, " 顶面 ", text(s.target.top), ": 夹爪偏开中心 ", text({s.aim_x, s.aim_y, 0}),
                " 夹住一边, 贴着底面挪 ", text({s.drag_x, s.drag_y, 0}), " 再松开",
                s.roll >= 0 ? " (R=" + std::to_string(static_cast<int>(std::lround(s.roll))) + "°)" : "");
      tell_step(SortProgress::Stage::Approaching, s, "drag");
      descend(s, orig_seen_target, cmd_x, cmd_y, target_roll, nullptr);
      tell_step(SortProgress::Stage::Grasping, s, "drag");
      gantry_.grab();
      open_ = false;
      const double to_x = std::clamp(cmd_x + s.drag_x, 0.0, tr.x), to_y = std::clamp(cmd_y + s.drag_y, 0.0, tr.y);
      gantry_.move_to({to_x, to_y, s.grip_z});  // 下位机走直线, Z 不变: 积木一直贴着底面
      gantry_.release(s.open_pulse);            // 只张开到下去时的宽度, 不碰旁边的
      open_ = true;
      open_pulse_ = s.open_pulse;
      lift({to_x, to_y, cfg_.pick.travel_z});
      ++report.dragged;
      Target to = orig_seen_target;
      to.top.x += s.slide_x + to_x - cmd_x;
      to.top.y += s.slide_y + to_y - cmd_y;
      dragged_last.push_back({orig_seen_target, to});
      tell_step(SortProgress::Stage::Dragged, s);
      queue.clear();  // 拖过以后要重新看
      continue;
    }
    const auto& known = bins.assigned();
    if (std::none_of(known.begin(), known.end(), [&](const Bin& b) { return b.label == s.target.label; })) {
      bins.assign(s.target.label, s.bin.slot);
      log::info("新的一类 ", s.target.label, " 放储物盒第 ", s.bin.slot, " 格");
    }
    log::info("抓 ", s.target.label, " 顶面 ", text(s.target.top), ", 下到 Z ", s.grip_z,
              s.roll >= 0 ? ", R=" + std::to_string(static_cast<int>(std::lround(s.roll))) + "°" : "",
              (shift_x != 0 || shift_y != 0) ? " (偏心补偿" + std::string(s.aim_x != 0 || s.aim_y != 0 ? "、偏开中心 " + text({s.aim_x, s.aim_y, 0}) : "") + " -> " + text({cmd_x, cmd_y, s.grip_z}) + ")" : "",
              " -> 储物盒第 ", s.bin.slot, " 格  [还能抓 ", queue.size() + 1, " 块",
              s.frees ? ", 抓走它旁边有 " + std::to_string(s.frees) + " 块好抓了" : "",
              s.crowded ? ", 手指会碰到旁边的 " + s.crowded_by + " (照抓)" : "", "]");
    auto box = gantry_.start_box(s.bin.slot);  // 储物盒和三轴互相独立: 抓的同时转到这一格
    const double target_roll = (cfg_.gripper.use_roll && s.roll >= 0) ? s.roll : cfg_.gripper.default_roll;

    for (int attempt = 0; attempt < 2; ++attempt) {
      tell_step(SortProgress::Stage::Approaching, s);
      descend(s, orig_seen_target, cmd_x, cmd_y, target_roll, wrist_);

      // 若飞近过程中腕部近景俯视改判了积木形状 (如 blue_cylinder -> blue_hexagon), 在送投前并行切换储物盒到正确格号!
      if (s.target.label != orig_seen_target.label) {
        const int new_slot = bins.slot_for(s.target.label);
        if (new_slot > 0 && new_slot != s.bin.slot) {
          const auto& cur_bins = bins.assigned();
          if (std::none_of(cur_bins.begin(), cur_bins.end(),
                           [&](const Bin& b) { return b.label == s.target.label; })) {
            bins.assign(s.target.label, new_slot);
          }
          s.bin = {s.target.label, new_slot};
          log::info("腕部复核改判 ", orig_seen_target.label, " -> ", s.target.label, ", 并行切换储物盒至第 ",
                    s.bin.slot, " 格");
          box.wait();
          box = gantry_.start_box(s.bin.slot);
        }
      }

      tell_step(SortProgress::Stage::Grasping, s);
      if (s.regrasp && attempt == 0) {
        gantry_.grab();
        log::info("斜着放: 第一下已经把它摆正了, 松开再夹一次");
        tell_step(SortProgress::Stage::Grasping, s, "regrasp");
        gantry_.release(s.open_pulse);  // 手指在积木中间: 只张开到计划的宽度
      }
      if (mpc) {
        // 夹爪合拢的同时让 Z 提前换到往上那面齿, 抬升起步零等待
        auto grab = gantry_.start_grab();
        mpc->driver.pretake(motion::Flank::Up);
        grab.wait();
      } else {
        gantry_.grab();
      }
      open_ = false;

      if (mpc) {
        tell_step(SortProgress::Stage::Lifting, s);
        const motion::HeightField field = mpc->build_field(seen, taken, obstacles, &orig_seen_target);
        const motion::Effector eff = mpc->holding_effector(s, s.grip_z);
        // 抬升与送到圆形投放口全程保持当前 target_roll 不旋转!
        // 避免低 Z 时旋转夹爪扫飞旁边/松动积木, 也避免旋转离心把夹住的积木甩脱, 且大幅加快 MPC 规划速度
        const motion::Pose drop_pose{cfg_.drop.x, cfg_.drop.y, cfg_.drop.z, target_roll};
        tell_step(SortProgress::Stage::Dropping, s);
        const int carry_res = mpc->carry_with_grasp_check(s, cmd_x, cmd_y, drop_pose, field, eff, wrist_,
                                                          /*allow_abort=*/attempt == 0);
        if (carry_res < 0) {
          // 腕部相机在中途确认空夹: 立即原地张开并重抓 1 次 (此时腕部视觉伺服会在二次接近时重新锁紧实际位置)
          continue;
        }
        if (carry_res == 0) {
          lift({cmd_x, cmd_y, cfg_.pick.travel_z});
          if (!mpc->move(drop_pose, field, eff, "平移到投放口", true)) {
            control::travel(gantry_, cfg_.drop, cfg_.pick);
          }
        }
        box.wait();
        auto rel = gantry_.start_release();
        mpc->driver.pretake(motion::Flank::Down);
        rel.wait();
      } else {
        tell_step(SortProgress::Stage::Lifting, s);
        lift({cmd_x, cmd_y, cfg_.pick.travel_z});  // 竖直抬起来, 夹着的积木不扫到旁边的
        box.wait();
        tell_step(SortProgress::Stage::Dropping, s);
        control::travel(gantry_, cfg_.drop, cfg_.pick);
        gantry_.release();
      }
      break;
    }
    open_ = true;
    open_pulse_ = 0;  // 投放时是默认全开
    ++report.picked;
    ++report.per_label[s.target.label];
    tell_step(SortProgress::Stage::Dropped, s);
    s.target = orig_seen_target;  // 恢复原始 seen 记录用于下一轮去重/滑脱比对
    taken.push_back(s);
  }
  report.bins = bins.assigned();
  tell(SortProgress::Stage::Parking, [](SortProgress&) {});
  move_to_park();
  return report;
}

}  // namespace vision::task
