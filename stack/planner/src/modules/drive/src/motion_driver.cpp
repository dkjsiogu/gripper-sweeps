// 执行层: Executor (规划、拼接、按时间出点) + Gantry (TRJ 收发、DONE / FAIL)。后台线程按时间发点; 规划不在这个线程上做
#include "vision/drive/motion_driver.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

namespace vision::drive {

using control::GantryError;
using Reason = control::GantryError::Reason;

namespace {

double seconds(std::chrono::steady_clock::duration d) { return std::chrono::duration<double>(d).count(); }

double ms_since(std::chrono::steady_clock::time_point t) {
  return 1000 * seconds(std::chrono::steady_clock::now() - t);
}

}  // namespace

MotionDriver::MotionDriver(control::Gantry& gantry, const motion::Planner& planner, DriverOptions options)
    : gantry_(gantry), planner_(planner), opt_(options) {
  if (!(opt_.lookahead > 2 * planner_.options().dt && opt_.lookahead < control::kTrjBuffer * planner_.options().dt * 0.8)) {
    throw std::invalid_argument("MotionDriver: lookahead 要在 2 个点 ~ 缓存的 80% 之间 (单片机缓存 32 个点)");
  }
  if (std::abs(planner_.options().dt - control::kTrjDt) > 1e-9) {
    throw std::invalid_argument("MotionDriver: 规划的 dt 要和固件的 TRJ_DT_MS (25 ms) 一样");
  }
  if (!(opt_.period > 0 && opt_.period <= 0.02)) throw std::invalid_argument("MotionDriver: period 要在 0 ~ 20 ms 之间");
  thread_ = std::thread([this] { run(); });
}

MotionDriver::~MotionDriver() {
  {
    std::lock_guard lk(mu_);
    alive_ = false;
    sending_ = false;  // 不再发点: 单片机沿已经收到的轨迹减速停下
  }
  cv_.notify_all();
  thread_.join();
}

control::TrajectoryPoint MotionDriver::to_point(const motion::Knot& k) const {
  using motion::kR;
  using motion::kX;
  using motion::kY;
  using motion::kZ;
  const auto& a = k.state.ax;
  control::TrajectoryPoint p;
  p.index = k.index;
  p.position = {a[kX].p, a[kY].p, a[kZ].p};
  p.velocity = {a[kX].v, a[kY].v, a[kZ].v};
  if (opt_.drive_roll) {
    p.roll = std::clamp(a[kR].p, 0.0, control::kRollRange);  // 规划解在边上可能是 -0.0001 (负数 = 不管 roll)
    p.roll_rate = a[kR].v;
  }
  p.flags = static_cast<std::uint8_t>(((k.flags & motion::kTrjDown) ? control::kTrjDown : 0) |
                                      ((k.flags & motion::kTrjEnd) ? control::kTrjEnd : 0));
  return p;
}

motion::Flank MotionDriver::known_flank() const {
  return gantry_.axes_epoch() == epoch_ ? flank_ : motion::Flank::Unknown;
}

bool MotionDriver::push(const std::vector<motion::Knot>& knots) {
  const int steady = static_cast<int>(std::ceil(opt_.lookahead / planner_.options().dt)) + 1;
  for (const motion::Knot& k : knots) {
    {
      std::lock_guard lk(mu_);
      if (!sending_) return false;  // cancel / 析构
    }
    try {
      const int queued = gantry_.push_trajectory(to_point(k));
      const auto now = Clock::now();
      std::lock_guard lk(mu_);
      ++stats_.points;
      stats_.max_gap = std::max(stats_.max_gap, seconds(now - last_push_));
      last_push_ = now;
      if (k.index > steady) stats_.min_queued = stats_.min_queued < 0 ? queued : std::min(stats_.min_queued, queued);
    } catch (const GantryError& e) {
      std::lock_guard lk(mu_);
      broken_ = e;
      sending_ = false;  // 单片机沿收到的轨迹停下, 回 FAIL TRJ
      return false;
    }
  }
  return true;
}

void MotionDriver::run() {
  std::unique_lock lk(mu_);
  while (alive_) {
    if (!sending_ || pushing_ || !exec_) {
      cv_.wait(lk);
      continue;
    }
    const auto tick = Clock::now();
    const std::vector<motion::Knot> knots = exec_->poll(seconds(tick - origin_));
    if (!knots.empty()) {
      pushing_ = true;
      lk.unlock();
      push(knots);
      lk.lock();
      pushing_ = false;
      cv_.notify_all();
    }
    if (sending_ && exec_->finished()) sending_ = false;  // 最后一个点也发了
    if (sending_) cv_.wait_until(lk, tick + std::chrono::microseconds(std::llround(opt_.period * 1e6)));
  }
}

void MotionDriver::settle_previous() {
  std::optional<control::Gantry::Pending> previous, pre;
  {
    std::unique_lock lk(mu_);
    if (sending_) {
      throw GantryError(Reason::BadArgument, "上一段还在发点 (走着的时候换目标用 retarget, 要停用 cancel)");
    }
    cv_.wait(lk, [&] { return !pushing_; });  // cancel 时正在发的那一批: 等它停下, 免得旧的点跟在新轨迹的第 0 个点后面
    previous.swap(pending_);
    pre.swap(pretake_);
  }
  // 结果不要了 (调用方没等), 只看齿面还知不知道。原地换面在后面 (它的第 0 个点会打断上一段)
  auto settle = [&](std::optional<control::Gantry::Pending>& p, motion::Flank after) {
    if (!p) return;
    bool ok = true;
    try {
      p->wait();
    } catch (const GantryError&) {
      ok = false;
    }
    std::lock_guard lk(mu_);
    flank_ = ok ? after : motion::Flank::Unknown;
  };
  motion::Flank final_flank, pretake_flank;
  {
    std::lock_guard lk(mu_);
    final_flank = final_flank_;
    pretake_flank = pretake_flank_;
  }
  settle(previous, final_flank);
  settle(pre, pretake_flank);
}

bool MotionDriver::start(const motion::Pose& goal, const motion::HeightField& field, const motion::Effector& effector) {
  std::lock_guard pl(plan_mu_);
  settle_previous();
  const control::GantryStatus st = gantry_.status();
  if (st.state != control::GantryState::Ready) {
    throw GantryError(Reason::NotReady, std::string("走轨迹: 下位机") + control::to_string(st.state), st.fault);
  }
  // 从现在的位置、静止开始。编码器在零点/行程边上常有 ±0.05 mm 抖动 (比如标定后停在 -0.01),
  // 稍微超出 limits.lo/hi 时夹回行程内 (仍在固件 kTrjStartTol = 1 mm 容差内), 免得 QP 起点无解。
  // roll 不出力 (不知道角度) 或者不管 roll: 规划里 roll 就停在目标角度不动
  // (不出力时第一个点会让舵机自己转过去, 单片机等 roll 也转完才回 DONE TRJ)
  const motion::Limits& lim = planner_.limits();
  auto clamp_edge = [](double v, double lo, double hi) {
    return (v >= lo - 0.5 && v <= hi + 0.5) ? std::clamp(v, lo, hi) : v;
  };
  motion::Pose p0{clamp_edge(st.position.x, lim.lo.x, lim.hi.x),
                  clamp_edge(st.position.y, lim.lo.y, lim.hi.y),
                  clamp_edge(st.position.z, lim.lo.z, lim.hi.z), goal.r};
  if (opt_.drive_roll && st.roll >= 0) p0.r = clamp_edge(st.roll, lim.lo.r, lim.hi.r);
  motion::Flank flank;
  {
    std::lock_guard lk(mu_);
    flank = known_flank();
  }
  motion::Executor ex(planner_, opt_.lookahead, opt_.gap);
  const auto t0 = Clock::now();
  const bool ok = ex.begin(0, motion::State::rest(p0), goal, field, effector, flank);
  const double plan_ms = ms_since(t0);
  if (!ok) {
    std::lock_guard lk(mu_);
    plan_ = ex.last_plan();
    stats_.plan_ms = plan_ms;
    return false;
  }
  std::vector<motion::Knot> first = ex.poll(0);  // 第 0 个点 ~ lookahead 以内的
  const auto origin = Clock::now();
  control::Gantry::Pending pending = gantry_.start_trajectory(to_point(first.front()));  // 不接受就抛, 什么都没变
  {
    std::lock_guard lk(mu_);
    epoch_ = gantry_.axes_epoch();
    flank_ = motion::Flank::Unknown;  // 走完 (wait) 才知道
    final_flank_ = ex.final_flank();
    plan_ = ex.last_plan();
    exec_.emplace(std::move(ex));
    origin_ = last_push_ = origin;
    pending_ = pending;
    broken_.reset();
    cancelled_ = false;
    stats_ = {};
    stats_.points = 1;
    stats_.dwell = exec_->dwell_steps();
    stats_.plan_ms = plan_ms;
    sending_ = true;
    pushing_ = true;  // 开头这批在这个线程上发, 后台线程先别动
  }
  first.erase(first.begin());
  push(first);
  {
    std::lock_guard lk(mu_);
    pushing_ = false;
    if (exec_->finished()) sending_ = false;
  }
  cv_.notify_all();
  return true;
}

bool MotionDriver::retarget(const motion::Pose& goal, const motion::HeightField& field,
                            const motion::Effector& effector) {
  std::lock_guard pl(plan_mu_);
  const double dt = planner_.options().dt;
  int budget = static_cast<int>(std::ceil(opt_.plan_budget / dt));  // 从几个点以后接
  for (int attempt = 0;; ++attempt) {
    std::optional<motion::Executor> copy;
    {
      std::lock_guard lk(mu_);
      if (!exec_ || !sending_ || broken_ || cancelled_) return false;
      copy.emplace(*exec_);
    }
    // 在这个线程上规划, 后台线程照常发点
    const auto t0 = Clock::now();
    const bool ok = copy->retarget(goal, field, effector, copy->sent() + budget);
    const double plan_ms = ms_since(t0);
    std::lock_guard lk(mu_);
    stats_.plan_ms = plan_ms;
    if (!ok) {
      ++stats_.retarget_misses;
      plan_ = copy->last_plan();
      return false;
    }
    if (exec_ && sending_ && exec_->adopt(*copy)) {
      ++stats_.retargets;
      stats_.splice_delay = exec_->splice_delay();
      final_flank_ = exec_->final_flank();
      plan_ = exec_->last_plan();
      return true;
    }
    // 规划太慢 (比 plan_budget 长), 接的那个点已经发出去了: 按这次用的时间多留一半再试一次
    if (attempt > 0 || !exec_ || !sending_) {
      ++stats_.retarget_misses;
      return false;
    }
    ++stats_.retarget_late;
    budget = std::max(budget, static_cast<int>(std::ceil(1.5 * plan_ms / 1000 / dt)) + 1);
  }
}

void MotionDriver::wait() {
  std::optional<control::Gantry::Pending> p;
  {
    std::lock_guard lk(mu_);
    p.swap(pending_);
  }
  if (!p) return;
  try {
    p->wait();
  } catch (const GantryError& e) {
    std::lock_guard lk(mu_);
    sending_ = false;
    flank_ = motion::Flank::Unknown;
    if (cancelled_) throw GantryError(Reason::Halted, "cancel(): 不再发点, 单片机沿已经收到的轨迹停下了");
    if (broken_) {
      throw GantryError(e.reason(), std::string(e.what()) + " (上位机发点失败: " + broken_->what() + ")", e.fault());
    }
    throw;
  }
  std::lock_guard lk(mu_);
  sending_ = false;
  flank_ = final_flank_;
}

void MotionDriver::pretake(motion::Flank next) {
  if (next == motion::Flank::Unknown) return;
  std::lock_guard pl(plan_mu_);
  settle_previous();
  {
    std::lock_guard lk(mu_);
    if (known_flank() == next) return;
  }
  const control::GantryStatus st = gantry_.status();
  control::TrajectoryPoint p;  // 原地、静止、不管 roll, 只有这一个点 (带结束标志)
  p.position = st.position;
  p.flags = static_cast<std::uint8_t>((next == motion::Flank::Down ? control::kTrjDown : 0) | control::kTrjEnd);
  control::Gantry::Pending pending = gantry_.start_trajectory(p);
  std::lock_guard lk(mu_);
  epoch_ = gantry_.axes_epoch();
  flank_ = motion::Flank::Unknown;
  pretake_ = pending;
  pretake_flank_ = next;
}

void MotionDriver::cancel() {
  std::unique_lock lk(mu_);
  if (sending_) {
    sending_ = false;
    cancelled_ = true;
  }
  cv_.wait(lk, [&] { return !pushing_; });
}

bool MotionDriver::sending() const {
  std::lock_guard lk(mu_);
  return sending_;
}

std::optional<motion::Pose> MotionDriver::pose_at(double ago_s) const {
  std::lock_guard lk(mu_);
  if (!exec_ || !exec_->active()) return std::nullopt;
  const double t = seconds(Clock::now() - origin_) - ago_s;
  return exec_->reference().at(t).pose();
}

double MotionDriver::remaining_s() const {
  std::lock_guard lk(mu_);
  if (!exec_ || !sending_) return 0.0;
  return std::max(0.0, exec_->end_time() - seconds(Clock::now() - origin_));
}

motion::Flank MotionDriver::flank() const {
  std::lock_guard lk(mu_);
  return known_flank();
}

motion::Plan MotionDriver::last_plan() const {
  std::lock_guard lk(mu_);
  return plan_;
}

DriverStats MotionDriver::stats() const {
  std::lock_guard lk(mu_);
  return stats_;
}

motion::Trajectory MotionDriver::reference() const {
  std::lock_guard lk(mu_);
  return exec_ ? exec_->reference() : motion::Trajectory{};
}

}  // namespace vision::drive
