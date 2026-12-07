#include "vision/motion/executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace vision::motion {

namespace {

/// 第 a -> b 这一段 Z 往哪走: +1 往下, -1 往上, 0 不动 (S 曲线起步的第一段只走几微米, 所以先看速度)
int z_direction(const State& a, const State& b) {
  const double v = a.ax[kZ].v + b.ax[kZ].v;
  if (std::abs(v) > 2e-3) return v > 0 ? 1 : -1;
  const double dz = b.ax[kZ].p - a.ax[kZ].p;
  if (std::abs(dz) > 1e-4) return dz > 0 ? 1 : -1;
  return 0;
}

}  // namespace

std::string format_trj(const Knot& k, bool drive_roll) {
  const auto& a = k.state.ax;
  char buf[160];
  std::snprintf(buf, sizeof buf, "TRJ %d %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %d", k.index, a[kX].p, a[kY].p,
                a[kZ].p, drive_roll ? a[kR].p : -1.0, a[kX].v, a[kY].v, a[kZ].v, drive_roll ? a[kR].v : 0.0,
                int(k.flags));
  return buf;
}

std::vector<int> Executor::z_moves() const {
  const std::size_t n = knots_.size();
  std::vector<int> dir(n > 0 ? n - 1 : 0, 0);
  for (std::size_t i = 0; i + 1 < n; ++i) dir[i] = z_direction(knots_[i], knots_[i + 1]);
  // 同一个方向连续走的一段 (中间可以停): 一共走不到 min_move 就当没动
  for (std::size_t i = 0; i < dir.size();) {
    if (dir[i] == 0) {
      ++i;
      continue;
    }
    std::size_t j = i, last = i;
    while (j < dir.size() && dir[j] != -dir[i]) {
      if (dir[j] != 0) last = j;
      ++j;
    }
    if (std::abs(knots_[last + 1].ax[kZ].p - knots_[i].ax[kZ].p) < gap_.min_move)
      for (std::size_t k = i; k <= last; ++k) dir[k] = 0;
    i = last + 1;
  }
  return dir;
}

void Executor::compute_flags() {
  const std::size_t n = knots_.size();
  flags_.assign(n, 0);
  if (n == 0) return;
  const std::vector<int> dir = z_moves();
  // 走完以后贴的面 = 最后一次动的方向; 一直不动 = 现在贴的面 (不知道就当下面那面: 夹/放都是从上往下到位的)
  int next = 0;
  for (std::size_t i = dir.size(); i-- > 0 && next == 0;) next = dir[i];
  if (next == 0) next = start_flank_ == Flank::Up ? -1 : 1;
  // 每个点: 它后面第一次动的方向 (停着的时候就先换到下一次要的那面)
  for (std::size_t i = n; i-- > 0;) {
    if (i < dir.size() && dir[i] != 0) next = dir[i];
    flags_[i] = static_cast<std::uint8_t>((next > 0 ? kTrjDown : 0) | (i + 1 == n ? kTrjEnd : 0));
  }
}

Flank Executor::final_flank() const {
  if (flags_.empty()) return start_flank_;
  return (flags_.back() & kTrjDown) ? Flank::Down : Flank::Up;
}

bool Executor::begin(double now, const State& state, const Pose& goal, const HeightField& field,
                     const Effector& effector, Flank flank) {
  Plan p = planner_.plan(state, goal, field, effector);
  if (!p.ok) {
    plan_ = std::move(p);
    return false;
  }
  t0_ = now;
  knots_ = p.traj.knots;
  sent_ = 0;
  start_flank_ = flank;
  dwell_ = 0;
  splice_delay_ = 0;
  splice_from_ = -1;
  ++revision_;
  // 一开始 Z 要走的方向和现在贴的面不一样 (或者不知道): 先原地等电机空转过间隙。
  // 往上时不等: 夹爪落在参考后面 (偏低) 时 XY 已经开始走了; 往下时不等: 换面拖到快到底, 电机冲过头会把夹爪多带下去
  if (state.at_rest()) {
    int first = 0;
    for (int d : z_moves())
      if (d != 0) {
        first = d;
        break;
      }
    if (first != 0 && flank != (first > 0 ? Flank::Down : Flank::Up)) {
      dwell_ = static_cast<int>(std::ceil((gap_.crossing_time() + gap_.margin) / dt()));
      knots_.insert(knots_.begin(), static_cast<std::size_t>(dwell_), knots_.front());
    }
  }
  compute_flags();
  plan_ = std::move(p);
  return true;
}

bool Executor::retarget(const Pose& goal, const HeightField& field, const Effector& effector, int earliest) {
  if (knots_.empty() || finished()) return false;  // 最后一个点 (带结束标志) 已经发了: 单片机那边这条已经结束
  // 从已经发出去的最后一个点接着 (单片机已经有它了, 它之前的轨迹改不了); 开头换面的原地等待不能缩短
  const int last = static_cast<int>(knots_.size()) - 1;
  const int base = std::min(last, std::max({0, sent_ - 1, dwell_, earliest}));
  int from = base;
  // 走得快、离新目标太近 (或者正往反方向走): 直线刹车都会冲出 "这个点 -> 新目标" 这条线段, 规划不出来 (走廊就是这条线段)。
  // 这时沿原来的轨迹 (它自己在减速, 走廊里检查过不碰) 再多走几个点, 从第一个刹得住的点接上; 最坏走到原来的终点 (停着) 再接
  while (from < last && !brakes_within(knots_[static_cast<std::size_t>(from)], goal, planner_.limits(), dt())) ++from;
  Plan p = planner_.plan(knots_[static_cast<std::size_t>(from)], goal, field, effector);
  for (int extra = 0; !p.ok && extra < 2 && from < last; ++extra) {  // 还不行: 再往后挪 0.1 s 试两次
    from = std::min(last, from + 4);
    p = planner_.plan(knots_[static_cast<std::size_t>(from)], goal, field, effector);
  }
  if (!p.ok) {
    plan_ = std::move(p);
    return false;
  }
  splice_delay_ = from - base;
  splice_from_ = from;
  base_revision_ = revision_++;
  knots_.resize(static_cast<std::size_t>(from) + 1);
  knots_.insert(knots_.end(), p.traj.knots.begin() + 1, p.traj.knots.end());
  compute_flags();  // 已经发出去的点的标志改不了: 新轨迹在拼接点之后的方向如果和原来不一样, 最多晚一个点 (25 ms) 开始换面
  plan_ = std::move(p);
  return true;
}

bool Executor::adopt(const Executor& planned) {
  if (&planned.planner_ != &planner_ || planned.base_revision_ != revision_ || planned.splice_from_ < 0 ||
      sent_ - 1 > planned.splice_from_ || finished()) {
    return false;
  }
  knots_ = planned.knots_;
  flags_ = planned.flags_;
  plan_ = planned.plan_;
  splice_delay_ = planned.splice_delay_;
  splice_from_ = planned.splice_from_;
  revision_ = planned.revision_;
  return true;
}

std::vector<Knot> Executor::poll(double now) {
  std::vector<Knot> out;
  while (sent_ < static_cast<int>(knots_.size()) && t0_ + dt() * sent_ <= now + lookahead_ + 1e-9) {
    const auto i = static_cast<std::size_t>(sent_);
    out.push_back({sent_, t0_ + dt() * sent_, knots_[i], flags_[i]});
    ++sent_;
  }
  return out;
}

namespace {

/// 三次 Hermite (位置、速度) 在 [0, h] 上的第 tau 处: 位置和速度
void hermite(double p0, double v0, double p1, double v1, double h, double tau, double& p, double& v) {
  const double s = tau / h;
  const double h00 = 2 * s * s * s - 3 * s * s + 1, h10 = s * s * s - 2 * s * s + s;
  const double h01 = -2 * s * s * s + 3 * s * s, h11 = s * s * s - s * s;
  p = h00 * p0 + h10 * h * v0 + h01 * p1 + h11 * h * v1;
  const double d00 = (6 * s * s - 6 * s) / h, d10 = 3 * s * s - 4 * s + 1;
  const double d01 = (-6 * s * s + 6 * s) / h, d11 = 3 * s * s - 2 * s;
  v = d00 * p0 + d10 * v0 + d01 * p1 + d11 * v1;
}

}  // namespace

TrackStats simulate_tracking(const Trajectory& ref, const PlantParams& P, double settle) {
  TrackStats st;
  if (ref.knots.empty()) return st;
  const double h = 1.0 / P.rate;
  const double T = ref.duration();
  double motor[kAxes], vel[kAxes];   // 电机侧位置 (Z 经过间隙才到末端)、速度
  double out[kAxes];                 // 末端位置
  for (int i = 0; i < kAxes; ++i) motor[i] = out[i] = ref.knots.front().ax[i].p, vel[i] = 0;
  for (double t = 0; t <= T + settle + 1e-9; t += h) {
    // 参考 (单片机只有点的位置和速度)
    double pr[kAxes], vr[kAxes];
    const double tc = std::min(t, T);
    const std::size_t k = std::min(static_cast<std::size_t>(tc / ref.dt), ref.knots.size() - 1);
    for (int i = 0; i < kAxes; ++i) {
      if (k + 1 >= ref.knots.size()) {
        pr[i] = ref.knots.back().ax[i].p, vr[i] = 0;
      } else {
        const AxisState& a = ref.knots[k].ax[i];
        const AxisState& b = ref.knots[k + 1].ax[i];
        hermite(a.p, a.v, b.p, b.v, ref.dt, tc - double(k) * ref.dt, pr[i], vr[i]);
      }
    }
    for (int i = 0; i < kAxes; ++i) {
      const double err = pr[i] - out[i];  // 末端的误差 (精度看这个)
      if (t <= T) {
        if (std::abs(err) > st.max_err[i]) st.max_err[i] = std::abs(err), st.max_err_t[i] = t;
      } else {
        st.final_err[i] = std::abs(err);
      }
      // 固件: 速度指令 = 前馈 + KP × 位置误差 (电机编码器量的是电机侧); 电机速度一阶跟上
      const double cmd = vr[i] + P.kp * (pr[i] - motor[i]);
      vel[i] += (cmd - vel[i]) * std::min(1.0, h / P.tau[i]);
      motor[i] += vel[i] * h;
      if (i == kZ) {  // 间隙: 末端在 [motor - play/2, motor + play/2] 里被推着走
        out[i] = std::clamp(out[i], motor[i] - P.z_play / 2, motor[i] + P.z_play / 2);
      } else {
        out[i] = motor[i];
      }
    }
  }
  return st;
}

}  // namespace vision::motion
