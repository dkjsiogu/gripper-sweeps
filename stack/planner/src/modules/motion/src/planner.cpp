#include "vision/motion/planner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <sstream>
#include <cstdio>
#include <cstdlib>

#include "ocp_ipm.hpp"

namespace vision::motion {

using detail::OcpQP;
using detail::OcpResult;
using detail::OcpRow;

double scurve_time(double d, double v, double a, double j) {
  d = std::abs(d);
  if (d < 1e-12) return 0;
  if (v * j < a * a) a = std::sqrt(v * j);  // 还没加到最大加速度速度就到上限了
  const double d_full = v * (v / a + a / j);  // 加到 v 再减到 0 走过的距离
  if (d >= d_full) return d / v + v / a + a / j;
  const double vp = (-a * a / j + std::sqrt(a * a * a * a / (j * j) + 4 * a * d)) / 2;  // 到不了 v: 峰值速度
  if (vp >= a * a / j) return 2 * (vp / a + a / j);
  const double vq = std::pow(d * std::sqrt(j) / 2, 2.0 / 3.0);  // 加速度也到不了上限
  return 4 * std::sqrt(vq / j);
}

namespace {

/// 从静止到静止走 d 的最短时间 S 曲线上, 第一次走到 x (0 <= x <= d) 的时刻
double scurve_reach(double d, double v, double a, double j, double x) {
  d = std::abs(d), x = std::clamp(std::abs(x), 0.0, d);
  if (x <= 0 || d < 1e-12) return 0;
  if (v * j < a * a) a = std::sqrt(v * j);
  double Tj, Ta, Tv;  // jerk 段、匀加速段、匀速段的时长
  const double d_full = v * (v / a + a / j);
  if (d >= d_full) {
    Tj = a / j, Ta = v / a - a / j, Tv = (d - d_full) / v;
  } else {
    const double vp = (-a * a / j + std::sqrt(a * a * a * a / (j * j) + 4 * a * d)) / 2;
    if (vp >= a * a / j) {
      Tj = a / j, Ta = vp / a - a / j, Tv = 0;
    } else {
      Tj = std::cbrt(d / (2 * j)), Ta = 0, Tv = 0;
    }
  }
  const double seg_t[7] = {Tj, Ta, Tj, Tv, Tj, Ta, Tj};
  const double seg_j[7] = {j, 0, -j, 0, -j, 0, j};
  double t = 0, p = 0, vel = 0, acc = 0;
  for (int k = 0; k < 7; ++k) {
    const double T = seg_t[k], jj = seg_j[k];
    const double p_end = p + vel * T + acc * T * T / 2 + jj * T * T * T / 6;
    if (p_end >= x) {  // 在这一段里: 二分
      double lo = 0, hi = T;
      for (int it = 0; it < 50; ++it) {
        const double m = 0.5 * (lo + hi);
        (p + vel * m + acc * m * m / 2 + jj * m * m * m / 6 >= x ? hi : lo) = m;
      }
      return t + hi;
    }
    p = p_end, vel += acc * T + jj * T * T / 2, acc += jj * T, t += T;
  }
  return t;
}

using Clock = std::chrono::steady_clock;
constexpr double kInf = 1e30;
// 软约束允许违反多少还算可行 (归一化以后: 速度/加速度/jerk 是上限的 0.01%, 位置是 0.1 µm)。精确罚函数在 "刚好可行" 的问题上
// 会为了目标函数留一点点违反 (前几步的一点 jerk 能让后面的位置差很多, 乘子很大), 太严会把可行的判成不可行
constexpr double kFeasTol = 1e-4;  // 约束允许违反多少 (缩放后的单位, 位置是 mm) 还算可行

struct Lim1 {
  double v, a, j;
};

/// XY 沿方向 t 走时的速度/加速度/jerk 上限 (每个轴的上限 + 两条皮带的上限)
Lim1 along(Vec2 t, const Limits& L) {
  auto f = [&](double mx, double my, double belt) {
    double r = 1e18;
    if (std::abs(t.x) > 1e-9) r = std::min(r, mx / std::abs(t.x));
    if (std::abs(t.y) > 1e-9) r = std::min(r, my / std::abs(t.y));
    if (std::abs(t.x + t.y) > 1e-9) r = std::min(r, belt / std::abs(t.x + t.y));
    if (std::abs(t.x - t.y) > 1e-9) r = std::min(r, belt / std::abs(t.x - t.y));
    return r;
  };
  return {f(L.vmax[kX], L.vmax[kY], L.belt_v), f(L.amax[kX], L.amax[kY], L.belt_a),
          f(L.jmax[kX], L.jmax[kY], L.belt_j)};
}

/// 一个轴从 (p, v, a) 用最大加速度/jerk 尽快停下, 每 dt 一个点 (直到停住)。只用来排初始分配, 不用很精确
std::vector<double> stop_path(double p, double v, double a, double amax, double jmax, double dt) {
  std::vector<double> out{p};
  const int sub = 50;
  const double h = dt / sub;
  for (int k = 0; k < 400; ++k) {
    if (std::abs(v) < 0.05 && std::abs(a) < 2 * jmax * h) break;
    for (int i = 0; i < sub; ++i) {
      const double v_after = v + a * std::abs(a) / (2 * jmax);  // 现在开始把加速度收回 0, 速度会变成多少
      const double a_des = std::abs(v_after) < jmax * h * h ? 0.0 : (v_after > 0 ? -amax : amax);
      const double j = std::clamp((a_des - a) / h, -jmax, jmax);
      p += v * h + a * h * h / 2 + j * h * h * h / 6;
      v += a * h + j * h * h / 2;
      a += j * h;
    }
    out.push_back(p);
  }
  return out;
}

/// 第 k 步要同时在哪些盒子里: [first, last]
std::pair<int, int> box_range(const std::vector<int>& T, int k) {
  int first = 0, last = 0;
  for (int t : T) {
    if (t < k) ++first;
    if (t <= k) ++last;
  }
  return {first, last};
}

/// 三阶积分器 (缩放单位: p, v·dt, a·dt², 输入 j·dt³) 放在状态的 off 位置、输入的 uoff 位置
void add_chain(OcpQP& q, int off, int uoff) {
  const int nx = q.nx, nu = q.nu;
  const double A1[3][3] = {{1, 1, 0.5}, {0, 1, 1}, {0, 0, 1}};
  const double B1[3] = {1.0 / 6, 0.5, 1};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) q.A[(off + i) * nx + off + j] = A1[i][j];
    q.B[(off + i) * nu + uoff] = B1[i];
  }
}

OcpQP make_qp(int nx, int nu, int N) {
  OcpQP q;
  q.nx = nx, q.nu = nu, q.N = N;
  q.A.assign(nx * nx, 0.0);
  q.B.assign(nx * nu, 0.0);
  q.x0.assign(nx, 0.0);
  q.Qd.assign(static_cast<std::size_t>(N + 1) * nx, 0.0);
  q.ql.assign(static_cast<std::size_t>(N + 1) * nx, 0.0);
  q.Rd.assign(static_cast<std::size_t>(N) * nu, 0.0);
  q.rl.assign(static_cast<std::size_t>(N) * nu, 0.0);
  return q;
}

/// 一行约束: stage 的状态 (或输入) 的线性组合 Σ c_i z_i ∈ [lo, hi]
void row(OcpQP& q, int stage, bool input, std::initializer_list<std::pair<int, double>> c, double lo, double hi) {
  OcpRow r;
  r.stage = stage;
  r.input = input;
  for (const auto& [i, v] : c) r.c[i] = v;
  r.lo = lo;
  r.hi = hi;
  q.rows.push_back(r);
}

/// 一组 (XY / Z / roll): 按 (分配 T, 第 n 步到) 建问题; 最后一次可行的解存在 x 里
struct Group {
  bool trivial = false;  // 不用动 (一直停在原地)
  int nx = 0;
  int lower = 1;         // 到达步数的下界
  int solved_n = -1;     // x 是在哪个 (分配, n) 上解出来的
  std::vector<int> solved_T;
  std::function<OcpQP(const std::vector<int>&, int)> build;
  std::vector<double> x;  // (n+1)×nx
  double at(int k, int i) const { return x[static_cast<std::size_t>(k) * nx + i]; }
};

}  // namespace

bool brakes_within(const State& s, const Pose& goal, const Limits& lim, double dt, double tol) {
  const Vec2 v{s.ax[kX].v, s.ax[kY].v}, a{s.ax[kX].a, s.ax[kY].a};
  const double sp = norm(v);
  if (sp < 1e-6) return true;
  const Vec2 u = (1.0 / sp) * v;
  const Vec2 d = goal.xy() - Vec2{s.ax[kX].p, s.ax[kY].p};
  const double L = norm(d);
  const Lim1 lu = along(u, lim);
  const double D = std::abs(stop_path(0, sp, dot(a, u), lu.a, lu.j, dt).back());
  if (L < 1e-9) return D <= tol;
  const double along_goal = D * dot(u, (1.0 / L) * d);
  return along_goal >= -tol && along_goal <= L + tol;
}

Planner::Planner(Limits limits, PlannerOptions options) : lim_(limits), opt_(options) {}

Plan Planner::plan(const State& start, const Pose& goal, const HeightField& field, const Effector& effector) const {
  const auto t_begin = Clock::now();
  Plan out;
  const double dt = opt_.dt;
  const Pose sp = start.pose();

  // ---- 1. 走廊 ----
  const Vec2 d = goal.xy() - sp.xy();
  const double L = norm(d);
  const Vec2 t = L > 1e-9 ? (1.0 / L) * d : Vec2{1, 0};
  const Vec2 nrm{-t.y, t.x};
  CorridorParams cp = opt_.corridor;
  {
    // 正在横着动 (换了目标): 横向停下来要走的距离也要在走廊里。
    // 只按横向自己刹 (v²/2a) 估会太窄: 沿新方向往往也得用满减速才不冲过目标, 皮带 (|ax ± ay| 有上限) 分给横向的就少了,
    // 走廊比实际要偏出去的窄就无解。所以再按 "沿现在的速度方向直线刹停" 估一个 (这样刹一定能做到): 刹车距离 × 和新方向的夹角的正弦
    const Vec2 v{start.ax[kX].v, start.ax[kY].v}, a{start.ax[kX].a, start.ax[kY].a};
    const double vl = std::abs(dot(v, nrm));
    const double al = std::abs(dot(a, nrm));
    const double a_max = std::min(lim_.amax[kX], lim_.amax[kY]);
    double need = vl * vl / (2 * a_max) + vl * al / a_max;
    const double sp_v = norm(v);
    if (sp_v > 1e-6) {
      const Vec2 u = (1.0 / sp_v) * v;
      const Lim1 lu = along(u, lim_);
      const std::vector<double> brake = stop_path(0, sp_v, dot(a, u), lu.a, lu.j, opt_.dt);
      need = std::max(need, std::abs(brake.back()) * std::abs(dot(u, nrm)) + vl * al / a_max);
    }
    cp.band = std::max(cp.band, need + 0.2);
  }
  out.corridor = make_corridor(field, effector, sp, goal, lim_.lo.z, cp);
  out.corridor_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_begin).count();
  if (!out.corridor.ok()) {
    out.error = out.corridor.error;
    return out;
  }
  const Corridor& C = out.corridor;
  const int nb = static_cast<int>(C.boxes.size());

  // ---- 2. 保守的分配 ----
  // 正在动: 先按 "每个轴各自尽快停下" 走, 路过的盒子按顺序换过去; 停下以后一段一段做完: 先抬够、再转、再平移到重叠处。
  // 肯定可行 (只要停下的这一段在走廊里), 后面再把换盒子的步提前
  const Lim1 lxy = along(t, lim_);
  const Lim1 lz{lim_.vmax[kZ], lim_.amax[kZ], lim_.jmax[kZ]};
  const Lim1 lr{lim_.vmax[kR], lim_.amax[kR], lim_.jmax[kR]};
  std::vector<int> T(nb > 0 ? nb - 1 : 0, 0);
  double tt = 0, s_cur = 0, z_cur = sp.z, r_cur = sp.r;
  int cur = 0;
  {
    std::vector<double> path[kAxes];
    std::size_t K = 1;
    for (int i = 0; i < kAxes; ++i) {
      path[i] = stop_path(start.ax[i].p, start.ax[i].v, start.ax[i].a, lim_.amax[i], lim_.jmax[i], dt);
      K = std::max(K, path[i].size());
    }
    for (std::size_t k = 0; k < K; ++k) {
      double q[kAxes];
      for (int i = 0; i < kAxes; ++i) q[i] = path[i][std::min(k, path[i].size() - 1)];
      const Vec2 rel{q[kX] - sp.x, q[kY] - sp.y};
      const double s = dot(rel, t), l = dot(rel, nrm);
      while (cur + 1 < nb && C.contains(cur, s, l, q[kZ], q[kR], 1e-6) && C.contains(cur + 1, s, l, q[kZ], q[kR], 1e-6))
        T[cur++] = static_cast<int>(k);
      s_cur = s, z_cur = q[kZ], r_cur = q[kR];
    }
    tt = double(K - 1) * dt;
  }
  for (int i = cur; i + 1 < nb; ++i) {
    const Box& A = C.boxes[i];
    const Box& B = C.boxes[i + 1];
    const double zt = std::min(A.z_hi, B.z_hi);
    if (z_cur > zt) tt += scurve_time(z_cur - zt, lz.v, lz.a, lz.j), z_cur = zt;
    if (B.roll_fixed && std::abs(r_cur - B.roll) > 1e-9)
      tt += scurve_time(r_cur - B.roll, lr.v, lr.a, lr.j), r_cur = B.roll;
    const double olo = std::max(A.s_lo, B.s_lo), ohi = std::min(A.s_hi, B.s_hi);
    if (s_cur < olo - 1e-9 || s_cur > ohi + 1e-9) {
      const double st = 0.5 * (olo + ohi);
      tt += scurve_time(st - s_cur, lxy.v, lxy.a, lxy.j);
      s_cur = st;
    }
    T[i] = static_cast<int>(std::ceil(tt / dt - 1e-9)) + 1;
    if (i > 0) T[i] = std::max(T[i], T[i - 1]);
  }
  tt += std::max({scurve_time(L - s_cur, lxy.v, lxy.a, lxy.j), scurve_time(goal.z - z_cur, lz.v, lz.a, lz.j),
                  scurve_time(goal.r - r_cur, lr.v, lr.a, lr.j)});
  out.nominal_time = tt;
  // 乐观的分配 (从静止出发时): 每个轴各自最快 —— XY 沿直线全速走到重叠处的时刻、Z 抬到 "到这个盒子为止最高的那层" 的时刻、
  // roll 转到下一个盒子要的角的时刻 —— 取最晚的。经常就可行而且接近最优; 不可行再用上面保守的
  std::vector<int> T_nominal = T, T_opt;
  if (start.at_rest(1e-9, 1e-9) && nb > 1) {
    T_opt.resize(nb - 1);
    double z_need = sp.z, t_prev = 0, ohi_prev = 0;
    for (int i = 0; i + 1 < nb; ++i) {
      const Box& A = C.boxes[i];
      const Box& B = C.boxes[i + 1];
      const double olo = std::max(A.s_lo, B.s_lo), ohi = std::min(A.s_hi, B.s_hi);
      double tk = scurve_reach(L, lxy.v, lxy.a, lxy.j, olo);
      // 上一次换盒子时 XY 在重叠处等过 (等 Z / roll): 从那儿 (静止) 再走到这一个重叠处
      if (i > 0 && olo > ohi_prev && t_prev > scurve_reach(L, lxy.v, lxy.a, lxy.j, ohi_prev) + 1e-9)
        tk = std::max(tk, t_prev + scurve_time(olo - ohi_prev, lxy.v, lxy.a, lxy.j));
      z_need = std::min({z_need, A.z_hi, B.z_hi});
      if (sp.z > z_need) tk = std::max(tk, scurve_time(sp.z - z_need, lz.v, lz.a, lz.j));
      if (B.roll_fixed) tk = std::max(tk, scurve_time(sp.r - B.roll, lr.v, lr.a, lr.j));
      t_prev = tk, ohi_prev = ohi;
      T_opt[i] = static_cast<int>(std::ceil(tk / dt - 1e-9));
      if (i > 0) T_opt[i] = std::max(T_opt[i], T_opt[i - 1]);
    }
    T = T_opt;
  }
  out.nominal_steps = std::max(static_cast<int>(std::ceil(tt / dt)) + 3, T.empty() ? 1 : T.back() + 3);
  const int N_max = std::min(opt_.max_steps, out.nominal_steps + 10);
  if (std::getenv("MOTION_DEBUG")) {
    std::fprintf(stderr, "nb=%d N_max=%d nominal=%d T:", nb, N_max, out.nominal_steps);
    for (int k : T) std::fprintf(stderr, " %d", k);
    std::fprintf(stderr, "\n");
  }

  // ---- 3. 三组最优控制问题 (时域 = n 步, 第 n 步停在终点) ----
  const double dt2 = dt * dt, dt3 = dt2 * dt;
  auto norm_w = [](double dist) { return 1.0 / std::max(dist * dist, 1.0); };
  // jerk 权重按 j_max 归一化: (j^ / j^max)², 再除以步数
  auto jerk_w = [&](double jmax, int n) { return opt_.w_jerk / std::pow(jmax * dt3, 2) / std::max(n, 1); };

  Group gxy, gz, gr;
  // XY: 状态 [s, vs, as, l, vl, al] (s 沿路径, l 横向), 输入 [js, jl]
  {
    const bool xy_still = L < 1e-6 && std::hypot(start.ax[kX].v, start.ax[kY].v) < 1e-9 &&
                          std::hypot(start.ax[kX].a, start.ax[kY].a) < 1e-9;
    gxy.trivial = xy_still;
    gxy.nx = 6;
    const double vs0 = dot({start.ax[kX].v, start.ax[kY].v}, t) * dt;
    const double vl0 = dot({start.ax[kX].v, start.ax[kY].v}, nrm) * dt;
    const double as0 = dot({start.ax[kX].a, start.ax[kY].a}, t) * dt2;
    const double al0 = dot({start.ax[kX].a, start.ax[kY].a}, nrm) * dt2;
    const double tx = t.x, ty = t.y, slack = 0.05;
    const double xlo = lim_.lo.x - sp.x - slack, xhi = lim_.hi.x - sp.x + slack;
    const double ylo = lim_.lo.y - sp.y - slack, yhi = lim_.hi.y - sp.y + slack;
    const double scale[3] = {dt, dt2, dt3};
    const double belt[3] = {lim_.belt_v, lim_.belt_a, lim_.belt_j};
    const double mx[3] = {lim_.vmax[kX], lim_.amax[kX], lim_.jmax[kX]};
    const double my[3] = {lim_.vmax[kY], lim_.amax[kY], lim_.jmax[kY]};
    const double jx = std::min(lim_.jmax[kX], lim_.belt_j);
    const double ws = opt_.w_progress * norm_w(L), wl = opt_.w_progress;
    // deriv = 0 (v)、1 (a) 是状态, 2 (j) 是输入: 皮带 A = X + Y, B = X - Y, 和 X、Y 各自的上限。
    // 每一行除以它的上限 (归一化到 ±1)。速度: 两个轨迹点之间 jerk 不变、速度是二次的, 中间可能比点上大 j·dt²/8, 留出来
    auto coupled = [=](OcpQP& q, int stage, int deriv) {
      const bool input = deriv == 2;
      const int is = input ? 0 : 1 + deriv, il = input ? 1 : 4 + deriv;
      const double m = deriv == 0 ? dt * dt / 8 : 0;
      const double b = (belt[deriv] - m * belt[2]) * scale[deriv];
      const double ax = (mx[deriv] - m * mx[2]) * scale[deriv], ay = (my[deriv] - m * my[2]) * scale[deriv];
      row(q, stage, input, {{is, (tx + ty) / b}, {il, (tx - ty) / b}}, -1, 1);
      row(q, stage, input, {{is, (tx - ty) / b}, {il, -(tx + ty) / b}}, -1, 1);
      row(q, stage, input, {{is, tx / ax}, {il, -ty / ax}}, -1, 1);
      row(q, stage, input, {{is, ty / ay}, {il, tx / ay}}, -1, 1);
    };
    const double vsc = std::min(lim_.vmax[kX], lim_.vmax[kY]) * dt, asc = std::min(lim_.amax[kX], lim_.amax[kY]) * dt2;
    gxy.build = [=, &C](const std::vector<int>& T, int n) {
      OcpQP q = make_qp(6, 2, n);
      add_chain(q, 0, 0);
      add_chain(q, 3, 1);
      q.x0 = {0, vs0, as0, 0, vl0, al0};
      for (int k = 0; k <= n; ++k) {
        q.Qd[k * 6 + 0] = ws, q.ql[k * 6 + 0] = -ws * L;
        q.Qd[k * 6 + 3] = wl;
      }
      const double wj = jerk_w(jx, n);
      for (int k = 0; k < n; ++k) q.Rd[k * 2] = q.Rd[k * 2 + 1] = wj;
      for (int k = 1; k < n; ++k) {
        const auto [f, l] = box_range(T, k);
        double lo = -kInf, hi = kInf;
        for (int b = f; b <= l; ++b) lo = std::max(lo, C.boxes[b].s_lo), hi = std::min(hi, C.boxes[b].s_hi);
        row(q, k, false, {{0, 1}}, lo, hi);
        row(q, k, false, {{3, 1}}, -C.band, C.band);
        row(q, k, false, {{0, tx}, {3, -ty}}, xlo, xhi);  // 行程
        row(q, k, false, {{0, ty}, {3, tx}}, ylo, yhi);
        coupled(q, k, 0);
        coupled(q, k, 1);
      }
      for (int k = 0; k < n; ++k) coupled(q, k, 2);
      row(q, n, false, {{0, 1}}, L, L);
      row(q, n, false, {{3, 1}}, 0, 0);
      for (int i : {1, 4}) row(q, n, false, {{i, 1 / vsc}}, 0, 0);
      for (int i : {2, 5}) row(q, n, false, {{i, 1 / asc}}, 0, 0);
      return q;
    };
  }
  // Z 和 roll: 状态 [p, v, a], 输入 j
  auto make_1d = [&](Group& g, int axis, double goal_p, bool use_boxes) {
    const double p0 = start.ax[axis].p, v0 = start.ax[axis].v * dt, a0 = start.ax[axis].a * dt2;
    // 速度留出两个点之间的超调 j·dt²/8 (同 XY)
    const double vm = (lim_.vmax[axis] - lim_.jmax[axis] * dt2 / 8) * dt, am = lim_.amax[axis] * dt2,
                 jm = lim_.jmax[axis] * dt3;
    const double plo = lim_.lo[axis], phi = lim_.hi[axis];
    bool still = std::abs(goal_p - p0) < 1e-9 && std::abs(v0) < 1e-12 && std::abs(a0) < 1e-12;
    if (still && use_boxes)
      for (const auto& b : C.boxes) still = still && p0 <= b.z_hi;
    if (still && !use_boxes)
      for (const auto& b : C.boxes) still = still && (!b.roll_fixed || std::abs(b.roll - p0) < 1e-9);
    g.trivial = still;
    g.nx = 3;
    const double w = opt_.w_progress * norm_w(goal_p - p0);
    const double jmax = lim_.jmax[axis];
    g.build = [=, &C](const std::vector<int>& T, int n) {
      OcpQP q = make_qp(3, 1, n);
      add_chain(q, 0, 0);
      q.x0 = {p0, v0, a0};
      // 每一步往哪儿靠: 一般是终点; 下一个盒子要更高 (Z) / 要某个 roll 的话, 先往那儿靠 (Z 多靠 0.5 mm, 确实进去)。
      // 这样解会提前满足下一个盒子, 改分配的时候才能把换盒子提前
      for (int k = 0; k <= n; ++k) {
        double target = goal_p;
        if (k < n) {
          const int next = box_range(T, k).second + 1;
          if (next < nb) {
            const Box& nx_box = C.boxes[next];
            if (use_boxes) target = std::min(goal_p, nx_box.z_hi - 0.5);
            if (!use_boxes && nx_box.roll_fixed) target = nx_box.roll;
          }
        }
        q.Qd[k * 3] = w, q.ql[k * 3] = -w * target;
      }
      const double wj = jerk_w(jmax, n);
      for (int k = 0; k < n; ++k) q.Rd[k] = wj;
      for (int k = 1; k < n; ++k) {
        const auto [f, l] = box_range(T, k);
        double lo = plo, hi = phi;
        for (int b = f; b <= l; ++b) {
          if (use_boxes) {
            hi = std::min(hi, C.boxes[b].z_hi);
          } else if (C.boxes[b].roll_fixed) {
            lo = std::max(lo, C.boxes[b].roll), hi = std::min(hi, C.boxes[b].roll);
          }
        }
        row(q, k, false, {{0, 1}}, lo, hi);
        row(q, k, false, {{1, 1 / vm}}, -1, 1);
        row(q, k, false, {{2, 1 / am}}, -1, 1);
      }
      for (int k = 0; k < n; ++k) row(q, k, true, {{0, 1 / jm}}, -1, 1);
      row(q, n, false, {{0, 1}}, goal_p, goal_p);
      row(q, n, false, {{1, 1 / vm}}, 0, 0);
      row(q, n, false, {{2, 1 / am}}, 0, 0);
      return q;
    };
  };
  make_1d(gz, kZ, goal.z, true);
  make_1d(gr, kR, goal.r, false);
  // 每组的下界 (步): 从静止出发时按一维 S 曲线 (XY 沿直线) 算, 正在动就不知道 (1)
  auto at_rest = [&](int i) { return std::abs(start.ax[i].v) < 1e-9 && std::abs(start.ax[i].a) < 1e-9; };
  gxy.lower = at_rest(kX) && at_rest(kY) ? static_cast<int>(0.98 * scurve_time(L, lxy.v, lxy.a, lxy.j) / dt) : 1;
  gz.lower = at_rest(kZ) ? static_cast<int>(scurve_time(goal.z - sp.z, lz.v, lz.a, lz.j) / dt) : 1;
  gr.lower = at_rest(kR) ? static_cast<int>(scurve_time(goal.r - sp.r, lr.v, lr.a, lr.j) / dt) : 1;
  std::vector<Group*> groups = {&gxy, &gz, &gr};
  std::stable_sort(groups.begin(), groups.end(), [](const Group* a, const Group* b) { return a->lower > b->lower; });

  // 第 n 步就到终点时, 分配里晚于 n 的换盒子都挪到 n (终点在那几个盒子里才行, 不在的话就是不可行)
  auto clamp_T = [](std::vector<int> T, int n) {
    for (int& k : T) k = std::min(k, n);
    return T;
  };
  // probe = 只问可不可行 (找到一条满足约束的就停); 否则解到最优, 解存在组里
  auto feasible = [&](Group& g, const std::vector<int>& T, int n, bool probe) {
    if (g.trivial) return true;
    const OcpQP q = g.build(clamp_T(T, n), n);
    const OcpResult r = detail::solve_ocp(q, 60, 1e-10, probe ? kFeasTol : 0);
    ++out.qp_solves;
    out.ipm_iterations += r.iterations;
    if (std::getenv("MOTION_DEBUG"))
      std::fprintf(stderr, "  solve nx=%d n=%d probe=%d it=%d conv=%d viol=%.2e (第 %d 行)%s\n", g.nx, n, int(probe),
                   r.iterations, int(r.converged), r.max_violation, r.worst_row, r.nan ? " NaN!" : "");
    if (!(r.max_violation <= kFeasTol)) return false;  // NaN 也算不可行
    if (!probe) g.x = r.x, g.solved_n = n, g.solved_T = clamp_T(T, n);
    return true;
  };
  // 这一组 >= c 的最小可行步数 (不超过 hi; hi 也不行就返回 -1): 先试 c, 不行就 c+1, c+3, c+7 ... 往上找, 再二分
  auto first_feasible = [&](Group& g, const std::vector<int>& T, int c, int hi) {
    if (g.trivial) return c;
    c = std::min(c, hi);
    if (feasible(g, T, c, true)) return c;
    int lo = c + 1, step = 1, found = -1;
    while (lo <= hi) {
      const int m = std::min(hi, c + step);
      if (feasible(g, T, m, true)) {
        found = m;
        break;
      }
      lo = m + 1;
      step = 2 * step + 1;
    }
    if (found < 0) return -1;
    while (lo < found) {
      const int mid = (lo + found) / 2;
      if (feasible(g, T, mid, true))
        found = mid;
      else
        lo = mid + 1;
    }
    return found;
  };

  // ---- 4. 最短时间 + 改分配 ----
  // 每一轮: 按下界从大到小 (最可能是瓶颈的先), 每组找 >= 当前 n 的最小可行步数, n 取最大 (可行性对 n 单调: 早到了可以停着等)。
  // 然后三组在 n 上解到最优, 看轨迹实际上什么时候已经进了下一个盒子, 把换盒子的步提前 (旧解在新分配下还是可行的, 所以只会更快)
  int n = -1;
  {
    int n_hi = N_max;
    int lower = 1;
    for (const Group* g : groups) lower = std::max(lower, g->lower);
    std::vector<double> saved[3];
    for (int it = 0; it <= opt_.refine_iterations; ++it) {
      int nn = std::min(lower, n_hi);
      bool ok = true;
      for (Group* g : groups) {
        nn = first_feasible(*g, T, nn, n_hi);
        if (nn < 0) {
          ok = false;
          break;
        }
      }
      if (ok)
        for (Group* g : groups) ok = ok && feasible(*g, T, nn, false);
      if (!ok && n < 0 && !T_opt.empty() && T == T_opt) {  // 乐观的分配不行: 换保守的再来
        T = T_nominal;
        T_opt.clear();
        --it;
        continue;
      }
      if (!ok) {
        if (n < 0) {
          std::ostringstream os;
          os << "规划失败: " << N_max << " 步 (" << N_max * dt << " s) 以内到不了 (保守估计要 " << out.nominal_steps
             << " 步)";
          out.error = os.str();
          return out;
        }
        // 这一轮改的分配反而不行 (提前换盒子时容差内的一点点违反): 退回上一轮
        for (int i = 0; i < 3; ++i) groups[i]->x = saved[i], groups[i]->solved_n = n, groups[i]->solved_T = out.transitions;
        if (std::getenv("MOTION_DEBUG")) std::fprintf(stderr, "round %d: 退回上一轮\n", it);
        break;
      }
      const bool improved = n < 0 || nn < n;
      n = nn;
      n_hi = nn;
      T = clamp_T(T, n);
      out.transitions = T;
      for (int i = 0; i < 3; ++i) saved[i] = groups[i]->x;
      auto s_at = [&](int k) { return gxy.trivial ? 0.0 : gxy.at(k, 0); };
      auto l_at = [&](int k) { return gxy.trivial ? 0.0 : gxy.at(k, 3); };
      auto z_at = [&](int k) { return gz.trivial ? sp.z : gz.at(k, 0); };
      auto r_at = [&](int k) { return gr.trivial ? sp.r : gr.at(k, 0); };
      std::vector<int> T2 = T;
      for (int i = 0; i + 1 < nb; ++i) {
        const int floor_k = i == 0 ? 0 : T2[i - 1];
        int k = T2[i];
        while (k - 1 >= floor_k &&
               C.contains(static_cast<std::size_t>(i + 1), s_at(k - 1), l_at(k - 1), z_at(k - 1), r_at(k - 1), 1e-4,
                          1e-2))
          --k;
        T2[i] = k;
      }
      if (std::getenv("MOTION_DEBUG")) {
        std::fprintf(stderr, "round %d: n=%d T2:", it, n);
        for (int k : T2) std::fprintf(stderr, " %d", k);
        std::fprintf(stderr, "\n");
      }
      if (T2 == T || !improved || n <= lower) break;  // 分配不变 / 这一轮没变快 / 已经到下界了
      T = T2;
      ++out.iterations;
    }
  }
  // ---- 5. 取出轨迹 (最后一轮在 (分配, n) 上解到最优的解; 改了分配但没再解的话再解一遍) ----
  for (Group* g : groups)
    if (!g->trivial && (g->solved_n != n || g->solved_T != out.transitions)) feasible(*g, out.transitions, n, false);
  Trajectory& tr = out.traj;
  tr.dt = dt;
  tr.knots.resize(static_cast<std::size_t>(n) + 1);
  for (int k = 0; k <= n; ++k) {
    State st;
    if (!gxy.trivial) {
      const Vec2 p = C.xy(gxy.at(k, 0), gxy.at(k, 3));
      const double vs = gxy.at(k, 1) / dt, vl = gxy.at(k, 4) / dt;
      const double as = gxy.at(k, 2) / dt2, al = gxy.at(k, 5) / dt2;
      st.ax[kX] = {p.x, t.x * vs + nrm.x * vl, t.x * as + nrm.x * al};
      st.ax[kY] = {p.y, t.y * vs + nrm.y * vl, t.y * as + nrm.y * al};
    } else {
      st.ax[kX].p = sp.x, st.ax[kY].p = sp.y;
    }
    if (!gz.trivial)
      st.ax[kZ] = {gz.at(k, 0), gz.at(k, 1) / dt, gz.at(k, 2) / dt2};
    else
      st.ax[kZ].p = sp.z;
    if (!gr.trivial)
      st.ax[kR] = {gr.at(k, 0), gr.at(k, 1) / dt, gr.at(k, 2) / dt2};
    else
      st.ax[kR].p = sp.r;
    tr.knots[static_cast<std::size_t>(k)] = st;
  }
  tr.knots.front() = start;
  tr.knots.back() = State::rest(goal);
  // 最后把关: 每个点都是有限数、在分配的盒子里、不超限 (解的容差以外的违反就是求解器出了问题, 不能发出去)
  for (int k = 1; k < n; ++k) {
    const State& st = tr.knots[static_cast<std::size_t>(k)];
    bool ok = true;
    for (int i = 0; i < kAxes; ++i) {
      ok = ok && std::isfinite(st.ax[i].p) && std::isfinite(st.ax[i].v) && std::isfinite(st.ax[i].a);
      ok = ok && std::abs(st.ax[i].v) <= lim_.vmax[i] * 1.001 + 1e-6 && std::abs(st.ax[i].a) <= lim_.amax[i] * 1.001 + 1e-6;
    }
    const Vec2 rel{st.ax[kX].p - sp.x, st.ax[kY].p - sp.y};
    const auto [f, l] = box_range(out.transitions, k);
    for (int b = f; b <= l && ok; ++b)
      ok = C.contains(static_cast<std::size_t>(b), dot(rel, t), dot(rel, nrm), st.ax[kZ].p, st.ax[kR].p, 1e-3);
    if (!ok) {
      std::ostringstream os;
      os << "规划失败: 解出来的第 " << k << " 步不对 (超限 / 出了走廊 / 不是有限数), 不发";
      out.error = os.str();
      out.traj.knots.clear();
      return out;
    }
  }
  out.steps = n;
  out.ok = true;
  out.plan_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_begin).count();
  return out;
}

}  // namespace vision::motion
