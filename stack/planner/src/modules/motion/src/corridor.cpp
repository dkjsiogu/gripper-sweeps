#include "vision/motion/corridor.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace vision::motion {
namespace {

/// 构造过程中的盒子: 区间用剖面的下标, 记住按哪条剖面算高度
struct Seg {
  long i0 = 0, i1 = 0;           // 闭区间 [i0, i1] (剖面下标)
  const Profile* prof = nullptr;
  double level = 0;
  bool roll_fixed = false;
  double roll = 0;
};

double min_over(const Profile& p, long i0, long i1) {
  double m = 1e18;
  for (long i = std::max(0L, i0); i <= std::min(long(p.zmax.size()) - 1, i1); ++i) m = std::min(m, p.zmax[i]);
  return m;
}

/// 剖面 [i0, i1] 切成阶梯: 高低差在 tol 以内的并成一段, 太短的并到前面
std::vector<Seg> staircase(const Profile& p, long i0, long i1, double tol, double min_len) {
  std::vector<Seg> out;
  long i = i0;
  while (i <= i1) {
    const long start = i;
    double m = p.zmax[i];
    long j = i + 1;
    while (j <= i1) {
      const double c = p.zmax[j];
      if ((c < m - tol || c > m + tol) && double(j - start) * p.ds >= min_len) break;
      m = std::min(m, c);
      ++j;
    }
    out.push_back({start, j - 1, &p, m});
    i = j;
  }
  // 最后一段太短: 并到前一段
  if (out.size() >= 2 && double(out.back().i1 - out.back().i0) * p.ds < min_len) {
    Seg last = out.back();
    out.pop_back();
    out.back().i1 = last.i1;
    out.back().level = std::min(out.back().level, last.level);
  }
  return out;
}

}  // namespace

bool Corridor::contains(std::size_t b, double s, double l, double z, double r, double tol, double roll_tol) const {
  if (roll_tol < 0) roll_tol = tol;
  const Box& box = boxes[b];
  if (s < box.s_lo - tol || s > box.s_hi + tol) return false;
  if (std::abs(l) > band + tol) return false;
  if (z > box.z_hi + tol) return false;
  if (box.roll_fixed && std::abs(r - box.roll) > roll_tol) return false;
  return true;
}

Corridor make_corridor(const HeightField& field, const Effector& effector, const Pose& start, const Pose& goal,
                       double zmin, const CorridorParams& P) {
  Corridor c;
  c.p0 = start.xy();
  const Vec2 d = goal.xy() - start.xy();
  c.length = norm(d);
  c.dir = c.length > 1e-9 ? (1.0 / c.length) * d : Vec2{1, 0};
  c.band = P.band;

  const double res = field.res();
  const bool same_roll = start.r == goal.r;
  Profile prof0 = clearance(field, rasterize(effector, start.r, start.r, res, P.margin_xy), start.xy(), goal.xy(),
                            P.band, P.ds, P.margin_z);
  Profile prof1, profsw;
  if (same_roll) {
    prof1 = prof0;
    profsw = prof0;
  } else {
    prof1 = clearance(field, rasterize(effector, goal.r, goal.r, res, P.margin_xy), start.xy(), goal.xy(), P.band,
                      P.ds, P.margin_z);
    profsw = clearance(field, rasterize(effector, start.r, goal.r, res, P.margin_xy), start.xy(), goal.xy(),
                       P.band, P.ds, P.margin_z);
  }
  const long ns = static_cast<long>(prof0.zmax.size());
  // 起点、终点本身算可以 (我们就在那儿; 夹的时候积木底面贴着托盘底, 按余量算会说 "不行")
  prof0.zmax[0] = std::max(prof0.zmax[0], start.z);
  prof1.zmax[ns - 1] = std::max(prof1.zmax[ns - 1], goal.z);
  if (same_roll) {
    prof0.zmax[ns - 1] = std::max(prof0.zmax[ns - 1], goal.z);
    prof1 = prof0;
    profsw = prof0;
  }

  // a: 从起点往前, 起点的深度 (起始 roll) 一直放得下的范围; b: 从终点往回, 终点的深度 (目标 roll) 一直放得下的范围
  long a = 0;
  while (a + 1 < ns && prof0.zmax[a + 1] >= start.z) ++a;
  long b = ns - 1;
  while (b - 1 >= 0 && prof1.zmax[b - 1] >= goal.z) --b;
  // 三段阶梯 (每段按自己的剖面切): 起始 roll 固定 [0, x0] -> 转 roll [x0, x1] -> 目标 roll 固定 [x1, 末尾]
  //   a < b : 中间 [a, b] 两头的深度都放不下 (要先抬再走、走到再下)
  //   a >= b: 两头重叠, roll 不一样就在重叠的 [b, a] 里转; roll 一样就没有中间那段, 在 b 处接上
  // 第一个盒子 ⊂ [0, a] 一定放得下起点, 最后一个 ⊂ [b, 末尾] 一定放得下终点
  long x0, x1;
  if (a < b) {
    x0 = a, x1 = b;
  } else if (same_roll) {
    x0 = x1 = b;
  } else {
    x0 = b, x1 = a;
  }
  const bool has_mid = x0 < x1 || !same_roll;
  std::vector<Seg> segs;
  auto build = [&](double tol) {
    segs.clear();
    auto add = [&](std::vector<Seg> v, bool fixed, double roll) {
      for (auto& g : v) g.roll_fixed = fixed, g.roll = roll;
      segs.insert(segs.end(), v.begin(), v.end());
    };
    add(staircase(prof0, 0, x0, tol, P.min_box), true, start.r);
    if (has_mid) add(staircase(same_roll ? prof0 : profsw, x0, x1, tol, P.min_box), same_roll, start.r);
    add(staircase(prof1, x1, ns - 1, tol, P.min_box), true, goal.r);
  };
  double tol = P.level_tol;
  build(tol);
  while (static_cast<int>(segs.size()) > P.max_boxes && tol < 50) build(tol *= 2);

  // 相邻两段要重叠至少 overlap: 高度更高 (z_hi 更小) 的那一段往对方那边伸, 伸过去的部分按它自己的剖面重新取最小。
  // 第一段不能变得装不下起点、最后一段不能变得装不下终点: 这时候换另一段伸
  const long ov = static_cast<long>(std::ceil(P.overlap / prof0.ds));
  auto extend = [&](std::size_t k, bool right, long need) {
    Seg g = segs[k];
    if (right)
      g.i1 = std::min(ns - 1, g.i1 + need);
    else
      g.i0 = std::max(0L, g.i0 - need);
    g.level = std::min(g.level, min_over(*g.prof, g.i0, g.i1));
    if (k == 0 && g.level < start.z) return false;
    if (k + 1 == segs.size() && g.level < goal.z) return false;
    segs[k] = g;
    return true;
  };
  for (std::size_t k = 0; k + 1 < segs.size(); ++k) {
    const long have = segs[k].i1 - segs[k + 1].i0;  // 重叠了几个采样间隔 (负数 = 中间有空)
    if (have >= ov) continue;
    const long need = ov - have;
    const bool ok = segs[k].level <= segs[k + 1].level ? (extend(k, true, need) || extend(k + 1, false, need))
                                                        : (extend(k + 1, false, need) || extend(k, true, need));
    if (!ok && have < 0) {  // 至少要接上 (共用一个采样点)
      if (!extend(k + 1, false, -have)) extend(k, true, -have);
    }
  }
  // 端点那两段不能因为别人伸过来就变浅到装不下起点/终点 (它们自己不会被别人伸, 只会自己伸, 伸的时候按 min 算过了)
  for (const Seg& s : segs) {
    Box box;
    box.s_lo = std::max(0.0, double(s.i0) * prof0.ds);
    box.s_hi = std::min(c.length, double(s.i1) * prof0.ds);
    box.z_hi = s.level;
    box.roll_fixed = s.roll_fixed;
    box.roll = s.roll;
    c.boxes.push_back(box);
  }
  if (c.boxes.front().z_hi < start.z - 1e-6) {
    std::ostringstream os;
    os << "起点所在的盒子装不下起点的深度 (" << c.boxes.front().z_hi << " < " << start.z << ")";
    c.error = os.str();
    return c;
  }
  for (std::size_t k = 0; k < c.boxes.size(); ++k) {
    if (c.boxes[k].z_hi < zmin) {
      std::ostringstream os;
      os << "路上 s=" << c.boxes[k].s_lo << "~" << c.boxes[k].s_hi << " mm 处有东西, Z 抬到最高 (" << zmin
         << ") 也过不去 (最多只能到 " << c.boxes[k].z_hi << ")";
      c.error = os.str();
      return c;
    }
  }
  return c;
}

}  // namespace vision::motion
