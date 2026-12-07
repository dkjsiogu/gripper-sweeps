// 抓取计划: 哪些积木能抓、先抓哪块、放哪一格 (以及带 roll 旋转轴时的最优抓取角)。规则见 sorter.hpp 开头

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "reach.hpp"
#include "vision/core/logger.hpp"
#include "vision/task/sorter.hpp"

namespace vision::task {
namespace {

/// 两块积木的轮廓离得比这个近 (mm) 就算紧挨着 (抓走一块, 另一块可能就能抓了)
constexpr double kTouching = 5;
constexpr double kPi = 3.14159265358979323846;
/// 墙、凸起比夹的时候的指尖低不了这么多就算会碰到 (手眼标定的 Z 差几毫米, 深度量的高度也差 1~2 mm)
constexpr double kTipMargin = 3;
/// 手指扫过的地方至少有这么多个障碍点才算真有东西 (一两个点可能是深度噪声)
constexpr int kObstaclePoints = 4;
/// 不可靠的邻块 (看不全的、两块连成一块的、顶上有棱的: 侧躺的圆柱、三角块底下比量到的顶面宽) 手指要多躲开这么多 (mm),
/// 避免下压或抬起时刮带侧躺圆柱等端头
constexpr double kUnsureMargin = 3;
/// 顶面长比宽大这么多倍算细长 (和识别器找棱时一样: 实测三角块 2.3, 方块 1.2)。
/// 细长、又比自己的高还窄的是躺着的 (圆柱、三棱柱、六棱柱侧躺): 截面中间鼓出来, 相机从剪影求出的顶面比底下窄
/// (例如侧躺圆柱底面每边宽出约 3 mm)。识别器的棱常常找不出来
/// (顶面本身就窄)。按 body() 加宽, 也算轮廓不可靠 (kUnsureMargin)
constexpr double kElongated = 1.6;
/// 龙门行程边上允许的误差 (mm): Gantry::move_to 把行程外 0.5 mm 以内的目标夹回行程里
constexpr double kTravelTol = 0.3;
/// 沿合拢方向把积木推这么多 (mm) 以内, 和识别、手眼的误差差不多。max_push 配得比这个大就是 "偏开中心夹":
/// 沿合拢方向每 1 mm 一档 (不然只试半个、一个 max_push), 拖的时候也能偏; 偏得超过这个数时合拢会把积木推出去一段,
/// 推到的地方要空着
constexpr double kSmallPush = 3;

struct P {
  double x = 0, y = 0;
};

/// 顶面轮廓 (X/Y)。不知道轮廓的当成一个点
std::vector<P> outline(const Target& t) {
  std::vector<P> out;
  for (const auto& p : t.footprint) out.push_back({p.x, p.y});
  if (out.empty()) out.push_back({t.top.x, t.top.y});
  return out;
}

/// 两个凸多边形 (也可以是一条线段或一个点) 在 axis 方向上的投影分得开
bool separated_along(const std::vector<P>& a, const std::vector<P>& b, P axis) {
  auto span = [&](const std::vector<P>& poly) {
    double lo = std::numeric_limits<double>::max(), hi = -lo;
    for (const auto& p : poly) {
      const double d = p.x * axis.x + p.y * axis.y;
      lo = std::min(lo, d);
      hi = std::max(hi, d);
    }
    return std::pair<double, double>{lo, hi};
  };
  const auto [alo, ahi] = span(a);
  const auto [blo, bhi] = span(b);
  return ahi < blo || bhi < alo;
}

/// 两个凸多边形有没有重叠 (分离轴定理: 找不到一个方向把它们分开, 就是重叠)
bool overlaps(const std::vector<P>& a, const std::vector<P>& b) {
  for (const auto* poly : {&a, &b}) {
    const std::size_t n = poly->size();
    if (n < 2) continue;
    for (std::size_t i = 0; i < n; ++i) {
      const P p = (*poly)[i], q = (*poly)[(i + 1) % n];
      if (separated_along(a, b, {q.y - p.y, p.x - q.x})) return false;
    }
  }
  // 两个都是点: 上面没有可试的方向
  if (a.size() < 2 && b.size() < 2) return std::hypot(a[0].x - b[0].x, a[0].y - b[0].y) < 1e-9;
  return !separated_along(a, b, {1, 0}) && !separated_along(a, b, {0, 1});
}

double point_to_segment(P p, P a, P b) {
  const double dx = b.x - a.x, dy = b.y - a.y, len2 = dx * dx + dy * dy;
  const double t = len2 > 0 ? std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0.0, 1.0) : 0.0;
  return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

/// 两个凸多边形之间最近的距离 (重叠时为 0)
double gap(const std::vector<P>& a, const std::vector<P>& b) {
  if (overlaps(a, b)) return 0;
  double best = std::numeric_limits<double>::max();
  for (int pass = 0; pass < 2; ++pass) {
    const auto& from = pass ? b : a;
    const auto& to = pass ? a : b;
    for (const auto& p : from) {
      for (std::size_t i = 0; i < to.size(); ++i) best = std::min(best, point_to_segment(p, to[i], to[(i + 1) % to.size()]));
    }
  }
  return best;
}

/// 两根手指占的地方 (每边再加上 clearance), 沿合拢方向 phi_rad 从离中心 in 到 open/2 + finger。
/// in = open/2: 张开着往下走时; in = 积木半宽: 合拢时手指一边往里一边往下摆, 一直摆到碰到积木, 中间都会扫到
/// open: 这一次张开多宽 (两指内侧, 见 Gripper::open_pulses); extra: 在 clearance 之外再多躲开多少;
/// flare: 外侧再多算多少 (手指上半截往外撇出来的, 见 Gripper::flare: 按旁边的东西比指尖高多少算)
std::vector<std::vector<P>> fingers(const Gripper& g, double open, double x, double y, double in, double phi_rad,
                                    double extra = 0, double flare = 0) {
  in = std::min(in, open / 2) - g.clearance * 0.5 - extra;
  const double out = open / 2 + g.finger + g.clearance + extra + flare;
  const double side = g.finger_width / 2 + g.clearance + extra;
  const double c = std::cos(phi_rad), s = std::sin(phi_rad);
  auto box = [&](double u0, double u1) -> std::vector<P> {
    auto pt = [&](double u, double v) -> P { return {x + u * c - v * s, y + u * s + v * c}; };
    return {pt(u0, -side), pt(u1, -side), pt(u1, side), pt(u0, side)};
  };
  return {box(in, out), box(-out, -in)};
}

/// 凸包 (逆时针; Andrew 单调链)。少于 3 个点原样返回
std::vector<P> hull(std::vector<P> pts) {
  if (pts.size() < 3) return pts;
  std::sort(pts.begin(), pts.end(), [](const P& a, const P& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
  auto cross = [](const P& o, const P& a, const P& b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); };
  std::vector<P> h(2 * pts.size());
  std::size_t k = 0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    while (k >= 2 && cross(h[k - 2], h[k - 1], pts[i]) <= 0) --k;
    h[k++] = pts[i];
  }
  for (std::size_t i = pts.size() - 1, t = k + 1; i-- > 0;) {
    while (k >= t && cross(h[k - 2], h[k - 1], pts[i]) <= 0) --k;
    h[k++] = pts[i];
  }
  h.resize(k - 1);
  return h;
}

/// 凸多边形 poly 沿 (dx, dy) 平移一路扫过的地方 (平移前后合起来的凸包)
std::vector<P> swept(const std::vector<P>& poly, double dx, double dy) {
  std::vector<P> all = poly;
  for (const auto& p : poly) all.push_back({p.x + dx, p.y + dy});
  return hull(std::move(all));
}

/// 点在凸多边形 (逆时针) 里面 (边上也算)
bool inside(const std::vector<P>& poly, P p) {
  if (poly.size() < 3) return false;
  for (std::size_t i = 0; i < poly.size(); ++i) {
    const P a = poly[i], b = poly[(i + 1) % poly.size()];
    if ((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) < 0) return false;
  }
  return true;
}

/// 沿 phi_rad 方向, 多边形相对 (cx, cy) 从哪到哪
std::pair<double, double> span_along(const std::vector<P>& poly, double phi_rad, double cx, double cy) {
  const double c = std::cos(phi_rad), s = std::sin(phi_rad);
  double lo = std::numeric_limits<double>::max(), hi = -lo;
  for (const auto& p : poly) {
    const double d = (p.x - cx) * c + (p.y - cy) * s;
    lo = std::min(lo, d);
    hi = std::max(hi, d);
  }
  return {lo, hi};
}

/// 凸多边形在两根手指之间 (中点 (cx, cy), 沿 phi_rad 合拢, 手指半宽 half) 的那部分, 沿合拢方向相对中点从哪到哪。
/// 一点都不在里面时返回的 first > second
std::pair<double, double> pinched_span(std::vector<P> poly, double phi_rad, double cx, double cy, double half) {
  const double c = std::cos(phi_rad), s = std::sin(phi_rad);
  for (const double side : {1.0, -1.0}) {  // 依次裁掉手指两侧以外的部分
    auto beyond = [&](P p) { return side * (-(p.x - cx) * s + (p.y - cy) * c) - half; };
    std::vector<P> out;
    for (std::size_t i = 0; i < poly.size(); ++i) {
      const P a = poly[i], b = poly[(i + 1) % poly.size()];
      const double da = beyond(a), db = beyond(b);
      if (da <= 0) out.push_back(a);
      if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
        const double k = da / (da - db);
        out.push_back({a.x + k * (b.x - a.x), a.y + k * (b.y - a.y)});
      }
    }
    poly = std::move(out);
  }
  if (poly.empty()) return {1.0, 0.0};
  return span_along(poly, phi_rad, cx, cy);
}

/// 沿夹爪合拢方向 phi_rad 有多宽
double extent(const std::vector<P>& poly, double phi_rad) {
  const double c = std::cos(phi_rad), s = std::sin(phi_rad);
  double lo = std::numeric_limits<double>::max(), hi = -lo;
  for (const auto& p : poly) {
    const double d = p.x * c + p.y * s;
    lo = std::min(lo, d);
    hi = std::max(hi, d);
  }
  return hi - lo;
}

/// 多边形的最小外接矩形
struct Mbr {
  bool valid = false;
  bool rectangular = false;
  bool square = false;
  double angle = 0;  ///< 第一条边的方向 (rad, 对应跨度 w)
  double w = 0;
  double h = 0;
};

Mbr min_bounding_rect(const std::vector<P>& poly) {
  Mbr m;
  if (poly.size() < 3) return m;
  double best_area = std::numeric_limits<double>::max();
  for (std::size_t i = 0; i < poly.size(); ++i) {
    const P a = poly[i], b = poly[(i + 1) % poly.size()];
    if (std::hypot(b.x - a.x, b.y - a.y) < 1e-6) continue;
    const double ang = std::atan2(b.y - a.y, b.x - a.x);
    const double c = std::cos(ang), s = std::sin(ang);
    double u0 = std::numeric_limits<double>::max(), u1 = -u0, v0 = u0, v1 = -u0;
    for (const auto& p : poly) {
      const double u = p.x * c + p.y * s, v = -p.x * s + p.y * c;
      u0 = std::min(u0, u), u1 = std::max(u1, u), v0 = std::min(v0, v), v1 = std::max(v1, v);
    }
    const double a_rect = (u1 - u0) * (v1 - v0);
    if (a_rect < best_area) {
      best_area = a_rect;
      m.angle = ang;
      m.w = u1 - u0;
      m.h = v1 - v0;
      m.valid = true;
    }
  }
  if (!m.valid) return m;
  double area = 0;  // 多边形面积 (鞋带公式)
  for (std::size_t i = 0; i < poly.size(); ++i) {
    const P a = poly[i], b = poly[(i + 1) % poly.size()];
    area += a.x * b.y - b.x * a.y;
  }
  area = std::fabs(area) / 2;
  m.rectangular = best_area > 0 && area / best_area > 0.85;
  if (m.rectangular) m.square = std::max(m.w, m.h) < 1.25 * std::min(m.w, m.h);
  return m;
}

/// 积木底下占的地方。识别器给的轮廓是 "竖直的柱体" 模型求的顶面, 方块、长条、竖着的柱子底下就是这么大;
/// 躺着的 (顶面细长、比自己的高还窄, 见 kElongated) 截面中间鼓出来, 底下比它宽: 按侧躺的圆柱算 (直径 = 高),
/// 轮廓横着 (垂直于长边) 往两边各挪 (高 - 宽) / 2 取凸包: 横着和高一样宽, 两头的端面 (竖直的) 不动。
/// 截面是六边形、三角形的还要更宽一点 (正六棱柱 1.15 倍高), 那一点由 kUnsureMargin 躲开。
/// 宽和高都是量的 (各差 1 mm 左右): 侧面竖直、宽和高差不多的 (平放的平行四边形块) 也会被当成躺着的, 只多算 1 mm 以内。
/// lying: 是不是躺着的
std::vector<P> body(const std::vector<P>& poly, double height, bool& lying) {
  lying = false;
  if (poly.size() < 3 || height <= 0) return poly;
  double best = std::numeric_limits<double>::max(), c = 1, s = 0, u0 = 0, u1 = 0, v0 = 0, v1 = 0;
  for (std::size_t i = 0; i < poly.size(); ++i) {
    const P a = poly[i], b = poly[(i + 1) % poly.size()];
    if (std::hypot(b.x - a.x, b.y - a.y) < 1e-6) continue;
    const double ang = std::atan2(b.y - a.y, b.x - a.x);
    const double ci = std::cos(ang), si = std::sin(ang);
    double lo_u = std::numeric_limits<double>::max(), hi_u = -lo_u, lo_v = lo_u, hi_v = -lo_u;
    for (const auto& p : poly) {
      const double u = p.x * ci + p.y * si, v = -p.x * si + p.y * ci;
      lo_u = std::min(lo_u, u), hi_u = std::max(hi_u, u), lo_v = std::min(lo_v, v), hi_v = std::max(hi_v, v);
    }
    if ((hi_u - lo_u) * (hi_v - lo_v) < best) {
      best = (hi_u - lo_u) * (hi_v - lo_v);
      c = ci, s = si, u0 = lo_u, u1 = hi_u, v0 = lo_v, v1 = hi_v;
    }
  }
  if (best == std::numeric_limits<double>::max()) return poly;
  const double du = u1 - u0, dv = v1 - v0;
  const double narrow = std::min(du, dv), wide = std::max(du, dv);
  if (!(wide > kElongated * narrow && narrow < height)) return poly;
  lying = true;
  const double d = (height - narrow) / 2;
  const P n = du < dv ? P{c, s} : P{-s, c};  // 窄的方向
  std::vector<P> both;
  for (const auto& p : poly) {
    both.push_back({p.x + d * n.x, p.y + d * n.y});
    both.push_back({p.x - d * n.x, p.y - d * n.y});
  }
  return hull(both);
}

/// 夹的时候积木的哪两个面对着手指: 斜了多少度 (0 = 正对), 这两个面隔多远
struct Grasp {
  bool rectangular = false;  ///< 顶面像长方形 (填满它的最小外接矩形); 圆的、六边形的不算斜不斜
  bool square = false;       ///< 长方形里接近正方形的 (长宽比 < 1.25): 斜着也夹得住, 手指合拢时会把它摆正
  double skew = 0;           ///< 度, 0 ~ 45
  double width = 0;          ///< 沿手指合拢方向夹住的宽度 (长方形: 那一对面的距离; 其它: 投影宽度)
};

Grasp grasp(const std::vector<P>& poly, const Mbr& m, double phi_rad) {
  Grasp out;
  out.width = extent(poly, phi_rad);
  if (!m.valid || !m.rectangular) return out;
  out.rectangular = true;
  out.square = m.square;
  // 两对面: 法向沿 m.angle (面距 m.w) 和沿 m.angle + 90 度 (面距 m.h)。挑和合拢方向夹角小的那对
  auto off = [&](double normal) {
    double d = std::fmod(std::fabs(normal - phi_rad), kPi);
    return std::min(d, kPi - d) * 180 / kPi;  // 0 ~ 90
  };
  const double s1 = off(m.angle), s2 = off(m.angle + kPi / 2);
  out.skew = std::min(s1, s2);
  if (out.square) return out;  // 宽度按投影 (斜着时先碰到两个角)
  out.width = s1 <= s2 ? m.w : m.h;
  return out;
}

/// 顶上的棱和手指合拢方向 phi_rad 差多少度 (0 ~ 90, 0 = 顺着棱夹两头的端面)。没有棱返回 -1
double ridge_skew(const Target& t, double phi_rad) {
  if (t.ridge.size() < 2) return -1;
  const double dx = t.ridge[1].x - t.ridge[0].x, dy = t.ridge[1].y - t.ridge[0].y;
  const double len = std::hypot(dx, dy);
  if (len < 1e-6) return -1;
  const double along = std::fabs(dx * std::cos(phi_rad) + dy * std::sin(phi_rad)) / len;
  return std::acos(std::min(1.0, along)) * 180 / kPi;
}

/// 把目标合拢方向 phi_deg 折算成舵机角度 R ∈ [0, 180] (0° 与 180° 等价时优先离 default_roll 近的一端)
double phi_to_roll(double phi_deg, double roll_offset, double default_roll) {
  double r = std::fmod(phi_deg + roll_offset, 180.0);
  if (r < 0) r += 180.0;
  if (r < 1e-6 && std::fabs(180.0 - default_roll) < std::fabs(0.0 - default_roll)) r = 180.0;
  return std::clamp(r, 0.0, 180.0);
}

template <typename... A>
std::string text(const char* format, A... a) {
  char buf[256];
  std::snprintf(buf, sizeof buf, format, static_cast<double>(a)...);
  return buf;
}

double distance_xy(const control::Position& a, const control::Position& b) { return std::hypot(a.x - b.x, a.y - b.y); }

/// 夹的时候 (合拢以后) 指尖离这块积木底下的托盘底面多高 (mm)。托盘底面不平, 知道积木多高时按它自己的底面算
double tip_above_floor(const SorterConfig& cfg, const Target& t, double grip_z) {
  const double down = cfg.down();
  if (t.height > 0) return t.height - (grip_z - t.top.z) * down;
  return (cfg.table_z - grip_z) * down;
}

/// 手指 (张开往下走、再摆着合拢) 扫过的地方伸到托盘墙外面, 而且指尖比墙低: 返回原因, 不碰返回空。
/// 手指压在墙顶上、或者卡在墙和积木中间, 抬不起来 (真机上这样把夹爪拽掉过)
/// (x, y): 夹爪中点 (一般就是积木顶面中心, 偏开中心夹时不是)
std::string touches_wall(const SorterConfig& cfg, double open, double x, double y, double tip, double phi_rad) {
  const Gripper& g = cfg.gripper;
  tip -= g.tip_drop(open);  // 张开 (或者合拢在积木上) 时指尖比合拢时低
  if (cfg.tray.empty() || open <= 0 || tip > cfg.wall_height + kTipMargin) return {};
  const Area& w = cfg.tray;
  double over = 0;  // 伸出墙外最多的那一点
  for (const auto& f : fingers(g, open, x, y, open / 2, phi_rad, 0, g.flare(open, cfg.wall_height - tip))) {
    for (const auto& p : f) over = std::max({over, w.x0 - p.x, p.x - w.x1, w.y0 - p.y, p.y - w.y1});
  }
  if (over <= 1e-6) return {};  // 手指正好顶到墙边: 浮点误差不算伸出去
  return text("贴着托盘的墙: 张开的手指伸到墙外 %.0f mm (算上留的 %.0f mm), 夹的时候指尖离底面 %.0f mm, "
              "比墙 (%.0f mm) 低, 会压到墙上",
              over, g.clearance, tip, cfg.wall_height);
}

/// 手指扫过的地方 (张开时到合拢碰到积木) 有眼睛看到的、比指尖还高的障碍 (墙、凸起): 返回原因。
/// (x, y): 夹爪中点; half: 合拢时手指离夹爪中点多近就碰到积木
std::string hits_obstacle(const SorterConfig& cfg, double open, double x, double y, double half, double tip,
                          const std::vector<const Obstacle*>& obstacles, double phi_rad) {
  const Gripper& g = cfg.gripper;
  if (obstacles.empty() || open <= 0) return {};
  tip -= g.tip_drop(open);  // 张开时指尖比合拢时低
  const double in = std::min(half, open / 2) - g.clearance * 0.5;
  const double out = open / 2 + g.finger + g.clearance;
  const double side = g.finger_width / 2 + g.clearance;
  const double c = std::cos(phi_rad), s = std::sin(phi_rad);
  int n_pos = 0, n_neg = 0;
  double hi_pos = 0, hi_neg = 0;
  for (const Obstacle* op : obstacles) {
    const Obstacle& o = *op;
    if (o.height < tip - kTipMargin) continue;
    const double dx = o.top.x - x, dy = o.top.y - y;
    const double dv = std::fabs(-dx * s + dy * c);
    if (dv > side) continue;
    const double du = dx * c + dy * s;
    const double reach = out + g.flare(open, o.height - tip);  // 比指尖高的地方手指外沿撇得更远
    if (du >= in && du <= reach) {
      ++n_pos;
      hi_pos = std::max(hi_pos, o.height);
    } else if (du <= -in && du >= -reach) {
      ++n_neg;
      hi_neg = std::max(hi_neg, o.height);
    }
  }
  if (n_pos >= kObstaclePoints) {
    return text("手指会碰到托盘的墙或凸起 (高 %.0f mm, 夹的时候指尖离底面 %.0f mm)", hi_pos, tip);
  }
  if (n_neg >= kObstaclePoints) {
    return text("手指会碰到托盘的墙或凸起 (高 %.0f mm, 夹的时候指尖离底面 %.0f mm)", hi_neg, tip);
  }
  return {};
}

/// 积木平移 (dx, dy) 以后的样子 (拖过去以后)
Target shifted(const Target& t, double dx, double dy) {
  Target out = t;
  out.top.x += dx, out.top.y += dy;
  for (auto& q : out.footprint) q.x += dx, q.y += dy;
  for (auto& q : out.ridge) q.x += dx, q.y += dy;
  return out;
}

// ---------------------------------------------------------------- 叠放: 三维避让 (见 reach.hpp)
/// 顶面比这个高 (mm) 的多半是叠起来的 (单块最多 40): 先拿
constexpr double kStackTop = 42;
/// 一块的底面比另一块的顶面低不超过这么多、轮廓又交叠, 就算压在它上面 (顶高的量测误差)
constexpr double kRestTol = 5;

reach::Poly to_reach(const std::vector<P>& poly) {
  reach::Poly out;
  for (const auto& p : poly) out.push_back({p.x, p.y});
  return out;
}

/// 有号距离: 分开的是最近距离, 重叠的是负的穿入深度 (最少挪开这么多才分开)。按"不许比现在更靠近"判断时要用它:
/// 邻块按 body() 加宽以后可能本来就和这块"重叠", gap() 夹到 0, 往它身上推也看不出来
double signed_gap(const std::vector<P>& a, const std::vector<P>& b) {
  return overlaps(a, b) ? reach::separation(to_reach(a), to_reach(b)) : gap(a, b);
}

/// 夹爪坐标里的长方形 (u 沿合拢方向, w 沿手指宽度) 按合拢方向 phi 转到龙门 XY (相对夹爪中点)
reach::Poly turned(double u0, double u1, double w0, double w1, double phi) {
  const double c = std::cos(phi), s = std::sin(phi);
  auto at = [&](double u, double w) -> reach::Pt { return {u * c - w * s, u * s + w * c}; };
  return {at(u0, w0), at(u1, w0), at(u1, w1), at(u0, w1)};
}

/// 张开到 gap、合拢方向 phi 的整个夹爪 (手指 + 本体)
std::vector<reach::Part> gripper_parts(const Gripper& g, double gap, double phi) {
  std::vector<reach::Part> out;
  const double w = g.finger_width / 2, low = -g.tip_drop(gap), high = g.finger_length + g.finger_mount;
  for (const double sign : {1.0, -1.0}) {
    const double a = sign * gap / 2, b = sign * (gap / 2 + g.finger);
    out.push_back({turned(std::min(a, b), std::max(a, b), -w, w, phi), low, high, g.clearance - 0.05, g.over_tip});
  }
  // 不跟 roll 转的件 (滑板、齿条、roll 舵机) 挂在 roll 轴上: 夹爪中点绕轴偏心转时, 它相对中点反着挪
  double ax = 0, ay = 0;
  if (g.use_roll && (g.roll_ecc_x != 0 || g.roll_ecc_y != 0)) {
    const double d = phi + (g.roll_offset - g.default_roll) * kPi / 180.0, c = std::cos(d), s = std::sin(d);
    ax = -(g.roll_ecc_x * c - g.roll_ecc_y * s), ay = -(g.roll_ecc_x * s + g.roll_ecc_y * c);
  }
  for (const auto& r : g.body_boxes) {
    const int mode = static_cast<int>(r[0]);
    if (mode == 2) {
      auto poly = turned(r[1], r[2], r[3], r[4], 0.0);
      for (auto& q : poly) q.x += ax, q.y += ay;
      out.push_back({std::move(poly), r[5], r[6], g.body_side, g.over_body});
    } else if (mode == 1) {
      out.push_back({turned(gap / 2 + r[1], gap / 2 + r[2], r[3], r[4], phi), r[5], r[6], g.body_side, g.over_body});
      out.push_back({turned(-gap / 2 - r[2], -gap / 2 - r[1], -r[4], -r[3], phi), r[5], r[6], g.body_side, g.over_body});
    } else {
      out.push_back({turned(r[1], r[2], r[3], r[4], phi), r[5], r[6], g.body_side, g.over_body});
    }
  }
  return out;
}

/// 跟着手指动的本体从张开 from 合拢到 to 扫过的地方
std::vector<reach::Part> closing_body(const Gripper& g, double from, double to, double phi) {
  std::vector<reach::Part> out;
  for (const auto& r : g.body_boxes) {
    if (static_cast<int>(r[0]) != 1) continue;
    out.push_back({turned(to / 2 + r[1], from / 2 + r[2], r[3], r[4], phi), r[5], r[6], g.body_side, g.over_body});
    out.push_back({turned(-from / 2 - r[2], -to / 2 - r[1], -r[4], -r[3], phi), r[5], r[6], g.body_side, g.over_body});
  }
  return out;
}

/// 起步时就挨得比要求的间隙近的东西 (挨着的积木): 只要求不再靠近。陷进去超过半毫米的不放宽
void relax_at(const std::vector<reach::Part>& parts, reach::Pt c, double tip, std::vector<reach::Solid>& solids) {
  for (auto& s : solids) {
    double need = 0;
    for (const auto& p : parts) {
      if (tip + p.z0 >= s.top + p.down || tip + p.z1 <= 0) continue;
      reach::Poly moved = p.poly;
      for (auto& q : moved) q.x += c.x, q.y += c.y;
      const double sep = reach::separation(moved, s.poly);
      const double want = p.side + s.margin;
      if (sep < want && sep > -0.5) need = std::max(need, want - sep + 0.05);
    }
    s.margin -= need;
  }
}

}  // namespace

int Bins::slot_for(const std::string& label) const {
  for (const auto& b : bins_) {
    if (b.label == label) return b.slot;
  }
  if (!automatic_) return 0;
  for (int s = 1; s <= slots_; ++s) {
    if (std::none_of(bins_.begin(), bins_.end(), [&](const Bin& b) { return b.slot == s; })) return s;
  }
  return 0;
}

void Bins::assign(const std::string& label, int slot) {
  for (auto& b : bins_) {
    if (b.label == label) {
      b.slot = slot;
      return;
    }
  }
  bins_.push_back({label, slot});
}

/// allow_drag: 抓不起来的看能不能拖 (检查拖过去以后能不能抓时不再套一层)
static Plan plan_impl(const SorterConfig& cfg, const std::vector<Target>& seen, const Bins& bins,
                      const std::vector<Obstacle>& obstacles, bool allow_drag, bool allow_push);

static void plan_push(const SorterConfig& cfg, const std::vector<Target>& seen, const Bins& bins,
                      const std::vector<Obstacle>& obstacles, const std::vector<std::vector<P>>& shapes,
                      const std::vector<double>& margin, Plan& result);

static Plan plan_impl(const SorterConfig& cfg, const std::vector<Target>& seen, const Bins& bins,
                      const std::vector<Obstacle>& obstacles, bool allow_drag, bool allow_push) {
  const double down = cfg.down();
  const double lowest = cfg.table_z - down;  // 最多下到离托盘底面 1 mm
  auto above_table = [&](double z) { return (cfg.table_z - z) * down; };
  const Gripper& g = cfg.gripper;
  // 一块积木顶面短边最多多宽: 配了 max_block_width 按它, 没配按夹爪张到最开还能套进去的 (两边各留 clearance)。
  // 更宽的夹爪本来就夹不了, 多半是挨着的两块被识别成了一块
  const double block_limit = g.max_block_width > 0 ? g.max_block_width : g.open > 0 ? g.open - 2 * g.clearance : 0;

  std::vector<std::vector<P>> shapes;
  std::vector<Mbr> mbrs;
  shapes.reserve(seen.size());
  mbrs.reserve(seen.size());
  // 手指离别的积木 (比指尖高的) 除了 clearance (夹爪走到哪的误差: 手眼、龙门) 还要多躲开多少 (mm):
  //   轮廓不可靠的 (看不全、两块连成一块、顶上有棱、躺着的: 见 body()) kUnsureMargin, 别的 0。
  //   不用深度量侧面: 11-25 实拍, 侧面上的点整体往相机那边偏 2~3 mm (方块也是), 分不出真的鼓出来多少
  std::vector<double> margin;
  for (const auto& t : seen) {
    // 看不全的轮廓和高都不可靠 (11-25 实拍: 半截露出来的东西量出高 64 mm), 不按躺着的加宽, 只多躲 kUnsureMargin
    // 认出是长方体的不加宽: 四个侧面竖直, 轮廓上下一样 (识别给的轮廓是拟合立体的投影)。侧立的板 (40x20x40)
    // 否则两边各加宽 10 mm 再多躲 3 mm, 是仿真里夹不到的第一大原因
    bool lying = false;
    shapes.push_back(t.visible && t.shape != "长方体" ? body(outline(t), t.height, lying) : outline(t));
    mbrs.push_back(min_bounding_rect(shapes.back()));
    const Mbr& m = mbrs.back();
    const bool merged = block_limit > 0 && m.valid && std::min(m.w, m.h) > block_limit;
    const bool unsure = !t.visible || merged || t.ridge.size() >= 2 || lying;
    margin.push_back(unsure ? kUnsureMargin : 0.0);
  }

  // 叠放: 每块的顶高、底高 (离托盘底面), 压在谁上面
  const bool reach_on = g.reach && cfg.travel.x > 0 && cfg.travel.y > 0;
  const double level = above_table(cfg.pick.travel_z);  // 平移时指尖高
  std::vector<double> top_of(seen.size()), base_of(seen.size());
  std::vector<reach::Solid> solids;
  for (std::size_t i = 0; i < seen.size(); ++i) {
    top_of[i] = above_table(seen[i].top.z);
    base_of[i] = seen[i].height > 0 ? top_of[i] - seen[i].height : -1;
    solids.push_back({to_reach(shapes[i]), top_of[i], margin[i]});
  }
  std::vector<bool> covered(seen.size(), false);
  for (std::size_t i = 0; i < seen.size(); ++i) {
    for (std::size_t j = 0; j < seen.size(); ++j) {
      if (i != j && top_of[j] > top_of[i] + kRestTol && base_of[j] >= top_of[i] - kRestTol && base_of[j] > 3 &&
          overlaps(outline(seen[i]), outline(seen[j]))) {
        covered[i] = true;
      }
    }
  }
  const reach::Pt drop{cfg.drop.x, cfg.drop.y}, travel_xy{cfg.travel.x, cfg.travel.y};

  // 1. 每一块能不能抓。夹爪碰到别人的那种先记下来: 下一步算 "挡着别人" 要用
  Plan result;
  std::vector<Step> candidates;
  std::vector<bool> stuck(seen.size(), false);  // 抓不了, 但旁边的被抓走以后可能就能抓了
  for (std::size_t i = 0; i < seen.size(); ++i) {
    const Target& t = seen[i];
    // 与角度无关的基本资格检查
    // 看不全的先判: 自动分类时被挡住的积木认不出类别 (不开新类), 但它是等着别人抓走的, 不是真的不认识
    std::string base_why;
    const Mbr& mbr = mbrs[i];
    if (reach_on && covered[i]) {
      base_why = "上面叠着别的积木, 先拿上面的";
      stuck[i] = true;
    } else if (!t.visible) {
      base_why = "看不全 (被挡住或者出了画面), 等前面的抓走了再看";
      stuck[i] = true;
    } else if (t.label.empty()) {
      base_why = "不认识 (识别器没认出是哪一类)";
    } else if (block_limit > 0 && mbr.valid && std::min(mbr.w, mbr.h) > block_limit) {
      base_why = text("顶面 %.0f x %.0f mm, 夹爪张到最开也套不进去 (短边最多 %.0f mm): 多半是挨着的两块被当成了一块, "
                      "等旁边的抓走再看",
                      std::max(mbr.w, mbr.h), std::min(mbr.w, mbr.h), block_limit);
      stuck[i] = true;
    } else if (!cfg.work_area.contains(t.top.x, t.top.y) && (cfg.tray.empty() || !cfg.tray.contains(t.top.x, t.top.y))) {
      base_why = "不在抓取范围 (work_area) 里";
    } else if (!bins.automatic() && bins.slot_for(t.label) == 0) {
      base_why = "这一类没写放哪 (bins)";
    } else if (above_table(t.top.z) < 1) {
      base_why = "比托盘底面高不了 1 mm, 不像积木";
    } else if (reach_on && base_of[i] + 2 > level) {
      base_why = text("超出 Z 行程: 它的底面离托盘 %.0f mm, 指尖最高只到 %.0f mm", base_of[i], level);
    } else if (!reach_on && (t.top.z - (cfg.pick.travel_z - down * g.open_rise)) * down < 0.0) {
      base_why = text("顶面太高 (Z=%.1f mm, 超出龙门最高平移指尖高度), 过不去", t.top.z);
    }
    if (!base_why.empty()) {
      result.skipped.push_back({t, base_why});
      continue;
    }

    const bool in_area = cfg.work_area.contains(t.top.x, t.top.y);
    // 最多下到哪: 知道积木多高时按它底下的底面 (托盘不平, 各处差好几毫米) 留 2 mm, 不知道时按 table_z 留 1 mm
    const double bottom = t.height > 0 ? t.top.z + down * (t.height - 2) : lowest;

    // 候选 (phi_rad, roll_deg)。固定夹爪只试 axis; 带 roll 时按对齐优先级生成一组候选舵机角
    struct AngleCand {
      double phi_rad = 0;
      double roll = -1;
    };
    std::vector<AngleCand> angles;
    if (!g.use_roll) {
      angles.push_back({g.axis == 'y' ? kPi / 2 : 0.0, -1.0});
    } else {
      auto add_roll = [&](double r) {
        r = std::clamp(r, 0.0, 180.0);
        for (const auto& a : angles) {
          if (std::fabs(a.roll - r) < 1.5) return;
        }
        angles.push_back({(r - g.roll_offset) * kPi / 180.0, r});
      };
      // 1) 三角块有棱: 优先顺着棱夹两头端面
      if (t.ridge.size() >= 2) {
        const double dx = t.ridge[1].x - t.ridge[0].x, dy = t.ridge[1].y - t.ridge[0].y;
        if (std::hypot(dx, dy) >= 1e-6) {
          add_roll(phi_to_roll(std::atan2(dy, dx) * 180 / kPi, g.roll_offset, g.default_roll));
        }
      }
      // 2) 长方形/正方形: 优先夹窄边法向, 其次夹宽边法向
      if (mbrs[i].valid && mbrs[i].rectangular) {
        const double a1 = mbrs[i].angle * 180 / kPi;
        const double a2 = a1 + 90.0;
        if (mbrs[i].w <= mbrs[i].h) {
          add_roll(phi_to_roll(a1, g.roll_offset, g.default_roll));
          add_roll(phi_to_roll(a2, g.roll_offset, g.default_roll));
        } else {
          add_roll(phi_to_roll(a2, g.roll_offset, g.default_roll));
          add_roll(phi_to_roll(a1, g.roll_offset, g.default_roll));
        }
      }
      // 3) 默认角 (对称积木零转动, 且线缆远离镜头) + 每 15° 扫描兜底避墙/避邻
      add_roll(g.default_roll);
      for (int k = 1; k <= 12; ++k) {
        const double off = 15.0 * k;
        if (g.default_roll + off <= 180.0) add_roll(g.default_roll + off);
        if (g.default_roll - off >= 0.0) add_roll(g.default_roll - off);
      }
      add_roll(180.0);
      add_roll(0.0);
    }

    // 夹爪中点偏开积木中心 (u 沿合拢方向, v 沿手指宽度方向), 都按胶垫和误差算, 不是配置 (见 Gripper::max_push):
    //   抓起来: 积木重心 (顶面中心) 要落在胶垫压着的那一段里, 位置误差 (clearance) 算进去: |v| <= 胶垫半宽 - clearance。
    //     这样抬起来时重力不会让积木在两根手指中间转, 用不着摩擦力矩 (胶垫多滑、舵机多大劲都不用知道)
    //   拖: 偏得比这多, 抬起来不稳; 但贴着底面拖只要胶垫压着面: 误差算进去以后胶垫至少还有 clearance 宽压在面上
    //     (名义上至少重叠 2 x clearance)。拖到夹爪现在的位置再往前 clearance (留够下一次夹的误差), 松开, 重新看
    const double lift_offset = std::max(0.0, g.finger_width / 2 - g.clearance);
    const double min_overlap = 2 * g.clearance;
    const double drag_reach = g.finger_width / 2 + std::max(mbrs[i].w, mbrs[i].h) / 2 + g.clearance;
    // 拖的时候胶垫和面最多斜多少度: 一次合拢就贴平的角度 (见 Gripper::regrasp_skew; 没配置时按 5 度)
    const double drag_skew = g.regrasp_skew > 0 ? g.regrasp_skew : 5.0;

    // 手指可能碰到的障碍点: 先挑出夹爪够得着的 (障碍点上万个, 角度和偏移的组合几百个)。拖的时候还要加上拖过去的路
    std::vector<const Obstacle*> near;
    {
      const double reach = g.open / 2 + g.finger + g.clearance + g.finger_width / 2 + g.clearance +
                           std::hypot(drag_reach, g.max_push) + drag_reach + 2;
      for (const auto& o : obstacles) {
        if (std::hypot(o.top.x - t.top.x, o.top.y - t.top.y) <= reach) near.push_back(&o);
      }
    }

    // 每个角度的候选: 张开多宽 (全开优先, 不行再少张开一点) x 夹爪中点偏开积木中心多少
    // (正中间优先, 推积木 (u) 比沿手指宽度偏 (v) 代价大)。按代价从小到大试
    struct Offset {
      double u = 0, v = 0, cost = 0;
      double open = 0, pulse = 0;  ///< 张开多宽、舵机脉宽 (0 = 默认全开)
      bool drag = false;           ///< 偏得太多抬不稳: 拖 (v 由角度和积木的宽决定, 见 drag_offsets)
    };
    const bool far_push = g.max_push > kSmallPush;               // 偏开中心夹
    std::vector<std::pair<double, double>> opens{{g.open, 0.0}};  // (宽, 脉宽)
    for (const auto& [pulse, gap] : g.open_pulses) {
      if (gap < g.open - 1) opens.push_back({gap, pulse});
    }
    std::vector<Offset> offsets;
    {
      std::vector<double> vs{0.0};  // 每 1 mm 一档, 一直到 lift_offset
      for (double v = 1; v < lift_offset; v += 1) vs.push_back(v), vs.push_back(-v);
      if (lift_offset > 0) vs.push_back(lift_offset), vs.push_back(-lift_offset);
      std::vector<double> us{0.0};  // 沿合拢方向偏多少 (mm): 半个、一个 max_push (最多按 kSmallPush 算)
      const double small = std::min(g.max_push, kSmallPush);
      if (small > 0) {
        for (const double f : {-0.5, 0.5, -1.0, 1.0}) us.push_back(f * small);
      }
      if (far_push) {  // 偏开中心夹: 再每 1 mm 一档到 max_push (能偏多少还受积木宽度限, 见下面 "比夹爪张开还宽")
        for (double u = 1; u < g.max_push; u += 1) {
          if (u != small) us.push_back(u), us.push_back(-u);
        }
        us.push_back(g.max_push), us.push_back(-g.max_push);
      }
      for (const auto& [gap, pulse] : opens) {
        for (const double du : us) {
          for (const double dv : vs) offsets.push_back({du, dv, std::hypot(1.5 * du, dv) + (g.open - gap) / 4, gap, pulse});
        }
      }
    }
    std::stable_sort(offsets.begin(), offsets.end(), [](const Offset& a, const Offset& b) { return a.cost < b.cost; });
    // 拖: v 从 lift_offset 往外每 1 mm 一档, 胶垫和积木的面 (沿手指宽度方向) 名义上还重叠 min_overlap 为止
    auto drag_offsets = [&](double phi_rad) {
      std::vector<Offset> out;
      const auto [lo, hi] = span_along(shapes[i], phi_rad + kPi / 2, t.top.x, t.top.y);
      for (const double sign : {1.0, -1.0}) {
        for (double a = std::floor(lift_offset) + 1;; a += 1) {
          const double v = sign * a;
          const double overlap = std::min(v + g.finger_width / 2, hi) - std::max(v - g.finger_width / 2, lo);
          if (overlap < min_overlap) break;
          for (const auto& [gap, pulse] : opens) {
            out.push_back({0, v, a + (g.open - gap) / 4, gap, pulse, true});
            if (!far_push) continue;
            // 拖的时候沿合拢方向也偏: 塞在角里的窄块, 两个方向上中心都够不着
            for (double du = 2; du <= g.max_push + 1e-9; du += 2) {
              out.push_back({du, v, a + 1.5 * du + (g.open - gap) / 4, gap, pulse, true});
              out.push_back({-du, v, a + 1.5 * du + (g.open - gap) / 4, gap, pulse, true});
            }
          }
        }
      }
      std::stable_sort(out.begin(), out.end(), [](const Offset& a, const Offset& b) { return a.cost < b.cost; });
      return out;
    };

    struct Eval {
      bool ok = false;
      Step step;
      double skew = 0;
      double roll_dist = 0;
      double offset = 0;  ///< 偏开中心的代价 (见 Offset::cost)
      bool neighbor_blocked = false;
      std::string why;
      int level = 0;  ///< 夹多高 (0 = 平常那么深)
      std::size_t angle = 0;
      std::tuple<long, long, long, long, long> carry_key{};  ///< 搬出去那张可达图
    };
    // 可达图按 (角度, 张开) / (角度, 夹的高度, 手里积木相对夹爪的位置) 存起来
    std::vector<reach::Solid> around = solids;  // 张开套进去: 别人和它自己 (自己只留 0.5~1 mm)
    around[i].margin = -1.0;
    std::vector<reach::Solid> rest;  // 夹起来以后: 别人
    for (std::size_t j = 0; j < seen.size(); ++j) {
      if (j != i) rest.push_back(solids[j]);
    }
    std::map<std::pair<std::size_t, long>, std::unique_ptr<reach::Map>> in_maps;
    std::map<std::tuple<long, long, long, long, long>, std::unique_ptr<reach::Map>> out_maps;
    // 夹多深: 平常的, 夹高一点, 最浅 (见 Target::grip_depth_min)
    const double deep = t.grip_depth > 0 ? t.grip_depth : cfg.grip_depth;
    std::vector<double> depths{deep};
    if (reach_on && t.grip_depth_min > 0 && t.grip_depth_min < deep - 1) {
      if (deep - t.grip_depth_min > 8) depths.push_back((deep + t.grip_depth_min) / 2);
      depths.push_back(t.grip_depth_min);
    }

    // 拖的路上: 积木自己扫过的地方、两根 (合拢在积木上的) 手指扫过的地方, 不能碰到别的积木、墙、凸起。
    // (sx, sy): 合拢时积木已经跟着挪了这么多 (见 Step::slide_x)
    auto drag_blocked = [&](double px, double py, double dx, double dy, double sx, double sy, double ext, double tip,
                            double tip_z, double phi_rad) -> std::string {
      std::vector<P> me = shapes[i];
      for (auto& q : me) q.x += sx, q.y += sy;
      const std::vector<P> path = swept(me, dx, dy);
      // 合拢在积木上的指尖比合拢空着时低 (Gripper::tip_drop); 手指上半截往外撇 (Gripper::flare),
      // 按旁边的东西比指尖高多少加宽。加宽的手指和扫过的地方按 0.5 mm 一档存起来 (障碍点上万个)
      const double drop = g.tip_drop(ext);
      const double held_tip = tip - drop, held_z = tip_z + down * drop;
      std::map<int, std::pair<std::vector<std::vector<P>>, std::vector<std::vector<P>>>> cache;
      auto finger_paths = [&](double flare) -> const std::pair<std::vector<std::vector<P>>, std::vector<std::vector<P>>>& {
        const int key = static_cast<int>(std::ceil(flare * 2));
        auto it = cache.find(key);
        if (it == cache.end()) {
          auto held = fingers(g, ext, px, py, ext / 2, phi_rad, 0, key / 2.0);
          std::vector<std::vector<P>> swept_held;
          for (const auto& f : held) swept_held.push_back(swept(f, dx, dy));
          it = cache.emplace(key, std::pair{std::move(held), std::move(swept_held)}).first;
        }
        return it->second;
      };
      for (std::size_t j = 0; j < seen.size(); ++j) {
        if (j == i) continue;
        const std::string name = seen[j].label.empty() ? std::string("积木") : seen[j].label;
        // 离它的轮廓不到 margin 就算碰到 (底下比轮廓宽, 见上面)
        if (overlaps(path, shapes[j]) || gap(path, shapes[j]) < margin[j]) return "拖过去的路上有 " + name;
        const double over = above_table(seen[j].top.z) - above_table(held_z);
        if (over <= -1) continue;  // 比合拢的指尖还矮: 手指从它上面过去
        for (const auto& f : finger_paths(g.flare(ext, over)).second) {
          if (overlaps(f, shapes[j]) || gap(f, shapes[j]) < margin[j]) return "拖的时候手指会碰到 " + name;
        }
      }
      // 拖到的地方: 积木整个在托盘里, 手指 (比墙低时) 也不伸到墙外
      if (!cfg.tray.empty()) {
        for (const auto& q : me) {
          if (!cfg.tray.contains(q.x + dx, q.y + dy)) return std::string("拖过去会碰到托盘的墙");
        }
      }
      if (const std::string wall = touches_wall(cfg, ext, px + dx, py + dy, tip, phi_rad); !wall.empty()) return wall;
      // 托盘上的凸起: 刚才没站着东西的地方, 积木底下 (高过 kTipMargin 就绊住) 或者手指扫过 (比指尖高)
      int hits = 0;
      for (const Obstacle* op : near) {
        const P q{op->top.x, op->top.y};
        if (inside(path, q) && !inside(me, q) && op->height >= kTipMargin) {
          ++hits;
          continue;
        }
        if (op->height < held_tip - kTipMargin) continue;
        const auto& [held, finger_path] = finger_paths(g.flare(ext, op->height - held_tip));
        for (std::size_t f = 0; f < held.size(); ++f) {
          if (inside(finger_path[f], q) && !inside(held[f], q)) {
            ++hits;
            break;
          }
        }
      }
      if (hits >= kObstaclePoints) return std::string("拖过去的路上有托盘的凸起");
      return {};
    };

    auto eval_angle = [&](std::size_t angle, const Offset& off, int lv) -> Eval {
      const AngleCand& ac = angles[angle];
      Eval ev;
      ev.level = lv;
      ev.angle = angle;
      ev.step.target = t;
      ev.step.roll = ac.roll;
      ev.step.grip_z = t.top.z + down * depths[static_cast<std::size_t>(lv)];
      const double c = std::cos(ac.phi_rad), sn = std::sin(ac.phi_rad);
      ev.step.aim_x = off.u * c - off.v * sn;
      ev.step.aim_y = off.u * sn + off.v * c;
      ev.step.open_pulse = off.pulse;
      ev.step.open_gap = off.pulse > 0 ? off.open : 0;
      ev.offset = off.cost;
      const double open = off.open;
      const double px = t.top.x + ev.step.aim_x, py = t.top.y + ev.step.aim_y;  // 夹爪中点
      const Grasp k = grasp(shapes[i], mbrs[i], ac.phi_rad);
      const double ext = extent(shapes[i], ac.phi_rad);
      // 合拢时手指离夹爪中点多近碰到积木 (偏开时近的那一边; 两边都按它算, 偏保守)
      const double half = std::max(0.0, ext / 2 - std::fabs(off.u));
      if (g.deep_width > 0 && k.width > g.deep_width) ev.step.grip_z = bottom;  // 宽的夹深一点
      if ((ev.step.grip_z - bottom) * down > 0) ev.step.grip_z = bottom;       // 积木比 grip_depth 还矮
      const double tip = tip_above_floor(cfg, t, ev.step.grip_z);
      const double r_skew = ridge_skew(t, ac.phi_rad);
      const auto [shift_x, shift_y] = g.roll_shift(ac.roll);
      const double cmd_x = px - shift_x, cmd_y = py - shift_y;
      // 合拢时先碰到的手指把积木沿合拢方向推到两指中间, 挪 push。偏得少时就当两边对称, push = u; 特意偏得多
      // (偏开中心夹) 时按两指之间实际夹着的部分算, 三角块这类两边不对称的会差几毫米
      const bool far = std::fabs(off.u) > kSmallPush;
      double push = off.u, reach = 0;  // reach: 夹着的那部分离夹爪中点最远多少 (只在 far 时算)
      // 开了三维避让时偏得少也按实际夹着的部分算: 三角、五角块两边不对称, 合拢会再挪几毫米
      if ((far || reach_on) && shapes[i].size() >= 3) {
        const auto [lo, hi] = pinched_span(shapes[i], ac.phi_rad, px, py, g.finger_width / 2);
        if (lo <= hi) push = -(lo + hi) / 2, reach = std::max(hi, -lo);
      }
      // 拖: 合拢挪完以后, 再沿手指宽度方向拖到夹爪现在的位置、往前 clearance
      const double slide_x = push * c, slide_y = push * sn;
      double drag_x = 0, drag_y = 0;
      if (off.drag) {
        const double along = off.v * (1 + g.clearance / std::fabs(off.v));
        drag_x = -along * sn;
        drag_y = along * c;
      }

      if (cfg.travel.x > 0 && cfg.travel.y > 0 &&
          (cmd_x < -kTravelTol || cmd_x > cfg.travel.x + kTravelTol || cmd_y < -kTravelTol ||
           cmd_y > cfg.travel.y + kTravelTol)) {
        ev.why = text("转到 R=%.0f° 后偏心补偿坐标 (%.1f, %.1f) 超出龙门行程", ac.roll, cmd_x, cmd_y);
      } else if (off.drag && !cfg.work_area.contains(t.top.x + slide_x + drag_x, t.top.y + slide_y + drag_y)) {
        ev.why = text("拖过去 (%.0f, %.0f) 还是不在抓取范围 (work_area) 里", t.top.x + slide_x + drag_x,
                      t.top.y + slide_y + drag_y);
      } else if (off.pulse > 0 && ext + 2 * std::fabs(off.u) > open - 2 * g.open_margin) {
        // 少张开时手指离积木至少还要留 open_margin (手眼标定、识别的误差), 不够就不这样夹
        ev.why = text("少张开到 %.0f mm 时离积木不够 %.0f mm", open, g.open_margin);
      } else if (const std::string wall = touches_wall(cfg, open, px, py, tip, ac.phi_rad); !wall.empty()) {
        ev.why = wall;
      } else if (const std::string hit = hits_obstacle(cfg, open, px, py, half, tip, near, ac.phi_rad); !hit.empty()) {
        ev.why = hit;
      } else if (reach_on && base_of[i] > 3 && (std::fabs(off.u) > kSmallPush || off.drag)) {
        ev.why = "叠在别的块上: 只正着夹, 不推也不拖 (怕把下面那块带倒)";
      } else if (open > 0 && ext + 2 * std::fabs(off.u) > open - 2 * g.clearance) {
        ev.why = text("比夹爪张开还宽 (%.0f mm, 夹爪张开 %.0f mm)", ext + 2 * std::fabs(off.u), open);
      } else if (far && open > 0 && reach > open / 2 - (off.pulse > 0 ? g.open_margin : g.clearance) + 1e-6) {
        ev.why = text("张开的手指会压到它自己 (一边离夹爪中点 %.0f mm, 夹爪张开 %.0f mm)", reach, open);
      } else if (g.max_ridge_skew > 0 && r_skew > g.max_ridge_skew) {
        ev.why = text("顶上是一条棱 (三角块侧躺), 斜面对着手指 (棱和手指合拢方向差 %.0f 度, 最多 %.0f 度): "
                      "夹爪转不了, 夹斜面会往下滑出来",
                      r_skew, g.max_ridge_skew);
      } else if (g.max_skew > 0 && r_skew < 0 && k.rectangular && !k.square && k.skew > g.max_skew) {
        // 有棱的按上面那条 (底面是长方形, 但只有两头的端面能夹)
        ev.why = text("斜着放 (面和手指差 %.0f 度, 最多 %.0f 度): 夹爪转不了, 一夹就滑开", k.skew, g.max_skew);
      } else if (g.max_width > 0 && k.width > g.max_width) {
        ev.why = text("沿夹爪方向 %.0f mm, 太宽 (最多 %.0f mm): 手指碰到它时指尖还太高, 会压到积木顶上", k.width,
                      g.max_width);
      } else if (off.drag && (r_skew >= 0 || k.rectangular) && (r_skew >= 0 ? r_skew : k.skew) > drag_skew) {
        // 拖的时候胶垫只压着面的一段: 要贴平了压。斜着先碰到角, 一合拢就把积木拧走 (正着夹时会被摆正, 拖不行)
        ev.why = text("拖要胶垫贴平积木的面, 斜了 %.0f 度 (最多 %.0f 度)", r_skew >= 0 ? r_skew : k.skew, drag_skew);
      } else if (open > 0) {
        // 张开的手指往下走到 grip_z 时指尖在 tip_z: 旁边比指尖还高的积木在手指下面就不行 (Z 丝杠力很大, 会把夹爪压歪)。
        // 合拢时手指摆下去碰到旁边的积木没关系 (顶多把它挤开一点): 照抓, 只是排在后面, 先抓周围干净的
        // 张开的指尖: 量过手指外形的按实测比合拢时低多少 (Gripper::tip_drop), 没量过的按 open_rise
        const double tip_z = ev.step.grip_z - down * (g.profile.empty() ? g.open_rise : -g.tip_drop(open));
        for (std::size_t j = 0; j < seen.size() && ev.why.empty(); ++j) {
          if (j == i ||
              above_table(seen[j].top.z) <= std::min(above_table(ev.step.grip_z), above_table(tip_z))) {
            continue;
          }
          const std::string name = seen[j].label.empty() ? std::string("积木") : seen[j].label;
          const bool above_tips = above_table(seen[j].top.z) > above_table(tip_z) - 1;
          // 多躲开 margin (见上面): 只管张开的手指压下去的情况 (Z 往下压才危险, 11-25 卡住就是落在圆柱侧面上)。
          // 合拢时碰到 (挤着, 照抓排后面) 顶多把它挤开一点, 不多躲
          const double extra = above_tips ? margin[j] : 0.0;
          // 比指尖高的: 它顶面以下手指外沿往外撇多少 (Gripper::flare; 11-25 拖六棱柱时撇出来的那段压到旁边的方块)
          const double flare =
              above_tips ? g.flare(open, above_table(seen[j].top.z) - above_table(tip_z)) : 0.0;
          // 张开的手指落下去的地方: 有比指尖高的就压上去了
          for (const auto& f : fingers(g, open, px, py, above_tips ? open / 2 : half, ac.phi_rad, extra, flare)) {
            if (!overlaps(f, shapes[j])) continue;
            if (above_tips) {
              ev.why = "旁边的 " + name + " 比张开的指尖还高, 手指下去会压到它" +
                       (flare >= 0.5 ? text(" (它顶面以下手指外沿多伸出 %.0f mm)", flare) : std::string());
            } else if (!ev.step.crowded) {
              ev.step.crowded = true;
              ev.step.crowded_by = name;
            }
            ev.neighbor_blocked = true;
            break;
          }
          // 合拢时手指扫过的地方 (张开处到碰到积木): 高的邻块在这里会被一起夹住或者推走。照抓, 排后面
          if (ev.why.empty() && above_tips && !ev.step.crowded) {
            for (const auto& f : fingers(g, open, px, py, half, ac.phi_rad)) {
              if (!overlaps(f, shapes[j])) continue;
              ev.step.crowded = true;
              ev.step.crowded_by = name;
              ev.neighbor_blocked = true;
              break;
            }
          }
        }
        // 偏开中心夹: 合拢时先把积木沿合拢方向推过去一段, 推到的地方不能有别的积木、凸起
        if (ev.why.empty() && far) {
          std::vector<P> slid = shapes[i];
          for (auto& q : slid) q.x += slide_x, q.y += slide_y;
          for (std::size_t j = 0; j < seen.size(); ++j) {
            if (j == i || !(overlaps(slid, shapes[j]) || gap(slid, shapes[j]) < margin[j])) continue;
            ev.why = "合拢时会把它推到旁边的 " + (seen[j].label.empty() ? std::string("积木") : seen[j].label) + " 上";
            ev.neighbor_blocked = true;
            break;
          }
          const std::vector<P> path = swept(shapes[i], slide_x, slide_y);
          const auto bumps = std::count_if(near.begin(), near.end(), [&](const Obstacle* op) {
            const P q{op->top.x, op->top.y};
            return op->height >= kTipMargin && inside(path, q) && !inside(shapes[i], q);
          });
          if (ev.why.empty() && bumps >= kObstaclePoints) ev.why = "合拢时会把它推到托盘的凸起上";
        }
        // 拖的时候旁边的会被一起拖走: 挤着的不拖; 路上也要干净
        if (ev.why.empty() && off.drag) {
          if (ev.step.crowded) {
            ev.why = "拖的时候手指会夹到旁边的 " + ev.step.crowded_by;
          } else {
            ev.why = drag_blocked(px, py, drag_x, drag_y, slide_x, slide_y, ext, tip, ev.step.grip_z, ac.phi_rad);
          }
        }
      }
      if (ev.why.empty() && reach_on) {
        const double zt = above_table(ev.step.grip_z);  // 夹的时候指尖高
        const reach::Pt jaw{px, py};
        const reach::Pt shift{shift_x, shift_y};
        const reach::Pt goal{std::clamp(cmd_x, 0.0, cfg.travel.x), std::clamp(cmd_y, 0.0, cfg.travel.y)};
        if (zt > level + 1e-6) {
          ev.why = text("超出 Z 行程: 要在离底面 %.0f mm 处夹, 指尖最高 %.0f mm", zt, level);
        } else if (g.no_touch && ev.step.crowded) {
          ev.why = "合拢时手指会碰到旁边的 " + ev.step.crowded_by;
        }
        const auto opened = gripper_parts(g, open, ac.phi_rad);
        if (ev.why.empty()) {  // 抓取位置: 张开的手指和本体不压任何东西 (竖直下去、抬起来也就不碰)
          const int j = reach::hits(opened, jaw, zt, around);
          if (j == static_cast<int>(i)) {
            ev.why = "夹得太深, 本体会压到它自己";
          } else if (j >= 0) {
            ev.why = "夹爪本体或手指会压到旁边的 " + (seen[static_cast<std::size_t>(j)].label.empty() ? std::string("积木") : seen[static_cast<std::size_t>(j)].label);
            ev.neighbor_blocked = true;
          }
        }
        if (ev.why.empty()) {  // 合拢: 本体跟着手指往里走, 积木被推到中间, 都不能碰别人
          const int j = reach::hits(closing_body(g, open, std::min(ext, open), ac.phi_rad), jaw, zt, rest);
          if (j >= 0) ev.why = "合拢时本体会碰到旁边的高块";
          if (ev.why.empty() && g.no_touch && std::hypot(slide_x, slide_y) > 0.05) {
            std::vector<P> slid = shapes[i];
            for (auto& q : slid) q.x += slide_x, q.y += slide_y;
            const std::vector<P> path = swept(shapes[i], slide_x, slide_y);
            for (std::size_t n = 0; n < seen.size(); ++n) {
              if (n == i || top_of[n] <= base_of[i] + 1 || base_of[n] >= top_of[i] - 1) continue;
              if (signed_gap(path, shapes[n]) < std::min(signed_gap(shapes[i], shapes[n]), 1.0) - 1e-6) {
                ev.why = "合拢时会把它挤到旁边的积木上";
                break;
              }
            }
          }
          if (!ev.why.empty()) ev.neighbor_blocked = true;
        }
        if (ev.why.empty()) {  // 平移高度上张开套得进来
          auto& map = in_maps[{angle, std::lround(off.pulse * 1000)}];
          if (!map) map = std::make_unique<reach::Map>(opened, shift, level, around, travel_xy);
          if (!map->reachable(drop, goal)) {
            ev.why = "张开套不进去: 平移高度上被高块挡住";
            ev.neighbor_blocked = true;
          }
        }
        if (ev.why.empty() && off.drag) {  // 拖: 合拢着带积木走, 到头松开张开, 抬起来走回去
          const double closed_to = std::max(g.closed, std::min(ext, open));
          auto held = gripper_parts(g, closed_to, ac.phi_rad);
          reach::Poly own = to_reach(shapes[i]);
          for (auto& q : own) q.x += slide_x - px, q.y += slide_y - py;
          held.push_back({reach::hull(own), base_of[i] - zt, top_of[i] - zt, std::min(g.carry_side, g.clearance), 0});
          std::vector<reach::Solid> others = rest;
          relax_at(held, jaw, zt, others);
          const reach::Pt end{px + drag_x, py + drag_y};
          std::vector<reach::Solid> left = around;
          for (auto& q : left[i].poly) q.x += slide_x + drag_x, q.y += slide_y + drag_y;
          if (reach::sweeps(held, jaw, end, zt, others) >= 0) {
            ev.why = "拖的路上夹爪本体或积木会碰到旁边的块";
            ev.neighbor_blocked = true;
          } else if (reach::hits(opened, end, zt, left) >= 0) {
            ev.why = "拖到头张不开";
            ev.neighbor_blocked = true;
          } else {
            reach::Map back(opened, shift, level, left, travel_xy);
            const reach::Pt stop{std::clamp(cmd_x + drag_x, 0.0, cfg.travel.x), std::clamp(cmd_y + drag_y, 0.0, cfg.travel.y)};
            const auto path = back.path(drop, stop);
            if (!path) {
              ev.why = "拖完退不出来";
              ev.neighbor_blocked = true;
            } else {
              std::vector<reach::Pt> home(path->rbegin(), path->rend());
              home.push_back(drop);
              ev.step.route.clear();
              for (std::size_t n = 1; n < home.size(); ++n) ev.step.route.push_back({home[n].x, home[n].y});
            }
          }
        }
        if (ev.why.empty() && !off.drag) {  // 夹着搬得出来
          ev.carry_key = {static_cast<long>(angle), lv, std::lround(off.v * 2), std::lround((push - off.u) * 2),
                          std::lround(open * 10)};
          auto& map = out_maps[ev.carry_key];
          if (!map) {
            const double closed_to = std::max(g.closed, std::min(ext, open));
            auto held = gripper_parts(g, closed_to, ac.phi_rad);
            reach::Poly own = to_reach(shapes[i]);
            for (auto& q : own) q.x += slide_x - px, q.y += slide_y - py;
            held.push_back({reach::hull(own), base_of[i] - zt, top_of[i] - zt, g.carry_side, g.carry_over});
            std::vector<reach::Solid> others = rest;
            relax_at(held, jaw, level, others);
            map = std::make_unique<reach::Map>(held, shift, level, others, travel_xy);
          }
          if (!map->reachable(drop, goal)) {
            ev.why = "夹起来搬不出去: 会撞到高块";
            ev.neighbor_blocked = true;
          }
        }
      }
      if (!ev.why.empty()) return ev;
      ev.ok = true;
      ev.step.slide_x = slide_x;
      ev.step.slide_y = slide_y;
      ev.step.drag_x = drag_x;
      ev.step.drag_y = drag_y;
      ev.skew = r_skew >= 0 ? r_skew : k.rectangular ? k.skew : 0.0;
      if (g.regrasp_skew > 0) ev.step.regrasp = ev.skew > g.regrasp_skew && !off.drag;
      ev.roll_dist = ac.roll >= 0 ? std::fabs(ac.roll - g.default_roll) : 0.0;
      return ev;
    };

    auto better = [&](const Eval& a, const Eval& b) {
      if (!b.ok) return true;
      if (a.step.crowded != b.step.crowded) return !a.step.crowded;
      if (a.step.regrasp != b.step.regrasp) return !a.step.regrasp;
      if (a.level != b.level) return a.level < b.level;
      if (std::fabs(a.skew - b.skew) > 2.0) return a.skew < b.skew;
      if (std::fabs(a.offset - b.offset) > 0.5) return a.offset < b.offset;
      return a.roll_dist < b.roll_dist;
    };
    Eval best;
    std::string primary_why;
    bool any_neighbor = false;
    // 中心在 work_area 外 (贴着远处的墙, 在龙门行程外) 的只能拖
    if (in_area) {
      for (std::size_t k = 0; k < angles.size(); ++k) {
        // 这个角度: 正中间先试, 不行再一点点偏开; 找到合拢时不碰别人的就停, 都碰就要偏得最少的那个
        Eval pick;
        for (int lv = 0; lv < static_cast<int>(depths.size()) && !(pick.ok && !pick.step.crowded); ++lv) {
          for (std::size_t n = 0; n < offsets.size(); ++n) {
            Eval ev = eval_angle(k, offsets[n], lv);
            if (n == 0 && lv == 0) {
              if (k == 0) primary_why = ev.why;
              if (!ev.why.empty()) log::debug("计划: ", t.label, " R=", angles[k].roll, " 正中间不行: ", ev.why);
            }
            if (ev.neighbor_blocked) any_neighbor = true;
            if (!ev.ok) continue;
            if (!pick.ok || (pick.step.crowded && !ev.step.crowded)) pick = std::move(ev);
            if (!pick.step.crowded) break;
          }
        }
        if (pick.ok && better(pick, best)) best = std::move(pick);
      }
    }
    // 抓不起来: 看能不能夹住一边拖到够得着的地方 (每个角度偏得最少的那个)。
    // 拖过去以后要真的能抓: 把它挪过去 (旁边的照旧) 再算一遍 (这一遍不拖), 能正常抓才拖
    if (!best.ok && allow_drag) {
      std::string drag_why;
      std::vector<Eval> drags;
      for (std::size_t k = 0; k < angles.size(); ++k) {
        const auto& ac = angles[k];
        for (const auto& off : drag_offsets(ac.phi_rad)) {
          Eval ev = eval_angle(k, off, 0);
          if (ev.neighbor_blocked) any_neighbor = true;
          if (!ev.ok) {
            if (drag_why.empty()) drag_why = ev.why;
            log::debug("计划: ", t.label, " R=", ac.roll, " 拖 v=", off.v, " 不行: ", ev.why);
            continue;
          }
          drags.push_back(std::move(ev));
          break;
        }
      }
      // 偏得少的先试 (拖得近、胶垫压得多)
      std::stable_sort(drags.begin(), drags.end(), [](const Eval& a, const Eval& b) {
        return a.offset < b.offset || (a.offset == b.offset && a.roll_dist < b.roll_dist);
      });
      for (auto& ev : drags) {
        const Target moved = shifted(t, ev.step.slide_x + ev.step.drag_x, ev.step.slide_y + ev.step.drag_y);
        std::vector<Target> scene{moved};
        for (std::size_t j = 0; j < seen.size(); ++j) {
          if (j != i && distance_xy(seen[j].top, moved.top) < 90) scene.push_back(seen[j]);
        }
        const Plan after = plan_impl(cfg, scene, bins, obstacles, false, false);
        const bool can = std::any_of(after.steps.begin(), after.steps.end(), [&](const Step& st) {
          return distance_xy(st.target.top, moved.top) < 1e-6;
        });
        if (can) {
          best = std::move(ev);
          break;
        }
        if (drag_why.empty() || drag_why.find("拖过去以后") == std::string::npos) {
          drag_why = text("拖过去以后 (%.0f, %.0f) 还是抓不了", moved.top.x, moved.top.y);
          for (const auto& k : after.skipped) {
            if (distance_xy(k.target.top, moved.top) < 1e-6) drag_why += ": " + k.reason;
          }
        }
      }
      if (!best.ok && !in_area) {
        primary_why = "不在抓取范围 (work_area) 里" + (drag_why.empty() ? std::string() : ", 也拖不出来: " + drag_why);
      } else if (!best.ok && !drag_why.empty()) {
        log::debug("计划: ", t.label, " 也拖不了: ", drag_why);
      }
      if (best.ok) log::debug("计划: ", t.label, " 抓不起来, 夹住一边拖 (", best.step.drag_x, ", ", best.step.drag_y, ")");
    } else if (!best.ok && !in_area) {
      primary_why = "不在抓取范围 (work_area) 里";
    }

    if (any_neighbor && (!best.ok || best.step.crowded)) stuck[i] = true;
    if (!best.ok) {
      // 记的是正中间那一次的原因 (常常是行程、墙): 换角度、偏开夹是被旁边的挡住的也说一声
      if (any_neighbor && primary_why.find("旁边") == std::string::npos) primary_why += "; 别的夹法被旁边的块挡住";
      result.skipped.push_back({t, primary_why});
      continue;
    }
    if (reach_on) {  // 定下来的这一种夹法: 把路记下来
      const auto [rx, ry] = g.roll_shift(best.step.roll);
      const reach::Pt goal{std::clamp(t.top.x + best.step.aim_x - rx, 0.0, cfg.travel.x),
                           std::clamp(t.top.y + best.step.aim_y - ry, 0.0, cfg.travel.y)};
      const double open = best.step.open_gap > 0 ? best.step.open_gap : g.open;
      auto& in = in_maps[{best.angle, std::lround(best.step.open_pulse * 1000)}];
      if (!in) {
        in = std::make_unique<reach::Map>(gripper_parts(g, open, angles[best.angle].phi_rad), reach::Pt{rx, ry}, level,
                                          around, travel_xy);
      }
      if (const auto path = in->path(drop, goal)) {
        for (const auto& q : *path) best.step.approach.push_back({q.x, q.y});
      }
      if (!best.step.drag()) {
        if (const auto path = out_maps[best.carry_key]->path(drop, goal)) {
          std::vector<reach::Pt> back(path->rbegin(), path->rend());
          back.push_back(drop);
          for (std::size_t n = 1; n < back.size(); ++n) best.step.route.push_back({back[n].x, back[n].y});
        }
      }
      if (best.step.approach.empty() || (!best.step.drag() && best.step.route.empty())) {
        result.skipped.push_back({t, "走得到但拉不直这条路"});
        continue;
      }
    }
    candidates.push_back(std::move(best.step));
    candidates.back().frees = static_cast<int>(i);  // 先借用来记下标
  }

  // 2. 周围干净的先抓, 再是挡着别人的, 再按路程
  for (auto& s : candidates) {
    const auto i = static_cast<std::size_t>(s.frees);
    s.frees = 0;
    for (std::size_t j = 0; j < seen.size(); ++j) {
      if (j != i && stuck[j] && gap(shapes[i], shapes[j]) < kTouching + (g.open > 0 ? g.finger : 0)) ++s.frees;
    }
  }
  // 每一轮从拍照点出发 (投放点旁边的那个), 抓完回投放点
  const control::Position from = cfg.look.empty() ? cfg.park : cfg.look.front();
  auto travel = [&](const Step& s) { return distance_xy(from, s.target.top) + distance_xy(s.target.top, cfg.drop); };
  // 叠起来的先拿 (最高的最先): 它挡路、挡相机, 拿掉以后下面那块才看得全
  auto tier = [&](const Step& s) {
    const double top = above_table(s.target.top.z);
    return reach_on && top > kStackTop ? std::floor(top / 5) : 0.0;
  };
  std::stable_sort(candidates.begin(), candidates.end(), [&](const Step& a, const Step& b) {
    if (a.drag() != b.drag()) return !a.drag();  // 拖不算抓走一块, 也会改变旁边: 能直接抓的先抓
    if (tier(a) != tier(b)) return tier(a) > tier(b);
    if (a.crowded != b.crowded) return !a.crowded;
    if (a.frees != b.frees) return a.frees > b.frees;
    return travel(a) < travel(b);
  });

  // 3. 放哪一格。自动时按抓的先后给新的类别分格子 (只是打算, 真正抓的时候 Sorter 才记下)
  Bins planned = bins;
  for (auto& s : candidates) {
    const int slot = planned.slot_for(s.target.label);
    if (slot == 0) {
      result.skipped.push_back({s.target, "储物盒的 " + std::to_string(bins.slots()) + " 格都分给别的类别了"});
      continue;
    }
    planned.assign(s.target.label, slot);
    s.bin = {s.target.label, slot};
    result.steps.push_back(s);
  }
  if (reach_on && allow_push && cfg.max_push_moves > 0 && result.steps.empty() && !cfg.floor.empty()) {
    plan_push(cfg, seen, bins, obstacles, shapes, margin, result);
  }
  return result;
}

// ---------------------------------------------------------------- 拨开
/// 一块都抓不了时: 两指合拢当推杆, 贴着底面把挡路的那块 (或夹不到的那块自己) 推开一小段, 重新看。
/// 只推放在托盘底面上、上面没压东西的; 推杆下去、走过来、推过去、退回去都要不碰别的; 推完要真的有能抓的才推
static void plan_push(const SorterConfig& cfg, const std::vector<Target>& seen, const Bins& bins,
                      const std::vector<Obstacle>& obstacles, const std::vector<std::vector<P>>& shapes,
                      const std::vector<double>& margin, Plan& result) {
  const Gripper& g = cfg.gripper;
  const double down = cfg.down(), level = (cfg.table_z - cfg.pick.travel_z) * down;
  auto above_table = [&](double z) { return (cfg.table_z - z) * down; };
  const reach::Pt drop{cfg.drop.x, cfg.drop.y}, travel_xy{cfg.travel.x, cfg.travel.y};
  const std::size_t n = seen.size();
  std::vector<double> top(n), base(n);
  std::vector<reach::Solid> solids;
  for (std::size_t j = 0; j < n; ++j) {
    top[j] = above_table(seen[j].top.z);
    base[j] = seen[j].height > 0 ? top[j] - seen[j].height : -1;
    solids.push_back({to_reach(shapes[j]), top[j], margin[j]});
  }
  auto movable = [&](std::size_t p) {
    if (base[p] > 3 || seen[p].label.rfind("不放:订单", 0) == 0) return false;
    for (std::size_t j = 0; j < n; ++j) {
      if (j != p && base[j] > 3 && base[j] >= top[p] - kRestTol && overlaps(outline(seen[p]), outline(seen[j]))) return false;
    }
    return true;
  };
  // 想让谁能抓: 抓不了、但认得出的, 高的在前
  std::vector<std::size_t> wanted;
  for (std::size_t i = 0; i < n; ++i) {
    if (seen[i].label.rfind("不放:", 0) != 0) wanted.push_back(i);
  }
  std::stable_sort(wanted.begin(), wanted.end(), [&](std::size_t a, std::size_t b) { return top[a] > top[b]; });
  // 怎么推:
  //   0: 两指合拢当一根推杆, 整个放在它背后 (背后要有 7 mm 的缝)
  //   1: 张开套在它两边, 往前走: 后面那根手指推, 前面那根走在它要去的空地上 (背后只要放得下一根手指)
  //   2: 张到最开, 整个在它背后, 前面那根手指的外面推 (背后只要放得下一根手指, 另一根隔开一个张开宽度)
  struct Push {
    std::size_t who = 0;
    double angle = 0, dist = 0, prefer = 0;
    int how = 0;
  };
  std::vector<double> gaps{g.open};  // 下位机能张到的宽度
  for (const auto& [pulse, w] : g.open_pulses) {
    if (w < g.open - 1) gaps.push_back(w);
  }
  std::sort(gaps.begin(), gaps.end());
  // 推的方向: 垂直于被推那块的某个面、过它中心 (推杆的平面贴着积木的平面, 推得直不打转); 圆的随便哪个方向
  auto directions = [&](std::size_t p) {
    std::vector<double> out;
    const auto& poly = shapes[p];
    for (std::size_t k = 0; k < poly.size(); ++k) {
      const P a = poly[k], b = poly[(k + 1) % poly.size()];
      double nx = b.y - a.y, ny = a.x - b.x;
      const double len = std::hypot(nx, ny);
      if (len < 10) continue;
      if (nx * (seen[p].top.x - a.x) + ny * (seen[p].top.y - a.y) < 0) nx = -nx, ny = -ny;
      out.push_back(std::atan2(ny, nx));
    }
    if (out.empty()) {
      for (int k = 0; k < 12; ++k) out.push_back(k * kPi / 6);
    }
    return out;
  };
  std::vector<Push> tries;
  for (const std::size_t i : wanted) {
    for (std::size_t p = 0; p < n; ++p) {
      if (!movable(p) || (p != i && gap(shapes[p], shapes[i]) > 15)) continue;
      const double away = p == i ? 0 : std::atan2(seen[p].top.y - seen[i].top.y, seen[p].top.x - seen[i].top.x);
      for (const double a : directions(p)) {
        const double turn = p == i ? 8 : 12 * (1 - std::cos(a - away));
        for (const double dist : {6.0, 12.0, 20.0, 30.0}) {
          for (int how = 0; how < 3; ++how) tries.push_back({p, a, dist, dist + turn + how, how});
        }
      }
    }
  }
  std::stable_sort(tries.begin(), tries.end(), [](const Push& a, const Push& b) { return a.prefer < b.prefer; });
  int replans = 0;
  std::map<std::string, int> no;  // 推法为什么不行 (调试日志用)
  for (const auto& t : tries) {
    const std::size_t p = t.who;
    const double dx = std::cos(t.angle), dy = std::sin(t.angle);
    double back = 0, front = 0;
    for (const auto& q : shapes[p]) {
      const double along = (q.x - seen[p].top.x) * dx + (q.y - seen[p].top.y) * dy;
      back = std::max(back, -along), front = std::max(front, along);
    }
    const double lead = 1.0;
    double wide = g.closed;  // 推的时候张开多宽
    if (t.how == 1) {        // 套在两边: 前面那根和它之间要留得下间隙, 加推完退的那一下
      const double need = back + front + lead + 1.5 + margin[p] + Step::kPushRetract;
      const auto it = std::lower_bound(gaps.begin(), gaps.end(), need);
      if (it == gaps.end()) continue;
      wide = *it;
    } else if (t.how == 2) {
      wide = g.open;
    }
    // 夹爪中点相对积木中心, 沿推的方向: 推它的那个面离它背面 lead
    const double at = t.how == 1 ? wide / 2 - back - lead : -(back + wide / 2 + g.finger + lead);
    const reach::Pt s{seen[p].top.x + dx * at, seen[p].top.y + dy * at};
    const double stroke = t.dist + lead;
    const reach::Pt e{s.x + dx * stroke, s.y + dy * stroke};
    // 合拢方向对着推的方向
    double roll = -1, phi = g.axis == 'y' ? kPi / 2 : 0.0;
    if (g.use_roll) {
      roll = phi_to_roll(t.angle * 180 / kPi, g.roll_offset, g.default_roll);
      phi = (roll - g.roll_offset) * kPi / 180;
    } else if (std::fabs(std::sin(t.angle - phi)) > 0.1) {
      continue;
    }
    const auto [rx, ry] = g.roll_shift(roll);
    auto inside_travel = [&](reach::Pt c) {
      return c.x - rx >= 0 && c.x - rx <= cfg.travel.x && c.y - ry >= 0 && c.y - ry <= cfg.travel.y;
    };
    if (!inside_travel(s) || !inside_travel(e)) { ++no["超行程"]; continue; }
    const double zt = base[p] + 6;  // 贴着底面推, 推不翻
    const reach::Pt back_off{e.x - dx * Step::kPushRetract, e.y - dy * Step::kPushRetract};  // 推完退一点再抬
    const auto rod = gripper_parts(g, wide, phi);
    std::vector<reach::Solid> rest;  // 要推的那块自己是故意去碰的: 起点离它背面 lead
    for (std::size_t j = 0; j < n; ++j) {
      if (j != p) rest.push_back(solids[j]);
    }
    if (reach::hits(rod, s, zt, rest) >= 0) { ++no["起点有东西"]; continue; }
    if (!touches_wall(cfg, wide, s.x, s.y, zt + 1, phi).empty()) { ++no["起点碰墙"]; continue; }
    if (reach::sweeps(rod, s, e, zt, rest) >= 0 || !touches_wall(cfg, wide, e.x, e.y, zt + 1, phi).empty()) { ++no["推杆路上碰"]; continue; }
    // 推过去的路和终点: 在平底里, 不撞同一层的别人
    const double mx = dx * t.dist, my = dy * t.dist;
    bool ok = true;
    for (const auto& q : shapes[p]) {
      ok = ok && cfg.floor.contains(q.x + mx, q.y + my) && (cfg.floor_cut <= 0 || q.x + mx + q.y + my <= cfg.floor_cut);
    }
    const std::vector<P> path = swept(shapes[p], mx, my);
    std::vector<P> there = shapes[p];
    for (auto& q : there) q.x += mx, q.y += my;
    bool inside_ok = ok;
    for (std::size_t j = 0; ok && j < n; ++j) {
      if (j == p || top[j] <= base[p] + 1 || base[j] >= top[p] - 1) continue;
      // 本来就挨着的: 只要求这一推不再靠近它, 而且推完离开了; 本来就远的: 全程隔开 1.5 mm
      const double now = signed_gap(shapes[p], shapes[j]), keep = 1.5 + margin[j];
      ok = now >= keep ? signed_gap(path, shapes[j]) >= keep
                       : signed_gap(path, shapes[j]) >= now - 0.05 && signed_gap(there, shapes[j]) >= now;
    }
    if (!ok) { ++no[inside_ok ? "推到别的块" : "推出平底"]; continue; }
    // 过去和回来的路
    reach::Map in(rod, {rx, ry}, level, solids, travel_xy);
    const auto to = in.path(drop, {s.x - rx, s.y - ry});
    if (!to) { ++no["走不过去"]; continue; }
    std::vector<Target> moved = seen;
    moved[p] = shifted(seen[p], mx, my);
    std::vector<reach::Solid> after_solids = solids;
    for (auto& q : after_solids[p].poly) q.x += mx, q.y += my;
    reach::Map out(rod, {rx, ry}, level, after_solids, travel_xy);
    const auto from = out.path(drop, {back_off.x - rx, back_off.y - ry});
    if (!from) { ++no["退不回来"]; continue; }
    if (++replans > 120) break;
    const Plan after = plan_impl(cfg, moved, bins, obstacles, false, false);
    if (after.steps.empty()) { ++no["推完还是抓不了"]; continue; }
    log::debug("拨开: 把 ", seen[p].label, " 朝 ", t.angle * 180 / kPi, " 度推 ", t.dist, " mm, 之后能抓 ", after.steps.size(), " 块");
    Step step;
    step.target = seen[p];
    step.roll = roll;
    step.open_gap = wide;
    if (wide < g.open - 0.5 && wide > g.closed + 0.5) {
      for (const auto& [pulse, w] : g.open_pulses) {
        if (std::fabs(w - wide) < 1e-6) step.open_pulse = pulse;
      }
    }
    step.grip_z = cfg.table_z - down * zt;
    step.aim_x = s.x - seen[p].top.x, step.aim_y = s.y - seen[p].top.y;
    step.push_x = dx * stroke, step.push_y = dy * stroke;
    step.slide_x = mx, step.slide_y = my;  // 推完这块挪了多少
    for (const auto& q : *to) step.approach.push_back({q.x, q.y});
    std::vector<reach::Pt> home(from->rbegin(), from->rend());
    home.push_back(drop);
    for (std::size_t k = 1; k < home.size(); ++k) step.route.push_back({home[k].x, home[k].y});
    result.steps.push_back(std::move(step));
    return;
  }
  std::string why = "拨开: 没找到推法 (" + std::to_string(tries.size()) + " 种)";
  for (const auto& [k, v] : no) why += " " + k + " " + std::to_string(v);
  log::debug(why);
}

Plan plan(const SorterConfig& cfg, const std::vector<Target>& seen, const Bins& bins,
          const std::vector<Obstacle>& obstacles) {
  return plan_impl(cfg, seen, bins, obstacles, true, true);
}

}  // namespace vision::task
