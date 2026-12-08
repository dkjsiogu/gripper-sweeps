#include "reach.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace vision::task::reach {
namespace {

void span(const Poly& p, double nx, double ny, double& lo, double& hi) {
  lo = std::numeric_limits<double>::max(), hi = -lo;
  for (const auto& q : p) {
    const double d = q.x * nx + q.y * ny;
    lo = std::min(lo, d), hi = std::max(hi, d);
  }
}

/// 按两个凸多边形各边的法向做分离轴, 间隙按法向距离算 (拐角处偏保守)
Region region(const Poly& part, const Poly& solid, double margin) {
  Region r;
  for (const Poly* poly : {&part, &solid}) {
    const std::size_t n = poly->size();
    if (n < 2) continue;
    for (std::size_t i = 0; i < n; ++i) {
      const Pt a = (*poly)[i], b = (*poly)[(i + 1) % n];
      double nx = b.y - a.y, ny = a.x - b.x;
      const double len = std::hypot(nx, ny);
      if (len < 1e-9) continue;
      nx /= len, ny /= len;
      if (nx < -1e-12 || (std::fabs(nx) <= 1e-12 && ny < 0)) nx = -nx, ny = -ny;  // 同一个方向只留一条
      bool have = false;
      for (const auto& s : r.strips) have = have || (std::fabs(s.nx - nx) < 1e-9 && std::fabs(s.ny - ny) < 1e-9);
      if (have) continue;
      double plo, phi, slo, shi;
      span(part, nx, ny, plo, phi);
      span(solid, nx, ny, slo, shi);
      r.strips.push_back({nx, ny, slo - phi - margin, shi - plo + margin});
    }
  }
  return r;
}

bool contains(const Region& r, Pt c) {
  for (const auto& s : r.strips) {
    const double d = s.nx * c.x + s.ny * c.y;
    if (d <= s.lo || d >= s.hi) return false;
  }
  return !r.strips.empty();
}

bool crosses(const Region& r, Pt a, Pt b) {
  double t0 = 0, t1 = 1;
  for (const auto& s : r.strips) {
    const double d0 = s.nx * a.x + s.ny * a.y, dd = s.nx * (b.x - a.x) + s.ny * (b.y - a.y);
    if (std::fabs(dd) < 1e-12) {
      if (d0 <= s.lo || d0 >= s.hi) return false;
      continue;
    }
    double u = (s.lo - d0) / dd, v = (s.hi - d0) / dd;
    if (u > v) std::swap(u, v);
    t0 = std::max(t0, u), t1 = std::min(t1, v);
    if (t0 >= t1) return false;
  }
  return !r.strips.empty();
}

double cross3(const Pt& o, const Pt& a, const Pt& b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); }

constexpr double kStep = 1.0;     ///< 网格 (mm)
constexpr double kInflate = 0.75; ///< 网格上多让这么多, 相邻格子之间走直线就一定不碰 (大于半条对角线)

}  // namespace

Poly hull(Poly pts) {
  if (pts.size() < 3) return pts;
  std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
  Poly h(2 * pts.size());
  std::size_t k = 0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    while (k >= 2 && cross3(h[k - 2], h[k - 1], pts[i]) <= 0) --k;
    h[k++] = pts[i];
  }
  for (std::size_t i = pts.size() - 1, t = k + 1; i-- > 0;) {
    while (k >= t && cross3(h[k - 2], h[k - 1], pts[i]) <= 0) --k;
    h[k++] = pts[i];
  }
  h.resize(k - 1);
  return h;
}

bool overlap(const Poly& a, const Poly& b) { return contains(region(a, b, 0), {0, 0}); }

double separation(const Poly& a, const Poly& b) {
  double best = -std::numeric_limits<double>::max();
  for (const auto& s : region(a, b, 0).strips) best = std::max({best, s.lo, -s.hi});
  return best;
}

std::vector<Region> build_regions(const std::vector<Part>& parts, Pt shift, double tip, const std::vector<Solid>& solids) {
  std::vector<Region> out;
  for (const auto& p : parts) {
    for (std::size_t j = 0; j < solids.size(); ++j) {
      const Solid& s = solids[j];
      if (tip + p.z0 >= s.top + p.down || tip + p.z1 <= 0 || s.poly.empty()) continue;  // 高度上够不着
      Region r = region(p.poly, s.poly, p.side + s.margin);
      for (auto& q : r.strips) {  // 夹爪中点 -> 指令坐标
        const double d = q.nx * shift.x + q.ny * shift.y;
        q.lo -= d, q.hi -= d;
      }
      r.solid = static_cast<int>(j);
      out.push_back(std::move(r));
    }
  }
  return out;
}

int hits_regions(const std::vector<Region>& regs, Pt c) {
  for (const auto& r : regs) {
    if (contains(r, c)) return r.solid;
  }
  return -1;
}

int sweeps_regions(const std::vector<Region>& regs, Pt a, Pt b) {
  for (const auto& r : regs) {
    if (crosses(r, a, b)) return r.solid;
  }
  return -1;
}

int hits(const std::vector<Part>& parts, Pt c, double tip, const std::vector<Solid>& solids) {
  return hits_regions(build_regions(parts, {}, tip, solids), c);
}

int sweeps(const std::vector<Part>& parts, Pt a, Pt b, double tip, const std::vector<Solid>& solids) {
  return sweeps_regions(build_regions(parts, {}, tip, solids), a, b);
}

Map::Map(std::vector<Region> regions, Pt travel) : regions_(std::move(regions)), travel_(travel) {}

Map::Map(std::vector<Part> parts, Pt shift, double tip, std::vector<Solid> solids, Pt travel)
    : Map(build_regions(parts, shift, tip, solids), travel) {}

bool Map::free_segment(Pt a, Pt b) const { return sweeps_regions(regions_, a, b) < 0; }

void Map::build() {
  nx_ = static_cast<int>(std::ceil(travel_.x / kStep)) + 1;
  ny_ = static_cast<int>(std::ceil(travel_.y / kStep)) + 1;
  sx_ = travel_.x / (nx_ - 1), sy_ = travel_.y / (ny_ - 1);
  std::vector<char> blocked(static_cast<std::size_t>(nx_ * ny_), 0);
  for (const auto& r : regions_) {
    if (r.strips.empty()) continue;
    // 在行程的 X 范围内，每条膨胀后的带子都限制了可能相交的行。向外取整后再精确扫行。
    double y0 = 0, y1 = travel_.y;
    for (const auto& s : r.strips) {
      if (s.ny == 0) continue;
      const double dx = std::fabs(s.nx) < 1e-12 ? 0.0 : s.nx * travel_.x;
      double lo = (s.lo - kInflate - std::max(0.0, dx)) / s.ny;
      double hi = (s.hi + kInflate - std::min(0.0, dx)) / s.ny;
      if (lo > hi) std::swap(lo, hi);
      y0 = std::max(y0, lo), y1 = std::min(y1, hi);
    }
    if (y0 > y1) continue;
    const int last = std::min(ny_ - 1, static_cast<int>(std::ceil(y1 / sy_)));
    for (int j = static_cast<int>(std::floor(y0 / sy_)); j <= last; ++j) {
      const double y = j * sy_;
      double x0 = -sx_, x1 = travel_.x + sx_;
      for (const auto& s : r.strips) {
        if (std::fabs(s.nx) < 1e-12) {
          const double d = s.ny * y;
          if (d <= s.lo - kInflate || d >= s.hi + kInflate) {
            x1 = x0;
            break;
          }
          continue;
        }
        double u = (s.lo - kInflate - s.ny * y) / s.nx, v = (s.hi + kInflate - s.ny * y) / s.nx;
        if (u > v) std::swap(u, v);
        x0 = std::max(x0, u), x1 = std::min(x1, v);
        if (x1 <= x0) break;
      }
      if (x1 <= x0 || x1 < 0 || x0 > travel_.x) continue;
      const int i0 = std::max(0, static_cast<int>(std::floor(x0 / sx_)) + 1);
      const int i1 = std::min(nx_ - 1, static_cast<int>(std::ceil(x1 / sx_)) - 1);
      for (int i = i0; i <= i1; ++i) blocked[static_cast<std::size_t>(j * nx_ + i)] = 1;
    }
  }
  parent_.assign(static_cast<std::size_t>(nx_ * ny_), -1);
  std::vector<int> queue;
  queue.reserve(parent_.size());
  // 起点 (投放点) 附近能直接走到的格子
  const int si = static_cast<int>(std::lround(built_from_.x / sx_)), sj = static_cast<int>(std::lround(built_from_.y / sy_));
  for (int dj = -3; dj <= 3; ++dj) {
    for (int di = -3; di <= 3; ++di) {
      const int i = si + di, j = sj + dj;
      if (i < 0 || j < 0 || i >= nx_ || j >= ny_) continue;
      const int k = j * nx_ + i;
      if (blocked[static_cast<std::size_t>(k)] || !free_segment(built_from_, {i * sx_, j * sy_})) continue;
      parent_[static_cast<std::size_t>(k)] = k;
      queue.push_back(k);
    }
  }
  static const int kDir[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const int k = queue[head];
    for (const auto& d : kDir) {
      const int i = k % nx_ + d[0], j = k / nx_ + d[1];
      if (i < 0 || j < 0 || i >= nx_ || j >= ny_) continue;
      const int n = j * nx_ + i;
      if (parent_[static_cast<std::size_t>(n)] >= 0 || blocked[static_cast<std::size_t>(n)]) continue;
      parent_[static_cast<std::size_t>(n)] = k;
      queue.push_back(n);
    }
  }
  built_ = true;
}

bool Map::blocked_at(Pt c) const { return hits_regions(regions_, c) >= 0; }

int Map::entry(Pt start, Pt goal) {
  if (!built_ || built_from_.x != start.x || built_from_.y != start.y) built_from_ = start, build();
  // 终点附近到得了、能直接走到终点的格子
  const int gi = static_cast<int>(std::lround(goal.x / sx_)), gj = static_cast<int>(std::lround(goal.y / sy_));
  int end = -1;
  double best = std::numeric_limits<double>::max();
  for (int dj = -3; dj <= 3; ++dj) {
    for (int di = -3; di <= 3; ++di) {
      const int i = gi + di, j = gj + dj;
      if (i < 0 || j < 0 || i >= nx_ || j >= ny_) continue;
      const int k = j * nx_ + i;
      if (parent_[static_cast<std::size_t>(k)] < 0) continue;
      const double d = std::hypot(i * sx_ - goal.x, j * sy_ - goal.y);
      if (d < best && free_segment({i * sx_, j * sy_}, goal)) best = d, end = k;
    }
  }
  return end;
}

bool Map::reachable(Pt start, Pt goal) {
  if (blocked_at(goal) || blocked_at(start)) return false;
  if (free_segment(start, goal)) return true;
  for (const Pt corner : {Pt{goal.x, start.y}, Pt{start.x, goal.y}}) {
    if (free_segment(start, corner) && free_segment(corner, goal)) return true;
  }
  return entry(start, goal) >= 0;
}

std::optional<std::vector<Pt>> Map::path(Pt start, Pt goal) {
  if (blocked_at(goal) || blocked_at(start)) return std::nullopt;
  // 直走, 先 X 后 Y, 先 Y 后 X: 多数时候就够了
  if (free_segment(start, goal)) return std::vector<Pt>{goal};
  for (const Pt corner : {Pt{goal.x, start.y}, Pt{start.x, goal.y}}) {
    if (free_segment(start, corner) && free_segment(corner, goal)) return std::vector<Pt>{corner, goal};
  }
  const int end = entry(start, goal);
  if (end < 0) return std::nullopt;
  std::vector<Pt> chain{goal};
  for (int k = end;; k = parent_[static_cast<std::size_t>(k)]) {
    chain.push_back({(k % nx_) * sx_, (k / nx_) * sy_});
    if (parent_[static_cast<std::size_t>(k)] == k) break;
  }
  chain.push_back(start);
  std::reverse(chain.begin(), chain.end());
  // 拉直: 每次跳到能直接走到的最远一点
  std::vector<Pt> out;
  for (std::size_t at = 0; at + 1 < chain.size();) {
    std::size_t next = chain.size() - 1;
    while (next > at + 1 && !free_segment(chain[at], chain[next])) --next;
    if (!free_segment(chain[at], chain[next])) return std::nullopt;  // 网格留的余量保证相邻格子之间是通的
    out.push_back(chain[next]);
    at = next;
  }
  return out;
}

}  // namespace vision::task::reach
