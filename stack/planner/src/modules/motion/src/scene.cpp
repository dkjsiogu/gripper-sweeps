#include "vision/motion/scene.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace vision::motion {
namespace {

constexpr double kPi = 3.14159265358979323846;

double cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }

/// 点到线段的距离
double seg_dist(Vec2 p, Vec2 a, Vec2 b) {
  const Vec2 ab = b - a;
  const double len2 = dot(ab, ab);
  double t = len2 > 0 ? dot(p - a, ab) / len2 : 0;
  t = std::clamp(t, 0.0, 1.0);
  return norm(p - (a + t * ab));
}

/// 点到凸多边形的距离 (在里面 = 0)。顶点顺时针、逆时针都可以
double poly_dist(Vec2 p, const std::vector<Vec2>& poly) {
  if (poly.empty()) return std::numeric_limits<double>::infinity();
  if (poly.size() == 1) return norm(p - poly[0]);
  bool pos = false, neg = false;
  double d = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < poly.size(); ++k) {
    const Vec2 a = poly[k], b = poly[(k + 1) % poly.size()];
    const double c = cross(b - a, p - a);
    if (c > 0) pos = true;
    if (c < 0) neg = true;
    d = std::min(d, seg_dist(p, a, b));
  }
  return (pos && neg) || poly.size() < 3 ? d : 0;
}

std::vector<Vec2> rect(double u0, double u1, double v0, double v1) { return {{u0, v0}, {u1, v0}, {u1, v1}, {u0, v1}}; }

std::vector<Vec2> octagon(double r) {
  std::vector<Vec2> p;
  for (int k = 0; k < 8; ++k) {
    const double a = (k + 0.5) * kPi / 4;
    p.push_back({r / std::cos(kPi / 8) * std::cos(a), r / std::cos(kPi / 8) * std::sin(a)});  // 外接, 罩住整个圆
  }
  return p;
}

void add_fingers(std::vector<Part>& parts, const GripperGeometry& g, double inner_half, double depth) {
  const double t = g.finger_thickness, w = g.finger_width / 2;
  parts.push_back({"finger+", rect(inner_half, inner_half + t, -w, w), depth});
  parts.push_back({"finger-", rect(-inner_half - t, -inner_half, -w, w), depth});
}

}  // namespace

HeightField::HeightField(double x0, double y0, double x1, double y1, double res, double floor_z)
    : x0_(x0), y0_(y0), res_(res), floor_a_(floor_z) {
  nx_ = std::max(1, static_cast<int>(std::ceil((x1 - x0) / res)));
  ny_ = std::max(1, static_cast<int>(std::ceil((y1 - y0) / res)));
  top_.assign(static_cast<std::size_t>(nx_) * ny_, static_cast<float>(floor_z));
}

int HeightField::index_x(double x) const { return static_cast<int>(std::floor((x - x0_) / res_)); }
int HeightField::index_y(double y) const { return static_cast<int>(std::floor((y - y0_) / res_)); }

double HeightField::at(double x, double y) const { return cell(index_x(x), index_y(y)); }

void HeightField::set_floor_plane(double a, double bx, double by) {
  for (int j = 0; j < ny_; ++j) {
    for (int i = 0; i < nx_; ++i) {
      const double x = x0_ + (i + 0.5) * res_, y = y0_ + (j + 0.5) * res_;
      float& t = top_[static_cast<std::size_t>(j) * nx_ + i];
      const double old_floor = floor_at(x, y);
      const double new_floor = a + bx * x + by * y;
      // 加上去的东西 (比旧底面高的) 保持离底面的高度不变
      t = static_cast<float>(t < old_floor - 1e-6 ? new_floor - (old_floor - t) : new_floor);
    }
  }
  floor_a_ = a;
  floor_bx_ = bx;
  floor_by_ = by;
}

namespace {
template <class F>
void for_cells_touching(const HeightField& f, const std::vector<Vec2>& poly, F&& fn) {
  if (poly.empty()) return;
  double xa = poly[0].x, xb = xa, ya = poly[0].y, yb = ya;
  for (const auto& p : poly) {
    xa = std::min(xa, p.x), xb = std::max(xb, p.x), ya = std::min(ya, p.y), yb = std::max(yb, p.y);
  }
  // 格子和多边形有重叠就算 (格子中心到多边形的距离 <= 半个对角线): 宁可多罩, 不能漏
  const double half_diag = f.res() * std::sqrt(0.5);
  const int i0 = std::max(0, f.index_x(xa - half_diag)), i1 = std::min(f.nx() - 1, f.index_x(xb + half_diag));
  const int j0 = std::max(0, f.index_y(ya - half_diag)), j1 = std::min(f.ny() - 1, f.index_y(yb + half_diag));
  for (int j = j0; j <= j1; ++j) {
    for (int i = i0; i <= i1; ++i) {
      const Vec2 c{f.x0() + (i + 0.5) * f.res(), f.y0() + (j + 0.5) * f.res()};
      if (poly_dist(c, poly) <= half_diag) fn(i, j, c);
    }
  }
}
}  // namespace

void HeightField::raise_polygon(const std::vector<Vec2>& poly, double top_z) {
  for_cells_touching(*this, poly, [&](int i, int j, Vec2) {
    float& t = top_[static_cast<std::size_t>(j) * nx_ + i];
    t = std::min(t, static_cast<float>(top_z));
  });
}

void HeightField::raise_polygon_above_floor(const std::vector<Vec2>& poly, double height) {
  for_cells_touching(*this, poly, [&](int i, int j, Vec2 c) {
    float& t = top_[static_cast<std::size_t>(j) * nx_ + i];
    t = std::min(t, static_cast<float>(floor_at(c.x, c.y) - height));
  });
}

Effector Effector::open(const GripperGeometry& g) {
  Effector e;
  e.roll_offset = g.roll_offset;
  add_fingers(e.parts, g, g.open_gap / 2, -g.open_rise);
  e.parts.push_back({"body", octagon(g.body_radius), -g.finger_length});
  return e;
}

Effector Effector::closed(const GripperGeometry& g) {
  Effector e;
  e.roll_offset = g.roll_offset;
  add_fingers(e.parts, g, g.closed_gap / 2, 0);
  e.parts.push_back({"body", octagon(g.body_radius), -g.finger_length});
  return e;
}

Effector Effector::holding(const GripperGeometry& g, double width, double length, double below) {
  Effector e;
  e.roll_offset = g.roll_offset;
  add_fingers(e.parts, g, width / 2, 0);
  e.parts.push_back({"block", rect(-width / 2, width / 2, -length / 2, length / 2), below});
  e.parts.push_back({"body", octagon(g.body_radius), -g.finger_length});
  return e;
}

Footprint rasterize(const Effector& effector, double roll_lo, double roll_hi, double res, double margin) {
  if (roll_lo > roll_hi) std::swap(roll_lo, roll_hi);
  double reach = 0;
  for (const auto& part : effector.parts)
    for (const auto& p : part.outline) reach = std::max(reach, norm(p));
  // 参考点在自己那一格里的任意位置、目标格子的任意位置都要罩住: 再扩 res·√2
  const double grow = margin + res * std::sqrt(2.0);
  // 转角的步长: 最远处转一步走过的弧长不超过半格
  const double step = reach > 0 ? std::min(2.0, (0.5 * res / reach) * 180 / kPi) : 2.0;
  const int half = static_cast<int>(std::ceil((reach + grow) / res)) + 1;
  const int side = 2 * half + 1;
  std::vector<float> depth(static_cast<std::size_t>(side) * side, -std::numeric_limits<float>::infinity());

  const int steps = std::max(1, static_cast<int>(std::ceil((roll_hi - roll_lo) / step)));
  for (int k = 0; k <= steps; ++k) {
    const double roll = roll_lo + (roll_hi - roll_lo) * k / steps;
    const double phi = (roll - effector.roll_offset) * kPi / 180;
    const double c = std::cos(phi), s = std::sin(phi);
    for (const auto& part : effector.parts) {
      std::vector<Vec2> poly;
      for (const auto& p : part.outline) poly.push_back({c * p.x - s * p.y, s * p.x + c * p.y});
      double xa = 1e9, xb = -1e9, ya = 1e9, yb = -1e9;
      for (const auto& p : poly) xa = std::min(xa, p.x), xb = std::max(xb, p.x), ya = std::min(ya, p.y), yb = std::max(yb, p.y);
      const int i0 = std::max(-half, static_cast<int>(std::floor((xa - grow) / res)));
      const int i1 = std::min(half, static_cast<int>(std::ceil((xb + grow) / res)));
      const int j0 = std::max(-half, static_cast<int>(std::floor((ya - grow) / res)));
      const int j1 = std::min(half, static_cast<int>(std::ceil((yb + grow) / res)));
      for (int j = j0; j <= j1; ++j) {
        for (int i = i0; i <= i1; ++i) {
          if (poly_dist({i * res, j * res}, poly) > grow) continue;
          float& d = depth[static_cast<std::size_t>(j + half) * side + (i + half)];
          d = std::max(d, static_cast<float>(part.depth));
        }
      }
    }
  }
  Footprint fp;
  for (int j = -half; j <= half; ++j) {
    for (int i = -half; i <= half; ++i) {
      const float d = depth[static_cast<std::size_t>(j + half) * side + (i + half)];
      if (d == -std::numeric_limits<float>::infinity()) continue;
      fp.di.push_back(i);
      fp.dj.push_back(j);
      fp.depth.push_back(d);
    }
  }
  return fp;
}

Profile clearance(const HeightField& field, const Footprint& fp, Vec2 p0, Vec2 p1, double band, double ds,
                  double margin) {
  Profile prof;
  const Vec2 d = p1 - p0;
  const double length = norm(d);
  const Vec2 t = length > 1e-9 ? (1.0 / length) * d : Vec2{1, 0};
  const Vec2 n{-t.y, t.x};
  const std::size_t ns = length > 1e-9 ? static_cast<std::size_t>(std::ceil(length / ds)) + 1 : 1;
  prof.length = length;
  prof.ds = ns > 1 ? length / double(ns - 1) : ds;
  prof.zmax.resize(ns);
  const int nl = band > 0 ? static_cast<int>(std::ceil(band / field.res())) : 0;
  for (std::size_t k = 0; k < ns; ++k) {
    const Vec2 c = p0 + (double(k) * prof.ds) * t;
    double z = std::numeric_limits<double>::infinity();
    for (int l = -nl; l <= nl; ++l) {
      const Vec2 q = nl > 0 ? c + (band * l / nl) * n : c;
      const int ci = field.index_x(q.x), cj = field.index_y(q.y);
      for (std::size_t f = 0; f < fp.size(); ++f)
        z = std::min(z, field.cell(ci + fp.di[f], cj + fp.dj[f]) - double(fp.depth[f]));
    }
    prof.zmax[k] = z - margin;
  }
  return prof;
}

}  // namespace vision::motion
