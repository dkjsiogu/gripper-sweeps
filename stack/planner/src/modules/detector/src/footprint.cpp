#include "footprint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace vision::detector {
namespace {

constexpr double kCell = 0.5;       ///< 俯视网格: 0.5 mm 一格
constexpr int kMaxCells = 600;      ///< 网格最多 300 mm 见方 (再大不可能是积木)
constexpr double kMargin = 2;       ///< 网格四周多留的边 (mm)
constexpr float kTopBand = 3;       ///< 顶面高度: 最高那一簇像素的上下这么多 (mm) 以内算顶面
constexpr float kShortEdge = 0.25f; ///< 数角时, 比平均边长的这么多倍还短的边是磨圆的角
constexpr double kMinTurn = 25 * CV_PI / 180;  ///< 数角时, 拐得比这少的不算角 (圆近似成八边形, 每个角拐 45 度)
constexpr int kMinColorPixels = 10;   ///< 量顶面颜色至少要这么多像素
/// 最高那一圈像素比顶面窄这么多 (宽度之比) 才算是一条棱。三角块实测约 0.2, 方块约 0.65 (边上深度不准, 比真的窄)
constexpr double kRidgeShare = 0.45;
/// 棱两边: 离棱 (按这一边顶面的宽度算) kFlankFrom ~ kFlankTo 的像素, 高度的中位数比棱低 kRidgeDrop 以上才算真的棱。
/// 三角块 (16.5 mm 高、底宽 30) 在那里低 7~12 mm; 方块的顶面是平的, 只差深度噪声 (1~2 mm)。
/// 不取到边上: 方块侧面的像素反投影出来就落在顶面的边上, 会把平顶也算低
constexpr double kFlankFrom = 0.4;
constexpr double kFlankTo = 0.75;
constexpr float kRidgeDrop = 5;

cv::Point2d apply(const cv::Matx33d& h, const cv::Point2d& p) {
  const cv::Vec3d q = h * cv::Vec3d(p.x, p.y, 1);
  return {q[0] / q[2], q[1] / q[2]};
}

/// 桌面上的俯视网格, 盖住剪影投到桌面高度和顶面高度的范围
class Grid {
 public:
  Grid(const Silhouette& s, const Scene& scene, const TablePlane& table, float top)
      : scene_(scene), table_(table) {
    const cv::Rect box(s.offset, s.mask.size());
    double x0 = std::numeric_limits<double>::max(), y0 = x0, x1 = -x0, y1 = -x0;
    for (const double z : {0.0, static_cast<double>(top)}) {
      const cv::Matx33d to_table = table.homography(scene.k, z).inv();
      for (const cv::Point2d c : {cv::Point2d(box.x, box.y), cv::Point2d(box.x + box.width, box.y),
                                  cv::Point2d(box.x, box.y + box.height),
                                  cv::Point2d(box.x + box.width, box.y + box.height)}) {
        const cv::Point2d p = apply(to_table, c);
        x0 = std::min(x0, p.x);
        x1 = std::max(x1, p.x);
        y0 = std::min(y0, p.y);
        y1 = std::max(y1, p.y);
      }
    }
    x0 -= kMargin;
    y0 -= kMargin;
    x1 += kMargin;
    y1 += kMargin;
    size_ = {static_cast<int>(std::ceil((x1 - x0) / kCell)) + 1, static_cast<int>(std::ceil((y1 - y0) / kCell)) + 1};
    // 格子 (i, j) -> 桌面 (x0 + i * cell, y1 - j * cell): 远处在上面, 和图像的方向一样
    to_table_ = cv::Matx33d(kCell, 0, x0, 0, -kCell, y1, 0, 0, 1);
  }

  bool valid() const {
    return size_.width >= 2 && size_.height >= 2 && size_.width <= kMaxCells && size_.height <= kMaxCells;
  }

  /// 图像里的掩码 (左上角在图像的 offset 处) 沿视线投到高度 z 的水平面上
  cv::Mat project(const cv::Mat& mask, cv::Point offset, double z) const {
    const cv::Matx33d crop(1, 0, -offset.x, 0, 1, -offset.y, 0, 0, 1);
    cv::Mat out;
    cv::warpPerspective(mask, out, crop * table_.homography(scene_.k, z) * to_table_, size_,
                        cv::INTER_NEAREST | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT, 0);
    return out;
  }

  /// 两个高度上的投影的交集 = 顶面。去掉一格宽的毛刺
  static cv::Mat face(const cv::Mat& lower, const cv::Mat& upper) {
    cv::Mat f = lower & upper;
    cv::morphologyEx(f, f, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
    return f;
  }

  cv::Point2f to_table(const cv::Point& cell) const {
    const cv::Point2d p = apply(to_table_, cv::Point2d(cell));
    return {static_cast<float>(p.x), static_cast<float>(p.y)};
  }

 private:
  const Scene& scene_;
  const TablePlane& table_;
  cv::Size size_;
  cv::Matx33d to_table_;
};

/// 多边形有几个角。两种假角要去掉:
///   - 尖角在图里总会被磨圆一点, approxPolyDP 在磨掉的地方多出一条短边 (一个角变成两个): 并成一个
///   - 边不太直 (顶面的一段边来自上平面的投影, 一段来自下平面的投影, 接缝处会弯一点): 拐得很少的点不算角
int count_corners(std::vector<cv::Point2f> poly) {
  while (poly.size() > 3) {
    const std::size_t n = poly.size();
    auto at = [&](std::size_t i) { return poly[i % n]; };
    double perimeter = 0, shortest = std::numeric_limits<double>::max(), flattest = CV_PI;
    std::size_t short_at = 0, flat_at = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const cv::Point2f a = at(i + n - 1), b = at(i), c = at(i + 1);
      const double len = cv::norm(c - b);
      perimeter += len;
      if (len < shortest) {
        shortest = len;
        short_at = i;
      }
      const double turn = std::abs(std::remainder(std::atan2(c.y - b.y, c.x - b.x) - std::atan2(b.y - a.y, b.x - a.x),
                                                  2 * CV_PI));
      if (turn < flattest) {
        flattest = turn;
        flat_at = i;
      }
    }
    if (flattest < kMinTurn) {
      poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(flat_at));
    } else if (shortest < kShortEdge * perimeter / static_cast<double>(n)) {
      poly[short_at] = (at(short_at) + at(short_at + 1)) * 0.5f;
      poly.erase(poly.begin() + static_cast<std::ptrdiff_t>((short_at + 1) % n));
    } else {
      break;
    }
  }
  return static_cast<int>(poly.size());
}

}  // namespace

cv::Point2f Footprint::center() const {
  const cv::Moments m = cv::moments(hull);
  if (std::abs(m.m00) < 1e-9) return hull.empty() ? cv::Point2f() : hull[0];
  return {static_cast<float>(m.m10 / m.m00), static_cast<float>(m.m01 / m.m00)};
}

Footprint top_face(const Silhouette& s, const Scene& scene, const TablePlane& table, float top,
                   const cv::Mat& hiders) {
  Footprint fp;
  fp.top = top;
  const Grid grid(s, scene, table, top);
  if (!grid.valid()) return fp;

  const cv::Mat upper = grid.project(s.mask, s.offset, top);
  cv::Mat lower = grid.project(s.mask, s.offset, 0);
  // 底边被挡住的话, 挡住它的东西就在它的剪影下面, 投到桌面高度后正好补上被截掉的那一截
  if (!hiders.empty()) lower |= grid.project(hiders, cv::Point(0, 0), 0);
  const cv::Mat face = Grid::face(lower, upper);
  const int n_upper = cv::countNonZero(upper);
  const int n_face = cv::countNonZero(face);
  fp.consistency = n_upper > 0 ? static_cast<float>(n_face) / static_cast<float>(n_upper) : 0;
  if (n_face < 9) return fp;

  // 顶面 = 交集里像样的几块 (至少是最大那块的 1/10) 的凸包。正常只有一块;
  // 两块积木被当成了一块时会有两块, 凸包把它们包在一起, 形状对不上任何一类, 就成了 "不认识"
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(face, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  double biggest = 0;
  for (const auto& c : contours) biggest = std::max(biggest, cv::contourArea(c));
  std::vector<cv::Point> points;
  for (const auto& c : contours) {
    if (cv::contourArea(c) < 0.1 * biggest) continue;
    points.insert(points.end(), c.begin(), c.end());
    ++fp.pieces;
  }
  std::vector<cv::Point> hull;
  cv::convexHull(points, hull);
  for (const auto& p : hull) fp.hull.push_back(grid.to_table(p));
  // 凸包穿过边上那一圈格子的中心, 比真实轮廓小半格: 面积按周长补上
  fp.area = static_cast<float>(cv::contourArea(fp.hull) + cv::arcLength(fp.hull, true) * kCell / 2);
  return fp;
}

Footprint direct_top_face(const Silhouette& s, const Scene& scene, const TablePlane& table, float top) {
  Footprint fp;
  fp.top = top;
  const Grid grid(s, scene, table, top);
  if (!grid.valid()) return fp;

  const cv::Mat upper = grid.project(s.mask, s.offset, top);
  cv::Mat face;
  cv::morphologyEx(upper, face, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
  const int n_face = cv::countNonZero(face);
  if (n_face < 9) return fp;
  fp.consistency = 0.7f;

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(face, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  double biggest = 0;
  for (const auto& c : contours) biggest = std::max(biggest, cv::contourArea(c));
  std::vector<cv::Point> points;
  for (const auto& c : contours) {
    if (cv::contourArea(c) < 0.1 * biggest) continue;
    points.insert(points.end(), c.begin(), c.end());
    ++fp.pieces;
  }
  if (points.size() < 3) return fp;
  std::vector<cv::Point> hull;
  cv::convexHull(points, hull);
  for (const auto& p : hull) fp.hull.push_back(grid.to_table(p));
  fp.area = static_cast<float>(cv::contourArea(fp.hull) + cv::arcLength(fp.hull, true) * kCell / 2);
  return fp;
}

Silhouette top_part(const Silhouette& s, const Scene& scene, float top) {
  const cv::Mat h = scene.height(cv::Rect(s.offset, s.mask.size()));
  cv::Mat lower = h < top - kTopBand;  // NaN 的比较是 false: 没深度的留着
  return {s.mask & ~lower, s.offset};
}

TopHeight measure_top(const Silhouette& s, const Scene& scene) {
  std::vector<float> heights;
  const cv::Mat h = scene.height(cv::Rect(s.offset, s.mask.size()));
  for (int y = 0; y < s.mask.rows; ++y) {
    const auto* m = s.mask.ptr<std::uint8_t>(y);
    const auto* hh = h.ptr<float>(y);
    for (int x = 0; x < s.mask.cols; ++x) {
      if (m[x] && std::isfinite(hh[x])) heights.push_back(hh[x]);
    }
  }
  TopHeight t;
  t.samples = static_cast<int>(heights.size());
  if (heights.empty()) {
    t.height = std::numeric_limits<float>::quiet_NaN();
    return t;
  }
  // 顶面是剪影里最高的一大片。从 90% 分位出发 (它在顶面那一簇里, 但被噪声往上带偏了),
  // 取它上下 kTopBand 以内的平均, 再以平均为中心取一次, 就落到那一簇的中间
  const auto it = heights.begin() + static_cast<std::ptrdiff_t>(0.9 * static_cast<double>(heights.size() - 1));
  std::nth_element(heights.begin(), it, heights.end());
  t.height = *it;
  for (int pass = 0; pass < 2; ++pass) {
    double sum = 0;
    int n = 0;
    for (const float h : heights) {
      if (std::abs(h - t.height) <= kTopBand) {
        sum += h;
        ++n;
      }
    }
    t.height = static_cast<float>(sum / n);
    t.share = static_cast<float>(n) / static_cast<float>(t.samples);
  }
  return t;
}

Ridge measure_ridge(const Silhouette& s, const Scene& scene, const TablePlane& table, float top,
                    const Footprint& face) {
  Ridge r;
  if (!std::isfinite(top) || face.empty()) return r;
  const cv::Mat h = scene.height(cv::Rect(s.offset, s.mask.size()));
  // 从 90% 分位往下 kTopBand。不用 top (measure_top 量的那一簇的平均): 斜面正对着相机时斜面上的像素特别多,
  // 那一簇的平均被拉低好几毫米, 上下 kTopBand 就成了斜面上很宽的一截, 看不出是一条棱
  std::vector<float> heights;
  for (int y = 0; y < s.mask.rows; ++y) {
    const auto* m = s.mask.ptr<std::uint8_t>(y);
    const auto* hh = h.ptr<float>(y);
    for (int x = 0; x < s.mask.cols; ++x) {
      if (m[x] && std::isfinite(hh[x])) heights.push_back(hh[x]);
    }
  }
  if (heights.size() < 20) return r;
  const auto it = heights.begin() + static_cast<std::ptrdiff_t>(0.9 * static_cast<double>(heights.size() - 1));
  std::nth_element(heights.begin(), it, heights.end());
  const float high = *it;
  // 用深度反投影出的真实位置 (不沿视线投到同一个高度: 斜面朝着相机时, 低 3 mm 的点会被往相机那边拖 3~4 mm, 带就宽了)
  const double fx = scene.k(0, 0), fy = scene.k(1, 1), cx = scene.k(0, 2), cy = scene.k(1, 2);
  std::vector<cv::Point2d> band;
  for (int y = 0; y < s.mask.rows; ++y) {
    const auto* m = s.mask.ptr<std::uint8_t>(y);
    const auto* hh = h.ptr<float>(y);
    const auto* d = scene.depth.ptr<float>(y + s.offset.y) + s.offset.x;
    for (int x = 0; x < s.mask.cols; ++x) {
      if (m[x] && std::isfinite(hh[x]) && hh[x] >= high - kTopBand) {
        const double u = x + s.offset.x, v = y + s.offset.y;
        const cv::Point3d q = table.to_table({(u - cx) / fx * d[x], (v - cy) / fy * d[x], d[x]});
        band.emplace_back(q.x, q.y);
      }
    }
  }
  if (band.size() < 20) return r;
  // 主方向 (协方差矩阵的特征向量)
  cv::Point2d c(0, 0);
  for (const auto& p : band) c += p;
  c *= 1.0 / static_cast<double>(band.size());
  double sxx = 0, syy = 0, sxy = 0;
  for (const auto& p : band) {
    const cv::Point2d d = p - c;
    sxx += d.x * d.x, syy += d.y * d.y, sxy += d.x * d.y;
  }
  const double n = static_cast<double>(band.size());
  sxx /= n, syy /= n, sxy /= n;
  const double mean = (sxx + syy) / 2, diff = std::sqrt((sxx - syy) * (sxx - syy) / 4 + sxy * sxy);
  const double major = mean + diff, minor = std::max(0.0, mean - diff);
  const double angle = 0.5 * std::atan2(2 * sxy, sxx - syy);
  const cv::Point2d dir(std::cos(angle), std::sin(angle));
  // 均匀分布在长 L 的线段上: 标准差 = L / sqrt(12)
  r.length = static_cast<float>(std::sqrt(12 * major));
  r.width = static_cast<float>(std::sqrt(12 * minor));
  r.center = cv::Point2f(c);
  r.direction = cv::Point2f(dir);
  // 顶面 (柱体模型量出的整个轮廓) 垂直于这条带的方向有多宽
  double lo = std::numeric_limits<double>::max(), hi = -lo;
  for (const auto& p : face.hull) {
    const double d = -(p.x - c.x) * dir.y + (p.y - c.y) * dir.x;
    lo = std::min(lo, d);
    hi = std::max(hi, d);
  }
  // 细长 (长宽比 > 1.6; 实测三角块 2.3, 方块 1.2), 而且比顶面窄得多 (平顶的积木这条带就是整个顶面, 只是边上深度不准会窄一点)
  r.found = r.length > 1.6f * r.width && r.width < kRidgeShare * (hi - lo);
  if (!r.found) return r;
  // 再看两边: 真的棱两边是斜面, 离棱一半远的地方已经低了一大截; 平顶的方块深度不准时 (反光、顶面量歪了)
  // 最高的那一圈也会是细长的一条, 但两边还是一样高 (例如反光导致的假棱, 两侧高度不变)
  std::vector<float> flank;
  for (int y = 0; y < s.mask.rows; ++y) {
    const auto* m = s.mask.ptr<std::uint8_t>(y);
    const auto* hh = h.ptr<float>(y);
    const auto* d = scene.depth.ptr<float>(y + s.offset.y) + s.offset.x;
    for (int x = 0; x < s.mask.cols; ++x) {
      if (!m[x] || !std::isfinite(hh[x]) || d[x] <= 0) continue;
      const double u = x + s.offset.x, v = y + s.offset.y;
      const cv::Point3d q = table.to_table({(u - cx) / fx * d[x], (v - cy) / fy * d[x], d[x]});
      const double across = -(q.x - c.x) * dir.y + (q.y - c.y) * dir.x;
      const double along = (q.x - c.x) * dir.x + (q.y - c.y) * dir.y;
      const double side = across > 0 ? hi : -lo;  // 这一边顶面有多宽
      if (side <= 0 || std::abs(along) > 0.5 * r.length) continue;
      const double k = std::abs(across) / side;
      if (k >= kFlankFrom && k <= kFlankTo) flank.push_back(hh[x]);
    }
  }
  if (flank.size() < 20) {  // 两边都看不到: 不敢说是棱
    r.found = false;
    return r;
  }
  const auto mid = flank.begin() + static_cast<std::ptrdiff_t>(flank.size() / 2);
  std::nth_element(flank.begin(), mid, flank.end());
  r.drop = high - *mid;
  r.found = r.drop >= kRidgeDrop;
  return r;
}

Features measure(const Footprint& face, const Silhouette& s, const Scene& scene, const TablePlane& table) {
  Features f;
  f.height = face.top;
  if (face.empty()) return f;

  // 形状: 最小外接矩形的长宽 (补上半格), 填充率, 角数
  const cv::RotatedRect rect = cv::minAreaRect(face.hull);
  f.length = static_cast<float>(std::max(rect.size.width, rect.size.height) + kCell);
  f.width = static_cast<float>(std::min(rect.size.width, rect.size.height) + kCell);
  f.fill = std::min(1.0f, face.area / (f.length * f.width));
  std::vector<cv::Point2f> corners;
  cv::approxPolyDP(face.hull, corners, std::max(0.8, 0.05 * std::sqrt(face.area)), true);
  f.corners = count_corners(corners);

  // 颜色: 顶面投回图像, 往里缩两个像素 (边上被模糊混进了侧面和托盘的颜色), 和剪影的交集, 取中位数
  const cv::Matx33d to_image = table.homography(scene.k, face.top);
  std::vector<cv::Point> polygon;
  for (const auto& p : face.hull) {
    const cv::Point2d q = apply(to_image, p);
    polygon.emplace_back(cvRound(q.x) - s.offset.x, cvRound(q.y) - s.offset.y);
  }
  cv::Mat top_pixels(s.mask.size(), CV_8U, cv::Scalar(0));
  cv::fillConvexPoly(top_pixels, polygon, cv::Scalar(255));
  cv::Mat inner;
  cv::erode(top_pixels, inner, cv::Mat::ones(5, 5, CV_8U));
  inner &= s.mask;
  if (cv::countNonZero(inner) < kMinColorPixels) inner = top_pixels & s.mask;  // 顶面太小: 少缩一点
  if (cv::countNonZero(inner) < kMinColorPixels) inner = s.mask;               // 还是太小: 用整个剪影
  f.lab = scene.median_lab(cv::Rect(s.offset, s.mask.size()), inner);
  return f;
}

}  // namespace vision::detector
