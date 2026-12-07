#include "separate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <set>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace vision::detector {
namespace {

constexpr double kCell = 1;    ///< 顶面上的点按 1 mm 的格子去重 (D435 在这个距离一个像素约 0.5 mm, 再细没有意义)
constexpr float kBand = 3;     ///< 顶面: 离顶面高度这么多 (mm) 以内的点 (和量顶面高度时一样宽)
constexpr int kAngles = 90;    ///< 直线的方向每 2 度试一个

/// 剪影里像素 (x, y) (剪影坐标) 的三维点, 桌面坐标系。没有深度返回 false
bool table_point(const Silhouette& s, const Scene& scene, const TablePlane& table, int x, int y, cv::Point3d& out) {
  const int u = x + s.offset.x, v = y + s.offset.y;
  const float d = scene.depth.at<float>(v, u);
  if (d <= 0) return false;
  const cv::Point3d camera((u - scene.k(0, 2)) / scene.k(0, 0) * d, (v - scene.k(1, 2)) / scene.k(1, 1) * d, d);
  out = table.to_table(camera);
  return true;
}

/// 按 (x, y) 排好序的点, 每个前缀 (前 k+1 个点) 的凸包面积。
/// Andrew 单调链: 点按 x 从小到大加进来时, 下链和上链合起来就是已加进来的点的凸包。
/// 两条链各记一个鞋带公式的叉积和, 弹出、压入时增减, 面积 = (下链 - 上链) / 2
std::vector<double> prefix_areas(const std::vector<cv::Point2d>& p) {
  std::vector<double> out(p.size(), 0);
  std::vector<std::size_t> lo, hi;
  double sum_lo = 0, sum_hi = 0;
  auto turn = [&](std::size_t o, std::size_t a, std::size_t b) { return (p[a] - p[o]).cross(p[b] - p[o]); };
  auto edge = [&](std::size_t a, std::size_t b) { return p[a].cross(p[b]); };
  for (std::size_t k = 0; k < p.size(); ++k) {
    while (lo.size() >= 2 && turn(lo[lo.size() - 2], lo.back(), k) <= 0) {
      sum_lo -= edge(lo[lo.size() - 2], lo.back());
      lo.pop_back();
    }
    if (!lo.empty()) sum_lo += edge(lo.back(), k);
    lo.push_back(k);
    while (hi.size() >= 2 && turn(hi[hi.size() - 2], hi.back(), k) >= 0) {
      sum_hi -= edge(hi[hi.size() - 2], hi.back());
      hi.pop_back();
    }
    if (!hi.empty()) sum_hi += edge(hi.back(), k);
    hi.push_back(k);
    out[k] = 0.5 * (sum_lo - sum_hi);
  }
  return out;
}

std::vector<cv::Point2f> hull_of(const std::vector<cv::Point2d>& points) {
  std::vector<cv::Point2f> f(points.begin(), points.end()), hull;
  if (f.size() >= 3) cv::convexHull(f, hull);
  return hull;
}

/// 直线 normal · p = offset 穿过凸多边形的长度
double chord_length(const std::vector<cv::Point2f>& poly, const cv::Point2d& normal, double offset) {
  const cv::Point2d along(-normal.y, normal.x);
  double lo = 1e18, hi = -1e18;
  for (std::size_t i = 0; i < poly.size(); ++i) {
    const cv::Point2d a = poly[i], b = poly[(i + 1) % poly.size()];
    const double sa = normal.dot(a) - offset, sb = normal.dot(b) - offset;
    if ((sa > 0) == (sb > 0) && sa != 0 && sb != 0) continue;
    const cv::Point2d x = sa == sb ? a : a + (b - a) * (sa / (sa - sb));
    lo = std::min(lo, along.dot(x));
    hi = std::max(hi, along.dot(x));
  }
  return hi > lo ? hi - lo : 0;
}

}  // namespace

std::optional<Cut> find_cut(const Silhouette& s, const Scene& scene, const TablePlane& table, float top,
                            float min_area) {
  // 顶面上的点 (桌面坐标 xy), 按格子去重
  std::set<std::pair<int, int>> cells;
  const cv::Mat h = scene.height(cv::Rect(s.offset, s.mask.size()));
  for (int y = 0; y < s.mask.rows; ++y) {
    const auto* m = s.mask.ptr<std::uint8_t>(y);
    const auto* hh = h.ptr<float>(y);
    for (int x = 0; x < s.mask.cols; ++x) {
      cv::Point3d p;
      if (!m[x] || !(hh[x] >= top - kBand) || !table_point(s, scene, table, x, y, p)) continue;
      cells.emplace(static_cast<int>(std::floor(p.x / kCell)), static_cast<int>(std::floor(p.y / kCell)));
    }
  }
  std::vector<cv::Point2d> points;
  points.reserve(cells.size());
  for (const auto& [i, j] : cells) points.emplace_back((i + 0.5) * kCell, (j + 0.5) * kCell);
  const std::vector<cv::Point2f> whole = hull_of(points);
  if (whole.size() < 3) return std::nullopt;
  const double whole_area = cv::contourArea(whole);
  if (whole_area < 2 * min_area) return std::nullopt;  // 装不下两块积木的顶面

  // 每个方向: 沿法向排序, 前缀和后缀的凸包面积一次算完, 每个能切的位置 (相邻两点之间) 都比一下
  Cut best;
  double best_sum = whole_area;
  bool found = false;
  std::vector<cv::Point2d> rotated(points.size());
  for (int a = 0; a < kAngles; ++a) {
    const double t = CV_PI * a / kAngles;
    const cv::Point2d n(std::cos(t), std::sin(t)), along(-n.y, n.x);
    for (std::size_t i = 0; i < points.size(); ++i) rotated[i] = {n.dot(points[i]), along.dot(points[i])};
    std::sort(rotated.begin(), rotated.end(), [](const cv::Point2d& p, const cv::Point2d& q) {
      return p.x < q.x || (p.x == q.x && p.y < q.y);
    });
    const std::vector<double> before = prefix_areas(rotated);
    std::vector<cv::Point2d> reversed(rotated.rbegin(), rotated.rend());
    for (auto& p : reversed) p = -p;  // 转 180 度: 从另一头按同样的顺序加
    const std::vector<double> after = prefix_areas(reversed);
    const std::size_t n_points = rotated.size();
    for (std::size_t k = 0; k + 1 < n_points; ++k) {
      if (rotated[k].x == rotated[k + 1].x) continue;  // 线不能穿过点
      const double first = before[k], second = after[n_points - 2 - k];
      if (first < min_area || second < min_area || first + second >= best_sum) continue;
      best_sum = first + second;
      best.normal = n;
      best.offset = (rotated[k].x + rotated[k + 1].x) / 2;
      best.parts[0] = first;
      best.parts[1] = second;
      found = true;
    }
  }
  if (!found) return std::nullopt;
  best.whole = whole_area;

  // 省下的地方: 在整体凸包里、两份的凸包外。看它是不是真的空的
  std::vector<cv::Point2d> split[2];
  for (const auto& p : points) split[best.side(p)].push_back(p);
  const std::vector<cv::Point2f> part0 = hull_of(split[0]), part1 = hull_of(split[1]);
  const cv::Rect2f box = cv::boundingRect(whole);
  int empty = 0, occupied = 0;
  for (double y = box.y + kCell / 2; y < box.y + box.height; y += kCell) {
    for (double x = box.x + kCell / 2; x < box.x + box.width; x += kCell) {
      const cv::Point2f c(static_cast<float>(x), static_cast<float>(y));
      if (cv::pointPolygonTest(whole, c, false) < 0) continue;
      if ((part0.size() >= 3 && cv::pointPolygonTest(part0, c, false) >= 0) ||
          (part1.size() >= 3 && cv::pointPolygonTest(part1, c, false) >= 0)) {
        continue;
      }
      // 顶面高度上的这一点 c 在图里落在哪个像素, 那个像素测到的点在哪:
      //   就在 c (一格以内): c 有东西 (一块积木从中间切开, 刀口就落在它自己的顶面上)
      //   比 c 远: 视线穿过了 c 什么都没碰到, c 是空的
      //   比 c 近: 被前面的东西挡住了, 不知道; 没有深度也不知道
      const cv::Point3d camera = table.to_camera({x, y, top});
      if (camera.z <= 0) continue;
      const int u = static_cast<int>(std::lround(scene.k(0, 0) * camera.x / camera.z + scene.k(0, 2)));
      const int v = static_cast<int>(std::lround(scene.k(1, 1) * camera.y / camera.z + scene.k(1, 2)));
      if (u < 0 || v < 0 || u >= scene.depth.cols || v >= scene.depth.rows) continue;
      const float d = scene.depth.at<float>(v, u);
      if (d <= 0) continue;
      const cv::Point3d seen = table.to_table({(u - scene.k(0, 2)) / scene.k(0, 0) * d, (v - scene.k(1, 2)) / scene.k(1, 1) * d, d});
      if (std::hypot(seen.x - x, seen.y - y) <= kCell * std::sqrt(2.0) && std::abs(seen.z - top) <= kBand) {
        ++occupied;
      } else if (d > camera.z) {
        ++empty;
      }
    }
  }
  best.empty = empty * kCell * kCell;
  best.occupied = occupied * kCell * kCell;
  best.chord = chord_length(whole, best.normal, best.offset);
  return best;
}

cv::Mat split_pixels(const Silhouette& s, const Scene& scene, const TablePlane& table, const Cut& cut) {
  cv::Mat out(s.mask.size(), CV_8U, cv::Scalar(0));
  std::deque<cv::Point> queue;  // 已经分好的像素, 从它们往没有深度的像素扩
  for (int y = 0; y < s.mask.rows; ++y) {
    for (int x = 0; x < s.mask.cols; ++x) {
      cv::Point3d p;
      if (!s.mask.at<std::uint8_t>(y, x) || !table_point(s, scene, table, x, y, p)) continue;
      out.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(1 + cut.side({p.x, p.y}));
      queue.emplace_back(x, y);
    }
  }
  while (!queue.empty()) {
    const cv::Point p = queue.front();
    queue.pop_front();
    for (const cv::Point d : {cv::Point(1, 0), cv::Point(-1, 0), cv::Point(0, 1), cv::Point(0, -1)}) {
      const cv::Point q = p + d;
      if (q.x < 0 || q.y < 0 || q.x >= out.cols || q.y >= out.rows) continue;
      if (!s.mask.at<std::uint8_t>(q) || out.at<std::uint8_t>(q)) continue;
      out.at<std::uint8_t>(q) = out.at<std::uint8_t>(p);
      queue.push_back(q);
    }
  }
  // 深度在边上不准 (前后两块的像素混在一起) 会在另一块里留下零星几个: 每一份只留最大的一片
  for (const std::uint8_t mine : {std::uint8_t{1}, std::uint8_t{2}}) {
    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(out == mine, labels, stats, centroids, 4, CV_32S);
    int biggest = 0;
    for (int i = 1; i < n; ++i) {
      if (!biggest || stats.at<int>(i, cv::CC_STAT_AREA) > stats.at<int>(biggest, cv::CC_STAT_AREA)) biggest = i;
    }
    for (int i = 1; i < n; ++i) {
      if (i != biggest) out.setTo(3 - mine, labels == i);
    }
  }
  return out;
}

}  // namespace vision::detector
