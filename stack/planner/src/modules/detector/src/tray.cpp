#include "tray.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <opencv2/imgproc.hpp>

namespace vision::detector {
namespace {

constexpr float kFloorMm = 2.5f;     ///< 离桌面这么近 (mm) 算桌面
constexpr int kMinPixels = 200;      ///< 学托盘颜色、求托盘范围至少要这么多像素
constexpr float kMinSigma = 1.0f;    ///< 颜色标准差至少按 1 算 (托盘颜色特别均匀时不至于过分敏感)
constexpr float kMinLightness = 8;   ///< 比这暗的像素颜色全是噪声, 不算托盘色
constexpr float kMaxShade = 2.5f;    ///< 按亮度缩放颜色最多缩放这么多倍 (影子里的墙比底面暗一半左右)
constexpr float kLowest = -5;        ///< 求托盘范围只用这个高度范围 (mm) 里的点
constexpr float kHighest = 80;
constexpr int kMinPart = 30;         ///< 被积木隔开的一片托盘 (比如一面墙) 至少要有这么多个有深度的点
constexpr double kOnTray = 0.6;      ///< 而且有深度的点里至少这么多在托盘的高度范围里
constexpr double kNearTray = 40;     ///< 而且离托盘的主体不超过这么远 (mm): 隔着一排积木
constexpr int kJoin = 9;             ///< 图里托盘色的几片隔着这么多像素以内的缝, 连成一片 (见 covers)
constexpr float kSameHue = 20;       ///< 色调和托盘差不到这么多度算同一个色调 (见 same_hue)
constexpr float kHueLength = 0.5f;   ///< 色调向量比这短: 灰白色、很暗, 或者色调乱的, 不算
constexpr float kSaturatedTray = 20; ///< 托盘色 ab 模长低于此值视为白/灰无彩色托盘 (不用色相角, 防止吞掉同色相的蓝积木)
/// 最大的一个连通块 (没有就是全 0)
cv::Mat largest(const cv::Mat& mask, int connectivity) {
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids, connectivity, CV_32S);
  int biggest = 0, area = 0;
  for (int i = 1; i < n; ++i) {
    if (stats.at<int>(i, cv::CC_STAT_AREA) > area) {
      area = stats.at<int>(i, cv::CC_STAT_AREA);
      biggest = i;
    }
  }
  return biggest ? cv::Mat(labels == biggest) : cv::Mat::zeros(mask.size(), CV_8U);
}

}  // namespace

std::optional<Tray> Tray::find(const Scene& scene, const TablePlane& table, float color_distance) {
  // 1. 颜色: 从桌面像素里最大的一片 (托盘底面) 学。托盘外面的桌子、地板就算和托盘底面一样高, 也被墙隔开了
  cv::Mat flat(scene.height.size(), CV_8U);
  for (int y = 0; y < flat.rows; ++y) {
    const auto* h = scene.height.ptr<float>(y);
    auto* f = flat.ptr<std::uint8_t>(y);
    for (int x = 0; x < flat.cols; ++x) f[x] = std::abs(h[x]) < kFloorMm ? 255 : 0;  // NaN -> 0
  }
  const cv::Mat seed = largest(flat, 4);
  if (cv::countNonZero(seed) < kMinPixels) return std::nullopt;
  // 颜色先按亮度缩放到底面的平均亮度 (同一种颜色在影子里 a、b 跟着 L 等比例变小): 墙在影子里也还是托盘色
  const float reference = scene.median_lab(seed)[0] + 16;
  auto shade = [&](const cv::Vec3f& lab) {
    const float k = std::clamp(reference / std::max(lab[0] + 16, 1.0f), 1 / kMaxShade, kMaxShade);
    return cv::Vec2f(lab[1] * k, lab[2] * k);
  };
  std::vector<cv::Vec2f> ab;
  for (int y = 0; y < seed.rows; ++y) {
    const auto* s = seed.ptr<std::uint8_t>(y);
    const auto* l = scene.lab.ptr<cv::Vec3f>(y);
    for (int x = 0; x < seed.cols; ++x) {
      if (s[x]) ab.push_back(shade(l[x]));
    }
  }

  // 稳健估计: 从中位数出发, 反复去掉 3 个标准差以外的点 (托盘上的污渍、反光、混进来的积木边缘)
  auto median = [&](int c) {
    std::vector<float> v(ab.size());
    for (std::size_t i = 0; i < ab.size(); ++i) v[i] = ab[i][c];
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
  };
  cv::Vec2d mean(median(0), median(1));
  cv::Matx22d cov(25, 0, 0, 25);
  for (int it = 0; it < 5; ++it) {
    const cv::Matx22d inv = cov.inv();
    cv::Vec2d sum(0, 0);
    cv::Matx22d sq = cv::Matx22d::zeros();
    int n = 0;
    for (const auto& p : ab) {
      const cv::Vec2d q(p[0] - mean[0], p[1] - mean[1]);
      if (q.dot(inv * q) > 9) continue;
      sum += cv::Vec2d(p[0], p[1]);
      sq += cv::Matx22d(p[0] * p[0], p[0] * p[1], p[0] * p[1], p[1] * p[1]);
      ++n;
    }
    if (n < kMinPixels) return std::nullopt;
    mean = sum / n;
    cov = sq * (1.0 / n) - cv::Matx22d(mean[0] * mean[0], mean[0] * mean[1], mean[0] * mean[1], mean[1] * mean[1]);
    cov(0, 0) = std::max<double>(cov(0, 0), kMinSigma * kMinSigma);
    cov(1, 1) = std::max<double>(cov(1, 1), kMinSigma * kMinSigma);
  }

  Tray t;
  t.mean_ = cv::Vec2f(static_cast<float>(mean[0]), static_cast<float>(mean[1]));
  t.sigma_ = cv::Vec2f(static_cast<float>(std::sqrt(cov(0, 0))), static_cast<float>(std::sqrt(cov(1, 1))));
  const cv::Matx22f inverse(cov.inv());
  t.distance_.create(scene.lab.size(), CV_32F);
  for (int y = 0; y < scene.lab.rows; ++y) {
    const auto* l = scene.lab.ptr<cv::Vec3f>(y);
    auto* o = t.distance_.ptr<float>(y);
    for (int x = 0; x < scene.lab.cols; ++x) {
      const cv::Vec2f q = shade(l[x]) - t.mean_;
      o[x] = std::sqrt(q.dot(inverse * q));
    }
  }

  // 2. 托盘本身: 托盘色的像素里最大的一片 (底面 + 墙 + 凸起; 里面的积木是它的洞), 再加上被积木隔开的几片:
  //    积木靠墙排成一排时, 那面墙在图里和底面断开了。只要它在托盘的高度上、离托盘不远, 也是托盘
  cv::Mat lightness;
  cv::extractChannel(scene.lab, lightness, 0);
  cv::Mat parts, stats, centroids;
  const int n = cv::connectedComponentsWithStats((t.distance_ <= color_distance) & (lightness > kMinLightness), parts,
                                                 stats, centroids, 8, CV_32S);
  int main = 0;
  for (int i = 1; i < n; ++i) {
    if (!main || stats.at<int>(i, cv::CC_STAT_AREA) > stats.at<int>(main, cv::CC_STAT_AREA)) main = i;
  }
  if (!main) return t;

  // 每一片在桌面坐标里的点 (有深度、在托盘的高度范围里)。先往里缩两个像素: 托盘边上的深度常混着背后的东西
  cv::Mat inner;
  cv::erode(parts > 0, inner, cv::Mat::ones(5, 5, CV_8U));
  const double fx = scene.k(0, 0), fy = scene.k(1, 1), cx = scene.k(0, 2), cy = scene.k(1, 2);
  std::vector<std::vector<cv::Point2f>> points(static_cast<std::size_t>(n));
  std::vector<int> sampled(static_cast<std::size_t>(n), 0);  // 每一片有深度的点 (不管高度)
  for (int y = 0; y < inner.rows; y += 2) {
    const auto* m = inner.ptr<std::uint8_t>(y);
    const auto* l = parts.ptr<int>(y);
    const auto* d = scene.depth.ptr<float>(y);
    const auto* h = scene.height.ptr<float>(y);
    for (int x = 0; x < inner.cols; x += 2) {
      if (!m[x] || d[x] <= 0) continue;
      ++sampled[static_cast<std::size_t>(l[x])];
      if (!(h[x] > kLowest && h[x] < kHighest)) continue;
      const cv::Point3d p = table.to_table({(x - cx) / fx * d[x], (y - cy) / fy * d[x], d[x]});
      points[static_cast<std::size_t>(l[x])].emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
    }
  }
  std::vector<cv::Point2f> all = points[static_cast<std::size_t>(main)];
  cv::Mat body = parts == main;
  if (all.size() >= kMinPixels) {
    std::vector<cv::Point2f> hull;
    cv::convexHull(all, hull);
    for (int i = 1; i < n; ++i) {
      const auto& pts = points[static_cast<std::size_t>(i)];
      // 够大、大部分在托盘的高度上、离托盘不远 (远处同样颜色的东西不算)
      if (i == main || static_cast<int>(pts.size()) < kMinPart ||
          pts.size() < kOnTray * static_cast<double>(sampled[static_cast<std::size_t>(i)])) {
        continue;
      }
      const bool near = std::any_of(pts.begin(), pts.end(),
                                    [&](const cv::Point2f& p) { return cv::pointPolygonTest(hull, p, true) > -kNearTray; });
      if (!near) continue;
      all.insert(all.end(), pts.begin(), pts.end());
      body |= parts == i;
    }
    cv::convexHull(all, t.outline_);
  }

  // 图里托盘那一大片连同里面的洞 (积木) 填满: 不靠深度。夹爪、遮挡挡住红外投射器时一大块没有深度,
  // 光靠有深度的点, 托盘范围会缩掉一半, 那边的积木全当成托盘外面的
  // 托盘色或者托盘的色调 (光照不一样的那一角颜色偏了, 色调不变)。先闭运算: 积木的影子、托盘上的划线会把一角和主体隔开
  {
    cv::Mat hued(scene.hue.size(), CV_8U);
    for (int y = 0; y < hued.rows; ++y) {
      const auto* h = scene.hue.ptr<cv::Vec2f>(y);
      auto* o = hued.ptr<std::uint8_t>(y);
      for (int x = 0; x < hued.cols; ++x) o[x] = t.same_hue(h[x]) ? 255 : 0;
    }
    cv::Mat joined;
    cv::morphologyEx(((t.distance_ <= color_distance) | hued) & (lightness > kMinLightness), joined, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(kJoin, kJoin)));
    std::vector<std::vector<cv::Point>> outer;
    cv::findContours(joined, outer, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    t.filled_ = cv::Mat::zeros(body.size(), CV_8U);
    const auto biggest = std::max_element(outer.begin(), outer.end(), [](const auto& a, const auto& b) {
      return cv::contourArea(a) < cv::contourArea(b);
    });
    if (biggest != outer.end()) cv::drawContours(t.filled_, outer, static_cast<int>(biggest - outer.begin()), cv::Scalar(255), cv::FILLED);
  }

  // 3. 这一帧的曝光: 底面颜色的中位数
  t.floor_color_ = scene.median_lab(body & flat);
  return t;
}

bool Tray::contains(cv::Point2f p, float margin) const {
  return outline_.empty() || cv::pointPolygonTest(outline_, p, true) >= -margin;
}

float Tray::inside_distance(cv::Point2f p) const {
  return outline_.empty() ? 1e6f : static_cast<float>(cv::pointPolygonTest(outline_, p, true));
}

bool Tray::is_neutral() const { return std::hypot(mean_[0], mean_[1]) < kSaturatedTray; }

bool Tray::same_hue(cv::Vec2f hue) const {
  const double n = std::hypot(hue[0], hue[1]), t = std::hypot(mean_[0], mean_[1]);
  // 白/灰托盘没有稳定色相 (冷白底色略偏 -b, 用色相角会把蓝色积木误判成托盘墙)
  if (n < kHueLength || t < kSaturatedTray) return false;
  return (hue[0] * mean_[0] + hue[1] * mean_[1]) / (n * t) > std::cos(kSameHue * CV_PI / 180);
}

bool Tray::neutral_like(const cv::Vec3f& lab) const {
  const double t = std::hypot(mean_[0], mean_[1]);
  if (t >= kSaturatedTray) return false;
  const float ref = floor_color_[0] + 16;
  const float k = std::clamp(ref / std::max(lab[0] + 16, 1.0f), 1 / kMaxShade, kMaxShade);
  const cv::Vec2f ab(lab[1] * k, lab[2] * k);
  // 白托盘在冷/暖光下自身底色 mean_ 可能自带 10~15 的色偏 (如冷白光 b ≈ -13.5),
  // 必须以托盘自身白点 mean_ 为原点量相对彩度 diff, 不能拿未白平衡的 ||ab|| 和固定阈值比
  const double diff = std::hypot(ab[0] - mean_[0], ab[1] - mean_[1]);
  // 排除极暗黑色积木 (L <= 26); 阴影里的白托盘壁亮度可降到 L ~ 35, 仍按托盘中性色归入障碍 (高过外墙的白积木会由深度单独捞回)
  return lab[0] > 26.0f && diff < 14.0;
}

bool Tray::covers(cv::Point2f pixel) const {
  const cv::Point q(cvRound(pixel.x), cvRound(pixel.y));
  return !filled_.empty() && q.inside(cv::Rect(0, 0, filled_.cols, filled_.rows)) && filled_.at<std::uint8_t>(q) != 0;
}

cv::Mat Tray::view(const Scene& scene, const TablePlane& table, float tallest) const {
  cv::Mat out(scene.lab.size(), CV_8U, cv::Scalar(outline_.empty() ? 255 : 0));
  if (outline_.empty()) return out;
  std::vector<cv::Point2f> corners;  // 托盘的范围在底面高度和最高的积木顶面高度上, 投到图里
  for (const float z : {0.0f, tallest}) {
    std::vector<cv::Point2f> projected;
    cv::perspectiveTransform(outline_, projected, table.homography(scene.k, z));
    corners.insert(corners.end(), projected.begin(), projected.end());
  }
  std::vector<cv::Point2f> hull;
  cv::convexHull(corners, hull);
  std::vector<cv::Point> polygon;
  for (const auto& p : hull) polygon.emplace_back(cvRound(p.x), cvRound(p.y));
  cv::fillConvexPoly(out, polygon, cv::Scalar(255));
  if (!filled_.empty()) out |= filled_;
  return out;
}

}  // namespace vision::detector
