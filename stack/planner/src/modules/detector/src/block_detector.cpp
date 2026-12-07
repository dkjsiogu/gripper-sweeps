// 积木识别器: 把 scene / tray / regions / footprint / classify 这几步串起来。
// 每一步做什么见 block_detector.hpp 开头, 为什么这么做见 docs/detector.md

#include "vision/detector/block_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "classify.hpp"
#include "footprint.hpp"
#include "regions.hpp"
#include "scene.hpp"
#include "separate.hpp"
#include "tray.hpp"
#include "vision/core/config.hpp"
#include "vision/core/logger.hpp"
#include "vision/detector/shape_classifier.hpp"

namespace vision::detector {
namespace {

constexpr float kOneFace = 0.25f;         ///< 一致性低于这个, 像是只看到了一个面 (顶面或侧面), 要找旁边的合并
constexpr float kMinConsistency = 0.15f;  ///< 低于这个不像积木 (只看到一个面, 或者根本不是柱体)
constexpr int kMinDepthPixels = 30;       ///< 剪影里至少有这么多像素有深度, 才信深度量的顶面高度
constexpr float kMinDepthShare = 0.15f;   ///< 而且至少占剪影的这么多 (只有边上几个点有深度时, 常常是背后的地板)
constexpr float kDefaultTop = 20;         ///< 还没示教时, 没有深度的东西先按这个高度算 (mm)
constexpr float kSameHue = 0.4f;          ///< 两块的平均色调向量差得比这个少, 才可能是同一块积木的不同面
constexpr float kNeutral = 0.5f;          ///< 平均色调向量比这个短: 灰白色或者很暗, 色调不可信
/// 顶面可能还有这么多被挡住 (底边被前面的东西挡住, 量出的顶面可能被截短了) 就算被挡住了, 先不抓, 等前面的抓走再看。
/// 被挡住时量出的顶面是被截短的 (长条看成方块), 照它抓手指可能落在看不见的那一截上, 所以宁可多等:
/// 前面的抓走以后它就完整了 (下面只有更近的积木才算挡住它, 一堆里最近的那块总是可以先抓, 不会互相等)。
/// 11-24 改成过 0.35 (按一个场景调的), 合成测试 "长条在圆柱后面" 量出 0.32, 就没标出来, 改回 0.15
constexpr float kOccluded = 0.15f;
/// 别的积木的剪影离这块不到这么多像素才算贴着 (可能挡住它的底边); 再远就是中间露出了底面
constexpr int kTouch = 3;
/// 剪影里有深度的像素这么多都在顶面高度上: 只看得见顶面, 侧面和底边被前面的东西挡住了
constexpr float kTopOnly = 0.75f;
constexpr float kTallest = 80;            ///< 积木最高多少 (mm): 托盘里的东西在图里可能出现的地方按它算
/// 积木底面中心出了托盘范围这么多 (mm) 以内还算在托盘里: 角落的底面被积木挡住时, 量到的范围会缺一个角。
/// 托盘外面的东西离得更远: 隔着墙, 中心还要再往外半块积木
constexpr float kTrayMargin = 5;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
/// 自动分类学到的样子取最近这么多次看到的平均
constexpr int kRemember = 20;
/// 障碍 (托盘的墙、凸起, 见 Bump): 比底面高这么多才算 (底面的深度噪声 1~2 mm)
constexpr float kBumpMin = 5;
/// 比这个还高的不算: 不是托盘上的东西, 是从上面伸进画面的龙门、夹爪自己
constexpr float kBumpMax = 40;
constexpr int kBumpStep = 2;  ///< 每隔几个像素取一个点
/// 离分块出来的东西 (积木、碎片) 这么多像素以内的不算: 深度和彩色没有完全对齐,
/// 积木边上一圈托盘色的像素带着积木的深度, 当成障碍的话每块积木旁边都是 "墙"
constexpr int kBumpHalo = 4;
/// 没认成积木的区域里的点, 桌面坐标落在认出来的积木顶面轮廓外这么多 (mm) 以内的算那块积木自己 (侧面的碎片):
/// 侧面是竖直的, 俯视落在顶面轮廓的边上; 轮廓和深度各差 1~2 mm
constexpr float kOwnSide = 3;

/// 障碍: 比底面高、又不是认出来的积木的像素, 隔几个取一个:
///   - 托盘色的 (墙、凸起; tray_parts 是分块出来但是托盘自己的区域, 见 Tray::same_hue) 和没分块的;
///   - 分块出来但没认成积木的区域 (认不出来的东西, 例如被挡住一半、颜色分得不好的积木): 也是障碍, 不然计划看不见它,
///     手指会压上去。只除掉桌面坐标落在认出来的积木轮廓边上的 (那块积木自己的侧面, 见 kOwnSide)
/// 认出来的积木 (blocks: 区域编号, hulls: 顶面轮廓, 桌面坐标) 的像素和旁边一圈不算
std::vector<Bump> bumps(const Scene& scene, const TablePlane& table, const cv::Mat& labels, const std::vector<int>& tray_parts,
                        const std::vector<int>& blocks, const std::vector<std::vector<cv::Point2f>>& hulls) {
  double top = 0;
  cv::minMaxLoc(labels, nullptr, &top);
  // 每个区域: 0 = 托盘或者没认出来的 (可能是障碍), 1 = 认出来的积木
  std::vector<std::uint8_t> block(static_cast<std::size_t>(top) + 1, 0);
  for (const int l : blocks) block[static_cast<std::size_t>(l)] = 1;
  std::vector<std::uint8_t> tray_part(static_cast<std::size_t>(top) + 1, 0);
  for (const int l : tray_parts) tray_part[static_cast<std::size_t>(l)] = 1;
  cv::Mat solid(labels.size(), CV_8U);
  for (int y = 0; y < labels.rows; ++y) {
    const auto* l = labels.ptr<int>(y);
    auto* o = solid.ptr<std::uint8_t>(y);
    for (int x = 0; x < labels.cols; ++x) o[x] = l[x] > 0 && block[static_cast<std::size_t>(l[x])] ? 255 : 0;
  }
  cv::Mat near;
  cv::dilate(solid, near,
             cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * kBumpHalo + 1, 2 * kBumpHalo + 1)));
  const double fx = scene.k(0, 0), fy = scene.k(1, 1), cx = scene.k(0, 2), cy = scene.k(1, 2);
  std::vector<Bump> out;
  for (int y = kBumpStep / 2; y < scene.height.rows; y += kBumpStep) {
    const auto* h = scene.height.ptr<float>(y);
    const auto* d = scene.depth.ptr<float>(y);
    const auto* n = near.ptr<std::uint8_t>(y);
    const auto* l = labels.ptr<int>(y);
    for (int x = kBumpStep / 2; x < scene.height.cols; x += kBumpStep) {
      if (n[x] || d[x] <= 0 || !(h[x] >= kBumpMin && h[x] <= kBumpMax)) continue;  // NaN 也跳过
      const cv::Point3f camera(static_cast<float>((x - cx) / fx * d[x]), static_cast<float>((y - cy) / fy * d[x]), d[x]);
      if (l[x] > 0 && !tray_part[static_cast<std::size_t>(l[x])]) {
        // 没认出来的区域: 落在认出来的积木轮廓边上的是那块积木的侧面
        const cv::Point3d t = table.to_table(cv::Point3d(camera));
        const cv::Point2f q(static_cast<float>(t.x), static_cast<float>(t.y));
        const bool own_side = std::any_of(hulls.begin(), hulls.end(), [&](const std::vector<cv::Point2f>& hull) {
          return hull.size() >= 3 && cv::pointPolygonTest(hull, q, true) >= -kOwnSide;
        });
        if (own_side) continue;
      }
      out.push_back({camera, h[x]});
    }
  }
  return out;
}

/// 分块得到的一块区域
struct Region {
  cv::Rect box;
  float top = kNaN;     ///< 深度量的顶面高度, NaN = 深度不够
  float top_share = 0;  ///< 有深度的像素有多少在顶面高度上 (见 TopHeight::share)
  Footprint face;
  cv::Vec2f hue;     ///< 平均色调向量 (见 Scene::hue)
};

Silhouette silhouette(const cv::Mat& labels, const cv::Rect& box, int a, int b = 0) {
  const cv::Mat roi = labels(box);
  cv::Mat mask = roi == a;
  if (b) mask |= roi == b;
  return {mask, box.tl()};
}

/// 每个标签的外接框
std::map<int, Region> collect(const cv::Mat& labels) {
  double most = 0;
  cv::minMaxLoc(labels, nullptr, &most);
  const auto n = static_cast<std::size_t>(most) + 1;
  std::vector<cv::Point> lo(n, cv::Point(labels.cols, labels.rows)), hi(n, cv::Point(-1, -1));
  for (int y = 0; y < labels.rows; ++y) {
    const auto* l = labels.ptr<int>(y);
    for (int x = 0; x < labels.cols; ++x) {
      if (!l[x]) continue;
      cv::Point& a = lo[static_cast<std::size_t>(l[x])];
      cv::Point& b = hi[static_cast<std::size_t>(l[x])];
      a = {std::min(a.x, x), std::min(a.y, y)};
      b = {std::max(b.x, x), std::max(b.y, y)};
    }
  }
  std::map<int, Region> regions;
  for (std::size_t i = 1; i < n; ++i) {
    if (hi[i].x >= 0) regions[static_cast<int>(i)].box = cv::Rect(lo[i], hi[i] + cv::Point(1, 1));
  }
  return regions;
}

cv::Vec3f read_vec3(const cv::FileNode& n) {
  if (n.size() != 3) throw std::runtime_error("lab 和 tray 要写 3 个数: [L, a, b]");
  return {static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2])};
}

}  // namespace

struct BlockDetector::Impl {
  TablePlane table;          ///< 上一帧的桌面: 相机不动, 下一帧先试它
  bool table_lost = false;   ///< 已经报过 "找不到桌面" (免得每帧都报)
  bool tray_lost = false;
  Intrinsics undistort_for;  ///< 去畸变映射表是按哪个内参算的
  cv::Mat map_x, map_y;

  float fallback_top = kDefaultTop;
  float min_height = 6;
  float min_area = 80;

  /// 自动分类学到的每一类 (和 learned_ 一一对应): 看到过几次, 角数的平均 (样子里的角数是整数, 平均要另外记)
  struct Seen {
    int times = 0;
    float corners = 0;
  };
  std::vector<Seen> seen;
  std::size_t taught_classes = 0;  ///< classes_ 里前面这么多是示教的类别, 后面是学到的
  std::shared_ptr<ShapeClassifier> shape_clf;  ///< 可选 TensorRT YOLO-cls 几何形状分类器 (与腕部相机共享)

  // 可选空托盘底图 (top_depth.png + top.png) 及按当前分辨率缓存的缩小图与悬空推子掩膜
  cv::Mat bg_depth_raw, bg_color_raw;
  cv::Size bg_prepared_size;
  int bg_prepared_scale = 0;
  cv::Mat bg_depth_s, bg_lab_s, bg_overhang_dil, bg_over_min, bg_over_max;
  TablePlane bg_table;

  void prepare_background(cv::Size size, int downscale, const cv::Matx33d& k_s) {
    if (bg_depth_raw.empty()) return;
    if (bg_prepared_size == size && bg_prepared_scale == downscale) return;
    bg_prepared_size = size;
    bg_prepared_scale = downscale;
    bg_depth_s = Scene::shrink_depth_map(bg_depth_raw, downscale, size);
    bg_lab_s = bg_color_raw.empty() ? cv::Mat() : Scene::color_to_lab(bg_color_raw, downscale, size);
    // 用空托盘深度拟合稳定的基准桌面平面 (不受满盘积木遮挡影响)
    std::vector<cv::Point3f> pts;
    const double fx = k_s(0, 0), fy = k_s(1, 1), cx = k_s(0, 2), cy = k_s(1, 2);
    for (int y = 2; y < bg_depth_s.rows; y += 4) {
      const auto* d = bg_depth_s.ptr<float>(y);
      for (int x = 2; x < bg_depth_s.cols; x += 4) {
        if (d[x] > 0) pts.emplace_back(static_cast<float>((x - cx) / fx * d[x]), static_cast<float>((y - cy) / fy * d[x]), d[x]);
      }
    }
    bg_table = TablePlane::fit(pts);
    // 识别空托盘上方悬空的停靠推子/龙门 (高于桌面 > 24 mm, 远高于 14 mm 托盘墙与 11 mm 斜坡)
    cv::Mat ov = cv::Mat::zeros(size, CV_8U);
    if (bg_table.valid()) {
      const cv::Vec3d n = bg_table.normal();
      const double h0 = bg_table.camera_height();
      for (int y = 0; y < size.height; ++y) {
        const auto* d = bg_depth_s.ptr<float>(y);
        auto* o = ov.ptr<std::uint8_t>(y);
        const double ry = (y - cy) / fy;
        for (int x = 0; x < size.width; ++x) {
          if (d[x] <= 0) continue;
          const double rx = (x - cx) / fx;
          const float h = static_cast<float>((n[0] * rx + n[1] * ry + n[2]) * d[x] + h0);
          if (h > 24.0f) o[x] = 255;
        }
      }
    }
    const int ksz = std::max(5, 15 / std::max(1, downscale) | 1);
    const cv::Mat k = cv::Mat::ones(ksz, ksz, CV_8U);
    cv::dilate(ov, bg_overhang_dil, k);
    cv::Mat dmin_in(size, CV_32F, cv::Scalar(1e6f)), dmax_in(size, CV_32F, cv::Scalar(0.0f));
    bg_depth_s.copyTo(dmin_in, ov);
    bg_depth_s.copyTo(dmax_in, ov);
    cv::erode(dmin_in, bg_over_min, k);
    cv::dilate(dmax_in, bg_over_max, k);
  }

  /// 量一块区域的顶面高度和顶面
  void evaluate(Region& r, const Silhouette& s, const Scene& scene) const {
    const cv::Scalar hue = cv::mean(scene.hue(cv::Rect(s.offset, s.mask.size())), s.mask);
    r.hue = cv::Vec2f(static_cast<float>(hue[0]), static_cast<float>(hue[1]));
    const TopHeight t = measure_top(s, scene);
    const bool enough = t.samples >= kMinDepthPixels && t.samples >= kMinDepthShare * cv::countNonZero(s.mask);
    r.top = enough ? t.height : kNaN;
    r.top_share = t.share;
    if (r.top < min_height) {  // 平的东西 (托盘外面的地板、纸): 不是积木, 也不用算顶面
      r.face = Footprint{};
      r.face.consistency = 1;  // 当成 "完整的", 不和别人合并
      return;
    }
    r.face = top_face(s, scene, table, std::isfinite(r.top) ? r.top : fallback_top);
  }

  /// 不同高度的两块积木 (紧挨着的高低两块, 或者同色上下堆叠) 若连成了同一个区域,
  /// split_merged 只看最高顶面 (h >= top - 3 mm) 会看不到低的那块!
  /// 竖直柱体的严格几何定理: 同一柱体低于顶面 7 mm 以上的侧面像素, 桌面 XY 投影必落在顶面凸包边上;
  /// 若在顶面凸包外 3 mm 以上存在独立的水平低平台 (>= 30 像素且面积足够), 几何上必为另一块积木, 切开!
  void split_layers(cv::Mat& labels, std::map<int, Region>& regions, const Scene& scene) const {
    double most = 0;
    cv::minMaxLoc(labels, nullptr, &most);
    int next = static_cast<int>(most) + 1;
    std::vector<int> todo;
    for (const auto& [label, r] : regions) todo.push_back(label);
    const double fx = scene.k(0, 0), fy = scene.k(1, 1), cx = scene.k(0, 2), cy = scene.k(1, 2);
    int budget = 32;
    while (!todo.empty() && budget > 0) {
      const int label = todo.back();
      todo.pop_back();
      auto it = regions.find(label);
      if (it == regions.end()) continue;
      const Region r = it->second;
      if (!std::isfinite(r.top) || r.top < min_height + 8.0f) continue;
      const Silhouette sil = silhouette(labels, r.box, label);
      const cv::Mat h_roi = scene.height(r.box);
      const cv::Mat d_roi = scene.depth(r.box);

      // 1. 提取最高顶面平台的 3D 桌面 XY 凸包
      std::vector<cv::Point2f> top_pts;
      for (int y = 0; y < sil.mask.rows; ++y) {
        const auto* m = sil.mask.ptr<std::uint8_t>(y);
        const auto* hh = h_roi.ptr<float>(y);
        const auto* dd = d_roi.ptr<float>(y);
        for (int x = 0; x < sil.mask.cols; ++x) {
          if (!m[x] || dd[x] <= 0 || !(hh[x] >= r.top - 4.0f)) continue;
          const double u = x + sil.offset.x, v = y + sil.offset.y;
          const cv::Point3d pt = table.to_table({(u - cx) / fx * dd[x], (v - cy) / fy * dd[x], dd[x]});
          top_pts.emplace_back(static_cast<float>(pt.x), static_cast<float>(pt.y));
        }
      }
      if (top_pts.size() < 25) continue;
      std::vector<cv::Point2f> top_hull;
      cv::convexHull(top_pts, top_hull);
      if (top_hull.size() < 3 || cv::contourArea(top_hull) < min_area) continue;
      const cv::RotatedRect tr = cv::minAreaRect(top_hull);
      // 排除侧躺三角块 (顶上是细棱, 宽度 < 10 mm, 两侧是连续斜面而非另一块积木)
      if (std::min(tr.size.width, tr.size.height) < 10.0f) continue;

      // 2. 找出在顶面凸包外 > 3 mm、且高度低于 top - 7 mm 的外部像素
      cv::Mat outside(sil.mask.size(), CV_8U, cv::Scalar(0));
      for (int y = 0; y < sil.mask.rows; ++y) {
        const auto* m = sil.mask.ptr<std::uint8_t>(y);
        const auto* hh = h_roi.ptr<float>(y);
        const auto* dd = d_roi.ptr<float>(y);
        auto* o = outside.ptr<std::uint8_t>(y);
        for (int x = 0; x < sil.mask.cols; ++x) {
          if (!m[x] || dd[x] <= 0 || !(hh[x] >= min_height && hh[x] <= r.top - 7.0f)) continue;
          const double u = x + sil.offset.x, v = y + sil.offset.y;
          const cv::Point3d pt = table.to_table({(u - cx) / fx * dd[x], (v - cy) / fy * dd[x], dd[x]});
          if (cv::pointPolygonTest(top_hull, cv::Point2f(static_cast<float>(pt.x), static_cast<float>(pt.y)), true) <
              -3.0) {
            o[x] = 255;
          }
        }
      }
      if (cv::countNonZero(outside) < 30) continue;
      const TopHeight lt = measure_top({outside, sil.offset}, scene);
      if (lt.samples < 30 || !std::isfinite(lt.height) || lt.height < min_height || lt.height > r.top - 7.0f ||
          lt.share < 0.30f) {
        continue;
      }
      std::vector<cv::Point2f> low_pts;
      for (int y = 0; y < outside.rows; ++y) {
        const auto* o = outside.ptr<std::uint8_t>(y);
        const auto* hh = h_roi.ptr<float>(y);
        const auto* dd = d_roi.ptr<float>(y);
        for (int x = 0; x < outside.cols; ++x) {
          if (!o[x] || dd[x] <= 0 || !(hh[x] >= lt.height - 3.5f)) continue;
          const double u = x + sil.offset.x, v = y + sil.offset.y;
          const cv::Point3d pt = table.to_table({(u - cx) / fx * dd[x], (v - cy) / fy * dd[x], dd[x]});
          low_pts.emplace_back(static_cast<float>(pt.x), static_cast<float>(pt.y));
        }
      }
      if (low_pts.size() < 20) continue;
      std::vector<cv::Point2f> low_hull;
      cv::convexHull(low_pts, low_hull);
      if (low_hull.size() < 3 || cv::contourArea(low_hull) < 0.75f * min_area) continue;

      // 3. 按 3D 顶面柱体归属切分成上下/高低两块, 无深度像素按 BFS 就近归属
      cv::Mat side(sil.mask.size(), CV_8U, cv::Scalar(0));
      std::deque<cv::Point> q;
      for (int y = 0; y < sil.mask.rows; ++y) {
        const auto* m = sil.mask.ptr<std::uint8_t>(y);
        const auto* hh = h_roi.ptr<float>(y);
        const auto* dd = d_roi.ptr<float>(y);
        auto* sd = side.ptr<std::uint8_t>(y);
        for (int x = 0; x < sil.mask.cols; ++x) {
          if (!m[x] || dd[x] <= 0 || !std::isfinite(hh[x])) continue;
          const double u = x + sil.offset.x, v = y + sil.offset.y;
          const cv::Point3d pt = table.to_table({(u - cx) / fx * dd[x], (v - cy) / fy * dd[x], dd[x]});
          const bool in_upper =
              hh[x] >= r.top - 5.0f ||
              cv::pointPolygonTest(top_hull, cv::Point2f(static_cast<float>(pt.x), static_cast<float>(pt.y)), true) >=
                  -2.0;
          sd[x] = in_upper ? 1 : 2;
          q.emplace_back(x, y);
        }
      }
      while (!q.empty()) {
        const cv::Point p = q.front();
        q.pop_front();
        const std::uint8_t sv = side.at<std::uint8_t>(p);
        for (const cv::Point dxy : {cv::Point(1, 0), cv::Point(-1, 0), cv::Point(0, 1), cv::Point(0, -1)}) {
          const cv::Point np = p + dxy;
          if (np.x < 0 || np.y < 0 || np.x >= side.cols || np.y >= side.rows) continue;
          if (!sil.mask.at<std::uint8_t>(np) || side.at<std::uint8_t>(np)) continue;
          side.at<std::uint8_t>(np) = sv;
          q.push_back(np);
        }
      }
      if (cv::countNonZero(side == 1) < 20 || cv::countNonZero(side == 2) < 20) continue;
      log::debug("积木识别: 区域 ", label, " 存在双高度平台 (高 ", r.top, " mm vs 外部低平台 ", lt.height,
                 " mm): 按 3D 柱体分层切开");
      const int id = next++;
      cv::Mat roi = labels(r.box);
      roi.setTo(id, side == 2);
      for (const int part : {label, id}) {
        Region& p = regions[part];
        p = Region{};
        p.box = cv::boundingRect(roi == part) + r.box.tl();
        evaluate(p, silhouette(labels, p.box, part), scene);
        todo.push_back(part);
      }
      --budget;
    }
  }

  /// 同一个颜色、差不多一样高、挨在一起的几块积木, 分块时连成了一块 (颜色没变化, 深度没台阶)。
  /// 俯视下找把它们隔开的直线, 确认两块之间真有空当才切 (原理见 separate.hpp), 切出来的再看一遍 (三块连在一起时)。
  /// 并排贴紧、对齐的两块合起来还是凸的, 中间没有空当, 分不开 (当成一根长条)
  void split_merged(cv::Mat& labels, std::map<int, Region>& regions, const Scene& scene) const {
    double most = 0;
    cv::minMaxLoc(labels, nullptr, &most);
    int next = static_cast<int>(most) + 1;
    std::vector<int> todo;
    for (const auto& [label, r] : regions) todo.push_back(label);
    int budget = 64;  // 最多切这么多刀 (防止意外的死循环)
    while (!todo.empty() && budget > 0) {
      const int label = todo.back();
      todo.pop_back();
      const Region r = regions[label];
      if (!std::isfinite(r.top) || r.top < min_height) continue;
      const Silhouette sil = silhouette(labels, r.box, label);
      const std::optional<Cut> cut = find_cut(sil, scene, table, r.top, min_area);
      if (!cut) continue;
      const bool separate = cut->gap() >= kMinGap;
      log::debug("积木识别: 区域 ", label, " 框 ", r.box, " 顶面凸包 ", cut->whole, " mm², 最好切成 ", cut->parts[0], " + ",
                 cut->parts[1], ", 省下的里面 空 ", cut->empty, " 有东西 ", cut->occupied, " mm², 切口长 ", cut->chord,
                 " mm", separate ? ": 是两块, 切开" : "");
      if (!separate) continue;
      const cv::Mat side = split_pixels(sil, scene, table, *cut);
      if (cv::countNonZero(side == 1) == 0 || cv::countNonZero(side == 2) == 0) continue;
      const int id = next++;
      cv::Mat roi = labels(r.box);
      roi.setTo(id, side == 2);
      for (const int part : {label, id}) {
        Region& p = regions[part];
        p = Region{};
        p.box = cv::boundingRect(roi == part) + r.box.tl();
        evaluate(p, silhouette(labels, p.box, part), scene);
        todo.push_back(part);
      }
      --budget;
    }
  }

  /// 只有一个面的区域 (比如白色积木的顶面和侧面被托盘映得色调不一样, 被分开了) 和旁边的合并:
  /// 合并后更像一块完整的柱体就合, 每次合效果最好的一对, 直到不能再合。
  /// 一前一后两块积木, 后面那块的底边被挡住, 剪影不完整, 和前面那块合起来反而 "更像" 柱体。
  /// 所以两块都有像样的顶面时不合 (只有一个面的区域, 一致性接近 0), 另外这几种情况也不合:
  ///   - 深度有台阶: 前面的积木挡住了后面的积木
  ///   - 色调明显不同: 挨着的两块积木。只有颜色很淡、本身又只是一个面的区域 (白色积木映了托盘颜色的那个面)
  ///     可以并到别的颜色上; 一块像样的白积木和旁边的蓝球不合
  ///   - 合起来的顶面分成两块: 中间隔着一道缝
  void merge_faces(cv::Mat& labels, std::map<int, Region>& regions, const Scene& scene, bool neutral_tray) const {
    std::vector<Boundary> edges = boundaries(labels, scene.depth);
    std::map<std::pair<int, int>, Region> unions;  ///< 算过的合并结果: 两块都没变, 下一轮就不用再算
    while (true) {
      int best_a = 0, best_b = 0;
      float best_gain = 0;
      Region best;
      for (const auto& e : edges) {
        const Region& a = regions[e.a];
        const Region& b = regions[e.b];
        if (std::min(a.face.consistency, b.face.consistency) >= kOneFace || e.separated()) continue;
        // 两个各自都有明显水平顶面且高度差 > 6 mm 的区域绝不合并 (不同高度相邻块或上下堆叠块)
        if (std::isfinite(a.top) && std::isfinite(b.top) && std::abs(a.top - b.top) > 6.0f &&
            a.top_share >= 0.25f && b.top_share >= 0.25f) {
          continue;
        }
        // pale_face 仅用于彩色托盘 (白积木某面映了彩色托盘色调); 白/灰无彩色托盘上白块各面皆中性, 严禁把白块并进彩色块!
        auto pale_face = [&](const Region& r) {
          return !neutral_tray && cv::norm(r.hue) < kNeutral && r.face.consistency < kOneFace;
        };
        if (cv::norm(a.hue - b.hue) > kSameHue && !pale_face(a) && !pale_face(b)) continue;
        auto [it, fresh] = unions.try_emplace({e.a, e.b});
        Region& u = it->second;
        if (fresh) {
          u.box = a.box | b.box;
          evaluate(u, silhouette(labels, u.box, e.a, e.b), scene);
        }
        if (u.face.pieces > 1) continue;
        const float gain = u.face.consistency - std::max(a.face.consistency, b.face.consistency);
        const float need = e.compared >= 6 ? 0.05f : 0.1f;  // 边界上没有深度可比时, 要求更明显的改善
        if (gain > need && gain > best_gain) {
          best_gain = gain;
          best_a = e.a;
          best_b = e.b;
          best = u;
        }
      }
      if (!best_a) return;
      log::debug("积木识别: 合并 ", best_a, " + ", best_b, ", 一致性 ", regions[best_a].face.consistency, " / ",
                 regions[best_b].face.consistency, " -> ", best.face.consistency);
      labels(best.box).setTo(best_a, labels(best.box) == best_b);
      regions[best_a] = best;
      regions.erase(best_b);
      fold(edges, best_a, best_b);
      for (auto it = unions.begin(); it != unions.end();) {
        const auto [a, b] = it->first;
        const bool stale = a == best_a || a == best_b || b == best_a || b == best_b;
        it = stale ? unions.erase(it) : std::next(it);
      }
    }
  }
};

BlockDetector::BlockDetector(std::vector<std::string> classes, std::vector<Prototype> prototypes,
                             BlockDetectorOptions options)
    : classes_(std::move(classes)),
      prototypes_(std::move(prototypes)),
      options_(options),
      impl_(std::make_unique<Impl>()) {
  impl_->min_height = options_.min_height;
  impl_->min_area = options_.min_area;
  impl_->taught_classes = classes_.size();
  for (const auto& p : prototypes_) {
    if (p.class_id < 0 || p.class_id >= static_cast<int>(classes_.size())) {
      throw std::invalid_argument("示教样子 " + p.label + " 的 class_id 不对");
    }
  }
  // 没有深度的东西按示教过的高度试 (见 detect); 合并判断时先用它们的中位数
  if (!prototypes_.empty()) {
    std::vector<float> h;
    for (const auto& p : prototypes_) h.push_back(p.features.height);
    std::nth_element(h.begin(), h.begin() + static_cast<std::ptrdiff_t>(h.size() / 2), h.end());
    impl_->fallback_top = h[h.size() / 2];
  }
  if (!options_.shape_model.empty()) {
    impl_->shape_clf = ShapeClassifier::load(options_.shape_model, options_.shape_labels);
  }
  if (!options_.background.empty()) {
    namespace fs = std::filesystem;
    fs::path bg_dir(options_.background);
    std::error_code ec;
    if (bg_dir.is_relative() && !fs::exists(bg_dir, ec)) {
      const fs::path alt = default_config_path("picker.yaml").parent_path() / bg_dir;
      if (fs::exists(alt, ec)) bg_dir = alt;
    }
    const fs::path dp = bg_dir / "top_depth.png";
    const fs::path cp = bg_dir / "top.png";
    if (fs::exists(dp, ec)) {
      impl_->bg_depth_raw = cv::imread(dp.string(), cv::IMREAD_UNCHANGED);
      if (fs::exists(cp, ec)) impl_->bg_color_raw = cv::imread(cp.string(), cv::IMREAD_COLOR);
      if (!impl_->bg_depth_raw.empty() && impl_->bg_depth_raw.type() == CV_16UC1) {
        log::info("积木识别: 已加载空托盘底图 ", bg_dir.string(), " (", impl_->bg_depth_raw.cols, "x",
                  impl_->bg_depth_raw.rows, ")");
      } else {
        impl_->bg_depth_raw.release();
        impl_->bg_color_raw.release();
        log::warn("积木识别: 空托盘深度图格式无效 ", dp.string(), ", 回退单帧模式");
      }
    } else {
      log::warn("积木识别: 找不到空托盘底图 ", dp.string(), ", 回退单帧模式");
    }
  }
}

BlockDetector::~BlockDetector() = default;

std::shared_ptr<ShapeClassifier> BlockDetector::shape_classifier() const {
  return impl_ ? impl_->shape_clf : std::shared_ptr<ShapeClassifier>{};
}

std::vector<Block> BlockDetector::detect(const Frame& frame) {
  const auto t0 = Clock::now();
  if (!frame.has_depth()) throw std::invalid_argument("积木识别要深度图: 这一帧没有深度");
  if (!frame.intrinsics.valid()) throw std::invalid_argument("积木识别要相机内参: 这一帧的内参无效");
  if (frame.image.type() != CV_8UC3) throw std::invalid_argument("积木识别要 BGR 彩色图");

  // 后面全按针孔模型算, 有畸变就先去掉 (D435 的彩色相机没有畸变, 一般直接跳过)
  cv::Mat color = frame.image, depth = frame.depth;
  const Intrinsics& in = frame.intrinsics;
  if (in.has_distortion()) {
    auto& m = *impl_;
    if (m.map_x.empty() || m.undistort_for.fx != in.fx || m.undistort_for.cx != in.cx ||
        m.undistort_for.dist != in.dist || m.map_x.size() != frame.image.size()) {
      cv::initUndistortRectifyMap(in.camera_matrix(), in.dist, cv::noArray(), in.camera_matrix(),
                                  frame.image.size(), CV_32FC1, m.map_x, m.map_y);
      m.undistort_for = in;
    }
    cv::remap(frame.image, color, m.map_x, m.map_y, cv::INTER_LINEAR);
    cv::remap(frame.depth, depth, m.map_x, m.map_y, cv::INTER_NEAREST);
  }

  Scene scene = Scene::build(color, depth, in.camera_matrix(), options_.downscale);
  debug_ = Debug{};
  obstacles_.clear();
  debug_.scale = scene.scale;
  auto finish = [&](std::vector<Block> blocks) {
    debug_.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return blocks;
  };

  // 1. 桌面: 深度点里最大的平面 (有空托盘底图时先预处理底图并拿空托盘桌面作先验)
  Impl& m = *impl_;
  m.prepare_background(scene.depth.size(), options_.downscale, scene.k);
  const TablePlane& hint = m.bg_table.valid() ? m.bg_table : m.table;
  m.table = TablePlane::fit(scene.sample_points(4), hint);
  if (!m.table.valid() && m.bg_table.valid()) m.table = m.bg_table;
  if (!m.table.valid()) {
    if (!m.table_lost) log::warn("积木识别: 深度图里找不到桌面 (平面), 什么都识别不了");
    m.table_lost = true;
    return finish({});
  }
  m.table_lost = false;
  scene.set_table(m.table);
  if (!m.bg_depth_s.empty()) {
    scene.set_background(m.bg_depth_s, m.bg_lab_s, m.bg_overhang_dil, m.bg_over_min, m.bg_over_max,
                         options_.min_height, options_.wall_height);
  }
  debug_.table = m.table;
  debug_.height = scene.height;

  // 2. 托盘: 颜色、范围、照在上面的光
  const auto tray = Tray::find(scene, m.table, options_.color_distance);
  if (!tray) {
    if (!m.tray_lost) log::warn("积木识别: 桌面上看到的像素太少, 找不到托盘");
    m.tray_lost = true;
    return finish({});
  }
  m.tray_lost = false;
  debug_.tray_ab = tray->mean();
  debug_.tray_sigma = tray->sigma();
  for (const auto& p : tray->outline()) debug_.tray.push_back(project(in, cv::Point3f(m.table.to_camera({p.x, p.y, 0}))));

  // 3. 白/灰托盘先按底面光照偏色校正色调 (使白积木/白墙归回中性, 与蓝等彩色积木清晰分离),
  //    再找前景 -> 分块 -> 同块多面合并 -> 双高度分层切开 -> 同高粘连切开
  if (tray->is_neutral()) scene.neutralize_hue(tray->floor_color());
  debug_.objects = find_objects(scene, *tray, m.table, options_) & tray->view(scene, m.table, kTallest);
  cv::Mat labels = split_regions(scene, debug_.objects);
  std::map<int, Region> regions = collect(labels);
  for (auto& [label, r] : regions) m.evaluate(r, silhouette(labels, r.box, label), scene);
  m.merge_faces(labels, regions, scene, tray->is_neutral());
  m.split_layers(labels, regions, scene);
  m.split_merged(labels, regions, scene);
  debug_.regions = labels;
  for (const auto& [label, r] : regions) {
    log::debug("积木识别: 区域 ", label, " 框 ", r.box, " 高 ", r.top, " (顶面占 ", r.top_share, ") 一致性 ",
               r.face.consistency, " 色调 ", r.hue);
  }

  // 4. 每一块: 顶面 -> 特征 -> 分类。深度不够的块不知道多高, 把每种示教过的高度都试一下, 取最像的
  std::vector<float> heights;
  for (const auto* list : {&prototypes_, &learned_}) {
    for (const auto& p : *list) {
      if (std::none_of(heights.begin(), heights.end(), [&](float h) { return std::abs(h - p.features.height) < 1; })) {
        heights.push_back(p.features.height);
      }
    }
  }
  if (heights.empty()) heights.push_back(kDefaultTop);

  struct Found {
    Block block;
    int region = 0;
    float area = 0;         ///< 顶面面积 (mm²)
    float consistency = 0;  ///< 顶面有多像柱体 (见 Footprint): 越高量得越准
  };
  std::vector<Found> found;
  const cv::Mat anything = labels != 0;
  std::vector<int> tray_parts;  // 托盘自己的区域 (墙、凸起): 不当积木, 当障碍
  for (const auto& [label, r] : regions) {
    const Silhouette s = silhouette(labels, r.box, label);
    const cv::Moments mo = cv::moments(s.mask, true);
    const cv::Point2f middle = mo.m00 > 0 ? cv::Point2f(static_cast<float>(mo.m10 / mo.m00 + s.offset.x),
                                                        static_cast<float>(mo.m01 / mo.m00 + s.offset.y))
                                          : cv::Point2f(s.offset);  // 剪影在图里的中心
    const bool measured = std::isfinite(r.top);
    if (measured && r.top < options_.min_height) continue;  // 平的东西: 托盘外面的地板、桌上的纸
    // 整块的颜色就是托盘色: 托盘的墙、凸起 (光照得不一样, 有几个像素偏离了托盘色)。
    // 但两种情况必须保留:
    //   1) 有空托盘底图且区域内 >= 45% 像素在深度上明确比空托盘更靠近相机 (橙托盘上的红/橙积木绝非托盘墙!);
    //   2) 无底图时, 白/灰托盘上明确高出外墙 (r.top > wall_height + 2.5 mm) 的 3D 白色/灰色积木
    bool from_bg = false;
    if (scene.has_background()) {
      const int all_px = cv::countNonZero(s.mask);
      const int fg_px = cv::countNonZero(scene.bg_fg(r.box) & s.mask);
      from_bg = all_px > 0 && fg_px * 100 >= all_px * 45;
    }
    const bool tray_colored = cv::mean(tray->distance()(r.box), s.mask)[0] < options_.color_distance ||
                              tray->same_hue(r.hue) || tray->neutral_like(scene.median_lab(r.box, s.mask));
    bool neutral_block = false;
    if (tray_colored && !from_bg) {
      if (tray->is_neutral() && measured && r.top > options_.wall_height + 2.5f && r.top < 75.0f && r.box.y > 1) {
        neutral_block = true;
      }
      if (!neutral_block) {
        tray_parts.push_back(label);
        continue;
      }
    }
    // 深度说剪影几乎全是顶面: 侧面和底边被前面的东西挡住了 (或者白积木侧面因双目阴影缺深度, 只有顶面有深度)。
    const bool top_only = measured && r.top_share >= kTopOnly;

    std::optional<Found> best;
    Match best_match;
    const char* why = "";  // 不是积木的原因 (调试用)
    for (const float top : measured ? std::vector<float>{r.top} : heights) {
      Footprint face = std::abs(top - r.face.top) < 1e-3f ? r.face : top_face(s, scene, m.table, top);
      const bool hidden = top_only && face.consistency < kMinConsistency;
      bool direct_top = false;
      // 白托盘上的纯白积木侧面常因双目阴影局部缺深度: 只要柱体剪影一致性不足且顶面有足够深度 (top_share >= 0.35),
      // 直接把顶面深度掩码投到 z = top 即可稳定得到精确顶面, 消除帧间闪烁 (不算被挡住!)
      if (neutral_block && face.consistency < kMinConsistency && r.top_share >= 0.35f) {
        face = direct_top_face(top_part(s, scene, top), scene, m.table, top);
        direct_top = !face.empty();
      } else if (hidden) {
        // 底边被前面的积木挡住了: 前面挡住它的东西当成底边 (见 top_face), 顶面高度上只投顶面上的像素 (见 top_part)
        face = top_face(top_part(s, scene, top), scene, m.table, top, anything);
      } else if (from_bg && face.consistency < kMinConsistency && r.top_share >= 0.45f) {
        // 侧躺圆柱/五棱柱/棱锥 (非竖直平顶柱体) 的上下投影交集偏小: 仅在顶面深度占比够高 (>= 45%) 且宽度够宽时直接投影保留,
        // 避免把仅 7~11 mm 宽的竖直侧面碎片误报成独立积木
        face = direct_top_face(top_part(s, scene, top), scene, m.table, top);
        direct_top = !face.empty();
      }
      if (face.empty() || face.area < options_.min_area || face.consistency < kMinConsistency) {
        why = "顶面量不出来、太小或者不像柱体";
        continue;
      }
      // 托盘外面的东西。深度缺一大块时量出的托盘范围会缩: 在图里被托盘色围住的也算在托盘里
      if (!tray->contains(face.center(), kTrayMargin) && !tray->covers(middle)) {
        why = "在托盘外面";
        continue;
      }
      Features f = measure(face, s, scene, m.table);
      if (f.width < options_.min_width || (neutral_block && f.width < 12.0f) ||
          (direct_top && !neutral_block && f.width < 15.0f)) {  // 细条: 托盘的边、反光、竖直侧面碎片, 不是积木
        why = "太细";
        continue;
      }
      f.tray = tray->floor_color();
      const Match match = match_class(f);
      const bool better = !best || (match.prototype >= 0 && (best_match.prototype < 0 || match.score > best_match.score));
      if (!better) continue;
      best_match = match;
      best = Found{Block{}, label, face.area, face.consistency};
      Block& b = best->block;
      b.features = f;
      b.occluded = hidden && !direct_top;
      const cv::Point2f c = face.center();
      b.top = cv::Point3f(m.table.to_camera({c.x, c.y, face.top}));
      b.pixel = project(in, b.top);
      for (const auto& p : face.hull) {
        b.footprint.emplace_back(m.table.to_camera({p.x, p.y, face.top}));
        b.outline.push_back(project(in, b.footprint.back()));
      }
      if (measured) {  // 棱要靠深度看哪些像素最高
        const Ridge ridge = measure_ridge(s, scene, m.table, top, face);
        b.features.ridge = ridge.found;
        if (ridge.found) {
          for (const float k : {-0.5f, 0.5f}) {
            const cv::Point2f p = ridge.center + k * ridge.length * ridge.direction;
            b.ridge.emplace_back(m.table.to_camera({p.x, p.y, face.top}));
          }
        }
        log::debug("积木识别: 区域 ", label, " 最高的一圈 ", ridge.length, " x ", ridge.width, " mm, 两边低 ", ridge.drop,
                   " mm", ridge.found ? " (是一条棱)" : "");
      }
    }
    if (!best) {
      if (r.box.area() >= 400) log::debug("积木识别: 区域 ", label, " 不是积木: ", why);
      continue;
    }
    Block& b = best->block;
    if (best_match.prototype >= 0) set_class(b, best_match);
    // 剪影碰到画面边缘: 有一部分在画面外
    b.partial = r.box.x <= 1 || r.box.y <= 1 || r.box.br().x >= labels.cols - 1 || r.box.br().y >= labels.rows - 1;
    found.push_back(std::move(*best));
  }

  {
    std::vector<int> block_regions;
    std::vector<std::vector<cv::Point2f>> hulls;
    for (const auto& f : found) {
      block_regions.push_back(f.region);
      std::vector<cv::Point2f> hull;
      for (const auto& q : f.block.footprint) {
        const cv::Point3d t = m.table.to_table(cv::Point3d(q));
        hull.emplace_back(static_cast<float>(t.x), static_cast<float>(t.y));
      }
      hulls.push_back(std::move(hull));
    }
    obstacles_ = bumps(scene, m.table, labels, tray_parts, block_regions, hulls);
  }

  // 5. 底边被前面的积木挡住的: 顶面可能被截短了。只有积木算 "前面的东西",
  //    没合并上的碎片 (常常是这块自己的侧面) 不算, 不然这块永远等不到 "前面的被抓走"。
  //    而且要在画面里贴着这块: 中间露出一条底面的, 底边是看得见的
  const cv::Mat touch = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * kTouch + 1, 2 * kTouch + 1));
  for (auto& x : found) {
    const Region& r = regions[x.region];
    const Silhouette sil = silhouette(labels, r.box, x.region);
    const cv::Rect near = (r.box + cv::Size(2 * kTouch, 2 * kTouch) - cv::Point(kTouch, kTouch)) &
                          cv::Rect(0, 0, labels.cols, labels.rows);
    cv::Mat around(near.size(), CV_8U, cv::Scalar(0));
    sil.mask.copyTo(around(cv::Rect(sil.offset - near.tl(), sil.mask.size())));
    cv::dilate(around, around, touch);
    cv::Mat hiders;
    for (const auto& y : found) {
      if (&y == &x) continue;
      // 只有比当前块更靠近相机 (景深更小, 挡在当前块前方) 的积木才会遮挡它的底边;
      // 严格偏序杜绝相邻两块互相标成 "被挡住" 导致整堆卡死不抓
      if (y.block.top.z >= x.block.top.z - 3.0f) continue;
      const cv::Rect& box = regions[y.region].box;
      const cv::Rect both = box & near;
      if (both.empty() || cv::countNonZero(around(both - near.tl()) & (labels(both) == y.region)) == 0) continue;
      if (hiders.empty()) hiders = cv::Mat(labels.size(), CV_8U, cv::Scalar(0));
      hiders(box).setTo(255, labels(box) == y.region);
    }
    if (hiders.empty()) continue;
    const Footprint most = top_face(sil, scene, m.table, x.block.features.height, hiders);
    const float hidden = most.area > 0 ? 1 - x.area / most.area : 0;
    x.block.occluded |= hidden > kOccluded;
    log::debug("积木识别: 区域 ", x.region, " 顶面 ", x.block.features.length, " x ", x.block.features.width,
               " 可能被挡住 ", hidden);
  }

  // 5.5. RGB + 深度掩膜隔离裁剪 + TensorRT YOLO-cls 几何形状推理 (一次 batch 前向 < 1.5 ms)
  if (m.shape_clf && m.shape_clf->ready() && !found.empty()) {
    // 托盘底面近似 BGR (用于柔和淡化紧贴的邻块像素, 避免邻块形状干扰当前积木分类)
    cv::Mat tray_lab1(1, 1, CV_32FC3, cv::Scalar(tray->floor_color()[0], tray->floor_color()[1], tray->floor_color()[2]));
    cv::Mat tray_bgr_f;
    cv::cvtColor(tray_lab1, tray_bgr_f, cv::COLOR_Lab2BGR);
    const cv::Vec3f tb = tray_bgr_f.at<cv::Vec3f>(0, 0);
    const cv::Vec3b tray_bgr(cv::saturate_cast<uchar>(tb[0] * 255.0f), cv::saturate_cast<uchar>(tb[1] * 255.0f),
                             cv::saturate_cast<uchar>(tb[2] * 255.0f));

    const double sc = scene.scale;
    std::vector<ShapeRoi> rois;
    rois.reserve(found.size());
    for (const auto& x : found) {
      // 用精确 3D 棱柱 (顶面 footprint 及其竖直投影到底面 z=0) 的像素外接框做居中裁剪:
      // 彻底免疫剪影拖尾、反光杂点或白积木侧面缺深度造成的裁剪框偏移与放大!
      float px0 = static_cast<float>(color.cols), py0 = static_cast<float>(color.rows);
      float px1 = 0.0f, py1 = 0.0f;
      for (const auto& q_cam : x.block.footprint) {
        const cv::Point2f uv_top = project(in, q_cam);
        px0 = std::min(px0, uv_top.x);
        py0 = std::min(py0, uv_top.y);
        px1 = std::max(px1, uv_top.x);
        py1 = std::max(py1, uv_top.y);
        const cv::Point3d qt = m.table.to_table(cv::Point3d(q_cam));
        const cv::Point2f uv_bot = project(in, cv::Point3f(m.table.to_camera({qt.x, qt.y, 0.0})));
        px0 = std::min(px0, uv_bot.x);
        py0 = std::min(py0, uv_bot.y);
        px1 = std::max(px1, uv_bot.x);
        py1 = std::max(py1, uv_bot.y);
      }
      if (px1 <= px0 || py1 <= py0) {
        const cv::Rect& b_small = regions[x.region].box;
        px0 = static_cast<float>(b_small.x * sc);
        py0 = static_cast<float>(b_small.y * sc);
        px1 = static_cast<float>((b_small.x + b_small.width) * sc);
        py1 = static_cast<float>((b_small.y + b_small.height) * sc);
      }
      const double cx_f = 0.5 * (px0 + px1);
      const double cy_f = 0.5 * (py0 + py1);
      const double side = std::max(48.0, static_cast<double>(std::max(px1 - px0, py1 - py0)) * 1.38);
      const int ix0 = static_cast<int>(std::floor(cx_f - 0.5 * side));
      const int iy0 = static_cast<int>(std::floor(cy_f - 0.5 * side));
      const int ix1 = static_cast<int>(std::ceil(cx_f + 0.5 * side));
      const int iy1 = static_cast<int>(std::ceil(cy_f + 0.5 * side));

      const int cl_x0 = std::max(0, ix0), cl_y0 = std::max(0, iy0);
      const int cl_x1 = std::min(color.cols, ix1), cl_y1 = std::min(color.rows, iy1);
      const bool valid = (cl_x1 > cl_x0 && cl_y1 > cl_y0);
      rois.push_back({ix0, iy0, ix1, iy1, x.region, valid});
    }

    const auto preds = m.shape_clf->classify_rois(color, labels, sc, tray_bgr, rois);
    const auto& shape_labels = m.shape_clf->labels();
    for (std::size_t i = 0; i < found.size(); ++i) {
      if (!preds[i].valid()) continue;
      Features& f = found[i].block.features;
      const ShapePrediction refined =
          ShapeClassifier::apply_depth_prior(preds[i], f.length, f.width, f.fill, f.ridge, shape_labels);
      f.shape = refined.shape;
      f.shape_conf = refined.confidence;
      f.shape_probs = refined.probs;
      f.shape_embed = refined.embed;
      // 拿到神经网络形状和特征向量后重新匹配示教/已学类别 (杜绝蓝六角误入蓝圆柱类别)
      found[i].block.class_id = -1;
      found[i].block.label.clear();
      found[i].block.score = 0;
      const Match updated = match_class(f);
      if (updated.prototype >= 0) set_class(found[i].block, updated);
    }
  }

  // 6. 自动分类: 认不出来的积木开新的一类
  if (options_.learn) {
    std::vector<Block*> order;
    std::stable_sort(found.begin(), found.end(),
                     [](const Found& a, const Found& b) { return a.consistency > b.consistency; });
    for (auto& x : found) order.push_back(&x.block);
    learn(order);
  }

  std::vector<Block> blocks;
  for (auto& x : found) blocks.push_back(std::move(x.block));

  // 认识的在前 (越像越前), 不认识的在后
  std::stable_sort(blocks.begin(), blocks.end(), [](const Block& a, const Block& b) {
    if ((a.class_id >= 0) != (b.class_id >= 0)) return a.class_id >= 0;
    return a.score > b.score;
  });
  return finish(std::move(blocks));
}

Match BlockDetector::match_learned(const Features& f) const {
  // 学到的类别要求更严 (每一项都在 same_class 倍容差以内): 不然一种新积木会被归进最像的旧类, 永远开不了新类
  Match m = classify(f, learned_, options_.tolerance, options_.same_class);
  if (m.prototype >= 0) m.prototype += static_cast<int>(prototypes_.size());  // 学到的样子编号接在示教的后面
  return m;
}

Match BlockDetector::match_class(const Features& f) const {
  const Match taught = classify(f, prototypes_, options_.tolerance, options_.max_distance);
  const Match learned = match_learned(f);
  return learned.prototype < 0 || (taught.prototype >= 0 && taught.score >= learned.score) ? taught : learned;
}

void BlockDetector::set_class(Block& b, const Match& m) const {
  const auto i = static_cast<std::size_t>(m.prototype);
  const Prototype& p = i < prototypes_.size() ? prototypes_[i] : learned_[i - prototypes_.size()];
  b.class_id = p.class_id;
  b.label = classes_[static_cast<std::size_t>(p.class_id)];
  b.score = m.score;
}

void BlockDetector::learn(const std::vector<Block*>& blocks) {
  // 整块看得见的才能开新类 (被挡住的量出来的形状不对)。按量得准的先来: 先来的定下这一类的样子
  for (Block* b : blocks) {
    if (!b->fully_visible()) continue;
    if (b->class_id < 0) {
      const Match m = match_learned(b->features);
      if (m.prototype >= 0) {
        set_class(*b, m);
      } else {
        Prototype p;
        p.class_id = static_cast<int>(classes_.size());
        p.label = auto_label(b->features, classes_);
        p.features = b->features;
        classes_.push_back(p.label);
        learned_.push_back(p);
        impl_->seen.push_back({0, 0});
        log::info("自动分类: 新的一类 ", p.label, " (", summary(p.features), ")");
        b->class_id = p.class_id;
        b->label = p.label;
        b->score = 1;
      }
    }
    // 学到的类别的样子取看到过的平均 (最多按最近 20 次算), 第一次量得不准也能慢慢纠正过来
    if (b->class_id < static_cast<int>(impl_->taught_classes)) continue;
    const auto i = static_cast<std::size_t>(b->class_id) - impl_->taught_classes;
    Features& p = learned_[i].features;
    Impl::Seen& seen = impl_->seen[i];
    seen.times = std::min(seen.times + 1, kRemember);
    const float w = 1.0f / static_cast<float>(seen.times);
    const Features& f = b->features;
    p.lab += w * (adapt(f.lab, f.tray, p.tray) - p.lab);
    p.height += w * (f.height - p.height);
    p.length += w * (f.length - p.length);
    p.width += w * (f.width - p.width);
    p.fill += w * (f.fill - p.fill);
    seen.corners += w * (static_cast<float>(f.corners) - seen.corners);
    p.corners = static_cast<int>(std::lround(seen.corners));
    if (!f.shape.empty() && f.shape_conf > p.shape_conf) {
      p.shape = f.shape;
      p.shape_conf = f.shape_conf;
    }
    if (!f.shape_embed.empty() && f.shape_embed.size() == p.shape_embed.size()) {
      double n2 = 0.0;
      for (std::size_t k = 0; k < p.shape_embed.size(); ++k) {
        p.shape_embed[k] += w * (f.shape_embed[k] - p.shape_embed[k]);
        n2 += static_cast<double>(p.shape_embed[k]) * static_cast<double>(p.shape_embed[k]);
      }
      if (n2 > 1e-12) {
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (float& v : p.shape_embed) v *= inv;
      }
    } else if (p.shape_embed.empty() && !f.shape_embed.empty()) {
      p.shape_embed = f.shape_embed;
    }
  }
  // 被挡住的、出画面的: 只和已有的类比, 不开新类
  for (Block* b : blocks) {
    if (b->class_id >= 0 || b->fully_visible()) continue;
    const Match m = match_learned(b->features);
    if (m.prototype >= 0) set_class(*b, m);
  }
}

void BlockDetector::forget() {
  classes_.resize(impl_->taught_classes);
  learned_.clear();
  impl_->seen.clear();
}

BlockDetectorOptions BlockDetectorOptions::from_yaml(const cv::FileNode& n) {
  BlockDetectorOptions o;
  if (n.empty()) return o;
  o.downscale = std::max(1, read_or<int>(n["downscale"], o.downscale));
  o.min_height = read_or<float>(n["min_height"], o.min_height);
  o.color_distance = read_or<float>(n["color_distance"], o.color_distance);
  o.tray_like = read_or<float>(n["tray_like"], o.tray_like);
  o.min_lightness = read_or<float>(n["min_lightness"], o.min_lightness);
  o.min_area = read_or<float>(n["min_area"], o.min_area);
  o.min_width = read_or<float>(n["min_width"], o.min_width);
  o.max_distance = read_or<float>(n["max_distance"], o.max_distance);
  o.learn = read_or<int>(n["learn"], o.learn ? 1 : 0) != 0;
  o.same_class = read_or<float>(n["same_class"], o.same_class);
  o.wall_height = read_or<float>(n["wall_height"], o.wall_height);
  o.background = read_or<std::string>(n["background"], o.background);
  o.shape_model = read_or<std::string>(n["shape_model"], o.shape_model);
  o.shape_labels = read_or<std::string>(n["shape_labels"], o.shape_labels);
  const cv::FileNode t = n["tolerance"];
  if (!t.empty()) {
    o.tolerance.color = read_or<float>(t["color"], o.tolerance.color);
    o.tolerance.height = read_or<float>(t["height"], o.tolerance.height);
    o.tolerance.size = read_or<float>(t["size"], o.tolerance.size);
    o.tolerance.fill = read_or<float>(t["fill"], o.tolerance.fill);
    o.tolerance.corners = read_or<float>(t["corners"], o.tolerance.corners);
  }
  return o;
}

std::unique_ptr<BlockDetector> BlockDetector::from_yaml(const cv::FileNode& config) {
  std::vector<std::string> classes;
  std::vector<Prototype> prototypes;
  std::string untaught;
  BlockDetectorOptions options = BlockDetectorOptions::from_yaml(config);
  const cv::FileNode list = config["classes"];
  if (list.isString()) {
    if (static_cast<std::string>(list) != "auto") throw std::runtime_error("detector.classes 写 auto (自动分类), 或者列出示教过的类别");
    options.learn = true;
    return std::make_unique<BlockDetector>(classes, prototypes, options);
  }
  for (const auto& c : list) {
    const auto label = read_or<std::string>(c["label"], "");
    if (label.empty()) throw std::runtime_error("detector.classes 里每一项都要写 label");
    auto it = std::find(classes.begin(), classes.end(), label);
    const int id = static_cast<int>(it - classes.begin());
    if (it == classes.end()) classes.push_back(label);
    if (c["lab"].empty()) {  // 只写了名字, 还没示教
      untaught += " " + label;
      continue;
    }
    Prototype p;
    p.class_id = id;
    p.label = label;
    p.features.lab = read_vec3(c["lab"]);
    p.features.height = read_or<float>(c["height"], 0);
    const cv::FileNode size = c["size"];
    if (size.size() != 2) throw std::runtime_error(label + ": size 要写 2 个数: [长, 宽]");
    p.features.length = static_cast<float>(size[0]);
    p.features.width = static_cast<float>(size[1]);
    p.features.fill = read_or<float>(c["fill"], 1);
    p.features.corners = read_or<int>(c["corners"], 4);
    if (!c["tray"].empty()) p.features.tray = read_vec3(c["tray"]);
    prototypes.push_back(p);
  }
  if (classes.empty() && !options.learn) {
    throw std::runtime_error("detector.classes 是空的: 写 auto (自动分类), 或者列出示教过的类别");
  }
  if (!untaught.empty()) log::warn("这些类别还没示教, 认不出来 (用 blocks_view --teach <类别> 示教):", untaught);
  return std::make_unique<BlockDetector>(std::move(classes), std::move(prototypes), options);
}

std::string to_yaml(const std::string& label, const Features& f) {
  char buf[320];
  std::snprintf(buf, sizeof(buf),
                "- { label: \"%s\", lab: [%.1f, %.1f, %.1f], height: %.1f, size: [%.1f, %.1f], fill: %.2f, corners: %d, "
                "tray: [%.1f, %.1f, %.1f] }",
                label.c_str(), f.lab[0], f.lab[1], f.lab[2], f.height, f.length, f.width, f.fill, f.corners, f.tray[0],
                f.tray[1], f.tray[2]);
  return buf;
}

}  // namespace vision::detector
