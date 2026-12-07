#include "regions.hpp"

#include <cmath>
#include <map>
#include <queue>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace vision::detector {
namespace {

constexpr int kMinPixels = 20;         ///< 比这小的块不要 (缩小后的像素)
constexpr int kBlurReach = 3;          ///< 积木边上的颜色往外糊开多远 (像素): 镜头的模糊 + 算颜色前的平滑
constexpr float kHueEdge = 0.2f;       ///< 色调向量变化超过这个算颜色边界
constexpr float kSeedLightness = 20;   ///< 比这暗的像素不当种子: 暗处颜色噪声大, 两块积木之间的阴影里颜色会慢慢过渡过去
constexpr float kDepthEdge = 8;        ///< 5x5 范围里深度差超过这个 (mm) 算深度边界
constexpr float kDepthStep = 3;        ///< 相邻像素深度差超过这个 (mm) 不让区域长过去
constexpr float kBridgedStep = 8;      ///< 隔着没有深度的像素 (积木周围常有一圈) 时放宽到这么多
constexpr int kLookAcross = 4;         ///< 边界上没有深度时, 往两边各找几个像素
constexpr float kBoundaryStep = 4;     ///< 边界两边 (各往里找第一个有深度的像素) 深度差超过这个 (mm) 算台阶

/// 去掉比 min_pixels 小的连通块
void drop_specks(cv::Mat& mask, int min_pixels) {
  cv::Mat labels, stats, centroids;
  cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
  const auto* l = labels.ptr<int>(0);
  auto* m = mask.ptr<std::uint8_t>(0);
  for (std::size_t i = 0; i < mask.total(); ++i) {
    if (l[i] && stats.at<int>(l[i], cv::CC_STAT_AREA) < min_pixels) m[i] = 0;
  }
}

/// 深度边界: 5x5 范围里 (都有深度的) 最远和最近差得多
cv::Mat depth_edges(const cv::Mat& depth) {
  cv::Mat far, near, no_hole;
  cv::dilate(depth, far, cv::Mat::ones(5, 5, CV_8U));
  depth.copyTo(no_hole);
  no_hole.setTo(1e6, depth == 0);
  cv::erode(no_hole, near, cv::Mat::ones(5, 5, CV_8U));
  return (far - near > kDepthEdge) & (depth > 0);
}

/// 色调边界: 左右 (上下) 各隔两个像素的两点色调向量差得多。跨 4 个像素比, 边被糊开了也抓得住
cv::Mat hue_edges(const cv::Mat& hue) {
  cv::Mat out(hue.size(), CV_8U, cv::Scalar(0));
  auto far = [](const cv::Vec2f& a, const cv::Vec2f& b) {
    const float dx = a[0] - b[0], dy = a[1] - b[1];
    return dx * dx + dy * dy > kHueEdge * kHueEdge;
  };
  for (int y = 2; y < hue.rows - 2; ++y) {
    const auto* up = hue.ptr<cv::Vec2f>(y - 2);
    const auto* row = hue.ptr<cv::Vec2f>(y);
    const auto* down = hue.ptr<cv::Vec2f>(y + 2);
    auto* o = out.ptr<std::uint8_t>(y);
    for (int x = 2; x < hue.cols - 2; ++x) o[x] = far(row[x - 2], row[x + 2]) || far(up[x], down[x]) ? 255 : 0;
  }
  return out;
}

}  // namespace

cv::Mat find_objects(const Scene& s, const Tray& tray, const TablePlane& table, const BlockDetectorOptions& o) {
  const cv::Mat& tray_distance = tray.distance();
  // 积木的颜色往外糊开了一圈, 那一圈只混进一点积木的颜色, 离托盘色就已经超过阈值了, 每块积木都会胖 1 mm。
  // 真正的边在 "一半积木一半托盘" 的地方, 所以颜色离托盘还要至少有旁边 (积木里面) 的一半远
  cv::Mat inner;
  cv::dilate(tray_distance, inner, cv::Mat::ones(2 * kBlurReach + 1, 2 * kBlurReach + 1, CV_8U));
  const bool neutral_tray = tray.is_neutral();
  const float floor_l = tray.floor_color()[0];
  const float wall_clear = o.wall_height + 2.5f;  // 明确高过托盘外墙的高度 (mm)
  constexpr float kMaxBlockH = 75.0f;             // 允许识别托盘内高堆叠积木; 画面顶边伸进来的停靠夹爪按贴边剔除
  const double fx = s.k(0, 0), fy = s.k(1, 1), cx = s.k(0, 2), cy = s.k(1, 2);

  cv::Mat objects(s.lab.size(), CV_8U, cv::Scalar(0));
  cv::Mat white_seed(s.lab.size(), CV_8U, cv::Scalar(0));
  cv::Mat white_cand(s.lab.size(), CV_8U, cv::Scalar(0));
  cv::Mat dark_mask(s.lab.size(), CV_8U, cv::Scalar(0));

  const bool has_bg = s.has_background();
  const bool has_bg_lab = has_bg && !s.bg_lab.empty();

  for (int y = 0; y < objects.rows; ++y) {
    const auto* dist = tray_distance.ptr<float>(y);
    const auto* in = inner.ptr<float>(y);
    const auto* lab = s.lab.ptr<cv::Vec3f>(y);
    const auto* h = s.height.ptr<float>(y);
    const auto* d = s.depth.ptr<float>(y);
    const auto* bfg = has_bg ? s.bg_fg.ptr<std::uint8_t>(y) : nullptr;
    const auto* bst = has_bg ? s.bg_static.ptr<std::uint8_t>(y) : nullptr;
    const auto* blab = has_bg_lab ? s.bg_lab.ptr<cv::Vec3f>(y) : nullptr;
    auto* out = objects.ptr<std::uint8_t>(y);
    auto* ws = white_seed.ptr<std::uint8_t>(y);
    auto* wc = white_cand.ptr<std::uint8_t>(y);
    auto* dm = dark_mask.ptr<std::uint8_t>(y);
    for (int x = 0; x < objects.cols; ++x) {
      if (has_bg) {
        // 与空托盘深度一致的墙/斜坡/螺丝/擦痕/悬空停靠推子一律排除
        if (bst[x]) continue;
        // 深度明确比空托盘更靠近相机: 无视颜色直接保留 (救回橙托盘上的红/橙积木和黑/白积木)
        if (bfg[x]) {
          out[x] = 255;
          continue;
        }
        // 深度缺失的边缘/黑块暗面: 只看与空托盘同一像素的颜色差或极暗亮度 (不再用 raw by_color, 杜绝洞口底下绿转盘误报!)
        if (d[x] <= 0) {
          bool by_bg_col = false;
          if (has_bg_lab) {
            const float dl = lab[x][0] - blab[x][0], da = lab[x][1] - blab[x][1], db = lab[x][2] - blab[x][2];
            const bool dark_block = lab[x][0] < 22.0f && blab[x][0] > 30.0f;
            by_bg_col = dark_block || (0.25f * dl * dl + da * da + db * db) > 196.0f;  // de > 14
          } else {
            by_bg_col = dist[x] > o.color_distance && 2 * dist[x] >= in[x] && lab[x][0] > o.min_lightness;
          }
          if (by_bg_col) out[x] = 255;
        }
        continue;
      }

      // 无空托盘底图时的原有路径:
      // 颜色: 不像托盘, 而且不太暗 (太暗的像素颜色全是噪声)
      const bool by_color = dist[x] > o.color_distance && 2 * dist[x] >= in[x] && lab[x][0] > o.min_lightness;
      // 深度: 明显高出桌面, 而且不是托盘色 (托盘的墙和凸起也高出桌面)。NaN 的比较都是 false
      const bool by_depth = h[x] > o.min_height && dist[x] > o.tray_like;
      if (by_color || by_depth) out[x] = 255;

      // 白/灰无彩色托盘上的白色/灰色/黑色积木: 仅靠色差无法与托盘区分, 必须用深度 + 亮度补充分割
      if (neutral_tray) {
        // 严格只用高过外墙 (wall_height + 2.5 mm) 的像素作种子; 3.5~wall_clear 的候选稍后按 3D 桌面 XY 投影约束,
        // 彻底杜绝靠墙积木经由 14 mm 托盘墙蔓延粘连!
        if (d[x] > 0 && h[x] > 3.5f && h[x] < kMaxBlockH) {
          wc[x] = 255;
          if (h[x] > wall_clear) ws[x] = 255;
        }
        // 亮白托盘上的纯黑积木 (Lab 彩度接近 0、深度可能局部缺失, 但亮度 L 极低 < 26, 远低于白托盘与阴影墙)
        if (floor_l > 48.0f && lab[x][0] < 26.0f && !(h[x] < o.min_height) &&
            tray.covers({static_cast<float>(x), static_cast<float>(y)})) {
          dm[x] = 255;
        }
      }
    }
  }

  // 3D 桌面 XY 约束的深度滞后生长:
  //   竖直柱体侧面下段 (3.5 < h <= wall_clear) 的 3D 桌面坐标 (tx, ty) 必定落在上段种子 (h > wall_clear) 正下方!
  //   而紧挨着的 14 mm 托盘外墙在桌面 XY 上位于种子轮廓之外, 由此 100% 保留白积木完整竖直侧面并零泄漏到托盘墙。
  if (neutral_tray && cv::countNonZero(white_seed) >= kMinPixels) {
    cv::morphologyEx(white_seed, white_seed, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
    // 剔除紧贴画面顶边 (y <= 1) 且高出积木的停靠夹爪指尖连通块
    {
      cv::Mat sc, stats, centroids;
      const int n = cv::connectedComponentsWithStats(white_seed, sc, stats, centroids, 8, CV_32S);
      std::vector<std::uint8_t> drop(static_cast<std::size_t>(n), 0);
      for (int i = 1; i < n; ++i) {
        if (stats.at<int>(i, cv::CC_STAT_AREA) < kMinPixels) {
          drop[static_cast<std::size_t>(i)] = 1;
          continue;
        }
        if (stats.at<int>(i, cv::CC_STAT_TOP) <= 1) {
          // 贴着画面最上沿的极高物体 (停靠夹爪/线缆, > 48 mm)
          const int x0 = stats.at<int>(i, cv::CC_STAT_LEFT);
          const int y0 = stats.at<int>(i, cv::CC_STAT_TOP);
          const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
          const int h_box = stats.at<int>(i, cv::CC_STAT_HEIGHT);
          float max_h = 0;
          for (int yy = y0; yy < y0 + h_box; ++yy) {
            const auto* lrow = sc.ptr<int>(yy);
            const auto* hrow = s.height.ptr<float>(yy);
            for (int xx = x0; xx < x0 + w; ++xx) {
              if (lrow[xx] == i && std::isfinite(hrow[xx])) max_h = std::max(max_h, hrow[xx]);
            }
          }
          if (max_h > 48.0f) drop[static_cast<std::size_t>(i)] = 1;
        }
      }
      for (int y = 0; y < sc.rows; ++y) {
        const auto* lrow = sc.ptr<int>(y);
        auto* ws = white_seed.ptr<std::uint8_t>(y);
        for (int x = 0; x < sc.cols; ++x) {
          if (lrow[x] > 0 && drop[static_cast<std::size_t>(lrow[x])]) ws[x] = 0;
        }
      }
    }

    // 把白种子投到 1 mm 桌面 XY 网格并外扩 3 mm (覆盖深度边缘抖动)
    std::vector<cv::Point2f> seed_pts;
    float xmin = 1e9f, ymin = 1e9f, xmax = -1e9f, ymax = -1e9f;
    for (int y = 0; y < white_seed.rows; ++y) {
      const auto* ws = white_seed.ptr<std::uint8_t>(y);
      const auto* d = s.depth.ptr<float>(y);
      for (int x = 0; x < white_seed.cols; ++x) {
        if (!ws[x] || d[x] <= 0) continue;
        const cv::Point3d pt = table.to_table({(x - cx) / fx * d[x], (y - cy) / fy * d[x], d[x]});
        const cv::Point2f q(static_cast<float>(pt.x), static_cast<float>(pt.y));
        if (!tray.contains(q, 15.0f)) continue;
        seed_pts.push_back(q);
        xmin = std::min(xmin, q.x);
        xmax = std::max(xmax, q.x);
        ymin = std::min(ymin, q.y);
        ymax = std::max(ymax, q.y);
      }
    }
    if (!seed_pts.empty()) {
      constexpr float kPad = 6.0f;
      const int gw = std::min(600, static_cast<int>(std::ceil(xmax - xmin + 2 * kPad)) + 1);
      const int gh = std::min(600, static_cast<int>(std::ceil(ymax - ymin + 2 * kPad)) + 1);
      const float x0 = xmin - kPad, y0 = ymin - kPad;
      cv::Mat seed_xy = cv::Mat::zeros(gh, gw, CV_8U);
      for (const auto& q : seed_pts) {
        const int gx = static_cast<int>(std::lround(q.x - x0));
        const int gy = static_cast<int>(std::lround(q.y - y0));
        if (gx >= 0 && gy >= 0 && gx < gw && gy < gh) seed_xy.at<std::uint8_t>(gy, gx) = 255;
      }
      cv::dilate(seed_xy, seed_xy, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));

      cv::Mat white_grow = white_seed.clone();
      for (int y = 0; y < white_cand.rows; ++y) {
        const auto* wc = white_cand.ptr<std::uint8_t>(y);
        const auto* ws = white_seed.ptr<std::uint8_t>(y);
        const auto* d = s.depth.ptr<float>(y);
        auto* wg = white_grow.ptr<std::uint8_t>(y);
        for (int x = 0; x < white_cand.cols; ++x) {
          if (!wc[x] || ws[x] || d[x] <= 0) continue;
          const cv::Point3d pt = table.to_table({(x - cx) / fx * d[x], (y - cy) / fy * d[x], d[x]});
          const int gx = static_cast<int>(std::lround(pt.x - x0));
          const int gy = static_cast<int>(std::lround(pt.y - y0));
          if (gx >= 0 && gy >= 0 && gx < gw && gy < gh && seed_xy.at<std::uint8_t>(gy, gx)) wg[x] = 255;
        }
      }
      cv::Mat clean_grow;
      cv::morphologyEx(white_grow, clean_grow, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
      cv::Mat cc;
      const int n = cv::connectedComponents(clean_grow, cc, 4, CV_32S);
      std::vector<std::uint8_t> keep(static_cast<std::size_t>(n), 0);
      for (int y = 0; y < cc.rows; ++y) {
        const auto* c = cc.ptr<int>(y);
        const auto* srow = white_seed.ptr<std::uint8_t>(y);
        for (int x = 0; x < cc.cols; ++x) {
          if (c[x] > 0 && srow[x]) keep[static_cast<std::size_t>(c[x])] = 1;
        }
      }
      for (int y = 0; y < cc.rows; ++y) {
        const auto* c = cc.ptr<int>(y);
        auto* o_row = objects.ptr<std::uint8_t>(y);
        for (int x = 0; x < cc.cols; ++x) {
          if (c[x] > 0 && keep[static_cast<std::size_t>(c[x])]) o_row[x] = 255;
        }
      }
    }
  }
  // 黑积木先做 5x5 开运算彻底消除 1~2 像素宽的托盘黑缝, 再并入 objects
  if (neutral_tray && cv::countNonZero(dark_mask) >= kMinPixels) {
    cv::morphologyEx(dark_mask, dark_mask, cv::MORPH_OPEN, cv::Mat::ones(5, 5, CV_8U));
    objects |= dark_mask;
  }

  cv::morphologyEx(objects, objects, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
  drop_specks(objects, kMinPixels);
  return objects;
}

cv::Mat split_regions(const Scene& s, const cv::Mat& objects) {
  const int w = objects.cols;
  const auto* obj = objects.ptr<std::uint8_t>(0);
  const auto* depth = s.depth.ptr<float>(0);
  const auto* hue = s.hue.ptr<cv::Vec2f>(0);

  // 1. 种子: 色调均匀、周围没有深度边界、不太暗的地方 (积木各个面的中间)。
  //    同一块积木的顶面和侧面色调一样, 一般会连成一个种子; 挨着的两块颜色不同或者深度有台阶, 会断开
  cv::Mat lightness;
  cv::extractChannel(s.lab, lightness, 0);
  cv::Mat cores = objects & ~hue_edges(s.hue) & ~depth_edges(s.depth) & (lightness >= kSeedLightness);
  cv::erode(cores, cores, cv::Mat::ones(3, 3, CV_8U));
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(cores, labels, stats, centroids, 4, CV_32S);
  const auto* lab_px = s.lab.ptr<cv::Vec3f>(0);
  const bool guard_dark = s.has_background();
  std::vector<cv::Vec2d> sum(static_cast<std::size_t>(n), cv::Vec2d(0, 0));
  std::vector<double> sum_l(static_cast<std::size_t>(n), 0.0);
  std::vector<int> count(static_cast<std::size_t>(n), 0);
  auto* lab = labels.ptr<int>(0);
  for (std::size_t i = 0; i < labels.total(); ++i) {
    int& l = lab[i];
    if (l && stats.at<int>(l, cv::CC_STAT_AREA) < kMinPixels) l = 0;
    if (l) {
      sum[l] += cv::Vec2d(hue[i][0], hue[i][1]);
      sum_l[l] += lab_px[i][0];
      ++count[l];
    }
  }

  // 2. 种子往外长 (seeded region growing): 每次把 "和旁边区域平均色调最接近" 的像素归进去。
  //    深度台阶不让长过去, 所以前面的积木不会吃掉后面积木的像素。积木周围常有一圈测不到深度的像素,
  //    所以每个像素记住 "长过来的路上最后一个有效深度", 隔着这一圈也能发现台阶
  struct Item {
    float distance;  ///< 色调离区域平均的距离 (平方, 只用来排先后)
    int index, label;
    float last_depth;  ///< 从哪个深度长过来的 (0 = 路上一直没有深度)
    bool operator<(const Item& o) const { return distance > o.distance; }  // 小的先出
  };
  std::priority_queue<Item> queue;
  std::vector<float> last(depth, depth + labels.total());  ///< 每个像素长过来的路上最后一个有效深度
  auto push_neighbors = [&](int i) {
    const int l = lab[i];
    const cv::Vec2d mean = sum[l] / count[l];
    const double mean_l = sum_l[l] / count[l];
    const int x = i % w;
    const bool bridged = depth[i] <= 0;
    for (const int j : {i - 1, i + 1, i - w, i + w}) {
      if (j < 0 || j >= static_cast<int>(labels.total()) || (j == i - 1 && x == 0) || (j == i + 1 && x == w - 1)) {
        continue;
      }
      if (!obj[j] || lab[j]) continue;
      if (guard_dark && mean_l >= 18.0 && lab_px[j][0] < 12.0f && (mean_l - lab_px[j][0]) > 18.0) continue;
      if (last[i] > 0 && depth[j] > 0 && std::abs(last[i] - depth[j]) > (bridged ? kBridgedStep : kDepthStep)) continue;
      const cv::Vec2d d = cv::Vec2d(hue[j][0], hue[j][1]) - mean;
      queue.push({static_cast<float>(d.dot(d)), j, l, depth[j] > 0 ? depth[j] : last[i]});
    }
  };
  for (int i = 0; i < static_cast<int>(labels.total()); ++i) {
    if (lab[i]) push_neighbors(i);
  }
  while (!queue.empty()) {
    const Item it = queue.top();
    queue.pop();
    if (lab[it.index]) continue;
    lab[it.index] = it.label;
    last[it.index] = it.last_depth;
    sum[it.label] += cv::Vec2d(hue[it.index][0], hue[it.index][1]);
    sum_l[it.label] += lab_px[it.index][0];
    ++count[it.label];
    push_neighbors(it.index);
  }

  // 3. 没有种子的东西 (整块都在色调或深度边界上, 比如很暗、很小的积木): 按连通块各算一块
  cv::Mat rest = objects & (labels == 0);
  cv::Mat rest_labels;
  cv::connectedComponentsWithStats(rest, rest_labels, stats, centroids, 4, CV_32S);
  const auto* r = rest_labels.ptr<int>(0);
  for (std::size_t i = 0; i < labels.total(); ++i) {
    if (r[i] && stats.at<int>(r[i], cv::CC_STAT_AREA) >= kMinPixels) lab[i] = n + r[i];
  }
  return labels;
}

std::vector<Boundary> boundaries(const cv::Mat& labels, const cv::Mat& depth) {
  std::map<std::pair<int, int>, Boundary> found;
  auto visit = [&](int y, int x, int dy, int dx) {
    const int a = labels.at<int>(y, x), b = labels.at<int>(y + dy, x + dx);
    if (!a || !b || a == b) return;
    Boundary& e = found[{std::min(a, b), std::max(a, b)}];
    e.a = std::min(a, b);
    e.b = std::max(a, b);
    ++e.length;
    // 跨过边界比深度: 边界上那一点常常是模糊的或者没有深度, 所以两边各往里走, 找第一个有深度的像素
    auto inward = [&](int yy, int xx, int sy, int sx, int label) {
      for (int k = 1; k <= kLookAcross; ++k, yy += sy, xx += sx) {
        if (yy < 0 || xx < 0 || yy >= labels.rows || xx >= labels.cols || labels.at<int>(yy, xx) != label) break;
        if (k > 1 && depth.at<float>(yy, xx) > 0) return depth.at<float>(yy, xx);
      }
      return 0.0f;
    };
    const float d0 = inward(y, x, -dy, -dx, a), d1 = inward(y + dy, x + dx, dy, dx, b);
    if (d0 > 0 && d1 > 0) {
      ++e.compared;
      if (std::abs(d0 - d1) > kBoundaryStep) ++e.steps;
    }
  };
  for (int y = 0; y < labels.rows; ++y) {
    for (int x = 0; x < labels.cols; ++x) {
      if (x + 1 < labels.cols) visit(y, x, 0, 1);
      if (y + 1 < labels.rows) visit(y, x, 1, 0);
    }
  }
  std::vector<Boundary> out;
  out.reserve(found.size());
  for (const auto& [key, e] : found) out.push_back(e);
  return out;
}

void fold(std::vector<Boundary>& edges, int a, int b) {
  std::map<std::pair<int, int>, Boundary> merged;
  for (Boundary e : edges) {
    if (e.a == b) e.a = a;
    if (e.b == b) e.b = a;
    if (e.a == e.b) continue;  // a 和 b 之间的边界
    if (e.a > e.b) std::swap(e.a, e.b);
    Boundary& m = merged[{e.a, e.b}];
    m.a = e.a;
    m.b = e.b;
    m.length += e.length;
    m.compared += e.compared;
    m.steps += e.steps;
  }
  edges.clear();
  for (const auto& [key, e] : merged) edges.push_back(e);
}

}  // namespace vision::detector
