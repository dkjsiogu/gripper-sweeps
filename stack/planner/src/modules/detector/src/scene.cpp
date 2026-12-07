#include "scene.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <opencv2/imgproc.hpp>

#include "detector_cuda.hpp"

namespace vision::detector {
namespace {

constexpr float kNeutralChroma = 12;  ///< 彩度低于这个的颜色 (灰白) 色调不可信, 色调向量按比例缩短

/// 深度图缩小: 每个 s x s 的格子取一个有效值 (从中间往外找)。不取平均, 免得把前后两个物体的深度混在一起
cv::Mat shrink_depth(const cv::Mat& depth, int s, cv::Size size) {
  cv::Mat out(size, CV_32F, cv::Scalar(0));
  const int c = (s - 1) / 2;
  for (int y = 0; y < size.height; ++y) {
    auto* o = out.ptr<float>(y);
    for (int x = 0; x < size.width; ++x) {
      for (int k = 0; k < s * s; ++k) {
        const int yy = std::min(depth.rows - 1, y * s + (c + k / s) % s);
        const int xx = std::min(depth.cols - 1, x * s + (c + k % s) % s);
        const std::uint16_t d = depth.at<std::uint16_t>(yy, xx);
        if (d) {
          o[x] = d;
          break;
        }
      }
    }
  }
  return out;
}

}  // namespace

cv::Mat Scene::shrink_depth_map(const cv::Mat& depth_16u, int downscale, cv::Size size) {
  const int s = std::max(1, downscale);
#ifdef VISION_HAS_CUDA
  cv::Mat out;
  if (cuda::shrink_depth_map(depth_16u, s, size, out)) return out;
#endif
  return shrink_depth(depth_16u, s, size);
}

cv::Mat Scene::color_to_lab(const cv::Mat& color_bgr, int downscale, cv::Size size) {
  const int s = std::max(1, downscale);
#ifdef VISION_HAS_CUDA
  cv::Mat gpu_lab;
  if (cuda::color_to_lab(color_bgr, s, size, gpu_lab)) return gpu_lab;
#endif
  cv::Mat small;
  if (s == 1 && color_bgr.size() == size) {
    small = color_bgr;
  } else {
    cv::resize(color_bgr, small, size, 0, 0, cv::INTER_AREA);
  }
  cv::Mat f, out;
  small.convertTo(f, CV_32F, 1.0 / 255);
  cv::GaussianBlur(f, f, cv::Size(0, 0), 1.5);
  cv::cvtColor(f, out, cv::COLOR_BGR2Lab);
  return out;
}

Scene Scene::build(const cv::Mat& color, const cv::Mat& depth, const cv::Matx33d& k, int downscale) {
  const int s = std::max(1, downscale);
  Scene sc;
  sc.scale = s;
  // 缩小后像素中心对齐: 新坐标 = (旧坐标 + 0.5) / s - 0.5
  sc.k = cv::Matx33d(k(0, 0) / s, 0, (k(0, 2) + 0.5) / s - 0.5,  //
                     0, k(1, 1) / s, (k(1, 2) + 0.5) / s - 0.5,  //
                     0, 0, 1);
#ifdef VISION_HAS_CUDA
  if (cuda::build_scene(color, depth, s, sc.color, sc.depth, sc.lab, sc.hue)) {
    return sc;
  }
#endif
  const cv::Size size(color.cols / s, color.rows / s);
  if (s == 1) {
    sc.color = color;
  } else {
    cv::resize(color, sc.color, size, 0, 0, cv::INTER_AREA);
  }
  sc.depth = shrink_depth(depth, s, size);
  sc.lab = color_to_lab(color, s, size);

  sc.hue.create(size, CV_32FC2);
  for (int y = 0; y < size.height; ++y) {
    const auto* l = sc.lab.ptr<cv::Vec3f>(y);
    auto* h = sc.hue.ptr<cv::Vec2f>(y);
    for (int x = 0; x < size.width; ++x) {
      const float a = l[x][1], b = l[x][2];
      const float c = std::max(kNeutralChroma, std::hypot(a, b));
      h[x] = cv::Vec2f(a / c, b / c);
    }
  }
  return sc;
}

std::vector<cv::Point3f> Scene::sample_points(int step) const {
  std::vector<cv::Point3f> pts;
  pts.reserve(static_cast<std::size_t>(depth.total() / (step * step)) + 1);
  const double fx = k(0, 0), fy = k(1, 1), cx = k(0, 2), cy = k(1, 2);
  for (int y = step / 2; y < depth.rows; y += step) {
    const auto* d = depth.ptr<float>(y);
    for (int x = step / 2; x < depth.cols; x += step) {
      if (d[x] > 0) {
        pts.emplace_back(static_cast<float>((x - cx) / fx * d[x]), static_cast<float>((y - cy) / fy * d[x]), d[x]);
      }
    }
  }
  return pts;
}

cv::Vec3f Scene::median_lab(const cv::Mat& mask, int* count) const {
  return median_lab(cv::Rect(0, 0, lab.cols, lab.rows), mask, count);
}

cv::Vec3f Scene::median_lab(const cv::Rect& box, const cv::Mat& mask, int* count) const {
  std::vector<float> c[3];
  for (int y = 0; y < mask.rows; ++y) {
    const auto* m = mask.ptr<std::uint8_t>(y);
    const auto* l = lab.ptr<cv::Vec3f>(box.y + y) + box.x;
    for (int x = 0; x < mask.cols; ++x) {
      if (!m[x]) continue;
      for (int i = 0; i < 3; ++i) c[i].push_back(l[x][i]);
    }
  }
  if (count) *count = static_cast<int>(c[0].size());
  cv::Vec3f out(0, 0, 0);
  if (c[0].empty()) return out;
  for (int i = 0; i < 3; ++i) {
    const auto mid = c[i].begin() + static_cast<std::ptrdiff_t>(c[i].size() / 2);
    std::nth_element(c[i].begin(), mid, c[i].end());
    out[i] = *mid;
  }
  return out;
}

void Scene::set_table(const TablePlane& table) {
  const double fx = k(0, 0), fy = k(1, 1), cx = k(0, 2), cy = k(1, 2);
  const cv::Vec3d n = table.normal();
  const double h0 = table.camera_height();
#ifdef VISION_HAS_CUDA
  if (cuda::set_table(depth, fx, fy, cx, cy, n, h0, height)) return;
#endif
  height.create(depth.size(), CV_32F);
  for (int y = 0; y < depth.rows; ++y) {
    const auto* d = depth.ptr<float>(y);
    auto* h = height.ptr<float>(y);
    const double ry = (y - cy) / fy;
    for (int x = 0; x < depth.cols; ++x) {
      if (d[x] > 0) {
        const double rx = (x - cx) / fx;
        h[x] = static_cast<float>((n[0] * rx + n[1] * ry + n[2]) * d[x] + h0);
      } else {
        h[x] = std::numeric_limits<float>::quiet_NaN();
      }
    }
  }
}

void Scene::set_background(const cv::Mat& bg_depth_s, const cv::Mat& bg_lab_s, const cv::Mat& bg_overhang_dil,
                           const cv::Mat& bg_over_min, const cv::Mat& bg_over_max, float min_height,
                           float wall_height) {
  if (bg_depth_s.empty() || bg_depth_s.size() != depth.size() || height.empty()) return;
  bg_depth = bg_depth_s;
  bg_lab = (bg_lab_s.size() == lab.size()) ? bg_lab_s : cv::Mat();
#ifdef VISION_HAS_CUDA
  if (cuda::set_background(depth, bg_depth, height, lab, bg_lab, bg_overhang_dil, bg_over_min, bg_over_max,
                           min_height, wall_height, bg_fg, bg_static)) {
    return;
  }
#endif
  bg_fg = cv::Mat::zeros(depth.size(), CV_8U);
  bg_static = cv::Mat::zeros(depth.size(), CV_8U);
  const bool has_ov = bg_overhang_dil.size() == depth.size() && bg_over_min.size() == depth.size() &&
                      bg_over_max.size() == depth.size();
  const bool has_lab = !bg_lab.empty();
  // 54 mm 以上当背景: 这个识别器不知道托盘在龙门坐标里的范围, 托盘外的房间、龙门都靠它去掉。
  // 代价: 叠放的上层看不到顶 (只看到 54 mm 以下的侧面); 静态分组用的 tools/identity_plan.py 有托盘范围, 没有这个上限
  constexpr float kMaxBlockH = 54.0f;
  constexpr float kStaticRayAdv = 4.5f;
  constexpr float kFgRayAdv = 6.0f;

  for (int y = 0; y < depth.rows; ++y) {
    const auto* d = depth.ptr<float>(y);
    const auto* bd = bg_depth.ptr<float>(y);
    const auto* h = height.ptr<float>(y);
    const auto* ov = has_ov ? bg_overhang_dil.ptr<std::uint8_t>(y) : nullptr;
    const auto* omin = has_ov ? bg_over_min.ptr<float>(y) : nullptr;
    const auto* omax = has_ov ? bg_over_max.ptr<float>(y) : nullptr;
    const auto* cl = has_lab ? lab.ptr<cv::Vec3f>(y) : nullptr;
    const auto* bl = has_lab ? bg_lab.ptr<cv::Vec3f>(y) : nullptr;
    auto* fg = bg_fg.ptr<std::uint8_t>(y);
    auto* st = bg_static.ptr<std::uint8_t>(y);
    for (int x = 0; x < depth.cols; ++x) {
      const float dd = d[x], bdd = bd[x], hh = h[x];
      const bool on_ov = has_ov && ov[x] && dd > 0 && dd >= omin[x] - 18.0f && dd <= omax[x] + 18.0f;
      const bool too_hi = std::isfinite(hh) && hh > kMaxBlockH;
      const bool same_surf = bdd > 0 && dd > 0 && (bdd - dd) <= kStaticRayAdv;
      if (on_ov || too_hi || same_surf) {
        st[x] = 255;
        continue;
      }
      if (bdd > 0 && dd > 0) {
        if ((bdd - dd) > kFgRayAdv && std::isfinite(hh) && hh > min_height) fg[x] = 255;
      } else if (dd > 0 && std::isfinite(hh) && hh > min_height && !(has_ov && ov[x])) {
        bool diff = hh > wall_height + 2.5f;
        if (!diff && has_lab) {
          const float dl = cl[x][0] - bl[x][0], da = cl[x][1] - bl[x][1], db = cl[x][2] - bl[x][2];
          diff = (0.25f * dl * dl + da * da + db * db) > 121.0f;  // de > 11
        }
        if (diff) fg[x] = 255;
      }
    }
  }
}

void Scene::neutralize_hue(const cv::Vec3f& floor_lab) {
#ifdef VISION_HAS_CUDA
  if (cuda::neutralize_hue(lab, floor_lab, hue)) return;
#endif
  const float ref = std::max(floor_lab[0] + 16.0f, 1.0f);
  for (int y = 0; y < lab.rows; ++y) {
    const auto* l = lab.ptr<cv::Vec3f>(y);
    auto* h = hue.ptr<cv::Vec2f>(y);
    for (int x = 0; x < lab.cols; ++x) {
      // 同一种中性白表面在不同明暗下 (a, b) 随 L+16 等比例缩放 (与 Tray::shade 互为逆变换)
      const float scale_l = std::clamp((l[x][0] + 16.0f) / ref, 1.0f / 2.5f, 2.5f);
      const float a = l[x][1] - floor_lab[1] * scale_l;
      const float b = l[x][2] - floor_lab[2] * scale_l;
      const float c = std::max(kNeutralChroma, std::hypot(a, b));
      h[x] = cv::Vec2f(a / c, b / c);
    }
  }
}

}  // namespace vision::detector
