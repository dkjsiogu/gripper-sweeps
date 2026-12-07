#include "classify.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

#include "vision/detector/shape_classifier.hpp"

namespace vision::detector {
namespace {

/// 按亮度缩放颜色时最多缩放这么多倍: 光线不均最多差这么多, 再多就不像同一种颜色只是照得亮暗不同了
constexpr float kMaxShade = 1.5f;
/// 角数到这么多就是圆的: 圆的轮廓上没有真的角, 多边形化出几个角全看噪声 (实测同一个圆柱 7~11 个)
constexpr int kRound = 7;
/// YOLO-cls 形状分类达到这个置信度就采信其形状名
constexpr float kShapeConfUse = 0.42f;
/// 两块积木都达到这个置信度且预测形状不同 -> 绝不合并成同一类 (防止蓝六角和蓝圆柱混槽)
constexpr float kShapeConfStrict = 0.55f;
/// 视觉特征嵌入余弦距离容差 (0.28: 同形状不同角度约 0.08~0.22, 不同异形约 0.50~0.90)
constexpr float kEmbedTol = 0.28f;

}  // namespace

cv::Vec3f adapt(const cv::Vec3f& lab, const cv::Vec3f& from, const cv::Vec3f& to) {
  if (from[0] <= 0 || to[0] <= 0) return lab;
  const float s = (to[0] + 16) / (from[0] + 16);
  return {(lab[0] + 16) * s - 16, lab[1] * s, lab[2] * s};
}

float color_difference(const Features& f, const Features& p) {
  const cv::Vec3f c = adapt(f.lab, f.tray, p.tray);
  const float s = std::clamp((p.lab[0] + 16) / std::max(c[0] + 16, 1.0f), 1 / kMaxShade, kMaxShade);
  const float dl = c[0] - p.lab[0], da = c[1] * s - p.lab[1], db = c[2] * s - p.lab[2];
  return std::sqrt(0.25f * dl * dl + da * da + db * db);
}

std::vector<float> differences(const Features& f, const Features& p, const Tolerance& t) {
  const bool both_shape = !f.shape.empty() && !p.shape.empty() && f.shape_conf >= kShapeConfStrict &&
                          p.shape_conf >= kShapeConfStrict;
  float corner_err =
      static_cast<float>(std::abs(std::min(f.corners, kRound) - std::min(p.corners, kRound))) / t.corners;
  // YOLO-cls 已经高置信确认形状一致时, 不再让多边形逼近的角数/尖角外接框抖动 (如三棱柱换角度长边差 5~7 mm) 把同类拆成 _2 浪费格子
  // (长短明显不同的大/小方块相差 > 15 mm 依然稳定分开)
  float size_scale = 1.0f;
  if (both_shape && f.shape == p.shape) {
    corner_err *= 0.25f;
    if (f.shape != "bar") size_scale = 0.55f;
  }

  std::vector<float> e{color_difference(f, p) / t.color,
                       std::abs(f.height - p.height) / t.height,
                       std::abs(f.length - p.length) / t.size * size_scale,
                       std::abs(f.width - p.width) / t.size * size_scale,
                       std::abs(f.fill - p.fill) / t.fill,
                       corner_err};
  if (both_shape && f.shape != p.shape) {
    e.push_back(5.0f);  // 明确不同的几何形状绝不合并 (硬隔离)
  }
  if (!f.shape_embed.empty() && f.shape_embed.size() == p.shape_embed.size()) {
    e.push_back(ShapeClassifier::embed_distance(f.shape_embed, p.shape_embed) / kEmbedTol);
  }
  return e;
}

Match classify(const Features& f, const std::vector<Prototype>& prototypes, const Tolerance& tolerance,
               float max_distance) {
  Match best;
  float best_sq = std::numeric_limits<float>::max();
  for (std::size_t i = 0; i < prototypes.size(); ++i) {
    const auto e = differences(f, prototypes[i].features, tolerance);
    const float worst = *std::max_element(e.begin(), e.end());
    if (worst > max_distance) continue;
    float sq = 0;
    for (const float v : e) sq += v * v;
    sq /= static_cast<float>(e.size());
    if (sq < best_sq) {
      best_sq = sq;
      best.prototype = static_cast<int>(i);
      best.distance = std::sqrt(sq);
      best.worst = worst;
      best.score = std::exp(-0.5f * sq);
    }
  }
  return best;
}

std::string color_name(const Features& f) {
  // 彩色托盘 (青/深色) 换算到 L = 50; 白/浅灰托盘本身就接近白 (L 约 60~80), 换算到 L = 75 避免白积木被压成灰
  const bool white_tray = f.tray[0] > 45.0f && std::hypot(f.tray[1], f.tray[2]) < 20.0f;
  const float ref_l = white_tray ? 75.0f : 50.0f;
  const cv::Vec3f c = adapt(f.lab, f.tray, cv::Vec3f(ref_l, 0, 0));
  // 白托盘在冷白光下常略带 -b (约 -10 ~ -15): 和白托盘色非常接近的纯白/灰积木先按中性色判定
  const float chroma = std::hypot(c[1], c[2]);
  if (chroma < 12 || (white_tray && chroma < 19.0f && std::hypot(f.lab[1] - f.tray[1], f.lab[2] - f.tray[2]) < 9.0f)) {
    return c[0] > 65 ? "white" : c[0] < 32 ? "black" : "gray";
  }
  float hue = std::atan2(c[2], c[1]) * 180 / static_cast<float>(CV_PI);  // Lab 的色调角 (度)
  if (hue < 0) hue += 360;
  if (hue < 20 || hue >= 345) return c[0] > 60 ? "pink" : "red";
  if (hue < 45) return "red";
  if (hue < 75) return c[0] < 40 ? "brown" : "orange";
  // 柠檬黄 (三角块) 在 105~110 度, 绿色长条 135 度: 分界放在中间偏黄
  if (hue < 118) return "yellow";
  if (hue < 170) return "green";
  if (hue < 215) return "cyan";
  // CIE Lab 里纯 sRGB 蓝 (255,0,0) 色相角为 306.3°, 深海/钴蓝约 291~306°, 真正的紫色从 ~313° 起
  if (hue < 312) return "blue";
  return "purple";
}

std::string shape_name(const Features& f) {
  // 深度明确量到一条顶棱 (斜面朝上): 物理上绝不是平顶长条/方块, 仅在模型极高置信认出侧躺圆柱/拱形时保留, 否则固定为三角块 (wedge)
  if (f.ridge) {
    if ((f.shape == "cylinder" || f.shape == "arch") && f.shape_conf >= 0.75f) return f.shape;
    return "wedge";
  }
  if (!f.shape.empty() && f.shape_conf >= kShapeConfUse) return f.shape;
  if (f.fill < 0.62f) return "triangle";
  if (f.fill >= 0.86f) return f.length < 1.3f * f.width ? "cube" : "bar";
  if (f.fill >= 0.7f) return f.corners >= 7 ? "cylinder" : "hexagon";
  return "block";
}

std::string auto_label(const Features& f, const std::vector<std::string>& taken) {
  const std::string base = color_name(f) + "_" + shape_name(f);
  std::string label = base;
  for (int n = 2; std::find(taken.begin(), taken.end(), label) != taken.end(); ++n) label = base + "_" + std::to_string(n);
  return label;
}

std::string summary(const Features& f) {
  char s[220];
  if (!f.shape.empty()) {
    std::snprintf(s, sizeof(s), "高 %.1f  %.1f x %.1f mm  填充 %.2f  %d 角  YOLO:%s(%.0f%%)  Lab (%.0f %.0f %.0f)",
                  f.height, f.length, f.width, f.fill, f.corners, f.shape.c_str(), f.shape_conf * 100.0f, f.lab[0],
                  f.lab[1], f.lab[2]);
  } else {
    std::snprintf(s, sizeof(s), "高 %.1f  %.1f x %.1f mm  填充 %.2f  %d 角  Lab (%.0f %.0f %.0f)", f.height, f.length,
                  f.width, f.fill, f.corners, f.lab[0], f.lab[1], f.lab[2]);
  }
  return s;
}

}  // namespace vision::detector
