// 积木识别测试 (合成场景): 相机斜着往下看桌面, 桌上摆几块竖直的柱体, 光线追踪出彩色图和对齐的深度图,
// 检查桌面拟合、示教、识别 (类别、位置、尺寸)、遮挡、托盘范围、光线变化和配置文件。不需要相机。
//
// 场景按真实安装来: 相机离桌面 138 mm, 光轴往下斜 51 度, D435 彩色相机的内参, 1280x720。
// 深度图加了噪声, 每个台阶边上挖掉一圈 (真深度图在积木边上也是一圈测不到)。

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/core/logger.hpp"
#include "vision/detector/block_detector.hpp"
#include "vision/detector/shape_classifier.hpp"
#include "vision/detector/table.hpp"

namespace {

using namespace vision;
using namespace vision::detector;

int g_failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "通过" : "失败", what.c_str());
  if (!ok) ++g_failures;
}

std::string fmt(double v, int digits = 1) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.*f", digits, v);
  return buf;
}

// ---------------------------------------------------------------------------------------------
// 合成场景

/// 竖直柱体: 顶面形状 (桌面坐标, mm, 逆时针的凸多边形) x 高度
struct Prism {
  std::string label;
  std::vector<cv::Point2d> shape;  ///< 以中心为原点
  double height = 0;
  cv::Vec3b color;                 ///< 顶面的颜色 (BGR), 侧面暗一些
  double base = 0;                 ///< 底面在多高 (托盘外面的桌子比托盘底面低)
  /// 再切掉的部分: 每个 (nx, ny, nz, d) 是一个半空间 n . x <= d (x 从底面中心算), 斜面用。侧躺的三角块 = 长方体切两刀
  std::vector<cv::Vec4d> cuts;

  /// 摆到桌上: 绕中心转 angle 度, 中心放到 at
  Prism placed(cv::Point2d at, double angle_deg) const {
    Prism p = *this;
    const double a = angle_deg * CV_PI / 180, c = std::cos(a), s = std::sin(a);
    for (auto& v : p.shape) v = at + cv::Point2d(c * v.x - s * v.y, s * v.x + c * v.y);
    for (auto& k : p.cuts) {
      const double nx = c * k[0] - s * k[1], ny = s * k[0] + c * k[1];
      k = {nx, ny, k[2], k[3] + nx * at.x + ny * at.y};
    }
    return p;
  }
  cv::Point2d center() const {
    cv::Point2d sum(0, 0);
    for (const auto& v : shape) sum += v;
    return sum / static_cast<double>(shape.size());
  }
};

Prism polygon(const std::string& label, int sides, double radius, double height, cv::Vec3b color) {
  Prism p{label, {}, height, color, 0, {}};
  for (int i = 0; i < sides; ++i) {
    const double a = 2 * CV_PI * i / sides;
    p.shape.emplace_back(radius * std::cos(a), radius * std::sin(a));
  }
  return p;
}

Prism box(const std::string& label, double length, double width, double height, cv::Vec3b color) {
  return {label,  {{-length / 2, -width / 2}, {length / 2, -width / 2}, {length / 2, width / 2}, {-length / 2, width / 2}},
          height, color, 0,      {}};
}

/// 侧躺的三角块 (三棱柱): 长 length (顺着棱, 沿 x), 底宽 width, 高 height, 棱在正中间的最上面
Prism wedge(const std::string& label, double length, double width, double height, cv::Vec3b color) {
  Prism p = box(label, length, width, height, color);
  for (const double side : {1.0, -1.0}) {  // 两个斜面: 过底边 (y = ±width/2, z = 0) 和棱 (y = 0, z = height)
    const cv::Vec3d n = cv::normalize(cv::Vec3d(0, side * height, width / 2));
    p.cuts.emplace_back(n[0], n[1], n[2], n[1] * side * width / 2);
  }
  return p;
}

/// 斜着往下看桌面的相机。桌面坐标和 TablePlane 一样: 原点在相机正下方, y 水平离开相机, z 向上
class Camera {
 public:
  Camera(double height, double tilt_deg) : center_(0, 0, height) {
    const double t = tilt_deg * CV_PI / 180;
    x_ = {1, 0, 0};
    z_ = {0, std::cos(t), -std::sin(t)};  // 光轴
    y_ = z_.cross(x_);                    // 图像往下
    k_.width = 1280;
    k_.height = 720;
    k_.fx = 909.6;
    k_.fy = 909.6;
    k_.cx = 638.9;
    k_.cy = 378.5;
  }

  const Intrinsics& intrinsics() const { return k_; }

  cv::Vec3d to_camera(const cv::Vec3d& table) const {
    const cv::Vec3d q = table - center_;
    return {q.dot(x_), q.dot(y_), q.dot(z_)};
  }
  /// 像素 (u, v) 的视线方向 (桌面坐标系), 走 1 个单位相机 z 正好加 1 mm
  cv::Vec3d ray(double u, double v) const { return x_ * ((u - k_.cx) / k_.fx) + y_ * ((v - k_.cy) / k_.fy) + z_; }
  /// 像素 (u, v) 看到的桌面上那一点
  cv::Point2d floor_at(double u, double v) const {
    const cv::Vec3d d = ray(u, v);
    const cv::Vec3d p = center_ + d * (-center_[2] / d[2]);
    return {p[0], p[1]};
  }
  cv::Point2d pixel(const cv::Vec3d& table) const {
    const cv::Vec3d c = to_camera(table);
    return {k_.fx * c[0] / c[2] + k_.cx, k_.fy * c[1] / c[2] + k_.cy};
  }
  const cv::Vec3d& center() const { return center_; }
  cv::Vec3d to_table(const cv::Vec3d& camera) const { return center_ + x_ * camera[0] + y_ * camera[1] + z_ * camera[2]; }

 private:
  cv::Vec3d center_, x_, y_, z_;
  Intrinsics k_;
};

const cv::Vec3b kTrayColor(120, 112, 32);  ///< 青色托盘
const cv::Vec3b kTableColor(70, 80, 95);   ///< 托盘外面的桌子

/// 光线: 亮度从画面左边到右边线性变化, 颜色 = B, G, R 各乘多少。都是线性的光强
struct Light {
  double left = 1, right = 1;
  cv::Vec3d tint{1, 1, 1};
};

/// 积木以外的场景
struct Stage {
  /// 托盘有墙: 托盘底面 (z = 0) 只有墙里面那么大, 墙外面是低 8 mm 的灰色桌子。没有墙时整个地面都是托盘
  bool walls = false;
  Light light;
};

constexpr double kTrayX = 90, kTrayNear = 62, kTrayFar = 225;  ///< 托盘里面的范围 (桌面坐标, mm)
constexpr double kWall = 5, kWallHeight = 25, kTrayThickness = 8;

/// 托盘: 一块 8 mm 厚的板 + 四面墙, 都是托盘色
std::vector<Prism> tray_parts() {
  auto slab = [](double x0, double y0, double x1, double y1, double base, double height) {
    return Prism{"tray", {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}, height, kTrayColor, base, {}};
  };
  const double x = kTrayX + kWall, n = kTrayNear - kWall, f = kTrayFar + kWall;
  return {slab(-x, n, x, f, -kTrayThickness, kTrayThickness),
          slab(-x, n, -kTrayX, f, 0, kWallHeight), slab(kTrayX, n, x, f, 0, kWallHeight),
          slab(-x, n, x, kTrayNear, 0, kWallHeight), slab(-x, kTrayFar, x, f, 0, kWallHeight)};
}

/// 线性光强 <-> sRGB (0~255)
double to_linear(double c) {
  c /= 255;
  return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
}
double to_srgb(double l) {
  const double c = l <= 0.0031308 ? 12.92 * l : 1.055 * std::pow(l, 1 / 2.4) - 0.055;
  return 255 * c;
}

/// 光线追踪: 视线和每块柱体求交 (柱体 = 一堆半空间的交集, Cyrus-Beck 裁剪), 取最近的
Frame render(const Camera& cam, const std::vector<Prism>& blocks, unsigned seed = 1, const Stage& stage = {}) {
  const Intrinsics& k = cam.intrinsics();
  cv::Mat color(k.height, k.width, CV_8UC3), depth(k.height, k.width, CV_32F);
  const cv::Vec3d o = cam.center();
  std::vector<Prism> prisms = blocks;
  if (stage.walls) {
    const auto tray = tray_parts();
    prisms.insert(prisms.end(), tray.begin(), tray.end());
  }
  const double ground = stage.walls ? -kTrayThickness : 0;
  const cv::Vec3b ground_color = stage.walls ? kTableColor : kTrayColor;

  for (int v = 0; v < k.height; ++v) {
    for (int u = 0; u < k.width; ++u) {
      const cv::Vec3d d = cam.ray(u, v);
      double nearest = (ground - o[2]) / d[2];
      cv::Vec3d bgr(ground_color[0], ground_color[1], ground_color[2]);
      for (const auto& p : prisms) {
        // 顶面 z <= h, 每条边 n . (x - a) <= 0 (n 朝外)。进入取最大, 离开取最小
        double enter = 0, leave = nearest;
        double shade = 1;  // 从哪个面进去的: 顶面原色, 侧面按朝向变暗
        auto clip = [&](const cv::Vec3d& n, double offset, double face_shade) {
          const double num = offset - n.dot(o), den = n.dot(d);
          if (std::abs(den) < 1e-12) return num >= 0;
          const double s = num / den;
          if (den < 0 && s > enter) {
            enter = s;
            shade = face_shade;
          }
          if (den > 0) leave = std::min(leave, s);
          return true;
        };
        bool inside = clip({0, 0, 1}, p.base + p.height, 1.0) && clip({0, 0, -1}, -p.base, 1.0);
        for (std::size_t i = 0; inside && i < p.shape.size(); ++i) {
          const cv::Point2d a = p.shape[i], b = p.shape[(i + 1) % p.shape.size()];
          const cv::Vec3d n = cv::normalize(cv::Vec3d(b.y - a.y, a.x - b.x, 0));
          inside = clip(n, n[0] * a.x + n[1] * a.y, 0.62 + 0.18 * n[0]);  // 光从右边来
        }
        for (std::size_t i = 0; inside && i < p.cuts.size(); ++i) {  // 斜面: 朝上的亮一些
          const cv::Vec3d n(p.cuts[i][0], p.cuts[i][1], p.cuts[i][2]);
          inside = clip(n, p.cuts[i][3] + n[2] * p.base, 0.62 + 0.18 * n[0] + 0.3 * n[2]);
        }
        if (inside && enter > 0 && enter < leave && enter < nearest) {
          nearest = enter;
          bgr = cv::Vec3d(p.color[0], p.color[1], p.color[2]) * shade;
        }
      }
      // 光: 线性光强乘上这里的亮度和光的颜色
      const double bright = stage.light.left + (stage.light.right - stage.light.left) * u / (k.width - 1);
      for (int c = 0; c < 3; ++c) bgr[c] = to_srgb(to_linear(bgr[c]) * bright * stage.light.tint[c]);
      color.at<cv::Vec3b>(v, u) = cv::Vec3b(cv::saturate_cast<uchar>(bgr[0]), cv::saturate_cast<uchar>(bgr[1]),
                                            cv::saturate_cast<uchar>(bgr[2]));
      depth.at<float>(v, u) = static_cast<float>(nearest);  // ray 的 z 分量是 1, 所以走过的长度就是深度
    }
  }

  // 噪声: 彩色 2 级, 深度 0.6 mm; 深度台阶 (> 5 mm) 两边 2 个像素测不到
  std::mt19937 rng(seed);
  cv::Mat noise(color.size(), CV_32FC3);
  cv::randn(noise, 0, 2);
  cv::Mat color_f;
  color.convertTo(color_f, CV_32FC3);
  cv::Mat(color_f + noise).convertTo(color, CV_8UC3);

  cv::Mat dmax, dmin, holes;
  cv::dilate(depth, dmax, cv::Mat::ones(5, 5, CV_8U));
  cv::erode(depth, dmin, cv::Mat::ones(5, 5, CV_8U));
  holes = dmax - dmin > 5;
  std::normal_distribution<float> jitter(0, 0.6f);
  cv::Mat depth16(depth.size(), CV_16U);
  for (int v = 0; v < depth.rows; ++v) {
    for (int u = 0; u < depth.cols; ++u) {
      const float z = depth.at<float>(v, u) + jitter(rng);
      depth16.at<std::uint16_t>(v, u) = holes.at<std::uint8_t>(v, u) ? 0 : cv::saturate_cast<std::uint16_t>(z);
    }
  }

  Frame f;
  f.image = color;
  f.depth = depth16;
  f.intrinsics = k;
  return f;
}

// ---------------------------------------------------------------------------------------------
// 积木和它们真实的样子

const Camera kCamera(138, 51);

const std::vector<Prism> kKinds = {
    box("red_cube", 22, 22, 22, {40, 45, 200}),
    box("red_bar", 34, 22, 22, {40, 45, 200}),
    polygon("yellow_cylinder", 32, 10, 16, {40, 200, 220}),
    polygon("green_hexagon", 6, 11.5, 20, {60, 170, 60}),
    polygon("white_triangle", 3, 15, 15, {215, 215, 215}),
};

std::vector<std::string> labels() {
  std::vector<std::string> out;
  for (const auto& p : kKinds) out.push_back(p.label);
  return out;
}

const Prism& kind(const std::string& label) {
  for (const auto& p : kKinds) {
    if (p.label == label) return p;
  }
  throw std::invalid_argument(label);
}

/// 真实的长、宽 (最小外接矩形)
cv::Size2f true_size(const Prism& p) {
  std::vector<cv::Point2f> pts(p.shape.begin(), p.shape.end());
  const cv::RotatedRect r = cv::minAreaRect(pts);
  return {std::max(r.size.width, r.size.height), std::min(r.size.width, r.size.height)};
}

/// 摆在像素 (u, v) 看到的那块桌面上
Prism at_pixel(const std::string& label, double u, double v, double angle_deg) {
  return kind(label).placed(kCamera.floor_at(u, v), angle_deg);
}

/// 积木顶面中心在相机坐标系里的位置 (检测结果的 top 应该就是它)
cv::Point3d true_top(const Prism& p) {
  const cv::Point2d c = p.center();
  const cv::Vec3d q = kCamera.to_camera({c.x, c.y, p.height});
  return {q[0], q[1], q[2]};
}

const Block* find(const std::vector<Block>& blocks, const Prism& p, double within_mm) {
  const Block* best = nullptr;
  double best_d = within_mm;
  for (const auto& b : blocks) {
    const double d = cv::norm(cv::Point3d(b.top) - true_top(p));
    if (d < best_d) {
      best_d = d;
      best = &b;
    }
  }
  return best;
}

// ---------------------------------------------------------------------------------------------

void test_table() {
  std::printf("桌面拟合\n");
  // 桌面上的点 (有噪声) + 30% 的积木上的点
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> ux(-80, 80), uy(50, 220), uh(5, 25);
  std::normal_distribution<double> noise(0, 0.8);
  std::vector<cv::Point3f> pts;
  for (int i = 0; i < 6000; ++i) {
    const double h = i % 10 < 3 ? uh(rng) : noise(rng);
    const cv::Vec3d c = kCamera.to_camera({ux(rng), uy(rng), h});
    pts.emplace_back(cv::Point3f(static_cast<float>(c[0]), static_cast<float>(c[1]), static_cast<float>(c[2])));
  }
  const TablePlane t = TablePlane::fit(pts);
  expect(t.valid(), "30% 的点不在桌面上也找得到桌面");
  expect(std::abs(t.camera_height() - 138) < 0.3, "相机高度 " + fmt(t.camera_height(), 2) + " mm (真值 138)");
  expect(std::abs(t.tilt_deg() - 51) < 0.2, "往下倾斜 " + fmt(t.tilt_deg(), 2) + " 度 (真值 51)");

  // 桌面坐标系: 和相机的真实摆放一致 (原点在相机正下方, y 离开相机), 来回换算不变, 单应矩阵和投影一致
  const cv::Point3d p(12, 140, 20);
  const cv::Point3d back = t.to_table(t.to_camera(p));
  expect(cv::norm(back - p) < 1e-9, "桌面坐标 -> 相机坐标 -> 桌面坐标, 回到原处");
  const cv::Vec3d truth = kCamera.to_camera({p.x, p.y, p.z});
  expect(cv::norm(cv::Vec3d(t.to_camera(p)) - truth) < 0.5,
         "桌面坐标系和真实的一样 (差 " + fmt(cv::norm(cv::Vec3d(t.to_camera(p)) - truth), 2) + " mm)");
  const cv::Vec3d h = t.homography(kCamera.intrinsics().camera_matrix(), p.z) * cv::Vec3d(p.x, p.y, 1);
  const cv::Point2d by_h(h[0] / h[2], h[1] / h[2]);
  const cv::Point3d c = t.to_camera(p);
  const auto& k = kCamera.intrinsics();
  const cv::Point2d by_k(k.fx * c.x / c.z + k.cx, k.fy * c.y / c.z + k.cy);
  expect(cv::norm(by_h - by_k) < 1e-6, "高度 z 的单应矩阵和直接投影一致");

  expect(!TablePlane::fit(std::vector<cv::Point3f>(10, cv::Point3f(0, 0, 100))).valid(), "点太少: 找不到桌面");
}

/// 一块一块示教, 返回示教出的样子
std::vector<Prototype> test_teach() {
  std::printf("示教 (托盘里只放一块)\n");
  BlockDetector teacher(labels(), {});
  std::vector<Prototype> prototypes;
  for (std::size_t id = 0; id < kKinds.size(); ++id) {
    const Prism p = at_pixel(kKinds[id].label, 640, 420, 17);
    const auto blocks = teacher.detect(render(kCamera, {p}, 10 + static_cast<unsigned>(id)));
    if (blocks.size() != 1) {
      expect(false, p.label + ": 应该看到 1 块, 看到 " + std::to_string(blocks.size()) + " 块");
      continue;
    }
    const Features& f = blocks[0].features;
    const cv::Size2f size = true_size(p);
    // 尖角在图里会被磨圆 (半径 1 mm 左右), 三角形 60 度的角磨掉得最多, 边长会短 2~4 mm。示教时一样被磨, 不影响识别
    const float slack = p.label == "white_triangle" ? 4.0f : 1.5f;
    const bool ok_size = std::abs(f.length - size.width) < slack && std::abs(f.width - size.height) < slack;
    const bool ok_height = std::abs(f.height - p.height) < 1.5;
    expect(ok_size && ok_height && blocks[0].fully_visible(),
           p.label + ": " + fmt(f.length) + " x " + fmt(f.width) + " (真值 " + fmt(size.width) + " x " +
               fmt(size.height) + "), 高 " + fmt(f.height) + " (真值 " + fmt(p.height) + "), 填充 " + fmt(f.fill, 2) +
               ", " + std::to_string(f.corners) + " 角, " + fmt(teacher.debug().ms, 0) + " ms");
    prototypes.push_back({static_cast<int>(id), p.label, f});
  }
  return prototypes;
}

void test_shapes(const std::vector<Prototype>& prototypes) {
  std::printf("形状特征\n");
  auto corners_of = [&](const std::string& label) {
    for (const auto& p : prototypes) {
      if (p.label == label) return p.features.corners;
    }
    return -1;
  };
  auto fill_of = [&](const std::string& label) {
    for (const auto& p : prototypes) {
      if (p.label == label) return p.features.fill;
    }
    return -1.0f;
  };
  expect(corners_of("red_cube") == 4 && corners_of("red_bar") == 4, "方块和长条 4 个角");
  expect(corners_of("green_hexagon") == 6, "六棱柱 6 个角");
  expect(corners_of("white_triangle") == 3, "三棱柱 3 个角");
  expect(corners_of("yellow_cylinder") >= 7, "圆柱 7 个角以上");
  expect(std::abs(fill_of("red_cube") - 1) < 0.06, "方块填充率接近 1");
  expect(std::abs(fill_of("yellow_cylinder") - 0.785f) < 0.06, "圆柱填充率接近 π/4");
  expect(std::abs(fill_of("green_hexagon") - 0.75f) < 0.06, "六棱柱填充率接近 3/4");
  expect(std::abs(fill_of("white_triangle") - 0.5f) < 0.12, "三角形填充率接近 1/2 (尖角磨圆了, 偏大一点)");
}

void test_scene(const std::vector<Prototype>& prototypes) {
  std::printf("一盘积木 (换了位置和角度)\n");
  BlockDetector det(labels(), prototypes);
  const std::vector<Prism> scene = {
      at_pixel("red_bar", 250, 260, 35),         at_pixel("yellow_cylinder", 640, 240, 0),
      at_pixel("green_hexagon", 1030, 270, 10),  at_pixel("red_cube", 420, 590, -25),
      at_pixel("white_triangle", 880, 600, 50),
  };
  const auto blocks = det.detect(render(kCamera, scene, 3));
  expect(blocks.size() == scene.size(),
         "看到 " + std::to_string(blocks.size()) + " 块 (摆了 " + std::to_string(scene.size()) + " 块), " +
             fmt(det.debug().ms, 0) + " ms");
  for (const auto& p : scene) {
    const Block* b = find(blocks, p, 5);
    if (!b) {
      expect(false, p.label + ": 没找到");
      continue;
    }
    const double err = cv::norm(cv::Point3d(b->top) - true_top(p));
    expect(b->label == p.label && b->fully_visible() && err < 1.5,
           p.label + ": 认成 " + (b->label.empty() ? "?" : b->label) + " (" + fmt(b->score * 100, 0) +
               "%), 顶面中心差 " + fmt(err, 2) + " mm");
  }
}

void test_occlusion(const std::vector<Prototype>& prototypes) {
  std::printf("遮挡 (圆柱紧挨着挡在长条前面)\n");
  BlockDetector det(labels(), prototypes);
  // 长条横着放, 圆柱放在它前面 (离相机近) 1 mm 的地方: 长条底边的中间一段被圆柱挡住了
  const Prism bar = at_pixel("red_bar", 640, 300, 0);
  const Prism cylinder = kind("yellow_cylinder").placed(bar.center() - cv::Point2d(0, 11 + 1 + 10), 0);
  const auto blocks = det.detect(render(kCamera, {bar, cylinder}, 4));

  const Block* c = find(blocks, cylinder, 5);
  expect(c && c->label == "yellow_cylinder" && c->fully_visible(),
         std::string("前面的圆柱: ") + (c ? (c->label.empty() ? "?" : c->label) : "没找到") +
             (c && !c->fully_visible() ? " (标成了看不全)" : ""));
  const Block* b = find(blocks, bar, 8);
  expect(!b || !b->fully_visible(),
         std::string("后面的长条: ") + (b ? (b->occluded ? "标成被挡住" : "没标被挡住") : "这一帧不报"));
  bool merged = false;
  for (const auto& x : blocks) merged |= x.features.length > 40;
  expect(!merged, "两块没有被当成一块");
}

void test_hidden_front(const std::vector<Prototype>& prototypes) {
  std::printf("只看得见顶面 (六棱柱紧挨在长条后面, 侧面和底边全被挡住)\n");
  BlockDetector det(labels(), prototypes);
  const Prism bar = at_pixel("red_bar", 640, 360, 0);
  const Prism hexagon = kind("green_hexagon").placed(bar.center() + cv::Point2d(0, 11 + 1 + 10), 0);
  const auto blocks = det.detect(render(kCamera, {bar, hexagon}, 8));

  const Block* b = find(blocks, bar, 5);
  expect(b && b->label == "red_bar" && b->fully_visible(),
         std::string("前面的长条: ") + (b ? (b->label.empty() ? "?" : b->label) : "没找到"));
  const Block* h = find(blocks, hexagon, 3);
  expect(h && h->label == "green_hexagon" && h->occluded,
         std::string("后面的六棱柱: ") + (h ? (h->label.empty() ? "?" : h->label) : "没找到") +
             (h ? (h->occluded ? ", 标成被挡住" : ", 没标被挡住") : "") +
             (h ? ", 顶面中心差 " + fmt(cv::norm(cv::Point3d(h->top) - true_top(hexagon)), 2) + " mm" : ""));
}

void test_gap_in_front(const std::vector<Prototype>& prototypes) {
  std::printf("前面那块离开一段 (中间露出底面): 后面那块不算被挡住\n");
  BlockDetector det(labels(), prototypes);
  // 实拍 s5 那样: 方块后面隔一条看得见的底面横着一根长条。之前把画面里所有积木都当成 "可能挡住它的东西",
  // 长条投到桌面高度后补到方块下面, 方块被标成被挡住, 一直等着不抓
  const Prism cube = at_pixel("red_cube", 640, 300, 0);
  const Prism bar = kind("red_bar").placed(cube.center() - cv::Point2d(0, 10 + 25 + 11), 0);
  const auto blocks = det.detect(render(kCamera, {cube, bar}, 5));
  for (const auto& [p, name] : {std::pair{cube, "后面的方块"}, std::pair{bar, "前面的长条"}}) {
    const Block* b = find(blocks, p, 3);
    expect(b && b->label == p.label && b->fully_visible(),
           std::string(name) + ": " + (b ? (b->label.empty() ? "?" : b->label) : "没找到") +
               (b && b->occluded ? ", 标成被挡住" : "") + (b && b->partial ? ", 标成出画面" : ""));
  }
}

void test_tray(const std::vector<Prototype>& prototypes) {
  std::printf("托盘范围 (有墙的托盘, 外面的桌子上也放了积木)\n");
  BlockDetector det(labels(), prototypes);
  const std::vector<Prism> inside = {at_pixel("red_cube", 450, 330, 20), at_pixel("green_hexagon", 800, 450, 0)};
  // 托盘右边的墙外面, 摆在低 8 mm 的桌子上
  Prism outside = kind("yellow_cylinder").placed({kTrayX + kWall + 20, 150}, 0);
  outside.base = -kTrayThickness;
  std::vector<Prism> all = inside;
  all.push_back(outside);
  const auto blocks = det.detect(render(kCamera, all, 9, {true, {}}));

  for (const auto& p : inside) {
    const Block* b = find(blocks, p, 3);
    expect(b && b->label == p.label, "托盘里的 " + p.label + ": " + (b ? (b->label.empty() ? "?" : b->label) : "没找到"));
  }
  const cv::Vec3d c = kCamera.to_camera({outside.center().x, outside.center().y, outside.base + outside.height});
  const cv::Point2d px(kCamera.intrinsics().fx * c[0] / c[2] + kCamera.intrinsics().cx, 0);
  expect(px.x > 0 && px.x < kCamera.intrinsics().width, "托盘外面的圆柱在画面里 (u = " + fmt(px.x, 0) + ")");
  expect(blocks.size() == inside.size(), "只报托盘里的 " + std::to_string(inside.size()) + " 块 (报了 " +
                                             std::to_string(blocks.size()) + " 块), 墙和外面的都不算");
}

void test_light(const std::vector<Prototype>& prototypes) {
  // 示教时光照均匀; 现在一边亮一边暗 (左边只有右边的 40%), 整体也暗了 (曝光变了)。
  // 机器密封、灯条固定以后不会差这么多, 这里故意放大
  std::printf("光线变了 (左边只有右边的 40%% 亮, 整体比示教时暗)\n");
  const std::vector<Prism> scene = {
      at_pixel("red_bar", 250, 300, 35),        at_pixel("yellow_cylinder", 640, 240, 0),
      at_pixel("green_hexagon", 1030, 270, 10), at_pixel("red_cube", 400, 560, -25),
      at_pixel("white_triangle", 880, 600, 50),
  };
  // 认对几块, 最不像的一块有多像
  auto run = [&](const Light& light, unsigned seed) {
    BlockDetector det(labels(), prototypes);
    const auto blocks = det.detect(render(kCamera, scene, seed, {false, light}));
    int right = 0;
    double worst = 1;
    std::string text;
    for (const auto& p : scene) {
      const Block* b = find(blocks, p, 5);
      const bool ok = b && b->label == p.label;
      right += ok;
      worst = std::min(worst, ok ? static_cast<double>(b->score) : 0.0);
      text += " " + (ok ? fmt(b->score * 100, 0) + "%" : p.label + "->" + (b ? (b->label.empty() ? "?" : b->label) : "没找到"));
    }
    return std::tuple<int, double, std::string>(right, worst, text);
  };
  const auto [right, worst, text] = run({0.3, 0.75, {1, 1, 1}}, 11);
  expect(right == static_cast<int>(scene.size()) && worst > 0.85,
         "认对 " + std::to_string(right) + "/" + std::to_string(scene.size()) + ",  相似度" + text);
  // 色温也变了 (白平衡没固定): 色温不换算 (青色托盘估不准), 只要求还认得对。所以认颜色前要固定白平衡
  const auto [right2, worst2, text2] = run({0.3, 0.75, {0.85, 1.0, 1.15}}, 12);
  expect(right2 == static_cast<int>(scene.size()), "光还偏暖一点 (白平衡没固定): 认对 " + std::to_string(right2) + "/" +
                                                        std::to_string(scene.size()) + ",  相似度" + text2);
}

/// 自动分类: 不示教, 同形状、同颜色的归成一类; 下一帧 (拿走一块、挪了位置、曝光变了) 类别编号不变
void test_auto() {
  std::printf("自动分类 (不示教)\n");
  BlockDetectorOptions options;
  options.learn = true;
  BlockDetector det({}, {}, options);
  const std::vector<Prism> first = {
      at_pixel("red_cube", 250, 270, 10),        at_pixel("red_cube", 640, 250, 40),
      at_pixel("yellow_cylinder", 1030, 260, 0), at_pixel("yellow_cylinder", 420, 580, 0),
      at_pixel("red_bar", 880, 590, 60),         at_pixel("green_hexagon", 640, 420, 15),
  };
  const auto blocks = det.detect(render(kCamera, first, 21, {false, {0.6, 1.0, {1, 1, 1}}}));
  std::vector<int> ids;
  std::string text;
  for (const auto& p : first) {
    const Block* b = find(blocks, p, 5);
    ids.push_back(b ? b->class_id : -2);
    text += " " + p.label + "->" + (b ? (b->label.empty() ? "?" : b->label) : "没找到");
  }
  expect(det.classes().size() == 4, "6 块分成 " + std::to_string(det.classes().size()) + " 类 (应该 4 类):" + text);
  expect(ids[0] >= 0 && ids[0] == ids[1], "两块红方块同一类");
  expect(ids[2] >= 0 && ids[2] == ids[3], "两块黄圆柱同一类");
  expect(ids[4] >= 0 && ids[4] != ids[0], "红长条和红方块颜色一样, 长短不同: 不是一类");
  expect(ids[5] >= 0 && ids[5] != ids[0] && ids[5] != ids[2] && ids[5] != ids[4], "绿六棱柱单独一类");

  // 下一帧: 抓走一块红方块, 别的挪了地方转了角度, 曝光也变了
  const std::vector<Prism> second = {
      at_pixel("red_cube", 420, 300, 70), at_pixel("yellow_cylinder", 900, 560, 0), at_pixel("red_bar", 250, 520, -30),
      at_pixel("green_hexagon", 1000, 300, 40),
  };
  const auto again = det.detect(render(kCamera, second, 22, {false, {0.5, 0.8, {1, 1, 1}}}));
  const std::vector<int> want = {ids[0], ids[2], ids[4], ids[5]};
  bool same = true;
  text.clear();
  for (std::size_t i = 0; i < second.size(); ++i) {
    const Block* b = find(again, second[i], 5);
    same &= b && b->class_id == want[i];
    text += " " + second[i].label + "->" + (b ? (b->label.empty() ? "?" : b->label) : "没找到");
  }
  expect(same && det.classes().size() == 4, "下一帧类别不变, 也没开新类:" + text);
  det.forget();
  expect(det.classes().empty() && det.learned().empty(), "forget() 之后忘掉学到的类别");
}

/// 积木的点 (相机坐标) -> 桌面坐标
cv::Point3d table_of(const cv::Point3f& camera) {
  const cv::Vec3d t = kCamera.to_table({camera.x, camera.y, camera.z});
  return {t[0], t[1], t[2]};
}

/// 侧躺的三角块: 看得出顶上是一条棱、棱朝哪边; 平顶的方块、长条、立着的三棱柱没有棱
void test_wedge() {
  std::printf("侧躺的三角块 (顶上一条棱)\n");
  BlockDetectorOptions options;
  options.learn = true;
  BlockDetector det({}, {}, options);
  const Prism shape = wedge("yellow_wedge", 21, 30, 16.5, {40, 215, 225});  // 实物: 底 30 x 21, 高 16.5
  const std::vector<std::pair<Prism, double>> wedges = {  // (三角块, 棱和桌面 x 轴的夹角)
      {shape.placed(kCamera.floor_at(330, 300), 0), 0},
      {shape.placed(kCamera.floor_at(700, 260), 50), 50},
      {shape.placed(kCamera.floor_at(1010, 420), 90), 90},
  };
  const std::vector<Prism> flat = {at_pixel("red_cube", 420, 580, 20), at_pixel("red_bar", 880, 600, -30),
                                   at_pixel("white_triangle", 640, 450, 10)};
  std::vector<Prism> all = flat;
  for (const auto& w : wedges) all.push_back(w.first);
  const auto blocks = det.detect(render(kCamera, all, 31));
  for (const auto& [w, angle] : wedges) {
    const cv::Point2d c = w.center();
    const Block* b = nullptr;
    for (const auto& x : blocks) {
      const cv::Point3d t = table_of(x.top);
      if (std::hypot(t.x - c.x, t.y - c.y) < 6) b = &x;
    }
    if (!b || b->ridge.size() != 2) {
      expect(false, "棱和 x 轴 " + fmt(angle, 0) + " 度的三角块: " + (b ? "没看出棱" : "没找到"));
      continue;
    }
    const cv::Point3d a = table_of(b->ridge[0]), z = table_of(b->ridge[1]);
    double seen = std::atan2(z.y - a.y, z.x - a.x) * 180 / CV_PI;
    double diff = std::fmod(std::abs(seen - angle), 180.0);
    diff = std::min(diff, 180 - diff);
    expect(diff < 12 && b->label.find("wedge") != std::string::npos,
           "棱和 x 轴 " + fmt(angle, 0) + " 度的三角块: 看出棱, 方向差 " + fmt(diff, 0) + " 度, 棱长 " +
               fmt(cv::norm(z - a), 0) + " mm, 叫 " + b->label);
  }
  for (const auto& p : flat) {
    const Block* b = find(blocks, p, 5);
    expect(b && b->ridge.empty() && b->label.find("wedge") == std::string::npos,
           p.label + ": " + (b ? (b->ridge.empty() ? "平顶, 没有棱" : "错看出一条棱") : "没找到"));
  }
}

/// 一样的积木挨在一起 (同颜色、同高度, 分块时连成一片): 要拆成两块
void test_touching() {
  std::printf("一样的方块挨在一起\n");
  BlockDetectorOptions options;
  options.learn = true;
  const Prism cube = kind("red_cube");
  struct Case {
    std::string name;
    cv::Point2d offset;  // 第二块相对第一块 (桌面坐标, y 离开相机)
    double angle;        // 第二块转多少度
  };
  const std::vector<Case> cases = {
      {"并排, 第二块转 30 度 (角顶着第一块的侧面)", {26.5, 4}, 30},
      {"一前一后, 后面那块转 20 度 (底边被前面的挡住)", {5, 25.5}, 20},
      {"斜对角, 转 45 度", {24, 18}, 45},
  };
  unsigned seed = 40;
  for (const auto& c : cases) {
    BlockDetector det({}, {}, options);
    const cv::Point2d at = kCamera.floor_at(640, 380);
    const Prism a = cube.placed(at, 0), b = cube.placed(at + c.offset, c.angle);
    if (std::getenv("DEBUG_TOUCHING")) log::set_level(log::Level::Debug);
    const auto blocks = det.detect(render(kCamera, {a, b}, ++seed));
    if (std::getenv("DEBUG_TOUCHING")) {
      log::set_level(log::Level::Info);
      // 看分块: 彩色图和分块 (每块一个颜色) 并排存下来
      const Frame f = render(kCamera, {a, b}, seed);
      cv::Mat colors(det.debug().regions.size(), CV_8UC3, cv::Scalar(0, 0, 0));
      for (int y = 0; y < colors.rows; ++y) {
        for (int x = 0; x < colors.cols; ++x) {
          const int l = det.debug().regions.at<int>(y, x);
          if (l) colors.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<uchar>(l * 67 % 255), static_cast<uchar>(l * 151 % 255), 200);
        }
      }
      cv::Mat small;
      cv::resize(f.image, small, colors.size());
      cv::Mat both;
      cv::hconcat(small, colors, both);
      cv::imwrite("/tmp/touching_" + std::to_string(seed) + ".png", both);
    }
    const Block* fa = find(blocks, a, 4);
    const Block* fb = find(blocks, b, 4);
    std::string sizes;
    for (const auto& x : blocks) sizes += " " + fmt(x.features.length, 0) + "x" + fmt(x.features.width, 0);
    expect(blocks.size() == 2 && fa && fb && fa != fb,
           c.name + ": 看到 " + std::to_string(blocks.size()) + " 块 (" + sizes + " )" +
               (fa && fb && fa != fb ? ", 位置都对" : ""));
  }
}

/// 托盘的墙报成障碍 (手指不能压上去); 积木旁边那一圈不报
void test_obstacles() {
  std::printf("障碍 (托盘的墙)\n");
  BlockDetectorOptions options;
  options.learn = true;
  BlockDetector det({}, {}, options);
  const Prism near_wall = kind("red_cube").placed({kTrayX - 11 - 6, 140}, 0);  // 离右边的墙 6 mm
  const Prism middle = kind("red_cube").placed({-20, 120}, 15);
  const auto blocks = det.detect(render(kCamera, {near_wall, middle}, 50, {true, {}}));
  int on_wall = 0, near_blocks = 0, low = 0;
  for (const auto& o : det.obstacles()) {
    const cv::Point3d t = table_of(o.point);
    if (o.height < 5) ++low;
    if (std::abs(t.x) > kTrayX - 2 || t.y < kTrayNear + 2 || t.y > kTrayFar - 2) ++on_wall;
    for (const auto& p : {near_wall, middle}) {
      const cv::Point2d c = p.center();
      if (std::abs(t.x - c.x) < 11 + 2.5 && std::abs(t.y - c.y) < 11 + 2.5 && std::hypot(t.x - c.x, t.y - c.y) < 15) ++near_blocks;
    }
  }
  const auto n = static_cast<int>(det.obstacles().size());
  expect(blocks.size() == 2, "两块方块都认出来 (" + std::to_string(blocks.size()) + " 块)");
  expect(n > 500 && on_wall > 0.9 * n, std::to_string(n) + " 个障碍点, " + std::to_string(on_wall) + " 个在墙上");
  expect(near_blocks == 0 && low == 0, "积木旁边 2.5 mm 以内的障碍点 " + std::to_string(near_blocks) + " 个, 比 5 mm 矮的 " +
                                           std::to_string(low) + " 个");
}

void test_unknown(const std::vector<Prototype>& prototypes) {
  std::printf("不认识的东西\n");
  BlockDetector det(labels(), prototypes);
  const Prism stick = box("purple_stick", 44, 10, 10, {150, 40, 130}).placed(kCamera.floor_at(640, 400), 20);
  const auto blocks = det.detect(render(kCamera, {stick}, 5));
  expect(blocks.size() == 1 && blocks[0].label.empty() && blocks[0].class_id == -1,
         "紫色细长条: " + (blocks.empty() ? std::string("没看到") : blocks[0].label.empty() ? "不认识" : blocks[0].label));
}

void test_config(const std::vector<Prototype>& prototypes) {
  std::printf("配置文件\n");
  std::string yaml = "%YAML:1.0\n---\ndetector:\n  backend: \"blocks\"\n  max_distance: 2.5\n  classes:\n";
  for (const auto& p : prototypes) yaml += "    " + to_yaml(p.label, p.features) + "\n";
  yaml += "    - { label: \"blue_cube\" }\n";  // 只写了名字, 还没示教
  cv::FileStorage fs(yaml, cv::FileStorage::READ | cv::FileStorage::MEMORY);
  const auto det = BlockDetector::from_yaml(fs["detector"]);
  expect(det->classes().size() == prototypes.size() + 1, "类别数对 (没示教的也算一类)");
  expect(det->prototypes().size() == prototypes.size(), "示教的样子都读进来了");
  bool same = det->prototypes().size() == prototypes.size();
  for (std::size_t i = 0; same && i < prototypes.size(); ++i) {
    const Features& a = prototypes[i].features;
    const Features& b = det->prototypes()[i].features;
    same = std::abs(a.length - b.length) < 0.06 && std::abs(a.height - b.height) < 0.06 && a.corners == b.corners &&
           std::abs(a.fill - b.fill) < 0.006 && cv::norm(a.lab - b.lab) < 0.1 && cv::norm(a.tray - b.tray) < 0.1;
  }
  expect(same, "写出去再读回来, 样子不变");
  expect(det->options().max_distance == 2.5f, "选项读进来了");
}

void test_bad_input() {
  std::printf("不合格的输入\n");
  BlockDetector det(labels(), {});
  Frame f = render(kCamera, {}, 6);
  Frame no_depth = f;
  no_depth.depth = cv::Mat();
  bool threw = false;
  try {
    det.detect(no_depth);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "没有深度图: 抛 invalid_argument");
  Frame blind = f;
  blind.depth = cv::Mat::zeros(f.depth.size(), CV_16U);
  expect(det.detect(blind).empty(), "深度全是 0 (找不到桌面): 什么都不报, 不抛异常");
  expect(det.detect(f).empty(), "空托盘: 什么都不报");
}

void test_white_tray_and_fusion() {
  std::printf("白托盘上的白/黑积木深度分割 + 多视角概率融合与深度先验\n");
  // 1. 构造白托盘 (底面在 z=8, 14 mm 白墙, 托盘外是低 7.5 mm 暗灰桌面) + 30 mm 白圆柱 + 30 mm 白三棱柱 + 36 mm 蓝六棱柱 + 30 mm 黑方块
  const cv::Vec3b kWhiteTray(195, 192, 185);
  const double floor_z = 8.0;
  auto white_slab = [&](double x0, double y0, double x1, double y1, double base, double height) {
    return Prism{"tray", {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}, height, kWhiteTray, base, {}};
  };
  const double x = kTrayX + kWall, n = kTrayNear - kWall, f = kTrayFar + kWall;
  const double wh = 14.0;
  std::vector<Prism> scene = {
      Prism{"table", {{-300, 0}, {300, 0}, {300, 400}, {-300, 400}}, 0.5, {55, 58, 62}, 0.1, {}},
      white_slab(-x, n, x, f, 0.5, floor_z - 0.5),
      white_slab(-x, n, -kTrayX, f, floor_z, wh),
      white_slab(kTrayX, n, x, f, floor_z, wh),
      white_slab(-x, n, x, kTrayNear, floor_z, wh),
      white_slab(-x, kTrayFar, x, f, floor_z, wh),
  };
  Prism wcyl = polygon("white_cylinder", 32, 18, 30, {202, 198, 192}).placed({-35, 125}, 0);
  Prism wtri = polygon("white_triangle", 3, 22, 30, {200, 197, 190}).placed({35, 130}, 15);
  Prism bhex = polygon("blue_hexagon", 6, 17, 36, {210, 150, 50}).placed({0, 175}, 10);
  Prism bkube = box("black_cube", 28, 28, 30, {26, 26, 28}).placed({-5, 92}, 5);
  wcyl.base = wtri.base = bhex.base = bkube.base = floor_z;
  scene.push_back(wcyl);
  scene.push_back(wtri);
  scene.push_back(bhex);
  scene.push_back(bkube);

  // 用自定义背景渲染 (不复用青色 tray_parts); 托盘底面在 floor_z, 所以真实顶面也要加 floor_z
  Frame frame = render(kCamera, scene, 77, {false, {}});
  BlockDetectorOptions opt;
  opt.learn = true;
  opt.wall_height = 14.0f;
  BlockDetector det({}, {}, opt);
  const auto blocks = det.detect(frame);
  std::string blist;
  for (const auto& b : blocks) {
    blist += " " + (b.label.empty() ? "?" : b.label) + "(h=" + fmt(b.features.height) + ",w=" + fmt(b.features.width) +
             ")";
  }
  auto find_lifted = [&](const Prism& p) -> const Block* {
    const cv::Point2d c = p.center();
    const cv::Vec3d q = kCamera.to_camera({c.x, c.y, p.base + p.height});
    const cv::Point3d truth(q[0], q[1], q[2]);
    for (const auto& b : blocks) {
      if (cv::norm(cv::Point3d(b.top) - truth) < 8.0) return &b;
    }
    return nullptr;
  };
  const Block* bcyl = find_lifted(wcyl);
  const Block* btri = find_lifted(wtri);
  const Block* bbh = find_lifted(bhex);
  const Block* bbk = find_lifted(bkube);
  expect(bcyl && btri && bbh && bbk, "白托盘上白圆柱/白三角/蓝六角/黑方块全部检出 (共 " +
                                         std::to_string(blocks.size()) + " 块:" + blist + ")");
  expect(blocks.size() == 4, "白托盘 14 mm 外墙没有误报为积木 (报 " + std::to_string(blocks.size()) + " 块:" + blist + ")");

  // 1b. 回归测试: 冷白光偏蓝下, 39 mm 蓝六棱柱与 30 mm 白三棱柱紧贴 14 mm 白后墙并排放置,
  //     不能经由后墙或未白平衡的偏蓝色调粘成一块, 且后墙不误报为积木
  {
    // 合成相机视角下 y = 166 为画面上沿可见的后墙位置, 蓝六角与白三角紧贴 14 mm 白后墙并排放置
    const double far_y = 166.0;
    std::vector<Prism> cool_scene = {
        Prism{"table", {{-300, 0}, {300, 0}, {300, 400}, {-300, 400}}, 0.5, {55, 58, 62}, 0.1, {}},
        white_slab(-x, n, x, far_y + kWall, 0.5, floor_z - 0.5),
        white_slab(-x, n, -kTrayX, far_y + kWall, floor_z, wh),
        white_slab(kTrayX, n, x, far_y + kWall, floor_z, wh),
        white_slab(-x, n, x, kTrayNear, floor_z, wh),
        white_slab(-x, far_y, x, far_y + kWall, floor_z, wh),
    };
    Prism bh = polygon("blue_hexagon", 6, 15.5, 39, {215, 145, 45}).placed({-22, far_y - 17}, 15);
    Prism wt = polygon("white_triangle", 3, 20, 30, {202, 198, 192}).placed({18, far_y - 19}, 0);
    bh.base = wt.base = floor_z;
    cool_scene.push_back(bh);
    cool_scene.push_back(wt);
    // 冷蓝光源 (BGR 蓝通道偏高 -> 白托盘和白积木 Lab 均显著偏 -b)
    const Frame cool_frame = render(kCamera, cool_scene, 88, {false, {0.6, 1.0, {1.18, 1.02, 0.86}}});
    BlockDetector cool_det({}, {}, opt);
    const auto cool_blocks = cool_det.detect(cool_frame);
    auto find_cool = [&](const Prism& p) -> const Block* {
      const cv::Point2d c = p.center();
      const cv::Vec3d q = kCamera.to_camera({c.x, c.y, p.base + p.height});
      const cv::Point3d truth(q[0], q[1], q[2]);
      for (const auto& b : cool_blocks) {
        if (cv::norm(cv::Point3d(b.top) - truth) < 8.0) return &b;
      }
      return nullptr;
    };
    const Block* cbh = find_cool(bh);
    const Block* cwt = find_cool(wt);
    std::string clist;
    for (const auto& b : cool_blocks) {
      clist += " " + (b.label.empty() ? "?" : b.label) + "(" + fmt(b.features.length, 0) + "x" +
               fmt(b.features.width, 0) + ",h=" + fmt(b.features.height, 0) + ")";
    }
    expect(cool_blocks.size() == 2 && cbh && cwt && cbh != cwt && cbh->features.length < 36.0f,
           "冷光靠墙蓝六角+白三角严格分离不粘连 (报 " + std::to_string(cool_blocks.size()) + " 块:" + clist + ")");
  }

  // 2. 多视角概率融合 + 深度长宽比先验 + 嵌入余弦距离
  const std::vector<std::string> lbs = {"bar", "cube", "cylinder", "hexagon", "triangle"};
  ShapePrediction d435;
  d435.class_id = 2;
  d435.shape = "cylinder";
  d435.confidence = 0.55f;
  d435.probs = {0.02f, 0.03f, 0.55f, 0.38f, 0.02f};
  d435.embed = {1.0f, 0.0f, 0.0f};
  ShapePrediction wrist;
  wrist.class_id = 3;
  wrist.shape = "hexagon";
  wrist.confidence = 0.94f;
  wrist.probs = {0.01f, 0.01f, 0.03f, 0.94f, 0.01f};
  wrist.embed = {0.8f, 0.6f, 0.0f};
  const ShapePrediction fused = ShapeClassifier::fuse(d435, 0.4f, wrist, 0.6f, lbs);
  expect(fused.valid() && fused.shape == "hexagon" && fused.confidence > 0.70f,
         "多视角融合纠偏 cylinder->hexagon (" + fused.shape + " " + fmt(fused.confidence * 100, 0) + "%)");

  ShapePrediction amb;
  amb.class_id = 1;
  amb.shape = "cube";
  amb.confidence = 0.52f;
  amb.probs = {0.46f, 0.52f, 0.01f, 0.01f, 0.00f};
  const ShapePrediction prior_bar = ShapeClassifier::apply_depth_prior(amb, 42.0f, 20.0f, 0.96f, false, lbs);
  expect(prior_bar.shape == "bar", "深度长宽比 2.1 纠偏 cube->bar (" + prior_bar.shape + ")");
  // 实心方顶 (fill=0.94, 41x31) 即使 2D 误判 triangle 88%, 深度硬先验也必须纠回 bar;
  // 顶棱 (ridge=true) 即使 2D 误判 bar 95%, 深度硬先验也必须纠回 wedge
  const std::vector<std::string> lbs13 = {"bar", "cube", "cylinder", "hexagon", "triangle", "wedge"};
  ShapePrediction bad_tri;
  bad_tri.class_id = 4;
  bad_tri.shape = "triangle";
  bad_tri.confidence = 0.88f;
  bad_tri.probs = {0.02f, 0.08f, 0.01f, 0.01f, 0.88f, 0.00f};
  const ShapePrediction fixed_bar = ShapeClassifier::apply_depth_prior(bad_tri, 41.4f, 31.4f, 0.94f, false, lbs13);
  expect(fixed_bar.shape == "bar", "深度满填充率 0.94+长宽比 1.32 纠偏 triangle(88%)->bar (" + fixed_bar.shape + ")");
  ShapePrediction bad_bar;
  bad_bar.class_id = 0;
  bad_bar.shape = "bar";
  bad_bar.confidence = 0.95f;
  bad_bar.probs = {0.95f, 0.01f, 0.00f, 0.00f, 0.01f, 0.03f};
  const ShapePrediction fixed_wedge = ShapeClassifier::apply_depth_prior(bad_bar, 32.0f, 18.2f, 0.80f, true, lbs13);
  expect(fixed_wedge.shape == "wedge", "深度顶棱 ridge 纠偏 bar(95%)->wedge (" + fixed_wedge.shape + ")");
  expect(ShapeClassifier::embed_distance({1.0f, 0.0f}, {0.0f, 1.0f}) > 0.99f, "正交视觉嵌入距离为 1.0");
}

void test_orange_tray_background() {
  std::printf("橙色托盘 + 空托盘深度背景差分 (救回红/橙积木 + 零墙/推子误报)\n");
  // 构造橙色托盘 (BGR: B=25, G=95, R=215 -> 强饱和橙色), 14 mm 橙色外墙, 加上方悬空 45 mm 橙色停靠推子
  const cv::Vec3b kOrangeTray(25, 95, 215);
  const double floor_z = 8.0, wh = 14.0;
  auto orange_slab = [&](double x0, double y0, double x1, double y1, double base, double height) {
    return Prism{"tray", {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}, height, kOrangeTray, base, {}};
  };
  const double x = kTrayX + kWall, n = kTrayNear - kWall, f = kTrayFar + kWall;
  std::vector<Prism> bg_scene = {
      Prism{"table", {{-300, 0}, {300, 0}, {300, 400}, {-300, 400}}, 0.5, {35, 38, 42}, 0.1, {}},
      orange_slab(-x, n, x, f, 0.5, floor_z - 0.5),
      orange_slab(-x, n, -kTrayX, f, floor_z, wh),
      orange_slab(kTrayX, n, x, f, floor_z, wh),
      orange_slab(-x, n, x, kTrayNear, floor_z, wh),
      orange_slab(-x, kTrayFar, x, f, floor_z, wh),
      // 悬空停靠推子 (底高 40 mm, 顶高 70 mm, 位于后墙上方)
      orange_slab(-18, 165, 18, 185, floor_z + 40.0, 30.0),
  };
  const Frame empty_frame = render(kCamera, bg_scene, 101, {false, {}});
  const std::filesystem::path bg_dir = "/tmp/test_detector_orange_bg";
  std::error_code ec;
  std::filesystem::create_directories(bg_dir, ec);
  cv::imwrite((bg_dir / "top.png").string(), empty_frame.image);
  cv::imwrite((bg_dir / "top_depth.png").string(), empty_frame.depth);

  BlockDetectorOptions opt;
  opt.learn = true;
  opt.wall_height = 14.0f;
  opt.background = bg_dir.string();
  BlockDetector det({}, {}, opt);

  // 1. 空橙托盘 (含 14 mm 橙墙和悬空橙推子, 不同噪声种子): 必须报 0 块
  const Frame empty_check = render(kCamera, bg_scene, 102, {false, {}});
  const auto empty_blocks = det.detect(empty_check);
  expect(empty_blocks.empty(), "空橙托盘 (含 14 mm 墙与悬空推子) 检出 0 块 (实际 " +
                                   std::to_string(empty_blocks.size()) + " 块)");

  // 2. 放上红五棱柱、橙方块、黑方块、白三角: 橙托盘上同色系的红/橙积木必须全部救回且无墙/推子误报!
  std::vector<Prism> full_scene = bg_scene;
  Prism rpent = polygon("red_pentagon", 5, 19, 30, {35, 58, 215}).placed({38, 115}, 12);
  Prism ocube = box("orange_cube", 26, 26, 30, {28, 105, 215}).placed({-42, 145}, 8);
  Prism bkube = box("black_cube", 34, 34, 38, {20, 20, 22}).placed({-35, 100}, 0);
  Prism wtri = polygon("white_triangle", 3, 21, 30, {205, 202, 196}).placed({5, 125}, 20);
  rpent.base = ocube.base = bkube.base = wtri.base = floor_z;
  full_scene.push_back(rpent);
  full_scene.push_back(ocube);
  full_scene.push_back(bkube);
  full_scene.push_back(wtri);

  const Frame full_frame = render(kCamera, full_scene, 103, {false, {}});
  const auto blocks = det.detect(full_frame);
  auto find_at = [&](const Prism& p) -> const Block* {
    const cv::Point2d c = p.center();
    const cv::Vec3d q = kCamera.to_camera({c.x, c.y, p.base + p.height});
    const cv::Point3d truth(q[0], q[1], q[2]);
    for (const auto& b : blocks) {
      if (cv::norm(cv::Point3d(b.top) - truth) < 10.0) return &b;
    }
    return nullptr;
  };
  std::string blist;
  for (const auto& b : blocks) {
    blist += " " + (b.label.empty() ? "?" : b.label) + "(h=" + fmt(b.features.height) + ")";
  }
  const Block* br = find_at(rpent);
  const Block* bo = find_at(ocube);
  const Block* bb = find_at(bkube);
  const Block* bw = find_at(wtri);
  expect(br && bo && bb && bw && blocks.size() == 4,
         "橙托盘背景差分检出全部 4 块 (红五角/橙方块/黑方块/白三角, 实际 " + std::to_string(blocks.size()) +
             " 块:" + blist + ")");
  std::filesystem::remove_all(bg_dir, ec);
}

}  // namespace

int main() {
  test_table();
  const auto prototypes = test_teach();
  test_shapes(prototypes);
  test_scene(prototypes);
  test_occlusion(prototypes);
  test_hidden_front(prototypes);
  test_gap_in_front(prototypes);
  test_tray(prototypes);
  test_light(prototypes);
  test_auto();
  test_wedge();
  test_touching();
  test_obstacles();
  test_unknown(prototypes);
  test_config(prototypes);
  test_bad_input();
  test_white_tray_and_fusion();
  test_orange_tray_background();
  std::printf("\n%s\n", g_failures == 0 ? "全部通过" : ("失败 " + std::to_string(g_failures) + " 项").c_str());
  return g_failures == 0 ? 0 : 1;
}
