// 深度对齐 (IDepthAligner) 的正确性测试: 用合成的深度图和已知的相机参数, 检查结果是否和理论值一致;
// 再用 D435if 的真实参数模拟一个 "桌面 + 积木" 场景, 检查 CPU 和 CUDA 两种实现结果一致, 并测速。
// 不需要相机。

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "vision/imgproc/converter.hpp"
#include "vision/imgproc/depth_align.hpp"

namespace {

int g_failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "通过" : "失败", what.c_str());
  if (!ok) ++g_failures;
}

vision::Intrinsics make_intrinsics(int w, int h, double f) {
  vision::Intrinsics in;
  in.width = w;
  in.height = h;
  in.fx = in.fy = f;
  in.cx = (w - 1) / 2.0;
  in.cy = (h - 1) / 2.0;
  return in;
}

/// 同一个相机的分辨率放大 k 倍后的内参 (像素中心在整数坐标上)
vision::Intrinsics scaled(const vision::Intrinsics& in, int k) {
  vision::Intrinsics out = in;
  out.width = in.width * k;
  out.height = in.height * k;
  out.fx = in.fx * k;
  out.fy = in.fy * k;
  out.cx = (in.cx + 0.5) * k - 0.5;
  out.cy = (in.cy + 0.5) * k - 0.5;
  return out;
}

struct Depth {
  std::vector<std::uint16_t> data;
  vision::RawDepth raw;
};

Depth make_depth(const vision::Intrinsics& in, std::uint16_t value, float units_m = 0.001f) {
  Depth d;
  d.data.assign(static_cast<std::size_t>(in.width) * in.height, value);
  d.raw.data = d.data.data();
  d.raw.width = in.width;
  d.raw.height = in.height;
  d.raw.units_m = units_m;
  d.raw.intrinsics = in;
  return d;
}

/// 合成数据上的理论值检查, 两种实现都要通过
void test_cases(vision::IDepthAligner& aligner) {
  const vision::Intrinsics depth_in = make_intrinsics(160, 120, 100.0);

  std::printf(" 1. 同一个相机、同样分辨率: 结果应该和原图完全一样\n");
  {
    Depth d = make_depth(depth_in, 1000);
    for (int v = 40; v < 80; ++v) {
      for (int u = 50; u < 90; ++u) d.data[v * 160 + u] = 600;  // 近处一个方块
    }
    vision::Frame f;
    aligner.align(d.raw, depth_in, f);
    const cv::Mat src(120, 160, CV_16UC1, d.data.data());
    expect(f.depth.size() == src.size() && f.depth.type() == CV_16UC1, "尺寸和类型");
    expect(cv::countNonZero(f.depth != src) == 0, "每个像素都相等");
  }

  std::printf(" 2. 彩色相机在深度相机右边 5 cm, 1 m 远的平面: 应该整体平移 fx*0.05/1 = 5 像素\n");
  {
    Depth d = make_depth(depth_in, 1000);
    d.raw.to_color.translation = {-0.05f, 0, 0};  // 点在彩色相机坐标系里的 x 比深度相机里小 5 cm
    vision::Frame f;
    aligner.align(d.raw, depth_in, f);
    expect(f.depth.at<std::uint16_t>(60, 100) == 1000, "中间有深度");
    expect(f.depth.at<std::uint16_t>(60, 154) == 1000 && f.depth.at<std::uint16_t>(60, 155) == 0,
           "右边缘空出 5 列 (第 155 列开始没有深度)");
    expect(f.depth.at<std::uint16_t>(60, 0) == 1000, "左边缘有深度");
  }

  std::printf(" 3. 彩色分辨率是深度的 3 倍: 平面上不能有空洞\n");
  {
    Depth d = make_depth(depth_in, 800);
    vision::Frame f;
    aligner.align(d.raw, scaled(depth_in, 3), f);
    expect(f.depth.cols == 480 && f.depth.rows == 360, "输出是彩色图的尺寸");
    expect(cv::countNonZero(f.depth) == static_cast<int>(f.depth.total()), "全部像素都有深度");
    expect(cv::countNonZero(f.depth != 800) == 0, "深度值不变");
  }

  std::printf(" 4. 深度单位 0.1 mm (raw = 10000): 输出应该是 1000 mm\n");
  {
    Depth d = make_depth(depth_in, 10000, 0.0001f);
    vision::Frame f;
    aligner.align(d.raw, depth_in, f);
    expect(f.depth.at<std::uint16_t>(60, 80) == 1000, "单位换算");
  }

  std::printf(" 5. 遮挡: 近处物体挡住后面的背景, 重叠处取近的\n");
  {
    Depth d = make_depth(depth_in, 2000);
    for (int v = 0; v < 120; ++v) {
      for (int u = 80; u < 100; ++u) d.data[v * 160 + u] = 500;
    }
    d.raw.to_color.translation = {0.02f, 0, 0};  // 近处平移 4 像素, 远处 1 像素, 会叠在一起
    vision::Frame f;
    aligner.align(d.raw, depth_in, f);
    // 近处物体 u=80..99 -> 84..103; 背景 u=100.. -> 101.. ; 101..103 两者重叠, 应该是 500
    expect(f.depth.at<std::uint16_t>(60, 102) == 500, "重叠处是近处物体");
    expect(f.depth.at<std::uint16_t>(60, 82) == 0, "物体左边露出一条背景看不到的空隙 (视差造成, 正常)");
  }
}

/// D435if 的真实参数 (848x480 深度 -> 1280x720 彩色), 场景: 倾斜的桌面 + 几个积木 + 噪声 + 空洞
Depth make_scene(vision::Intrinsics& color) {
  vision::Intrinsics din;
  din.width = 848;
  din.height = 480;
  din.fx = din.fy = 428.083;
  din.cx = 431.942;
  din.cy = 241.905;
  color.width = 1280;
  color.height = 720;
  color.fx = 909.563;
  color.fy = 909.585;
  color.cx = 638.912;
  color.cy = 378.499;

  Depth d = make_depth(din, 0);
  d.raw.to_color.translation = {0.0147353f, 0.000146945f, 0.000390682f};
  d.raw.to_color.rotation = {0.99999f, -0.0034f, 0.0021f, 0.0034f, 0.99999f, -0.0012f, -0.0021f, 0.0012f, 0.99999f};
  std::mt19937 rng(42);
  std::normal_distribution<float> noise(0, 2.0f);
  std::uniform_real_distribution<float> uni(0, 1);
  for (int v = 0; v < 480; ++v) {
    for (int u = 0; u < 848; ++u) {
      float z = 600 + 0.4f * (v - 240);  // 桌面, 往下越来越近 (毫米)
      if (u > 200 && u < 300 && v > 200 && v < 300) z -= 40;  // 积木
      if (u > 450 && u < 520 && v > 150 && v < 260) z -= 60;
      if (u > 600 && u < 700 && v > 300 && v < 360) z -= 25;
      z += noise(rng);
      if (uni(rng) < 0.03f) z = 0;  // 3% 随机空洞
      d.data[v * 848 + u] = static_cast<std::uint16_t>(std::max(0.0f, z));
    }
  }
  return d;
}

double time_ms(vision::IDepthAligner& aligner, const Depth& d, const vision::Intrinsics& color, int iters) {
  vision::Frame f;
  aligner.align(d.raw, color, f);  // 预热 (第一次要建射线表)
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    vision::Frame g;
    aligner.align(d.raw, color, g);
  }
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
}

}  // namespace

int main() {
  const bool has_cuda = vision::resolve_convert_device("auto") == "cuda";
  std::vector<std::string> devices = {"cpu"};
  if (has_cuda) devices.push_back("cuda");

  for (const auto& dev : devices) {
    auto aligner = vision::create_depth_aligner(dev);
    std::printf("[%s]\n", aligner->device());
    test_cases(*aligner);
  }
  if (!has_cuda) std::printf("[cuda] 没有可用的 CUDA, 跳过\n");

  std::printf("[真实参数场景] D435if 848x480 深度 -> 1280x720 彩色\n");
  vision::Intrinsics color;
  const Depth scene = make_scene(color);
  auto cpu = vision::create_depth_aligner("cpu");
  vision::Frame fc;
  cpu->align(scene.raw, color, fc);
  const double valid = 100.0 * cv::countNonZero(fc.depth) / static_cast<double>(fc.depth.total());
  char buf[200];
  std::snprintf(buf, sizeof(buf), "CPU 结果有 %.1f%% 的像素有深度", valid);
  expect(valid > 85, buf);
  std::printf("  CPU  每帧 %.2f ms\n", time_ms(*cpu, scene, color, 20));
  if (has_cuda) {
    auto gpu = vision::create_depth_aligner("cuda");
    vision::Frame fg;
    gpu->align(scene.raw, color, fg);
    const int diff = cv::countNonZero(fc.depth != fg.depth);
    const double ratio = 100.0 * diff / static_cast<double>(fc.depth.total());
    std::snprintf(buf, sizeof(buf), "CPU 和 CUDA 结果一致 (不同的像素 %d 个, %.4f%%)", diff, ratio);
    expect(ratio < 0.01, buf);
    std::printf("  CUDA 每帧 %.2f ms\n", time_ms(*gpu, scene, color, 200));
  }

  std::printf(g_failures ? "\n有 %d 项失败\n" : "\n全部通过\n", g_failures);
  return g_failures ? 1 : 0;
}
