// GPU 加速模块 (Stage 1/2 libvision_gpu_fit.so + Stage 3 TensorRT 零拷贝 ShapeClassifier) 单元测试。
// 不需要相机和下位机: 使用解析光线追踪合成的 3D 立体与合成图像检验数值精度、边界条件与吞吐性能。

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/detector/block_detector.hpp"
#include "vision/detector/shape_classifier.hpp"
#include "vision/gpu_fit/solid_fit.h"

namespace {

int g_failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? " OK " : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

constexpr double kPi = 3.14159265358979323846;

struct Plane {
  double nx, ny, nz, d;
};

// 生成真实凸多面体的世界平面 (已旋转 yaw、平移 (cx, cy), z_up in [0, H])
std::vector<Plane> make_box_planes(double L, double W, double H, double cx, double cy, double yaw) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  const double ln[6][4] = {
      {1, 0, 0, L / 2}, {-1, 0, 0, L / 2}, {0, 1, 0, W / 2}, {0, -1, 0, W / 2}, {0, 0, 1, H}, {0, 0, -1, 0},
  };
  std::vector<Plane> out;
  for (const auto& p : ln) {
    const double nwx = c * p[0] - s * p[1];
    const double nwy = s * p[0] + c * p[1];
    const double nwz = p[2];
    out.push_back({nwx, nwy, nwz, p[3] + cx * nwx + cy * nwy});
  }
  return out;
}

std::vector<Plane> make_stand_prism_planes(int n, double side, double H, double cx, double cy, double yaw) {
  const double r = side / (2.0 * std::sin(kPi / n));
  const double a0 = -0.5 * kPi - kPi / n;
  std::vector<std::pair<double, double>> poly(n);
  for (int i = 0; i < n; ++i) {
    const double a = a0 + 2.0 * kPi * i / n;
    poly[i] = {r * std::cos(a), r * std::sin(a)};
  }
  // 旋转 STAND 后的立柱: 截面在 xy 平面 (x = -poly_y, y = poly_x), z in [0, H]
  double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
  std::vector<std::pair<double, double>> xy(n);
  for (int i = 0; i < n; ++i) {
    xy[i] = {-poly[i].second, poly[i].first};
    xmin = std::min(xmin, xy[i].first);
    xmax = std::max(xmax, xy[i].first);
    ymin = std::min(ymin, xy[i].second);
    ymax = std::max(ymax, xy[i].second);
  }
  const double sx = -0.5 * (xmin + xmax), sy = -0.5 * (ymin + ymax);
  for (auto& q : xy) {
    q.first += sx;
    q.second += sy;
  }
  const double c = std::cos(yaw), s = std::sin(yaw);
  std::vector<Plane> out;
  out.push_back({0, 0, 1, H});
  out.push_back({0, 0, -1, 0});
  for (int i = 0; i < n; ++i) {
    const auto& p0 = xy[i];
    const auto& p1 = xy[(i + 1) % n];
    const double ex = p1.first - p0.first;
    const double ey = p1.second - p0.second;
    const double ln = std::hypot(ex, ey);
    double nx = ey / ln, ny = -ex / ln;
    if (p0.first * nx + p0.second * ny < 0) {
      nx = -nx;
      ny = -ny;
    }
    const double d0 = p0.first * nx + p0.second * ny;
    const double nwx = c * nx - s * ny;
    const double nwy = s * nx + c * ny;
    out.push_back({nwx, nwy, 0.0, d0 + cx * nwx + cy * nwy});
  }
  return out;
}

struct SynthEvidence {
  float O[3];
  std::vector<float> own_xyz;
  std::vector<float> bg_dir;
  std::vector<float> bg_z;
  std::vector<float> bg_len;
};

// 从倾斜相机位置 O 发射光线打向地面 (z=0) 与目标凸多面体, 生成合成 own/bg 光线证据
SynthEvidence raytrace_solid(const std::vector<Plane>& planes, double cx, double cy) {
  SynthEvidence ev{};
  ev.O[0] = static_cast<float>(cx - 120.0);
  ev.O[1] = static_cast<float>(cy - 80.0);
  ev.O[2] = 240.0f;

  for (int gy = -42; gy <= 42; gy += 2) {
    for (int gx = -42; gx <= 42; gx += 2) {
      // 目标点在 z=12 平面上均匀采样
      const double tx = cx + gx;
      const double ty = cy + gy;
      const double tz = 0.0;
      double dx = tx - ev.O[0];
      double dy = ty - ev.O[1];
      double dz = tz - ev.O[2];
      // 归一化使 z_ray = 1 对应沿光轴的单位距离
      const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
      const double scale = len / 240.0;
      dx /= scale;
      dy /= scale;
      dz /= scale;
      const double dlen = std::sqrt(dx * dx + dy * dy + dz * dz);
      const double t_floor = -ev.O[2] / dz;  // 击中地面 z = 0

      // 光线与凸多面体求交
      double tin = -1e30, tout = 1e30;
      bool blocked = false;
      for (const auto& pl : planes) {
        const double num = pl.d - (ev.O[0] * pl.nx + ev.O[1] * pl.ny + ev.O[2] * pl.nz);
        const double den = dx * pl.nx + dy * pl.ny + dz * pl.nz;
        if (std::abs(den) < 1e-12) {
          if (num < 0) blocked = true;
        } else {
          const double tt = num / den;
          if (den < 0) tin = std::max(tin, tt);
          else tout = std::min(tout, tt);
        }
      }
      if (!blocked && tin < tout && tin > 0 && tin < t_floor) {
        ev.own_xyz.push_back(static_cast<float>(ev.O[0] + dx * tin));
        ev.own_xyz.push_back(static_cast<float>(ev.O[1] + dy * tin));
        ev.own_xyz.push_back(static_cast<float>(ev.O[2] + dz * tin));
      } else {
        ev.bg_dir.push_back(static_cast<float>(dx));
        ev.bg_dir.push_back(static_cast<float>(dy));
        ev.bg_dir.push_back(static_cast<float>(dz));
        ev.bg_z.push_back(static_cast<float>(t_floor));
        ev.bg_len.push_back(static_cast<float>(dlen));
      }
    }
  }
  return ev;
}

void fill_all_starts(GpuBlockFitInput& inp, double cx, double cy, double L, double W, double H, double th) {
  int s = 0;
  int c = 0;
  auto add = [&](int kind, int pose, std::initializer_list<double> prms, double yaw) {
    inp.start_kind[s] = kind;
    inp.start_pose[s] = pose;
    inp.start_cand[s] = c;
    int pi = 0;
    for (double v : prms) inp.start_p0[s * 6 + pi++] = std::clamp(v, 11.0, 58.0) - 1.0;
    inp.start_p0[s * 6 + pi++] = cx;
    inp.start_p0[s * 6 + pi++] = cy;
    inp.start_p0[s * 6 + pi++] = yaw;
    ++s;
  };
  // 0: box
  add(GPU_KIND_BOX, 0, {L, W, H}, th);
  ++c;
  // 1: prism3
  for (int f = 0; f < 4; ++f) add(GPU_KIND_PRISM3, 0, {0.5 * (L + W / 0.866), H}, th + f * (2 * kPi / 3) * 0.25);
  ++c;
  add(GPU_KIND_PRISM3, 1, {H / 0.866, L}, th);
  add(GPU_KIND_PRISM3, 1, {H / 0.866, W}, th + kPi / 2);
  ++c;
  // 4: cylinder
  add(GPU_KIND_CYLINDER, 0, {0.5 * (L + W), H}, th);
  ++c;
  add(GPU_KIND_CYLINDER, 1, {H, L}, th);
  add(GPU_KIND_CYLINDER, 1, {H, W}, th + kPi / 2);
  ++c;

  inp.n_starts = s;
  inp.n_cands = c;
  inp.top_k = c;
}

void test_stage1_solid_fit() {
  std::printf("[Stage 1] 批处理 CUDA 3D 立体拟合 (合成光线追踪 3 块批处理)\n");

  // 边界/非法输入检查
  int32_t dummy_cnt = 0;
  GpuCandFitResult dummy_res{};
  expect(gpu_fit_blocks_batch(nullptr, 0, &dummy_res, &dummy_cnt) != 0, "空指针 / n_blocks=0 返回错误码");

  int32_t sz_in = 0, sz_out = 0, sz_g = 0;
  gpu_fit_struct_sizes(&sz_in, &sz_out, &sz_g);
  expect(sz_in == static_cast<int32_t>(sizeof(GpuBlockFitInput)) &&
             sz_out == static_cast<int32_t>(sizeof(GpuCandFitResult)) &&
             sz_g == static_cast<int32_t>(sizeof(GpuGauss3)),
         "ABI 结构体大小校验一致");

  // 合成 3 块: 长方体 (35x25x30), 立圆柱 (D=30, L=40), 立三棱柱 (边=28, 长=34)
  auto ev_box = raytrace_solid(make_box_planes(35.0, 25.0, 30.0, 50.0, 60.0, 0.35), 50.0, 60.0);
  auto ev_cyl = raytrace_solid(make_stand_prism_planes(24, 30.0 * std::sin(kPi / 24.0), 40.0, 40.0, 100.0, 0.2),
                               40.0, 100.0);
  auto ev_tri = raytrace_solid(make_stand_prism_planes(3, 28.0, 34.0, 70.0, 120.0, 0.5), 70.0, 120.0);

  std::vector<GpuBlockFitInput> inputs(3);
  std::memset(inputs.data(), 0, inputs.size() * sizeof(GpuBlockFitInput));
  auto setup = [](GpuBlockFitInput& inp, const SynthEvidence& ev, double cx, double cy, double L, double W, double H,
                  double th) {
    std::memcpy(inp.O, ev.O, sizeof(ev.O));
    inp.z_floor = 60.0f;
    inp.obs_cells = -1.0f;
    inp.side_w = 0.55f;
    inp.area_lim = 1.65f;
    inp.use_two_stage = 1;
    inp.c_own_xyz = ev.own_xyz.data();
    inp.c_bg_dir = ev.bg_dir.data();
    inp.c_bg_z = ev.bg_z.data();
    inp.c_bg_len = ev.bg_len.data();
    inp.n_c_own = static_cast<int32_t>(ev.own_xyz.size() / 3);
    inp.n_c_bg = static_cast<int32_t>(ev.bg_z.size());
    inp.f_own_xyz = ev.own_xyz.data();
    inp.f_bg_dir = ev.bg_dir.data();
    inp.f_bg_z = ev.bg_z.data();
    inp.f_bg_len = ev.bg_len.data();
    inp.n_f_own = static_cast<int32_t>(ev.own_xyz.size() / 3);
    inp.n_f_bg = static_cast<int32_t>(ev.bg_z.size());
    fill_all_starts(inp, cx, cy, L, W, H, th);
  };
  setup(inputs[0], ev_box, 51.0, 59.0, 33.0, 27.0, 31.0, 0.25);
  setup(inputs[1], ev_cyl, 39.0, 101.0, 31.0, 29.0, 39.0, 0.0);
  setup(inputs[2], ev_tri, 71.0, 119.0, 27.0, 25.0, 35.0, 0.4);

  std::vector<GpuCandFitResult> out_res(3 * GPU_FIT_MAX_CANDS);
  std::vector<int32_t> out_cnt(3, 0);
  const auto t0 = std::chrono::steady_clock::now();
  const int rc = gpu_fit_blocks_batch(inputs.data(), 3, out_res.data(), out_cnt.data());
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  expect(rc == 0, "gpu_fit_blocks_batch 返回 0 (" + std::to_string(ms) + " ms)");

  // 检查 3 块拟合结果
  const auto& r0 = out_res[0];
  std::vector<double> bdim = {r0.params[0], r0.params[1], r0.params[2]};
  std::sort(bdim.begin(), bdim.end(), std::greater<double>());
  char msg[256];
  std::snprintf(msg, sizeof(msg), "块0 长方体: kind=%d dims=[%.2f, %.2f, %.2f] cost=%.2f",
                r0.kind, bdim[0], bdim[1], bdim[2], r0.cost);
  expect(r0.kind == GPU_KIND_BOX && std::abs(bdim[0] - 35.0) < 0.8 && std::abs(bdim[1] - 30.0) < 0.8 &&
             std::abs(bdim[2] - 25.0) < 0.8,
         msg);

  const auto& r1 = out_res[GPU_FIT_MAX_CANDS];
  std::snprintf(msg, sizeof(msg), "块1 立圆柱: kind=%d pose=%d dims=[%.2f, %.2f] cost=%.2f",
                r1.kind, r1.pose, r1.params[0], r1.params[1], r1.cost);
  expect(r1.kind == GPU_KIND_CYLINDER && r1.pose == 0 && std::abs(r1.params[0] - 30.0) < 0.8 &&
             std::abs(r1.params[1] - 40.0) < 0.8,
         msg);

  const auto& r2 = out_res[2 * GPU_FIT_MAX_CANDS];
  std::snprintf(msg, sizeof(msg), "块2 立三棱柱: kind=%d pose=%d dims=[%.2f, %.2f] cost=%.2f",
                r2.kind, r2.pose, r2.params[0], r2.params[1], r2.cost);
  expect(r2.kind == GPU_KIND_PRISM3 && r2.pose == 0 && std::abs(r2.params[0] - 28.0) < 0.8 &&
             std::abs(r2.params[1] - 34.0) < 0.8,
         msg);
}

void test_stage2_scene_ops() {
  std::printf("[Stage 2] GPU 像素与几何算子 (BGR2Lab, shadow_free_fg, RampDropSession, split_convex_xy, union_dist)\n");

  // 1. BGR2Lab 精度验证
  cv::Mat bgr(128, 128, CV_8UC3);
  cv::randu(bgr, 0, 256);
  cv::Mat lab_cpu, lab_gpu(128, 128, CV_8UC3);
  cv::cvtColor(bgr, lab_cpu, cv::COLOR_BGR2Lab);
  expect(gpu_bgr_to_lab_u8(bgr.data, 128, 128, lab_gpu.data) == 0, "gpu_bgr_to_lab_u8 执行成功");
  cv::Mat diff;
  cv::absdiff(lab_cpu, lab_gpu, diff);
  double max_d = 0;
  cv::minMaxLoc(diff.reshape(1), nullptr, &max_d);
  const double mean_d = cv::mean(diff.reshape(1))[0];
  char msg[256];
  std::snprintf(msg, sizeof(msg), "BGR2Lab vs OpenCV: max_diff=%.0f mean_diff=%.3f", max_d, mean_d);
  expect(max_d <= 3.0 && mean_d < 0.5, msg);

  // 2. shadow_free_fg & Cached RampDropSession
  cv::Mat bg(240, 320, CV_8UC3, cv::Scalar(40, 140, 230));  // 橙盘底图
  cv::Mat before = bg.clone();
  cv::Mat after = bg.clone();
  cv::rectangle(before, cv::Rect(60, 60, 40, 40), cv::Scalar(220, 220, 220), -1);  // 白块离开托盘
  cv::Mat flat_m(240, 320, CV_8UC1, cv::Scalar(0));
  cv::Mat ramp_m(240, 320, CV_8UC1, cv::Scalar(0));
  cv::Mat hole_m(240, 320, CV_8UC1, cv::Scalar(0));
  cv::rectangle(flat_m, cv::Rect(20, 20, 160, 200), cv::Scalar(1), -1);
  cv::rectangle(ramp_m, cv::Rect(190, 20, 60, 200), cv::Scalar(1), -1);
  cv::rectangle(hole_m, cv::Rect(260, 40, 50, 160), cv::Scalar(1), -1);
  cv::rectangle(after, cv::Rect(270, 80, 25, 25), cv::Scalar(220, 220, 220), -1);  // 洞口变化

  void* sess = gpu_ramp_drop_create(bg.data, 240, 320, nullptr, flat_m.data, ramp_m.data, hole_m.data);
  expect(sess != nullptr, "gpu_ramp_drop_create 成功");
  cv::Mat gone_m(240, 320, CV_8UC1);
  int32_t ramp_px = -1, hole_px = -1;
  expect(gpu_ramp_drop_run(sess, before.data, after.data, gone_m.data, &ramp_px, &hole_px) == 0,
         "gpu_ramp_drop_run 成功");
  const int gone_cnt = cv::countNonZero(gone_m);
  std::snprintf(msg, sizeof(msg), "RampDrop 正常掉槽: ramp_px=%d hole_px=%d gone_px=%d", ramp_px, hole_px, gone_cnt);
  expect(ramp_px == 0 && hole_px >= 500 && gone_cnt >= 1000, msg);

  // 卡斜坡测试
  cv::Mat stuck = after.clone();
  cv::rectangle(stuck, cv::Rect(200, 80, 40, 80), cv::Scalar(10, 10, 10), -1);  // 黑块卡在斜坡
  expect(gpu_ramp_drop_run(sess, before.data, stuck.data, gone_m.data, &ramp_px, &hole_px) == 0,
         "gpu_ramp_drop_run 卡坡场景成功");
  expect(ramp_px >= 2500, "卡斜坡检出 ramp_px=" + std::to_string(ramp_px) + " >= 2500");
  gpu_ramp_drop_destroy(sess);

  // 3. split_convex_xy_best: 单块凸正方体不劈; L 形粘连双块准确劈开
  std::vector<int32_t> sq_xy;
  std::vector<float> sq_h;
  for (int y = 0; y < 35; ++y) {
    for (int x = 0; x < 35; ++x) {
      sq_xy.push_back(x);
      sq_xy.push_back(y);
      sq_h.push_back(30.0f);
    }
  }
  float nx = 0, ny = 0, t = 0, sc = 0;
  int sp_sq = gpu_split_convex_xy_best(sq_xy.data(), sq_h.data(), static_cast<int32_t>(sq_h.size()),
                                       35.0f * 35.0f, 1.0f, 200.0f, &nx, &ny, &t, &sc);
  expect(sp_sq == 0, "凸正方体不被误劈 (rc=0)");

  // L 形双块 (50x25 + 25x50, 明显凹口, solidity ~0.75)
  std::vector<int32_t> l_xy;
  std::vector<float> l_h;
  for (int y = 0; y < 50; ++y) {
    for (int x = 0; x < 50; ++x) {
      if (x < 25 || y < 25) {
        l_xy.push_back(x);
        l_xy.push_back(y);
        l_h.push_back(x < 25 ? 30.0f : 22.0f);
      }
    }
  }
  // L 形凸包面积 = 50*50 - 25*25/2 = 2187.5 + 半周长
  const float whole_a = 2187.5f + 0.5f * (50 + 50 + 25 + 25 + 35.35f) + 1.0f;
  const float sol_l = static_cast<float>(l_h.size()) / whole_a;
  int sp_l = gpu_split_convex_xy_best(l_xy.data(), l_h.data(), static_cast<int32_t>(l_h.size()),
                                      whole_a, sol_l, 200.0f, &nx, &ny, &t, &sc);
  std::snprintf(msg, sizeof(msg), "L形粘连双块拆开: rc=%d normal=(%.2f, %.2f) t=%.1f score=%.1f", sp_l, nx, ny, t, sc);
  expect(sp_l == 1 && sc > 150.0f, msg);

  // 4. union_poly_signed_dist
  const float poly[8] = {0, 0, 10, 0, 10, 10, 0, 10};
  const int32_t offs[2] = {0, 4};
  const float q[6] = {5, 5, 13, 5, 13, 14};  // 内部 -5, 边外 +3, 角外 +5
  float dists[3] = {};
  expect(gpu_union_poly_signed_dist(poly, offs, 1, q, 3, dists) == 0, "gpu_union_poly_signed_dist 执行成功");
  expect(std::abs(dists[0] - (-5.0f)) < 1e-3f && std::abs(dists[1] - 3.0f) < 1e-3f &&
             std::abs(dists[2] - 5.0f) < 1e-3f,
         "union_poly_signed_dist 精确匹配内部/边外/角外欧氏有符号距离");
}

void test_stage3_shape_classifier_zerocopy() {
  std::printf("[Stage 3] TensorRT ShapeClassifier 零拷贝 classify_rois 对拍与测速\n");
  const std::filesystem::path eng = "config/models/block_shape_cls.engine";
  if (!std::filesystem::exists(eng)) {
    std::printf("  [SKIP] 未找到 %s, 跳过 TensorRT 实机引擎测试\n", eng.c_str());
    return;
  }
  auto clf = vision::detector::ShapeClassifier::load(eng.string());
  expect(clf && clf->ready(), "成功加载 TensorRT 引擎 (零拷贝统一内存)");
  if (!clf || !clf->ready()) return;

  // 合成 720p 图像 + 6 个裁剪框 (含邻块遮挡柔化)
  cv::Mat img(720, 1280, CV_8UC3, cv::Scalar(40, 140, 230));
  cv::Mat labels = cv::Mat::zeros(180, 320, CV_32SC1);
  std::vector<vision::detector::ShapeRoi> rois;
  for (int i = 0; i < 6; ++i) {
    const int cx = 200 + i * 160;
    const int cy = 360;
    cv::rectangle(img, cv::Rect(cx - 45, cy - 45, 90, 90), cv::Scalar(20 + 35 * i, 200 - 20 * i, 180), -1);
    cv::rectangle(labels, cv::Rect((cx - 45) / 4, (cy - 45) / 4, 22, 22), cv::Scalar(i + 1), -1);
    rois.push_back({cx - 64, cy - 64, cx + 64, cy + 64, i + 1, true});
  }
  const cv::Vec3b tray_bgr(40, 140, 230);

  // 预热 + CUDA Graph 捕获
  auto preds_warm = clf->classify_rois(img, labels, 4.0, tray_bgr, rois);
  expect(preds_warm.size() == 6 && preds_warm[0].valid(), "GPU classify_rois 返回 6 个有效预测");

  // 对比 CPU classify_batch
  std::vector<cv::Mat> cpu_crops;
  for (const auto& r : rois) cpu_crops.push_back(img(cv::Rect(r.ix0, r.iy0, r.ix1 - r.ix0, r.iy1 - r.iy0)).clone());
  auto preds_cpu = clf->classify_batch(cpu_crops);
  int same_top1 = 0;
  float max_prob_diff = 0.0f;
  for (std::size_t i = 0; i < rois.size(); ++i) {
    if (preds_warm[i].class_id == preds_cpu[i].class_id) ++same_top1;
    for (std::size_t c = 0; c < preds_warm[i].probs.size(); ++c) {
      max_prob_diff = std::max(max_prob_diff, std::abs(preds_warm[i].probs[c] - preds_cpu[i].probs[c]));
    }
  }

  // 测速 20 次取均值
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < 20; ++it) {
    auto p = clf->classify_rois(img, labels, 4.0, tray_bgr, rois);
    (void)p;
  }
  const double avg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
  char msg[256];
  std::snprintf(msg, sizeof(msg), "classify_rois (batch=6): Top1一致 %d/6, max_prob_diff=%.4f, 平均耗时=%.2f ms",
                same_top1, max_prob_diff, avg_ms);
  expect(same_top1 == 6 && max_prob_diff < 0.05f, msg);

  // ---- 深度边界与压力测试: 邻块重叠、非128尺寸、部分/完全越界 ROI、动态 batch 切换、并发竞争 ----
  auto cpu_crop_ref = [&](const cv::Mat& full_bgr, const cv::Mat& lbl, double sc, const cv::Vec3b& t_bgr,
                          const vision::detector::ShapeRoi& r) -> cv::Mat {
    if (!r.valid) return {};
    const int cl_x0 = std::max(0, r.ix0), cl_y0 = std::max(0, r.iy0);
    const int cl_x1 = std::min(full_bgr.cols, r.ix1), cl_y1 = std::min(full_bgr.rows, r.iy1);
    if (cl_x1 <= cl_x0 || cl_y1 <= cl_y0) return {};
    cv::Mat patch = full_bgr(cv::Rect(cl_x0, cl_y0, cl_x1 - cl_x0, cl_y1 - cl_y0)).clone();
    const int pl = cl_x0 - r.ix0, pt = cl_y0 - r.iy0, pr = r.ix1 - cl_x1, pb = r.iy1 - cl_y1;
    if (pl > 0 || pt > 0 || pr > 0 || pb > 0) {
      cv::copyMakeBorder(patch, patch, pt, pb, pl, pr, cv::BORDER_REPLICATE);
    }
    if (!lbl.empty() && sc > 0.0) {
      const cv::Rect sroi(std::max(0, static_cast<int>(std::floor(r.ix0 / sc))),
                          std::max(0, static_cast<int>(std::floor(r.iy0 / sc))),
                          std::max(1, static_cast<int>(std::ceil((r.ix1 - r.ix0) / sc))),
                          std::max(1, static_cast<int>(std::ceil((r.iy1 - r.iy0) / sc))));
      const cv::Rect valid_s = sroi & cv::Rect(0, 0, lbl.cols, lbl.rows);
      if (valid_s.width > 0 && valid_s.height > 0) {
        cv::Mat l_roi = lbl(valid_s);
        cv::Mat other_s = (l_roi != 0) & (l_roi != r.region_id);
        if (cv::countNonZero(other_s) > 0) {
          cv::Mat self_s = (l_roi == r.region_id);
          cv::dilate(self_s, self_s, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
          other_s &= ~self_s;
          cv::Mat other_full;
          cv::resize(other_s, other_full, patch.size(), 0, 0, cv::INTER_NEAREST);
          for (int y = 0; y < patch.rows; ++y) {
            const auto* om = other_full.ptr<std::uint8_t>(y);
            auto* px = patch.ptr<cv::Vec3b>(y);
            for (int u = 0; u < patch.cols; ++u) {
              if (!om[u]) continue;
              for (int c = 0; c < 3; ++c) px[u][c] = static_cast<uchar>(0.20f * px[u][c] + 0.80f * t_bgr[c]);
            }
          }
        }
      }
    }
    cv::Mat sq;
    const int sz = clf->input_size();
    cv::resize(patch, sq, cv::Size(sz, sz), 0, 0,
               (patch.cols > sz || patch.rows > sz) ? cv::INTER_AREA : cv::INTER_LINEAR);
    return sq;
  };

  // 1) 邻块紧密相邻 + 多种尺寸 (68x68 双线性 / 210x210 区域平均 / 部分越界 / 完全越界)
  cv::Mat img2(720, 1280, CV_8UC3, cv::Scalar(40, 140, 230));
  cv::Mat lbl2 = cv::Mat::zeros(180, 320, CV_32SC1);
  // 紧密相邻的两块 (间距仅 12 px) 强制触发邻块 5x5 椭圆柔化
  cv::rectangle(img2, cv::Rect(200, 200, 80, 80), cv::Scalar(220, 220, 220), -1);
  cv::rectangle(lbl2, cv::Rect(50, 50, 20, 20), cv::Scalar(1), -1);
  cv::circle(img2, cv::Point(312, 240), 36, cv::Scalar(20, 30, 200), -1);
  cv::circle(lbl2, cv::Point(78, 60), 9, cv::Scalar(2), -1);
  // 左上角越界块
  cv::rectangle(img2, cv::Rect(4, 4, 60, 60), cv::Scalar(180, 40, 40), -1);
  cv::rectangle(lbl2, cv::Rect(1, 1, 15, 15), cv::Scalar(3), -1);
  // 大块 (> 128x128 触发 INTER_AREA)
  cv::rectangle(img2, cv::Rect(600, 300, 160, 160), cv::Scalar(30, 190, 40), -1);
  cv::rectangle(lbl2, cv::Rect(150, 75, 40, 40), cv::Scalar(4), -1);

  std::vector<vision::detector::ShapeRoi> hard_rois = {
      {180, 180, 340, 340, 1, true},    // 160x160 含邻块 2 重叠
      {250, 176, 378, 304, 2, true},    // 128x128 含邻块 1 重叠
      {206, 206, 274, 274, 1, true},    // 68x68 (< 128 双线性放大)
      {-24, -16, 104, 112, 3, true},    // 部分越界 BorderReplicate
      {575, 275, 785, 485, 4, true},    // 210x210 (> 128 区域缩小)
      {1300, 800, 1428, 928, 9, true},  // 完全越界 -> 必须返回 invalid!
      {100, 100, 200, 200, 1, false},   // valid=false -> 必须返回 invalid!
  };
  auto gpu_hard = clf->classify_rois(img2, lbl2, 4.0, tray_bgr, hard_rois);
  std::vector<cv::Mat> ref_crops;
  for (const auto& r : hard_rois) ref_crops.push_back(cpu_crop_ref(img2, lbl2, 4.0, tray_bgr, r));
  auto cpu_hard = clf->classify_batch(ref_crops);

  expect(!gpu_hard[5].valid(), "完全越界 ROI (1300,800..1428,928) 返回 invalid (不分类边缘复制条带)");
  expect(!gpu_hard[6].valid(), "valid=false ROI 返回 invalid");
  int hard_match = 0;
  float hard_max_diff = 0.0f;
  for (int i = 0; i < 5; ++i) {
    if (gpu_hard[i].valid() && cpu_hard[i].valid() && gpu_hard[i].class_id == cpu_hard[i].class_id) ++hard_match;
    for (std::size_t c = 0; c < gpu_hard[i].probs.size() && c < cpu_hard[i].probs.size(); ++c) {
      hard_max_diff = std::max(hard_max_diff, std::abs(gpu_hard[i].probs[c] - cpu_hard[i].probs[c]));
    }
  }
  std::snprintf(msg, sizeof(msg), "边界/邻块柔化/多尺寸 ROI 对拍: Top1一致 %d/5, max_prob_diff=%.4f",
                hard_match, hard_max_diff);
  expect(hard_match == 5 && hard_max_diff < 0.06f, msg);

  // 2) 动态 batch size 往返切换 + 超 max_batch 分块 (6 -> 1 -> 12 -> 3 -> 24 -> 6 -> 30 -> 1 -> 6)
  const std::vector<int> dyn_batches = {1, 12, 3, 24, 6, 30, 1, 6};
  bool dyn_ok = true;
  float dyn_max_diff = 0.0f;
  for (int bs : dyn_batches) {
    std::vector<vision::detector::ShapeRoi> brois;
    std::vector<cv::Mat> bcrops;
    for (int k = 0; k < bs; ++k) {
      const auto& r = hard_rois[static_cast<std::size_t>(k % 5)];
      brois.push_back(r);
      bcrops.push_back(ref_crops[static_cast<std::size_t>(k % 5)]);
    }
    auto gp = clf->classify_rois(img2, lbl2, 4.0, tray_bgr, brois);
    auto cp = clf->classify_batch(bcrops);
    if (static_cast<int>(gp.size()) != bs) {
      dyn_ok = false;
      break;
    }
    for (int k = 0; k < bs; ++k) {
      if (!gp[k].valid() || gp[k].class_id != cp[k].class_id) dyn_ok = false;
      for (std::size_t c = 0; c < gp[k].probs.size(); ++c) {
        dyn_max_diff = std::max(dyn_max_diff, std::abs(gp[k].probs[c] - cp[k].probs[c]));
      }
    }
  }
  std::snprintf(msg, sizeof(msg), "动态 batch CUDA Graph 切换 (1..30): match=%d, max_prob_diff=%.4f",
                dyn_ok ? 1 : 0, dyn_max_diff);
  expect(dyn_ok && dyn_max_diff < 0.06f, msg);

  // 3) 多线程双引擎并发压力测试 (专打 enqueue_shape_crops 全局 staging 竞态!)
  auto clf2 = vision::detector::ShapeClassifier::load(eng.string());
  if (clf2 && clf2->ready()) {
    auto ref_a = clf->classify_rois(img, labels, 4.0, tray_bgr, rois);
    std::vector<vision::detector::ShapeRoi> rois_b(hard_rois.begin(), hard_rois.begin() + 5);
    auto ref_b = clf2->classify_rois(img2, lbl2, 4.0, tray_bgr, rois_b);
    std::atomic<int> race_err{0};
    auto worker = [&](std::shared_ptr<vision::detector::ShapeClassifier> c, const cv::Mat& im, const cv::Mat& lb,
                      const std::vector<vision::detector::ShapeRoi>& rs,
                      const std::vector<vision::detector::ShapePrediction>& ref) {
      for (int it = 0; it < 30; ++it) {
        auto out = c->classify_rois(im, lb, 4.0, tray_bgr, rs);
        if (out.size() != ref.size()) {
          ++race_err;
          return;
        }
        for (std::size_t i = 0; i < ref.size(); ++i) {
          if (!out[i].valid() || out[i].class_id != ref[i].class_id) {
            ++race_err;
            return;
          }
          for (std::size_t k = 0; k < ref[i].probs.size(); ++k) {
            if (std::abs(out[i].probs[k] - ref[i].probs[k]) > 1e-3f) {
              ++race_err;
              return;
            }
          }
        }
      }
    };
    std::thread t1(worker, clf, std::cref(img), std::cref(labels), std::cref(rois), std::cref(ref_a));
    std::thread t2(worker, clf2, std::cref(img2), std::cref(lbl2), std::cref(rois_b), std::cref(ref_b));
    std::thread t3(worker, clf, std::cref(img2), std::cref(lbl2), std::cref(rois_b), std::cref(ref_b));
    std::thread t4(worker, clf2, std::cref(img), std::cref(labels), std::cref(rois), std::cref(ref_a));
    t1.join();
    t2.join();
    t3.join();
    t4.join();
    expect(race_err.load() == 0, "4 线程双引擎并发 classify_rois 零数据竞争 (err=" + std::to_string(race_err.load()) + ")");
  }
}

}  // namespace

int main() {
  if (!gpu_fit_available()) {
    std::printf("[SKIP] 没有可用的 CUDA 设备\n");
    return 0;
  }
  test_stage1_solid_fit();
  test_stage2_scene_ops();
  test_stage3_shape_classifier_zerocopy();
  std::printf("%s (%d 项失败)\n", g_failures == 0 ? "全部通过" : "有失败", g_failures);
  return g_failures == 0 ? 0 : 1;
}
