// 任务层测试: 手眼标定的拟合、抓取计划 (先后、夹爪碰不碰旁边、格子)、在模拟下位机上完整分拣一遍
// (积木丢进储物盒的格子里, 固定格子和自动分格子), 包括手眼标定偏了的情况 (夹爪判断不了夹没夹到,
// 靠再看一眼发现)。不需要相机和下位机。

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "vision/control/gantry.hpp"
#include "vision/control/sim.hpp"
#include "vision/core/logger.hpp"
#include "vision/task/eye.hpp"
#include "vision/task/hand_eye.hpp"
#include "vision/task/identity.hpp"
#include "vision/task/sorter.hpp"
#include "vision/task/wrist_eye.hpp"

namespace {

using namespace vision;
using namespace vision::control;
using namespace vision::task;
using Clock = std::chrono::steady_clock;

int g_failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "通过" : "失败", what.c_str());
  if (!ok) ++g_failures;
}

std::string fmt(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2f", v);
  return buf;
}

template <typename Fn>
bool throws_invalid(Fn&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------------------------

void test_hand_eye() {
  std::printf("手眼标定\n");
  // 假设的真实关系: 相机斜着朝下看 (绕 X 轴转 160 度), 龙门 X 轴比例差 1%, X/Y 轴不垂直 0.5 度
  const double a = 160 * CV_PI / 180;
  const cv::Matx33d rot(1, 0, 0, 0, std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a));
  const cv::Matx33d skew(1.01, 0.0087, 0, 0, 1, 0, 0, 0, 1);
  const cv::Matx33d A = skew * rot;
  const cv::Vec3d t(150, -80, 600);
  auto truth = [&](const cv::Vec3d& c) { return A * c + t; };

  std::mt19937 rng(1);
  std::uniform_real_distribution<double> ux(-150, 150), uy(-100, 100), uz(450, 650);
  std::normal_distribution<double> noise(0, 0.3);
  std::vector<cv::Point3d> cam;
  std::vector<Position> gantry;
  for (int i = 0; i < 15; ++i) {
    const cv::Vec3d c(ux(rng), uy(rng), uz(rng));
    const cv::Vec3d g = truth(c);
    cam.emplace_back(c[0] + noise(rng), c[1] + noise(rng), c[2] + noise(rng));  // 相机测量有噪声
    gantry.push_back({g[0], g[1], g[2]});
  }
  const HandEye he = HandEye::fit(cam, gantry);
  const double rms = he.rms_error(cam, gantry);
  expect(rms < 1.0, "15 个点 (相机噪声 0.3 mm) 拟合, 均方根误差 " + fmt(rms) + " mm");

  const cv::Vec3d c(20, 30, 520);
  const cv::Vec3d g = truth(c);
  const Position p = he.to_gantry({c[0], c[1], c[2]});
  const double err = std::sqrt((p.x - g[0]) * (p.x - g[0]) + (p.y - g[1]) * (p.y - g[1]) + (p.z - g[2]) * (p.z - g[2]));
  expect(err < 1.0, "没参与拟合的点, 换算误差 " + fmt(err) + " mm");

  std::vector<cv::Point3d> flat = cam;
  for (auto& q : flat) q.z = 500;
  expect(throws_invalid([&] { HandEye::fit(flat, gantry); }), "点都在一个平面上 -> 报错");
  expect(throws_invalid([&] {
           HandEye::fit({cam.begin(), cam.begin() + 3}, {gantry.begin(), gantry.begin() + 3});
         }),
         "少于 4 个点 -> 报错");
}

// ---------------------------------------------------------------------------------------------

SorterConfig demo_config() {
  SorterConfig c;
  c.park = {0, 0, 0};
  c.work_area = {10, 10, 130, 130};
  c.drop = {140, 140, 0};
  c.table_z = 50;
  c.grip_depth = 12;
  c.max_failures = 3;
  c.bins = Bins({{"red", 1}, {"blue", 4}}, 6);
  c.pick.travel_z = 0;
  return c;
}

/// 和模拟下位机一起跑的分拣设置: 托盘底面在 Z 40 (行程只有 47.5)
SorterConfig sim_config() {
  SorterConfig c = demo_config();
  c.table_z = 40;
  return c;
}

/// 边长 size 的正方形积木, 顶面在 z
Target square(const std::string& label, double x, double y, double z, double size = 20, bool visible = true) {
  Target t{label, 1, {x, y, z}};
  const double h = size / 2;
  t.footprint = {{x - h, y - h, z}, {x + h, y - h, z}, {x + h, y + h, z}, {x - h, y + h, z}};
  t.visible = visible;
  return t;
}

/// L x S 的长方形积木, 长边和龙门 X 轴成 angle 度
Target bar(const std::string& label, double x, double y, double z, double L, double S, double angle) {
  Target t{label, 1, {x, y, z}};
  const double a = angle * 3.14159265358979 / 180, c = std::cos(a), s = std::sin(a);
  for (const auto& [u, v] : {std::pair{-L / 2, -S / 2}, {L / 2, -S / 2}, {L / 2, S / 2}, {-L / 2, S / 2}}) {
    t.footprint.push_back({x + u * c - v * s, y + u * s + v * c, z});
  }
  return t;
}

bool skipped_for(const Plan& p, double x, double y, const std::string& reason) {
  for (const auto& k : p.skipped) {
    if (k.target.top.x == x && k.target.top.y == y) return k.reason.find(reason) != std::string::npos;
  }
  return false;
}

void test_plan() {
  std::printf("抓取计划\n");
  SorterConfig c = demo_config();
  const std::vector<Target> seen = {
      {"red", 1, {100, 100, 30}},   // 停靠点 (0, 0) -> 它 -> 投放点 (140, 140) 正好一条直线, 路最短
      {"blue", 1, {20, 30, 25}},
      {"red", 1, {140, 40, 30}},    // 抓取范围外
      {"green", 1, {60, 60, 30}},   // 没写放哪
      {"red", 1, {70, 40, 45}},     // 只有 5 mm 高, 比 grip_depth 矮
      {"blue", 1, {50, 50, 49.5}},  // 比托盘底面高不了 1 mm: 深度噪声
  };
  const Plan p = plan(c, seen);
  expect(p.steps.size() == 3 && p.skipped.size() == 3,
         "6 块里能抓 3 块 (实际 " + std::to_string(p.steps.size()) + "), 不抓的 3 块都有原因");
  expect(p.steps.size() == 3 && p.steps[0].target.top.x == 100 && p.steps[1].target.top.x == 20 &&
             p.steps[2].target.top.x == 70,
         "停靠点 -> 积木 -> 投放点 路短的先抓");
  expect(p.steps.size() == 3 && p.steps[1].grip_z == 37 && p.steps[1].bin.slot == 4, "夹在顶面下 12 mm, blue 放第 4 格");
  expect(p.steps.size() == 3 && p.steps[2].grip_z == 49, "积木比 grip_depth 矮: 只下到离托盘底面 1 mm");
  expect(skipped_for(p, 140, 40, "抓取范围") && skipped_for(p, 60, 60, "没写放哪") && skipped_for(p, 50, 50, "高不了"),
         "原因: 不在抓取范围 / 这一类没写放哪 / 不像积木");

  // Z 反过来 (零点在下面, 越大越往上): 一样算得对
  c.table_z = 5;
  c.pick.travel_z = 55;
  const std::vector<Target> up = {{"red", 1, {50, 50, 25}}, {"blue", 1, {60, 60, 8}}, {"red", 1, {70, 70, 5.5}}};
  const Plan flipped = plan(c, up);
  expect(c.down() < 0 && flipped.steps.size() == 2 && flipped.steps[0].grip_z == 13 && flipped.steps[1].grip_z == 6,
         "Z 越大越往上时: 夹在顶面下 12 mm (25 -> 13), 矮的下到离底面 1 mm (6)");
}

void test_order() {
  std::printf("挑哪一块 (夹爪沿 X 张开 40 mm, 手指厚 6 mm)\n");
  SorterConfig c = demo_config();
  c.bins = Bins(6);
  c.gripper.axis = 'x';
  c.gripper.open = 40;
  c.gripper.finger = 6;
  c.gripper.finger_width = 15;
  c.gripper.clearance = 2;
  const std::vector<Target> seen = {
      square("red", 60, 60, 30),                   // 前面没东西, 但后面紧挨着一块被它挡住的
      square("red", 60, 82, 30, 20, false),         // 被挡住, 看不全
      square("blue", 110, 110, 30),                 // 路最短
      square("green", 30, 115, 30),                 // 和右边那块沿 X 只隔 2 mm: 手指下不去
      square("yellow", 52, 115, 30),                //   (两块互相挡)
      square("white", 100, 25, 30, 45),             // 比夹爪张开还宽: 当成两块连成一块 (单块积木都夹得起来)
      square("red", 120, 75, 45, 20),               // 矮 (5 mm), 手指下到 49, 比它低: 不碍事
  };
  // 第 7 块在 blue 的手指下去的地方吗? blue 在 (110, 110), 手指在 X 88~98 和 122~138, Y 100.5~119.5: 不在
  const Plan p = plan(c, seen);
  std::string order;
  for (const auto& s : p.steps) order += " " + s.target.label + "(" + std::to_string(static_cast<int>(s.target.top.x)) + ")";
  // red (60, 60) 挨着两块等着的: 后面看不全的, 和右下角套不进夹爪的 white (隔 8 mm)
  expect(p.steps.size() == 3 && p.steps[0].target.top.x == 60 && p.steps[0].frees == 2,
         "先抓挡着别人的 red (60, 60), 抓走它后面那块就露出来了. 顺序:" + order);
  expect(p.steps.size() == 3 && p.steps[1].target.label == "blue", "然后按路程: blue");
  expect(skipped_for(p, 60, 82, "看不全"), "被挡住的不抓");
  expect(skipped_for(p, 30, 115, "旁边的 yellow") && skipped_for(p, 52, 115, "旁边的 green"),
         "沿夹爪方向挨得太近的两块, 不知道张开的指尖多高 (open_rise 0): 手指下去会压到旁边的, 不抓");
  {
    SorterConfig c2 = c;
    c2.gripper.open_rise = 17;  // 张开的指尖比夹取高度高 17 mm, 比旁边积木的顶面高 5 mm
    const Plan q = plan(c2, seen);
    const auto n = q.steps.size();
    std::string order2;
    for (const auto& s : q.steps) {
      order2 += " " + s.target.label + (s.crowded ? "(挤着 " + s.crowded_by + ")" : "");
    }
    expect(n == 5 && q.steps[n - 1].crowded && q.steps[n - 2].crowded && !q.steps[n - 3].crowded &&
               q.steps[n - 1].target.top.y == 115 && q.steps[n - 2].target.top.y == 115,
           "量过 open_rise: 挨得太近的两块也抓 (合拢时碰到旁边的没关系), 排在周围干净的后面. 顺序:" + order2);
  }
  expect(skipped_for(p, 100, 25, "套不进去"), "45 mm 宽的: 夹爪张到最开 (40 - 2 x 2) 也套不进去, 不抓");
  expect(p.steps.size() == 3 && p.steps[0].bin.slot == 1 && p.steps[1].bin.slot == 2 && p.steps[2].bin.slot == 1,
         "自动分格子: 按抓的先后, red 第 1 格, blue 第 2 格, 后面的 red 还是第 1 格");

  // 格子不够: 7 类只有 6 格 (排成一列, 沿 Y 隔开 5 mm: 手指沿 X 张开, 不碍事)
  std::vector<Target> many;
  for (int i = 0; i < 7; ++i) many.push_back(square("kind" + std::to_string(i), 60, 15 + 15.0 * i, 30, 10));
  const Plan q = plan(c, many);
  expect(q.steps.size() == 6 && q.skipped.size() == 1 && q.skipped[0].reason.find("都分给别的类别了") != std::string::npos,
         "7 类只有 6 格: 抓 6 类, 剩下 1 类说明原因");
}

void test_grasp() {
  std::printf("夹不夹得住 (夹爪沿 Y 张开 52 mm, 最宽夹 30 mm, 最多斜 30 度)\n");
  SorterConfig c = demo_config();
  c.bins = Bins(6);
  c.gripper.axis = 'y';
  c.gripper.open = 52;
  c.gripper.finger = 8;
  c.gripper.finger_width = 15;
  c.gripper.clearance = 2;
  c.gripper.max_width = 30;
  c.gripper.max_skew = 30;
  Target hexagon{"hex", 1, {65, 65, 30}};  // 正六边形 (不是长方形): 不管斜不斜
  for (int k = 0; k < 6; ++k) {
    const double a = (15 + 60 * k) * 3.14159265358979 / 180;
    hexagon.footprint.push_back({65 + 11 * std::cos(a), 65 + 11 * std::sin(a), 30});
  }
  const std::vector<Target> seen = {
      bar("green", 30, 30, 30, 40, 21, 28),    // 真机上夹起来过: 夹短边, 斜 28 度
      bar("red", 100, 30, 30, 39, 21, 53),     // 真机上夹不住: 两对面都斜 37 度以上
      bar("red", 30, 100, 30, 39, 21, 68),     // 夹长边才斜 22 度, 但 39 mm 太宽
      bar("blue", 100, 100, 30, 20, 20, 45),   // 方块转了 45 度
      bar("blue", 70, 120, 30, 20, 20, 85),    // 方块转了 85 度 = 差 5 度: 能夹
      hexagon,
  };
  const Plan p = plan(c, seen);
  auto picked = [&](double x, double y) {
    return std::any_of(p.steps.begin(), p.steps.end(), [&](const Step& s) { return s.target.top.x == x && s.target.top.y == y; });
  };
  expect(picked(30, 30), "斜 28 度的长条, 夹 21 mm 的短边: 能抓");
  expect(skipped_for(p, 100, 30, "斜着放"), "斜 53 度的长条: 不抓 (斜着放)");
  expect(skipped_for(p, 30, 100, "太宽"), "斜 68 度的长条: 夹长边 39 mm, 不抓 (太宽)");
  expect(picked(100, 100), "转了 45 度的方块: 抓 (正方形斜着也夹得住, 手指合拢时把它摆正; 投影宽 28 mm < 30)");
  expect(picked(70, 120), "转了 85 度的方块 (差 5 度): 能抓");
  expect(picked(65, 65), "六边形: 不看斜不斜, 22 mm 宽, 能抓");
}

/// 大积木 (42 x 41 x 40 的方块): 平行连杆夹爪张开 53.9, 没配 max_block_width / max_width / deep_width
void test_big_blocks() {
  std::printf("大积木 (夹爪张开 53.9 mm, 一块最宽按夹爪算)\n");
  SorterConfig c = demo_config();
  c.bins = Bins(6);
  c.gripper.axis = 'y';
  c.gripper.open = 53.9;
  c.gripper.finger = 8.5;
  c.gripper.finger_width = 21;
  c.gripper.clearance = 2;
  const std::vector<Target> seen = {
      square("green", 40, 40, 10, 41),    // 40 高 (托盘底面 Z 50)
      square("green", 100, 100, 10, 55),  // 55 mm: 夹爪张到最开 (53.9 - 2 x 2) 也套不进去
  };
  const Plan p = plan(c, seen);
  const bool big = p.steps.size() == 1 && p.steps[0].target.top.x == 40;
  expect(big, "41 mm 的方块能抓 (原来 max_block_width 26 时被当成两块连成一块)");
  expect(big && p.steps[0].grip_z == 22, "夹在顶面下 grip_depth 12 mm (不再因为宽就夹到底)");
  expect(skipped_for(p, 100, 100, "套不进去"), "55 mm 的: 不抓 (夹爪套不进去, 多半是两块连成一块)");
}

void test_ridge() {
  std::printf("三角块 (顶上一条棱) 和斜着放的方块 (夹爪沿 Y, 棱最多差 35 度, 斜 10 度以上夹两次)\n");
  SorterConfig c = demo_config();
  c.bins = Bins(6);
  c.gripper.axis = 'y';
  c.gripper.open = 52;
  c.gripper.finger = 8;
  c.gripper.finger_width = 15;
  c.gripper.clearance = 2;
  c.gripper.max_width = 34;
  c.gripper.max_skew = 30;
  c.gripper.max_ridge_skew = 35;
  c.gripper.regrasp_skew = 10;
  // 真机上的三角块: 底面 30 x 20, 棱 20 mm 长, 顺着 20 mm 那条边。angle: 棱和 X 轴的夹角
  auto wedge = [](double x, double y, double angle) {
    const double a = angle * 3.14159265358979 / 180;
    Target t = bar("wedge", x, y, 30, 30, 20, angle + 90);  // 长边 (30) 垂直于棱
    t.ridge = {{x - 10 * std::cos(a), y - 10 * std::sin(a), 30}, {x + 10 * std::cos(a), y + 10 * std::sin(a), 30}};
    return t;
  };
  const std::vector<Target> seen = {
      wedge(30, 30, 90),                     // 棱顺着 Y: 手指夹两头的三角形端面
      wedge(100, 30, 33),                    // 真机上这一块: 棱和 Y 差 57 度, 手指会夹到斜面
      wedge(30, 100, 0),                     // 棱顺着 X: 夹的全是斜面
      wedge(100, 100, 70),                   // 差 20 度: 能夹, 合拢时摆正, 夹两次
      bar("cube", 65, 130, 30, 20, 20, 30),  // 方块转了 30 度: 夹两次
      bar("cube", 65, 65, 30, 20, 20, 3),    // 几乎是正的: 夹一次
  };
  const Plan p = plan(c, seen);
  auto step = [&](double x, double y) -> const Step* {
    for (const auto& s : p.steps) {
      if (s.target.top.x == x && s.target.top.y == y) return &s;
    }
    return nullptr;
  };
  expect(step(30, 30) && !step(30, 30)->regrasp, "棱顺着夹爪方向的三角块: 抓, 夹一次");
  expect(skipped_for(p, 100, 30, "斜面对着手指"), "棱和夹爪方向差 57 度: 不抓 (斜面对着手指, 会滑出来)");
  expect(skipped_for(p, 30, 100, "斜面对着手指"), "棱和夹爪方向垂直: 不抓");
  expect(step(100, 100) && step(100, 100)->regrasp, "差 20 度: 抓, 夹两次");
  expect(step(65, 130) && step(65, 130)->regrasp, "转了 30 度的方块: 抓, 夹两次");
  expect(step(65, 65) && !step(65, 65)->regrasp, "斜 3 度的方块: 夹一次");
}

// ---------------------------------------------------------------------------------------------

/// 模拟下位机 + 连好的 Gantry
/// 真机的夹爪 (沿 Y 张开 52 mm, 手指 8 x 15, 张开时指尖高 17 mm)
task::Gripper real_gripper() {
  task::Gripper g;
  g.axis = 'y';
  g.open = 52;
  g.finger = 8;
  g.finger_width = 15;
  g.clearance = 2;
  g.max_width = 34;
  g.open_rise = 17;
  return g;
}

/// 一排障碍点 (墙、凸起): 从 (x0, y0) 到 (x1, y1) 每 2 mm 一个, 高 h
std::vector<Obstacle> obstacle_line(double x0, double y0, double x1, double y1, double h, double z) {
  std::vector<Obstacle> out;
  const int n = static_cast<int>(std::hypot(x1 - x0, y1 - y0) / 2) + 1;
  for (int i = 0; i < n; ++i) {
    const double k = n > 1 ? static_cast<double>(i) / (n - 1) : 0;
    out.push_back({{x0 + k * (x1 - x0), y0 + k * (y1 - y0), z}, h});
  }
  return out;
}

void test_walls() {
  std::printf("托盘的墙和凸起 (墙内侧 Y -25 ~ 160, 高 14 mm; 夹爪沿 Y 张开, 手指伸出中心 36 mm)\n");
  SorterConfig c = demo_config();
  c.table_z = 29;
  c.work_area = {0, 0, 113.6, 150};
  c.bins = Bins(6);
  c.gripper = real_gripper();
  c.tray = {-20, -25, 140, 160};
  c.wall_height = 14;
  auto block = [](double x, double y, double h) {  // 边长 20 的方块, 高 h, 放在托盘底面 (Z 29) 上
    Target t = square("cube", x, y, 29 - h);
    t.height = h;
    return t;
  };
  // 凸起: X 100~112 一段弧, Y 30~40, 高 15 (真机托盘前面那个圆台的边)
  std::vector<Obstacle> bumps = obstacle_line(100, 40, 112, 30, 15, 14);
  for (const auto& o : obstacle_line(30, 75, 30, 77, 12, 17)) bumps.push_back(o);  // 只有两个点: 深度噪声
  for (const auto& o : obstacle_line(70, 75, 70, 95, 6, 23)) bumps.push_back(o);   // 矮的 (6 mm)
  const std::vector<Target> seen = {
      block(50, 140, 20),   // 手指伸到 176, 墙在 160, 指尖离底面 8 mm < 14: 不抓
      block(50, 120, 20),   // 手指伸到 156: 抓
      block(90, 140, 30),   // 30 mm 高: 夹的时候指尖离底面 18 mm, 比墙高: 抓
      block(60, 8, 20),     // 手指伸到 -28, 低 Y 那边的墙在 -25: 不抓
      block(106, 12, 20),   // 手指扫过凸起: 抓不起来, 夹住一边拖开 (拖过去能抓)
      block(30, 60, 20),    // 旁边只有两个噪声点: 抓
      block(70, 60, 25),    // 旁边是 6 mm 高的东西, 夹的时候指尖离底面 13 mm: 抓
  };
  const Plan p = plan(c, seen, c.bins, bumps);
  auto picked = [&](double x, double y) {
    return std::any_of(p.steps.begin(), p.steps.end(), [&](const Step& s) { return s.target.top.x == x && s.target.top.y == y; });
  };
  expect(skipped_for(p, 50, 140, "托盘的墙"), "离高 Y 墙 10 mm 的 20 mm 方块: 不抓 (手指会压到墙上)");
  expect(picked(50, 120), "离墙 30 mm: 抓");
  expect(picked(90, 140), "30 mm 高的方块贴着墙: 抓 (夹的时候指尖比墙高)");
  expect(skipped_for(p, 60, 8, "托盘的墙"), "离低 Y 墙 23 mm (相机看不到那段墙, 靠配置的 tray): 不抓");
  const auto bump = std::find_if(p.steps.begin(), p.steps.end(), [](const Step& s) { return s.target.top.x == 106; });
  expect(bump != p.steps.end() && bump->drag() && bump->drag_x < -10 && std::fabs(bump->drag_y) < 0.5,
         "手指扫过托盘上的凸起: 抓不起来, 夹住一边往 -X 拖 " + fmt(bump != p.steps.end() ? -bump->drag_x : 0) +
             " mm 离开凸起 (拖过去能抓)");
  expect(picked(30, 60), "只有两个噪声点: 不当障碍");
  expect(picked(70, 60), "比指尖矮的东西: 不当障碍");
  for (const auto& k : p.skipped) std::printf("    不抓 (%.0f, %.0f): %s\n", k.target.top.x, k.target.top.y, k.reason.c_str());
}

/// 模拟的眼睛 + 固定的障碍 (托盘的墙、凸起)
class WallEye final : public IEye {
 public:
  WallEye(IEye& inner, std::vector<Obstacle> obstacles) : inner_(inner), obstacles_(std::move(obstacles)) {}
  std::vector<Target> look() override { return inner_.look(); }
  std::vector<Obstacle> obstacles() const override { return obstacles_; }

 private:
  IEye& inner_;
  std::vector<Obstacle> obstacles_;
};

struct SimRig {
  std::unique_ptr<SimGantry> sim;
  std::unique_ptr<Gantry> gantry;

  /// grip_tolerance: 模拟里夹爪中点离积木中心多远以内夹得住 (只看距离, 不知道胶垫多宽)
  explicit SimRig(double grip_tolerance = 8) {
    SimConfig sc;
    sc.grip_tolerance = grip_tolerance;
    sc.time_scale = 50;  // 只影响等待 (标定、夹爪、储物盒); 三轴按真实时间动, 所以下面把三轴调快
    sc.online_s = sc.calib_s = 10;
    sc.drop = sim_config().drop;
    sc.table_z = sim_config().table_z;
    sc.xy_speed = 600;
    sc.z_speed = 200;
    sc.belt_speed = 620;
    sc.xy_accel = 20000;
    sc.z_accel = 8000;
    sc.move_xy_accel = 8000;
    sc.move_z_accel = 4000;
    auto setup = make_sim_gantry(sc);
    sim = std::move(setup.sim);
    GantryOptions o;
    o.reply_timeout_ms = 100;
    o.move_timeout_s = 3;
    MotionTuning& m = o.motion;
    m.xy_speed = 500;
    m.z_speed = 150;
    m.xy_accel = 10000;
    m.z_accel = 5000;
    m.xy_gain = m.z_gain = 20;
    m.belt_speed = 600;
    m.period_ms = 10;
    m.settle_s = 0.05;
    gantry = std::make_unique<Gantry>(std::move(setup.link), o);
  }
};

/// 手眼标定偏了: 看到的位置整体错开 dx
class OffsetEye final : public IEye {
 public:
  OffsetEye(IEye& inner, double dx) : inner_(inner), dx_(dx) {}
  std::vector<Target> look() override {
    auto v = inner_.look();
    for (auto& t : v) t.top.x += dx_;
    return v;
  }

 private:
  IEye& inner_;
  double dx_;
};

void test_sort() {
  std::printf("分拣\n");
  SimRig rig;
  rig.sim->add_object(40, 40, 20, "red");
  rig.sim->add_object(100, 50, 20, "blue");
  rig.sim->add_object(110, 100, 15, "red");
  rig.sim->add_object(30, 120, 20, "green");  // 没写放哪, 不抓
  auto eye = make_sim_eye(*rig.sim);
  const SorterConfig cfg = sim_config();

  const auto t0 = Clock::now();
  Sorter sorter(*rig.gantry, *eye, cfg);
  const SortReport r = sorter.run();
  const double s = std::chrono::duration<double>(Clock::now() - t0).count();

  expect(r.picked == 3 && r.missed == 0, "放好 " + std::to_string(r.picked) + " 块, 没夹到 " +
                                             std::to_string(r.missed) + " 次 (" + fmt(s) + " 秒, 模拟快 50 倍)");
  expect(r.per_label.count("red") && r.per_label.at("red") == 2 && r.per_label.count("blue") &&
             r.per_label.at("blue") == 1,
         "red 2 块, blue 1 块");
  bool sorted = true;
  for (const auto& o : rig.sim->objects()) {
    if (o.held) sorted = false;
    if (o.label == "green") sorted = sorted && o.box == 0 && o.x == 30 && o.y == 120;
    if (o.label == "red") sorted = sorted && o.box == 1;
    if (o.label == "blue") sorted = sorted && o.box == 4;
  }
  expect(sorted, "red 都在储物盒第 1 格, blue 在第 4 格, green 没动");
  expect(r.left.size() == 1 && r.left[0].target.label == "green" && r.left[0].reason.find("没写放哪") != std::string::npos,
         "结束: " + r.stop_reason + (r.left.empty() ? "" : " (" + r.left[0].target.label + ": " + r.left[0].reason + ")"));
  const Position p = rig.sim->position();
  expect(std::hypot(p.x - cfg.park.x, p.y - cfg.park.y) < 0.6 && p.z < 0.6, "结束后停在停靠点, 不挡相机");
}

void test_auto_bins() {
  std::printf("自动分格子 (不写 bins)\n");
  SimRig rig;
  const std::vector<std::pair<const char*, std::pair<double, double>>> blocks = {
      {"red_cube", {30, 30}},  {"blue_cube", {70, 30}}, {"red_cube", {110, 30}}, {"yellow_cylinder", {30, 80}},
      {"blue_cube", {70, 80}}, {"red_cube", {110, 80}}, {"green_bar", {50, 120}},
  };
  for (const auto& [label, at] : blocks) rig.sim->add_object(at.first, at.second, 20, label);
  auto eye = make_sim_eye(*rig.sim);
  SorterConfig cfg = sim_config();
  cfg.bins = Bins(6);
  Sorter sorter(*rig.gantry, *eye, cfg);
  const SortReport r = sorter.run();
  expect(r.picked == 7 && r.missed == 0 && r.left.empty(), "放好 " + std::to_string(r.picked) + " 块 (" + r.stop_reason + ")");
  std::map<std::string, std::set<int>> boxes;  // 每一类掉进了哪些格子
  std::set<int> used;
  for (const auto& o : rig.sim->objects()) boxes[o.label].insert(o.box);
  bool one_each = boxes.size() == 4;
  for (const auto& [label, b] : boxes) {
    one_each = one_each && b.size() == 1 && *b.begin() >= 1 && *b.begin() <= 6;
    used.insert(*b.begin());
  }
  std::string text;
  for (const auto& b : r.bins) text += " " + b.label + "->" + std::to_string(b.slot);
  expect(one_each && used.size() == 4 && r.bins.size() == 4, "4 类各占一格, 同一类都在同一格:" + text);
}

void test_misaligned() {
  std::printf("手眼标定偏了 15 mm\n");
  {
    SimRig rig;
    rig.sim->add_object(60, 60, 20, "red");
    auto sim_eye = make_sim_eye(*rig.sim);
    OffsetEye eye(*sim_eye, 15);
    Sorter sorter(*rig.gantry, eye, sim_config());
    const SortReport r = sorter.run();
    expect(r.picked == 0 && r.missed == 1,
           "一块: 没夹到 1 次就不再试 (放好 " + std::to_string(r.picked) + " 块, 没夹到 " + std::to_string(r.missed) + " 次)");
    expect(r.left.size() == 1 && r.left[0].reason.find("不再试") != std::string::npos, "剩下的那块说明原因");
    const auto objs = rig.sim->objects();
    expect(objs.size() == 1 && objs[0].x == 60 && objs[0].y == 60 && !objs[0].held && objs[0].box == 0, "积木还在原地");
  }
  {
    SimRig rig;
    for (const auto& [x, y] : {std::pair{30.0, 30.0}, {70.0, 70.0}, {100.0, 30.0}, {30.0, 110.0}}) rig.sim->add_object(x, y, 20, "red");
    auto sim_eye = make_sim_eye(*rig.sim);
    OffsetEye eye(*sim_eye, 15);
    Sorter sorter(*rig.gantry, eye, sim_config());
    const SortReport r = sorter.run();
    expect(r.picked == 0 && r.missed == 3 && r.stop_reason.find("连续 3 次") != std::string::npos,
           "四块: 每块试一次, 连续 3 块没夹到就停 (没夹到 " + std::to_string(r.missed) + " 次, " + r.stop_reason + ")");
  }
}

/// 抓 label 这一类时, 夹起来又滑掉了: 模拟下位机里它进了储物盒, 但 "看到" 它落在原地旁边 15 mm
class SlipEye final : public IEye {
 public:
  /// 抓走的 label 类积木其实落在原地往 X 挪 dx 的地方
  SlipEye(IEye& inner, const SimGantry& sim, std::string label, double dx = 15)
      : inner_(inner), sim_(sim), label_(std::move(label)), dx_(dx) {}
  std::vector<Target> look() override {
    auto v = inner_.look();
    const auto objs = sim_.objects();
    for (std::size_t i = 0; i < objs.size(); ++i) {
      const auto& o = objs[i];
      if (o.label != label_) continue;
      if (o.box == 0 && !o.held) {
        on_tray_[i] = {o.x, o.y};  // 还在托盘上: 记下在哪
        continue;
      }
      if (o.box == 0 || !on_tray_.count(i)) continue;
      const auto [x, y] = on_tray_[i];
      Target t{label_, 1, {x + dx_, y, sim_.config().table_z - o.height}};
      t.height = o.height;
      v.push_back(t);
    }
    return v;
  }

 private:
  IEye& inner_;
  const SimGantry& sim_;
  std::string label_;
  double dx_;
  std::map<std::size_t, std::pair<double, double>> on_tray_;
};

/// 数一共看了几次
class CountingEye final : public IEye {
 public:
  explicit CountingEye(IEye& inner) : inner_(inner) {}
  std::vector<Target> look() override {
    ++looks;
    return inner_.look();
  }
  int looks = 0;

 private:
  IEye& inner_;
};

void test_fewer_looks() {
  std::printf("看一次接着抓几块 (离得远的不用每块都回去看)\n");
  SimRig rig;
  for (const auto& [x, y] : {std::pair{30.0, 30.0}, {100.0, 30.0}, {30.0, 110.0}, {100.0, 110.0}}) {
    rig.sim->add_object(x, y, 20, "red");
  }
  rig.sim->add_object(112, 112, 20, "blue");  // 挨着 (100, 110) 那块: 抓完它要回去看一眼再抓
  auto sim_eye = make_sim_eye(*rig.sim);
  CountingEye eye(*sim_eye);
  SorterConfig cfg = sim_config();
  cfg.bins = Bins(6);
  Sorter sorter(*rig.gantry, eye, cfg);
  const SortReport r = sorter.run();
  expect(r.picked == 5 && r.missed == 0 && r.left.empty(), "5 块都放好 (" + r.stop_reason + ")");
  // 第 1 块抓完要看一眼确认夹到了, 之后离得远的接着抓; 最后看一眼确认
  expect(eye.looks < 6, "看了 " + std::to_string(eye.looks) + " 次 (每块都看要 6 次)");
  bool all_in = true;
  for (const auto& o : rig.sim->objects()) all_in = all_in && o.box != 0 && !o.held;
  expect(all_in, "都在储物盒里");
}

void test_sort_walls() {
  std::printf("模拟分拣: 贴墙的留下, 挨着凸起的拖开再抓, 其它的都抓走\n");
  SimRig rig(12);  // 拖的时候偏开中心 11 mm 夹住一边
  rig.sim->add_object(40, 140, 20, "red");   // 贴着高 Y 墙
  rig.sim->add_object(100, 20, 20, "red");   // 挨着凸起
  rig.sim->add_object(40, 60, 20, "red");
  rig.sim->add_object(80, 100, 20, "blue");
  auto sim_eye = make_sim_eye(*rig.sim);
  SorterConfig cfg = sim_config();
  cfg.bins = Bins(6);
  cfg.gripper = real_gripper();
  cfg.tray = {-20, -25, 140, 160};
  cfg.wall_height = 14;
  cfg.work_area = {0, 0, 113.6, 150};
  WallEye eye(*sim_eye, obstacle_line(95, 45, 112, 35, 15, cfg.table_z - 15));
  Sorter sorter(*rig.gantry, eye, cfg);
  const SortReport r = sorter.run();
  expect(r.picked == 3 && r.missed == 0 && r.dragged == 1,
         "放好 " + std::to_string(r.picked) + " 块, 拖了 " + std::to_string(r.dragged) + " 次: " + r.stop_reason);
  bool wall = false;
  for (const auto& k : r.left) wall |= k.target.top.y == 140 && k.reason.find("托盘的墙") != std::string::npos;
  expect(r.left.size() == 1 && wall, "剩下贴墙的, 原因说清楚" + (r.left.empty() ? std::string() : ": " + r.left[0].reason));
}

void test_flung() {
  std::printf("夹起来又甩出去 (落在 70 mm 外, 比滑掉的远)\n");
  SimRig rig;
  rig.sim->add_object(30, 60, 20, "red");
  rig.sim->add_object(60, 110, 20, "blue");
  auto sim_eye = make_sim_eye(*rig.sim);
  SlipEye eye(*sim_eye, *rig.sim, "red", 70);
  SorterConfig cfg = sim_config();
  cfg.bins = Bins(6);
  Sorter sorter(*rig.gantry, eye, cfg);
  const SortReport r = sorter.run();
  const bool blue_done = r.per_label.count("blue") && r.per_label.at("blue") == 1;
  expect(blue_done && !r.per_label.count("red") && r.picked == 1 && r.missed == 2,
         "red 不算放好 (没夹到 " + std::to_string(r.missed) + " 次, 放好 " + std::to_string(r.picked) + " 块), blue 照常放好");
}

void test_slipped() {
  std::printf("夹起来又滑掉 (三角块从手指中间滑出来, 落在旁边)\n");
  SimRig rig;
  rig.sim->add_object(60, 60, 20, "red");
  rig.sim->add_object(60, 110, 20, "blue");
  auto sim_eye = make_sim_eye(*rig.sim);
  SlipEye eye(*sim_eye, *rig.sim, "red");
  SorterConfig cfg = sim_config();
  cfg.bins = Bins(6);
  Sorter sorter(*rig.gantry, eye, cfg);
  const SortReport r = sorter.run();
  // red: 第一次 "滑掉" 落在 (75, 60) -> 记一次没夹到, 按新位置再去夹 -> 那里其实没东西, 还在原地 -> 不再试
  const bool blue_done = r.per_label.count("blue") && r.per_label.at("blue") == 1;
  expect(blue_done && !r.per_label.count("red") && r.picked == 1 && r.missed == 2,
         "red 不算放好 (没夹到 " + std::to_string(r.missed) + " 次, 放好 " + std::to_string(r.picked) + " 块), blue 照常放好");
  expect(r.left.size() == 1 && r.left[0].target.label == "red" && r.left[0].reason.find("不再试") != std::string::npos,
         "最后剩下滑掉的 red: " + (r.left.empty() ? std::string("(没有)") : r.left[0].reason));
}

void test_roll_plan() {
  std::printf("Roll 自动选角 (斜长条、任意角三角块、贴墙旋转避让、对称块保持默认角)\n");
  SorterConfig c = demo_config();
  c.bins = Bins(6);
  c.table_z = 55.5;
  c.work_area = {0, 0, 110, 145};
  c.tray = {-30, -26, 138, 190};
  c.wall_height = 14;
  c.gripper.axis = 'y';
  c.gripper.open = 44;
  c.gripper.closed = 17;
  c.gripper.finger = 10;
  c.gripper.finger_width = 21;
  c.gripper.clearance = 2;
  c.gripper.max_width = 34;
  c.gripper.max_skew = 30;
  c.gripper.max_ridge_skew = 35;
  c.gripper.regrasp_skew = 12;
  c.gripper.open_rise = 0;
  c.gripper.use_roll = true;
  c.gripper.roll_offset = 43;
  c.gripper.default_roll = 133;

  auto wedge = [](double x, double y, double angle) {
    const double a = angle * 3.14159265358979 / 180;
    Target t = bar("wedge", x, y, 35.5, 30, 20, angle + 90);
    t.height = 20;
    t.ridge = {{x - 10 * std::cos(a), y - 10 * std::sin(a), 35.5}, {x + 10 * std::cos(a), y + 10 * std::sin(a), 35.5}};
    return t;
  };
  Target hex{"hex", 1, {60, 120, 35.5}};
  hex.height = 20;
  for (int k = 0; k < 6; ++k) {
    const double a = (15 + 60 * k) * 3.14159265358979 / 180;
    hex.footprint.push_back({60 + 11 * std::cos(a), 120 + 11 * std::sin(a), 35.5});
  }
  const std::vector<Target> seen = {
      bar("bar53", 30, 30, 35.5, 39, 21, 53),  // 固定 Y 夹爪抓不了, 转到 R=6° 夹短边 21 mm
      wedge(90, 30, 33),                       // 棱在 33°, R = 33 + 43 = 76° 顺着棱夹
      wedge(30, 90, 0),                        // 棱在 0°, R = 43° 顺着棱夹
      hex,                                     // 对称六边形: 保持默认 R = 133°
  };
  const Plan p = plan(c, seen);
  auto step = [&](const std::string& label, double x) -> const Step* {
    for (const auto& s : p.steps) {
      if (s.target.label == label && std::fabs(s.target.top.x - x) < 1e-6) return &s;
    }
    return nullptr;
  };
  expect(p.steps.size() == 4 && p.skipped.empty(), "带 Roll 时 4 块全部能抓 (实际 " + std::to_string(p.steps.size()) + ")");
  const Step* s_bar = step("bar53", 30);
  const Step* s_w33 = step("wedge", 90);
  const Step* s_w0 = step("wedge", 30);
  const Step* s_hex = step("hex", 60);
  expect(s_bar && !s_bar->regrasp && std::fabs(s_bar->roll - 6.0) < 2.0,
         "53° 长条: 自动选 R=" + fmt(s_bar ? s_bar->roll : -1) + "° (约 6°, 夹短边, 单次夹取)");
  expect(s_w33 && !s_w33->regrasp && std::fabs(s_w33->roll - 76.0) < 2.0,
         "33° 三角块: 自动选 R=" + fmt(s_w33 ? s_w33->roll : -1) + "° (约 76°, 顺棱夹)");
  expect(s_w0 && !s_w0->regrasp && std::fabs(s_w0->roll - 43.0) < 2.0,
         "0° 三角块: 自动选 R=" + fmt(s_w0 ? s_w0->roll : -1) + "° (约 43°, 顺棱夹)");
  expect(s_hex && std::fabs(s_hex->roll - 133.0) < 1.0,
         "对称六边形: 保持默认角 R=" + fmt(s_hex ? s_hex->roll : -1) + "° (零多余旋转)");

  // Roll 偏心位移公式检查: R=133° 零位移; R=43° (-90°) dx=-ex+ey, dy=-ex-ey
  c.gripper.roll_ecc_x = 3.0;
  c.gripper.roll_ecc_y = -0.25;
  const auto [dx0, dy0] = c.gripper.roll_shift(133.0);
  const auto [dx90, dy90] = c.gripper.roll_shift(43.0);
  expect(std::fabs(dx0) < 1e-6 && std::fabs(dy0) < 1e-6, "默认角 R=133° 偏心位移为 (0, 0)");
  expect(std::fabs(dx90 - (-3.25)) < 1e-6 && std::fabs(dy90 - (-2.75)) < 1e-6,
         "R=43° (-90°) 偏心位移精确 (" + fmt(dx90) + ", " + fmt(dy90) + ") mm");
}

void test_sort_mpc() {
  std::printf("MPC 轨迹流 + Roll 完整模拟分拣 (真机参数: 行程 138x145x52, Z 130 mm/s)\n");
  SimConfig sc;
  sc.travel = {138, 145, 52};
  sc.table_z = 55.5;
  sc.drop = {136, 86, 0};
  sc.xy_speed = 150;
  sc.z_speed = 130;
  sc.belt_speed = 158;
  sc.move_xy_accel = 800;
  sc.move_z_accel = 750;
  sc.xy_accel = 3000;
  sc.z_accel = 3000;
  sc.time_scale = 50;
  sc.online_s = sc.calib_s = 10;
  auto setup = make_sim_gantry(sc);
  GantryOptions go;
  go.travel = sc.travel;
  go.reply_timeout_ms = 200;
  go.move_timeout_s = 10;
  Gantry gantry(std::move(setup.link), go);

  setup.sim->add_object(40, 40, 20, "red_cube");
  setup.sim->add_object(95, 55, 20, "blue_cube");
  setup.sim->add_object(60, 110, 15, "yellow_cylinder");
  auto eye = make_sim_eye(*setup.sim);

  SorterConfig cfg;
  cfg.park = {0, 0, 0};
  cfg.look = {{0, 0, 0}, {0, 140, 0}};
  cfg.work_area = {0, 0, 110, 145};
  cfg.tray = {-30, -26, 138, 190};
  cfg.wall_height = 14;
  cfg.drop = sc.drop;
  cfg.table_z = sc.table_z;
  cfg.grip_depth = 12;
  cfg.bins = Bins(6);
  cfg.pick.travel_z = 0;
  cfg.use_mpc = true;
  cfg.z_gap = {0.75, 30, 300, 0.06, 0.2};
  cfg.mpc_limits = {150, 130, 300, 800, 750, 3000};
  cfg.gripper.axis = 'y';
  cfg.gripper.open = 44;
  cfg.gripper.closed = 17;
  cfg.gripper.finger = 10;
  cfg.gripper.finger_width = 21;
  cfg.gripper.finger_length = 34;
  cfg.gripper.body_radius = 26;
  cfg.gripper.clearance = 2;
  cfg.gripper.open_rise = 0;
  cfg.gripper.use_roll = true;
  cfg.gripper.roll_offset = 43;
  cfg.gripper.default_roll = 133;

  Sorter sorter(gantry, *eye, cfg);
  const SortReport r = sorter.run();
  const auto cmds = setup.sim->received();
  const int trj_count = static_cast<int>(std::count_if(
      cmds.begin(), cmds.end(), [](const std::string& line) { return line.rfind("TRJ ", 0) == 0; }));
  expect(r.picked == 3 && r.missed == 0 && r.left.empty(),
         "MPC 放好 " + std::to_string(r.picked) + " 块 (" + r.stop_reason + ")");
  expect(trj_count > 50, "实际走了 TRJ 轨迹流 (共发 " + std::to_string(trj_count) + " 个轨迹点)");
  bool all_in = true;
  for (const auto& o : setup.sim->objects()) all_in = all_in && o.box != 0 && !o.held;
  expect(all_in, "3 块全部准确落入储物盒格子");
}

class MockWristEye final : public IWristEye {
 public:
  MockWristEye(double true_x, double true_y, int empty_checks_before_hold = 0, bool mute_measure_until_empty = false,
               double min_gantry_x = -1e9)
      : true_x_(true_x),
        true_y_(true_y),
        empty_left_(empty_checks_before_hold),
        mute_until_empty_(mute_measure_until_empty),
        min_gantry_x_(min_gantry_x) {}

  bool ready() const override { return true; }
  double latency_s() const override { return 0.0; }

  WristMeasurement measure(const Target& target, const Position& gantry, double /*roll_deg*/,
                           std::uint64_t& frame_seq) override {
    ++frame_seq;
    if (mute_until_empty_ && empty_left_ > 0) return {};
    if (gantry.x < min_gantry_x_ || gantry.z > target.top.z - 10.0) return {};
    ++measure_calls;
    WristMeasurement m;
    m.valid = true;
    m.x = true_x_;
    m.y = true_y_;
    m.residual_mm = std::hypot(true_x_ - target.top.x, true_y_ - target.top.y);
    m.area_ratio = 1.0;
    m.confidence = 0.95;
    return m;
  }

  GraspCheck check_grasp(const Target& /*target*/, double /*roll_deg*/, const task::Gripper& /*gripper*/,
                         std::uint64_t& frame_seq) override {
    ++frame_seq;
    ++check_calls;
    if (empty_left_ > 0) {
      --empty_left_;
      return GraspCheck::Empty;
    }
    return GraspCheck::Holding;
  }

  int measure_calls = 0;
  int check_calls = 0;

 private:
  double true_x_, true_y_;
  int empty_left_;
  bool mute_until_empty_;
  double min_gantry_x_;
};

SorterConfig mpc_real_config(const SimConfig& sc) {
  SorterConfig cfg;
  cfg.park = {0, 0, 0};
  cfg.look = {{0, 0, 0}, {0, 140, 0}};
  cfg.work_area = {0, 0, 112, 145};
  cfg.tray = {-22, -36, 138, 180};
  cfg.wall_height = 14;
  cfg.drop = sc.drop;
  cfg.table_z = sc.table_z;
  cfg.grip_depth = 12;
  cfg.bins = Bins(6);
  cfg.pick.travel_z = 0;
  cfg.use_mpc = true;
  cfg.z_gap = {0.75, 30, 300, 0.06, 0.2};
  cfg.mpc_limits = {150, 130, 300, 800, 750, 3000};
  cfg.gripper.axis = 'y';
  cfg.gripper.open = 44;
  cfg.gripper.closed = 17;
  cfg.gripper.finger = 10;
  cfg.gripper.finger_width = 21;
  cfg.gripper.finger_length = 34;
  cfg.gripper.body_radius = 26;
  cfg.gripper.clearance = 2;
  cfg.gripper.open_rise = 0;
  cfg.gripper.use_roll = true;
  cfg.gripper.roll_offset = 43;
  cfg.gripper.default_roll = 133;
  return cfg;
}

/// 参考托盘和夹爪参数: 远处的墙内侧 X -23, 近处台阶面 X 93, 墙高 14; 龙门行程 X 0~138
SorterConfig wall_config() {
  SimConfig sc;
  sc.table_z = 58.4;
  sc.drop = {136, 80, 0};
  SorterConfig c = mpc_real_config(sc);
  c.use_mpc = false;
  c.travel = {138, 145, 52};
  c.work_area = {-4, -4, 92, 149};
  c.tray = {-23, -36, 93, 180};
  c.gripper.finger = 10.5;
  c.gripper.max_width = 34;
  c.gripper.max_skew = 28;
  c.gripper.max_push = 3;
  c.gripper.roll_ecc_x = 3.0;
  c.gripper.roll_ecc_y = -0.25;
  c.gripper.open_margin = 5;
  c.gripper.open_pulses = {{1.25, 28.4}, {1.32, 33.6}, {1.38, 37.7}, {1.45, 42.0}};
  return c;
}

void test_wall_grasps() {
  std::printf("贴墙的积木 (偏开中心: 重心在胶垫里就抓起来; 中心够不着: 夹住一边拖出来)\n");
  const SorterConfig c = wall_config();
  const double floor = c.table_z;
  auto cube = [&](const std::string& label, double x, double y) {
    Target t = square(label, x, y, floor - 20);
    t.height = 20;
    return t;
  };
  const Step* found = nullptr;
  auto step_at = [&](const Plan& p, double x, double y) -> const Step* {
    for (const auto& st : p.steps) {
      if (std::fabs(st.target.top.x - x) < 1e-6 && std::fabs(st.target.top.y - y) < 1e-6) return &st;
    }
    return nullptr;
  };
  // 1. 贴着远处的墙 (中心 X -12.5, 在行程外 12.5 mm): 胶垫只够得着它靠近的一半, 抬起来重心在胶垫外 -> 拖
  {
    const Plan p = plan(c, {cube("far", -12.5, 70)});
    found = step_at(p, -12.5, 70);
    expect(found && found->drag() && std::fabs(found->roll - 133) < 1 && found->drag_x > 12 && found->drag_x < 17 &&
               std::fabs(found->drag_y) < 0.5,
           "贴远处墙的方块: 沿 Y 夹住靠近的一边, 往 +X 拖 " + fmt(found ? found->drag_x : 0) + " mm (R=" +
               fmt(found ? found->roll : -1) + ")");
    if (found) {
      // 胶垫 (21 mm 宽) 压在面上至少 2 x clearance; 拖过去中心在抓取范围里
      const double pad_lo = found->target.top.x + found->aim_x - 10.5, face_hi = -12.5 + 10;
      expect(face_hi - pad_lo >= 4 && c.work_area.contains(-12.5 + found->drag_x, 70),
             "胶垫压在面上 " + fmt(face_hi - pad_lo) + " mm, 拖到 X " + fmt(-12.5 + found->drag_x) + " (在抓取范围里)");
    }
  }
  // 2. 贴着近处的台阶 (中心 X 82.5, 面在 92.5): 沿 Y 夹、夹爪中点往 -X 偏一点, 重心还在胶垫里 -> 直接抓起来
  {
    const Plan p = plan(c, {cube("near", 82.5, 110)});
    found = step_at(p, 82.5, 110);
    expect(found && !found->drag() && found->aim_x < -1 && found->aim_x >= -8.5 && std::fabs(found->aim_y) < 0.5,
           "贴近处台阶的方块: 直接抓, 夹爪中点往 -X 偏 " + fmt(found ? -found->aim_x : 0) + " mm (最多 8.5)");
  }
  // 3. 拖的路上有别的积木: 先抓路上那块 (能直接抓), 墙边那块这一轮不拖
  {
    const Plan p = plan(c, {cube("far", -12.5, 70), cube("front", 14, 70)});
    const bool front_first = !p.steps.empty() && !p.steps.front().drag() && p.steps.front().target.label == "front";
    expect(front_first && skipped_for(p, -12.5, 70, "拖"),
           "拖的路上有积木: 先抓它, 墙边的不拖 (" + (p.skipped.empty() ? std::string("-") : p.skipped[0].reason) + ")");
  }
  // 4. 两块并排贴着远处的墙 (隔 6 mm): 沿 Y 夹手指放不下, 沿 X 夹手指要伸到墙外 -> 都不拖
  {
    const Plan p = plan(c, {cube("a", -12.5, 60), cube("b", -12.5, 86)});
    expect(p.steps.empty() && p.skipped.size() == 2, "两块并排贴墙 (隔 6 mm): 手指放不下, 都不拖");
  }
  // 5. 能直接抓的不拖 (拖排在最后)
  {
    const Plan p = plan(c, {cube("far", -12.5, 70), cube("mid", 50, 120)});
    expect(p.steps.size() == 2 && !p.steps[0].drag() && p.steps[1].drag(), "先抓能直接抓的, 最后才拖");
  }
}

/// 新托盘 + 新夹爪: 平底龙门 X -20..150, Y -18..163 (比行程大), 平行手指开 50、厚 2.5、宽 14
SorterConfig flat_tray_config(double max_push) {
  SorterConfig c;
  c.park = c.drop = {138, 145, 0};
  c.travel = {138, 145, 52};
  c.work_area = {-14, -14, 152, 159};
  c.tray = {-28, -26, 158, 171};
  c.wall_height = 18;
  c.table_z = 53;
  c.grip_depth = 100;
  c.pick.travel_z = 0;
  auto& g = c.gripper;
  g.axis = 'y';
  g.open = 50;
  g.closed = 14;
  g.finger = 2.5;
  g.finger_width = 14;
  g.finger_length = 50;
  g.clearance = 1.5;
  g.max_skew = 28;
  g.regrasp_skew = 12;
  g.use_roll = true;
  g.roll_offset = 43;
  g.default_roll = 133;
  g.max_push = max_push;
  g.open_margin = 3;
  return c;
}

void test_off_center() {
  std::printf("偏开中心夹 (max_push > 3): 盘比龙门行程大, 角里、边上够不着中心的块\n");
  const double floor = 54;
  auto cube = [&](const std::string& label, double x, double y) {
    Target t = square(label, x, y, floor - 20);
    t.height = 20;
    return t;
  };
  auto step_of = [](const Plan& p, const std::string& label) -> const Step* {
    for (const auto& st : p.steps) {
      if (st.target.label == label) return &st;
    }
    return nullptr;
  };
  auto in_travel = [](const Step& s) {
    const double x = s.target.top.x + s.aim_x, y = s.target.top.y + s.aim_y;
    return x >= -0.3 && x <= 138.3 && y >= -0.3 && y <= 145.3;
  };
  // 1. 两个方向中心都在行程外的角落方块
  {
    const Plan small = plan(flat_tray_config(3), {cube("corner", -10, -8)});
    expect(small.steps.empty() && skipped_for(small, -10, -8, "超出龙门行程"), "角落方块, max_push 3: 超出龙门行程, 夹不了");
    const SorterConfig c = flat_tray_config(12);
    const Plan p = plan(c, {cube("corner", -10, -8)});
    const Step* s = step_of(p, "corner");
    expect(s && s->drag() && in_travel(*s) && std::hypot(s->slide_x, s->slide_y) > 3,
           "max_push 12: 偏开夹住拖出来 (推 " + fmt(s ? std::hypot(s->slide_x, s->slide_y) : 0) + ", 拖 " +
               fmt(s ? std::hypot(s->drag_x, s->drag_y) : 0) + " mm)");
    if (s) {
      const double nx = -10 + s->slide_x + s->drag_x, ny = -8 + s->slide_y + s->drag_y;
      const Plan after = plan(c, {cube("corner", nx, ny)});
      const Step* a = step_of(after, "corner");
      expect(a && !a->drag() && in_travel(*a), "拖到 (" + fmt(nx) + ", " + fmt(ny) + ") 以后能直接夹起来");
    }
  }
  // 2. 贴一边的方块: 偏得多就直接夹, 不用先拖
  {
    const Plan small = plan(flat_tray_config(3), {cube("edge", 50, -8)});
    expect(step_of(small, "edge") && step_of(small, "edge")->drag(), "贴边方块, max_push 3: 只能拖");
    const Plan p = plan(flat_tray_config(12), {cube("edge", 50, -8)});
    const Step* s = step_of(p, "edge");
    // slide 是偏移 (aim) 里沿合拢方向的那部分
    expect(s && !s->drag() && in_travel(*s) && s->slide_y > 3 &&
               std::fabs(s->slide_x * (s->aim_x - s->slide_x) + s->slide_y * (s->aim_y - s->slide_y)) < 1e-6,
           "max_push 12: 直接夹, 合拢时往盘里推 " + fmt(s ? s->slide_y : 0) + " mm");
  }
  // 3. 往盘里推会撞上别的块: 不往那边推。隔 4 mm 还能换个角度斜着推一点; 隔 1.5 mm 就先抓挡着的
  {
    const Plan p = plan(flat_tray_config(12), {cube("edge", 50, -8), cube("block", 50, 16)});
    const Step* s = step_of(p, "edge");
    expect(!p.steps.empty() && p.steps.front().target.label == "block" && (!s || 2 + s->slide_y < 6),
           "里面隔 4 mm 有别的块: 先抓它; 贴边那块往盘里只推 " + fmt(s ? s->slide_y : 0) + " mm, 撞不上");
    const Plan tight = plan(flat_tray_config(12), {cube("edge", 50, -8), cube("block", 50, 13.5)});
    expect(!step_of(tight, "edge") && step_of(tight, "block") && skipped_for(tight, 50, -8, "旁边"),
           "里面隔 1.5 mm: 怎么推都会撞上, 这一轮只抓挡着的");
  }
  // 4. 贴边的小三角块 (两边不对称): 推多少按实际从哪到哪算, 不是按顶面中心偏了多少
  {
    Target tri = cube("tri", 50, -8);
    const double top = tri.top.z;
    tri.footprint = {{50 - 6, -8 - 4, top}, {50 + 6, -8 - 4, top}, {50, -8 + 8, top}};  // 重心在 (50, -8), 沿 Y 不对称
    const Plan p = plan(flat_tray_config(12), {tri});
    const Step* s = step_of(p, "tri");
    double lo = 1e9, hi = -1e9, push = 0, u = 0;
    if (s) {
      const double phi = (s->roll - 43) * 3.14159265358979 / 180, c = std::cos(phi), sn = std::sin(phi);
      for (const auto& q : tri.footprint) {
        const double d = (q.x - 50 - s->aim_x) * c + (q.y + 8 - s->aim_y) * sn;
        lo = std::min(lo, d), hi = std::max(hi, d);
      }
      push = s->slide_x * c + s->slide_y * sn;
      u = s->aim_x * c + s->aim_y * sn;
    }
    expect(s && std::fabs(u) > 3 && std::fabs(push + (lo + hi) / 2) < 0.2 && std::fabs(push - u) > 0.5,
           "不对称的块: 夹爪中点偏 " + fmt(u) + " mm, 合拢时实际挪 " + fmt(push) + " mm");
  }
}

void test_lying() {
  std::printf("躺着的圆柱 (顶面 39 x 11, 高 17.6): 底下按直径 = 高算, 手指离它的真实侧面也要留 clearance\n");
  SorterConfig c = demo_config();
  c.gripper = real_gripper();  // 沿 Y 张开 52, 手指 8 x 15, 转不了
  c.gripper.open_rise = 0;     // 现在的夹爪: 张开时指尖不抬高 (picker.yaml), 比指尖高的邻块手指都不能落上去
  const double floor = c.table_z;
  Target cube = square("red", 60, 60, floor - 20);
  cube.height = 20;
  // 手指外沿在 Y 60 ± 34。圆柱 (长轴顺着 X, "green" 没写放哪, 不抓它) 的顶面轮廓离手指 5.2 mm,
  // 真实侧面 (直径 17.6) 只离 1.9 mm
  auto cylinder = [&](double y, double height) {
    Target t = bar("green", 60, y, floor - 17.6, 39, 11, 0);
    t.height = height;
    return t;
  };
  const double gap = 5.2, near = 60 + 34 + gap + 5.5, far = 60 - 34 - gap - 5.5;
  const Plan unknown = plan(c, {cube, cylinder(near, 0), cylinder(far, 0)});
  const Plan lying = plan(c, {cube, cylinder(near, 17.6), cylinder(far, 17.6)});
  expect(unknown.steps.size() == 1, "不知道高的 (只看轮廓): 手指离两边各 5.2 mm, 能抓");
  std::string why = "-";
  for (const auto& k : lying.skipped) {
    if (k.target.label == "red") why = k.reason;
  }
  expect(lying.steps.empty() && why != "-", "知道是躺着的圆柱: 真实侧面只隔 1.9 mm, 不抓 (" + why + ")");
  // 方块 (20 x 20, 高 20) 不算躺着的: 加不加高都一样
  Target other = square("green", 60, 60 + 34 + gap + 10, floor - 20);
  Target other2 = square("green", 60, 60 - 34 - gap - 10, floor - 20);
  other.height = other2.height = 20;
  expect(plan(c, {cube, other, other2}).steps.size() == 1, "两边是方块 (离手指 5.2 mm): 能抓");
}

void test_finger_flare() {
  std::printf("手指上半截往外撇 (实测外形): 比指尖高的邻块按它顶面的高度躲开手指外沿\n");
  SorterConfig c = demo_config();
  c.gripper = real_gripper();  // 沿 Y 张开, 转不了
  c.gripper.open = 42;
  c.gripper.finger = 10.5;
  c.gripper.finger_width = 21;
  c.gripper.open_rise = 0;
  const double floor = c.table_z;
  Target cube = square("red", 60, 60, floor - 20);
  cube.height = 20;
  // 手指外沿在 Y 60 ± 31.5; 邻块 (20 x 20) 离它 5 mm (11-25 拖六棱柱时远端手指离旁边的方块差不多这么远)
  auto neighbour = [&](double height) {
    Target t = square("green", 60, 60 + 31.5 + 5 + 10, floor - height);
    t.height = height;
    return t;
  };
  expect(plan(c, {cube, neighbour(23)}).steps.size() == 1, "不知道手指外形 (只算指尖): 离 23 mm 高的邻块 5 mm, 能抓");
  c.gripper.profile_heights = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29};
  c.gripper.profile = {
      {17.0, 0.0, -1.4, 0.0, 0.0, 2.0, 3.2, 5.4, 7.3, 10.4, 12.0, 13.5, 14.7, 16.5, 16.2, 16.2, 16.3},
      {42.0, 3.4, -1.0, -0.1, 0.0, 1.1, 2.0, 2.9, 3.8, 4.4, 5.5, 6.2, 9.6, 10.4, 10.1, 10.3, 10.6},
  };
  expect(std::fabs(c.gripper.tip_drop(42) - 3.4) < 1e-9 && std::fabs(c.gripper.tip_drop(29.5) - 1.7) < 1e-9,
         "指尖低多少: 量过的宽度照表, 中间线性插值");
  expect(c.gripper.flare(42, 0) == 0 && std::fabs(c.gripper.flare(42, 16) - 4.95) < 1e-9 &&
             std::fabs(c.gripper.flare(42, 22) - 10.0) < 1e-9,
         "外沿多伸出: 按 h 以下的包络插值");
  // 张开 42 时指尖离底面 8 - 3.4 = 4.6 mm; 23 mm 高的邻块顶面在指尖上 18.4 mm, 那里外沿多伸出 ~6 mm > 5 - clearance
  const Plan tall = plan(c, {cube, neighbour(23)});
  std::string why = "-";
  for (const auto& k : tall.skipped) {
    if (k.target.label == "red") why = k.reason;
  }
  expect(tall.steps.empty() && why.find("多伸出") != std::string::npos, "知道手指往外撇: 23 mm 高的邻块会被压到, 不抓 (" + why + ")");
  // 12 mm 高的邻块顶面在指尖上 7.4 mm, 那里外沿只多伸出 ~1 mm: 能抓
  expect(plan(c, {cube, neighbour(12)}).steps.size() == 1, "12 mm 高的邻块 (外沿只多伸出 1 mm): 能抓");
}

void test_sort_drag() {
  std::printf("模拟分拣: 贴着远处墙的积木 (夹住一边拖出来, 再看一眼, 正常抓走)\n");
  SimConfig sc;
  sc.travel = {138, 145, 52};
  sc.table_z = 58.4;
  sc.drop = {136, 80, 0};
  sc.xy_speed = 150;
  sc.z_speed = 130;
  sc.belt_speed = 158;
  sc.move_xy_accel = 800;
  sc.move_z_accel = 750;
  sc.xy_accel = 3000;
  sc.z_accel = 3000;
  sc.time_scale = 50;
  sc.online_s = sc.calib_s = 10;
  sc.grip_tolerance = 15;  // 模拟只看夹爪中点离积木中心多远: 偏开中心 12.5 mm 夹住一边 (拖) 要放宽
  sc.start = {0, 0, 0};
  auto setup = make_sim_gantry(sc);
  GantryOptions go;
  go.travel = sc.travel;
  go.reply_timeout_ms = 200;
  go.move_timeout_s = 10;
  Gantry gantry(std::move(setup.link), go);
  setup.sim->add_object(-12.5, 70, 20, "far_cube");
  setup.sim->add_object(50, 40, 20, "red_cube");
  auto eye = make_sim_eye(*setup.sim);

  SorterConfig cfg = wall_config();
  cfg.use_mpc = true;
  cfg.drop = sc.drop;
  Sorter sorter(gantry, *eye, cfg);
  const SortReport r = sorter.run();
  bool all_in = true;
  for (const auto& o : setup.sim->objects()) all_in = all_in && o.box != 0 && !o.held;
  expect(r.dragged == 1 && r.picked == 2 && r.missed == 0 && all_in,
         "拖了 " + std::to_string(r.dragged) + " 次, 放好 " + std::to_string(r.picked) + " 块 (" + r.stop_reason + ")");
}

void test_wrist_servo() {
  std::printf("腕部相机实时视觉伺服 (中途 retarget 纠偏 + 判空原地重抓 + 野值保护)\n");
  auto make_rig = [] {
    SimConfig sc;
    sc.travel = {138, 145, 52};
    sc.table_z = 58.4;
    sc.drop = {136, 80, 0};
    sc.xy_speed = 150;
    sc.z_speed = 130;
    sc.belt_speed = 158;
    sc.move_xy_accel = 800;
    sc.move_z_accel = 750;
    sc.xy_accel = 3000;
    sc.z_accel = 3000;
    sc.time_scale = 1.0;  // 实时时钟: 与 MotionDriver 发点节奏完全对齐
    sc.online_s = 0.05;
    sc.calib_s = 0.05;
    return sc;
  };

  // 1. D435i 手眼故意偏 +10 mm (且起飞点看不到, 必须靠飞行中途 x>15 后的 retarget 拉回真中心)
  {
    const SimConfig sc = make_rig();
    auto setup = make_sim_gantry(sc);
    GantryOptions go;
    go.travel = sc.travel;
    go.reply_timeout_ms = 200;
    go.move_timeout_s = 10;
    Gantry gantry(std::move(setup.link), go);
    setup.sim->add_object(70, 75, 20, "green_bar");
    auto sim_eye = make_sim_eye(*setup.sim);
    OffsetEye bad_d435(*sim_eye, 10.0);
    MockWristEye wrist(70.0, 75.0, 0, false, /*min_gantry_x=*/15.0);
    SorterConfig cfg = mpc_real_config(sc);
    Sorter sorter(gantry, bad_d435, cfg);
    sorter.set_wrist_eye(&wrist);
    const SortReport r = sorter.run();
    const auto objs = setup.sim->objects();
    expect(r.picked == 1 && r.missed == 0 && objs[0].box == 1 && !objs[0].held,
           "D435i 偏 +10 mm 时腕部中途 retarget 纠偏成功 (放好 " + std::to_string(r.picked) + " 块, 测量 " +
               std::to_string(wrist.measure_calls) + " 次)");
  }

  // 2. 首次抓空 (模拟被遮挡 + D435i 偏 +10 mm) -> 抬升送投中途腕部判空 -> 立即中止并原地重抓 + 视觉伺服拉正命中
  {
    const SimConfig sc = make_rig();
    auto setup = make_sim_gantry(sc);
    GantryOptions go;
    go.travel = sc.travel;
    go.reply_timeout_ms = 200;
    go.move_timeout_s = 10;
    Gantry gantry(std::move(setup.link), go);
    setup.sim->add_object(60, 70, 20, "blue_cube");
    auto sim_eye = make_sim_eye(*setup.sim);
    OffsetEye bad_d435(*sim_eye, 10.0);
    MockWristEye wrist(60.0, 70.0, /*empty_checks_before_hold=*/2, /*mute_measure_until_empty=*/true);
    SorterConfig cfg = mpc_real_config(sc);
    Sorter sorter(gantry, bad_d435, cfg);
    sorter.set_wrist_eye(&wrist);
    const SortReport r = sorter.run();
    const auto cmds = setup.sim->received();
    const int grabs = static_cast<int>(
        std::count_if(cmds.begin(), cmds.end(), [](const std::string& l) { return l.rfind("GRAB", 0) == 0; }));
    const auto objs = setup.sim->objects();
    expect(r.picked == 1 && r.missed == 0 && objs[0].box == 1 && grabs == 2 && wrist.check_calls >= 3,
           "真抓空后判空触发中途取消并原地重抓纠偏命中 (GRAB " + std::to_string(grabs) + " 次, 判空检查 " +
               std::to_string(wrist.check_calls) + " 次)");
  }

  // 3. 野值保护: 腕部相机偶发 +30 mm 错报 (> max_shift_mm 15 mm) 被拦截, 正常抓走
  {
    const SimConfig sc = make_rig();
    auto setup = make_sim_gantry(sc);
    GantryOptions go;
    go.travel = sc.travel;
    go.reply_timeout_ms = 200;
    go.move_timeout_s = 10;
    Gantry gantry(std::move(setup.link), go);
    setup.sim->add_object(60, 70, 20, "red_cube");
    auto sim_eye = make_sim_eye(*setup.sim);
    MockWristEye wild_wrist(90.0, 70.0, 0);
    SorterConfig cfg = mpc_real_config(sc);
    Sorter sorter(gantry, *sim_eye, cfg);
    sorter.set_wrist_eye(&wild_wrist);
    const SortReport r = sorter.run();
    expect(r.picked == 1 && r.missed == 0, "野值 (+30 mm) 被安全限幅拦截, 依旧准确抓取");
  }
}

}  // namespace


void test_identity() {
  std::printf("积木身份 (分拣前认好的分组, 按位置和高度对上看到的积木)\n");
  Identity id;
  auto block = [](double x, double y, double h, std::string label, int slot, std::string why = {}) {
    IdentityBlock b;
    b.x = x, b.y = y, b.height = h, b.label = std::move(label), b.slot = slot, b.why = std::move(why);
    return b;
  };
  id.add(block(50, 50, 30, "红正方体", 1));
  id.add(block(100, 50, 20, "蓝圆柱", 2));
  id.add(block(50, 120, 25, "", 0, "说不准是哪一种"));
  auto target = [](double x, double y, double h) {
    Target t("auto_3");
    t.top = {x, y, 58.4 - h};
    t.height = h;
    return t;
  };
  // 第一次只比位置 (识别器量的高度和模型不一样, 尖顶差十几毫米): 红正方体识别器量成 20 mm 也对得上, 记下来当基准
  std::vector<Target> seen = {target(52, 48, 20), target(100, 58, 20), target(50, 121, 25), target(150, 150, 20)};
  expect(id.relabel(seen) == 3, "四块里对上三块 (第四块不在计划里)");
  expect(seen[0].label == "红正方体" && seen[1].label == "蓝圆柱", "对上的换成组名 (偏 8 mm 也算)");
  expect(seen[2].label.rfind("不放:", 0) == 0, "不放的那块写明不放: " + seen[2].label);
  expect(seen[3].label.empty(), "对不上的不认识");
  std::vector<Target> taller = {target(50, 50, 35)};
  expect(id.relabel(taller) == 0 && taller[0].label.empty(), "之后按识别器量的高度比: 同一个位置高了 15 mm (叠了一块) 对不上");

  // 抓走红正方体: 下一次看它还在原地 (没夹到) -> 照旧叫红正方体, 分拣才认得出它没被带走
  expect(id.take(seen[0]), "抓走的那块记下来");
  expect(id.pending() == 1, "还没放的只剩蓝圆柱 (说不准的那块不放)");
  std::vector<Target> again = {target(52, 48, 20), target(100, 50, 20)};
  id.relabel(again);
  expect(again[0].label == "红正方体", "没夹到、还在原地的照旧");
  // 再抓走, 这次真的拿走了; 底下露出一块矮的 (原来叠着) -> 不能沿用上面那块的身份
  id.take(again[0]);
  std::vector<Target> after = {target(51, 50, 8), target(100, 50, 20)};
  id.relabel(after);
  expect(after[0].label.empty(), "拿走以后同一位置露出来的矮积木不认识");
  std::vector<Target> later = {target(52, 48, 20)};
  id.relabel(later);
  expect(later[0].label.empty(), "确认拿走了的以后不再对 (同样高的放回来也不算)");
  expect(id.bins().empty(), "这里的计划是手加的, 没有组");

  // 被推开、滑掉的: 离原处 10 mm 以外、40 mm 以内, 高度颜色一样, 一对一才沿用身份
  Identity slide;
  slide.add(block(100, 50, 20, "蓝圆柱", 2));
  slide.add(block(40, 120, 30, "绿正方体", 3));
  std::vector<Target> first = {target(100, 50, 20), target(40, 120, 30)};
  slide.relabel(first);
  slide.take(first[0]);  // 以为抓走了, 其实滑到了 18 mm 外
  std::vector<Target> slid = {target(116, 58, 20), target(40, 120, 30)};
  slide.relabel(slid);
  expect(slid[0].label == "蓝圆柱", "滑到 18 mm 外、高度一样的还叫蓝圆柱 (分拣认得出没带走): " + slid[0].label);
  std::vector<Target> tall = {target(130, 50, 35), target(40, 120, 30)};
  slide.relabel(tall);
  expect(tall[0].label.empty(), "30 mm 外冒出来一块高得多的: 不是它, 不认识");
  Identity two;
  two.add(block(100, 50, 20, "蓝圆柱", 2));
  two.add(block(120, 80, 20, "红圆柱", 4));
  std::vector<Target> both = {target(100, 50, 20), target(120, 80, 20)};
  two.relabel(both);
  std::vector<Target> bumped = {target(112, 66, 20)};  // 两块都只剩一块, 在两块中间
  two.relabel(bumped);
  expect(bumped[0].label.empty(), "两块都可能是它 (位置、高度都对得上): 不认, 免得放错格子");

  // 识别器漏报的 (躺着的五棱柱): 立体所在的地方有够高的障碍点就补一块, 它身上的障碍点去掉
  Identity miss;
  IdentityBlock pent = block(60, 70, 35, "蓝五棱柱", 3);
  pent.z_floor = 58.4;
  pent.x0 = 60, pent.y0 = 70;
  pent.footprint = {{46, 58, 0}, {74, 58, 0}, {74, 82, 0}, {46, 82, 0}};
  pent.ridge = {{60, 58, 0}, {60, 82, 0}};
  miss.add(pent);
  std::vector<Obstacle> obs;
  for (int x = 48; x <= 72; x += 2) {
    for (int y = 60; y <= 80; y += 2) obs.push_back({{double(x), double(y), 58.4 - 33}, 33});
  }
  obs.push_back({{-20, 50, 44}, 14});  // 墙上的一点
  std::vector<Target> none;
  miss.relabel(none, &obs);
  expect(none.size() == 1 && none[0].label == "蓝五棱柱" && none[0].ridge.size() == 2,
         "漏报的五棱柱按立体补上了 (带棱)");
  expect(obs.size() == 1, "它身上的障碍点去掉了, 墙上的还在 (剩 " + std::to_string(obs.size()) + " 个)");
  miss.take(none[0]);
  std::vector<Obstacle> empty_floor = {{{-20, 50, 44}, 14}};
  std::vector<Target> after_take;
  miss.relabel(after_take, &empty_floor);
  expect(after_take.empty() && miss.pending() == 0, "抓走以后那里没有障碍点了: 确认拿走了");
  expect(none[0].camera.x == 0 && none[0].camera.y == 0 && none[0].camera.z == 0,
         "漏报补块不把龙门坐标误塞进 Target::camera");

  // 滑脱重匹配必须同时检查亮度 L: 黑方块 (L=4,a=0,b=0) 与白方块 (L=72,a=-1,b=0) 色度相近, 严禁串台
  Identity bw;
  IdentityBlock blk = block(60, 60, 40, "黑正方体", 1);
  blk.lab = {4.0f, 0.0f, 0.0f};
  blk.has_lab = true;
  bw.add(blk);
  std::vector<Target> t0 = {target(60, 60, 40)};
  t0[0].lab = {4.0f, 0.0f, 0.0f};
  t0[0].has_lab = true;
  bw.relabel(t0);
  bw.take(t0[0]);
  std::vector<Target> white_slid = {target(78, 62, 40)};
  white_slid[0].lab = {72.0f, -1.0f, 0.0f};
  white_slid[0].has_lab = true;
  bw.relabel(white_slid);
  expect(white_slid[0].label.empty(), "黑方块与滑入同高白积木亮度 L 差 68 -> 拒绝串台");

  // 固定侧边相机配置解析 (fixed 节点) 与支架漂移相位相关检测
  std::printf("侧边相机固定外参与支架漂移检测\n");
  cv::Mat bg(360, 640, CV_8UC3, cv::Scalar(20, 80, 170));
  for (int y = 80; y < 280; y += 20) cv::line(bg, {340, y}, {520, y + 10}, cv::Scalar(40, 110, 210), 2);
  cv::rectangle(bg, {380, 120, 90, 110}, cv::Scalar(15, 65, 145), 3);
  double dx0 = 0, dy0 = 0, r0 = 0;
  expect(WristCamera::check_drift_images(bg, bg, dx0, dy0, r0) && std::hypot(dx0, dy0) < 0.5 && r0 > 0.5,
         "相同画面漂移量为 0 px");
  cv::Mat shifted(bg.size(), bg.type(), cv::Scalar(20, 80, 170));
  cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 6.0, 0, 1, -4.0);
  cv::warpAffine(bg, shifted, M, bg.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
  double dx1 = 0, dy1 = 0, r1 = 0;
  expect(WristCamera::check_drift_images(bg, shifted, dx1, dy1, r1) && std::fabs(dx1 - 6.0) < 0.8 &&
             std::fabs(dy1 + 4.0) < 0.8 && r1 > 0.3,
         "人工平移 (+6, -4) px 检出 dx=" + fmt(dx1) + " dy=" + fmt(dy1));
  expect(WristCamera::drift_ok(dx0, dy0, r0) && !WristCamera::drift_ok(dx1, dy1, r1), "原位放行, 平移 7 px 报警");
  // 撞歪 / 装反: 画面和底图对不上, 相关度掉到接近 0 —— 不管算出来偏多少都不能放行
  cv::Mat flipped;
  cv::flip(bg, flipped, -1);
  double dx2 = 0, dy2 = 0, r2 = 0;
  expect(WristCamera::check_drift_images(bg, flipped, dx2, dy2, r2) && !WristCamera::drift_ok(dx2, dy2, r2),
         "画面颠倒 (相关度 " + fmt(r2) + ") 不放行");
  expect(!WristCamera::drift_ok(0.5, 0.5, 0.05), "偏移小但相关度 0.05 也不放行");
  expect(!WristCamera::drift_ok(0.3, -0.2, 0.20), "相关度 0.20 (错位上限) 不放行");
  expect(WristCamera::drift_ok(0.3, -0.2, 0.40), "偏移小且相关度 0.40 (斜坡卡料余量) 正常放行");
}

int main() {
  log::set_level(log::Level::Error);  // 分拣过程的日志太多, 只看测试结果
  const auto t0 = Clock::now();
  try {
    test_hand_eye();
    test_plan();
    test_order();
    test_grasp();
    test_big_blocks();
    test_ridge();
    test_sort();
    test_auto_bins();
    test_misaligned();
    test_slipped();
    test_flung();
    test_fewer_looks();
    test_walls();
    test_sort_walls();
    test_roll_plan();
    test_sort_mpc();
    test_wall_grasps();
    test_off_center();
    test_lying();
    test_finger_flare();
    test_sort_drag();
    test_wrist_servo();
    test_identity();
  } catch (const std::exception& e) {
    std::printf("  [失败] 意外的异常: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n有 %d 项失败" : "\n全部通过", g_failures);
  std::printf(" (%.1f 秒)\n", std::chrono::duration<double>(Clock::now() - t0).count());
  return g_failures ? 1 : 0;
}
