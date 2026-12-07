#include "demo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

#include "vision/hmi/canvas.hpp"
#include "vision/hmi/labels.hpp"

namespace vision::hmi {

namespace {

constexpr float kTravel[3] = {147.5f, 150.0f, 26.0f};
constexpr float kDrop[2] = {147.5f, 70.2f};
constexpr int kImgW = 640, kImgH = 360;
constexpr int kWristW = 480, kWristH = 270;  ///< 夹爪相机 16:9

struct DemoBlock {
  const char* label;
  float x, y;      // 顶面中心 (龙门坐标)
  float a, b;      // 沿 X、沿 Y 的边长
  float angle;     // 度
  float height;
  int slot;
  bool round = false;
};

// 一个托盘的样子: 两块红方块、绿长条、黄三角块、蓝圆柱、橙方块、一块认不出来的
const DemoBlock kBlocks[] = {
    {"red_cube", 42, 112, 20, 20, 14, 20, 1},          {"green_bar", 74, 78, 20, 42, 28, 20, 2},
    {"yellow_triangle", 28, 46, 24, 24, -8, 18, 3},     {"red_cube", 98, 36, 20, 20, -12, 20, 1},
    {"blue_cylinder", 112, 118, 22, 22, 0, 24, 4, true}, {"orange_cube", 124, 64, 20, 20, 33, 20, 5},
    {"", 18, 132, 18, 26, 50, 14, 0},
};
constexpr int kNumBlocks = sizeof(kBlocks) / sizeof(kBlocks[0]);
const char* kClasses[] = {"red_cube", "green_bar", "yellow_triangle", "blue_cylinder", "orange_cube"};
constexpr int kNumClasses = 5;

int class_index(const char* label) {
  for (int i = 0; i < kNumClasses; ++i)
    if (std::string(label) == kClasses[i]) return i;
  return 255;
}

std::vector<Point> footprint(const DemoBlock& b) {
  std::vector<Point> pts;
  const float th = b.angle * static_cast<float>(M_PI) / 180;
  const float c = std::cos(th), s = std::sin(th);
  if (b.round) {
    for (int i = 0; i < 8; ++i) {
      const float t = static_cast<float>(i) * static_cast<float>(M_PI) / 4;
      pts.push_back({b.x + b.a / 2 * std::cos(t), b.y + b.b / 2 * std::sin(t)});
    }
    return pts;
  }
  for (auto [u, v] : {std::pair{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}) {
    const float px = static_cast<float>(u) * b.a / 2, py = static_cast<float>(v) * b.b / 2;
    pts.push_back({b.x + c * px - s * py, b.y + s * px + c * py});
  }
  return pts;
}

/// 龙门坐标 (顶面高 h) -> 相机画面 (0~1)。相机在托盘 +X 那头斜着往 -X 看: 远处 (X 小) 在上面, Y = 0 在右边
Point project(float x, float y, float h) {
  const float t = std::clamp(x / kTravel[0], -0.2f, 1.2f);
  const float half = 0.30f + 0.22f * t;
  const float v = 0.10f + 0.78f * std::pow(std::max(t, 0.0f), 0.85f) - h * 0.0045f * (0.6f + 0.5f * t);
  return {0.5f + (75 - y) / 75 * half, v};
}

/// 托盘、投放点、类别 (格子和计数清零)
void fill_scene(State& s) {
  s.map.travel[0] = kTravel[0], s.map.travel[1] = kTravel[1], s.map.travel[2] = kTravel[2];
  s.map.tray[0] = 4, s.map.tray[1] = 6, s.map.tray[2] = 142, s.map.tray[3] = 146;
  s.map.drop[0] = kDrop[0], s.map.drop[1] = kDrop[1];
  s.map.has_drop = 1;
  s.n_classes = kNumClasses;
  for (int i = 0; i < kNumClasses; ++i) {
    ClassView& c = s.classes[i];
    copy_text(c.label, kClasses[i]);
    c.slot = 0;
    c.done = 0;
  }
}

/// 看到的积木: skip_from 以后的不抓, picked_through 以前的已经抓走了, 剩下的按顺序编号
void fill_blocks(State& s, int skip_from = kNumBlocks, int picked_through = 0) {
  s.n_blocks = kNumBlocks;
  int order = 1;
  for (int i = 0; i < kNumBlocks; ++i) {
    const DemoBlock& d = kBlocks[i];
    BlockView& b = s.blocks[i];
    b = BlockView{};
    b.cls = static_cast<std::uint8_t>(class_index(d.label));
    b.x = d.x, b.y = d.y, b.z = kTravel[2] - d.height;
    const auto pts = footprint(d);
    b.n_map = b.n_image = static_cast<std::uint8_t>(pts.size());
    for (std::size_t k = 0; k < pts.size(); ++k) {
      b.map[k][0] = pts[k].x, b.map[k][1] = pts[k].y;
      const Point p = project(pts[k].x, pts[k].y, d.height);
      b.image[k][0] = p.x, b.image[k][1] = p.y;
    }
    if (!d.label[0] || i >= skip_from) {
      b.flags = kSkipped;
      copy_text(b.note, d.label[0] ? "没夹到过, 不再试" : "认不出来");
      continue;
    }
    if (i < picked_through) {
      b.flags = kPicked;
      continue;
    }
    b.order = static_cast<std::uint8_t>(order++);
    if (b.order == 1) b.flags = kNext;
  }
}

/// 假的相机画面: 灰色桌面、白色托盘、积木 (侧面暗一点, 顶面亮一点); 夹爪在 (gx, gy, gz) 时画两根手指
std::vector<std::uint8_t> render_image(const State& s, bool gripper, float gx, float gy, float gz, bool holding) {
  Canvas c(kImgW, kImgH);
  for (int y = 0; y < kImgH; ++y)
    c.fill_rect({0, static_cast<float>(y), kImgW, 1}, mix(rgb(0x2E3236), rgb(0x4A4E52), static_cast<float>(y) / kImgH));
  auto px = [](Point p) { return Point{p.x * kImgW, p.y * kImgH}; };
  const float* t = s.map.tray;
  c.fill_polygon({px(project(t[0] - 6, t[1] - 6, 0)), px(project(t[0] - 6, t[3] + 6, 0)), px(project(t[2] + 6, t[3] + 6, 0)),
                  px(project(t[2] + 6, t[1] - 6, 0))},
                 rgb(0xB9BCB8));
  c.fill_polygon({px(project(t[0], t[1], 0)), px(project(t[0], t[3], 0)), px(project(t[2], t[3], 0)), px(project(t[2], t[1], 0))},
                 rgb(0xDADCD6));
  for (int i = 0; i < s.n_blocks; ++i) {
    const BlockView& b = s.blocks[i];
    if (b.flags & kPicked) continue;
    const DemoBlock& d = kBlocks[i];
    Color col = d.label[0] ? class_color(d.label) : rgb(0x7A6A58);
    std::vector<Point> base, top;
    for (int k = 0; k < b.n_map; ++k) {
      base.push_back(px(project(b.map[k][0], b.map[k][1], 0)));
      top.push_back(px(project(b.map[k][0], b.map[k][1], d.height)));
    }
    for (std::size_t k = 0; k < base.size(); ++k) {
      const std::size_t n = (k + 1) % base.size();
      c.fill_polygon({base[k], base[n], top[n], top[k]}, mix(col, rgb(0x000000), 0.35f));
    }
    c.fill_polygon(top, mix(col, rgb(0xFFFFFF), 0.12f));
  }
  if (gripper) {
    // 手指沿 Y 张开 (roll 120); 抬得越高画得越靠上
    const float h = (kTravel[2] - gz) + 18;
    const float half = holding ? 11 : 24;
    for (float sgn : {-1.0f, 1.0f}) {
      const Point a = px(project(gx, gy + sgn * half, h + 34)), b = px(project(gx, gy + sgn * half, h));
      c.line(a, b, 7, rgb(0x2A2A2E));
    }
    const Point l = px(project(gx, gy - 30, h + 34)), r = px(project(gx, gy + 30, h + 34));
    c.line(l, r, 12, rgb(0x34343A));
    c.line(px(project(gx, gy, h + 34)), px(project(gx, gy, h + 90)), 16, rgb(0x3E3E44));
  }
  std::vector<std::uint8_t> bgr(static_cast<std::size_t>(kImgW) * kImgH * 3);
  for (int y = 0; y < kImgH; ++y) {
    const std::uint8_t* in = c.data() + static_cast<std::size_t>(y) * c.stride();
    std::uint8_t* out = bgr.data() + static_cast<std::size_t>(y) * kImgW * 3;
    for (int x = 0; x < kImgW; ++x) out[x * 3] = in[x * 4], out[x * 3 + 1] = in[x * 4 + 1], out[x * 3 + 2] = in[x * 4 + 2];
  }
  return bgr;
}

void add_event(State& s, std::int64_t t, Level l, const std::string& text) {
  EventView& e = s.events[s.n_events % State::kMaxEvents];
  e.unix_ms = t;
  e.level = l;
  copy_text(e.text, text);
  ++s.n_events;
}

void ready_gantry(GantryView& g, std::int64_t now, float x, float y, float z) {
  g.link = 1;
  g.state = 2;
  g.x = x, g.y = y, g.z = z;
  g.roll = 120;
  g.grip_pulse = 1.75f;
  g.gripper = 1;
  g.box = 1;
  g.unix_ms = now;
}

/// 假的夹爪相机画面 (从上往下看): 浅色托盘底、正下方一块积木 (顶面颜色)、两根手指的胶垫在画面下边两侧
std::vector<std::uint8_t> render_wrist(Color block, bool holding) {
  Canvas c(kWristW, kWristH);
  for (int y = 0; y < kWristH; ++y)
    c.fill_rect({0, static_cast<float>(y), kWristW, 1}, mix(rgb(0xC9CCC6), rgb(0xE2E4DE), static_cast<float>(y) / kWristH));
  const float cx = kWristW / 2.0f, cy = kWristH * 0.55f, half = holding ? 46 : 40;
  c.fill_polygon({{cx - half, cy - half}, {cx + half, cy - half}, {cx + half, cy + half}, {cx - half, cy + half}},
                 mix(block, rgb(0xFFFFFF), 0.1f));
  const float gap = holding ? half + 4 : 118;
  for (float sgn : {-1.0f, 1.0f}) {
    const float fx = cx + sgn * gap;
    c.fill_polygon({{fx - 14, kWristH * 0.35f}, {fx + 14, kWristH * 0.35f}, {fx + 18, kWristH}, {fx - 18, kWristH}}, rgb(0x1C1C20));
  }
  std::vector<std::uint8_t> bgr(static_cast<std::size_t>(kWristW) * kWristH * 3);
  for (int y = 0; y < kWristH; ++y) {
    const std::uint8_t* in = c.data() + static_cast<std::size_t>(y) * c.stride();
    std::uint8_t* out = bgr.data() + static_cast<std::size_t>(y) * kWristW * 3;
    for (int x = 0; x < kWristW; ++x) out[x * 3] = in[x * 4], out[x * 3 + 1] = in[x * 4 + 1], out[x * 3 + 2] = in[x * 4 + 2];
  }
  return bgr;
}

}  // namespace

std::vector<DemoScene> demo_scenes(std::int64_t now) {
  std::vector<DemoScene> out;

  {  // 开机以后任务程序还没运行过: 两路相机是 hmi 自己开的实时画面 (不叠积木轮廓)
    DemoScene d;
    d.name = "1-no-task";
    State empty;
    fill_scene(empty);
    fill_blocks(empty, kNumBlocks, 0);
    d.image = render_image(empty, false, 0, 0, 0, false);
    d.image_width = kImgW, d.image_height = kImgH;
    d.wrist = render_wrist(rgb(0xC9CCC6), false);
    d.wrist_width = kWristW, d.wrist_height = kWristH;
    out.push_back(std::move(d));
  }
  {  // 运行中 (相机画面)
    DemoScene d;
    d.name = "2-running";
    d.has_state = d.alive = true;
    State& s = d.state;
    copy_text(s.app, "picker");
    copy_text(s.mode, "真机");
    s.phase = Phase::Moving;
    fill_scene(s);
    fill_blocks(s, kNumBlocks, 2);
    s.blocks[2].flags = kNext;  // 前两块抓走了, 下一块是黄三角块
    copy_text(s.activity, "去夹 " + class_name("yellow_triangle") + " (第 3 块)");
    s.started_unix_ms = now - 74'000;
    s.picked = 2, s.on_tray = 5, s.pickable = 4;
    s.classes[0].slot = 1, s.classes[0].done = 1;
    s.classes[1].slot = 2, s.classes[1].done = 1;
    s.classes[2].slot = 3;
    ready_gantry(s.gantry, now, 46, 60, 8.5f);
    s.gantry.busy = 1;
    s.map.has_target = 1, s.map.target[0] = 28, s.map.target[1] = 46, s.map.target[2] = 14;
    add_event(s, now - 52'000, Level::Info, "看了一眼: 7 块, 能抓 5 块");
    add_event(s, now - 41'000, Level::Good, "红方块 放进第 1 格");
    add_event(s, now - 30'000, Level::Info, "看了一眼: 6 块, 能抓 4 块");
    add_event(s, now - 18'000, Level::Good, "绿长条 放进第 2 格");
    add_event(s, now - 6'000, Level::Info, "不抓 不认识的: 认不出来");
    add_event(s, now - 1'000, Level::Info, "去夹 黄三角 (第 3 块)");
    d.image = render_image(s, true, 46, 60, 8.5f, false);
    d.image_width = kImgW, d.image_height = kImgH;
    d.image_from_board = true;
    d.wrist = render_wrist(class_color("yellow_triangle"), false);
    d.wrist_width = kWristW, d.wrist_height = kWristH;
    out.push_back(std::move(d));
  }
  {  // 运行中, 没有相机画面 (模拟): 俯视图
    DemoScene d;
    d.name = "3-map";
    d.has_state = d.alive = true;
    State& s = d.state;
    copy_text(s.app, "picker");
    copy_text(s.mode, "模拟");
    s.phase = Phase::Moving;
    fill_scene(s);
    fill_blocks(s, kNumBlocks, 3);
    s.blocks[3].flags = kNext;
    copy_text(s.activity, "抬起来, 去投放口 (第 1 格)");
    s.started_unix_ms = now - 131'000;
    s.picked = 3, s.on_tray = 4, s.pickable = 3;
    for (int i = 0; i < 3; ++i) s.classes[i].slot = static_cast<std::uint8_t>(i + 1), s.classes[i].done = 1;
    ready_gantry(s.gantry, now, 120, 66, 3.2f);
    s.gantry.gripper = 2;
    s.gantry.box = 1;
    s.gantry.busy = 1 | 2;
    s.map.has_target = 1, s.map.target[0] = kDrop[0], s.map.target[1] = kDrop[1];
    add_event(s, now - 9'000, Level::Good, "黄三角 放进第 3 格");
    add_event(s, now - 3'000, Level::Info, "夹住 红方块");
    out.push_back(std::move(d));
  }
  {  // 出错
    DemoScene d;
    d.name = "4-error";
    d.has_state = d.alive = true;
    State& s = d.state;
    copy_text(s.app, "picker");
    copy_text(s.mode, "真机");
    s.phase = Phase::Failed;
    fill_scene(s);
    fill_blocks(s, kNumBlocks, 3);
    copy_text(s.activity, "停下了: 抬不起来");
    s.alert_level = Level::Error;
    copy_text(s.alert, "抬不起来: Z 轴卡住了 (Stuck)");
    copy_text(s.hint, "夹爪可能勾住了托盘边上的东西。先看一眼, 处理好以后用 gantry_ctl 抬起来, 再重新运行 picker。不会自动重试。");
    s.started_unix_ms = now - 95'000;
    s.picked = 3, s.missed = 1, s.on_tray = 4;
    for (int i = 0; i < 3; ++i) s.classes[i].slot = static_cast<std::uint8_t>(i + 1), s.classes[i].done = 1;
    ready_gantry(s.gantry, now, 98, 36, 14.6f);
    s.gantry.gripper = 2;
    add_event(s, now - 2'000, Level::Error, "抬不起来: Z 轴卡住了");
    d.image = render_image(s, true, 98, 36, 14.6f, true);
    d.image_width = kImgW, d.image_height = kImgH;
    d.image_from_board = true;
    d.wrist = render_wrist(class_color("red_cube"), true);
    d.wrist_width = kWristW, d.wrist_height = kWristH;
    out.push_back(std::move(d));
  }
  {  // 等标定
    DemoScene d;
    d.name = "5-calibrating";
    d.has_state = d.alive = true;
    State& s = d.state;
    copy_text(s.app, "picker");
    copy_text(s.mode, "真机");
    s.phase = Phase::Calibrating;
    copy_text(s.activity, "等下位机标定 (大约 20 秒)");
    s.started_unix_ms = now - 8'000;
    s.gantry.link = 1;
    s.gantry.state = 1;
    s.gantry.unix_ms = now;
    s.gantry.roll = -1;
    add_event(s, now - 7'000, Level::Info, "已连接 /dev/gantry: 下位机故障 (急停)");
    add_event(s, now - 6'000, Level::Warn, "下位机在故障状态, 重新标定");
    out.push_back(std::move(d));
  }
  {  // 任务程序没在运行, 上次出错退出了: 相机照常实时显示, 其余是上次留下的
    DemoScene d;
    d.name = "6-last-failed";
    d.has_state = true;
    State& s = d.state;
    copy_text(s.app, "picker");
    copy_text(s.mode, "真机");
    s.phase = Phase::Failed;
    s.phase_unix_ms = now - 12 * 60'000;
    fill_scene(s);
    fill_blocks(s, kNumBlocks, 3);
    copy_text(s.activity, "停下了: 卡住了");
    s.picked = 6, s.missed = 1, s.on_tray = 3;
    for (int i = 0; i < 3; ++i) s.classes[i].slot = static_cast<std::uint8_t>(i + 1), s.classes[i].done = 2;
    ready_gantry(s.gantry, now - 12 * 60'000, 17.3f, 87.4f, 45.3f);
    s.alert_level = Level::Error;
    copy_text(s.alert, "卡住了, 已经停下");
    copy_text(s.hint, "夹爪可能勾住了墙或者别的积木。先人工看一下, 处理好再运行 picker。不会自动重试");
    add_event(s, now - 12 * 60'000, Level::Error, "跟不上轨迹: 往下顶到东西了");
    d.image = render_image(s, false, 0, 0, 0, false);
    d.image_width = kImgW, d.image_height = kImgH;
    d.wrist = render_wrist(rgb(0xC9CCC6), false);
    d.wrist_width = kWristW, d.wrist_height = kWristH;
    out.push_back(std::move(d));
  }
  {  // 常驻视觉 (推积木): 每块写颜色 + 形状, 一块看不全; 槽位表来自 tools/slots.py 写的文件
    DemoScene d;
    d.name = "7-watch-push";
    d.has_state = d.alive = true;
    State& s = d.state;
    copy_text(s.app, "picker");
    copy_text(s.mode, "视觉");
    s.phase = Phase::Looking;
    fill_scene(s);
    fill_blocks(s, kNumBlocks, 2);
    for (int i = 0; i < kNumBlocks; ++i) {
      s.blocks[i].order = 0;
      s.blocks[i].flags &= static_cast<std::uint8_t>(~(kNext | kSkipped));
      if (s.blocks[i].cls == 255) s.blocks[i].flags |= kHidden;
    }
    copy_text(s.activity, "实时识别");
    s.on_tray = kNumBlocks - 2;
    for (int i = 0; i < kNumClasses; ++i) s.classes[i].left = 0;
    for (int i = 2; i < kNumBlocks; ++i)
      if (s.blocks[i].cls < kNumClasses) ++s.classes[s.blocks[i].cls].left;
    d.slots = parse_slots("1 red_cube 2\n2 green_bar 1\n3 white_cylinder 1\n");
    d.image = render_image(s, false, 0, 0, 0, false);
    d.image_width = kImgW, d.image_height = kImgH;
    d.image_from_board = true;
    d.wrist = render_wrist(rgb(0xC9CCC6), false);
    d.wrist_width = kWristW, d.wrist_height = kWristH;
    out.push_back(std::move(d));
  }
  return out;
}

void run_demo(Publisher& pub, const std::atomic<bool>& stop) {
  using namespace std::chrono;
  auto sleep_ms = [&](int ms) {
    for (int t = 0; t < ms && !stop; t += 20) std::this_thread::sleep_for(milliseconds(20));
  };
  float gx = 0, gy = 0, gz = 0;
  bool holding = false;
  std::int64_t last_image = 0;
  auto publish_image = [&](bool force) {
    const std::int64_t now = unix_ms_now();
    if (!force && now - last_image < 100) return;
    last_image = now;
    const State s = pub.state();
    const auto img = render_image(s, true, gx, gy, gz, holding);
    pub.image(img.data(), kImgW, kImgH, kImgW * 3);
    const auto wrist = render_wrist(holding ? rgb(0xE5484D) : rgb(0xC9CCC6), holding);
    pub.wrist_image(wrist.data(), kWristW, kWristH, kWristW * 3);
  };
  auto set_gantry = [&](std::uint8_t busy) {
    pub.update([&](State& s) {
      ready_gantry(s.gantry, unix_ms_now(), gx, gy, gz);
      s.gantry.gripper = holding ? 2 : 1;
      s.gantry.busy = busy;
    });
  };
  // 走直线 (梯形速度的样子), 边走边更新位置和画面
  auto move = [&](float x, float y, float z) {
    pub.update([&](State& s) {
      s.map.has_target = 1;
      s.map.target[0] = x, s.map.target[1] = y, s.map.target[2] = z;
    });
    const float x0 = gx, y0 = gy, z0 = gz;
    const float dist = std::hypot(x - x0, y - y0) + 4 * std::fabs(z - z0);
    const int steps = std::max(8, static_cast<int>(dist / 4));
    for (int i = 1; i <= steps && !stop; ++i) {
      const float t = static_cast<float>(i) / steps;
      const float e = t * t * (3 - 2 * t);
      gx = x0 + (x - x0) * e, gy = y0 + (y - y0) * e, gz = z0 + (z - z0) * e;
      set_gantry(1);
      publish_image(false);
      sleep_ms(40);
    }
    pub.update([](State& s) { s.map.has_target = 0; });
  };

  while (!stop) {
    pub.update([&](State& s) {
      const std::string app = s.app;
      s = State{};
      copy_text(s.app, app);
      copy_text(s.mode, "演示");
      s.started_unix_ms = unix_ms_now();
      fill_scene(s);
      fill_blocks(s);
      for (int i = 0; i < s.n_blocks; ++i) s.blocks[i].flags &= static_cast<std::uint8_t>(~kNext), s.blocks[i].order = 0;
    });
    gx = gy = gz = 0;
    holding = false;
    pub.phase(Phase::Starting, "连接下位机和相机");
    pub.event(Level::Info, "演示: 假的分拣过程 (没有连机器)");
    sleep_ms(1500);
    pub.phase(Phase::Calibrating, "等下位机标定");
    pub.update([&](State& s) {
      s.gantry.link = 1, s.gantry.state = 1, s.gantry.unix_ms = unix_ms_now();
    });
    sleep_ms(2500);
    set_gantry(0);
    pub.event(Level::Good, "下位机就绪");

    int missed_once = 0;
    for (int i = 0; i < kNumBlocks && !stop; ++i) {
      if (!kBlocks[i].label[0]) continue;
      pub.phase(Phase::Looking, "让开相机, 看一眼");
      move(0, 0, 0);
      pub.update([&](State& s) {
        fill_blocks(s, kNumBlocks, 0);
        int left = 0, can = 0, order = 1;
        for (int k = 0; k < s.n_blocks; ++k) {
          BlockView& b = s.blocks[k];
          if (k < i && kBlocks[k].label[0]) {
            b.flags = kPicked, b.order = 0;
            continue;
          }
          ++left;
          if (b.flags & kSkipped) continue;
          ++can;
          b.order = static_cast<std::uint8_t>(order++);
          b.flags = b.order == 1 ? kNext : 0;
        }
        s.on_tray = left, s.pickable = can;
      });
      publish_image(true);
      {
        const State s = pub.state();
        pub.event(Level::Info, "看了一眼: " + std::to_string(s.on_tray) + " 块, 能抓 " + std::to_string(s.pickable) + " 块");
      }
      sleep_ms(700);
      const DemoBlock& d = kBlocks[i];
      const std::string name = class_name(d.label);
      pub.phase(Phase::Moving, "去夹 " + name + " (第 " + std::to_string(i + 1) + " 块)");
      move(d.x, d.y, kTravel[2] - d.height + 6);
      pub.phase(Phase::Gripping, "夹 " + name);
      sleep_ms(600);
      if (i == 1 && !missed_once) {
        // 演示一次没夹到
        missed_once = 1;
        pub.phase(Phase::Moving, "抬起来");
        move(d.x, d.y, 0);
        pub.update([](State& s) { ++s.missed; });
        pub.event(Level::Warn, name + " 没夹到 (还在原地), 再看一眼");
        --i;
        continue;
      }
      holding = true;
      pub.update([&](State& s) {
        s.blocks[i].flags = kPicked;
        const int c = class_index(d.label);
        if (c != 255) s.classes[c].slot = static_cast<std::uint8_t>(d.slot);
      });
      pub.phase(Phase::Moving, "抬起来, 去投放口 (第 " + std::to_string(d.slot) + " 格)");
      move(d.x, d.y, 0);
      move(kDrop[0], kDrop[1], 0);
      pub.phase(Phase::Gripping, "松开, 放进第 " + std::to_string(d.slot) + " 格");
      sleep_ms(500);
      holding = false;
      pub.update([&](State& s) {
        ++s.picked;
        const int c = class_index(d.label);
        if (c != 255) ++s.classes[c].done;
        s.gantry.box = static_cast<std::int8_t>(d.slot);
      });
      pub.event(Level::Good, name + " 放进第 " + std::to_string(d.slot) + " 格");
    }
    if (stop) break;
    move(0, 0, 0);
    pub.phase(Phase::Done, "托盘上没有能抓的积木了");
    pub.event(Level::Good, "分拣完成");
    sleep_ms(5000);
    pub.phase(Phase::Failed, "停下了: 抬不起来");
    pub.alert(Level::Error, "抬不起来: Z 轴卡住了 (Stuck)",
              "演示的故障: 真机上会停在这里, 等人处理。处理好以后重新运行 picker。");
    pub.event(Level::Error, "抬不起来: Z 轴卡住了");
    sleep_ms(6000);
    pub.alert(Level::Info, "");
  }
}

}  // namespace vision::hmi
