// 屏幕界面: 字体、画布、PNG、状态板 (跨进程读写一致、程序崩溃、接管、旧布局重建)、各个页面画得出来
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>

#include "demo.hpp"
#include "ui.hpp"
#include "vision/hmi/board.hpp"
#include "vision/hmi/canvas.hpp"
#include "vision/hmi/font.hpp"
#include "vision/hmi/labels.hpp"
#include "vision/hmi/png.hpp"
#include "vision/hmi/records.hpp"
#include "vision/hmi/slots.hpp"

namespace {

using namespace vision::hmi;
using Clock = std::chrono::steady_clock;

int g_failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "通过" : "失败", what.c_str());
  if (!ok) ++g_failures;
}

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a, b, c);
  return buf;
}

/// 每个测试用自己的状态板名字, 不碰正在用的 /vision_hmi
std::string board_name(const char* tag) { return "/vision_hmi_test_" + std::to_string(getpid()) + "_" + tag; }

struct Cleanup {
  std::string name;
  ~Cleanup() { shm_unlink(name.c_str()); }
};

bool valid_utf8(const char* s) {
  const std::string_view v(s);
  for (std::size_t i = 0; i < v.size();)
    if (next_utf8(v, i) == 0xFFFD) return false;
  return true;
}

void test_fonts(const FontSet& fonts) {
  std::printf("1. 字体\n");
  const Font& m = fonts.get("m");
  expect(m.size() == 22 && m.has(U'就') && m.has(U'绪') && m.has(U'A') && m.has(U'°'),
         "正文 22 px: 汉字、ASCII、° 都有");
  expect(fonts.get("s").has(U'啊') && fonts.get("s").has(U'座') && fonts.get("m").has(U'耦'),
         "小字号有全部常用字 (GB2312 一级的第一个 \"啊\"、最后一个 \"座\") 和源码里的生僻字");
  const float w = m.width("就绪");
  expect(std::fabs(w - 44) < 2, fmt("\"就绪\" 宽 %.1f px (两个 22 px 的字)", w));
  const Glyph& missing = m.glyph(U'\U0001F600');
  expect(missing.advance64 > 0 && missing.bits, "没有的字画成 \"□\"");
  bool threw = false;
  try {
    fonts.get("nope");
  } catch (const std::out_of_range&) {
    threw = true;
  }
  expect(threw, "没有的字号: 抛 out_of_range");
  std::size_t i = 0;
  const std::string bad = "\xE5\xB0";  // 截断的 "就"
  expect(next_utf8(bad, i) == 0xFFFD, "坏的 UTF-8 读成 U+FFFD, 不越界");
}

void test_canvas(const FontSet& fonts) {
  std::printf("2. 画布\n");
  Canvas c(200, 200);
  auto coverage = [&](const std::function<void()>& draw) {
    c.clear({0, 0, 0});
    draw();
    double sum = 0;
    for (int y = 0; y < c.height(); ++y)
      for (int x = 0; x < c.width(); ++x) sum += c.at(x, y).g / 255.0;
    return sum;
  };
  const double disc = coverage([&] { c.disc({100.3f, 99.6f}, 40, {255, 255, 255}); });
  expect(std::fabs(disc - M_PI * 1600) < 0.01 * M_PI * 1600, fmt("圆的面积 %.0f (理论 %.0f, 抗锯齿)", disc, M_PI * 1600));
  const double poly = coverage([&] { c.fill_polygon({{20, 20}, {120, 20}, {20, 120}}, {255, 255, 255}); });
  expect(std::fabs(poly - 5000) < 60, fmt("三角形面积 %.0f (理论 5000)", poly));
  const double half = coverage([&] { c.fill_rect({10, 10, 50, 50}, {255, 255, 255, 128}); });
  expect(std::fabs(half - 2500 * 128 / 255.0) < 30, "半透明的矩形按透明度混合");
  const double rr = coverage([&] { c.fill_round_rect({10, 10, 100, 60}, 10, {255, 255, 255}); });
  expect(std::fabs(rr - (6000 - (400 - M_PI * 100))) < 40, fmt("圆角矩形面积 %.0f", rr));
  c.clip({0, 0, 100, 200});
  const double clipped = coverage([&] { c.fill_rect({50, 0, 100, 10}, {255, 255, 255}); });
  c.unclip();
  expect(std::fabs(clipped - 500) < 1, "裁剪框外面不画");
  const double txt = coverage([&] { c.text(fonts.get("m"), 10, 50, "就绪 READY", {255, 255, 255}); });
  expect(txt > 100, "写字有笔画");

  // 双线性贴图: 2x2 的图放大到 100x100, 角上是原来的颜色
  const std::uint8_t img[12] = {0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0};
  c.clear({});
  c.blit_bgr(img, 2, 2, 6, {0, 0, 100, 100});
  expect(c.at(0, 0).g == 0 && c.at(99, 0).g == 255 && c.at(0, 99).g == 255 && std::abs(c.at(50, 50).g - 128) < 10,
         "贴图: 放大 50 倍, 角上颜色对, 中间是混合的");

  const Font& m = fonts.get("m");
  const std::string long_text = "抬不起来: Z 轴卡住了, 夹爪可能勾住了托盘边上的东西";
  const std::string fit = fit_text(m, long_text, 200);
  expect(m.width(fit) <= 200 && fit.size() < long_text.size() && fit.find("…") != std::string::npos && valid_utf8(fit.c_str()),
         "放不下就截短加省略号: \"" + fit + "\"");
  const auto lines = wrap_text(m, long_text, 200, 3);
  bool fits = !lines.empty() && lines.size() <= 3;
  // 行首的标点挂在上一行末尾, 最多超出一个字
  for (const auto& l : lines) fits = fits && m.width(l) <= 200 + m.width("。") && valid_utf8(l.c_str());
  expect(fits, fmt("折行: %.0f 行, 每行不超过 200 px", static_cast<double>(lines.size())));
  const std::string ten = "一二三四五六七八九十";
  const auto punct = wrap_text(m, ten + "。后面的字", m.width(ten), 3);
  expect(punct.size() == 2 && punct[0] == ten + "。" && punct[1] == "后面的字", "句号不放在行首: \"" + punct[0] + "\"");
  const auto en = wrap_text(m, "lift failed while holding the block", 160, 4);
  expect(en.size() >= 2 && en[0].back() != ' ' && en[0].find("hol") == std::string::npos, "英文在空格处断行: \"" + en[0] + "\"");
}

void test_png() {
  std::printf("3. PNG\n");
  Canvas c(33, 7);
  c.clear({10, 20, 30});
  const std::string path = std::filesystem::temp_directory_path() / ("test_hmi_" + std::to_string(getpid()) + ".png");
  write_png(path, c);
  std::ifstream in(path, std::ios::binary);
  std::string data((std::istreambuf_iterator<char>(in)), {});
  std::filesystem::remove(path);
  const std::size_t raw = 7 * (33 * 3 + 1);
  const std::size_t expect_size = 8 + 25 + (12 + 2 + 5 + raw + 4) + 12;
  expect(data.size() == expect_size && data.compare(1, 3, "PNG") == 0 && static_cast<unsigned char>(data[19]) == 33 &&
             static_cast<unsigned char>(data[23]) == 7,
         fmt("文件头、宽高、大小 (%.0f 字节) 对", static_cast<double>(data.size())));
}

void test_board_basic() {
  std::printf("4. 状态板: 读写、事件、画面、退出\n");
  const std::string name = board_name("basic");
  Cleanup cleanup{name};
  Reader reader(name);
  State s;
  expect(!reader.read(s) && !reader.alive(), "还没有程序写过: 读不到, 不算在运行");
  {
    Publisher pub("picker", name);
    expect(pub.ok() && reader.read(s) && std::string(s.app) == "picker" && s.phase == Phase::Starting && reader.alive(),
           "任务程序启动: 读到 app、状态 \"启动中\", 在运行");
    const std::uint64_t v0 = reader.version();
    pub.phase(Phase::Moving, "去夹 红方块 (第 1 块)");
    pub.update([](State& st) {
      st.picked = 3;
      st.gantry.x = 12.5f;
    });
    reader.read(s);
    expect(reader.version() > v0 && s.phase == Phase::Moving && std::string(s.activity) == "去夹 红方块 (第 1 块)" &&
               s.picked == 3 && s.gantry.x == 12.5f,
           "改状态: 读到新的, version 变了");
    for (int i = 0; i < 20; ++i) pub.event(Level::Info, "事件 " + std::to_string(i));
    reader.read(s);
    const EventView& newest = s.events[(s.n_events - 1) % State::kMaxEvents];
    const EventView& oldest_kept = s.events[s.n_events % State::kMaxEvents];
    expect(s.n_events == 20 && std::string(newest.text) == "事件 19" && std::string(oldest_kept.text) == "事件 4",
           "事件: 留最近 16 条");
    pub.alert(Level::Error, "抬不起来", "看一眼");
    reader.read(s);
    expect(s.alert_level == Level::Error && std::string(s.alert) == "抬不起来" && std::string(s.hint) == "看一眼", "出错原因和怎么办");

    std::vector<std::uint8_t> img(640 * 360 * 3);
    for (std::size_t i = 0; i < img.size(); ++i) img[i] = static_cast<std::uint8_t>(i * 7);
    std::vector<std::uint8_t> got;
    int w = 0, h = 0;
    std::uint64_t seq = 0;
    reader.image(got, w, h, seq);  // 启动时清掉的那张 (0x0)
    pub.image(img.data(), 640, 360, 640 * 3);
    const bool first = reader.image(got, w, h, seq);
    const bool again = reader.image(got, w, h, seq);
    expect(first && !again && w == 640 && h == 360 && got == img, "相机画面: 读到一样的, 同一张不读第二次");
    std::vector<std::uint8_t> big(800 * 500 * 3, 9);
    pub.image(big.data(), 800, 500, 800 * 3);
    expect(reader.image(got, w, h, seq) && w == kImageMaxWidth && h == kImageMaxHeight, "太大的画面只要左上角 640x400");

    std::uint64_t wseq = 0;
    reader.wrist_image(got, w, h, wseq);  // 启动时清掉的那张 (0x0)
    pub.wrist_image(img.data(), 640, 360, 640 * 3);
    const bool wfirst = reader.wrist_image(got, w, h, wseq);
    const bool wagain = reader.wrist_image(got, w, h, wseq);
    expect(wfirst && !wagain && w == 640 && h == 360 && got == img, "夹爪相机画面: 读到一样的, 同一张不读第二次");
  }
  expect(reader.read(s) && !reader.alive() && reader.pid() == 0 && std::string(s.activity) == "去夹 红方块 (第 1 块)",
         "程序退出: 不在运行了, 最后的状态留着 (界面显示上次运行)");
}

void test_board_text() {
  std::printf("5. 状态板: 文字截断\n");
  char buf[8];
  copy_text(buf, "就绪就绪就绪");
  expect(std::string(buf) == "就绪" && valid_utf8(buf), "放不下时截在字符边界上 (8 字节放 2 个汉字)");
  copy_text(buf, "ab");
  expect(std::string(buf) == "ab" && buf[7] == 0, "短的补 0");
}

void test_board_processes() {
  std::printf("6. 状态板: 跨进程\n");
  // 另一个进程拼命写 (状态里几个字段、画面里每个像素都是同一个计数), 这边一直读: 每次读到的都是完整的一份
  const std::string name = board_name("race");
  Cleanup cleanup{name};
  int pipefd[2];
  if (pipe(pipefd) != 0) return;
  const pid_t child = fork();
  if (child == 0) {
    close(pipefd[0]);
    Publisher pub("writer", name);
    std::vector<std::uint8_t> img(320 * 200 * 3);
    if (write(pipefd[1], "x", 1) != 1) _exit(1);
    const auto start = Clock::now();
    for (int n = 1; Clock::now() - start < std::chrono::milliseconds(600); ++n) {
      pub.update([n](State& s) {
        s.picked = s.missed = s.on_tray = n;
        std::snprintf(s.activity, sizeof s.activity, "n=%d", n);
        s.gantry.x = static_cast<float>(n);
      });
      if (n % 20 == 0) {
        std::memset(img.data(), n & 0xFF, img.size());
        pub.image(img.data(), 320, 200, 320 * 3);
      }
    }
    _exit(0);  // 不调析构: 像崩溃一样 (pid 留在板上)
  }
  close(pipefd[1]);
  char ch;
  if (read(pipefd[0], &ch, 1) != 1) ch = 0;
  close(pipefd[0]);
  Reader reader(name);
  State s;
  int reads = 0, torn = 0, images = 0, torn_images = 0, last = 0, backwards = 0;
  std::vector<std::uint8_t> img;
  int w = 0, h = 0;
  std::uint64_t seq = 0;
  int status = 0;
  while (waitpid(child, &status, WNOHANG) == 0) {
    if (reader.read(s)) {
      ++reads;
      char expect_text[32];
      std::snprintf(expect_text, sizeof expect_text, "n=%d", s.picked);
      if (s.missed != s.picked || s.on_tray != s.picked || std::string(s.activity) != expect_text ||
          s.gantry.x != static_cast<float>(s.picked))
        ++torn;
      if (s.picked < last) ++backwards;
      last = s.picked;
    }
    if (reader.image(img, w, h, seq)) {
      ++images;
      for (std::size_t i = 1; i < img.size(); ++i)
        if (img[i] != img[0]) {
          ++torn_images;
          break;
        }
    }
  }
  expect(reads > 100 && torn == 0 && backwards == 0,
         fmt("读了 %.0f 次状态, 没有一次读到写了一半的 (%.0f), 没有倒退", reads, torn));
  expect(images > 10 && torn_images == 0, fmt("读了 %.0f 张画面, 都是完整的 (%.0f 张不完整)", images, torn_images));
  expect(reader.read(s) && s.picked > 1000 && s.missed == s.picked, fmt("写了 %.0f 次, 最后一次的读到了", s.picked));
  expect(!reader.alive() && reader.pid() == child, "写的进程没好好退出就没了: 不算在运行, pid 还在 (界面显示 \"意外退出\")");
}

void test_board_takeover() {
  std::printf("7. 状态板: 接管、旧版本的布局\n");
  const std::string name = board_name("takeover");
  Cleanup cleanup{name};
  Reader reader(name);
  State s;
  {
    Publisher a("gantry_ctl", name);
    Publisher b("picker", name);
    a.phase(Phase::Moving, "从 a 来的");
    b.phase(Phase::Looking, "从 b 来的");
    reader.read(s);
    expect(std::string(s.app) == "picker" && std::string(s.activity) == "从 b 来的", "后启动的接管: 先启动的不再写");
  }
  // 别的版本留下的 (大小不一样): 写的一方删了重建, 读的一方发现名字指向了新的一块
  // (先删: 同一个名字 O_TRUNC 会截断读的一方还映射着的那一块 -> SIGBUS。我们的程序从不截断, 只删了重建)
  shm_unlink(name.c_str());
  const int fd = shm_open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0644);
  const bool sized = fd >= 0 && ftruncate(fd, 4096) == 0;
  if (fd >= 0) close(fd);
  expect(sized && !reader.read(s), "大小不对的: 读的一方不认");
  Publisher c("picker2", name);
  expect(c.ok() && reader.read(s) && std::string(s.app) == "picker2" && reader.alive(), "写的一方重建了: 读的一方重新打开");
}

void test_labels() {
  std::printf("8. 类别名\n");
  expect(class_name("red_cube") == "红方块" && class_name("green_bar_2") == "绿长条 2" && class_name("yellow_wedge") == "黄三角块",
         "red_cube -> 红方块, green_bar_2 -> 绿长条 2");
  expect(class_name("green_prism") == "绿三棱柱", "模拟托盘的 green_prism -> 绿三棱柱");
  expect(class_name("") == "不认识的" && class_name("my_label") == "my_label" && class_name("red_cube_x") == "red_cube_x",
         "认不出的原样显示");
  bool known = false, unknown = true;
  const Color red = class_color("red_cube", &known);
  class_color("foo", &unknown);
  expect(known && !unknown && red.r > 200 && red.g < 100, "色块颜色按名字里的颜色");
  expect(color_word("black_cube") == "黑" && shape_word("black_cube") == "方块" && shape_word("green_bar_2") == "长条 2",
         "槽位表拆开写: black_cube -> 黑 / 方块, green_bar_2 -> 长条 2");
  expect(color_word("my_label").empty() && shape_word("my_label") == "my_label", "认不出的: 没有颜色, 形状原样");
  bool lb_known = false, db_known = false, unk_q_known = false;
  const Color lb = class_color("浅蓝六棱柱", &lb_known);
  const Color db = class_color("深蓝长方体", &db_known);
  const Color rq = class_color("红?五棱柱", &unk_q_known);
  expect(lb_known && lb.b > 200 && color_word("浅蓝六棱柱") == "浅蓝" && shape_word("浅蓝六棱柱") == "六棱柱",
         "中文多字颜色优先: 浅蓝六棱柱 -> 浅蓝 / 六棱柱");
  expect(db_known && db.b > 150 && color_word("深蓝长方体") == "深蓝" && shape_word("深蓝长方体") == "长方体",
         "中文多字颜色优先: 深蓝长方体 -> 深蓝 / 长方体");
  expect(color_word("黑正方体") == "黑" && shape_word("黑正方体") == "正方体" &&
             unk_q_known && rq.r > 200 && color_word("红?五棱柱") == "红" && shape_word("红?五棱柱") == "?五棱柱",
         "中文 3D 标签: 黑正方体 / 红?五棱柱 颜色与形状拆分正确");
}

void test_slots() {
  std::printf("8b. 槽位表文件\n");
  const auto rows = parse_slots(
      "# 槽位 类别 块数\n"
      "2 white_cylinder 1\n"
      "1 black_cube 2\n"
      "\n"
      "7 red_cube 1\n"        // 槽号越界
      "3 blue_cube\n"         // 少一列
      "4 blue_cube 1 extra\n" // 多一列
      "x red_cube 1\n"
      "2 white_cylinder 3\r\n");  // 同一个槽写两次: 用后面的 (Windows 换行也行)
  expect(rows.size() == 2 && rows[0].slot == 1 && rows[0].label == "black_cube" && rows[0].count == 2 &&
             rows[1].slot == 2 && rows[1].count == 3,
         "坏行跳过, 按槽号排, 同一个槽用后写的");
  expect(read_slots_file("/nonexistent/slots.txt").empty(), "没有文件 = 空表");
}

void test_ui(const FontSet& fonts) {
  std::printf("9. 页面\n");
  Ui ui(fonts);
  const std::int64_t now = unix_ms_now();
  const auto scenes = demo_scenes(now);
  double worst = 0;
  bool ok = true;
  for (const auto& size : {std::pair{1024, 600}, std::pair{1440, 900}, std::pair{1920, 1080}, std::pair{800, 480}}) {
    Canvas c(size.first, size.second);
    for (const auto& d : scenes) {
      View v;
      v.state = d.has_state ? &d.state : nullptr;
      v.alive = d.alive;
      v.now_ms = now;
      if (!d.image.empty()) {
        v.image = d.image.data();
        v.image_width = d.image_width;
        v.image_height = d.image_height;
        v.image_age_s = 0.2;
        v.image_from_board = d.image_from_board;
      }
      if (!d.wrist.empty()) {
        v.wrist = d.wrist.data();
        v.wrist_width = d.wrist_width;
        v.wrist_height = d.wrist_height;
        v.wrist_age_s = 0.2;
      }
      v.slots = &d.slots;
      const auto t0 = Clock::now();
      ui.draw(c, v);
      worst = std::max(worst, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      // 顶栏的状态标签: 运行 绿, 别的都灰 (屏幕是视觉的可视化, 不显示故障)
      // 版面铺满画布, 标签总在左上角
      const Color pill = c.at(20, 28);
      if (d.name == "2-running") ok = ok && pill.g > 150 && pill.r < 120;
      if (d.name == "4-error") ok = ok && pill.r < 100 && pill.g < 100;  // 不显示故障 (11-25): 灰的 "空闲"
      if (d.name == "1-no-task") ok = ok && pill.r < 100 && pill.g < 100;
      if (d.name == "6-last-failed") ok = ok && pill.r < 100 && pill.g < 100;  // 不显示故障 (11-25): 灰的 "空闲"
    }
  }
  expect(ok, fmt("%.0f 个场景 x 4 种屏幕大小都画得出来, 状态标签的颜色对", static_cast<double>(scenes.size())));
  expect(worst < 200, fmt("最慢的一帧 %.1f ms", worst));
  // 空状态、全是乱的字段也不出错
  State junk;
  std::memset(static_cast<void*>(&junk), 0x7F, sizeof junk);
  junk.n_blocks = State::kMaxBlocks;
  junk.n_classes = State::kMaxClasses;
  junk.app[0] = junk.activity[0] = junk.alert[0] = junk.hint[0] = 0;
  for (auto& b : junk.blocks) b.n_image = b.n_map = BlockView::kMaxPoints, b.note[0] = 0;
  for (auto& k : junk.classes) k.label[sizeof k.label - 1] = 0;
  for (auto& e : junk.events) e.text[sizeof e.text - 1] = 0;
  Canvas c(1024, 600);
  View v;
  v.state = &junk;
  v.alive = true;
  v.now_ms = now;
  ui.draw(c, v);
  v.alive = false;
  ui.draw(c, v);
  expect(true, "字段全是乱填的也画得出来 (不越界)");

  // 顶栏「开始 [Space]」与「重置 [R]」交互按钮布局、命中与三态渲染校验
  bool btns_ok = true;
  for (const TaskState ts : {TaskState::Idle, TaskState::Running, TaskState::Resetting}) {
    View bv;
    bv.now_ms = now;
    bv.task_state = ts;
    bv.task_hint = (ts == TaskState::Running) ? "自动分拣中 (12s)" : (ts == TaskState::Resetting ? "正在重置…" : "已重置: 清槽并归位");
    ui.draw(c, bv);
    const Rect sb = ui.start_button();
    const Rect rb = ui.reset_button();
    const bool valid = sb.w >= 120 && sb.h >= 30 && rb.w >= 100 && rb.h >= 30 &&
                       sb.x > 120 && sb.right() < rb.x && rb.right() < 960 &&
                       sb.y >= 0 && sb.bottom() <= 56 && rb.y >= 0 && rb.bottom() <= 56 &&
                       sb.contains(sb.x + sb.w / 2, sb.y + sb.h / 2) &&
                       !sb.contains(rb.x + rb.w / 2, rb.y + rb.h / 2) &&
                       rb.contains(rb.x + rb.w / 2, rb.y + rb.h / 2);
    btns_ok = btns_ok && valid;
  }
  expect(btns_ok, "顶栏开始/重置按钮布局不重叠、命中矩形正确且三态渲染正常");
}

}  // namespace

void test_records(const FontSet& fonts) {
  std::printf("10. 分拣记录\n");
  const auto rows = parse_records("# 注释\n1\t3\t1\t红色五棱柱\trecords/0001.ppm\n坏行\n2\t1\t2\t白色正方体\t\r\n"
                                  "3\t1\t0\t总数不对\tx\n4\t1\t3\t\tx\n5\t1\t3\t多\t一\t段\n");
  expect(rows.size() == 2 && rows[0].seq == 1 && rows[0].slot == 3 && rows[0].name == "红色五棱柱" &&
             rows[0].image == "records/0001.ppm" && rows[1].total == 2 && rows[1].image.empty(),
         "坏行跳过, 空图片和 CRLF 认得");

  const auto dir = std::filesystem::temp_directory_path() / ("hmi_records_" + std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  const std::string ppm = (dir / "a.ppm").string();
  {
    std::ofstream f(ppm, std::ios::binary);
    f << "P6\n# c\n2 1\n255\n";
    const unsigned char px[6] = {255, 0, 0, 0, 0, 255};  // RGB: 红, 蓝
    f.write(reinterpret_cast<const char*>(px), 6);
  }
  Picture pic;
  expect(load_ppm(ppm, pic) && pic.width == 2 && pic.height == 1 && pic.bgr[2] == 255 && pic.bgr[3] == 255,
         "PPM 读成 BGR");
  expect(!load_ppm((dir / "none.ppm").string(), pic), "没有的文件读不出");
  const std::string ack = (dir / "records.ack").string();
  expect(write_ack(ack, 7), "写确认");
  std::ifstream af(ack);
  int seq = 0;
  af >> seq;
  expect(seq == 7, "确认文件里是序号");

  Picture red;
  red.width = 40;
  red.height = 30;
  for (int i = 0; i < 40 * 30; ++i) red.bgr.insert(red.bgr.end(), {0, 0, 255});
  std::vector<RecordRow> page;
  Ui ui(fonts);
  Canvas c(Ui::kWidth, Ui::kHeight);
  View v;
  v.now_ms = 1;
  v.records = &page;
  ui.draw(c, v);  // 空表: 等第一件
  for (int i = 1; i <= 12; ++i) page.push_back({{i, 1 + i % 6, i, "浅蓝色正四面体", ""}, &red});
  ui.draw(c, v);
  int red_px = 0;
  for (int y = 100; y < 590; ++y)
    for (int x = 20; x < 420; ++x) {
      const Color p = c.at(x, y);
      red_px += p.r > 230 && p.g < 30 && p.b < 30 ? 1 : 0;
    }
  expect(red_px > 40000, "记录页左边画出最新一件的大图");
  for (const char* big : {"浅", "蓝", "色", "正", "四", "面", "体", "棱", "锥", "柱", "球", "灰", "橙", "紫"})
    expect(fonts.get("xl").width(big) > 20, std::string("大字号有字: ") + big);
  std::filesystem::remove_all(dir);
}

int main() {
  const auto t0 = Clock::now();
  try {
    std::string fonts_path = VISION_HMI_FONTS_BUILD;
    std::error_code ec;
    const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) {
      const std::filesystem::path rel = exe.parent_path().parent_path() / "share" / "hmi" / "fonts.bin";
      if (std::filesystem::exists(rel)) fonts_path = rel.string();
    }
    const FontSet fonts = FontSet::load(fonts_path);
    test_fonts(fonts);
    test_canvas(fonts);
    test_png();
    test_board_basic();
    test_board_text();
    test_board_processes();
    test_board_takeover();
    test_labels();
    test_slots();
    test_ui(fonts);
    test_records(fonts);
  } catch (const std::exception& e) {
    std::printf("  [失败] 异常: %s\n", e.what());
    ++g_failures;
  }
  const double s = std::chrono::duration<double>(Clock::now() - t0).count();
  if (g_failures) std::printf("有 %d 项失败 (%.1f 秒)\n", g_failures, s);
  else std::printf("全部通过 (%.1f 秒)\n", s);
  return g_failures ? 1 : 0;
}
