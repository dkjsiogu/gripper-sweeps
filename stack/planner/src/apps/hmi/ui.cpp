#include "ui.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <utility>

#include "vision/control/protocol.hpp"
#include "vision/hmi/labels.hpp"

namespace vision::hmi {

namespace {

// ---- 配色 (深色: 小 LCD 上不刺眼, 彩色的状态更显眼) ----
constexpr Color kBg = rgb(0x0B0F14);
constexpr Color kPanel = rgb(0x151B23);
constexpr Color kPanel2 = rgb(0x1E2732);
constexpr Color kLine = rgb(0x2A3441);
constexpr Color kText = rgb(0xE8EDF2);
constexpr Color kText2 = rgb(0xA3AEBA);
constexpr Color kText3 = rgb(0x6B7685);
constexpr Color kGreen = rgb(0x3CCF6E);
constexpr Color kAmber = rgb(0xF0B429);
constexpr Color kRed = rgb(0xFF5C5C);
constexpr Color kBlue = rgb(0x4DA3FF);
constexpr Color kGray = rgb(0x3A4452);
constexpr float kRadius = 10;
constexpr float kTopH = 56;
constexpr float kBottomMin = 160;    ///< 左下 (侧边相机 + 托盘上看到的) 至少这么高
constexpr float kGantryH = 92;       ///< 下位机卡片: 两行
constexpr float kSlotHeadH = 40;     ///< 槽位表的表头
constexpr float kSlotRowMax = 128;   ///< 槽位表一行最多这么高 (再高就空着, 不拉开)
constexpr float kClassRowH = 32;     ///< 类别表一行

template <typename... A>
std::string fmt(const char* f, A... a) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a...);
  return buf;
}

/// 在高 h 的一行里竖直居中时的基线
float mid(const Font& f, float y, float h) { return y + h / 2 + static_cast<float>(f.size()) * 0.36f; }

std::string clock_text(std::int64_t ms, bool seconds) {
  const std::time_t t = static_cast<std::time_t>(ms / 1000);
  std::tm lt{};
  localtime_r(&t, &lt);
  char buf[16];
  std::strftime(buf, sizeof buf, seconds ? "%H:%M:%S" : "%H:%M", &lt);
  return buf;
}

std::string duration_text(double seconds) {
  const int t = std::max(0, static_cast<int>(seconds));
  if (t >= 3600) return fmt("%d:%02d:%02d", t / 3600, t / 60 % 60, t % 60);
  return fmt("%02d:%02d", t / 60, t % 60);
}

std::string ago_text(std::int64_t now, std::int64_t then) {
  const double s = static_cast<double>(now - then) / 1000.0;
  if (then <= 0 || s < 0) return "";
  if (s < 60) return "刚才";
  if (s < 3600) return fmt("%d 分钟前", static_cast<int>(s / 60));
  if (s < 86400) return fmt("%d 小时前", static_cast<int>(s / 3600));
  return fmt("%d 天前", static_cast<int>(s / 86400));
}

/// 共享内存里的数可能是乱的 (程序写到一半崩了): 画之前先看合不合理
bool sane(float v, float lo, float hi) { return v >= lo && v <= hi; }

bool sane_block(const BlockView& b) {
  if (b.n_image > BlockView::kMaxPoints || b.n_map > BlockView::kMaxPoints) return false;
  for (int k = 0; k < b.n_image; ++k)
    if (!sane(b.image[k][0], -1, 2) || !sane(b.image[k][1], -1, 2)) return false;
  for (int k = 0; k < b.n_map; ++k)
    if (!sane(b.map[k][0], -1000, 1000) || !sane(b.map[k][1], -1000, 1000)) return false;
  return sane(b.x, -1000, 1000) && sane(b.y, -1000, 1000);
}

bool valid_travel(const MapView& m) {
  for (int i = 0; i < 3; ++i)
    if (!(m.travel[i] >= 0 && m.travel[i] < 2000)) return false;
  return m.travel[0] > 1 && m.travel[1] > 1;
}

int n_classes_of(const State& s) { return std::clamp<int>(s.n_classes, 0, State::kMaxClasses); }
int n_blocks_of(const State& s) { return std::clamp<int>(s.n_blocks, 0, State::kMaxBlocks); }

struct Status {
  const char* text;
  Color color;
};

/// 屏幕是视觉算法的可视化 (11-25 用户): 不显示故障、卡住这些, 只分 "识别中 / 完成 / 空闲"
Status status_of(const View& v) {
  if (!v.state || !v.alive) return {"空闲", kGray};
  if (v.state->alert[0] && v.state->alert_level == Level::Error) return {"空闲", kGray};  // 出错停下了: 不说故障
  switch (v.state->phase) {
    case Phase::Starting:
    case Phase::Calibrating: return {"准备中", kBlue};
    case Phase::Looking:
    case Phase::Moving:
    case Phase::Gripping: return {"识别中", kGreen};
    case Phase::Done: return {"完成", kBlue};
    default: break;
  }
  return {"空闲", kGray};
}

/// 常驻视觉进程 (picker --watch, mode "视觉") 写的: 推积木时屏幕上看的就是它
bool is_watch(const State* s) { return s && std::strcmp(s->mode, "视觉") == 0; }

/// 浅色背景上用深色字
Color ink_on(Color bg) { return 0.299f * bg.r + 0.587f * bg.g + 0.114f * bg.b > 150 ? kBg : kText; }

Status gantry_status(const GantryView& g) {
  if (g.link == 0) return {"没连接", kGray};
  if (g.link == 2) return {"断开了", kRed};
  switch (static_cast<control::GantryState>(g.state)) {
    case control::GantryState::Waiting: return {"等标定", kAmber};
    case control::GantryState::Calibrating: return {"标定中", kBlue};
    case control::GantryState::Ready: return {"就绪", kGreen};
    case control::GantryState::Error: return {"故障", kRed};
  }
  return {"?", kGray};
}

const char* gripper_text(std::uint8_t g) {
  switch (static_cast<control::Gripper>(g)) {
    case control::Gripper::Open: return "张开";
    case control::Gripper::Closed: return "合上";
    case control::Gripper::Off: break;
  }
  return "不出力";
}

/// 右对齐的小标签 (淡色底 + 彩色字), 返回左边的 x
float chip(Canvas& c, const Font& f, float right, float cy, std::string_view text, Color color) {
  const float w = f.width(text) + 20, h = 28;
  const Rect r{right - w, cy - h / 2, w, h};
  c.fill_round_rect(r, h / 2, color.alpha(48));
  c.text(f, r.x + w / 2, mid(f, r.y, h), text, color, Align::Center);
  return r.x;
}

/// 编号圆点
void badge(Canvas& c, const Font& f, Point p, float radius, int number, Color fill) {
  c.disc(p, radius + 1.5f, kBg.alpha(160));
  c.disc(p, radius, fill);
  c.text(f, p.x, p.y + static_cast<float>(f.size()) * 0.36f, std::to_string(number), ink_on(fill), Align::Center);
}

Point centroid(const std::vector<Point>& pts) {
  Point p;
  for (const auto& q : pts) p.x += q.x, p.y += q.y;
  if (!pts.empty()) p.x /= static_cast<float>(pts.size()), p.y /= static_cast<float>(pts.size());
  return p;
}

void dashed_polygon(Canvas& c, const std::vector<Point>& pts, float width, Color color) {
  for (std::size_t i = 0; i < pts.size(); ++i) c.dashed_line(pts[i], pts[(i + 1) % pts.size()], width, 6, 5, color);
}

/// 图片按比例放进框里 (居中, 不裁)
Rect fit_rect(const Rect& box, int img_w, int img_h) {
  const float scale = std::min(box.w / static_cast<float>(img_w), box.h / static_cast<float>(img_h));
  const float iw = std::round(static_cast<float>(img_w) * scale);
  const float ih = std::round(static_cast<float>(img_h) * scale);
  return {std::round(box.x + (box.w - iw) / 2), std::round(box.y + (box.h - ih) / 2), iw, ih};
}

/// 画面左上角的名字 + 圆点 (绿 = 画面是新的, 黄 = 有点旧了)
void corner_tag(Canvas& c, const Font& f, const Rect& r, std::string_view label, Color dot) {
  const Rect tag{r.x + 10, r.y + 10, f.width(label) + 40, 30};
  c.fill_round_rect(tag, 8, kBg.alpha(175));
  c.disc({tag.x + 15, tag.y + 15}, 5, dot);
  c.text(f, tag.x + 28, mid(f, tag.y, tag.h), label, kText);
}

}  // namespace

Ui::Ui(const FontSet& fonts)
    : s_(fonts.get("s")), m_(fonts.get("m")), mb_(fonts.get("mb")), l_(fonts.get("l")), num_(fonts.get("num")),
      xl_(fonts.get("xl")) {}

Color Ui::class_color_of(const State& s, int cls) const {
  if (cls < 0 || cls >= n_classes_of(s)) return kText3;
  const ClassView& k = s.classes[cls];
  return k.has_color ? Color{k.r, k.g, k.b, 255} : class_color(k.label);
}

void Ui::draw(Canvas& c, const View& v) {
  c.unclip();
  c.clear(kBg);
  // 版面跟着画布 (屏幕) 大小走, 最小按 1024x600 排 (画布更小时画不下的切掉):
  //   左右两列按 1024x600 时的比例分宽 (右列 356 / 1024), 两个相机画面保持 16:9。
  //   字不跟着放大: 屏幕像素多一般是屏幕大, 一个像素本来就大 (19 寸 1440x900 的像素是 7 寸 1024x600 的 1.9 倍)。
  //   多出来的高度给左下 (侧边相机跟着变大) 和槽位表 (每行高一点, 字不变)。
  w_ = std::max(static_cast<float>(c.width()), static_cast<float>(kWidth));
  h_ = std::max(static_cast<float>(c.height()), static_cast<float>(kHeight));
  const float k = std::min(w_ / kWidth, h_ / kHeight);
  const float body = kTopH + 8, inner = h_ - body - 8;  // 顶栏下面能用的高度
  const float rw = std::round(356 * k), lw = w_ - 28 - rw;
  const float cam_h = std::min(std::round(lw * 9 / 16), inner - 8 - kBottomMin);
  top_bar(c, v);
  if (v.records) {  // 一局开始以后: 分拣记录页
    records_page(c, {10, body, w_ - 20, h_ - body - 8}, v);
    return;
  }

  // 左边: 顶视相机; 下面侧边相机 (16:9, 跟着剩下的高度) + 托盘上看到的
  camera_panel(c, {10, body, lw, cam_h}, v);
  const float by = body + cam_h + 8, bh = inner - cam_h - 8;
  const float ww = std::min(std::round(bh * 16 / 9), std::round(lw * 0.6f));
  wrist_panel(c, {10, by, ww, bh}, v);
  progress_card(c, {10 + ww + 8, by, lw - ww - 8, bh}, v);

  // 右边整列: 槽位表。常驻视觉进程 (mode "视觉") 不连下位机: 不画下位机那张卡片
  const float rx = 10 + lw + 8;
  float py = body;
  if (!is_watch(v.state)) {
    gantry_card(c, {rx, py, rw, kGantryH}, v);
    py += kGantryH + 8;
  }
  slots_card(c, {rx, py, rw, h_ - 8 - py}, v);
}

// ================================================================ 顶栏

void Ui::top_bar(Canvas& c, const View& v) {
  const float x = 0, y = 0;
  c.fill_rect({x, y, w_, kTopH}, kPanel);
  c.fill_rect({x, y + kTopH, w_, 1}, kLine);

  const Status st = status_of(v);
  const float pw = mb_.width(st.text) + 36;
  c.fill_round_rect({x + 12, y + 10, pw, 36}, 18, st.color);
  c.text(mb_, x + 12 + pw / 2, mid(mb_, y + 10, 36), st.text, st.color.r == kGray.r ? kText : kBg, Align::Center);

  const std::string clock = clock_text(v.now_ms, false);
  const float clock_x = x + w_ - 16 - num_.width(clock);
  c.text(num_, x + w_ - 16, mid(num_, y, kTopH), clock, kText, Align::Right);

  // 顶栏右侧交互按钮: [开始 Space] [重置 R] (鼠标点击 + 键盘 Space/R 均可触发)
  constexpr float kBtnH = 38.0f, kBtnY = 9.0f, kBtnR = 8.0f, kBtnGap = 10.0f;
  const char* const reset_lbl = (v.task_state == TaskState::Resetting) ? "重置中…" : "重置 [R]";
  const char* const start_lbl = (v.task_state == TaskState::Running) ? "运行中…" : "开始 [Space]";
  const float reset_w = std::max(116.0f, mb_.width("重置 [R]") + 28.0f);
  const float start_w = std::max(156.0f, mb_.width("开始 [Space]") + 28.0f);
  reset_btn_ = {clock_x - 16.0f - reset_w, y + kBtnY, reset_w, kBtnH};
  start_btn_ = {reset_btn_.x - kBtnGap - start_w, y + kBtnY, start_w, kBtnH};

  const Color start_bg = (v.task_state == TaskState::Running)
                             ? kBlue
                             : (v.task_state == TaskState::Resetting ? kGray : kGreen);
  const Color start_fg = (v.task_state == TaskState::Resetting) ? kText2 : kBg;
  c.fill_round_rect(start_btn_, kBtnR, start_bg);
  c.stroke_round_rect(start_btn_, kBtnR, 1.5f, kText.alpha(65));
  c.text(mb_, start_btn_.x + start_btn_.w / 2, mid(mb_, start_btn_.y, start_btn_.h), start_lbl, start_fg, Align::Center);

  const Color reset_bg = (v.task_state == TaskState::Resetting)
                             ? kGray
                             : (v.task_state == TaskState::Running ? kRed : kAmber);
  const Color reset_fg = (v.task_state == TaskState::Resetting) ? kText2 : ink_on(reset_bg);
  c.fill_round_rect(reset_btn_, kBtnR, reset_bg);
  c.stroke_round_rect(reset_btn_, kBtnR, 1.5f, kText.alpha(65));
  c.text(mb_, reset_btn_.x + reset_btn_.w / 2, mid(mb_, reset_btn_.y, reset_btn_.h), reset_lbl, reset_fg, Align::Center);

  // 中间: 优先展示按钮任务提示, 否则显示正在干什么
  const float ax = x + 12 + pw + 16;
  std::string activity;
  Color color = kText;
  if (!v.task_hint.empty()) {
    activity = v.task_hint;
    color = (v.task_state == TaskState::Running) ? kGreen
            : (v.task_state == TaskState::Resetting ? kAmber : kText);
  } else {
    const bool running = v.state && v.alive && v.state->phase != Phase::Failed && v.state->phase != Phase::Stopped &&
                         !(v.state->alert[0] && v.state->alert_level >= Level::Warn);
    if (running) {
      activity = v.state->activity[0] ? v.state->activity : v.state->app;
    } else {
      activity = "视觉识别";
      color = kText2;
    }
  }
  const float max_aw = std::max(40.0f, start_btn_.x - 16.0f - ax);
  c.text_fit(l_, ax, mid(l_, y, kTopH), activity, max_aw, color);
}

// ================================================================ 顶视相机

void Ui::camera_panel(Canvas& c, const Rect& r, const View& v) {
  const bool fresh = v.image && v.image_width > 0 && v.image_height > 0 && v.image_age_s < 3;
  if (!fresh) {
    if (v.state && v.alive && valid_travel(v.state->map)) return map_panel(c, r, *v.state);
    c.fill_round_rect(r, kRadius, kPanel);
    corner_tag(c, s_, r, "顶视相机", kRed);
    c.text(l_, r.x + r.w / 2, mid(l_, r.y, r.h), "没有顶视相机画面", kText3, Align::Center);
    return;
  }
  c.fill_rect(r, kBg);
  const Rect d = fit_rect(r, v.image_width, v.image_height);
  c.clip(r);
  c.blit_bgr(v.image, v.image_width, v.image_height, static_cast<std::size_t>(v.image_width) * 3, d);

  // 识别到的积木 (只在画面是任务程序给的时候: 轮廓是对着那张画面算的)。类别颜色的轮廓, 看不全的、不抓的淡一点。
  //   常驻视觉 (推积木): 每块认出来的写上颜色 + 形状 (抓取顺序对推子没用, 不画)
  //   夹爪分拣: 抓取顺序的编号; 下一块白框加名字
  if (v.state && v.image_from_board) {
    const State& s = *v.state;
    const bool watch = is_watch(v.state);
    std::vector<std::pair<Point, std::string>> tags;  // 最后画, 不被别的轮廓压住
    const BlockView* next = nullptr;
    std::vector<Point> next_pts;
    for (int i = 0; i < n_blocks_of(s); ++i) {
      const BlockView& b = s.blocks[i];
      if (b.n_image < 3 || (b.flags & kPicked) || !sane_block(b)) continue;
      std::vector<Point> pts;
      for (int k = 0; k < b.n_image; ++k) pts.push_back({d.x + b.image[k][0] * d.w, d.y + b.image[k][1] * d.h});
      const Color col = class_color_of(s, b.cls == 255 ? -1 : b.cls);
      if ((b.flags & kNext) && !watch) {
        next = &b;
        next_pts = pts;
        continue;
      }
      if (b.flags & (kSkipped | kHidden)) {
        c.polyline(pts, 1.5f, col.alpha(150), true);
      } else {
        c.polyline(pts, 4.5f, kBg.alpha(110), true);
        c.polyline(pts, 2.5f, col, true);
      }
      if (watch) {
        if (b.cls < n_classes_of(s) && !(b.flags & kHidden)) tags.emplace_back(centroid(pts), class_name(s.classes[b.cls].label));
      } else if (b.order > 0) {
        badge(c, s_, centroid(pts), 11, b.order, col);
      }
    }
    for (const auto& [ctr, name] : tags) {
      const float tw = s_.width(name) + 16;
      const Rect t{std::clamp(ctr.x - tw / 2, r.x + 4, r.right() - tw - 4), ctr.y - 14, tw, 28};
      c.fill_round_rect(t, 8, kBg.alpha(190));
      c.text(s_, t.x + 8, mid(s_, t.y, t.h), name, kText);
    }
    if (next) {
      c.polyline(next_pts, 7, kBg.alpha(140), true);
      c.polyline(next_pts, 3.5f, kText, true);
      const Point ctr = centroid(next_pts);
      if (next->order > 0) badge(c, s_, ctr, 12, next->order, kText);
      float top = next_pts[0].y;
      for (const auto& p : next_pts) top = std::min(top, p.y);
      const int cls = next->cls < n_classes_of(s) ? next->cls : -1;
      const std::string tag = "下一块  " + class_name(cls >= 0 ? s.classes[cls].label : "");
      const float tw = s_.width(tag) + 20;
      const Rect t{std::clamp(ctr.x - tw / 2, r.x + 4, r.right() - tw - 4), std::max(r.y + 46, top - 36), tw, 28};
      c.fill_round_rect(t, 8, kBg.alpha(200));
      c.text(s_, t.x + 10, mid(s_, t.y, t.h), tag, kText);
    }
  }
  corner_tag(c, s_, r, "顶视相机", v.image_age_s < 1 ? kGreen : kAmber);
  c.unclip();
}

void Ui::map_panel(Canvas& c, const Rect& r, const State& s) {
  const MapView& m = s.map;
  c.fill_round_rect(r, kRadius, kPanel);
  const float tx = m.travel[0], ty = m.travel[1], tz = m.travel[2];
  // 俯视, 和相机看过去的方向一样: 原点 (0, 0) 在右上角, +X 朝下, +Y 朝左
  const float k = std::min((r.h - 40) / tx, (r.w * 0.58f) / ty);
  const float mw = ty * k, mh = tx * k;
  const float mx = std::round(r.x + 20), my = std::round(r.y + (r.h - mh) / 2);
  auto P = [&](float gx, float gy) { return Point{mx + (ty - gy) * k, my + gx * k}; };

  c.fill_round_rect({mx, my, mw, mh}, 6, kPanel2);
  for (float g = 50; g < tx; g += 50) c.fill_rect({mx, std::round(my + g * k), mw, 1}, kLine);
  for (float g = 50; g < ty; g += 50) c.fill_rect({std::round(P(0, g).x), my, 1, mh}, kLine);
  c.text(s_, mx + mw - 6, my + 22, "原点", kText3, Align::Right);
  c.clip({mx - 12, my - 12, mw + 24, mh + 24});
  if (m.tray[2] > m.tray[0] && m.tray[3] > m.tray[1] && sane(m.tray[0], -1000, 1000) && sane(m.tray[3], -1000, 1000)) {
    dashed_polygon(c, {P(m.tray[0], m.tray[1]), P(m.tray[0], m.tray[3]), P(m.tray[2], m.tray[3]), P(m.tray[2], m.tray[1])},
                   1.5f, kText3);
  }
  if (m.has_drop && sane(m.drop[0], -1000, 1000) && sane(m.drop[1], -1000, 1000)) {
    const Point d = P(m.drop[0], m.drop[1]);
    c.ring(d, 9, 2.5f, kAmber);
    c.text(s_, d.x - 14, d.y - 4, "投放", kAmber, Align::Right);
  }
  for (int pass = 0; pass < 2; ++pass) {  // 先画别的, 最后画下一块 (在最上面)
    for (int i = 0; i < n_blocks_of(s); ++i) {
      const BlockView& b = s.blocks[i];
      if ((b.flags & kPicked) || !sane_block(b) || ((b.flags & kNext) != 0) != (pass == 1)) continue;
      const Color col = class_color_of(s, b.cls == 255 ? -1 : b.cls);
      const bool dim = b.flags & (kSkipped | kHidden);
      Point ctr = P(b.x, b.y);
      if (b.n_map >= 3) {
        std::vector<Point> pts;
        for (int q = 0; q < b.n_map; ++q) pts.push_back(P(b.map[q][0], b.map[q][1]));
        c.fill_polygon(pts, col.alpha(dim ? 70 : 215));
        if (b.flags & kNext) c.polyline(pts, 3, kText, true);
        ctr = centroid(pts);
      } else {
        c.disc(ctr, 6, col.alpha(dim ? 90 : 230));
      }
      if (b.order > 0) badge(c, s_, ctr, 10, b.order, (b.flags & kNext) ? kText : col);
    }
  }
  // 夹爪: 位置、要去的地方、手指的方向 (roll - 43 = 合拢方向和龙门 X 的夹角)
  const GantryView& g = s.gantry;
  const bool known = g.unix_ms > 0 && g.link == 1 && sane(g.x, -1000, 1000) && sane(g.y, -1000, 1000) &&
                     sane(g.z, -1000, 1000);
  const Point gp = P(g.x, g.y);
  if (known && m.has_target && sane(m.target[0], -1000, 1000) && sane(m.target[1], -1000, 1000)) {
    const Point t = P(m.target[0], m.target[1]);
    c.dashed_line(gp, t, 2, 7, 5, kBlue);
    c.ring(t, 7, 2, kBlue);
  }
  const double th = (g.roll < 0 || !sane(g.roll, 0, 360) ? 90.0 : g.roll - 43.0) * M_PI / 180.0;
  const Point dir{static_cast<float>(-std::sin(th)), static_cast<float>(std::cos(th))};  // 龙门 (cos, sin) -> 屏幕
  if (known) {
    const float half = (g.gripper == 2 ? 9.0f : g.gripper == 1 ? 22.0f : 16.0f) * k;
    const float len = 6.0f * k;
    const Color fc = g.roll < 0 ? kText3 : kText;
    for (float sgn : {-1.0f, 1.0f}) {
      const Point f{gp.x + dir.x * half * sgn, gp.y + dir.y * half * sgn};
      c.line({f.x - dir.y * len, f.y + dir.x * len}, {f.x + dir.y * len, f.y - dir.x * len}, 5, fc);
    }
    c.ring(gp, 7, 2.5f, kBlue);
    c.disc(gp, 2.5f, kBlue);
  }
  c.unclip();

  // 右边: Z 高度条、roll 表盘
  const float gx = mx + mw + 44;
  const float top = r.y + 54, bottom = r.bottom() - 74, h = bottom - top;
  c.text(s_, gx + 6, top - 16, "Z", kText3, Align::Center);
  c.fill_round_rect({gx, top, 12, h}, 6, kPanel2);
  c.text(s_, gx - 10, top + 6, "0", kText3, Align::Right);
  if (sane(tz, 0, 2000)) c.text(s_, gx - 10, bottom + 4, fmt("%.0f", tz), kText3, Align::Right);
  if (known && tz > 0) {
    const float zy = top + std::clamp(g.z / tz, 0.0f, 1.0f) * h;
    c.fill_round_rect({gx, top, 12, zy - top + 6}, 6, kBlue.alpha(110));
    c.fill_round_rect({gx - 4, zy - 2, 20, 4}, 2, kText);
    c.text(num_, gx + 26, zy + 11, fmt("%.1f", g.z), kText);
  }
  const Point dial{gx + 170, r.y + 120};
  const float dr = 50;
  c.ring(dial, dr, 2, kLine);
  if (known) {
    const Color fc = g.roll < 0 ? kText3 : kText;
    c.line({dial.x - dir.x * dr * 0.78f, dial.y - dir.y * dr * 0.78f}, {dial.x + dir.x * dr * 0.78f, dial.y + dir.y * dr * 0.78f},
           4, fc);
    c.disc(dial, 5, kBlue);
  }
  c.text(s_, dial.x, dial.y + dr + 26, "roll", kText3, Align::Center);
  c.text(mb_, dial.x, dial.y + dr + 54,
         known ? (g.roll < 0 || !sane(g.roll, 0, 360) ? std::string("不出力") : fmt("%.0f°", g.roll)) : "—", kText,
         Align::Center);
  c.text(s_, r.right() - 16, r.bottom() - 16, "俯视图 (没有相机画面)", kText3, Align::Right);
}

// ================================================================ 侧边相机 (原来的夹爪相机, 11-26 起固定在托盘短边)

void Ui::wrist_panel(Canvas& c, const Rect& r, const View& v) {
  const bool fresh = v.wrist && v.wrist_width > 0 && v.wrist_height > 0 && v.wrist_age_s < 3;
  if (!fresh) {
    c.fill_round_rect(r, kRadius, kPanel);
    corner_tag(c, s_, r, "侧边相机", kRed);
    c.text(m_, r.x + r.w / 2, mid(m_, r.y + 20, r.h - 20), "没有侧边相机画面", kText3, Align::Center);
    return;
  }
  c.fill_round_rect(r, kRadius, kBg);
  const Rect d = fit_rect(r, v.wrist_width, v.wrist_height);
  c.clip(r);
  c.blit_bgr(v.wrist, v.wrist_width, v.wrist_height, static_cast<std::size_t>(v.wrist_width) * 3, d);
  corner_tag(c, s_, r, "侧边相机", v.wrist_age_s < 1 ? kGreen : kAmber);
  c.unclip();
}

// ================================================================ 槽位表

void Ui::slots_card(Canvas& c, const Rect& r, const View& v) {
  c.fill_round_rect(r, kRadius, kPanel);
  // 每个槽装的什么: 槽位表文件优先; 没有文件时用夹爪分拣写在状态板上的 (每一类第几格、放了几块)
  std::vector<SlotEntry> rows;
  if (v.slots) {
    rows = *v.slots;
  } else if (v.state) {
    for (int i = 0; i < n_classes_of(*v.state); ++i) {
      const ClassView& k = v.state->classes[i];
      if (k.slot >= 1 && k.slot <= kSlotCount && k.label[0])
        rows.push_back({k.slot, std::string(k.label, strnlen(k.label, sizeof k.label)), k.done});
    }
  }
  const SlotEntry* by_slot[kSlotCount + 1] = {};
  for (const auto& e : rows)
    if (e.slot >= 1 && e.slot <= kSlotCount) by_slot[e.slot] = &e;
  int used = 0, total = 0;
  for (int i = 1; i <= kSlotCount; ++i) {
    if (by_slot[i]) ++used, total += by_slot[i]->count;
  }
  // 对着洞口的槽 (下位机连着、知道 BOX 时)
  const GantryView* g = v.state && v.alive && v.state->gantry.link == 1 ? &v.state->gantry : nullptr;
  const int at_hole = g && g->box >= 1 && g->box <= kSlotCount ? g->box : 0;

  // 标题: 槽位  (右边: 用了几个槽、一共几块)
  c.text(l_, r.x + 14, r.y + 36, "槽位", kText);
  c.text(m_, r.right() - 14, r.y + 36, fmt("%d / %d 槽  %d 块", used, kSlotCount, total), kText2, Align::Right);

  // 表格: 表头 + 6 行, 竖线分 4 列 (像电子表格)
  const Rect t{r.x + 10, r.y + 52, r.w - 20, r.h - 62};
  const float rh = std::min(kSlotRowMax, (t.h - kSlotHeadH) / kSlotCount);
  const float th = kSlotHeadH + rh * kSlotCount;
  const float fr[4] = {0.20f, 0.28f, 0.32f, 0.20f};  // 槽位 | 颜色 | 形状 | 块数
  float xs[5] = {t.x};
  for (int i = 0; i < 4; ++i) xs[i + 1] = xs[i] + t.w * fr[i];
  c.fill_rect({t.x, t.y, t.w, kSlotHeadH}, kPanel2);
  const char* const heads[4] = {"槽位", "颜色", "形状", "块数"};
  for (int i = 0; i < 4; ++i) c.text(m_, (xs[i] + xs[i + 1]) / 2, mid(m_, t.y, kSlotHeadH), heads[i], kText2, Align::Center);
  const Font& big = rh >= 56 ? xl_ : l_;  // 槽号、块数: 行够高用大数字
  for (int i = 1; i <= kSlotCount; ++i) {
    const float y = t.y + kSlotHeadH + rh * static_cast<float>(i - 1);
    const SlotEntry* e = by_slot[i];
    if (i == at_hole) {
      c.fill_rect({t.x, y, t.w, rh}, kBlue.alpha(40));
      c.fill_rect({t.x, y, 5, rh}, kBlue);
    }
    c.text(big, (xs[0] + xs[1]) / 2, mid(big, y, rh), std::to_string(i), e ? kText : kText3, Align::Center);
    if (!e) {
      c.text(l_, (xs[1] + xs[2]) / 2, mid(l_, y, rh), "—", kText3, Align::Center);
      c.text(l_, (xs[2] + xs[3]) / 2, mid(l_, y, rh), "空", kText3, Align::Center);
      c.text(big, (xs[3] + xs[4]) / 2, mid(big, y, rh), "0", kText3, Align::Center);
      continue;
    }
    // 颜色: 色块 + 字 (认不出颜色的只写 "—")
    bool known = false;
    const Color col = class_color(e->label, &known);
    const std::string cw = color_word(e->label);
    const float dr = std::min(12.0f, rh * 0.2f);
    const float cx0 = xs[1] + 18 + dr;
    if (known) {
      c.disc({cx0, y + rh / 2}, dr, col);
      c.ring({cx0, y + rh / 2}, dr + 0.5f, 1.5f, kText.alpha(70));
    }
    c.text_fit(l_, cx0 + dr + 10, mid(l_, y, rh), cw.empty() ? std::string("—") : cw, xs[2] - (cx0 + dr + 10) - 6, kText);
    c.text_fit(l_, (xs[2] + xs[3]) / 2, mid(l_, y, rh), shape_word(e->label), xs[3] - xs[2] - 12, kText, Align::Center);
    c.text(big, (xs[3] + xs[4]) / 2, mid(big, y, rh), std::to_string(e->count), e->count > 0 ? kGreen : kText3,
           Align::Center);
  }
  // 格线
  for (int i = 0; i <= kSlotCount; ++i) {
    const float y = t.y + kSlotHeadH + rh * static_cast<float>(i);
    c.fill_rect({t.x, y, t.w, 1}, kLine);
  }
  for (int i = 1; i < 4; ++i) c.fill_rect({xs[i], t.y, 1, th}, kLine);
  c.stroke_round_rect({t.x, t.y, t.w, th}, 4, 1, kLine);
}

// ================================================================ 下位机

void Ui::gantry_card(Canvas& c, const Rect& r, const View& v) {
  c.fill_round_rect(r, kRadius, kPanel);
  const GantryView* gp = v.state ? &v.state->gantry : nullptr;
  const bool have = gp && gp->link == 1 && gp->unix_ms > 0 && sane(gp->x, -1000, 1000) && sane(gp->y, -1000, 1000) &&
                    sane(gp->z, -1000, 1000);
  // 第一行: X Y Z。任务程序没在运行时是它停下时的位置 (灰的)
  const Color vc = have && v.alive ? kText : kText3;
  const char* axes[3] = {"X", "Y", "Z"};
  const float vals[3] = {have ? gp->x : 0, have ? gp->y : 0, have ? gp->z : 0};
  const float cw = (r.w - 28) / 3;
  for (int i = 0; i < 3; ++i) {
    const float cx = r.x + 14 + cw * static_cast<float>(i);
    c.text(s_, cx, r.y + 40, axes[i], kText3);
    c.text(num_, cx + 18, r.y + 42, have ? fmt("%.1f", vals[i]) : std::string("—"), vc);
  }
  // 第二行: roll、夹爪、储物盒 (或者故障原因), 右边状态
  Status st = gp ? gantry_status(*gp) : Status{"没连接", kGray};
  if (!v.alive || st.color.r == kRed.r) st = {"空闲", kGray};
  const float chip_x = chip(c, mb_, r.right() - 12, r.y + 70, st.text, st.color);
  std::string line;
  Color lc = vc;
  if (have) {
    line = (gp->roll < 0 || !sane(gp->roll, 0, 360) ? std::string("roll 不出力") : fmt("roll %.0f°", gp->roll)) + "  " +
           gripper_text(gp->gripper) + (gp->box > 0 ? fmt("  盒%d格", gp->box) : std::string());
  } else {
    line = "还没有下位机的状态";
    lc = kText3;
  }
  c.text_fit(m_, r.x + 14, mid(m_, r.y + 56, 28), line, chip_x - r.x - 24, lc);
}

// ================================================================ 分拣进度

void Ui::progress_card(Canvas& c, const Rect& r, const View& v) {
  c.fill_round_rect(r, kRadius, kPanel);
  if (!v.state) {
    c.text(m_, r.x + r.w / 2, mid(m_, r.y, r.h), "还没有分拣过", kText3, Align::Center);
    return;
  }
  const State& s = *v.state;
  // 常驻视觉进程 (mode "视觉") 写的: 显示这一眼看到的 (托盘上几块、几块看不全、每一类几块), 不是分拣进度。
  // "能抓几块" 是夹爪的计划, 推积木用不上, 不显示; 看不全的认不出类别, 要换个角度或者让开再看
  const bool watch = is_watch(&s);
  std::string title = watch ? "托盘上" : v.alive ? "分拣" : "上次分拣";
  if (s.mode[0] && !watch) title += std::string(" · ") + s.mode;
  std::string when;
  if (watch) {
    if (!v.alive) when = ago_text(v.now_ms, s.phase_unix_ms);
  } else if (v.alive && s.started_unix_ms > 0) {
    when = "用时 " + duration_text(static_cast<double>(v.now_ms - s.started_unix_ms) / 1000.0);
  } else if (!v.alive) {
    when = ago_text(v.now_ms, s.phase_unix_ms);
  }
  const float ww = when.empty() ? 0 : m_.width(when);
  c.text_fit(m_, r.x + 14, r.y + 30, title, r.w - 40 - ww, kText2);
  if (!when.empty()) c.text(m_, r.right() - 14, r.y + 30, when, kText2, Align::Right);

  const int nc_all = n_classes_of(s);
  int present = 0;  // 这一眼看到的有几类
  for (int i = 0; i < nc_all; ++i) present += s.classes[i].left > 0 ? 1 : 0;
  const float cw = (r.w - 28) / 3;
  int hidden = 0;
  for (int i = 0; i < n_blocks_of(s); ++i) hidden += (s.blocks[i].flags & kHidden) && !(s.blocks[i].flags & kPicked) ? 1 : 0;
  const int nums[3] = {watch ? s.on_tray : s.picked, watch ? hidden : s.missed, watch ? present : s.on_tray};
  const char* const caps_sort[3] = {"放好", "没夹到", "托盘上"};
  const char* const caps_watch[3] = {"块", "看不全", "类"};
  const char* const* caps = watch ? caps_watch : caps_sort;
  const Color cols[3] = {watch ? kText : s.picked > 0 ? kGreen : kText,
                         watch ? (hidden > 0 ? kAmber : kText3) : s.missed > 0 ? kAmber : kText3, kText};
  for (int i = 0; i < 3; ++i) {
    const float cx = r.x + 14 + cw * (static_cast<float>(i) + 0.5f);
    const int n = std::clamp(nums[i], -999, 9999);
    c.text(xl_, cx, r.y + 82, std::to_string(n), cols[i], Align::Center);
    c.text(s_, cx, r.y + 104, caps[i], kText3, Align::Center);
  }
  c.fill_rect({r.x + 14, r.y + 116, r.w - 28, 1}, kLine);

  // 每一类: 按格子排 (还没分格子的放后面), 放得下几行放几行; 一列放得下就一列 (名字不用截短), 不然两列。
  // 实时识别时只列这一眼看到的类
  std::vector<int> order;
  for (int i = 0; i < nc_all; ++i) {
    if (!watch || s.classes[i].left > 0) order.push_back(i);
  }
  const int nc = static_cast<int>(order.size());
  if (nc == 0) {
    c.text(m_, r.x + r.w / 2, mid(m_, r.y + 116, r.h - 116), watch ? "托盘上没看到积木" : "还没认出积木的类别", kText3,
           Align::Center);
    return;
  }
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    const int sa = s.classes[a].slot ? s.classes[a].slot : 99, sb = s.classes[b].slot ? s.classes[b].slot : 99;
    return sa < sb;
  });
  const float rh = kClassRowH, y0 = r.y + 122;
  const int rows_n = std::max(1, static_cast<int>((r.bottom() - 2 - y0) / rh));
  const int cols_n = nc <= rows_n ? 1 : 2, cells = cols_n * rows_n;
  const float colw = (r.w - 28) / cols_n;
  for (int k = 0; k < std::min<int>(cells, static_cast<int>(order.size())); ++k) {
    const float cx = r.x + 14 + colw * static_cast<float>(k % cols_n);
    const float cy = y0 + rh * static_cast<float>(k / cols_n);
    if (k == cells - 1 && static_cast<int>(order.size()) > cells) {
      c.text(s_, cx + 4, mid(s_, cy, rh), fmt("还有 %d 类", static_cast<int>(order.size()) - cells + 1), kText3);
      break;
    }
    const ClassView& cl = s.classes[order[k]];
    c.disc({cx + 8, cy + rh / 2}, 7, class_color_of(s, order[k]));
    c.ring({cx + 8, cy + rh / 2}, 7.5f, 1, kText.alpha(50));
    // 右边: "×2" 放好几块 (实时识别: 托盘上几块) + 小方块里写第几格 (还没分格子的写 "—"; 实时识别不写)
    const float right = cx + colw - 8;
    Rect sr{right + 6, cy + 5, 0, rh - 10};
    if (!watch) {
      const std::string slot = cl.slot ? fmt("%d格", cl.slot) : std::string("—");
      const float sw = s_.width(slot) + 12;
      sr = {right - sw, cy + 5, sw, rh - 10};
      c.fill_round_rect(sr, 6, kPanel2);
      c.text(s_, sr.x + sw / 2, mid(s_, sr.y, sr.h), slot, cl.slot ? kText2 : kText3, Align::Center);
    }
    const int n_here = watch ? cl.left : cl.done;
    const std::string count = fmt("×%d", n_here);
    const float cwid = c.text(s_, sr.x - 6, mid(s_, cy, rh), count, n_here > 0 ? kText : kText3, Align::Right);
    c.text_fit(s_, cx + 22, mid(s_, cy, rh), class_name(cl.label), sr.x - 6 - cwid - 6 - (cx + 22), kText);
  }
}

// ================================================================ 分拣记录页

void Ui::records_page(Canvas& c, const Rect& r, const View& v) {
  const auto& rows = *v.records;
  const float k = std::min(w_ / kWidth, h_ / kHeight);
  const float lw = std::min(std::round(420 * k), std::round(r.w * 0.45f));
  latest_card(c, {r.x, r.y, lw, r.h}, rows.empty() ? nullptr : &rows.back());
  records_table(c, {r.x + lw + 8, r.y, r.w - lw - 8, r.h}, rows);
}

void Ui::latest_card(Canvas& c, const Rect& r, const RecordRow* row) {
  c.fill_round_rect(r, kRadius, kPanel);
  c.text(l_, r.x + 14, r.y + 36, "本次分拣", kText);
  if (!row) {
    c.text(l_, r.x + r.w / 2, r.y + r.h / 2 - 6, "分拣进行中", kText2, Align::Center);
    c.text(m_, r.x + r.w / 2, r.y + r.h / 2 + 30, "第一件进盒后在这里显示", kText3, Align::Center);
    return;
  }
  chip(c, mb_, r.right() - 12, r.y + 26, fmt("储物盒 %d", row->entry.slot), kBlue);
  // 货物图片: 4:3, 下面留给名称和两个大数字
  const float ph = std::min((r.w - 28) * 0.75f, r.h - 52 - 170);
  const Rect box{r.x + 14, r.y + 52, r.w - 28, ph};
  c.fill_round_rect(box, 8, kPanel2);
  if (row->picture && row->picture->width > 0) {
    const Rect dst = fit_rect(box.inset(4), row->picture->width, row->picture->height);
    c.blit_bgr(row->picture->bgr.data(), row->picture->width, row->picture->height,
               static_cast<std::size_t>(row->picture->width) * 3, dst);
  } else {
    c.text(m_, box.x + box.w / 2, mid(m_, box.y, box.h), "没有图片", kText3, Align::Center);
  }
  float y = box.bottom() + 12;
  c.text(s_, r.x + 14, y + 16, "货物名称", kText3);
  c.text_fit(xl_, r.x + r.w / 2, y + 60, row->entry.name, r.w - 28, kText, Align::Center);
  y += 74;
  c.fill_rect({r.x + 14, y, r.w - 28, 1}, kLine);
  const float half = (r.w - 28) / 2;
  const float x0 = r.x + 14 + half * 0.5f, x1 = r.x + 14 + half * 1.5f;
  c.text(s_, x0, y + 24, "序号", kText3, Align::Center);
  c.text(xl_, x0, y + 72, std::to_string(row->entry.seq), kText, Align::Center);
  c.text(s_, x1, y + 24, "分拣成功总数量", kText3, Align::Center);
  c.text(xl_, x1, y + 72, std::to_string(row->entry.total), kGreen, Align::Center);
}

void Ui::records_table(Canvas& c, const Rect& r, const std::vector<RecordRow>& rows) {
  c.fill_round_rect(r, kRadius, kPanel);
  c.text(l_, r.x + 14, r.y + 36, "分拣记录", kText);
  c.text(m_, r.right() - 14, r.y + 36, fmt("成功 %d 件", rows.empty() ? 0 : rows.back().entry.total), kText2, Align::Right);
  const Rect t{r.x + 10, r.y + 52, r.w - 20, r.h - 62};
  constexpr float kHead = 40, kRowMin = 70;
  const int fit = std::max(1, static_cast<int>((t.h - kHead) / kRowMin));
  const float rh = (t.h - kHead) / static_cast<float>(fit);
  const float fr[4] = {0.13f, 0.35f, 0.22f, 0.30f};  // 序号 | 货物名称 | 图片 | 分拣成功总数量
  float xs[5] = {t.x};
  for (int i = 0; i < 4; ++i) xs[i + 1] = xs[i] + t.w * fr[i];
  c.fill_rect({t.x, t.y, t.w, kHead}, kPanel2);
  const char* const heads[4] = {"序号", "货物名称", "图片", "分拣成功总数量"};
  for (int i = 0; i < 4; ++i) c.text(m_, (xs[i] + xs[i + 1]) / 2, mid(m_, t.y, kHead), heads[i], kText2, Align::Center);
  // 放得下几行就显示最新的几行 (旧的往上滚走)
  const int n = static_cast<int>(rows.size());
  const int first = std::max(0, n - fit);
  for (int i = 0; i < fit; ++i) {
    const float y = t.y + kHead + rh * static_cast<float>(i);
    if (first + i >= n) break;
    const RecordRow& row = rows[static_cast<std::size_t>(first + i)];
    if (first + i == n - 1) {
      c.fill_rect({t.x, y, t.w, rh}, kGreen.alpha(34));
      c.fill_rect({t.x, y, 5, rh}, kGreen);
    }
    c.text(l_, (xs[0] + xs[1]) / 2, mid(l_, y, rh), std::to_string(row.entry.seq), kText, Align::Center);
    c.text_fit(l_, (xs[1] + xs[2]) / 2, mid(l_, y, rh), row.entry.name, xs[2] - xs[1] - 12, kText, Align::Center);
    const Rect cell{xs[2] + 4, y + 4, xs[3] - xs[2] - 8, rh - 8};
    if (row.picture && row.picture->width > 0) {
      const Rect dst = fit_rect(cell, row.picture->width, row.picture->height);
      c.blit_bgr(row.picture->bgr.data(), row.picture->width, row.picture->height,
                 static_cast<std::size_t>(row.picture->width) * 3, dst);
    } else {
      c.text(l_, (xs[2] + xs[3]) / 2, mid(l_, y, rh), "—", kText3, Align::Center);
    }
    c.text(l_, (xs[3] + xs[4]) / 2, mid(l_, y, rh), std::to_string(row.entry.total), kGreen, Align::Center);
    c.fill_rect({t.x, y + rh - 1, t.w, 1}, kLine);
  }
  if (n == 0) c.text(m_, t.x + t.w / 2, mid(m_, t.y + kHead, rh), "还没有分拣成功的货物", kText3, Align::Center);
  const float th = kHead + rh * static_cast<float>(fit);
  for (int i = 1; i < 4; ++i) c.fill_rect({xs[i], t.y, 1, th}, kLine);
  c.stroke_round_rect({t.x, t.y, t.w, th}, 4, 1, kLine);
}

}  // namespace vision::hmi
