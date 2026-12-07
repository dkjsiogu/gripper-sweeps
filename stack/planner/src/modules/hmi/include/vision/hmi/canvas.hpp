#pragma once

// 软件画布: 界面在内存里画好一整帧, 再整帧交给窗口 (X11) 或者存成 PNG。
// 形状用有符号距离算覆盖率 (抗锯齿), 字用 fonts.bin 的灰度字形。1024x600 一帧几毫秒, 不用 GPU。
// 像素排列 B, G, R, X (每个 4 字节), 和 X11 24 位 TrueColor 的内存排列一样, 可以直接 XPutImage。

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "vision/hmi/font.hpp"

namespace vision::hmi {

struct Color {
  std::uint8_t r = 0, g = 0, b = 0, a = 255;
  constexpr Color alpha(std::uint8_t new_a) const { return {r, g, b, new_a}; }
};
/// 0xRRGGBB
constexpr Color rgb(std::uint32_t hex, std::uint8_t a = 255) {
  return {static_cast<std::uint8_t>(hex >> 16), static_cast<std::uint8_t>(hex >> 8), static_cast<std::uint8_t>(hex), a};
}
/// a 和 b 按 t (0~1) 混合
Color mix(Color a, Color b, float t);

struct Point {
  float x = 0, y = 0;
};

struct Rect {
  float x = 0, y = 0, w = 0, h = 0;
  float right() const { return x + w; }
  float bottom() const { return y + h; }
  bool contains(float px, float py) const { return px >= x && px < right() && py >= y && py < bottom(); }
  Rect inset(float d) const { return {x + d, y + d, w - 2 * d, h - 2 * d}; }
  Rect inset(float dx, float dy) const { return {x + dx, y + dy, w - 2 * dx, h - 2 * dy}; }
};

enum class Align { Left, Center, Right };

class Canvas {
 public:
  Canvas(int width, int height);

  int width() const { return w_; }
  int height() const { return h_; }
  const std::uint8_t* data() const { return px_.data(); }
  std::uint8_t* data() { return px_.data(); }
  std::size_t stride() const { return static_cast<std::size_t>(w_) * 4; }
  /// (x, y) 的颜色 (测试用)
  Color at(int x, int y) const;

  /// 只在 r 里面画 (和画布求交)
  void clip(const Rect& r);
  void unclip();

  void clear(Color c);
  void fill_rect(const Rect& r, Color c);
  void fill_round_rect(const Rect& r, float radius, Color c);
  /// 边框 (线宽 width, 画在 r 里面)
  void stroke_round_rect(const Rect& r, float radius, float width, Color c);
  void line(Point a, Point b, float width, Color c);
  /// 虚线
  void dashed_line(Point a, Point b, float width, float dash, float gap, Color c);
  void polyline(const std::vector<Point>& pts, float width, Color c, bool closed = false);
  void fill_polygon(const std::vector<Point>& pts, Color c);
  void disc(Point center, float radius, Color c);
  void ring(Point center, float radius, float width, Color c);
  /// BGR 图 (每像素 3 字节) 双线性缩放到 dst
  void blit_bgr(const std::uint8_t* bgr, int width, int height, std::size_t stride, const Rect& dst);

  /// 写一行字: baseline = 基线的 y; align 是相对 x 的。返回宽度
  float text(const Font& font, float x, float baseline, std::string_view s, Color c, Align align = Align::Left);
  /// 同上, 放不下 max_width 就截短加 "…"
  float text_fit(const Font& font, float x, float baseline, std::string_view s, float max_width, Color c,
                 Align align = Align::Left);

 private:
  template <typename Sdf>
  void shade(float x0, float y0, float x1, float y1, Color c, Sdf sdf);
  void blend(std::uint8_t* p, Color c, int coverage /* 0~255 */);

  int w_, h_;
  int cx0_ = 0, cy0_ = 0, cx1_ = 0, cy1_ = 0;  // 裁剪框 [cx0, cx1) x [cy0, cy1)
  std::vector<std::uint8_t> px_;
};

/// 截短到 max_width 以内 (末尾加 "…")
std::string fit_text(const Font& font, std::string_view s, float max_width);
/// 按宽度折行, 最多 max_lines 行 (最后一行放不下截短)。中文每个字都可以断, 英文尽量在空格处断
std::vector<std::string> wrap_text(const Font& font, std::string_view s, float max_width, int max_lines);

}  // namespace vision::hmi
