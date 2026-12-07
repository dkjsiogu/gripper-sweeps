#include "vision/hmi/canvas.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace vision::hmi {

namespace {

float clamp01(float v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

bool integral(float v) { return v == std::floor(v); }

/// 坐标转成整数像素前先限幅 (乱的数、无穷大、NaN 转 int 是未定义行为)
int px(float v, bool up) {
  if (!(v == v)) return 0;
  v = std::clamp(v, -1e6f, 1e6f);
  return static_cast<int>(up ? std::ceil(v) : std::floor(v));
}

bool finite(float v) { return std::isfinite(v) && std::fabs(v) < 1e6f; }

/// 点到线段的距离
float segment_distance(float px, float py, Point a, Point b) {
  const float dx = b.x - a.x, dy = b.y - a.y;
  const float len2 = dx * dx + dy * dy;
  float t = len2 > 0 ? ((px - a.x) * dx + (py - a.y) * dy) / len2 : 0;
  t = clamp01(t);
  const float ex = a.x + t * dx - px, ey = a.y + t * dy - py;
  return std::sqrt(ex * ex + ey * ey);
}

/// 圆角矩形的有符号距离 (里面是负的)
float round_rect_sdf(float px, float py, const Rect& r, float radius) {
  const float hw = r.w / 2, hh = r.h / 2;
  radius = std::min(radius, std::min(hw, hh));
  const float qx = std::fabs(px - (r.x + hw)) - (hw - radius);
  const float qy = std::fabs(py - (r.y + hh)) - (hh - radius);
  const float ox = std::max(qx, 0.0f), oy = std::max(qy, 0.0f);
  return std::sqrt(ox * ox + oy * oy) + std::min(std::max(qx, qy), 0.0f) - radius;
}

bool ascii_word(char32_t c) { return c < 0x80 && (std::isalnum(static_cast<int>(c)) || c == '_' || c == '.' || c == '-'); }

}  // namespace

Color mix(Color a, Color b, float t) {
  t = clamp01(t);
  auto m = [t](std::uint8_t x, std::uint8_t y) {
    return static_cast<std::uint8_t>(std::lround(static_cast<float>(x) + (static_cast<float>(y) - x) * t));
  };
  return {m(a.r, b.r), m(a.g, b.g), m(a.b, b.b), m(a.a, b.a)};
}

Canvas::Canvas(int width, int height)
    : w_(std::max(1, width)), h_(std::max(1, height)), px_(static_cast<std::size_t>(w_) * h_ * 4, 0) {
  unclip();
}

Color Canvas::at(int x, int y) const {
  if (x < 0 || y < 0 || x >= w_ || y >= h_) return {};
  const std::uint8_t* p = &px_[(static_cast<std::size_t>(y) * w_ + x) * 4];
  return {p[2], p[1], p[0], 255};
}

void Canvas::clip(const Rect& r) {
  cx0_ = std::clamp(px(r.x, false), 0, w_);
  cy0_ = std::clamp(px(r.y, false), 0, h_);
  cx1_ = std::clamp(px(r.right(), true), cx0_, w_);
  cy1_ = std::clamp(px(r.bottom(), true), cy0_, h_);
}

void Canvas::unclip() {
  cx0_ = cy0_ = 0;
  cx1_ = w_;
  cy1_ = h_;
}

void Canvas::blend(std::uint8_t* p, Color c, int coverage) {
  const int a = coverage * c.a / 255;
  if (a <= 0) return;
  if (a >= 255) {
    p[0] = c.b, p[1] = c.g, p[2] = c.r;
    return;
  }
  const int ia = 255 - a;
  p[0] = static_cast<std::uint8_t>((p[0] * ia + c.b * a + 127) / 255);
  p[1] = static_cast<std::uint8_t>((p[1] * ia + c.g * a + 127) / 255);
  p[2] = static_cast<std::uint8_t>((p[2] * ia + c.r * a + 127) / 255);
}

template <typename Sdf>
void Canvas::shade(float x0, float y0, float x1, float y1, Color c, Sdf sdf) {
  const int ix0 = std::max(cx0_, px(x0, false));
  const int iy0 = std::max(cy0_, px(y0, false));
  const int ix1 = std::min(cx1_, px(x1, true));
  const int iy1 = std::min(cy1_, px(y1, true));
  for (int y = iy0; y < iy1; ++y) {
    std::uint8_t* row = &px_[static_cast<std::size_t>(y) * w_ * 4];
    for (int x = ix0; x < ix1; ++x) {
      const float d = sdf(x + 0.5f, y + 0.5f);
      if (d >= 0.5f) continue;
      blend(row + x * 4, c, d <= -0.5f ? 255 : static_cast<int>((0.5f - d) * 255 + 0.5f));
    }
  }
}

void Canvas::clear(Color c) {
  for (std::size_t i = 0; i < px_.size(); i += 4) px_[i] = c.b, px_[i + 1] = c.g, px_[i + 2] = c.r, px_[i + 3] = 255;
}

void Canvas::fill_rect(const Rect& r, Color c) {
  if (!(r.w > 0) || !(r.h > 0) || !finite(r.x) || !finite(r.y) || !finite(r.w) || !finite(r.h)) return;
  if (integral(r.x) && integral(r.y) && integral(r.w) && integral(r.h)) {
    const int x0 = std::max(cx0_, static_cast<int>(r.x)), x1 = std::min(cx1_, static_cast<int>(r.right()));
    const int y0 = std::max(cy0_, static_cast<int>(r.y)), y1 = std::min(cy1_, static_cast<int>(r.bottom()));
    for (int y = y0; y < y1; ++y) {
      std::uint8_t* row = &px_[static_cast<std::size_t>(y) * w_ * 4];
      for (int x = x0; x < x1; ++x) blend(row + x * 4, c, 255);
    }
    return;
  }
  const float cx = r.x + r.w / 2, cy = r.y + r.h / 2;
  shade(r.x, r.y, r.right(), r.bottom(), c,
        [&](float px, float py) { return std::max(std::fabs(px - cx) - r.w / 2, std::fabs(py - cy) - r.h / 2); });
}

void Canvas::fill_round_rect(const Rect& r, float radius, Color c) {
  if (r.w <= 0 || r.h <= 0) return;
  if (radius <= 0) return fill_rect(r, c);
  shade(r.x, r.y, r.right(), r.bottom(), c, [&](float px, float py) { return round_rect_sdf(px, py, r, radius); });
}

void Canvas::stroke_round_rect(const Rect& r, float radius, float width, Color c) {
  if (r.w <= 0 || r.h <= 0 || width <= 0) return;
  const Rect mid = r.inset(width / 2);
  const float rad = std::max(0.0f, radius - width / 2);
  shade(r.x, r.y, r.right(), r.bottom(), c,
        [&](float px, float py) { return std::fabs(round_rect_sdf(px, py, mid, rad)) - width / 2; });
}

void Canvas::line(Point a, Point b, float width, Color c) {
  const float h = width / 2 + 1;
  shade(std::min(a.x, b.x) - h, std::min(a.y, b.y) - h, std::max(a.x, b.x) + h, std::max(a.y, b.y) + h, c,
        [&](float px, float py) { return segment_distance(px, py, a, b) - width / 2; });
}

void Canvas::dashed_line(Point a, Point b, float width, float dash, float gap, Color c) {
  const float dx = b.x - a.x, dy = b.y - a.y;
  const float len = std::sqrt(dx * dx + dy * dy);
  if (!(len > 0) || !finite(len) || dash <= 0 || len / (dash + gap) > 10000) return;
  for (float s = 0; s < len; s += dash + gap) {
    const float e = std::min(len, s + dash);
    line({a.x + dx * s / len, a.y + dy * s / len}, {a.x + dx * e / len, a.y + dy * e / len}, width, c);
  }
}

void Canvas::polyline(const std::vector<Point>& pts, float width, Color c, bool closed) {
  if (pts.size() < 2) return;
  float x0 = pts[0].x, y0 = pts[0].y, x1 = x0, y1 = y0;
  for (const auto& p : pts) x0 = std::min(x0, p.x), y0 = std::min(y0, p.y), x1 = std::max(x1, p.x), y1 = std::max(y1, p.y);
  const float h = width / 2 + 1;
  const std::size_t n = pts.size(), segs = closed ? n : n - 1;
  shade(x0 - h, y0 - h, x1 + h, y1 + h, c, [&](float px, float py) {
    float d = 1e9f;
    for (std::size_t i = 0; i < segs; ++i) d = std::min(d, segment_distance(px, py, pts[i], pts[(i + 1) % n]));
    return d - width / 2;
  });
}

void Canvas::fill_polygon(const std::vector<Point>& pts, Color c) {
  if (pts.size() < 3) return;
  float x0 = pts[0].x, y0 = pts[0].y, x1 = x0, y1 = y0;
  for (const auto& p : pts) x0 = std::min(x0, p.x), y0 = std::min(y0, p.y), x1 = std::max(x1, p.x), y1 = std::max(y1, p.y);
  const std::size_t n = pts.size();
  shade(x0 - 1, y0 - 1, x1 + 1, y1 + 1, c, [&](float px, float py) {
    float d = 1e9f;
    bool inside = false;
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
      const Point& a = pts[i];
      const Point& b = pts[j];
      if ((a.y > py) != (b.y > py) && px < (b.x - a.x) * (py - a.y) / (b.y - a.y) + a.x) inside = !inside;
      d = std::min(d, segment_distance(px, py, a, b));
    }
    return inside ? -d : d;
  });
}

void Canvas::disc(Point o, float radius, Color c) {
  shade(o.x - radius - 1, o.y - radius - 1, o.x + radius + 1, o.y + radius + 1, c,
        [&](float px, float py) { return std::hypot(px - o.x, py - o.y) - radius; });
}

void Canvas::ring(Point o, float radius, float width, Color c) {
  const float h = radius + width / 2 + 1;
  shade(o.x - h, o.y - h, o.x + h, o.y + h, c,
        [&](float px, float py) { return std::fabs(std::hypot(px - o.x, py - o.y) - radius) - width / 2; });
}

void Canvas::blit_bgr(const std::uint8_t* src, int sw, int sh, std::size_t stride, const Rect& dst) {
  if (!src || sw <= 0 || sh <= 0 || !(dst.w > 0) || !(dst.h > 0) || !finite(dst.x) || !finite(dst.y) || !finite(dst.w) ||
      !finite(dst.h))
    return;
  const int x0 = std::max(cx0_, static_cast<int>(std::lround(dst.x)));
  const int y0 = std::max(cy0_, static_cast<int>(std::lround(dst.y)));
  const int x1 = std::min(cx1_, static_cast<int>(std::lround(dst.right())));
  const int y1 = std::min(cy1_, static_cast<int>(std::lround(dst.bottom())));
  const float sx = static_cast<float>(sw) / dst.w, sy = static_cast<float>(sh) / dst.h;
  const bool same = std::fabs(sx - 1) < 1e-6f && std::fabs(sy - 1) < 1e-6f && integral(dst.x) && integral(dst.y);
  for (int y = y0; y < y1; ++y) {
    std::uint8_t* out = &px_[(static_cast<std::size_t>(y) * w_ + x0) * 4];
    if (same) {
      const std::uint8_t* in = src + static_cast<std::size_t>(y - static_cast<int>(dst.y)) * stride +
                               static_cast<std::size_t>(x0 - static_cast<int>(dst.x)) * 3;
      for (int x = x0; x < x1; ++x, out += 4, in += 3) out[0] = in[0], out[1] = in[1], out[2] = in[2];
      continue;
    }
    const float fy = std::clamp((y + 0.5f - dst.y) * sy - 0.5f, 0.0f, static_cast<float>(sh - 1));
    const int ya = static_cast<int>(fy), yb = std::min(ya + 1, sh - 1);
    const int wy = static_cast<int>((fy - ya) * 256);
    const std::uint8_t* ra = src + static_cast<std::size_t>(ya) * stride;
    const std::uint8_t* rb = src + static_cast<std::size_t>(yb) * stride;
    for (int x = x0; x < x1; ++x, out += 4) {
      const float fx = std::clamp((x + 0.5f - dst.x) * sx - 0.5f, 0.0f, static_cast<float>(sw - 1));
      const int xa = static_cast<int>(fx), xb = std::min(xa + 1, sw - 1);
      const int wx = static_cast<int>((fx - xa) * 256);
      for (int k = 0; k < 3; ++k) {
        const int top = ra[xa * 3 + k] * (256 - wx) + ra[xb * 3 + k] * wx;
        const int bot = rb[xa * 3 + k] * (256 - wx) + rb[xb * 3 + k] * wx;
        out[k] = static_cast<std::uint8_t>((top * (256 - wy) + bot * wy) >> 16);
      }
    }
  }
}

float Canvas::text(const Font& font, float x, float baseline, std::string_view s, Color c, Align align) {
  const float width = font.width(s);
  if (!finite(x) || !finite(baseline)) return width;
  if (align == Align::Center) x -= width / 2;
  else if (align == Align::Right) x -= width;
  std::int64_t pen = static_cast<std::int64_t>(std::lround(x * 64));
  const int base = static_cast<int>(std::lround(baseline));
  for (std::size_t i = 0; i < s.size();) {
    const Glyph& g = font.glyph(next_utf8(s, i));
    const int gx = static_cast<int>((pen + 32) >> 6) + g.left;
    const int gy = base - g.top;
    pen += g.advance64;
    if (!g.bits) continue;
    const int xa = std::max(gx, cx0_), xb = std::min(gx + g.width, cx1_);
    const int ya = std::max(gy, cy0_), yb = std::min(gy + g.height, cy1_);
    for (int y = ya; y < yb; ++y) {
      const std::uint8_t* in = g.bits + static_cast<std::size_t>(y - gy) * g.width;
      std::uint8_t* row = &px_[static_cast<std::size_t>(y) * w_ * 4];
      for (int xx = xa; xx < xb; ++xx) {
        const std::uint8_t cov = in[xx - gx];
        if (cov) blend(row + xx * 4, c, cov);
      }
    }
  }
  return width;
}

float Canvas::text_fit(const Font& font, float x, float baseline, std::string_view s, float max_width, Color c,
                       Align align) {
  return text(font, x, baseline, fit_text(font, s, max_width), c, align);
}

std::string fit_text(const Font& font, std::string_view s, float max_width) {
  if (font.width(s) <= max_width) return std::string(s);
  const std::string_view ellipsis = "…";
  const float limit = max_width - font.width(ellipsis);
  std::string out;
  float w = 0;
  for (std::size_t i = 0; i < s.size();) {
    const std::size_t start = i;
    const float cw = font.glyph(next_utf8(s, i)).advance64 / 64.0f;
    if (w + cw > limit) break;
    w += cw;
    out.append(s.substr(start, i - start));
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out + std::string(ellipsis);
}

/// 不能放在行首的标点
static bool no_line_start(char32_t cp) {
  switch (cp) {
    case U'。': case U'，': case U'、': case U'；': case U'：': case U'！': case U'？': case U'）': case U'」':
    case U'』': case U'】': case U'》': case U'…': case U',': case U'.': case U';': case U':': case U'!': case U'?':
    case U')':
      return true;
    default:
      return false;
  }
}

std::vector<std::string> wrap_text(const Font& font, std::string_view s, float max_width, int max_lines) {
  std::vector<std::string> lines;
  if (max_lines <= 0) return lines;
  std::size_t i = 0;
  while (i < s.size() && static_cast<int>(lines.size()) < max_lines - 1) {
    // 这一行能放到哪
    float w = 0;
    std::size_t j = i, last_space = std::string_view::npos;
    bool newline = false;
    while (j < s.size()) {
      std::size_t k = j;
      const char32_t cp = next_utf8(s, k);
      if (cp == '\n') {
        newline = true;
        break;
      }
      const float cw = font.glyph(cp).advance64 / 64.0f;
      if (w + cw > max_width && j > i) break;
      if (cp == ' ') last_space = j;
      w += cw;
      j = k;
    }
    if (j >= s.size() && !newline) break;  // 剩下的一行放得下
    std::size_t end = j;
    if (!newline && last_space != std::string_view::npos && last_space > i && j > i) {
      // 断在英文单词中间: 退到前一个空格
      const auto next = static_cast<unsigned char>(s[j]), prev = static_cast<unsigned char>(s[j - 1]);
      if (ascii_word(next) && ascii_word(prev)) end = last_space;
    }
    if (!newline && end == j) {
      // 句号、逗号这类标点不放在行首: 挂在这一行末尾 (超出一点点)
      while (end < s.size()) {
        std::size_t k = end;
        if (!no_line_start(next_utf8(s, k))) break;
        end = k;
      }
    }
    std::string line(s.substr(i, end - i));
    while (!line.empty() && line.back() == ' ') line.pop_back();
    lines.push_back(line);
    i = end;
    if (i < s.size() && (s[i] == ' ' || s[i] == '\n')) ++i;
  }
  if (i < s.size()) {
    std::string_view rest = s.substr(i);
    const auto nl = rest.find('\n');
    lines.push_back(fit_text(font, rest.substr(0, nl), max_width));
    if (nl != std::string_view::npos && static_cast<int>(lines.size()) >= max_lines) {
      // 后面还有行但放不下了: 最后一行末尾加省略号
      std::string& last = lines.back();
      if (last.size() < 3 || last.compare(last.size() - 3, 3, "…") != 0)
        last = fit_text(font, last + "…", max_width);
    }
  }
  return lines;
}

}  // namespace vision::hmi
