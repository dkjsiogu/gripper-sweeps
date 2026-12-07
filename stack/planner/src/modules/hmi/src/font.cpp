#include "vision/hmi/font.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace vision::hmi {

namespace {

template <typename T>
T read_at(const std::vector<std::uint8_t>& d, std::size_t pos) {
  if (pos + sizeof(T) > d.size()) throw std::runtime_error("字体文件被截断了");
  T v;
  std::memcpy(&v, d.data() + pos, sizeof(T));
  return v;
}

}  // namespace

char32_t next_utf8(std::string_view s, std::size_t& i) {
  const auto c = static_cast<unsigned char>(s[i++]);
  if (c < 0x80) return c;
  int extra = 0;
  char32_t cp = 0;
  if ((c & 0xE0) == 0xC0) extra = 1, cp = c & 0x1F;
  else if ((c & 0xF0) == 0xE0) extra = 2, cp = c & 0x0F;
  else if ((c & 0xF8) == 0xF0) extra = 3, cp = c & 0x07;
  else return 0xFFFD;
  for (int k = 0; k < extra; ++k) {
    if (i >= s.size() || (static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) return 0xFFFD;
    cp = (cp << 6) | (static_cast<unsigned char>(s[i++]) & 0x3F);
  }
  return cp;
}

bool Font::has(char32_t cp) const {
  auto it = std::lower_bound(glyphs_.begin(), glyphs_.end(), cp, [](const Entry& e, char32_t c) { return e.cp < c; });
  return it != glyphs_.end() && it->cp == cp;
}

const Glyph& Font::glyph(char32_t cp) const {
  auto it = std::lower_bound(glyphs_.begin(), glyphs_.end(), cp, [](const Entry& e, char32_t c) { return e.cp < c; });
  if (it != glyphs_.end() && it->cp == cp) return it->glyph;
  return missing_;
}

float Font::width(std::string_view s) const {
  std::int64_t w = 0;
  for (std::size_t i = 0; i < s.size();) w += glyph(next_utf8(s, i)).advance64;
  return static_cast<float>(w) / 64.0f;
}

FontSet FontSet::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("打不开字体文件 " + path);
  FontSet set;
  set.data_.assign(std::istreambuf_iterator<char>(in), {});
  const auto& d = set.data_;
  if (d.size() < 32 || std::memcmp(d.data(), "VHMIFNT1", 8) != 0) throw std::runtime_error(path + " 不是字体文件");
  const auto count = read_at<std::uint32_t>(d, 8);
  for (std::uint32_t f = 0; f < count; ++f) {
    const std::size_t e = 32 + 64 * static_cast<std::size_t>(f);
    Font font;
    char name[17] = {};
    if (e + 64 > d.size()) throw std::runtime_error("字体文件被截断了");
    std::memcpy(name, d.data() + e, 16);
    font.name_ = name;
    font.size_ = read_at<std::uint16_t>(d, e + 16);
    font.ascent_ = read_at<std::int16_t>(d, e + 18);
    font.descent_ = read_at<std::int16_t>(d, e + 20);
    const auto n = read_at<std::uint32_t>(d, e + 24);
    const auto glyph_pos = read_at<std::uint32_t>(d, e + 28);
    const auto bitmap_pos = read_at<std::uint32_t>(d, e + 32);
    const auto bitmap_size = read_at<std::uint32_t>(d, e + 36);
    if (static_cast<std::size_t>(bitmap_pos) + bitmap_size > d.size()) throw std::runtime_error("字体文件被截断了");
    font.glyphs_.reserve(n);
    for (std::uint32_t g = 0; g < n; ++g) {
      const std::size_t r = glyph_pos + 16 * static_cast<std::size_t>(g);
      Font::Entry en;
      en.cp = read_at<std::uint32_t>(d, r);
      en.glyph.width = read_at<std::uint8_t>(d, r + 4);
      en.glyph.height = read_at<std::uint8_t>(d, r + 5);
      en.glyph.left = read_at<std::int8_t>(d, r + 6);
      en.glyph.top = read_at<std::int8_t>(d, r + 7);
      en.glyph.advance64 = read_at<std::uint16_t>(d, r + 8);
      const auto off = read_at<std::uint32_t>(d, r + 12);
      const std::size_t bytes = static_cast<std::size_t>(en.glyph.width) * en.glyph.height;
      if (static_cast<std::size_t>(off) + bytes > bitmap_size) throw std::runtime_error("字体文件里的字形越界了");
      en.glyph.bits = d.data() + bitmap_pos + off;
      font.glyphs_.push_back(en);
    }
    std::sort(font.glyphs_.begin(), font.glyphs_.end(), [](const Font::Entry& a, const Font::Entry& b) { return a.cp < b.cp; });
    for (char32_t fallback : {U'□', U'?'}) {
      if (font.has(fallback)) {
        font.missing_ = font.glyph(fallback);
        break;
      }
    }
    set.fonts_.push_back(std::move(font));
  }
  return set;
}

const Font& FontSet::get(std::string_view name) const {
  for (const auto& f : fonts_)
    if (f.name() == name) return f;
  throw std::out_of_range("字体文件里没有 " + std::string(name));
}

}  // namespace vision::hmi
