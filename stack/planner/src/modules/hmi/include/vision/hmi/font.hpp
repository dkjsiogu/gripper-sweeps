#pragma once

// 预先渲染好的字体 (tools/hmi/bake_fonts.py 生成的 fonts.bin): 每个字号一套灰度字形。
// 界面程序自己画字, 不依赖 FreeType / Pango, 电脑上和 Jetson 上画出来一样。

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vision::hmi {

struct Glyph {
  std::uint8_t width = 0, height = 0;
  std::int8_t left = 0;    ///< 字形左边离笔的位置
  std::int8_t top = 0;     ///< 字形顶上在基线以上多少像素
  std::uint16_t advance64 = 0;  ///< 写完这个字笔往右走多少 (1/64 像素)
  const std::uint8_t* bits = nullptr;  ///< width x height 灰度 (255 = 实心)
};

class Font {
 public:
  const std::string& name() const { return name_; }
  int size() const { return size_; }
  int ascent() const { return ascent_; }    ///< 基线以上
  int descent() const { return descent_; }  ///< 基线以下 (正数)
  int line_height() const { return ascent_ + descent_; }
  /// 这个字的字形; 没有就用 "□" (再没有用 "?")
  const Glyph& glyph(char32_t cp) const;
  bool has(char32_t cp) const;
  /// 一行字多宽 (像素)
  float width(std::string_view utf8) const;

 private:
  friend class FontSet;
  struct Entry {
    char32_t cp;
    Glyph glyph;
  };
  std::string name_;
  int size_ = 0, ascent_ = 0, descent_ = 0;
  std::vector<Entry> glyphs_;  // 按码位排序
  Glyph missing_;
};

class FontSet {
 public:
  FontSet() = default;
  FontSet(FontSet&&) = default;  // 字形指向 data_ 的缓冲区, 移动不变; 不能复制
  FontSet& operator=(FontSet&&) = default;
  FontSet(const FontSet&) = delete;
  FontSet& operator=(const FontSet&) = delete;

  /// 读 fonts.bin。读不了、格式不对抛 std::runtime_error
  static FontSet load(const std::string& path);
  /// 按名字 (bake_fonts.py 的 FACES): s m mb l num xl。没有抛 std::out_of_range
  const Font& get(std::string_view name) const;

 private:
  std::vector<std::uint8_t> data_;
  std::vector<Font> fonts_;
};

/// 从 s[i] 读一个 UTF-8 字符, i 移到下一个。坏的字节当成 U+FFFD
char32_t next_utf8(std::string_view s, std::size_t& i);

}  // namespace vision::hmi
