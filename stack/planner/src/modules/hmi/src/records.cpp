#include "vision/hmi/records.hpp"

#include <charconv>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace vision::hmi {

namespace {

// 货物名称是分拣程序运行时拼的: 名称里可能出现的字写在源码里, bake_fonts.py 才会给大字号也渲染它们
[[maybe_unused]] constexpr const char* kNameGlyphs =
    "红橙黄绿青蓝紫黑白灰粉棕浅深色正方长体三四五六八棱柱锥圆球面梯形菱拱环货物";

bool to_int(std::string_view s, int& out) {
  const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
  return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

/// 跳过空白和 "#" 注释, 读一个非负整数
bool ppm_int(std::istream& in, int& out) {
  int c = in.get();
  while (c != EOF && (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '#')) {
    if (c == '#')
      while (c != EOF && c != '\n') c = in.get();
    c = in.get();
  }
  if (c < '0' || c > '9') return false;
  long v = 0;
  while (c >= '0' && c <= '9') {
    v = v * 10 + (c - '0');
    if (v > 1000000) return false;
    c = in.get();
  }
  out = static_cast<int>(v);
  return c != EOF;  // 数字后面那一个空白也吃掉了
}

}  // namespace

std::vector<RecordEntry> parse_records(std::string_view text) {
  std::vector<RecordEntry> out;
  std::size_t start = 0;
  while (start < text.size()) {
    std::size_t end = text.find('\n', start);
    if (end == std::string_view::npos) end = text.size();
    std::string_view line = text.substr(start, end - start);
    start = end + 1;
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty() || line.front() == '#') continue;
    std::vector<std::string_view> f;
    std::size_t p = 0;
    for (;;) {
      const std::size_t tab = line.find('\t', p);
      f.push_back(line.substr(p, tab == std::string_view::npos ? std::string_view::npos : tab - p));
      if (tab == std::string_view::npos) break;
      p = tab + 1;
    }
    RecordEntry e;
    if (f.size() != 5 || !to_int(f[0], e.seq) || !to_int(f[1], e.slot) || !to_int(f[2], e.total)) continue;
    if (e.seq <= 0 || e.total <= 0 || e.slot < 0 || f[3].empty() || f[3].size() > 96 || f[4].size() > 256) continue;
    e.name = std::string(f[3]);
    e.image = std::string(f[4]);
    out.push_back(std::move(e));
  }
  return out;
}

std::vector<RecordEntry> read_records_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  return parse_records(ss.str());
}

bool load_ppm(const std::string& path, Picture& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f || f.get() != 'P' || f.get() != '6') return false;
  int w = 0, h = 0, maxv = 0;
  if (!ppm_int(f, w) || !ppm_int(f, h) || !ppm_int(f, maxv)) return false;
  if (w <= 0 || h <= 0 || w > 4096 || h > 4096 || maxv != 255) return false;
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3);
  if (!f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()))) return false;
  for (std::size_t i = 0; i < rgb.size(); i += 3) std::swap(rgb[i], rgb[i + 2]);
  out.width = w;
  out.height = h;
  out.bgr = std::move(rgb);
  return true;
}

bool write_ack(const std::string& path, int seq) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp);
    f << seq << "\n";
    if (!f) return false;
  }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

}  // namespace vision::hmi
