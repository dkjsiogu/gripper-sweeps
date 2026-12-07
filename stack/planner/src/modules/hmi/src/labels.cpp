#include "vision/hmi/labels.hpp"

#include <cctype>
#include <vector>

namespace vision::hmi {

namespace {

struct Word {
  std::string_view en;
  std::string_view zh;
  std::uint32_t rgb;
};

// classify.cpp / identity_plan.py 的所有颜色 (多字颜色 "浅蓝"/"深蓝" 放在单字 "蓝" 之前, 确保中文前缀优先匹配)
constexpr Word kColors[] = {
    {"light_blue", "浅蓝", 0x66C7F4}, {"dark_blue", "深蓝", 0x2552B8},
    {"white", "白", 0xEEEEEE},        {"black", "黑", 0x3A3A3A},  {"gray", "灰", 0x9A9A9A},   {"pink", "粉", 0xFF8FB1},
    {"red", "红", 0xE5484D},          {"brown", "棕", 0x9C6644},  {"orange", "橙", 0xF5873B}, {"yellow", "黄", 0xF2D23C},
    {"green", "绿", 0x46C45A},        {"cyan", "青", 0x3CC8D8},   {"blue", "蓝", 0x3D7FF5},   {"purple", "紫", 0x9B6BF2},
};
// shape_name() 和 YOLO-cls 12 几何形状的所有结果, 还有模拟托盘 (picker.yaml 的 sim 一节) 里用的
constexpr Word kShapes[] = {
    {"cube", "方块", 0},      {"bar", "长条", 0},       {"triangle", "三角", 0},  {"wedge", "三角块", 0},
    {"cylinder", "圆柱", 0},  {"hexagon", "六角", 0},   {"pentagon", "五角", 0},  {"octagon", "八角", 0},
    {"trapezoid", "梯形", 0}, {"rhombus", "菱形", 0},   {"arch", "拱形", 0},      {"lblock", "L形", 0},
    {"cross", "十字", 0},     {"block", "积木", 0},     {"prism", "三棱柱", 0},
};

std::vector<std::string_view> split(std::string_view s) {
  std::vector<std::string_view> parts;
  std::size_t start = 0;
  for (std::size_t i = 0; i <= s.size(); ++i) {
    if (i == s.size() || s[i] == '_') {
      parts.push_back(s.substr(start, i - start));
      start = i + 1;
    }
  }
  return parts;
}

bool digits(std::string_view s) {
  if (s.empty()) return false;
  for (char c : s)
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  return true;
}

/// 颜色_形状[_序号] 拆开; 不是这个样子 (或者颜色、形状不认识) 返回 false
bool parse(std::string_view label, const Word*& color, const Word*& shape, std::string_view& number) {
  const auto parts = split(label);
  if (parts.size() < 2 || parts.size() > 3 || (parts.size() == 3 && !digits(parts[2]))) return false;
  color = shape = nullptr;
  for (const auto& w : kColors)
    if (w.en == parts[0]) color = &w;
  for (const auto& w : kShapes)
    if (w.en == parts[1]) shape = &w;
  number = parts.size() == 3 ? parts[2] : std::string_view{};
  return color && shape;
}

/// 拉回那套识别 (tools/identity.py) 的中文名, 例如 "黑正方体"、"红?五棱柱": 开头是颜色字, 后面是形状
const Word* zh_color(std::string_view label, std::string_view& rest) {
  for (const auto& w : kColors) {
    if (label.substr(0, w.zh.size()) == w.zh && label.size() > w.zh.size()) {
      rest = label.substr(w.zh.size());
      return &w;
    }
  }
  return nullptr;
}

}  // namespace

std::string class_name(std::string_view label) {
  if (label.empty()) return "不认识的";
  const Word *color = nullptr, *shape = nullptr;
  std::string_view number;
  if (!parse(label, color, shape, number)) return std::string(label);
  std::string out = std::string(color->zh) + std::string(shape->zh);
  if (!number.empty()) out += " " + std::string(number);
  return out;
}

std::string color_word(std::string_view label) {
  const Word *color = nullptr, *shape = nullptr;
  std::string_view number;
  if (parse(label, color, shape, number)) return std::string(color->zh);
  std::string_view rest;
  const Word* zh = zh_color(label, rest);
  return zh ? std::string(zh->zh) : std::string();
}

std::string shape_word(std::string_view label) {
  const Word *color = nullptr, *shape = nullptr;
  std::string_view number;
  if (!parse(label, color, shape, number)) {
    std::string_view rest;
    return zh_color(label, rest) ? std::string(rest) : class_name(label);
  }
  std::string out(shape->zh);
  if (!number.empty()) out += " " + std::string(number);
  return out;
}

Color class_color(std::string_view label, bool* known) {
  const auto parts = split(label);
  for (const auto& w : kColors) {
    if (!parts.empty() && w.en == parts[0]) {
      if (known) *known = true;
      return rgb(w.rgb);
    }
  }
  std::string_view rest;
  if (const Word* zh = zh_color(label, rest)) {
    if (known) *known = true;
    return rgb(zh->rgb);
  }
  if (known) *known = false;
  return rgb(0x8A8F96);
}

}  // namespace vision::hmi
