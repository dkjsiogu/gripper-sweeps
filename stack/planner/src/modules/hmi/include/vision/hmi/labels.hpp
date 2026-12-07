#pragma once

// 自动分类起的类别名 (颜色_形状[_序号], 见 detector/src/classify.cpp) -> 屏幕上的中文名和色块颜色。
// 任务程序拼 "正在干什么" 那句话时也用它, 两边说法一致。

#include <string>
#include <string_view>

#include "vision/hmi/canvas.hpp"

namespace vision::hmi {

/// "red_cube" -> "红方块", "green_bar_2" -> "绿长条 2"。认不出的原样返回; 空 = "不认识的"
std::string class_name(std::string_view label);
/// 类别名里的颜色对应的色块颜色 (认不出颜色返回灰色, known = false)
Color class_color(std::string_view label, bool* known = nullptr);
/// 拆开说 (槽位表一列颜色、一列形状): "black_cube" -> "黑" / "方块", "green_bar_2" -> "绿" / "长条 2"。
/// 认不出的: 颜色 "", 形状是 class_name() 的结果
std::string color_word(std::string_view label);
std::string shape_word(std::string_view label);

}  // namespace vision::hmi
