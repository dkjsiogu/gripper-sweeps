#pragma once

// 一帧存成文件 / 从文件读回来: 离线调识别算法 (同一帧反复跑)、写测试。
//
//   x.png          彩色图 (文件名就是传进来的 path, 扩展名决定格式)
//   x_depth.png    对齐的深度图, 16 位, 单位毫米 (没有深度时不写)
//   x.yml          内参

#include <filesystem>

#include "vision/core/frame.hpp"

namespace vision {

/// 保存 frame。失败抛 std::runtime_error
void save_frame(const Frame& frame, const std::filesystem::path& path);

/// 读回 save_frame() 存的一帧 (深度图、内参文件不存在时就没有)。彩色图读不了抛 std::runtime_error
Frame load_frame(const std::filesystem::path& path);

/// x.png -> x_depth.png
std::filesystem::path depth_path(const std::filesystem::path& path);

}  // namespace vision
