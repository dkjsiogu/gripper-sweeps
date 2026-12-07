#pragma once

#include <string>

#include "vision/hmi/canvas.hpp"

namespace vision::hmi {

/// 把画布存成 PNG (RGB, 不压缩: 不依赖 zlib, 1024x600 大约 1.8 MB)。截图、测试用。写不了抛 std::runtime_error
void write_png(const std::string& path, const Canvas& canvas);

}  // namespace vision::hmi
