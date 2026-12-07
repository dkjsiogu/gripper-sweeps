#pragma once

// 各个相机后端的入口 (模块内部使用)。
// 新增一个后端 = 新建 src/xxx_camera.cpp 实现下面这两个函数 + 在 camera.cpp 的工厂里加一个分支。

#include <memory>
#include <vector>

#include "vision/camera/camera.hpp"

namespace vision::detail {

#ifdef VISION_HAS_ARAVIS
std::unique_ptr<ICamera> make_aravis_camera(const CameraConfig& config, std::shared_ptr<Allocator> allocator);
std::vector<CameraInfo> list_aravis_cameras();
#endif

#ifdef VISION_HAS_REALSENSE
/// RealSense 的帧缓冲区由 librealsense 自己管理, 所以不需要分配器
std::unique_ptr<ICamera> make_realsense_camera(const CameraConfig& config);
std::vector<CameraInfo> list_realsense_cameras();
#endif

}  // namespace vision::detail
