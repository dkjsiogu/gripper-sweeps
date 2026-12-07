#pragma once

#include <memory>
#include <string>

#include "vision/core/frame.hpp"
#include "vision/core/memory.hpp"

namespace vision {

/// 把深度图对齐到彩色图。
///
/// 每个深度像素先还原成三维点, 换到彩色相机坐标系, 再投影到彩色图上。输出和彩色图一样大 (单位毫米),
/// 同一个像素位置就是同一个点, 所以彩色图上的检测框/掩码可以直接拿来取深度。
///
/// 每个深度像素按它左上、右下两个角点投影, 填满中心落在这个范围里的彩色像素 (彩色比深度分辨率高时
/// 不会有空洞); 多个点落到同一个像素时取最近的 (前景挡住背景)。和 librealsense 的 rs2::align 是
/// 同一个思路, 但用半开区间取整, 相邻深度像素正好拼满、不会多涂一行一列。
///
/// 两种实现结果一致:
///   cpu  - 单线程, 848x480 -> 1280x720 每帧约 6 ms
///   cuda - GPU, 每个深度像素一个线程, 读写的都是统一内存
class IDepthAligner {
 public:
  IDepthAligner() = default;
  IDepthAligner(const IDepthAligner&) = delete;
  IDepthAligner& operator=(const IDepthAligner&) = delete;
  virtual ~IDepthAligner() = default;

  /// 结果写到 frame.depth (CV_16UC1, 毫米) 和 frame.depth_storage。color 是彩色图的内参, 必须有效。
  virtual void align(const RawDepth& depth, const Intrinsics& color, Frame& frame) = 0;

  /// "cpu" 或 "cuda"
  virtual const char* device() const = 0;
};

/// device: "cpu" / "cuda" / "auto" (同 resolve_convert_device); allocator 决定输出放在哪种内存, 空 = 该设备最合适的
std::unique_ptr<IDepthAligner> create_depth_aligner(const std::string& device,
                                                    std::shared_ptr<Allocator> allocator = nullptr);

}  // namespace vision
