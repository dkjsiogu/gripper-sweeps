#pragma once

// imgproc 模块内部: 各个转换器的入口和公用小工具

#include <memory>

#include "vision/core/memory.hpp"
#include "vision/imgproc/converter.hpp"
#include "vision/imgproc/depth_align.hpp"

namespace vision::detail {

std::unique_ptr<IFrameConverter> make_cpu_converter(std::shared_ptr<Allocator> allocator);

std::unique_ptr<IDepthAligner> make_cpu_depth_aligner(std::shared_ptr<Allocator> allocator);

#ifdef VISION_HAS_CUDA
std::unique_ptr<IFrameConverter> make_cuda_converter(std::shared_ptr<Allocator> allocator);
std::unique_ptr<IDepthAligner> make_cuda_depth_aligner(std::shared_ptr<Allocator> allocator);
#endif

/// 把 raw 的帧号/时间戳/内参抄到 frame, 并记下转换完成时间
inline void copy_metadata(const RawImage& raw, Frame& frame) {
  frame.intrinsics = raw.intrinsics;
  frame.frame_id = raw.frame_id;
  frame.device_timestamp_ns = raw.device_timestamp_ns;
  frame.host_timestamp = raw.host_timestamp;
  frame.capture_timestamp = raw.capture_timestamp;
  frame.ready_timestamp = Clock::now();
}

/// 缓冲区大小变了 (例如改了分辨率) 就换一个新池子
inline void ensure_pool(std::shared_ptr<BufferPool>& pool, const std::shared_ptr<Allocator>& allocator,
                        std::size_t bytes) {
  if (!pool || pool->buffer_bytes() != bytes) pool = BufferPool::create(allocator, bytes, 4);
}

}  // namespace vision::detail
