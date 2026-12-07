#pragma once

#include <cstddef>
#include <cstring>
#include <memory>

#include "vision/core/memory.hpp"
#include "vision/gpu/cuda.hpp"

namespace vision::detail {

/// GPU 读不到普通内存 (Orin 不支持 GPU 直接访问可分页内存), 比如 librealsense 分配的帧。
/// 这时先用 CPU 拷进统一内存再交给 GPU: 统一内存在 CPU 侧带缓存, memcpy 能跑满内存带宽,
/// 比 cudaMemcpy 从可分页内存拷 (驱动内部还要再中转一次) 更快。
/// 调用方要在下一次 prepare() 之前等 GPU 用完这块内存 (同步 stream)。
class Staging {
 public:
  Staging() : allocator_(gpu::mapped_allocator()) {}
  ~Staging() {
    if (ptr_) allocator_->deallocate(ptr_);
  }
  Staging(const Staging&) = delete;
  Staging& operator=(const Staging&) = delete;

  /// 返回 GPU 能直接读的地址: src 本来就能读就原样返回, 否则拷一份
  const void* prepare(const void* src, std::size_t bytes, bool gpu_accessible) {
    if (gpu_accessible) return src;
    if (bytes > capacity_) {
      if (ptr_) allocator_->deallocate(ptr_);
      ptr_ = nullptr;
      ptr_ = allocator_->allocate(bytes);
      capacity_ = bytes;
    }
    std::memcpy(ptr_, src, bytes);
    return ptr_;
  }

 private:
  std::shared_ptr<Allocator> allocator_;
  void* ptr_ = nullptr;
  std::size_t capacity_ = 0;
};

}  // namespace vision::detail
