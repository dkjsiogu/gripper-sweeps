#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

namespace vision {

/// 内存分配器接口。相机缓冲区和帧缓冲区都从这里分配,
/// 这样换成 CUDA 统一内存 (gpu 模块提供) 后, 整条链路都不用拷贝。
class Allocator {
 public:
  virtual ~Allocator() = default;
  /// 分配 bytes 字节, 失败抛 std::bad_alloc
  virtual void* allocate(std::size_t bytes) = 0;
  virtual void deallocate(void* ptr) noexcept = 0;
  /// 分配出来的内存能否直接交给 CUDA 内核使用
  virtual bool gpu_accessible() const { return false; }
  virtual const char* name() const = 0;
};

/// 普通内存 (按 4096 字节对齐)
std::shared_ptr<Allocator> host_allocator();

/// 固定大小的缓冲池: 每帧都从池子里取, 用完自动放回, 运行时不再反复分配内存。
class BufferPool : public std::enable_shared_from_this<BufferPool> {
 public:
  /// preallocate: 先分配好几块
  static std::shared_ptr<BufferPool> create(std::shared_ptr<Allocator> allocator, std::size_t buffer_bytes,
                                            std::size_t preallocate = 0);
  ~BufferPool();

  BufferPool(const BufferPool&) = delete;
  BufferPool& operator=(const BufferPool&) = delete;

  /// 取一块缓冲区, 返回的 shared_ptr 释放时自动回到池子。池子空了就新分配一块。
  std::shared_ptr<void> acquire();

  std::size_t buffer_bytes() const { return buffer_bytes_; }
  std::size_t total_buffers() const;
  const Allocator& allocator() const { return *allocator_; }

 private:
  BufferPool(std::shared_ptr<Allocator> allocator, std::size_t buffer_bytes);
  void release(void* ptr) noexcept;

  std::shared_ptr<Allocator> allocator_;
  std::size_t buffer_bytes_;
  mutable std::mutex mutex_;
  std::vector<void*> free_;
  std::size_t total_ = 0;
};

}  // namespace vision
