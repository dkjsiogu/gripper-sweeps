#pragma once

#include <memory>
#include <string>

#include <cuda_runtime_api.h>

#include "vision/core/memory.hpp"

namespace vision::gpu {

/// CUDA 调用出错时抛 std::runtime_error
void check(cudaError_t status, const char* what);

/// 有没有可用的 CUDA 设备
bool available();

/// 例如 "Orin (sm_87, 8 SM, 7.4 GB, 统一内存)"
std::string device_summary();

/// CUDA 统一内存分配器 (cudaHostAlloc + Mapped)。
/// Jetson 上 CPU 和 GPU 共用同一块内存: 这里分配的内存 CPU 能读写, CUDA 内核也能直接用同一个指针访问,
/// 不需要 cudaMemcpy。Orin 支持 I/O 一致性, 这块内存在 CPU 侧也是带缓存的, 读写速度不打折扣。
std::shared_ptr<Allocator> mapped_allocator();

/// RAII 的 CUDA stream
class Stream {
 public:
  Stream();
  ~Stream();
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  cudaStream_t get() const { return stream_; }
  void synchronize() const;

 private:
  cudaStream_t stream_ = nullptr;
};

}  // namespace vision::gpu
