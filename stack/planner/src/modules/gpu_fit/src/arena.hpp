#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace vision::gpu_fit {

/// Persistent zero-copy (cudaHostAllocMapped) arena + non-blocking CUDA stream.
/// On Jetson Orin unified memory, CPU writes directly and GPU reads with zero cudaMemcpy.
class MappedArena {
 public:
  ~MappedArena() {
    if (ptr_) cudaFreeHost(ptr_);
    if (stream_) cudaStreamDestroy(stream_);
  }

  bool ensure_stream() {
    if (stream_) return true;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      cudaGetLastError();
      return false;
    }
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
      stream_ = nullptr;
      return false;
    }
    return true;
  }

  void reset() { offset_ = 0; }

  bool reserve(std::size_t bytes) {
    if (bytes <= capacity_) return true;
    std::size_t next = capacity_ ? capacity_ : (4u << 20);
    while (next < bytes) next = (next < (64u << 20)) ? (next * 2) : (next + (32u << 20));
    void* p = nullptr;
    if (cudaHostAlloc(&p, next, cudaHostAllocMapped) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    if (ptr_) cudaFreeHost(ptr_);
    ptr_ = static_cast<std::uint8_t*>(p);
    capacity_ = next;
    offset_ = 0;
    return true;
  }

  template <typename T>
  T* alloc(std::size_t count) {
    const std::size_t align = alignof(T) < 16 ? 16 : alignof(T);
    const std::size_t cur = (offset_ + align - 1) & ~(align - 1);
    const std::size_t bytes = count * sizeof(T);
    if (cur + bytes > capacity_) return nullptr;
    offset_ = cur + bytes;
    return reinterpret_cast<T*>(ptr_ + cur);
  }

  template <typename T>
  T* copy_in(const T* src, std::size_t count) {
    if (!src || count == 0) return nullptr;
    T* dst = alloc<T>(count);
    if (dst) std::memcpy(dst, src, count * sizeof(T));
    return dst;
  }

  cudaStream_t stream() const { return stream_; }

  static std::size_t aligned_add(std::size_t total, std::size_t bytes, std::size_t align = 16) {
    const std::size_t cur = (total + align - 1) & ~(align - 1);
    return cur + bytes;
  }

 private:
  std::uint8_t* ptr_ = nullptr;
  std::size_t capacity_ = 0;
  std::size_t offset_ = 0;
  cudaStream_t stream_ = nullptr;
};

inline std::mutex& global_arena_mutex() {
  static std::mutex m;
  return m;
}

inline MappedArena& global_arena() {
  static MappedArena a;
  return a;
}

}  // namespace vision::gpu_fit
