#include "vision/core/memory.hpp"

#include <cstdlib>
#include <new>

namespace vision {
namespace {

class HostAllocator final : public Allocator {
 public:
  void* allocate(std::size_t bytes) override {
    constexpr std::size_t kAlign = 4096;
    void* p = std::aligned_alloc(kAlign, (bytes + kAlign - 1) / kAlign * kAlign);
    if (!p) throw std::bad_alloc();
    return p;
  }
  void deallocate(void* ptr) noexcept override { std::free(ptr); }
  const char* name() const override { return "host"; }
};

}  // namespace

std::shared_ptr<Allocator> host_allocator() {
  static const auto instance = std::make_shared<HostAllocator>();
  return instance;
}

BufferPool::BufferPool(std::shared_ptr<Allocator> allocator, std::size_t buffer_bytes)
    : allocator_(std::move(allocator)), buffer_bytes_(buffer_bytes) {}

std::shared_ptr<BufferPool> BufferPool::create(std::shared_ptr<Allocator> allocator, std::size_t buffer_bytes,
                                               std::size_t preallocate) {
  std::shared_ptr<BufferPool> pool(new BufferPool(allocator ? std::move(allocator) : host_allocator(), buffer_bytes));
  for (std::size_t i = 0; i < preallocate; ++i) {
    pool->free_.push_back(pool->allocator_->allocate(buffer_bytes));
    ++pool->total_;
  }
  return pool;
}

BufferPool::~BufferPool() {
  for (void* p : free_) allocator_->deallocate(p);
}

std::shared_ptr<void> BufferPool::acquire() {
  void* ptr = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!free_.empty()) {
      ptr = free_.back();
      free_.pop_back();
    }
  }
  if (!ptr) {
    ptr = allocator_->allocate(buffer_bytes_);
    std::lock_guard<std::mutex> lock(mutex_);
    ++total_;
  }
  // 删除器持有池子本身, 所以借出去的缓冲区都还回来之前, 池子不会被销毁
  auto self = shared_from_this();
  return std::shared_ptr<void>(ptr, [self](void* p) { self->release(p); });
}

void BufferPool::release(void* ptr) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  free_.push_back(ptr);
}

std::size_t BufferPool::total_buffers() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return total_;
}

}  // namespace vision
