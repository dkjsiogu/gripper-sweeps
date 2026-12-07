#include "vision/gpu/cuda.hpp"

#include <new>
#include <sstream>
#include <stdexcept>

#include "vision/core/logger.hpp"

namespace vision::gpu {

void check(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return;
  throw std::runtime_error(std::string(what) + " 失败: " + cudaGetErrorName(status) + " (" +
                           cudaGetErrorString(status) + ")");
}

bool available() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    cudaGetLastError();  // 清掉错误状态
    return false;
  }
  return count > 0;
}

std::string device_summary() {
  int dev = 0;
  check(cudaGetDevice(&dev), "cudaGetDevice");
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
  std::ostringstream os;
  os << prop.name << " (sm_" << prop.major << prop.minor << ", " << prop.multiProcessorCount << " SM, "
     << static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024 * 1024) << " GB"
     << (prop.integrated ? ", 统一内存" : "") << ")";
  return os.str();
}

namespace {

class MappedAllocator final : public Allocator {
 public:
  void* allocate(std::size_t bytes) override {
    void* p = nullptr;
    const cudaError_t st = cudaHostAlloc(&p, bytes, cudaHostAllocMapped);
    if (st != cudaSuccess) {
      log::error("cudaHostAlloc(", bytes, ") 失败: ", cudaGetErrorString(st));
      throw std::bad_alloc();
    }
    return p;
  }
  void deallocate(void* ptr) noexcept override { cudaFreeHost(ptr); }
  bool gpu_accessible() const override { return true; }
  const char* name() const override { return "cuda-mapped"; }
};

}  // namespace

std::shared_ptr<Allocator> mapped_allocator() {
  static const auto instance = std::make_shared<MappedAllocator>();
  return instance;
}

Stream::Stream() { check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate"); }

Stream::~Stream() {
  if (stream_) cudaStreamDestroy(stream_);
}

void Stream::synchronize() const { check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize"); }

}  // namespace vision::gpu
