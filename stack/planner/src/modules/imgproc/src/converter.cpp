#include "vision/imgproc/converter.hpp"

#include <stdexcept>

#include "converters.hpp"

#ifdef VISION_HAS_CUDA
#include "vision/gpu/cuda.hpp"
#endif

namespace vision {

std::string resolve_convert_device(const std::string& requested) {
  if (requested == "cpu") return "cpu";
#ifdef VISION_HAS_CUDA
  if (requested == "cuda") return "cuda";
  if (requested == "auto" || requested.empty()) return gpu::available() ? "cuda" : "cpu";
#else
  if (requested == "auto" || requested.empty()) return "cpu";
  if (requested == "cuda") throw std::runtime_error("这个版本编译时没有启用 CUDA, convert 不能用 cuda");
#endif
  throw std::runtime_error("convert 只能是 auto / cpu / cuda, 现在是 \"" + requested + "\"");
}

std::shared_ptr<Allocator> preferred_allocator(const std::string& device) {
#ifdef VISION_HAS_CUDA
  if (resolve_convert_device(device) == "cuda") return gpu::mapped_allocator();
#else
  (void)device;
#endif
  return host_allocator();
}

std::unique_ptr<IFrameConverter> create_converter(const std::string& device, std::shared_ptr<Allocator> allocator) {
  const std::string dev = resolve_convert_device(device);
  if (!allocator) allocator = preferred_allocator(dev);
#ifdef VISION_HAS_CUDA
  if (dev == "cuda") return detail::make_cuda_converter(std::move(allocator));
#endif
  return detail::make_cpu_converter(std::move(allocator));
}

}  // namespace vision
