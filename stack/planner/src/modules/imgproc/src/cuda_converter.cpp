// CUDA 转换: Bayer -> BGR 用 NPP 去马赛克; YUYV/UYVY -> BGR 用自己的内核 (cuda_kernels.cu)。
//
// Jetson 上 CPU 和 GPU 共用内存: 相机接收缓冲区和输出缓冲区都是 CUDA 统一内存,
// GPU 直接读相机数据、直接写输出, CPU 拿到的 cv::Mat 也是同一块内存 —— 全程没有 memcpy。
// 相机数据在普通内存里时 (例如 librealsense 自己分配的帧), 先用 CPU 拷一次到统一内存。

#include <cstring>
#include <stdexcept>
#include <string>

#include <nppcore.h>
#include <nppi_color_conversion.h>
#include <nppi_data_exchange_and_initialization.h>

#include "converters.hpp"
#include "cuda_kernels.hpp"
#include "staging.hpp"
#include "vision/core/logger.hpp"
#include "vision/core/pixel_format.hpp"
#include "vision/gpu/cuda.hpp"

namespace vision::detail {
namespace {

void check_npp(NppStatus status, const char* what) {
  if (status < 0) throw std::runtime_error(std::string(what) + " 失败, NPP 错误码 " + std::to_string(status));
  if (status > 0) log::debug(what, " 警告码 ", static_cast<int>(status));
}

/// NPP 输出的是 RGB 顺序。把 Bayer 排列里的 R 和 B 对调后告诉 NPP,
/// 它输出的就直接是 BGR (插值对 R/B 是对称的, 结果完全一样), 省掉一次通道交换。
NppiBayerGridPosition bgr_grid(std::uint32_t code) {
  switch (code) {
    case pfnc::BayerRG8: return NPPI_BAYER_BGGR;
    case pfnc::BayerBG8: return NPPI_BAYER_RGGB;
    case pfnc::BayerGR8: return NPPI_BAYER_GBRG;
    case pfnc::BayerGB8: return NPPI_BAYER_GRBG;
    default: throw std::logic_error("不是 Bayer 格式");
  }
}

class CudaConverter final : public IFrameConverter {
 public:
  explicit CudaConverter(std::shared_ptr<Allocator> allocator)
      : allocator_(allocator && allocator->gpu_accessible() ? std::move(allocator) : gpu::mapped_allocator()),
        cpu_fallback_(make_cpu_converter(allocator_)) {
    int dev = 0;
    gpu::check(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    gpu::check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    ctx_.hStream = stream_.get();
    ctx_.nCudaDeviceId = dev;
    ctx_.nMultiProcessorCount = prop.multiProcessorCount;
    ctx_.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    ctx_.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
    ctx_.nSharedMemPerBlock = prop.sharedMemPerBlock;
    ctx_.nCudaDevAttrComputeCapabilityMajor = prop.major;
    ctx_.nCudaDevAttrComputeCapabilityMinor = prop.minor;
    gpu::check(cudaStreamGetFlags(stream_.get(), &ctx_.nStreamFlags), "cudaStreamGetFlags");
    log::info("GPU: ", gpu::device_summary());
  }

  void convert(const RawImage& raw, Frame& frame) override {
    const std::uint32_t pf = raw.pixel_format;
    const bool bayer = pfnc::is_bayer8(pf);
    const bool yuv = pf == pfnc::YUV422_8 || pf == pfnc::YUV422_8_UYVY;
    const bool swap = pf == pfnc::RGB8;
    const bool copy = pf == pfnc::Mono8 || pf == pfnc::BGR8;
    if (!bayer && !yuv && !swap && !copy) {
      cpu_fallback_->convert(raw, frame);  // 其他格式交给 CPU
      return;
    }
    if (raw.empty() || raw.width <= 0 || raw.height <= 0) throw std::runtime_error("图像数据为空");
    if (yuv && raw.width % 2 != 0) throw std::runtime_error("YUV422 图像的宽度必须是偶数");

    const int w = raw.width;
    const int h = raw.height;
    const int in_bytes_per_pixel = (bayer || pf == pfnc::Mono8) ? 1 : (yuv ? 2 : 3);
    const int out_channels = pf == pfnc::Mono8 ? 1 : 3;
    const std::size_t in_bytes = static_cast<std::size_t>(w) * h * in_bytes_per_pixel;
    const std::size_t out_bytes = static_cast<std::size_t>(w) * h * out_channels;
    if (raw.size < in_bytes) {
      throw std::runtime_error("图像数据不完整: 收到 " + std::to_string(raw.size) + " 字节, 应为 " +
                               std::to_string(in_bytes));
    }

    ensure_pool(pool_, allocator_, out_bytes);
    auto storage = pool_->acquire();
    auto* dst = static_cast<Npp8u*>(storage.get());

    // 相机缓冲区是统一内存时 GPU 直接读; 普通内存先拷进统一内存
    const auto* src = static_cast<const Npp8u*>(staging_.prepare(raw.data, in_bytes, raw.gpu_accessible));

    const NppiSize size{w, h};
    const std::uint8_t* lut_ptr = has_lut_ ? static_cast<const std::uint8_t*>(lut_mem_.get()) : nullptr;
    if (yuv) {
      launch_yuyv_to_bgr(src, dst, w, h, pf == pfnc::YUV422_8_UYVY, lut_ptr, stream_.get());
    } else if (bayer) {
      const NppiRect roi{0, 0, w, h};
      check_npp(nppiCFAToRGB_8u_C1C3R_Ctx(src, w, size, roi, dst, w * 3, bgr_grid(pf), NPPI_INTER_UNDEFINED, ctx_),
                "nppiCFAToRGB");
      if (lut_ptr) launch_apply_lut_bgr(dst, w * h, lut_ptr, stream_.get());
    } else if (swap) {
      const int order[3] = {2, 1, 0};
      check_npp(nppiSwapChannels_8u_C3R_Ctx(src, w * 3, dst, w * 3, size, order, ctx_), "nppiSwapChannels");
      if (lut_ptr) launch_apply_lut_bgr(dst, w * h, lut_ptr, stream_.get());
    } else {
      gpu::check(cudaMemcpyAsync(dst, src, out_bytes, cudaMemcpyDefault, stream_.get()), "cudaMemcpyAsync");
      if (lut_ptr && out_channels == 3) launch_apply_lut_bgr(dst, w * h, lut_ptr, stream_.get());
    }
    stream_.synchronize();

    frame.image = cv::Mat(h, w, out_channels == 1 ? CV_8UC1 : CV_8UC3, dst);
    frame.storage = std::move(storage);
    frame.gpu_accessible = true;
    copy_metadata(raw, frame);
  }

  void set_color_gains(const ColorGains& gains) override {
    color_gains_ = gains;
    cpu_fallback_->set_color_gains(gains);
    if (gains.identity() || gains.lut().empty()) {
      has_lut_ = false;
      return;
    }
    if (!lut_mem_) {
      auto alloc = gpu::mapped_allocator();
      void* p = alloc->allocate(768);
      lut_mem_ = std::shared_ptr<void>(p, [alloc](void* ptr) { alloc->deallocate(ptr); });
    }
    std::memcpy(lut_mem_.get(), gains.lut().data, 768);
    has_lut_ = true;
  }

  bool handles_color_gains() const override { return true; }

  const char* device() const override { return "cuda"; }

 private:
  std::shared_ptr<Allocator> allocator_;
  std::unique_ptr<IFrameConverter> cpu_fallback_;
  std::shared_ptr<BufferPool> pool_;
  gpu::Stream stream_;
  NppStreamContext ctx_{};
  Staging staging_;
  ColorGains color_gains_;
  std::shared_ptr<void> lut_mem_;
  bool has_lut_ = false;
};

}  // namespace

std::unique_ptr<IFrameConverter> make_cuda_converter(std::shared_ptr<Allocator> allocator) {
  return std::make_unique<CudaConverter>(std::move(allocator));
}

}  // namespace vision::detail
