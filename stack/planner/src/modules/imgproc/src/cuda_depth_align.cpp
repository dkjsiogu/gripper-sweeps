// 深度对齐的 CUDA 实现: 每个深度像素一个 GPU 线程, 结果直接写进统一内存 (CPU 当 cv::Mat 用, 不用拷回来)。
// 算法和 CPU 版完全一样, 见 depth_align.hpp; 内核在 cuda_kernels.cu。

#include <cmath>
#include <vector>

#include "converters.hpp"
#include "cuda_kernels.hpp"
#include "depth_rays.hpp"
#include "staging.hpp"
#include "vision/imgproc/depth_align.hpp"

namespace vision::detail {
namespace {

class CudaDepthAligner final : public IDepthAligner {
 public:
  explicit CudaDepthAligner(std::shared_ptr<Allocator> allocator)
      : allocator_(allocator && allocator->gpu_accessible() ? std::move(allocator) : gpu::mapped_allocator()) {}

  ~CudaDepthAligner() override {
    if (rays_) cudaFree(rays_);
    if (zbuf_) cudaFree(zbuf_);
  }

  void align(const RawDepth& depth, const Intrinsics& color, Frame& frame) override {
    check_align_inputs(depth, color);

    // 射线表只在相机参数变化时重算并上传到显存
    if (!rays_ || !same(rays_intrinsics_, depth.intrinsics) || !same(rays_extrinsics_, depth.to_color)) {
      const std::vector<cv::Vec3f> rays = build_depth_rays(depth);
      if (rays_) cudaFree(rays_);
      rays_ = nullptr;
      gpu::check(cudaMalloc(reinterpret_cast<void**>(&rays_), rays.size() * sizeof(cv::Vec3f)), "cudaMalloc");
      gpu::check(cudaMemcpy(rays_, rays.data(), rays.size() * sizeof(cv::Vec3f), cudaMemcpyHostToDevice),
                 "cudaMemcpy");
      rays_intrinsics_ = depth.intrinsics;
      rays_extrinsics_ = depth.to_color;
    }

    // z-buffer 只有 GPU 用, 放显存
    const std::size_t n = static_cast<std::size_t>(color.width) * color.height;
    if (zbuf_count_ < n) {
      if (zbuf_) cudaFree(zbuf_);
      zbuf_ = nullptr;
      gpu::check(cudaMalloc(reinterpret_cast<void**>(&zbuf_), n * sizeof(std::uint32_t)), "cudaMalloc");
      zbuf_count_ = n;
    }

    const std::size_t in_bytes = static_cast<std::size_t>(depth.width) * depth.height * sizeof(std::uint16_t);
    const auto* src = static_cast<const std::uint16_t*>(staging_.prepare(depth.data, in_bytes, depth.gpu_accessible));

    ensure_pool(pool_, allocator_, n * sizeof(std::uint16_t));
    auto storage = pool_->acquire();
    auto* out = static_cast<std::uint16_t*>(storage.get());

    const float to_mm = depth.units_m * 1000.0f;
    const AlignParams p{depth.width,
                        depth.height,
                        color.width,
                        color.height,
                        static_cast<float>(color.fx),
                        static_cast<float>(color.fy),
                        static_cast<float>(color.cx),
                        static_cast<float>(color.cy),
                        static_cast<float>(color.dist[0]),
                        static_cast<float>(color.dist[1]),
                        static_cast<float>(color.dist[2]),
                        static_cast<float>(color.dist[3]),
                        static_cast<float>(color.dist[4]),
                        color.has_distortion() ? 1 : 0,
                        depth.to_color.translation[0],
                        depth.to_color.translation[1],
                        depth.to_color.translation[2],
                        depth.units_m,
                        to_mm,
                        std::fabs(to_mm - 1.0f) < 1e-6f ? 1 : 0,
                        kAlignMaxSpan};

    const cudaStream_t s = stream_.get();
    gpu::check(cudaMemsetAsync(zbuf_, 0xFF, n * sizeof(std::uint32_t), s), "cudaMemsetAsync");
    launch_align_depth(src, rays_, zbuf_, p, s);
    launch_finalize_depth(zbuf_, out, static_cast<int>(n), s);
    stream_.synchronize();

    frame.depth = cv::Mat(color.height, color.width, CV_16UC1, out);
    frame.depth_storage = std::move(storage);
  }

  const char* device() const override { return "cuda"; }

 private:
  std::shared_ptr<Allocator> allocator_;
  gpu::Stream stream_;
  Staging staging_;
  std::shared_ptr<BufferPool> pool_;
  float* rays_ = nullptr;
  Intrinsics rays_intrinsics_;
  Extrinsics rays_extrinsics_;
  std::uint32_t* zbuf_ = nullptr;
  std::size_t zbuf_count_ = 0;
};

}  // namespace

std::unique_ptr<IDepthAligner> make_cuda_depth_aligner(std::shared_ptr<Allocator> allocator) {
  return std::make_unique<CudaDepthAligner>(std::move(allocator));
}

}  // namespace vision::detail
