// 深度对齐: 工厂 + CPU 实现

#include "vision/imgproc/depth_align.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "converters.hpp"
#include "depth_rays.hpp"
#include "vision/imgproc/converter.hpp"

namespace vision {
namespace detail {
namespace {

/// 彩色相机的投影: 三维点 (彩色相机坐标系) -> 像素
struct Projector {
  float fx, fy, cx, cy;
  float k1, k2, p1, p2, k3;

  template <bool Distort>
  void project(float X, float Y, float Z, float& u, float& v) const {
    float x = X / Z;
    float y = Y / Z;
    if constexpr (Distort) {
      const float r2 = x * x + y * y;
      const float radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
      const float xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
      const float yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
      x = xd;
      y = yd;
    }
    u = fx * x + cx;
    v = fy * y + cy;
  }
};

template <bool Distort>
void align_impl(const RawDepth& depth, const std::vector<cv::Vec3f>& rays, const Projector& proj, cv::Mat& out) {
  const int dw = depth.width;
  const int dh = depth.height;
  const int cw = out.cols;
  const int ch = out.rows;
  const float units = depth.units_m;
  const float to_mm = units * 1000.0f;
  const bool already_mm = std::fabs(to_mm - 1.0f) < 1e-6f;
  const float tx = depth.to_color.translation[0];
  const float ty = depth.to_color.translation[1];
  const float tz = depth.to_color.translation[2];

  for (int v = 0; v < dh; ++v) {
    const std::uint16_t* drow = depth.data + static_cast<std::size_t>(v) * dw;
    const cv::Vec3f* top = rays.data() + static_cast<std::size_t>(v) * (dw + 1);         // 这一行像素的上边角点
    const cv::Vec3f* bottom = rays.data() + static_cast<std::size_t>(v + 1) * (dw + 1);  // 下边角点
    for (int u = 0; u < dw; ++u) {
      const std::uint16_t raw = drow[u];
      if (raw == 0) continue;
      const float z = raw * units;

      // 左上角点和右下角点, 转到彩色相机坐标系后投影
      const cv::Vec3f& a = top[u];
      const cv::Vec3f& b = bottom[u + 1];
      const float az = z * a[2] + tz;
      const float bz = z * b[2] + tz;
      if (az <= 0 || bz <= 0) continue;
      float u0, v0, u1, v1;
      proj.project<Distort>(z * a[0] + tx, z * a[1] + ty, az, u0, v0);
      proj.project<Distort>(z * b[0] + tx, z * b[1] + ty, bz, u1, v1);

      // 深度像素投影后覆盖 [u0, u1) x [v0, v1), 中心落在里面的彩色像素都填上 (半开区间: 相邻像素不重叠)
      if (u0 > u1) std::swap(u0, u1);
      if (v0 > v1) std::swap(v0, v1);
      int x0 = static_cast<int>(std::ceil(u0));
      int y0 = static_cast<int>(std::ceil(v0));
      int x1 = static_cast<int>(std::ceil(u1)) - 1;
      int y1 = static_cast<int>(std::ceil(v1)) - 1;
      if (x1 < x0 || y1 < y0) continue;  // 比一个彩色像素还小且没盖住任何像素中心
      if (x1 < 0 || y1 < 0 || x0 >= cw || y0 >= ch) continue;
      if (x1 - x0 > kAlignMaxSpan || y1 - y0 > kAlignMaxSpan) continue;
      x0 = std::max(x0, 0);
      y0 = std::max(y0, 0);
      x1 = std::min(x1, cw - 1);
      y1 = std::min(y1, ch - 1);

      const std::uint16_t mm =
          already_mm ? raw : static_cast<std::uint16_t>(std::min(65535.0f, std::round(raw * to_mm)));
      if (mm == 0) continue;
      for (int y = y0; y <= y1; ++y) {
        std::uint16_t* orow = out.ptr<std::uint16_t>(y);
        for (int x = x0; x <= x1; ++x) {
          std::uint16_t& o = orow[x];
          if (o == 0 || mm < o) o = mm;  // 取最近的点
        }
      }
    }
  }
}

class CpuDepthAligner final : public IDepthAligner {
 public:
  explicit CpuDepthAligner(std::shared_ptr<Allocator> allocator) : allocator_(std::move(allocator)) {}

  void align(const RawDepth& depth, const Intrinsics& color, Frame& frame) override {
    check_align_inputs(depth, color);
    if (rays_.empty() || !same(rays_intrinsics_, depth.intrinsics) || !same(rays_extrinsics_, depth.to_color)) {
      rays_ = build_depth_rays(depth);
      rays_intrinsics_ = depth.intrinsics;
      rays_extrinsics_ = depth.to_color;
    }

    ensure_pool(pool_, allocator_, static_cast<std::size_t>(color.width) * color.height * 2);
    auto storage = pool_->acquire();
    cv::Mat out(color.height, color.width, CV_16UC1, storage.get());
    std::memset(out.data, 0, out.total() * out.elemSize());

    const Projector proj{static_cast<float>(color.fx),      static_cast<float>(color.fy),
                         static_cast<float>(color.cx),      static_cast<float>(color.cy),
                         static_cast<float>(color.dist[0]), static_cast<float>(color.dist[1]),
                         static_cast<float>(color.dist[2]), static_cast<float>(color.dist[3]),
                         static_cast<float>(color.dist[4])};
    if (color.has_distortion()) {
      align_impl<true>(depth, rays_, proj, out);
    } else {
      align_impl<false>(depth, rays_, proj, out);
    }

    frame.depth = out;
    frame.depth_storage = std::move(storage);
  }

  const char* device() const override { return "cpu"; }

 private:
  std::shared_ptr<Allocator> allocator_;
  std::shared_ptr<BufferPool> pool_;
  std::vector<cv::Vec3f> rays_;
  Intrinsics rays_intrinsics_;
  Extrinsics rays_extrinsics_;
};

}  // namespace

std::unique_ptr<IDepthAligner> make_cpu_depth_aligner(std::shared_ptr<Allocator> allocator) {
  return std::make_unique<CpuDepthAligner>(allocator ? std::move(allocator) : host_allocator());
}

}  // namespace detail

std::unique_ptr<IDepthAligner> create_depth_aligner(const std::string& device, std::shared_ptr<Allocator> allocator) {
  const std::string dev = resolve_convert_device(device);
  if (!allocator) allocator = preferred_allocator(dev);
#ifdef VISION_HAS_CUDA
  if (dev == "cuda") return detail::make_cuda_depth_aligner(std::move(allocator));
#endif
  return detail::make_cpu_depth_aligner(std::move(allocator));
}

}  // namespace vision
