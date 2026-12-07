// imgproc 的 CUDA 内核。编译时由 clang 编成 Orin (sm_87) 的机器码打包进程序, 见 cmake/cuda.cmake。

#include "cuda_kernels.hpp"

#include <cstddef>

#include "vision/gpu/cuda.hpp"

namespace vision::detail {
namespace kernels {

unsigned blocks_for(std::size_t n, unsigned block) { return static_cast<unsigned>((n + block - 1) / block); }

// ---------------------------------------------------------------------------------------------
// YUYV / UYVY -> BGR8。每个线程处理一对像素 (4 字节 = 2 个像素共用一组 U V)。
// 公式和 OpenCV cvtColor(COLOR_YUV2BGR_YUYV) 完全相同 (BT.601 有限范围, 20 位定点), 结果逐位一致。
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ std::uint8_t sat8(int v) { return static_cast<std::uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

__global__ void yuyv_to_bgr(const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst, int width,
                            int height, bool uyvy, const std::uint8_t* __restrict__ lut) {
  __shared__ std::uint8_t s_lut[768];
  if (lut) {
    const int lid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthr = blockDim.x * blockDim.y;
    for (int i = lid; i < 768; i += nthr) s_lut[i] = lut[i];
  }
  __syncthreads();

  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (pair >= width / 2 || y >= height) return;

  const std::uint32_t q =
      *reinterpret_cast<const std::uint32_t*>(src + static_cast<std::size_t>(y) * width * 2 + pair * 4);
  int y0, y1, u, v;
  if (uyvy) {
    u = q & 0xff;
    y0 = (q >> 8) & 0xff;
    v = (q >> 16) & 0xff;
    y1 = q >> 24;
  } else {
    y0 = q & 0xff;
    u = (q >> 8) & 0xff;
    y1 = (q >> 16) & 0xff;
    v = q >> 24;
  }
  constexpr int CY = 1220542, CUB = 2116026, CUG = -409993, CVG = -852492, CVR = 1673527, SHIFT = 20;
  u -= 128;
  v -= 128;
  const int ruv = (1 << (SHIFT - 1)) + CVR * v;
  const int guv = (1 << (SHIFT - 1)) + CVG * v + CUG * u;
  const int buv = (1 << (SHIFT - 1)) + CUB * u;
  const int ya = max(0, y0 - 16) * CY;
  const int yb = max(0, y1 - 16) * CY;

  std::uint8_t b0 = sat8((ya + buv) >> SHIFT);
  std::uint8_t g0 = sat8((ya + guv) >> SHIFT);
  std::uint8_t r0 = sat8((ya + ruv) >> SHIFT);
  std::uint8_t b1 = sat8((yb + buv) >> SHIFT);
  std::uint8_t g1 = sat8((yb + guv) >> SHIFT);
  std::uint8_t r1 = sat8((yb + ruv) >> SHIFT);
  if (lut) {
    b0 = s_lut[3 * static_cast<int>(b0) + 0];
    g0 = s_lut[3 * static_cast<int>(g0) + 1];
    r0 = s_lut[3 * static_cast<int>(r0) + 2];
    b1 = s_lut[3 * static_cast<int>(b1) + 0];
    g1 = s_lut[3 * static_cast<int>(g1) + 1];
    r1 = s_lut[3 * static_cast<int>(r1) + 2];
  }

  std::uint8_t* o = dst + (static_cast<std::size_t>(y) * width + pair * 2) * 3;
  o[0] = b0;
  o[1] = g0;
  o[2] = r0;
  o[3] = b1;
  o[4] = g1;
  o[5] = r1;
}

__global__ void apply_lut_bgr(std::uint8_t* __restrict__ bgr, int n_pixels, const std::uint8_t* __restrict__ lut) {
  __shared__ std::uint8_t s_lut[768];
  for (int i = threadIdx.x; i < 768; i += blockDim.x) s_lut[i] = lut[i];
  __syncthreads();

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pixels) return;
  std::uint8_t* p = bgr + static_cast<std::size_t>(i) * 3;
  p[0] = s_lut[3 * static_cast<int>(p[0]) + 0];
  p[1] = s_lut[3 * static_cast<int>(p[1]) + 1];
  p[2] = s_lut[3 * static_cast<int>(p[2]) + 2];
}

// ---------------------------------------------------------------------------------------------
// 深度对齐 (和 CPU 版 depth_align.cpp 的算法、浮点运算顺序都一样)。每个深度像素一个线程:
// 左上、右下角点投影到彩色图, 覆盖到的彩色像素用 atomicMin 写入 z-buffer (近的点挡住远的点)。
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void project(const AlignParams& p, float X, float Y, float Z, float& u, float& v) {
  float x = X / Z;
  float y = Y / Z;
  if (p.distort) {
    const float r2 = x * x + y * y;
    const float radial = 1 + r2 * (p.k1 + r2 * (p.k2 + r2 * p.k3));
    const float xd = x * radial + 2 * p.p1 * x * y + p.p2 * (r2 + 2 * x * x);
    const float yd = y * radial + p.p1 * (r2 + 2 * y * y) + 2 * p.p2 * x * y;
    x = xd;
    y = yd;
  }
  u = p.fx * x + p.cx;
  v = p.fy * y + p.cy;
}

__global__ void align_depth(const std::uint16_t* __restrict__ depth, const float* __restrict__ rays,
                            std::uint32_t* __restrict__ zbuf, AlignParams p) {
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= p.dw || v >= p.dh) return;
  const std::uint16_t raw = depth[static_cast<std::size_t>(v) * p.dw + u];
  if (raw == 0) return;
  const float z = raw * p.units;

  const float* a = rays + 3 * (static_cast<std::size_t>(v) * (p.dw + 1) + u);
  const float* b = rays + 3 * (static_cast<std::size_t>(v + 1) * (p.dw + 1) + u + 1);
  const float az = z * a[2] + p.tz;
  const float bz = z * b[2] + p.tz;
  if (az <= 0 || bz <= 0) return;
  float u0, v0, u1, v1;
  project(p, z * a[0] + p.tx, z * a[1] + p.ty, az, u0, v0);
  project(p, z * b[0] + p.tx, z * b[1] + p.ty, bz, u1, v1);

  if (u0 > u1) {
    const float t = u0;
    u0 = u1;
    u1 = t;
  }
  if (v0 > v1) {
    const float t = v0;
    v0 = v1;
    v1 = t;
  }
  int x0 = static_cast<int>(ceilf(u0));
  int y0 = static_cast<int>(ceilf(v0));
  int x1 = static_cast<int>(ceilf(u1)) - 1;
  int y1 = static_cast<int>(ceilf(v1)) - 1;
  if (x1 < x0 || y1 < y0) return;
  if (x1 < 0 || y1 < 0 || x0 >= p.cw || y0 >= p.ch) return;
  if (x1 - x0 > p.max_span || y1 - y0 > p.max_span) return;
  x0 = max(x0, 0);
  y0 = max(y0, 0);
  x1 = min(x1, p.cw - 1);
  y1 = min(y1, p.ch - 1);

  const std::uint32_t mm =
      p.already_mm ? raw : static_cast<std::uint32_t>(fminf(65535.0f, roundf(raw * p.to_mm)));
  if (mm == 0) return;
  for (int y = y0; y <= y1; ++y) {
    std::uint32_t* row = zbuf + static_cast<std::size_t>(y) * p.cw;
    for (int x = x0; x <= x1; ++x) atomicMin(row + x, mm);
  }
}

// z-buffer (0xFFFFFFFF = 没有点) -> 16 位深度图 (0 = 没有深度)。每个线程处理 2 个像素。
__global__ void finalize_depth(const std::uint32_t* __restrict__ zbuf, std::uint16_t* __restrict__ out, int n) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (i + 1 < n) {
    const std::uint64_t z2 = *reinterpret_cast<const std::uint64_t*>(zbuf + i);
    const std::uint32_t zlo = static_cast<std::uint32_t>(z2 & 0xFFFFFFFFull);
    const std::uint32_t zhi = static_cast<std::uint32_t>(z2 >> 32);
    const std::uint32_t lo = zlo == 0xFFFFFFFFu ? 0u : zlo;
    const std::uint32_t hi = zhi == 0xFFFFFFFFu ? 0u : zhi;
    *reinterpret_cast<std::uint32_t*>(out + i) = lo | (hi << 16);
  } else if (i < n) {
    const std::uint32_t z = zbuf[i];
    out[i] = static_cast<std::uint16_t>(z == 0xFFFFFFFFu ? 0u : z);
  }
}

}  // namespace kernels

void launch_yuyv_to_bgr(const std::uint8_t* src, std::uint8_t* dst, int width, int height, bool uyvy,
                        const std::uint8_t* bgr_lut, cudaStream_t stream) {
  const dim3 block(64, 4);
  const dim3 grid(kernels::blocks_for(static_cast<std::size_t>(width / 2), block.x),
                  kernels::blocks_for(height, block.y));
  kernels::yuyv_to_bgr<<<grid, block, 0, stream>>>(src, dst, width, height, uyvy, bgr_lut);
  gpu::check(cudaGetLastError(), "yuyv_to_bgr");
}

void launch_apply_lut_bgr(std::uint8_t* bgr, int n_pixels, const std::uint8_t* bgr_lut, cudaStream_t stream) {
  if (!bgr_lut || n_pixels <= 0) return;
  const unsigned block = 256;
  kernels::apply_lut_bgr<<<kernels::blocks_for(static_cast<std::size_t>(n_pixels), block), block, 0, stream>>>(
      bgr, n_pixels, bgr_lut);
  gpu::check(cudaGetLastError(), "apply_lut_bgr");
}

void launch_align_depth(const std::uint16_t* depth, const float* rays, std::uint32_t* zbuf, const AlignParams& p,
                        cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid(kernels::blocks_for(p.dw, block.x), kernels::blocks_for(p.dh, block.y));
  kernels::align_depth<<<grid, block, 0, stream>>>(depth, rays, zbuf, p);
  gpu::check(cudaGetLastError(), "align_depth");
}

void launch_finalize_depth(const std::uint32_t* zbuf, std::uint16_t* out, int n, cudaStream_t stream) {
  const unsigned block = 256;
  kernels::finalize_depth<<<kernels::blocks_for((static_cast<std::size_t>(n) + 1) / 2, block), block, 0, stream>>>(
      zbuf, out, n);
  gpu::check(cudaGetLastError(), "finalize_depth");
}

}  // namespace vision::detail
