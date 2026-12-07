#include "detector_cuda.hpp"

#include <cuda_runtime.h>
#include <math.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>

#include "vision/gpu/cuda.hpp"

namespace vision::detector::cuda {
namespace {

unsigned grid_for(std::size_t n, unsigned block) { return static_cast<unsigned>((n + block - 1) / block); }

/// 判断任意主机指针是否已是 CUDA 统一内存/映射内存 (Jetson 上零拷贝直读)
bool is_gpu_accessible_ptr(const void* p) {
  if (!p) return false;
  cudaPointerAttributes attr{};
  const cudaError_t st = cudaPointerGetAttributes(&attr, p);
  if (st != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeManaged || attr.type == cudaMemoryTypeDevice;
}

/// 由 cudaHostAllocMapped + 持久化尺寸复用池支撑的 OpenCV MatAllocator (CPU/GPU 零拷贝共享且消除每帧页表映射开销)
class MappedMatAllocator final : public cv::MatAllocator {
 public:
  ~MappedMatAllocator() override {
    std::lock_guard<std::mutex> lk(pool_mu_);
    alive_ = false;
    for (auto& e : pool_) {
      if (e.ptr) cudaFreeHost(e.ptr);
    }
    pool_.clear();
  }

  cv::UMatData* allocate(int dims, const int* sizes, int type, void* data0, std::size_t* step,
                         cv::AccessFlag, cv::UMatUsageFlags) const override {
    std::size_t total = CV_ELEM_SIZE(type);
    for (int i = dims - 1; i >= 0; --i) {
      if (step) {
        if (data0 && step[i] != cv::Mat::AUTO_STEP) total = step[i];
        else step[i] = total;
      }
      total *= static_cast<std::size_t>(sizes[i]);
    }
    const std::size_t alloc_bytes = std::max<std::size_t>(total, 16);
    auto* u = new cv::UMatData(this);
    u->size = alloc_bytes;
    if (data0) {
      u->data = u->origdata = static_cast<uchar*>(data0);
      u->flags |= cv::UMatData::USER_ALLOCATED;
    } else {
      void* p = pop_cached(alloc_bytes);
      if (!p) {
        const cudaError_t st = cudaHostAlloc(&p, alloc_bytes, cudaHostAllocMapped);
        if (st != cudaSuccess) {
          cudaGetLastError();
          delete u;
          throw std::bad_alloc();
        }
      }
      u->data = u->origdata = static_cast<uchar*>(p);
    }
    return u;
  }

  bool allocate(cv::UMatData* u, cv::AccessFlag, cv::UMatUsageFlags) const override { return u != nullptr; }

  void deallocate(cv::UMatData* u) const override {
    if (!u) return;
    CV_Assert(u->urefcount == 0);
    CV_Assert(u->refcount == 0);
    if (!(u->flags & cv::UMatData::USER_ALLOCATED) && u->origdata) {
      if (!push_cached(u->size, u->origdata)) {
        cudaFreeHost(u->origdata);
      }
    }
    delete u;
  }

 private:
  struct Entry {
    std::size_t bytes;
    void* ptr;
  };
  static constexpr std::size_t kMaxCached = 24;
  static constexpr std::size_t kMaxCachedBytes = 16u << 20;  // 单个缓存块上限 16 MB

  void* pop_cached(std::size_t bytes) const {
    std::lock_guard<std::mutex> lk(pool_mu_);
    for (std::size_t i = 0; i < pool_.size(); ++i) {
      if (pool_[i].bytes == bytes) {
        void* p = pool_[i].ptr;
        pool_[i] = pool_.back();
        pool_.pop_back();
        return p;
      }
    }
    return nullptr;
  }

  bool push_cached(std::size_t bytes, void* ptr) const {
    if (bytes > kMaxCachedBytes) return false;
    std::lock_guard<std::mutex> lk(pool_mu_);
    if (!alive_) return false;
    if (pool_.size() >= kMaxCached) {
      cudaFreeHost(pool_.front().ptr);
      pool_.erase(pool_.begin());
    }
    pool_.push_back({bytes, ptr});
    return true;
  }

  mutable std::mutex pool_mu_;
  mutable std::vector<Entry> pool_;
  mutable bool alive_ = true;
};

cv::MatAllocator* mapped_mat_allocator() {
  static MappedMatAllocator inst;
  return &inst;
}

/// 持久化映射暂存区 + 非阻塞 CUDA stream (避免每帧反复分配/释放)
struct DetectorGpuState {
  std::mutex mu;
  cudaStream_t stream = nullptr;
  std::uint8_t* arena = nullptr;
  std::size_t cap = 0;
  std::size_t off = 0;

  ~DetectorGpuState() {
    if (arena) cudaFreeHost(arena);
    if (stream) cudaStreamDestroy(stream);
  }

  bool init() {
    if (stream) return true;
    if (!gpu::available()) return false;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
      cudaGetLastError();
      stream = nullptr;
      return false;
    }
    return true;
  }

  bool reserve(std::size_t bytes) {
    if (bytes <= cap) {
      off = 0;
      return true;
    }
    std::size_t next = cap ? cap : (8u << 20);
    while (next < bytes) next *= 2;
    void* p = nullptr;
    if (cudaHostAlloc(&p, next, cudaHostAllocMapped) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    if (arena) cudaFreeHost(arena);
    arena = static_cast<std::uint8_t*>(p);
    cap = next;
    off = 0;
    return true;
  }

  template <typename T>
  T* alloc(std::size_t count) {
    const std::size_t cur = (off + 15) & ~static_cast<std::size_t>(15);
    const std::size_t bytes = count * sizeof(T);
    if (cur + bytes > cap) return nullptr;
    off = cur + bytes;
    return reinterpret_cast<T*>(arena + cur);
  }

  template <typename T>
  const T* stage_if_needed(const cv::Mat& m) {
    if (m.empty()) return nullptr;
    if (m.isContinuous() && is_gpu_accessible_ptr(m.data)) {
      return reinterpret_cast<const T*>(m.data);
    }
    const std::size_t elems = m.total() * static_cast<std::size_t>(m.channels());
    T* dst = alloc<T>(elems);
    if (!dst) return nullptr;
    if (m.isContinuous()) {
      std::memcpy(dst, m.data, m.total() * m.elemSize());
    } else {
      const std::size_t row_bytes = static_cast<std::size_t>(m.cols) * m.elemSize();
      auto* out = reinterpret_cast<std::uint8_t*>(dst);
      for (int y = 0; y < m.rows; ++y) {
        std::memcpy(out + static_cast<std::size_t>(y) * row_bytes, m.ptr(y), row_bytes);
      }
    }
    return dst;
  }
};

DetectorGpuState& state() {
  static DetectorGpuState s;
  return s;
}

// ------------------------------------------------------------------
// CUDA kernels for Scene::build / set_table / set_background / neutralize_hue
// ------------------------------------------------------------------

__device__ __forceinline__ int reflect101(int p, int len) {
  if (len <= 1) return 0;
  while (p < 0 || p >= len) {
    if (p < 0) p = -p;
    if (p >= len) p = 2 * len - 2 - p;
  }
  return p;
}

__device__ __forceinline__ float srgb_lin(float c) {
  return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

__device__ __forceinline__ float lab_f(float t) {
  constexpr float kEps = 0.008856451679035631f;
  constexpr float kSlope = 7.787037037037037f;
  constexpr float kOff = 0.13793103448275862f;
  return (t > kEps) ? cbrtf(t) : (kSlope * t + kOff);
}

__device__ __forceinline__ void bgr_f32_to_lab_f32(float b, float g, float r, float& L, float& a, float& bb) {
  const float rl = srgb_lin(r);
  const float gl = srgb_lin(g);
  const float bl = srgb_lin(b);
  const float X = (0.412453f * rl + 0.357580f * gl + 0.180423f * bl) * (1.0f / 0.950456f);
  const float Y = 0.212671f * rl + 0.715160f * gl + 0.072169f * bl;
  const float Z = (0.019334f * rl + 0.119193f * gl + 0.950227f * bl) * (1.0f / 1.088754f);
  const float fx = lab_f(X);
  const float fy = lab_f(Y);
  const float fz = lab_f(Z);
  L = (Y > 0.008856451679035631f) ? (116.0f * fy - 16.0f) : (903.2962962962963f * Y);
  a = 500.0f * (fx - fy);
  bb = 200.0f * (fy - fz);
}

// 13-tap Gaussian weights for sigma=1.5 (exact match to OpenCV CV_32F GaussianBlur(Size(0,0), 1.5))
__device__ __constant__ float kGauss13[13] = {
    0.00008922f, 0.00102819f, 0.00759732f, 0.03599398f, 0.10934005f, 0.21296534f,
    0.26596152f,
    0.21296534f, 0.10934005f, 0.03599398f, 0.00759732f, 0.00102819f, 0.00008922f,
};

__global__ void scene_downsample_kernel(const std::uint8_t* __restrict__ color,
                                        const std::uint16_t* __restrict__ depth,
                                        int src_w, int src_h, int dst_w, int dst_h, int s,
                                        std::uint8_t* __restrict__ out_color,
                                        float* __restrict__ out_depth,
                                        float* __restrict__ out_bgr_f) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dst_w || y >= dst_h) return;
  const int dst_idx = y * dst_w + x;

  // Area-average s x s BGR block (exact match to INTER_AREA for integer decimation)
  if (color && (out_color || out_bgr_f)) {
    int sb = 0, sg = 0, sr = 0;
    const int x0 = x * s;
    const int y0 = y * s;
    for (int dy = 0; dy < s; ++dy) {
      const int yy = min(src_h - 1, y0 + dy);
      const std::uint8_t* row = color + static_cast<std::size_t>(yy) * src_w * 3;
      for (int dx = 0; dx < s; ++dx) {
        const int xx = min(src_w - 1, x0 + dx);
        const std::uint8_t* p = row + xx * 3;
        sb += p[0];
        sg += p[1];
        sr += p[2];
      }
    }
    const int area = s * s;
    const std::uint8_t b8 = static_cast<std::uint8_t>((sb + area / 2) / area);
    const std::uint8_t g8 = static_cast<std::uint8_t>((sg + area / 2) / area);
    const std::uint8_t r8 = static_cast<std::uint8_t>((sr + area / 2) / area);
    if (out_color) {
      out_color[3 * dst_idx + 0] = b8;
      out_color[3 * dst_idx + 1] = g8;
      out_color[3 * dst_idx + 2] = r8;
    }
    if (out_bgr_f) {
      constexpr float kInv255 = 1.0f / 255.0f;
      out_bgr_f[3 * dst_idx + 0] = static_cast<float>(b8) * kInv255;
      out_bgr_f[3 * dst_idx + 1] = static_cast<float>(g8) * kInv255;
      out_bgr_f[3 * dst_idx + 2] = static_cast<float>(r8) * kInv255;
    }
  }

  // Depth shrink: exact spiral order from scene.cpp shrink_depth
  if (depth && out_depth) {
    const int c = (s - 1) / 2;
    const int area = s * s;
    float dval = 0.0f;
    for (int k = 0; k < area; ++k) {
      const int yy = min(src_h - 1, y * s + (c + k / s) % s);
      const int xx = min(src_w - 1, x * s + (c + k % s) % s);
      const std::uint16_t d = depth[static_cast<std::size_t>(yy) * src_w + xx];
      if (d) {
        dval = static_cast<float>(d);
        break;
      }
    }
    out_depth[dst_idx] = dval;
  }
}

__global__ void gauss_h_f3_kernel(const float* __restrict__ src, float* __restrict__ dst, int w, int h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const float* row = src + static_cast<std::size_t>(y) * w * 3;
  float b = 0.0f, g = 0.0f, r = 0.0f;
#pragma unroll
  for (int k = -6; k <= 6; ++k) {
    const int xx = reflect101(x + k, w);
    const float wgt = kGauss13[k + 6];
    const float* p = row + xx * 3;
    b += wgt * p[0];
    g += wgt * p[1];
    r += wgt * p[2];
  }
  float* o = dst + (static_cast<std::size_t>(y) * w + x) * 3;
  o[0] = b;
  o[1] = g;
  o[2] = r;
}

__global__ void gauss_v_lab_hue_kernel(const float* __restrict__ src, int w, int h,
                                       float* __restrict__ out_lab, float* __restrict__ out_hue) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  float b = 0.0f, g = 0.0f, r = 0.0f;
#pragma unroll
  for (int k = -6; k <= 6; ++k) {
    const int yy = reflect101(y + k, h);
    const float wgt = kGauss13[k + 6];
    const float* p = src + (static_cast<std::size_t>(yy) * w + x) * 3;
    b += wgt * p[0];
    g += wgt * p[1];
    r += wgt * p[2];
  }
  float L, a, bb;
  bgr_f32_to_lab_f32(b, g, r, L, a, bb);
  const int idx = y * w + x;
  out_lab[3 * idx + 0] = L;
  out_lab[3 * idx + 1] = a;
  out_lab[3 * idx + 2] = bb;
  if (out_hue) {
    const float c = fmaxf(12.0f, hypotf(a, bb));
    out_hue[2 * idx + 0] = a / c;
    out_hue[2 * idx + 1] = bb / c;
  }
}

__global__ void set_table_kernel(const float* __restrict__ depth, int w, int h,
                                 float inv_fx, float inv_fy, float cx, float cy,
                                 float nx, float ny, float nz, float h0,
                                 float* __restrict__ out_height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const int idx = y * w + x;
  const float d = depth[idx];
  if (d > 0.0f) {
    const float rx = (static_cast<float>(x) - cx) * inv_fx;
    const float ry = (static_cast<float>(y) - cy) * inv_fy;
    out_height[idx] = (nx * rx + ny * ry + nz) * d + h0;
  } else {
    out_height[idx] = __int_as_float(0x7fc00000);
  }
}

__global__ void set_background_kernel(const float* __restrict__ depth, const float* __restrict__ bg_depth,
                                      const float* __restrict__ height,
                                      const float* __restrict__ lab, const float* __restrict__ bg_lab,
                                      const std::uint8_t* __restrict__ ov_dil,
                                      const float* __restrict__ ov_min, const float* __restrict__ ov_max,
                                      int n, float min_height, float wall_height,
                                      std::uint8_t* __restrict__ out_fg, std::uint8_t* __restrict__ out_static) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  // 54 mm 以上当背景: 这个识别器不知道托盘在龙门坐标里的范围, 托盘外的房间、龙门都靠它去掉。
  // 代价: 叠放的上层看不到顶 (只看到 54 mm 以下的侧面); 静态分组用的 tools/identity_plan.py 有托盘范围, 没有这个上限
  constexpr float kMaxBlockH = 54.0f;
  constexpr float kStaticRayAdv = 4.5f;
  constexpr float kFgRayAdv = 6.0f;

  const float dd = depth[i];
  const float bdd = bg_depth[i];
  const float hh = height[i];
  const bool has_ov = (ov_dil != nullptr);
  const bool on_ov = has_ov && ov_dil[i] && dd > 0.0f && dd >= ov_min[i] - 18.0f && dd <= ov_max[i] + 18.0f;
  const bool too_hi = isfinite(hh) && hh > kMaxBlockH;
  const bool same_surf = bdd > 0.0f && dd > 0.0f && (bdd - dd) <= kStaticRayAdv;

  if (on_ov || too_hi || same_surf) {
    out_static[i] = 255;
    out_fg[i] = 0;
    return;
  }
  out_static[i] = 0;
  std::uint8_t fg = 0;
  if (bdd > 0.0f && dd > 0.0f) {
    if ((bdd - dd) > kFgRayAdv && isfinite(hh) && hh > min_height) fg = 255;
  } else if (dd > 0.0f && isfinite(hh) && hh > min_height && !(has_ov && ov_dil[i])) {
    bool diff = hh > wall_height + 2.5f;
    if (!diff && lab && bg_lab) {
      const float dl = lab[3 * i + 0] - bg_lab[3 * i + 0];
      const float da = lab[3 * i + 1] - bg_lab[3 * i + 1];
      const float db = lab[3 * i + 2] - bg_lab[3 * i + 2];
      diff = (0.25f * dl * dl + da * da + db * db) > 121.0f;
    }
    if (diff) fg = 255;
  }
  out_fg[i] = fg;
}

__global__ void neutralize_hue_kernel(const float* __restrict__ lab, int n,
                                      float fl_L, float fl_a, float fl_b, float* __restrict__ out_hue) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float ref = fmaxf(fl_L + 16.0f, 1.0f);
  const float scale_l = fminf(2.5f, fmaxf(1.0f / 2.5f, (lab[3 * i + 0] + 16.0f) / ref));
  const float a = lab[3 * i + 1] - fl_a * scale_l;
  const float b = lab[3 * i + 2] - fl_b * scale_l;
  const float c = fmaxf(12.0f, hypotf(a, b));
  out_hue[2 * i + 0] = a / c;
  out_hue[2 * i + 1] = b / c;
}

// ------------------------------------------------------------------
// CUDA Batch Crop + BorderReplicate + Neighbor Mask Blend + Resize + BGR->RGB Float CHW
// ------------------------------------------------------------------

__device__ __forceinline__ bool is_blended_neighbor(const int32_t* __restrict__ labels, int lw, int lh,
                                                    int lx, int ly, int region_id) {
  const int l = labels[ly * lw + lx];
  if (l == 0 || l == region_id) return false;
  // 5x5 MORPH_ELLIPSE structuring element around (lx, ly): if any pixel belongs to region_id, keep unblended
  // Matches cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)): row half-widths [0, 2, 2, 2, 0]
  for (int dy = -2; dy <= 2; ++dy) {
    const int yy = min(lh - 1, max(0, ly + dy));
    const int rx = (abs(dy) == 2) ? 0 : 2;
    const int32_t* row = labels + yy * lw;
    for (int dx = -rx; dx <= rx; ++dx) {
      const int xx = min(lw - 1, max(0, lx + dx));
      if (row[xx] == region_id) return false;
    }
  }
  return true;
}

__device__ __forceinline__ void sample_patch_pixel(const std::uint8_t* __restrict__ color, int cw, int ch,
                                                   const int32_t* __restrict__ labels, int lw, int lh, float inv_sc,
                                                   int ix0, int iy0, int region_id,
                                                   float tb, float tg, float tr,
                                                   int px, int py, float& ob, float& og, float& or_) {
  const int sx = min(cw - 1, max(0, ix0 + px));
  const int sy = min(ch - 1, max(0, iy0 + py));
  const std::uint8_t* p = color + (static_cast<std::size_t>(sy) * cw + sx) * 3;
  float b = static_cast<float>(p[0]);
  float g = static_cast<float>(p[1]);
  float r = static_cast<float>(p[2]);
  if (labels) {
    const int lx = min(lw - 1, max(0, static_cast<int>(floorf(static_cast<float>(ix0 + px) * inv_sc))));
    const int ly = min(lh - 1, max(0, static_cast<int>(floorf(static_cast<float>(iy0 + py) * inv_sc))));
    if (is_blended_neighbor(labels, lw, lh, lx, ly, region_id)) {
      b = 0.20f * b + 0.80f * tb;
      g = 0.20f * g + 0.80f * tg;
      r = 0.20f * r + 0.80f * tr;
    }
  }
  ob = b;
  og = g;
  or_ = r;
}

__global__ void shape_crop_preprocess_kernel(const std::uint8_t* __restrict__ color, int cw, int ch,
                                             const int32_t* __restrict__ labels, int lw, int lh, float inv_sc,
                                             float tb, float tg, float tr,
                                             const RoiCropSpec* __restrict__ specs, int n_specs, int sz,
                                             float* __restrict__ out_nchw) {
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  const int b = blockIdx.z;
  if (ox >= sz || oy >= sz || b >= n_specs) return;

  const std::size_t plane = static_cast<std::size_t>(sz) * static_cast<std::size_t>(sz);
  const std::size_t base = static_cast<std::size_t>(b) * 3 * plane + static_cast<std::size_t>(oy) * sz + ox;

  const RoiCropSpec sp = specs[b];
  if (!sp.valid || sp.ix1 <= sp.ix0 || sp.iy1 <= sp.iy0 || sp.ix1 <= 0 || sp.ix0 >= cw || sp.iy1 <= 0 ||
      sp.iy0 >= ch) {
    out_nchw[base + 0 * plane] = 0.0f;
    out_nchw[base + 1 * plane] = 0.0f;
    out_nchw[base + 2 * plane] = 0.0f;
    return;
  }

  const int pw = sp.ix1 - sp.ix0;
  const int ph = sp.iy1 - sp.iy0;
  float fb = 0.0f, fg = 0.0f, fr = 0.0f;

  if (pw > sz || ph > sz) {
    // Area average over [x_start, x_end) x [y_start, y_end) (matches INTER_AREA closely)
    const float fx0 = static_cast<float>(ox * pw) / static_cast<float>(sz);
    const float fx1 = static_cast<float>((ox + 1) * pw) / static_cast<float>(sz);
    const float fy0 = static_cast<float>(oy * ph) / static_cast<float>(sz);
    const float fy1 = static_cast<float>((oy + 1) * ph) / static_cast<float>(sz);
    const int px0 = max(0, min(pw - 1, static_cast<int>(floorf(fx0))));
    const int px1 = max(px0, min(pw - 1, static_cast<int>(floorf(fx1 - 1e-5f))));
    const int py0 = max(0, min(ph - 1, static_cast<int>(floorf(fy0))));
    const int py1 = max(py0, min(ph - 1, static_cast<int>(floorf(fy1 - 1e-5f))));
    float wsum = 0.0f;
    for (int py = py0; py <= py1; ++py) {
      const float wy = fminf(fy1, static_cast<float>(py + 1)) - fmaxf(fy0, static_cast<float>(py));
      for (int px = px0; px <= px1; ++px) {
        const float wx = fminf(fx1, static_cast<float>(px + 1)) - fmaxf(fx0, static_cast<float>(px));
        const float w = wx * wy;
        float sb, sg, sr;
        sample_patch_pixel(color, cw, ch, labels, lw, lh, inv_sc, sp.ix0, sp.iy0, sp.region_id,
                           tb, tg, tr, px, py, sb, sg, sr);
        fb += w * sb;
        fg += w * sg;
        fr += w * sr;
        wsum += w;
      }
    }
    if (wsum > 1e-6f) {
      const float inv = 1.0f / wsum;
      fb *= inv;
      fg *= inv;
      fr *= inv;
    }
  } else {
    // Bilinear interpolation (exact OpenCV INTER_LINEAR coordinate mapping)
    const float fx = (static_cast<float>(ox) + 0.5f) * static_cast<float>(pw) / static_cast<float>(sz) - 0.5f;
    const float fy = (static_cast<float>(oy) + 0.5f) * static_cast<float>(ph) / static_cast<float>(sz) - 0.5f;
    const int x0 = static_cast<int>(floorf(fx));
    const int y0 = static_cast<int>(floorf(fy));
    const float dx = fx - static_cast<float>(x0);
    const float dy = fy - static_cast<float>(y0);
    const int cx0 = min(pw - 1, max(0, x0));
    const int cx1 = min(pw - 1, max(0, x0 + 1));
    const int cy0 = min(ph - 1, max(0, y0));
    const int cy1 = min(ph - 1, max(0, y0 + 1));

    float b00, g00, r00, b10, g10, r10, b01, g01, r01, b11, g11, r11;
    sample_patch_pixel(color, cw, ch, labels, lw, lh, inv_sc, sp.ix0, sp.iy0, sp.region_id, tb, tg, tr, cx0, cy0, b00, g00, r00);
    sample_patch_pixel(color, cw, ch, labels, lw, lh, inv_sc, sp.ix0, sp.iy0, sp.region_id, tb, tg, tr, cx1, cy0, b10, g10, r10);
    sample_patch_pixel(color, cw, ch, labels, lw, lh, inv_sc, sp.ix0, sp.iy0, sp.region_id, tb, tg, tr, cx0, cy1, b01, g01, r01);
    sample_patch_pixel(color, cw, ch, labels, lw, lh, inv_sc, sp.ix0, sp.iy0, sp.region_id, tb, tg, tr, cx1, cy1, b11, g11, r11);
    const float w00 = (1.0f - dx) * (1.0f - dy);
    const float w10 = dx * (1.0f - dy);
    const float w01 = (1.0f - dx) * dy;
    const float w11 = dx * dy;
    fb = w00 * b00 + w10 * b10 + w01 * b01 + w11 * b11;
    fg = w00 * g00 + w10 * g10 + w01 * g01 + w11 * g11;
    fr = w00 * r00 + w10 * r10 + w01 * r01 + w11 * r11;
  }

  constexpr float kInv255 = 1.0f / 255.0f;
  out_nchw[base + 0 * plane] = fr * kInv255;  // R
  out_nchw[base + 1 * plane] = fg * kInv255;  // G
  out_nchw[base + 2 * plane] = fb * kInv255;  // B
}

}  // namespace

struct ShapeCropStage {
  DetectorGpuState st;
};

ShapeCropStage* create_shape_crop_stage() {
  return new (std::nothrow) ShapeCropStage();
}

void destroy_shape_crop_stage(ShapeCropStage* stage) {
  delete stage;
}

bool available() { return gpu::available(); }

cv::Mat create_mapped_mat(cv::Size size, int type) {
  cv::Mat m;
  m.allocator = mapped_mat_allocator();
  m.create(size, type);
  return m;
}

bool build_scene(const cv::Mat& color_bgr, const cv::Mat& depth_16u, int scale,
                 cv::Mat& out_color, cv::Mat& out_depth, cv::Mat& out_lab, cv::Mat& out_hue) {
  const int s = std::max(1, scale);
  if (color_bgr.empty() || depth_16u.empty() || color_bgr.type() != CV_8UC3 || depth_16u.type() != CV_16UC1 ||
      color_bgr.size() != depth_16u.size() || color_bgr.cols % s != 0 || color_bgr.rows % s != 0) {
    return false;
  }
  auto& st = state();
  std::lock_guard<std::mutex> lk(st.mu);
  if (!st.init()) return false;

  const cv::Size dst_sz(color_bgr.cols / s, color_bgr.rows / s);
  const std::size_t src_px = static_cast<std::size_t>(color_bgr.cols) * static_cast<std::size_t>(color_bgr.rows);
  const std::size_t dst_px = static_cast<std::size_t>(dst_sz.width) * static_cast<std::size_t>(dst_sz.height);

  // Scratch needed: optional staging for color + depth + two float3 buffers for separable Gaussian
  const std::size_t need = src_px * (3 + 2) + dst_px * 3 * sizeof(float) * 2 + 4096;
  if (!st.reserve(need)) return false;

  const auto* d_color = st.stage_if_needed<std::uint8_t>(color_bgr);
  const auto* d_depth = st.stage_if_needed<std::uint16_t>(depth_16u);
  float* tmp0 = st.alloc<float>(dst_px * 3);
  float* tmp1 = st.alloc<float>(dst_px * 3);
  if (!d_color || !d_depth || !tmp0 || !tmp1) return false;

  try {
    out_color = create_mapped_mat(dst_sz, CV_8UC3);
    out_depth = create_mapped_mat(dst_sz, CV_32FC1);
    out_lab = create_mapped_mat(dst_sz, CV_32FC3);
    out_hue = create_mapped_mat(dst_sz, CV_32FC2);
  } catch (const std::bad_alloc&) {
    return false;
  }

  const dim3 blk(32, 8);
  const dim3 grd(grid_for(dst_sz.width, blk.x), grid_for(dst_sz.height, blk.y));
  scene_downsample_kernel<<<grd, blk, 0, st.stream>>>(
      d_color, d_depth, color_bgr.cols, color_bgr.rows, dst_sz.width, dst_sz.height, s,
      out_color.data, out_depth.ptr<float>(), tmp0);
  gauss_h_f3_kernel<<<grd, blk, 0, st.stream>>>(tmp0, tmp1, dst_sz.width, dst_sz.height);
  gauss_v_lab_hue_kernel<<<grd, blk, 0, st.stream>>>(tmp1, dst_sz.width, dst_sz.height,
                                                     out_lab.ptr<float>(), out_hue.ptr<float>());
  if (cudaGetLastError() != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (cudaStreamSynchronize(st.stream) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool shrink_depth_map(const cv::Mat& depth_16u, int scale, cv::Size size, cv::Mat& out_depth) {
  const int s = std::max(1, scale);
  if (depth_16u.empty() || depth_16u.type() != CV_16UC1 || size.width <= 0 || size.height <= 0) return false;
  auto& st = state();
  std::lock_guard<std::mutex> lk(st.mu);
  if (!st.init()) return false;

  const std::size_t src_px = static_cast<std::size_t>(depth_16u.cols) * static_cast<std::size_t>(depth_16u.rows);
  if (!st.reserve(src_px * 2 + 4096)) return false;

  const auto* d_depth = st.stage_if_needed<std::uint16_t>(depth_16u);
  if (!d_depth) return false;

  try {
    out_depth = create_mapped_mat(size, CV_32FC1);
  } catch (const std::bad_alloc&) {
    return false;
  }
  const dim3 blk(32, 8);
  const dim3 grd(grid_for(size.width, blk.x), grid_for(size.height, blk.y));
  scene_downsample_kernel<<<grd, blk, 0, st.stream>>>(
      nullptr, d_depth, depth_16u.cols, depth_16u.rows, size.width, size.height, s,
      nullptr, out_depth.ptr<float>(), nullptr);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st.stream) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool color_to_lab(const cv::Mat& color_bgr, int scale, cv::Size size, cv::Mat& out_lab) {
  const int s = std::max(1, scale);
  if (color_bgr.empty() || color_bgr.type() != CV_8UC3 || color_bgr.cols != size.width * s ||
      color_bgr.rows != size.height * s) {
    return false;
  }
  auto& st = state();
  std::lock_guard<std::mutex> lk(st.mu);
  if (!st.init()) return false;

  const std::size_t src_px = static_cast<std::size_t>(color_bgr.cols) * static_cast<std::size_t>(color_bgr.rows);
  const std::size_t dst_px = static_cast<std::size_t>(size.width) * static_cast<std::size_t>(size.height);
  if (!st.reserve(src_px * 3 + dst_px * 3 * sizeof(float) * 2 + 4096)) return false;

  const auto* d_color = st.stage_if_needed<std::uint8_t>(color_bgr);
  float* tmp0 = st.alloc<float>(dst_px * 3);
  float* tmp1 = st.alloc<float>(dst_px * 3);
  if (!d_color || !tmp0 || !tmp1) return false;

  try {
    out_lab = create_mapped_mat(size, CV_32FC3);
  } catch (const std::bad_alloc&) {
    return false;
  }
  const dim3 blk(32, 8);
  const dim3 grd(grid_for(size.width, blk.x), grid_for(size.height, blk.y));
  scene_downsample_kernel<<<grd, blk, 0, st.stream>>>(
      d_color, nullptr, color_bgr.cols, color_bgr.rows, size.width, size.height, s,
      nullptr, nullptr, tmp0);
  gauss_h_f3_kernel<<<grd, blk, 0, st.stream>>>(tmp0, tmp1, size.width, size.height);
  gauss_v_lab_hue_kernel<<<grd, blk, 0, st.stream>>>(tmp1, size.width, size.height, out_lab.ptr<float>(), nullptr);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st.stream) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool set_table(const cv::Mat& depth_f32, double fx, double fy, double cx, double cy,
               const cv::Vec3d& normal, double camera_height, cv::Mat& out_height) {
  if (depth_f32.empty() || depth_f32.type() != CV_32FC1 || !(fx > 0.0) || !(fy > 0.0)) return false;
  auto& st = state();
  std::lock_guard<std::mutex> lk(st.mu);
  if (!st.init()) return false;

  const std::size_t n = depth_f32.total();
  if (!st.reserve(n * sizeof(float) + 4096)) return false;
  const auto* d_depth = st.stage_if_needed<float>(depth_f32);
  if (!d_depth) return false;

  try {
    out_height = create_mapped_mat(depth_f32.size(), CV_32FC1);
  } catch (const std::bad_alloc&) {
    return false;
  }
  const dim3 blk(32, 8);
  const dim3 grd(grid_for(depth_f32.cols, blk.x), grid_for(depth_f32.rows, blk.y));
  set_table_kernel<<<grd, blk, 0, st.stream>>>(
      d_depth, depth_f32.cols, depth_f32.rows,
      static_cast<float>(1.0 / fx), static_cast<float>(1.0 / fy),
      static_cast<float>(cx), static_cast<float>(cy),
      static_cast<float>(normal[0]), static_cast<float>(normal[1]), static_cast<float>(normal[2]),
      static_cast<float>(camera_height), out_height.ptr<float>());
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st.stream) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool set_background(const cv::Mat& depth_f32, const cv::Mat& bg_depth_f32, const cv::Mat& height_f32,
                    const cv::Mat& lab_f32, const cv::Mat& bg_lab_f32,
                    const cv::Mat& ov_dil_u8, const cv::Mat& ov_min_f32, const cv::Mat& ov_max_f32,
                    float min_height, float wall_height, cv::Mat& out_bg_fg, cv::Mat& out_bg_static) {
  if (depth_f32.empty() || depth_f32.type() != CV_32FC1 || bg_depth_f32.type() != CV_32FC1 ||
      height_f32.type() != CV_32FC1 || bg_depth_f32.size() != depth_f32.size() ||
      height_f32.size() != depth_f32.size()) {
    return false;
  }
  auto& st = state();
  std::lock_guard<std::mutex> lk(st.mu);
  if (!st.init()) return false;

  const std::size_t n = depth_f32.total();
  const bool has_ov = ov_dil_u8.size() == depth_f32.size() && ov_min_f32.size() == depth_f32.size() &&
                      ov_max_f32.size() == depth_f32.size() && ov_dil_u8.type() == CV_8UC1 &&
                      ov_min_f32.type() == CV_32FC1 && ov_max_f32.type() == CV_32FC1;
  const bool has_lab = !bg_lab_f32.empty() && bg_lab_f32.size() == lab_f32.size() &&
                       lab_f32.size() == depth_f32.size() && lab_f32.type() == CV_32FC3 &&
                       bg_lab_f32.type() == CV_32FC3;
  const std::size_t need = n * (sizeof(float) * 11 + 1) + 4096;
  if (!st.reserve(need)) return false;

  const auto* d_d = st.stage_if_needed<float>(depth_f32);
  const auto* d_bd = st.stage_if_needed<float>(bg_depth_f32);
  const auto* d_h = st.stage_if_needed<float>(height_f32);
  const auto* d_lab = has_lab ? st.stage_if_needed<float>(lab_f32) : nullptr;
  const auto* d_blab = has_lab ? st.stage_if_needed<float>(bg_lab_f32) : nullptr;
  const auto* d_ov = has_ov ? st.stage_if_needed<std::uint8_t>(ov_dil_u8) : nullptr;
  const auto* d_omin = has_ov ? st.stage_if_needed<float>(ov_min_f32) : nullptr;
  const auto* d_omax = has_ov ? st.stage_if_needed<float>(ov_max_f32) : nullptr;
  if (!d_d || !d_bd || !d_h || (has_lab && (!d_lab || !d_blab)) || (has_ov && (!d_ov || !d_omin || !d_omax))) {
    return false;
  }

  try {
    out_bg_fg = create_mapped_mat(depth_f32.size(), CV_8UC1);
    out_bg_static = create_mapped_mat(depth_f32.size(), CV_8UC1);
  } catch (const std::bad_alloc&) {
    return false;
  }

  set_background_kernel<<<grid_for(n, 256), 256, 0, st.stream>>>(
      d_d, d_bd, d_h, d_lab, d_blab, d_ov, d_omin, d_omax, static_cast<int>(n),
      min_height, wall_height, out_bg_fg.data, out_bg_static.data);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st.stream) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool neutralize_hue(const cv::Mat& lab_f32, const cv::Vec3f& floor_lab, cv::Mat& out_hue) {
  if (lab_f32.empty() || lab_f32.type() != CV_32FC3) return false;
  auto& st = state();
  std::lock_guard<std::mutex> lk(st.mu);
  if (!st.init()) return false;

  const std::size_t n = lab_f32.total();
  if (!st.reserve(n * 3 * sizeof(float) + 4096)) return false;
  const auto* d_lab = st.stage_if_needed<float>(lab_f32);
  if (!d_lab) return false;

  if (out_hue.empty() || out_hue.size() != lab_f32.size() || out_hue.type() != CV_32FC2 ||
      !is_gpu_accessible_ptr(out_hue.data)) {
    try {
      out_hue = create_mapped_mat(lab_f32.size(), CV_32FC2);
    } catch (const std::bad_alloc&) {
      return false;
    }
  }
  neutralize_hue_kernel<<<grid_for(n, 256), 256, 0, st.stream>>>(
      d_lab, static_cast<int>(n), floor_lab[0], floor_lab[1], floor_lab[2], out_hue.ptr<float>());
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st.stream) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool enqueue_shape_crops(ShapeCropStage* stage, const cv::Mat& color_bgr, const cv::Mat& labels_i32, double scale,
                         const cv::Vec3b& tray_bgr, const std::vector<RoiCropSpec>& specs,
                         int out_size, float* d_out_nchw, cudaStream_t stream) {
  if (!stage || color_bgr.empty() || color_bgr.type() != CV_8UC3 || specs.empty() || out_size <= 0 || !d_out_nchw) {
    return false;
  }
  auto& st = stage->st;
  if (!gpu::available()) return false;

  const bool has_labels = !labels_i32.empty() && labels_i32.type() == CV_32SC1;
  const std::size_t need = color_bgr.total() * 3 +
                           (has_labels ? labels_i32.total() * sizeof(int32_t) : 0) +
                           specs.size() * sizeof(RoiCropSpec) + 4096;
  if (!st.reserve(need)) return false;

  const auto* d_color = st.stage_if_needed<std::uint8_t>(color_bgr);
  const auto* d_labels = has_labels ? st.stage_if_needed<int32_t>(labels_i32) : nullptr;
  auto* d_specs = st.alloc<RoiCropSpec>(specs.size());
  if (!d_color || (has_labels && !d_labels) || !d_specs) return false;
  std::memcpy(d_specs, specs.data(), specs.size() * sizeof(RoiCropSpec));

  const dim3 blk(16, 16, 1);
  const dim3 grd(grid_for(out_size, blk.x), grid_for(out_size, blk.y), static_cast<unsigned>(specs.size()));
  shape_crop_preprocess_kernel<<<grd, blk, 0, stream>>>(
      d_color, color_bgr.cols, color_bgr.rows,
      d_labels, has_labels ? labels_i32.cols : 0, has_labels ? labels_i32.rows : 0,
      static_cast<float>(1.0 / std::max(scale, 1e-6)),
      static_cast<float>(tray_bgr[0]), static_cast<float>(tray_bgr[1]), static_cast<float>(tray_bgr[2]),
      d_specs, static_cast<int>(specs.size()), out_size, d_out_nchw);
  if (cudaGetLastError() != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

}  // namespace vision::detector::cuda
