#include "vision/gpu_fit/solid_fit.h"

#include <cuda_runtime.h>
#include <math.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "arena.hpp"
#include "lab_utils.cuh"

namespace vision::gpu_fit {
namespace {

using namespace dev;

static inline unsigned grid_for(std::size_t n, unsigned block) {
  return static_cast<unsigned>((n + block - 1) / block);
}

// ------------------------------------------------------------------
// 1. Fused to_gantry + rise + ok_mask
// ------------------------------------------------------------------

struct GantryRiseParams {
  int32_t h, w;
  float fx, fy, cx, cy;
  float he[12];
  int32_t ty, tx;
  float x0, y0, inv_cell;
  float tray[4];
  int32_t has_gripper;
  float gx, gy, gz, gr2;
  int32_t has_overhang;
  float z_floor;
  float min_ray_adv;
  int32_t write_ok;
};

__global__ void to_gantry_rise_ok_kernel(const uint16_t* __restrict__ depth,
                                         const float* __restrict__ terrain_z,
                                         const float* __restrict__ bg_depth,
                                         const uint8_t* __restrict__ ov_dil,
                                         const float* __restrict__ ov_dmin,
                                         const float* __restrict__ ov_dmax,
                                         GantryRiseParams p,
                                         float* __restrict__ out_pts,
                                         float* __restrict__ out_rise,
                                         uint8_t* __restrict__ out_ok) {
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= p.w || v >= p.h) return;
  const int idx = v * p.w + u;
  const uint16_t raw = depth[idx];
  const float nan_v = __int_as_float(0x7fc00000);

  if (raw == 0) {
    out_pts[3 * idx + 0] = nan_v;
    out_pts[3 * idx + 1] = nan_v;
    out_pts[3 * idx + 2] = nan_v;
    out_rise[idx] = nan_v;
    if (p.write_ok) out_ok[idx] = 0;
    return;
  }

  const float z = static_cast<float>(raw);
  const float xc = (static_cast<float>(u) - p.cx) / p.fx * z;
  const float yc = (static_cast<float>(v) - p.cy) / p.fy * z;

  const float gx = p.he[0] * xc + p.he[1] * yc + p.he[2] * z + p.he[3];
  const float gy = p.he[4] * xc + p.he[5] * yc + p.he[6] * z + p.he[7];
  const float gz = p.he[8] * xc + p.he[9] * yc + p.he[10] * z + p.he[11];

  out_pts[3 * idx + 0] = gx;
  out_pts[3 * idx + 1] = gy;
  out_pts[3 * idx + 2] = gz;

  int ix = static_cast<int>((gx - p.x0) * p.inv_cell);
  int iy = static_cast<int>((gy - p.y0) * p.inv_cell);
  ix = (ix < 0) ? 0 : (ix >= p.tx ? p.tx - 1 : ix);
  iy = (iy < 0) ? 0 : (iy >= p.ty ? p.ty - 1 : iy);
  const float tz = terrain_z[iy * p.tx + ix];
  const float r = tz - gz;
  out_rise[idx] = r;

  if (p.write_ok) {
    bool ok = isfinite(r) && isfinite(gx) &&
              (gx > p.tray[0]) && (gx < p.tray[2]) &&
              (gy > p.tray[1]) && (gy < p.tray[3]);
    if (ok && p.has_gripper) {
      const float dx = gx - p.gx;
      const float dy = gy - p.gy;
      if ((dx * dx + dy * dy < p.gr2) && (gz < p.gz)) ok = false;
    }
    if (ok && p.has_overhang) {
      const bool on_ov = (ov_dil[idx] != 0) && (z >= ov_dmin[idx] - 20.0f) && (z <= ov_dmax[idx] + 20.0f);
      const float bgd = bg_depth[idx];
      const bool stat_s = (bgd > 0.0f) && ((bgd - z) <= p.min_ray_adv);
      if (on_ov || stat_s) ok = false;  // 不按高度删点 (叠放的要看见), 推子由悬空掩膜 / 夹爪位置去掉
    }
    out_ok[idx] = ok ? 1 : 0;
  }
}

// ------------------------------------------------------------------
// 2. Fused shadow_free_fg + separable binary morphology
// ------------------------------------------------------------------

__device__ __forceinline__ uint8_t eval_shadow_free_pixel(const uint8_t* img_p, const uint8_t* bg_p,
                                                          bool has_noise, float noise_v,
                                                          bool has_roi, uint8_t roi_v) {
  if (has_roi && roi_v == 0) return 0;

  const float ib = static_cast<float>(img_p[0]);
  const float ig = static_cast<float>(img_p[1]);
  const float ir = static_cast<float>(img_p[2]);
  const float bb = static_cast<float>(bg_p[0]);
  const float bg = static_cast<float>(bg_p[1]);
  const float br = static_cast<float>(bg_p[2]);

  const float s_im = ib + ig + ir;
  const float s_bg = bb + bg + br;
  const float inv_sim = 1.0f / fmaxf(s_im, 1.0f);
  const float inv_sbg = 1.0f / fmaxf(s_bg, 1.0f);

  const float dcb = ib * inv_sim - bb * inv_sbg;
  const float dcg = ig * inv_sim - bg * inv_sbg;
  const float dcr = ir * inv_sim - br * inv_sbg;
  const float d_chr = sqrtf(dcb * dcb + dcg * dcg + dcr * dcr);

  uint8_t Li_u, ai_u, bi_u, Lb_u, ab_u, bb_u;
  bgr8_to_lab_u8(img_p[0], img_p[1], img_p[2], Li_u, ai_u, bi_u);
  bgr8_to_lab_u8(bg_p[0], bg_p[1], bg_p[2], Lb_u, ab_u, bb_u);

  const float L_im = static_cast<float>(Li_u) * (100.0f / 255.0f);
  const float L_bg = static_cast<float>(Lb_u) * (100.0f / 255.0f);
  const float dL = L_im - L_bg;
  const float da = static_cast<float>(ai_u) - static_cast<float>(ab_u);
  const float db = static_cast<float>(bi_u) - static_cast<float>(bb_u);
  const float dAB = hypotf(da, db);
  const float ratio = (L_im + 2.0f) / (L_bg + 2.0f);

  const bool c_chg = (d_chr > 0.065f) && (fmaxf(s_bg, s_im) > 55.0f) && (fminf(s_bg, s_im) > 25.0f);
  const bool dark_blk = (L_im < 11.5f) && (L_bg > 20.0f) && (ratio < 0.32f);
  const bool bright_blk = (dL > 9.0f) && (L_im > 20.0f);
  const bool chroma_shift = (dAB > 14.0f) && (ratio > 0.72f) && (L_bg > 15.0f);

  bool fg = c_chg || dark_blk || bright_blk || chroma_shift;
  if (fg && has_noise) {
    const float db0 = ib - bb, dg0 = ig - bg, dr0 = ir - br;
    const float d_bgr = sqrtf(db0 * db0 + dg0 * dg0 + dr0 * dr0);
    if (!(d_bgr > fmaxf(10.0f, 4.0f * noise_v))) fg = false;
  }
  return fg ? 1 : 0;
}

__global__ void shadow_free_raw_kernel(const uint8_t* __restrict__ img, const uint8_t* __restrict__ bg,
                                       const float* __restrict__ bg_noise, const uint8_t* __restrict__ roi_mask,
                                       int32_t n, uint8_t* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = eval_shadow_free_pixel(img + 3 * i, bg + 3 * i, bg_noise != nullptr, bg_noise ? bg_noise[i] : 0.0f,
                                  roi_mask != nullptr, roi_mask ? roi_mask[i] : 1);
}

// Fused pair kernel: evaluates before & after against bg+noise in ONE pass (reads bg & bg_noise once)
__global__ void shadow_free_pair_kernel(const uint8_t* __restrict__ bef, const uint8_t* __restrict__ aft,
                                        const uint8_t* __restrict__ bg, const float* __restrict__ bg_noise,
                                        int32_t n, uint8_t* __restrict__ out_b, uint8_t* __restrict__ out_a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const bool has_n = (bg_noise != nullptr);
  const float nv = has_n ? bg_noise[i] : 0.0f;
  const uint8_t* bgp = bg + 3 * i;
  out_b[i] = eval_shadow_free_pixel(bef + 3 * i, bgp, has_n, nv, false, 1);
  out_a[i] = eval_shadow_free_pixel(aft + 3 * i, bgp, has_n, nv, false, 1);
}

// Precomputed static background features for CachedRampDrop (avoids recomputing BG Lab/chroma every call)
struct PrecompBg {
  uint8_t b, g, r, has_n;
  uint8_t Lb, ab, bb, pad;
  float s_bg;
  float cb, cg, cr;
  float thr2;
};

__global__ void precompute_bg_kernel(const uint8_t* __restrict__ bg, const float* __restrict__ bg_noise,
                                     int32_t n, PrecompBg* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint8_t b = bg[3 * i + 0];
  const uint8_t g = bg[3 * i + 1];
  const uint8_t r = bg[3 * i + 2];
  const float s_bg = static_cast<float>(b) + static_cast<float>(g) + static_cast<float>(r);
  const float inv_sbg = 1.0f / fmaxf(s_bg, 1.0f);
  uint8_t Lb, ab, bb;
  bgr8_to_lab_u8(b, g, r, Lb, ab, bb);
  PrecompBg p{};
  p.b = b;
  p.g = g;
  p.r = r;
  p.has_n = (bg_noise != nullptr) ? 1 : 0;
  p.Lb = Lb;
  p.ab = ab;
  p.bb = bb;
  p.s_bg = s_bg;
  p.cb = static_cast<float>(b) * inv_sbg;
  p.cg = static_cast<float>(g) * inv_sbg;
  p.cr = static_cast<float>(r) * inv_sbg;
  if (bg_noise) {
    const float thr = fmaxf(10.0f, 4.0f * bg_noise[i]);
    p.thr2 = thr * thr;
  } else {
    p.thr2 = 0.0f;
  }
  out[i] = p;
}

__device__ __forceinline__ uint8_t eval_shadow_free_precomp(const uint8_t* img_p, const PrecompBg& bg) {
  const float ib = static_cast<float>(img_p[0]);
  const float ig = static_cast<float>(img_p[1]);
  const float ir = static_cast<float>(img_p[2]);
  const float s_im = ib + ig + ir;
  const float inv_sim = 1.0f / fmaxf(s_im, 1.0f);

  const float dcb = ib * inv_sim - bg.cb;
  const float dcg = ig * inv_sim - bg.cg;
  const float dcr = ir * inv_sim - bg.cr;
  const float d_chr2 = dcb * dcb + dcg * dcg + dcr * dcr;

  uint8_t Li_u, ai_u, bi_u;
  bgr8_to_lab_u8(img_p[0], img_p[1], img_p[2], Li_u, ai_u, bi_u);

  const float L_im = static_cast<float>(Li_u) * (100.0f / 255.0f);
  const float L_bg = static_cast<float>(bg.Lb) * (100.0f / 255.0f);
  const float dL = L_im - L_bg;
  const float da = static_cast<float>(ai_u) - static_cast<float>(bg.ab);
  const float db = static_cast<float>(bi_u) - static_cast<float>(bg.bb);
  const float dAB2 = da * da + db * db;
  const float ratio = (L_im + 2.0f) / (L_bg + 2.0f);

  const bool c_chg = (d_chr2 > 0.065f * 0.065f) && (fmaxf(bg.s_bg, s_im) > 55.0f) && (fminf(bg.s_bg, s_im) > 25.0f);
  const bool dark_blk = (L_im < 11.5f) && (L_bg > 20.0f) && (ratio < 0.32f);
  const bool bright_blk = (dL > 9.0f) && (L_im > 20.0f);
  const bool chroma_shift = (dAB2 > 196.0f) && (ratio > 0.72f) && (L_bg > 15.0f);

  bool fg = c_chg || dark_blk || bright_blk || chroma_shift;
  if (fg && bg.has_n) {
    const float db0 = ib - static_cast<float>(bg.b);
    const float dg0 = ig - static_cast<float>(bg.g);
    const float dr0 = ir - static_cast<float>(bg.r);
    if (!(db0 * db0 + dg0 * dg0 + dr0 * dr0 > bg.thr2)) fg = false;
  }
  return fg ? 1 : 0;
}

__global__ void shadow_free_pair_precomp_kernel(const uint8_t* __restrict__ bef, const uint8_t* __restrict__ aft,
                                                const PrecompBg* __restrict__ bg, int32_t n,
                                                uint8_t* __restrict__ out_b, uint8_t* __restrict__ out_a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const PrecompBg b = bg[i];
  out_b[i] = eval_shadow_free_precomp(bef + 3 * i, b);
  out_a[i] = eval_shadow_free_precomp(aft + 3 * i, b);
}

// Separable 1D horizontal binary erode (is_dilate=0) or dilate (is_dilate=1) with radius r (replicates border like OpenCV)
__global__ void morph_bin_h_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                   int32_t h, int32_t w, int32_t r, int32_t is_dilate) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const uint8_t* row = src + y * w;
  if (is_dilate) {
    uint8_t v = 0;
    for (int dx = -r; dx <= r; ++dx) {
      int xx = x + dx;
      xx = (xx < 0) ? 0 : (xx >= w ? w - 1 : xx);
      v |= row[xx];
    }
    dst[y * w + x] = v;
  } else {
    uint8_t v = 1;
    for (int dx = -r; dx <= r; ++dx) {
      int xx = x + dx;
      xx = (xx < 0) ? 0 : (xx >= w ? w - 1 : xx);
      v &= row[xx];
    }
    dst[y * w + x] = v;
  }
}

__global__ void morph_bin_v_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                   int32_t h, int32_t w, int32_t r, int32_t is_dilate) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  if (is_dilate) {
    uint8_t v = 0;
    for (int dy = -r; dy <= r; ++dy) {
      int yy = y + dy;
      yy = (yy < 0) ? 0 : (yy >= h ? h - 1 : yy);
      v |= src[yy * w + x];
    }
    dst[y * w + x] = v;
  } else {
    uint8_t v = 1;
    for (int dy = -r; dy <= r; ++dy) {
      int yy = y + dy;
      yy = (yy < 0) ? 0 : (yy >= h ? h - 1 : yy);
      v &= src[yy * w + x];
    }
    dst[y * w + x] = v;
  }
}

void launch_morph_op(const uint8_t* src, uint8_t* scratch, uint8_t* dst,
                     int32_t h, int32_t w, int32_t r, int32_t is_dilate, cudaStream_t stream) {
  const dim3 blk(32, 8);
  const dim3 grd(grid_for(w, blk.x), grid_for(h, blk.y));
  morph_bin_h_kernel<<<grd, blk, 0, stream>>>(src, scratch, h, w, r, is_dilate);
  morph_bin_v_kernel<<<grd, blk, 0, stream>>>(scratch, dst, h, w, r, is_dilate);
}

// ------------------------------------------------------------------
// 3. Fused RampDropVerifier diff kernel
// ------------------------------------------------------------------

__global__ void ramp_drop_combine_kernel(const uint8_t* __restrict__ fg_b,
                                         const uint8_t* __restrict__ fg_a,
                                         const uint8_t* __restrict__ before_bgr,
                                         const uint8_t* __restrict__ after_bgr,
                                         const uint8_t* __restrict__ tray_flat_mask,
                                         const uint8_t* __restrict__ ramp_mask,
                                         const uint8_t* __restrict__ hole_mask,
                                         int32_t n,
                                         uint8_t* __restrict__ gone_raw,
                                         int32_t* __restrict__ counters) {
  int32_t local_ramp = 0;
  int32_t local_hole = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const uint8_t fa = fg_a[i];
    const uint8_t fb = fg_b[i];
    if (fa && ramp_mask[i]) ++local_ramp;
    gone_raw[i] = (fb && !fa && tray_flat_mask[i]) ? 1 : 0;
    if (hole_mask[i]) {
      uint8_t Lb, ab, bb, La, aa, ba;
      bgr8_to_lab_u8(before_bgr[3 * i + 0], before_bgr[3 * i + 1], before_bgr[3 * i + 2], Lb, ab, bb);
      bgr8_to_lab_u8(after_bgr[3 * i + 0], after_bgr[3 * i + 1], after_bgr[3 * i + 2], La, aa, ba);
      const float dl = static_cast<float>(La) - static_cast<float>(Lb);
      const float da = static_cast<float>(aa) - static_cast<float>(ab);
      const float db = static_cast<float>(ba) - static_cast<float>(bb);
      if (dl * dl + da * da + db * db > 196.0f) ++local_hole;  // dE > 14.0
    }
  }
  // Warp reduction
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_ramp += __shfl_down_sync(0xffffffffu, local_ramp, off);
    local_hole += __shfl_down_sync(0xffffffffu, local_hole, off);
  }
  if ((threadIdx.x & 31) == 0) {
    if (local_ramp) atomicAdd(counters + 0, local_ramp);
    if (local_hole) atomicAdd(counters + 1, local_hole);
  }
}

// ------------------------------------------------------------------
// 4. Fast BGR8 -> uint8 Lab
// ------------------------------------------------------------------

__global__ void bgr_to_lab_u8_kernel(const uint8_t* __restrict__ bgr, int32_t n, uint8_t* __restrict__ out_lab) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint8_t L, a, b;
  bgr8_to_lab_u8(bgr[3 * i + 0], bgr[3 * i + 1], bgr[3 * i + 2], L, a, b);
  out_lab[3 * i + 0] = L;
  out_lab[3 * i + 1] = a;
  out_lab[3 * i + 2] = b;
}

// ------------------------------------------------------------------
// 5. Fast ROI GMM scoring in Lab
// ------------------------------------------------------------------

static constexpr int kGmmMaxModes = 6;

struct GmmParams {
  GpuGauss3 mix_b[kGmmMaxModes];
  GpuGauss3 mix_t[kGmmMaxModes];
  int32_t nb;
  int32_t nt;
  float max_m2_b;
  int32_t n;
};

__device__ __forceinline__ float mahalanobis3(const GpuGauss3& g, float x0, float x1, float x2) {
  const float d0 = x0 - g.mu[0];
  const float d1 = x1 - g.mu[1];
  const float d2 = x2 - g.mu[2];
  const float t0 = g.inv_cov[0] * d0 + g.inv_cov[1] * d1 + g.inv_cov[2] * d2;
  const float t1 = g.inv_cov[3] * d0 + g.inv_cov[4] * d1 + g.inv_cov[5] * d2;
  const float t2 = g.inv_cov[6] * d0 + g.inv_cov[7] * d1 + g.inv_cov[8] * d2;
  return d0 * t0 + d1 * t1 + d2 * t2;
}

__global__ void gmm_score_lab_u8_kernel(const uint8_t* __restrict__ lab_u8, GmmParams p, uint8_t* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= p.n) return;
  const float x0 = static_cast<float>(lab_u8[3 * i + 0]);
  const float x1 = static_cast<float>(lab_u8[3 * i + 1]);
  const float x2 = static_cast<float>(lab_u8[3 * i + 2]);

  float best_sb = 1e30f;
  float best_m2b = 1e30f;
  for (int k = 0; k < p.nb; ++k) {
    const float m2 = mahalanobis3(p.mix_b[k], x0, x1, x2);
    const float sc = m2 + p.mix_b[k].log_det_minus_2logw;
    best_sb = fminf(best_sb, sc);
    best_m2b = fminf(best_m2b, m2);
  }
  float best_st = 1e30f;
  for (int k = 0; k < p.nt; ++k) {
    const float m2 = mahalanobis3(p.mix_t[k], x0, x1, x2);
    const float sc = m2 + p.mix_t[k].log_det_minus_2logw;
    best_st = fminf(best_st, sc);
  }
  const bool ok = (best_sb < best_st) && (p.max_m2_b <= 0.0f || best_m2b < p.max_m2_b);
  out[i] = ok ? 1 : 0;
}

// ------------------------------------------------------------------
// 6. Exact parallel split_convex_xy using row-extremum Andrew's hull
// ------------------------------------------------------------------

static constexpr int MAX_HBOX = 512;

struct SplitCutJob {
  float nx, ny, t;
};

struct SplitCutRes {
  float score;
  int32_t valid;
};

__device__ __forceinline__ int64_t cross_i64(int32_t ox, int32_t oy, int32_t ax, int32_t ay, int32_t bx, int32_t by) {
  return static_cast<int64_t>(ax - ox) * static_cast<int64_t>(by - oy) -
         static_cast<int64_t>(ay - oy) * static_cast<int64_t>(bx - ox);
}

// Exact Pick-theorem convex hull pixel area from row extrema [xmin[y], xmax[y]] for y in [0, hbox-1]
__device__ inline float row_extrema_hull_pixel_area(const int32_t* xmin, const int32_t* xmax, int32_t hbox) {
  int32_t y_lo = -1, y_hi = -1;
  for (int32_t y = 0; y < hbox; ++y) {
    if (xmin[y] <= xmax[y]) {
      if (y_lo < 0) y_lo = y;
      y_hi = y;
    }
  }
  if (y_lo < 0) return 0.0f;

  // At most 2 * hbox vertices; for 1-mm tray blocks convex hull has << 256 vertices
  int32_t hx[514], hy[514];
  int32_t k = 0;
  hx[0] = xmin[y_lo];
  hy[0] = y_lo;
  k = 1;

  // Right chain (ascending y): CCW
  for (int32_t y = y_lo; y <= y_hi; ++y) {
    if (xmin[y] > xmax[y]) continue;
    const int32_t px = xmax[y];
    const int32_t py = y;
    if (px == hx[k - 1] && py == hy[k - 1]) continue;
    while (k >= 2 && cross_i64(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], px, py) <= 0) --k;
    if (k < 513) {
      hx[k] = px;
      hy[k] = py;
      ++k;
    }
  }

  // Left chain (descending y): CCW
  const int32_t t = k + 1;
  for (int32_t y = y_hi; y >= y_lo; --y) {
    if (xmin[y] > xmax[y]) continue;
    const int32_t px = xmin[y];
    const int32_t py = y;
    if (px == hx[k - 1] && py == hy[k - 1]) continue;
    while (k >= t && cross_i64(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], px, py) <= 0) --k;
    if (k < 513) {
      hx[k] = px;
      hy[k] = py;
      ++k;
    }
  }

  // Drop closing duplicate
  if (k > 1 && hx[k - 1] == hx[0] && hy[k - 1] == hy[0]) --k;
  if (k <= 1) return 1.0f;
  if (k == 2) {
    const float dx = static_cast<float>(hx[1] - hx[0]);
    const float dy = static_cast<float>(hy[1] - hy[0]);
    return hypotf(dx, dy) + 1.0f;
  }

  double area2 = 0.0;
  double perim = 0.0;
  for (int32_t i = 0; i < k; ++i) {
    const int32_t j = (i + 1 == k) ? 0 : (i + 1);
    area2 += static_cast<double>(hx[i]) * static_cast<double>(hy[j]) -
             static_cast<double>(hx[j]) * static_cast<double>(hy[i]);
    const double dx = static_cast<double>(hx[j] - hx[i]);
    const double dy = static_cast<double>(hy[j] - hy[i]);
    perim += sqrt(dx * dx + dy * dy);
  }
  return static_cast<float>(0.5 * fabs(area2) + 0.5 * perim + 1.0);
}

__device__ inline float hist_p95(const int32_t hist[256], int32_t total) {
  if (total <= 0) return 0.0f;
  const int32_t target = static_cast<int32_t>(ceilf(0.95f * static_cast<float>(total)));
  int32_t acc = 0;
  for (int b = 0; b < 256; ++b) {
    acc += hist[b];
    if (acc >= target) return (static_cast<float>(b) + 0.5f) * 0.25f;
  }
  return 64.0f;
}

__global__ void split_convex_xy_kernel(const int32_t* __restrict__ pts_xy,
                                       const float* __restrict__ pts_h,
                                       int32_t n_pts, int32_t y_min, int32_t hbox,
                                       float whole_area, float /*solidity*/, float min_area,
                                       const SplitCutJob* __restrict__ jobs, int32_t n_jobs,
                                       SplitCutRes* __restrict__ out) {
  const int jid = blockIdx.x;
  if (jid >= n_jobs) return;

  __shared__ int32_t xmin0[MAX_HBOX];
  __shared__ int32_t xmax0[MAX_HBOX];
  __shared__ int32_t xmin1[MAX_HBOX];
  __shared__ int32_t xmax1[MAX_HBOX];
  __shared__ int32_t hist0[256];
  __shared__ int32_t hist1[256];
  __shared__ int32_t s_c0, s_c1, s_cut_occ, s_nh0, s_nh1;

  const int tid = threadIdx.x;
  for (int i = tid; i < hbox; i += blockDim.x) {
    xmin0[i] = 1000000;
    xmax0[i] = -1000000;
    xmin1[i] = 1000000;
    xmax1[i] = -1000000;
  }
  for (int i = tid; i < 256; i += blockDim.x) {
    hist0[i] = 0;
    hist1[i] = 0;
  }
  if (tid == 0) {
    s_c0 = 0;
    s_c1 = 0;
    s_cut_occ = 0;
    s_nh0 = 0;
    s_nh1 = 0;
  }
  __syncthreads();

  const SplitCutJob job = jobs[jid];
  int32_t lc0 = 0, lc1 = 0, lcut = 0, lnh0 = 0, lnh1 = 0;
  for (int i = tid; i < n_pts; i += blockDim.x) {
    const int32_t x = pts_xy[2 * i + 0];
    const int32_t y = pts_xy[2 * i + 1];
    const int32_t ry = y - y_min;
    const float h = pts_h[i];
    const float pr = static_cast<float>(x) * job.nx + static_cast<float>(y) * job.ny;
    if (fabsf(pr - job.t) <= 1.0f) ++lcut;
    if (pr < job.t) {
      ++lc0;
      atomicMin(&xmin0[ry], x);
      atomicMax(&xmax0[ry], x);
      if (h > 0.0f) {
        ++lnh0;
        int b = static_cast<int>(h * 4.0f);
        b = (b < 0) ? 0 : (b > 255 ? 255 : b);
        atomicAdd(&hist0[b], 1);
      }
    } else {
      ++lc1;
      atomicMin(&xmin1[ry], x);
      atomicMax(&xmax1[ry], x);
      if (h > 0.0f) {
        ++lnh1;
        int b = static_cast<int>(h * 4.0f);
        b = (b < 0) ? 0 : (b > 255 ? 255 : b);
        atomicAdd(&hist1[b], 1);
      }
    }
  }
  if (lc0) atomicAdd(&s_c0, lc0);
  if (lc1) atomicAdd(&s_c1, lc1);
  if (lcut) atomicAdd(&s_cut_occ, lcut);
  if (lnh0) atomicAdd(&s_nh0, lnh0);
  if (lnh1) atomicAdd(&s_nh1, lnh1);
  __syncthreads();

  if (tid == 0) {
    SplitCutRes res{-1e30f, 0};
    if (static_cast<float>(s_c0) >= min_area && static_cast<float>(s_c1) >= min_area) {
      const float a0 = row_extrema_hull_pixel_area(xmin0, xmax0, hbox);
      const float a1 = row_extrema_hull_pixel_area(xmin1, xmax1, hbox);
      if (a0 >= min_area && a1 >= min_area) {
        const float saved = whole_area - (a0 + a1);
        const float h0 = hist_p95(hist0, s_nh0);
        const float h1 = hist_p95(hist1, s_nh1);
        const float dh = fabsf(h0 - h1);
        // Rank candidates only. The 3D model compares this cut against the unsplit blob.
        res.valid = 1;
        res.score = saved - 2.5f * static_cast<float>(s_cut_occ) + (dh >= 6.0f ? 35.0f : 0.0f);
      }
    }
    out[jid] = res;
  }
}

// ------------------------------------------------------------------
// 7. Union polygon signed distance (for sidecal.py _refine_pose_union)
// ------------------------------------------------------------------

__global__ void union_poly_signed_dist_kernel(const float* __restrict__ polys_xy,
                                              const int32_t* __restrict__ poly_offsets,
                                              int32_t n_polys,
                                              const float* __restrict__ query_xy,
                                              int32_t n_pts,
                                              float* __restrict__ out_min_dist) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_pts) return;
  const float qx = query_xy[2 * i + 0];
  const float qy = query_xy[2 * i + 1];
  float best = 1e30f;

  for (int p = 0; p < n_polys; ++p) {
    const int v0 = poly_offsets[p];
    const int v1 = poly_offsets[p + 1];
    const int H = v1 - v0;
    if (H < 3) {
      best = fminf(best, 0.0f);
      continue;
    }
    float cx = 0.0f, cy = 0.0f;
    for (int k = v0; k < v1; ++k) {
      cx += polys_xy[2 * k + 0];
      cy += polys_xy[2 * k + 1];
    }
    cx /= static_cast<float>(H);
    cy /= static_cast<float>(H);

    float d2_min = 1e30f;
    bool outside = false;
    for (int k = 0; k < H; ++k) {
      const int ia = v0 + k;
      const int ib = v0 + ((k + 1 == H) ? 0 : (k + 1));
      const float ax = polys_xy[2 * ia + 0], ay = polys_xy[2 * ia + 1];
      const float bx = polys_xy[2 * ib + 0], by = polys_xy[2 * ib + 1];
      const float abx = bx - ax, aby = by - ay;
      const float ab2 = fmaxf(abx * abx + aby * aby, 1e-12f);
      const float dx = qx - ax, dy = qy - ay;
      const float t = fminf(1.0f, fmaxf(0.0f, (dx * abx + dy * aby) / ab2));
      const float rx = dx - t * abx, ry = dy - t * aby;
      d2_min = fminf(d2_min, rx * rx + ry * ry);

      const float ln = sqrtf(ab2);
      float nx = aby / ln, ny = -abx / ln;
      if ((ax - cx) * nx + (ay - cy) * ny < 0.0f) {
        nx = -nx;
        ny = -ny;
      }
      if ((qx - ax) * nx + (qy - ay) * ny > 0.0f) outside = true;
    }
    const float d = sqrtf(d2_min);
    const float sd = outside ? d : -d;
    best = fminf(best, sd);
  }
  out_min_dist[i] = best;
}

}  // namespace
}  // namespace vision::gpu_fit

extern "C" {

int gpu_to_gantry_rise_ok(const uint16_t* depth, int32_t h, int32_t w,
                          float fx, float fy, float cx, float cy,
                          const float* he_3x4,
                          const float* terrain_z, int32_t ty, int32_t tx,
                          float terrain_x0, float terrain_y0, float cell,
                          const float* tray_4,
                          int32_t has_gripper, const float* gripper_xyzr,
                          const float* bg_depth, const uint8_t* ov_dil,
                          const float* ov_dmin, const float* ov_dmax,
                          float z_floor, float min_ray_adv,
                          float* out_pts, float* out_rise, uint8_t* out_ok) {
  using namespace vision::gpu_fit;
  if (!depth || !he_3x4 || !terrain_z || !out_pts || !out_rise || h <= 0 || w <= 0 || ty <= 0 || tx <= 0 ||
      !(cell > 0.0f) || !std::isfinite(cell) || !(fx > 0.0f) || !(fy > 0.0f)) {
    return -1;
  }

  std::lock_guard<std::mutex> lock(global_arena_mutex());
  MappedArena& arena = global_arena();
  if (!arena.ensure_stream()) return -2;

  const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const std::size_t nt = static_cast<std::size_t>(ty) * static_cast<std::size_t>(tx);
  const bool has_ov = (bg_depth && ov_dil && ov_dmin && ov_dmax);
  const bool write_ok = (out_ok != nullptr && tray_4 != nullptr);

  std::size_t bytes = 0;
  bytes = MappedArena::aligned_add(bytes, n * sizeof(uint16_t));
  bytes = MappedArena::aligned_add(bytes, nt * sizeof(float));
  if (has_ov) {
    bytes = MappedArena::aligned_add(bytes, n * sizeof(float));
    bytes = MappedArena::aligned_add(bytes, n * sizeof(uint8_t));
    bytes = MappedArena::aligned_add(bytes, n * sizeof(float));
    bytes = MappedArena::aligned_add(bytes, n * sizeof(float));
  }
  bytes = MappedArena::aligned_add(bytes, n * 3 * sizeof(float));
  bytes = MappedArena::aligned_add(bytes, n * sizeof(float));
  if (write_ok) bytes = MappedArena::aligned_add(bytes, n * sizeof(uint8_t));

  if (!arena.reserve(bytes + 4096)) return -3;
  arena.reset();

  const uint16_t* d_depth = arena.copy_in(depth, n);
  const float* d_tz = arena.copy_in(terrain_z, nt);
  const float* d_bg = has_ov ? arena.copy_in(bg_depth, n) : nullptr;
  const uint8_t* d_ov = has_ov ? arena.copy_in(ov_dil, n) : nullptr;
  const float* d_omin = has_ov ? arena.copy_in(ov_dmin, n) : nullptr;
  const float* d_omax = has_ov ? arena.copy_in(ov_dmax, n) : nullptr;
  float* d_pts = arena.alloc<float>(n * 3);
  float* d_rise = arena.alloc<float>(n);
  uint8_t* d_ok = write_ok ? arena.alloc<uint8_t>(n) : nullptr;

  GantryRiseParams p{};
  p.h = h;
  p.w = w;
  p.fx = fx;
  p.fy = fy;
  p.cx = cx;
  p.cy = cy;
  std::memcpy(p.he, he_3x4, 12 * sizeof(float));
  p.ty = ty;
  p.tx = tx;
  p.x0 = terrain_x0;
  p.y0 = terrain_y0;
  p.inv_cell = 1.0f / cell;
  if (tray_4) std::memcpy(p.tray, tray_4, 4 * sizeof(float));
  p.has_gripper = (has_gripper && gripper_xyzr) ? 1 : 0;
  if (p.has_gripper) {
    p.gx = gripper_xyzr[0];
    p.gy = gripper_xyzr[1];
    p.gz = gripper_xyzr[2];
    p.gr2 = gripper_xyzr[3] * gripper_xyzr[3];
  }
  p.has_overhang = has_ov ? 1 : 0;
  p.z_floor = z_floor;
  p.min_ray_adv = min_ray_adv;
  p.write_ok = write_ok ? 1 : 0;

  const dim3 blk(32, 8);
  const dim3 grd(grid_for(w, blk.x), grid_for(h, blk.y));
  to_gantry_rise_ok_kernel<<<grd, blk, 0, arena.stream()>>>(d_depth, d_tz, d_bg, d_ov, d_omin, d_omax, p,
                                                            d_pts, d_rise, d_ok);
  if (cudaGetLastError() != cudaSuccess) return -4;
  if (cudaStreamSynchronize(arena.stream()) != cudaSuccess) return -5;

  std::memcpy(out_pts, d_pts, n * 3 * sizeof(float));
  std::memcpy(out_rise, d_rise, n * sizeof(float));
  if (write_ok) std::memcpy(out_ok, d_ok, n * sizeof(uint8_t));
  return 0;
}

int gpu_shadow_free_fg(const uint8_t* img, const uint8_t* bg, int32_t h, int32_t w,
                       const float* bg_noise, const uint8_t* roi_mask, uint8_t* out_fg) {
  using namespace vision::gpu_fit;
  if (!img || !bg || !out_fg || h <= 0 || w <= 0) return -1;

  std::lock_guard<std::mutex> lock(global_arena_mutex());
  MappedArena& arena = global_arena();
  if (!arena.ensure_stream()) return -2;

  const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  std::size_t bytes = 0;
  bytes = MappedArena::aligned_add(bytes, n * 3);
  bytes = MappedArena::aligned_add(bytes, n * 3);
  if (bg_noise) bytes = MappedArena::aligned_add(bytes, n * sizeof(float));
  if (roi_mask) bytes = MappedArena::aligned_add(bytes, n);
  bytes = MappedArena::aligned_add(bytes, n);  // buf_a
  bytes = MappedArena::aligned_add(bytes, n);  // buf_b
  bytes = MappedArena::aligned_add(bytes, n);  // scratch

  if (!arena.reserve(bytes + 4096)) return -3;
  arena.reset();

  const uint8_t* d_img = arena.copy_in(img, n * 3);
  const uint8_t* d_bg = arena.copy_in(bg, n * 3);
  const float* d_noise = bg_noise ? arena.copy_in(bg_noise, n) : nullptr;
  const uint8_t* d_roi = roi_mask ? arena.copy_in(roi_mask, n) : nullptr;
  uint8_t* buf_a = arena.alloc<uint8_t>(n);
  uint8_t* buf_b = arena.alloc<uint8_t>(n);
  uint8_t* scratch = arena.alloc<uint8_t>(n);

  shadow_free_raw_kernel<<<grid_for(n, 256), 256, 0, arena.stream()>>>(d_img, d_bg, d_noise, d_roi,
                                                                       static_cast<int32_t>(n), buf_a);
  // Open 3x3: erode(1) -> dilate(1)
  launch_morph_op(buf_a, scratch, buf_b, h, w, 1, 0, arena.stream());
  launch_morph_op(buf_b, scratch, buf_a, h, w, 1, 1, arena.stream());
  // Close 5x5: dilate(2) -> erode(2)
  launch_morph_op(buf_a, scratch, buf_b, h, w, 2, 1, arena.stream());
  launch_morph_op(buf_b, scratch, buf_a, h, w, 2, 0, arena.stream());

  if (cudaGetLastError() != cudaSuccess) return -4;
  if (cudaStreamSynchronize(arena.stream()) != cudaSuccess) return -5;

  std::memcpy(out_fg, buf_a, n);
  return 0;
}

int gpu_ramp_drop_diff(const uint8_t* before_bgr, const uint8_t* after_bgr, const uint8_t* bg_bgr,
                       int32_t h, int32_t w, const float* bg_noise,
                       const uint8_t* tray_flat_mask, const uint8_t* ramp_mask, const uint8_t* hole_mask,
                       uint8_t* out_gone_m, int32_t* out_ramp_px, int32_t* out_hole_chg_px) {
  using namespace vision::gpu_fit;
  if (!before_bgr || !after_bgr || !bg_bgr || !tray_flat_mask || !ramp_mask || !hole_mask || !out_gone_m ||
      !out_ramp_px || !out_hole_chg_px || h <= 0 || w <= 0) {
    return -1;
  }

  std::lock_guard<std::mutex> lock(global_arena_mutex());
  MappedArena& arena = global_arena();
  if (!arena.ensure_stream()) return -2;

  const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  std::size_t bytes = 0;
  bytes = MappedArena::aligned_add(bytes, n * 3);  // before
  bytes = MappedArena::aligned_add(bytes, n * 3);  // after
  bytes = MappedArena::aligned_add(bytes, n * 3);  // bg
  if (bg_noise) bytes = MappedArena::aligned_add(bytes, n * sizeof(float));
  bytes = MappedArena::aligned_add(bytes, n * 3);  // 3 masks
  bytes = MappedArena::aligned_add(bytes, n * 4);  // fg_b, fg_a, tmp, scratch
  bytes = MappedArena::aligned_add(bytes, 2 * sizeof(int32_t));

  if (!arena.reserve(bytes + 4096)) return -3;
  arena.reset();

  const uint8_t* d_bef = arena.copy_in(before_bgr, n * 3);
  const uint8_t* d_aft = arena.copy_in(after_bgr, n * 3);
  const uint8_t* d_bg = arena.copy_in(bg_bgr, n * 3);
  const float* d_noise = bg_noise ? arena.copy_in(bg_noise, n) : nullptr;
  const uint8_t* d_flat = arena.copy_in(tray_flat_mask, n);
  const uint8_t* d_ramp = arena.copy_in(ramp_mask, n);
  const uint8_t* d_hole = arena.copy_in(hole_mask, n);
  uint8_t* fg_b = arena.alloc<uint8_t>(n);
  uint8_t* fg_a = arena.alloc<uint8_t>(n);
  uint8_t* tmp = arena.alloc<uint8_t>(n);
  uint8_t* scratch = arena.alloc<uint8_t>(n);
  int32_t* counters = arena.alloc<int32_t>(2);
  counters[0] = 0;
  counters[1] = 0;

  cudaStream_t st = arena.stream();
  // fg_before
  shadow_free_raw_kernel<<<grid_for(n, 256), 256, 0, st>>>(d_bef, d_bg, d_noise, nullptr, static_cast<int32_t>(n), fg_b);
  launch_morph_op(fg_b, scratch, tmp, h, w, 1, 0, st);
  launch_morph_op(tmp, scratch, fg_b, h, w, 1, 1, st);
  launch_morph_op(fg_b, scratch, tmp, h, w, 2, 1, st);
  launch_morph_op(tmp, scratch, fg_b, h, w, 2, 0, st);

  // fg_after
  shadow_free_raw_kernel<<<grid_for(n, 256), 256, 0, st>>>(d_aft, d_bg, d_noise, nullptr, static_cast<int32_t>(n), fg_a);
  launch_morph_op(fg_a, scratch, tmp, h, w, 1, 0, st);
  launch_morph_op(tmp, scratch, fg_a, h, w, 1, 1, st);
  launch_morph_op(fg_a, scratch, tmp, h, w, 2, 1, st);
  launch_morph_op(tmp, scratch, fg_a, h, w, 2, 0, st);

  // Combine: ramp_px, hole_chg_px, gone_raw -> tmp
  const unsigned combine_blocks = std::min<unsigned>(256u, grid_for(n, 256));
  ramp_drop_combine_kernel<<<combine_blocks, 256, 0, st>>>(fg_b, fg_a, d_bef, d_aft, d_flat, d_ramp, d_hole,
                                                           static_cast<int32_t>(n), tmp, counters);
  // Open 7x7 on gone_raw: erode(3) -> dilate(3)
  launch_morph_op(tmp, scratch, fg_b, h, w, 3, 0, st);
  launch_morph_op(fg_b, scratch, tmp, h, w, 3, 1, st);

  if (cudaGetLastError() != cudaSuccess) return -4;
  if (cudaStreamSynchronize(st) != cudaSuccess) return -5;

  *out_ramp_px = counters[0];
  *out_hole_chg_px = counters[1];
  std::memcpy(out_gone_m, tmp, n);
  return 0;
}

struct CachedRampDrop {
  std::mutex mu;
  int32_t h = 0, w = 0;
  int32_t rx0 = 0, ry0 = 0, rw = 0, rh = 0;
  std::size_t rn = 0;
  vision::gpu_fit::MappedArena arena;
  vision::gpu_fit::PrecompBg* d_bg_pre = nullptr;
  uint8_t* d_flat = nullptr;
  uint8_t* d_ramp = nullptr;
  uint8_t* d_hole = nullptr;
  uint8_t* d_bef = nullptr;
  uint8_t* d_aft = nullptr;
  uint8_t* fg_b = nullptr;
  uint8_t* fg_a = nullptr;
  uint8_t* tmp = nullptr;
  uint8_t* scratch = nullptr;
  int32_t* counters = nullptr;
};

void* gpu_ramp_drop_create(const uint8_t* bg_bgr, int32_t h, int32_t w, const float* bg_noise,
                           const uint8_t* tray_flat_mask, const uint8_t* ramp_mask, const uint8_t* hole_mask) {
  using namespace vision::gpu_fit;
  if (!bg_bgr || !tray_flat_mask || !ramp_mask || !hole_mask || h <= 0 || w <= 0) return nullptr;
  auto* ctx = new (std::nothrow) CachedRampDrop();
  if (!ctx) return nullptr;
  if (!ctx->arena.ensure_stream()) {
    delete ctx;
    return nullptr;
  }
  ctx->h = h;
  ctx->w = w;

  // Tight union bounding box of (tray_flat | ramp | hole), padded by 12 px (>= morph radius 6 + 3)
  int32_t ux0 = w, uy0 = h, ux1 = -1, uy1 = -1;
  for (int32_t y = 0; y < h; ++y) {
    const std::size_t off = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
    const uint8_t* fm = tray_flat_mask + off;
    const uint8_t* rm = ramp_mask + off;
    const uint8_t* hm = hole_mask + off;
    for (int32_t x = 0; x < w; ++x) {
      if (fm[x] || rm[x] || hm[x]) {
        if (x < ux0) ux0 = x;
        if (x > ux1) ux1 = x;
        if (y < uy0) uy0 = y;
        if (y > uy1) uy1 = y;
      }
    }
  }
  if (ux1 < ux0 || uy1 < uy0) {
    ctx->rn = 0;
    return ctx;
  }

  constexpr int32_t kPad = 12;
  ctx->rx0 = std::max<int32_t>(0, ux0 - kPad);
  ctx->ry0 = std::max<int32_t>(0, uy0 - kPad);
  const int32_t rx1 = std::min<int32_t>(w, ux1 + 1 + kPad);
  const int32_t ry1 = std::min<int32_t>(h, uy1 + 1 + kPad);
  ctx->rw = rx1 - ctx->rx0;
  ctx->rh = ry1 - ctx->ry0;
  ctx->rn = static_cast<std::size_t>(ctx->rw) * static_cast<std::size_t>(ctx->rh);
  const std::size_t rn = ctx->rn;

  // Allocate permanent ROI buffers (+ temporary noise buffer for one-time BG precomputation)
  std::size_t bytes = 0;
  bytes = MappedArena::aligned_add(bytes, rn * sizeof(PrecompBg));
  bytes = MappedArena::aligned_add(bytes, rn * 3);  // 3 ROI masks
  bytes = MappedArena::aligned_add(bytes, rn * 3);  // d_bef (also temp bg_bgr during init)
  bytes = MappedArena::aligned_add(bytes, rn * 3);  // d_aft
  bytes = MappedArena::aligned_add(bytes, rn * 4);  // fg_b, fg_a, tmp, scratch (also temp bg_noise during init)
  bytes = MappedArena::aligned_add(bytes, 2 * sizeof(int32_t));
  if (bg_noise) bytes = MappedArena::aligned_add(bytes, rn * sizeof(float));
  if (!ctx->arena.reserve(bytes + 4096)) {
    delete ctx;
    return nullptr;
  }
  ctx->arena.reset();
  ctx->d_bg_pre = ctx->arena.alloc<PrecompBg>(rn);
  ctx->d_flat = ctx->arena.alloc<uint8_t>(rn);
  ctx->d_ramp = ctx->arena.alloc<uint8_t>(rn);
  ctx->d_hole = ctx->arena.alloc<uint8_t>(rn);
  ctx->d_bef = ctx->arena.alloc<uint8_t>(rn * 3);
  ctx->d_aft = ctx->arena.alloc<uint8_t>(rn * 3);
  ctx->fg_b = ctx->arena.alloc<uint8_t>(rn);
  ctx->fg_a = ctx->arena.alloc<uint8_t>(rn);
  ctx->tmp = ctx->arena.alloc<uint8_t>(rn);
  ctx->scratch = ctx->arena.alloc<uint8_t>(rn);
  ctx->counters = ctx->arena.alloc<int32_t>(2);
  float* d_noise_tmp = bg_noise ? ctx->arena.alloc<float>(rn) : nullptr;

  // Pack ROI rows of static BG, masks, and optional noise
  const std::size_t rw_u = static_cast<std::size_t>(ctx->rw);
  const std::size_t w_u = static_cast<std::size_t>(w);
  for (int32_t y = 0; y < ctx->rh; ++y) {
    const std::size_t src_off = static_cast<std::size_t>(ctx->ry0 + y) * w_u + static_cast<std::size_t>(ctx->rx0);
    const std::size_t dst_off = static_cast<std::size_t>(y) * rw_u;
    std::memcpy(ctx->d_bef + dst_off * 3, bg_bgr + src_off * 3, rw_u * 3);
    std::memcpy(ctx->d_flat + dst_off, tray_flat_mask + src_off, rw_u);
    std::memcpy(ctx->d_ramp + dst_off, ramp_mask + src_off, rw_u);
    std::memcpy(ctx->d_hole + dst_off, hole_mask + src_off, rw_u);
    if (d_noise_tmp) std::memcpy(d_noise_tmp + dst_off, bg_noise + src_off, rw_u * sizeof(float));
  }

  cudaStream_t st = ctx->arena.stream();
  precompute_bg_kernel<<<grid_for(rn, 256), 256, 0, st>>>(ctx->d_bef, d_noise_tmp, static_cast<int32_t>(rn),
                                                          ctx->d_bg_pre);
  if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
    cudaGetLastError();
    delete ctx;
    return nullptr;
  }
  return ctx;
}

int gpu_ramp_drop_run(void* handle, const uint8_t* before_bgr, const uint8_t* after_bgr,
                      uint8_t* out_gone_m, int32_t* out_ramp_px, int32_t* out_hole_chg_px) {
  using namespace vision::gpu_fit;
  auto* ctx = static_cast<CachedRampDrop*>(handle);
  if (!ctx || !before_bgr || !after_bgr || !out_gone_m || !out_ramp_px || !out_hole_chg_px) return -1;
  std::lock_guard<std::mutex> lk(ctx->mu);

  const std::size_t w_u = static_cast<std::size_t>(ctx->w);
  const std::size_t h_u = static_cast<std::size_t>(ctx->h);
  if (ctx->rn == 0) {
    std::memset(out_gone_m, 0, w_u * h_u);
    *out_ramp_px = 0;
    *out_hole_chg_px = 0;
    return 0;
  }

  const std::size_t rw_u = static_cast<std::size_t>(ctx->rw);
  const std::size_t row_bgr = rw_u * 3;
  for (int32_t y = 0; y < ctx->rh; ++y) {
    const std::size_t src_off = (static_cast<std::size_t>(ctx->ry0 + y) * w_u + static_cast<std::size_t>(ctx->rx0)) * 3;
    const std::size_t dst_off = static_cast<std::size_t>(y) * row_bgr;
    std::memcpy(ctx->d_bef + dst_off, before_bgr + src_off, row_bgr);
    std::memcpy(ctx->d_aft + dst_off, after_bgr + src_off, row_bgr);
  }
  ctx->counters[0] = 0;
  ctx->counters[1] = 0;

  cudaStream_t st = ctx->arena.stream();
  const int32_t rh = ctx->rh, rw = ctx->rw;
  const std::size_t rn = ctx->rn;
  shadow_free_pair_precomp_kernel<<<grid_for(rn, 256), 256, 0, st>>>(
      ctx->d_bef, ctx->d_aft, ctx->d_bg_pre, static_cast<int32_t>(rn), ctx->fg_b, ctx->fg_a);
  launch_morph_op(ctx->fg_b, ctx->scratch, ctx->tmp, rh, rw, 1, 0, st);
  launch_morph_op(ctx->tmp, ctx->scratch, ctx->fg_b, rh, rw, 1, 1, st);
  launch_morph_op(ctx->fg_b, ctx->scratch, ctx->tmp, rh, rw, 2, 1, st);
  launch_morph_op(ctx->tmp, ctx->scratch, ctx->fg_b, rh, rw, 2, 0, st);

  launch_morph_op(ctx->fg_a, ctx->scratch, ctx->tmp, rh, rw, 1, 0, st);
  launch_morph_op(ctx->tmp, ctx->scratch, ctx->fg_a, rh, rw, 1, 1, st);
  launch_morph_op(ctx->fg_a, ctx->scratch, ctx->tmp, rh, rw, 2, 1, st);
  launch_morph_op(ctx->tmp, ctx->scratch, ctx->fg_a, rh, rw, 2, 0, st);

  const unsigned combine_blocks = std::min<unsigned>(256u, grid_for(rn, 256));
  ramp_drop_combine_kernel<<<combine_blocks, 256, 0, st>>>(
      ctx->fg_b, ctx->fg_a, ctx->d_bef, ctx->d_aft, ctx->d_flat, ctx->d_ramp, ctx->d_hole,
      static_cast<int32_t>(rn), ctx->tmp, ctx->counters);
  launch_morph_op(ctx->tmp, ctx->scratch, ctx->fg_b, rh, rw, 3, 0, st);
  launch_morph_op(ctx->fg_b, ctx->scratch, ctx->tmp, rh, rw, 3, 1, st);

  if (cudaGetLastError() != cudaSuccess) return -4;
  if (cudaStreamSynchronize(st) != cudaSuccess) return -5;

  *out_ramp_px = ctx->counters[0];
  *out_hole_chg_px = ctx->counters[1];

  // Copy ROI gone_m back and zero outside regions (exact full-frame equivalence)
  if (ctx->ry0 > 0) std::memset(out_gone_m, 0, static_cast<std::size_t>(ctx->ry0) * w_u);
  const int32_t ry1 = ctx->ry0 + ctx->rh;
  const int32_t rx1 = ctx->rx0 + ctx->rw;
  const std::size_t left_z = static_cast<std::size_t>(ctx->rx0);
  const std::size_t right_z = static_cast<std::size_t>(ctx->w - rx1);
  for (int32_t y = 0; y < ctx->rh; ++y) {
    uint8_t* dst_row = out_gone_m + static_cast<std::size_t>(ctx->ry0 + y) * w_u;
    if (left_z) std::memset(dst_row, 0, left_z);
    std::memcpy(dst_row + left_z, ctx->tmp + static_cast<std::size_t>(y) * rw_u, rw_u);
    if (right_z) std::memset(dst_row + left_z + rw_u, 0, right_z);
  }
  if (ry1 < ctx->h) {
    std::memset(out_gone_m + static_cast<std::size_t>(ry1) * w_u, 0, static_cast<std::size_t>(ctx->h - ry1) * w_u);
  }
  return 0;
}

void gpu_ramp_drop_destroy(void* handle) {
  delete static_cast<CachedRampDrop*>(handle);
}

int gpu_bgr_to_lab_u8(const uint8_t* bgr, int32_t h, int32_t w, uint8_t* out_lab) {
  using namespace vision::gpu_fit;
  if (!bgr || !out_lab || h <= 0 || w <= 0) return -1;

  std::lock_guard<std::mutex> lock(global_arena_mutex());
  MappedArena& arena = global_arena();
  if (!arena.ensure_stream()) return -2;

  const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const std::size_t bytes = MappedArena::aligned_add(MappedArena::aligned_add(0, n * 3), n * 3);
  if (!arena.reserve(bytes + 4096)) return -3;
  arena.reset();

  const uint8_t* d_bgr = arena.copy_in(bgr, n * 3);
  uint8_t* d_lab = arena.alloc<uint8_t>(n * 3);
  bgr_to_lab_u8_kernel<<<grid_for(n, 256), 256, 0, arena.stream()>>>(d_bgr, static_cast<int32_t>(n), d_lab);
  if (cudaGetLastError() != cudaSuccess) return -4;
  if (cudaStreamSynchronize(arena.stream()) != cudaSuccess) return -5;

  std::memcpy(out_lab, d_lab, n * 3);
  return 0;
}

int gpu_gmm_score_lab_u8(const uint8_t* lab_u8, int32_t h, int32_t w,
                         const GpuGauss3* mix_b, int32_t nb,
                         const GpuGauss3* mix_t, int32_t nt,
                         float max_m2_b, uint8_t* out_mask) {
  using namespace vision::gpu_fit;
  if (!lab_u8 || !mix_b || !mix_t || !out_mask || h <= 0 || w <= 0 ||
      nb <= 0 || nt <= 0 || nb > kGmmMaxModes || nt > kGmmMaxModes) {
    return -1;
  }

  std::lock_guard<std::mutex> lock(global_arena_mutex());
  MappedArena& arena = global_arena();
  if (!arena.ensure_stream()) return -2;

  const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const std::size_t bytes = MappedArena::aligned_add(MappedArena::aligned_add(0, n * 3), n);
  if (!arena.reserve(bytes + 4096)) return -3;
  arena.reset();

  const uint8_t* d_lab = arena.copy_in(lab_u8, n * 3);
  uint8_t* d_out = arena.alloc<uint8_t>(n);

  GmmParams p{};
  std::memcpy(p.mix_b, mix_b, static_cast<std::size_t>(nb) * sizeof(GpuGauss3));
  std::memcpy(p.mix_t, mix_t, static_cast<std::size_t>(nt) * sizeof(GpuGauss3));
  p.nb = nb;
  p.nt = nt;
  p.max_m2_b = max_m2_b;
  p.n = static_cast<int32_t>(n);

  gmm_score_lab_u8_kernel<<<grid_for(n, 256), 256, 0, arena.stream()>>>(d_lab, p, d_out);
  if (cudaGetLastError() != cudaSuccess) return -4;
  if (cudaStreamSynchronize(arena.stream()) != cudaSuccess) return -5;

  std::memcpy(out_mask, d_out, n);
  return 0;
}

int gpu_split_convex_xy_best(const int32_t* pts_xy, const float* pts_h, int32_t n_pts,
                             float whole_area, float solidity, float min_area,
                             float* out_nx, float* out_ny, float* out_t, float* out_score) {
  using namespace vision::gpu_fit;
  if (!pts_xy || !pts_h || n_pts < 2 || !out_nx || !out_ny || !out_t || !out_score) return -1;

  int32_t y_min = pts_xy[1], y_max = pts_xy[1];
  for (int32_t i = 1; i < n_pts; ++i) {
    const int32_t y = pts_xy[2 * i + 1];
    if (y < y_min) y_min = y;
    if (y > y_max) y_max = y;
  }
  const int32_t hbox = y_max - y_min + 1;
  if (hbox <= 0 || hbox > MAX_HBOX) return -2;  // caller falls back to CPU

  // Generate exact same (angle, t) candidates as blocks3d.py split_convex_xy
  std::vector<SplitCutJob> jobs;
  jobs.reserve(36 * 40);
  constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
  for (int deg = 0; deg < 180; deg += 5) {
    const float nx = static_cast<float>(std::cos(deg * kDeg2Rad));
    const float ny = static_cast<float>(std::sin(deg * kDeg2Rad));
    float pmin = 1e30f, pmax = -1e30f;
    for (int32_t i = 0; i < n_pts; ++i) {
      const float pr = static_cast<float>(pts_xy[2 * i]) * nx + static_cast<float>(pts_xy[2 * i + 1]) * ny;
      if (pr < pmin) pmin = pr;
      if (pr > pmax) pmax = pr;
    }
    if (pmax - pmin < 24.0f) continue;
    const int n_t = std::max(5, static_cast<int>((pmax - pmin - 24.0f) / 2.0f));
    const float t0 = pmin + 12.0f;
    const float t1 = pmax - 12.0f;
    for (int k = 0; k < n_t; ++k) {
      const float frac = (n_t > 1) ? (static_cast<float>(k) / static_cast<float>(n_t - 1)) : 0.0f;
      jobs.push_back({nx, ny, t0 + frac * (t1 - t0)});
    }
  }
  if (jobs.empty()) return 0;

  std::lock_guard<std::mutex> lock(global_arena_mutex());
  MappedArena& arena = global_arena();
  if (!arena.ensure_stream()) return -3;

  const std::size_t nj = jobs.size();
  std::size_t bytes = 0;
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(n_pts) * 2 * sizeof(int32_t));
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(n_pts) * sizeof(float));
  bytes = MappedArena::aligned_add(bytes, nj * sizeof(SplitCutJob));
  bytes = MappedArena::aligned_add(bytes, nj * sizeof(SplitCutRes));

  if (!arena.reserve(bytes + 4096)) return -4;
  arena.reset();

  const int32_t* d_xy = arena.copy_in(pts_xy, static_cast<std::size_t>(n_pts) * 2);
  const float* d_h = arena.copy_in(pts_h, static_cast<std::size_t>(n_pts));
  const SplitCutJob* d_jobs = arena.copy_in(jobs.data(), nj);
  SplitCutRes* d_res = arena.alloc<SplitCutRes>(nj);

  split_convex_xy_kernel<<<static_cast<unsigned>(nj), 128, 0, arena.stream()>>>(
      d_xy, d_h, n_pts, y_min, hbox, whole_area, solidity, min_area, d_jobs, static_cast<int32_t>(nj), d_res);
  if (cudaGetLastError() != cudaSuccess) return -5;
  if (cudaStreamSynchronize(arena.stream()) != cudaSuccess) return -6;

  int best_idx = -1;
  float best_score = -1e30f;
  for (std::size_t i = 0; i < nj; ++i) {
    if (d_res[i].valid && (best_idx < 0 || d_res[i].score > best_score)) {
      best_score = d_res[i].score;
      best_idx = static_cast<int>(i);
    }
  }
  if (best_idx < 0) return 0;
  *out_nx = jobs[best_idx].nx;
  *out_ny = jobs[best_idx].ny;
  *out_t = jobs[best_idx].t;
  *out_score = best_score;
  return 1;
}

int gpu_union_poly_signed_dist(const float* polys_xy, const int32_t* poly_offsets, int32_t n_polys,
                               const float* query_xy, int32_t n_pts, float* out_min_dist) {
  using namespace vision::gpu_fit;
  if (!polys_xy || !poly_offsets || n_polys <= 0 || !query_xy || n_pts <= 0 || !out_min_dist) return -1;
  if (poly_offsets[0] < 0) return -1;
  for (int32_t p = 0; p < n_polys; ++p) {
    if (poly_offsets[p + 1] < poly_offsets[p]) return -1;
  }
  const int32_t total_verts = poly_offsets[n_polys];
  if (total_verts <= 0) return -1;

  std::lock_guard<std::mutex> lock(global_arena_mutex());
  MappedArena& arena = global_arena();
  if (!arena.ensure_stream()) return -2;

  std::size_t bytes = 0;
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(total_verts) * 2 * sizeof(float));
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(n_polys + 1) * sizeof(int32_t));
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(n_pts) * 2 * sizeof(float));
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(n_pts) * sizeof(float));

  if (!arena.reserve(bytes + 4096)) return -3;
  arena.reset();

  const float* d_polys = arena.copy_in(polys_xy, static_cast<std::size_t>(total_verts) * 2);
  const int32_t* d_offs = arena.copy_in(poly_offsets, static_cast<std::size_t>(n_polys + 1));
  const float* d_q = arena.copy_in(query_xy, static_cast<std::size_t>(n_pts) * 2);
  float* d_out = arena.alloc<float>(static_cast<std::size_t>(n_pts));

  union_poly_signed_dist_kernel<<<grid_for(n_pts, 256), 256, 0, arena.stream()>>>(d_polys, d_offs, n_polys, d_q, n_pts,
                                                                                  d_out);
  if (cudaGetLastError() != cudaSuccess) return -4;
  if (cudaStreamSynchronize(arena.stream()) != cudaSuccess) return -5;

  std::memcpy(out_min_dist, d_out, static_cast<std::size_t>(n_pts) * sizeof(float));
  return 0;
}

}  // extern "C"
