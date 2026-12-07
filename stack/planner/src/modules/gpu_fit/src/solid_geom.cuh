#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "vision/gpu_fit/solid_fit.h"

namespace vision::gpu_fit::dev {

static constexpr int MAX_M = 26;
static constexpr int MAX_K = 48;
static constexpr int MAX_HULL = 48;
static constexpr float kPi = 3.14159265358979323846f;
static constexpr float kHuber = 1.5f;
static constexpr float kMinDim = 10.0f;
static constexpr float kMaxDim = 62.0f;
static constexpr float kCreaseWeight = 45.0f;

struct SolidData {
  int M;
  int K;
  float Nx[MAX_M], Ny[MAX_M], Nz[MAX_M], d[MAX_M];
  float Vx[MAX_K], Vy[MAX_K], Vz[MAX_K];
};

struct Hull2D {
  int H;
  float px[MAX_HULL];
  float py[MAX_HULL];
  float nx[MAX_HULL];
  float ny[MAX_HULL];
  float off[MAX_HULL];
  float abx[MAX_HULL];
  float aby[MAX_HULL];
  float inv_ab2[MAX_HULL];
  float inv_ln[MAX_HULL];
  float cum[MAX_HULL + 1];
};

__device__ __forceinline__ float robust_huber(float r) {
  const float u = r * (1.0f / kHuber);
  return r * rsqrtf(0.5f * (sqrtf(1.0f + u * u) + 1.0f));
}

__device__ __forceinline__ void solid_center_and_ground(SolidData& s) {
  float xmin = s.Vx[0], xmax = s.Vx[0];
  float ymin = s.Vy[0], ymax = s.Vy[0];
  float zmin = s.Vz[0];
  for (int i = 1; i < s.K; ++i) {
    xmin = fminf(xmin, s.Vx[i]);
    xmax = fmaxf(xmax, s.Vx[i]);
    ymin = fminf(ymin, s.Vy[i]);
    ymax = fmaxf(ymax, s.Vy[i]);
    zmin = fminf(zmin, s.Vz[i]);
  }
  const float sx = -0.5f * (xmax + xmin);
  const float sy = -0.5f * (ymax + ymin);
  const float sz = -zmin;
  for (int i = 0; i < s.K; ++i) {
    s.Vx[i] += sx;
    s.Vy[i] += sy;
    s.Vz[i] += sz;
  }
  for (int m = 0; m < s.M; ++m) {
    s.d[m] += s.Nx[m] * sx + s.Ny[m] * sy + s.Nz[m] * sz;
  }
}

__device__ __forceinline__ void solid_rotate(SolidData& s, const float R[9]) {
  for (int m = 0; m < s.M; ++m) {
    const float nx = s.Nx[m], ny = s.Ny[m], nz = s.Nz[m];
    s.Nx[m] = R[0] * nx + R[1] * ny + R[2] * nz;
    s.Ny[m] = R[3] * nx + R[4] * ny + R[5] * nz;
    s.Nz[m] = R[6] * nx + R[7] * ny + R[8] * nz;
  }
  for (int k = 0; k < s.K; ++k) {
    const float vx = s.Vx[k], vy = s.Vy[k], vz = s.Vz[k];
    s.Vx[k] = R[0] * vx + R[1] * vy + R[2] * vz;
    s.Vy[k] = R[3] * vx + R[4] * vy + R[5] * vz;
    s.Vz[k] = R[6] * vx + R[7] * vy + R[8] * vz;
  }
  solid_center_and_ground(s);
}

__device__ inline void make_solid(int kind, int pose, const float prm[3], SolidData& s) {
  if (kind == GPU_KIND_BOX) {
    const float L = prm[0], W = prm[1], H = prm[2];
    const float hL = 0.5f * L, hW = 0.5f * W;
    s.M = 6;
    s.K = 8;
    const float nx[6] = {1, -1, 0, 0, 0, 0};
    const float ny[6] = {0, 0, 1, -1, 0, 0};
    const float nz[6] = {0, 0, 0, 0, 1, -1};
    const float dd[6] = {hL, hL, hW, hW, H, 0.0f};
    for (int m = 0; m < 6; ++m) {
      s.Nx[m] = nx[m];
      s.Ny[m] = ny[m];
      s.Nz[m] = nz[m];
      s.d[m] = dd[m];
    }
    int idx = 0;
    for (int sx = -1; sx <= 1; sx += 2) {
      for (int sy = -1; sy <= 1; sy += 2) {
        s.Vx[idx] = sx * hL;
        s.Vy[idx] = sy * hW;
        s.Vz[idx] = 0.0f;
        ++idx;
        s.Vx[idx] = sx * hL;
        s.Vy[idx] = sy * hW;
        s.Vz[idx] = H;
        ++idx;
      }
    }
    return;
  }

  if (kind >= GPU_KIND_PRISM3 && kind <= GPU_KIND_CYLINDER) {
    const int n = (kind == GPU_KIND_PRISM3) ? 3 : (kind == GPU_KIND_PRISM5 ? 5 : (kind == GPU_KIND_PRISM6 ? 6 : 24));
    const float size = prm[0];
    const float length = prm[1];
    const float side = (kind == GPU_KIND_CYLINDER) ? (size * sinf(kPi / 24.0f)) : size;
    const float r = side / (2.0f * sinf(kPi / static_cast<float>(n)));
    const float a0 = -0.5f * kPi - kPi / static_cast<float>(n);
    const float da = (2.0f * kPi) / static_cast<float>(n);
    float px[24], py[24];
    for (int i = 0; i < n; ++i) {
      const float a = a0 + da * static_cast<float>(i);
      px[i] = r * cosf(a);
      py[i] = r * sinf(a);
    }
    s.M = 2 + n;
    s.K = 2 * n;
    const float hL = 0.5f * length;
    s.Nx[0] = 1.0f;
    s.Ny[0] = 0.0f;
    s.Nz[0] = 0.0f;
    s.d[0] = hL;
    s.Nx[1] = -1.0f;
    s.Ny[1] = 0.0f;
    s.Nz[1] = 0.0f;
    s.d[1] = hL;
    for (int i = 0; i < n; ++i) {
      const int j = (i + 1 == n) ? 0 : (i + 1);
      const float ex = px[j] - px[i];
      const float ey = py[j] - py[i];
      const float inv_l = rsqrtf(ex * ex + ey * ey);
      const float n0 = ey * inv_l;
      const float n1 = -ex * inv_l;
      s.Nx[2 + i] = 0.0f;
      s.Ny[2 + i] = n0;
      s.Nz[2 + i] = n1;
      s.d[2 + i] = n0 * px[i] + n1 * py[i];
    }
    for (int i = 0; i < n; ++i) {
      s.Vx[i] = -hL;
      s.Vy[i] = px[i];
      s.Vz[i] = py[i];
      s.Vx[n + i] = hL;
      s.Vy[n + i] = px[i];
      s.Vz[n + i] = py[i];
    }
    solid_center_and_ground(s);
    if (pose == 0) {  // "立": STAND = [[0,0,-1],[0,1,0],[1,0,0]]
      const float R[9] = {0, 0, -1, 0, 1, 0, 1, 0, 0};
      solid_rotate(s, R);
    }
    return;
  }

  // Pyramids / Cone (kind 5, 6, 7)
  const int n = (kind == GPU_KIND_PYRAMID3) ? 3 : (kind == GPU_KIND_PYRAMID4 ? 4 : 24);
  const float size = prm[0];
  const float h = prm[1];
  const float side = (kind == GPU_KIND_CONE) ? (size * sinf(kPi / 24.0f)) : size;
  const float r = side / (2.0f * sinf(kPi / static_cast<float>(n)));
  const float a0 = -0.5f * kPi - kPi / static_cast<float>(n);
  const float da = (2.0f * kPi) / static_cast<float>(n);
  s.M = 1 + n;
  s.K = n + 1;
  for (int i = 0; i < n; ++i) {
    const float a = a0 + da * static_cast<float>(i);
    s.Vx[i] = r * cosf(a);
    s.Vy[i] = r * sinf(a);
    s.Vz[i] = 0.0f;
  }
  s.Vx[n] = 0.0f;
  s.Vy[n] = 0.0f;
  s.Vz[n] = h;
  s.Nx[0] = 0.0f;
  s.Ny[0] = 0.0f;
  s.Nz[0] = -1.0f;
  s.d[0] = 0.0f;
  for (int i = 0; i < n; ++i) {
    const int j = (i + 1 == n) ? 0 : (i + 1);
    const float px = s.Vx[i], py = s.Vy[i], pz = 0.0f;
    const float qx = s.Vx[j], qy = s.Vy[j], qz = 0.0f;
    const float ux = qx - px, uy = qy - py, uz = qz - pz;
    const float vx = -px, vy = -py, vz = h - pz;
    float nx = uy * vz - uz * vy;
    float ny = uz * vx - ux * vz;
    float nz = ux * vy - uy * vx;
    const float inv_l = rsqrtf(nx * nx + ny * ny + nz * nz);
    nx *= inv_l;
    ny *= inv_l;
    nz *= inv_l;
    if (nx * px + ny * py + nz * (pz - 0.25f * h) < 0.0f) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }
    s.Nx[1 + i] = nx;
    s.Ny[1 + i] = ny;
    s.Nz[1 + i] = nz;
    s.d[1 + i] = nx * px + ny * py + nz * pz;
  }
  solid_center_and_ground(s);
  if (pose == 1) {  // "侧": rot_to_down(s.N[1])
    const float ax = s.Nx[1], ay = s.Ny[1], az = s.Nz[1];
    const float al = rsqrtf(ax * ax + ay * ay + az * az);
    const float ux = ax * al, uy = ay * al, uz = az * al;
    // b = (0, 0, -1), v = a x b = (-uy, ux, 0), c = a . b = -uz
    const float vx = -uy, vy = ux;
    const float c = -uz;
    const float vnorm2 = vx * vx + vy * vy;
    float R[9];
    if (vnorm2 < 1e-16f) {
      if (c > 0.0f) {
        R[0] = 1; R[1] = 0; R[2] = 0;
        R[3] = 0; R[4] = 1; R[5] = 0;
        R[6] = 0; R[7] = 0; R[8] = 1;
      } else {
        R[0] = 1; R[1] = 0; R[2] = 0;
        R[3] = 0; R[4] = -1; R[5] = 0;
        R[6] = 0; R[7] = 0; R[8] = -1;
      }
    } else {
      const float inv1c = 1.0f / (1.0f + c);
      // vx_mat = [[0, -vz, vy], [vz, 0, -vx], [-vy, vx, 0]] with vz=0:
      // [[0, 0, vy], [0, 0, -vx], [-vy, vx, 0]]
      // vx_mat^2 = [[-vy^2, vx*vy, 0], [vx*vy, -vx^2, 0], [0, 0, -(vx^2+vy^2)]]
      R[0] = 1.0f - vy * vy * inv1c;
      R[1] = (vx * vy) * inv1c;
      R[2] = vy;
      R[3] = (vx * vy) * inv1c;
      R[4] = 1.0f - vx * vx * inv1c;
      R[5] = -vx;
      R[6] = -vy;
      R[7] = vx;
      R[8] = 1.0f - vnorm2 * inv1c;
    }
    solid_rotate(s, R);
  }
}

__device__ __forceinline__ float cross2d(float ox, float oy, float ax, float ay, float bx, float by) {
  return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox);
}

// Andrew's monotone chain 2D convex hull on <= 48 points -> CCW polygon + edge precomputation
__device__ inline void build_hull_2d(const float* in_x, const float* in_y, int K, Hull2D& h) {
  float sx[MAX_K], sy[MAX_K];
  const int n = K > MAX_K ? MAX_K : K;
  for (int i = 0; i < n; ++i) {
    sx[i] = in_x[i];
    sy[i] = in_y[i];
  }
  // Insertion sort lexicographically by (x, y)
  for (int i = 1; i < n; ++i) {
    const float kx = sx[i], ky = sy[i];
    int j = i - 1;
    while (j >= 0 && (sx[j] > kx || (sx[j] == kx && sy[j] > ky))) {
      sx[j + 1] = sx[j];
      sy[j + 1] = sy[j];
      --j;
    }
    sx[j + 1] = kx;
    sy[j + 1] = ky;
  }
  // Deduplicate nearly identical points
  int m = 0;
  for (int i = 0; i < n; ++i) {
    if (m == 0 || fabsf(sx[i] - sx[m - 1]) > 1e-5f || fabsf(sy[i] - sy[m - 1]) > 1e-5f) {
      sx[m] = sx[i];
      sy[m] = sy[i];
      ++m;
    }
  }
  if (m < 3) {
    h.H = m;
    for (int i = 0; i < m; ++i) {
      h.px[i] = sx[i];
      h.py[i] = sy[i];
    }
    h.cum[0] = 0.0f;
    for (int i = 1; i <= m; ++i) h.cum[i] = 0.0f;
    return;
  }
  float hx[MAX_HULL + 2], hy[MAX_HULL + 2];
  int k = 0;
  for (int i = 0; i < m; ++i) {
    while (k >= 2 && cross2d(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], sx[i], sy[i]) <= 0.0f) --k;
    hx[k] = sx[i];
    hy[k] = sy[i];
    ++k;
  }
  const int t = k + 1;
  for (int i = m - 2; i >= 0; --i) {
    while (k >= t && cross2d(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], sx[i], sy[i]) <= 0.0f) --k;
    hx[k] = sx[i];
    hy[k] = sy[i];
    ++k;
  }
  const int H = (k - 1 > MAX_HULL) ? MAX_HULL : (k - 1);
  h.H = H;
  // Canonicalize starting vertex to rightmost (max x, tie-break max y) to match OpenCV convexHull
  int start_v = 0;
  for (int i = 1; i < H; ++i) {
    if (hx[i] > hx[start_v] || (hx[i] == hx[start_v] && hy[i] > hy[start_v])) start_v = i;
  }
  float cx = 0.0f, cy = 0.0f;
  for (int i = 0; i < H; ++i) {
    const int src = (i + start_v >= H) ? (i + start_v - H) : (i + start_v);
    h.px[i] = hx[src];
    h.py[i] = hy[src];
    cx += h.px[i];
    cy += h.py[i];
  }
  if (H > 0) {
    cx /= static_cast<float>(H);
    cy /= static_cast<float>(H);
  }
  h.cum[0] = 0.0f;
  for (int i = 0; i < H; ++i) {
    const int j = (i + 1 == H) ? 0 : (i + 1);
    const float abx = h.px[j] - h.px[i];
    const float aby = h.py[j] - h.py[i];
    const float ab2 = fmaxf(abx * abx + aby * aby, 1e-12f);
    const float ln = sqrtf(ab2);
    h.abx[i] = abx;
    h.aby[i] = aby;
    h.inv_ab2[i] = 1.0f / ab2;
    h.inv_ln[i] = 1.0f / fmaxf(ln, 1e-9f);
    h.cum[i + 1] = h.cum[i] + ln;
    float nx = aby / ln;
    float ny = -abx / ln;
    if ((h.px[i] - cx) * nx + (h.py[i] - cy) * ny < 0.0f) {
      nx = -nx;
      ny = -ny;
    }
    h.nx[i] = nx;
    h.ny[i] = ny;
    h.off[i] = h.px[i] * nx + h.py[i] * ny;
  }
}

// Rotate cyclic hull vertices so vertex 0 is closest to (ref_x, ref_y), preventing
// finite-difference Jacobian discontinuities when two vertices swap lexicographic order.
__device__ inline void align_hull_start(Hull2D& h, float ref_x, float ref_y) {
  const int H = h.H;
  if (H < 3) return;
  int best = 0;
  float best_d2 = 1e30f;
  for (int i = 0; i < H; ++i) {
    const float dx = h.px[i] - ref_x;
    const float dy = h.py[i] - ref_y;
    const float d2 = dx * dx + dy * dy;
    if (d2 < best_d2) {
      best_d2 = d2;
      best = i;
    }
  }
  if (best == 0) return;
  float t_px[MAX_HULL], t_py[MAX_HULL], t_nx[MAX_HULL], t_ny[MAX_HULL], t_off[MAX_HULL];
  float t_abx[MAX_HULL], t_aby[MAX_HULL], t_iab2[MAX_HULL], t_iln[MAX_HULL];
  for (int i = 0; i < H; ++i) {
    const int src = (i + best >= H) ? (i + best - H) : (i + best);
    t_px[i] = h.px[src];
    t_py[i] = h.py[src];
    t_nx[i] = h.nx[src];
    t_ny[i] = h.ny[src];
    t_off[i] = h.off[src];
    t_abx[i] = h.abx[src];
    t_aby[i] = h.aby[src];
    t_iab2[i] = h.inv_ab2[src];
    t_iln[i] = h.inv_ln[src];
  }
  h.cum[0] = 0.0f;
  for (int i = 0; i < H; ++i) {
    h.px[i] = t_px[i];
    h.py[i] = t_py[i];
    h.nx[i] = t_nx[i];
    h.ny[i] = t_ny[i];
    h.off[i] = t_off[i];
    h.abx[i] = t_abx[i];
    h.aby[i] = t_aby[i];
    h.inv_ab2[i] = t_iab2[i];
    h.inv_ln[i] = t_iln[i];
    h.cum[i + 1] = h.cum[i] + hypotf(t_abx[i], t_aby[i]);
  }
}

__device__ inline float hull_area_xy(const float* in_x, const float* in_y, int K) {
  float sx[MAX_K], sy[MAX_K];
  const int n = K > MAX_K ? MAX_K : K;
  for (int i = 0; i < n; ++i) {
    sx[i] = in_x[i];
    sy[i] = in_y[i];
  }
  for (int i = 1; i < n; ++i) {
    const float kx = sx[i], ky = sy[i];
    int j = i - 1;
    while (j >= 0 && (sx[j] > kx || (sx[j] == kx && sy[j] > ky))) {
      sx[j + 1] = sx[j];
      sy[j + 1] = sy[j];
      --j;
    }
    sx[j + 1] = kx;
    sy[j + 1] = ky;
  }
  int m = 0;
  for (int i = 0; i < n; ++i) {
    if (m == 0 || fabsf(sx[i] - sx[m - 1]) > 1e-5f || fabsf(sy[i] - sy[m - 1]) > 1e-5f) {
      sx[m] = sx[i];
      sy[m] = sy[i];
      ++m;
    }
  }
  if (m < 3) return 0.0f;
  float hx[MAX_HULL + 2], hy[MAX_HULL + 2];
  int k = 0;
  for (int i = 0; i < m; ++i) {
    while (k >= 2 && cross2d(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], sx[i], sy[i]) <= 0.0f) --k;
    hx[k] = sx[i];
    hy[k] = sy[i];
    ++k;
  }
  const int t = k + 1;
  for (int i = m - 2; i >= 0; --i) {
    while (k >= t && cross2d(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], sx[i], sy[i]) <= 0.0f) --k;
    hx[k] = sx[i];
    hy[k] = sy[i];
    ++k;
  }
  const int H = k - 1;
  float area2 = 0.0f;
  for (int i = 0; i < H; ++i) {
    const int j = (i + 1 == H) ? 0 : (i + 1);
    area2 += hx[i] * hy[j] - hx[j] * hy[i];
  }
  return 0.5f * fabsf(area2);
}

__device__ __forceinline__ float exact_poly_signed_dist_dev(const Hull2D& h, float qx, float qy) {
  const int H = h.H;
  if (H < 3) return 0.0f;
  float d2_min = 1e30f;
  bool outside = false;
  for (int i = 0; i < H; ++i) {
    const float dx = qx - h.px[i];
    const float dy = qy - h.py[i];
    const float t = fminf(1.0f, fmaxf(0.0f, (dx * h.abx[i] + dy * h.aby[i]) * h.inv_ab2[i]));
    const float rx = dx - t * h.abx[i];
    const float ry = dy - t * h.aby[i];
    const float d2 = rx * rx + ry * ry;
    d2_min = fminf(d2_min, d2);
    if (qx * h.nx[i] + qy * h.ny[i] - h.off[i] > 0.0f) outside = true;
  }
  const float d = sqrtf(d2_min);
  return outside ? d : -d;
}

__device__ __forceinline__ void sample_hull_point(const Hull2D& h, int s_idx, int n_model, float& qx, float& qy) {
  const int H = h.H;
  if (H < 3 || h.cum[H] < 1e-6f) {
    qx = (H > 0) ? h.px[0] : 0.0f;
    qy = (H > 0) ? h.py[0] : 0.0f;
    return;
  }
  const float total = h.cum[H];
  const float s = (total * static_cast<float>(s_idx)) / static_cast<float>(n_model);
  // Binary search for largest i with cum[i] <= s
  int lo = 0, hi = H - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (h.cum[mid] <= s) lo = mid;
    else hi = mid - 1;
  }
  const float f = (s - h.cum[lo]) * h.inv_ln[lo];
  qx = h.px[lo] + f * h.abx[lo];
  qy = h.py[lo] + f * h.aby[lo];
}

__device__ __forceinline__ float bilinear_sample(const float* img, int w, int h, float qx, float qy) {
  if (w <= 0 || h <= 0) return 0.0f;
  const float max_x = (w > 1) ? (static_cast<float>(w) - 1.001f) : 0.0f;
  const float max_y = (h > 1) ? (static_cast<float>(h) - 1.001f) : 0.0f;
  qx = fminf(fmaxf(qx, 0.0f), max_x);
  qy = fminf(fmaxf(qy, 0.0f), max_y);
  const int x0 = static_cast<int>(qx);
  const int y0 = static_cast<int>(qy);
  const int x1 = (x0 + 1 < w) ? (x0 + 1) : x0;
  const int y1 = (y0 + 1 < h) ? (y0 + 1) : y0;
  const float fx = qx - static_cast<float>(x0);
  const float fy = qy - static_cast<float>(y0);
  const int row0 = y0 * w;
  const int row1 = y1 * w;
  return img[row0 + x0] * (1.0f - fx) * (1.0f - fy) + img[row0 + x1] * fx * (1.0f - fy) +
         img[row1 + x0] * (1.0f - fx) * fy + img[row1 + x1] * fx * fy;
}

__device__ __forceinline__ void project_top_pt(const float R[9], const float t[3],
                                               float fx, float fy, float cx, float cy,
                                               float x, float y, float z, float& u, float& v) {
  const float xc = R[0] * x + R[1] * y + R[2] * z + t[0];
  const float yc = R[3] * x + R[4] * y + R[5] * z + t[1];
  const float zc = R[6] * x + R[7] * y + R[8] * z + t[2];
  const float safe_z = (fabsf(zc) < 1e-6f) ? (zc < 0.0f ? -1e-6f : 1e-6f) : zc;
  const float invz = 1.0f / safe_z;
  u = xc * invz * fx + cx;
  v = yc * invz * fy + cy;
}

__device__ __forceinline__ void project_side_pt(const float R[9], const float t[3],
                                                float fx, float fy, float cx, float cy,
                                                const float D[8],
                                                float x, float y, float z, float& u, float& v) {
  const float xc = R[0] * x + R[1] * y + R[2] * z + t[0];
  const float yc = R[3] * x + R[4] * y + R[5] * z + t[1];
  const float zc = R[6] * x + R[7] * y + R[8] * z + t[2];
  const float safe_z = (fabsf(zc) < 1e-6f) ? (zc < 0.0f ? -1e-6f : 1e-6f) : zc;
  const float invz = 1.0f / safe_z;
  const float xn = xc * invz;
  const float yn = yc * invz;
  const float r2 = xn * xn + yn * yn;
  const float r4 = r2 * r2;
  const float r6 = r4 * r2;
  const float num = 1.0f + D[0] * r2 + D[1] * r4 + D[4] * r6;
  const float den = 1.0f + D[5] * r2 + D[6] * r4 + D[7] * r6;
  const float safe_den = (fabsf(den) < 1e-6f) ? (den < 0.0f ? -1e-6f : 1e-6f) : den;
  const float rad = num / safe_den;
  const float two_xy = 2.0f * xn * yn;
  const float xd = xn * rad + D[2] * two_xy + D[3] * (r2 + 2.0f * xn * xn);
  const float yd = yn * rad + D[2] * (r2 + 2.0f * yn * yn) + D[3] * two_xy;
  u = fx * xd + cx;
  v = fy * yd + cy;
}

}  // namespace vision::gpu_fit::dev
