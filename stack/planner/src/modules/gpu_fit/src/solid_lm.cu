#include "vision/gpu_fit/solid_fit.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "arena.hpp"
#include "solid_geom.cuh"

namespace vision::gpu_fit {
namespace {

using namespace dev;

// Device-side descriptor for a single block's packed evidence (points into mapped arena)
struct DevBlockData {
  float O[3];
  float z_floor;
  float obs_cells;
  float side_w;
  float area_lim;
  int32_t top_occluded;
  int32_t use_two_stage;

  // Coarse evidence
  const float* c_own_xyz;
  const float* c_bg_dir;
  const float* c_bg_z;
  const float* c_bg_len;
  int32_t n_c_own;
  int32_t n_c_bg;

  // Fine evidence
  const float* f_own_xyz;
  const float* f_bg_dir;
  const float* f_bg_z;
  const float* f_bg_len;
  int32_t n_f_own;
  int32_t n_f_bg;

  // Top silhouette
  int32_t has_top_sil;
  int32_t top_w;
  int32_t top_h;
  int32_t n_top_edge;
  float top_R[9];
  float top_t[3];
  float top_fx, top_fy, top_cx, top_cy;
  const float* top_sdt;
  const uint8_t* top_unk;
  const float* top_edge;

  // Side silhouette
  int32_t has_side_sil;
  int32_t side_w_roi;
  int32_t side_h_roi;
  int32_t n_side_edge;
  float side_R[9];
  float side_t[3];
  float side_cam_pos[3];
  float side_fx, side_fy, side_cx, side_cy;
  float side_dist[8];
  float inv_side_scale;
  float side_err_px;
  int32_t has_crease_maps;
  int32_t has_creases;
  int32_t n_crease_pts;
  const float* side_sdt;
  const uint8_t* side_unk;
  const float* side_edge;
  const uint8_t* crease_inner;
  const float* crease_dt;
  const float* crease_gx;
  const float* crease_gy;
  const float* crease_pts;
};

struct Stage1Job {
  int32_t block_idx;
  int32_t kind;
  int32_t pose;
  int32_t cand_idx;
  double p0[6];
};

struct Stage1Out {
  double p[6];
  double cost;
};

struct Stage2Job {
  int32_t block_idx;
  int32_t kind;
  int32_t pose;
  int32_t out_slot;
  double p_init[6];
};

struct CreaseSmem {
  float face_cx[MAX_M], face_cy[MAX_M], face_cz[MAX_M];
  uint8_t vis_face[MAX_M];
  int32_t n_vis_segs;
  float seg_p0x[64], seg_p0y[64], seg_p1x[64], seg_p1y[64];
  float seg_abx[64], seg_aby[64], seg_inv_ab2[64];
  double fwd_cost;
  double bwd_cost;
};

struct LmSmem {
  SolidData solids[4];
  float face_nx[7][MAX_M];
  float face_ny[7][MAX_M];
  float face_nz[7][MAX_M];
  float face_dw[7][MAX_M];
  float face_num[7][MAX_M];
  float extra_res[7][7];

  union {
    Hull2D hulls[7];
    CreaseSmem crease;
  };

  double red_buf[8][28];
  double p[6];
  double p_try[6];
  double steps[6];
  float inv_steps_f[6];
  double A_mat[21];
  double g_vec[6];
  double cost;
  double lam;
  double trial_cost;
  double cost_d;
  double cost_s;
  double cost_side;
  double cost_crease;
  float top_ref_x, top_ref_y;
  float side_ref_x, side_ref_y;
  int32_t has_top_ref;
  int32_t has_side_ref;
  int32_t npar;
  int32_t P;
  int32_t M;
  int32_t K;
  int32_t n_extra;
  int32_t stop_flag;
  int32_t improved_flag;
  int32_t solve_ok;
};

__device__ __forceinline__ double warp_reduce_sum_d(double val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ inline void block_reduce_28(LmSmem& sm, const float accA[21], const float accg[6], double accC) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_warps = blockDim.x >> 5;

  for (int i = 0; i < 21; ++i) {
    const double s = warp_reduce_sum_d(static_cast<double>(accA[i]));
    if (lane == 0) sm.red_buf[warp][i] = s;
  }
  for (int i = 0; i < 6; ++i) {
    const double s = warp_reduce_sum_d(static_cast<double>(accg[i]));
    if (lane == 0) sm.red_buf[warp][21 + i] = s;
  }
  {
    const double s = warp_reduce_sum_d(accC);
    if (lane == 0) sm.red_buf[warp][27] = s;
  }
  __syncthreads();

  if (tid < 28) {
    double sum = 0.0;
    for (int w = 0; w < n_warps; ++w) sum += sm.red_buf[w][tid];
    if (tid < 21) sm.A_mat[tid] = sum;
    else if (tid < 27) sm.g_vec[tid - 21] = sum;
    else sm.cost = sum;
  }
  __syncthreads();
}

__device__ inline double block_reduce_1(LmSmem& sm, double val) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_warps = blockDim.x >> 5;

  val = warp_reduce_sum_d(val);
  if (lane == 0) sm.red_buf[warp][0] = val;
  __syncthreads();

  if (tid == 0) {
    double sum = 0.0;
    for (int w = 0; w < n_warps; ++w) sum += sm.red_buf[w][0];
    sm.trial_cost = sum;
  }
  __syncthreads();
  return sm.trial_cost;
}

__device__ inline bool solve_damped_lm(int P, const double A_packed[21], const double g[6], double lam,
                                       double delta[6]) {
  double M[6][6];
  double b[6];
  int idx = 0;
  for (int i = 0; i < P; ++i) {
    b[i] = -g[i];
    for (int j = i; j < P; ++j) {
      const double v = A_packed[idx++];
      M[i][j] = v;
      M[j][i] = v;
    }
  }
  for (int i = 0; i < P; ++i) {
    M[i][i] += lam * (M[i][i] + 1e-9);
  }
  // Gaussian elimination with partial pivoting
  for (int col = 0; col < P; ++col) {
    int piv = col;
    double best = fabs(M[col][col]);
    for (int row = col + 1; row < P; ++row) {
      const double a = fabs(M[row][col]);
      if (a > best) {
        best = a;
        piv = row;
      }
    }
    if (!(best > 1e-18) || !isfinite(best)) return false;
    if (piv != col) {
      for (int j = col; j < P; ++j) {
        const double tmp = M[col][j];
        M[col][j] = M[piv][j];
        M[piv][j] = tmp;
      }
      const double tb = b[col];
      b[col] = b[piv];
      b[piv] = tb;
    }
    const double inv_piv = 1.0 / M[col][col];
    for (int row = col + 1; row < P; ++row) {
      const double fac = M[row][col] * inv_piv;
      for (int j = col + 1; j < P; ++j) M[row][j] -= fac * M[col][j];
      b[row] -= fac * b[col];
    }
  }
  for (int i = P - 1; i >= 0; --i) {
    double sum = b[i];
    for (int j = i + 1; j < P; ++j) sum -= M[i][j] * delta[j];
    delta[i] = sum / M[i][i];
    if (!isfinite(delta[i])) return false;
  }
  return true;
}

__device__ inline void prepare_poses(LmSmem& sm, const DevBlockData& bd, int kind, int pose,
                                     const double* base_p, int n_poses, bool include_extra) {
  const int tid = threadIdx.x;
  const int npar = sm.npar;
  const int n_solids = (n_poses == 1) ? 1 : (npar + 1);

  if (tid < n_solids) {
    float raw_prm[3];
    float prm[3];
    for (int j = 0; j < npar; ++j) {
      double pj = base_p[j];
      if (tid > 0 && j == tid - 1) pj += sm.steps[j];
      raw_prm[j] = fabsf(static_cast<float>(pj)) + 1.0f;
      prm[j] = fminf(kMaxDim, fmaxf(kMinDim, raw_prm[j]));
    }
    make_solid(kind, pose, prm, sm.solids[tid]);
    if (include_extra) {
      for (int j = 0; j < npar; ++j) {
        sm.extra_res[tid][j] = fmaxf(0.0f, raw_prm[j] - kMaxDim) * 5.0f;
        sm.extra_res[tid][npar + j] = fmaxf(0.0f, kMinDim - raw_prm[j]) * 5.0f;
      }
      if (bd.obs_cells > 0.0f) {
        const float s_area = hull_area_xy(sm.solids[tid].Vx, sm.solids[tid].Vy, sm.solids[tid].K);
        const float denom = fmaxf(bd.obs_cells, 150.0f);
        sm.extra_res[tid][2 * npar] = fmaxf(0.0f, s_area / denom - bd.area_lim) * 25.0f;
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    sm.M = sm.solids[0].M;
    sm.K = sm.solids[0].K;
  }
  __syncthreads();

  if (tid < n_poses) {
    const int s_idx = (tid <= npar) ? tid : 0;
    double x = base_p[npar];
    double y = base_p[npar + 1];
    double th = base_p[npar + 2];
    if (tid > npar) {
      const int pi = tid - 1;
      if (pi == npar) x += sm.steps[pi];
      else if (pi == npar + 1) y += sm.steps[pi];
      else th += sm.steps[pi];
    }
    const float xf = static_cast<float>(x);
    const float yf = static_cast<float>(y);
    const float c = cosf(static_cast<float>(th));
    const float s = sinf(static_cast<float>(th));
    const SolidData& sol = sm.solids[s_idx];
    const float Ox = bd.O[0], Oy = bd.O[1], Oz = bd.O[2];
    for (int m = 0; m < sol.M; ++m) {
      const float nwx = c * sol.Nx[m] - s * sol.Ny[m];
      const float nwy = s * sol.Nx[m] + c * sol.Ny[m];
      const float nwz = sol.Nz[m];
      const float dw = sol.d[m] + xf * nwx + yf * nwy;
      sm.face_nx[tid][m] = nwx;
      sm.face_ny[tid][m] = nwy;
      sm.face_nz[tid][m] = nwz;
      sm.face_dw[tid][m] = dw;
      sm.face_num[tid][m] = dw - (Ox * nwx + Oy * nwy + Oz * nwz);
    }
    if (include_extra && tid > npar) {
      for (int e = 0; e < sm.n_extra; ++e) sm.extra_res[tid][e] = sm.extra_res[0][e];
    }
  }
  __syncthreads();
}

__device__ inline void prepare_hulls_top(LmSmem& sm, const DevBlockData& bd, const double* base_p, int n_poses) {
  const int tid = threadIdx.x;
  const int npar = sm.npar;
  if (tid < n_poses) {
    const int s_idx = (tid <= npar) ? tid : 0;
    double x = base_p[npar];
    double y = base_p[npar + 1];
    double th = base_p[npar + 2];
    if (tid > npar) {
      const int pi = tid - 1;
      if (pi == npar) x += sm.steps[pi];
      else if (pi == npar + 1) y += sm.steps[pi];
      else th += sm.steps[pi];
    }
    const float xf = static_cast<float>(x);
    const float yf = static_cast<float>(y);
    const float c = cosf(static_cast<float>(th));
    const float s = sinf(static_cast<float>(th));
    const SolidData& sol = sm.solids[s_idx];
    float ux[MAX_K], uy[MAX_K];
    for (int k = 0; k < sol.K; ++k) {
      const float wx = xf + c * sol.Vx[k] - s * sol.Vy[k];
      const float wy = yf + s * sol.Vx[k] + c * sol.Vy[k];
      const float wz = bd.z_floor - sol.Vz[k];
      project_top_pt(bd.top_R, bd.top_t, bd.top_fx, bd.top_fy, bd.top_cx, bd.top_cy, wx, wy, wz, ux[k], uy[k]);
    }
    build_hull_2d(ux, uy, sol.K, sm.hulls[tid]);
  }
  __syncthreads();
  if (n_poses > 1) {
    if (tid == 0 && sm.hulls[0].H >= 3) {
      sm.top_ref_x = sm.hulls[0].px[0];
      sm.top_ref_y = sm.hulls[0].py[0];
      sm.has_top_ref = 1;
    }
    __syncthreads();
    if (tid > 0 && tid < n_poses && sm.hulls[0].H >= 3) {
      align_hull_start(sm.hulls[tid], sm.hulls[0].px[0], sm.hulls[0].py[0]);
    }
  } else if (tid == 0 && sm.has_top_ref && sm.hulls[0].H >= 3) {
    align_hull_start(sm.hulls[0], sm.top_ref_x, sm.top_ref_y);
  }
  __syncthreads();
}

__device__ inline void prepare_hulls_side(LmSmem& sm, const DevBlockData& bd, const double* base_p, int n_poses) {
  const int tid = threadIdx.x;
  const int npar = sm.npar;
  if (tid < n_poses) {
    const int s_idx = (tid <= npar) ? tid : 0;
    double x = base_p[npar];
    double y = base_p[npar + 1];
    double th = base_p[npar + 2];
    if (tid > npar) {
      const int pi = tid - 1;
      if (pi == npar) x += sm.steps[pi];
      else if (pi == npar + 1) y += sm.steps[pi];
      else th += sm.steps[pi];
    }
    const float xf = static_cast<float>(x);
    const float yf = static_cast<float>(y);
    const float c = cosf(static_cast<float>(th));
    const float s = sinf(static_cast<float>(th));
    const SolidData& sol = sm.solids[s_idx];
    float ux[MAX_K], uy[MAX_K];
    for (int k = 0; k < sol.K; ++k) {
      const float wx = xf + c * sol.Vx[k] - s * sol.Vy[k];
      const float wy = yf + s * sol.Vx[k] + c * sol.Vy[k];
      const float wz = bd.z_floor - sol.Vz[k];
      project_side_pt(bd.side_R, bd.side_t, bd.side_fx, bd.side_fy, bd.side_cx, bd.side_cy, bd.side_dist,
                      wx, wy, wz, ux[k], uy[k]);
    }
    build_hull_2d(ux, uy, sol.K, sm.hulls[tid]);
  }
  __syncthreads();
  if (n_poses > 1) {
    if (tid == 0 && sm.hulls[0].H >= 3) {
      sm.side_ref_x = sm.hulls[0].px[0];
      sm.side_ref_y = sm.hulls[0].py[0];
      sm.has_side_ref = 1;
    }
    __syncthreads();
    if (tid > 0 && tid < n_poses && sm.hulls[0].H >= 3) {
      align_hull_start(sm.hulls[tid], sm.hulls[0].px[0], sm.hulls[0].py[0]);
    }
  } else if (tid == 0 && sm.has_side_ref && sm.hulls[0].H >= 3) {
    align_hull_start(sm.hulls[0], sm.side_ref_x, sm.side_ref_y);
  }
  __syncthreads();
}

__device__ __forceinline__ void accum_jac(int P, const float rv[7], const float inv_steps[6],
                                          float accA[21], float accg[6], double& accC) {
  const float r0 = rv[0];
  accC += static_cast<double>(r0) * static_cast<double>(r0);
  float jv[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    if (i < P) {
      jv[i] = (rv[i + 1] - r0) * inv_steps[i];
      accg[i] += jv[i] * r0;
    }
  }
  int idx = 0;
  for (int i = 0; i < P; ++i) {
    for (int j = i; j < P; ++j) {
      accA[idx++] += jv[i] * jv[j];
    }
  }
}

// Single-pass fused Jacobian + Cost evaluation for p and p+dp_0..dp_{P-1}
__device__ inline void eval_jacobian_and_cost(LmSmem& sm, const DevBlockData& bd, int kind, int pose,
                                              bool use_coarse, bool use_side) {
  const int tid = threadIdx.x;
  const int P = sm.P;
  const int n_poses = P + 1;

  prepare_poses(sm, bd, kind, pose, sm.p, n_poses, true);

  float accA[21];
  float accg[6];
#pragma unroll
  for (int i = 0; i < 21; ++i) accA[i] = 0.0f;
#pragma unroll
  for (int i = 0; i < 6; ++i) accg[i] = 0.0f;
  double accC = 0.0;

  const int M = sm.M;
  const float* own_xyz = use_coarse ? bd.c_own_xyz : bd.f_own_xyz;
  const int n_own = use_coarse ? bd.n_c_own : bd.n_f_own;
  const float* bg_dir = use_coarse ? bd.c_bg_dir : bd.f_bg_dir;
  const float* bg_z = use_coarse ? bd.c_bg_z : bd.f_bg_z;
  const float* bg_len = use_coarse ? bd.c_bg_len : bd.f_bg_len;
  const int n_bg = use_coarse ? bd.n_c_bg : bd.n_f_bg;

  // 1a. Depth own points -> sd
  for (int i = tid; i < n_own; i += blockDim.x) {
    const float px = own_xyz[3 * i + 0];
    const float py = own_xyz[3 * i + 1];
    const float pz = own_xyz[3 * i + 2];
    float rv[7];
    for (int k = 0; k < n_poses; ++k) {
      float sd = -1e30f;
      for (int m = 0; m < M; ++m) {
        const float v = px * sm.face_nx[k][m] + py * sm.face_ny[k][m] + pz * sm.face_nz[k][m] - sm.face_dw[k][m];
        sd = fmaxf(sd, v);
      }
      rv[k] = robust_huber(sd);
    }
    accum_jac(P, rv, sm.inv_steps_f, accA, accg, accC);
  }

  // 1b. Depth background rays -> pen
  for (int i = tid; i < n_bg; i += blockDim.x) {
    const float dx = bg_dir[3 * i + 0];
    const float dy = bg_dir[3 * i + 1];
    const float dz = bg_dir[3 * i + 2];
    const float zv = bg_z[i];
    const float rlen = bg_len[i];
    float rv[7];
    for (int k = 0; k < n_poses; ++k) {
      float tin = -1e30f;
      float tout = 1e30f;
      bool blocked = false;
      for (int m = 0; m < M; ++m) {
        const float den = dx * sm.face_nx[k][m] + dy * sm.face_ny[k][m] + dz * sm.face_nz[k][m];
        const float num = sm.face_num[k][m];
        if (fabsf(den) < 1e-12f) {
          if (num < 0.0f) blocked = true;
        } else {
          const float tt = num / den;
          if (den < 0.0f) tin = fmaxf(tin, tt);
          else tout = fminf(tout, tt);
        }
      }
      float pen = 0.0f;
      if (!blocked && tin < tout) {
        const float seg = fminf(tout, zv) - fmaxf(tin, 0.0f);
        if (seg > 0.0f) pen = seg * rlen;
      }
      rv[k] = robust_huber(pen);
    }
    accum_jac(P, rv, sm.inv_steps_f, accA, accg, accC);
  }

  // 2. Top silhouette
  if (bd.has_top_sil) {
    prepare_hulls_top(sm, bd, sm.p, n_poses);
    const int tw = bd.top_w, th = bd.top_h;
    const float max_tx = (tw > 1) ? (static_cast<float>(tw) - 1.001f) : 0.0f;
    const float max_ty = (th > 1) ? (static_cast<float>(th) - 1.001f) : 0.0f;
    for (int s_idx = tid; s_idx < 120; s_idx += blockDim.x) {
      float rv[7];
      for (int k = 0; k < n_poses; ++k) {
        float qx, qy;
        sample_hull_point(sm.hulls[k], s_idx, 120, qx, qy);
        const float qxc = fminf(fmaxf(qx, 0.0f), max_tx);
        const float qyc = fminf(fmaxf(qy, 0.0f), max_ty);
        const int x0 = static_cast<int>(qxc);
        const int y0 = static_cast<int>(qyc);
        float val = 0.0f;
        if (bd.top_unk[y0 * tw + x0] == 0) {
          val = bilinear_sample(bd.top_sdt, tw, th, qxc, qyc);
        }
        rv[k] = robust_huber(val);
      }
      accum_jac(P, rv, sm.inv_steps_f, accA, accg, accC);
    }
    const int n_edge = bd.n_top_edge;
    for (int i = tid; i < n_edge; i += blockDim.x) {
      const float ex = bd.top_edge[2 * i + 0];
      const float ey = bd.top_edge[2 * i + 1];
      float rv[7];
      for (int k = 0; k < n_poses; ++k) {
        rv[k] = robust_huber(exact_poly_signed_dist_dev(sm.hulls[k], ex, ey));
      }
      accum_jac(P, rv, sm.inv_steps_f, accA, accg, accC);
    }
    __syncthreads();
  }

  // 3. Side silhouette
  if (use_side && bd.has_side_sil) {
    prepare_hulls_side(sm, bd, sm.p, n_poses);
    const int sw = bd.side_w_roi, sh = bd.side_h_roi;
    const float inv_sc = bd.inv_side_scale;
    const float sw_w = bd.side_w;
    for (int s_idx = tid; s_idx < 100; s_idx += blockDim.x) {
      float rv[7];
      for (int k = 0; k < n_poses; ++k) {
        float qx, qy;
        sample_hull_point(sm.hulls[k], s_idx, 100, qx, qy);
        int xi = static_cast<int>(qx);
        int yi = static_cast<int>(qy);
        xi = (xi < 0) ? 0 : (xi >= sw ? sw - 1 : xi);
        yi = (yi < 0) ? 0 : (yi >= sh ? sh - 1 : yi);
        float val = 0.0f;
        if (bd.side_unk[yi * sw + xi] == 0) {
          val = bilinear_sample(bd.side_sdt, sw, sh, qx, qy);
        }
        rv[k] = robust_huber(val * inv_sc) * sw_w;
      }
      accum_jac(P, rv, sm.inv_steps_f, accA, accg, accC);
    }
    const int n_edge = bd.n_side_edge;
    for (int i = tid; i < n_edge; i += blockDim.x) {
      const float ex = bd.side_edge[2 * i + 0];
      const float ey = bd.side_edge[2 * i + 1];
      float rv[7];
      for (int k = 0; k < n_poses; ++k) {
        rv[k] = robust_huber(exact_poly_signed_dist_dev(sm.hulls[k], ex, ey) * inv_sc) * sw_w;
      }
      accum_jac(P, rv, sm.inv_steps_f, accA, accg, accC);
    }
    __syncthreads();
  }

  // 4. Extra bound/area penalties
  if (tid < sm.n_extra) {
    float rv[7];
    for (int k = 0; k < n_poses; ++k) rv[k] = sm.extra_res[k][tid];
    accum_jac(P, rv, sm.inv_steps_f, accA, accg, accC);
  }

  block_reduce_28(sm, accA, accg, accC);
}

// Single-pose cost evaluation (used in LM inner trial step)
__device__ inline double eval_trial_cost(LmSmem& sm, const DevBlockData& bd, int kind, int pose,
                                         bool use_coarse, bool use_side) {
  const int tid = threadIdx.x;
  prepare_poses(sm, bd, kind, pose, sm.p_try, 1, true);

  double accC = 0.0;
  const int M = sm.M;
  const float* own_xyz = use_coarse ? bd.c_own_xyz : bd.f_own_xyz;
  const int n_own = use_coarse ? bd.n_c_own : bd.n_f_own;
  const float* bg_dir = use_coarse ? bd.c_bg_dir : bd.f_bg_dir;
  const float* bg_z = use_coarse ? bd.c_bg_z : bd.f_bg_z;
  const float* bg_len = use_coarse ? bd.c_bg_len : bd.f_bg_len;
  const int n_bg = use_coarse ? bd.n_c_bg : bd.n_f_bg;

  for (int i = tid; i < n_own; i += blockDim.x) {
    const float px = own_xyz[3 * i + 0];
    const float py = own_xyz[3 * i + 1];
    const float pz = own_xyz[3 * i + 2];
    float sd = -1e30f;
    for (int m = 0; m < M; ++m) {
      const float v = px * sm.face_nx[0][m] + py * sm.face_ny[0][m] + pz * sm.face_nz[0][m] - sm.face_dw[0][m];
      sd = fmaxf(sd, v);
    }
    const float r = robust_huber(sd);
    accC += static_cast<double>(r) * static_cast<double>(r);
  }

  for (int i = tid; i < n_bg; i += blockDim.x) {
    const float dx = bg_dir[3 * i + 0];
    const float dy = bg_dir[3 * i + 1];
    const float dz = bg_dir[3 * i + 2];
    const float zv = bg_z[i];
    const float rlen = bg_len[i];
    float tin = -1e30f;
    float tout = 1e30f;
    bool blocked = false;
    for (int m = 0; m < M; ++m) {
      const float den = dx * sm.face_nx[0][m] + dy * sm.face_ny[0][m] + dz * sm.face_nz[0][m];
      const float num = sm.face_num[0][m];
      if (fabsf(den) < 1e-12f) {
        if (num < 0.0f) blocked = true;
      } else {
        const float tt = num / den;
        if (den < 0.0f) tin = fmaxf(tin, tt);
        else tout = fminf(tout, tt);
      }
    }
    if (!blocked && tin < tout) {
      const float seg = fminf(tout, zv) - fmaxf(tin, 0.0f);
      if (seg > 0.0f) {
        const float r = robust_huber(seg * rlen);
        accC += static_cast<double>(r) * static_cast<double>(r);
      }
    }
  }

  if (bd.has_top_sil) {
    prepare_hulls_top(sm, bd, sm.p_try, 1);
    const int tw = bd.top_w, th = bd.top_h;
    const float max_tx = (tw > 1) ? (static_cast<float>(tw) - 1.001f) : 0.0f;
    const float max_ty = (th > 1) ? (static_cast<float>(th) - 1.001f) : 0.0f;
    for (int s_idx = tid; s_idx < 120; s_idx += blockDim.x) {
      float qx, qy;
      sample_hull_point(sm.hulls[0], s_idx, 120, qx, qy);
      const float qxc = fminf(fmaxf(qx, 0.0f), max_tx);
      const float qyc = fminf(fmaxf(qy, 0.0f), max_ty);
      const int x0 = static_cast<int>(qxc);
      const int y0 = static_cast<int>(qyc);
      if (bd.top_unk[y0 * tw + x0] == 0) {
        const float r = robust_huber(bilinear_sample(bd.top_sdt, tw, th, qxc, qyc));
        accC += static_cast<double>(r) * static_cast<double>(r);
      }
    }
    const int n_edge = bd.n_top_edge;
    for (int i = tid; i < n_edge; i += blockDim.x) {
      const float r = robust_huber(exact_poly_signed_dist_dev(sm.hulls[0], bd.top_edge[2 * i], bd.top_edge[2 * i + 1]));
      accC += static_cast<double>(r) * static_cast<double>(r);
    }
    __syncthreads();
  }

  if (use_side && bd.has_side_sil) {
    prepare_hulls_side(sm, bd, sm.p_try, 1);
    const int sw = bd.side_w_roi, sh = bd.side_h_roi;
    const float inv_sc = bd.inv_side_scale;
    const float sw_w = bd.side_w;
    for (int s_idx = tid; s_idx < 100; s_idx += blockDim.x) {
      float qx, qy;
      sample_hull_point(sm.hulls[0], s_idx, 100, qx, qy);
      int xi = static_cast<int>(qx);
      int yi = static_cast<int>(qy);
      xi = (xi < 0) ? 0 : (xi >= sw ? sw - 1 : xi);
      yi = (yi < 0) ? 0 : (yi >= sh ? sh - 1 : yi);
      if (bd.side_unk[yi * sw + xi] == 0) {
        const float r = robust_huber(bilinear_sample(bd.side_sdt, sw, sh, qx, qy) * inv_sc) * sw_w;
        accC += static_cast<double>(r) * static_cast<double>(r);
      }
    }
    const int n_edge = bd.n_side_edge;
    for (int i = tid; i < n_edge; i += blockDim.x) {
      const float r =
          robust_huber(exact_poly_signed_dist_dev(sm.hulls[0], bd.side_edge[2 * i], bd.side_edge[2 * i + 1]) * inv_sc) *
          sw_w;
      accC += static_cast<double>(r) * static_cast<double>(r);
    }
    __syncthreads();
  }

  if (tid < sm.n_extra) {
    const float e = sm.extra_res[0][tid];
    accC += static_cast<double>(e) * static_cast<double>(e);
  }

  return block_reduce_1(sm, accC);
}

// Persistent LM loop inside a thread block
__device__ inline void run_lm_block(LmSmem& sm, const DevBlockData& bd, int kind, int pose,
                                    const double p0[6], double step_lin, double step_ang,
                                    int max_iters, bool use_coarse, bool use_side) {
  const int tid = threadIdx.x;
  if (tid == 0) {
    sm.npar = (kind == GPU_KIND_BOX) ? 3 : 2;
    sm.P = sm.npar + 3;
    sm.n_extra = 2 * sm.npar + (bd.obs_cells > 0.0f ? 1 : 0);
    for (int i = 0; i < sm.P; ++i) {
      sm.p[i] = p0[i];
      sm.steps[i] = (i == sm.P - 1) ? step_ang : step_lin;
      sm.inv_steps_f[i] = static_cast<float>(1.0 / sm.steps[i]);
    }
    sm.lam = 1e-3;
    sm.stop_flag = 0;
    sm.has_top_ref = 0;
    sm.has_side_ref = 0;
  }
  __syncthreads();

  for (int iter = 0; iter < max_iters; ++iter) {
    eval_jacobian_and_cost(sm, bd, kind, pose, use_coarse, use_side);

    if (tid == 0) sm.improved_flag = 0;
    __syncthreads();

    while (true) {
      if (tid == 0) {
        if (sm.lam >= 1e8) {
          sm.solve_ok = -1;  // exit inner loop
        } else {
          double delta[6];
          if (solve_damped_lm(sm.P, sm.A_mat, sm.g_vec, sm.lam, delta)) {
            for (int i = 0; i < sm.P; ++i) sm.p_try[i] = sm.p[i] + delta[i];
            sm.solve_ok = 1;
          } else {
            sm.lam *= 10.0;
            sm.solve_ok = 0;
          }
        }
      }
      __syncthreads();

      if (sm.solve_ok == -1) break;
      if (sm.solve_ok == 0) continue;

      const double c2 = eval_trial_cost(sm, bd, kind, pose, use_coarse, use_side);

      if (tid == 0) {
        if (isfinite(c2) && c2 < sm.cost) {
          const double gain = sm.cost - c2;
          for (int i = 0; i < sm.P; ++i) sm.p[i] = sm.p_try[i];
          sm.cost = c2;
          sm.lam = fmax(sm.lam / 3.0, 1e-7);
          sm.improved_flag = 1;
          sm.stop_flag = (gain < 1e-5 * sm.cost) ? 1 : 0;
        } else {
          sm.lam *= 4.0;
        }
      }
      __syncthreads();
      if (sm.improved_flag) break;
    }

    if (!sm.improved_flag || sm.stop_flag) break;
  }
}

// Stage 1 Kernel: 1 block per (block_idx, start_idx)
__global__ void lm_stage1_kernel(const DevBlockData* blocks, const Stage1Job* jobs, int n_jobs, Stage1Out* outs) {
  const int jid = blockIdx.x;
  if (jid >= n_jobs) return;
  __shared__ LmSmem sm;

  const Stage1Job job = jobs[jid];
  const DevBlockData& bd = blocks[job.block_idx];
  const bool use_two_stage = (bd.use_two_stage != 0);
  const bool use_coarse = use_two_stage;
  const bool use_side = (!use_two_stage) || (bd.top_occluded != 0 && bd.has_side_sil != 0);
  const int iters = !use_two_stage ? 60 : (bd.use_two_stage == 2 ? 10 : 18);
  const double step_lin = use_two_stage ? 0.3 : 0.2;
  const double step_ang = use_two_stage ? 0.015 : 0.01;

  run_lm_block(sm, bd, job.kind, job.pose, job.p0, step_lin, step_ang, iters, use_coarse, use_side);

  if (threadIdx.x == 0) {
    Stage1Out& o = outs[jid];
    for (int i = 0; i < 6; ++i) o.p[i] = (i < sm.P) ? sm.p[i] : 0.0;
    o.cost = sm.cost;
  }
}

// Final clipped cost breakdown (cost_d, cost_s, cost_side, cost_crease) without extra penalties
__device__ inline void eval_final_breakdown_and_crease(LmSmem& sm, const DevBlockData& bd, int kind, int pose) {
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int i = 0; i < sm.P; ++i) sm.p_try[i] = sm.p[i];
    sm.has_top_ref = 0;
    sm.has_side_ref = 0;
  }
  __syncthreads();

  prepare_poses(sm, bd, kind, pose, sm.p_try, 1, false);

  // 1. Fine depth cost
  double cd = 0.0;
  const int M = sm.M;
  for (int i = tid; i < bd.n_f_own; i += blockDim.x) {
    const float px = bd.f_own_xyz[3 * i + 0];
    const float py = bd.f_own_xyz[3 * i + 1];
    const float pz = bd.f_own_xyz[3 * i + 2];
    float sd = -1e30f;
    for (int m = 0; m < M; ++m) {
      const float v = px * sm.face_nx[0][m] + py * sm.face_ny[0][m] + pz * sm.face_nz[0][m] - sm.face_dw[0][m];
      sd = fmaxf(sd, v);
    }
    const float r = robust_huber(sd);
    cd += static_cast<double>(r) * static_cast<double>(r);
  }
  for (int i = tid; i < bd.n_f_bg; i += blockDim.x) {
    const float dx = bd.f_bg_dir[3 * i + 0];
    const float dy = bd.f_bg_dir[3 * i + 1];
    const float dz = bd.f_bg_dir[3 * i + 2];
    const float zv = bd.f_bg_z[i];
    const float rlen = bd.f_bg_len[i];
    float tin = -1e30f;
    float tout = 1e30f;
    bool blocked = false;
    for (int m = 0; m < M; ++m) {
      const float den = dx * sm.face_nx[0][m] + dy * sm.face_ny[0][m] + dz * sm.face_nz[0][m];
      const float num = sm.face_num[0][m];
      if (fabsf(den) < 1e-12f) {
        if (num < 0.0f) blocked = true;
      } else {
        const float tt = num / den;
        if (den < 0.0f) tin = fmaxf(tin, tt);
        else tout = fminf(tout, tt);
      }
    }
    if (!blocked && tin < tout) {
      const float seg = fminf(tout, zv) - fmaxf(tin, 0.0f);
      if (seg > 0.0f) {
        const float r = robust_huber(seg * rlen);
        cd += static_cast<double>(r) * static_cast<double>(r);
      }
    }
  }
  const double cost_d = block_reduce_1(sm, cd);
  if (tid == 0) sm.cost_d = cost_d;

  // 2. Top silhouette cost
  double cost_s = -1.0;
  if (bd.has_top_sil) {
    prepare_hulls_top(sm, bd, sm.p_try, 1);
    double cs = 0.0;
    const int tw = bd.top_w, th = bd.top_h;
    const float max_tx = (tw > 1) ? (static_cast<float>(tw) - 1.001f) : 0.0f;
    const float max_ty = (th > 1) ? (static_cast<float>(th) - 1.001f) : 0.0f;
    for (int s_idx = tid; s_idx < 120; s_idx += blockDim.x) {
      float qx, qy;
      sample_hull_point(sm.hulls[0], s_idx, 120, qx, qy);
      const float qxc = fminf(fmaxf(qx, 0.0f), max_tx);
      const float qyc = fminf(fmaxf(qy, 0.0f), max_ty);
      const int x0 = static_cast<int>(qxc);
      const int y0 = static_cast<int>(qyc);
      if (bd.top_unk[y0 * tw + x0] == 0) {
        const float r = robust_huber(bilinear_sample(bd.top_sdt, tw, th, qxc, qyc));
        cs += static_cast<double>(r) * static_cast<double>(r);
      }
    }
    for (int i = tid; i < bd.n_top_edge; i += blockDim.x) {
      const float r = robust_huber(exact_poly_signed_dist_dev(sm.hulls[0], bd.top_edge[2 * i], bd.top_edge[2 * i + 1]));
      cs += static_cast<double>(r) * static_cast<double>(r);
    }
    cost_s = block_reduce_1(sm, cs);
  }
  if (tid == 0) sm.cost_s = cost_s;

  // 3. Side silhouette cost
  double cost_side = -1.0;
  if (bd.has_side_sil) {
    prepare_hulls_side(sm, bd, sm.p_try, 1);
    double cside = 0.0;
    const int sw = bd.side_w_roi, sh = bd.side_h_roi;
    const float inv_sc = bd.inv_side_scale;
    const float sw_w = bd.side_w;
    for (int s_idx = tid; s_idx < 100; s_idx += blockDim.x) {
      float qx, qy;
      sample_hull_point(sm.hulls[0], s_idx, 100, qx, qy);
      int xi = static_cast<int>(qx);
      int yi = static_cast<int>(qy);
      xi = (xi < 0) ? 0 : (xi >= sw ? sw - 1 : xi);
      yi = (yi < 0) ? 0 : (yi >= sh ? sh - 1 : yi);
      if (bd.side_unk[yi * sw + xi] == 0) {
        const float r = robust_huber(bilinear_sample(bd.side_sdt, sw, sh, qx, qy) * inv_sc) * sw_w;
        cside += static_cast<double>(r) * static_cast<double>(r);
      }
    }
    for (int i = tid; i < bd.n_side_edge; i += blockDim.x) {
      const float r =
          robust_huber(exact_poly_signed_dist_dev(sm.hulls[0], bd.side_edge[2 * i], bd.side_edge[2 * i + 1]) * inv_sc) *
          sw_w;
      cside += static_cast<double>(r) * static_cast<double>(r);
    }
    cost_side = block_reduce_1(sm, cside);
  }
  if (tid == 0) {
    sm.cost_side = cost_side;
    sm.cost_crease = 0.0;
  }
  __syncthreads();

  // 4. 3D Visible interior crease cost (GPU tail inside same block)
  if (bd.has_side_sil && bd.has_crease_maps && bd.side_err_px <= 3.0f) {
    if (tid == 0) {
      const SolidData& sol = sm.solids[0];
      const int npar = sm.npar;
      const float xf = static_cast<float>(sm.p[npar]);
      const float yf = static_cast<float>(sm.p[npar + 1]);
      const float th = static_cast<float>(sm.p[npar + 2]);
      const float c = cosf(th), s = sinf(th);
      const float zf = bd.z_floor;

      // Project all vertices to side image & compute world vertices
      float uvx[MAX_K], uvy[MAX_K];
      for (int k = 0; k < sol.K; ++k) {
        const float wx = xf + c * sol.Vx[k] - s * sol.Vy[k];
        const float wy = yf + s * sol.Vx[k] + c * sol.Vy[k];
        const float wz = zf - sol.Vz[k];
        project_side_pt(bd.side_R, bd.side_t, bd.side_fx, bd.side_fy, bd.side_cx, bd.side_cy, bd.side_dist,
                        wx, wy, wz, uvx[k], uvy[k]);
      }

      // Face incidence, face centers, and camera-facing visibility
      // Note: R_wg = [[c, -s, 0], [s, c, 0], [0, 0, -1]]
      uint64_t face_verts[MAX_M];
      for (int f = 0; f < sol.M; ++f) {
        uint64_t mask = 0;
        float cx_f = 0.0f, cy_f = 0.0f, cz_f = 0.0f;
        int cnt = 0;
        for (int k = 0; k < sol.K; ++k) {
          const float dist = fabsf(sol.Vx[k] * sol.Nx[f] + sol.Vy[k] * sol.Ny[f] + sol.Vz[k] * sol.Nz[f] - sol.d[f]);
          if (dist < 1e-3f) {
            mask |= (1ull << k);
            cx_f += sol.Vx[k];
            cy_f += sol.Vy[k];
            cz_f += sol.Vz[k];
            ++cnt;
          }
        }
        face_verts[f] = mask;
        if (cnt > 0) {
          const float inv_cnt = 1.0f / static_cast<float>(cnt);
          cx_f *= inv_cnt;
          cy_f *= inv_cnt;
          cz_f *= inv_cnt;
        }
        const float wcx = xf + c * cx_f - s * cy_f;
        const float wcy = yf + s * cx_f + c * cy_f;
        const float wcz = zf - cz_f;
        const float nwx = c * sol.Nx[f] - s * sol.Ny[f];
        const float nwy = s * sol.Nx[f] + c * sol.Ny[f];
        const float nwz = -sol.Nz[f];
        const float dot_cam = (bd.side_cam_pos[0] - wcx) * nwx + (bd.side_cam_pos[1] - wcy) * nwy +
                              (bd.side_cam_pos[2] - wcz) * nwz;
        sm.crease.vis_face[f] = (dot_cam > 0.0f) ? 1 : 0;
      }

      // Sharp edges (dihedral > 25 deg <=> dot(N0, N1) < cos(25 deg)) where both adjacent faces are visible
      const float cos_thr = cosf(25.0f * (kPi / 180.0f));
      int n_vis = 0;
      for (int f0 = 0; f0 < sol.M; ++f0) {
        if (!sm.crease.vis_face[f0]) continue;
        for (int f1 = f0 + 1; f1 < sol.M; ++f1) {
          if (!sm.crease.vis_face[f1]) continue;
          const float ddot = sol.Nx[f0] * sol.Nx[f1] + sol.Ny[f0] * sol.Ny[f1] + sol.Nz[f0] * sol.Nz[f1];
          if (ddot >= cos_thr) continue;
          uint64_t shared = face_verts[f0] & face_verts[f1];
          int sh_idx[8];
          int n_sh = 0;
          while (shared && n_sh < 8) {
            const int bit = __ffsll(static_cast<long long>(shared)) - 1;
            sh_idx[n_sh++] = bit;
            shared &= (shared - 1);
          }
          if (n_sh < 2) continue;
          int v0 = sh_idx[0], v1 = sh_idx[1];
          if (n_sh > 2) {
            float max_d2 = -1.0f;
            for (int a = 0; a < n_sh; ++a) {
              for (int b = a + 1; b < n_sh; ++b) {
                const int ia = sh_idx[a], ib = sh_idx[b];
                const float ddx = sol.Vx[ia] - sol.Vx[ib];
                const float ddy = sol.Vy[ia] - sol.Vy[ib];
                const float ddz = sol.Vz[ia] - sol.Vz[ib];
                const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                if (d2 > max_d2) {
                  max_d2 = d2;
                  v0 = ia;
                  v1 = ib;
                }
              }
            }
          }
          if (n_vis < 64) {
            const float p0x = uvx[v0], p0y = uvy[v0];
            const float p1x = uvx[v1], p1y = uvy[v1];
            const float abx = p1x - p0x, aby = p1y - p0y;
            sm.crease.seg_p0x[n_vis] = p0x;
            sm.crease.seg_p0y[n_vis] = p0y;
            sm.crease.seg_p1x[n_vis] = p1x;
            sm.crease.seg_p1y[n_vis] = p1y;
            sm.crease.seg_abx[n_vis] = abx;
            sm.crease.seg_aby[n_vis] = aby;
            sm.crease.seg_inv_ab2[n_vis] = 1.0f / fmaxf(abx * abx + aby * aby, 1e-9f);
            ++n_vis;
          }
        }
      }
      sm.crease.n_vis_segs = n_vis;

      // Forward crease error (<= 64 segs * 9 samples: fast on thread 0)
      double fwd_sum = 0.0;
      int fwd_cnt = 0;
      const int sw = bd.side_w_roi, sh = bd.side_h_roi;
      const float inv_sc = bd.inv_side_scale;
      for (int si = 0; si < n_vis; ++si) {
        const float p0x = sm.crease.seg_p0x[si], p0y = sm.crease.seg_p0y[si];
        const float abx = sm.crease.seg_abx[si], aby = sm.crease.seg_aby[si];
        const float seg_len = hypotf(abx, aby);
        if (seg_len < 8.0f) continue;
        const float nx = aby / seg_len;
        const float ny = -abx / seg_len;
        for (int ti = 0; ti < 9; ++ti) {
          const float t = 0.15f + (0.70f / 8.0f) * static_cast<float>(ti);
          const float px = p0x + t * abx;
          const float py = p0y + t * aby;
          const int xi = __float2int_rn(px);
          const int yi = __float2int_rn(py);
          if (xi < 0 || xi >= sw || yi < 0 || yi >= sh) continue;
          const int off = yi * sw + xi;
          if (bd.crease_inner[off] == 0) continue;
          const float d_px = fminf(bilinear_sample(bd.crease_dt, sw, sh, px, py), 12.0f);
          const float g_perp = fabsf(bd.crease_gx[off] * nx + bd.crease_gy[off] * ny);
          const float factor = fminf(1.15f, fmaxf(0.55f, 1.15f - 0.55f * fminf(g_perp, 1.0f)));
          const float fe = fminf((d_px * factor) * inv_sc, 5.0f);
          fwd_sum += static_cast<double>(fe) * static_cast<double>(fe);
          ++fwd_cnt;
        }
      }
      sm.crease.fwd_cost = (fwd_cnt > 0) ? (fwd_sum / static_cast<double>(fwd_cnt)) : 0.0;
    }
    __syncthreads();

    // Backward crease error (parallel across all threads)
    double bwd_cost = 0.0;
    if (bd.has_creases && bd.n_crease_pts >= 10) {
      const int n_vis = sm.crease.n_vis_segs;
      if (n_vis == 0) {
        bwd_cost = 25.0;
      } else {
        double local_sum = 0.0;
        const float inv_sc = bd.inv_side_scale;
        for (int i = tid; i < bd.n_crease_pts; i += blockDim.x) {
          const float qx = bd.crease_pts[2 * i + 0];
          const float qy = bd.crease_pts[2 * i + 1];
          float d2_min = 1e30f;
          for (int si = 0; si < n_vis; ++si) {
            const float dx = qx - sm.crease.seg_p0x[si];
            const float dy = qy - sm.crease.seg_p0y[si];
            const float t =
                fminf(1.0f, fmaxf(0.0f, (dx * sm.crease.seg_abx[si] + dy * sm.crease.seg_aby[si]) * sm.crease.seg_inv_ab2[si]));
            const float rx = dx - t * sm.crease.seg_abx[si];
            const float ry = dy - t * sm.crease.seg_aby[si];
            d2_min = fminf(d2_min, rx * rx + ry * ry);
          }
          const float be = fminf(sqrtf(d2_min) * inv_sc, 5.0f);
          local_sum += static_cast<double>(be) * static_cast<double>(be);
        }
        const double total_bwd = block_reduce_1(sm, local_sum);
        bwd_cost = total_bwd / static_cast<double>(bd.n_crease_pts);
      }
    }
    if (tid == 0) {
      const double raw_crease = 0.5 * sm.crease.fwd_cost + 0.5 * bwd_cost;
      const double base_c = sm.cost_d + (sm.cost_s > 0.0 ? sm.cost_s : 0.0);
      const double scale_f = fmin(2.4, fmax(1.0, base_c / 3000.0));
      sm.cost_crease = (static_cast<double>(kCreaseWeight) * scale_f) * raw_crease;
    }
    __syncthreads();
  }
}

// Stage 2 Kernel: 1 block per refined candidate
__global__ void lm_stage2_kernel(const DevBlockData* blocks, const Stage2Job* jobs, int n_jobs,
                                 GpuCandFitResult* out_results) {
  const int jid = blockIdx.x;
  if (jid >= n_jobs) return;
  __shared__ LmSmem sm;

  const Stage2Job job = jobs[jid];
  const DevBlockData& bd = blocks[job.block_idx];
  const bool use_two_stage = (bd.use_two_stage != 0);

  if (use_two_stage) {
    const int iters = bd.use_two_stage == 2 ? 18 : 32;
    run_lm_block(sm, bd, job.kind, job.pose, job.p_init, 0.2, 0.01, iters, false, true);
  } else {
    if (threadIdx.x == 0) {
      sm.npar = (job.kind == GPU_KIND_BOX) ? 3 : 2;
      sm.P = sm.npar + 3;
      for (int i = 0; i < sm.P; ++i) sm.p[i] = job.p_init[i];
    }
    __syncthreads();
  }

  eval_final_breakdown_and_crease(sm, bd, job.kind, job.pose);

  if (threadIdx.x == 0) {
    GpuCandFitResult& r = out_results[job.out_slot];
    r.kind = job.kind;
    r.pose = job.pose;
    r.npar = sm.npar;
    r.valid = 1;
    for (int i = 0; i < 3; ++i) {
      if (i < sm.npar) {
        const double raw = fabs(sm.p[i]) + 1.0;
        r.params[i] = fmin(static_cast<double>(kMaxDim), fmax(static_cast<double>(kMinDim), raw));
      } else {
        r.params[i] = 0.0;
      }
      r.xyt[i] = sm.p[sm.npar + i];
    }
    r.cost_d = sm.cost_d;
    r.cost_s = sm.cost_s;
    r.cost_side = sm.cost_side;
    r.cost_crease = sm.cost_crease;
    double tot = sm.cost_d;
    if (bd.has_top_sil) tot += sm.cost_s;
    if (bd.has_side_sil) tot += sm.cost_side + sm.cost_crease;
    r.cost = tot;
  }
}

}  // namespace
}  // namespace vision::gpu_fit

extern "C" {

int gpu_fit_available(void) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return count > 0 ? 1 : 0;
}

void gpu_fit_struct_sizes(int32_t* sz_input, int32_t* sz_result, int32_t* sz_gauss) {
  if (sz_input) *sz_input = static_cast<int32_t>(sizeof(GpuBlockFitInput));
  if (sz_result) *sz_result = static_cast<int32_t>(sizeof(GpuCandFitResult));
  if (sz_gauss) *sz_gauss = static_cast<int32_t>(sizeof(GpuGauss3));
}

int gpu_fit_blocks_batch(const GpuBlockFitInput* inputs, int32_t n_blocks,
                         GpuCandFitResult* out_results, int32_t* out_counts) {
  using namespace vision::gpu_fit;
  if (!inputs || !out_results || !out_counts || n_blocks <= 0) return -1;

  std::lock_guard<std::mutex> lock(global_arena_mutex());
  MappedArena& arena = global_arena();
  if (!arena.ensure_stream()) return -2;

  // 1. Compute total mapped memory required
  int32_t total_s1 = 0;
  std::size_t bytes = MappedArena::aligned_add(0, static_cast<std::size_t>(n_blocks) * sizeof(DevBlockData));
  for (int32_t b = 0; b < n_blocks; ++b) {
    const GpuBlockFitInput& in = inputs[b];
    const int32_t ns = std::min<int32_t>(in.n_starts, GPU_FIT_MAX_STARTS);
    total_s1 += ns;
    if (in.use_two_stage) {
      bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_c_own) * 3 * sizeof(float));
      bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_c_bg) * 3 * sizeof(float));
      bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_c_bg) * sizeof(float));
      bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_c_bg) * sizeof(float));
    }
    bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_f_own) * 3 * sizeof(float));
    bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_f_bg) * 3 * sizeof(float));
    bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_f_bg) * sizeof(float));
    bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_f_bg) * sizeof(float));
    if (in.has_top_sil && in.top_w > 0 && in.top_h > 0 && in.top_sdt && in.top_unk) {
      const std::size_t tpx = static_cast<std::size_t>(in.top_w) * static_cast<std::size_t>(in.top_h);
      bytes = MappedArena::aligned_add(bytes, tpx * sizeof(float));
      bytes = MappedArena::aligned_add(bytes, tpx * sizeof(uint8_t));
      if (in.n_top_edge > 0 && in.top_edge) {
        bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_top_edge) * 2 * sizeof(float));
      }
    }
    if (in.has_side_sil && in.side_w_roi > 0 && in.side_h_roi > 0 && in.side_sdt && in.side_unk) {
      const std::size_t spx = static_cast<std::size_t>(in.side_w_roi) * static_cast<std::size_t>(in.side_h_roi);
      bytes = MappedArena::aligned_add(bytes, spx * sizeof(float));
      bytes = MappedArena::aligned_add(bytes, spx * sizeof(uint8_t));
      if (in.n_side_edge > 0 && in.side_edge) {
        bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_side_edge) * 2 * sizeof(float));
      }
      if (in.has_crease_maps && in.side_err_px <= 3.0f && in.crease_inner && in.crease_dt && in.crease_gx &&
          in.crease_gy) {
        bytes = MappedArena::aligned_add(bytes, spx * sizeof(uint8_t));
        bytes = MappedArena::aligned_add(bytes, spx * sizeof(float));
        bytes = MappedArena::aligned_add(bytes, spx * sizeof(float));
        bytes = MappedArena::aligned_add(bytes, spx * sizeof(float));
        if (in.n_crease_pts > 0 && in.crease_pts) {
          bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(in.n_crease_pts) * 2 * sizeof(float));
        }
      }
    }
  }
  const int32_t max_s2 = n_blocks * GPU_FIT_MAX_CANDS;
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(total_s1) * sizeof(Stage1Job));
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(total_s1) * sizeof(Stage1Out));
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(max_s2) * sizeof(Stage2Job));
  bytes = MappedArena::aligned_add(bytes, static_cast<std::size_t>(max_s2) * sizeof(GpuCandFitResult));

  if (!arena.reserve(bytes + 4096)) return -3;
  arena.reset();

  // 2. Pack all blocks into unified mapped arena
  DevBlockData* d_blocks = arena.alloc<DevBlockData>(n_blocks);
  Stage1Job* d_s1_jobs = arena.alloc<Stage1Job>(total_s1);
  Stage1Out* d_s1_outs = arena.alloc<Stage1Out>(total_s1);
  Stage2Job* d_s2_jobs = arena.alloc<Stage2Job>(max_s2);
  GpuCandFitResult* d_s2_outs = arena.alloc<GpuCandFitResult>(max_s2);

  int32_t s1_cursor = 0;
  std::vector<int32_t> s1_block_offset(n_blocks + 1, 0);

  for (int32_t b = 0; b < n_blocks; ++b) {
    const GpuBlockFitInput& in = inputs[b];
    DevBlockData& bd = d_blocks[b];
    std::memset(&bd, 0, sizeof(bd));
    std::memcpy(bd.O, in.O, sizeof(bd.O));
    bd.z_floor = in.z_floor;
    bd.obs_cells = in.obs_cells;
    bd.side_w = in.side_w;
    bd.area_lim = in.area_lim;
    bd.top_occluded = in.top_occluded;
    bd.use_two_stage = in.use_two_stage;

    if (in.use_two_stage) {
      bd.n_c_own = in.n_c_own;
      bd.n_c_bg = in.n_c_bg;
      bd.c_own_xyz = arena.copy_in(in.c_own_xyz, static_cast<std::size_t>(in.n_c_own) * 3);
      bd.c_bg_dir = arena.copy_in(in.c_bg_dir, static_cast<std::size_t>(in.n_c_bg) * 3);
      bd.c_bg_z = arena.copy_in(in.c_bg_z, static_cast<std::size_t>(in.n_c_bg));
      bd.c_bg_len = arena.copy_in(in.c_bg_len, static_cast<std::size_t>(in.n_c_bg));
    }
    bd.n_f_own = in.n_f_own;
    bd.n_f_bg = in.n_f_bg;
    bd.f_own_xyz = arena.copy_in(in.f_own_xyz, static_cast<std::size_t>(in.n_f_own) * 3);
    bd.f_bg_dir = arena.copy_in(in.f_bg_dir, static_cast<std::size_t>(in.n_f_bg) * 3);
    bd.f_bg_z = arena.copy_in(in.f_bg_z, static_cast<std::size_t>(in.n_f_bg));
    bd.f_bg_len = arena.copy_in(in.f_bg_len, static_cast<std::size_t>(in.n_f_bg));

    if (in.has_top_sil && in.top_w > 0 && in.top_h > 0 && in.top_sdt && in.top_unk) {
      bd.has_top_sil = 1;
      bd.top_w = in.top_w;
      bd.top_h = in.top_h;
      bd.n_top_edge = (in.n_top_edge > 0 && in.top_edge) ? in.n_top_edge : 0;
      std::memcpy(bd.top_R, in.top_R, sizeof(bd.top_R));
      std::memcpy(bd.top_t, in.top_t, sizeof(bd.top_t));
      bd.top_fx = in.top_fx;
      bd.top_fy = in.top_fy;
      bd.top_cx = in.top_cx;
      bd.top_cy = in.top_cy;
      const std::size_t tpx = static_cast<std::size_t>(in.top_w) * static_cast<std::size_t>(in.top_h);
      bd.top_sdt = arena.copy_in(in.top_sdt, tpx);
      bd.top_unk = arena.copy_in(in.top_unk, tpx);
      bd.top_edge = (bd.n_top_edge > 0) ? arena.copy_in(in.top_edge, static_cast<std::size_t>(bd.n_top_edge) * 2) : nullptr;
    }

    if (in.has_side_sil && in.side_w_roi > 0 && in.side_h_roi > 0 && in.side_sdt && in.side_unk) {
      bd.has_side_sil = 1;
      bd.side_w_roi = in.side_w_roi;
      bd.side_h_roi = in.side_h_roi;
      bd.n_side_edge = (in.n_side_edge > 0 && in.side_edge) ? in.n_side_edge : 0;
      std::memcpy(bd.side_R, in.side_R, sizeof(bd.side_R));
      std::memcpy(bd.side_t, in.side_t, sizeof(bd.side_t));
      std::memcpy(bd.side_cam_pos, in.side_cam_pos, sizeof(bd.side_cam_pos));
      bd.side_fx = in.side_fx;
      bd.side_fy = in.side_fy;
      bd.side_cx = in.side_cx;
      bd.side_cy = in.side_cy;
      std::memcpy(bd.side_dist, in.side_dist, sizeof(bd.side_dist));
      bd.inv_side_scale = 1.0f / std::max(in.side_scale, 0.5f);
      bd.side_err_px = in.side_err_px;
      const std::size_t spx = static_cast<std::size_t>(in.side_w_roi) * static_cast<std::size_t>(in.side_h_roi);
      bd.side_sdt = arena.copy_in(in.side_sdt, spx);
      bd.side_unk = arena.copy_in(in.side_unk, spx);
      bd.side_edge =
          (bd.n_side_edge > 0) ? arena.copy_in(in.side_edge, static_cast<std::size_t>(bd.n_side_edge) * 2) : nullptr;
      if (in.has_crease_maps && in.side_err_px <= 3.0f && in.crease_inner && in.crease_dt && in.crease_gx &&
          in.crease_gy) {
        bd.has_crease_maps = 1;
        bd.has_creases = in.has_creases;
        bd.n_crease_pts = (in.n_crease_pts > 0 && in.crease_pts) ? in.n_crease_pts : 0;
        bd.crease_inner = arena.copy_in(in.crease_inner, spx);
        bd.crease_dt = arena.copy_in(in.crease_dt, spx);
        bd.crease_gx = arena.copy_in(in.crease_gx, spx);
        bd.crease_gy = arena.copy_in(in.crease_gy, spx);
        bd.crease_pts =
            (bd.n_crease_pts > 0) ? arena.copy_in(in.crease_pts, static_cast<std::size_t>(bd.n_crease_pts) * 2) : nullptr;
      }
    }

    s1_block_offset[b] = s1_cursor;
    const int32_t ns = std::min<int32_t>(in.n_starts, GPU_FIT_MAX_STARTS);
    for (int32_t s = 0; s < ns; ++s) {
      Stage1Job& job = d_s1_jobs[s1_cursor++];
      job.block_idx = b;
      job.kind = in.start_kind[s];
      job.pose = in.start_pose[s];
      job.cand_idx = in.start_cand[s];
      std::memcpy(job.p0, in.start_p0 + s * 6, 6 * sizeof(double));
    }
  }
  s1_block_offset[n_blocks] = s1_cursor;

  // 3. Launch Stage 1 kernel across all (block, start)
  if (total_s1 > 0) {
    lm_stage1_kernel<<<static_cast<unsigned>(total_s1), 128, 0, arena.stream()>>>(d_blocks, d_s1_jobs, total_s1,
                                                                                  d_s1_outs);
    if (cudaGetLastError() != cudaSuccess) return -4;
    if (cudaStreamSynchronize(arena.stream()) != cudaSuccess) return -5;
  }

  // 4. Pick best start per (kind, pose) candidate and select top-K for Stage 2
  int32_t total_s2 = 0;
  for (int32_t b = 0; b < n_blocks; ++b) {
    const GpuBlockFitInput& in = inputs[b];
    const int32_t n_cands = std::min<int32_t>(in.n_cands, GPU_FIT_MAX_CANDS);
    struct CandBest {
      bool set = false;
      int32_t kind = 0;
      int32_t pose = 0;
      double cost = 1e300;
      double p[6]{};
    };
    CandBest bests[GPU_FIT_MAX_CANDS];
    for (int32_t j = s1_block_offset[b]; j < s1_block_offset[b + 1]; ++j) {
      const Stage1Job& job = d_s1_jobs[j];
      const Stage1Out& out = d_s1_outs[j];
      const int32_t c = job.cand_idx;
      if (c < 0 || c >= n_cands) continue;
      const double safe_cost = std::isfinite(out.cost) ? out.cost : 1e300;
      if (!bests[c].set || safe_cost < bests[c].cost) {
        bests[c].set = true;
        bests[c].kind = job.kind;
        bests[c].pose = job.pose;
        bests[c].cost = safe_cost;
        std::memcpy(bests[c].p, out.p, 6 * sizeof(double));
      }
    }
    std::vector<int32_t> order;
    order.reserve(n_cands);
    for (int32_t c = 0; c < n_cands; ++c) {
      if (bests[c].set) order.push_back(c);
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t c) { return bests[a].cost < bests[c].cost; });
    const int32_t keep = in.use_two_stage ? std::min<int32_t>(static_cast<int32_t>(order.size()),
                                                              in.top_k > 0 ? in.top_k : GPU_FIT_TOP_K)
                                          : static_cast<int32_t>(order.size());
    out_counts[b] = keep;
    for (int32_t k = 0; k < keep; ++k) {
      const CandBest& cb = bests[order[k]];
      Stage2Job& job = d_s2_jobs[total_s2++];
      job.block_idx = b;
      job.kind = cb.kind;
      job.pose = cb.pose;
      job.out_slot = b * GPU_FIT_MAX_CANDS + k;
      std::memcpy(job.p_init, cb.p, 6 * sizeof(double));
    }
  }

  // 5. Launch Stage 2 kernel across all (block, refined_cand)
  if (total_s2 > 0) {
    lm_stage2_kernel<<<static_cast<unsigned>(total_s2), 256, 0, arena.stream()>>>(d_blocks, d_s2_jobs, total_s2,
                                                                                  d_s2_outs);
    if (cudaGetLastError() != cudaSuccess) return -6;
    if (cudaStreamSynchronize(arena.stream()) != cudaSuccess) return -7;
  }

  // 6. Copy and sort each block's results by ascending final cost
  for (int32_t b = 0; b < n_blocks; ++b) {
    const int32_t cnt = out_counts[b];
    GpuCandFitResult* dst = out_results + b * GPU_FIT_MAX_CANDS;
    const GpuCandFitResult* src = d_s2_outs + b * GPU_FIT_MAX_CANDS;
    if (cnt > 0) {
      std::memcpy(dst, src, static_cast<std::size_t>(cnt) * sizeof(GpuCandFitResult));
      for (int32_t k = 0; k < cnt; ++k) {
        if (!std::isfinite(dst[k].cost)) dst[k].cost = 1e300;
      }
      std::sort(dst, dst + cnt, [](const GpuCandFitResult& a, const GpuCandFitResult& c) { return a.cost < c.cost; });
    }
  }
  return 0;
}

}  // extern "C"
