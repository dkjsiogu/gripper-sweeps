#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Stage 1: Batch Dual-View 3D Solid Levenberg-Marquardt Fitter ----

#define GPU_FIT_MAX_STARTS 41
#define GPU_FIT_MAX_CANDS 15
#define GPU_FIT_TOP_K 7

// Kind IDs matching tools/identity.py KINDS order:
//   0: 长方体 (npar=3, pose 0="-")
//   1: 三棱柱 (npar=2, pose 0="立", 1="躺")
//   2: 五棱柱 (npar=2, pose 0="立", 1="躺")
//   3: 六棱柱 (npar=2, pose 0="立", 1="躺")
//   4: 圆柱   (npar=2, pose 0="立", 1="躺")
//   5: 三棱锥 (npar=2, pose 0="立", 1="侧")
//   6: 四棱锥 (npar=2, pose 0="立", 1="侧")
//   7: 圆锥   (npar=2, pose 0="立", 1="侧")
enum GpuSolidKind {
  GPU_KIND_BOX = 0,
  GPU_KIND_PRISM3 = 1,
  GPU_KIND_PRISM5 = 2,
  GPU_KIND_PRISM6 = 3,
  GPU_KIND_CYLINDER = 4,
  GPU_KIND_PYRAMID3 = 5,
  GPU_KIND_PYRAMID4 = 6,
  GPU_KIND_CONE = 7,
};

typedef struct GpuBlockFitInput {
  // Camera & block geometry
  float O[3];
  float z_floor;
  float obs_cells;
  float side_w;
  float area_lim;
  int32_t top_occluded;
  int32_t use_two_stage;  // 0 = single stage, 1 = full, 2 = sparse split trial
  int32_t n_starts;
  int32_t n_cands;
  int32_t top_k;

  // Starts (up to 41 per block)
  int32_t start_kind[GPU_FIT_MAX_STARTS];
  int32_t start_pose[GPU_FIT_MAX_STARTS];
  int32_t start_cand[GPU_FIT_MAX_STARTS];
  int32_t pad_starts;
  double start_p0[GPU_FIT_MAX_STARTS * 6];

  // Coarse depth evidence (step=5)
  const float* c_own_xyz;  // [n_c_own * 3]
  const float* c_bg_dir;   // [n_c_bg * 3]
  const float* c_bg_z;     // [n_c_bg]
  const float* c_bg_len;   // [n_c_bg]
  int32_t n_c_own;
  int32_t n_c_bg;

  // Fine depth evidence (step=3)
  const float* f_own_xyz;  // [n_f_own * 3]
  const float* f_bg_dir;   // [n_f_bg * 3]
  const float* f_bg_z;     // [n_f_bg]
  const float* f_bg_len;   // [n_f_bg]
  int32_t n_f_own;
  int32_t n_f_bg;

  // Top silhouette (optional)
  int32_t has_top_sil;
  int32_t top_w;
  int32_t top_h;
  int32_t n_top_edge;
  float top_R[9];
  float top_t[3];
  float top_fx;
  float top_fy;
  float top_cx;
  float top_cy;
  const float* top_sdt;    // [top_h * top_w]
  const uint8_t* top_unk;  // [top_h * top_w]
  const float* top_edge;   // [n_top_edge * 2]

  // Side silhouette (optional)
  int32_t has_side_sil;
  int32_t side_w_roi;
  int32_t side_h_roi;
  int32_t n_side_edge;
  float side_R[9];
  float side_t[3];
  float side_cam_pos[3];
  float side_fx;
  float side_fy;
  float side_cx;
  float side_cy;
  float side_dist[8];
  float side_scale;
  float side_err_px;
  int32_t has_crease_maps;
  int32_t has_creases;
  int32_t n_crease_pts;
  int32_t pad_side;
  const float* side_sdt;       // [side_h_roi * side_w_roi]
  const uint8_t* side_unk;     // [side_h_roi * side_w_roi]
  const float* side_edge;      // [n_side_edge * 2]
  const uint8_t* crease_inner; // [side_h_roi * side_w_roi]
  const float* crease_dt;      // [side_h_roi * side_w_roi]
  const float* crease_gx;      // [side_h_roi * side_w_roi]
  const float* crease_gy;      // [side_h_roi * side_w_roi]
  const float* crease_pts;     // [n_crease_pts * 2]
} GpuBlockFitInput;

typedef struct GpuCandFitResult {
  int32_t kind;
  int32_t pose;
  int32_t npar;
  int32_t valid;
  double params[3];
  double xyt[3];
  double cost;
  double cost_d;
  double cost_s;
  double cost_side;
  double cost_crease;
} GpuCandFitResult;

// Check if CUDA GPU is available (returns 1 if available, 0 otherwise).
int gpu_fit_available(void);

// Return ABI struct sizes for runtime ctypes validation.
void gpu_fit_struct_sizes(int32_t* sz_input, int32_t* sz_result, int32_t* sz_gauss);

// Batch-fit n_blocks blocks on GPU.
// out_results must have capacity >= n_blocks * GPU_FIT_MAX_CANDS.
// out_counts must have capacity >= n_blocks (number of sorted results per block).
// Returns 0 on success, non-zero on error.
int gpu_fit_blocks_batch(const GpuBlockFitInput* inputs, int32_t n_blocks,
                         GpuCandFitResult* out_results, int32_t* out_counts);

// ---- Stage 2: GPU Scene Segmentation, Background Diff, Split & Drop Verifier ----

// Fused depth(uint16) -> gantry XYZ (float32 H*W*3) + rise (float32 H*W) + ok_mask (uint8 H*W).
// If bg_depth / ov_dil / ov_dmin / ov_dmax are NULL, static-bg filtering is skipped.
// If out_ok is NULL, only pts and rise are written.
// has_gripper: 0 or 1; gripper_xyzr = [gx, gy, gz, radius + margin].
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
                          float* out_pts, float* out_rise, uint8_t* out_ok);

// Fused shadow-free background subtraction + open(3x3) + close(5x5) on GPU.
// img, bg: uint8 BGR [h * w * 3]
// bg_noise: optional float32 [h * w] (NULL if none)
// roi_mask: optional uint8 [h * w] (NULL if none)
// out_fg: uint8 [h * w] (0 or 1)
int gpu_shadow_free_fg(const uint8_t* img, const uint8_t* bg, int32_t h, int32_t w,
                       const float* bg_noise, const uint8_t* roi_mask, uint8_t* out_fg);

// Fused RampDropVerifier GPU diff (stateless):
// Computes fg_before, fg_after, ramp_fg_px, hole_chg_px, and gone_m (opened 7x7).
int gpu_ramp_drop_diff(const uint8_t* before_bgr, const uint8_t* after_bgr, const uint8_t* bg_bgr,
                       int32_t h, int32_t w, const float* bg_noise,
                       const uint8_t* tray_flat_mask, const uint8_t* ramp_mask, const uint8_t* hole_mask,
                       uint8_t* out_gone_m, int32_t* out_ramp_px, int32_t* out_hole_chg_px);

// Persistent cached RampDropVerifier GPU session (caches bg + noise + 3 masks in unified memory once):
void* gpu_ramp_drop_create(const uint8_t* bg_bgr, int32_t h, int32_t w, const float* bg_noise,
                           const uint8_t* tray_flat_mask, const uint8_t* ramp_mask, const uint8_t* hole_mask);
int gpu_ramp_drop_run(void* handle, const uint8_t* before_bgr, const uint8_t* after_bgr,
                      uint8_t* out_gone_m, int32_t* out_ramp_px, int32_t* out_hole_chg_px);
void gpu_ramp_drop_destroy(void* handle);

// Fast GPU BGR8 -> OpenCV uint8 Lab [h * w * 3].
int gpu_bgr_to_lab_u8(const uint8_t* bgr, int32_t h, int32_t w, uint8_t* out_lab);

// Fast GPU ROI GMM scoring for Silhouette / SideSilhouette.
// lab_u8: OpenCV-range uint8 Lab [h * w * 3].
// mix_b / mix_t: arrays of GpuGauss3 (up to 6 components each).
// A zero lightness precision row and column select a chroma-only model.
// Outputs mask_u8 [h * w] = (score_b < score_t) & (m2_b < max_m2_b) (if max_m2_b > 0).
typedef struct GpuGauss3 {
  float mu[3];
  float inv_cov[9];
  float log_det_minus_2logw;
  float pad[3];
} GpuGauss3;

int gpu_gmm_score_lab_u8(const uint8_t* lab_u8, int32_t h, int32_t w,
                         const GpuGauss3* mix_b, int32_t nb,
                         const GpuGauss3* mix_t, int32_t nt,
                         float max_m2_b, uint8_t* out_mask);

// Score the side-view seam cuts on the CPU in one pass per candidate.
// xy: float32 [n * 2], features: [n * 4] (edge, valley, texture, height), visible: uint8 [n].
// projections and cuts are angle-major. Returns the flattened cut index, -1 if none, -2 on invalid input.
int vision_side_split_best(const float* xy, const float* features, const uint8_t* visible, int32_t n,
                           const double* projections, const double* cuts, int32_t n_angles,
                           int32_t cuts_per_angle, int32_t min_part, float g_ref, float whole_area);

// Convex-solid ray intersections on the CPU. Geometry is already in solid coordinates.
// hits has n_rays entries. misses has one entry for each nonzero own flag, in order.
void vision_solid_rays(const double* origin, const double* rays, const double* depth,
                       const uint8_t* own, int32_t n_rays, const double* normals,
                       const double* offsets, int32_t n_faces, double* hits, double* misses);

// Index of the first sampled Lab point with the most neighbors in the radius.
int32_t vision_color_mode_seed(const float* lab, int32_t n, int32_t stride, float radius_sq);

// Exact parallel GPU search for split_convex_xy best cut line over 36 angles x cuts.
// pts_xy: int32 [n_pts * 2] (x, y integer grid coords)
// pts_h:  float32 [n_pts] (heights)
// Returns 1 if a valid split was found (writes best nx, ny, t, score), 0 if no split, <0 on error.
int gpu_split_convex_xy_best(const int32_t* pts_xy, const float* pts_h, int32_t n_pts,
                             float whole_area, float solidity, float min_area,
                             float* out_nx, float* out_ny, float* out_t, float* out_score);

// Fast GPU evaluation of exact_poly_signed_dist for multiple polygons against a set of query points
// (used by sidecal.py _refine_pose_union).
// polys_xy: concatenated vertices [total_verts * 2]
// poly_offsets: [n_polys + 1]
// query_xy: [n_pts * 2]
// out_min_dist: [n_pts] min signed distance across all polygons
int gpu_union_poly_signed_dist(const float* polys_xy, const int32_t* poly_offsets, int32_t n_polys,
                               const float* query_xy, int32_t n_pts, float* out_min_dist);

#ifdef __cplusplus
}
#endif
