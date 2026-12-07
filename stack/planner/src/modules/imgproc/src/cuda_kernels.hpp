#pragma once

// imgproc 的 CUDA 内核 (实现在 cuda_kernels.cu)。普通的 .cpp 调这里的函数就行, 不用写 CUDA 语法。
// 每个函数只是把内核放进 stream 排队, 不等它做完; 要用结果前先同步 stream。

#include <cstdint>

#include <cuda_runtime_api.h>

namespace vision::detail {

/// YUYV / UYVY -> BGR8 (+ 可选 256x3 ColorGains LUT 融合), 和 OpenCV cvtColor + cv::LUT 逐位一致。width 必须是偶数
void launch_yuyv_to_bgr(const std::uint8_t* src, std::uint8_t* dst, int width, int height, bool uyvy,
                        const std::uint8_t* bgr_lut, cudaStream_t stream);

/// BGR8 原地应用 256x3 ColorGains LUT (和 cv::LUT 逐位一致; 用于 Bayer/RGB8/BGR8 后处理融合)
void launch_apply_lut_bgr(std::uint8_t* bgr, int n_pixels, const std::uint8_t* bgr_lut, cudaStream_t stream);

/// 深度对齐的参数 (主机和 GPU 用的是同一个定义)
struct AlignParams {
  int dw, dh;  ///< 深度图尺寸
  int cw, ch;  ///< 彩色图尺寸
  float fx, fy, cx, cy;
  float k1, k2, p1, p2, k3;
  int distort;  ///< 彩色相机有没有畸变
  float tx, ty, tz;
  float units;  ///< 深度单位 (米)
  float to_mm;
  int already_mm;  ///< 深度单位正好是 1 毫米
  int max_span;
};

/// 深度图投影到彩色图: 每个彩色像素取最近的点, 写进 32 位 z-buffer。zbuf 要先全部填成 0xFF。
/// rays: 深度图每个像素角点的射线, (dw + 1) x (dh + 1) 个 xyz (见 depth_rays.hpp)
void launch_align_depth(const std::uint16_t* depth, const float* rays, std::uint32_t* zbuf, const AlignParams& p,
                        cudaStream_t stream);

/// z-buffer -> 16 位深度图 (毫米, 0 = 没有深度), 一共 n 个像素
void launch_finalize_depth(const std::uint32_t* zbuf, std::uint16_t* out, int n, cudaStream_t stream);

}  // namespace vision::detail
