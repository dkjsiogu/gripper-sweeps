#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#ifdef VISION_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace vision::detector::cuda {

/// 单块积木的 GPU 裁剪与邻块柔化规格 (用于 TensorRT ShapeClassifier 零拷贝批处理预处理)
struct RoiCropSpec {
  int ix0 = 0;
  int iy0 = 0;
  int ix1 = 0;
  int iy1 = 0;
  int region_id = 0;
  int valid = 0;
};

#ifdef VISION_HAS_CUDA

/// 每个 ShapeClassifier 实例独享的零拷贝裁剪暂存区 (彻底消除多线程/多引擎并发竞态)
struct ShapeCropStage;
ShapeCropStage* create_shape_crop_stage();
void destroy_shape_crop_stage(ShapeCropStage* stage);

/// CUDA 是否可用
bool available();

/// 创建由 CUDA 统一内存 (cudaHostAllocMapped) 支撑的 cv::Mat (CPU/GPU 零拷贝共享)
cv::Mat create_mapped_mat(cv::Size size, int type);

/// 融合 Scene::build: 彩色降采样 + 深度抽稀 + 高斯平滑 + BGR->Lab + Hue (一条 CUDA stream 流水线)
/// 返回 true 表示已由 GPU 完成; false 表示不满足快速路径条件, 调用方回退 CPU
bool build_scene(const cv::Mat& color_bgr, const cv::Mat& depth_16u, int scale,
                 cv::Mat& out_color, cv::Mat& out_depth, cv::Mat& out_lab, cv::Mat& out_hue);

/// 单独缩小 16 位深度图 (与 build_scene 一致)
bool shrink_depth_map(const cv::Mat& depth_16u, int scale, cv::Size size, cv::Mat& out_depth);

/// 单独计算降采样模糊 Lab (与 build_scene 一致)
bool color_to_lab(const cv::Mat& color_bgr, int scale, cv::Size size, cv::Mat& out_lab);

/// Scene::set_table GPU 内核
bool set_table(const cv::Mat& depth_f32, double fx, double fy, double cx, double cy,
               const cv::Vec3d& normal, double camera_height, cv::Mat& out_height);

/// Scene::set_background GPU 内核
bool set_background(const cv::Mat& depth_f32, const cv::Mat& bg_depth_f32, const cv::Mat& height_f32,
                    const cv::Mat& lab_f32, const cv::Mat& bg_lab_f32,
                    const cv::Mat& ov_dil_u8, const cv::Mat& ov_min_f32, const cv::Mat& ov_max_f32,
                    float min_height, float wall_height, cv::Mat& out_bg_fg, cv::Mat& out_bg_static);

/// Scene::neutralize_hue GPU 内核
bool neutralize_hue(const cv::Mat& lab_f32, const cv::Vec3f& floor_lab, cv::Mat& out_hue);

/// 融合 Batch Crop + BorderReplicate + 邻块 5x5 膨胀柔化 + Bilinear/Area Resize + BGR->RGB Float CHW
/// 直接从统一内存原图写入 TensorRT 零拷贝输入张量 d_out_nchw (在同一 CUDA stream 上排队, 不阻塞主机)
/// 调用方必须持有该 stage 的独占锁并在下次复用或释放 stage 前同步 stream。
bool enqueue_shape_crops(ShapeCropStage* stage, const cv::Mat& color_bgr, const cv::Mat& labels_i32, double scale,
                         const cv::Vec3b& tray_bgr, const std::vector<RoiCropSpec>& specs,
                         int out_size, float* d_out_nchw, cudaStream_t stream);

#endif  // VISION_HAS_CUDA

}  // namespace vision::detector::cuda
