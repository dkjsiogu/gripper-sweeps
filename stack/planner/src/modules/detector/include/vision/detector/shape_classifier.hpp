#pragma once

// 基于 YOLO-cls (TensorRT 10.3 FP16 GPU 推理) 的颜色无关 3D 几何形状分类器。
// 输入一块积木的 128x128 RGB 裁剪图 (D435i 深度掩膜隔离裁剪图, 或腕部相机去畸变正射俯视裁剪图),
// 一次前向同时输出:
//   - probs: 12 类几何形状的概率分布 (arch/bar/cross/cube/cylinder/hexagon/lblock/octagon/pentagon/rhombus/trapezoid/triangle)
//   - embed: L2 归一化倒数第二层视觉特征向量 (供未知异形积木余弦距离防混槽比对)
// 线程安全: BlockDetector (D435i) 与 WristCamera (腕部相机) 可共享同一个 GPU 引擎实例。

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace vision::detector {

struct ShapePrediction {
  int class_id = -1;
  std::string shape;
  float confidence = 0.0f;
  std::vector<float> probs;
  std::vector<float> embed;

  bool valid() const { return class_id >= 0 && !shape.empty() && !probs.empty(); }
};

/// 单块积木在原图中的裁剪框与所属分割区域编号 (用于全 GPU 零拷贝批处理预处理)
struct ShapeRoi {
  int ix0 = 0;
  int iy0 = 0;
  int ix1 = 0;
  int iy1 = 0;
  int region_id = 0;
  bool valid = false;
};

class ShapeClassifier {
 public:
  ~ShapeClassifier();

  /// 加载 TensorRT 引擎 (.engine) 和类别表 (.txt)。
  /// 若传入 .onnx 会自动优先查找同目录同名 .engine; 未找到或无 TensorRT 运行时则返回空指针 (优雅回退几何规则)。
  static std::shared_ptr<ShapeClassifier> load(const std::string& model_path, const std::string& labels_path = {});

  bool ready() const;
  int input_size() const;
  int max_batch() const;
  const std::vector<std::string>& labels() const;

  ShapePrediction classify(const cv::Mat& bgr_crop) const;
  std::vector<ShapePrediction> classify_batch(const std::vector<cv::Mat>& bgr_crops) const;

  /// 全 GPU 零拷贝批处理: 直接从原图 (BGR8) + 缩小标签图 (CV_32S) 裁剪、柔化邻块、缩放并转 RGB CHW 喂给 TensorRT。
  /// 若未编译 CUDA 或不满足条件自动平滑回退 CPU 裁剪 + classify_batch。
  std::vector<ShapePrediction> classify_rois(const cv::Mat& full_bgr, const cv::Mat& labels_i32, double scale,
                                             const cv::Vec3b& tray_bgr, const std::vector<ShapeRoi>& rois) const;

  /// 多视角概率与特征融合 (例如 D435i 斜视 + 腕部去畸变俯视)
  static ShapePrediction fuse(const ShapePrediction& a, float weight_a, const ShapePrediction& b, float weight_b,
                              const std::vector<std::string>& labels);

  /// 融合 3D 深度几何先验: 长宽比消歧 cube vs bar, 深度棱提示侧躺三棱柱/圆柱
  static ShapePrediction apply_depth_prior(const ShapePrediction& pred, float length_mm, float width_mm, float fill,
                                           bool ridge, const std::vector<std::string>& labels);

  /// 两个 L2 归一化特征向量的余弦距离 (0 = 相同, 1 = 正交; 维数不匹配或空返回 0)
  static float embed_distance(const std::vector<float>& a, const std::vector<float>& b);

 private:
  struct Impl;
  explicit ShapeClassifier(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace vision::detector
