#pragma once

// 积木识别: 一帧彩色图 + 对齐的深度图 -> 积木列表 (类别 + 在相机坐标系里的位置和顶面形状)。
// 同形状、同颜色的积木算一类。识别器不知道龙门的存在, 换算到龙门坐标是 task 模块 (手眼标定) 的事。
// 算法见 docs/detector.md

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "vision/core/frame.hpp"

namespace vision::detector {

/// 量出来的一块积木的样子。分类就是拿它和每一类的样子 (示教时量的, 或者自动分类时记下的) 比
struct Features {
  cv::Vec3f lab;     ///< 顶面平均颜色 (CIE Lab: L 0~100, a/b 约 -100~100)
  float height = 0;  ///< 顶面离桌面 (mm)
  float length = 0;  ///< 顶面最小外接矩形的长边 (mm)
  float width = 0;   ///< 短边 (mm)
  float fill = 0;    ///< 顶面面积 / 外接矩形面积: 正方形 1, 圆 0.79, 正六边形 0.75, 三角形 0.5
  int corners = 0;   ///< 顶面轮廓有几个角: 三角形 3, 方 4, 六棱柱 6, 圆柱 7 个以上
  bool ridge = false;  ///< 顶上是一条棱 (三角块侧躺, 斜面朝上)。只用来给自动分类的类别起名字 (wedge), 不参与比较
  /// 这一帧托盘底面的颜色 (Lab, 整个底面的中位数), 也就是当时的曝光。分类时拿它把颜色换算到
  /// 示教 (或者第一次看到这一类) 时的曝光下: 相机自动曝光、灯变亮变暗都能抵消。L = 0 表示没量 (不换算)
  cv::Vec3f tray{0, 0, 0};
  /// YOLO-cls + 深度几何先验融合出的形状分类结果 (空 = 未启用神经网络, 回退几何规则)
  std::string shape;
  float shape_conf = 0;            ///< 最佳几何形状置信度 (0~1)
  std::vector<float> shape_probs;  ///< 全形状概率分布 (供腕部相机多视角概率融合)
  std::vector<float> shape_embed;  ///< L2 归一化视觉形状特征向量 (供未知异形防混槽比对)
};

/// 识别出的一块积木。三维坐标在彩色相机坐标系里: X 向右, Y 向下, Z 向前 (离相机的距离), 单位 mm。
struct Block {
  int class_id = -1;   ///< 类别编号 = IDetector::classes() 的下标; -1 = 不认识
  std::string label;   ///< 类别名, 不认识时为空
  float score = 0;     ///< 和这一类有多像, 0~1
  bool partial = false;   ///< 有一部分在画面外: 位置和类别都不可靠, 不要去抓
  bool occluded = false;  ///< 底边被前面的积木挡住了: 量到的顶面可能被截短 (长条看成方块), 先抓前面的
  cv::Point3f top;     ///< 顶面中心 (夹取点), 相机坐标系 (mm)
  cv::Point2f pixel;   ///< top 在彩色图里的位置 (像素)
  std::vector<cv::Point3f> footprint;  ///< 顶面轮廓 (凸多边形), 相机坐标系 (mm)。以后算夹爪朝向用
  std::vector<cv::Point2f> outline;    ///< footprint 投到彩色图里 (像素), 画图用
  /// 顶上有一条棱 (三角块侧躺、斜面朝上; 圆柱侧躺): 棱的两个端点, 相机坐标系 (mm)。空 = 平顶。
  /// 平行夹爪只能夹它两头的端面 (手指合拢方向顺着棱), 夹斜面会往下滑出来
  std::vector<cv::Point3f> ridge;
  Features features;

  /// 整块都看得见: 量出来的形状可信, 可以抓
  bool fully_visible() const { return !partial && !occluded; }
};

/// 不是积木的高东西上的一个点: 托盘的墙、托盘上的凸起 (和托盘一个颜色, 识别器不当积木报)。
/// 夹爪的手指不能压上去: 墙不会被挤开, 手指压在上面或者卡在墙和积木中间, Z 丝杠会把夹爪拽坏
struct Bump {
  cv::Point3f point;  ///< 相机坐标系 (mm)
  float height = 0;   ///< 离桌面 (托盘底面) 多高 (mm)
};

class ShapeClassifier;

class IDetector {
 public:
  virtual ~IDetector() = default;

  /// 在一帧里找积木。frame 要带对齐的深度图和有效的内参, 否则抛 std::invalid_argument
  virtual std::vector<Block> detect(const Frame& frame) = 0;

  /// 上一次 detect() 看到的障碍 (稀疏的点, 见 Bump)。不支持的识别器返回空
  virtual std::vector<Bump> obstacles() const { return {}; }

  /// 认识的类别 (下标就是 Block::class_id)
  virtual const std::vector<std::string>& classes() const = 0;

  /// 共享的 GPU YOLO-cls 几何形状分类器 (供腕部相机复用同一份 TensorRT 引擎, 未启用时返回空)
  virtual std::shared_ptr<ShapeClassifier> shape_classifier() const { return {}; }

  /// 清空自动分类缓存的历史临时类别 (常驻观察模式每帧重清, 避免手放积木产生的瞬态类占满上限)
  virtual void forget() {}
};

/// 按配置创建识别器 (config/picker.yaml 的 detector 一节)
std::unique_ptr<IDetector> make_detector(const cv::FileNode& config);

/// 像素 (u, v) + 这个像素的深度 (mm) -> 相机坐标系里的三维点 (mm)。内参带畸变时先去畸变
cv::Point3f deproject(const Intrinsics& k, cv::Point2f pixel, float depth_mm);

/// 相机坐标系里的点 -> 像素 (带畸变时按畸变模型投影)
cv::Point2f project(const Intrinsics& k, const cv::Point3f& point);

}  // namespace vision::detector
