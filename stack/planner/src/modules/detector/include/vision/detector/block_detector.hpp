#pragma once

// 积木识别器 (深度 + 颜色, 不用神经网络)。一句话: 深度找桌面和高度, 颜色描轮廓, 几何定形状。
//
//   1. 深度图拟合桌面平面 -> 每个像素离桌面多高
//   2. 找托盘 (每帧都找, 光线变了也跟得上): 从深度说是桌面的像素学托盘的颜色; 托盘色的一大片 = 托盘,
//      它在桌面上占的地方就是托盘的范围, 托盘外面的东西不管
//   3. "是东西" = 颜色不像托盘, 或者明显高出桌面又不是托盘色 (墙、凸起和底面是同一种塑料)
//   4. 分块: 色调相同的像素连成一块, 深度有台阶的地方断开 (前面的积木挡住后面的积木);
//      只有一个面 (不像完整积木) 的块和旁边的块合并
//   5. 顶面形状: 积木是竖直的柱体, 它的剪影投到桌面高度和投到顶面高度, 两者的交集正好是顶面。
//      剪影来自 1280x720 的彩色图, 所以轮廓比 480x270 的深度图清楚得多
//   6. 量特征 (颜色、高度、长宽、填充率、角数, 外加这一帧托盘的颜色), 和每一类的样子比 (颜色先按两边托盘的颜色
//      换算到同样的曝光, 再不管明暗地比), 最像而且每一项都在容差内的就是它的类别
//   7. 底边被前面的积木挡住的标成 occluded: 量到的顶面可能被截短了, 先抓前面的。
//      只算画面里贴着它的积木 (中间露出底面的, 底边看得见)。
//      侧面和底边整个被挡住、只看得见顶面的 (深度说剪影全在顶面高度上) 也认, 同样标成 occluded
//   8. 自动分类 (learn, 不用示教): 认不出来、整块看得见的积木, 和学到的类别都不像就开新的一类, 记下它的样子。
//      同一个 BlockDetector 一直用下去, 同一种积木的类别编号就一直不变
// 详细说明见 docs/detector.md

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "vision/detector/detector.hpp"
#include "vision/detector/table.hpp"

namespace vision::detector {

/// 分类时每一项允许差多少。比较时按 "差了几倍容差" 算, 所以各项的单位不同也能放在一起比
struct Tolerance {
  float color = 10;    ///< Lab 色差 (亮度 L 只算一半: 光线一变亮度先变)
  float height = 3;    ///< mm
  float size = 3;      ///< 长、宽 (mm)
  float fill = 0.08f;  ///< 填充率
  float corners = 2;   ///< 角数 (圆的角数不太稳)
};

/// 一类积木示教时量出来的样子。同一类可以有好几个 (比如长条躺着和立着)
struct Prototype {
  int class_id = -1;
  std::string label;
  Features features;
};

struct Match;  // classify.hpp

struct BlockDetectorOptions {
  int downscale = 2;            ///< 彩色图缩小几倍再处理: 2 = 640x360, 20 cm 处约 0.4 mm 一个像素
  float min_height = 6;         ///< 高出桌面多少 (mm) 算东西。积木最矮 14 mm, 深度噪声 1~2 mm
  float color_distance = 4;     ///< 颜色和托盘差多少 (托盘颜色标准差的倍数) 算东西
  float tray_like = 2.5f;       ///< 比这个更像托盘颜色的, 再高也算托盘 (墙、托盘上的凸起)
  float min_lightness = 8;      ///< 比这个暗 (L, 0~100) 的像素颜色不可信, 只看深度
  float min_area = 80;          ///< 顶面小于这个 (mm²) 的不要
  float min_width = 6;          ///< 顶面比这个窄 (mm) 的不要: 托盘的边、反光、线
  float max_distance = 3;       ///< 任何一项差出容差的这么多倍, 就不算这一类
  bool learn = false;           ///< 自动分类: 认不出来的积木自动开新的一类 (配置里 classes: auto)
  /// 自动分类时每一项都在容差的这么多倍以内才算同一类 (比 max_distance 严: 新样子的积木要能开新类)。
  /// 1.5 倍: 高差 4.5 mm、长宽差 4.5 mm、填充率差 0.12 (方和圆)、色差 15 以上就分开
  float same_class = 1.5f;
  float wall_height = 14.0f;    ///< 托盘外墙高度 (mm): 中性/白托盘上高于外墙或位于内区的深度实体按白/灰积木保留
  std::string background;       ///< 空托盘底图目录 (含 top_depth.png / top.png; 空 = 不启用背景差分)
  std::string shape_model;      ///< YOLO-cls TensorRT 引擎路径 (空 = 不启用, 回退几何规则)
  std::string shape_labels;     ///< 形状类别表路径 (空 = 默认同目录 block_shape_labels.txt)
  Tolerance tolerance;

  static BlockDetectorOptions from_yaml(const cv::FileNode& node);
};

class BlockDetector final : public IDetector {
 public:
  /// classes: 全部类别名 (Block::class_id 是它的下标); prototypes: 示教过的样子 (class_id 要对上)
  BlockDetector(std::vector<std::string> classes, std::vector<Prototype> prototypes,
                BlockDetectorOptions options = {});
  ~BlockDetector() override;

  /// 读 config/picker.yaml 的 detector 一节 (classes: auto = 不示教, 自动分类)
  static std::unique_ptr<BlockDetector> from_yaml(const cv::FileNode& config);

  std::vector<Block> detect(const Frame& frame) override;
  /// 全部类别: 示教的在前, 自动分类学到的接在后面 (越学越多)
  const std::vector<std::string>& classes() const override { return classes_; }
  std::vector<Bump> obstacles() const override { return obstacles_; }
  std::shared_ptr<ShapeClassifier> shape_classifier() const override;
  const std::vector<Prototype>& prototypes() const { return prototypes_; }  ///< 示教的样子
  const std::vector<Prototype>& learned() const { return learned_; }        ///< 自动分类学到的样子
  const BlockDetectorOptions& options() const { return options_; }
  /// 忘掉自动分类学到的类别 (换一盘积木时)
  void forget() override;

  /// 上一次 detect() 的中间结果, 调参和画图用 (图都是缩小后的尺寸)
  struct Debug {
    TablePlane table;         ///< 桌面
    cv::Vec2f tray_ab;        ///< 托盘颜色 (Lab 的 a, b)
    cv::Vec2f tray_sigma;     ///< 托盘颜色的标准差
    std::vector<cv::Point2f> tray;  ///< 托盘的范围 (底面高度), 投到原图里 (像素); 空 = 没找到, 不限制
    cv::Mat height;           ///< CV_32F 离桌面高度 (mm), NaN = 没有深度
    cv::Mat objects;          ///< CV_8U 是东西的像素
    cv::Mat regions;          ///< CV_32S 分块结果, 0 = 不是东西
    double scale = 1;         ///< 原图像素 = 这些图的像素 * scale
    double ms = 0;            ///< detect() 用了多久
  };
  const Debug& debug() const { return debug_; }

 private:
  struct Impl;
  Match match_learned(const Features& f) const;
  Match match_class(const Features& f) const;
  void set_class(Block& b, const Match& m) const;
  void learn(const std::vector<Block*>& blocks);

  std::vector<std::string> classes_;
  std::vector<Prototype> prototypes_;
  std::vector<Prototype> learned_;
  BlockDetectorOptions options_;
  Debug debug_;
  std::vector<Bump> obstacles_;
  std::unique_ptr<Impl> impl_;
};

/// 一个示教样子 -> 配置文件里的一行 (- { label: ..., lab: [...], height: ..., ..., tray: [...] })
std::string to_yaml(const std::string& label, const Features& f);

}  // namespace vision::detector
