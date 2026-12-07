#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/persistence.hpp>

namespace vision {

/// 软件白平衡: 彩色图 (BGR8) 每个通道乘一个固定增益 (查表, 原地改)。
///
/// 相机自己的手动色温 (white_balance) 只能沿蓝-黄方向调, 灯光偏绿 / 偏品红的那一点调不掉。
/// 用一张白纸量出每台相机的增益 (tools/color_sync.py), 把白纸都校成中性灰: 黑白灰在两台相机里都是中性的,
/// 看同一个东西颜色也接近。增益一般都 <= 1 (只压不提), 原来没拍爆的地方乘完也不会爆。
class ColorGains {
 public:
  ColorGains() = default;
  /// 增益按 B, G, R 的顺序, 每个在 (0, 4] 之间
  explicit ColorGains(const cv::Vec3d& bgr);
  /// 配置里的 [b, g, r]; 没写 = 不改 (全是 1)
  static ColorGains from_yaml(const cv::FileNode& node);

  bool identity() const { return identity_; }
  const cv::Vec3d& bgr() const { return gains_; }
  /// 1x256 CV_8UC3 查找表 (identity 时为空; 供 CUDA 融合核直接读取)
  const cv::Mat& lut() const { return lut_; }
  /// CV_8UC3 原地乘增益; 别的格式 (黑白图) 不动
  void apply(cv::Mat& image) const;

 private:
  cv::Vec3d gains_{1.0, 1.0, 1.0};
  bool identity_ = true;
  cv::Mat lut_;  ///< 1x256 CV_8UC3 查找表
};

}  // namespace vision
