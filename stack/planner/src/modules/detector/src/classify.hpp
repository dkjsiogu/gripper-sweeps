#pragma once

// 分类: 量出来的特征和每个样子 (示教的, 或者自动分类时第一次看到的) 比。
// 每一项先除以容差 ("差了几倍容差"), 这样颜色、毫米、比例能放在一起比。
//   - 颜色先换算到同样的曝光下, 再不管明暗地比 (见 color_difference)
//   - 任何一项差出 max_distance 倍容差, 就不可能是这一类 (比如颜色对但高度差了 6 mm)
//   - 剩下的里面, 平均差得最少的就是它; score = exp(-平均差² / 2), 每项都正好差一倍容差时约 0.6

#include <string>
#include <vector>

#include "vision/detector/block_detector.hpp"

namespace vision::detector {

struct Match {
  int prototype = -1;  ///< 最像的样子 (下标), -1 = 都不像
  float distance = 0;  ///< 平均差了几倍容差 (均方根)
  float worst = 0;     ///< 差得最多的一项差了几倍容差
  float score = 0;
};

/// 曝光换算: 托盘底面是 from 的那一帧里看到的颜色 lab, 换到托盘底面是 to 的那一帧会是什么颜色。
/// 只换算明暗 (相机自动曝光、灯变亮变暗): 光强乘 k 倍时 Lab 的 (L + 16)、a、b 都乘 k 的立方根。
/// 不换算色温: 托盘是青色的, 红色通道太暗, 拿它估出来的色温实测比不换算还差。色温靠固定白平衡
cv::Vec3f adapt(const cv::Vec3f& lab, const cv::Vec3f& from, const cv::Vec3f& to);

/// 两个特征的颜色差 (Lab 色差的单位)。先按两边托盘的颜色换算到同样的曝光, 然后:
///   - a、b 先按亮度缩放到一样亮再比: 同一种颜色在亮处和暗处 (灯在一边、影子), a、b 跟着 L 等比例变
///   - 亮度 L 只算一半: 光线不均时亮度变得最多, 但白、灰、黑还要靠它分开
float color_difference(const Features& f, const Features& prototype);

/// 每一项差了几倍容差: 颜色、高度、长、宽、填充率、角数
std::vector<float> differences(const Features& f, const Features& prototype, const Tolerance& tolerance);

Match classify(const Features& f, const std::vector<Prototype>& prototypes, const Tolerance& tolerance,
               float max_distance);

/// 颜色的名字: red / orange / yellow / green / cyan / blue / purple / pink / brown / white / gray / black。
/// 只是给人看的, 分类不靠它
std::string color_name(const Features& f);
/// 形状的名字: cube / bar / cylinder / hexagon / triangle / block
std::string shape_name(const Features& f);
/// 自动分类给新的一类起名字: 颜色_形状, 重名时加 _2、_3
std::string auto_label(const Features& f, const std::vector<std::string>& taken);
/// 一行说明, 日志用: "高 20.0 22.0x22.0 mm 填充 0.95 4 角 Lab (45 42 45)"
std::string summary(const Features& f);

}  // namespace vision::detector
