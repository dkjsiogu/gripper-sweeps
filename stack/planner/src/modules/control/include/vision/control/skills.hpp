#pragma once

// 组合动作: 用 Gantry 的基本动作拼出 "平移" / "抓起来" / "放下去"。
// 只依赖 Gantry 的公开接口, 想换抓取流程 (例如先慢速接近、抓不到重试) 在这里改, 不碰协议和下位机。

#include "vision/control/gantry.hpp"

namespace vision::control {

struct PickParams {
  double travel_z = 0;              ///< 平移时的 Z (下位机坐标): 在这个高度水平移动不会碰到任何积木
  bool open_before_descend = true;  ///< 下降前先张开夹爪
};

/// 安全地去 to: 先竖直移到 travel_z, 再水平移到 (to.x, to.y), 最后竖直移到 to.z (不会斜着扫过积木)
void travel(Gantry& gantry, const Position& to, const PickParams& params);

/// 抓取: 张开夹爪 -> 平移到 (x, y) 上方 -> 下到 z -> 夹住 -> 抬回 travel_z (夹爪动作时三轴都停着)。
/// 夹爪判断不了夹没夹到, 要靠视觉再看一眼确认。出错抛 GantryError
void pick(Gantry& gantry, double x, double y, double z, const PickParams& params);

/// 放下: 平移到 at 上方 -> 下到 at.z -> 松开 -> 抬回 travel_z
void place(Gantry& gantry, const Position& at, const PickParams& params);

}  // namespace vision::control
