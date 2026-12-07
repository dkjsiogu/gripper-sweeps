#pragma once

// 从 YAML 读龙门配置 (config/gantry.yaml)。
// 这个头文件要用 vision::core 的配置工具 (OpenCV FileStorage), 链接 vision::control_config 即可;
// control 库本身不依赖 OpenCV。

#include <stdexcept>
#include <string>

#include "vision/control/gantry.hpp"
#include "vision/control/skills.hpp"
#include "vision/core/config.hpp"

namespace vision::control {

struct GantryConfig {
  std::string device = "/dev/gantry";
  int baud = 115200;
  GantryOptions options;
  PickParams pick;

  /// node_gantry = fs["gantry"], node_pick = fs["pick"] (没写的项保持默认值)
  static GantryConfig from_yaml(const cv::FileNode& node_gantry, const cv::FileNode& node_pick) {
    GantryConfig c;
    c.device = read_or<std::string>(node_gantry["device"], c.device);
    c.baud = read_or<int>(node_gantry["baud"], c.baud);
    GantryOptions& o = c.options;
    o.reply_timeout_ms = read_or<int>(node_gantry["reply_timeout_ms"], o.reply_timeout_ms);
    o.move_timeout_s = read_or<double>(node_gantry["move_timeout_s"], o.move_timeout_s);
    o.gripper_timeout_s = read_or<double>(node_gantry["gripper_timeout_s"], o.gripper_timeout_s);
    o.box_timeout_s = read_or<double>(node_gantry["box_timeout_s"], o.box_timeout_s);
    o.calib_timeout_s = read_or<double>(node_gantry["calib_timeout_s"], o.calib_timeout_s);
    o.box_slots = read_or<int>(node_gantry["box_slots"], o.box_slots);
    o.onboard_move = read_or<int>(node_gantry["onboard_move"], o.onboard_move ? 1 : 0) != 0;
    if (const cv::FileNode t = node_gantry["scale"]; !t.empty()) {
      if (!t.isSeq() || t.size() != 3) throw std::runtime_error("gantry.scale 要写成 [x, y, z]");
      o.scale = {static_cast<double>(t[0]), static_cast<double>(t[1]), static_cast<double>(t[2])};
    }
    if (const cv::FileNode t = node_gantry["travel"]; !t.empty()) {
      if (!t.isSeq() || t.size() != 3) throw std::runtime_error("gantry.travel 要写成 [x, y, z]");
      o.travel = {static_cast<double>(t[0]), static_cast<double>(t[1]), static_cast<double>(t[2])};
    }
    if (const cv::FileNode n = node_gantry["motion"]; !n.empty()) {
      MotionTuning& m = o.motion;
      m.tolerance = read_or<double>(n["tolerance"], m.tolerance);
      m.xy_speed = read_or<double>(n["xy_speed"], m.xy_speed);
      m.z_speed = read_or<double>(n["z_speed"], m.z_speed);
      m.xy_accel = read_or<double>(n["xy_accel"], m.xy_accel);
      m.z_accel = read_or<double>(n["z_accel"], m.z_accel);
      m.xy_gain = read_or<double>(n["xy_gain"], m.xy_gain);
      m.z_gain = read_or<double>(n["z_gain"], m.z_gain);
      m.min_speed = read_or<double>(n["min_speed"], m.min_speed);
      m.belt_speed = read_or<double>(n["belt_speed"], m.belt_speed);
      m.period_ms = read_or<int>(n["period_ms"], m.period_ms);
      m.stall_s = read_or<double>(n["stall_s"], m.stall_s);
      m.settle_s = read_or<double>(n["settle_s"], m.settle_s);
      m.velocity_hold_ms = read_or<int>(n["velocity_hold_ms"], m.velocity_hold_ms);
    }
    PickParams& p = c.pick;
    p.travel_z = read_or<double>(node_pick["travel_z"], p.travel_z);
    p.open_before_descend = read_or<int>(node_pick["open_before_descend"], p.open_before_descend ? 1 : 0) != 0;
    return c;
  }
};

}  // namespace vision::control
