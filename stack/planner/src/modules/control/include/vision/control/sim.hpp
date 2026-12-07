#pragma once

// 模拟下位机: 照着分拣装置固件 (sorter.c / sorter_comm.c / sorter_axis.c) 的行为写的, 说的是同一套文本协议,
// 底下接一个模拟的三轴 + 夹爪 + 储物盒 + 托盘上的积木。
// 三轴: MOVE x y z [f] (板上走直线, 到了回 DONE MOVE, 动不了回 FAIL MOVE) 或 VEL vx vy vz (每轴限幅, 再按 CoreXY 两条皮带
// 各自限幅, 500 ms 没收到新的 VEL 就停下锁住)。三轴按真实时间动 (time_scale 不影响), 因为 VEL 时位置闭环在上位机,
// 时间快了闭环就不是真机的样子了。
// 用途: 没有硬件时测上位机程序 (Gantry、抓取流程、分拣任务), 以及各种异常 (急停、故障、卡住、断线、死机)。
//
// 模拟的世界里 Z 越大越往下 (0 = 最高); 真机的方向以下位机为准, 上位机不依赖这个
// (任务层从 "平移高度 -> 托盘底面" 的方向判断哪边是下)。

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vision/control/protocol.hpp"
#include "vision/control/transport.hpp"

namespace vision::control {

struct SimConfig {
  // ---- 下位机 (默认值照着 robot_def.h) ----
  Position travel{140, 140, 47.5};  ///< 行程 (mm, AXIS_*_TRAVEL_MM - AXIS_CALIB_BACKOFF_MM)
  double xy_speed = 150;            ///< 每轴速度硬限幅 (mm/s, AXIS_XY_MAX_VEL_MM_S)
  double z_speed = 24;              ///< mm/s (AXIS_Z_MAX_VEL_MM_S)
  double belt_speed = 158;          ///< 单条皮带的速度上限 (mm/s, MOVE 用 0.95 × 9000 rpm)
  double move_xy_accel = 800;       ///< MOVE 的加速度 (AXIS_MOVE_XY_ACC_MM_S2)
  double move_z_accel = 100;        ///< (11-20 从 200 改成 100: Z 电机 3 A 限流只能加速约 120)
  double xy_accel = 1500;           ///< 电机速度环跟上新速度的快慢 (mm/s^2; 模拟用, 固件里没有这个参数)
  double z_accel = 400;
  double watchdog_s = 0.5;          ///< 这么久没收到 VEL 就停下 (AXIS_VEL_WATCHDOG_MS)
  double gripper_s = 0.6;           ///< 夹爪开合一次 (GRIPPER_ACTION_MS)
  int box_slots = 6;
  double box_deg_s = 180;           ///< 储物盒转速 (30 rpm)
  double online_s = 0.5;            ///< 上电后多久电机全部在线, 开始自动标定
  double calib_s = 20;              ///< 标定要多久
  double box_timeout_s = 5;
  /// 时间快几倍 (测试时设大一点省时间)。只影响上线、标定、夹爪、储物盒; 三轴和看门狗按真实时间
  double time_scale = 1;

  // ---- 模拟的世界 (下位机自己不知道) ----
  Position start{40, 60, 20};  ///< 上电时夹爪在哪
  double table_z = 40;         ///< 托盘底面的 Z; 往下走到比它深 2 mm 就顶住了 (动不了)
  double grip_tolerance = 8;   ///< 夹爪中心离积木中心多远以内能夹住 (mm)
  Position drop{130, 130, 0};  ///< 储物盒投放口的中心 (只用 X/Y): 在这附近松开, 积木掉进当前对着的格子
  double drop_radius = 15;
};

struct SimObject {
  int id = 0;
  std::string label;     ///< 类别名 (只给模拟的 "眼睛" 用)
  double x = 0, y = 0;   ///< 中心
  double height = 0;     ///< 高度 (顶面 Z = table_z - height)
  double size = 20;      ///< 顶面是边长这么大的正方形 (只给模拟的 "眼睛" 用)
  bool held = false;     ///< 正被夹着
  double held_dx = 0, held_dy = 0;  ///< 夹着时中心相对夹爪中心的偏移 (偏开中心夹的, 跟着夹爪走时保持)
  int box = 0;           ///< 掉进了储物盒的第几格 (0 = 在托盘上)
};

class SimGantry {
 public:
  /// endpoint: 下位机这一端的链路 (另一端给 Gantry)。构造后就在后台线程里跑起来了 (从上电开始)
  SimGantry(std::unique_ptr<ITransport> endpoint, SimConfig config = {});
  ~SimGantry();
  SimGantry(const SimGantry&) = delete;
  SimGantry& operator=(const SimGantry&) = delete;

  /// 在托盘上放一块积木, 返回编号
  int add_object(double x, double y, double height, std::string label = {}, double size = 20);
  std::vector<SimObject> objects() const;

  const SimConfig& config() const;
  Position position() const;            ///< 夹爪的真实位置
  std::vector<std::string> received() const;  ///< 收到的每一行 (检查上位机发了什么)

  void inject_fault(int fault);  ///< 模拟故障 (例如 1 = 电机掉线): 进入故障状态, 发 EVT ERROR
  void jam(bool jammed);         ///< 三轴卡住: 发多大速度都不动 (上位机应该报 Stuck)
  void freeze(bool frozen);      ///< 单片机死机: 什么都不收, 什么都不发

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// 一个模拟下位机 + 连着它的链路 (交给 Gantry)
struct SimSetup {
  std::unique_ptr<SimGantry> sim;
  std::unique_ptr<ITransport> link;
};
SimSetup make_sim_gantry(SimConfig config = {});

}  // namespace vision::control
