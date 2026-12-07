#pragma once

// 龙门 (分拣装置的下位机) 的动作接口。视觉/任务层只用这个类, 不用关心协议和串口。
// 下位机有三个互相独立、可以同时动的机构: 三轴 (VEL)、夹爪 (GRAB 夹住 / PLACE 松开)、储物盒 (BOX 转到第几格)。
// 坐标是下位机自己的 (标定后的零点, 毫米), 原样传过去。
//
// 每个动作都有两种用法:
//   gantry.move_to({120, 80, 10});      阻塞: 到位 (误差 < motion.tolerance 并且停稳) 才返回
//   auto box = gantry.start_box(3);     不阻塞: 下位机接受了 (OK) 就返回
//   gantry.move_to(drop);               ... 三轴走的同时储物盒在转
//   box.wait();                         等储物盒转到位
// 失败抛 GantryError: 下位机拒绝、卡住、故障、急停、没应答、串口断开 ……
//
// 三轴的移动有两种做法 (options.onboard_move 选):
//   onboard_move = true:  发 MOVE x y z, 下位机自己规划直线轨迹 (梯形速度)、500 Hz 闭环走到,
//                        到位 (误差 < 0.05 mm) 回 DONE MOVE; 被挡住 (跟不上轨迹) 停在当前位置回 FAIL MOVE -> Stuck。
//   onboard_move = false (老固件只有 VEL): 位置闭环在这里做。后台的控制线程每 motion.period_ms 读一次 STAT 的坐标、
//                        算出速度发 VEL (XY 走直线, 起步有加速度限制, 快到时按误差成比例减速), 到位后发 VEL 0 0 0。
//                        下位机 500 ms 收不到 VEL 会自己停 (看门狗), 所以程序崩了三轴也会停下。
// 视觉伺服 / 点动用 set_velocity(): 直接给速度, 一段时间不更新就自动停 (会打断正在走的 MOVE)。
// 轨迹流 (TRJ): 上位机规划好的轨迹 (motion 模块) 一个点一个点地发。start_trajectory() 发第 0 个点
//   (返回等 DONE / FAIL TRJ 的 Pending), push_trajectory() 发后面的; 按时间发点是 drive::MotionDriver 的事, 这里只管收发和结果。
//
// 夹爪的 GRAB / PLACE 要在三轴停住的时候发, 三轴还在动时调用会抛 BadArgument。
// 储物盒、roll 可以和三轴同时动。ZUP (没标定时把 Z 往上抬) 只在等标定 / 故障时能用。
//
// 后台线程一直在收下位机发来的行 (应答、DONE/FAIL、EVT), 等待中的动作会马上知道故障和急停。
// 所有函数线程安全; stop() 可以在任何线程随时调用 (Ctrl+C)。
// 串口断开 (单片机复位时 USB 虚拟串口会消失再出现) 后自动重连; 下位机上电会自己标定, ready() 等它标完。

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "vision/control/protocol.hpp"
#include "vision/control/transport.hpp"

namespace vision::control {

class GantryError : public std::runtime_error {
 public:
  enum class Reason : std::uint8_t {
    NoReply,        ///< 下位机没应答
    Disconnected,   ///< 串口断开 (单片机复位? 线松了?)
    NotReady,       ///< ERR NOTREADY: 下位机还没标定好, 或者处于故障状态
    BadArgument,    ///< ERR ARG, 或者上位机检查出参数不对 (超出行程、格号不对、三轴还在动就夹)
    Unsupported,    ///< ERR CMD / ERR LINE: 下位机不认识这条指令 (固件版本不对?)
    Stuck,          ///< 卡住了: 储物盒 FAIL; 三轴一直在发速度但 motion.stall_s 秒没往前走 (已经停下)
    Fault,          ///< 下位机进入故障状态 (fault() 是故障码), 要重新标定
    Stopped,        ///< 急停了, 要重新标定
    Superseded,     ///< 同一个机构又收到了新指令, 这条作废 (以新指令为准)
    Recalibrating,  ///< 下位机开始重新标定, 正在做的动作作废
    Timeout,        ///< 上位机等太久 (三轴: 已经停下; 其他: 已经发了急停)
    Halted,         ///< 被 halt() 叫停 (三轴停在当前位置, 不是故障)
    Sequence,       ///< ERR SEQ: 轨迹流断了 (序号接不上、缓存满了、轨迹已经结束)。正在走的轨迹沿已收到的部分停下后 FAIL TRJ
  };

  GantryError(Reason reason, const std::string& what, int fault = 0)
      : std::runtime_error(what), reason_(reason), fault_(fault) {}
  Reason reason() const { return reason_; }
  /// Reason::Fault / Stopped 时下位机的故障码 (describe_fault)
  int fault() const { return fault_; }

 private:
  Reason reason_;
  int fault_;
};

/// 三轴位置闭环 (上位机这边) 的参数。速度上限要比下位机的硬限幅 (robot_def.h) 小一点留余量
struct MotionTuning {
  double tolerance = 0.5;   ///< 到位判据: 停稳以后三个轴的误差都不超过它 (mm)。走的时候走到它的一半以内才停
  double xy_speed = 80;     ///< XY 合速度上限 (mm/s), 固件每轴硬限幅 100
  double z_speed = 8;       ///< Z 速度上限 (mm/s), 固件硬限幅 10
  double xy_accel = 400;    ///< XY 加减速度 (mm/s^2): 速度一个周期最多变这么多 × 周期
  double z_accel = 40;      ///< Z 加减速度 (mm/s^2)
  double xy_gain = 6;       ///< 快到时速度 = gain × 剩下的距离 (1/s)。大了会冲过头、来回抖
  double z_gain = 3;
  double min_speed = 1.5;   ///< 还没到位时速度不低于它 (mm/s), 免得最后一点推不动
  double belt_speed = 104;  ///< CoreXY 单条皮带的速度上限 (mm/s): |vx + vy| 和 |vx - vy| 都不超过它, 超了等比缩小
  int period_ms = 30;       ///< 多久发一次 VEL (固件建议 20 ~ 50 ms, 看门狗 500 ms)
  double stall_s = 1.0;     ///< 一直在发速度, 这么久离目标没有近 0.2 mm -> 卡住了 (Stuck), 停下
  double settle_s = 0.3;    ///< 到位发 VEL 0 0 0 以后, 最多等这么久让它停稳 (实测速度 < 1 mm/s)
  int velocity_hold_ms = 300;  ///< set_velocity 给的速度这么久没更新就自动停 (调用方卡住了也不会一直走)
};

struct GantryOptions {
  int reply_timeout_ms = 500;       ///< 发出指令后等 OK / ERR / STAT 多久 (USB 虚拟串口一般 1~2 ms 就回)
  double move_timeout_s = 20;       ///< 一次移动最多多久, 超时就停下抛 Timeout
  double gripper_timeout_s = 3;     ///< 夹爪和 roll (舵机; 下位机夹爪按 600 ms 计时, roll 最多约 0.9 s)
  double box_timeout_s = 10;        ///< 储物盒 (下位机 5 s 不到位报 FAIL)
  double calib_timeout_s = 60;      ///< 标定 (Z 轴最长推 17 s, 再加上 X/Y/储物盒)
  /// 下位机坐标换成实际毫米: 实际 = 下位机报的 × scale (每个轴一个系数)。上位机对外 (move_to、status、VEL 速度) 全用实际毫米,
  /// 只在收发那一行时换算。固件的 mm/圈 填得不对时用它补 (见 gantry.yaml), 固件改对了就填回 1
  Position scale{1, 1, 1};
  Position travel{140, 140, 47.5};  ///< 行程 [0, travel] (实际毫米 = 固件的 (AXIS_*_TRAVEL_MM - 回退) × scale)。超出的目标直接拒绝
  /// true: 移动交给下位机 (MOVE 指令, 板上规划轨迹闭环); false: 上位机发 VEL 闭环 (老固件)
  bool onboard_move = true;
  int box_slots = 6;                ///< 储物盒格数
  MotionTuning motion;
  /// 收发的每一行都告诉它 (调试用, gantry_ctl -v)。sent = true 是发出的; 在收发的线程里调用, 不要阻塞
  std::function<void(bool sent, const std::string& line)> trace;
};

class Gantry {
  struct Impl;

 public:
  /// 一个已经被下位机接受 (回了 OK)、可能还没做完的动作
  class Pending {
   public:
    /// 等它做完; 失败抛 GantryError。不等也可以 (析构什么都不做)
    void wait();

   private:
    friend class Gantry;
    friend struct Gantry::Impl;
    Pending(Impl* impl, int part, std::uint64_t id, double timeout_s, std::string what)
        : impl_(impl), part_(part), id_(id), timeout_s_(timeout_s), what_(std::move(what)) {}
    Impl* impl_;
    int part_;
    std::uint64_t id_;
    double timeout_s_;
    std::string what_;
  };

  /// 构造后后台线程就开始收数据了。Gantry 要比它返回的 Pending 活得久
  explicit Gantry(std::unique_ptr<ITransport> link, GantryOptions options = {});
  ~Gantry();
  Gantry(const Gantry&) = delete;
  Gantry& operator=(const Gantry&) = delete;

  /// 查状态 (STAT)
  GantryStatus status();
  /// 最近一次 STAT 的结果, 不发指令 (控制线程走 MOVE / TRJ 时一直在查; 状态、故障码也跟着 EVT 变)。给屏幕界面看。
  /// age_s: 是多久以前的 (从没查过 = 无穷大); 太旧了就自己调 status()
  GantryStatus last_status(double* age_s = nullptr) const;
  /// 串口还连着
  bool connected() const;
  /// 让下位机进入可以接收动作指令的状态 (READY): 正在等电机上线 / 标定就等它标完, 故障就重新标定。
  /// 程序开始时调一次。返回最后的状态
  GantryStatus ready();
  /// 重新标定 (CALIB), 等它标完
  void calibrate();

  /// 三轴走直线到 target。speed = 速度比例 (0.02 ~ 1, 1 = 最快; 固件把 0.01 及以下当成全速)。
  /// 正在走的移动作废 (Superseded); 下位机从当前位置、当前速度直接转向新目标。
  /// 目标超出行程 [0, travel] 0.5 mm 以内的夹回行程里 (编码器在端点上的抖动), 再多抛 BadArgument
  Pending start_move(const Position& target, double speed = 1);
  /// 夹爪闭合 (GRAB)。三轴要停着。pulse_ms: 舵机脉宽 (kGripperPulseMin ~ Max), 0 = 固件默认的 (GRIPPER_CLOSE_PULSE_MS);
  /// 按积木宽度少合一点, 舵机少堵转
  Pending start_grab(double pulse_ms = 0);
  /// 夹爪张开 (PLACE)。三轴要停着。pulse_ms 同上, 0 = GRIPPER_OPEN_PULSE_MS
  Pending start_release(double pulse_ms = 0);
  /// 夹爪舵机不出力 (GRAB -1, 不用等)。正在做的开合作废 (Superseded)
  void gripper_off();
  /// roll 转到 deg 度 (0 ~ kRollRange)。可以和三轴同时动
  Pending start_roll(double deg);
  /// roll 舵机不出力 (ROLL -1, 不用等)。正在做的转动作废
  void roll_off();
  /// 没标定时 (等标定 / 故障) 把 Z 往上抬 mm (0 ~ kZupMax), 慢速、电流限幅 current (0 = 固件默认的, 最大 kZupCurrentMax)。
  /// 推不动抛 Stuck (已经锁住)。标定以后用 start_move
  Pending start_z_up(double mm, int current = 0);
  Pending start_box(int slot);  ///< 储物盒把第 slot 格 (1 ~ box_slots) 转到放置位置

  /// 轨迹流的第 0 个点 (index 要是 0, 位置要在现在的位置上, 差 kTrjStartTol 以内): 开始一条新轨迹, 正在走的移动 / 轨迹作废。
  /// 返回的 Pending 等下位机 DONE TRJ (走完、到位、roll 也转完); FAIL TRJ (跟不上、被挡住、断流) 抛 Stuck
  Pending start_trajectory(const TrajectoryPoint& first);
  /// 后面的点 (序号接着上一个)。返回下位机缓存里还有几个点没走到。
  /// 没有正在走的轨迹 / 序号不对抛 Sequence 或 BadArgument (这一条没发出去, 下位机会沿已收到的轨迹停下)
  int push_trajectory(const TrajectoryPoint& point);
  /// 三轴每被 "接着发的轨迹点" 以外的东西接管一次就加一: MOVE、VEL、新的轨迹 (第 0 个点)、ZUP、标定、急停、故障、断线。
  /// 用来判断上一条轨迹走完以后 Z 还贴着同一面齿 (中间没动过)
  std::uint64_t axes_epoch() const;

  /// 速度模式 (视觉伺服、点动): 三轴按这个速度走 (限幅、行程边上不往外走)。正在走的移动作废。
  /// 要在 motion.velocity_hold_ms 以内再调用 (可以给同样的值), 否则自动停下。用 halt() 结束
  void set_velocity(const Velocity& v);
  /// 软停: 移动 / 速度模式都停下 (VEL 0 0 0, 下位机锁住当前位置), 等它停稳。正在等的移动抛 Halted。
  /// 不是急停 (不断电, 不用重新标定)
  void halt();
  /// 三轴是不是在动 (有移动没做完, 或者在速度模式)
  bool axes_busy() const;

  void move_to(const Position& target, double speed = 1) { start_move(target, speed).wait(); }
  void move_xy(double x, double y);  ///< Z 不变
  void move_z(double z);             ///< X/Y 不变
  void grab(double pulse_ms = 0) { start_grab(pulse_ms).wait(); }
  void release(double pulse_ms = 0) { start_release(pulse_ms).wait(); }
  void roll(double deg) { start_roll(deg).wait(); }
  void z_up(double mm, int current = 0) { start_z_up(mm, current).wait(); }
  void turn_box(int slot) { start_box(slot).wait(); }

  /// 急停 (STOP): 三轴和储物盒断电, 下位机进入故障状态; 正在等的动作抛 GantryError(Stopped)。之后要 calibrate()
  void stop();

  const GantryOptions& options() const;
  std::string describe() const;

  struct LinkStats {
    std::uint64_t sent = 0;         ///< 发出的指令
    std::uint64_t received = 0;     ///< 收到的行
    std::uint64_t unknown = 0;      ///< 其中看不懂的
    std::uint64_t no_reply = 0;     ///< 没等到应答的指令
    std::uint64_t disconnects = 0;  ///< 串口断开的次数
  };
  LinkStats link_stats() const;

 private:
  std::unique_ptr<Impl> impl_;
};

const char* to_string(GantryError::Reason reason);

}  // namespace vision::control
