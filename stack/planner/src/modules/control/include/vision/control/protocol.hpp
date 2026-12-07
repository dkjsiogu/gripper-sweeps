#pragma once

// 和下位机 (分拣装置的 STM32 A 板) 的通信协议: 文本行, 一行一条。
// 下位机那边是 sorter_comm.c, 协议的权威说明在它的 sorter_comm.h 开头; docs/gantry_protocol.md 是整理过的版本。
//
//   上位机 -> 下位机   MOVE x y z [f] | VEL vx vy vz | TRJ k x y z r vx vy vz vr f | GRAB [p] | PLACE [p] | ROLL deg
//                      | ZUP mm [i] | BOX n | STAT | CALIB | STOP   每行 \n 结尾, 最长 95 个字符
//   下位机 -> 上位机   OK ... | ERR ... | DONE ... | FAIL ... | EVT ... | STAT ...   每行 \r\n 结尾
//
// 三轴有三种控制方式 (说明见 docs/gantry_protocol.md):
//   MOVE x y z [f]: 下位机自己规划直线轨迹 (梯形速度), 板上闭环走到, 回 DONE MOVE;
//                   被挡住回 FAIL MOVE 并停在当前位置。f = 速度比例 (0.02 ~ 1; 固件把 <= 0.01 当成全速)
//   TRJ ...:        轨迹流。上位机规划好整条轨迹 (motion 模块), 每 25 ms 一个点 (位置 + 速度),
//                   提前约 0.25 s 一个点一个点地发; 下位机三次 Hermite 插值跟踪, 走完回 DONE TRJ, 跟不上 / 断流回 FAIL TRJ
//   VEL vx vy vz    (mm/s): 位置闭环在上位机 (Gantry 读 STAT 的坐标、周期发 VEL), 500 ms 收不到新的 VEL 下位机自己停下
// 夹爪 (GRAB / PLACE, 可以带舵机脉宽)、roll (ROLL)、未归零时抬 Z (ZUP) 均通过文本行协议下发。
//
// 这里只做 "一行文字 <-> 结构体" 的转换, 收发和时序是 Gantry 的事。
// 两个方向都有: 上位机用一半, 模拟下位机 (sim.hpp) 用另一半, 解析规则照着 sorter_comm.c 写。

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace vision::control {

/// 龙门坐标 (毫米): 下位机自己的坐标, 原点是标定后的零点, 上位机原样传过去
struct Position {
  double x = 0, y = 0, z = 0;
};

/// 三轴速度 (mm/s), 正方向和坐标一样
struct Velocity {
  double x = 0, y = 0, z = 0;
};

/// 指令 (数值和固件的 Sorter_Cmd_e 一样)
enum class Command : std::uint8_t {
  None = 0, Vel = 1, Grab = 2, Place = 3, Box = 4, Stat = 5, Calib = 6, Stop = 7, Move = 8, Roll = 9, Zup = 10, Trj = 11
};

/// 下位机的流程状态 (Sorter_State_e)
enum class GantryState : std::uint8_t {
  Waiting = 0,      ///< WAIT: 等所有电机上线
  Calibrating = 1,  ///< CALIB: 标定中
  Ready = 2,        ///< READY: 可以接收动作指令
  Error = 3,        ///< ERROR: 故障, 三轴和储物盒已断电, 要重新标定 (CALIB) 才能恢复
};

/// 夹爪 (STAT 的 GRIP)
enum class Gripper : std::uint8_t { Off = 0, Open = 1, Closed = 2 };

/// 下位机不执行的原因 (ERR 后面那个词, Comm_Err_e)
enum class Refusal : std::uint8_t {
  NotReady = 0, BadArgument = 1, UnknownCommand = 2, LineTooLong = 3,
  Sequence = 4,  ///< ERR SEQ: TRJ 的序号接不上 (中间丢了)、缓存满了, 或者没有正在走的轨迹
};

/// STAT 里 BUSY 的各位: 哪些机构还没做完 (1: 三轴的 MOVE / TRJ / ZUP 还没做完)
inline constexpr std::uint8_t kBusyAxes = 0x01, kBusyBox = 0x02, kBusyGripper = 0x04, kBusyRoll = 0x08;

// 固件的参数范围 (robot_def.h), 上位机发之前先检查, 模拟下位机按它拒绝
inline constexpr double kGripperPulseMin = 1.00;  ///< GRAB / PLACE 带的舵机脉宽 (ms): GRIPPER_PULSE_MIN_MS ~ MAX_MS
// 11-25 晚夹爪舵机错位以后: 1.00 以下顶在合拢限位上, 1.80 最开, 1.85 以上不再张大 (固件同样的范围)
inline constexpr double kGripperPulseMax = 1.85;
inline constexpr double kRollRange = 180;         ///< ROLL 0 ~ 180 度 (ROLL_RANGE_DEG)
inline constexpr double kZupMax = 20;             ///< ZUP 一次最多抬多少 (mm, AXIS_Z_JOG_MAX_MM)
inline constexpr int kZupCurrentMax = 3000;       ///< ZUP 的电流限幅上限 (AXIS_RUN_CURRENT; C610 满量程 10000)
inline constexpr int kTrjBuffer = 32;             ///< 下位机最多缓存多少个轨迹点 (TRJ_BUF)
inline constexpr double kTrjDt = 0.025;           ///< 轨迹点的间隔 (s, TRJ_DT_MS)
inline constexpr double kTrjStartTol = 1.0;       ///< 第 0 个点离现在的位置超过这么多 (mm) 下位机不接受 (TRJ_START_TOL_MM)

/// TRJ 点的标志 (可以相加)
inline constexpr std::uint8_t kTrjDown = 0x01;  ///< 这个点之后 Z 往下走 (或者停着等往下走): 电机提前空转到上面那面齿
inline constexpr std::uint8_t kTrjEnd = 0x02;   ///< 最后一个点 (停住): 走到并到位后下位机回 DONE TRJ

/// 故障码 (Sorter_Error_e) 里的 "收到急停指令"
inline constexpr int kFaultStopped = 6;

struct GantryStatus {
  GantryState state = GantryState::Waiting;
  Position position;              ///< 当前位置 (标定后才有意义)
  Velocity velocity;              ///< 实测速度 (VX VY VZ)
  int box = 0;                    ///< 储物盒当前的目标格号, 0 = 还没指定
  Gripper gripper = Gripper::Off;
  std::uint8_t busy = 0;          ///< 还没做完的机构: kBusyAxes | kBusyBox | kBusyGripper | kBusyRoll
  int fault = 0;                  ///< 故障码, 0 = 没有故障 (describe_fault 给出说明)
  double roll = -1;               ///< roll 当前角度 (度), -1 = 不出力 (老固件没有这一项, 也是 -1)
  double grip_pulse = 0;          ///< 夹爪舵机当前的脉宽 (ms), 0 = 不出力
};

/// 轨迹流 (TRJ) 的一个点。位置、速度是实际毫米 (和 Gantry 的其他接口一样, 发的时候才按 scale 换算)
struct TrajectoryPoint {
  int index = 0;            ///< 序号: 0 开始一条新轨迹, 之后 1, 2, 3 ... 一个不能缺; 第 k 个点的时刻 = 第 0 个点 + k × 25 ms
  Position position;        ///< z 是夹爪的 (和 STAT 一样)
  double roll = -1;         ///< 度, < 0 = 这条轨迹不管 roll
  Velocity velocity;        ///< mm/s
  double roll_rate = 0;     ///< 度/s
  std::uint8_t flags = 0;   ///< kTrjDown | kTrjEnd
};

const char* to_string(Command command);  ///< 协议里的名字: "VEL" ...
const char* to_string(GantryState state);
const char* to_string(Gripper gripper);
const char* to_string(Refusal refusal);
std::string describe_fault(int fault);

/// 下位机发来的一行
struct Reply {
  enum class Kind : std::uint8_t {
    Accepted,  ///< OK <指令> [...]: 指令已接受, 开始做了
    Refused,   ///< ERR <原因>: 没有执行
    Done,      ///< DONE <指令>: 做完了 (MOVE、夹爪、储物盒)
    Failed,    ///< FAIL <指令>: 到不了 / 超时还没到位 (卡住了), 已经停下 (MOVE、储物盒)
    Event,     ///< EVT CALIB / READY / ERROR n: 状态变了 (放在 status.state 和 status.fault 里)
    Status,    ///< STAT ...: 对 STAT 的回复
  };
  Kind kind = Kind::Status;
  Command command = Command::None;      ///< Accepted / Done / Failed: 哪条指令
  Velocity velocity;                    ///< OK VEL: 实际执行的速度 (限幅之后)
  Position target;                      ///< OK MOVE: 目标 (限制在行程内之后)
  int box = 0;                          ///< OK BOX: 格号
  double value = 0;                     ///< OK GRAB / PLACE: 实际用的脉宽 (ms, -1 = 不出力); OK ROLL: 角度 (-1 = 不出力); OK ZUP: mm
  int index = 0;                        ///< OK TRJ k n: 收下的点的序号
  int queued = 0;                       ///< OK TRJ k n: 缓存里还有几个点没走到
  Refusal refusal = Refusal::NotReady;  ///< Refused
  GantryStatus status;                  ///< Status: 全部字段; Event: 只有 state 和 fault
};

/// 上位机发出的一条指令
struct Request {
  Command command;
  Velocity velocity;  ///< VEL
  int box;            ///< BOX
  Position target;    ///< MOVE
  double speed = 1;   ///< MOVE 的速度比例 (0.02 ~ 1)
  /// GRAB / PLACE: 舵机脉宽 (ms; 0 = 不带, 用固件默认的; -1 = 不出力); ROLL: 角度 (-1 = 不出力); ZUP: 抬多少 (mm)
  double value = 0;
  int current = 0;        ///< ZUP 的电流限幅 (0 = 不带, 用固件默认的)
  TrajectoryPoint point;  ///< TRJ

  Request(Command c = Command::None, Velocity v = {}, int b = 0) : command(c), velocity(v), box(b) {}
  static Request move(const Position& p, double f = 1) {
    Request r(Command::Move);
    r.target = p;
    r.speed = f;
    return r;
  }
  static Request with_value(Command c, double value, int current = 0) {
    Request r(c);
    r.value = value;
    r.current = current;
    return r;
  }
  static Request trajectory(const TrajectoryPoint& p) {
    Request r(Command::Trj);
    r.point = p;
    return r;
  }
};

// ---- 上位机用 ----

/// 例: "MOVE 60.00 70.50 20.00"、"MOVE 60.00 70.00 30.00 0.30"、"VEL 20.50 -10.00 0.00"、"BOX 3"、"STAT"、"GRAB 0.80"、
/// "ROLL 120.00"、"ZUP 3.00 2000"、"TRJ 5 60.00 40.00 10.00 120.00 3.75 0.00 0.00 0.00 1" (不带行尾)
std::string format(const Request& request);
/// 解析下位机发来的一行 (不带行尾)。看不懂返回空
std::optional<Reply> parse_reply(std::string_view line);

// ---- 模拟下位机用 ----

/// 和 sorter_comm.c 发出的一模一样 (不带行尾)
std::string format(const Reply& reply);
/// 按 sorter_comm.c 的规则解析上位机发来的一行 (不带行尾; 不区分大小写, 空格/逗号分隔, "?" = STAT)。
/// 空行返回 Command::None (下位机不理); 格式不对返回原因 (下位机回 ERR)
std::variant<Request, Refusal> parse_request(std::string_view line, int box_slots = 6);

}  // namespace vision::control
