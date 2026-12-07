#pragma once

// 执行层: motion 规划的轨迹 -> control::Gantry 的轨迹流 (TRJ, 固件协议见 sorter_comm.h, 说明见 docs/v2_design.md 2.4 / 2.5)。
//
//   drive::MotionDriver driver(gantry, planner);
//   driver.move(goal, field, effector);            阻塞: 规划、发点、等单片机 DONE TRJ
//   driver.start(goal, field, effector);           不阻塞: 规划好、发了开头的点就返回
//   driver.retarget(goal2, field, effector);       ... 走着的时候目标变了 (腕部相机修正), 接着走
//   driver.wait();                                 等走完; 失败抛 control::GantryError
//
// 一段移动: start() 读现在的位置 (STAT), 规划整条最短时间轨迹 (motion::Executor::begin), 发第 0 个点和
// lookahead 秒以内的点; 之后后台线程每 period 秒把 "现在 + lookahead" 以内的点发出去。单片机 50 ms 收不到新的点就开始
// 沿轨迹减速 (TRJ_HOST_TIMEOUT_MS), 所以发点的线程不能被规划挡住: retarget() 在调用的线程上复制一份 Executor 规划
// (从 plan_budget 秒以后才会发的点接上), 规划完再换进来 (Executor::adopt); 规划太慢、接的点已经发出去了就返回 false, 照旧走。
//
// Z 齿条间隙: 记着上一段走完以后电机贴的是哪面齿 (Executor::final_flank), 下一段要走的方向和它一样就不用在开头原地等着换面。
// 中间三轴被别的指令动过 (MOVE、VEL、急停 …, 见 Gantry::axes_epoch) 就当不知道。夹爪开合 (几百毫秒) 的时候调 pretake()
// 先把下一段要的那面换好: 夹完 (GRAB) 接着要抬 -> Flank::Up; 放完 (PLACE) 接着要往下去夹下一块 -> Flank::Down。
//
// 坐标: 和 Gantry 一样是实际毫米 (scale 在 Gantry 里换算); roll 是舵机角度。线程安全: start / retarget / pretake 互相排队,
// wait 可以在别的线程上等。

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <thread>

#include "vision/control/gantry.hpp"
#include "vision/motion/executor.hpp"
#include "vision/motion/planner.hpp"

namespace vision::drive {

struct DriverOptions {
  double lookahead = 0.25;    ///< 提前多久发 (s)。单片机缓存 32 个点 (0.8 s); 上位机断了时它用这么长的轨迹减速停下
  double period = 0.01;       ///< 发点的线程多久看一次 (s)
  /// 换目标时留给规划的时间 (s): 新轨迹从这么久以后才会发的点接上, 规划的时候发点的线程照常发。
  /// 电脑上 (Release) 规划 5 ~ 60 ms, Jetson 上要实测 (stats().plan_ms)。不够的话按实际用的时间多留一半重新规划一次
  /// (stats().retarget_late 加一), 还不行就返回 false (照旧走原来的)
  double plan_budget = 0.12;
  bool drive_roll = true;     ///< false: 点里 roll = -1 (单片机不管 roll, 舵机保持现在的角度)
  motion::GapParams gap;      ///< Z 齿条间隙 (要和固件的 TRJ_GAP_* 一样)
};

/// 最近一段移动的统计
struct DriverStats {
  int points = 0;           ///< 发了几个点
  int dwell = 0;            ///< 开头为了换齿面原地等了几个点
  int min_queued = -1;      ///< 开头那批之后, 单片机缓存里最少还有几个点没走 (-1 = 还没有)
  double max_gap = 0;       ///< 两次发点之间最长隔了多久 (s); 超过 0.05 s 单片机就开始减速了
  int retargets = 0;        ///< 换目标成功几次
  int retarget_misses = 0;  ///< 换目标没成功几次 (规划失败, 或者规划完接的点已经发出去了)
  int retarget_late = 0;    ///< 规划比 plan_budget 慢 (接的点已经发出去了)、多留时间重新规划的次数。常有就把 plan_budget 调大
  int splice_delay = 0;     ///< 最近一次换目标为了刹得住多走了几个点
  double plan_ms = 0;       ///< 最近一次规划 (start / retarget) 用的时间
};

class MotionDriver {
 public:
  /// gantry、planner 要比 driver 活得久。planner 的 dt 要等于固件的 TRJ_DT_MS (25 ms)
  MotionDriver(control::Gantry& gantry, const motion::Planner& planner, DriverOptions options = {});
  /// 正在发点的话停止发 (单片机沿已经收到的轨迹减速停下, 回 FAIL TRJ)
  ~MotionDriver();
  MotionDriver(const MotionDriver&) = delete;
  MotionDriver& operator=(const MotionDriver&) = delete;

  /// 从现在的位置开始走一段到 goal (field: 托盘上的东西; effector: 这一段夹爪的样子)。上一段要已经发完点
  /// (走着换目标用 retarget); 上一段和 pretake 没 wait 的话先等它们做完 (结果不要了)。
  /// 规划失败返回 false (什么都没发, last_plan().error 是原因); 下位机不接受 / 联系不上抛 control::GantryError
  bool start(const motion::Pose& goal, const motion::HeightField& field, const motion::Effector& effector);
  /// 走着的时候目标变了: 从 plan_budget 秒以后才发的点接上新的轨迹 (不跳、不停)。
  /// false = 没换 (没在走、点都发完了、规划失败、规划太慢来不及), 照旧走原来的
  bool retarget(const motion::Pose& goal, const motion::HeightField& field, const motion::Effector& effector);
  /// 等这一段走完 (单片机 DONE TRJ: 到位、roll 也转完)。失败抛 control::GantryError:
  /// Stuck (跟不上 / 被挡住 / 断流), Halted (cancel), Superseded (中间来了别的移动), Stopped / Fault ……
  void wait();
  /// start + wait
  bool move(const motion::Pose& goal, const motion::HeightField& field, const motion::Effector& effector) {
    if (!start(goal, field, effector)) return false;
    wait();
    return true;
  }

  /// 原地把 Z 换到 next 那面 (发一个点的轨迹, 不阻塞)。在夹爪开合的时候调, 下一次 start 先等它换完。已经是那面就什么都不发
  void pretake(motion::Flank next);
  /// 不再发点: 单片机沿已经收到的轨迹 (lookahead 秒以内) 减速停下, wait() 抛 Halted。要马上停用 Gantry::halt()
  void cancel();

  /// 还在发点
  bool sending() const;
  /// 估算 ago_s 秒前 (如相机曝光时刻, 默认 0 = 现在) 当前轨迹参考位姿 (无串口开销)。无活动轨迹返回 nullopt
  std::optional<motion::Pose> pose_at(double ago_s = 0.0) const;
  /// 当前轨迹距离终点还剩多久 (s); 不在发点返回 0
  double remaining_s() const;
  /// 现在 Z 贴着哪面 (中间三轴被别的指令动过就是 Unknown)
  motion::Flank flank() const;
  motion::Plan last_plan() const;
  DriverStats stats() const;
  /// 这一段 (拼接过的) 参考轨迹, 从第 0 个点开始
  motion::Trajectory reference() const;
  const DriverOptions& options() const { return opt_; }

 private:
  using Clock = std::chrono::steady_clock;

  void run();
  /// 发点 (调用时不拿 mu_)。失败记在 broken_ 里, 返回 false
  bool push(const std::vector<motion::Knot>& knots);
  control::TrajectoryPoint to_point(const motion::Knot& k) const;
  /// 上一段 / pretake 还没 wait 的: 等它们做完 (调用时拿着 plan_mu_)
  void settle_previous();
  motion::Flank known_flank() const;  // 调用时拿着 mu_

  control::Gantry& gantry_;
  const motion::Planner& planner_;
  DriverOptions opt_;

  std::mutex plan_mu_;  ///< start / retarget / pretake 一个一个来
  mutable std::mutex mu_;
  std::condition_variable cv_;
  // ---- 以下由 mu_ 保护 ----
  std::optional<motion::Executor> exec_;
  Clock::time_point origin_;      ///< Executor 的 0 时刻 = 第 0 个点发出去的时候 (单片机按收到第 0 个点的时刻算)
  Clock::time_point last_push_;
  bool sending_ = false;          ///< 还有没发的点, 后台线程在发
  bool pushing_ = false;          ///< 后台线程正在发一批 (不拿 mu_)
  bool cancelled_ = false;
  std::optional<control::GantryError> broken_;  ///< 发点失败
  std::optional<control::Gantry::Pending> pending_;  ///< 这一段的 DONE TRJ
  std::optional<control::Gantry::Pending> pretake_;  ///< 原地换面的 DONE TRJ
  motion::Flank pretake_flank_ = motion::Flank::Unknown;
  motion::Flank flank_ = motion::Flank::Unknown;       ///< 上一次走完 (DONE) 以后贴的面
  motion::Flank final_flank_ = motion::Flank::Unknown; ///< 这一段走完以后会贴的面
  std::uint64_t epoch_ = 0;       ///< flank_ 对应的 Gantry::axes_epoch (变了就不知道了)
  motion::Plan plan_;
  DriverStats stats_;
  bool alive_ = true;
  std::thread thread_;
};

}  // namespace vision::drive
