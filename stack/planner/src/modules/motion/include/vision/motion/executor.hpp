#pragma once

// 滚动执行 (MPC 的 "滚动" 那一半) 和单片机跟踪的仿真。
//
// Executor: 上位机这边。一段移动先规划出整条最短时间轨迹, 然后每个周期把 "现在 + lookahead" 以内还没发的轨迹点发给单片机
// (TRJ k x y z r vx vy vz vr f, 协议见固件 sorter_comm.h; 单片机缓存几个点, 点之间用三次 Hermite 插值 —— 规划出来的每一段
// 本来就是三次多项式, 两头的位置、速度一样, 所以插出来和规划的完全一样)。目标变了 (腕部相机修正、世界模型更新) 就从
// "已经发出去的最后一个点" 重新规划, 新轨迹从那个点的位置/速度/加速度接着走 (不跳), 替换掉后面没发的点; 规划失败就照旧走完原来的。
//
// Z 齿条有 4.5 mm 间隙: 夹爪往下走时电机要贴上面那面齿, 往上走时贴下面那面, 换面 = 电机空转一个间隙 (夹爪不动, 约 0.43 s)。
// 每个点带一个标志 f (kTrjDown: 这个点之后 Z 往下, 或者停着等往下), 单片机看到标志变了就让电机提前空转过去。
// 换面要在 Z 停着的时候换完, 不然夹爪会落后参考最多一个间隙: 往下的时候落后 = 夹爪偏高 (安全, 只是到得晚);
// 往上的时候落后 = 夹爪偏低, XY 已经开始走了 —— 会刮到东西。往下的时候落后虽然安全, 但换面一直拖到快到底时电机冲过头,
// 会把夹爪多带下去一点 (退回来只是在间隙里空转, 夹爪回不来)。所以一段移动开头要走的方向和现在贴的面不一样 (或者不知道) 时,
// begin() 在前面加一段原地不动 (dwell_steps 个点) 先换面。更好的做法是夹爪合拢/张开的那几百毫秒里就先换好
// (发一个只有一个点的 TRJ: 原地, 标志 = 接下来的方向, 带结束标志), 这样 begin(…, Flank::Up/Down) 就不用等了:
// 夹完 (GRAB) 接着要抬 -> 换到上面那面; 放完 (PLACE) 接着要往下去夹下一块 -> 换到下面那面。
// 中途的换向 (越过积木 "抬到顶马上往下") 单片机边走边换, 只用电机剩下的余量, 夹爪落后 (偏高) 最多一个间隙。
//
// Plant: 单片机这边 (仿真)。500 Hz: 参考 = Hermite(缓存的点), 速度指令 = v_ref + KP·(p_ref - p), 电机速度一阶滞后,
// Z 有残余间隙 (play)。用来估计跟踪误差会不会超过固件的跟随误差限 (XY 3 mm, Z 1.5/3 mm)。

#include <cstdint>
#include <string>
#include <vector>

#include "vision/motion/planner.hpp"

namespace vision::motion {

/// TRJ 点的标志 (固件 AXIS_TRJ_FLAG_*)
inline constexpr std::uint8_t kTrjDown = 0x01;  ///< 这个点之后 Z 往下 (或者停着等往下): 电机贴上面那面齿
inline constexpr std::uint8_t kTrjEnd = 0x02;   ///< 最后一个点 (停住), 到位后单片机回 DONE TRJ

/// Z 现在贴着哪面齿
enum class Flank : std::int8_t { Unknown = -1, Up = 0, Down = 1 };

/// Z 齿条间隙 (固件 AXIS_Z_BACKLASH_MM、TRJ_GAP_*): 换面时电机空转一个间隙的速度/加速度上限, 要和固件一样
struct GapParams {
  double gap = 4.5;      ///< mm
  double vmax = 16;      ///< mm/s
  double amax = 60;      ///< mm/s^2
  double margin = 0.08;  ///< 多等一会儿 (s): 固件最后一段慢慢贴上去 (TRJ_GAP_LAND_PER_S) 多花的时间
  /// Z 往一个方向连续走不到这么多 (mm) 就不换面 (比如到了行程顶上解出来的零点零几毫米的小来回): 电机在间隙里空转一点, 夹爪基本不动
  double min_move = 0.3;
  /// 空转一个间隙要多久 (s)
  double crossing_time() const {
    return gap > vmax * vmax / amax ? gap / vmax + vmax / amax : 2 * std::sqrt(gap / amax);
  }
};

/// 发给单片机的一个轨迹点
struct Knot {
  int index = 0;           ///< 序号 (这条轨迹里的, 从 0 开始; 单片机按序号排, 中间不能缺)
  double t = 0;            ///< 时刻 (s, 上位机的时钟) = 开始时刻 + index × dt
  State state;
  std::uint8_t flags = 0;  ///< kTrjDown | kTrjEnd
};

/// "TRJ k x y z r vx vy vz vr f" (不带行尾)。drive_roll = false: r = -1 (单片机不管 roll)
std::string format_trj(const Knot& knot, bool drive_roll = true);

class Executor {
 public:
  /// lookahead: 提前多久发 (s)。上位机断了的时候单片机 50 ms 后发现, 用剩下的 (lookahead - 50 ms) 沿轨迹减速停下:
  /// Z 24 mm/s 要停在 0.2 s 以内, 减速度约 60 mm/s^2, 电机跟得上 (0.15 s 就要 80, 再加上轨迹本身的加速度就跟不上, 会冲过一点)。
  /// 越长换目标越慢 (改不了已经发出去的)
  explicit Executor(const Planner& planner, double lookahead = 0.25, GapParams gap = {})
      : planner_(planner), lookahead_(lookahead), gap_(gap) {}

  /// 新的一段移动, 从 now 时刻的 state (一般是静止) 开始; flank = Z 现在贴着哪面齿 (不知道就当要换)。
  /// 单片机那边是一条新的轨迹 (序号从 0 开始)。失败返回 false (什么都不发)
  bool begin(double now, const State& state, const Pose& goal, const HeightField& field, const Effector& effector,
             Flank flank = Flank::Unknown);
  /// 目标变了: 从已经发出去的最后一个点重新规划, 后面没发的点换成新的。那个点上刹不住 (走得快、离新目标太近,
  /// 或者在往反方向走, 见 brakes_within) 就沿原来的轨迹多走几个点再接 (splice_delay())。
  /// earliest: 最早从第几个点接 (在别的线程上规划时, 留出规划的时间, 见 adopt)。
  /// 失败返回 false (照旧走原来的); 最后一个点已经发出去了 (单片机认为这条轨迹已经结束) 也返回 false, 要用 begin
  bool retarget(const Pose& goal, const HeightField& field, const Effector& effector, int earliest = 0);
  /// 规划慢 (几十毫秒) 的时候不要挡着发点: 复制一份 (Executor copy = *this), 在 copy 上 retarget (earliest 往后留够规划的时间),
  /// 再用这个把结果换进来。这期间这边接着发点; copy 接上的那个点已经发出去了 (规划太慢), 或者这边换过轨迹, 就返回 false
  bool adopt(const Executor& planned);
  /// now 时刻要发出去的点 (时刻 <= now + lookahead 的、还没发的)
  std::vector<Knot> poll(double now);

  bool active() const { return !knots_.empty(); }
  /// 发了几个点 (knots[0 .. sent()-1])
  int sent() const { return sent_; }
  /// 全部发完了
  bool finished() const { return !knots_.empty() && sent_ >= static_cast<int>(knots_.size()); }
  double end_time() const { return t0_ + dt() * double(knots_.empty() ? 0 : knots_.size() - 1); }
  const Plan& last_plan() const { return plan_; }
  /// 现在这条 (拼接过的) 参考轨迹, 从 begin 的时刻开始 (含开头换面的原地等待)
  Trajectory reference() const { return {dt(), knots_}; }
  /// 每个点的标志 (和 reference() 的点一一对应)
  const std::vector<std::uint8_t>& flags() const { return flags_; }
  double start_time() const { return t0_; }
  /// 开头为了换齿面原地等了几个点
  int dwell_steps() const { return dwell_; }
  /// 上一次 retarget 为了刹得住, 沿原来的轨迹多走了几个点才接上新的 (0 = 从最后发出去的点直接接)
  int splice_delay() const { return splice_delay_; }
  /// 走完以后 Z 贴着哪面 (下一次 begin 的 flank)
  Flank final_flank() const;

 private:
  double dt() const { return planner_.options().dt; }
  void compute_flags();
  /// 每一段 Z 往哪走 (+1 下 / -1 上 / 0 不动), 走得太少的算不动
  std::vector<int> z_moves() const;

  const Planner& planner_;
  double lookahead_;
  GapParams gap_;
  double t0_ = 0;             // knots_[0] 的时刻
  std::vector<State> knots_;  // 每 dt 一个
  std::vector<std::uint8_t> flags_;
  Flank start_flank_ = Flank::Unknown;
  int dwell_ = 0;
  int splice_delay_ = 0;
  int splice_from_ = -1;      // 上一次 retarget 从第几个点接的
  int revision_ = 0;          // 每次 begin / retarget / adopt 加一
  int base_revision_ = -1;    // retarget 之前的 revision_ (adopt 时检查这边没换过)
  int sent_ = 0;              // knots_[0 .. sent_-1] 已经发了
  Plan plan_;
};

/// 单片机跟踪的仿真参数
struct PlantParams {
  double rate = 500;                         ///< 控制频率 (Hz)
  double kp = 15;                            ///< 位置误差 -> 速度 (1/s), 同固件 AXIS_MOVE_KP
  double tau[kAxes] = {0.01, 0.01, 0.015, 0.01};  ///< 电机速度环的一阶滞后 (s) [估计]
  double z_play = 0.3;                       ///< Z 补偿以后剩下的间隙 (mm) [估计]
};

struct TrackStats {
  double max_err[kAxes] = {};   ///< 运动中最大跟踪误差
  double final_err[kAxes] = {}; ///< 结束时 (参考停下以后 settle 秒) 的误差
  double max_err_t[kAxes] = {};
};

/// 用 Hermite 插值 (只用点的位置、速度, 和单片机一样) 跟踪参考轨迹 ref, 结束后再多跑 settle 秒
TrackStats simulate_tracking(const Trajectory& ref, const PlantParams& params = {}, double settle = 0.2);

}  // namespace vision::motion
