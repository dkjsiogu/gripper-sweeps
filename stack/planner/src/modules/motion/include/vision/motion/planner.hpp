#pragma once

// 最短时间轨迹规划 (MPC 每个周期解的就是它)。
//
// 一段移动: 从 start (任意状态, 可以正在动) 到 goal (停住)。步骤:
//   1. 走廊 (corridor.hpp): 沿起点 -> 终点的直线, 按高度场 + 夹爪形状切成几个盒子
//   2. 分配: 每一步在哪个盒子里。先排一个保守的 (先抬够、再转、再平移, 一段一段做完), 肯定可行
//   3. 固定分配以后, XY (路径坐标 s/l 两条链, 加上 CoreXY 皮带耦合)、Z、roll 三组互相独立, 都是凸的:
//      二分 "第几步到终点停住" (n) 找最小的可行 n, 三组取最大
//   4. 在这个 n 上解 (越早到越好 + jerk 平滑), 看轨迹实际上什么时候已经进了下一个盒子, 把换盒子的那一步提前, 回到 3。
//      每轮只会更快或者不变, 几轮就收敛 —— "边抬边走"、"边走边下" 就是这样出来的
//   5. 最后一轮的解就是轨迹 (每 dt 一个点, 中间 jerk 不变)

#include <string>
#include <vector>

#include "vision/motion/corridor.hpp"
#include "vision/motion/scene.hpp"
#include "vision/motion/types.hpp"

namespace vision::motion {

struct PlannerOptions {
  double dt = 0.025;           ///< 一步多长 (s)。也是发给单片机的轨迹点的间隔
  int max_steps = 320;         ///< 最多规划多少步 (8 s)
  int refine_iterations = 6;   ///< 分配最多改几轮
  /// 目标函数的权重 (都按轴的量级归一化过): 越早到越好 / jerk 越小越好。progress 大 = 更 "急"
  double w_progress = 1.0;
  double w_jerk = 0.02;
  CorridorParams corridor;
};

struct Plan {
  bool ok = false;
  std::string error;
  Trajectory traj;              ///< 从 start 开始, 停在 goal 结束
  Corridor corridor;
  std::vector<int> transitions; ///< 第 i 个元素 = 从盒子 i 换到盒子 i+1 的那一步
  int steps = 0;                ///< 到达的那一步 (= traj.knots.size() - 1)
  int nominal_steps = 0;        ///< 保守分配 (一段一段做完) 要多少步 (多留了 3 步)
  double nominal_time = 0;      ///< 一段一段做完 (先抬、再转、再平移、再下, 同样的限幅) 要多久 (s)
  int qp_solves = 0;            ///< 解了几次最优控制问题 (二分 + 改分配)
  int ipm_iterations = 0;       ///< 内点法一共迭代了多少次
  int iterations = 0;           ///< 改了几轮分配
  double plan_ms = 0;
  double corridor_ms = 0;        ///< 其中建走廊 (高度场剖面) 用的时间
};

class Planner {
 public:
  explicit Planner(Limits limits = {}, PlannerOptions options = {});

  /// field: 托盘上的东西 (不含夹着的那块; 要去夹的那块要在里面)。effector: 这一段移动时夹爪的样子
  Plan plan(const State& start, const Pose& goal, const HeightField& field, const Effector& effector) const;

  const Limits& limits() const { return lim_; }
  const PlannerOptions& options() const { return opt_; }

 private:
  Limits lim_;
  PlannerOptions opt_;
};

/// 一维从静止到静止走 d 的最短时间 (速度、加速度、jerk 都有上限; 7 段 S 曲线)
double scurve_time(double d, double v, double a, double j);

/// 从 s 沿现在的 XY 速度方向直线刹停, 停下的点沿 "s -> goal" 方向的位置还在这条线段上吗 (不往回退、不冲过 goal, 各允许 tol mm)。
/// 规划的走廊就是这条线段: 刹不住 (要冲过头再回来, 或者正往反方向走) 的时候 plan() 规划不出来。换目标时 Executor 用它挑从哪个点接
bool brakes_within(const State& s, const Pose& goal, const Limits& lim, double dt, double tol = 0.5);

}  // namespace vision::motion
