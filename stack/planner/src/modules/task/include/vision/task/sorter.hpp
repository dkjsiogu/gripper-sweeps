#pragma once

// 分拣: 等下位机就绪, 然后循环 "让开相机 -> 看一眼 -> 定下一块抓哪个 -> 抓起来丢进这一类的储物盒格子",
// 直到托盘上没有能抓的积木。
// 行程 (下位机 MOVE 走直线, 板上闭环, 到位误差 < 0.05 mm, 所以不用相机看夹爪):
//   拍照点 (look 里离现在最近的一个, 都在画面外) -> 斜着直接下到积木上的夹取高度 (张开的指尖一路都高过所有积木顶面)
//   -> 夹住 -> 竖直抬到 travel_z -> 平移到投放点 -> 松开 -> 最近的拍照点。夹爪已经张开就不再发 PLACE。
//   储物盒在抓的同时转到这一类的格子。
// 只用 Gantry 的动作接口和 IEye, 不知道相机、识别、协议的细节。
//
// 看一眼、重新计划 (plan): 抓走一块以后, 后面被挡住的露出来了, 旁边的也有地方下夹爪了。
// 计划里的下一块离这一轮抓走的都远 (50 mm 以上)、合拢时也碰不到别人, 就不回拍照点, 放完直接去抓它
// (这一次运行里要先确认夹到过一块; 没夹到一次以后又一块块看着抓)。
// 抓哪一块:
//   1. 能抓的才考虑: 认得出、整块看得见、在抓取范围里、有格子放、手指扫过的地方没有比指尖还高的托盘墙和凸起
//      (眼睛看到的障碍 + 配置的 tray)、张开的手指往下走时不会压到比指尖还高的积木,
//      而且夹得住: 沿夹爪方向不太宽 (max_width)、顶面是长方形的不能斜着放 (max_skew)、
//      顶上是一条棱的 (三角块侧躺) 要顺着棱夹两头的端面 (max_ridge_skew)。上次没夹到 (还在原地) 的那块不再试。
//      斜着放的 (regrasp_skew) 夹两次: 第一下把它摆正, 松开再夹。
//      手指合拢时会碰到旁边的积木没关系 (顶多挤开一点), 照抓
//   2. 周围干净的先抓 (合拢时不碰别人), 碰得到别人的排后面 (前面的抓走了它可能就干净了)
//   3. 再先抓 "挡着别人" 的: 紧挨着它的积木看不全或者夹的时候会碰到它, 抓走它别人就好抓了
//   4. 再按路程: 拍照点 -> 积木 -> 投放点, 走得少的先抓
// 放哪一格: 配置里写了 bins 就按它; 没写 (自动) 就每一类第一次被抓时给它下一个空格子, 同一类以后都放这一格。

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core/persistence.hpp>

#include "vision/control/gantry.hpp"
#include "vision/control/skills.hpp"
#include "vision/motion/executor.hpp"
#include "vision/task/eye.hpp"
#include "vision/task/wrist_eye.hpp"

namespace vision::task {

/// 一类积木放进储物盒的第几格
struct Bin {
  std::string label;
  int slot = 0;
};

/// 每一类放哪一格
class Bins {
 public:
  /// 自动: 每一类第一次被抓时给它下一个空格子 (共 slots 格)
  explicit Bins(int slots = 6) : slots_(slots), automatic_(true) {}
  /// 固定: 按配置, 没写的类别不抓
  Bins(std::vector<Bin> fixed, int slots) : slots_(slots), automatic_(false), bins_(std::move(fixed)) {}

  bool automatic() const { return automatic_; }
  int slots() const { return slots_; }
  const std::vector<Bin>& assigned() const { return bins_; }

  /// 这一类放第几格: 已经定了的那一格; 自动时还没定的给下一个空格子 (不记下)。0 = 没有格子可放
  int slot_for(const std::string& label) const;
  /// 记下这一类放 slot 格 (自动时第一次抓这一类)
  void assign(const std::string& label, int slot);

 private:
  int slots_;
  bool automatic_;
  std::vector<Bin> bins_;
};

/// 龙门坐标里的一块 X/Y 矩形
struct Area {
  double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  bool contains(double x, double y) const { return x >= x0 && x <= x1 && y >= y0 && y <= y1; }
  bool empty() const { return x1 <= x0 || y1 <= y0; }
};

/// 夹爪 (龙门坐标, mm)。两根手指沿 axis 方向张开、合拢; 龙门没有旋转轴, 方向是固定的。
/// open = 0 表示没量过: 不检查夹爪会不会碰到旁边的积木
struct Gripper {
  char axis = 'x';           ///< 手指沿 X 还是 Y 张开
  double open = 0;           ///< 张开时两根手指内侧的距离
  double finger = 6;         ///< 手指的厚度 (沿 axis)
  double finger_width = 15;  ///< 手指的宽度 (垂直 axis)
  double clearance = 2;      ///< 手指和旁边的积木至少要隔开这么远
  /// 张开时指尖比合拢时的指尖高多少 (手指是摆着张开的)。> 0 时下去抓之前不用先停在平移高度:
  /// 只要张开的指尖高过所有积木顶面 (留 hover_margin), 就从拍照点斜着直接下到夹取高度。0 = 没量过, 老办法 (先平移再竖直下)
  double open_rise = 0;
  double hover_margin = 10;  ///< 张开的指尖斜着走时, 至少比所有积木顶面高这么多
  /// 沿 axis 最宽能夹多宽的积木 (0 = 不检查)。手指是摆着合拢的 (一边往里一边往下), 积木太宽时
  /// 手指碰到它的那一刻指尖还在上面, 会压到积木顶上 (真机上这样把夹爪压歪过)
  double max_width = 0;
  /// 沿 axis 比这个宽的积木夹深一点: 指尖下到离它底下的托盘底面 2 mm (手指碰到宽的积木时指尖还高, 夹深了才不会压到顶上)。
  /// 0 = 都按 grip_depth
  double deep_width = 0;
  /// 顶面是长方形的积木, 它的面和手指最多斜多少度 (0 = 不检查)。龙门不能转, 斜得多了一夹就滑开、把积木拧走
  double max_skew = 0;
  /// 顶上是一条棱的积木 (三角块侧躺, 斜面朝上): 棱和手指合拢方向最多差多少度 (0 = 不检查)。
  /// 平行的手指只有夹两头的三角形端面才夹得住; 夹到斜面上, 压紧的力有往下的分量, 一抬就从手指中间滑出去
  double max_ridge_skew = 35;
  /// 面和手指斜了这么多度以上 (方块、长条、三角块的棱), 夹两次: 第一次合拢把它摆正, 松开再夹 (0 = 只夹一次)。
  /// 斜着的方块手指先碰到两个角, 位置差一点就从侧面把它挤歪; 摆正以后再夹, 差几毫米也夹得稳
  double regrasp_skew = 0;
  /// 正中间下不去 (手指会碰到墙、台阶、旁边的积木, 或者超出龙门行程) 时, 夹爪中点可以偏开积木中心:
  ///   沿手指宽度 (垂直合拢方向) 偏多少不是配置, 按胶垫算 (见 plan.cpp 的 lift_offset / drag_overlap):
  ///     抓起来: 积木重心要在胶垫压着的那一段里 (误差 clearance 算进去), 最多 finger_width / 2 - clearance;
  ///     偏得更多: 不抓起来, 夹住一边贴着底面拖到够得着的地方 (Step::drag_x/drag_y), 再看一眼重新夹
  ///   max_push: 沿合拢方向最多偏多少 (先碰到的那根手指把积木推过来这么多再夹住)。0 = 不推。
  ///     超过 3 = 偏开中心夹 (见 plan.cpp 的 kSmallPush): 每 1 mm 一档, 拖的时候也能偏, 推到的地方有东西就不这样夹
  double max_push = 0;
  /// 顶面最小外接矩形的短边超过这个 (mm) 就不是一块积木 (挨着的两块被识别成了一块), 不夹。
  /// 0 = 按夹爪张到最开能套进去的算 (open - 2 * clearance; open 也是 0 时不检查)
  double max_block_width = 0;
  /// 少张开一点 (张开时手指占的地方小, 密集的积木中间也下得去): 舵机脉宽 (ms) -> 两指内侧距离 (mm) 的表。
  /// 空 = 只用默认的全开 (open)。全开下不去时才少张开, 而且手指离积木至少还留 open_margin (每边)
  std::vector<std::pair<double, double>> open_pulses;
  double open_margin = 6;
  /// 手指侧面外形 (实测, 见 picker.yaml 的 finger_profile)。四连杆手指上半截往外撇, 张得越小撇得越多;
  /// 张开时指尖也比合拢时低一点。指尖下到比旁边积木顶面低的时候, 撇出来的那段会压到它
  /// (11-25 拖六棱柱: 指尖外沿离旁边的方块 5 mm, 方块顶面那么高的地方手指外沿多伸出 4 mm, 压上去卡住了)。
  /// profile_heights: 离 (这时的) 指尖底多高; profile 每行 [张开宽度, 指尖比合拢时低多少, 各高度处外侧比指尖外侧多伸出多少...],
  /// 按张开宽度从小到大。空 = 手指上下一样粗 (只算指尖)
  std::vector<double> profile_heights;
  std::vector<std::vector<double>> profile;
  /// 张开到 gap 时指尖比合拢时低多少 (mm, 张开宽度之间线性插值, 两头外面按最近的一行)
  double tip_drop(double gap) const { return profile_at(gap, [](const std::vector<double>& r) { return r[1]; }); }
  /// 张开到 gap 时, 离指尖底 h 以下手指外侧最多比指尖外侧多伸出多少 (mm, >= 0)
  double flare(double gap, double h) const {
    if (h <= 0 || profile_heights.empty()) return 0.0;
    const auto& hs = profile_heights;
    return profile_at(gap, [&](const std::vector<double>& r) {
      // 这一行从下往上的包络 (h 以下最宽的地方), 高度之间线性插值
      double env = 0, prev = 0;
      for (std::size_t k = 0; k < hs.size(); ++k) {
        env = std::max(env, r[2 + k]);
        if (h <= hs[k]) return k == 0 ? env : prev + (env - prev) * (h - hs[k - 1]) / (hs[k] - hs[k - 1]);
        prev = env;
      }
      return env;
    });
  }
  template <typename F>
  double profile_at(double gap, F value) const {
    if (profile.empty()) return 0.0;
    if (gap <= profile.front()[0]) return value(profile.front());
    for (std::size_t k = 1; k < profile.size(); ++k) {
      if (gap <= profile[k][0]) {
        const double a = (gap - profile[k - 1][0]) / (profile[k][0] - profile[k - 1][0]);
        return value(profile[k - 1]) + a * (value(profile[k]) - value(profile[k - 1]));
      }
    }
    return value(profile.back());
  }
  double closed = 17;        ///< 合拢 (空着) 时两指内侧距离 (mm, MPC Effector 用)
  double finger_length = 34;  ///< 指尖到夹爪本体最低处 (mm, MPC Effector 用)
  double body_radius = 26;    ///< 夹爪本体水平半径 (mm, MPC Effector 用)
  bool use_roll = false;      ///< true = 自动选择最佳 roll 舵机角 (0~180°); false = 固定沿 axis
  double roll_offset = 43;    ///< 合拢方向在龙门 XY 里的角度 = R - roll_offset (度)
  double default_roll = 133;  ///< 拍照 / 停靠 / 投放及对称积木时的默认 roll 角 (度, 也是手眼标定时的参考角)
  /// Roll 转轴到夹爪指尖中点的偏心矢量 (mm, 在龙门 XY 坐标系下于 R = default_roll 时测得)。
  /// 转到任意角 R (delta = R - default_roll) 时, 夹爪中点相对手眼基准的位移:
  ///   dx = ex*(cos(delta)-1) - ey*sin(delta),  dy = ex*sin(delta) + ey*(cos(delta)-1)
  double roll_ecc_x = 0;
  double roll_ecc_y = 0;

  // ---- 叠放: 三维避让 (reach = true 时启用, 见 plan.cpp) ----
  /// true = 抓取位置上本体不压东西; 平移高度上找得到张开套进去、夹着搬出来的路; 叠着的先拿
  bool reach = false;
  /// 夹爪本体的长方体, 每行 [跟法, u0, u1, w0, w1, z0, z1]: u 沿合拢方向, w 沿手指宽度, z 从指尖往上。
  /// 跟法 1: 跟着一侧手指走 (u 从手指内面量起, 另一侧转 180 度对称); 0: 跟 roll 转, 不随开合动; 2: 不跟 roll 转
  std::vector<std::vector<double>> body_boxes;
  double finger_mount = 12;  ///< 手指自由长度 (finger_length) 上面还有多长也是手指
  double body_side = 2;      ///< 本体和旁边的东西水平方向留的间隙 (mm)
  double over_tip = 1;       ///< 指尖从矮东西上面过时留的间隙 (mm)
  double over_body = 2;      ///< 本体从东西上面过时留的间隙 (mm)
  double carry_side = 3;     ///< 夹着的积木和旁边的东西水平间隙 (mm)
  double carry_over = 2;     ///< 夹着的积木从东西上面过时, 底下留的间隙 (mm)
  bool no_touch = false;     ///< 合拢时手指扫过的地方也不能有别的积木 (不然只是排在后面照抓)

  /// R 角相对 default_roll 的夹爪中点位移 (dx, dy) (mm)。不启用 roll 或无偏心返回 (0, 0)
  std::pair<double, double> roll_shift(double roll) const {
    if (!use_roll || roll < 0 || (roll_ecc_x == 0 && roll_ecc_y == 0)) return {0.0, 0.0};
    const double d = (roll - default_roll) * (3.14159265358979323846 / 180.0);
    const double c = std::cos(d) - 1.0, s = std::sin(d);
    return {roll_ecc_x * c - roll_ecc_y * s, roll_ecc_x * s + roll_ecc_y * c};
  }
};

/// 坐标都是龙门坐标 (下位机的坐标, mm)。Z 往哪边是 "下" 由 pick.travel_z -> table_z 的方向决定
struct SorterConfig {
  control::Position park;    ///< 结束时停在这里 (要完全让开相机)。look 没写时也在这里拍照
  /// 拍照点 (都要完全让开相机), 每次去离现在最近的那个。空 = 只用 park
  std::vector<control::Position> look;
  Area work_area;            ///< 只抓这个范围里的积木
  /// 托盘四面墙的内侧 (龙门坐标)。夹的时候指尖比墙低、张开的手指 (加上 clearance) 又伸到墙外的积木不抓。
  /// 相机看得见的墙眼睛也会报成障碍 (Obstacle), 这里主要管相机看不到的那段墙。空 = 不检查
  Area tray;
  double wall_height = 14;   ///< 托盘的墙比底面高多少 (mm)
  control::Position drop;    ///< 在这里松开夹爪, 积木掉进储物盒 (投放口正上方)
  double table_z = 50;       ///< 托盘底面的 Z
  double grip_depth = 12;    ///< 夹爪下到积木顶面以下多深 (mm)
  int max_failures = 3;      ///< 连续几次没夹到就停 (多半是手眼标定偏了)
  int max_picks = 0;         ///< 最多抓几块 (0 = 不限)
  Bins bins;                 ///< 每一类放哪一格 (默认自动)
  Gripper gripper;
  Area floor;               ///< 托盘平底 (龙门坐标)。拨开时积木只能挪在平底里; 空 = 不拨
  double floor_cut = 0;     ///< 平底切掉的角: x + y <= floor_cut (0 = 没有)
  int max_push_moves = 0;   ///< 没有能抓的时候可以拨开一次 (> 0 启用)
  control::PickParams pick;     ///< 平移高度等 (在 gantry.yaml 里)
  control::Position travel{};   ///< 可选龙门行程上限 [0, travel] (用于检查 Roll 偏心补偿后是否越界; 0 = 不查)
  bool use_mpc = false;         ///< true = 启用 MPC 轨迹流规划 (MotionDriver + Planner)
  motion::GapParams z_gap;   ///< MPC Z 轴齿条间隙参数 (需与固件 TRJ_GAP_* 对齐)
  /// MPC 各轴速度 / 加速度上限 (mm/s, mm/s^2; roll 为 deg/s, deg/s^2)
  struct MpcLimits {
    double xy_vel = 150;
    double z_vel = 130;
    double r_vel = 300;
    double xy_acc = 800;
    double z_acc = 750;
    double r_acc = 3000;
  } mpc_limits;
  /// 腕部相机实时视觉伺服与夹后判空参数 (传入 IWristEye 且有标定外参时生效)
  struct WristServoConfig {
    bool enabled = true;               ///< 启用 MPC 接近中途实时精修 (retarget)
    double max_shift_mm = 15.0;        ///< 相对 D435i 初值允许的最大修正距离 (mm)
    double min_update_mm = 0.8;        ///< 残差大于此值才触发一次 retarget (mm)
    int confirm_frames = 2;            ///< 连续几帧测量一致 (<= 2.5 mm) 才采信
    int retarget_cooldown_ms = 120;    ///< 两次 retarget 之间的最小间隔 (ms)
    bool check_grasp = true;           ///< 抬升送投中途腕部判空, 连续空夹立即中止并原地重抓 1 次
    double grasp_check_dist_mm = 25.0; ///< 距抓取点水平拉开多远后才开始判空 (避开原地积木)
    int empty_confirm_frames = 2;      ///< 连续几帧判空才中止送投
  } wrist_servo;

  /// Z 增大是往下 (+1) 还是往上 (-1)
  double down() const { return table_z >= pick.travel_z ? 1 : -1; }

  /// config/picker.yaml 的 task 和 bins 两节 (bins 不写或者写 auto = 自动)。slots: 储物盒有几格。pick 不在这里读
  static SorterConfig from_yaml(const cv::FileNode& task, const cv::FileNode& bins, int slots = 6);
};

/// 对一块积木的打算
struct Step {
  Target target;
  Bin bin;
  double grip_z = 0;  ///< 夹的时候下到哪里
  int frees = 0;      ///< 抓走它, 紧挨着它的积木里有几块原来夹的时候会碰到旁边的 / 看不全的
  bool crowded = false;     ///< 手指合拢时会碰到旁边的积木 (照抓, 排在周围干净的后面)
  bool regrasp = false;     ///< 斜着放: 夹两次 (见 Gripper::regrasp_skew)
  double roll = -1;         ///< 目标 roll 舵机角 (度, 0~180); < 0 表示不驱动 roll
  std::string crowded_by;   ///< 碰到的是哪一类
  /// 夹爪中点相对积木顶面中心的偏移 (龙门 XY, mm; 见 Gripper::max_push)。0 = 正中间夹
  double aim_x = 0, aim_y = 0;
  /// 合拢时积木跟着挪多少 (龙门 XY, mm): 先碰到的手指沿合拢方向把它推到两指中间。一般就是偏移里沿合拢
  /// 方向的那部分; 偏得多且积木两边不对称 (三角块) 时按两指之间实际夹着的部分算
  double slide_x = 0, slide_y = 0;
  /// 拖 (不抓走): 夹住以后贴着底面把积木平移这么多 (龙门 XY, mm), 松开、抬起来, 再看一眼重新计划。
  /// 积木中心够不着 (贴着远处的墙, 在龙门行程外) 时用: 夹爪只够得着它的一边, 那样抬起来重心在胶垫外面,
  /// 但贴着底面拖只要胶垫压着面就行。0 = 正常抓走
  double drag_x = 0, drag_y = 0;
  bool drag() const { return drag_x != 0 || drag_y != 0; }
  /// 拨开 (不抓): 两指合拢当推杆, 下到 grip_z 后沿 (push_x, push_y) 推, 沿原路退 kPushRetract 再抬起来, 重新看。
  /// target = 被推的那块, slide_x/slide_y = 它推完挪多少
  static constexpr double kPushRetract = 2.0;
  double push_x = 0, push_y = 0;
  bool push() const { return push_x != 0 || push_y != 0; }
  /// 平移高度上的路 (龙门指令坐标, 含终点): approach 从投放点到下爪点; route 夹着从下爪点到投放点。
  /// 空 = 直走 (没启用三维避让)
  std::vector<std::pair<double, double>> approach, route;
  /// 下去之前张开到多少: 舵机脉宽 (ms) 和两指内侧距离 (mm)。0 = 默认的全开 (见 Gripper::open_pulses)
  double open_pulse = 0;
  double open_gap = 0;
};

/// 不抓的积木和原因
struct Skip {
  Target target;
  std::string reason;
};

struct Plan {
  std::vector<Step> steps;    ///< 能抓的, 按先后排好 (第一块就是下一块要抓的)
  std::vector<Skip> skipped;  ///< 不抓的
};

/// 看到的积木里哪些能抓、按什么顺序、放到哪 (见文件开头)。不动龙门, 也不改 bins
/// obstacles: 眼睛看到的墙、凸起 (见 IEye::obstacles), 手指扫过的地方不能有比指尖还高的
Plan plan(const SorterConfig& config, const std::vector<Target>& seen, const Bins& bins,
          const std::vector<Obstacle>& obstacles = {});


inline Plan plan(const SorterConfig& config, const std::vector<Target>& seen) { return plan(config, seen, config.bins); }

struct SortReport {
  int picked = 0;                        ///< 放好的块数
  int missed = 0;                        ///< 没夹到的次数
  int dragged = 0;                       ///< 拖了几次 (贴墙够不着的, 夹住一边拖到够得着的地方)
  std::map<std::string, int> per_label;  ///< 每一类放好了几块
  std::vector<Bin> bins;                 ///< 每一类放在了哪一格
  std::vector<Skip> left;                ///< 最后托盘上还剩下的 (抓不了的) 积木和原因
  std::string stop_reason;
  bool too_many_misses = false;          ///< 是连续 max_failures 次没夹到停下的 (多半是手眼标定偏了)
};

/// 分拣进行到哪一步了 (给屏幕显示用)。指针只在回调里有效
struct SortProgress {
  enum class Stage {
    Waiting,     ///< 等下位机就绪
    Looking,     ///< 去拍照点、看一眼
    Planned,     ///< 看完了: seen / plan 是这一次看到的和计划 (plan->steps 空 = 没有能抓的了)
    Missed,      ///< 上次抓的没带走。note: still (还在原地, 不再试) / slid (滑到了旁边) / flung (甩到了远处)
    Approaching, ///< 下去抓 step (note = drag: 下去拖)
    Grasping,    ///< 夹。note = regrasp: 斜着放, 第一下摆正了, 松开再夹; note = drag: 夹住一边拖 (Step::drag_x/drag_y)
    Lifting,     ///< 夹住了往上抬
    Dropping,    ///< 去投放点
    Dropped,     ///< 松开了, 掉进了储物盒
    Dragged,     ///< 拖完了, 松开抬起来了 (积木还在托盘上, 下一次看重新计划)
    Parking,     ///< 结束了, 回停车点
  };
  Stage stage = Stage::Waiting;
  const std::vector<Target>* seen = nullptr;  ///< Planned: 这一次看到的全部
  const Plan* plan = nullptr;                 ///< Planned
  const Step* step = nullptr;                 ///< Approaching ~ Dropped: 正在抓的这一块
  const Target* missed = nullptr;             ///< Missed: 没带走的那块 (上次看到的样子)
  const SortReport* report = nullptr;         ///< 一直有: 到现在为止 (bins 还没填)
  const Bins* bins = nullptr;                 ///< 一直有: 每一类放哪一格 (自动时抓的过程中一类一类定下来)
  std::string note;
};
/// 回调在分拣的线程里调用, 要快, 不要抛异常 (抛了也只记一条日志)
using SortObserver = std::function<void(const SortProgress&)>;

class Sorter {
 public:
  Sorter(control::Gantry& gantry, IEye& eye, SorterConfig config);

  /// 每走一步告诉 observer (在 run() 之前设)
  void set_observer(SortObserver observer) { observer_ = std::move(observer); }
  /// 挂载腕部相机视觉伺服接口 (可选; 指针需在 run() 期间有效)
  void set_wrist_eye(IWristEye* wrist) { wrist_ = wrist; }

  /// 等下位机就绪后一直分拣到托盘上没有能抓的积木 (或抓够 max_picks 块, 或连续没夹到)。
  /// 夹爪判断不了夹没夹到: 每抓一块都在下一次看的时候确认它不在原地了, 旁边也没多出一块 (夹起来又滑掉的)。
  /// 龙门出错 (包括急停) 抛 GantryError
  SortReport run();

  /// 等下位机就绪, 夹爪抬到顶、Roll 回正、回停靠点 (run() 开头也做, 做过了就跳过)。
  /// 开始分拣之前先做好, 龙门停在 park 拍静态画面认积木, 启动后马上就能抓
  void prepare();

  const SorterConfig& config() const { return cfg_; }

 private:
  void park();
  /// 去离现在最近的拍照点 (先竖直抬到 travel_z)
  void go_look();
  /// 张开的夹爪从现在的位置去夹 s: 指尖一路高过所有积木就斜着直接下去, 否则先下到够高的地方再竖直下
  void approach(const Step& s, const std::vector<Target>& seen, const std::vector<Obstacle>& obstacles);
  /// 夹住以后竖直抬到 to。抬不起来 (Stuck: 手指勾住了东西) 不再试, 抛出去停下
  void lift(const control::Position& to);

  bool open_ = false;  ///< 夹爪现在是张开的 (发过 PLACE, 之后没发 GRAB)
  bool prepared_ = false;  ///< prepare() 做过了
  double open_pulse_ = 0;  ///< 张开时发的 PLACE 脉宽 (0 = 默认全开; 见 Step::open_pulse)
  SortObserver observer_;
  IWristEye* wrist_ = nullptr;

  control::Gantry& gantry_;
  IEye& eye_;
  SorterConfig cfg_;
};

}  // namespace vision::task
