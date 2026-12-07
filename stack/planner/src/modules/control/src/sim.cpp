// 模拟下位机: 分拣装置固件的文本协议 + 模拟的三轴/夹爪/储物盒/积木
#include "vision/control/sim.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <thread>
#include <variant>

namespace vision::control {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kLineMax = 95;   ///< 一行最多这么多字符 (LINE_MAX_LEN - 1)
constexpr double kZeroMmS = 0.05;      ///< 比它小的速度按 0 处理, 锁住当前位置 (VEL_ZERO_MM_S)
constexpr double kBoxTolDeg = 2;
constexpr double kStallMm = 2;         ///< 往下最多比托盘底面深这么多 (再往下顶住了)
// 轨迹流 (sorter_axis.c 的 TRJ 部分, 简化: 没有 Z 齿条间隙)
constexpr double kTrjKp = 15;            ///< 速度指令 = 轨迹速度 + KP × 误差 (AXIS_MOVE_KP)
constexpr double kTrjHostTimeout = 0.05; ///< 这么久没收到新的点就沿轨迹减速 (TRJ_HOST_TIMEOUT_MS)
constexpr double kTrjLow = 0.08;         ///< 缓存里剩下的轨迹不到这么久也减速 (TRJ_LOW_S)
constexpr double kTrjStall = 0.2;        ///< 停下以后这么久还没有新的点: FAIL TRJ (TRJ_STALL_MS)
/// 跟随误差超过它: FAIL (AXIS_MOVE_*_FOLLOW_MM)。Z 往下走不动 (参考比实际深) 用紧的, 往上用松的
constexpr double kTrjFollowXy = 3, kTrjFollowZ = 1.5, kTrjFollowZUp = 3;
constexpr double kTrjTolXy = 0.05, kTrjTolZ = 0.15;   ///< 到位 (AXIS_MOVE_TOL_MM, TRJ_Z_TOL_MM)
constexpr double kTrjSettleMax = 1.0, kTrjLooseTol = 0.3;  ///< 这么久还没到位: 误差 < 宽松容差算 DONE, 否则 FAIL
constexpr double kZupMmS = 3;            ///< ZUP 抬的速度
constexpr double kZupGrace = 0.4;        ///< ZUP 开始后这么久内不判推不动
constexpr double kGripCloseMs = 1.05, kGripOpenMs = 1.75;  ///< 夹爪默认脉宽 (GRIPPER_CLOSE/OPEN_PULSE_MS)

/// a 往 b 走一步, 最多走 step
double approach(double a, double b, double step) { return a + std::clamp(b - a, -step, step); }

/// 三次 Hermite: 两头的位置 p0 p1、速度 v0 v1, 段长 h, 在 tau 处的位置和速度
void hermite(double p0, double v0, double p1, double v1, double h, double tau, double& p, double& v) {
  const double s = tau / h;
  p = (2 * s * s * s - 3 * s * s + 1) * p0 + (s * s * s - 2 * s * s + s) * h * v0 + (-2 * s * s * s + 3 * s * s) * p1 +
      (s * s * s - s * s) * h * v1;
  v = (6 * s * s - 6 * s) / h * p0 + (3 * s * s - 4 * s + 1) * v0 + (-6 * s * s + 6 * s) / h * p1 + (3 * s * s - 2 * s) * v1;
}

}  // namespace

struct SimGantry::Impl {
  SimConfig cfg;
  std::unique_ptr<ITransport> link;
  mutable std::mutex mutex;

  double now = 0;   ///< 模拟时间 (秒, 已经乘了 time_scale): 上线、标定、夹爪、储物盒
  double real = 0;  ///< 真实时间 (秒): 三轴、看门狗
  GantryState state = GantryState::Waiting;
  int fault = 0;
  double phase_end = 0;  ///< 等上线 / 标定什么时候结束

  Position pos;
  Velocity command;      ///< 收到的速度 (限幅之后)
  Velocity velocity;     ///< 实际速度 (电机跟上 command 要一点时间)
  double last_vel = 0;   ///< 最近一次收到 VEL 的时间 (real)
  bool moving = false;   ///< 在走 MOVE
  Position move_goal;
  double move_speed = 1;
  double move_progress_at = 0;  ///< MOVE: 最近一次离目标更近是什么时候 (real)
  double move_best = 0;

  Gripper gripper = Gripper::Off;
  Command gripper_command = Command::None;
  double gripper_end = -1;  ///< 夹爪动作什么时候做完 (< 0 = 没在动)
  double grip_pulse = 0;    ///< 夹爪舵机脉宽 (ms), 0 = 不出力
  double roll = -1;         ///< roll 角度 (度), -1 = 不出力 (舵机一下子就转到, 按固件的时间算 "转完")
  double roll_end = -1;     ///< roll 什么时候转完 (< 0 = 没在转)

  /// 轨迹流: 收到的点 (下标 = 序号)
  struct TrjKnot {
    Position p;
    double r = -1;
    Velocity v;
  };
  std::vector<TrjKnot> trj;
  bool trj_running = false, trj_end = false, trj_broken = false;
  double trj_s = 0;       ///< 走到了轨迹的哪个时刻 (s)
  double trj_sdot = 0;    ///< 轨迹时间走多快 (1 = 正常; 断流时减到 0, 沿轨迹停下)
  double trj_rx = 0;      ///< 最近一次收到点 (real)
  double trj_stop = -1;   ///< 走到收到的最后一个点停下了 (没有结束标志) 是什么时候 (real)
  double trj_settle = -1; ///< 走到最后一个点 (有结束标志) 开始等到位是什么时候 (real)

  bool jogging = false;   ///< ZUP 在抬
  double jog_left = 0, jog_since = 0;

  double box_angle = 0, box_goal = 0;  ///< 储物盒角度 (度; 第 n 格对准投放口是 (n - 1) * 360 / 格数)
  int box_slot = 0;                    ///< 目标格号
  bool box_busy = false;
  double box_since = 0;

  std::vector<SimObject> objects;
  int next_id = 1;
  bool jammed = false, frozen = false;
  std::vector<std::string> lines;
  std::string rx;
  bool overflow = false;

  std::atomic<bool> alive{true};
  std::thread thread;

  Impl(std::unique_ptr<ITransport> l, SimConfig c) : cfg(c), link(std::move(l)) {
    pos = cfg.start;
    phase_end = cfg.online_s;
    thread = std::thread([this] { run(); });
  }

  ~Impl() {
    alive = false;
    thread.join();
  }

  void run() {
    auto last = Clock::now();
    std::uint8_t buf[256];
    while (alive) {
      std::size_t n = 0;
      try {
        n = link->read(buf, sizeof buf, 1);
      } catch (...) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));  // 对端关了
      }
      std::lock_guard lock(mutex);
      const auto t = Clock::now();
      const double dt = std::chrono::duration<double>(t - last).count();
      last = t;
      if (frozen) continue;
      real += dt;
      for (std::size_t i = 0; i < n; ++i) receive(static_cast<char>(buf[i]));
      step(dt);
    }
  }

  void send(const Reply& r) {
    const std::string s = format(r) + "\r\n";
    try {
      link->write(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
    } catch (...) {
      // 上位机没在听: 真的下位机也是丢掉
    }
  }

  void send(Reply::Kind kind, Command command) {
    Reply r;
    r.kind = kind;
    r.command = command;
    send(r);
  }

  void event(GantryState s, int f = 0) {
    Reply r;
    r.kind = Reply::Kind::Event;
    r.status.state = s;
    r.status.fault = f;
    send(r);
  }

  /// 拼行, 和 HostCommGetCmd 一样: 太长的行整行报 ERR LINE
  void receive(char c) {
    if (c == '\0') return;
    if (c != '\n' && c != '\r') {
      if (rx.size() < kLineMax) rx += c;
      else overflow = true;
      return;
    }
    const std::string line = std::move(rx);
    const bool too_long = overflow;
    rx.clear();
    overflow = false;
    if (too_long) {
      lines.push_back(line);
      refuse(Refusal::LineTooLong);
    } else if (!line.empty()) {
      lines.push_back(line);
      execute(line);
    }
  }

  void refuse(Refusal why) {
    Reply r;
    r.kind = Reply::Kind::Refused;
    r.refusal = why;
    send(r);
  }

  void execute(const std::string& line) {
    const auto parsed = parse_request(line, cfg.box_slots);
    if (const auto* why = std::get_if<Refusal>(&parsed)) return refuse(*why);
    const Request& req = std::get<Request>(parsed);
    Reply ok;
    ok.kind = Reply::Kind::Accepted;
    ok.command = req.command;

    switch (req.command) {
      case Command::None: return;
      case Command::Stat: {
        Reply r;
        r.kind = Reply::Kind::Status;
        GantryStatus& st = r.status;
        st.state = state;
        st.position = pos;
        st.velocity = velocity;
        st.box = box_slot;
        st.gripper = gripper;
        st.busy = static_cast<std::uint8_t>((moving || trj_running || jogging ? kBusyAxes : 0) |
                                            (box_busy ? kBusyBox : 0) | (gripper_end >= 0 ? kBusyGripper : 0) |
                                            (roll_end >= 0 ? kBusyRoll : 0));
        st.fault = fault;
        st.roll = roll;
        st.grip_pulse = grip_pulse;
        return send(r);
      }
      case Command::Stop:
        send(ok);
        return enter_error(kFaultStopped);
      case Command::Calib:
        send(ok);
        return start_calibration();
      default: break;
    }

    // 夹爪和 roll 是舵机: 除了标定中都执行; ZUP 只在没标定 (等标定 / 故障) 时执行; 其他的要标定好
    const bool servo = req.command == Command::Grab || req.command == Command::Place || req.command == Command::Roll;
    if (req.command == Command::Zup) {
      if (state != GantryState::Waiting && state != GantryState::Error) return refuse(Refusal::NotReady);
    } else if (servo) {
      if (state == GantryState::Calibrating) return refuse(Refusal::NotReady);
    } else if (state != GantryState::Ready) {
      return refuse(Refusal::NotReady);
    }
    switch (req.command) {
      case Command::Vel: {
        // 每轴限幅, 再按两条皮带 (A = vx + vy, B = vx - vy) 各自限幅: 斜着太快时方向会偏, 和固件一样
        Velocity v{std::clamp(req.velocity.x, -cfg.xy_speed, cfg.xy_speed),
                   std::clamp(req.velocity.y, -cfg.xy_speed, cfg.xy_speed),
                   std::clamp(req.velocity.z, -cfg.z_speed, cfg.z_speed)};
        const double a = std::clamp(v.x + v.y, -cfg.belt_speed, cfg.belt_speed);
        const double b = std::clamp(v.x - v.y, -cfg.belt_speed, cfg.belt_speed);
        v.x = (a + b) / 2;
        v.y = (a - b) / 2;
        for (double* c : {&v.x, &v.y, &v.z}) {
          if (std::fabs(*c) < kZeroMmS) *c = 0;
        }
        command = ok.velocity = v;
        last_vel = real;
        moving = false;  // VEL 打断 MOVE / TRJ (不回 DONE)
        trj_running = false;
        break;
      }
      case Command::Move:
        move_goal = ok.target = {std::clamp(req.target.x, 0.0, cfg.travel.x), std::clamp(req.target.y, 0.0, cfg.travel.y),
                                 std::clamp(req.target.z, 0.0, cfg.travel.z)};
        move_speed = req.speed;
        moving = true;
        trj_running = false;  // MOVE 打断 TRJ
        move_progress_at = real;
        move_best = 1e9;
        break;
      case Command::Trj:
        if (!push_trj(req.point, ok)) return;
        break;
      case Command::Grab:
      case Command::Place:
        if (req.value < 0) {  // 舵机断电, 没有 DONE
          gripper = Gripper::Off;
          grip_pulse = 0;
          gripper_end = -1;
          ok.value = -1;
          break;
        }
        gripper = req.command == Command::Grab ? Gripper::Closed : Gripper::Open;
        gripper_command = req.command;
        gripper_end = now + cfg.gripper_s;
        grip_pulse = ok.value = req.value > 0 ? req.value : req.command == Command::Grab ? kGripCloseMs : kGripOpenMs;
        break;
      case Command::Roll: {
        // 转完的时间 = 0.2 s + 4 ms/度 × 转过的角度 (从不出力开始按转满算), 和 ROLL_ACTION_* 一样
        const double turn = roll < 0 ? kRollRange : std::fabs(req.value - roll);
        roll = ok.value = req.value;
        roll_end = req.value < 0 ? -1 : now + 0.2 + 0.004 * turn;
        break;
      }
      case Command::Zup:
        jogging = true;
        jog_left = ok.value = req.value;
        jog_since = real;
        break;
      case Command::Box:
        ok.box = box_slot = req.box;
        box_goal = (req.box - 1) * 360.0 / cfg.box_slots;
        box_busy = true;
        box_since = now;
        break;
      default: break;
    }
    send(ok);
  }

  void stop_motors() {
    command = velocity = {};
    box_busy = false;
    moving = false;
    trj_running = false;
    jogging = false;
  }

  /// TRJ 的一个点 (AxisTrjPush): 收下返回 true (ok 里填 OK TRJ k n), 不收就回 ERR 返回 false
  bool push_trj(const TrajectoryPoint& p, Reply& ok) {
    const double vmax[3] = {1.5 * cfg.xy_speed, 1.5 * cfg.xy_speed, 1.5 * cfg.z_speed};
    const double v[3] = {p.velocity.x, p.velocity.y, p.velocity.z}, q[3] = {p.position.x, p.position.y, p.position.z};
    const double hi[3] = {cfg.travel.x, cfg.travel.y, cfg.travel.z};
    for (int i = 0; i < 3; ++i) {
      if (!(std::fabs(v[i]) <= vmax[i]) || !(q[i] >= -0.5 && q[i] <= hi[i] + 0.5)) {
        refuse(Refusal::BadArgument);
        return false;
      }
    }
    if (!(p.roll <= kRollRange) || !(std::fabs(p.roll_rate) <= 2000)) {
      refuse(Refusal::BadArgument);
      return false;
    }
    TrjKnot kn;
    kn.p = {std::clamp(q[0], 0.0, hi[0]), std::clamp(q[1], 0.0, hi[1]), std::clamp(q[2], 0.0, hi[2])};
    kn.r = p.roll < 0 ? -1 : p.roll;
    kn.v = p.velocity;
    const int seg = static_cast<int>(trj_s / kTrjDt);
    if (p.index == 0) {  // 新的一条: 从现在的位置开始
      if (std::fabs(q[0] - pos.x) > kTrjStartTol || std::fabs(q[1] - pos.y) > kTrjStartTol ||
          std::fabs(q[2] - pos.z) > kTrjStartTol) {
        refuse(Refusal::BadArgument);
        return false;
      }
      trj.assign(1, kn);
      trj_running = true;
      trj_end = (p.flags & kTrjEnd) != 0;
      trj_broken = false;
      trj_s = trj_sdot = 0;
      trj_rx = real;
      trj_stop = trj_settle = -1;
      moving = false;
      command = {};
      ok.index = 0;
      ok.queued = 0;
      return true;
    }
    if (!trj_running || trj_end || trj_broken) {
      refuse(Refusal::Sequence);
      return false;
    }
    if (p.index != static_cast<int>(trj.size()) || p.index - seg >= kTrjBuffer) {
      trj_broken = true;  // 后面的点都不收了, 沿已经收到的停下 -> FAIL
      refuse(Refusal::Sequence);
      return false;
    }
    trj.push_back(kn);
    trj_rx = real;
    trj_stop = -1;
    if (p.flags & kTrjEnd) trj_end = true;
    ok.index = p.index;
    ok.queued = p.index - seg;
    return true;
  }

  void end_trj(bool done) {
    trj_running = false;
    command = velocity = {};
    send(done ? Reply::Kind::Done : Reply::Kind::Failed, Command::Trj);
  }

  /// TRJ: 沿收到的点 (Hermite) 走, 和 sorter_axis.c 的 TrjProcess 一样: 断流 (50 ms 没有新的点 / 缓存快放完了 / 序号接不上)
  /// 时把时间放慢, 用刚好够的减速度沿轨迹停在收到的最后一个点上; 停下 0.2 s 还没有新的点 FAIL; 跟不上 FAIL; 走完到位 DONE
  void drive_trj(double real_dt) {
    const double dt = std::min(real_dt, 0.01);
    const int last = static_cast<int>(trj.size()) - 1;
    const double t_last = last * kTrjDt;
    auto eval = [&](double s, double* p, double* v) {
      const int k = std::min(static_cast<int>(s / kTrjDt), std::max(last - 1, 0));
      const TrjKnot& a = trj[static_cast<std::size_t>(k)];
      const TrjKnot& b = trj[static_cast<std::size_t>(std::min(k + 1, last))];
      const double pa[4] = {a.p.x, a.p.y, a.p.z, a.r}, pb[4] = {b.p.x, b.p.y, b.p.z, b.r};
      const double va[4] = {a.v.x, a.v.y, a.v.z, 0}, vb[4] = {b.v.x, b.v.y, b.v.z, 0};
      for (int i = 0; i < 4; ++i) {
        if (last == 0) {
          p[i] = pa[i];
          v[i] = 0;
        } else {
          hermite(pa[i], va[i], pb[i], vb[i], kTrjDt, std::clamp(s - k * kTrjDt, 0.0, kTrjDt), p[i], v[i]);
        }
      }
      if (a.r < 0 || b.r < 0) p[3] = -1;
    };
    double ref[4], vref[4];
    if (trj_settle < 0) {
      eval(trj_s, ref, vref);
      // 恢复 (又收到点了) 时时间加快的快慢: 带来的额外加速度 (= 加快的快慢 × 轨迹速度) 不超过 TRJ_BRAKE_*
      double c_up = 1000;
      const double amax[3] = {800, 800, 110};
      for (int i = 0; i < 3; ++i) {
        if (std::fabs(vref[i]) * c_up > amax[i]) c_up = amax[i] / std::fabs(vref[i]);
      }
      const double left = t_last - trj_s;
      const bool starving = !trj_end && (trj_broken || real - trj_rx > kTrjHostTimeout || left < kTrjLow);
      if (starving) {
        const double h = left - 0.004;
        trj_sdot -= (h > 0.001 ? trj_sdot * trj_sdot / (2 * h) : 1000.0) * dt;
      } else {
        trj_sdot += c_up * dt;
      }
      trj_sdot = std::clamp(trj_sdot, 0.0, 1.0);
      double step = trj_sdot * dt;
      if (step >= left) {
        step = left;
        if (!trj_end) trj_sdot = 0;
      }
      trj_s += step;
      if (trj_end && trj_s >= t_last - 1e-9) {
        trj_s = t_last;
        trj_settle = real;  // 放完了: 在终点等到位
      } else {
        eval(trj_s, ref, vref);
        if (ref[3] >= 0) roll = ref[3];
        const Position err{ref[0] - pos.x, ref[1] - pos.y, ref[2] - pos.z};
        if (std::fabs(err.x) > kTrjFollowXy || std::fabs(err.y) > kTrjFollowXy || err.z > kTrjFollowZ ||
            err.z < -kTrjFollowZUp) {
          return end_trj(false);  // 跟不上 (被挡住了): 停在当前位置
        }
        command = {vref[0] * trj_sdot + kTrjKp * err.x, vref[1] * trj_sdot + kTrjKp * err.y,
                   vref[2] * trj_sdot + kTrjKp * err.z};
        if (trj_sdot > 0) trj_stop = -1;
        else if (trj_broken || (trj_stop >= 0 && real - trj_stop > kTrjStall)) end_trj(false);
        else if (trj_stop < 0) trj_stop = real;
        return;
      }
    }
    // 在终点等到位 (roll 也转完)
    const Position& goal = trj.back().p;
    if (trj.back().r >= 0) roll = trj.back().r;
    const Position err{goal.x - pos.x, goal.y - pos.y, goal.z - pos.z};
    command = {kTrjKp * err.x, kTrjKp * err.y, kTrjKp * err.z};
    const double exy = std::max(std::fabs(err.x), std::fabs(err.y)), ez = std::fabs(err.z);
    const bool roll_done = roll_end < 0;
    if (exy <= kTrjTolXy && ez <= kTrjTolZ && roll_done) {
      pos = goal;
      return end_trj(true);
    }
    if (real - trj_settle > kTrjSettleMax && roll_done) end_trj(std::max(exy, ez) <= kTrjLooseTol);
  }

  /// MOVE: 这一步往目标走的速度 (直线, 最大速度 / 按减速度停得住 / 近了成比例), 到了 DONE, 动不了 FAIL
  void drive_move() {
    const Position e{move_goal.x - pos.x, move_goal.y - pos.y, move_goal.z - pos.z};
    const double d = std::sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
    if (d < 0.05) {
      pos = move_goal;
      command = velocity = {};
      moving = false;
      return send(Reply::Kind::Done, Command::Move);
    }
    if (d < move_best - 0.05) {
      move_best = d;
      move_progress_at = real;
    } else if (real - move_progress_at > 0.3) {  // 跟不上轨迹 (被挡住 / 顶到底): 停在当前位置
      command = velocity = {};
      moving = false;
      return send(Reply::Kind::Failed, Command::Move);
    }
    // 沿直线的速度上限: 每轴不超过各自的限幅
    double vmax = 1e9, amax = 1e9;
    const double lim_v[3] = {cfg.xy_speed, cfg.xy_speed, cfg.z_speed};
    const double lim_a[3] = {cfg.move_xy_accel, cfg.move_xy_accel, cfg.move_z_accel};
    const double u[3] = {e.x / d, e.y / d, e.z / d};
    for (int i = 0; i < 3; ++i) {
      if (std::fabs(u[i]) > 1e-9) {
        vmax = std::min(vmax, lim_v[i] / std::fabs(u[i]));
        amax = std::min(amax, lim_a[i] / std::fabs(u[i]));
      }
    }
    const double belt = std::max(std::fabs(u[0] + u[1]), std::fabs(u[0] - u[1]));
    if (belt > 1e-9) vmax = std::min(vmax, cfg.belt_speed / belt);
    const double v = std::min({vmax * move_speed, std::sqrt(2 * amax * d), 15.0 * d + 0.5});
    command = {u[0] * v, u[1] * v, u[2] * v};
  }

  void enter_error(int f) {
    stop_motors();
    state = GantryState::Error;
    fault = f;
    event(state, f);
  }

  void start_calibration() {
    stop_motors();
    state = GantryState::Calibrating;
    fault = 0;
    phase_end = now + cfg.calib_s;
    event(state);
  }

  /// 物理过程往前推 dt 秒 (真实时间)
  void step(double real_dt) {
    const double dt = real_dt * cfg.time_scale;
    now += dt;
    if (state == GantryState::Waiting && now >= phase_end) start_calibration();
    if (state == GantryState::Calibrating && now >= phase_end) {
      pos = {0, 0, 0};  // 推到头再回退, 回退后的位置就是零点
      box_angle = box_goal = 0;
      box_slot = 0;
      state = GantryState::Ready;
      event(state);
    }

    if (jogging) {  // ZUP: 慢慢往上 (Z 变小), 推不动 / 顶到头 FAIL
      const double step = std::min(jog_left, kZupMmS * real_dt);
      if (jammed || pos.z <= 0) {
        if (real - jog_since > kZupGrace) {
          jogging = false;
          send(Reply::Kind::Failed, Command::Zup);
        }
      } else {
        pos.z = std::max(0.0, pos.z - step);
        jog_left -= step;
        if (jog_left <= 1e-9) {
          jogging = false;
          send(Reply::Kind::Done, Command::Zup);
        }
      }
    }

    if (state == GantryState::Ready) {
      if (moving) drive_move();
      else if (trj_running) drive_trj(real_dt);
      else if (real - last_vel > cfg.watchdog_s) command = {};  // 看门狗 (只管 VEL): 上位机不发了, 停下锁住
      // 电机的速度环跟上 command 要一点时间; 卡住时动不了
      const Velocity want = jammed ? Velocity{} : command;
      velocity.x = approach(velocity.x, want.x, cfg.xy_accel * real_dt);
      velocity.y = approach(velocity.y, want.y, cfg.xy_accel * real_dt);
      velocity.z = approach(velocity.z, want.z, cfg.z_accel * real_dt);
      const Position before = pos;
      pos.x = std::clamp(pos.x + velocity.x * real_dt, 0.0, cfg.travel.x);
      pos.y = std::clamp(pos.y + velocity.y * real_dt, 0.0, cfg.travel.y);
      pos.z = std::clamp(pos.z + velocity.z * real_dt, 0.0, std::min(cfg.travel.z, cfg.table_z + kStallMm));
      if (real_dt > 0) {  // 实测速度: 顶到行程尽头或托盘底面时是 0
        velocity = {(pos.x - before.x) / real_dt, (pos.y - before.y) / real_dt, (pos.z - before.z) / real_dt};
      }
    }
    for (auto& o : objects) {
      if (o.held) {
        o.x = pos.x + o.held_dx;
        o.y = pos.y + o.held_dy;
      }
    }


    if (roll_end >= 0 && now >= roll_end) {
      roll_end = -1;
      send(Reply::Kind::Done, Command::Roll);
    }

    if (gripper_end >= 0 && now >= gripper_end) {
      gripper_end = -1;
      if (gripper_command == Command::Grab) close_on_object();
      else drop_object();
      send(Reply::Kind::Done, gripper_command);
    }

    if (box_busy) {
      double diff = std::remainder(box_goal - box_angle, 360.0);
      box_angle = std::fmod(box_angle + std::clamp(diff, -cfg.box_deg_s * dt, cfg.box_deg_s * dt) + 360.0, 360.0);
      diff = std::remainder(box_goal - box_angle, 360.0);
      if (std::fabs(diff) <= kBoxTolDeg) {
        box_busy = false;
        send(Reply::Kind::Done, Command::Box);
      } else if (now - box_since > cfg.box_timeout_s) {
        box_busy = false;
        send(Reply::Kind::Failed, Command::Box);
      }
    }
  }

  /// 夹爪闭合: 夹爪中心离积木够近, 并且下到了积木高度范围里 (至少盖住顶上 1/4) 才夹得住
  void close_on_object() {
    for (const auto& o : objects) {
      if (o.held) return;
    }
    for (auto& o : objects) {
      if (o.box) continue;
      const double top = cfg.table_z - o.height;
      if (std::hypot(pos.x - o.x, pos.y - o.y) <= cfg.grip_tolerance && pos.z >= top + 0.25 * o.height &&
          pos.z <= cfg.table_z + kStallMm) {
        o.held = true;
        o.held_dx = o.x - pos.x;
        o.held_dy = o.y - pos.y;
        return;
      }
    }
  }

  /// 夹爪张开: 在投放口上方就掉进储物盒当前对着的格子, 否则掉在托盘上
  void drop_object() {
    const bool over_box = std::hypot(pos.x - cfg.drop.x, pos.y - cfg.drop.y) <= cfg.drop_radius;
    const int slot = static_cast<int>(std::lround(box_angle / (360.0 / cfg.box_slots))) % cfg.box_slots + 1;
    for (auto& o : objects) {
      if (!o.held) continue;
      o.held = false;
      if (over_box) o.box = slot;
    }
  }
};

SimGantry::SimGantry(std::unique_ptr<ITransport> endpoint, SimConfig config)
    : impl_(std::make_unique<Impl>(std::move(endpoint), config)) {}

SimGantry::~SimGantry() = default;

int SimGantry::add_object(double x, double y, double height, std::string label, double size) {
  std::lock_guard lock(impl_->mutex);
  SimObject o;
  o.id = impl_->next_id++;
  o.label = std::move(label);
  o.x = x;
  o.y = y;
  o.height = height;
  o.size = size;
  impl_->objects.push_back(o);
  return o.id;
}

std::vector<SimObject> SimGantry::objects() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->objects;
}

const SimConfig& SimGantry::config() const { return impl_->cfg; }

Position SimGantry::position() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->pos;
}

std::vector<std::string> SimGantry::received() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->lines;
}

void SimGantry::inject_fault(int fault) {
  std::lock_guard lock(impl_->mutex);
  impl_->enter_error(fault);
}

void SimGantry::jam(bool jammed) {
  std::lock_guard lock(impl_->mutex);
  impl_->jammed = jammed;
}

void SimGantry::freeze(bool frozen) {
  std::lock_guard lock(impl_->mutex);
  impl_->frozen = frozen;
}

SimSetup make_sim_gantry(SimConfig config) {
  auto [host, device] = make_loopback_pair();
  SimSetup s;
  s.sim = std::make_unique<SimGantry>(std::move(device), config);
  s.link = std::move(host);
  return s;
}

}  // namespace vision::control
