// 上位机这一侧: 发指令等应答, 后台线程收下位机发来的每一行, 按机构记下每个动作做完没有;
// 三轴移动: 新固件发 MOVE 由下位机闭环 (等 DONE / FAIL MOVE); 老固件由另一个后台线程闭环: 读 STAT 的坐标 -> 算速度 -> 发 VEL;
// 轨迹流 (TRJ) 由调用方按时间发点, 这里转发、记住序号、等 DONE / FAIL TRJ
#include "vision/control/gantry.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <thread>

namespace vision::control {
namespace {

using Clock = std::chrono::steady_clock;

/// 互相独立的机构。标定也当成一个: 它的 "做完" 是 EVT READY
enum Part { kAxes, kGripper, kBox, kRoll, kCalib, kParts };

int part_of(Command c) {
  switch (c) {
    // VEL 不算: 一次移动由很多条 VEL 组成, 归控制线程管 (上位机闭环时 kAxes 的动作编号是 start_move 自己分配的)。
    // 一条轨迹由很多个 TRJ 点组成, 第 0 个点开始一个动作, 后面的点属于同一个动作
    case Command::Move:
    case Command::Trj:
    case Command::Zup: return kAxes;
    case Command::Grab:
    case Command::Place: return kGripper;
    case Command::Roll: return kRoll;
    case Command::Box: return kBox;
    case Command::Calib: return kCalib;
    default: return -1;
  }
}

/// 这条被接受的指令会让三轴换一个 "主人" (axes_epoch 加一)
bool takes_axes(const Reply& r) {
  switch (r.command) {
    case Command::Vel:
    case Command::Move:
    case Command::Zup:
    case Command::Calib:
    case Command::Stop: return true;
    case Command::Trj: return r.index == 0;
    default: return false;
  }
}

constexpr int kReadTimeoutMs = 50;     ///< 收数据的线程每次最多等这么久 (然后看一眼要不要退出)
constexpr int kReconnectMs = 200;      ///< 串口断开后多久试一次重新打开
constexpr int kClearLineMs = 20;       ///< 发清行的空行以后等多久 (下位机对半行垃圾回的 ERR 在这期间到, 丢掉)
constexpr std::size_t kMaxLine = 256;  ///< 比这长的行肯定不是下位机发的, 丢掉
constexpr std::size_t kMaxResults = 64;
constexpr double kStillMmS = 1.0;   ///< 实测速度三个轴都小于它, 算停稳了
constexpr double kProgressMm = 0.2;  ///< 判断卡住: 离目标近了这么多才算往前走了
constexpr int kOnboardPollMs = 100;  ///< 下位机在走 MOVE 时多久查一次 STAT (发现死机、断线、丢了的 DONE)
constexpr double kOnboardDoneMm = 0.3;  ///< DONE MOVE 丢了时: 停下来离目标这么近算到了

std::string text(const Position& p) {
  char buf[96];
  std::snprintf(buf, sizeof buf, "(%.2f, %.2f, %.2f)", p.x, p.y, p.z);
  return buf;
}

std::chrono::milliseconds ms(double seconds) { return std::chrono::milliseconds(std::llround(seconds * 1000)); }

double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

bool zero(const Velocity& v) { return v.x == 0 && v.y == 0 && v.z == 0; }

bool still(const Velocity& v) {
  return std::fabs(v.x) < kStillMmS && std::fabs(v.y) < kStillMmS && std::fabs(v.z) < kStillMmS;
}

/// 限幅: XY 合速度 (保持方向), Z, CoreXY 两条皮带 (vx + vy, vx - vy) 各自的上限 (等比缩小, 方向不变)
Velocity limit(Velocity v, const MotionTuning& m) {
  const double xy = std::hypot(v.x, v.y);
  if (xy > m.xy_speed) {
    v.x *= m.xy_speed / xy;
    v.y *= m.xy_speed / xy;
  }
  v.z = std::clamp(v.z, -m.z_speed, m.z_speed);
  const double belt = std::max(std::fabs(v.x + v.y), std::fabs(v.x - v.y));
  if (belt > m.belt_speed) {
    v.x *= m.belt_speed / belt;
    v.y *= m.belt_speed / belt;
  }
  return v;
}

/// 速度从 from 变到 to, 这一步最多变 accel × dt (XY 按向量, Z 单独)
Velocity ramp(const Velocity& from, const Velocity& to, const MotionTuning& m, double dt) {
  Velocity v = to;
  const double dx = to.x - from.x, dy = to.y - from.y, d = std::hypot(dx, dy), max_xy = m.xy_accel * dt;
  if (d > max_xy) {
    v.x = from.x + dx * max_xy / d;
    v.y = from.y + dy * max_xy / d;
  }
  v.z = from.z + std::clamp(to.z - from.z, -m.z_accel * dt, m.z_accel * dt);
  return v;
}

/// 一维: 剩下 e (>= 0) 时该走多快。远处最大速度; 近了和距离成比例, 也不超过按减速度还停得住的速度;
/// 还没到 (e > 到位判据的一半) 时不低于 min_speed, 免得太慢推不动
double approach_speed(double e, double vmax, double gain, double accel, double tolerance, double min_speed) {
  double v = std::min({vmax, gain * e, std::sqrt(2 * accel * e)});
  if (e > tolerance / 2) v = std::max(v, std::min(min_speed, vmax));
  return v;
}

/// 朝目标走的速度 (err = 目标 - 当前位置)。XY 沿直线, Z 单独
Velocity toward(const Position& err, const MotionTuning& m) {
  Velocity v;
  const double exy = std::hypot(err.x, err.y);
  if (exy > 1e-9) {
    const double s = approach_speed(exy, m.xy_speed, m.xy_gain, m.xy_accel, m.tolerance, m.min_speed);
    v.x = s * err.x / exy;
    v.y = s * err.y / exy;
  }
  v.z = std::copysign(approach_speed(std::fabs(err.z), m.z_speed, m.z_gain, m.z_accel, m.tolerance, m.min_speed),
                      err.z);
  return v;
}

}  // namespace

const char* to_string(GantryError::Reason reason) {
  using R = GantryError::Reason;
  switch (reason) {
    case R::NoReply: return "没有应答";
    case R::Disconnected: return "串口断开";
    case R::NotReady: return "下位机没就绪";
    case R::BadArgument: return "参数不对";
    case R::Unsupported: return "下位机不支持";
    case R::Stuck: return "卡住了";
    case R::Fault: return "下位机故障";
    case R::Stopped: return "急停";
    case R::Superseded: return "被新指令取代";
    case R::Recalibrating: return "下位机重新标定";
    case R::Timeout: return "超时";
    case R::Halted: return "被叫停";
    case R::Sequence: return "轨迹流断了";
  }
  return "?";
}

struct Gantry::Impl {
  std::unique_ptr<ITransport> link;
  GantryOptions options;

  /// 一次只发一条指令, 等到它的应答再发下一条 (串口本身可以一边收一边发)。
  /// 控制线程每个周期 (STAT + VEL) 一直拿着它, 所以别的线程的指令不会插在它读位置和发速度中间
  std::mutex request;

  // ---- 以下由 mutex 保护 ----
  mutable std::mutex mutex;
  std::condition_variable changed;
  Command awaiting = Command::None;  ///< 正在等这条指令的应答
  std::optional<Reply> reply;
  std::uint64_t reply_id = 0;        ///< 被接受的动作的编号
  std::uint64_t running[kParts] = {};  ///< 每个机构正在做的动作 (0 = 没有)
  Command running_command[kParts] = {};
  std::uint64_t next_id = 0;
  /// 结束了的动作 -> 结果 (空 = 成功)。Pending::wait 取走
  std::map<std::uint64_t, std::optional<GantryError>> results;
  GantryState state = GantryState::Waiting;  ///< 最近知道的下位机状态 (来自 STAT 和 EVT)
  int fault = 0;
  GantryStatus last;                  ///< 最近一次 STAT 的结果 (状态、故障码随 EVT 更新), 见 Gantry::last_status
  Clock::time_point last_at{};        ///< 什么时候收到的 (没收到过 = 0)
  std::string link_error;  ///< 非空 = 串口断开了
  /// 刚打开或者重连: 下位机那边可能还有半行没收完的东西 (上一个程序写了一半、插拔时的杂波),
  /// 接着发的指令会拼到它后面变成不认识的指令。发第一条指令之前先单独发一个空行 (下位机忽略空行) 把它清掉
  bool fresh = true;
  LinkStats stats;
  std::uint64_t axes_epoch = 0;  ///< 见 Gantry::axes_epoch

  // 三轴 (控制线程)
  /// Move: 上位机闭环 (发 VEL); Onboard: 下位机在走 MOVE, 控制线程不插手; Velocity: set_velocity
  enum class Mode : std::uint8_t { Idle, Move, Onboard, Velocity };
  Mode mode = Mode::Idle;
  Position goal;                      ///< Move: 目标
  double goal_speed = 1;              ///< Move: 速度比例
  Clock::time_point move_start;       ///< Move: 什么时候开始的 (超时)
  Clock::time_point progress_at;      ///< Move: 最近一次离目标更近是什么时候 (卡住)
  double best_error = 0;              ///< Move: 离目标最近到过多远
  bool settling = false;              ///< Move: 到了, 发过 VEL 0 0 0, 等它停稳
  Clock::time_point settle_start;
  Velocity jog;                       ///< Velocity: 要的速度
  Clock::time_point jog_until;        ///< Velocity: 过了这个时间还没更新就停
  std::optional<GantryError> ending;  ///< Move: 卡住 / 超时, 发完 VEL 0 0 0 以后用它结束这次移动
  Velocity commanded;                 ///< 最近发出去的速度 (不是 0 = 下位机可能还在动)
  Clock::time_point commanded_at;
  int trj_next = 0;                   ///< 轨迹流: 下一个点的序号
  bool trj_end_sent = false;          ///< 轨迹流: 最后一个点 (kTrjEnd) 已经发了, goal 是它的位置
  bool controlling = true;
  std::condition_variable kick;       ///< 叫醒控制线程

  std::atomic<bool> alive{true};
  std::thread receiver;
  std::thread controller;

  Impl(std::unique_ptr<ITransport> l, GantryOptions o) : link(std::move(l)), options(std::move(o)) {
    if (!link) throw std::invalid_argument("Gantry: link 不能为空");
    if (options.motion.period_ms < 5 || options.motion.period_ms > 200) {
      throw std::invalid_argument("Gantry: motion.period_ms 要在 5 ~ 200 之间 (下位机的看门狗是 500 ms)");
    }
    const Position& k = options.scale;
    if (!(k.x > 0.5 && k.x < 2 && k.y > 0.5 && k.y < 2 && k.z > 0.5 && k.z < 2)) {
      throw std::invalid_argument("Gantry: scale 每个轴要在 0.5 ~ 2 之间");
    }
    try {
      link->discard_input();  // 下位机之前发的 (程序没开时积压的) 不要
    } catch (const std::exception&) {
      // 串口暂时打不开: 收数据的线程会一直重试, 发指令时报错
    }
    receiver = std::thread([this] { receive(); });
    controller = std::thread([this] { control(); });
  }

  ~Impl() {
    bool moving = false;
    {
      std::lock_guard lock(mutex);
      controlling = false;
      moving = !zero(commanded) || mode == Mode::Onboard;
    }
    kick.notify_all();
    controller.join();
    if (moving) {  // 退出前让三轴停下 (VEL 会打断 MOVE; 速度模式下位机的看门狗 500 ms 后也会停, 但不靠它)
      try {
        send({Command::Vel});
      } catch (const std::exception&) {
      }
    }
    alive = false;
    receiver.join();
  }

  // ---------------- 收 ----------------

  void receive() {
    std::string line;
    bool skipping = false;  // 正在丢一行太长的
    std::uint8_t buf[256];
    while (alive) {
      std::size_t n = 0;
      try {
        n = link->read(buf, sizeof buf, kReadTimeoutMs);
      } catch (const std::exception& e) {
        lost(e.what());
        line.clear();
        std::this_thread::sleep_for(std::chrono::milliseconds(kReconnectMs));
        continue;
      }
      reconnected();
      for (std::size_t i = 0; i < n; ++i) {
        const char c = static_cast<char>(buf[i]);
        if (c == '\n') {
          if (!skipping && !line.empty()) handle(line);
          line.clear();
          skipping = false;
        } else if (c != '\r' && c != '\0') {
          if (line.size() < kMaxLine) line += c;
          else skipping = true;
        }
      }
    }
  }

  /// 下位机发来的一行
  void handle(const std::string& line) {
    if (options.trace) options.trace(false, line);
    auto r = parse_reply(line);
    if (r) from_firmware(*r);
    std::lock_guard lock(mutex);
    ++stats.received;
    if (!r) {
      ++stats.unknown;
      return;
    }
    const int part = part_of(r->command);
    switch (r->kind) {
      case Reply::Kind::Accepted: {
        if (takes_axes(*r)) ++axes_epoch;
        // 舵机不出力 (GRAB/PLACE/ROLL -1): 没有 DONE, 正在做的也不会再回 DONE
        const bool off = (r->command == Command::Grab || r->command == Command::Place || r->command == Command::Roll) &&
                         r->value < 0;
        // 同一条轨迹后面的点: 还是同一个动作
        const bool same = r->command == Command::Trj && r->index > 0 && running_command[kAxes] == Command::Trj;
        if (part >= 0 && !same) {
          finish(part, GantryError(GantryError::Reason::Superseded,
                                   off ? "舵机不出力了, 这条作废" : "同一个机构又收到了新的指令, 这条作废"));
          if (!off) {
            running[part] = ++next_id;
            running_command[part] = r->command;
          }
        }
        if (awaiting == r->command) answer(*r, part >= 0 ? running[part] : 0);
        break;
      }
      case Reply::Kind::Refused:
        if (awaiting != Command::None) answer(*r, 0);
        break;
      case Reply::Kind::Status:
        state = r->status.state;
        fault = r->status.fault;
        last = r->status;
        last_at = Clock::now();
        if (awaiting == Command::Stat) answer(*r, 0);
        break;
      case Reply::Kind::Done:
      case Reply::Kind::Failed:
        // 只认正在做的那条 (GRAB 做到一半又发了 PLACE 的话, 迟到的 DONE GRAB 不算)
        if (part >= 0 && running[part] && running_command[part] == r->command) {
          if (r->kind == Reply::Kind::Done) {
            finish(part, std::nullopt);
          } else if (r->command == Command::Trj) {
            finish(part, GantryError(GantryError::Reason::Stuck,
                                     "跟不上轨迹 / 到不了 (被挡住了? 往下顶到东西了?) 或者上位机发点断了, "
                                     "下位机已经沿轨迹停下"));
          } else if (r->command == Command::Zup) {
            finish(part, GantryError(GantryError::Reason::Stuck, "Z 推不动 (顶到头了? 电流太小?), 已经锁住"));
          } else if (part == kAxes) {
            finish(part, GantryError(GantryError::Reason::Stuck,
                                     "跟不上轨迹 / 到不了 (被挡住了? 往下顶到东西了?), 下位机已经停在当前位置"));
          } else {
            finish(part, GantryError(GantryError::Reason::Stuck, "超时还没到位 (被卡住了?), 下位机已经停下"));
          }
          if (part == kAxes && mode == Mode::Onboard) mode = Mode::Idle;
        }
        break;
      case Reply::Kind::Event:
        state = r->status.state;
        fault = r->status.fault;
        last.state = state;
        last.fault = fault;
        ++axes_epoch;
        if (state != GantryState::Ready) idle_axes();  // 标定 / 故障: 三轴归下位机管 (或者已经断电)
        if (state == GantryState::Calibrating) {
          for (int p = 0; p < kParts; ++p) {
            if (p != kCalib) finish(p, GantryError(GantryError::Reason::Recalibrating, "下位机开始重新标定"));
          }
        } else if (state == GantryState::Ready) {
          finish(kCalib, std::nullopt);
        } else if (state == GantryState::Error) {
          const bool stopped = fault == kFaultStopped;
          for (int p = 0; p < kParts; ++p) {
            finish(p, GantryError(stopped ? GantryError::Reason::Stopped : GantryError::Reason::Fault,
                                  "下位机进入故障状态: " + describe_fault(fault), fault));
          }
        }
        break;
    }
    changed.notify_all();
  }

  void answer(const Reply& r, std::uint64_t id) {
    reply = r;
    reply_id = id;
  }

  /// 控制线程不再管三轴 (调用时持有 mutex)。正在做的移动要先 finish
  void idle_axes() {
    mode = Mode::Idle;
    settling = false;
    ending.reset();
    commanded = {};
  }

  /// 移动结束 (调用时持有 mutex): result 空 = 到位了
  void end_move(std::optional<GantryError> result) {
    finish(kAxes, std::move(result));
    mode = Mode::Idle;
    settling = false;
    ending.reset();
    changed.notify_all();
  }

  /// 机构 part 正在做的动作结束了 (调用时持有 mutex)
  void finish(int part, std::optional<GantryError> result) {
    if (!running[part]) return;
    results.insert_or_assign(running[part], std::move(result));
    running[part] = 0;
    if (results.size() > kMaxResults) results.erase(results.begin());  // 没人等的, 最老的先扔
  }

  void lost(const std::string& why) {
    std::lock_guard lock(mutex);
    if (!link_error.empty()) return;
    link_error = why;
    fresh = true;
    ++stats.disconnects;
    ++axes_epoch;
    for (int p = 0; p < kParts; ++p) {
      finish(p, GantryError(GantryError::Reason::Disconnected, "串口断开 (" + why + ")"));
    }
    idle_axes();  // 下位机收不到 VEL, 500 ms 后自己停下锁住
    changed.notify_all();
  }

  void reconnected() {
    std::lock_guard lock(mutex);
    link_error.clear();
  }

  // ---------------- 发 ----------------

  struct Answer {
    Reply reply;
    std::uint64_t id = 0;  ///< 被接受的动作的编号
  };

  /// 发一条指令, 等它的应答 (OK / STAT)。ERR 和没应答都抛 GantryError
  Answer send(const Request& req) {
    std::lock_guard one(request);
    return transact(req);
  }

  /// 下位机报的坐标、速度 -> 实际毫米 (options.scale)
  void from_firmware(Reply& r) const {
    const Position& k = options.scale;
    for (Velocity* v : {&r.status.velocity, &r.velocity}) {
      v->x *= k.x;
      v->y *= k.y;
      v->z *= k.z;
    }
    for (Position* p : {&r.status.position, &r.target}) *p = {p->x * k.x, p->y * k.y, p->z * k.z};
    if (r.command == Command::Zup) r.value *= k.z;
  }

  /// 实际毫米的速度 -> 下位机的
  Request to_firmware(Request req) const {
    const Position& k = options.scale;
    req.velocity = {req.velocity.x / k.x, req.velocity.y / k.y, req.velocity.z / k.z};
    req.target = {req.target.x / k.x, req.target.y / k.y, req.target.z / k.z};
    TrajectoryPoint& p = req.point;
    p.position = {p.position.x / k.x, p.position.y / k.y, p.position.z / k.z};
    p.velocity = {p.velocity.x / k.x, p.velocity.y / k.y, p.velocity.z / k.z};
    if (req.command == Command::Zup) req.value /= k.z;
    return req;
  }

  /// 同 send, 调用时已经拿着 request
  Answer transact(const Request& req) {
    const std::string line = format(to_firmware(req));
    bool clear_line = false;
    {
      std::lock_guard lock(mutex);
      std::swap(clear_line, fresh);
    }
    if (clear_line) {
      try {
        const std::uint8_t newline = '\n';
        link->write(&newline, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(kClearLineMs));  // 这期间的 ERR 没人等, 会被丢掉
      } catch (const std::exception&) {
        // 发不出去的话下面发指令时一样会报错
      }
    }
    {
      std::lock_guard lock(mutex);
      awaiting = req.command;
      reply.reset();
    }
    if (options.trace) options.trace(true, line);
    try {
      const std::string bytes = line + "\n";
      link->write(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
    } catch (const std::exception& e) {
      std::lock_guard lock(mutex);
      awaiting = Command::None;
      throw GantryError(GantryError::Reason::Disconnected, "发不出去 " + line + ": " + e.what());
    }

    std::unique_lock lock(mutex);
    ++stats.sent;
    const bool got = changed.wait_for(lock, std::chrono::milliseconds(options.reply_timeout_ms),
                                      [&] { return reply.has_value(); });
    awaiting = Command::None;
    if (!got) {
      ++stats.no_reply;
      throw GantryError(GantryError::Reason::NoReply,
                        "下位机没有回 " + line + " (" + link->describe() +
                            (link_error.empty() ? "" : ", " + link_error) + ")");
    }
    const Answer a{*reply, reply_id};
    reply.reset();
    if (a.reply.kind == Reply::Kind::Refused) throw refused(a.reply.refusal, line);
    return a;
  }

  /// ERR 的说明 (调用时持有 mutex)
  GantryError refused(Refusal why, const std::string& line) const {
    std::string what = "下位机没执行 " + line + ": " + to_string(why);
    switch (why) {
      case Refusal::NotReady:
        if (state == GantryState::Error) what += " (故障: " + describe_fault(fault) + ", 要重新标定)";
        if (state == GantryState::Waiting || state == GantryState::Calibrating) {
          what += std::string(" (") + to_string(state) + ")";
        }
        return GantryError(GantryError::Reason::NotReady, what, fault);
      case Refusal::BadArgument: return GantryError(GantryError::Reason::BadArgument, what);
      case Refusal::Sequence: return GantryError(GantryError::Reason::Sequence, what);
      default: return GantryError(GantryError::Reason::Unsupported, what + " (下位机固件和上位机不是一个版本?)");
    }
  }

  void stop() {
    send({Command::Stop});
    std::lock_guard lock(mutex);
    idle_axes();  // 下位机断电了; 正在做的移动等 EVT ERROR 6 来了失败
  }

  // ---------------- 三轴的位置闭环 (控制线程) ----------------

  void control() {
    std::unique_lock lock(mutex);
    while (controlling) {
      if (mode == Mode::Idle && zero(commanded)) {  // 没事做: 等 start_move / set_velocity
        kick.wait(lock);
        continue;
      }
      const auto t0 = Clock::now();
      lock.unlock();
      step();
      lock.lock();
      const int period = mode == Mode::Onboard ? kOnboardPollMs : options.motion.period_ms;
      kick.wait_until(lock, t0 + std::chrono::milliseconds(period), [&] { return !controlling; });
    }
  }

  /// 一个周期: 读位置 (STAT), 算速度, 发 VEL
  void step() {
    std::lock_guard one(request);
    GantryStatus s;
    try {
      s = transact({Command::Stat}).reply.status;
    } catch (const GantryError& e) {
      std::lock_guard lock(mutex);
      end_move(GantryError(e.reason(), std::string("读位置: ") + e.what(), e.fault()));
      idle_axes();  // 联系不上: 下位机收不到 VEL, 500 ms 后自己停下
      return;
    }
    const auto now = Clock::now();
    Velocity cmd;
    {
      std::lock_guard lock(mutex);
      if (s.state != GantryState::Ready) {  // 一般 EVT 已经处理过了; 万一 EVT 丢了, 在这里收尾
        const bool stopped = s.state == GantryState::Error && s.fault == kFaultStopped;
        end_move(GantryError(s.state != GantryState::Error ? GantryError::Reason::NotReady
                             : stopped                     ? GantryError::Reason::Stopped
                                                           : GantryError::Reason::Fault,
                             std::string("下位机") + to_string(s.state) +
                                 (s.fault ? ": " + describe_fault(s.fault) : std::string()),
                             s.fault));
        idle_axes();
        return;
      }
      if (mode == Mode::Onboard) {  // 下位机在走 MOVE / TRJ: 只看一眼, 不发 VEL (会打断它)
        const Command c = running_command[kAxes];
        if (!(s.busy & kBusyAxes) && running[kAxes] && (c == Command::Move || c == Command::Trj)) {
          // 下位机已经不在走了, 却没收到 DONE / FAIL (丢了一行?): 按停下的位置判断。轨迹还没发到最后一个点就停了 = 失败
          const Position& p = s.position;
          const bool there = std::fabs(p.x - goal.x) <= kOnboardDoneMm && std::fabs(p.y - goal.y) <= kOnboardDoneMm &&
                             std::fabs(p.z - goal.z) <= kOnboardDoneMm && (c == Command::Move || trj_end_sent);
          if (there) end_move(std::nullopt);
          else end_move(GantryError(GantryError::Reason::Stuck, "下位机停在了 " + text(p) + ", 没走完"));
        }
        if (!running[kAxes]) mode = Mode::Idle;
        return;
      }
      cmd = decide(s, now);
      if (mode == Mode::Idle && zero(cmd) && zero(commanded)) return;  // 已经停着, 不用再发
    }
    try {
      transact({Command::Vel, cmd});
      std::lock_guard lock(mutex);
      commanded = cmd;
      commanded_at = now;
      if (ending && mode == Mode::Move) end_move(std::move(*ending));  // VEL 0 0 0 发出去了, 再告诉等的人
    } catch (const GantryError& e) {
      std::lock_guard lock(mutex);
      end_move(GantryError(e.reason(), std::string("发速度: ") + e.what(), e.fault()));
      idle_axes();
    }
  }

  /// 这个周期发什么速度 (调用时持有 mutex)。移动到位 / 卡住 / 超时在这里结束
  Velocity decide(const GantryStatus& s, Clock::time_point now) {
    MotionTuning m = options.motion;
    if (mode == Mode::Move) {
      m.xy_speed *= goal_speed;
      m.z_speed *= goal_speed;
      m.belt_speed *= goal_speed;
    }
    const double period = m.period_ms / 1000.0;
    const double dt = zero(commanded) ? period : std::clamp(seconds(now - commanded_at), period, 3 * period);
    if (mode == Mode::Velocity) {
      if (now > jog_until) {
        mode = Mode::Idle;
        return {};
      }
      Velocity v = limit(jog, m);
      // 行程边上不再往外走
      const Position& p = s.position;
      const Position& t = options.travel;
      if ((p.x <= 0 && v.x < 0) || (p.x >= t.x && v.x > 0)) v.x = 0;
      if ((p.y <= 0 && v.y < 0) || (p.y >= t.y && v.y > 0)) v.y = 0;
      if ((p.z <= 0 && v.z < 0) || (p.z >= t.z && v.z > 0)) v.z = 0;
      return ramp(commanded, v, m, dt);
    }
    if (mode != Mode::Move) return {};
    if (ending) return {};  // 卡住 / 超时: 这个周期发 VEL 0 0 0, 发完结束

    const Position& p = s.position;
    const Position err{goal.x - p.x, goal.y - p.y, goal.z - p.z};
    auto within = [&](double tol) { return std::fabs(err.x) <= tol && std::fabs(err.y) <= tol && std::fabs(err.z) <= tol; };
    // 走到误差不到一半才停 (停的时候还会滑一点), 停稳以后不超过 tolerance 就算到了
    const bool there = within(m.tolerance);
    const bool close = within(m.tolerance / 2);
    if (seconds(now - move_start) > options.move_timeout_s) {
      char buf[128];
      std::snprintf(buf, sizeof buf, "%.0f 秒还没到 (停在 %s), 已经停下", options.move_timeout_s, text(p).c_str());
      ending = GantryError(GantryError::Reason::Timeout, buf);
      return {};
    }
    if (settling) {
      if (!still(s.velocity) && seconds(now - settle_start) < m.settle_s) return {};
      if (there) {
        end_move(std::nullopt);
        return {};
      }
      settling = false;  // 停下来以后又差了 (冲过头了? 被碰了?): 接着走
      best_error = std::numeric_limits<double>::infinity();
      progress_at = now;
    }
    if (close) {
      settling = true;
      settle_start = now;
      return {};
    }
    const double e = std::sqrt(err.x * err.x + err.y * err.y + err.z * err.z);
    if (e < best_error - kProgressMm) {
      best_error = e;
      progress_at = now;
    } else if (seconds(now - progress_at) > m.stall_s) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "%.1f 秒没往前走 (被挡住了? 往下顶到东西了?), 已经停下, 停在 %s", m.stall_s,
                    text(p).c_str());
      ending = GantryError(GantryError::Reason::Stuck, buf);
      return {};
    }
    return ramp(commanded, limit(toward(err, m), m), m, dt);
  }

  /// 等动作 id 结束
  void wait(int part, std::uint64_t id, double timeout_s, const std::string& what) {
    std::unique_lock lock(mutex);
    const auto deadline = Clock::now() + ms(timeout_s);
    while (true) {
      if (const auto it = results.find(id); it != results.end()) {
        const std::optional<GantryError> result = std::move(it->second);
        results.erase(it);
        if (!result) return;
        throw GantryError(result->reason(), what + ": " + result->what(), result->fault());
      }
      if (running[part] != id) {
        throw GantryError(GantryError::Reason::Superseded, what + ": 结果已经被取走了 (同一个动作 wait 了两次?)");
      }
      if (changed.wait_until(lock, deadline) == std::cv_status::timeout && running[part] == id) {
        lock.unlock();
        try {
          stop();  // 下位机没报告结果: 不知道它在干什么, 先停下来最安全
        } catch (const GantryError&) {
          // 急停也发不出去: 报原来的超时
        }
        char buf[64];
        std::snprintf(buf, sizeof buf, " 超时 (等了 %.1f 秒), 已发急停", timeout_s);
        throw GantryError(GantryError::Reason::Timeout, what + buf);
      }
    }
  }

  Gantry::Pending start(const Request& req, double timeout_s, std::string what) {
    const Answer a = send(req);
    return Gantry::Pending(this, part_of(req.command), a.id, timeout_s, std::move(what));
  }
};

void Gantry::Pending::wait() { impl_->wait(part_, id_, timeout_s_, what_); }

Gantry::Gantry(std::unique_ptr<ITransport> link, GantryOptions options)
    : impl_(std::make_unique<Impl>(std::move(link), std::move(options))) {}

Gantry::~Gantry() = default;

const GantryOptions& Gantry::options() const { return impl_->options; }

std::string Gantry::describe() const { return impl_->link->describe(); }

Gantry::LinkStats Gantry::link_stats() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->stats;
}

GantryStatus Gantry::status() { return impl_->send({Command::Stat}).reply.status; }

GantryStatus Gantry::ready() {
  GantryStatus s = status();
  if (s.state == GantryState::Ready) return s;
  if (s.state == GantryState::Error) {
    calibrate();
    return status();
  }
  // 正在等电机上线 / 正在标定: 等 EVT READY (或 EVT ERROR)。
  // 也每秒查一次 STAT: EVT 可能在打开串口之前就发过了, 或者丢了
  Impl& m = *impl_;
  const auto deadline = Clock::now() + ms(m.options.calib_timeout_s);
  while (true) {
    {
      std::unique_lock lock(m.mutex);
      m.changed.wait_for(lock, std::chrono::seconds(1), [&] {
        return m.state == GantryState::Ready || m.state == GantryState::Error || !m.link_error.empty();
      });
      if (!m.link_error.empty()) throw GantryError(GantryError::Reason::Disconnected, "等标定时串口断开: " + m.link_error);
      if (m.state == GantryState::Error) {
        throw GantryError(GantryError::Reason::Fault, "标定失败: " + describe_fault(m.fault), m.fault);
      }
      if (m.state == GantryState::Ready) break;
      if (Clock::now() > deadline) {
        throw GantryError(GantryError::Reason::Timeout, m.state == GantryState::Waiting
                                                            ? "下位机一直在等电机上线 (电机没上电? CAN 线?)"
                                                            : "下位机一直没标定完");
      }
    }
    try {
      status();
    } catch (const GantryError&) {
      // 没应答: 接着等, 到时间再报
    }
  }
  return status();
}

void Gantry::calibrate() { impl_->start({Command::Calib}, impl_->options.calib_timeout_s, "标定").wait(); }

Gantry::Pending Gantry::start_move(const Position& requested, double speed) {
  Impl& m = *impl_;
  const Position& t = m.options.travel;
  const std::string what = "移动到 " + text(requested);
  // 行程边上 kEdgeTol 以内的目标夹回行程里: 编码器停在零点、行程端点时常读成 -0.02、145.02,
  // 拿当前位置竖直抬起来 (move_to({now.x, now.y, z})) 不能因为这点抖动就失败。差得多的照样拒绝
  constexpr double kEdgeTol = 0.5;
  auto inside = [&](double v, double max) { return std::isfinite(v) && v >= -kEdgeTol && v <= max + kEdgeTol; };
  if (!inside(requested.x, t.x) || !inside(requested.y, t.y) || !inside(requested.z, t.z)) {
    throw GantryError(GantryError::Reason::BadArgument, what + ": 超出行程 [0, " + text(t) + "]");
  }
  const Position target{std::clamp(requested.x, 0.0, t.x), std::clamp(requested.y, 0.0, t.y),
                        std::clamp(requested.z, 0.0, t.z)};
  if (!(speed >= 0.02 && speed <= 1)) throw GantryError(GantryError::Reason::BadArgument, what + ": 速度比例要在 0.02 ~ 1 之间");
  if (m.options.onboard_move) {
    // 拿着 request 再改 mode: 控制线程这时候不会插进来发 VEL (VEL 会打断 MOVE)
    std::lock_guard one(m.request);
    {
      std::lock_guard lock(m.mutex);
      if (m.mode == Impl::Mode::Move || m.mode == Impl::Mode::Velocity) {
        m.finish(kAxes, GantryError(GantryError::Reason::Superseded, "又收到了新的移动, 这条作废"));
        m.changed.notify_all();
      }
      m.mode = Impl::Mode::Onboard;
      m.commanded = {};  // MOVE 也会结束下位机的速度模式
    }
    Impl::Answer a;
    try {
      a = m.transact(Request::move(target, speed));
    } catch (const GantryError&) {
      std::lock_guard lock(m.mutex);
      if (m.mode == Impl::Mode::Onboard && !m.running[kAxes]) m.mode = Impl::Mode::Idle;
      throw;
    }
    {
      std::lock_guard lock(m.mutex);
      m.goal = a.reply.target;  // 下位机限制在行程内之后的
    }
    m.kick.notify_all();  // 控制线程开始低频查 STAT
    // 下位机自己最多走 ~1.2 s × 距离/速度 再加 1 s 收尾; 这里的超时是保险 (会发急停)
    return Pending(impl_.get(), kAxes, a.id, m.options.move_timeout_s, what);
  }
  // 先确认下位机能动, 不能动马上报错 (不然要等控制线程第一次发 VEL 才知道)
  if (status().state != GantryState::Ready) {
    std::lock_guard lock(m.mutex);
    throw m.refused(Refusal::NotReady, what);
  }
  std::uint64_t id = 0;
  {
    std::lock_guard lock(m.mutex);
    m.finish(kAxes, GantryError(GantryError::Reason::Superseded, "又收到了新的移动, 这条作废"));
    id = m.running[kAxes] = ++m.next_id;
    m.running_command[kAxes] = Command::Vel;
    m.mode = Impl::Mode::Move;
    m.goal = target;
    m.goal_speed = speed;
    m.move_start = m.progress_at = Clock::now();
    m.best_error = std::numeric_limits<double>::infinity();
    m.settling = false;
    m.changed.notify_all();
  }
  m.kick.notify_all();
  // 控制线程自己会在 move_timeout_s 时停下报 Timeout; 这里多等一点, 是控制线程卡死时的保险 (会发急停)
  return Pending(impl_.get(), kAxes, id, m.options.move_timeout_s + 2, what);
}

namespace {

void check_pulse(double pulse_ms, const std::string& what) {
  if (pulse_ms != 0 && !(pulse_ms >= kGripperPulseMin && pulse_ms <= kGripperPulseMax)) {
    char buf[96];
    std::snprintf(buf, sizeof buf, ": 脉宽要在 %.2f ~ %.2f ms 之间 (0 = 默认)", kGripperPulseMin, kGripperPulseMax);
    throw GantryError(GantryError::Reason::BadArgument, what + buf);
  }
}

}  // namespace

Gantry::Pending Gantry::start_grab(double pulse_ms) {
  check_pulse(pulse_ms, "夹爪闭合");
  if (axes_busy()) throw GantryError(GantryError::Reason::BadArgument, "夹爪闭合: 三轴还在动 (先等移动做完, 或者 halt())");
  return impl_->start(Request::with_value(Command::Grab, pulse_ms), impl_->options.gripper_timeout_s, "夹爪闭合");
}

Gantry::Pending Gantry::start_release(double pulse_ms) {
  check_pulse(pulse_ms, "夹爪张开");
  if (axes_busy()) throw GantryError(GantryError::Reason::BadArgument, "夹爪张开: 三轴还在动 (先等移动做完, 或者 halt())");
  return impl_->start(Request::with_value(Command::Place, pulse_ms), impl_->options.gripper_timeout_s, "夹爪张开");
}

void Gantry::gripper_off() { impl_->send(Request::with_value(Command::Grab, -1)); }

Gantry::Pending Gantry::start_roll(double deg) {
  char what[48];
  std::snprintf(what, sizeof what, "roll 转到 %.1f 度", deg);
  if (!(deg >= 0 && deg <= kRollRange)) {
    throw GantryError(GantryError::Reason::BadArgument, std::string(what) + ": 角度要在 0 ~ 180 之间");
  }
  return impl_->start(Request::with_value(Command::Roll, deg), impl_->options.gripper_timeout_s, what);
}

void Gantry::roll_off() { impl_->send(Request::with_value(Command::Roll, -1)); }

Gantry::Pending Gantry::start_z_up(double mm, int current) {
  char what[48];
  std::snprintf(what, sizeof what, "Z 往上抬 %.2f mm", mm);
  if (!(mm > 0 && mm / impl_->options.scale.z <= kZupMax)) {
    throw GantryError(GantryError::Reason::BadArgument, std::string(what) + ": 一次只能抬 0 ~ 20 mm");
  }
  if (current < 0 || current > kZupCurrentMax) {
    throw GantryError(GantryError::Reason::BadArgument, std::string(what) + ": 电流限幅要在 0 ~ 3000 之间 (0 = 默认)");
  }
  // 下位机按 "正常速度的两倍时间 + 1 s" 判超时 (FAIL ZUP); 这里的超时是保险 (会发急停)
  return impl_->start(Request::with_value(Command::Zup, mm, current), impl_->options.move_timeout_s, what);
}

namespace {

/// 轨迹点能不能发: 数是有效的, 位置在行程里 (下位机超出 0.5 mm 以内会限制到行程里, 超得多不收), roll 在范围里
void check_point(const TrajectoryPoint& p, const Position& travel, const std::string& what) {
  const Position& q = p.position;
  const Velocity& v = p.velocity;
  for (double x : {q.x, q.y, q.z, v.x, v.y, v.z, p.roll, p.roll_rate}) {
    if (!std::isfinite(x)) throw GantryError(GantryError::Reason::BadArgument, what + ": 不是有效的数");
  }
  auto inside = [](double x, double max) { return x >= -0.5 && x <= max + 0.5; };
  if (!inside(q.x, travel.x) || !inside(q.y, travel.y) || !inside(q.z, travel.z)) {
    throw GantryError(GantryError::Reason::BadArgument, what + ": 超出行程 [0, " + text(travel) + "]");
  }
  if (p.roll > kRollRange) throw GantryError(GantryError::Reason::BadArgument, what + ": roll 超过 180 度");
  if (p.flags > (kTrjDown | kTrjEnd)) throw GantryError(GantryError::Reason::BadArgument, what + ": 标志不对");
}

}  // namespace

Gantry::Pending Gantry::start_trajectory(const TrajectoryPoint& first) {
  Impl& m = *impl_;
  const std::string what = "轨迹 (从 " + text(first.position) + " 开始)";
  if (first.index != 0) throw GantryError(GantryError::Reason::BadArgument, what + ": 第一个点的序号要是 0");
  check_point(first, m.options.travel, what);
  // 拿着 request 再改 mode: 控制线程这时候不会插进来发 VEL (VEL 会打断轨迹)
  std::lock_guard one(m.request);
  {
    std::lock_guard lock(m.mutex);
    if (m.mode == Impl::Mode::Move || m.mode == Impl::Mode::Velocity) {
      m.finish(kAxes, GantryError(GantryError::Reason::Superseded, "改成了走轨迹, 这条作废"));
      m.changed.notify_all();
    }
    m.mode = Impl::Mode::Onboard;
    m.commanded = {};
  }
  Impl::Answer a;
  try {
    a = m.transact(Request::trajectory(first));
  } catch (const GantryError&) {
    std::lock_guard lock(m.mutex);
    if (m.mode == Impl::Mode::Onboard && !m.running[kAxes]) m.mode = Impl::Mode::Idle;
    throw;
  }
  {
    std::lock_guard lock(m.mutex);
    m.trj_next = 1;
    m.trj_end_sent = (first.flags & kTrjEnd) != 0;
    m.goal = first.position;
  }
  m.kick.notify_all();  // 控制线程开始低频查 STAT
  return Pending(impl_.get(), kAxes, a.id, m.options.move_timeout_s, what);
}

int Gantry::push_trajectory(const TrajectoryPoint& point) {
  Impl& m = *impl_;
  const std::string what = "轨迹的第 " + std::to_string(point.index) + " 个点 " + text(point.position);
  check_point(point, m.options.travel, what);
  std::lock_guard one(m.request);
  {
    std::lock_guard lock(m.mutex);
    if (!m.running[kAxes] || m.running_command[kAxes] != Command::Trj || m.mode != Impl::Mode::Onboard) {
      throw GantryError(GantryError::Reason::Sequence, what + ": 没有正在走的轨迹 (已经结束 / 失败 / 被打断了)");
    }
    if (m.trj_end_sent) throw GantryError(GantryError::Reason::Sequence, what + ": 最后一个点已经发过了");
    if (point.index != m.trj_next) {
      throw GantryError(GantryError::Reason::BadArgument, what + ": 序号要接着上一个 (应该是 " + std::to_string(m.trj_next) + ")");
    }
  }
  const Impl::Answer a = m.transact(Request::trajectory(point));
  std::lock_guard lock(m.mutex);
  m.trj_next = point.index + 1;
  if (point.flags & kTrjEnd) {
    m.trj_end_sent = true;
    m.goal = point.position;
  }
  return a.reply.queued;
}

std::uint64_t Gantry::axes_epoch() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->axes_epoch;
}

GantryStatus Gantry::last_status(double* age_s) const {
  std::lock_guard lock(impl_->mutex);
  if (age_s) {
    *age_s = impl_->last_at == Clock::time_point{}
                 ? std::numeric_limits<double>::infinity()
                 : std::chrono::duration<double>(Clock::now() - impl_->last_at).count();
  }
  return impl_->last;
}

bool Gantry::connected() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->link_error.empty();
}

void Gantry::set_velocity(const Velocity& v) {
  if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
    throw GantryError(GantryError::Reason::BadArgument, "速度不是有效的数");
  }
  Impl& m = *impl_;
  {
    std::lock_guard lock(m.mutex);
    if (!m.link_error.empty()) throw GantryError(GantryError::Reason::Disconnected, "串口断开: " + m.link_error);
    if (m.state != GantryState::Ready) throw m.refused(Refusal::NotReady, "速度模式");
    if (m.mode == Impl::Mode::Move || m.mode == Impl::Mode::Onboard) {
      m.finish(kAxes, GantryError(GantryError::Reason::Superseded, "改成了速度模式, 这次移动作废"));
      m.changed.notify_all();
    }
    m.mode = Impl::Mode::Velocity;
    m.jog = v;
    m.jog_until = Clock::now() + std::chrono::milliseconds(m.options.motion.velocity_hold_ms);
  }
  m.kick.notify_all();
}

void Gantry::halt() {
  Impl& m = *impl_;
  std::lock_guard one(m.request);  // 控制线程这个周期做完再说; 拿着它的时候控制线程发不了速度
  auto done = [&] {                // 正在等的移动: 停下以后再告诉它
    std::lock_guard lock(m.mutex);
    m.end_move(GantryError(GantryError::Reason::Halted, "被 halt() 叫停"));
    m.idle_axes();
  };
  try {
    m.transact({Command::Vel});  // VEL 0 0 0: 下位机锁住当前位置
    const auto deadline = Clock::now() + ms(m.options.motion.settle_s);
    while (!still(m.transact({Command::Stat}).reply.status.velocity) && Clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  } catch (const GantryError& e) {
    done();
    if (e.reason() != GantryError::Reason::NotReady) throw;  // 没就绪 = 三轴本来就没在动
    return;
  }
  done();
}

bool Gantry::axes_busy() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->mode != Impl::Mode::Idle || impl_->running[kAxes];  // running: ZUP 时控制线程不管 (Idle)
}

Gantry::Pending Gantry::start_box(int slot) {
  const std::string what = "储物盒转到第 " + std::to_string(slot) + " 格";
  if (slot < 1 || slot > impl_->options.box_slots) {
    throw GantryError(GantryError::Reason::BadArgument,
                      what + ": 格号要在 1 ~ " + std::to_string(impl_->options.box_slots) + " 之间");
  }
  return impl_->start({Command::Box, {}, slot}, impl_->options.box_timeout_s, what);
}

void Gantry::move_xy(double x, double y) { move_to({x, y, status().position.z}); }

void Gantry::move_z(double z) {
  const Position p = status().position;
  move_to({p.x, p.y, z});
}

void Gantry::stop() { impl_->stop(); }

}  // namespace vision::control
