// 龙门控制模块测试: 文本协议的解析/生成、模拟下位机 (MOVE 板上闭环; VEL、看门狗、皮带限幅)、移动 (MOVE / 老固件的上位机闭环)、
// 速度模式、几个机构同时动、急停、软停、故障、卡住、下位机死机、真正的串口代码 (伪终端代替 USB 虚拟串口)、
// 单片机复位后的重连。不需要硬件, 电脑和 Jetson 上都能跑。
//
// 模拟下位机照着分拣装置固件 (sorter_comm.c / sorter_axis.c) 的行为写; 协议例子抄的固件说明 (上位机修改说明.md)。
// 三轴按真实时间动 (位置闭环在上位机), 为了测试快一点, 模拟下位机和闭环的速度都比真机快几倍。

#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "vision/control/gantry.hpp"
#include "vision/control/protocol.hpp"
#include "vision/control/sim.hpp"
#include "vision/control/skills.hpp"

namespace {

using namespace vision::control;
using Clock = std::chrono::steady_clock;
using Reason = GantryError::Reason;

int g_failures = 0;
std::string g_last_error;  ///< failure() 最近抓到的异常的说明

void expect(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "通过" : "失败", what.c_str());
  if (!ok) ++g_failures;
}

/// 运行 fn, 返回它抛出的 GantryError 的原因 (没抛返回空)
template <typename Fn>
std::optional<Reason> failure(Fn&& fn) {
  try {
    fn();
  } catch (const GantryError& e) {
    g_last_error = e.what();
    return e.reason();
  }
  return std::nullopt;
}

bool near(const Position& a, const Position& b, double tol = 0.6) {
  return std::fabs(a.x - b.x) <= tol && std::fabs(a.y - b.y) <= tol && std::fabs(a.z - b.z) <= tol;
}

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::string fmt(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2f", v);
  return buf;
}

/// 等待类的时间 (上线、标定、夹爪、储物盒) 快 50 倍, 上电 1 秒就标定完; 三轴比真机快 4 倍
SimConfig fast_sim() {
  SimConfig c;
  c.time_scale = 50;
  c.online_s = 10;
  c.calib_s = 40;
  c.xy_speed = 400;
  c.z_speed = 100;
  c.belt_speed = 420;
  c.xy_accel = 8000;
  c.z_accel = 2000;
  return c;
}

GantryOptions fast_options() {
  GantryOptions o;
  o.reply_timeout_ms = 100;
  o.move_timeout_s = 3;
  o.gripper_timeout_s = 1;
  o.box_timeout_s = 1;
  o.calib_timeout_s = 5;
  MotionTuning& m = o.motion;
  m.xy_speed = 300;
  m.z_speed = 80;
  m.xy_accel = 4000;
  m.z_accel = 1500;
  m.xy_gain = m.z_gain = 15;
  m.belt_speed = 400;
  m.period_ms = 10;
  m.stall_s = 0.3;
  m.settle_s = 0.1;
  m.velocity_hold_ms = 100;
  return o;
}

/// 模拟下位机最后收到的 VEL
std::string last_vel(const SimGantry& sim) {
  const auto lines = sim.received();
  for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
    if (it->rfind("VEL", 0) == 0) return *it;
  }
  return {};
}

/// 模拟下位机 + 连好、标定好的 Gantry
struct Rig {
  std::unique_ptr<SimGantry> sim;
  std::unique_ptr<Gantry> gantry;
  explicit Rig(SimConfig sc = fast_sim(), GantryOptions o = fast_options()) {
    auto setup = make_sim_gantry(sc);
    sim = std::move(setup.sim);
    gantry = std::make_unique<Gantry>(std::move(setup.link), o);
  }
};

// ---------------------------------------------------------------------------------------------

void test_protocol() {
  std::printf("1. 文本协议 (例子来自固件说明)\n");
  const Request vel{Command::Vel, {20.5, -10, 0}};
  const Request box{Command::Box, {}, 3};
  expect(format(vel) == "VEL 20.50 -10.00 0.00" && format(box) == "BOX 3" && format(Request{Command::Stat}) == "STAT" &&
             format(Request{Command::Vel}) == "VEL 0.00 0.00 0.00",
         "上位机发的: " + format(vel) + " / " + format(box) + " / STAT / VEL 0.00 0.00 0.00");

  const auto st = parse_reply("STAT READY X=120.50 Y=80.00 Z=10.00 VX=0.00 VY=0.00 VZ=3.20 BOX=3 GRIP=1 BUSY=0 ERR=0");
  expect(st && st->kind == Reply::Kind::Status && st->status.state == GantryState::Ready &&
             near(st->status.position, {120.5, 80, 10}, 1e-9) && st->status.velocity.z == 3.2 &&
             st->status.box == 3 && st->status.gripper == Gripper::Open && st->status.busy == 0 && st->status.fault == 0,
         "STAT READY X=120.50 Y=80.00 Z=10.00 VX=0.00 VY=0.00 VZ=3.20 BOX=3 GRIP=1 BUSY=0 ERR=0");
  const auto ok = parse_reply("OK VEL 20.00 0.00 0.00");
  expect(ok && ok->kind == Reply::Kind::Accepted && ok->command == Command::Vel && ok->velocity.x == 20 &&
             ok->velocity.y == 0 && ok->velocity.z == 0,
         "OK VEL 带回实际执行的速度");
  const auto err = parse_reply("ERR NOTREADY");
  const auto done = parse_reply("DONE PLACE");
  const auto fail = parse_reply("FAIL BOX");
  const auto evt = parse_reply("EVT ERROR 6");
  expect(err && err->refusal == Refusal::NotReady && done && done->kind == Reply::Kind::Done &&
             done->command == Command::Place && fail && fail->kind == Reply::Kind::Failed &&
             fail->command == Command::Box && evt && evt->status.state == GantryState::Error &&
             evt->status.fault == kFaultStopped,
         "ERR NOTREADY / DONE PLACE / FAIL BOX / EVT ERROR 6");
  expect(!parse_reply("hello123") && !parse_reply("OK FOO") && !parse_reply("STAT X=1") && !parse_reply(""),
         "看不懂的行 (回显、乱码) 不当真");

  // 每种回复: 生成 -> 解析, 内容不变
  bool round_trip = true;
  for (const char* line : {"OK VEL 0.00 -80.00 8.00", "OK BOX 6", "OK CALIB", "ERR LINE", "DONE GRAB", "EVT CALIB",
                           "EVT READY", "EVT ERROR 4", "OK GRAB 0.80", "OK PLACE -1.00", "OK ROLL 120.00", "OK ZUP 3.00",
                           "OK TRJ 17 9", "ERR SEQ", "DONE TRJ", "FAIL TRJ", "DONE ROLL", "FAIL ZUP",
                           "STAT ERROR X=1.25 Y=0.00 Z=33.00 VX=0.00 VY=-12.50 VZ=0.00 BOX=0 GRIP=2 BUSY=14 ERR=4 "
                           "ROLL=120.00 GP=0.50"}) {
    const auto r = parse_reply(line);
    round_trip = round_trip && r && format(*r) == line;
  }
  expect(round_trip, "下位机的每种回复: 解析后再生成, 一字不差");
  const auto st2 = parse_reply("STAT READY X=1.00 Y=2.00 Z=3.00 VX=0.00 VY=0.00 VZ=0.00 BOX=0 GRIP=1 BUSY=8 ERR=0 ROLL=-1.00 GP=1.35");
  const auto okt = parse_reply("OK TRJ 17 9");
  expect(st2 && st2->status.roll == -1 && st2->status.grip_pulse == 1.35 && (st2->status.busy & kBusyRoll) && st && st->status.roll == -1 &&
             okt && okt->command == Command::Trj && okt->index == 17 && okt->queued == 9,
         "STAT 的 ROLL / GP (老固件没有这两项: roll = -1), OK TRJ k n");

  // 下位机那边的解析规则 (照 ParseLine 写的, 模拟下位机在用)
  auto req = [](const char* line) { return parse_request(line); };
  auto refused = [&](const char* line, Refusal why) {
    const auto r = req(line);
    return std::holds_alternative<Refusal>(r) && std::get<Refusal>(r) == why;
  };
  const auto lower = req("vel 1.5,-2 +3");
  expect(std::holds_alternative<Request>(lower) && std::get<Request>(lower).command == Command::Vel &&
             std::get<Request>(lower).velocity.x == 1.5 && std::get<Request>(lower).velocity.y == -2 &&
             std::get<Request>(lower).velocity.z == 3,
         "不区分大小写, 逗号也能分隔: \"vel 1.5,-2 +3\"");
  expect(std::get<Request>(req("?")).command == Command::Stat && std::get<Request>(req("  ")).command == Command::None,
         "\"?\" = STAT, 空行不理");
  expect(refused("BOX 7", Refusal::BadArgument) && refused("BOX 2.5", Refusal::BadArgument) &&
             refused("VEL 1 2", Refusal::BadArgument) && refused("VEL 1e2 0 0", Refusal::BadArgument) &&
             refused("GRAB 1.6", Refusal::BadArgument) && refused("FOO", Refusal::UnknownCommand) &&
             refused(std::string(96, 'A').c_str(), Refusal::LineTooLong) &&
             std::holds_alternative<Request>(req(std::string(95, ' ').c_str())),
         "BOX 7 / VEL 少参数 / 科学计数法 / 脉宽超范围 -> ERR ARG, FOO -> ERR CMD, 96 个字符 -> ERR LINE (95 个可以)");

  // 夹爪脉宽、roll、ZUP、轨迹流 (11-22 ~ 11-24 的固件)
  expect(format(Request::with_value(Command::Grab, 0.8)) == "GRAB 0.80" && format(Request{Command::Grab}) == "GRAB" &&
             format(Request::with_value(Command::Place, -1)) == "PLACE -1.00" &&
             format(Request::with_value(Command::Roll, 120)) == "ROLL 120.00" &&
             format(Request::with_value(Command::Zup, 3)) == "ZUP 3.00" &&
             format(Request::with_value(Command::Zup, 3, 2000)) == "ZUP 3.00 2000",
         "GRAB 0.80 / GRAB / PLACE -1.00 / ROLL 120.00 / ZUP 3.00 / ZUP 3.00 2000");
  TrajectoryPoint tp;
  tp.index = 57;
  tp.position = {90, 80, 18};
  tp.roll = 120;
  tp.velocity = {3.75, -0.004, 0};
  tp.flags = kTrjDown | kTrjEnd;
  const std::string trj = format(Request::trajectory(tp));
  TrajectoryPoint free_roll = tp;
  free_roll.roll = -1;
  free_roll.roll_rate = 50;
  const std::string longest = format(Request::trajectory(
      {9999999, {147.5, 150, 26}, 180, {-150, -150, -24}, -300, kTrjDown | kTrjEnd}));
  expect(trj == "TRJ 57 90.00 80.00 18.00 120.00 3.75 0.00 0.00 0.00 3" &&
             format(Request::trajectory(free_roll)) == "TRJ 57 90.00 80.00 18.00 -1.00 3.75 0.00 0.00 0.00 3" &&
             longest.size() <= 95,
         trj + " (roll 不管时 r = -1, vr = 0; 最长的一行 " + std::to_string(longest.size()) + " 个字符)");
  const auto pt = req(trj.c_str());
  expect(std::holds_alternative<Request>(pt) && std::get<Request>(pt).point.index == 57 &&
             near(std::get<Request>(pt).point.position, {90, 80, 18}, 1e-9) && std::get<Request>(pt).point.flags == 3 &&
             std::get<Request>(req("ROLL -5")).value == -1 && std::get<Request>(req("ZUP 3 2000")).current == 2000 &&
             refused("TRJ 1 2 3", Refusal::BadArgument) && refused("TRJ 1.5 0 0 0 0 0 0 0 0 0", Refusal::BadArgument) &&
             refused("TRJ 1 0 0 0 0 0 0 0 0 4", Refusal::BadArgument) && refused("ROLL 181", Refusal::BadArgument) &&
             refused("ZUP 0", Refusal::BadArgument) && refused("ZUP 21", Refusal::BadArgument) &&
             refused("ZUP 3 3001", Refusal::BadArgument),
         "下位机解析 TRJ (11 个词, 序号是整数, 标志 0~3) / ROLL 负数 = 不出力 / ZUP 的范围");

  // MOVE (板上规划)
  expect(format(Request::move({60, 70.5, 20})) == "MOVE 60.00 70.50 20.00" &&
             format(Request::move({60, 70, 30}, 0.3)) == "MOVE 60.00 70.00 30.00 0.30",
         "MOVE 60.00 70.50 20.00 / 带速度比例: MOVE 60.00 70.00 30.00 0.30");
  const auto okm = parse_reply("OK MOVE 147.50 10.00 0.00");
  const auto donem = parse_reply("DONE MOVE");
  const auto failm = parse_reply("FAIL MOVE");
  expect(okm && okm->kind == Reply::Kind::Accepted && okm->command == Command::Move && near(okm->target, {147.5, 10, 0}, 1e-9) &&
             donem && donem->kind == Reply::Kind::Done && donem->command == Command::Move && failm &&
             failm->kind == Reply::Kind::Failed && failm->command == Command::Move && format(*okm) == "OK MOVE 147.50 10.00 0.00",
         "OK MOVE 带回限制在行程内的目标 / DONE MOVE / FAIL MOVE");
  const auto mv = req("move 1.5 2 3 0.5");
  expect(std::holds_alternative<Request>(mv) && std::get<Request>(mv).command == Command::Move &&
             near(std::get<Request>(mv).target, {1.5, 2, 3}, 1e-9) && std::get<Request>(mv).speed == 0.5 &&
             refused("MOVE 1 2", Refusal::BadArgument) && refused("MOVE 1 2 3 0", Refusal::BadArgument) &&
             refused("MOVE 1 2 3 1.5", Refusal::BadArgument) && refused("MOVE 1 2 3 1 1", Refusal::BadArgument),
         "下位机解析 MOVE: 速度比例要在 (0, 1], 参数个数 3 或 4");
}

/// 直接对模拟下位机说话 (不经过 Gantry): 固件这一侧的行为
void test_firmware() {
  std::printf("2. 模拟下位机\n");
  SimConfig sc = fast_sim();
  sc.xy_speed = 100;  // 用真机的限幅
  sc.z_speed = 10;
  sc.belt_speed = 104;
  auto setup = make_sim_gantry(sc);
  ITransport& link = *setup.link;
  std::string pending;
  auto talk = [&](const std::string& line, int wait_ms = 30) {
    const std::string out = line + "\n";
    link.write(reinterpret_cast<const std::uint8_t*>(out.data()), out.size());
    std::string got;
    const auto until = Clock::now() + std::chrono::milliseconds(wait_ms);
    std::uint8_t buf[256];
    while (Clock::now() < until) got.append(reinterpret_cast<char*>(buf), link.read(buf, sizeof buf, 5));
    std::vector<std::string> lines;
    for (std::size_t a = 0, b; (b = got.find("\r\n", a)) != std::string::npos; a = b + 2) lines.push_back(got.substr(a, b - a));
    return lines;
  };
  auto has = [](const std::vector<std::string>& lines, const std::string& want) {
    return std::find(lines.begin(), lines.end(), want) != lines.end();
  };
  auto stat = [&] {
    for (const auto& l : talk("STAT")) {
      if (const auto r = parse_reply(l); r && r->kind == Reply::Kind::Status) return r->status;
    }
    return GantryStatus{};
  };
  expect(has(talk("VEL 10 0 0"), "ERR NOTREADY"), "标定完之前 VEL -> ERR NOTREADY");
  std::this_thread::sleep_for(std::chrono::milliseconds(1200));
  expect(stat().state == GantryState::Ready, "上电自动标定完");
  expect(has(talk("MOVE 500 10 0", 10), "OK MOVE 140.00 10.00 0.00"), "MOVE 超出行程: 限制在行程内, OK 带回实际目标");
  expect((stat().busy & kBusyAxes) != 0, "MOVE 还在走: STAT 的 BUSY 有三轴 (1)");
  const auto moved = talk("MOVE 10 10 0", 800);
  expect(has(moved, "OK MOVE 10.00 10.00 0.00") && has(moved, "DONE MOVE") && near(stat().position, {10, 10, 0}, 0.06) &&
             (stat().busy & kBusyAxes) == 0,
         "新的 MOVE 取代旧的, 到了回 DONE MOVE, 停在 (10, 10, 0)");
  talk("MOVE 100 10 0", 50);
  const auto cut = talk("VEL 0 0 0", 600);
  expect(!has(cut, "DONE MOVE") && (stat().busy & kBusyAxes) == 0 && stat().position.x < 60,
         "VEL 打断 MOVE: 停下, 不回 DONE MOVE");
  expect(has(talk("VEL 100 100 0"), "OK VEL 52.00 52.00 0.00"),
         "VEL 100 100 0: 两条皮带 (200, 0) 限到 104 -> OK VEL 52.00 52.00 0.00 (和固件一样, 斜着太快会被压下来)");
  expect(has(talk("VEL 150 0 -30"), "OK VEL 100.00 0.00 -10.00"), "每轴限幅: OK VEL 100.00 0.00 -10.00");
  talk("VEL 0 0 0", 50);
  const double x0 = stat().position.x;
  talk("VEL 50 0 0", 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const GantryStatus moving = stat();
  std::this_thread::sleep_for(std::chrono::milliseconds(700));  // 不再发 VEL: 看门狗 500 ms
  const GantryStatus a = stat();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const GantryStatus b = stat();
  const double went = a.position.x - x0;
  expect(moving.velocity.x > 45 && a.velocity.x == 0 && b.position.x == a.position.x && went > 22 && went < 28,
         "VEL 50 0 0 以后不再发: 走着的时候 VX=" + fmt(moving.velocity.x) + ", 看门狗 0.5 秒后停下, 走了 " + fmt(went) +
             " mm");
  talk("VEL 0 0 -5", 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  expect(stat().position.z == 0 && stat().velocity.z == 0, "顶到行程尽头 (Z 0) 就不动了, 实测速度 0");
}

void test_basic() {
  std::printf("3. 上电、标定、移动 (MOVE)、各个动作\n");
  Rig rig;
  Gantry& g = *rig.gantry;
  const GantryStatus first = g.status();
  expect(first.state == GantryState::Waiting, std::string("刚上电: ") + to_string(first.state));
  expect(failure([&] { g.move_to({10, 10, 0}); }) == Reason::NotReady, "没标定好就移动 -> NotReady");

  const auto t0 = Clock::now();
  const GantryStatus s = g.ready();
  expect(s.state == GantryState::Ready && near(s.position, {0, 0, 0}),
         "ready() 等到上电自动标定完成 (" + fmt(seconds_since(t0)) + " 秒), 位置在零点");

  auto t1 = Clock::now();
  g.move_to({120.5, 80, 10});
  const Position at = rig.sim->position();
  expect(near(at, {120.5, 80, 10}, 0.06), "MOVE 到 (120.5, 80, 10): 实际 (" + fmt(at.x) + ", " + fmt(at.y) + ", " +
                                             fmt(at.z) + "), " + fmt(seconds_since(t1)) + " 秒");
  expect(last_vel(*rig.sim).empty() && !g.axes_busy(), "下位机自己闭环: 一条 VEL 都没发, DONE MOVE 以后空闲");
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  expect(near(rig.sim->position(), at, 0.01), "停住以后位置不漂");
  t1 = Clock::now();
  g.move_to({0, 140, 40});
  const double took = seconds_since(t1);
  const Position edge = rig.sim->position();
  expect(near(edge, {0, 140, 40}, 0.5), "斜着走到行程边上 (0, 140, 40): 实际 (" + fmt(edge.x) + ", " + fmt(edge.y) +
                                            ", " + fmt(edge.z) + "), " + fmt(took) + " 秒");
  g.grab();
  expect(g.status().gripper == Gripper::Closed, "夹爪闭合");
  g.release();
  expect(g.status().gripper == Gripper::Open, "夹爪张开");
  g.turn_box(4);
  const GantryStatus after = g.status();
  expect(after.box == 4 && after.busy == 0, "储物盒转到第 4 格, 全部做完 (BUSY=0)");

  const std::size_t sent = rig.sim->received().size();
  expect(failure([&] { g.move_to({141, 0, 0}); }) == Reason::BadArgument &&
             failure([&] { g.move_to({0, 0, -1}); }) == Reason::BadArgument && rig.sim->received().size() == sent,
         "超出行程 (140, 140, 47.5) 的目标在上位机就拒绝了, 什么都不发");
  expect(failure([&] { g.turn_box(7); }) == Reason::BadArgument, "格号 7 -> 拒绝");
  const auto stats = g.link_stats();
  expect(stats.unknown == 0 && stats.no_reply == 0,
         "收发 " + std::to_string(stats.sent) + " / " + std::to_string(stats.received) + " 行, 没有看不懂的, 没有丢的");
}

void test_concurrent() {
  std::printf("4. 三个机构同时动, 新目标取代旧的\n");
  SimConfig slow = fast_sim();  // 储物盒只快 2 倍: 动作要比通信慢得多, 才看得出是不是同时在做
  slow.time_scale = 2;
  slow.online_s = slow.calib_s = 0.2;
  Rig rig(slow);
  Gantry& g = *rig.gantry;
  g.ready();

  // 储物盒转半圈 (1 -> 4 格, 180 度, 0.5 秒), 三轴走 140 mm
  auto t0 = Clock::now();
  g.turn_box(4);
  g.move_to({140, 0, 0});
  const double serial = seconds_since(t0);
  g.turn_box(1);
  g.move_to({0, 0, 0});
  t0 = Clock::now();
  auto box = g.start_box(4);
  g.move_to({140, 0, 0});
  box.wait();
  const double overlapped = seconds_since(t0);
  expect(g.status().box == 4 && overlapped < serial * 0.75,
         "一个一个做 " + fmt(serial) + " 秒, 同时做 " + fmt(overlapped) + " 秒");

  // 同一个机构: 新指令为准, 旧的作废
  auto first = g.start_move({0, 100, 0});
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  auto second = g.start_move({50, 50, 0});
  expect(failure([&] { first.wait(); }) == Reason::Superseded, "走到一半来了新目标: 旧的抛 Superseded");
  second.wait();
  expect(near(rig.sim->position(), {50, 50, 0}, 0.5), "不停顿转向新目标, 照常到位");

  // 夹爪动作要三轴停着 (固件的要求)
  auto going = g.start_move({100, 100, 0});
  expect(failure([&] { g.grab(); }) == Reason::BadArgument && failure([&] { g.release(); }) == Reason::BadArgument,
         "三轴还在动时 GRAB / PLACE: 在上位机就拒绝了");
  going.wait();
  // GRAB 做到一半发 PLACE: 下位机不会再回 DONE GRAB
  auto grab = g.start_grab();
  g.release();
  expect(failure([&] { grab.wait(); }) == Reason::Superseded && g.status().gripper == Gripper::Open,
         "GRAB 没做完就 PLACE: GRAB 作废, 夹爪张开");
}

void test_stop() {
  std::printf("5. 急停, 软停\n");
  Rig rig;
  Gantry& g = *rig.gantry;
  g.ready();
  std::optional<Reason> why;
  std::thread mover([&] { why = failure([&] { g.move_to({140, 140, 40}); }); });
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  const auto t0 = Clock::now();
  g.stop();  // 另一个线程, 动作正在等
  mover.join();
  expect(why == Reason::Stopped, "移动中急停: 正在等的 move_to 马上抛 Stopped (" +
                                     fmt(seconds_since(t0) * 1000) + " ms)");
  const GantryStatus s = g.status();
  expect(s.state == GantryState::Error && s.fault == kFaultStopped && s.busy == 0,
         std::string("下位机进入故障状态: ") + describe_fault(s.fault));
  expect(failure([&] { g.move_to({10, 10, 0}); }) == Reason::NotReady, "急停后不能动");
  g.grab();
  expect(g.status().gripper == Gripper::Closed && failure([&] { g.turn_box(2); }) == Reason::NotReady,
         "夹爪还能动 (舵机不用标定, 11-22 以后的固件), 储物盒不行");
  g.ready();  // 故障 -> 重新标定
  g.move_to({10, 10, 0});
  expect(g.status().state == GantryState::Ready && near(rig.sim->position(), {10, 10, 0}), "ready() 重新标定后恢复正常");

  // 软停: 不断电, 不用重新标定
  auto move = g.start_move({140, 140, 0});
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  g.halt();
  const Position stopped = rig.sim->position();
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  expect(failure([&] { move.wait(); }) == Reason::Halted && g.status().state == GantryState::Ready &&
             near(rig.sim->position(), stopped, 0.01) && stopped.x > 15 && stopped.x < 125,
         "halt(): 走到一半停在 (" + fmt(stopped.x) + ", " + fmt(stopped.y) + ") 不动了, 正在等的移动抛 Halted, 还是就绪");
  g.move_to({20, 20, 0});
  expect(near(rig.sim->position(), {20, 20, 0}, 0.5), "之后照常移动");
}

void test_faults() {
  std::printf("6. 故障、卡住、重新标定\n");
  Rig rig;
  Gantry& g = *rig.gantry;
  g.ready();

  auto move = g.start_move({140, 0, 0});
  auto box = g.start_box(3);
  rig.sim->inject_fault(1);
  std::string message;
  try {
    move.wait();
  } catch (const GantryError& e) {
    message = e.what();
    expect(e.reason() == Reason::Fault && e.fault() == 1, "电机掉线 (EVT ERROR 1): " + message);
  }
  expect(failure([&] { box.wait(); }) == Reason::Fault, "同时在做的储物盒动作也失败");
  g.calibrate();
  expect(g.status().state == GantryState::Ready, "calibrate() 恢复");

  rig.sim->jam(true);
  auto t0 = Clock::now();
  auto why = failure([&] { g.move_to({0, 100, 0}); });
  expect(why == Reason::Stuck, "三轴卡住 (FAIL MOVE): " + fmt(seconds_since(t0)) + " 秒后报 Stuck");
  expect((g.status().busy & kBusyAxes) == 0 && !g.axes_busy(), "卡住以后下位机自己停下, 不再往里推");
  rig.sim->jam(false);
  expect(g.status().state == GantryState::Ready, "卡住不算故障, 还能接着用");
  g.move_to({0, 100, 0});
  // 往下顶到托盘底面 (模拟的底面在 Z 40, 再往下 2 mm 就顶住了)
  t0 = Clock::now();
  why = failure([&] { g.move_to({0, 100, 47}); });
  const double z = rig.sim->position().z;
  expect(why == Reason::Stuck && z > 41.9 && z < 42.1,
         "往下顶到底面: " + fmt(seconds_since(t0)) + " 秒后报 Stuck, 停在 Z " + fmt(z) + " (底面再往下 2 mm)");
  g.move_to({0, 100, 0});

  // 动作做到一半, 有人发了 CALIB (或者下位机自己重新标定)
  auto pending = g.start_move({100, 100, 0});
  g.calibrate();
  expect(failure([&] { pending.wait(); }) == Reason::Recalibrating, "重新标定: 正在做的移动作废");
}

void test_frozen() {
  std::printf("7. 下位机死机\n");
  Rig rig;
  Gantry& g = *rig.gantry;
  g.ready();
  auto move = g.start_move({140, 140, 0});
  rig.sim->freeze(true);
  const auto t0 = Clock::now();
  const auto why = failure([&] { move.wait(); });
  expect(why == Reason::NoReply && seconds_since(t0) < 1, "做到一半死机: 查不到状态, " + fmt(seconds_since(t0)) +
                                     " 秒后抛 NoReply");
  expect(failure([&] { g.status(); }) == Reason::NoReply, "之后的指令: 没有应答");
  rig.sim->freeze(false);
  expect(g.status().state == GantryState::Ready, "下位机恢复后能接着通信");
}

void test_skills() {
  std::printf("8. 抓取 / 放下\n");
  Rig rig;
  Gantry& g = *rig.gantry;
  const SimConfig& sc = rig.sim->config();
  rig.sim->add_object(60, 70, 20, "red");
  g.ready();
  const PickParams p{5, true};
  const double grip_z = sc.table_z - 20 + 12;  // 顶面以下 12 mm
  pick(g, 60, 70, grip_z, p);
  auto objs = rig.sim->objects();
  expect(objs[0].held && near(rig.sim->position(), {60, 70, 5}), "夹起来, 抬回平移高度");
  g.turn_box(2);
  place(g, {sc.drop.x, sc.drop.y, p.travel_z}, p);
  objs = rig.sim->objects();
  expect(!objs[0].held && objs[0].box == 2, "在投放口上方松开, 掉进储物盒第 2 格");

  rig.sim->add_object(30, 30, 20, "blue");
  pick(g, 30 + 15, 30, grip_z, p);  // 偏了 15 mm
  objs = rig.sim->objects();
  expect(!objs[1].held, "位置偏了: 夹不到 (夹爪自己不知道, 要靠视觉再看一眼)");
}

void test_velocity_mode() {
  std::printf("9. 速度模式 (视觉伺服 / 点动)\n");
  Rig rig;
  Gantry& g = *rig.gantry;
  g.ready();
  g.move_to({20, 20, 10});
  auto move = g.start_move({120, 20, 10});
  const auto t0 = Clock::now();
  while (seconds_since(t0) < 0.3) {
    g.set_velocity({0, 100, 0});  // 一直给
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  const Position p = rig.sim->position();
  expect(failure([&] { move.wait(); }) == Reason::Superseded && p.y > 35 && p.y < 60,
         "改成速度模式: 正在走的移动作废; 0.3 秒走到 Y " + fmt(p.y));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));  // 不再给: velocity_hold_ms (100) 以后自动停
  const Position q = rig.sim->position();
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  expect(!g.axes_busy() && near(rig.sim->position(), q, 0.01) && q.y - p.y < 25,
         "不再更新速度: 自己停下, 停在 Y " + fmt(q.y));
  const auto t1 = Clock::now();
  while (seconds_since(t1) < 0.5) {
    g.set_velocity({0, -300, -50});  // 往行程外面走: 到边上就不再往外
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  g.halt();
  const Position r = rig.sim->position();
  expect(r.y < 0.01 && r.z < 0.01 && last_vel(*rig.sim) == "VEL 0.00 0.00 0.00",
         "往行程外面走: 停在边上 (" + fmt(r.y) + ", " + fmt(r.z) + "); halt() 发 VEL 0 0 0");
}

void test_serial_pty() {
  std::printf("10. 真正的串口代码 (伪终端代替 USB 虚拟串口)\n");
  const int master = posix_openpt(O_RDWR | O_NOCTTY);
  if (master < 0 || grantpt(master) != 0 || unlockpt(master) != 0) {
    expect(false, "创建伪终端");
    return;
  }
  const std::string slave = ptsname(master);
  SimGantry sim(wrap_fd(master, "pty"), fast_sim());
  Gantry g(open_serial(slave, 115200), fast_options());
  g.ready();
  g.move_to({33.3, 44.4, 35.5});
  expect(near(sim.position(), {33.3, 44.4, 35.5}, 0.5), "经过 " + slave + " 标定 + 闭环移动到位");
  bool exclusive = false;
  try {
    open_serial(slave, 115200);
  } catch (const std::exception&) {
    exclusive = true;
  }
  expect(exclusive, "串口是独占打开的 (第二个程序打不开)");

  const auto t0 = Clock::now();
  const int n = 200;
  for (int i = 0; i < n; ++i) g.status();
  std::printf("  一次 STAT 往返: %.3f ms (伪终端, 不含 USB 的时间)\n", seconds_since(t0) * 1000 / n);
}

void test_reconnect() {
  std::printf("11. 单片机复位 (USB 虚拟串口消失再出现; /dev/gantry 符号链接指向新设备)\n");
  char dir[] = "/tmp/gantry_test_XXXXXX";
  if (!mkdtemp(dir)) {
    expect(false, "建临时目录");
    return;
  }
  const std::string link = std::string(dir) + "/gantry";
  auto new_pty = [&]() -> int {  // 新的 "设备", 并让符号链接指向它
    const int m = posix_openpt(O_RDWR | O_NOCTTY);
    if (m < 0 || grantpt(m) != 0 || unlockpt(m) != 0) return -1;
    ::unlink(link.c_str());
    return ::symlink(ptsname(m), link.c_str()) == 0 ? m : -1;
  };
  const int m1 = new_pty();
  if (m1 < 0) {
    expect(false, "创建伪终端");
    return;
  }
  auto sim = std::make_unique<SimGantry>(wrap_fd(m1, "pty1"), fast_sim());
  Gantry g(open_serial(link, 115200), fast_options());
  g.ready();
  auto move = g.start_move({140, 140, 0});

  sim.reset();  // 拔掉
  expect(failure([&] { move.wait(); }) == Reason::Disconnected, "正在做的动作: 马上抛 Disconnected");
  const auto down = failure([&] { g.status(); });
  expect(down == Reason::Disconnected || down == Reason::NoReply, "设备没回来之前, 指令报错, 不会崩");

  const int m2 = new_pty();  // 重新出现
  sim = std::make_unique<SimGantry>(wrap_fd(m2, "pty2"), fast_sim());
  std::this_thread::sleep_for(std::chrono::milliseconds(400));  // 收数据的线程每 200 ms 试一次重新打开
  GantryStatus st;
  const auto why = failure([&] { st = g.status(); });
  expect(!why && st.state != GantryState::Ready, std::string("自动重连, 看得出下位机刚复位 (") + to_string(st.state) + ")");
  g.ready();
  g.move_to({20, 30, 0});
  expect(near(sim->position(), {20, 30, 0}, 0.5) && g.link_stats().disconnects == 1, "等它重新标定完, 正常工作");
  ::unlink(link.c_str());
  ::rmdir(dir);
}

}  // namespace

void test_scale() {
  std::printf("12. 坐标换算 (scale: 固件的 mm/圈 不对时上位机补)\n");
  GantryOptions o = fast_options();
  o.scale = {1.25, 0.8, 1.0};
  o.travel = {175, 112, 47.5};
  Rig rig(fast_sim(), o);
  Gantry& g = *rig.gantry;
  g.ready();
  g.move_to({100, 40, 10});
  const Position fw = rig.sim->position();
  const Position seen = g.status().position;
  expect(near(fw, {80, 50, 10}, 0.5) && near(seen, {100, 40, 10}, 0.5),
         "move_to(100, 40, 10): 下位机坐标 (" + fmt(fw.x) + ", " + fmt(fw.y) + ", " + fmt(fw.z) + "), status 报 (" +
             fmt(seen.x) + ", " + fmt(seen.y) + ", " + fmt(seen.z) + ")");
  const auto t0 = Clock::now();
  while (seconds_since(t0) < 0.3) {
    g.set_velocity({0, 40, 0});
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  const auto lines = rig.sim->received();
  const bool sent_fw = std::find(lines.begin(), lines.end(), "VEL 0.00 50.00 0.00") != lines.end();
  g.halt();
  expect(sent_fw, "set_velocity(0, 40, 0) 发给下位机的是 VEL 0.00 50.00 0.00");
  expect(failure([&] { g.move_to({0, 113, 0}); }) == Reason::BadArgument, "行程按实际毫米检查: Y 113 > 112 -> 拒绝");
  GantryOptions bad = fast_options();
  bad.scale = {0, 1, 1};
  bool threw = false;
  try {
    auto setup = make_sim_gantry(fast_sim());
    Gantry gg(std::move(setup.link), bad);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "scale 填 0 -> 构造时就报错");
}

void test_host_loop() {
  std::printf("13. 老固件: 上位机闭环 (VEL), 速度比例\n");
  GantryOptions o = fast_options();
  o.onboard_move = false;
  Rig rig(fast_sim(), o);
  Gantry& g = *rig.gantry;
  g.ready();
  auto t1 = Clock::now();
  g.move_to({120.5, 80, 10});
  const Position at = rig.sim->position();
  expect(near(at, {120.5, 80, 10}, 0.5), "上位机闭环到 (120.5, 80, 10): 实际 (" + fmt(at.x) + ", " + fmt(at.y) + ", " +
                                             fmt(at.z) + "), " + fmt(seconds_since(t1)) + " 秒");
  expect(last_vel(*rig.sim) == "VEL 0.00 0.00 0.00" && !g.axes_busy(), "到位后最后发的是 VEL 0.00 0.00 0.00 (锁住)");
  rig.sim->jam(true);
  expect(failure([&] { g.move_to({0, 100, 0}); }) == Reason::Stuck && last_vel(*rig.sim) == "VEL 0.00 0.00 0.00",
         "卡住: 报 Stuck, 发了 VEL 0 0 0 不再往里推");
  rig.sim->jam(false);

  // 速度比例 (MOVE 的第 4 个参数)
  Rig fast;
  fast.gantry->ready();
  t1 = Clock::now();
  fast.gantry->move_to({120, 0, 0});
  const double full = seconds_since(t1);
  t1 = Clock::now();
  fast.gantry->move_to({0, 0, 0}, 0.25);
  const double quarter = seconds_since(t1);
  const auto lines = fast.sim->received();
  const bool sent = std::find(lines.begin(), lines.end(), "MOVE 0.00 0.00 0.00 0.25") != lines.end();
  expect(sent && quarter > full * 1.5, "move_to(..., 0.25) 发 MOVE 0.00 0.00 0.00 0.25: 全速 " + fmt(full) + " 秒, 1/4 速 " +
                                         fmt(quarter) + " 秒");
  expect(failure([&] { fast.gantry->move_to({10, 0, 0}, 0); }) == Reason::BadArgument, "速度比例 0 -> 拒绝");
}

/// a -> b 的直线, 五次多项式 (起止速度、加速度都是 0), 用 duration 秒, 每 25 ms 一个点; 最后一个点带结束标志
std::vector<TrajectoryPoint> line_trajectory(const Position& a, const Position& b, double duration) {
  const int n = static_cast<int>(std::ceil(duration / kTrjDt));
  std::vector<TrajectoryPoint> pts;
  for (int k = 0; k <= n; ++k) {
    const double u = static_cast<double>(k) / n;
    const double s = u * u * u * (10 - 15 * u + 6 * u * u);
    const double ds = 30 * u * u * (1 - u) * (1 - u) / (n * kTrjDt);
    TrajectoryPoint p;
    p.index = k;
    p.position = {a.x + (b.x - a.x) * s, a.y + (b.y - a.y) * s, a.z + (b.z - a.z) * s};
    p.velocity = {(b.x - a.x) * ds, (b.y - a.y) * ds, (b.z - a.z) * ds};
    p.flags = static_cast<std::uint8_t>((b.z > a.z ? kTrjDown : 0) | (k == n ? kTrjEnd : 0));
    pts.push_back(p);
  }
  return pts;
}

/// 按时间发轨迹点 (提前 lookahead 秒发, 和 MotionDriver 一样)。只发前 count 个 (< 0 = 全部), 发完返回 Pending
Gantry::Pending stream(Gantry& g, const std::vector<TrajectoryPoint>& pts, int count = -1, double lookahead = 0.25,
                       int* min_queued = nullptr) {
  const int n = count < 0 ? static_cast<int>(pts.size()) : count;
  const auto t0 = Clock::now();
  auto pending = g.start_trajectory(pts[0]);
  int next = 1;
  while (next < n) {
    while (next < n && next * kTrjDt <= seconds_since(t0) + lookahead) {
      const int q = g.push_trajectory(pts[static_cast<std::size_t>(next++)]);
      if (min_queued && next > 12) *min_queued = std::min(*min_queued, q);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return pending;
}

void test_trajectory() {
  std::printf("14. 轨迹流 (TRJ, 11-24 的固件)\n");
  Rig rig;
  Gantry& g = *rig.gantry;
  g.ready();
  g.move_to({20, 20, 5});
  const std::uint64_t e0 = g.axes_epoch();
  const auto pts = line_trajectory({20, 20, 5}, {100, 80, 15}, 1.0);
  int min_queued = 99;
  auto t1 = Clock::now();
  auto run = stream(g, pts, -1, 0.25, &min_queued);
  expect(g.axes_busy() && g.status().busy & kBusyAxes, "走的时候 axes_busy, STAT 的 BUSY 有三轴");
  run.wait();
  const double took = seconds_since(t1);
  const Position at = rig.sim->position();
  const auto lines = rig.sim->received();
  const auto trj_lines = std::count_if(lines.begin(), lines.end(), [](const std::string& l) { return l.rfind("TRJ", 0) == 0; });
  expect(near(at, {100, 80, 15}, 0.06) && trj_lines == static_cast<long>(pts.size()) && took > 0.95 && took < 1.4,
         "41 个点走 (20,20,5) -> (100,80,15): " + fmt(took) + " 秒 (轨迹 1.00 秒) DONE TRJ, 停在 (" + fmt(at.x) + ", " +
             fmt(at.y) + ", " + fmt(at.z) + ")");
  expect(min_queued >= 8 && min_queued <= 14 && g.axes_epoch() == e0 + 1 && !g.axes_busy(),
         "提前 0.25 s 发: 下位机缓存里一直有 " + std::to_string(min_queued) + " 个点以上; axes_epoch 只在第 0 个点加一");
  expect(failure([&] { g.push_trajectory(pts.back()); }) == Reason::Sequence, "轨迹走完以后再发点: 上位机就拒绝 (Sequence)");

  // 上位机发到一半不发了: 下位机沿收到的轨迹减速, 停在收到的最后一个点附近, 0.2 s 后 FAIL TRJ
  const auto back = line_trajectory({100, 80, 15}, {20, 30, 5}, 1.0);
  t1 = Clock::now();
  auto half = stream(g, back, 20);
  const auto why_half = failure([&] { half.wait(); });
  expect(why_half == Reason::Stuck, "发到第 20 个点就断了: FAIL TRJ -> Stuck (" + fmt(seconds_since(t1)) + " 秒)");
  if (why_half != Reason::Stuck) std::printf("    %s\n", g_last_error.c_str());
  const Position stop = rig.sim->position();
  const Position& last = back[19].position;
  expect(near(stop, last, 1.0) && !g.axes_busy(),
         "沿轨迹停在 (" + fmt(stop.x) + ", " + fmt(stop.y) + ", " + fmt(stop.z) + "), 收到的最后一个点 (" + fmt(last.x) +
             ", " + fmt(last.y) + ", " + fmt(last.z) + ")");

  // 第 0 个点不在现在的位置上 / 序号接不上 / 一下子发太多 (缓存满了)
  auto far = line_trajectory({stop.x + 5, stop.y, stop.z}, {50, 50, 5}, 0.5);
  expect(failure([&] { g.start_trajectory(far[0]); }) == Reason::BadArgument, "第 0 个点离现在的位置 5 mm: ERR ARG");
  auto pts2 = line_trajectory(stop, {50, 50, 5}, 1.5);
  auto run2 = g.start_trajectory(pts2[0]);
  expect(failure([&] { g.push_trajectory(pts2[2]); }) == Reason::BadArgument, "序号跳了: 上位机就拒绝, 不发");
  std::optional<Reason> full;
  for (std::size_t k = 1; k < pts2.size() && !full; ++k) full = failure([&] { g.push_trajectory(pts2[k]); });
  expect(full == Reason::Sequence && failure([&] { run2.wait(); }) == Reason::Stuck,
         "一下子发 40 个点 (缓存 32): ERR SEQ -> Sequence, 下位机沿收到的停下 -> FAIL TRJ");

  // MOVE / halt 打断轨迹, 卡住
  const Position p3 = rig.sim->position();
  auto run3 = stream(g, line_trajectory(p3, {120, 100, 10}, 1.0), 10);
  g.move_to({60, 60, 5});
  expect(failure([&] { run3.wait(); }) == Reason::Superseded && near(rig.sim->position(), {60, 60, 5}),
         "走轨迹时 MOVE: 轨迹作废 (Superseded), MOVE 正常走到");
  auto run4 = stream(g, line_trajectory({60, 60, 5}, {120, 100, 10}, 1.0), 10);
  g.halt();
  expect(failure([&] { run4.wait(); }) == Reason::Halted && !g.axes_busy(), "halt(): 轨迹抛 Halted");
  const Position p5 = rig.sim->position();
  rig.sim->jam(true);
  auto run5 = g.start_trajectory(line_trajectory(p5, {130, 130, 10}, 1.0)[0]);
  const auto pts5 = line_trajectory(p5, {130, 130, 10}, 1.0);
  std::optional<Reason> pushed;
  for (int k = 1; k < 12 && !pushed; ++k) pushed = failure([&] { g.push_trajectory(pts5[static_cast<std::size_t>(k)]); });
  t1 = Clock::now();
  const auto jam = failure([&] { run5.wait(); });
  expect(jam == Reason::Stuck, "卡住了: 跟随误差超限 FAIL TRJ -> Stuck (" + fmt(seconds_since(t1)) + " 秒)");
  rig.sim->jam(false);

  // 只有一个点 (带结束标志): 原地换齿面用的
  const Position p6 = rig.sim->position();
  TrajectoryPoint one;
  one.position = p6;
  one.flags = kTrjDown | kTrjEnd;
  t1 = Clock::now();
  g.start_trajectory(one).wait();
  expect(near(rig.sim->position(), p6, 0.06), "一个点的轨迹 (原地): 马上 DONE TRJ (" + fmt(seconds_since(t1) * 1000) + " ms)");
  expect(failure([&] { g.start_trajectory(line_trajectory({200, 0, 0}, {0, 0, 0}, 1)[0]); }) == Reason::BadArgument,
         "超出行程的点: 上位机就拒绝");

  // scale: 发出去的点按 scale 换算 (实际毫米 -> 下位机的)
  GantryOptions o = fast_options();
  o.scale = {1.25, 1, 1};
  Rig scaled(fast_sim(), o);
  scaled.gantry->ready();
  TrajectoryPoint at0;
  at0.flags = kTrjEnd;
  at0.velocity = {0, 0, 0};
  scaled.gantry->start_trajectory(at0).wait();
  scaled.gantry->move_to({50, 0, 0});
  TrajectoryPoint s0;
  s0.position = {50, 0, 0};
  s0.velocity = {12.5, 0, 0};
  auto sr = scaled.gantry->start_trajectory(s0);
  scaled.gantry->halt();
  const auto sl = scaled.sim->received();
  expect(std::find(sl.begin(), sl.end(), "TRJ 0 40.00 0.00 0.00 -1.00 10.00 0.00 0.00 0.00 0") != sl.end(),
         "scale x = 1.25: 实际 (50, 0, 0) 速度 12.5 发成 TRJ 0 40.00 0.00 0.00 -1.00 10.00 ...");
}

void test_servos() {
  std::printf("15. 夹爪脉宽、roll、没标定时抬 Z (ZUP)\n");
  Rig rig;
  Gantry& g = *rig.gantry;
  g.ready();
  g.grab(1.2);
  GantryStatus s = g.status();
  expect(s.gripper == Gripper::Closed && s.grip_pulse == 1.2, "grab(1.2): GRAB 1.20, STAT 的 GP=1.20");
  g.release();
  expect(g.status().grip_pulse == 1.75, "release(): 不带脉宽, 用固件默认的 1.75 ms");
  auto grab = g.start_grab();
  g.gripper_off();
  s = g.status();
  expect(failure([&] { grab.wait(); }) == Reason::Superseded && s.gripper == Gripper::Off && s.grip_pulse == 0,
         "gripper_off() (GRAB -1): 正在合的作废, 舵机不出力");
  expect(failure([&] { g.grab(1.9); }) == Reason::BadArgument && failure([&] { g.grab(0.9); }) == Reason::BadArgument && failure([&] { g.roll(181); }) == Reason::BadArgument,
         "脉宽 1.6 ms / roll 181 度: 上位机就拒绝");

  auto move = g.start_move({120, 100, 10});
  auto roll = g.start_roll(120);  // 三轴在动也可以转
  expect(g.status().busy & kBusyRoll, "roll 在转: STAT 的 BUSY 有 8");
  roll.wait();
  move.wait();
  expect(g.status().roll == 120, "roll(120) 和三轴同时动, DONE ROLL, STAT 的 ROLL=120.00");
  g.roll_off();
  expect(g.status().roll == -1, "roll_off() (ROLL -1): 不出力, ROLL=-1.00");

  expect(failure([&] { g.z_up(2); }) == Reason::NotReady, "标定好以后 ZUP: ERR NOTREADY (用 MOVE)");
  g.stop();
  // stop() 收到 OK STOP 就返回, EVT ERROR 6 (axes_epoch 也加一) 跟在后面; STAT 的回复排在它后面, 收到了 EVT 一定处理完了
  expect(g.status().state == GantryState::Error, "急停: 进入故障状态");
  const double z0 = rig.sim->position().z;
  const std::uint64_t e0 = g.axes_epoch();
  g.z_up(2, 2000);
  const auto lines = rig.sim->received();
  expect(std::fabs(rig.sim->position().z - (z0 - 2)) < 0.01 && g.axes_epoch() == e0 + 1 &&
             std::find(lines.begin(), lines.end(), "ZUP 2.00 2000") != lines.end(),
         "急停以后 z_up(2, 2000): ZUP 2.00 2000, Z 从 " + fmt(z0) + " 抬到 " + fmt(rig.sim->position().z));
  rig.sim->jam(true);
  expect(failure([&] { g.z_up(2); }) == Reason::Stuck, "推不动: FAIL ZUP -> Stuck");
  rig.sim->jam(false);
  expect(failure([&] { g.z_up(25); }) == Reason::BadArgument, "一次抬 25 mm: 上位机就拒绝");
}

int main() {
  const auto t0 = Clock::now();
  try {
    test_protocol();
    test_firmware();
    test_basic();
    test_concurrent();
    test_stop();
    test_faults();
    test_frozen();
    test_skills();
    test_velocity_mode();
    test_serial_pty();
    test_reconnect();
    test_scale();
    test_host_loop();
    test_trajectory();
    test_servos();
  } catch (const std::exception& e) {
    std::printf("  [失败] 意外的异常: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n有 %d 项失败" : "\n全部通过", g_failures);
  std::printf(" (%.1f 秒)\n", seconds_since(t0));
  return g_failures ? 1 : 0;
}
