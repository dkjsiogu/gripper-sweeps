// gantry_ctl: 下位机 (龙门 + 夹爪 + 储物盒) 的命令行调试工具。调下位机、量位置、手动抓取都用它。
//   gantry_ctl status                         查状态
//   gantry_ctl ready move 100 100 0 grab      等标定好, 移动, 夹住
//   gantry_ctl -v ...                         打印收发的每一行 (和下位机联调用)
//   gantry_ctl                                不带命令 = 交互模式, 一行一条命令
//   gantry_ctl --sim ...                      不接硬件, 用模拟下位机
// Ctrl+C = 急停 (没有动作在执行时 = 退出)。

#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "vision/control/config.hpp"
#include "vision/control/gantry.hpp"
#include "vision/control/sim.hpp"
#include "vision/control/skills.hpp"
#include "vision/core/config.hpp"
#include "vision/drive/motion_driver.hpp"

namespace {

using namespace vision::control;

std::atomic<bool> g_busy{false};  // 正在执行命令
std::atomic<bool> g_interrupted{false};
std::atomic<Gantry*> g_gantry{nullptr};

void usage(const char* argv0) {
  std::cout << "用法: " << argv0 << " [选项] [命令 ...]\n"
            << "选项:\n"
            << "  -c <文件>     配置文件 (默认 <程序目录>/../config/gantry.yaml)\n"
            << "  -d <串口>     串口设备, 覆盖配置文件 (例如 /dev/ttyACM0)\n"
            << "  -v            打印收发的每一行 (秒数, >> 发出, << 收到)\n"
            << "  --sim         不接硬件, 用模拟下位机 (托盘上有 3 块积木, objects 命令查看)\n"
            << "命令 (可以连着写多个, 按顺序执行; 不写命令进入交互模式):\n"
            << "  status                查状态 (STAT)\n"
            << "  ready                 等下位机标定好 (正在标定就等, 故障就重新标定)\n"
            << "  calib                 重新标定 (CALIB)\n"
            << "  move X Y Z            三轴走直线到 (X, Y, Z) 毫米 (MOVE, 下位机板上闭环; onboard_move: 0 时上位机发 VEL 闭环)\n"
            << "  mpc X Y Z [R]         用 MPC 轨迹规划 + TRJ 轨迹流走到 (X, Y, Z, R) (无障碍空场测试)\n"
            << "  xy X Y                水平移动, Z 不变\n"
            << "  z Z                   只升降\n"
            << "  grab [脉宽]           夹爪闭合 (GRAB); 可以带舵机脉宽 1.00 ~ 1.85 ms (少合一点, 舵机少堵转)\n"
            << "  release [脉宽]        夹爪张开 (PLACE); 可以带脉宽\n"
            << "  grip_off              夹爪舵机不出力 (GRAB -1)\n"
            << "  roll 角度 | roll off  夹爪转到 0 ~ 180 度 (ROLL) / roll 舵机不出力\n"
            << "  zup 毫米 [电流]       没标定时 (等标定 / 故障) 把 Z 往上抬 (ZUP, 最多 20 mm; 电流限幅默认 2500, 最大 3000)\n"
            << "  box N                 储物盒把第 N 格转到放置位置 (BOX)\n"
            << "  vel VX VY VZ [秒]     点动: 按这个速度 (mm/s) 走几秒 (默认 1 秒) 再停下\n"
            << "  halt                  软停 (VEL 0 0 0): 三轴停在当前位置锁住, 不用重新标定\n"
            << "  stop                  急停 (STOP): 三轴和储物盒断电, 之后要 ready / calib\n"
            << "  pick X Y Z            抓取: 抬到平移高度 -> 平移 (同时张开) -> 下到 Z -> 夹住 -> 抬起\n"
            << "  put X Y Z             放下: 抬到平移高度 -> 平移 -> 下到 Z -> 张开 -> 抬起\n"
            << "  watch                 一直打印状态, Ctrl+C 退出\n"
            << "  sleep 秒\n"
            << "  stats                 链路统计\n"
            << "  objects               (--sim) 模拟托盘上的积木\n"
            << "  quit                  退出交互模式\n"
            << "Ctrl+C = 急停 (没有动作在执行时 = 退出)\n";
}

std::string busy_text(std::uint8_t busy) {
  std::string s;
  if (busy & kBusyAxes) s += " 三轴";
  if (busy & kBusyBox) s += " 储物盒";
  if (busy & kBusyGripper) s += " 夹爪";
  if (busy & kBusyRoll) s += " roll";
  return s.empty() ? "无" : s.substr(1);
}

void print_status(const GantryStatus& s) {
  char roll[32], pulse[32];
  if (s.roll >= 0) std::snprintf(roll, sizeof roll, "%.1f 度", s.roll);
  else std::snprintf(roll, sizeof roll, "不出力");
  if (s.grip_pulse > 0) std::snprintf(pulse, sizeof pulse, " (%.2f ms)", s.grip_pulse);
  else pulse[0] = '\0';
  std::printf("%s | 位置 (%7.2f, %7.2f, %7.2f) | 速度 (%6.1f, %6.1f, %5.1f) | 夹爪 %s%s | roll %s | 储物盒 第 %d 格 | 在动: %s",
              to_string(s.state), s.position.x, s.position.y, s.position.z, s.velocity.x, s.velocity.y, s.velocity.z,
              to_string(s.gripper), pulse, roll, s.box, busy_text(s.busy).c_str());
  if (s.fault) std::printf(" | 故障: %s", describe_fault(s.fault).c_str());
  std::printf("\n");
}

bool is_number(const std::string& s) {
  if (s.empty()) return false;
  char* end = nullptr;
  std::strtod(s.c_str(), &end);
  return end && *end == '\0';
}

/// 一组命令 (按空格拆开的词), 逐条执行
class Runner {
 public:
  Runner(Gantry& g, const PickParams& pick, SimGantry* sim) : g_(g), pick_(pick), sim_(sim) {}

  /// 执行 words 里的全部命令; 出错抛异常
  void run(const std::vector<std::string>& words) {
    std::size_t i = 0;
    auto need = [&](const std::string& cmd) -> double {
      if (i >= words.size() || !is_number(words[i])) throw std::runtime_error(cmd + ": 缺少数字参数");
      return std::atof(words[i++].c_str());
    };
    /// 可以不写的数字参数
    auto maybe = [&](double fallback) { return i < words.size() && is_number(words[i]) ? std::atof(words[i++].c_str()) : fallback; };
    while (i < words.size()) {
      const std::string cmd = words[i++];
      const auto t0 = std::chrono::steady_clock::now();
      bool timed = true;
      if (cmd == "status" || cmd == "stat") {
        print_status(g_.status());
        timed = false;
      } else if (cmd == "ready") {
        print_status(g_.ready());
      } else if (cmd == "calib") {
        g_.calibrate();
      } else if (cmd == "move") {
        const double x = need(cmd), y = need(cmd), z = need(cmd);
        g_.move_to({x, y, z});
      } else if (cmd == "mpc") {
        const double x = need(cmd), y = need(cmd), z = need(cmd);
        const double r = maybe(-1.0);
        const auto tr = g_.options().travel;
        vision::motion::Limits lim;
        lim.vmax = {150, 150, 130, 300};
        lim.amax = {800, 800, 750, 3000};
        lim.jmax = {20000, 20000, 15000, 60000};
        lim.lo = {0, 0, 0, 0};
        lim.hi = {tr.x, tr.y, tr.z, 180};
        vision::motion::Planner planner(lim);
        vision::drive::DriverOptions dopt;
        dopt.drive_roll = r >= 0;
        dopt.gap = {0.75, 30.0, 300.0, 0.06, 0.2};
        vision::drive::MotionDriver drv(g_, planner, dopt);
        vision::motion::HeightField field(-80, -80, tr.x + 80, tr.y + 80, 2.0, tr.z + 20);
        vision::motion::GripperGeometry geo;
        geo.open_gap = 46;
        geo.closed_gap = 17;
        geo.finger_thickness = 10;
        geo.finger_width = 21;
        geo.finger_length = 34;
        geo.open_rise = 0;
        geo.roll_offset = 43;
        const auto eff = vision::motion::Effector::open(geo);
        if (!drv.move({x, y, z, r >= 0 ? r : 133.0}, field, eff)) {
          throw std::runtime_error("MPC 规划失败: " + drv.last_plan().error);
        }
        const auto st = drv.stats();
        std::printf("  [MPC] 规划 %.1f ms, 发点 %d, dwell %d, min_queued %d, max_gap %.3f s\n",
                    st.plan_ms, st.points, st.dwell, st.min_queued, st.max_gap);
      } else if (cmd == "xy") {
        const double x = need(cmd), y = need(cmd);
        g_.move_xy(x, y);
      } else if (cmd == "z") {
        g_.move_z(need(cmd));
      } else if (cmd == "grab") {
        g_.grab(maybe(0));
      } else if (cmd == "release") {
        g_.release(maybe(0));
      } else if (cmd == "grip_off") {
        g_.gripper_off();
      } else if (cmd == "roll") {
        if (i < words.size() && words[i] == "off") {
          ++i;
          g_.roll_off();
        } else {
          g_.roll(need(cmd));
        }
      } else if (cmd == "zup") {
        const double mm = need(cmd);
        g_.z_up(mm, static_cast<int>(maybe(0)));
      } else if (cmd == "box") {
        g_.turn_box(static_cast<int>(need(cmd)));
      } else if (cmd == "vel") {
        const Velocity v{need(cmd), need(cmd), need(cmd)};
        const double seconds = i < words.size() && is_number(words[i]) ? std::atof(words[i++].c_str()) : 1.0;
        const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
        while (std::chrono::steady_clock::now() < until && !g_interrupted) {
          g_.set_velocity(v);  // 要不停地给, 不然 velocity_hold_ms 以后自动停
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        g_.halt();
        print_status(g_.status());
      } else if (cmd == "halt") {
        g_.halt();
      } else if (cmd == "stop") {
        g_.stop();
      } else if (cmd == "pick") {
        const double x = need(cmd), y = need(cmd), z = need(cmd);
        pick(g_, x, y, z, pick_);
      } else if (cmd == "put") {
        const double x = need(cmd), y = need(cmd), z = need(cmd);
        place(g_, {x, y, z}, pick_);
      } else if (cmd == "watch") {
        timed = false;
        while (!g_interrupted) {
          const auto s = g_.status();
          std::printf("\r");
          print_status(s);
          std::fflush(stdout);
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
      } else if (cmd == "sleep") {
        std::this_thread::sleep_for(std::chrono::duration<double>(need(cmd)));
        timed = false;
      } else if (cmd == "stats") {
        const auto st = g_.link_stats();
        std::printf("链路: 发出 %llu 条指令, 收到 %llu 行 (看不懂 %llu 行), 没应答 %llu 次, 断开 %llu 次\n",
                    static_cast<unsigned long long>(st.sent), static_cast<unsigned long long>(st.received),
                    static_cast<unsigned long long>(st.unknown), static_cast<unsigned long long>(st.no_reply),
                    static_cast<unsigned long long>(st.disconnects));
        timed = false;
      } else if (cmd == "objects") {
        timed = false;
        if (!sim_) throw std::runtime_error("objects 只在 --sim 模式下能用");
        for (const auto& o : sim_->objects()) {
          std::printf("积木 %d: 中心 (%.1f, %.1f), 高 %.1f mm, 顶面 Z = %.1f%s\n", o.id, o.x, o.y, o.height,
                      sim_->config().table_z - o.height,
                      o.held ? "  [被夹着]" : o.box ? ("  [在储物盒第 " + std::to_string(o.box) + " 格]").c_str() : "");
        }
      } else if (cmd == "help" || cmd == "?") {
        usage("gantry_ctl");
        timed = false;
      } else {
        throw std::runtime_error("不认识的命令: " + cmd + " (help 查看命令列表)");
      }
      if (timed) {
        std::printf("  %s 完成 (%.2f 秒)\n", cmd.c_str(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
    }
  }

 private:
  Gantry& g_;
  PickParams pick_;
  SimGantry* sim_;
};

/// Ctrl+C: 急停; 没在执行命令时退出
void signal_thread(sigset_t set) {
  while (true) {
    int sig = 0;
    if (sigwait(&set, &sig) != 0) continue;
    g_interrupted = true;
    Gantry* g = g_gantry.load();
    if (g) {
      try {
        g->stop();
        std::fprintf(stderr, "\n[急停已发送]\n");
      } catch (const std::exception& e) {
        std::fprintf(stderr, "\n[急停失败: %s]\n", e.what());
      }
    }
    if (!g_busy || sig != SIGINT) std::_Exit(130);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string config_path = vision::default_config_path("gantry.yaml").string();
  std::string device;
  bool use_sim = false;
  bool verbose = false;
  std::vector<std::string> words;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << arg << " 后面缺少参数\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "-c") config_path = value();
    else if (arg == "-d") device = value();
    else if (arg == "-v") verbose = true;
    else if (arg == "--sim") use_sim = true;
    else if (arg == "-h" || arg == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      words.push_back(arg);
    }
  }

  // Ctrl+C 交给专门的线程处理 (在信号处理函数里不能安全地发串口命令)
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGINT);
  sigaddset(&set, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &set, nullptr);
  std::thread(signal_thread, set).detach();

  try {
    GantryConfig cfg;
    if (std::ifstream(config_path).good()) {
      const auto fs = vision::open_config(config_path);
      cfg = GantryConfig::from_yaml(fs["gantry"], fs["pick"]);
    } else {
      std::fprintf(stderr, "没找到配置文件 %s, 用默认设置\n", config_path.c_str());
    }
    if (!device.empty()) cfg.device = device;
    if (verbose) {
      const auto start = std::chrono::steady_clock::now();
      cfg.options.trace = [start](bool sent, const std::string& line) {
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("%8.3f %s %s\n", t, sent ? ">>" : "<<", line.c_str());
        std::fflush(stdout);
      };
    }

    std::unique_ptr<SimGantry> sim;
    std::unique_ptr<ITransport> link;
    if (use_sim) {
      SimConfig sc;
      sc.time_scale = 4;  // 演示时省点时间
      auto setup = make_sim_gantry(sc);
      sim = std::move(setup.sim);
      link = std::move(setup.link);
      sim->add_object(40, 40, 20);
      sim->add_object(100, 50, 20);
      sim->add_object(60, 110, 15);
    } else {
      link = open_serial(cfg.device, cfg.baud);
    }

    Gantry gantry(std::move(link), cfg.options);
    g_gantry = &gantry;
    std::printf("已连接 %s\n", gantry.describe().c_str());
    print_status(gantry.status());

    Runner runner(gantry, cfg.pick, sim.get());
    int rc = 0;
    if (!words.empty()) {
      g_busy = true;
      try {
        runner.run(words);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "出错: %s\n", e.what());
        rc = 1;
      }
      g_busy = false;
    } else {
      if (isatty(STDIN_FILENO)) std::printf("交互模式: 输入命令 (help 查看列表, quit 退出; Ctrl+C = 急停)\n");
      std::string line;
      while (true) {
        if (isatty(STDIN_FILENO)) {
          std::printf("gantry> ");
          std::fflush(stdout);
        }
        if (!std::getline(std::cin, line)) break;
        std::istringstream is(line);
        std::vector<std::string> cmd;
        for (std::string w; is >> w;) cmd.push_back(w);
        if (cmd.empty()) continue;
        if (cmd[0] == "quit" || cmd[0] == "exit" || cmd[0] == "q") break;
        g_interrupted = false;
        g_busy = true;
        try {
          runner.run(cmd);
        } catch (const std::exception& e) {
          std::printf("出错: %s\n", e.what());
          rc = 1;
        }
        g_busy = false;
      }
    }
    g_gantry = nullptr;
    return rc;
  } catch (const std::exception& e) {
    g_gantry = nullptr;
    std::fprintf(stderr, "出错: %s\n", e.what());
    return 1;
  }
}
