// picker: 积木分拣。视觉 (相机 + 识别 + 手眼标定) 和控制 (龙门 + 夹爪 + 储物盒) 在这里接起来:
//   等下位机标定好 -> 让开相机 -> 看一眼 -> 挑下一块 -> 丢进储物盒里这一类的格子 -> 再看一眼 ...
//   直到托盘上没有能抓的积木。不用示教: 识别器自动把同形状、同颜色的归成一类, 每一类第一次被抓时分到一个格子
//   (picker.yaml 里 detector.classes 和 bins 都写 auto)。挑哪一块见 vision/task/sorter.hpp 开头
//
//   picker               真相机 + 真龙门
//   picker --sim         模拟下位机 + 模拟托盘 (picker.yaml 的 sim 一节), 不需要任何硬件
//   picker --dry-run     只看一眼, 打印看到的积木和打算怎么抓, 龙门不动。检查识别和标定用
//                        (真相机时先用 gantry_ctl 把龙门移出画面)
//   picker --load F.png  和 --dry-run 一样, 但是不开相机, 识别 grab_one 存下的一帧 (还要有 F_depth.png 和 F.yml)。
//                        可以给好几次, 一帧一帧看 (自动分类学到的类别接着用)
//   picker --watch       常驻视觉进程: 一直看, 识别结果写到屏幕, 工具从 /dev/shm/vision_watch 拿 (见 watch.hpp)。
//                        开机跟屏幕一起起来 (bin/hmi-session)。别的模式要用相机时先跟它借, 用完还回去
//   picker --compete     分组模式: 等下位机就绪、回停靠点 -> 拍静态画面, tools/identity_plan.py 认出每块积木
//                        (同形状同颜色归一组, 定好每组放哪一格) -> 等回车 (确认就绪后开始计时) -> 按组分拣。
//                        中途露出来的、被碰动的先不抓, 能认的都放完以后再认一次接着放 (见 vision/task/identity.hpp)
//   picker -n 3          最多抓 3 块
//   picker --record DIR  分拣时把相机画面 (缩到 960x540, 每秒 10 帧, 左上角标时间) 存成 DIR/00000.jpg ...
//                        相机只能一个程序用, 所以录像在这里做。合成视频: ffmpeg -framerate 10 -i DIR/%05d.jpg out.mp4
// Ctrl+C = 急停 (下位机会断电进入故障状态, 下次运行时自动重新标定)。
// 分拣时进度写到状态板, Jetson 小屏上的界面 (apps/hmi) 显示: 相机画面 + 识别结果、下位机状态、进度、出错原因。
//
// 配置在 <程序目录>/../config/ (-C 换目录):
//   picker.yaml  任务: 停靠点、抓取范围、投放点、夹爪、每类放哪一格、手眼标定、识别、模拟托盘
//   gantry.yaml  下位机连接、行程、平移高度
//   camera.yaml  相机

#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/control/config.hpp"
#include "vision/control/gantry.hpp"
#include "vision/control/sim.hpp"
#include "vision/core/config.hpp"
#include "vision/core/frame_io.hpp"
#include "vision/detector/detector.hpp"
#include "vision/pipeline/capture_pipeline.hpp"
#include "vision/task/eye.hpp"
#include "vision/task/hand_eye.hpp"
#include "vision/task/identity.hpp"
#include "vision/task/sorter.hpp"
#include "vision/task/wrist_eye.hpp"
#include "hmi_bridge.hpp"
#include "watch.hpp"

namespace {

using namespace vision;

std::atomic<control::Gantry*> g_gantry{nullptr};
std::atomic<picker::HmiBridge*> g_hmi{nullptr};
std::atomic<bool> g_interrupted{false};  ///< 按过 Ctrl+C
std::atomic<bool> g_watch{false};        ///< --watch: 第一次 Ctrl+C 让它自己收尾退出

/// 龙门连上之后才能急停: 构造时登记, 析构时 (龙门对象销毁之前) 撤销
struct EstopTarget {
  explicit EstopTarget(control::Gantry& g) { g_gantry = &g; }
  ~EstopTarget() { g_gantry = nullptr; }
};

/// Ctrl+C: 第一次急停 (分拣流程会因为动作被中止而退出), 第二次直接退出
void signal_thread(sigset_t set) {
  bool stopped = false;
  while (true) {
    int sig = 0;
    if (sigwait(&set, &sig) != 0) continue;
    const bool first = !g_interrupted.exchange(true);
    if (g_watch && first) continue;  // 常驻视觉: 自己关相机、标记退出
    control::Gantry* g = g_gantry.load();
    if (g && !stopped) {
      stopped = true;
      try {
        g->stop();
        std::fprintf(stderr, "\n[急停已发送, 再按一次 Ctrl+C 直接退出]\n");
      } catch (const std::exception& e) {
        std::fprintf(stderr, "\n[急停失败: %s]\n", e.what());
      }
      continue;
    }
    if (picker::HmiBridge* h = g_hmi.load()) {
      h->stopped("Ctrl+C 两次, 直接退出了");
      h->board().exited();
    }
    std::_Exit(130);
  }
}

/// 一边分拣一边把相机画面存成一张张 JPEG (和识别共用采集流水线, 各取各的最新帧)
class Recorder {
 public:
  Recorder(CapturePipeline& pipeline, std::filesystem::path dir) : pipeline_(pipeline), dir_(std::move(dir)) {
    std::filesystem::create_directories(dir_);
    thread_ = std::thread([this] { loop(); });
  }
  ~Recorder() {
    stop_ = true;
    thread_.join();
    std::fprintf(stderr, "录像: %d 帧存在 %s\n", count_, dir_.c_str());
  }

 private:
  void loop() {
    using namespace std::chrono;
    const auto t0 = steady_clock::now();
    auto next = t0;
    std::uint64_t seq = 0;
    Frame f;
    while (!stop_) {
      if (!pipeline_.wait_frame(f, seq, 200)) continue;
      const auto now = steady_clock::now();
      if (now < next) continue;
      next += milliseconds(100);  // 每秒 10 帧
      if (next < now) next = now + milliseconds(100);
      cv::Mat small;
      cv::resize(f.image, small, cv::Size(960, 540), 0, 0, cv::INTER_AREA);
      f = Frame{};  // 尽早还掉流水线的缓冲区
      char text[32];
      std::snprintf(text, sizeof text, "%.1f s", duration<double>(now - t0).count());
      cv::putText(small, text, {12, 34}, cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
      cv::putText(small, text, {12, 34}, cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
      char name[16];
      std::snprintf(name, sizeof name, "%05d.jpg", count_++);
      cv::imwrite((dir_ / name).string(), small, {cv::IMWRITE_JPEG_QUALITY, 85});
    }
  }

  CapturePipeline& pipeline_;
  std::filesystem::path dir_;
  std::atomic<bool> stop_{false};
  int count_ = 0;
  std::thread thread_;
};

void usage(const char* argv0) {
  std::cout << "用法: " << argv0 << " [--sim] [--dry-run] [--watch] [--compete] [--load 图片] [-n 块数] [--record 目录] [-C 配置目录]\n"
            << "  --sim       模拟下位机 + 模拟托盘, 不需要硬件\n"
            << "  --dry-run   只看一眼, 打印打算怎么抓, 龙门不动\n"
            << "  --watch     常驻视觉进程: 一直看, 结果写到屏幕和 /dev/shm/vision_watch, 龙门不动\n"
            << "  --load F    不开相机, 对存下的一帧 (F, F_depth.png, F.yml) 打印打算怎么抓 (可以给好几次)\n"
            << "  --compete   分组模式: 先拍静态画面认好每块积木、定好每组放哪一格, 按回车开始按组分拣\n"
            << "  -n N        最多抓 N 块\n"
            << "  --record DIR  分拣时把相机画面存成 DIR/00000.jpg ... (每秒 10 帧)\n"
            << "  -C DIR      配置目录 (默认 <程序目录>/../config)\n"
            << "Ctrl+C = 急停\n";
}

/// picker.yaml 的 sim 一节: 模拟下位机的设置和托盘上的积木
std::unique_ptr<control::SimGantry> make_sim(const cv::FileNode& node, const task::SorterConfig& cfg,
                                             const control::Position& travel,
                                             std::unique_ptr<control::ITransport>& link) {
  control::SimConfig sc;
  sc.travel = travel;
  sc.table_z = cfg.table_z;
  sc.drop = cfg.drop;
  sc.xy_speed = cfg.mpc_limits.xy_vel;
  sc.z_speed = cfg.mpc_limits.z_vel;
  sc.belt_speed = cfg.mpc_limits.xy_vel * (158.0 / 150.0);
  sc.move_xy_accel = cfg.mpc_limits.xy_acc;
  sc.move_z_accel = cfg.mpc_limits.z_acc;
  sc.xy_accel = std::max(sc.xy_accel, cfg.mpc_limits.xy_acc * 3.0);
  sc.z_accel = std::max(sc.z_accel, cfg.mpc_limits.z_acc * 3.0);
  sc.time_scale = read_or<double>(node["time_scale"], 1.0);
  sc.calib_s = read_or<double>(node["calib_s"], sc.calib_s);
  auto setup = control::make_sim_gantry(sc);
  for (const auto& o : node["objects"]) {
    setup.sim->add_object(read_or<double>(o["x"], 0), read_or<double>(o["y"], 0), read_or<double>(o["height"], 0),
                          read_or<std::string>(o["label"], ""), read_or<double>(o["size"], 20));
  }
  link = std::move(setup.link);
  return std::move(setup.sim);
}

void print_plan(const task::SorterConfig& cfg, task::IEye& eye) {
  const std::vector<task::Target> seen = eye.look();
  const std::vector<task::Obstacle> obstacles = eye.obstacles();
  const task::Plan p = task::plan(cfg, seen, cfg.bins, obstacles);
  // 离线分析用: VISION_PLAN_DUMP=文件 时把看到的积木 (轮廓、棱)、障碍点、计划写成纯文本
  if (const char* dump = std::getenv("VISION_PLAN_DUMP"); dump && *dump) {
    if (FILE* f = std::fopen(dump, "w")) {
      picker::write_plan_dump(f, cfg, seen, obstacles, p);
      std::fclose(f);
    }
  }
  std::printf("看到 %zu 块积木 (还有 %zu 个墙、凸起上的点), 能抓 %zu 块 (按先后)\n", seen.size(), obstacles.size(),
              p.steps.size());
  for (std::size_t i = 0; i < p.steps.size(); ++i) {
    const auto& s = p.steps[i];
    char rbuf[192] = "";
    if (s.roll >= 0) std::snprintf(rbuf, sizeof rbuf, " R=%.0f°", s.roll);
    if (s.open_pulse > 0) {
      const std::size_t n = std::strlen(rbuf);
      std::snprintf(rbuf + n, sizeof rbuf - n, " 张开 %.0f mm", s.open_gap);
    }
    if (s.aim_x != 0 || s.aim_y != 0) {
      const std::size_t n = std::strlen(rbuf);
      std::snprintf(rbuf + n, sizeof rbuf - n, " 偏开 (%+.1f, %+.1f)", s.aim_x, s.aim_y);
    }
    char what[96];
    if (s.drag()) {
      std::snprintf(what, sizeof what, "拖: 夹住一边贴着底面挪 (%+.1f, %+.1f) 再看", s.drag_x, s.drag_y);
    } else {
      std::snprintf(what, sizeof what, "放进第 %d 格", s.bin.slot);
    }
    std::printf("  %zu. %-18s 顶面 (%6.1f, %6.1f, %6.1f)  夹: 下到 Z %.1f%s%s  %s%s%s\n", i + 1, s.target.label.c_str(),
                s.target.top.x, s.target.top.y, s.target.top.z, s.grip_z, rbuf, s.regrasp ? " (斜着, 夹两次)" : "", what,
                s.frees ? "  (挡着旁边的, 先抓)" : "", s.crowded ? "  (手指会碰到旁边的, 排后面)" : "");
  }
  for (const auto& k : p.skipped) {
    std::printf("  不抓 %-15s 顶面 (%6.1f, %6.1f, %6.1f)  %s\n", k.target.label.empty() ? "?" : k.target.label.c_str(),
                k.target.top.x, k.target.top.y, k.target.top.z, k.reason.c_str());
  }
}

/// 龙门停稳以后拍的一帧 (等 settle_ms, 拍摄时间在那之后的才要)
Frame settled_frame(CapturePipeline& pipeline, int settle_ms) {
  using Clock = std::chrono::steady_clock;
  const auto settled = Clock::now() + std::chrono::milliseconds(settle_ms);
  const auto deadline = settled + std::chrono::milliseconds(3000);
  std::uint64_t seq = 0;
  Frame f;
  while (Clock::now() < deadline) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if (!pipeline.wait_frame(f, seq, static_cast<int>(std::max<long long>(1, left)))) continue;
    const auto shot = f.capture_timestamp != Clock::time_point{} ? f.capture_timestamp : f.host_timestamp;
    if (shot >= settled) return f;
  }
  throw std::runtime_error("等不到相机的新画面");
}

/// 跑 tools/identity_plan.py (几十秒), 一行行转给终端和屏幕。失败抛 std::runtime_error
void run_identity(const std::filesystem::path& tools, const std::filesystem::path& frame,
                  const std::filesystem::path& out, const control::Position& gantry_at,
                  const std::filesystem::path& prev, picker::HmiBridge* screen,
                  const std::filesystem::path& side = {}) {
  char pos[96];
  std::snprintf(pos, sizeof pos, " --gripper %.1f %.1f %.1f", gantry_at.x, gantry_at.y, gantry_at.z);
  std::string cmd = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u '" + (tools / "identity_plan.py").string() +
                    "' '" + frame.string() + "' --out '" + out.string() + "'" + pos;
  if (!side.empty()) cmd += " --side '" + side.string() + "'";
  if (!prev.empty()) cmd += " --prev '" + prev.string() + "'";
  cmd += " 2>&1";
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) throw std::runtime_error("起不来 identity_plan.py");
  char line[512];
  while (std::fgets(line, sizeof line, p)) {
    std::fputs(line, stdout);
    std::fflush(stdout);
    std::string text(line);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    if (screen && !text.empty()) screen->event(hmi::Level::Info, text);
  }
  const int rc = pclose(p);
  if (rc != 0) throw std::runtime_error("认积木 (identity_plan.py) 失败, 返回 " + std::to_string(rc));
}

/// 等开始信号: 终端里按回车, 或者 go_file 出现 (远程 touch 一下)。标准输入关了就只等文件
void wait_go(const std::filesystem::path& go_file, const std::atomic<bool>& interrupted) {
  bool use_stdin = true;
  while (!interrupted) {
    if (std::filesystem::exists(go_file)) return;
    if (use_stdin) {
      pollfd pfd{0, POLLIN, 0};
      if (poll(&pfd, 1, 100) > 0) {
        char buf[256];
        const ssize_t n = read(0, buf, sizeof buf);
        if (n > 0) return;
        use_stdin = false;  // 标准输入关了 (不是从终端起的)
      }
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
}

void print_identity(const task::Identity& id) {
  std::printf("认好了 (%.0f 秒), 预计 %d 分:\n", id.seconds(), id.score());
  for (const auto& g : id.groups()) {
    if (g.slot > 0) {
      std::printf("  第 %d 格: %s x %d%s\n", g.slot, g.label.c_str(), g.count, g.unsure ? " (说不准, 单独放)" : "");
    } else {
      std::printf("  不放: %s x %d\n", g.label.c_str(), g.count);
    }
  }
  for (const auto& b : id.blocks()) {
    if (!b.why.empty()) std::printf("  (%.0f, %.0f) %s: %s\n", b.x, b.y, b.desc.c_str(), b.why.c_str());
  }
  std::fflush(stdout);
}

void print_report(const task::SortReport& r, double seconds) {
  std::printf("\n分拣结束: %s\n  放好 %d 块, 没夹到 %d 次, 用时 %.1f 秒\n", r.stop_reason.c_str(), r.picked, r.missed,
              seconds);
  for (const auto& b : r.bins) {
    const auto it = r.per_label.find(b.label);
    std::printf("  第 %d 格: %-18s %d 块\n", b.slot, b.label.c_str(), it == r.per_label.end() ? 0 : it->second);
  }
  for (const auto& k : r.left) {
    std::printf("  剩下 %-15s 顶面 (%6.1f, %6.1f)  %s\n", k.target.label.empty() ? "?" : k.target.label.c_str(),
                k.target.top.x, k.target.top.y, k.reason.c_str());
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool use_sim = false;
  bool dry_run = false;
  bool watch = false;
  bool compete = false;
  std::vector<std::filesystem::path> frames;  // --load
  int max_picks = -1;
  std::filesystem::path record;
  std::filesystem::path dir = default_config_path("picker.yaml").parent_path();
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << arg << " 后面缺少参数\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--sim") use_sim = true;
    else if (arg == "--dry-run") dry_run = true;
    else if (arg == "--watch") watch = true, g_watch = true;
    else if (arg == "--compete") compete = true;
    else if (arg == "--load") frames.emplace_back(value()), dry_run = true;
    else if (arg == "-n") max_picks = std::atoi(value().c_str());
    else if (arg == "--record") record = value();
    else if (arg == "-C") dir = value();
    else if (arg == "-h" || arg == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      std::cerr << "不认识的参数: " << arg << "\n";
      usage(argv[0]);
      return 2;
    }
  }

  // Ctrl+C 交给专门的线程处理 (信号处理函数里不能安全地发串口命令)
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGINT);
  sigaddset(&set, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &set, nullptr);
  std::thread(signal_thread, set).detach();

  // 跟常驻视觉进程借的相机和状态板: 最后还 (在 screen 和相机都关掉以后)
  std::unique_ptr<picker::WatchLoan> loan;
  // 状态板 (屏幕上的界面): 只在真的分拣时写。出错时 catch 里还要用, 放在 try 外面
  std::unique_ptr<picker::HmiBridge> screen;
  struct HmiTarget {
    ~HmiTarget() { g_hmi = nullptr; }
  } hmi_target;
  try {
    // ---- 配置 ----
    const auto picker_fs = open_config(dir / "picker.yaml");
    const auto gantry_fs = open_config(dir / "gantry.yaml");
    const auto gantry_cfg = control::GantryConfig::from_yaml(gantry_fs["gantry"], gantry_fs["pick"]);
    auto sort_cfg = task::SorterConfig::from_yaml(picker_fs["task"], picker_fs["bins"], gantry_cfg.options.box_slots);
    sort_cfg.pick = gantry_cfg.pick;
    sort_cfg.travel = gantry_cfg.options.travel;
    if (max_picks >= 0) sort_cfg.max_picks = max_picks;
    if (compete && (use_sim || (dry_run && frames.empty()))) {
      std::cerr << "--compete 要真相机和真龙门 (不能和 --sim / --dry-run 一起用; 和 --load 一起 = 离线检查认积木和计划)\n";
      return 2;
    }
    if (watch) {
      // --watch 纯双摄相机服务 + Python 3D 识别 (ident.txt) 状态板桥接, 不再加载旧 C++ 2D 识别器/YOLO
      picker::WatchSetup w{dir, sort_cfg, gantry_cfg.options, read_or<int>(picker_fs["task"]["settle_ms"], 150)};
      return picker::run_watch(w, g_interrupted);
    }
    // 要用相机或者状态板 (除了 --load): 先跟常驻视觉进程借
    if (frames.empty() && !(use_sim && dry_run)) loan = std::make_unique<picker::WatchLoan>();
    if (!dry_run) {
      screen = std::make_unique<picker::HmiBridge>(use_sim, sort_cfg, gantry_cfg.options);
      g_hmi = screen.get();
    }

    // ---- 眼睛 + 到龙门的链路: 真的或模拟的, 后面的代码不区分 ----
    std::unique_ptr<picker::HmiCameraPauseGuard> pause_hmi;  // --dry-run 时最后释放 (关完相机再还给 hmi)
    std::unique_ptr<control::SimGantry> sim;
    std::unique_ptr<CapturePipeline> pipeline;
    std::unique_ptr<detector::IDetector> detector;
    std::unique_ptr<task::IEye> eye;
    std::unique_ptr<control::ITransport> link;
    std::unique_ptr<picker::CameraPreview> preview;      // 要在 pipeline 之前销毁
    std::unique_ptr<task::WristCamera> wrist_cam;        // 共享腕部采集: 同时供视觉伺服、夹后判空和 HMI 预览; 要在 screen 之前销毁
    std::unique_ptr<picker::WristPreview> wrist_preview; // 仅在没有 wrist_camera.yaml 时兜底预览
    if (use_sim) {
      sim = make_sim(picker_fs["sim"], sort_cfg, gantry_cfg.options.travel, link);
      eye = task::make_sim_eye(*sim);
    } else {
      // 标定和识别的配置先检查, 有问题马上报错, 不用等相机打开
      const auto hand_eye = task::HandEye::from_yaml(picker_fs["hand_eye"]);
      detector = detector::make_detector(picker_fs["detector"]);
      if (!frames.empty()) {
        for (const auto& f : frames) {
          std::printf("%s:\n", f.c_str());
          auto frame_eye = task::make_frame_eye(load_frame(f), *detector, hand_eye);
          if (compete) {
            // 离线检查分组流程: 这一帧当静态画面认积木 (龙门当成停在 park), 再按身份分组打印计划
            const std::filesystem::path out = "/tmp/compete/offline.json";
            std::filesystem::create_directories(out.parent_path());
            run_identity(dir.parent_path() / "tools", f, out, sort_cfg.park, {}, nullptr);
            task::Identity identity = task::Identity::load(out);
            print_identity(identity);
            task::Identity* current = &identity;
            task::IdentityEye id_eye(*frame_eye, current);
            auto cfg = sort_cfg;
            cfg.bins = task::Bins(identity.bins(), sort_cfg.bins.slots());
            print_plan(cfg, id_eye);
            continue;
          }
          print_plan(sort_cfg, *frame_eye);
        }
        return 0;
      }
      if (screen) {
        screen->starting("打开相机");
        picker::wait_hmi_release_cameras(2000);
      } else {
        pause_hmi = std::make_unique<picker::HmiCameraPauseGuard>(2000);
      }
      const auto camera_fs = open_config(dir / "camera.yaml");
      pipeline = CapturePipeline::create(CameraConfig::from_yaml(camera_fs["camera"]),
                                         PipelineConfig::from_yaml(camera_fs["pipeline"]));
      pipeline->start();
      task::CameraEyeOptions eye_opt;
      eye_opt.settle_ms = read_or<int>(picker_fs["task"]["settle_ms"], eye_opt.settle_ms);
      eye = task::make_camera_eye(*pipeline, *detector, hand_eye, eye_opt);
      if (screen) {
        preview = std::make_unique<picker::CameraPreview>(*screen, *pipeline);
      }
      if (!dry_run) {
        const auto wrist_path = dir / "wrist_camera.yaml";
        if (std::filesystem::exists(wrist_path)) {
          const auto wrist_fs = open_config(wrist_path);
          auto wrist_cfg = task::WristCameraConfig::from_yaml(wrist_fs["camera"], wrist_fs["extrinsics"], wrist_fs["fixed"]);
          task::WristCamera::PreviewCallback cb;
          if (screen && screen->board().ok()) {
            cb = [s = screen.get()](const cv::Mat& bgr) {
              if (bgr.type() == CV_8UC3) s->board().wrist_image(bgr.data, bgr.cols, bgr.rows, bgr.step);
            };
          }
          const bool has_ext = wrist_cfg.has_extrinsics;
          const bool fixed_mode = wrist_cfg.is_fixed;
          const double fixed_err = wrist_cfg.fixed_error_px;
          wrist_cam = std::make_unique<task::WristCamera>(std::move(wrist_cfg), std::move(cb), hmi::kImageMaxWidth,
                                                          hmi::kImageMaxHeight);
          if (detector) wrist_cam->set_shape_classifier(detector->shape_classifier());
          if (has_ext) {
            if (fixed_mode) {
              std::fprintf(stderr, "[侧边相机] 已加载 %s 固定外参 (标定误差 %.2f px)\n", wrist_path.c_str(), fixed_err);
            } else {
              std::fprintf(stderr, "[腕部视觉伺服] 已加载 %s 外参 (实时精修=%s, 夹后判空=%s)\n", wrist_path.c_str(),
                           sort_cfg.wrist_servo.enabled ? "开" : "关", sort_cfg.wrist_servo.check_grasp ? "开" : "关");
            }
          }
        } else if (screen) {
          wrist_preview = std::make_unique<picker::WristPreview>(*screen);
        }
        if (screen) screen->starting("连接下位机 " + gantry_cfg.device);
        link = control::open_serial(gantry_cfg.device, gantry_cfg.baud);
      }
    }

    if (dry_run) {
      print_plan(sort_cfg, *eye);
      return 0;
    }

    // ---- 龙门 ----
    control::Gantry gantry(std::move(link), gantry_cfg.options);
    const control::GantryStatus st = gantry.status();
    std::printf("已连接 %s: 下位机%s\n", gantry.describe().c_str(), control::to_string(st.state));
    std::fflush(stdout);  // 后面的日志走 stderr, 先把这行刷出去, 免得顺序乱
    EstopTarget estop(gantry);
    screen->event(hmi::Level::Info, "已连接 " + gantry.describe() + ": 下位机" + control::to_string(st.state));
    picker::GantryWatch watch(*screen, gantry);  // 要在 gantry 之前销毁

    // ---- 分拣 ----
    std::unique_ptr<Recorder> recorder;
    if (compete) {
      namespace fs = std::filesystem;
      using Clock = std::chrono::steady_clock;
      const fs::path run_dir = "/tmp/compete";
      fs::create_directories(run_dir);
      const fs::path tools = dir.parent_path() / "tools";
      const int settle = read_or<int>(picker_fs["task"]["settle_ms"], 150);
      task::Identity identity;
      task::Identity* current = nullptr;
      task::IdentityEye id_eye(*eye, current);
      {
        screen->starting("等下位机就绪, 回停靠点");
        task::Sorter prep(gantry, id_eye, sort_cfg);
        prep.prepare();
      }
      screen->starting("拍静态画面, 认每块积木 (几十秒)");
      fs::path plan_path = run_dir / "plan.json";
      save_frame(settled_frame(*pipeline, settle), run_dir / "static.png");
      fs::path static_side;
      if (wrist_cam) {
        cv::Mat sbgr;
        if (wrist_cam->grab_latest(sbgr) && cv::imwrite((run_dir / "static_side.png").string(), sbgr)) {
          static_side = run_dir / "static_side.png";
        }
      }
      run_identity(tools, run_dir / "static.png", plan_path, gantry.status().position, {}, screen.get(), static_side);
      identity = task::Identity::load(plan_path);
      current = &identity;
      print_identity(identity);
      screen->event(hmi::Level::Info, "认好了, 预计 " + std::to_string(identity.score()) + " 分。等开始 (回车)");
      const fs::path go_file = run_dir / "go";
      fs::remove(go_file);
      std::printf("\n准备好了。确认开始后按回车 (或者 touch %s), 马上开始抓...\n", go_file.c_str());
      std::fflush(stdout);
      wait_go(go_file, g_interrupted);
      if (g_interrupted) return 130;
      const auto t0 = Clock::now();
      if (!record.empty()) recorder = std::make_unique<Recorder>(*pipeline, record);
      task::SortReport report;
      auto base_observer = screen->observer();
      for (int round = 0; round < 3; ++round) {
        auto cfg = sort_cfg;
        cfg.bins = task::Bins(identity.bins(), sort_cfg.bins.slots());
        task::Sorter sorter(gantry, id_eye, cfg);
        sorter.set_observer([&current, base_observer](const task::SortProgress& p) {
          if (p.stage == task::SortProgress::Stage::Dropped && p.step && current) current->take(p.step->target);
          if (base_observer) base_observer(p);
        });
        if (wrist_cam) sorter.set_wrist_eye(wrist_cam.get());
        const task::SortReport r = sorter.run();
        report.picked += r.picked;
        report.missed += r.missed;
        report.dragged += r.dragged;
        for (const auto& [k, v] : r.per_label) report.per_label[k] += v;
        report.bins = r.bins;
        report.left = r.left;
        report.stop_reason = r.stop_reason;
        report.too_many_misses = r.too_many_misses;
        const double used = std::chrono::duration<double>(Clock::now() - t0).count();
        print_report(r, used);
        // 还有不认识的 (新露出来的、被碰动的): 再认一次接着放。认一次几十秒, 快到 3 分钟就不认了
        const auto unknown = std::count_if(r.left.begin(), r.left.end(), [](const task::Skip& k) {
          return k.target.label.empty() && k.target.visible;
        });
        if (r.too_many_misses || unknown == 0 || used > 120) break;
        std::printf("还有 %ld 块不认识, 再认一次 (已经用了 %.0f 秒)\n", static_cast<long>(unknown), used);
        screen->event(hmi::Level::Info, "还有 " + std::to_string(unknown) + " 块不认识, 再认一次");
        const fs::path frame = run_dir / ("round" + std::to_string(round + 1) + ".png");
        const fs::path next = run_dir / ("plan" + std::to_string(round + 1) + ".json");
        save_frame(settled_frame(*pipeline, settle), frame);
        fs::path round_side;
        if (wrist_cam) {
          cv::Mat sbgr;
          const fs::path sp = run_dir / ("round" + std::to_string(round + 1) + "_side.png");
          if (wrist_cam->grab_latest(sbgr) && cv::imwrite(sp.string(), sbgr)) round_side = sp;
        }
        run_identity(tools, frame, next, gantry.status().position, plan_path, screen.get(), round_side);
        identity = task::Identity::load(next);
        plan_path = next;
        print_identity(identity);
      }
      const double total = std::chrono::duration<double>(Clock::now() - t0).count();
      std::printf("\n分拣结束: 放好 %d 块, 没夹到 %d 次, 用时 %.1f 秒\n", report.picked, report.missed, total);
      screen->finished(report);
      return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    task::Sorter sorter(gantry, *eye, sort_cfg);
    sorter.set_observer(screen->observer());
    if (wrist_cam) sorter.set_wrist_eye(wrist_cam.get());
    const task::SortReport report = sorter.run();
    print_report(report, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    screen->finished(report);
    return 0;
  } catch (const control::GantryError& e) {
    std::fprintf(stderr, "龙门出错: %s\n", e.what());
    if (screen) {
      if (g_interrupted) screen->stopped("Ctrl+C 急停了");
      else screen->failed(e);
    }
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "出错: %s\n", e.what());
    if (screen) screen->failed(e.what());
    return 1;
  }
}
