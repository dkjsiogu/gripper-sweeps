// hmi: Jetson 屏幕全屏的工作界面。开机进桌面后自动启动 (jetson/setup_hmi.sh)。页面见 ui.hpp。
//
// 只有一页 (干活时看的): 顶视相机 + 侧边相机 + 托盘上看到的 + 槽位表 (+ 夹爪分拣时的下位机), 没有待机页, 不显示系统信息。
//   - picker 真机运行时: 它占着两路相机, hmi 显示它写到状态板 (/dev/shm/vision_hmi) 的画面
//     (顶视画面叠上识别的积木、抓取顺序) 和状态
//   - 没有任务程序占相机时: hmi 自己开顶视和夹爪相机实时显示 (~18 fps), 其余是上次运行留下的;
//     picker 一启动 hmi 就让出相机 (< 100 ms)
//
//   hmi                    全屏 (开机自启动用这个)
//   hmi --window           普通窗口 1024x600
//   hmi --no-live-cam      不直连物理相机 (只看状态板)
//   hmi --demo             自己往状态板写一段假的分拣过程
//   hmi --demo-only        只写假的分拣过程, 不开窗口
//   hmi --snapshot DIR     不开窗口, 把几个假场景画成 DIR/*.png 就退出 (--size WxH 换画布大小, 默认 1024x600)
//   hmi --fonts F          字体文件 (默认 <程序目录>/../share/hmi/fonts.bin)
//   hmi --board NAME       状态板的名字 (默认 /vision_hmi)
//   hmi --slots FILE       槽位表 (tools/slots.py 写的; 默认 <程序目录>/../state/slots.txt), 每 0.5 秒看一次变没变
//   hmi --records FILE     分拣记录 (tools/records.py 写的; 默认 <程序目录>/../state/records.tsv): 有这个文件就显示记录页,
//                          画出最新一条后把序号写进同目录 records.ack (分拣程序等它才分下一件)

#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "demo.hpp"
#include "ui.hpp"
#include "vision/hmi/board.hpp"
#include "vision/hmi/png.hpp"
#include "vision/hmi/records.hpp"
#include "vision/hmi/slots.hpp"
#ifdef VISION_HMI_WINDOW
#include "vision/hmi/window.hpp"
#endif
#ifdef VISION_HMI_LIVE_CAM
#include <opencv2/imgcodecs.hpp>

#include "live_cameras.hpp"
#endif

namespace {

using namespace vision::hmi;
namespace fs = std::filesystem;

volatile sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

/// <程序目录>/.. (部署目录 ~/vision)
fs::path default_root() {
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  return ec ? fs::current_path() : exe.parent_path().parent_path();
}

/// <程序目录>/../state/slots.txt (和 tools/slots.py 一样: 部署目录 ~/vision 下的 state/)
std::string default_slots() {
  return (default_root() / "state" / "slots.txt").string();
}

std::string default_records() {
  return (default_root() / "state" / "records.tsv").string();
}

/// 货物图片: PPM 直接读; 有 OpenCV 时 (Jetson) jpg / png / bmp / tif / webp 等格式也能放
bool load_picture(const fs::path& path, Picture& out) {
  if (load_ppm(path.string(), out)) return true;
#ifdef VISION_HMI_LIVE_CAM
  const cv::Mat m = cv::imread(path.string(), cv::IMREAD_COLOR);
  if (m.empty() || m.cols > 4096 || m.rows > 4096) return false;
  out.width = m.cols;
  out.height = m.rows;
  out.bgr.resize(static_cast<std::size_t>(m.cols) * m.rows * 3);
  for (int y = 0; y < m.rows; ++y)
    std::memcpy(out.bgr.data() + static_cast<std::size_t>(y) * m.cols * 3, m.ptr(y), static_cast<std::size_t>(m.cols) * 3);
  return true;
#else
  return false;
#endif
}

/// 分拣记录文件的内容和图片 (图片按路径 + 修改时间缓存)
class RecordStore {
 public:
  explicit RecordStore(fs::path table) : table_(std::move(table)) {}

  /// 文件变了 (出现、改了、删了) 返回 true
  bool refresh() {
    std::error_code ec;
    const bool exists = fs::exists(table_, ec);
    const auto mt = exists ? fs::last_write_time(table_, ec) : fs::file_time_type{};
    if (exists == exists_ && mt == mtime_) return false;
    exists_ = exists;
    mtime_ = mt;
    rows_.clear();
    if (!exists) {
      cache_.clear();
      return true;
    }
    for (RecordEntry& e : read_records_file(table_.string())) {
      const Picture* pic = e.image.empty() ? nullptr : picture(table_.parent_path() / e.image);
      rows_.push_back({std::move(e), pic});
    }
    unacked_ = !rows_.empty();
    return true;
  }
  const std::vector<RecordRow>* rows() const { return exists_ ? &rows_ : nullptr; }
  /// 最新一条画出来以后调: 写确认文件
  void displayed() {
    if (unacked_ && write_ack((table_.parent_path() / "records.ack").string(), rows_.back().entry.seq)) unacked_ = false;
  }

 private:
  const Picture* picture(const fs::path& path) {
    std::error_code ec;
    const auto mt = fs::last_write_time(path, ec);
    if (ec) return nullptr;
    auto it = cache_.find(path.string());
    if (it != cache_.end() && it->second.first == mt) return it->second.second.get();
    auto pic = std::make_unique<Picture>();
    if (!load_picture(path, *pic)) return nullptr;
    const Picture* p = pic.get();
    cache_[path.string()] = {mt, std::move(pic)};
    return p;
  }

  fs::path table_;
  bool exists_ = false, unacked_ = false;
  fs::file_time_type mtime_{};
  std::vector<RecordRow> rows_;
  std::map<std::string, std::pair<fs::file_time_type, std::unique_ptr<Picture>>> cache_;
};

#ifdef VISION_HMI_WINDOW
/// 屏幕只给开机常驻的拉回程序 (tools/pull_run.py --standby, bin/hmi-session 起的, 生命周期见它的 daemon()) 发两个命令:
///   开始 = 写 /tmp/pull_run/go          待命 -> 拉 -> 回起点角、松储物盒 -> 待命
///   重置 = 给它发 SIGINT               不管在干什么: 在拉就 STOP -> 清格子表、没标定就 CALIB、回起点角、松储物盒 -> 待命
/// 它在干什么看 /tmp/pull_run/state ("pid 阶段 进入阶段的时刻ms"), 结果和过程提示看 /tmp/pull_run/hmi_hint.txt。
/// 屏幕自己不起任何进程 (11-27 以前: 屏幕起 pull_run / hmi_reset, 和常驻的抢相机、抢串口, 开始键一直 "运行中")
class TaskController {
 public:
  using Clock = std::chrono::steady_clock;

  struct Daemon {
    pid_t pid = -1;          ///< -1: 没在运行
    std::string phase;       ///< starting / waiting / standby / running / resetting
    long long since_ms = 0;  ///< 进入这个阶段的时刻 (unix ms)
  };

  TaskState state() const {
    const Daemon d = read_daemon();
    if (d.phase == "resetting") return TaskState::Resetting;
    if (d.phase == "running") return TaskState::Running;
    return TaskState::Idle;
  }

  std::string hint(Clock::time_point now) const {
    const Daemon d = read_daemon();
    if (d.phase == "running") {
      char buf[64];
      std::snprintf(buf, sizeof buf, "自动分拣中 (%llds)", std::max(0LL, (unix_ms() - d.since_ms) / 1000));
      return buf;
    }
    if (!hint_.empty() && now < hint_until_) return hint_;
    if (d.phase == "resetting") return "正在重置…";
    if (d.pid < 0) return "拉回程序没在运行";
    if (d.phase == "starting") return "拉回程序启动中…";
    if (d.phase == "waiting") return "终端里开的拉回程序在跑";
    return {};
  }

  bool trigger_start(Clock::time_point now) {
    if (debounced(now)) return false;
    const Daemon d = read_daemon();
    if (d.pid < 0) {
      set_hint("拉回程序没在运行, 等它起来再按", now, 3);
    } else if (d.phase == "running") {
      set_hint("已经在拉了", now, 2);
    } else if (d.phase == "resetting") {
      set_hint("正在重置, 好了再按开始", now, 2);
    } else if (d.phase != "standby") {
      set_hint("拉回程序还没准备好, 稍等", now, 2);
    } else {
      std::ofstream go("/tmp/pull_run/go");
      set_hint("开始", now, 2);
      std::fprintf(stderr, "hmi: 开始 (拉回程序 %d)\n", static_cast<int>(d.pid));
    }
    return true;
  }

  bool trigger_reset(Clock::time_point now) {
    if (debounced(now)) return false;
    const Daemon d = read_daemon();
    if (d.pid < 0) {
      set_hint("拉回程序没在运行", now, 3);
    } else if (d.phase == "resetting") {
      return false;
    } else if (d.phase == "starting") {  // 还在加载: 这时 SIGINT 会把它打死 (hmi-session 3 秒后重开)
      set_hint("拉回程序启动中, 稍等", now, 2);
    } else {
      kill(d.pid, SIGINT);
      set_hint("正在重置…", now, 5);
      std::fprintf(stderr, "hmi: 重置 (拉回程序 %d)\n", static_cast<int>(d.pid));
    }
    return true;
  }

  /// 每帧调: 提示文件变了就显示 30 秒; 阶段变了 (开始 / 拉完 / 重置完) 重画并重读槽位表; 在拉时每秒重画计时。
  /// 返回 {是否需要重绘, 是否需要立刻重载 slots.txt}
  std::pair<bool, bool> poll(Clock::time_point now) {
    bool dirty = false;
    bool reload_slots = false;
    std::error_code ec;
    const auto mt = fs::last_write_time("/tmp/pull_run/hmi_hint.txt", ec);
    if (ec) {  // 没有这个文件: 之后一出现就是新的
      hint_seen_ = true;
      hint_mtime_ = {};
    } else if (mt != hint_mtime_) {
      const bool first = !hint_seen_;  // 屏幕刚开时已经在的旧提示不显示
      hint_mtime_ = mt;
      hint_seen_ = true;
      const std::string msg = read_first_line("/tmp/pull_run/hmi_hint.txt");
      if (!first && !msg.empty()) {
        set_hint(msg, now, 30);
        dirty = true;
        reload_slots = true;
      }
    }
    const Daemon d = read_daemon();
    const std::string key = std::to_string(d.pid) + " " + d.phase + " " + std::to_string(d.since_ms);
    if (key != last_key_) {
      last_key_ = key;
      dirty = true;
      reload_slots = true;
    }
    if (d.phase == "running" && now - last_tick_ >= std::chrono::seconds(1)) {
      last_tick_ = now;
      dirty = true;
    }
    return {dirty, reload_slots};
  }

 private:
  static long long unix_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
  }

  static Daemon read_daemon() {
    Daemon d;
    std::ifstream f("/tmp/pull_run/state");
    long pid = 0;
    if (!(f >> pid >> d.phase >> d.since_ms) || pid <= 1 || kill(static_cast<pid_t>(pid), 0) != 0) return Daemon{};
    d.pid = static_cast<pid_t>(pid);
    return d;
  }

  static std::string read_first_line(const char* path) {
    std::ifstream f(path);
    std::string line;
    if (!std::getline(f, line)) return {};
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
    return line;
  }

  bool debounced(Clock::time_point now) {
    if (now - last_action_ < std::chrono::milliseconds(350)) return true;
    last_action_ = now;
    return false;
  }

  void set_hint(std::string s, Clock::time_point now, int seconds) {
    hint_ = std::move(s);
    hint_until_ = now + std::chrono::seconds(seconds);
  }

  fs::file_time_type hint_mtime_{};
  bool hint_seen_ = false;
  std::string last_key_;
  Clock::time_point last_tick_{};
  Clock::time_point last_action_{};
  std::string hint_;
  Clock::time_point hint_until_{};
};
#endif

std::string default_fonts() {
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  if (!ec) {
    const fs::path p = exe.parent_path().parent_path() / "share" / "hmi" / "fonts.bin";
    if (fs::exists(p)) return p.string();
  }
#ifdef VISION_HMI_FONTS_BUILD
  return VISION_HMI_FONTS_BUILD;
#else
  return "share/hmi/fonts.bin";
#endif
}

void usage(const char* argv0) {
  std::cout << "用法: " << argv0
            << " [--window] [--no-live-cam] [--demo | --demo-only] [--snapshot DIR [--size WxH]] [--fonts F] [--board NAME]"
               " [--slots FILE] [--records FILE]\n";
}

int snapshot(const FontSet& fonts, const fs::path& dir, int width, int height, const std::string& records) {
  fs::create_directories(dir);
  Ui ui(fonts);
  Canvas canvas(width, height);
  const std::int64_t now = unix_ms_now();
  for (const DemoScene& d : demo_scenes(now)) {
    View v;
    v.state = d.has_state ? &d.state : nullptr;
    v.alive = d.alive;
    v.crashed = d.crashed;
    if (!d.image.empty()) {
      v.image = d.image.data();
      v.image_width = d.image_width;
      v.image_height = d.image_height;
      v.image_age_s = 0.1;
      v.image_from_board = d.image_from_board;
    }
    if (!d.wrist.empty()) {
      v.wrist = d.wrist.data();
      v.wrist_width = d.wrist_width;
      v.wrist_height = d.wrist_height;
      v.wrist_age_s = 0.1;
    }
    v.now_ms = now;
    v.slots = d.slots.empty() ? nullptr : &d.slots;
    const auto t0 = std::chrono::steady_clock::now();
    ui.draw(canvas, v);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const fs::path out = dir / (d.name + ".png");
    write_png(out.string(), canvas);
    std::printf("%s  (画一帧 %.1f ms)\n", out.c_str(), ms);
  }
  if (!records.empty()) {  // 给了记录文件: 再画一张记录页
    RecordStore store(records);
    store.refresh();
    View v;
    v.now_ms = now;
    v.records = store.rows();
    if (!v.records) {
      std::fprintf(stderr, "没有记录文件 %s\n", records.c_str());
      return 1;
    }
    ui.draw(canvas, v);
    const fs::path out = dir / "records.png";
    write_png(out.string(), canvas);
    std::printf("%s  (%zu 条记录)\n", out.c_str(), v.records->size());
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool windowed = false, demo = false, demo_only = false, no_live_cam = false;
  fs::path snapshot_dir;
  int snap_w = Ui::kWidth, snap_h = Ui::kHeight;
  std::string fonts_path = default_fonts(), board = kBoardName, slots_path = default_slots(), records_path;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << a << " 后面缺少参数\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--window") windowed = true;
    else if (a == "--no-live-cam") no_live_cam = true;
    else if (a == "--demo") demo = true;
    else if (a == "--demo-only") demo_only = true;
    else if (a == "--snapshot") snapshot_dir = value();
    else if (a == "--size") {
      const std::string v = value();
      if (std::sscanf(v.c_str(), "%dx%d", &snap_w, &snap_h) != 2 || snap_w < 100 || snap_h < 100 || snap_w > 8000 ||
          snap_h > 8000) {
        std::cerr << "--size 要写成 1440x900 这样\n";
        return 2;
      }
    }
    else if (a == "--fonts") fonts_path = value();
    else if (a == "--board") board = value();
    else if (a == "--slots") slots_path = value();
    else if (a == "--records") records_path = value();
    else if (a == "-h" || a == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      std::cerr << "不认识的参数: " << a << "\n";
      usage(argv[0]);
      return 2;
    }
  }

  try {
    if (demo_only) {
      signal(SIGINT, on_signal);
      signal(SIGTERM, on_signal);
      Publisher pub("picker", board);
      if (!pub.ok()) return 1;
      std::atomic<bool> stop{false};
      std::thread t([&] { run_demo(pub, stop); });
      while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(100));
      stop = true;
      t.join();
      return 0;
    }
    const FontSet fonts = FontSet::load(fonts_path);
    if (!snapshot_dir.empty()) return snapshot(fonts, snapshot_dir, snap_w, snap_h, records_path);
    if (records_path.empty()) records_path = default_records();

#ifndef VISION_HMI_WINDOW
    std::cerr << "编译时没有 X11, 只能 --snapshot\n";
    return 2;
#else
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    std::atomic<bool> demo_stop{false};
    std::unique_ptr<Publisher> demo_pub;
    std::thread demo_thread;
    if (demo) {
      demo_pub = std::make_unique<Publisher>("picker", board);
      demo_thread = std::thread([&] { run_demo(*demo_pub, demo_stop); });
    }

    WindowOptions wo;
    wo.fullscreen = !windowed;
    wo.hide_cursor = false;
    Window win(wo);
    Canvas canvas(win.width(), win.height());
    Ui ui(fonts);
    Reader reader(board);
    TaskController tasks;

#ifdef VISION_HMI_LIVE_CAM
    std::unique_ptr<LiveCameras> live;
    if (!no_live_cam && !demo) live = std::make_unique<LiveCameras>();
#else
    (void)no_live_cam;
#endif

    State state;
    bool have_state = false, last_alive = false;
    std::vector<std::uint8_t> shm_d435, shm_wrist;
    int shm_dw = 0, shm_dh = 0, shm_ww = 0, shm_wh = 0;
    std::uint64_t shm_dseq = 0, shm_wseq = 0, last_version = ~0ull;
    std::int64_t shm_dms = 0, shm_wms = 0;

    std::vector<std::uint8_t> live_d435, live_wrist;
    int live_dw = 0, live_dh = 0, live_ww = 0, live_wh = 0;
#ifdef VISION_HMI_LIVE_CAM
    std::uint64_t live_dseq = 0, live_wseq = 0;
#endif
    std::int64_t live_dms = 0, live_wms = 0;

    RecordStore record_store(records_path);
    record_store.refresh();
    auto last_records = std::chrono::steady_clock::now();

    std::vector<SlotEntry> slots = read_slots_file(slots_path);
    std::error_code slots_ec;
    bool slots_file_exists = fs::exists(slots_path, slots_ec);
    auto last_slots = std::chrono::steady_clock::now();

    auto last_tick = std::chrono::steady_clock::now();
    auto last_draw = last_tick - std::chrono::seconds(1);
    bool dirty = true;
    while (!g_stop && win.pump(16)) {
      const auto now_ev = std::chrono::steady_clock::now();
      for (const InputEvent& ev : win.take_events()) {
        if (ev.type == InputEvent::Type::Key) {
          if (ev.key == ' ') {
            if (tasks.trigger_start(now_ev)) dirty = true;
          } else if (ev.key == 'r') {
            if (tasks.trigger_reset(now_ev)) dirty = true;
          }
        } else if (ev.type == InputEvent::Type::Click) {
          const float cx = static_cast<float>(ev.x), cy = static_cast<float>(ev.y);
          if (ui.start_button().contains(cx, cy)) {
            if (tasks.trigger_start(now_ev)) dirty = true;
          } else if (ui.reset_button().contains(cx, cy)) {
            if (tasks.trigger_reset(now_ev)) dirty = true;
          }
        }
      }
      const auto [task_dirty, reload_slots] = tasks.poll(now_ev);
      if (task_dirty) dirty = true;
      if (reload_slots) last_slots = std::chrono::steady_clock::time_point{};

      const bool damaged = win.damaged();
      if (damaged) dirty = true;
      if (canvas.width() != win.width() || canvas.height() != win.height()) {
        canvas = Canvas(win.width(), win.height());
        dirty = true;
      }
      const std::uint64_t version = reader.version();
      if (version != last_version) {
        last_version = version;
        have_state = reader.read(state);
        dirty = true;
      }
      const bool alive = have_state && reader.alive();
      if (alive != last_alive) dirty = true;
      last_alive = alive;

      // 真机任务程序在运行时让出相机, 改显示它写到状态板的双路画面
      [[maybe_unused]] const bool real_task = alive && std::strcmp(state.mode, "模拟") != 0;
#ifdef VISION_HMI_LIVE_CAM
      if (live) {
        live->set_paused(real_task);
        if (!real_task) {
          if (live->d435(live_d435, live_dw, live_dh, live_dseq, &live_dms)) dirty = true;
          if (live->wrist(live_wrist, live_ww, live_wh, live_wseq, &live_wms)) dirty = true;
        }
      }
#endif
      if (reader.image(shm_d435, shm_dw, shm_dh, shm_dseq, &shm_dms)) dirty = true;
      if (reader.wrist_image(shm_wrist, shm_ww, shm_wh, shm_wseq, &shm_wms)) dirty = true;

      const auto now = std::chrono::steady_clock::now();
      if (now - last_records >= std::chrono::milliseconds(100)) {  // 分拣记录: 分拣程序在等画出来的确认
        last_records = now;
        if (record_store.refresh()) dirty = true;
      }
      if (now - last_slots >= std::chrono::milliseconds(500)) {  // 槽位表是个小文本文件, 读一下很快
        last_slots = now;
        auto fresh = read_slots_file(slots_path);
        std::error_code fresh_slots_ec;
        const bool fresh_slots_file_exists = fs::exists(slots_path, fresh_slots_ec);
        const bool same = fresh.size() == slots.size() &&
                          std::equal(fresh.begin(), fresh.end(), slots.begin(), [](const SlotEntry& a, const SlotEntry& b) {
                            return a.slot == b.slot && a.label == b.label && a.count == b.count;
                          });
        if (!same || fresh_slots_file_exists != slots_file_exists) {
          slots = std::move(fresh);
          slots_file_exists = fresh_slots_file_exists;
          dirty = true;
        }
      }
      if (now - last_tick >= std::chrono::seconds(1)) {  // 时钟、"用时" 每秒走一下
        last_tick = now;
        dirty = true;
      }
      // 实时视频最多 ~18 fps (55 ms), 窗口重画立即刷新
      if (!dirty || (now - last_draw < std::chrono::milliseconds(55) && !damaged)) continue;
      dirty = false;
      last_draw = now;

      View v;
      v.state = have_state ? &state : nullptr;
      v.alive = alive;
      v.crashed = have_state && !alive && reader.pid() != 0;
      v.now_ms = unix_ms_now();
      v.slots = slots_file_exists ? &slots : nullptr;
      v.records = record_store.rows();
      v.task_state = tasks.state();
      v.task_hint = tasks.hint(now);

      // D435i 与夹爪相机: 取时间戳更新的那一路 (picker 启停交接相机的 ~3 秒内保持最后一帧不黑屏、不掉画面)
      const bool has_shm_d = shm_dw > 0 && shm_dh > 0 && shm_dms > 0;
      const bool has_live_d = live_dw > 0 && live_dh > 0 && live_dms > 0;
      const bool use_shm_d = has_shm_d && (!has_live_d || shm_dms >= live_dms);
      if (use_shm_d) {
        v.image = shm_d435.data();
        v.image_width = shm_dw;
        v.image_height = shm_dh;
        v.image_age_s = static_cast<double>(v.now_ms - shm_dms) / 1000.0;
        v.image_from_board = true;
      } else if (has_live_d) {
        v.image = live_d435.data();
        v.image_width = live_dw;
        v.image_height = live_dh;
        v.image_age_s = static_cast<double>(v.now_ms - live_dms) / 1000.0;
      }

      const bool has_shm_w = shm_ww > 0 && shm_wh > 0 && shm_wms > 0;
      const bool has_live_w = live_ww > 0 && live_wh > 0 && live_wms > 0;
      const bool use_shm_w = has_shm_w && (!has_live_w || shm_wms >= live_wms);
      if (use_shm_w) {
        v.wrist = shm_wrist.data();
        v.wrist_width = shm_ww;
        v.wrist_height = shm_wh;
        v.wrist_age_s = static_cast<double>(v.now_ms - shm_wms) / 1000.0;
      } else if (has_live_w) {
        v.wrist = live_wrist.data();
        v.wrist_width = live_ww;
        v.wrist_height = live_wh;
        v.wrist_age_s = static_cast<double>(v.now_ms - live_wms) / 1000.0;
      }

      ui.draw(canvas, v);
      win.show(canvas);
      record_store.displayed();
    }
    demo_stop = true;
    if (demo_thread.joinable()) demo_thread.join();
    return 0;
#endif
  } catch (const std::exception& e) {
    std::fprintf(stderr, "hmi: %s\n", e.what());
    return 1;
  }
}
