#include "hmi_bridge.hpp"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/core/logger.hpp"
#include "vision/hmi/labels.hpp"
#include "vision/pipeline/capture_pipeline.hpp"

namespace vision::picker {
namespace {

using hmi::Level;
using hmi::Phase;
using Stage = task::SortProgress::Stage;

/// 轮廓最多 8 个点 (BlockView::kMaxPoints): 多了就均匀地挑 8 个
template <typename P, typename F>
std::uint8_t copy_outline(const std::vector<P>& in, float (&out)[hmi::BlockView::kMaxPoints][2], F xy) {
  const std::size_t n = in.size(), m = std::min<std::size_t>(n, hmi::BlockView::kMaxPoints);
  for (std::size_t k = 0; k < m; ++k) {
    const auto [x, y] = xy(in[k * n / m]);
    out[k][0] = x, out[k][1] = y;
  }
  return static_cast<std::uint8_t>(m);
}

bool same(const task::Target& a, const task::Target& b) {
  return a.label == b.label && std::fabs(a.top.x - b.top.x) < 1e-6 && std::fabs(a.top.y - b.top.y) < 1e-6;
}

std::string name(const std::string& label) { return hmi::class_name(label); }

}  // namespace

HmiBridge::HmiBridge(bool sim, const task::SorterConfig& config, const control::GantryOptions& gantry,
                     std::string_view mode)
    : pub_("picker"), config_(config) {
  if (!pub_.ok()) log::warn("状态板 (屏幕上的界面) 打不开, 不显示进度 (不影响分拣)");
  pub_.update([&](hmi::State& s) {
    hmi::copy_text(s.mode, !mode.empty() ? mode : sim ? "模拟" : "真机");
    s.map.travel[0] = static_cast<float>(gantry.travel.x);
    s.map.travel[1] = static_cast<float>(gantry.travel.y);
    s.map.travel[2] = static_cast<float>(gantry.travel.z);
    if (!config.tray.empty()) {
      s.map.tray[0] = static_cast<float>(config.tray.x0), s.map.tray[1] = static_cast<float>(config.tray.y0);
      s.map.tray[2] = static_cast<float>(config.tray.x1), s.map.tray[3] = static_cast<float>(config.tray.y1);
    }
    s.map.drop[0] = static_cast<float>(config.drop.x), s.map.drop[1] = static_cast<float>(config.drop.y);
    s.map.has_drop = 1;
    // 配置里写死了每一类放哪一格: 一开始就列出来
    for (const auto& b : config.bins.assigned()) {
      const std::uint8_t c = class_of(s, b.label);
      if (c != 255) s.classes[c].slot = static_cast<std::uint8_t>(b.slot);
      slot_seen_[b.label] = b.slot;
    }
  });
  pub_.phase(Phase::Starting, "启动中");
}

void HmiBridge::starting(const std::string& what) { pub_.phase(Phase::Starting, what); }

void HmiBridge::event(Level level, const std::string& text) { pub_.event(level, text); }

task::SortObserver HmiBridge::observer() {
  return [this](const task::SortProgress& p) { progress(p); };
}

std::uint8_t HmiBridge::class_of(hmi::State& s, const std::string& label) {
  if (label.empty()) return 255;
  for (int i = 0; i < s.n_classes; ++i) {
    if (label == s.classes[i].label) return static_cast<std::uint8_t>(i);
  }
  if (s.n_classes >= hmi::State::kMaxClasses) return 255;
  hmi::ClassView& c = s.classes[s.n_classes];
  c = hmi::ClassView{};
  hmi::copy_text(c.label, label);
  return s.n_classes++;
}

void HmiBridge::sync_classes(hmi::State& s, const task::SortProgress& p) {
  for (const auto& b : p.bins->assigned()) {
    const std::uint8_t c = class_of(s, b.label);
    if (c != 255) s.classes[c].slot = static_cast<std::uint8_t>(b.slot);
  }
  for (int i = 0; i < s.n_classes; ++i) {
    const auto it = p.report->per_label.find(s.classes[i].label);
    s.classes[i].done = static_cast<std::uint16_t>(it == p.report->per_label.end() ? 0 : std::max(it->second, 0));
  }
  s.picked = p.report->picked;
  s.missed = p.report->missed;
}

int HmiBridge::block_of(const task::Target& t) const {
  for (std::size_t i = 0; i < shown_.size(); ++i) {
    if (same(shown_[i], t)) return static_cast<int>(i);
  }
  return -1;
}

void HmiBridge::progress(const task::SortProgress& p) {
  switch (p.stage) {
    case Stage::Waiting:
      pub_.phase(Phase::Calibrating, "等下位机就绪 (上电后会自己标定)");
      return;
    case Stage::Looking:
      pub_.update([&](hmi::State& s) {
        s.map.has_target = 0;
        sync_classes(s, p);
      });
      pub_.phase(Phase::Looking, "让开相机, 看一眼");
      return;
    case Stage::Planned:
      planned(p, true);
      return;
    case Stage::Missed: {
      const std::string who = name(p.missed->label);
      std::string text = who + " 没带走";
      if (p.note == "still") text = who + " 还在原地, 没夹到 (不再试它)";
      else if (p.note == "slid") text = who + " 没带走: 夹起来又滑到了旁边";
      else if (p.note == "flung") text = who + " 没带走: 甩到了远处";
      else if (p.note == "drag") text = who + " 拖完还在原地: 没夹住它的一边 (不再试它)";
      pub_.update([&](hmi::State& s) { sync_classes(s, p); });
      pub_.event(Level::Warn, text);
      return;
    }
    default:
      break;
  }
  steps(p);
}

void HmiBridge::show_ident(const std::vector<task::Target>& seen, bool fresh) {
  shown_.clear();
  pub_.update([&](hmi::State& s) {
    s.n_classes = 0;
    int n = 0;
    for (const auto& t : seen) {
      const std::uint8_t c = class_of(s, t.label);
      if (c != 255) ++s.classes[c].left;
      if (n >= hmi::State::kMaxBlocks) continue;
      hmi::BlockView& b = s.blocks[n++];
      b = hmi::BlockView{};
      b.cls = c;
      b.flags = static_cast<std::uint8_t>(t.visible ? 0 : hmi::kHidden);
      b.order = 0;
      b.x = static_cast<float>(t.top.x);
      b.y = static_cast<float>(t.top.y);
      b.z = static_cast<float>(t.top.z);
      b.n_map = copy_outline(t.footprint, b.map, [](const control::Position& q) {
        return std::pair{static_cast<float>(q.x), static_cast<float>(q.y)};
      });
      b.n_image = copy_outline(t.outline, b.image, [](const task::ImagePoint& q) { return std::pair{q.u, q.v}; });
      shown_.push_back(t);
    }
    s.n_blocks = static_cast<std::uint8_t>(n);
    s.on_tray = static_cast<std::int32_t>(seen.size());
    s.pickable = static_cast<std::int32_t>(seen.size());
    hmi::copy_text(s.activity, fresh ? "3D 双视角识别" : "等待 3D 识别...");
  });
  const int n = static_cast<int>(seen.size());
  if (fresh && n != last_seen_) {
    pub_.event(Level::Info, "3D 识别: 托盘上 " + std::to_string(n) + " 块");
    last_seen_ = n;
  }
}

void HmiBridge::show_look(const std::vector<task::Target>& seen, const task::Plan& plan) {
  const task::SortReport report;
  task::SortProgress p;
  p.stage = Stage::Planned;
  p.seen = &seen;
  p.plan = &plan;
  p.report = &report;
  p.bins = &config_.bins;
  // 常驻实时观察每帧重建当前可见类别表, 避免历史放/拿积木留下的旧类把 kMaxClasses (16) 占满导致新块显示 "不认识的"
  pub_.update([&](hmi::State& s) { s.n_classes = 0; });
  const int n = static_cast<int>(seen.size()), m = static_cast<int>(plan.steps.size());
  planned(p, n != last_seen_ || m != last_pickable_);
  last_seen_ = n, last_pickable_ = m;
  // 不抓的为什么不抓: 原因变了才记 (每块一条, 最多 4 条)
  std::string skips;
  for (const auto& k : plan.skipped) skips += k.target.label + "\t" + k.reason + "\n";
  if (skips != last_skips_) {
    last_skips_ = skips;
    for (std::size_t i = 0; i < std::min<std::size_t>(plan.skipped.size(), 4); ++i) {
      const auto& k = plan.skipped[i];
      pub_.event(Level::Info, "不抓 " + hmi::class_name(k.target.label) + ": " + k.reason);
    }
  }
}

void HmiBridge::planned(const task::SortProgress& p, bool announce) {
  const task::Plan& plan = *p.plan;
  // 计划里的按先后, 然后是不抓的; 最多 32 块
  shown_.clear();
  pub_.update([&](hmi::State& s) {
    sync_classes(s, p);
    for (int i = 0; i < s.n_classes; ++i) s.classes[i].left = 0;
    int n = 0;
    auto add = [&](const task::Target& t, std::uint8_t flags, int order, const std::string& note) {
      const std::uint8_t c = class_of(s, t.label);
      if (c != 255) ++s.classes[c].left;
      if (n >= hmi::State::kMaxBlocks) return;
      hmi::BlockView& b = s.blocks[n++];
      b = hmi::BlockView{};
      b.cls = c;
      b.flags = static_cast<std::uint8_t>(flags | (t.visible ? 0 : hmi::kHidden));
      b.order = static_cast<std::uint8_t>(std::min(order, 255));
      b.x = static_cast<float>(t.top.x), b.y = static_cast<float>(t.top.y), b.z = static_cast<float>(t.top.z);
      b.n_map = copy_outline(t.footprint, b.map, [](const control::Position& q) {
        return std::pair{static_cast<float>(q.x), static_cast<float>(q.y)};
      });
      b.n_image = copy_outline(t.outline, b.image, [](const task::ImagePoint& q) { return std::pair{q.u, q.v}; });
      hmi::copy_text(b.note, note);
      shown_.push_back(t);
    };
    for (std::size_t i = 0; i < plan.steps.size(); ++i) {
      add(plan.steps[i].target, i == 0 ? hmi::kNext : 0, static_cast<int>(i) + 1, {});
    }
    for (const auto& k : plan.skipped) add(k.target, hmi::kSkipped, 0, k.reason);
    s.n_blocks = static_cast<std::uint8_t>(n);
    s.on_tray = static_cast<std::int32_t>(p.seen->size());
    s.pickable = static_cast<std::int32_t>(plan.steps.size());
  });
  if (announce) {
    pub_.event(Level::Info, "看了一眼: " + std::to_string(p.seen->size()) + " 块, 能抓 " +
                                std::to_string(plan.steps.size()) + " 块");
  }
}

void HmiBridge::steps(const task::SortProgress& p) {
  if (p.stage == Stage::Parking) {
    pub_.update([&](hmi::State& s) {
      sync_classes(s, p);
      s.map.has_target = 1;
      s.map.target[0] = static_cast<float>(config_.park.x), s.map.target[1] = static_cast<float>(config_.park.y);
      s.map.target[2] = static_cast<float>(config_.park.z);
    });
    pub_.phase(Phase::Moving, "回停车点");
    return;
  }

  // 抓一块的几步
  if (!p.step) return;
  const task::Step& st = *p.step;
  const std::string who = name(st.target.label);
  const std::string slot = "第 " + std::to_string(st.bin.slot) + " 格";
  const int number = p.report->picked + 1;  // 这一次运行的第几块
  const int idx = block_of(st.target);
  switch (p.stage) {
    case Stage::Approaching: {
      const bool drag = p.note == "drag";
      bool new_class = false;
      if (!drag && slot_seen_.find(st.target.label) == slot_seen_.end()) {
        slot_seen_[st.target.label] = st.bin.slot;
        new_class = true;
      }
      pub_.update([&](hmi::State& s) {
        sync_classes(s, p);
        for (int i = 0; i < s.n_blocks; ++i) s.blocks[i].flags &= static_cast<std::uint8_t>(~hmi::kNext);
        if (idx >= 0 && idx < s.n_blocks) s.blocks[idx].flags |= hmi::kNext;
        s.map.has_target = 1;
        s.map.target[0] = static_cast<float>(st.target.top.x), s.map.target[1] = static_cast<float>(st.target.top.y);
        s.map.target[2] = static_cast<float>(st.grip_z);
      });
      if (new_class) pub_.event(Level::Info, "新的一类 " + who + ": 放" + slot);
      if (drag) {
        pub_.phase(Phase::Moving, "去拖 " + who + ": 贴着墙够不着, 夹住一边拖出来");
      } else {
        pub_.phase(Phase::Moving, "去夹 " + who + " (第 " + std::to_string(number) + " 块)");
      }
      return;
    }
    case Stage::Grasping:
      if (p.note == "regrasp") {
        pub_.phase(Phase::Gripping, "摆正了, 松开再夹一次 " + who);
      } else if (p.note == "drag") {
        char mm[32];
        std::snprintf(mm, sizeof mm, "%.0f mm", std::hypot(st.drag_x, st.drag_y));
        pub_.phase(Phase::Gripping, "夹住 " + who + " 的一边, 贴着底面拖 " + mm);
      } else {
        pub_.phase(Phase::Gripping, "夹 " + who);
      }
      return;
    case Stage::Lifting:
      pub_.phase(Phase::Moving, "夹住了, 抬起来");
      return;
    case Stage::Dropping:
      pub_.update([&](hmi::State& s) {
        if (idx >= 0 && idx < s.n_blocks) s.blocks[idx].flags = hmi::kPicked;
        s.map.has_target = 1;
        s.map.target[0] = static_cast<float>(config_.drop.x), s.map.target[1] = static_cast<float>(config_.drop.y);
        s.map.target[2] = static_cast<float>(config_.drop.z);
      });
      pub_.phase(Phase::Moving, "去投放口 (" + slot + ")");
      return;
    case Stage::Dropped:
      pub_.update([&](hmi::State& s) {
        sync_classes(s, p);
        const std::uint8_t c = class_of(s, st.target.label);
        if (c != 255 && s.classes[c].left > 0) --s.classes[c].left;
        if (s.on_tray > 0) --s.on_tray;
        if (s.pickable > 0) --s.pickable;
        s.map.has_target = 0;
      });
      pub_.phase(Phase::Gripping, "松开, 放进" + slot);
      pub_.event(Level::Good, who + " 放进" + slot);
      return;
    case Stage::Dragged:
      pub_.update([&](hmi::State& s) { s.map.has_target = 0; });
      pub_.phase(Phase::Moving, "拖出来了, 再看一眼");
      pub_.event(Level::Info, who + " 贴着墙够不着, 拖到了够得着的地方");
      return;
    default:
      return;
  }
}

void HmiBridge::finished(const task::SortReport& report) {
  pub_.update([&](hmi::State& s) {
    s.picked = report.picked;
    s.missed = report.missed;
    s.map.has_target = 0;
  });
  if (report.too_many_misses) {
    pub_.alert(Level::Warn, "连续 " + std::to_string(config_.max_failures) + " 次没夹到, 停下了",
               "多半是手眼标定偏了, 或者 grip_depth 不对。检查好再运行 picker");
  }
  pub_.phase(Phase::Done, report.stop_reason);
  pub_.event(report.too_many_misses ? Level::Warn : Level::Good,
             "分拣结束: 放好 " + std::to_string(report.picked) + " 块");
}

void HmiBridge::stopped(const std::string& why) {
  pub_.update([](hmi::State& s) { s.map.has_target = 0; });
  pub_.alert(Level::Warn, why, "下位机断电进入了故障状态, 下次运行 picker 时会自动重新标定");
  pub_.phase(Phase::Stopped, why);
  pub_.event(Level::Warn, why);
}

void HmiBridge::failed(const control::GantryError& e) {
  using R = control::GantryError::Reason;
  if (e.reason() == R::Stopped) {
    stopped("急停了");
    return;
  }
  std::string title, hint;
  switch (e.reason()) {
    case R::Stuck:
      title = "卡住了, 已经停下";
      hint = "夹爪可能勾住了墙或者别的积木。先人工看一下, 处理好再运行 picker。不会自动重试";
      break;
    case R::Disconnected:
    case R::NoReply:
      title = std::string("下位机连不上了 (") + control::to_string(e.reason()) + ")";
      hint = "检查下位机的 USB 线和电源, 然后重新运行 picker";
      break;
    case R::Fault:
      title = "下位机故障: " + control::describe_fault(e.fault());
      hint = "先看一下机器有没有卡住。下次运行 picker 时会重新标定";
      break;
    case R::Timeout:
      title = "动作超时, 已经停下";
      hint = "先看一下机器有没有卡住。终端里有详细的日志";
      break;
    default:
      title = std::string("龙门出错: ") + control::to_string(e.reason());
      hint = "终端里有详细的日志";
      break;
  }
  pub_.update([](hmi::State& s) { s.map.has_target = 0; });
  pub_.alert(Level::Error, title, hint);
  pub_.phase(Phase::Failed, "停下了: " + title);
  pub_.event(Level::Error, e.what());
}

void HmiBridge::failed(const std::string& what) {
  pub_.update([](hmi::State& s) { s.map.has_target = 0; });
  pub_.alert(Level::Error, what, "终端里有详细的日志");
  pub_.phase(Phase::Failed, "出错停下了");
  pub_.event(Level::Error, what);
}

// ---- 下位机状态 ----

GantryWatch::GantryWatch(HmiBridge& bridge, control::Gantry& gantry) : pub_(bridge.board()), gantry_(gantry) {
  if (pub_.ok()) thread_ = std::thread([this] { loop(); });
}

GantryWatch::~GantryWatch() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
}

void GantryWatch::loop() {
  using namespace std::chrono;
  while (!stop_) {
    const bool link = gantry_.connected();
    double age = 0;
    control::GantryStatus st = gantry_.last_status(&age);
    if (link && age > 0.5) {
      // 分拣自己没在查 (在看、在等夹爪): 自己问一次。出错 (断开、没应答) 就用旧的
      try {
        st = gantry_.status();
        age = 0;
      } catch (const std::exception&) {
      }
    }
    const std::int64_t now = hmi::unix_ms_now();
    pub_.update([&](hmi::State& s) {
      hmi::GantryView& g = s.gantry;
      g.link = link ? 1 : 2;
      if (std::isfinite(age)) {
        g.state = static_cast<std::uint8_t>(st.state);
        g.fault = static_cast<std::uint8_t>(std::clamp(st.fault, 0, 255));
        g.busy = st.busy;
        g.gripper = static_cast<std::uint8_t>(st.gripper);
        g.box = static_cast<std::int8_t>(std::clamp(st.box, 0, 127));
        g.x = static_cast<float>(st.position.x), g.y = static_cast<float>(st.position.y);
        g.z = static_cast<float>(st.position.z);
        g.roll = static_cast<float>(st.roll);
        g.grip_pulse = static_cast<float>(st.grip_pulse);
        g.unix_ms = now - static_cast<std::int64_t>(age * 1000);
      }
    });
    for (int i = 0; i < 10 && !stop_; ++i) std::this_thread::sleep_for(milliseconds(20));
  }
}

// ---- 相机画面 ----

CameraPreview::CameraPreview(HmiBridge& bridge, CapturePipeline& pipeline) : pub_(bridge.board()), pipeline_(pipeline) {
  if (pub_.ok()) thread_ = std::thread([this] { loop(); });
}

CameraPreview::~CameraPreview() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
}

void CameraPreview::loop() {
  using namespace std::chrono;
  std::uint64_t seq = 0;
  auto next = steady_clock::now();
  Frame f;
  cv::Mat small, bgr;
  while (!stop_) {
    if (!pipeline_.wait_frame(f, seq, 200)) continue;
    const auto now = steady_clock::now();
    if (now < next || f.image.empty()) {
      f = Frame{};
      continue;
    }
    next = std::max(next + milliseconds(100), now);  // 每秒最多 10 帧
    const double k = std::min({1.0, static_cast<double>(hmi::kImageMaxWidth) / f.image.cols,
                               static_cast<double>(hmi::kImageMaxHeight) / f.image.rows});
    const cv::Size size(std::max(1, static_cast<int>(f.image.cols * k)), std::max(1, static_cast<int>(f.image.rows * k)));
    cv::resize(f.image, small, size, 0, 0, cv::INTER_AREA);
    f = Frame{};  // 尽早还掉流水线的缓冲区
    if (small.channels() == 1) {
      cv::cvtColor(small, bgr, cv::COLOR_GRAY2BGR);
    } else {
      bgr = small;
    }
    if (bgr.type() != CV_8UC3) continue;
    pub_.image(bgr.data, bgr.cols, bgr.rows, bgr.step);
  }
}

// ---- 与 hmi 的相机接力 + 腕部夹爪相机实时推送 ----

namespace {

namespace fs = std::filesystem;
constexpr const char* kCamPauseFlag = "/tmp/vision_hmi_pause_cam";
constexpr const char* kCamBusyFlag = "/tmp/vision_hmi_cam_busy";

std::vector<std::string> find_wrist_devices() {
  std::vector<std::string> devs;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/sys/class/video4linux", ec)) {
    std::ifstream in(entry.path() / "name");
    std::string name;
    std::getline(in, name);
    if (name.empty() || name.find("RealSense") != std::string::npos) continue;
    devs.push_back("/dev/" + entry.path().filename().string());
  }
  std::sort(devs.begin(), devs.end());
  return devs;
}

struct V4l2WristCam {
  int fd = -1;
  struct Buf {
    void* start = nullptr;
    std::size_t length = 0;
  };
  std::vector<Buf> bufs;
  bool streaming = false;
  int width = 0, height = 0;
  std::uint32_t pixfmt = 0;

  ~V4l2WristCam() { close(); }

  bool open_any() {
    for (const auto& dev : find_wrist_devices()) {
      if (open_one(dev)) return true;
    }
    return false;
  }

  bool open_one(const std::string& path) {
    close();
    fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) return false;
    v4l2_capability cap{};
    if (ioctl(fd, VIDIOC_QUERYCAP, &cap) < 0 || !(cap.capabilities & V4L2_CAP_VIDEO_CAPTURE) ||
        !(cap.capabilities & V4L2_CAP_STREAMING)) {
      close();
      return false;
    }
    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = 1280;
    fmt.fmt.pix.height = 720;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (ioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
      fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
      if (ioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
        close();
        return false;
      }
    }
    width = static_cast<int>(fmt.fmt.pix.width);
    height = static_cast<int>(fmt.fmt.pix.height);
    pixfmt = fmt.fmt.pix.pixelformat;

    v4l2_requestbuffers req{};
    req.count = 3;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (ioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
      close();
      return false;
    }
    bufs.resize(req.count);
    for (std::uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (ioctl(fd, VIDIOC_QUERYBUF, &b) < 0) {
        close();
        return false;
      }
      void* p = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, b.m.offset);
      if (p == MAP_FAILED) {
        close();
        return false;
      }
      bufs[i] = {p, b.length};
      if (ioctl(fd, VIDIOC_QBUF, &b) < 0) {
        close();
        return false;
      }
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (ioctl(fd, VIDIOC_STREAMON, &type) < 0) {
      close();
      return false;
    }
    streaming = true;
    return true;
  }

  /// full != nullptr: 顺便给缩小之前的原图
  bool read_bgr(cv::Mat& out, int timeout_ms = 120, cv::Mat* full = nullptr) {
    if (fd < 0 || !streaming) return false;
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(fd, &fds);
    timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    if (select(fd + 1, &fds, nullptr, nullptr, &tv) <= 0) return false;

    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    if (ioctl(fd, VIDIOC_DQBUF, &b) < 0) return false;

    bool ok = false;
    if (b.index < bufs.size() && b.bytesused > 0) {
      cv::Mat bgr;
      if (pixfmt == V4L2_PIX_FMT_MJPEG) {
        cv::Mat raw(1, static_cast<int>(b.bytesused), CV_8U, bufs[b.index].start);
        bgr = cv::imdecode(raw, cv::IMREAD_COLOR);
      } else if (pixfmt == V4L2_PIX_FMT_YUYV && static_cast<int>(b.bytesused) >= width * height * 2) {
        cv::Mat yuv(height, width, CV_8UC2, bufs[b.index].start);
        cv::cvtColor(yuv, bgr, cv::COLOR_YUV2BGR_YUY2);
      }
      if (!bgr.empty() && bgr.type() == CV_8UC3) {
        if (full) *full = bgr;  // 新解码出来的一帧, 共享数据不用拷
        if (bgr.cols > hmi::kImageMaxWidth || bgr.rows > hmi::kImageMaxHeight) {
          const double s = std::min(static_cast<double>(hmi::kImageMaxWidth) / bgr.cols,
                                    static_cast<double>(hmi::kImageMaxHeight) / bgr.rows);
          cv::resize(bgr, out, cv::Size(std::max(1, static_cast<int>(bgr.cols * s)),
                                        std::max(1, static_cast<int>(bgr.rows * s))),
                     0, 0, cv::INTER_AREA);
        } else {
          out = std::move(bgr);
        }
        ok = true;
      }
    }
    ioctl(fd, VIDIOC_QBUF, &b);
    return ok;
  }

  void close() {
    if (fd >= 0 && streaming) {
      v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      ioctl(fd, VIDIOC_STREAMOFF, &type);
    }
    streaming = false;
    for (auto& b : bufs) {
      if (b.start && b.start != MAP_FAILED) munmap(b.start, b.length);
    }
    bufs.clear();
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
};

}  // namespace

void wait_hmi_release_cameras(int timeout_ms) {
  std::error_code ec;
  if (!fs::exists(kCamBusyFlag, ec)) return;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (fs::exists(kCamBusyFlag, ec) && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
}

HmiCameraPauseGuard::HmiCameraPauseGuard(int timeout_ms) {
  {
    std::ofstream f(kCamPauseFlag);
    f << getpid() << "\n";
  }
  wait_hmi_release_cameras(timeout_ms);
}

HmiCameraPauseGuard::~HmiCameraPauseGuard() {
  std::error_code ec;
  fs::remove(kCamPauseFlag, ec);
}

WristPreview::WristPreview(HmiBridge& bridge, FrameTap tap) : pub_(bridge.board()), tap_(std::move(tap)) {
  if (pub_.ok()) thread_ = std::thread([this] { loop(); });
}

WristPreview::~WristPreview() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
}

void WristPreview::loop() {
  using namespace std::chrono;
  cv::Mat bgr, full;
  while (!stop_) {
    V4l2WristCam cam;
    if (cam.open_any()) {
      auto next = steady_clock::now();
      int fails = 0;
      while (!stop_) {
        if (!cam.read_bgr(bgr, 120, tap_ ? &full : nullptr)) {
          if (++fails > 20) break;
          continue;
        }
        fails = 0;
        if (tap_) tap_(full);
        const auto now = steady_clock::now();
        if (now < next) continue;
        next = std::max(next + milliseconds(65), now);  // ~15 fps
        pub_.wrist_image(bgr.data, bgr.cols, bgr.rows, bgr.step);
      }
      cam.close();
    }
    for (int i = 0; i < 15 && !stop_; ++i) std::this_thread::sleep_for(milliseconds(60));
  }
}

}  // namespace vision::picker
