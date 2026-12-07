#include "watch.hpp"

#include <signal.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

#include <opencv2/imgcodecs.hpp>

#include "vision/core/config.hpp"
#include "vision/core/frame_io.hpp"
#include "vision/core/logger.hpp"
#include "vision/hmi/board.hpp"
#include "vision/pipeline/capture_pipeline.hpp"
#include "vision/task/wrist_eye.hpp"
#include "hmi_bridge.hpp"

namespace vision::picker {
namespace {

namespace fs = std::filesystem;

bool pid_alive(int pid) { return pid > 0 && (::kill(pid, 0) == 0 || errno == EPERM); }

const fs::path& dir() {
  static const fs::path d(kWatchDir);
  return d;
}

/// 先写 <名字>.tmp 再改名: 读的一方不会读到写了一半的
void write_atomic(const fs::path& path, const std::string& text) {
  const fs::path tmp = path.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::trunc);
    out << text;
    if (!out) return;
  }
  std::error_code ec;
  fs::rename(tmp, path, ec);
}

void write_state(const char* word) {
  write_atomic(dir() / "state", std::string(word) + " " + std::to_string(::getpid()) + " " +
                                    std::to_string(hmi::unix_ms_now()) + "\n");
}

bool read_state(std::string& word, int& pid) {
  std::ifstream in(dir() / "state");
  long long ms = 0;
  return static_cast<bool>(in >> word >> pid >> ms);
}

/// 有程序要借相机 (标志文件在, 写它的进程还在)。借的程序没还就退出了: 收回来
bool loan_requested() {
  std::error_code ec;
  if (!fs::exists(kWatchPauseFlag, ec)) return false;
  std::ifstream in(kWatchPauseFlag);
  int pid = 0;
  in >> pid;
  if (pid_alive(pid)) return true;
  in.close();
  fs::remove(kWatchPauseFlag, ec);
  log::info("常驻视觉: 借相机的进程 ", pid, " 已经没了, 收回相机");
  return false;
}

/// 工具要夹爪相机原图: wrist_req 里是 "<请求的 unix ms> <存到哪>"。请求 150 ms 以后取到的帧
/// (缓冲里的旧帧不算) 存下来 (按扩展名, PNG 不压缩), 删掉请求。在采集线程里调用
class WristRequests {
 public:
  void offer(const cv::Mat& full) {
    const std::int64_t now = hmi::unix_ms_now();
    if (now < next_check_) return;
    next_check_ = now + 30;
    std::ifstream in(req_);
    long long t = 0;
    std::string path;
    if (!(in >> t >> path)) return;
    in.close();
    if (now < t + 150 || full.empty()) return;
    const fs::path out(path);
    fs::path tmp = out;
    tmp.replace_extension(".tmp" + out.extension().string());
    std::error_code ec;
    if (cv::imwrite(tmp.string(), full)) {
      fs::rename(tmp, out, ec);
    } else {
      log::warn("常驻视觉: 夹爪相机原图存不了 ", path);
    }
    fs::remove(req_, ec);
  }

 private:
  fs::path req_ = dir() / "wrist_req";
  std::int64_t next_check_ = 0;
};

/// 静态多帧深度时域中值滤波 (N = 5 帧, ~130 ms):
///   - 滤除 D435 单帧深度跳点 / 孤立飞点 (仅 1 帧出现直接置 0)
///   - 自动补全单帧深度空洞 (黑/白/红块边缘 5 帧中 >= 2 帧有效即可稳定恢复)
///   - 运动保护: 5 帧极差 > 12 mm 时视为运动像素 (手/龙门移动), 直接取最新帧深度避免残影
cv::Mat temporal_median_depth(const std::vector<cv::Mat>& depths) {
  if (depths.empty()) return {};
  if (depths.size() == 1) return depths.front();
  const int n = static_cast<int>(depths.size());
  const int rows = depths.front().rows;
  const int cols = depths.front().cols;
  cv::Mat out(rows, cols, CV_16UC1);
  std::vector<const std::uint16_t*> ptrs(n);
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < n; ++k) ptrs[k] = depths[k].ptr<std::uint16_t>(r);
    auto* dst = out.ptr<std::uint16_t>(r);
    for (int c = 0; c < cols; ++c) {
      std::uint16_t v[7];
      int m = 0;
      for (int k = 0; k < n; ++k) {
        const std::uint16_t d = ptrs[k][c];
        if (d != 0) v[m++] = d;
      }
      if (m <= 1) {
        // 0 帧有效 = 无深度; 仅 1/5 帧出现 = 单帧飞点噪声, 滤掉
        dst[c] = (n <= 2 && m == 1) ? v[0] : 0;
        continue;
      }
      // 小数组插入排序 (m <= 5)
      for (int i = 1; i < m; ++i) {
        const std::uint16_t key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
          v[j + 1] = v[j];
          --j;
        }
        v[j + 1] = key;
      }
      if (static_cast<int>(v[m - 1]) - static_cast<int>(v[0]) > 12) {
        // 运动保护: 5 帧间深度跳变 > 12 mm 时直接取最新帧有效值, 不拖尾
        const std::uint16_t latest = ptrs[n - 1][c];
        dst[c] = (latest != 0) ? latest : v[m / 2];
      } else {
        dst[c] = (m == 2) ? static_cast<std::uint16_t>((static_cast<int>(v[0]) + static_cast<int>(v[1])) / 2)
                          : v[m / 2];
      }
    }
  }
  return out;
}

/// 工具要顶视相机的一帧 (彩色 + 时域滤波对齐深度 + 内参, 格式见 save_frame): frame_req 里是 "<请求的 unix ms> <存到哪.png>"。
/// 存请求 150 ms 以后连续取 5 帧做运动安全时域中值深度滤波 (~130 ms), 彩色用最新一帧。先写临时名最后改名 .png
void serve_frame_request(CapturePipeline& pipeline, std::uint64_t& seq) {
  const fs::path req = dir() / "frame_req";
  std::ifstream in(req);
  long long t = 0;
  std::string path;
  if (!(in >> t >> path)) return;
  in.close();
  std::error_code ec;
  fs::remove(req, ec);
  Frame frame;
  std::vector<cv::Mat> depths;
  constexpr int kMedianFrames = 5;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  bool fresh = false;
  while (std::chrono::steady_clock::now() < deadline) {
    const bool after = hmi::unix_ms_now() >= t + 150;  // 这一刻以后才到的帧算数
    if (!pipeline.wait_frame(frame, seq, 500)) continue;
    if (after) {
      fresh = true;
      if (frame.has_depth() && frame.depth.type() == CV_16UC1) {
        if (depths.empty() || (frame.depth.rows == depths.front().rows && frame.depth.cols == depths.front().cols)) {
          depths.push_back(frame.depth.clone());
        }
      }
      if (static_cast<int>(depths.size()) >= kMedianFrames || !frame.has_depth()) break;
    }
  }
  if (!fresh) {
    log::warn("常驻视觉: 等不到新的一帧, 没存 ", path);
    return;
  }
  if (depths.size() >= 2) {
    frame.depth = temporal_median_depth(depths);
    frame.depth_storage.reset();
  }
  const fs::path out(path);
  const fs::path tmp = out.parent_path() / (out.stem().string() + ".part.png");
  try {
    save_frame(frame, tmp);
    fs::rename(depth_path(tmp), depth_path(out), ec);
    fs::rename(tmp.parent_path() / (tmp.stem().string() + ".yml"), out.parent_path() / (out.stem().string() + ".yml"), ec);
    fs::rename(tmp, out, ec);
  } catch (const std::exception& e) {
    log::warn("常驻视觉: 存不了这一帧 ", path, ": ", e.what());
  }
}

/// 唯一视觉识别源 (Python GPU 3D 双视角识别: tools/ident_watch.py 或 tools/pull_run.py 写入 ident.txt):
/// 第一行 "# ident <unix ms> [<有效 ms>]" (兼容 3 列和 4 列头), 之后每块一行:
///   B <名字> <看全 0/1> <x> <y> <顶面 z> <高> <n> <u v> x n (顶面轮廓, 画面归一化 0~1) <m> <x y> x m (占地, 龙门 mm)
constexpr std::int64_t kIdentFreshMs = 10000;

bool read_ident(std::vector<task::Target>& out, std::int64_t& stamp_ms) {
  std::ifstream in(dir() / "ident.txt");
  std::string header;
  if (!std::getline(in, header)) return false;
  std::istringstream hs(header);
  std::string hash, word;
  long long ms = 0, valid = kIdentFreshMs;
  if (!(hs >> hash >> word >> ms) || hash != "#" || word != "ident") return false;
  if (!(hs >> valid) || valid <= 0) valid = kIdentFreshMs;
  if (hmi::unix_ms_now() - ms > valid) return false;
  std::vector<task::Target> v;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::istringstream ls(line);
    std::string tag;
    if (!(ls >> tag) || tag != "B") continue;
    task::Target t;
    int vis = 0, n = 0, m = 0;
    if (!(ls >> t.label >> vis >> t.top.x >> t.top.y >> t.top.z >> t.height >> n) || n < 0 || n > 256) return false;
    if (t.label == "?") t.label.clear();
    t.visible = vis != 0;
    for (int i = 0; i < n; ++i) {
      task::ImagePoint q;
      if (!(ls >> q.u >> q.v)) return false;
      t.outline.push_back(q);
    }
    if (!(ls >> m) || m < 0 || m > 256) return false;
    for (int i = 0; i < m; ++i) {
      control::Position q;
      if (!(ls >> q.x >> q.y)) return false;
      q.z = t.top.z;
      t.footprint.push_back(q);
    }
    v.push_back(std::move(t));
  }
  out = std::move(v);
  stamp_ms = ms;
  return true;
}

}  // namespace

void write_plan_dump(std::FILE* f, const task::SorterConfig& cfg, const std::vector<task::Target>& seen,
                     const std::vector<task::Obstacle>& obstacles, const task::Plan& plan) {
  for (const auto& t : seen) {
    std::fprintf(f, "T %s %d %.2f %.2f %.2f %.2f", t.label.empty() ? "?" : t.label.c_str(), t.visible ? 1 : 0, t.top.x,
                 t.top.y, t.top.z, t.height);
    std::fprintf(f, " F");
    for (const auto& q : t.footprint) std::fprintf(f, " %.2f %.2f", q.x, q.y);
    std::fprintf(f, " R");
    for (const auto& q : t.ridge) std::fprintf(f, " %.2f %.2f", q.x, q.y);
    std::fprintf(f, "\n");
  }
  for (const auto& o : obstacles) std::fprintf(f, "O %.2f %.2f %.2f %.2f\n", o.top.x, o.top.y, o.top.z, o.height);
  for (const auto& st : plan.steps) {
    std::fprintf(f, "S %.2f %.2f %.2f %.1f %.2f %.2f %.2f %.1f %.2f %.2f\n", st.target.top.x, st.target.top.y, st.grip_z,
                 st.roll, st.aim_x, st.aim_y, st.open_pulse, st.open_gap > 0 ? st.open_gap : cfg.gripper.open,
                 st.drag_x, st.drag_y);
  }
  for (const auto& k : plan.skipped) {
    std::fprintf(f, "K %s %.2f %.2f %s\n", k.target.label.empty() ? "?" : k.target.label.c_str(), k.target.top.x,
                 k.target.top.y, k.reason.c_str());
  }
}

int run_watch(const WatchSetup& w, const std::atomic<bool>& stop) {
  using namespace std::chrono;
  std::error_code ec;
  fs::create_directories(dir(), ec);
  const auto camera_fs = open_config(w.config_dir / "camera.yaml");
  const auto cam_cfg = CameraConfig::from_yaml(camera_fs["camera"]);
  const auto pipe_cfg = PipelineConfig::from_yaml(camera_fs["pipeline"]);
  auto nap = [&](int ms) {
    for (int i = 0; i < ms / 20 && !stop; ++i) std::this_thread::sleep_for(milliseconds(20));
  };
  std::uint64_t seq = 0;
  bool was_paused = false;
  while (!stop) {
    if (loan_requested()) {
      if (!was_paused) log::info("常驻视觉: 相机借出去了");
      was_paused = true;
      write_state("paused");
      nap(200);
      continue;
    }
    was_paused = false;
    write_state("starting");
    try {
      // 先占住状态板 (屏幕知道有人在写, 不会自己开相机), 再开相机
      HmiBridge screen(false, w.sort_cfg, w.gantry, "视觉");
      screen.starting("打开相机");
      wait_hmi_release_cameras(3000);
      auto pipeline = CapturePipeline::create(cam_cfg, pipe_cfg);
      pipeline->start();
      CameraPreview preview(screen, *pipeline);
      WristRequests wrist_req;
      std::unique_ptr<task::WristCamera> wrist_cam;
      std::unique_ptr<WristPreview> wrist_preview;
      const fs::path wrist_yaml = w.config_dir / "wrist_camera.yaml";
      if (fs::exists(wrist_yaml, ec)) {
        const auto wrist_fs = open_config(wrist_yaml);
        auto wrist_cfg = task::WristCameraConfig::from_yaml(wrist_fs["camera"], wrist_fs["extrinsics"], wrist_fs["fixed"]);
        task::WristCamera::PreviewCallback cb;
        if (screen.board().ok()) {
          cb = [&screen](const cv::Mat& bgr) {
            if (bgr.type() == CV_8UC3) screen.board().wrist_image(bgr.data, bgr.cols, bgr.rows, bgr.step);
          };
        }
        wrist_cam = std::make_unique<task::WristCamera>(std::move(wrist_cfg), std::move(cb), hmi::kImageMaxWidth,
                                                        hmi::kImageMaxHeight);
        wrist_cam->set_raw_tap([&wrist_req](const cv::Mat& full) { wrist_req.offer(full); });
      } else {
        wrist_preview = std::make_unique<WristPreview>(screen, [&wrist_req](const cv::Mat& full) { wrist_req.offer(full); });
      }
      screen.board().phase(hmi::Phase::Looking, "等待 3D 识别...");
      log::info("常驻视觉: 双摄已打开 (纯采集 + Python 3D 识别 ident.txt 桥接, 不再运行旧 C++ 2D 识别器)");
      // 侧边相机启动漂移自检: 与空托盘侧视底图比对斜坡区域, 偏移 > 2 px 或相关度低立即告警
      cv::Mat bg_side;
      const fs::path bg_side_path = w.config_dir / "background" / "side.png";
      if (wrist_cam && fs::exists(bg_side_path, ec)) bg_side = cv::imread(bg_side_path.string());
      bool drift_checked = bg_side.empty();
      std::uint64_t frame_seq = 0;  // 存帧请求用的
      std::int64_t last_ident_ms = -1;
      bool last_fresh = false;
      std::int64_t last_state_ms = 0;
      const task::Plan empty_plan;
      const std::vector<task::Obstacle> no_obstacles;
      while (!stop && !loan_requested()) {
        if (!drift_checked && wrist_cam) {
          double dx = 0, dy = 0, resp = 0;
          if (wrist_cam->check_drift_against(bg_side, dx, dy, resp)) {
            drift_checked = true;
            const double shift = std::hypot(dx, dy);
            if (resp < task::WristCamera::kDriftMinResp) {
              // 相关度低: 画面和底图对不上 (撞歪、转了、换了支架), 偏移量没有意义
              char msg[96];
              std::snprintf(msg, sizeof msg, "SIDE VIEW MISMATCH (corr %.2f)!", resp);
              log::warn("侧边画面和空盘底图对不上 (相关度 ", resp, "), 支架可能被撞歪或换过, 需检查支架并重标");
              wrist_cam->set_drift_warning(msg);
              screen.event(hmi::Level::Warn, "侧边画面和底图对不上, 需检查支架");
            } else if (!task::WristCamera::drift_ok(dx, dy, resp)) {
              char msg[96];
              std::snprintf(msg, sizeof msg, "SIDE DRIFT %+.1f,%+.1f px!", dx, dy);
              log::warn("侧边相机支架疑似偏移: dx=", dx, " dy=", dy, " px (相关度 ", resp, "), 需检查支架并重标");
              wrist_cam->set_drift_warning(msg);
              screen.event(hmi::Level::Warn, std::string("侧边相机偏移 ") + std::to_string(static_cast<int>(std::lround(shift))) + " px, 需复核");
            } else {
              log::info("侧边相机支架位置正常 (相对底图偏移 dx=", dx, " dy=", dy, " px, 相关度 ", resp, ")");
            }
          }
        }
        serve_frame_request(*pipeline, frame_seq);
        const std::int64_t now = hmi::unix_ms_now();
        // 只读 Python 3D 双视角识别结果 (ident.txt), 绝不回退旧 C++ 2D 识别器, 也不经过旧夹爪规划器
        std::vector<task::Target> seen;
        std::int64_t ident_ms = 0;
        const bool fresh = read_ident(seen, ident_ms);
        if ((fresh && ident_ms != last_ident_ms) || (fresh != last_fresh) || last_state_ms == 0) {
          last_ident_ms = fresh ? ident_ms : -1;
          last_fresh = fresh;
          screen.show_ident(seen, fresh);
          const fs::path look = dir() / "look.txt", tmp = dir() / "look.txt.tmp";
          if (std::FILE* f = std::fopen(tmp.c_str(), "w")) {
            std::fprintf(f, "# look %llu %lld\n", static_cast<unsigned long long>(++seq), static_cast<long long>(now));
            write_plan_dump(f, w.sort_cfg, seen, no_obstacles, empty_plan);
            std::fclose(f);
            fs::rename(tmp, look, ec);
          }
        }
        if (now - last_state_ms >= 200) {
          write_state("running");
          last_state_ms = now;
        }
        nap(20);
      }
      log::info(stop ? "常驻视觉: 退出" : "常驻视觉: 有程序要借相机, 关掉相机");
      // 出了这个块: 先关夹爪相机、画面推送、相机, 最后状态板 (标记退出)
    } catch (const std::exception& e) {
      log::warn("常驻视觉: ", e.what(), " (3 秒后重来)");
      write_state("error");
      nap(3000);
    }
  }
  write_state("stopped");
  return 0;
}

WatchLoan::WatchLoan(int timeout_ms) {
  std::string word;
  int pid = 0;
  if (!read_state(word, pid) || !pid_alive(pid) || word == "stopped") return;  // 没在跑
  {
    std::ofstream f(kWatchPauseFlag, std::ios::trunc);
    f << ::getpid() << "\n";
  }
  borrowed_ = true;
  log::info("请常驻视觉进程 (", pid, ") 让出相机 ...");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (!read_state(word, pid) || !pid_alive(pid) || word == "paused") return;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  std::error_code ec;
  fs::remove(kWatchPauseFlag, ec);
  borrowed_ = false;
  throw std::runtime_error("常驻视觉进程 (picker --watch) 没让出相机");
}

WatchLoan::~WatchLoan() {
  if (!borrowed_) return;
  std::ifstream in(kWatchPauseFlag);
  int pid = 0;
  in >> pid;
  in.close();
  std::error_code ec;
  if (pid == ::getpid()) fs::remove(kWatchPauseFlag, ec);
}

}  // namespace vision::picker
