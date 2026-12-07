#include "vision/task/wrist_eye.hpp"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <stdexcept>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <utility>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/core/config.hpp"
#include "vision/core/logger.hpp"
#include "vision/detector/shape_classifier.hpp"
#include "vision/task/sorter.hpp"

namespace vision::task {
namespace {

namespace fs = std::filesystem;
constexpr double kRad2Deg = 180.0 / 3.14159265358979323846;

double monotonic_now_s() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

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

struct V4l2Device {
  int fd = -1;
  struct Buf {
    void* start = nullptr;
    std::size_t length = 0;
  };
  std::vector<Buf> bufs;
  bool streaming = false;
  int width = 0, height = 0;
  std::uint32_t pixfmt = 0;
  std::vector<std::pair<std::string, int>> controls;  ///< 打开以后要设的控制项 (按顺序)

  /// V4L2 控制项的名字 -> 配置里的写法: 小写, 空格换成下划线, 去掉逗号 ("Exposure Time, Absolute" -> exposure_time_absolute)
  static std::string control_key(const char* name) {
    std::string k;
    for (const char* c = name; *c; ++c) {
      if (*c == ',') continue;
      k += *c == ' ' ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(*c)));
    }
    return k;
  }

  void apply_controls() {
    if (controls.empty()) return;
    std::vector<std::pair<std::string, std::uint32_t>> ids;
    v4l2_queryctrl q{};
    q.id = V4L2_CTRL_FLAG_NEXT_CTRL;
    while (ioctl(fd, VIDIOC_QUERYCTRL, &q) == 0) {
      ids.emplace_back(control_key(reinterpret_cast<const char*>(q.name)), q.id);
      q.id |= V4L2_CTRL_FLAG_NEXT_CTRL;
    }
    for (const auto& [name, value] : controls) {
      const std::string& key = name;
      const auto it = std::find_if(ids.begin(), ids.end(), [&](const auto& p) { return p.first == key; });
      if (it == ids.end()) {
        log::warn("侧边相机: 没有控制项 ", key);
        continue;
      }
      v4l2_control c{};
      c.id = it->second;
      c.value = value;
      if (ioctl(fd, VIDIOC_S_CTRL, &c) < 0) {
        log::warn("侧边相机: 设不了 ", key, " = ", value);
        continue;
      }
      // 关掉自动模式 (曝光/白平衡/对焦) 后给 UVC 固件 8 ms 切换, 避免紧接着写的手动绝对值被丢弃
      if (key == "auto_exposure" || key == "white_balance_automatic" || key == "focus_automatic_continuous") {
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
      }
      v4l2_control check{};
      check.id = it->second;
      if (ioctl(fd, VIDIOC_G_CTRL, &check) == 0 && check.value != value) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        c.value = value;
        ioctl(fd, VIDIOC_S_CTRL, &c);
        if (ioctl(fd, VIDIOC_G_CTRL, &check) == 0 && check.value != value) {
          log::warn("侧边相机: ", key, " 设成 ", value, " 后回读为 ", check.value);
        }
      }
    }
  }

  ~V4l2Device() { close(); }

  bool open_any(int req_w, int req_h) {
    for (const auto& dev : find_wrist_devices()) {
      if (open_one(dev, req_w, req_h)) return true;
    }
    return false;
  }

  bool open_one(const std::string& path, int req_w, int req_h) {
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
    fmt.fmt.pix.width = static_cast<std::uint32_t>(req_w);
    fmt.fmt.pix.height = static_cast<std::uint32_t>(req_h);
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
    apply_controls();

    v4l2_requestbuffers req{};
    req.count = 2;  // 最小双缓冲: 消除内核 FIFO 多帧排队延迟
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

  bool read_bgr(cv::Mat& out, double& shot_s, int timeout_ms = 120) {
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

    // 如果内核队列里已经有更新的一帧, 丢弃旧帧只解码最新帧 (把队列滞后压到 < 2 ms)
    for (int drain = 0; drain < 4; ++drain) {
      fd_set fds0;
      FD_ZERO(&fds0);
      FD_SET(fd, &fds0);
      timeval tv0{0, 0};
      if (select(fd + 1, &fds0, nullptr, nullptr, &tv0) <= 0) break;
      v4l2_buffer next{};
      next.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      next.memory = V4L2_MEMORY_MMAP;
      if (ioctl(fd, VIDIOC_DQBUF, &next) < 0) break;
      ioctl(fd, VIDIOC_QBUF, &b);
      b = next;
    }

    if ((b.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC) {
      shot_s = static_cast<double>(b.timestamp.tv_sec) + static_cast<double>(b.timestamp.tv_usec) * 1e-6;
    } else {
      shot_s = monotonic_now_s() - 0.025;
    }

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
        out = std::move(bgr);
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

double hue_diff_deg(double a, double b) {
  double d = std::fmod(std::fabs(a - b), 360.0);
  return d > 180.0 ? 360.0 - d : d;
}

/// 亮度无关的 CIE Lab 色相+饱和度目标分割 (自动剔除白托盘与黑胶垫)
cv::Mat segment_target_color(const cv::Mat& bgr_roi, const Target& target, const cv::Point& roi_tl, int bracket_u,
                             int bracket_v) {
  cv::Mat lab;
  cv::cvtColor(bgr_roi, lab, cv::COLOR_BGR2Lab);
  cv::Mat mask(bgr_roi.size(), CV_8U, cv::Scalar(0));

  const bool use_hue = target.has_lab && std::hypot(target.lab[1], target.lab[2]) >= 14.0;
  const double target_chroma = use_hue ? std::hypot(target.lab[1], target.lab[2]) : 0.0;
  const double target_hue =
      use_hue ? std::fmod(std::atan2(target.lab[2], target.lab[1]) * kRad2Deg + 360.0, 360.0) : 0.0;
  const double min_chroma = use_hue ? std::max(16.0, 0.35 * target_chroma) : 18.0;
  constexpr double kHueTolDeg = 36.0;

  for (int y = 0; y < lab.rows; ++y) {
    const int gy = roi_tl.y + y;
    const auto* p = lab.ptr<cv::Vec3b>(y);
    auto* m = mask.ptr<std::uint8_t>(y);
    for (int x = 0; x < lab.cols; ++x) {
      const int gx = roi_tl.x + x;
      if (gx >= bracket_u && gy >= bracket_v) continue;  // 屏蔽底部绿色 3D 打印夹爪支架
      const double L = p[x][0] * (100.0 / 255.0);
      if (L < 14.0) continue;  // 排除黑胶垫与深阴影
      const double a = static_cast<double>(p[x][1]) - 128.0;
      const double b = static_cast<double>(p[x][2]) - 128.0;
      const double chroma = std::hypot(a, b);
      if (chroma < min_chroma) continue;  // 排除白色托盘与灰白机械件
      if (use_hue) {
        const double hue = std::fmod(std::atan2(b, a) * kRad2Deg + 360.0, 360.0);
        if (hue_diff_deg(hue, target_hue) > kHueTolDeg) continue;
      }
      m[x] = 255;
    }
  }
  return mask;
}

std::vector<cv::Point2d> target_base_polygon(const Target& t) {
  std::vector<cv::Point2d> poly;
  if (t.footprint.size() >= 3) {
    poly.reserve(t.footprint.size());
    for (const auto& p : t.footprint) poly.emplace_back(p.x, p.y);
    return poly;
  }
  const double h = 10.0;
  return {{t.top.x - h, t.top.y - h}, {t.top.x + h, t.top.y - h}, {t.top.x + h, t.top.y + h},
          {t.top.x - h, t.top.y + h}};
}

}  // namespace

WristCameraConfig WristCameraConfig::from_yaml(const cv::FileNode& camera, const cv::FileNode& extrinsics,
                                               const cv::FileNode& fixed) {
  WristCameraConfig c;
  if (!camera.empty()) {
    c.width = read_or<int>(camera["width"], c.width);
    c.height = read_or<int>(camera["height"], c.height);
    if (!camera["camera_matrix"].empty()) camera["camera_matrix"] >> c.camera_matrix;
    if (!camera["dist_coeffs"].empty()) camera["dist_coeffs"] >> c.dist_coeffs;
    if (!c.camera_matrix.empty()) c.camera_matrix.convertTo(c.camera_matrix, CV_64F);
    if (!c.dist_coeffs.empty()) c.dist_coeffs.convertTo(c.dist_coeffs, CV_64F);
    const cv::FileNode ctl = camera["controls"];
    if (ctl.isMap()) {
      for (const auto& n : ctl) c.controls.emplace_back(n.name(), static_cast<int>(n));
    }
    c.color_gains = ColorGains::from_yaml(camera["color_gains"]);
    const int rotate = read_or<int>(camera["rotate"], 0);
    if (rotate != 0 && rotate != 180) throw std::runtime_error("wrist_camera.yaml: camera.rotate 只能是 0 或 180");
    c.rotate_180 = rotate == 180;
    // 内参是正着标的。画面转 180 度: (u, v) -> (W-1-u, H-1-v), 相机坐标 (x, y) -> (-x, -y)。
    // 主点跟着对调; 畸变里只有切向 (p1 p2) 和薄棱镜 (s1~s4) 是 x、y 的奇次项, 反号; 径向不变
    if (c.rotate_180 && c.camera_matrix.rows == 3 && c.camera_matrix.cols == 3) {
      c.camera_matrix.at<double>(0, 2) = (c.width - 1) - c.camera_matrix.at<double>(0, 2);
      c.camera_matrix.at<double>(1, 2) = (c.height - 1) - c.camera_matrix.at<double>(1, 2);
      double* d = c.dist_coeffs.ptr<double>();
      const int n = static_cast<int>(c.dist_coeffs.total());
      for (const int i : {2, 3, 8, 9, 10, 11}) {
        if (i < n) d[i] = -d[i];
      }
    }
  }
  const bool has_k = !c.camera_matrix.empty() && c.camera_matrix.rows == 3 && c.camera_matrix.cols == 3;
  if (!fixed.empty()) {
    cv::Mat R_cw, t_cw;
    if (!fixed["R_cw"].empty()) fixed["R_cw"] >> R_cw;
    if (!fixed["t_cw"].empty()) fixed["t_cw"] >> t_cw;
    if (R_cw.rows == 3 && R_cw.cols == 3 && t_cw.total() == 3) {
      R_cw.convertTo(R_cw, CV_64F);
      t_cw.convertTo(t_cw, CV_64F);
      cv::Rodrigues(R_cw, c.rvec_cw);
      c.tvec_cw = t_cw.reshape(1, 3).clone();
      c.is_fixed = true;
      c.has_extrinsics = has_k;
      if (!fixed["median_px"].empty()) c.fixed_error_px = read_or<double>(fixed["median_px"], c.fixed_error_px);
      else if (!fixed["rms_px"].empty()) c.fixed_error_px = read_or<double>(fixed["rms_px"], c.fixed_error_px);
    }
  }
  if (!c.is_fixed && !extrinsics.empty()) {
    cv::Mat R_cg, t_cg;
    if (!extrinsics["R_cg"].empty()) extrinsics["R_cg"] >> R_cg;
    if (!extrinsics["t_cg"].empty()) extrinsics["t_cg"] >> t_cg;
    if (R_cg.rows == 3 && R_cg.cols == 3 && t_cg.total() == 3) {
      R_cg.convertTo(R_cg, CV_64F);
      t_cg.convertTo(t_cg, CV_64F);
      cv::Rodrigues(R_cg, c.rvec_cg);
      c.tvec_cg = t_cg.reshape(1, 3).clone();
      c.has_extrinsics = has_k;
    }
    c.latency_s = read_or<double>(extrinsics["latency_s"], c.latency_s);
    c.bracket_u = read_or<int>(extrinsics["bracket_u"], c.bracket_u);
    c.bracket_v = read_or<int>(extrinsics["bracket_v"], c.bracket_v);
    c.min_u = read_or<int>(extrinsics["min_u"], c.min_u);
    c.max_u = read_or<int>(extrinsics["max_u"], c.max_u);
    c.max_v = read_or<int>(extrinsics["max_v"], c.max_v);
    c.diag_uv_max = read_or<int>(extrinsics["diag_uv_max"], c.diag_uv_max);
    c.min_hold_px = read_or<int>(extrinsics["min_hold_px"], c.min_hold_px);
  }
  return c;
}

WristCamera::WristCamera(WristCameraConfig config, PreviewCallback on_preview, int preview_max_w, int preview_max_h)
    : cfg_(std::move(config)),
      on_preview_(std::move(on_preview)),
      preview_max_w_(preview_max_w),
      preview_max_h_(preview_max_h) {
  thread_ = std::thread([this] { capture_loop(); });
}

WristCamera::~WristCamera() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
}

bool WristCamera::ready() const { return cfg_.has_extrinsics && opened_.load(std::memory_order_acquire); }

double WristCamera::fresh_frame_age_s(std::uint64_t last_seq) const {
  std::lock_guard lk(frame_mu_);
  if (latest_seq_ == last_seq || latest_bgr_.empty()) return -1.0;
  return std::clamp(monotonic_now_s() - latest_shot_s_ + cfg_.latency_s, 0.0, 0.25);
}

void WristCamera::set_shape_classifier(std::shared_ptr<detector::ShapeClassifier> clf) {
  std::lock_guard lk(clf_mu_);
  shape_clf_ = std::move(clf);
}

void WristCamera::set_raw_tap(PreviewCallback tap) {
  std::lock_guard lk(tap_mu_);
  raw_tap_ = std::move(tap);
}

bool WristCamera::grab_latest(cv::Mat& out) const {
  std::lock_guard lk(frame_mu_);
  if (latest_bgr_.empty()) return false;
  out = latest_bgr_.clone();
  return true;
}

bool WristCamera::check_drift_images(const cv::Mat& bg_side, const cv::Mat& cur_side, double& dx, double& dy,
                                     double& resp) {
  dx = dy = resp = 0.0;
  if (bg_side.empty() || cur_side.empty() || bg_side.size() != cur_side.size()) return false;
  cv::Mat g0, g1;
  if (bg_side.channels() == 3) cv::cvtColor(bg_side, g0, cv::COLOR_BGR2GRAY);
  else g0 = bg_side;
  if (cur_side.channels() == 3) cv::cvtColor(cur_side, g1, cv::COLOR_BGR2GRAY);
  else g1 = cur_side;
  const int w = g0.cols, h = g0.rows;
  const cv::Rect roi(static_cast<int>(0.52 * w), static_cast<int>(0.16 * h),
                     std::max(16, static_cast<int>(0.30 * w)), std::max(16, static_cast<int>(0.72 * h)));
  if (roi.x + roi.width > w || roi.y + roi.height > h) return false;
  cv::Mat f0, f1, hann;
  g0(roi).convertTo(f0, CV_32F);
  g1(roi).convertTo(f1, CV_32F);
  cv::createHanningWindow(hann, roi.size(), CV_32F);
  double r = 0.0;
  const cv::Point2d shift = cv::phaseCorrelate(f0, f1, hann, &r);
  dx = shift.x;
  dy = shift.y;
  resp = r;
  return true;
}

bool WristCamera::check_drift_against(const cv::Mat& bg_side, double& dx, double& dy, double& resp) const {
  cv::Mat cur;
  if (!grab_latest(cur)) return false;
  return check_drift_images(bg_side, cur, dx, dy, resp);
}

void WristCamera::set_drift_warning(const std::string& msg) {
  HudState hud;
  hud.expires = std::chrono::steady_clock::now() + std::chrono::hours(24);
  hud.label = msg;
  hud.color = cv::Scalar(40, 180, 255);
  set_hud(std::move(hud));
}

void WristCamera::clear_overlay() {
  std::lock_guard lk(hud_mu_);
  hud_ = HudState{};
}

void WristCamera::set_hud(HudState hud) {
  std::lock_guard lk(hud_mu_);
  hud_ = std::move(hud);
}

void WristCamera::draw_hud(cv::Mat& bgr) const {
  HudState h;
  {
    std::lock_guard lk(hud_mu_);
    if (std::chrono::steady_clock::now() > hud_.expires) return;
    h = hud_;
  }
  const double sx = static_cast<double>(bgr.cols) / std::max(1, cfg_.width);
  const double sy = static_cast<double>(bgr.rows) / std::max(1, cfg_.height);
  if (h.has_roi) {
    cv::Rect r(static_cast<int>(std::lround(h.roi.x * sx)), static_cast<int>(std::lround(h.roi.y * sy)),
               static_cast<int>(std::lround(h.roi.width * sx)), static_cast<int>(std::lround(h.roi.height * sy)));
    cv::rectangle(bgr, r, cv::Scalar(160, 160, 160), 1, cv::LINE_AA);
  }
  if (h.pred_hull.size() >= 3) {
    std::vector<cv::Point> pts;
    pts.reserve(h.pred_hull.size());
    for (const auto& p : h.pred_hull) {
      pts.emplace_back(static_cast<int>(std::lround(p.x * sx)), static_cast<int>(std::lround(p.y * sy)));
    }
    cv::polylines(bgr, pts, true, h.color, 2, cv::LINE_AA);
  }
  if (h.has_pred) {
    cv::drawMarker(bgr, {static_cast<int>(std::lround(h.pred_center.x * sx)),
                         static_cast<int>(std::lround(h.pred_center.y * sy))},
                   cv::Scalar(0, 255, 0), cv::MARKER_CROSS, 12, 1, cv::LINE_AA);
  }
  if (h.has_obs) {
    cv::drawMarker(bgr, {static_cast<int>(std::lround(h.obs_center.x * sx)),
                         static_cast<int>(std::lround(h.obs_center.y * sy))},
                   cv::Scalar(255, 255, 0), cv::MARKER_TILTED_CROSS, 12, 2, cv::LINE_AA);
  }
  if (!h.label.empty()) {
    const int y_txt = std::max(54, bgr.rows - 14);
    cv::putText(bgr, h.label, {10, y_txt}, cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(bgr, h.label, {10, y_txt}, cv::FONT_HERSHEY_SIMPLEX, 0.62, h.color, 2, cv::LINE_AA);
  }
}

void WristCamera::capture_loop() {
  using namespace std::chrono;
  cv::Mat bgr, small;
  while (!stop_) {
    V4l2Device dev;
    dev.controls = cfg_.controls;
    if (dev.open_any(cfg_.width, cfg_.height)) {
      opened_.store(true, std::memory_order_release);
      auto next_preview = steady_clock::now();
      int fails = 0;
      double shot_s = 0.0;
      while (!stop_) {
        if (!dev.read_bgr(bgr, shot_s, 120)) {
          if (++fails > 20) break;
          continue;
        }
        fails = 0;
        if (cfg_.rotate_180) cv::rotate(bgr, bgr, cv::ROTATE_180);
        cfg_.color_gains.apply(bgr);
        {
          std::lock_guard lk(frame_mu_);
          latest_bgr_ = bgr;  // 浅拷贝共享矩阵头 (下一帧 imdecode 会分配新缓冲区, 不覆盖)
          latest_shot_s_ = shot_s;
          ++latest_seq_;
        }
        {
          PreviewCallback tap;
          {
            std::lock_guard lk(tap_mu_);
            tap = raw_tap_;
          }
          if (tap) tap(bgr);
        }
        if (on_preview_) {
          const auto now = steady_clock::now();
          if (now >= next_preview) {
            next_preview = std::max(next_preview + milliseconds(65), now);  // ~15 fps 预览
            if (bgr.cols > preview_max_w_ || bgr.rows > preview_max_h_) {
              const double s = std::min(static_cast<double>(preview_max_w_) / bgr.cols,
                                        static_cast<double>(preview_max_h_) / bgr.rows);
              cv::resize(bgr, small,
                         cv::Size(std::max(1, static_cast<int>(bgr.cols * s)),
                                  std::max(1, static_cast<int>(bgr.rows * s))),
                         0, 0, cv::INTER_AREA);
            } else {
              small = bgr.clone();
            }
            draw_hud(small);
            on_preview_(small);
          }
        }
      }
      opened_.store(false, std::memory_order_release);
      dev.close();
    }
    for (int i = 0; i < 15 && !stop_; ++i) std::this_thread::sleep_for(milliseconds(60));
  }
}

bool WristCamera::latest_frame(cv::Mat& out, std::uint64_t& seq) const {
  std::lock_guard lk(frame_mu_);
  if (latest_seq_ == seq || latest_bgr_.empty()) return false;
  out = latest_bgr_;
  seq = latest_seq_;
  return true;
}

bool WristCamera::project_prism_hull(const std::vector<cv::Point2d>& base_xy, double z_top, double height,
                                     const control::Position& gantry, std::vector<cv::Point2f>& hull,
                                     cv::Point2d& centroid, double& area) const {
  if (!cfg_.has_extrinsics || base_xy.size() < 3) return false;
  std::vector<cv::Point3d> pts3d;
  pts3d.reserve(base_xy.size() * 2);
  const double z_bot = z_top + height;
  const double ox = cfg_.is_fixed ? 0.0 : gantry.x;
  const double oy = cfg_.is_fixed ? 0.0 : gantry.y;
  const double oz = cfg_.is_fixed ? 0.0 : gantry.z;
  for (const auto& p : base_xy) pts3d.emplace_back(p.x - ox, p.y - oy, z_top - oz);
  for (const auto& p : base_xy) pts3d.emplace_back(p.x - ox, p.y - oy, z_bot - oz);

  const cv::Mat& rvec = cfg_.is_fixed ? cfg_.rvec_cw : cfg_.rvec_cg;
  const cv::Mat& tvec = cfg_.is_fixed ? cfg_.tvec_cw : cfg_.tvec_cg;
  // 检查所有顶点都在相机前方 (Z_cam > 15 mm)
  cv::Mat R;
  cv::Rodrigues(rvec, R);
  const double r20 = R.at<double>(2, 0), r21 = R.at<double>(2, 1), r22 = R.at<double>(2, 2);
  const double tz = tvec.at<double>(2, 0);
  for (const auto& q : pts3d) {
    if (r20 * q.x + r21 * q.y + r22 * q.z + tz < 15.0) return false;
  }

  std::vector<cv::Point2d> proj_d;
  cv::projectPoints(pts3d, rvec, tvec, cfg_.camera_matrix, cfg_.dist_coeffs, proj_d);
  std::vector<cv::Point2f> proj_f;
  proj_f.reserve(proj_d.size());
  for (const auto& p : proj_d) proj_f.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));

  cv::convexHull(proj_f, hull);
  const cv::Moments m = cv::moments(hull);
  if (m.m00 <= 1e-3) return false;
  centroid = {m.m10 / m.m00, m.m01 / m.m00};
  area = m.m00;
  return true;
}

WristMeasurement WristCamera::measure(const Target& target, const control::Position& gantry_at_shot, double roll_deg,
                                      std::uint64_t& frame_seq) {
  if (!cfg_.has_extrinsics) return {};
  cv::Mat bgr;
  if (!latest_frame(bgr, frame_seq)) return {};
  return measure_image(bgr, target, gantry_at_shot, roll_deg);
}

WristMeasurement WristCamera::measure_image(const cv::Mat& bgr, const Target& target,
                                            const control::Position& gantry_at_shot, double /*roll_deg*/) {
  WristMeasurement out;
  if (!cfg_.has_extrinsics || cfg_.is_fixed || bgr.empty() || bgr.type() != CV_8UC3) return out;
  // 距离积木顶面太近时 (< 10 mm), 夹爪手指/舵机开始遮挡积木边缘, 冻结已锁定的精修目标
  if (gantry_at_shot.z > target.top.z - 10.0) return out;

  const double H = target.height > 3.0 ? target.height : 20.0;
  const std::vector<cv::Point2d> base_poly = target_base_polygon(target);
  std::vector<cv::Point2f> pred_hull;
  cv::Point2d pred_c;
  double pred_area = 0;
  if (!project_prism_hull(base_poly, target.top.z, H, gantry_at_shot, pred_hull, pred_c, pred_area)) return out;
  if (pred_area < 400.0) return out;

  const cv::Rect pred_box = cv::boundingRect(pred_hull);
  // 预测轮廓的每个顶点必须完整落在无遮挡托盘安全区内 (严禁触碰右侧 Z 滑块机身 max_u 或右下角夹爪/舵机斜边 u+v > diag_uv_max)
  for (const auto& vp : pred_hull) {
    if (vp.x < cfg_.min_u || vp.x > cfg_.max_u || vp.y < 12.0f || vp.y > bgr.rows - 12.0f ||
        (vp.x + vp.y) > static_cast<float>(cfg_.diag_uv_max)) {
      return out;
    }
  }
  if (pred_box.x + pred_box.width > cfg_.bracket_u && pred_box.y + pred_box.height > cfg_.bracket_v - 8) {
    return out;
  }

  // 在预测框周围取紧凑搜索 ROI (±约 18~25 mm, CPU 耗时 < 1.5 ms)
  const int pad = std::clamp(static_cast<int>(0.80 * std::max(pred_box.width, pred_box.height)), 56, 150);
  const int x0 = std::max(cfg_.min_u, pred_box.x - pad);
  const int y0 = std::max(8, pred_box.y - pad);
  const int x1 = std::min(bgr.cols - 8, pred_box.x + pred_box.width + pad);
  const int y1 = std::min(bgr.rows - 8, pred_box.y + pred_box.height + pad);
  if (x1 - x0 < 30 || y1 - y0 < 30) return out;
  const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);

  cv::Mat mask = segment_target_color(bgr(roi), target, roi.tl(), cfg_.bracket_u, cfg_.bracket_v);
  static const cv::Mat k5 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
  cv::morphologyEx(mask, mask, cv::MORPH_OPEN, k5);
  cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, k5);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  if (contours.empty()) return out;

  struct Cand {
    cv::Point2d center;
    double dist = 0;
    double area = 0;
    double solidity = 0;
  };
  std::vector<Cand> cands;
  for (const auto& c : contours) {
    const double area = cv::contourArea(c);
    if (area < 0.78 * pred_area || area > 1.28 * pred_area) continue;
    std::vector<cv::Point> chull;
    cv::convexHull(c, chull);
    const double hull_area = cv::contourArea(chull);
    const double sol = hull_area > 1.0 ? area / hull_area : 0.0;
    if (sol < 0.78) continue;
    const cv::Rect bb = cv::boundingRect(c);
    // 轮廓贴着 ROI 边缘或进入右侧机身/右下舵机遮挡边界说明可能被截断, 严禁采信 (防质心拉偏)
    if (bb.x <= 2 || bb.y <= 2 || bb.x + bb.width >= roi.width - 2 || bb.y + bb.height >= roi.height - 2) continue;
    bool clipped_by_gripper = false;
    for (const auto& pt : chull) {
      const int gx = roi.x + pt.x, gy = roi.y + pt.y;
      if (gx > cfg_.max_u + 10 || (gx + gy) > cfg_.diag_uv_max + 15 ||
          (gx >= cfg_.bracket_u - 3 && gy >= cfg_.bracket_v - 3)) {
        clipped_by_gripper = true;
        break;
      }
    }
    if (clipped_by_gripper) continue;
    const cv::Moments m = cv::moments(c);
    if (m.m00 <= 1e-3) continue;
    const cv::Point2d ctr(roi.x + m.m10 / m.m00, roi.y + m.m01 / m.m00);
    cands.push_back({ctr, std::hypot(ctr.x - pred_c.x, ctr.y - pred_c.y), area, sol});
  }
  if (cands.empty()) return out;
  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.dist < b.dist; });
  // 如果 ROI 内有两块同色同大小积木距离预测中心几乎一样近, 放弃歧义帧
  if (cands.size() >= 2 && cands[1].dist < cands[0].dist + 22.0) return out;
  const Cand& best = cands.front();

  // 2 步 Gauss-Newton 在 3D 棱柱质心模型上精确反解 (dx, dy), 完全消除侧面透视视差 + 广角畸变
  double dx = 0.0, dy = 0.0;
  auto shift_poly = [&](double sx, double sy) {
    std::vector<cv::Point2d> p = base_poly;
    for (auto& q : p) {
      q.x += sx;
      q.y += sy;
    }
    return p;
  };
  for (int iter = 0; iter < 2; ++iter) {
    std::vector<cv::Point2f> h0, hx, hy;
    cv::Point2d c0, cx, cy;
    double a0 = 0, ax = 0, ay = 0;
    if (!project_prism_hull(shift_poly(dx, dy), target.top.z, H, gantry_at_shot, h0, c0, a0) ||
        !project_prism_hull(shift_poly(dx + 1.0, dy), target.top.z, H, gantry_at_shot, hx, cx, ax) ||
        !project_prism_hull(shift_poly(dx, dy + 1.0), target.top.z, H, gantry_at_shot, hy, cy, ay)) {
      return out;
    }
    const double j00 = cx.x - c0.x, j01 = cy.x - c0.x;
    const double j10 = cx.y - c0.y, j11 = cy.y - c0.y;
    const double det = j00 * j11 - j01 * j10;
    if (std::fabs(det) < 1e-6) return out;
    const double eu = best.center.x - c0.x;
    const double ev = best.center.y - c0.y;
    const double step_x = (j11 * eu - j01 * ev) / det;
    const double step_y = (-j10 * eu + j00 * ev) / det;
    const double step_n = std::hypot(step_x, step_y);
    const double cap = step_n > 10.0 ? 10.0 / step_n : 1.0;
    dx += step_x * cap;
    dy += step_y * cap;
    if (step_n < 0.02) break;
  }

  const double shift_mm = std::hypot(dx, dy);
  if (!std::isfinite(shift_mm) || shift_mm > 18.0) return out;

  out.valid = true;
  out.x = target.top.x + dx;
  out.y = target.top.y + dy;
  out.residual_mm = shift_mm;
  out.area_ratio = best.area / std::max(pred_area, 1.0);
  out.confidence = std::clamp(best.solidity * (1.0 - std::fabs(out.area_ratio - 1.0)), 0.0, 1.0);

  HudState hud;
  hud.expires = std::chrono::steady_clock::now() + std::chrono::milliseconds(550);
  char buf[64];
  std::snprintf(buf, sizeof buf, "SERVO dx=%+.1f dy=%+.1f mm", dx, dy);
  hud.label = buf;
  hud.color = shift_mm >= 1.0 ? cv::Scalar(0, 220, 255) : cv::Scalar(60, 240, 80);
  hud.has_roi = true;
  hud.roi = roi;
  hud.pred_hull = std::move(pred_hull);
  hud.has_pred = true;
  hud.pred_center = cv::Point2f(static_cast<float>(pred_c.x), static_cast<float>(pred_c.y));
  hud.has_obs = true;
  hud.obs_center = cv::Point2f(static_cast<float>(best.center.x), static_cast<float>(best.center.y));
  set_hud(std::move(hud));
  return out;
}

GraspCheck WristCamera::check_grasp(const Target& target, double roll_deg, const Gripper& gripper,
                                    std::uint64_t& frame_seq) {
  if (!cfg_.has_extrinsics) return GraspCheck::Uncertain;
  cv::Mat bgr;
  if (!latest_frame(bgr, frame_seq)) return GraspCheck::Uncertain;
  return check_grasp_image(bgr, target, roll_deg, gripper);
}

GraspCheck WristCamera::check_grasp_image(const cv::Mat& bgr, const Target& target, double roll_deg,
                                          const Gripper& gripper) {
  if (!cfg_.has_extrinsics || cfg_.is_fixed || bgr.empty() || bgr.type() != CV_8UC3) return GraspCheck::Uncertain;
  // 无明显饱和度的白/灰/黑积木不做颜色判空, 防止误触发原地重抓
  if (!target.has_lab || std::hypot(target.lab[1], target.lab[2]) < 14.0) return GraspCheck::Uncertain;

  const auto [sx, sy] = gripper.roll_shift(roll_deg);
  const std::vector<cv::Point3d> pt{{sx, sy, -2.0}};
  std::vector<cv::Point2d> uv;
  cv::projectPoints(pt, cfg_.rvec_cg, cfg_.tvec_cg, cfg_.camera_matrix, cfg_.dist_coeffs, uv);
  const double u = uv[0].x, v = uv[0].y;

  // 在两指尖投影中心周围取判空窗 (上边保留 -115 px, 下边截止在绿色支架 bracket_v 之上)
  const int x0 = std::max(cfg_.min_u, static_cast<int>(std::lround(u - 135.0)));
  const int x1 = std::min(bgr.cols - 4, static_cast<int>(std::lround(u + 115.0)));
  const int y0 = std::max(8, static_cast<int>(std::lround(v - 115.0)));
  const int y1 = std::min(cfg_.bracket_v - 4, static_cast<int>(std::lround(v + 90.0)));
  if (x1 - x0 < 40 || y1 - y0 < 40) return GraspCheck::Uncertain;
  const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);

  const cv::Mat mask = segment_target_color(bgr(roi), target, roi.tl(), cfg_.bracket_u, cfg_.bracket_v);
  const int count = cv::countNonZero(mask);
  const bool holding = count >= cfg_.min_hold_px;

  HudState hud;
  hud.expires = std::chrono::steady_clock::now() + std::chrono::milliseconds(650);
  char buf[64];
  std::snprintf(buf, sizeof buf, holding ? "HOLD OK (%d px)" : "EMPTY! (%d px)", count);
  hud.label = buf;
  hud.color = holding ? cv::Scalar(60, 240, 80) : cv::Scalar(50, 60, 255);
  hud.has_roi = true;
  hud.roi = roi;
  hud.has_pred = true;
  hud.pred_center = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
  set_hud(std::move(hud));
  return holding ? GraspCheck::Holding : GraspCheck::Empty;
}

WristShapeResult WristCamera::classify_target(const Target& target, const control::Position& gantry_at_shot,
                                              std::uint64_t& frame_seq) {
  if (!cfg_.has_extrinsics) return {};
  cv::Mat bgr;
  if (!latest_frame(bgr, frame_seq)) return {};
  return classify_target_image(bgr, target, gantry_at_shot);
}

WristShapeResult WristCamera::classify_target_image(const cv::Mat& bgr, const Target& target,
                                                    const control::Position& gantry_at_shot) {
  WristShapeResult out;
  std::shared_ptr<detector::ShapeClassifier> clf;
  {
    std::lock_guard lk(clf_mu_);
    clf = shape_clf_;
  }
  if (!cfg_.has_extrinsics || !clf || !clf->ready() || bgr.empty() || bgr.type() != CV_8UC3) return out;

  const double H = target.height > 3.0 ? target.height : 20.0;
  const std::vector<cv::Point2d> base_poly = target_base_polygon(target);
  std::vector<cv::Point2f> pred_hull;
  cv::Point2d pred_c;
  double pred_area = 0;
  if (!project_prism_hull(base_poly, target.top.z, H, gantry_at_shot, pred_hull, pred_c, pred_area)) return out;
  if (pred_area < 500.0) return out;

  // 所有棱柱投影顶点必须完全落在无遮挡窗口内 (固定侧边模式检查画面边界; 移动腕部模式避开滑块/夹爪)
  for (const auto& vp : pred_hull) {
    if (cfg_.is_fixed) {
      if (vp.x < 12.0f || vp.x > bgr.cols - 12.0f || vp.y < 12.0f || vp.y > bgr.rows - 12.0f) return out;
    } else {
      if (vp.x < cfg_.min_u || vp.x > cfg_.max_u || vp.y < 16.0f || vp.y > cfg_.max_v ||
          (vp.x + vp.y) > static_cast<float>(cfg_.diag_uv_max)) {
        return out;
      }
    }
  }

  // 把积木 3D 质心换算到相机坐标系, 构建无鱼眼畸变的局部正射针孔采样网格 (耗时 < 0.15 ms)
  const cv::Mat& rvec = cfg_.is_fixed ? cfg_.rvec_cw : cfg_.rvec_cg;
  const cv::Mat& tvec = cfg_.is_fixed ? cfg_.tvec_cw : cfg_.tvec_cg;
  const double ox = cfg_.is_fixed ? 0.0 : gantry_at_shot.x;
  const double oy = cfg_.is_fixed ? 0.0 : gantry_at_shot.y;
  const double oz = cfg_.is_fixed ? 0.0 : gantry_at_shot.z;
  cv::Mat R_c;
  cv::Rodrigues(rvec, R_c);
  const cv::Vec3d p_rel(target.top.x - ox, target.top.y - oy, (target.top.z + 0.5 * H) - oz);
  const cv::Mat p_cam_m = R_c * cv::Mat(p_rel) + tvec;
  const double xc = p_cam_m.at<double>(0, 0), yc = p_cam_m.at<double>(1, 0), zc = p_cam_m.at<double>(2, 0);
  if (zc < 25.0) return out;

  // 在去畸变归一化平面里算所有棱柱顶点的最大张角, 留 35% 背景余量 (与训练集 55~84% 占比一致)
  const double cxn = xc / zc, cyn = yc / zc;
  double max_span = 0.0;
  for (const auto& bp : base_poly) {
    for (const double zz : {target.top.z, target.top.z + H}) {
      const cv::Vec3d qr(bp.x - ox, bp.y - oy, zz - oz);
      const cv::Mat qc = R_c * cv::Mat(qr) + tvec;
      const double qz = qc.at<double>(2, 0);
      if (qz < 15.0) return out;
      max_span = std::max(max_span, std::max(std::fabs(qc.at<double>(0, 0) / qz - cxn),
                                             std::fabs(qc.at<double>(1, 0) / qz - cyn)));
    }
  }
  const double half_n = std::clamp(max_span * 1.38, 0.08, 0.75);
  // 不仅检查积木自身顶点, 还要检查 1.38x 外扩裁剪框四角全部落在无遮挡安全区内
  {
    const std::vector<cv::Point3d> crop_corners{
        {cxn - half_n, cyn - half_n, 1.0}, {cxn + half_n, cyn - half_n, 1.0},
        {cxn + half_n, cyn + half_n, 1.0}, {cxn - half_n, cyn + half_n, 1.0},
    };
    std::vector<cv::Point2d> cproj;
    cv::projectPoints(crop_corners, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), cfg_.camera_matrix, cfg_.dist_coeffs, cproj);
    for (const auto& cp : cproj) {
      if (cfg_.is_fixed) {
        if (cp.x < 4.0 || cp.x > bgr.cols - 4.0 || cp.y < 4.0 || cp.y > bgr.rows - 4.0) return out;
      } else {
        if (cp.x < cfg_.min_u || cp.x > cfg_.max_u || cp.y < 8.0 || cp.y > cfg_.max_v + 12.0 ||
            (cp.x + cp.y) > static_cast<double>(cfg_.diag_uv_max) + 15.0) {
          return out;
        }
      }
    }
  }
  const int sz = clf->input_size();
  std::vector<cv::Point3d> grid3d;
  grid3d.reserve(static_cast<std::size_t>(sz) * static_cast<std::size_t>(sz));
  for (int r = 0; r < sz; ++r) {
    const double yn = cyn + (-1.0 + 2.0 * (r + 0.5) / sz) * half_n;
    for (int c = 0; c < sz; ++c) {
      const double xn = cxn + (-1.0 + 2.0 * (c + 0.5) / sz) * half_n;
      grid3d.emplace_back(xn, yn, 1.0);
    }
  }
  std::vector<cv::Point2d> proj;
  cv::projectPoints(grid3d, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), cfg_.camera_matrix, cfg_.dist_coeffs, proj);
  cv::Mat map_x(sz, sz, CV_32F), map_y(sz, sz, CV_32F);
  for (int r = 0; r < sz; ++r) {
    auto* mx = map_x.ptr<float>(r);
    auto* my = map_y.ptr<float>(r);
    const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(sz);
    for (int c = 0; c < sz; ++c) {
      mx[c] = static_cast<float>(proj[base + static_cast<std::size_t>(c)].x);
      my[c] = static_cast<float>(proj[base + static_cast<std::size_t>(c)].y);
    }
  }
  cv::Mat rect_crop;
  cv::remap(bgr, rect_crop, map_x, map_y, cv::INTER_LINEAR, cv::BORDER_REPLICATE);

  const detector::ShapePrediction pred = clf->classify(rect_crop);
  if (!pred.valid()) return out;

  out.valid = true;
  out.shape = pred.shape;
  out.confidence = pred.confidence;
  out.probs = pred.probs;
  out.embed = pred.embed;

  HudState hud;
  hud.expires = std::chrono::steady_clock::now() + std::chrono::milliseconds(650);
  char buf[72];
  std::snprintf(buf, sizeof buf, "WRIST CLS: %s %.0f%%", out.shape.c_str(), out.confidence * 100.0f);
  hud.label = buf;
  hud.color = cv::Scalar(255, 220, 40);
  hud.pred_hull = std::move(pred_hull);
  hud.has_pred = true;
  hud.pred_center = cv::Point2f(static_cast<float>(pred_c.x), static_cast<float>(pred_c.y));
  set_hud(std::move(hud));
  return out;
}

bool WristCamera::refine_target(Target& target, const control::Position& gantry_at_shot, float wrist_weight) {
  std::shared_ptr<detector::ShapeClassifier> clf;
  {
    std::lock_guard lk(clf_mu_);
    clf = shape_clf_;
  }
  if (!cfg_.has_extrinsics || !clf || !clf->ready()) return false;
  cv::Mat bgr;
  {
    std::lock_guard lk(frame_mu_);
    if (latest_bgr_.empty()) return false;
    bgr = latest_bgr_;
  }
  const WristShapeResult wr = classify_target_image(bgr, target, gantry_at_shot);
  if (!wr.valid) return false;

  const auto& labels = clf->labels();
  detector::ShapePrediction p_wrist;
  p_wrist.shape = wr.shape;
  p_wrist.confidence = wr.confidence;
  p_wrist.probs = wr.probs;
  p_wrist.embed = wr.embed;
  for (std::size_t i = 0; i < labels.size(); ++i) {
    if (labels[i] == wr.shape) {
      p_wrist.class_id = static_cast<int>(i);
      break;
    }
  }

  detector::ShapePrediction p_d435;
  if (!target.shape_probs.empty() && target.shape_probs.size() == labels.size()) {
    p_d435.probs = target.shape_probs;
    p_d435.embed = target.shape_embed;
    p_d435.shape = target.shape;
    p_d435.confidence = target.shape_conf;
    const auto it = std::max_element(p_d435.probs.begin(), p_d435.probs.end());
    p_d435.class_id = static_cast<int>(it - p_d435.probs.begin());
  }

  detector::ShapePrediction fused =
      p_d435.valid() ? detector::ShapeClassifier::fuse(p_d435, 1.0f - wrist_weight, p_wrist, wrist_weight, labels)
                     : p_wrist;
  if (target.width_mm > 5.0f) {
    fused = detector::ShapeClassifier::apply_depth_prior(fused, target.length_mm, target.width_mm, target.fill,
                                                         !target.ridge.empty(), labels);
  }
  if (!fused.valid()) return false;

  const std::string prev_shape = target.shape;
  target.shape = fused.shape;
  target.shape_conf = fused.confidence;
  target.shape_probs = fused.probs;
  target.shape_embed = fused.embed;

  // 深度明确量到顶棱的侧躺三角块 (wedge) 不被 2D 腕部视角覆盖回平顶形状
  if (!target.ridge.empty()) return false;
  // 若 label 形如 "<color>_<shape>" 或 "<color>_<shape>_N", 且融合后形状高置信改判, 更新 label
  if (fused.confidence < 0.55f || target.label.empty()) return false;
  const std::size_t sep1 = target.label.find('_');
  if (sep1 == std::string::npos) return false;
  const std::size_t sep2 = target.label.find('_', sep1 + 1);
  const std::string color_part = target.label.substr(0, sep1);
  const std::string old_shape =
      sep2 == std::string::npos ? target.label.substr(sep1 + 1) : target.label.substr(sep1 + 1, sep2 - sep1 - 1);
  if (old_shape == fused.shape) return false;

  const std::string old_label = target.label;
  target.label = color_part + "_" + fused.shape;
  log::info("三传感器融合复核 (D435i+深度+腕部): ", old_label, " -> ", target.label, " (腕部 ", wr.shape, " ",
            static_cast<int>(std::lround(wr.confidence * 100.0f)), "%, 融合 ",
            static_cast<int>(std::lround(fused.confidence * 100.0f)), "%, 原 ", prev_shape, ")");
  return true;
}

}  // namespace vision::task
