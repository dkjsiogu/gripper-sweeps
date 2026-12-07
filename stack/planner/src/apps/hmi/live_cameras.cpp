#include "live_cameras.hpp"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifdef VISION_HMI_REALSENSE
#include <librealsense2/rs.hpp>
#endif

#include "vision/hmi/board.hpp"

namespace vision::hmi {
namespace {

namespace fs = std::filesystem;

std::string read_first_line(const fs::path& p) {
  std::ifstream in(p);
  std::string s;
  std::getline(in, s);
  return s;
}

/// 扫描 /sys/class/video4linux 找非 RealSense 的 USB 腕部相机 (能打开且支持捕获的第一个节点)
std::vector<std::string> find_wrist_devices() {
  std::vector<std::string> devs;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/sys/class/video4linux", ec)) {
    const std::string name = read_first_line(entry.path() / "name");
    if (name.empty() || name.find("RealSense") != std::string::npos) continue;
    devs.push_back("/dev/" + entry.path().filename().string());
  }
  std::sort(devs.begin(), devs.end());
  return devs;
}

struct V4l2Wrist {
  int fd = -1;
  struct Buf {
    void* start = nullptr;
    std::size_t length = 0;
  };
  std::vector<Buf> bufs;
  bool streaming = false;
  int width = 0, height = 0;
  std::uint32_t pixfmt = 0;

  ~V4l2Wrist() { close(); }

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
    // 优先 MJPG 1280x720 (拿到完整 16:9 广角视野; 640x480 会裁切左右边缘)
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

  /// 读取一帧并解码缩放至 <= kImageMaxWidth x kImageMaxHeight 的 BGR
  bool read_bgr(cv::Mat& out, int timeout_ms = 200) {
    if (fd < 0 || !streaming) return false;
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(fd, &fds);
    timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    const int r = select(fd + 1, &fds, nullptr, nullptr, &tv);
    if (r <= 0) return false;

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
        if (bgr.cols > kImageMaxWidth || bgr.rows > kImageMaxHeight) {
          const double s = std::min(static_cast<double>(kImageMaxWidth) / bgr.cols,
                                    static_cast<double>(kImageMaxHeight) / bgr.rows);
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

LiveCameras::LiveCameras() {
  d435_thread_ = std::thread([this] { d435_loop(); });
  wrist_thread_ = std::thread([this] { wrist_loop(); });
}

LiveCameras::~LiveCameras() {
  stop_ = true;
  if (d435_thread_.joinable()) d435_thread_.join();
  if (wrist_thread_.joinable()) wrist_thread_.join();
  std::error_code ec;
  fs::remove(kCamBusyFlag, ec);
}

void LiveCameras::set_paused(bool paused) { paused_.store(paused, std::memory_order_release); }

bool LiveCameras::should_pause() const {
  if (paused_.load(std::memory_order_acquire)) return true;
  std::error_code ec;
  return fs::exists(kCamPauseFlag, ec);
}

void LiveCameras::update_busy_flag() {
  const bool busy = d435_open_.load(std::memory_order_acquire) || wrist_open_.load(std::memory_order_acquire);
  const bool prev = holding_.exchange(busy, std::memory_order_acq_rel);
  if (busy == prev) return;
  std::error_code ec;
  if (busy) {
    std::ofstream f(kCamBusyFlag);
    f << getpid() << "\n";
  } else {
    fs::remove(kCamBusyFlag, ec);
  }
}

bool LiveCameras::d435(std::vector<std::uint8_t>& bgr, int& width, int& height, std::uint64_t& seq, std::int64_t* unix_ms) {
  std::lock_guard lk(d435_.mu);
  if (d435_.seq == seq || d435_.bgr.empty()) return false;
  bgr = d435_.bgr;
  width = d435_.width;
  height = d435_.height;
  seq = d435_.seq;
  if (unix_ms) *unix_ms = d435_.unix_ms;
  return true;
}

bool LiveCameras::wrist(std::vector<std::uint8_t>& bgr, int& width, int& height, std::uint64_t& seq, std::int64_t* unix_ms) {
  std::lock_guard lk(wrist_.mu);
  if (wrist_.seq == seq || wrist_.bgr.empty()) return false;
  bgr = wrist_.bgr;
  width = wrist_.width;
  height = wrist_.height;
  seq = wrist_.seq;
  if (unix_ms) *unix_ms = wrist_.unix_ms;
  return true;
}

void LiveCameras::d435_loop() {
#ifdef VISION_HMI_REALSENSE
  while (!stop_) {
    if (should_pause()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
      continue;
    }
    try {
      rs2::pipeline pipe;
      rs2::config cfg;
      cfg.enable_stream(RS2_STREAM_COLOR, 640, 360, RS2_FORMAT_BGR8, 30);
      pipe.start(cfg);
      d435_open_.store(true, std::memory_order_release);
      update_busy_flag();
      auto last_pub = std::chrono::steady_clock::now() - std::chrono::seconds(1);
      while (!stop_ && !should_pause()) {
        rs2::frameset fs;
        if (!pipe.try_wait_for_frames(&fs, 120)) continue;
        rs2::video_frame vf = fs.get_color_frame();
        if (!vf) continue;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_pub < std::chrono::milliseconds(55)) continue;  // ~18 fps 流畅预览
        last_pub = now;
        const int w = vf.get_width(), h = vf.get_height();
        const int stride = vf.get_stride_in_bytes();
        const auto* src = static_cast<const std::uint8_t*>(vf.get_data());
        std::lock_guard lk(d435_.mu);
        d435_.width = w;
        d435_.height = h;
        d435_.bgr.resize(static_cast<std::size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y)
          std::memcpy(d435_.bgr.data() + static_cast<std::size_t>(y) * w * 3,
                      src + static_cast<std::size_t>(y) * stride, static_cast<std::size_t>(w) * 3);
        d435_.unix_ms = unix_ms_now();
        ++d435_.seq;
      }
      pipe.stop();
    } catch (const std::exception&) {
    }
    d435_open_.store(false, std::memory_order_release);
    update_busy_flag();
    for (int i = 0; i < 15 && !stop_ && !should_pause(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
  }
#endif
}

void LiveCameras::wrist_loop() {
  while (!stop_) {
    if (should_pause()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
      continue;
    }
    V4l2Wrist cam;
    if (cam.open_any()) {
      wrist_open_.store(true, std::memory_order_release);
      update_busy_flag();
      auto last_pub = std::chrono::steady_clock::now() - std::chrono::seconds(1);
      cv::Mat bgr;
      int fails = 0;
      while (!stop_ && !should_pause()) {
        if (!cam.read_bgr(bgr, 120)) {
          if (++fails > 20) break;  // 相机断开, 重连
          continue;
        }
        fails = 0;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_pub < std::chrono::milliseconds(55)) continue;  // ~18 fps
        last_pub = now;
        const int w = bgr.cols, h = bgr.rows;
        std::lock_guard lk(wrist_.mu);
        wrist_.width = w;
        wrist_.height = h;
        wrist_.bgr.resize(static_cast<std::size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y)
          std::memcpy(wrist_.bgr.data() + static_cast<std::size_t>(y) * w * 3, bgr.ptr<std::uint8_t>(y),
                      static_cast<std::size_t>(w) * 3);
        wrist_.unix_ms = unix_ms_now();
        ++wrist_.seq;
      }
      cam.close();
    }
    wrist_open_.store(false, std::memory_order_release);
    update_busy_flag();
    for (int i = 0; i < 15 && !stop_ && !should_pause(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
  }
}

}  // namespace vision::hmi
