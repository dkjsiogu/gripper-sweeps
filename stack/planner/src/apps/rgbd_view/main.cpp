// rgbd_view: 在 Jetson 桌面上实时显示 RGB-D 相机的彩色图和 (对齐后的) 深度图。
//
//   - 左边彩色, 右边深度 (近 = 红, 远 = 蓝, 黑 = 测不到)。深度的颜色范围默认自动跟着画面走
//   - 左上角: 彩色和深度各自的分辨率; 相机实际帧率和窗口实际刷新的帧率 (两个不一样说明显示跟不上)
//   - 鼠标指到哪里, 就显示那一点的距离和三维坐标 (彩色相机坐标系, 毫米)
//   - b: 把深度叠在彩色图上, 用来检查对齐准不准 (物体边缘应该重合)
//
// 窗口按 1:1 像素显示 (不再让窗口系统二次缩放), 默认 1280 宽: 两个画面各 640x360, 正好是 1280x720 的一半。
// 屏幕更大可以加 --width 1920 等。
//
// 远程启动 (显示在 Jetson 自己的屏幕上):
//   DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority ./bin/rgbd_view
// 窗口里按键: q/Esc 退出, b 切换叠加显示, a 深度颜色自动/手动, [ ] 手动调最远距离, s 保存 (彩色 png + 16 位深度 png)

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/core/config.hpp"
#include "vision/core/logger.hpp"
#include "vision/pipeline/capture_pipeline.hpp"

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

constexpr const char* kWindow = "rgbd view";

/// 鼠标位置 (窗口图像坐标)
struct Mouse {
  std::mutex mutex;
  cv::Point pos{-1, -1};
};

void on_mouse(int event, int x, int y, int, void* user) {
  if (event != cv::EVENT_MOUSEMOVE) return;
  auto* m = static_cast<Mouse*>(user);
  std::lock_guard<std::mutex> lock(m->mutex);
  m->pos = {x, y};
}

/// 一点附近 (5x5) 有效深度的中值, 毫米; 0 = 附近都测不到
int depth_at(const cv::Mat& depth, cv::Point p, int radius = 2) {
  std::vector<std::uint16_t> values;
  for (int y = std::max(0, p.y - radius); y <= std::min(depth.rows - 1, p.y + radius); ++y) {
    for (int x = std::max(0, p.x - radius); x <= std::min(depth.cols - 1, p.x + radius); ++x) {
      const std::uint16_t d = depth.at<std::uint16_t>(y, x);
      if (d) values.push_back(d);
    }
  }
  if (values.empty()) return 0;
  std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
  return values[values.size() / 2];
}

/// 有效深度的 2% 和 98% 分位数 (毫米), 用来自动定颜色范围; 有效点太少时返回 false
bool depth_percentiles(const cv::Mat& depth, int& lo, int& hi) {
  std::vector<std::uint16_t> values;
  values.reserve(depth.total() / 4);
  for (int y = 0; y < depth.rows; y += 2) {
    const auto* row = depth.ptr<std::uint16_t>(y);
    for (int x = 0; x < depth.cols; x += 2) {
      if (row[x]) values.push_back(row[x]);
    }
  }
  if (values.size() < 100) return false;
  const auto at = [&](double q) {
    auto it = values.begin() + static_cast<std::ptrdiff_t>(q * (values.size() - 1));
    std::nth_element(values.begin(), it, values.end());
    return static_cast<int>(*it);
  };
  lo = at(0.02);
  hi = at(0.98);
  return true;
}

/// 深度 (毫米) -> 伪彩色: near_mm 以内最红, far_mm 以外最蓝, 测不到的是黑色
cv::Mat colorize(const cv::Mat& depth, int near_mm, int far_mm) {
  // 255 - (d - near) * 255 / (far - near), convertTo 会自动截到 0..255
  cv::Mat scaled;
  const double alpha = -255.0 / std::max(1, far_mm - near_mm);
  depth.convertTo(scaled, CV_8U, alpha, 255.0 - alpha * near_mm);
  cv::Mat color;
  cv::applyColorMap(scaled, color, cv::COLORMAP_JET);
  color.setTo(cv::Scalar(0, 0, 0), depth == 0);
  return color;
}

/// 带黑边的白字 (任何背景上都看得清)
void label(cv::Mat& img, const std::string& text, cv::Point org, double scale = 0.5) {
  cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
  cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

/// 每秒更新一次的计数器
struct Rate {
  vision::Clock::time_point mark = vision::Clock::now();
  std::uint64_t count = 0;
  double value = -1;  ///< -1 = 还没测出来

  /// 过了一秒就更新 value, 返回 true
  bool update(std::uint64_t total) {
    const double dt = std::chrono::duration<double>(vision::Clock::now() - mark).count();
    if (dt < 1.0) return false;
    value = static_cast<double>(total - count) / dt;
    count = total;
    mark = vision::Clock::now();
    return true;
  }
  std::string text() const {
    if (value < 0) return "--";
    char s[16];
    std::snprintf(s, sizeof(s), "%.1f", value);
    return s;
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string config_path = vision::default_config_path("camera.yaml").string();
  int display_width = 1280;
  int far_mm = 0;  // 0 = 自动

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << arg << " 后面缺少参数\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "-c") {
      config_path = value();
    } else if (arg == "--width") {
      display_width = std::max(640, std::atoi(value().c_str()));
    } else if (arg == "--far") {
      far_mm = std::max(100, std::atoi(value().c_str()));
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "用法: " << argv[0]
                << " [-c 配置] [--width 窗口宽度, 默认 1280] [--far 深度颜色的最远距离 (毫米), 默认自动]\n";
      return 0;
    } else {
      std::cerr << "未知参数: " << arg << "\n";
      return 2;
    }
  }

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  try {
    const auto fs = vision::open_config(config_path);
    const auto cam = vision::CameraConfig::from_yaml(fs["camera"]);
    const auto pc = vision::PipelineConfig::from_yaml(fs["pipeline"]);
    if (!cam.depth.enable) vision::log::warn("配置里没有打开深度 (camera.depth.enable), 只显示彩色图");

    auto pipeline = vision::CapturePipeline::create(cam, pc);
    pipeline->start();

    Mouse mouse;
    // AUTOSIZE: 窗口大小 = 图像大小, 像素 1:1 显示。NORMAL 窗口超出屏幕时会被窗口系统再缩放一次, 画面变糊
    cv::namedWindow(kWindow, cv::WINDOW_AUTOSIZE);
    cv::setMouseCallback(kWindow, on_mouse, &mouse);
    vision::log::info("RGB-D 窗口已打开 (q/Esc 退出, b 叠加显示, a 自动/手动颜色范围, [ ] 调最远距离, s 保存)");

    vision::Frame frame;
    std::uint64_t seq = 0;
    bool overlay = false;
    bool auto_range = far_mm == 0;
    double near_f = 0, far_f = 0;  // 自动范围 (平滑过, 免得颜色闪)
    int near_mm = 100;
    if (far_mm == 0) far_mm = 1000;
    int saved = 0;
    std::uint64_t shown = 0;
    Rate camera_rate, display_rate;

    while (!g_stop) {
      if (!pipeline->wait_frame(frame, seq, 500)) {
        if (!pipeline->running()) break;
        if (const int key = cv::waitKey(1); key == 'q' || key == 27) break;
        continue;
      }

      const cv::Mat& img = frame.image;
      const bool has_depth = frame.has_depth();
      const int panels = (has_depth && !overlay) ? 2 : 1;
      const int panel_w = display_width / 2;
      const double scale = static_cast<double>(panel_w) / img.cols;
      const int panel_h = static_cast<int>(img.rows * scale);
      const cv::Size panel(panel_w, panel_h);

      // 深度先缩到显示大小再上色 (少算很多像素)
      cv::Mat depth_small, depth_color;
      if (has_depth) {
        cv::resize(frame.depth, depth_small, panel, 0, 0, cv::INTER_NEAREST);
        if (auto_range) {
          int lo = 0, hi = 0;
          if (depth_percentiles(depth_small, lo, hi)) {
            if (far_f == 0) {
              near_f = lo;
              far_f = hi;
            } else {
              near_f += 0.1 * (lo - near_f);
              far_f += 0.1 * (hi - far_f);
            }
            near_mm = static_cast<int>(near_f);
            far_mm = std::max(near_mm + 20, static_cast<int>(far_f));
          }
        }
        depth_color = colorize(depth_small, near_mm, far_mm);
      }

      cv::Mat left;
      cv::resize(img, left, panel, 0, 0, cv::INTER_AREA);
      if (has_depth && overlay) cv::addWeighted(left, 0.5, depth_color, 0.5, 0, left);
      cv::Mat view(panel_h, panel_w * panels, CV_8UC3);
      left.copyTo(view(cv::Rect(0, 0, panel_w, panel_h)));
      if (panels == 2) depth_color.copyTo(view(cv::Rect(panel_w, 0, panel_w, panel_h)));

      // 鼠标指的点 (两个画面都可以指, 对应同一个像素) -> 原图坐标
      cv::Point m;
      {
        std::lock_guard<std::mutex> lock(mouse.mutex);
        m = mouse.pos;
      }
      if (m.x >= 0 && m.y >= 0 && m.y < panel_h) {
        const int px = m.x % panel_w;
        const cv::Point p(std::min(img.cols - 1, static_cast<int>(px / scale)),
                          std::min(img.rows - 1, static_cast<int>(m.y / scale)));
        for (int k = 0; k < panels; ++k) {
          const cv::Point c(px + k * panel_w, m.y);
          cv::drawMarker(view, c, cv::Scalar(255, 255, 255), cv::MARKER_CROSS, 20, 2);
        }
        char text[160];
        if (has_depth) {
          const int d = depth_at(frame.depth, p);
          if (d > 0 && frame.intrinsics.valid()) {
            const auto& in = frame.intrinsics;
            const double X = (p.x - in.cx) / in.fx * d;
            const double Y = (p.y - in.cy) / in.fy * d;
            std::snprintf(text, sizeof(text), "(%d,%d)  Z %d mm   X %.0f  Y %.0f mm", p.x, p.y, d, X, Y);
          } else {
            std::snprintf(text, sizeof(text), "(%d,%d)  no depth", p.x, p.y);
          }
        } else {
          std::snprintf(text, sizeof(text), "(%d,%d)", p.x, p.y);
        }
        label(view, text, cv::Point(10, 88));
      }

      const auto st = pipeline->stats();
      if (camera_rate.update(st.frames)) {
        display_rate.update(shown);
        if (has_depth) {
          const cv::Point center(img.cols / 2, img.rows / 2);
          const double valid = 100.0 * cv::countNonZero(frame.depth) / static_cast<double>(frame.depth.total());
          std::printf("相机 %s fps   显示 %s fps   中心距离 %5d mm   有效深度 %4.1f%%   深度颜色 %d-%d mm   "
                      "转换 %.2f ms   对齐 %.2f ms\n",
                      camera_rate.text().c_str(), display_rate.text().c_str(), depth_at(frame.depth, center), valid,
                      near_mm, far_mm, st.convert_ms_avg, st.depth_ms_avg);
        } else {
          std::printf("相机 %s fps   显示 %s fps\n", camera_rate.text().c_str(), display_rate.text().c_str());
        }
        std::fflush(stdout);
      }

      // 左上角: 第 1 行分辨率, 第 2 行帧率, 第 3 行深度颜色范围
      char line[200];
      if (has_depth) {
        std::snprintf(line, sizeof(line), "color %dx%d   depth %dx%d (aligned to color)", img.cols, img.rows,
                      cam.depth.width, cam.depth.height);
      } else {
        std::snprintf(line, sizeof(line), "color %dx%d", img.cols, img.rows);
      }
      label(view, line, cv::Point(10, 22));
      std::snprintf(line, sizeof(line), "camera %s fps   display %s fps   lost %llu", camera_rate.text().c_str(),
                    display_rate.text().c_str(), static_cast<unsigned long long>(st.lost));
      label(view, line, cv::Point(10, 44));
      if (has_depth) {
        std::snprintf(line, sizeof(line), "depth colors %d-%d mm (%s)%s", near_mm, far_mm,
                      auto_range ? "auto" : "manual", overlay ? "   [overlay]" : "");
        label(view, line, cv::Point(10, 66));
      }
      label(view, "q quit  b overlay  a auto range  [ ] far  s save", cv::Point(10, view.rows - 10));

      cv::imshow(kWindow, view);
      ++shown;
      const int key = cv::waitKey(1);
      if (key == 'q' || key == 27) break;
      if (key == 'b') overlay = !overlay;
      if (key == 'a') {
        auto_range = !auto_range;
        far_f = 0;  // 重新开始平滑
      }
      if (key == ']' || key == '[') {
        auto_range = false;
        const int step = std::max(10, (far_mm - near_mm) / 10 / 10 * 10);
        far_mm = key == ']' ? std::min(10000, far_mm + step) : std::max(near_mm + 20, far_mm - step);
      }
      if (key == 's') {
        const std::string base = "rgbd_" + std::to_string(++saved);
        cv::imwrite(base + "_color.png", img);
        if (has_depth) cv::imwrite(base + "_depth.png", frame.depth);  // 16 位 png, 单位毫米
        vision::log::info("已保存 ", base, "_color.png", has_depth ? " / " + base + "_depth.png" : "");
      }
    }

    pipeline->stop();
    cv::destroyAllWindows();
    vision::log::info("RGB-D 窗口已关闭");
    return 0;
  } catch (const std::exception& e) {
    vision::log::error(e.what());
    return 1;
  }
}
