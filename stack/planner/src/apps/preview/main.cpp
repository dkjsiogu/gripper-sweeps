// preview: 在 Jetson 桌面上实时显示相机画面, 并显示画面中心的清晰度, 方便调焦距/光圈。
//
// 远程启动 (显示在 Jetson 自己的屏幕上):
//   DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority ./bin/preview
// 窗口里按键: q/Esc 退出, r 清零最高清晰度, s 保存当前画面
// 也可以 Ctrl-C 结束 (会正常释放相机)。

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/core/config.hpp"
#include "vision/core/logger.hpp"
#include "vision/pipeline/capture_pipeline.hpp"

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

constexpr const char* kWindow = "vision preview";

/// 清晰度: 拉普拉斯响应的方差。越清晰边缘越锐利, 数值越大。只有同一场景下比较才有意义。
double sharpness(const cv::Mat& bgr, const cv::Rect& roi) {
  cv::Mat gray, lap;
  cv::cvtColor(bgr(roi), gray, cv::COLOR_BGR2GRAY);
  cv::Laplacian(gray, lap, CV_32F);
  cv::Scalar mean, stddev;
  cv::meanStdDev(lap, mean, stddev);
  return stddev[0] * stddev[0];
}

/// 带黑边的白字 (任何背景上都看得清)
void label(cv::Mat& img, const std::string& text, cv::Point org, double scale = 0.8) {
  cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), 5, cv::LINE_AA);
  cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
}

}  // namespace

int main(int argc, char** argv) {
  std::string config_path = vision::default_config_path("camera.yaml").string();
  double exposure = -1;
  int display_width = 1080;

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
    } else if (arg == "--exposure") {
      exposure = std::atof(value().c_str());
    } else if (arg == "--width") {
      display_width = std::max(320, std::atoi(value().c_str()));
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "用法: " << argv[0] << " [-c 配置] [--exposure 微秒 (不填=自动曝光)] [--width 窗口宽度]\n";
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
    auto cam = vision::CameraConfig::from_yaml(fs["camera"]);
    const auto pc = vision::PipelineConfig::from_yaml(fs["pipeline"]);
    if (exposure > 0) {
      cam.exposure_auto = false;
      cam.exposure_us = exposure;
    } else {
      // 预览默认自动曝光 + 自动增益, 什么光线下都能看清
      cam.exposure_auto = true;
      cam.gain_auto = true;
    }

    auto pipeline = vision::CapturePipeline::create(cam, pc);
    pipeline->start();

    cv::namedWindow(kWindow, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::resizeWindow(kWindow, display_width, display_width * 3 / 4);
    vision::log::info("预览窗口已打开 (q/Esc 退出, r 清零最高清晰度, s 保存画面)");

    vision::Frame frame;
    std::uint64_t seq = 0;
    double best = 0;
    int snapshots = 0;
    int shown = 0;
    std::uint64_t camera_frames_mark = 0;
    double display_fps = 0, camera_fps = 0;
    auto tick = vision::Clock::now();

    while (!g_stop) {
      if (!pipeline->wait_frame(frame, seq, 500)) {
        if (!pipeline->running()) break;
        if (const int key = cv::waitKey(1); key == 'q' || key == 27) break;
        continue;
      }

      const cv::Mat& img = frame.image;
      const cv::Rect roi(img.cols / 3, img.rows / 3, img.cols / 3, img.rows / 3);
      const double s = sharpness(img, roi);
      best = std::max(best, s);

      // 缩小后再画字, 不改动原始帧
      const double scale = static_cast<double>(display_width) / img.cols;
      cv::Mat view;
      cv::resize(img, view, cv::Size(display_width, static_cast<int>(img.rows * scale)), 0, 0, cv::INTER_AREA);

      const double ratio = best > 0 ? s / best : 0;
      const cv::Scalar color = ratio > 0.9 ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 200, 255);
      const cv::Rect roi_view(static_cast<int>(roi.x * scale), static_cast<int>(roi.y * scale),
                              static_cast<int>(roi.width * scale), static_cast<int>(roi.height * scale));
      cv::rectangle(view, roi_view, color, 2);

      // 清晰度条: 越接近最高值越满
      const int bar_w = view.cols - 40;
      cv::rectangle(view, cv::Rect(20, view.rows - 40, bar_w, 20), cv::Scalar(60, 60, 60), cv::FILLED);
      cv::rectangle(view, cv::Rect(20, view.rows - 40, static_cast<int>(bar_w * ratio), 20), color, cv::FILLED);

      ++shown;
      const double dt = std::chrono::duration<double>(vision::Clock::now() - tick).count();
      if (dt >= 1.0) {
        const auto st = pipeline->stats();
        display_fps = shown / dt;
        camera_fps = static_cast<double>(st.frames - camera_frames_mark) / dt;
        camera_frames_mark = st.frames;
        shown = 0;
        tick = vision::Clock::now();
        std::printf("清晰度 %8.1f   最高 %8.1f   (%3.0f%%)   相机 %5.1f fps\n", s, best, ratio * 100, camera_fps);
        std::fflush(stdout);
      }

      char line[128];
      std::snprintf(line, sizeof(line), "Sharpness %.0f   max %.0f   (%.0f%%)", s, best, ratio * 100);
      label(view, line, cv::Point(20, 40));
      std::snprintf(line, sizeof(line), "camera %.0f fps   display %.0f fps   %dx%d", camera_fps, display_fps,
                    img.cols, img.rows);
      label(view, line, cv::Point(20, 75), 0.6);
      label(view, "q: quit   r: reset max   s: save snapshot", cv::Point(20, view.rows - 55), 0.6);

      cv::imshow(kWindow, view);
      const int key = cv::waitKey(1);
      if (key == 'q' || key == 27) break;
      if (key == 'r') best = 0;
      if (key == 's') {
        const std::string name = "snapshot_" + std::to_string(++snapshots) + ".png";
        cv::imwrite(name, img);
        vision::log::info("已保存 ", name);
      }
    }

    pipeline->stop();
    cv::destroyAllWindows();
    vision::log::info("预览已关闭");
    return 0;
  } catch (const std::exception& e) {
    vision::log::error(e.what());
    return 1;
  }
}
