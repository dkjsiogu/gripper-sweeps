// bench_camera: 采集链路测速。满速跑一段时间, 统计帧率、丢帧、转换耗时、延迟和 CPU 占用。
// 用来对比不同设置 (cpu/cuda 转换, sync/async USB, 绑核 ...) 的效果。

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "vision/core/config.hpp"
#include "vision/core/logger.hpp"
#include "vision/pipeline/capture_pipeline.hpp"

namespace {

using vision::Clock;

void usage(const char* argv0) {
  std::cout << "用法: " << argv0 << " [选项]\n"
            << "  -c <文件>          配置文件 (默认: <程序目录>/../config/camera.yaml)\n"
            << "  -t <秒>            测多久 (默认 10)\n"
            << "  --convert <设备>   auto / cpu / cuda\n"
            << "  --usb <模式>       async / sync\n"
            << "  --exposure <us>    曝光时间 (测极限帧率时用小曝光, 例如 1000)\n"
            << "  --fps <N>          相机帧率 (工业相机: 上限, 0 = 不限; RealSense: 彩色和深度的帧率)\n"
            << "  --size <宽x高>     彩色分辨率 (RealSense), 例如 848x480\n"
            << "  --depth-size <宽x高|off>  深度分辨率 (RealSense), off = 不要深度\n"
            << "  --work <ms>        模拟处理端每帧要花多少毫秒 (默认 0)\n"
            << "  --core <N>         采集线程绑到第 N 个 CPU 核\n"
            << "  --rt               采集线程用实时优先级 (需要权限)\n";
}

double cpu_seconds() {
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) +
         static_cast<double>(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) / 1e6;
}

double percentile(std::vector<double>& v, double p) {
  if (v.empty()) return 0;
  const auto idx = static_cast<std::size_t>(p * static_cast<double>(v.size() - 1));
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(idx), v.end());
  return v[idx];
}

}  // namespace

int main(int argc, char** argv) {
  std::string config_path = vision::default_config_path("camera.yaml").string();
  double seconds = 10;
  double work_ms = 0;
  std::string convert, usb, size, depth_size;
  double exposure = -1, fps = -1;
  int core = -2;
  bool realtime = false;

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
    else if (arg == "-t") seconds = std::atof(value().c_str());
    else if (arg == "--convert") convert = value();
    else if (arg == "--usb") usb = value();
    else if (arg == "--exposure") exposure = std::atof(value().c_str());
    else if (arg == "--fps") fps = std::atof(value().c_str());
    else if (arg == "--work") work_ms = std::atof(value().c_str());
    else if (arg == "--size") size = value();
    else if (arg == "--depth-size") depth_size = value();
    else if (arg == "--core") core = std::atoi(value().c_str());
    else if (arg == "--rt") realtime = true;
    else if (arg == "-h" || arg == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      std::cerr << "未知参数: " << arg << "\n";
      usage(argv[0]);
      return 2;
    }
  }

  try {
    const auto fs = vision::open_config(config_path);
    auto cam = vision::CameraConfig::from_yaml(fs["camera"]);
    auto pc = vision::PipelineConfig::from_yaml(fs["pipeline"]);
    if (!convert.empty()) pc.convert = convert;
    if (!usb.empty()) cam.usb_mode = usb;
    if (exposure > 0) {
      cam.exposure_auto = false;
      cam.exposure_us = exposure;
    }
    if (fps >= 0) cam.frame_rate = fps;
    auto parse_size = [](const std::string& text, int& w, int& h) {
      if (std::sscanf(text.c_str(), "%dx%d", &w, &h) != 2) throw std::runtime_error("尺寸要写成 宽x高, 例如 848x480");
    };
    if (!size.empty()) parse_size(size, cam.width, cam.height);
    if (!depth_size.empty()) {
      if (depth_size == "off") {
        cam.depth.enable = false;
      } else {
        parse_size(depth_size, cam.depth.width, cam.depth.height);
        cam.depth.enable = true;
      }
    }
    if (core >= -1) pc.cpu_core = core;
    if (realtime) pc.realtime = true;

    auto pipeline = vision::CapturePipeline::create(cam, pc);
    pipeline->start();

    // 预热 1 秒 (让 USB、GPU、缓冲池都进入稳定状态), 然后清零统计重新计
    vision::Frame frame;
    std::uint64_t seq = 0;
    const auto warm_end = Clock::now() + std::chrono::seconds(1);
    while (Clock::now() < warm_end) pipeline->wait_frame(frame, seq, 200);
    pipeline->reset_stats();

    std::vector<double> latency_ms;
    std::vector<double> capture_latency_ms;  // 从相机开始送出这一帧算 (相机支持时才有)
    latency_ms.reserve(static_cast<std::size_t>(seconds * 400));
    std::uint64_t consumed = 0;
    const double cpu0 = cpu_seconds();
    const auto t0 = Clock::now();
    const auto t_end = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));

    while (Clock::now() < t_end) {
      if (!pipeline->wait_frame(frame, seq, 200)) {
        if (!pipeline->running()) break;
        continue;
      }
      const auto now = Clock::now();
      latency_ms.push_back(std::chrono::duration<double, std::milli>(now - frame.host_timestamp).count());
      if (frame.capture_timestamp != Clock::time_point{}) {
        capture_latency_ms.push_back(std::chrono::duration<double, std::milli>(now - frame.capture_timestamp).count());
      }
      ++consumed;
      if (work_ms > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(work_ms));
    }

    const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
    const double cpu = cpu_seconds() - cpu0;
    const auto st = pipeline->stats();
    pipeline->stop();
    if (!pipeline->error().empty()) vision::log::error("采集线程出错: ", pipeline->error());

    double lat_avg = 0;
    for (double v : latency_ms) lat_avg += v;
    if (!latency_ms.empty()) lat_avg /= static_cast<double>(latency_ms.size());
    const double lat_p99 = percentile(latency_ms, 0.99);

    std::printf("\n========== 测速结果 (%.1f 秒) ==========\n", wall);
    const std::string exposure = cam.exposure_auto.value_or(false) ? "自动"
                                 : cam.exposure_us ? std::to_string(static_cast<int>(*cam.exposure_us)) + " us"
                                                   : "相机默认";
    if (cam.backend == "realsense") {
      std::printf("设置           %s  彩色 %dx%d%s  @ %.0f fps  转换=%s  曝光=%s  处理端模拟耗时=%.1f ms\n",
                  cam.backend.c_str(), frame.image.cols, frame.image.rows,
                  cam.depth.enable
                      ? ("  深度 " + std::to_string(cam.depth.width) + "x" + std::to_string(cam.depth.height)).c_str()
                      : "",
                  cam.frame_rate.value_or(30), pipeline->converter().device(), exposure.c_str(), work_ms);
    } else {
      std::printf("设置           转换=%s  USB=%s  曝光=%s  处理端模拟耗时=%.1f ms\n",
                  pipeline->converter().device(), cam.usb_mode.c_str(), exposure.c_str(), work_ms);
    }
    std::printf("相机出图       %7.1f fps   (驱动: 完成 %llu, 坏帧 %llu, 缓冲区不够丢帧 %llu)\n",
                static_cast<double>(st.frames) / wall, static_cast<unsigned long long>(st.camera.completed),
                static_cast<unsigned long long>(st.camera.failures),
                static_cast<unsigned long long>(st.camera.underruns));
    std::printf("USB 丢帧       %7llu 帧   (相机帧号跳号)\n", static_cast<unsigned long long>(st.lost));
    std::printf("格式转换       平均 %.3f ms, 最大 %.3f ms\n", st.convert_ms_avg, st.convert_ms_max);
    if (st.depth_frames > 0) {
      std::printf("深度对齐 (%s) 平均 %.3f ms, 最大 %.3f ms   (%llu 帧带深度)\n", pipeline->depth_device(),
                  st.depth_ms_avg, st.depth_ms_max, static_cast<unsigned long long>(st.depth_frames));
    }
    std::printf("处理端拿到     %7.1f fps   (来不及处理被新帧覆盖 %llu 帧)\n", static_cast<double>(consumed) / wall,
                static_cast<unsigned long long>(st.not_consumed));
    std::printf("延迟           平均 %.2f ms, P99 %.2f ms   (图像到达 -> 处理端拿到, 含转换)\n", lat_avg, lat_p99);
    if (!capture_latency_ms.empty()) {
      double cap_avg = 0;
      for (double v : capture_latency_ms) cap_avg += v;
      cap_avg /= static_cast<double>(capture_latency_ms.size());
      std::printf("端到端延迟     平均 %.2f ms, P99 %.2f ms   (相机开始送出这一帧 -> 处理端拿到, 含 USB 传输和驱动)\n",
                  cap_avg, percentile(capture_latency_ms, 0.99));
    }
    std::printf("CPU 占用       %6.1f %%     (整个进程, 按单核算; 6 核全满 = 600%%)\n", 100.0 * cpu / wall);
    return 0;
  } catch (const std::exception& e) {
    vision::log::error(e.what());
    return 1;
  }
}
