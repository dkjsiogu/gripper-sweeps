// grab_one: 按配置启动采集流水线, 取一张图保存下来。
// 这是最简单的 demo, 也可以用来快速检查相机是否正常。
// 同时存内参 <名字>.yml; 深度相机还会多存两张: <名字>_depth.png (16 位, 单位毫米, 0 = 测不到) 和
// <名字>_depth_vis.png (伪彩色, 看着方便)。存下来的一帧可以用 blocks_view --load 离线识别。

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/camera/camera.hpp"
#include "vision/core/config.hpp"
#include "vision/core/frame_io.hpp"
#include "vision/core/logger.hpp"
#include "vision/pipeline/capture_pipeline.hpp"

namespace {

void usage(const char* argv0) {
  std::cout << "用法: " << argv0 << " [选项]\n"
            << "  -c, --config <文件>   配置文件 (默认: <程序目录>/../config/camera.yaml)\n"
            << "  -o, --output <文件>   保存的图片 (默认: frame.png); 内参存 <名字>.yml, 深度相机另存 <名字>_depth.png 和 _depth_vis.png\n"
            << "  -w, --warmup <N>      先跳过 N 帧再保存, 让曝光稳定下来 (默认: 3)\n"
            << "      --convert <设备>  格式转换在哪做: auto / cpu / cuda (默认按配置)\n"
            << "  -l, --list            列出能找到的相机\n"
            << "  -h, --help            显示帮助\n";
}

int list(const std::string& backend) {
  const auto cameras = vision::list_cameras(backend);
  if (cameras.empty()) {
    std::cout << "没有找到相机 (后端: " << backend << ")\n";
    return 1;
  }
  for (const auto& c : cameras) {
    std::cout << c.vendor << " " << c.model << "  序列号: " << c.serial << "  ID: " << c.id << "\n";
  }
  return 0;
}

/// 深度图另存两张, 并打印深度的分布 (装相机时看距离、看有多少地方测不到)
void save_depth(const vision::Frame& frame, const std::string& output) {
  const std::filesystem::path out(output);
  const std::string base = (out.parent_path() / out.stem()).string();

  std::vector<std::uint16_t> v;
  v.reserve(frame.depth.total());
  for (int r = 0; r < frame.depth.rows; ++r) {
    const auto* row = frame.depth.ptr<std::uint16_t>(r);
    for (int c = 0; c < frame.depth.cols; ++c) {
      if (row[c]) v.push_back(row[c]);
    }
  }
  if (v.empty()) {
    vision::log::warn("深度图全是 0 (什么都没测到)");
    return;
  }
  auto pct = [&](double q) {
    auto it = v.begin() + static_cast<std::ptrdiff_t>(q * static_cast<double>(v.size() - 1));
    std::nth_element(v.begin(), it, v.end());
    return static_cast<double>(*it);
  };
  const double lo = pct(0.02), med = pct(0.5), hi = pct(0.98);

  // 伪彩色: 近 = 红, 远 = 蓝 (按 2% ~ 98% 的范围拉伸), 测不到 = 黑
  cv::Mat d8, vis;
  const double scale = hi > lo ? 255.0 / (hi - lo) : 1.0;
  frame.depth.convertTo(d8, CV_8U, -scale, hi * scale);
  cv::applyColorMap(d8, vis, cv::COLORMAP_TURBO);
  vis.setTo(cv::Scalar::all(0), frame.depth == 0);
  cv::imwrite(base + "_depth_vis.png", vis);

  const auto center = frame.depth.at<std::uint16_t>(frame.depth.rows / 2, frame.depth.cols / 2);
  vision::log::info("深度: 有效像素 ", 100.0 * static_cast<double>(v.size()) / static_cast<double>(frame.depth.total()),
                    "%, 2%/50%/98% 分位 ", lo, " / ", med, " / ", hi, " mm, 画面中心 ", center, " mm");
  vision::log::info("已保存 ", base, "_depth.png (16 位, 毫米) 和 ", base, "_depth_vis.png (看着方便)");
}

}  // namespace

int main(int argc, char** argv) {
  std::string config_path = vision::default_config_path("camera.yaml").string();
  std::string output = "frame.png";
  std::string convert;
  int warmup = 3;
  bool want_list = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << arg << " 后面缺少参数\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "-c" || arg == "--config") {
      config_path = value();
    } else if (arg == "-o" || arg == "--output") {
      output = value();
    } else if (arg == "-w" || arg == "--warmup") {
      warmup = std::max(0, std::atoi(value().c_str()));
    } else if (arg == "--convert") {
      convert = value();
    } else if (arg == "-l" || arg == "--list") {
      want_list = true;
    } else if (arg == "-h" || arg == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      std::cerr << "未知参数: " << arg << "\n";
      usage(argv[0]);
      return 2;
    }
  }

  try {
    if (want_list) {
      std::string backend = "aravis";
      if (std::filesystem::exists(config_path)) {
        backend = vision::CameraConfig::from_yaml(vision::open_config(config_path)["camera"]).backend;
      }
      return list(backend);
    }

    const auto fs = vision::open_config(config_path);
    const auto camera_config = vision::CameraConfig::from_yaml(fs["camera"]);
    auto pipeline_config = vision::PipelineConfig::from_yaml(fs["pipeline"]);
    if (!convert.empty()) pipeline_config.convert = convert;
    vision::log::info("配置: ", config_path);

    auto pipeline = vision::CapturePipeline::create(camera_config, pipeline_config);
    pipeline->start();
    const auto info = pipeline->camera().info();
    vision::log::info("相机: ", info.vendor, " ", info.model, ", 序列号 ", info.serial);

    vision::Frame frame;
    std::uint64_t seq = 0;
    int received = 0;
    while (received <= warmup && pipeline->wait_frame(frame, seq, camera_config.timeout_ms)) ++received;
    const auto stats = pipeline->stats();
    pipeline->stop();

    if (received == 0 || frame.empty()) {
      vision::log::error("一帧图像都没有收到", pipeline->error().empty() ? "" : ": " + pipeline->error());
      return 1;
    }
    if (received <= warmup) vision::log::warn("只收到 ", received, " 帧, 保存最后一帧");

    vision::save_frame(frame, output);  // 彩色图 + 深度图 + 内参, blocks_view --load 可以读回来
    vision::log::info("已保存 ", output, ": ", frame.image.cols, "x", frame.image.rows,
                      frame.image.channels() == 3 ? " 彩色" : " 黑白", ", 帧号 ", frame.frame_id, ", 转换 (",
                      pipeline->converter().device(), ") 平均 ", stats.convert_ms_avg, " ms");
    if (frame.intrinsics.valid()) {
      const auto& k = frame.intrinsics;
      vision::log::info("内参: fx ", k.fx, " fy ", k.fy, " cx ", k.cx, " cy ", k.cy);
    }
    if (frame.has_depth()) save_depth(frame, output);
    return 0;
  } catch (const std::exception& e) {
    vision::log::error(e.what());
    return 1;
  }
}
