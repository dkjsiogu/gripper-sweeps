// blocks_view: 积木识别的实时画面、离线识别、示教。
//
//   blocks_view                       实时画面 (显示在 Jetson 屏幕上): 左边识别结果, 右边识别器看到的东西
//   blocks_view --load x.png          离线识别 grab_one 存下的一帧, 结果画到 x_blocks.png, 打印每块的特征。
//                                     可以给好几次 (--load a.png --load b.png): 按顺序交给同一个识别器 (看自动分类稳不稳)
//   blocks_view --auto                自动分类 (不管配置里的类别): 同形状、同颜色的自动归成一类, 每类一种颜色
//   blocks_view --teach orange_cube   示教: 托盘里只放一块这一类的积木, 量 30 帧取中位数,
//                                     打印一行配置, 贴进 config/picker.yaml 的 detector.classes
//
// 实时画面的按键: q/Esc 退出, v 切换右边的画面 (分块 / 高度 / 是东西的像素), s 保存这一帧 (可以 --load 回来),
//               f 忘掉自动分类学到的类别 (换了一盘积木)
// 远程启动: DISPLAY=:0 XAUTHORITY=/run/user/1000/gdm/Xauthority ./bin/blocks_view

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/core/config.hpp"
#include "vision/core/frame_io.hpp"
#include "vision/core/logger.hpp"
#include "vision/detector/block_detector.hpp"
#include "vision/pipeline/capture_pipeline.hpp"

namespace {

using vision::detector::Block;
using vision::detector::BlockDetector;
using vision::detector::Features;

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

constexpr const char* kWindow = "blocks view";

void usage(const char* argv0) {
  std::cout << "用法: " << argv0 << " [选项]\n"
            << "  (不加选项)            实时画面\n"
            << "      --load <图片>     离线识别 grab_one 存下的一帧 (还要有 <名字>_depth.png 和 <名字>.yml), 可以给好几次\n"
            << "      --auto            自动分类 (不示教, 不管配置里的类别)\n"
            << "      --teach <类别>    示教: 托盘里只放一块这一类的积木\n"
            << "  -n <帧数>             示教量几帧 (默认 30)\n"
            << "  -c <文件>             相机配置 (默认 config/camera.yaml)\n"
            << "  -p <文件>             识别配置 (默认 config/picker.yaml 的 detector 一节)\n"
            << "      --width <像素>    实时画面窗口宽度 (默认 1280)\n"
            << "  -v                    打印识别的中间过程 (分块、合并)\n";
}

/// 带黑边的白字
void text(cv::Mat& img, const std::string& s, cv::Point org, double scale = 0.5, cv::Scalar color = {255, 255, 255}) {
  cv::putText(img, s, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
  cv::putText(img, s, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}

std::string name_of(const Block& b) {
  if (b.label.empty()) return "?";
  char s[96];
  std::snprintf(s, sizeof(s), "%s %.0f%%", b.label.c_str(), b.score * 100);
  return s;
}

std::string describe(const Features& f) {
  char s[200];
  std::snprintf(s, sizeof(s), "高 %4.1f  %4.1f x %4.1f mm  填充 %.2f  %d 角  Lab (%3.0f %4.0f %4.0f)  旁边托盘 (%3.0f %4.0f %4.0f)",
                f.height, f.length, f.width, f.fill, f.corners, f.lab[0], f.lab[1], f.lab[2], f.tray[0], f.tray[1],
                f.tray[2]);
  return s;
}

/// 每一类一种颜色 (BGR), 不认识的红色
cv::Scalar class_color(int class_id) {
  static const cv::Scalar palette[] = {{80, 220, 80},  {255, 160, 40}, {40, 220, 255}, {230, 90, 230},
                                       {255, 255, 90}, {60, 140, 255}, {180, 255, 180}, {200, 200, 200}};
  return class_id < 0 ? cv::Scalar(0, 0, 255) : palette[class_id % 8];
}

/// 识别结果画到原图上 (scale: img 相对原图缩小了几倍)。看不全的 (被挡住、出画面) 画细线
void draw_blocks(cv::Mat& img, const std::vector<Block>& blocks, double scale) {
  for (const auto& b : blocks) {
    const cv::Scalar color = class_color(b.class_id);
    const int thick = b.fully_visible() ? 2 : 1;
    std::vector<cv::Point> poly;
    for (const auto& p : b.outline) poly.emplace_back(cvRound(p.x / scale), cvRound(p.y / scale));
    if (poly.size() >= 3) cv::polylines(img, poly, true, color, thick, cv::LINE_AA);
    const cv::Point c(cvRound(b.pixel.x / scale), cvRound(b.pixel.y / scale));
    cv::drawMarker(img, c, b.fully_visible() ? color : cv::Scalar(0, 165, 255), cv::MARKER_CROSS, 10, 2);
    text(img, name_of(b) + (b.fully_visible() ? "" : " (hidden)"), c + cv::Point(8, -6), 0.45, color);
  }
}

/// 自动分类学到的类别
void print_learned(const BlockDetector& det) {
  if (det.learned().empty()) return;
  std::printf("自动分类学到的 %zu 类:\n", det.learned().size());
  for (const auto& p : det.learned()) std::printf("  %2d %-20s %s\n", p.class_id, p.label.c_str(), describe(p.features).c_str());
}

/// 托盘的范围 (识别器只管这里面的东西)
void draw_tray(cv::Mat& img, const BlockDetector& det, double scale) {
  std::vector<cv::Point> poly;
  for (const auto& p : det.debug().tray) poly.emplace_back(cvRound(p.x / scale), cvRound(p.y / scale));
  if (poly.size() >= 3) cv::polylines(img, poly, true, cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
}

/// 识别器报的障碍 (托盘的墙、凸起, 手指不能压上去): 洋红色的点
void draw_obstacles(cv::Mat& img, const BlockDetector& det, const vision::Intrinsics& in, double scale) {
  for (const auto& b : det.obstacles()) {
    const cv::Point2f p = vision::detector::project(in, b.point);
    cv::circle(img, {cvRound(p.x / scale), cvRound(p.y / scale)}, 1, cv::Scalar(255, 0, 255), -1);
  }
}

/// 识别器看到的东西 (和缩小后的图一样大): 0 = 分块, 1 = 离桌面的高度, 2 = 是东西的像素
cv::Mat debug_view(const BlockDetector& det, const cv::Mat& color, int mode) {
  const auto& d = det.debug();
  cv::Mat small;
  cv::resize(color, small, d.regions.empty() ? color.size() / 2 : d.regions.size(), 0, 0, cv::INTER_AREA);
  cv::Mat out = small * 0.35;
  if (d.regions.empty()) return out;
  if (mode == 0) {
    for (int y = 0; y < out.rows; ++y) {
      for (int x = 0; x < out.cols; ++x) {
        const int l = d.regions.at<int>(y, x);
        if (!l) continue;
        const unsigned h = static_cast<unsigned>(l) * 2654435761u;  // 每个编号一种颜色
        out.at<cv::Vec3b>(y, x) = cv::Vec3b(80 + h % 176, 80 + (h >> 8) % 176, 80 + (h >> 16) % 176);
      }
    }
  } else if (mode == 1) {
    cv::Mat h8;
    d.height.convertTo(h8, CV_8U, 255.0 / 30.0);  // 0~30 mm
    cv::applyColorMap(h8, out, cv::COLORMAP_JET);
    out.setTo(cv::Scalar(0, 0, 0), d.height != d.height);  // NaN = 没有深度
  } else {
    out.setTo(cv::Scalar(255, 255, 255), d.objects);
  }
  return out;
}

std::string table_info(const BlockDetector& det) {
  const auto& d = det.debug();
  char s[160];
  if (!d.table.valid()) return "no table";
  std::snprintf(s, sizeof(s), "camera %.0f mm above table, tilt %.0f deg   tray ab (%.0f, %.0f)   %.1f ms",
                d.table.camera_height(), d.table.tilt_deg(), d.tray_ab[0], d.tray_ab[1], d.ms);
  return s;
}

void print_blocks(const std::vector<Block>& blocks) {
  for (const auto& b : blocks) {
    const char* why = b.partial ? " [出画面]" : b.occluded ? " [被挡住]" : "";
    std::printf("  %-22s%-10s  顶面 (%6.1f %6.1f %6.1f) mm   %s\n", name_of(b).c_str(), why, b.top.x, b.top.y, b.top.z,
                describe(b.features).c_str());
  }
}

// ---------------------------------------------------------------------------------------------

int run_offline(BlockDetector& det, const std::string& path) {
  const vision::Frame frame = vision::load_frame(path);
  const auto blocks = det.detect(frame);
  std::printf("%s: %zu 块 (%s)\n", path.c_str(), blocks.size(), table_info(det).c_str());
  print_blocks(blocks);
  print_learned(det);
  if (!det.options().learn) {
    std::printf("\n配置格式 (示教时把 ? 换成类别名):\n");
    for (const auto& b : blocks) {
      if (b.fully_visible()) std::printf("    %s\n", vision::detector::to_yaml(b.label.empty() ? "?" : b.label, b.features).c_str());
    }
  }
  cv::Mat out = frame.image.clone();
  draw_tray(out, det, 1);
  draw_obstacles(out, det, frame.intrinsics, 1);
  std::printf("障碍 (托盘的墙、凸起): %zu 个点\n", det.obstacles().size());
  draw_blocks(out, blocks, 1);
  cv::Mat side = debug_view(det, frame.image, 0);
  cv::resize(side, side, out.size(), 0, 0, cv::INTER_NEAREST);
  cv::Mat both;
  cv::hconcat(out, side, both);
  const std::filesystem::path p(path);
  const auto save = (p.parent_path() / (p.stem().string() + "_blocks.png")).string();
  cv::imwrite(save, both);
  std::printf("\n画好的结果: %s\n", save.c_str());
  return 0;
}

float median(std::vector<float> v) {
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
  return v[v.size() / 2];
}

int run_teach(BlockDetector& det, vision::CapturePipeline& pipeline, const std::string& label, int frames) {
  std::printf("示教 %s: 托盘里只放一块这一类的积木, 要整块都在画面里。量 %d 帧...\n", label.c_str(), frames);
  std::vector<Features> samples;
  vision::Frame frame;
  std::uint64_t seq = 0;
  std::string last_hint;
  while (!g_stop && static_cast<int>(samples.size()) < frames && pipeline.wait_frame(frame, seq, 2000)) {
    std::vector<Block> whole;
    for (auto& b : det.detect(frame)) {
      if (b.fully_visible()) whole.push_back(b);
    }
    std::string hint;
    if (whole.empty()) hint = "没看到积木";
    if (whole.size() > 1) hint = "看到 " + std::to_string(whole.size()) + " 块, 只能放一块";
    if (!hint.empty()) {
      if (hint != last_hint) std::printf("  %s (%s)\n", hint.c_str(), table_info(det).c_str());
      last_hint = hint;
      continue;
    }
    samples.push_back(whole[0].features);
  }
  if (static_cast<int>(samples.size()) < frames) {
    std::printf("没量完 (%zu/%d 帧)\n", samples.size(), frames);
    return 1;
  }

  // 每一项取中位数; 波动 (中位数绝对偏差 * 1.5 ≈ 标准差) 用来检查容差够不够
  auto pick = [&](auto get) {
    std::vector<float> v;
    for (const auto& f : samples) v.push_back(get(f));
    const float m = median(v);
    for (auto& x : v) x = std::abs(x - m);
    return std::pair<float, float>{m, 1.5f * median(v)};
  };
  Features f;
  const auto L = pick([](const Features& s) { return s.lab[0]; });
  const auto a = pick([](const Features& s) { return s.lab[1]; });
  const auto b = pick([](const Features& s) { return s.lab[2]; });
  const auto h = pick([](const Features& s) { return s.height; });
  const auto len = pick([](const Features& s) { return s.length; });
  const auto wid = pick([](const Features& s) { return s.width; });
  const auto fill = pick([](const Features& s) { return s.fill; });
  const auto corners = pick([](const Features& s) { return static_cast<float>(s.corners); });
  for (int i = 0; i < 3; ++i) f.tray[i] = pick([i](const Features& s) { return s.tray[i]; }).first;
  f.lab = cv::Vec3f(L.first, a.first, b.first);
  f.height = h.first;
  f.length = len.first;
  f.width = wid.first;
  f.fill = fill.first;
  f.corners = static_cast<int>(std::lround(corners.first));

  const auto& t = det.options().tolerance;
  std::printf("\n波动 (标准差) / 容差:  颜色 %.1f/%.0f  高 %.1f/%.0f  长 %.1f 宽 %.1f/%.0f  填充 %.2f/%.2f  角 %.1f/%.0f\n",
              std::hypot(0.5f * L.second, std::hypot(a.second, b.second)), t.color, h.second, t.height, len.second,
              wid.second, t.size, fill.second, t.fill, corners.second, t.corners);
  std::printf("(波动超过容差的一半, 说明这一项不稳: 看看光线、积木是不是整块在画面里)\n\n");
  std::printf("贴到 config/picker.yaml 的 detector.classes 下面:\n    %s\n",
              vision::detector::to_yaml(label, f).c_str());
  return 0;
}

int run_live(BlockDetector& det, vision::CapturePipeline& pipeline, int width) {
  cv::namedWindow(kWindow, cv::WINDOW_AUTOSIZE);
  vision::log::info("窗口已打开 (q/Esc 退出, v 切换右边画面, s 保存这一帧)");
  vision::Frame frame;
  std::uint64_t seq = 0;
  int mode = 0, saved = 0;
  const char* modes[] = {"regions", "height above table (0-30 mm)", "objects"};
  auto tick = vision::Clock::now();
  while (!g_stop && pipeline.wait_frame(frame, seq, 2000)) {
    const auto blocks = det.detect(frame);
    const int panel_w = width / 2;
    const double scale = static_cast<double>(frame.image.cols) / panel_w;
    const cv::Size panel(panel_w, cvRound(frame.image.rows / scale));

    cv::Mat left, right, view;
    cv::resize(frame.image, left, panel, 0, 0, cv::INTER_AREA);
    draw_tray(left, det, scale);
    draw_obstacles(left, det, frame.intrinsics, scale);
    draw_blocks(left, blocks, scale);
    cv::resize(debug_view(det, frame.image, mode), right, panel, 0, 0, cv::INTER_NEAREST);
    cv::hconcat(left, right, view);

    int known = 0;
    for (const auto& b : blocks) known += !b.label.empty() && b.fully_visible();
    text(view, std::to_string(blocks.size()) + " blocks, " + std::to_string(known) + " recognized", {10, 22});
    text(view, table_info(det), {panel_w + 10, 22});
    text(view, std::string("[v] ") + modes[mode], {panel_w + 10, 44});
    text(view, "one colour per class   red: unknown   thin + orange cross: hidden / out of view   cyan: tray   magenta: walls",
         {10, view.rows - 10}, 0.45);
    cv::imshow(kWindow, view);

    if (std::chrono::duration<double>(vision::Clock::now() - tick).count() >= 1) {
      tick = vision::Clock::now();
      std::printf("%zu 块  (%s)\n", blocks.size(), table_info(det).c_str());
      print_blocks(blocks);
      print_learned(det);
      std::fflush(stdout);
    }
    const int key = cv::waitKey(1);
    if (key == 'q' || key == 27) break;
    if (key == 'v') mode = (mode + 1) % 3;
    if (key == 'f') {
      det.forget();
      vision::log::info("已忘掉自动分类学到的类别");
    }
    if (key == 's') {
      const std::string name = "blocks_" + std::to_string(++saved) + ".png";
      vision::save_frame(frame, name);
      vision::log::info("已保存 ", name, " (blocks_view --load ", name, " 可以离线再看)");
    }
  }
  cv::destroyAllWindows();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string camera_path = vision::default_config_path("camera.yaml").string();
  std::string picker_path = vision::default_config_path("picker.yaml").string();
  std::vector<std::string> load;
  std::string teach;
  bool learn = false;
  int frames = 30, width = 1280;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << arg << " 后面缺少参数\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--load") {
      load.push_back(value());
    } else if (arg == "--auto") {
      learn = true;
    } else if (arg == "--teach") {
      teach = value();
    } else if (arg == "-n") {
      frames = std::max(1, std::atoi(value().c_str()));
    } else if (arg == "-c") {
      camera_path = value();
    } else if (arg == "-p") {
      picker_path = value();
    } else if (arg == "--width") {
      width = std::max(640, std::atoi(value().c_str()));
    } else if (arg == "-v") {
      vision::log::set_level(vision::log::Level::Debug);
    } else if (arg == "-h" || arg == "--help") {
      usage(argv[0]);
      return 0;
    } else {
      std::cerr << "未知参数: " << arg << "\n";
      usage(argv[0]);
      return 2;
    }
  }
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  try {
    const auto picker = vision::open_config(picker_path);
    const cv::FileNode config = picker["detector"];
    // 示教时不用已有的类别 (量出来的就是原始特征); --auto 只自动分类; 平时按配置
    auto options = vision::detector::BlockDetectorOptions::from_yaml(config);
    options.learn = learn;
    std::unique_ptr<BlockDetector> det =
        teach.empty() && !learn
            ? BlockDetector::from_yaml(config)
            : std::make_unique<BlockDetector>(std::vector<std::string>{}, std::vector<vision::detector::Prototype>{}, options);
    if (!load.empty()) {
      for (const auto& path : load) {
        if (const int rc = run_offline(*det, path)) return rc;
      }
      return 0;
    }

    const auto fs = vision::open_config(camera_path);
    auto pipeline = vision::CapturePipeline::create(vision::CameraConfig::from_yaml(fs["camera"]),
                                                    vision::PipelineConfig::from_yaml(fs["pipeline"]));
    pipeline->start();
    const int rc = teach.empty() ? run_live(*det, *pipeline, width) : run_teach(*det, *pipeline, teach, frames);
    pipeline->stop();
    return rc;
  } catch (const std::exception& e) {
    vision::log::error(e.what());
    return 1;
  }
}
