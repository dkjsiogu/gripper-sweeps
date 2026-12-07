#include "vision/pipeline/capture_pipeline.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstring>

#include "vision/core/config.hpp"
#include "vision/core/logger.hpp"

namespace vision {

PipelineConfig PipelineConfig::from_yaml(const cv::FileNode& node) {
  PipelineConfig c;
  if (node.empty()) return c;
  c.convert = read_or<std::string>(node["convert"], c.convert);
  c.cpu_core = read_or<int>(node["cpu_core"], c.cpu_core);
  c.realtime = read_or<int>(node["realtime"], 0) != 0;
  c.color_gains = ColorGains::from_yaml(node["color_gains"]);
  return c;
}

std::unique_ptr<CapturePipeline> CapturePipeline::create(const CameraConfig& camera_config,
                                                         const PipelineConfig& pipeline_config) {
  const std::string device = resolve_convert_device(pipeline_config.convert);
  auto allocator = preferred_allocator(device);  // 相机缓冲区和输出缓冲区用同一种内存
  auto converter = create_converter(device, allocator);
  converter->set_color_gains(pipeline_config.color_gains);
  auto camera = create_camera(camera_config, allocator);
  std::unique_ptr<IDepthAligner> aligner;
  if (camera_config.depth.enable) aligner = create_depth_aligner(device, allocator);
  log::info("采集流水线: 转换", aligner ? "和深度对齐" : "", "在 ", converter->device(), " 上做, 缓冲区内存 ",
            allocator->name());
  if (!pipeline_config.color_gains.identity()) {
    const auto& g = pipeline_config.color_gains.bgr();
    log::info("采集流水线: 软件白平衡 B x", g[0], " G x", g[1], " R x", g[2]);
  }
  return std::make_unique<CapturePipeline>(std::move(camera), std::move(converter), pipeline_config,
                                           camera_config.timeout_ms, std::move(aligner));
}

CapturePipeline::CapturePipeline(std::unique_ptr<ICamera> camera, std::unique_ptr<IFrameConverter> converter,
                                 PipelineConfig config, int grab_timeout_ms,
                                 std::unique_ptr<IDepthAligner> aligner)
    : camera_(std::move(camera)),
      converter_(std::move(converter)),
      aligner_(std::move(aligner)),
      config_(std::move(config)),
      grab_timeout_ms_(grab_timeout_ms) {}

CapturePipeline::~CapturePipeline() {
  try {
    stop();
  } catch (...) {
  }
}

void CapturePipeline::start() {
  if (running_) return;
  if (!camera_->is_open()) camera_->open();
  reset_stats();
  {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    error_.clear();
    have_last_frame_id_ = false;
  }
  camera_->start();
  slot_.reopen();
  running_ = true;
  thread_ = std::thread(&CapturePipeline::run, this);
}

void CapturePipeline::stop() {
  running_ = false;
  if (thread_.joinable()) thread_.join();
  slot_.close();
  camera_->stop();
}

bool CapturePipeline::wait_frame(Frame& frame, std::uint64_t& last_seq, int timeout_ms) {
  if (!running_) return false;
  return slot_.wait_newer(frame, last_seq, std::chrono::milliseconds(timeout_ms));
}

PipelineStats CapturePipeline::stats() const {
  const CameraStats cam = camera_->stats();
  std::lock_guard<std::mutex> lock(stats_mutex_);
  PipelineStats s = stats_;
  s.convert_ms_avg = s.frames ? convert_ms_sum_ / static_cast<double>(s.frames) : 0.0;
  s.depth_ms_avg = s.depth_frames ? depth_ms_sum_ / static_cast<double>(s.depth_frames) : 0.0;
  s.camera.completed = cam.completed - camera_base_.completed;
  s.camera.failures = cam.failures - camera_base_.failures;
  s.camera.underruns = cam.underruns - camera_base_.underruns;
  return s;
}

void CapturePipeline::reset_stats() {
  const CameraStats cam = camera_->stats();
  std::lock_guard<std::mutex> lock(stats_mutex_);
  stats_ = PipelineStats{};
  convert_ms_sum_ = 0;
  depth_ms_sum_ = 0;
  camera_base_ = cam;
}

std::string CapturePipeline::error() const {
  std::lock_guard<std::mutex> lock(stats_mutex_);
  return error_;
}

void CapturePipeline::run() {
  pthread_setname_np(pthread_self(), "vision-capture");
  if (config_.cpu_core >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(config_.cpu_core, &set);
    if (const int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set); rc != 0) {
      log::warn("采集线程绑定 CPU ", config_.cpu_core, " 失败: ", std::strerror(rc));
    }
  }
  if (config_.realtime) {
    sched_param param{};
    param.sched_priority = 50;
    if (const int rc = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param); rc != 0) {
      log::warn("采集线程设置实时优先级失败 (需要 root 或 rtprio 权限): ", std::strerror(rc));
    }
  }

  std::uint64_t seq = 0;
  try {
    while (running_) {
      RawImage raw;
      if (!camera_->grab(raw, grab_timeout_ms_)) {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++stats_.grab_timeouts;
        continue;
      }

      const auto t0 = Clock::now();
      Frame frame;
      converter_->convert(raw, frame);
      if (!converter_->handles_color_gains()) config_.color_gains.apply(frame.image);
      const auto t1 = Clock::now();
      const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

      // RGB-D 相机: 深度图对齐到彩色图
      double depth_ms = -1;
      if (!raw.depth.empty()) {
        if (!aligner_) aligner_ = create_depth_aligner("cpu");
        aligner_->align(raw.depth, frame.intrinsics, frame);
        depth_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
      }
      raw = RawImage{};  // 尽早把相机缓冲区还回去
      frame.seq = ++seq;

      const std::uint64_t id = frame.frame_id;
      const bool overwritten = slot_.publish(std::move(frame));

      std::lock_guard<std::mutex> lock(stats_mutex_);
      ++stats_.frames;
      convert_ms_sum_ += ms;
      stats_.convert_ms_max = std::max(stats_.convert_ms_max, ms);
      if (depth_ms >= 0) {
        ++stats_.depth_frames;
        depth_ms_sum_ += depth_ms;
        stats_.depth_ms_max = std::max(stats_.depth_ms_max, depth_ms);
      }
      if (overwritten) ++stats_.not_consumed;
      if (have_last_frame_id_ && id > last_frame_id_ + 1) stats_.lost += id - last_frame_id_ - 1;
      last_frame_id_ = id;
      have_last_frame_id_ = true;
    }
  } catch (const std::exception& e) {
    log::error("采集线程出错退出: ", e.what());
    std::lock_guard<std::mutex> lock(stats_mutex_);
    error_ = e.what();
  }
  running_ = false;
  slot_.close();
}

}  // namespace vision
