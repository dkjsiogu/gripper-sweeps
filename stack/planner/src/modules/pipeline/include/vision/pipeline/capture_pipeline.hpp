#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <opencv2/core/persistence.hpp>

#include "vision/camera/camera.hpp"
#include "vision/core/frame.hpp"
#include "vision/core/latest_slot.hpp"
#include "vision/imgproc/color_gains.hpp"
#include "vision/imgproc/converter.hpp"
#include "vision/imgproc/depth_align.hpp"

namespace vision {

struct PipelineConfig {
  std::string convert = "auto";  ///< 格式转换在哪做: auto / cpu / cuda
  int cpu_core = -1;             ///< 采集线程绑到哪个 CPU 核, -1 = 不绑
  bool realtime = false;         ///< 采集线程用实时优先级 (SCHED_FIFO, 需要权限)
  ColorGains color_gains;        ///< 软件白平衡 (pipeline.color_gains: [b, g, r]), 转成 BGR 以后马上乘

  static PipelineConfig from_yaml(const cv::FileNode& node);
};

struct PipelineStats {
  std::uint64_t frames = 0;         ///< 转换好并发布的帧
  std::uint64_t lost = 0;           ///< 相机帧号不连续 = USB 传输丢掉的帧
  std::uint64_t not_consumed = 0;   ///< 处理端来不及取, 被新帧覆盖的帧 (正常现象)
  std::uint64_t grab_timeouts = 0;  ///< 等不到图像的次数
  double convert_ms_avg = 0;        ///< 格式转换平均耗时
  double convert_ms_max = 0;
  std::uint64_t depth_frames = 0;   ///< 带深度图的帧 (RGB-D 相机)
  double depth_ms_avg = 0;          ///< 深度图对齐到彩色图的平均耗时
  double depth_ms_max = 0;
  CameraStats camera;               ///< 相机驱动层统计
};

/// 采集流水线: 后台线程不停地 "取原始数据 -> 转换 (-> 深度对齐) -> 放进最新帧邮箱"。
///
///   auto pipeline = CapturePipeline::create(camera_cfg, pipeline_cfg);
///   pipeline->start();
///   Frame f; std::uint64_t seq = 0;
///   while (pipeline->wait_frame(f, seq, 1000)) { /* 处理 f */ }
class CapturePipeline {
 public:
  /// 按配置创建相机和转换器, 并把两者接到同一种内存上 (CUDA 时整条链路零拷贝)
  static std::unique_ptr<CapturePipeline> create(const CameraConfig& camera_config,
                                                 const PipelineConfig& pipeline_config);

  /// aligner: RGB-D 相机的深度对齐器, 空 = 需要时用 CPU 版
  CapturePipeline(std::unique_ptr<ICamera> camera, std::unique_ptr<IFrameConverter> converter,
                  PipelineConfig config, int grab_timeout_ms = 1000,
                  std::unique_ptr<IDepthAligner> aligner = nullptr);
  ~CapturePipeline();

  CapturePipeline(const CapturePipeline&) = delete;
  CapturePipeline& operator=(const CapturePipeline&) = delete;

  /// 打开相机 (如果还没打开) 并启动采集线程
  void start();
  /// 停止采集线程和相机采集
  void stop();
  bool running() const { return running_; }

  /// 等待比 last_seq 新的一帧, 拿到的永远是最新的那帧。超时或已停止返回 false。
  bool wait_frame(Frame& frame, std::uint64_t& last_seq, int timeout_ms);

  PipelineStats stats() const;
  void reset_stats();

  ICamera& camera() { return *camera_; }
  const IFrameConverter& converter() const { return *converter_; }
  /// 深度对齐在哪做: "cpu" / "cuda"
  const char* depth_device() const { return aligner_ ? aligner_->device() : "cpu"; }

  /// 采集线程出错退出时的错误信息 (正常为空)
  std::string error() const;

 private:
  void run();

  std::unique_ptr<ICamera> camera_;
  std::unique_ptr<IFrameConverter> converter_;
  std::unique_ptr<IDepthAligner> aligner_;
  PipelineConfig config_;
  int grab_timeout_ms_;

  std::thread thread_;
  std::atomic<bool> running_{false};
  LatestSlot<Frame> slot_;

  mutable std::mutex stats_mutex_;
  PipelineStats stats_;
  double convert_ms_sum_ = 0;
  double depth_ms_sum_ = 0;
  CameraStats camera_base_;  ///< reset_stats() 时相机统计的基准
  std::uint64_t last_frame_id_ = 0;
  bool have_last_frame_id_ = false;
  std::string error_;
};

}  // namespace vision
