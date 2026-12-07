#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <opencv2/core.hpp>

namespace vision {

using Clock = std::chrono::steady_clock;

/// 相机内参 (针孔模型 + OpenCV 的 Brown-Conrady 畸变)。
/// 像素坐标约定和 OpenCV 一样: 像素 (u, v) 的中心就在整数坐标 (u, v) 上。
struct Intrinsics {
  int width = 0;
  int height = 0;
  double fx = 0, fy = 0;  ///< 焦距 (像素)
  double cx = 0, cy = 0;  ///< 主点 (像素)
  std::array<double, 5> dist{};  ///< k1 k2 p1 p2 k3, 全 0 = 没有畸变

  bool valid() const { return fx > 0 && fy > 0 && width > 0 && height > 0; }
  bool has_distortion() const {
    for (double d : dist) {
      if (d != 0) return true;
    }
    return false;
  }
  /// 3x3 相机矩阵, 可以直接给 cv::solvePnP / cv::undistort 等用
  cv::Matx33d camera_matrix() const { return {fx, 0, cx, 0, fy, cy, 0, 0, 1}; }
};

/// 两个相机坐标系之间的刚体变换: p_to = R * p_from + t (R 按行存, t 单位米)
struct Extrinsics {
  std::array<float, 9> rotation{1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<float, 3> translation{};
};

/// 深度相机原始数据 (零拷贝, 生命周期跟随所属 RawImage 的 hold)
struct RawDepth {
  const std::uint16_t* data = nullptr;  ///< 每个像素一个深度值, 0 = 测不到
  int width = 0;
  int height = 0;
  float units_m = 0.001f;  ///< 一个深度单位是多少米 (RealSense 默认 1 mm)
  bool gpu_accessible = false;  ///< data 能否直接交给 CUDA
  Intrinsics intrinsics;   ///< 深度图自己的内参
  Extrinsics to_color;     ///< 深度相机坐标系 -> 彩色相机坐标系

  bool empty() const { return data == nullptr; }
};

/// 相机原始数据 (零拷贝): data 直接指向相机的接收缓冲区。
/// 只要 hold 还在, 这块缓冲区就不会被相机复用; hold 释放后自动还给相机。
struct RawImage {
  const std::uint8_t* data = nullptr;
  std::size_t size = 0;
  int width = 0;
  int height = 0;
  std::uint32_t pixel_format = 0;      ///< GenICam PFNC 编码, 见 pixel_format.hpp
  std::uint64_t frame_id = 0;          ///< 相机给的帧号 (连续递增, 跳号 = 丢帧)
  std::uint64_t device_timestamp_ns = 0;
  Clock::time_point host_timestamp{};  ///< 收到这帧的时间
  /// 相机开始送出这一帧的时间, 已换算到本机时钟 (相机和驱动支持时才有, 否则为默认值)。
  /// 用它算的延迟包括 USB 传输和驱动内部的处理, 比 host_timestamp 更接近真实的端到端延迟。
  Clock::time_point capture_timestamp{};
  bool gpu_accessible = false;         ///< data 能否直接交给 CUDA (Jetson 统一内存, 不用拷贝)
  Intrinsics intrinsics;               ///< 这张图的内参 (相机出厂标定有就填, 没有就是无效值)
  RawDepth depth;                      ///< 同一时刻的深度图 (只有深度相机有)
  std::shared_ptr<void> hold;

  bool empty() const { return data == nullptr; }
};

/// 转换好的一帧 (BGR8 或 Mono8, 深度相机还带对齐好的深度图)。后面的模块 (检测/跟踪/...) 只认这个结构。
///
/// image / depth 的内存来自缓冲池, 由 storage / depth_storage 管理生命周期 ——
/// 不要只保留 cv::Mat 而丢掉 Frame, 需要长期保存时用 clone()。
struct Frame {
  cv::Mat image;                          ///< BGR8 (彩色) 或 Mono8 (黑白)
  /// CV_16UC1, 单位毫米, 0 = 测不到。已经对齐到 image: 尺寸相同, 同一个像素就是同一个点。
  /// 不是深度相机时为空。
  cv::Mat depth;
  Intrinsics intrinsics;                  ///< image (也是对齐后的 depth) 的内参, 无效 = 不知道
  bool gpu_accessible = false;            ///< image/depth 的内存能否直接交给 CUDA 内核 (不用拷贝)
  std::uint64_t frame_id = 0;             ///< 相机给的帧号
  std::uint64_t device_timestamp_ns = 0;  ///< 相机内部时间戳 (纳秒), 0 表示没有
  Clock::time_point host_timestamp{};     ///< 相机数据到达的时间
  Clock::time_point capture_timestamp{};  ///< 相机开始送出这一帧的时间 (换算到本机时钟), 不知道时为默认值
  Clock::time_point ready_timestamp{};    ///< 转换完成的时间
  std::uint64_t seq = 0;                  ///< 采集流水线给的序号
  std::shared_ptr<void> storage;          ///< image 的内存
  std::shared_ptr<void> depth_storage;    ///< depth 的内存

  bool empty() const { return image.empty(); }
  bool has_depth() const { return !depth.empty(); }
};

}  // namespace vision
