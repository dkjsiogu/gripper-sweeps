#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core/persistence.hpp>

#include "vision/core/frame.hpp"
#include "vision/core/memory.hpp"

namespace vision {

class CameraError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct CameraInfo {
  std::string backend;  ///< 例如 "aravis" / "realsense"
  std::string id;       ///< 后端里的设备 ID, 可以填到配置的 device_id
  std::string vendor;
  std::string model;
  std::string serial;
};

/// 名字 -> 值 的参数列表 (按配置文件里的顺序设置)
using FeatureList = std::vector<std::pair<std::string, std::string>>;

/// 深度相机的深度流设置 (只有 RGB-D 相机用, 例如 realsense 后端)
struct DepthConfig {
  bool enable = false;
  int width = 848;  ///< D435 系列深度效果最好的分辨率是 848x480
  int height = 480;
  /// 深度传感器的选项 (名字 -> 值), 例如 {"visual_preset", "High Accuracy"}, {"laser_power", "150"}
  FeatureList options;
};

/// 相机配置。std::optional 的项不填 = 保持相机里当前的设置不动。
struct CameraConfig {
  std::string backend = "aravis";     ///< aravis (工业相机) / realsense (RealSense 深度相机)
  std::string device_id;              ///< 空 = 用第一个找到的相机; 多台时填序列号
  std::string pixel_format;           ///< 例如 BayerRG8 / Mono8 / BGR8 / YUYV; 空 = 后端默认
  int width = 0;                      ///< 图像宽高, 0 = 后端默认 (realsense 用它选彩色流的分辨率)
  int height = 0;
  std::optional<bool> exposure_auto;  ///< true = 相机自动曝光
  std::optional<double> exposure_us;  ///< 手动曝光时间 (微秒)
  std::optional<bool> gain_auto;
  std::optional<double> gain_db;      ///< 增益; realsense 彩色相机没有 dB 单位, 填的是它的原始增益值
  std::optional<double> frame_rate;   ///< 帧率; aravis: 上限, <= 0 不限; realsense: 彩色和深度流的帧率
  std::string usb_mode = "async";     ///< USB3 工业相机的传输方式: async (推荐) / sync
  /// 其他相机参数 (名字 -> 值), 最后按顺序设置。
  /// aravis: GenICam 参数, 例如 {"ADCBitDepth", "ADCBitDepth_8"};
  /// realsense: 彩色相机的选项, 例如 {"enable_auto_white_balance", "0"}, {"white_balance", "4600"}
  FeatureList features;
  DepthConfig depth;                  ///< 深度流 (RGB-D 相机)
  int buffer_count = 8;               ///< 采集缓冲区个数
  int timeout_ms = 1000;              ///< 取一帧的默认超时

  /// 从 YAML 节点读取, 格式见 config/camera.yaml
  static CameraConfig from_yaml(const cv::FileNode& node);
};

/// 相机底层统计 (由相机驱动/传输层统计)
struct CameraStats {
  std::uint64_t completed = 0;  ///< 完整收到的帧
  std::uint64_t failures = 0;   ///< 收坏的帧
  std::uint64_t underruns = 0;  ///< 缓冲区不够用而丢掉的帧
};

/// 相机抽象接口。上层模块只依赖它, 不直接接触任何厂商 SDK。
class ICamera {
 public:
  ICamera() = default;
  ICamera(const ICamera&) = delete;
  ICamera& operator=(const ICamera&) = delete;
  virtual ~ICamera() = default;

  /// 打开设备并应用配置, 失败抛 CameraError
  virtual void open() = 0;
  virtual void close() = 0;
  virtual bool is_open() const = 0;

  /// 开始 / 停止连续采集
  virtual void start() = 0;
  virtual void stop() = 0;

  /// 取一帧原始数据 (零拷贝, 见 RawImage)。超时或坏帧返回 false。可以在采集线程里循环调用。
  virtual bool grab(RawImage& raw, int timeout_ms) = 0;

  virtual CameraInfo info() const = 0;
  virtual CameraStats stats() const = 0;
};

/// 列出某个后端能找到的所有相机
std::vector<CameraInfo> list_cameras(const std::string& backend = "aravis");

/// 按 config.backend 创建相机 (还没打开, 需要再调用 open())。
/// allocator 决定相机接收缓冲区放在哪种内存里; 传 CUDA 统一内存的分配器, GPU 就能直接读相机数据。
std::unique_ptr<ICamera> create_camera(const CameraConfig& config, std::shared_ptr<Allocator> allocator = nullptr);

}  // namespace vision
