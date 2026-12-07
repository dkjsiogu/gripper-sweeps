#pragma once

// 直接采集双路实时画面 (D435i 顶视彩色 + 腕部 USB 夹爪相机), 供 hmi 全屏直接显示。
// 线程安全:
//   - set_paused(true) 时立刻关闭两路相机 (释放设备给 picker / 标定工具), 并删除 busy 标志文件
//   - set_paused(false) 时自动重新打开两路相机并持续推送最新帧 (断线/热插拔自动重连)

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace vision::hmi {

/// CLI / picker 临时借用相机的标志文件路径
inline constexpr const char* kCamPauseFlag = "/tmp/vision_hmi_pause_cam";
/// hmi 正在占用相机时存在此文件 (picker 等它消失后再打开相机, 避免抢占)
inline constexpr const char* kCamBusyFlag = "/tmp/vision_hmi_cam_busy";

class LiveCameras {
 public:
  LiveCameras();
  ~LiveCameras();
  LiveCameras(const LiveCameras&) = delete;
  LiveCameras& operator=(const LiveCameras&) = delete;

  /// true = 立即释放所有相机设备 (例如 picker 正在真机运行时); false = 恢复采集
  void set_paused(bool paused);
  bool holding() const { return holding_.load(std::memory_order_acquire); }

  /// 取最新的 D435i BGR 画面 (比 seq 新才拷贝并返回 true)
  bool d435(std::vector<std::uint8_t>& bgr, int& width, int& height, std::uint64_t& seq, std::int64_t* unix_ms = nullptr);
  /// 取最新的夹爪腕部相机 BGR 画面
  bool wrist(std::vector<std::uint8_t>& bgr, int& width, int& height, std::uint64_t& seq, std::int64_t* unix_ms = nullptr);

 private:
  struct Slot {
    std::mutex mu;
    std::vector<std::uint8_t> bgr;
    int width = 0, height = 0;
    std::uint64_t seq = 0;
    std::int64_t unix_ms = 0;
  };

  void d435_loop();
  void wrist_loop();
  void update_busy_flag();
  bool should_pause() const;

  std::atomic<bool> stop_{false};
  std::atomic<bool> paused_{false};
  std::atomic<bool> d435_open_{false};
  std::atomic<bool> wrist_open_{false};
  std::atomic<bool> holding_{false};
  Slot d435_;
  Slot wrist_;
  std::thread d435_thread_;
  std::thread wrist_thread_;
};

}  // namespace vision::hmi
