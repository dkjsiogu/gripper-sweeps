#pragma once

// picker -> 状态板 (/dev/shm/vision_hmi) -> Jetson 小屏上的界面 (apps/hmi)。
// 屏幕没开、共享内存打不开都不影响分拣: 写状态板只是拷一块内存, 出错只记日志。
//
//   HmiBridge bridge(sim, sort_cfg, gantry_cfg.options);  // 一启动就建: 屏幕上马上显示 "启动中"
//   ... 连相机、下位机 ...
//   GantryWatch watch(bridge, gantry);        // 后台每 0.2 秒把下位机的位置、状态写上去 (要在 gantry 之后建、之前销毁)
//   CameraPreview preview(bridge, pipeline);  // 后台把相机画面缩到 640 宽, 每秒 10 帧写上去
//   sorter.set_observer(bridge.observer());   // 分拣的每一步
//   bridge.finished(report) / bridge.failed(...) / bridge.stopped(...)

#include <atomic>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "vision/control/gantry.hpp"
#include "vision/hmi/board.hpp"
#include "vision/task/sorter.hpp"

namespace cv {
class Mat;
}
namespace vision {
class CapturePipeline;
}

namespace vision::picker {

class HmiBridge {
 public:
  /// mode: 界面上显示的运行方式; 空 = 按 sim 写 "模拟" / "真机" (常驻视觉进程写 "视觉")
  HmiBridge(bool sim, const task::SorterConfig& config, const control::GantryOptions& gantry, std::string_view mode = {});

  hmi::Publisher& board() { return pub_; }

  /// 启动阶段: 连相机、下位机 ...
  void starting(const std::string& what);
  /// 记一条事件
  void event(hmi::Level level, const std::string& text);
  /// 分拣的每一步 (Sorter::set_observer)。在分拣的线程里调用
  task::SortObserver observer();

  /// 常驻视觉进程每看一眼 (旧夹爪路径)
  void show_look(const std::vector<task::Target>& seen, const task::Plan& plan);
  /// 统一 Python 3D 双视角识别结果 (ident.txt) 直接推到屏幕: 不经过旧 C++ 识别器与旧夹爪规划器
  void show_ident(const std::vector<task::Target>& seen, bool fresh);

  /// 正常结束
  void finished(const task::SortReport& report);
  /// 急停了 (Ctrl+C)
  void stopped(const std::string& why);
  /// 龙门出错停下了
  void failed(const control::GantryError& e);
  /// 别的错
  void failed(const std::string& what);

 private:
  void progress(const task::SortProgress& p);
  /// 看完一眼: blocks[] / classes[] 换成这一次的; announce = 记一条 "看了一眼" 事件
  void planned(const task::SortProgress& p, bool announce);
  /// 抓一块的几步、回停车点
  void steps(const task::SortProgress& p);
  /// 这一类在 classes[] 里的下标 (新的一类加进去; 满了 / 不认识返回 255)
  std::uint8_t class_of(hmi::State& s, const std::string& label);
  /// 类别的格子、放好几块: 按 bins 和 report 更新
  void sync_classes(hmi::State& s, const task::SortProgress& p);
  /// 正在抓的这一块在 blocks[] 里是第几个 (-1 = 不在)
  int block_of(const task::Target& t) const;

  hmi::Publisher pub_;
  task::SorterConfig config_;
  std::vector<task::Target> shown_;        ///< blocks[] 里每一块对应的目标 (上一次看的时候)
  std::map<std::string, int> slot_seen_;   ///< 已经说过 "新的一类放第几格" 的
  int last_seen_ = -1, last_pickable_ = -1;  ///< show_look 上一次的块数 (变了才记事件)
  std::string last_skips_;                   ///< show_look 上一次不抓的原因 (变了才记事件)
};

/// 后台每 0.2 秒把下位机的状态写到状态板 (分拣自己在查的时候用它查到的, 太旧了才发 STAT)。
/// 要比 gantry 先销毁
class GantryWatch {
 public:
  GantryWatch(HmiBridge& bridge, control::Gantry& gantry);
  ~GantryWatch();
  GantryWatch(const GantryWatch&) = delete;
  GantryWatch& operator=(const GantryWatch&) = delete;

 private:
  void loop();
  hmi::Publisher& pub_;
  control::Gantry& gantry_;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

/// 后台把相机画面缩小 (最大 640x400) 写到状态板, 每秒最多 10 帧。要比 pipeline 先销毁
class CameraPreview {
 public:
  CameraPreview(HmiBridge& bridge, CapturePipeline& pipeline);
  ~CameraPreview();
  CameraPreview(const CameraPreview&) = delete;
  CameraPreview& operator=(const CameraPreview&) = delete;

 private:
  void loop();
  hmi::Publisher& pub_;
  CapturePipeline& pipeline_;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

/// 等待 hmi 进程释放直连的双路物理相机 (删除 /tmp/vision_hmi_cam_busy), 最多等 timeout_ms 毫秒
void wait_hmi_release_cameras(int timeout_ms = 2000);

/// 供 --dry-run 等不建立 HmiBridge 的真机短命令临时让 hmi 释放相机, 离开作用域自动恢复
class HmiCameraPauseGuard {
 public:
  explicit HmiCameraPauseGuard(int timeout_ms = 2000);
  ~HmiCameraPauseGuard();
  HmiCameraPauseGuard(const HmiCameraPauseGuard&) = delete;
  HmiCameraPauseGuard& operator=(const HmiCameraPauseGuard&) = delete;
};

/// 后台采集夹爪腕部 USB 相机并写到状态板 wrist_image 通道, 让 picker 真机运行时屏幕依旧双摄实时显示。
/// 要在 HmiBridge 之前销毁 (这样退出时先关相机再通知 hmi 接回)
class WristPreview {
 public:
  /// 每一帧原图 (1280x720 BGR, 缩小之前) 在采集线程里交给它; 要快 (常驻视觉进程用它给工具存原图)
  using FrameTap = std::function<void(const cv::Mat& full_bgr)>;
  explicit WristPreview(HmiBridge& bridge, FrameTap tap = {});
  ~WristPreview();
  WristPreview(const WristPreview&) = delete;
  WristPreview& operator=(const WristPreview&) = delete;

 private:
  void loop();
  hmi::Publisher& pub_;
  FrameTap tap_;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace vision::picker
