#pragma once

// 常驻视觉进程 (picker --watch): 开机跟屏幕一起起来, 两路相机只有它开。
//   - 纯双摄采集 + HMI 状态板桥接 (不再运行旧 C++ 2D 识别器或旧夹爪规划器!):
//       1) 实时把顶视 D435i 与固定侧边相机画面推到 /dev/shm/vision_hmi (7 寸屏);
//       2) 启动时自动执行侧边支架漂移自检;
//       3) 响应 /dev/shm/vision_watch/frame_req 和 wrist_req, 无锁把原图交给 Python 3D GPU 识别引擎;
//       4) 读取 /dev/shm/vision_watch/ident.txt (由 tools/ident_watch.py 或 tools/pull_run.py 写入),
//          将这套唯一的 3D 双视角识别结果直接画到屏幕 (屏幕所见 100% = 机器实推所用)。
//   - /dev/shm/vision_watch/ 文件:
//       state       "<running|starting|paused|error|stopped> <pid> <unix ms>"
//       ident.txt   Python 3D GPU 识别结果 (唯一视觉真源)
//       look.txt    同步镜像 (兼容旧检查工具 vision_watch.py --once)
//       wrist_req   工具写 "<请求的 unix ms> <存到哪.png>", 存请求之后的侧边原图 (1280x720)
//       frame_req   同上, 存顶视一帧: X.png + X_depth.png + X.yml
//   - 需要独占相机的程序可通过 WatchLoan 借出相机, 退出后自动收回。

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <vector>

#include "vision/control/gantry.hpp"
#include "vision/task/eye.hpp"
#include "vision/task/sorter.hpp"

namespace vision::picker {

inline constexpr const char* kWatchDir = "/dev/shm/vision_watch";
/// 借相机: 写上借的程序的进程号; 删掉 (或者借的程序没了) 就还回去
inline constexpr const char* kWatchPauseFlag = "/tmp/vision_watch_pause";

/// 看到的积木 / 障碍 / 计划写成纯文本 (VISION_PLAN_DUMP 和 look.txt 同一个格式):
///   T 类别 看全了(1/0) x y 顶面z 高 F 轮廓点 x y ... R 棱的端点 x y ...
///   O x y z 高
///   S x y 下到的Z roll aim_x aim_y 张开脉宽 张口 拖x 拖y      (能抓的, 按先后)
///   K 类别 x y 原因 (到行尾)                                    (不抓的)
void write_plan_dump(std::FILE* f, const task::SorterConfig& cfg, const std::vector<task::Target>& seen,
                     const std::vector<task::Obstacle>& obstacles, const task::Plan& plan);

struct WatchSetup {
  std::filesystem::path config_dir;  ///< camera.yaml 在这里
  task::SorterConfig sort_cfg;
  control::GantryOptions gantry;
  int settle_ms = 150;
};

/// 常驻双摄服务 + ident.txt 屏幕桥接, 直到 stop。相机打不开、断了: 3 秒后重来
int run_watch(const WatchSetup& w, const std::atomic<bool>& stop);

/// 借常驻视觉进程的相机和状态板: 它在跑就请它让开, 等它让开 (最多 timeout_ms, 超时抛异常); 析构还回去。
/// 它没在跑就什么都不做
class WatchLoan {
 public:
  explicit WatchLoan(int timeout_ms = 15000);
  ~WatchLoan();
  WatchLoan(const WatchLoan&) = delete;
  WatchLoan& operator=(const WatchLoan&) = delete;

 private:
  bool borrowed_ = false;
};

}  // namespace vision::picker
