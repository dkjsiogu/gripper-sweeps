#pragma once

// 状态板: 任务程序 (picker、gantry_ctl ...) 把 "现在在干什么" 写进一块共享内存 (/dev/shm/vision_hmi),
// 屏幕上的界面程序 (apps/hmi) 去读。两边互相不等、谁先启动都行:
//   - 界面程序不碰相机和串口 (它们只能一个程序用), 只看状态板; 没有任务程序在运行时显示待机页 (IP、设备、温度)。
//   - 任务程序不知道有没有界面; 写状态板只是拷一块内存 (几微秒), 打不开也不影响干活。
//   - 任务程序退出 (或者崩溃) 以后最后的状态留在板上, 界面在待机页显示 "上次运行" 的结果。
// 一次只有一个任务程序在写 (后启动的接管)。
//
// 同步: 状态和相机画面各有一个顺序锁 (写的时候序号是单数, 读的人读到前后序号一样且是双数才算数), 读的人不会挡住写的人。
// 有没有程序在写: 写的一方有个线程每 0.2 秒更新心跳; 进程不在了或者心跳停了 1.5 秒就当没有。

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace vision::hmi {

inline constexpr const char* kBoardName = "/vision_hmi";

/// 任务程序现在在干什么 (界面顶上的状态标签按它来)
enum class Phase : std::uint8_t {
  Idle = 0,     ///< 开着, 没在干活
  Starting,     ///< 刚启动: 连相机、下位机
  Calibrating,  ///< 等下位机标定 / 就绪
  Looking,      ///< 让开相机、看一眼、定计划
  Moving,       ///< 去夹 / 抬起 / 去投放口 ... (activity 写具体的)
  Gripping,     ///< 夹 / 松
  Done,         ///< 做完了 (正常结束)
  Stopped,      ///< 被叫停了 (急停、Ctrl+C)
  Failed,       ///< 出错停下了 (alert 写原因)
};

enum class Level : std::uint8_t { Info = 0, Good, Warn, Error };

/// 下位机 (龙门)。state / gripper 的数值和 control::GantryState / control::Gripper 一样
struct GantryView {
  std::uint8_t link = 0;     ///< 0 = 没连, 1 = 连着, 2 = 断了
  std::uint8_t state = 0;
  std::uint8_t fault = 0;
  std::uint8_t busy = 0;     ///< control::kBusy* 位
  std::uint8_t gripper = 0;
  std::int8_t box = 0;       ///< 储物盒对着投放口的格子 (0 = 不知道)
  std::uint8_t reserved[2] = {};
  float x = 0, y = 0, z = 0;  ///< 龙门坐标 (mm)
  float roll = -1;            ///< 度; < 0 = 不出力
  float grip_pulse = 0;       ///< 夹爪舵机脉宽 (ms); 0 = 不出力
  std::int64_t unix_ms = 0;   ///< 什么时候读的 (0 = 没读过)
};

/// 一块积木的标志
inline constexpr std::uint8_t kNext = 1;     ///< 下一块要抓的
inline constexpr std::uint8_t kSkipped = 2;  ///< 不抓 (note 写原因)
inline constexpr std::uint8_t kHidden = 4;   ///< 看不全
inline constexpr std::uint8_t kPicked = 8;   ///< 已经抓走了 (这一次看到以后)

/// 一块积木 (画在相机画面和俯视图上)
struct BlockView {
  static constexpr int kMaxPoints = 8;
  std::uint8_t cls = 255;  ///< classes[] 的下标; 255 = 不认识
  std::uint8_t flags = 0;
  std::uint8_t order = 0;  ///< 计划里第几个抓 (1 起); 0 = 不在计划里
  std::uint8_t n_image = 0, n_map = 0;
  std::uint8_t reserved[3] = {};
  float image[kMaxPoints][2] = {};  ///< 顶面轮廓在相机画面里 (0~1, 相对整幅图的宽、高)
  float map[kMaxPoints][2] = {};    ///< 顶面轮廓, 龙门 X/Y (mm)
  float x = 0, y = 0, z = 0;        ///< 顶面中心, 龙门坐标
  char note[48] = {};               ///< 不抓的原因 (短)
};

/// 一类积木
struct ClassView {
  char label[32] = {};       ///< 类别名 (red_cube ...; 界面翻译成中文)
  std::uint8_t slot = 0;     ///< 放储物盒第几格; 0 = 还没定
  std::uint8_t has_color = 0;
  std::uint8_t r = 0, g = 0, b = 0;  ///< 色块颜色 (has_color = 0 时按名字里的颜色)
  std::uint8_t reserved[3] = {};
  std::uint16_t done = 0;    ///< 放好了几块
  std::uint16_t left = 0;    ///< 托盘上还看得到几块
};

struct EventView {
  std::int64_t unix_ms = 0;
  Level level = Level::Info;
  char text[119] = {};
};

/// 俯视图 (龙门坐标, mm)
struct MapView {
  float travel[3] = {};  ///< 行程 X/Y/Z (0 = 不画俯视图)
  float tray[4] = {};    ///< 托盘内侧 x0 y0 x1 y1 (全 0 = 不画)
  float drop[2] = {};    ///< 投放点
  std::uint8_t has_drop = 0;
  std::uint8_t has_target = 0;
  std::uint8_t reserved[2] = {};
  float target[3] = {};  ///< 正在去的地方
};

struct State {
  static constexpr int kMaxClasses = 16;
  static constexpr int kMaxBlocks = 32;
  static constexpr int kMaxEvents = 16;

  char app[24] = {};       ///< 哪个程序在写
  char mode[24] = {};      ///< 补充说明 ("模拟" / "真机" ...)
  Phase phase = Phase::Idle;
  Level alert_level = Level::Info;  ///< alert 为空时没用
  std::uint8_t reserved[6] = {};
  char activity[96] = {};  ///< 正在做什么, 一句话
  char alert[128] = {};    ///< 要人注意的事 (出错原因); 空 = 没有
  char hint[128] = {};     ///< 怎么办
  std::int64_t started_unix_ms = 0;  ///< 这一次运行什么时候开始的
  std::int64_t phase_unix_ms = 0;    ///< phase 什么时候变的
  std::int32_t picked = 0;   ///< 放好了几块
  std::int32_t missed = 0;   ///< 没夹到几次
  std::int32_t on_tray = 0;  ///< 上一次看到托盘上有几块
  std::int32_t pickable = 0; ///< 其中能抓的
  GantryView gantry;
  MapView map;
  std::uint8_t n_classes = 0, n_blocks = 0;
  std::uint8_t reserved2[2] = {};
  std::uint32_t n_events = 0;  ///< 一共写过几条; 最新的在 events[(n_events - 1) % kMaxEvents]
  ClassView classes[kMaxClasses];
  BlockView blocks[kMaxBlocks];
  EventView events[kMaxEvents];
};

/// 相机画面最大多大 (任务程序先缩小再写进来)
inline constexpr int kImageMaxWidth = 640;
inline constexpr int kImageMaxHeight = 400;

/// 把 s 拷进固定长度的 char 数组 (UTF-8 截断在字符边界上, 末尾补 0)
void copy_text(char* dst, std::size_t size, std::string_view s);
template <std::size_t N>
void copy_text(char (&dst)[N], std::string_view s) {
  copy_text(dst, N, s);
}

/// 现在的时间 (Unix 毫秒)
std::int64_t unix_ms_now();

struct Shared;  // 共享内存里的布局 (board.cpp)

/// 写状态板 (任务程序用)。线程安全
class Publisher {
 public:
  /// 打开 (没有就建) 共享内存, 宣布 app 在运行, 清掉上一次的状态。打不开不抛 (ok() = false), 之后的调用什么都不做
  explicit Publisher(std::string_view app, std::string name = kBoardName);
  /// 心跳停掉、标记程序已退出 (最后的状态留着)
  ~Publisher();
  Publisher(const Publisher&) = delete;
  Publisher& operator=(const Publisher&) = delete;

  bool ok() const { return shared_ != nullptr; }

  /// 改状态: f 在锁里改一份副本, 改完整份写进去
  void update(const std::function<void(State&)>& f);
  /// 改 phase 和 activity (phase 变了才更新 phase_unix_ms)
  void phase(Phase p, std::string_view activity);
  /// 记一条事件 (界面上的滚动日志)
  void event(Level level, std::string_view text);
  /// 要人注意的事 (出错原因 + 怎么办), 大字显示; 空 text = 清掉
  void alert(Level level, std::string_view text, std::string_view hint = {});
  /// 相机画面 (BGR, 每像素 3 字节)。超过 kImageMaxWidth x kImageMaxHeight 的部分不要 (先缩小再给)
  void image(const std::uint8_t* bgr, int width, int height, std::size_t stride);
  /// 夹爪腕部相机画面 (BGR, 每像素 3 字节)。格式与 image() 相同
  void wrist_image(const std::uint8_t* bgr, int width, int height, std::size_t stride);
  /// 现在的状态 (副本)
  State state() const;
  /// 标记程序已经 (正常) 退出, 之后不再写。析构时会做; 要直接 _Exit 的程序 (第二次 Ctrl+C) 先调它, 界面就不会显示 "意外退出"
  void exited();

 private:
  void write_state();  // 调用时拿着 mu_

  std::string name_;
  Shared* shared_ = nullptr;
  mutable std::mutex mu_;
  std::mutex image_mu_;
  std::mutex wrist_mu_;
  std::unique_ptr<State> state_;
  std::atomic<bool> running_{true};
  std::thread heartbeat_;
};

/// 读状态板 (界面程序用)。不建共享内存, 也不往里写
class Reader {
 public:
  explicit Reader(std::string name = kBoardName);
  ~Reader();
  Reader(const Reader&) = delete;
  Reader& operator=(const Reader&) = delete;

  /// 读一份完整的状态。板还没有 (从没有程序写过) 返回 false
  bool read(State& out);
  /// 有程序在写: 进程还在、心跳 1.5 秒以内
  bool alive();
  /// 写的程序的进程号 (0 = 没有)
  int pid();
  /// 有比 seq 新的相机画面就拷出来 (bgr 是紧凑的 width*3 一行), 更新 seq, 返回 true
  bool image(std::vector<std::uint8_t>& bgr, int& width, int& height, std::uint64_t& seq, std::int64_t* unix_ms = nullptr);
  /// 有比 seq 新的夹爪腕部相机画面就拷出来, 更新 seq, 返回 true
  bool wrist_image(std::vector<std::uint8_t>& bgr, int& width, int& height, std::uint64_t& seq,
                   std::int64_t* unix_ms = nullptr);
  /// 状态改过几次 (界面用来判断要不要重画)
  std::uint64_t version();

 private:
  bool attach();  // 共享内存还没打开 / 被重建过就 (重新) 打开

  std::string name_;
  Shared* shared_ = nullptr;
  unsigned long inode_ = 0;
};

}  // namespace vision::hmi
