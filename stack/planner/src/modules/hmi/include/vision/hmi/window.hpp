#pragma once

// 显示画布的窗口 (X11)。Jetson 上开机进 GNOME 桌面以后由自启动项打开, 全屏盖在桌面上面。

#include <memory>
#include <string>
#include <vector>

#include "vision/hmi/canvas.hpp"

namespace vision::hmi {

struct InputEvent {
  enum class Type { Key, Click };
  Type type = Type::Key;
  int x = 0, y = 0;  ///< Type::Click 时的窗口像素坐标
  char key = 0;      ///< Type::Key: ' ' (Space 开始), 'r' (R/r 重置)
};

struct WindowOptions {
  bool fullscreen = true;    ///< 全屏 (告诉窗口管理器 _NET_WM_STATE_FULLSCREEN); false = 普通窗口 width x height
  int width = 1024, height = 600;
  bool hide_cursor = false;  ///< 显示鼠标指针, 支持鼠标点击按钮
  std::string title = "vision-hmi";
};

class Window {
 public:
  /// 连不上显示 (没有 DISPLAY、X 服务没起来) 抛 std::runtime_error
  explicit Window(const WindowOptions& options);
  ~Window();
  Window(const Window&) = delete;
  Window& operator=(const Window&) = delete;

  /// 现在窗口多大 (全屏时是屏幕的大小)
  int width() const;
  int height() const;
  /// 处理事件, 最多等 timeout_ms。返回 false = 该退出了 (按了 q / Esc、窗口被关、X 服务断了)
  bool pump(int timeout_ms);
  /// 取出自上次调用以来收到的按键和鼠标左键点击事件
  std::vector<InputEvent> take_events();
  /// 窗口要重画 (刚显示出来、被盖住又露出来、大小变了)。读了就清掉
  bool damaged();
  /// 把画布显示出来 (左上角对齐)
  void show(const Canvas& canvas);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vision::hmi
