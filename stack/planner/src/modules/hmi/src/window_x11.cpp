#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "vision/hmi/window.hpp"

namespace vision::hmi {

struct Window::Impl {
  Display* dpy = nullptr;
  ::Window win = 0;
  GC gc = nullptr;
  Visual* visual = nullptr;
  int depth = 0;
  int width = 0, height = 0;
  bool damaged = true;
  bool closed = false;
  Atom wm_delete = 0;
  bool shuffle = false;  // 显示的像素排列和画布不一样, 要换
  std::vector<std::uint8_t> converted;
  std::vector<std::uint8_t> shown;  // 上一次显示的 (只发变了的块)
  int shown_w = 0, shown_h = 0;
  bool full = true;                 // 下一次整个发 (刚显示、被盖住又露出来)
  std::vector<InputEvent> events;   // 积攒的按键和鼠标左键点击事件
};

namespace {

int x_error_handler(Display*, XErrorEvent*) { return 0; }  // 不让个别请求出错就退出程序 (例如窗口管理器不支持某个属性)

int x_io_error_handler(Display*) {
  // X 服务断了 (注销、GNOME 重启): 这个处理函数返回后 Xlib 也会直接退出, 由外面的 hmi-session 重新启动
  std::fprintf(stderr, "hmi: 和显示 (X 服务) 的连接断了, 退出\n");
  _exit(3);
}

}  // namespace

Window::Window(const WindowOptions& o) : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.dpy = XOpenDisplay(nullptr);
  if (!m.dpy) throw std::runtime_error("连不上显示 (DISPLAY 没设或者 X 服务没起来)");
  XSetErrorHandler(x_error_handler);
  XSetIOErrorHandler(x_io_error_handler);
  const int screen = DefaultScreen(m.dpy);
  m.visual = DefaultVisual(m.dpy, screen);
  m.depth = DefaultDepth(m.dpy, screen);
  if (m.depth != 24 && m.depth != 32) {
    XCloseDisplay(m.dpy);
    throw std::runtime_error("显示的颜色深度是 " + std::to_string(m.depth) + " 位, 只支持 24 / 32 位");
  }
  m.shuffle = !(m.visual->red_mask == 0xFF0000 && m.visual->green_mask == 0x00FF00 && m.visual->blue_mask == 0x0000FF);
  m.width = o.fullscreen ? DisplayWidth(m.dpy, screen) : o.width;
  m.height = o.fullscreen ? DisplayHeight(m.dpy, screen) : o.height;

  XSetWindowAttributes attr{};
  attr.background_pixel = BlackPixel(m.dpy, screen);
  attr.event_mask = ExposureMask | StructureNotifyMask | VisibilityChangeMask | KeyPressMask | ButtonPressMask;
  m.win = XCreateWindow(m.dpy, RootWindow(m.dpy, screen), 0, 0, static_cast<unsigned>(m.width),
                        static_cast<unsigned>(m.height), 0, CopyFromParent, InputOutput, CopyFromParent,
                        CWBackPixel | CWEventMask, &attr);
  XStoreName(m.dpy, m.win, o.title.c_str());
  XClassHint cls{const_cast<char*>("vision-hmi"), const_cast<char*>("vision-hmi")};
  XSetClassHint(m.dpy, m.win, &cls);
  m.wm_delete = XInternAtom(m.dpy, "WM_DELETE_WINDOW", False);
  XSetWMProtocols(m.dpy, m.win, &m.wm_delete, 1);
  if (o.fullscreen) {
    const Atom state = XInternAtom(m.dpy, "_NET_WM_STATE", False);
    const Atom full = XInternAtom(m.dpy, "_NET_WM_STATE_FULLSCREEN", False);
    XChangeProperty(m.dpy, m.win, state, XA_ATOM, 32, PropModeReplace, reinterpret_cast<const unsigned char*>(&full), 1);
    // 全屏时请合成器别再合成 (少一次拷贝, GNOME 的 mutter 认这个)
    const long bypass = 1;
    XChangeProperty(m.dpy, m.win, XInternAtom(m.dpy, "_NET_WM_BYPASS_COMPOSITOR", False), XA_CARDINAL, 32,
                    PropModeReplace, reinterpret_cast<const unsigned char*>(&bypass), 1);
  } else {
    XSizeHints hints{};
    hints.flags = PMinSize | PMaxSize;
    hints.min_width = hints.max_width = m.width;
    hints.min_height = hints.max_height = m.height;
    XSetWMNormalHints(m.dpy, m.win, &hints);
  }
  if (o.hide_cursor) {
    static const char empty[1] = {0};
    const Pixmap blank = XCreateBitmapFromData(m.dpy, m.win, empty, 1, 1);
    XColor black{};
    const Cursor cursor = XCreatePixmapCursor(m.dpy, blank, blank, &black, &black, 0, 0);
    XDefineCursor(m.dpy, m.win, cursor);
    XFreePixmap(m.dpy, blank);
  }
  m.gc = XCreateGC(m.dpy, m.win, 0, nullptr);
  XMapRaised(m.dpy, m.win);
  XFlush(m.dpy);
}

Window::~Window() {
  Impl& m = *impl_;
  if (!m.dpy) return;
  if (m.gc) XFreeGC(m.dpy, m.gc);
  if (m.win) XDestroyWindow(m.dpy, m.win);
  XCloseDisplay(m.dpy);
}

int Window::width() const { return impl_->width; }
int Window::height() const { return impl_->height; }

bool Window::damaged() {
  const bool d = impl_->damaged;
  impl_->damaged = false;
  return d;
}

bool Window::pump(int timeout_ms) {
  Impl& m = *impl_;
  if (!XPending(m.dpy) && timeout_ms > 0) {
    pollfd pfd{ConnectionNumber(m.dpy), POLLIN, 0};
    poll(&pfd, 1, timeout_ms);
  }
  while (XPending(m.dpy)) {
    XEvent e;
    XNextEvent(m.dpy, &e);
    switch (e.type) {
      case Expose:
        if (e.xexpose.count == 0) m.damaged = m.full = true;
        break;
      case MapNotify:
      case VisibilityNotify:
        m.damaged = m.full = true;
        break;
      case ConfigureNotify:
        if (e.xconfigure.width != m.width || e.xconfigure.height != m.height) {
          m.width = e.xconfigure.width;
          m.height = e.xconfigure.height;
        }
        m.damaged = m.full = true;
        break;
      case KeyPress: {
        const KeySym k = XLookupKeysym(&e.xkey, 0);
        if (k == XK_q || k == XK_Escape) {
          m.closed = true;
        } else if (k == XK_space) {
          m.events.push_back({InputEvent::Type::Key, 0, 0, ' '});
        } else if (k == XK_r || k == XK_R) {
          m.events.push_back({InputEvent::Type::Key, 0, 0, 'r'});
        }
        break;
      }
      case ButtonPress: {
        if (e.xbutton.button == Button1) {
          m.events.push_back({InputEvent::Type::Click, e.xbutton.x, e.xbutton.y, 0});
        }
        break;
      }
      case ClientMessage:
        if (static_cast<Atom>(e.xclient.data.l[0]) == m.wm_delete) m.closed = true;
        break;
      default: break;
    }
  }
  return !m.closed;
}

std::vector<InputEvent> Window::take_events() {
  std::vector<InputEvent> out;
  out.swap(impl_->events);
  return out;
}

void Window::show(const Canvas& canvas) {
  Impl& m = *impl_;
  const int w = std::min(canvas.width(), m.width), h = std::min(canvas.height(), m.height);
  if (w <= 0 || h <= 0) return;
  char* data = reinterpret_cast<char*>(const_cast<std::uint8_t*>(canvas.data()));
  if (m.shuffle) {
    // 很少见 (例如 BGR 顺序的显示): 按掩码重新排
    m.converted.resize(static_cast<std::size_t>(canvas.width()) * canvas.height() * 4);
    auto shift = [](unsigned long mask) {
      int s = 0;
      while (mask && !(mask & 1)) mask >>= 1, ++s;
      return s;
    };
    const int rs = shift(m.visual->red_mask), gs = shift(m.visual->green_mask), bs = shift(m.visual->blue_mask);
    const std::uint8_t* in = canvas.data();
    auto* out = reinterpret_cast<std::uint32_t*>(m.converted.data());
    for (std::size_t i = 0; i < m.converted.size() / 4; ++i, in += 4)
      out[i] = (static_cast<std::uint32_t>(in[2]) << rs) | (static_cast<std::uint32_t>(in[1]) << gs) |
               (static_cast<std::uint32_t>(in[0]) << bs);
    data = reinterpret_cast<char*>(m.converted.data());
  }
  XImage* img = XCreateImage(m.dpy, m.visual, static_cast<unsigned>(m.depth), ZPixmap, 0, data,
                             static_cast<unsigned>(canvas.width()), static_cast<unsigned>(canvas.height()), 32,
                             static_cast<int>(canvas.stride()));
  if (!img) return;
  // 只发和上一帧不一样的块 (一般只有相机画面和几个数字在变), 少往 X 服务搬数据
  const std::size_t stride = canvas.stride();
  const bool full = m.full || m.shown_w != canvas.width() || m.shown_h != canvas.height();
  constexpr int kTileW = 128, kTileH = 40;
  for (int ty = 0; ty < h; ty += kTileH) {
    const int th = std::min(kTileH, h - ty);
    int run_start = -1;  // 一行里连着变了的块合成一次发
    for (int tx = 0; tx < w; tx += kTileW) {
      const int tw = std::min(kTileW, w - tx);
      bool changed = full;
      for (int y = ty; y < ty + th && !changed; ++y) {
        const std::size_t off = static_cast<std::size_t>(y) * stride + static_cast<std::size_t>(tx) * 4;
        changed = std::memcmp(canvas.data() + off, m.shown.data() + off, static_cast<std::size_t>(tw) * 4) != 0;
      }
      if (changed && run_start < 0) run_start = tx;
      if (!changed && run_start >= 0) {
        XPutImage(m.dpy, m.win, m.gc, img, run_start, ty, run_start, ty, static_cast<unsigned>(tx - run_start),
                  static_cast<unsigned>(th));
        run_start = -1;
      }
    }
    if (run_start >= 0) {
      XPutImage(m.dpy, m.win, m.gc, img, run_start, ty, run_start, ty, static_cast<unsigned>(w - run_start),
                static_cast<unsigned>(th));
    }
  }
  img->data = nullptr;  // 数据是画布的, 不让 XDestroyImage 释放
  XDestroyImage(img);
  XFlush(m.dpy);
  m.shown.assign(canvas.data(), canvas.data() + stride * static_cast<std::size_t>(canvas.height()));
  m.shown_w = canvas.width();
  m.shown_h = canvas.height();
  m.full = false;
}

}  // namespace vision::hmi
