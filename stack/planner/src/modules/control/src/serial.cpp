// 串口 (Linux termios) 和文件描述符通道
#include <fcntl.h>
#include <linux/serial.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "vision/control/transport.hpp"

namespace vision::control {
namespace {

std::string sys_error(const std::string& what) { return what + ": " + std::strerror(errno); }

speed_t baud_constant(int baud) {
  switch (baud) {
    case 9600: return B9600;
    case 19200: return B19200;
    case 38400: return B38400;
    case 57600: return B57600;
    case 115200: return B115200;
    case 230400: return B230400;
    case 460800: return B460800;
    case 500000: return B500000;
    case 576000: return B576000;
    case 921600: return B921600;
    case 1000000: return B1000000;
    case 1152000: return B1152000;
    case 1500000: return B1500000;
    case 2000000: return B2000000;
    case 2500000: return B2500000;
    case 3000000: return B3000000;
    case 3500000: return B3500000;
    case 4000000: return B4000000;
    default: throw std::runtime_error("不支持的波特率 " + std::to_string(baud) + " (用 115200 / 921600 等标准值)");
  }
}

/// 打开的文件描述符, 最后一个用它的人负责关掉:
/// 收和发在两个线程里, 一边发现断开时, 另一边可能正在用同一个 fd (不能马上 close, 号码会被重新分配)
struct Fd {
  int fd;
  explicit Fd(int f) : fd(f) {}
  ~Fd() { ::close(fd); }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
};

/// 文件描述符通道。可以一个线程收、一个线程发, 同时进行。
/// opener 不为空时 (真串口), 设备断开后会扔掉旧的 fd, 下次收发时自动重新打开:
/// USB 虚拟串口在单片机复位时会消失再出现, 用 /dev/serial/by-id/... 或 /dev/gantry 这种符号链接能找到新的设备。
class FdTransport : public ITransport {
 public:
  FdTransport(int fd, std::string name, std::function<int()> opener = {})
      : fd_(std::make_shared<Fd>(fd)), name_(std::move(name)), opener_(std::move(opener)) {}

  void write(const std::uint8_t* data, std::size_t size) override {
    const auto h = handle();
    while (size > 0) {
      const ssize_t n = ::write(h->fd, data, size);
      if (n > 0) {
        data += n;
        size -= static_cast<std::size_t>(n);
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else if (n < 0 && errno == EAGAIN) {
        pollfd p{h->fd, POLLOUT, 0};
        if (::poll(&p, 1, 1000) <= 0) throw std::runtime_error(name_ + ": 发送超时");
      } else {
        lost(h, sys_error(name_ + ": 发送失败 (断开了?)"));
      }
    }
  }

  std::size_t read(std::uint8_t* buffer, std::size_t size, int timeout_ms) override {
    const auto h = handle();
    pollfd p{h->fd, POLLIN, 0};
    int r;
    do {
      r = ::poll(&p, 1, timeout_ms < 0 ? 0 : timeout_ms);
    } while (r < 0 && errno == EINTR);
    if (r < 0) throw std::runtime_error(sys_error(name_ + ": poll 失败"));
    if (r == 0) return 0;
    if (p.revents & (POLLERR | POLLNVAL)) lost(h, name_ + ": 设备出错 (断开了?)");
    const ssize_t n = ::read(h->fd, buffer, size);
    if (n < 0) {
      if (errno == EAGAIN || errno == EINTR) return 0;
      lost(h, sys_error(name_ + ": 接收失败 (断开了?)"));
    }
    if (n == 0 && (p.revents & POLLHUP)) lost(h, name_ + ": 对方已断开");
    return static_cast<std::size_t>(n);
  }

  void discard_input() override {
    const auto h = handle();
    if (::tcflush(h->fd, TCIFLUSH) != 0) {
      // 不是终端 (例如管道): 读空就行
      std::uint8_t buf[256];
      while (read(buf, sizeof(buf), 0) > 0) {
      }
    }
  }

  std::string describe() const override { return name_; }

 private:
  /// 当前的 fd; 断开过的话先重新打开 (打不开抛异常, 设备还没重新出现, 下次再试)
  std::shared_ptr<Fd> handle() {
    std::lock_guard lock(mutex_);
    if (!fd_) {
      if (!opener_) throw std::runtime_error(name_ + ": 已经关闭");
      fd_ = std::make_shared<Fd>(opener_());
    }
    return fd_;
  }

  /// 设备断开了: 能重新打开的话扔掉旧的 fd (不关的话, 重新插上的设备会变成 ttyACM1)
  [[noreturn]] void lost(const std::shared_ptr<Fd>& h, const std::string& message) {
    {
      std::lock_guard lock(mutex_);
      if (opener_ && fd_ == h) fd_.reset();
    }
    throw std::runtime_error(message);
  }

  std::mutex mutex_;  ///< 保护 fd_ 本身 (换成新的 / 扔掉); 收发不用锁
  std::shared_ptr<Fd> fd_;
  std::string name_;
  std::function<int()> opener_;
};

}  // namespace

std::unique_ptr<ITransport> wrap_fd(int fd, std::string name) {
  const int flags = ::fcntl(fd, F_GETFL);
  if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  return std::make_unique<FdTransport>(fd, std::move(name));
}

namespace {

/// 打开并配置串口, 返回 fd
int open_serial_fd(const std::string& device, speed_t speed) {
  const int fd = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    std::string hint;
    if (errno == EACCES) hint = " (没有权限: sudo usermod -aG dialout $USER, 然后重新登录)";
    if (errno == ENOENT) hint = " (设备不存在: 下位机插上了吗? ls /dev/ttyACM* /dev/ttyUSB*; /dev/gantry 要先在电脑上运行 tools/jetson_setup.sh setup_serial.sh)";
    throw std::runtime_error(sys_error("打不开串口 " + device) + hint);
  }
  auto fail = [&](const std::string& what) {
    const std::string msg = sys_error(device + ": " + what);
    ::close(fd);
    throw std::runtime_error(msg);
  };
  if (::ioctl(fd, TIOCEXCL) != 0) fail("独占打开失败");

  termios tio{};
  if (::tcgetattr(fd, &tio) != 0) fail("不是串口设备");
  ::cfmakeraw(&tio);
  tio.c_cflag |= CLOCAL | CREAD;
  tio.c_cflag &= ~(CSTOPB | PARENB | CRTSCTS);
  tio.c_cflag = (tio.c_cflag & ~CSIZE) | CS8;
  tio.c_iflag &= ~(IXON | IXOFF | IXANY);
  tio.c_cc[VMIN] = 0;
  tio.c_cc[VTIME] = 0;
  ::cfsetispeed(&tio, speed);
  ::cfsetospeed(&tio, speed);
  if (::tcsetattr(fd, TCSANOW, &tio) != 0) fail("设置波特率失败");

  // FTDI 之类的 USB 转串口默认攒 16 ms 才往上送, 打开低延迟模式 (不支持就算了)
  serial_struct ss{};
  if (::ioctl(fd, TIOCGSERIAL, &ss) == 0) {
    ss.flags |= ASYNC_LOW_LATENCY;
    ::ioctl(fd, TIOCSSERIAL, &ss);
  }
  ::tcflush(fd, TCIOFLUSH);
  return fd;
}

}  // namespace

std::unique_ptr<ITransport> open_serial(const std::string& device, int baud) {
  const speed_t speed = baud_constant(baud);
  auto opener = [device, speed] { return open_serial_fd(device, speed); };
  const int fd = opener();
  return std::make_unique<FdTransport>(fd, device + " @ " + std::to_string(baud), opener);
}

}  // namespace vision::control
