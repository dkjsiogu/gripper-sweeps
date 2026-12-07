#pragma once

// 字节通道: 上位机和下位机之间收发原始字节。协议层 (Gantry) 只依赖这个接口,
// 所以串口、USB CDC、内存里的模拟链路 (测试用) 可以随便换。
// 一个线程收 (read)、另一个线程发 (write) 可以同时进行; 两个线程同时收 (或同时发) 不行。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace vision::control {

class ITransport {
 public:
  virtual ~ITransport() = default;

  /// 把 size 字节全部发出去 (失败抛 std::runtime_error)
  virtual void write(const std::uint8_t* data, std::size_t size) = 0;

  /// 最多等 timeout_ms 毫秒, 读到多少返回多少 (0 = 超时没数据)
  virtual std::size_t read(std::uint8_t* buffer, std::size_t size, int timeout_ms) = 0;

  /// 丢掉接收缓冲区里还没读的数据
  virtual void discard_input() = 0;

  /// 给人看的描述, 例如 "/dev/ttyUSB0 @ 115200"
  virtual std::string describe() const = 0;
};

/// 打开串口: 单片机自带 USB 的虚拟串口是 /dev/ttyACM0 (或者 jetson/setup_serial.sh 建的 /dev/gantry),
/// USB 转串口模块是 /dev/ttyUSB0, Jetson 40 针上的串口是 /dev/ttyTHS1。
/// 8N1, 无流控, 独占打开 (别的程序不能同时打开)。baud 支持 9600 ~ 4000000 的标准值 (USB 虚拟串口忽略波特率)。
/// 设备断开 (拔线、单片机复位) 后, 下次收发会自动按原来的路径重新打开; 打不开就抛异常, 再下次接着试。
std::unique_ptr<ITransport> open_serial(const std::string& device, int baud = 115200);

/// 包装一个已经打开的文件描述符 (例如伪终端), 析构时关闭它
std::unique_ptr<ITransport> wrap_fd(int fd, std::string name);

/// 一对在内存里连通的端点: A 写的数据 B 读得到, 反之亦然 (测试和模拟下位机用)
std::pair<std::unique_ptr<ITransport>, std::unique_ptr<ITransport>> make_loopback_pair();

}  // namespace vision::control
