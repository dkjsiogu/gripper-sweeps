// 内存里的一对连通端点 (测试和模拟下位机用)
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>

#include "vision/control/transport.hpp"

namespace vision::control {
namespace {

struct Pipe {
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<std::uint8_t> bytes;
};

struct Shared {
  Pipe a_to_b, b_to_a;
};

class LoopbackEnd : public ITransport {
 public:
  LoopbackEnd(std::shared_ptr<Shared> shared, Pipe& out, Pipe& in, std::string name)
      : shared_(std::move(shared)), out_(out), in_(in), name_(std::move(name)) {}

  void write(const std::uint8_t* data, std::size_t size) override {
    {
      std::lock_guard lock(out_.mutex);
      out_.bytes.insert(out_.bytes.end(), data, data + size);
    }
    out_.cv.notify_all();
  }

  std::size_t read(std::uint8_t* buffer, std::size_t size, int timeout_ms) override {
    std::unique_lock lock(in_.mutex);
    in_.cv.wait_for(lock, std::chrono::milliseconds(timeout_ms < 0 ? 0 : timeout_ms),
                    [&] { return !in_.bytes.empty(); });
    std::size_t n = 0;
    while (n < size && !in_.bytes.empty()) {
      buffer[n++] = in_.bytes.front();
      in_.bytes.pop_front();
    }
    return n;
  }

  void discard_input() override {
    std::lock_guard lock(in_.mutex);
    in_.bytes.clear();
  }

  std::string describe() const override { return name_; }

 private:
  std::shared_ptr<Shared> shared_;
  Pipe& out_;
  Pipe& in_;
  std::string name_;
};

}  // namespace

std::pair<std::unique_ptr<ITransport>, std::unique_ptr<ITransport>> make_loopback_pair() {
  auto shared = std::make_shared<Shared>();
  auto a = std::make_unique<LoopbackEnd>(shared, shared->a_to_b, shared->b_to_a, "模拟链路");
  auto b = std::make_unique<LoopbackEnd>(shared, shared->b_to_a, shared->a_to_b, "模拟链路 (下位机端)");
  return {std::move(a), std::move(b)};
}

}  // namespace vision::control
