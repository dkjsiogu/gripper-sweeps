#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace vision {

/// "只保留最新一个" 的邮箱: 生产者不断覆盖, 消费者每次只拿最新的。
/// 处理跟不上时旧帧直接丢掉, 保证处理的永远是最新画面 (延迟最低), 生产者永不阻塞。
template <typename T>
class LatestSlot {
 public:
  /// 放入新值。返回 true 表示覆盖掉了一个还没被取走的旧值
  bool publish(T value) {
    bool overwritten = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      overwritten = seq_ > 0 && !taken_;
      value_ = std::move(value);
      ++seq_;
      taken_ = false;
    }
    cv_.notify_all();
    return overwritten;
  }

  /// 等待序号比 last_seq 新的值。成功时更新 last_seq; 超时或已关闭返回 false
  bool wait_newer(T& out, std::uint64_t& last_seq, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, timeout, [&] { return closed_ || seq_ > last_seq; });
    if (seq_ <= last_seq) return false;
    out = value_;
    last_seq = seq_;
    taken_ = true;
    return true;
  }

  /// 唤醒所有等待者 (停止时调用)
  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  void reopen() {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = false;
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  T value_{};
  std::uint64_t seq_ = 0;
  bool taken_ = true;
  bool closed_ = false;
};

}  // namespace vision
