#include "vision/hmi/board.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace vision::hmi {

namespace {

constexpr std::uint32_t kMagic = 0x494D4856;  // "VHMI"
constexpr std::uint32_t kLayout = 3;          // 改了 State / Shared 的布局就加一 (v3: kMaxClasses 8 -> 16)
constexpr std::int64_t kStaleNs = 1'500'000'000;

std::int64_t monotonic_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

}  // namespace

struct Shared {
  std::uint32_t magic;
  std::uint32_t layout;
  std::uint32_t size;
  std::atomic<std::int32_t> pid;            ///< 正在写的程序 (0 = 没有)
  std::atomic<std::int64_t> heartbeat_ns;   ///< CLOCK_MONOTONIC
  std::atomic<std::uint32_t> state_seq;     ///< 顺序锁: 单数 = 正在写
  std::atomic<std::uint32_t> image_seq;
  std::atomic<std::uint32_t> wrist_seq;
  std::atomic<std::uint64_t> state_count;   ///< 写过几次状态
  std::atomic<std::uint64_t> image_count;   ///< 写过几张 D435 画面
  std::atomic<std::uint64_t> wrist_count;   ///< 写过几张腕部相机画面
  State state;
  std::int32_t image_width;
  std::int32_t image_height;
  std::int64_t image_unix_ms;
  std::uint8_t image[kImageMaxWidth * kImageMaxHeight * 3];
  std::int32_t wrist_width;
  std::int32_t wrist_height;
  std::int64_t wrist_unix_ms;
  std::uint8_t wrist[kImageMaxWidth * kImageMaxHeight * 3];
};

static_assert(std::atomic<std::int64_t>::is_always_lock_free && std::atomic<std::uint32_t>::is_always_lock_free,
              "共享内存里的原子量要免锁 (跨进程)");

void copy_text(char* dst, std::size_t size, std::string_view s) {
  if (size == 0) return;
  std::size_t n = std::min(s.size(), size - 1);
  // 不要截在一个 UTF-8 字符中间
  while (n > 0 && n < s.size() && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
  std::memcpy(dst, s.data(), n);
  std::memset(dst + n, 0, size - n);
}

std::int64_t unix_ms_now() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// ---------------------------------------------------------------- Publisher

Publisher::Publisher(std::string_view app, std::string name) : name_(std::move(name)), state_(std::make_unique<State>()) {
  copy_text(state_->app, app);
  state_->started_unix_ms = state_->phase_unix_ms = unix_ms_now();
  state_->phase = Phase::Starting;

  int fd = shm_open(name_.c_str(), O_RDWR | O_CREAT, 0644);
  if (fd < 0) {
    std::fprintf(stderr, "[状态板] 打不开 %s: %s (屏幕上不会显示这个程序的状态)\n", name_.c_str(), std::strerror(errno));
    return;
  }
  struct stat st {};
  fstat(fd, &st);
  if (st.st_size != 0 && st.st_size != static_cast<off_t>(sizeof(Shared))) {
    // 别的版本建的 (布局不一样): 重建。还开着的界面会发现名字指向了新的一块, 重新打开
    close(fd);
    shm_unlink(name_.c_str());
    fd = shm_open(name_.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
      std::fprintf(stderr, "[状态板] 重建 %s 失败: %s\n", name_.c_str(), std::strerror(errno));
      return;
    }
    st.st_size = 0;
  }
  fchmod(fd, 0644);  // umask 可能去掉了别人的读权限
  if (st.st_size == 0 && ftruncate(fd, sizeof(Shared)) != 0) {
    std::fprintf(stderr, "[状态板] 设不了 %s 的大小: %s\n", name_.c_str(), std::strerror(errno));
    close(fd);
    return;
  }
  void* p = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) {
    std::fprintf(stderr, "[状态板] mmap 失败: %s\n", std::strerror(errno));
    return;
  }
  shared_ = static_cast<Shared*>(p);
  if (shared_->magic != kMagic || shared_->layout != kLayout || shared_->size != sizeof(Shared)) {
    // 新建的 (全是 0)
    shared_->layout = kLayout;
    shared_->size = sizeof(Shared);
    shared_->magic = kMagic;
  }
  shared_->pid.store(static_cast<std::int32_t>(getpid()), std::memory_order_release);
  shared_->heartbeat_ns.store(monotonic_ns(), std::memory_order_release);
  {
    std::lock_guard lock(mu_);
    write_state();
  }
  {
    // 清掉上一个程序留下的画面
    std::lock_guard lock(image_mu_);
    const std::uint32_t s = shared_->image_seq.load(std::memory_order_relaxed);
    shared_->image_seq.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    shared_->image_width = shared_->image_height = 0;
    shared_->image_count.fetch_add(1, std::memory_order_relaxed);
    shared_->image_seq.store(s + 2, std::memory_order_release);
  }
  {
    std::lock_guard lock(wrist_mu_);
    const std::uint32_t s = shared_->wrist_seq.load(std::memory_order_relaxed);
    shared_->wrist_seq.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    shared_->wrist_width = shared_->wrist_height = 0;
    shared_->wrist_count.fetch_add(1, std::memory_order_relaxed);
    shared_->wrist_seq.store(s + 2, std::memory_order_release);
  }
  heartbeat_ = std::thread([this] {
    const auto me = static_cast<std::int32_t>(getpid());
    int tick = 0;
    while (running_.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      if (++tick % 4 == 0 && shared_->pid.load(std::memory_order_acquire) == me)
        shared_->heartbeat_ns.store(monotonic_ns(), std::memory_order_release);
    }
  });
}

Publisher::~Publisher() {
  running_ = false;
  if (heartbeat_.joinable()) heartbeat_.join();
  if (!shared_) return;
  exited();
  munmap(shared_, sizeof(Shared));
}

void Publisher::exited() {
  if (!shared_) return;
  std::int32_t me = static_cast<std::int32_t>(getpid());
  shared_->pid.compare_exchange_strong(me, 0);  // 别的程序接管了就不动
}

void Publisher::write_state() {
  if (!shared_ || shared_->pid.load(std::memory_order_acquire) != static_cast<std::int32_t>(getpid())) return;
  const std::uint32_t s = shared_->state_seq.load(std::memory_order_relaxed);
  shared_->state_seq.store(s + 1, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  std::memcpy(static_cast<void*>(&shared_->state), state_.get(), sizeof(State));
  shared_->state_count.fetch_add(1, std::memory_order_relaxed);
  shared_->state_seq.store(s + 2, std::memory_order_release);
}

void Publisher::update(const std::function<void(State&)>& f) {
  std::lock_guard lock(mu_);
  f(*state_);
  write_state();
}

void Publisher::phase(Phase p, std::string_view activity) {
  std::lock_guard lock(mu_);
  if (state_->phase != p) state_->phase_unix_ms = unix_ms_now();
  state_->phase = p;
  copy_text(state_->activity, activity);
  write_state();
}

void Publisher::event(Level level, std::string_view text) {
  std::lock_guard lock(mu_);
  EventView& e = state_->events[state_->n_events % State::kMaxEvents];
  e.unix_ms = unix_ms_now();
  e.level = level;
  copy_text(e.text, text);
  ++state_->n_events;
  write_state();
}

void Publisher::alert(Level level, std::string_view text, std::string_view hint) {
  std::lock_guard lock(mu_);
  state_->alert_level = level;
  copy_text(state_->alert, text);
  copy_text(state_->hint, hint);
  write_state();
}

void Publisher::image(const std::uint8_t* bgr, int width, int height, std::size_t stride) {
  if (!shared_ || !bgr || width <= 0 || height <= 0) return;
  if (shared_->pid.load(std::memory_order_acquire) != static_cast<std::int32_t>(getpid())) return;
  const int w = std::min(width, kImageMaxWidth), h = std::min(height, kImageMaxHeight);
  std::lock_guard lock(image_mu_);
  const std::uint32_t s = shared_->image_seq.load(std::memory_order_relaxed);
  shared_->image_seq.store(s + 1, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  shared_->image_width = w;
  shared_->image_height = h;
  shared_->image_unix_ms = unix_ms_now();
  for (int y = 0; y < h; ++y)
    std::memcpy(shared_->image + static_cast<std::size_t>(y) * w * 3, bgr + static_cast<std::size_t>(y) * stride,
                static_cast<std::size_t>(w) * 3);
  shared_->image_count.fetch_add(1, std::memory_order_relaxed);
  shared_->image_seq.store(s + 2, std::memory_order_release);
}

void Publisher::wrist_image(const std::uint8_t* bgr, int width, int height, std::size_t stride) {
  if (!shared_ || !bgr || width <= 0 || height <= 0) return;
  if (shared_->pid.load(std::memory_order_acquire) != static_cast<std::int32_t>(getpid())) return;
  const int w = std::min(width, kImageMaxWidth), h = std::min(height, kImageMaxHeight);
  std::lock_guard lock(wrist_mu_);
  const std::uint32_t s = shared_->wrist_seq.load(std::memory_order_relaxed);
  shared_->wrist_seq.store(s + 1, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  shared_->wrist_width = w;
  shared_->wrist_height = h;
  shared_->wrist_unix_ms = unix_ms_now();
  for (int y = 0; y < h; ++y)
    std::memcpy(shared_->wrist + static_cast<std::size_t>(y) * w * 3, bgr + static_cast<std::size_t>(y) * stride,
                static_cast<std::size_t>(w) * 3);
  shared_->wrist_count.fetch_add(1, std::memory_order_relaxed);
  shared_->wrist_seq.store(s + 2, std::memory_order_release);
}

State Publisher::state() const {
  std::lock_guard lock(mu_);
  return *state_;
}

// ---------------------------------------------------------------- Reader

Reader::Reader(std::string name) : name_(std::move(name)) {}

Reader::~Reader() {
  if (shared_) munmap(shared_, sizeof(Shared));
}

bool Reader::attach() {
  struct stat st {};
  const std::string path = "/dev/shm" + name_;
  if (shared_) {
    // 写的程序可能把它删了重建 (布局变了): 名字指向的不是我们映射的那一块了就重新打开
    if (stat(path.c_str(), &st) == 0 && static_cast<unsigned long>(st.st_ino) == inode_) return true;
    munmap(shared_, sizeof(Shared));
    shared_ = nullptr;
  }
  const int fd = shm_open(name_.c_str(), O_RDONLY, 0);
  if (fd < 0) return false;
  if (fstat(fd, &st) != 0 || st.st_size != static_cast<off_t>(sizeof(Shared))) {
    close(fd);
    return false;
  }
  void* p = mmap(nullptr, sizeof(Shared), PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return false;
  auto* s = static_cast<Shared*>(p);
  if (s->magic != kMagic || s->layout != kLayout || s->size != sizeof(Shared)) {
    munmap(p, sizeof(Shared));
    return false;
  }
  shared_ = s;
  inode_ = static_cast<unsigned long>(st.st_ino);
  return true;
}

bool Reader::read(State& out) {
  if (!attach()) return false;
  for (int attempt = 0; attempt < 100; ++attempt) {
    const std::uint32_t s1 = shared_->state_seq.load(std::memory_order_acquire);
    if (s1 & 1) {
      std::this_thread::yield();
      continue;
    }
    std::memcpy(static_cast<void*>(&out), &shared_->state, sizeof(State));
    std::atomic_thread_fence(std::memory_order_acquire);
    if (shared_->state_seq.load(std::memory_order_relaxed) == s1) {
      // 字符串字段末尾一定有 0 (写的程序崩在半路也不会读出界)
      out.app[sizeof out.app - 1] = out.mode[sizeof out.mode - 1] = out.activity[sizeof out.activity - 1] = 0;
      out.alert[sizeof out.alert - 1] = out.hint[sizeof out.hint - 1] = 0;
      out.n_classes = std::min<std::uint8_t>(out.n_classes, State::kMaxClasses);
      out.n_blocks = std::min<std::uint8_t>(out.n_blocks, State::kMaxBlocks);
      for (auto& c : out.classes) c.label[sizeof c.label - 1] = 0;
      for (auto& b : out.blocks) {
        b.note[sizeof b.note - 1] = 0;
        b.n_image = std::min<std::uint8_t>(b.n_image, BlockView::kMaxPoints);
        b.n_map = std::min<std::uint8_t>(b.n_map, BlockView::kMaxPoints);
      }
      for (auto& e : out.events) e.text[sizeof e.text - 1] = 0;
      return true;
    }
  }
  return false;
}

int Reader::pid() {
  if (!attach()) return 0;
  return shared_->pid.load(std::memory_order_acquire);
}

bool Reader::alive() {
  const int p = pid();
  if (p <= 0) return false;
  if (kill(p, 0) != 0 && errno != EPERM) return false;  // 进程不在了 (崩溃、被杀)
  return monotonic_ns() - shared_->heartbeat_ns.load(std::memory_order_acquire) < kStaleNs;
}

std::uint64_t Reader::version() {
  if (!attach()) return 0;
  return shared_->state_count.load(std::memory_order_acquire) + (static_cast<std::uint64_t>(inode_) << 40);
}

bool Reader::image(std::vector<std::uint8_t>& bgr, int& width, int& height, std::uint64_t& seq, std::int64_t* unix_ms) {
  if (!attach()) return false;
  for (int attempt = 0; attempt < 20; ++attempt) {
    const std::uint32_t s1 = shared_->image_seq.load(std::memory_order_acquire);
    if (s1 & 1) {
      std::this_thread::yield();
      continue;
    }
    const std::uint64_t count = shared_->image_count.load(std::memory_order_relaxed);
    if (count == seq) return false;
    const int w = std::clamp(shared_->image_width, 0, kImageMaxWidth);
    const int h = std::clamp(shared_->image_height, 0, kImageMaxHeight);
    const std::int64_t t = shared_->image_unix_ms;
    bgr.resize(static_cast<std::size_t>(w) * h * 3);
    std::memcpy(bgr.data(), shared_->image, bgr.size());
    std::atomic_thread_fence(std::memory_order_acquire);
    if (shared_->image_seq.load(std::memory_order_relaxed) == s1) {
      width = w;
      height = h;
      seq = count;
      if (unix_ms) *unix_ms = t;
      return true;
    }
  }
  return false;
}

bool Reader::wrist_image(std::vector<std::uint8_t>& bgr, int& width, int& height, std::uint64_t& seq,
                         std::int64_t* unix_ms) {
  if (!attach()) return false;
  for (int attempt = 0; attempt < 20; ++attempt) {
    const std::uint32_t s1 = shared_->wrist_seq.load(std::memory_order_acquire);
    if (s1 & 1) {
      std::this_thread::yield();
      continue;
    }
    const std::uint64_t count = shared_->wrist_count.load(std::memory_order_relaxed);
    if (count == seq) return false;
    const int w = std::clamp(shared_->wrist_width, 0, kImageMaxWidth);
    const int h = std::clamp(shared_->wrist_height, 0, kImageMaxHeight);
    const std::int64_t t = shared_->wrist_unix_ms;
    bgr.resize(static_cast<std::size_t>(w) * h * 3);
    std::memcpy(bgr.data(), shared_->wrist, bgr.size());
    std::atomic_thread_fence(std::memory_order_acquire);
    if (shared_->wrist_seq.load(std::memory_order_relaxed) == s1) {
      width = w;
      height = h;
      seq = count;
      if (unix_ms) *unix_ms = t;
      return true;
    }
  }
  return false;
}

}  // namespace vision::hmi
