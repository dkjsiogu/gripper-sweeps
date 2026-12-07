#include "vision/core/logger.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>

namespace vision::log {
namespace {

Level level_from_env() {
  const char* env = std::getenv("VISION_LOG_LEVEL");
  if (!env) return Level::Info;
  const std::string v = env;
  if (v == "debug") return Level::Debug;
  if (v == "warn") return Level::Warn;
  if (v == "error") return Level::Error;
  if (v == "off") return Level::Off;
  return Level::Info;
}

std::atomic<Level>& current_level() {
  static std::atomic<Level> lv{level_from_env()};
  return lv;
}

const char* tag(Level lv) {
  switch (lv) {
    case Level::Debug: return "DEBUG";
    case Level::Info:  return "INFO ";
    case Level::Warn:  return "WARN ";
    case Level::Error: return "ERROR";
    default:           return "     ";
  }
}

}  // namespace

void set_level(Level lv) { current_level().store(lv); }
Level level() { return current_level().load(); }

void write(Level lv, const std::string& message) {
  using namespace std::chrono;
  const auto now = system_clock::now();
  const std::time_t t = system_clock::to_time_t(now);
  const auto ms = duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000;
  std::tm tm{};
  localtime_r(&t, &tm);

  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  std::clog << std::put_time(&tm, "%H:%M:%S") << '.' << std::setfill('0') << std::setw(3) << ms
            << std::setfill(' ') << " [" << tag(lv) << "] " << message << std::endl;
}

}  // namespace vision::log
