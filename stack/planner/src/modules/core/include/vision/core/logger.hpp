#pragma once

#include <sstream>
#include <string>
#include <utility>

// 极简日志: vision::log::info("帧率 ", fps, " fps");
// 级别可用环境变量控制: VISION_LOG_LEVEL=debug|info|warn|error|off (默认 info)
namespace vision::log {

enum class Level { Debug = 0, Info, Warn, Error, Off };

void set_level(Level level);
Level level();

/// 输出一行日志 (线程安全)。一般直接用下面的 debug()/info()/warn()/error()
void write(Level level, const std::string& message);

template <typename... Args>
void print(Level lv, Args&&... args) {
  if (lv < level()) return;
  std::ostringstream os;
  (os << ... << std::forward<Args>(args));
  write(lv, os.str());
}

template <typename... Args>
void debug(Args&&... args) { print(Level::Debug, std::forward<Args>(args)...); }
template <typename... Args>
void info(Args&&... args) { print(Level::Info, std::forward<Args>(args)...); }
template <typename... Args>
void warn(Args&&... args) { print(Level::Warn, std::forward<Args>(args)...); }
template <typename... Args>
void error(Args&&... args) { print(Level::Error, std::forward<Args>(args)...); }

}  // namespace vision::log
