// 文本行协议: 一行文字 <-> 结构体。解析下位机方向的规则照着 sorter_comm.c 的 ParseLine / ParseFloat 写
#include "vision/control/protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <vector>

namespace vision::control {
namespace {

constexpr const char* kCommandNames[] = {"",     "VEL",  "GRAB", "PLACE", "BOX", "STAT",
                                         "CALIB", "STOP", "MOVE", "ROLL",  "ZUP", "TRJ"};
constexpr const char* kStateNames[] = {"WAIT", "CALIB", "READY", "ERROR"};
constexpr const char* kRefusalNames[] = {"NOTREADY", "ARG", "CMD", "LINE", "SEQ"};
constexpr std::size_t kMaxLine = 95;    ///< 下位机一行最多收这么多字符 (LINE_MAX_LEN - 1)
constexpr std::size_t kMaxTokens = 11;  ///< 一行最多几个词 (MAX_TOKEN, TRJ 11 个)

/// 按分隔符切成词, 顺便转成大写 (协议不区分大小写)
std::vector<std::string> split(std::string_view line, std::string_view separators) {
  std::vector<std::string> words;
  std::size_t i = 0;
  while (i < line.size()) {
    if (separators.find(line[i]) != std::string_view::npos) {
      ++i;
      continue;
    }
    std::string w;
    for (; i < line.size() && separators.find(line[i]) == std::string_view::npos; ++i) {
      const char c = line[i];
      w += c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
    }
    words.push_back(std::move(w));
  }
  return words;
}

/// 下位机 ParseFloat 能接受的数: 可选正负号, 数字, 可选小数部分, 一共 1~9 位数字, 没有别的字符
std::optional<double> strict_number(const std::string& s) {
  std::size_t i = s.empty() || (s[0] != '-' && s[0] != '+') ? 0 : 1;
  int digits = 0;
  for (; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) ++digits;
  if (i < s.size() && s[i] == '.') {
    for (++i; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) ++digits;
  }
  if (i != s.size() || digits == 0 || digits > 9) return std::nullopt;
  return std::strtod(s.c_str(), nullptr);
}

/// 下位机发来的数: 宽松一点 (strtod 认得的都行)
std::optional<double> number(const std::string& s) {
  if (s.empty()) return std::nullopt;
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end != s.c_str() + s.size() || !std::isfinite(v)) return std::nullopt;
  return v;
}

std::optional<int> integer(const std::string& s) {
  const auto v = number(s);
  if (!v || *v != std::floor(*v) || std::fabs(*v) > 1e9) return std::nullopt;
  return static_cast<int>(*v);
}

template <typename Enum, std::size_t N>
std::optional<Enum> lookup(const char* const (&names)[N], const std::string& word, std::size_t first = 0) {
  for (std::size_t i = first; i < N; ++i) {
    if (word == names[i]) return static_cast<Enum>(i);
  }
  return std::nullopt;
}

/// 两位小数, 和下位机 PutFixed2 一样 (-0.00 写成 0.00)
std::string fixed2(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2f", std::fabs(v) < 0.005 ? 0.0 : v);
  return buf;
}

std::optional<Reply> parse_status(const std::vector<std::string>& w) {
  Reply r;
  r.kind = Reply::Kind::Status;
  const auto state = w.size() >= 2 ? lookup<GantryState>(kStateNames, w[1]) : std::nullopt;
  if (!state) return std::nullopt;
  GantryStatus& s = r.status;
  s.state = *state;
  for (std::size_t i = 2; i < w.size(); ++i) {
    const std::size_t eq = w[i].find('=');
    if (eq == std::string::npos) return std::nullopt;
    const std::string key = w[i].substr(0, eq), value = w[i].substr(eq + 1);
    const auto v = number(value);
    if (!v) return std::nullopt;
    if (key == "X") s.position.x = *v;
    else if (key == "Y") s.position.y = *v;
    else if (key == "Z") s.position.z = *v;
    else if (key == "VX") s.velocity.x = *v;
    else if (key == "VY") s.velocity.y = *v;
    else if (key == "VZ") s.velocity.z = *v;
    else if (key == "BOX") s.box = static_cast<int>(*v);
    else if (key == "GRIP") s.gripper = static_cast<Gripper>(std::clamp(static_cast<int>(*v), 0, 2));
    else if (key == "BUSY") s.busy = static_cast<std::uint8_t>(*v);
    else if (key == "ERR") s.fault = static_cast<int>(*v);
    else if (key == "ROLL") s.roll = *v;
    else if (key == "GP") s.grip_pulse = *v;
    // 不认识的字段跳过: 下位机以后加字段不影响
  }
  return r;
}

}  // namespace

const char* to_string(Command command) {
  const auto i = static_cast<std::size_t>(command);
  return i < std::size(kCommandNames) ? kCommandNames[i] : "?";
}

const char* to_string(GantryState state) {
  switch (state) {
    case GantryState::Waiting: return "等电机上线";
    case GantryState::Calibrating: return "标定中";
    case GantryState::Ready: return "就绪";
    case GantryState::Error: return "故障";
  }
  return "?";
}

const char* to_string(Gripper gripper) {
  switch (gripper) {
    case Gripper::Off: return "不出力";
    case Gripper::Open: return "张开";
    case Gripper::Closed: return "闭合";
  }
  return "?";
}

const char* to_string(Refusal refusal) {
  switch (refusal) {
    case Refusal::NotReady: return "还没标定好, 或者处于故障状态";
    case Refusal::BadArgument: return "参数不对";
    case Refusal::UnknownCommand: return "不认识的指令";
    case Refusal::LineTooLong: return "一行太长";
    case Refusal::Sequence: return "轨迹点的序号接不上、缓存满了, 或者没有正在走的轨迹";
  }
  return "?";
}

std::string describe_fault(int fault) {
  switch (fault) {
    case 0: return "没有故障";
    case 1: return "有电机掉线 (检查 CAN 线、电调供电)";
    case 2: return "标定时 X 方向没推到头";
    case 3: return "标定时 Y 方向没推到头";
    case 4: return "标定时 Z 方向没推到头";
    case 5: return "标定时储物盒转不到 1 号格";
    case kFaultStopped: return "收到急停指令";
    default: return "故障码 " + std::to_string(fault);
  }
}

std::string format(const Request& r) {
  std::string s = to_string(r.command);
  if (r.command == Command::Vel) {
    s += " " + fixed2(r.velocity.x) + " " + fixed2(r.velocity.y) + " " + fixed2(r.velocity.z);
  } else if (r.command == Command::Move) {
    s += " " + fixed2(r.target.x) + " " + fixed2(r.target.y) + " " + fixed2(r.target.z);
    if (r.speed < 0.995) s += " " + fixed2(std::clamp(r.speed, 0.02, 1.0));
  } else if (r.command == Command::Box) {
    s += " " + std::to_string(r.box);
  } else if (r.command == Command::Grab || r.command == Command::Place) {
    if (r.value != 0) s += " " + fixed2(r.value);
  } else if (r.command == Command::Roll) {
    s += " " + fixed2(r.value);
  } else if (r.command == Command::Zup) {
    s += " " + fixed2(r.value);
    if (r.current > 0) s += " " + std::to_string(r.current);
  } else if (r.command == Command::Trj) {
    const TrajectoryPoint& p = r.point;
    s += " " + std::to_string(p.index) + " " + fixed2(p.position.x) + " " + fixed2(p.position.y) + " " +
         fixed2(p.position.z) + " " + fixed2(p.roll < 0 ? -1.0 : p.roll) + " " + fixed2(p.velocity.x) + " " +
         fixed2(p.velocity.y) + " " + fixed2(p.velocity.z) + " " + fixed2(p.roll < 0 ? 0.0 : p.roll_rate) + " " +
         std::to_string(static_cast<int>(p.flags));
  }
  return s;
}

std::optional<Reply> parse_reply(std::string_view line) {
  const auto w = split(line, " \t\r\n");
  if (w.empty()) return std::nullopt;
  Reply r;
  const std::string& head = w[0];
  if (head == "STAT") return parse_status(w);

  if (head == "OK" || head == "DONE" || head == "FAIL") {
    const auto command = w.size() >= 2 ? lookup<Command>(kCommandNames, w[1], 1) : std::nullopt;
    if (!command) return std::nullopt;
    r.command = *command;
    r.kind = head == "OK" ? Reply::Kind::Accepted : head == "DONE" ? Reply::Kind::Done : Reply::Kind::Failed;
    if (r.kind == Reply::Kind::Accepted && r.command == Command::Vel && w.size() >= 5) {
      const auto x = number(w[2]), y = number(w[3]), z = number(w[4]);
      if (!x || !y || !z) return std::nullopt;
      r.velocity = {*x, *y, *z};
    } else if (r.kind == Reply::Kind::Accepted && r.command == Command::Move && w.size() >= 5) {
      const auto x = number(w[2]), y = number(w[3]), z = number(w[4]);
      if (!x || !y || !z) return std::nullopt;
      r.target = {*x, *y, *z};
    } else if (r.kind == Reply::Kind::Accepted && r.command == Command::Box && w.size() >= 3) {
      const auto box = integer(w[2]);
      if (!box) return std::nullopt;
      r.box = *box;
    } else if (r.kind == Reply::Kind::Accepted && r.command == Command::Trj) {
      const auto k = w.size() >= 4 ? integer(w[2]) : std::nullopt, n = w.size() >= 4 ? integer(w[3]) : std::nullopt;
      if (!k || !n) return std::nullopt;
      r.index = *k;
      r.queued = *n;
    } else if (r.kind == Reply::Kind::Accepted && w.size() >= 3 &&
               (r.command == Command::Grab || r.command == Command::Place || r.command == Command::Roll ||
                r.command == Command::Zup)) {
      const auto v = number(w[2]);
      if (!v) return std::nullopt;
      r.value = *v;
    }
    return r;
  }

  if (head == "ERR") {
    const auto refusal = w.size() >= 2 ? lookup<Refusal>(kRefusalNames, w[1]) : std::nullopt;
    if (!refusal) return std::nullopt;
    r.kind = Reply::Kind::Refused;
    r.refusal = *refusal;
    return r;
  }

  if (head == "EVT" && w.size() >= 2) {
    r.kind = Reply::Kind::Event;
    if (w[1] == "CALIB") {
      r.status.state = GantryState::Calibrating;
    } else if (w[1] == "READY") {
      r.status.state = GantryState::Ready;
    } else if (w[1] == "ERROR") {
      const auto fault = w.size() >= 3 ? integer(w[2]) : std::nullopt;
      if (!fault) return std::nullopt;
      r.status.state = GantryState::Error;
      r.status.fault = *fault;
    } else {
      return std::nullopt;
    }
    return r;
  }
  return std::nullopt;
}

std::string format(const Reply& r) {
  switch (r.kind) {
    case Reply::Kind::Accepted: {
      std::string s = std::string("OK ") + to_string(r.command);
      if (r.command == Command::Vel) {
        s += " " + fixed2(r.velocity.x) + " " + fixed2(r.velocity.y) + " " + fixed2(r.velocity.z);
      } else if (r.command == Command::Move) {
        s += " " + fixed2(r.target.x) + " " + fixed2(r.target.y) + " " + fixed2(r.target.z);
      } else if (r.command == Command::Box) {
        s += " " + std::to_string(r.box);
      } else if (r.command == Command::Grab || r.command == Command::Place || r.command == Command::Roll ||
                 r.command == Command::Zup) {
        s += " " + fixed2(r.value);
      } else if (r.command == Command::Trj) {
        s += " " + std::to_string(r.index) + " " + std::to_string(r.queued);
      }
      return s;
    }
    case Reply::Kind::Refused: return std::string("ERR ") + kRefusalNames[static_cast<int>(r.refusal)];
    case Reply::Kind::Done: return std::string("DONE ") + to_string(r.command);
    case Reply::Kind::Failed: return std::string("FAIL ") + to_string(r.command);
    case Reply::Kind::Event:
      switch (r.status.state) {
        case GantryState::Calibrating: return "EVT CALIB";
        case GantryState::Ready: return "EVT READY";
        default: return "EVT ERROR " + std::to_string(r.status.fault);
      }
    case Reply::Kind::Status: {
      const GantryStatus& s = r.status;
      return std::string("STAT ") + kStateNames[static_cast<int>(s.state)] + " X=" + fixed2(s.position.x) +
             " Y=" + fixed2(s.position.y) + " Z=" + fixed2(s.position.z) + " VX=" + fixed2(s.velocity.x) +
             " VY=" + fixed2(s.velocity.y) + " VZ=" + fixed2(s.velocity.z) + " BOX=" + std::to_string(s.box) +
             " GRIP=" + std::to_string(static_cast<int>(s.gripper)) + " BUSY=" + std::to_string(s.busy) +
             " ERR=" + std::to_string(s.fault) + " ROLL=" + fixed2(s.roll) + " GP=" + fixed2(s.grip_pulse);
    }
  }
  return {};
}

std::variant<Request, Refusal> parse_request(std::string_view line, int box_slots) {
  if (line.size() > kMaxLine) return Refusal::LineTooLong;
  const auto w = split(line, " ,\t");
  Request r;
  if (w.empty()) return r;  // 只有分隔符: 不理
  if (w.size() > kMaxTokens) return Refusal::BadArgument;
  if (w[0] == "?") {
    r.command = Command::Stat;
  } else if (const auto c = lookup<Command>(kCommandNames, w[0], 1)) {
    r.command = *c;
  } else {
    return Refusal::UnknownCommand;
  }

  switch (r.command) {
    case Command::Vel: {
      const auto x = w.size() == 4 ? strict_number(w[1]) : std::nullopt;
      const auto y = w.size() == 4 ? strict_number(w[2]) : std::nullopt;
      const auto z = w.size() == 4 ? strict_number(w[3]) : std::nullopt;
      if (!x || !y || !z) return Refusal::BadArgument;
      r.velocity = {*x, *y, *z};
      return r;
    }
    case Command::Move: {
      if (w.size() != 4 && w.size() != 5) return Refusal::BadArgument;
      const auto x = strict_number(w[1]), y = strict_number(w[2]), z = strict_number(w[3]);
      const auto f = w.size() == 5 ? strict_number(w[4]) : std::optional<double>(1.0);
      if (!x || !y || !z || !f || *f <= 0 || *f > 1) return Refusal::BadArgument;
      r.target = {*x, *y, *z};
      r.speed = *f;
      return r;
    }
    case Command::Box: {
      const auto box = w.size() == 2 ? strict_number(w[1]) : std::nullopt;
      if (!box || *box < 1 || *box > box_slots || *box != std::floor(*box)) return Refusal::BadArgument;
      r.box = static_cast<int>(*box);
      return r;
    }
    case Command::Grab:
    case Command::Place: {
      if (w.size() == 1) return r;  // 用默认的脉宽
      const auto p = w.size() == 2 ? strict_number(w[1]) : std::nullopt;
      if (!p || !(*p == -1 || (*p >= kGripperPulseMin && *p <= kGripperPulseMax))) return Refusal::BadArgument;
      r.value = *p;
      return r;
    }
    case Command::Roll: {
      const auto deg = w.size() == 2 ? strict_number(w[1]) : std::nullopt;
      if (!deg || *deg > kRollRange) return Refusal::BadArgument;
      r.value = *deg < 0 ? -1 : *deg;
      return r;
    }
    case Command::Zup: {
      if (w.size() != 2 && w.size() != 3) return Refusal::BadArgument;
      const auto mm = strict_number(w[1]);
      const auto i = w.size() == 3 ? strict_number(w[2]) : std::optional<double>(1.0);
      if (!mm || !(*mm > 0 && *mm <= kZupMax) || !i || !(*i > 0 && *i <= kZupCurrentMax)) return Refusal::BadArgument;
      r.value = *mm;
      r.current = w.size() == 3 ? static_cast<int>(*i) : 0;
      return r;
    }
    case Command::Trj: {  // TRJ k x y z r vx vy vz vr f
      if (w.size() != 11) return Refusal::BadArgument;
      double v[10];
      for (int i = 0; i < 10; ++i) {
        const auto x = strict_number(w[static_cast<std::size_t>(i) + 1]);
        if (!x) return Refusal::BadArgument;
        v[i] = *x;
      }
      if (v[0] < 0 || v[0] >= 1e7 || v[0] != std::floor(v[0])) return Refusal::BadArgument;
      if (v[9] < 0 || v[9] > 3 || v[9] != std::floor(v[9])) return Refusal::BadArgument;
      TrajectoryPoint& p = r.point;
      p.index = static_cast<int>(v[0]);
      p.position = {v[1], v[2], v[3]};
      p.roll = v[4];
      p.velocity = {v[5], v[6], v[7]};
      p.roll_rate = v[8];
      p.flags = static_cast<std::uint8_t>(v[9]);
      return r;
    }
    default:
      if (w.size() != 1) return Refusal::BadArgument;
      return r;
  }
}

}  // namespace vision::control
