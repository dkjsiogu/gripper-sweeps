#include "vision/hmi/slots.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>

namespace vision::hmi {

std::vector<SlotEntry> parse_slots(std::string_view text) {
  std::map<int, SlotEntry> by_slot;
  std::istringstream in{std::string(text)};
  std::string line;
  while (std::getline(in, line)) {
    const auto start = line.find_first_not_of(" \t\r");
    if (start == std::string::npos || line[start] == '#') continue;
    std::istringstream fields(line);
    SlotEntry e;
    std::string extra;
    if (!(fields >> e.slot >> e.label >> e.count) || (fields >> extra)) continue;
    if (e.slot < 1 || e.slot > kSlotCount || e.count < 0 || e.label.empty() || e.label.size() > 64) continue;
    by_slot[e.slot] = e;
  }
  std::vector<SlotEntry> out;
  for (auto& [slot, e] : by_slot) out.push_back(std::move(e));
  return out;
}

std::vector<SlotEntry> read_slots_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  return parse_slots(ss.str());
}

}  // namespace vision::hmi
