#pragma once

// 储物盒槽位表: 每个槽装的是哪一类积木 (颜色 + 形状)、已经进去几块。
// 推积木的程序 (tools/slots.py) 写一个文本文件, 屏幕界面读它画成表格。文本文件而不是状态板:
//   - 槽里有什么是机器上的实物, 程序重开、换了写状态板的程序都不该丢 (文件放在 <vision>/state/slots.txt);
//   - 写它的是 Python 脚本, 不用管共享内存的布局。
// 文件格式, 一行一个槽 ("#" 开头是注释, 没写的槽 = 空的):
//   # 槽位 类别 块数
//   1 black_cube 2
//   2 white_cylinder 1

#include <string>
#include <string_view>
#include <vector>

namespace vision::hmi {

/// 储物盒几个槽 (下位机 BOX_SLOT_CNT)
inline constexpr int kSlotCount = 6;

struct SlotEntry {
  int slot = 0;       ///< 1 ~ kSlotCount
  std::string label;  ///< 类别名 (black_cube ...; 界面翻成中文)
  int count = 0;      ///< 进去几块
};

/// 解析槽位表文本: 坏行、槽号越界的跳过, 同一个槽写了两次用后面的; 按槽号排好
std::vector<SlotEntry> parse_slots(std::string_view text);
/// 读槽位表文件; 没有这个文件 = 空表
std::vector<SlotEntry> read_slots_file(const std::string& path);

}  // namespace vision::hmi
