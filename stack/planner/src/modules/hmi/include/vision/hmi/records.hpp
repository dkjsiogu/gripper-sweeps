#pragma once

// 分拣记录: 每分拣进盒一件, 分拣程序 (tools/records.py) 追加一行并存一张这件货物的图片, 屏幕画成 "分拣记录" 页。
// 分拣记录展示规则: 进盒后显示屏要显示 序号、货物名称、图片、分拣成功总数量, 显示完才能分拣下一件。
// 文件 <vision>/state/records.tsv, 一行一件, 制表符分开 ("#" 开头是注释):
//   序号 \t 储物盒号 \t 成功总数 \t 货物名称 \t 图片路径 (相对 records.tsv 所在目录, 可以为空)
// 屏幕把画出来的最新序号写到同目录 records.ack, 分拣程序等到它才做下一件。

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vision::hmi {

struct RecordEntry {
  int seq = 0;    ///< 第几件 (从 1 起)
  int slot = 0;   ///< 进了几号储物盒
  int total = 0;  ///< 到这一件为止分拣成功了几件
  std::string name;   ///< 货物名称 (中文, 例如 "红色五棱柱")
  std::string image;  ///< 图片路径 (相对记录文件的目录), 空 = 没图
};

/// 紧凑 BGR 图
struct Picture {
  int width = 0, height = 0;
  std::vector<std::uint8_t> bgr;
};

/// 屏幕上的一行: 记录 + 读好的图 (读不出来是 nullptr)
struct RecordRow {
  RecordEntry entry;
  const Picture* picture = nullptr;
};

/// 解析记录文本: 坏行跳过 (字段数不对、序号 / 总数不是正数、没有名字), 按文件里的顺序
std::vector<RecordEntry> parse_records(std::string_view text);
/// 读记录文件; 读不了 = 空
std::vector<RecordEntry> read_records_file(const std::string& path);
/// 读二进制 PPM (P6, 最大值 255, 不超过 4096 x 4096); 别的格式或读坏了返回 false
bool load_ppm(const std::string& path, Picture& out);
/// 把已经画出来的最新序号写进确认文件 (先写临时文件再改名)
bool write_ack(const std::string& path, int seq);

}  // namespace vision::hmi
