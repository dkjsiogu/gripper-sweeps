#pragma once

// 假数据: 没有机器时看界面效果用。
//   demo_scenes()  几个固定的场景 (hmi --snapshot 存成 PNG)
//   run_demo()     不停地往状态板写一段假的分拣过程 (hmi --demo), 和真的任务程序走同一条路

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "vision/hmi/board.hpp"
#include "vision/hmi/slots.hpp"

namespace vision::hmi {

struct DemoScene {
  std::string name;
  bool has_state = false;
  bool alive = false;
  bool crashed = false;
  State state;
  std::vector<std::uint8_t> image;  ///< 顶视相机 BGR; 空 = 没有相机画面
  int image_width = 0, image_height = 0;
  bool image_from_board = false;    ///< 顶视画面是任务程序给的 (可以叠积木轮廓); false = hmi 自己开相机的画面
  std::vector<std::uint8_t> wrist;  ///< 夹爪相机 BGR; 空 = 没有
  int wrist_width = 0, wrist_height = 0;
  std::vector<SlotEntry> slots;     ///< 槽位表文件里的 (空 = 没有文件)
};

std::vector<DemoScene> demo_scenes(std::int64_t now_ms);

/// 一直写到 stop 变成 true
void run_demo(Publisher& publisher, const std::atomic<bool>& stop);

}  // namespace vision::hmi
