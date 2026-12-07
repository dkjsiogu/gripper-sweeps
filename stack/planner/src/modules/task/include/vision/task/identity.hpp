#pragma once

// 积木身份: 开始分拣之前 (龙门停着, 积木都不动) tools/identity_plan.py 认好的每块积木属于哪一组、放哪一格。
// 认身份要把每块积木拟合成立体 (几十秒), 分拣中途来不及; 中途每看一眼, 识别器报的积木按位置 (顶面中心)
// 和高度对上计划里的一块, 类别名换成组名, 分拣就按组放格子 (Bins 按组固定)。
//   对不上的 (叠在下面新露出来的、被碰动的) 类别名清空 = 不认识, 先不抓, 等最后再认一次。
//   放好的那块从计划里去掉: 叠着的两块, 上面那块拿走以后下面那块位置一样, 不能沿用上面那块的身份
//   (高度也要对得上, 双保险)。去掉要等下一次看确认它真的不在了: 没夹到、还在原地的, 分拣要靠它的类别名认出来。
//   识别器量的顶面中心、高度和立体模型的不完全一样 (尖顶的四面体识别器量 21 mm、模型 32 mm): 第一次对上时只比位置
//   (开始抓之前看的第一眼, 和拍静态画面时一模一样), 之后改用识别器自己量的位置、高度当基准, 每次对上都跟着更新位置
//   (被旁边的碰开几毫米也跟得上)。
//   被推开、滑掉 (离开原处超过 max_xy, 但在 max_track 以内、高度和颜色都一样) 的: 只有一对一、没有别的解释时才沿用原来的
//   身份 (分拣靠类别名认出 "夹起来又滑掉了")。两块积木都可能是它的就不认 (认错了放错格子, 一格白费)。
//   识别器漏报的 (躺着的五棱柱它认不出顶面, 当成了障碍): 计划里这块的立体 (identity_plan.py 拟合的) 在的地方
//   有够高的障碍点 = 它还在, 用立体的形状补一块进去, 它身上的障碍点去掉 (不然手指以为下面有障碍)。

#include <array>
#include <filesystem>
#include <string>
#include <vector>

#include "vision/task/eye.hpp"
#include "vision/task/sorter.hpp"

namespace vision::task {

/// 计划里的一块积木
struct IdentityBlock {
  double x = 0, y = 0;  ///< 顶面中心 (龙门坐标, mm)
  double height = 0;    ///< 顶面离托盘底面多高 (mm)
  std::string label;    ///< 组名; 空 = 不放 (说不准是哪一种, 或者格子不够)
  int slot = 0;         ///< 放储物盒第几格; 0 = 不放
  std::string why;      ///< 不放的原因
  std::string desc;     ///< 认出来是什么 (颜色、立体、尺寸), 给人看
  std::string kind;     ///< 立体的种类 (长方体、躺着的五棱柱 ...)
  double z_floor = 0;   ///< 它底下托盘底面的 Z (龙门坐标)
  std::vector<control::Position> footprint;  ///< 立体整块在 XY 上占的凸多边形 (龙门坐标, 拍静态画面时的位置)
  std::vector<control::Position> ridge;      ///< 顶上的棱 (躺着的三棱柱、五棱柱、圆柱), 空 = 没有
  std::array<float, 3> lab{0, 0, 0};         ///< 颜色 (Lab)
  bool has_lab = false;
  double x0 = 0, y0 = 0;  ///< 拍静态画面时的顶面中心 (footprint、ridge 是那时候的)
  bool anchored = false;  ///< 已经换成识别器量的位置、高度了 (第一次对上、整块看得见的时候)
  bool taken = false;   ///< 抓走了, 等下一次看确认 (还在原地 = 没夹到)
  bool gone = false;    ///< 确认不在了 (放进储物盒了), 不再对
};

/// 一组 (同形状同颜色)
struct IdentityGroup {
  std::string label;
  int slot = 0;
  int count = 0;
  bool unsure = false;  ///< 说不准的那块单独一组
};

class Identity {
 public:
  /// 读 identity_plan.py 写的 JSON。读不了抛 std::runtime_error
  static Identity load(const std::filesystem::path& path);

  /// 有格子的组 -> 每组放哪一格 (给 Bins 用: 固定分格, 没在里面的类别不抓)
  std::vector<Bin> bins() const;

  /// 识别器看到的积木按顶面中心 (max_xy 以内) 和高度 (max_height 以内; 还没换成识别器量的基准、或者识别器量不出高度时不比)
  /// 对上计划里的一块
  /// (一一对应, 近的先配), 类别名换成组名; 对上了但这块不放的, 类别名写成 "不放:<原因>"; 对不上的清空。
  /// 离原处超过 max_xy 的再按 max_track、高度、颜色找一遍 (被推开、滑掉的; 只认一对一的)。
  /// obstacles 不空时: 识别器漏报、但立体所在的地方有够高的障碍点的, 补一块进 seen, 它身上的障碍点从 obstacles 去掉。
  /// 抓走了的 (taken): 这次又对上了 (或者补出来了) = 没带走, 照旧; 没对上 = 真的拿走了, 以后不再对。返回对上了几块
  int relabel(std::vector<Target>& seen, std::vector<Obstacle>* obstacles = nullptr);

  /// 这一块抓走、放进储物盒了: 计划里同名、离它最近的那块记成 taken (下一次看确认)。返回找到了没有
  bool take(const Target& t);

  /// 计划里还没放好的、有格子的块数
  int pending() const;

  const std::vector<IdentityBlock>& blocks() const { return blocks_; }
  const std::vector<IdentityGroup>& groups() const { return groups_; }
  int score() const { return score_; }      ///< identity_plan.py 估的分数 (全放对的话)
  double seconds() const { return seconds_; }

  double max_xy = 10;          ///< 位置差多少以内算同一块 (mm); 积木中心之间至少隔 20 mm
  double max_height = 6;       ///< 高度差多少以内 (mm); 叠着的两块差一整块的高度
  double max_init_height = 16; ///< 首次锚定前允许的最大高度差 (mm; 兼容尖顶四面体 ~11 mm 差异, 拦住叠放高低块)
  double max_track = 40;       ///< 被推开、滑掉的: 离原处多远以内还找 (mm, 和分拣认 "滑掉了" 的范围一样)
  double max_ab = 12;          ///< 那时色度 (Lab 的 a b) 最多差多少 (识别器和 identity_plan.py 量的同一块差 3 以内)
  double max_l = 16;           ///< 那时亮度 (Lab 的 L) 最多差多少 (防黑方块 L≈4 与白积木 L≈70 色度相近而串台)
  int min_points = 50;         ///< 补漏报的: 立体在的地方至少有这么多比底面高的障碍点

  /// 测试用
  void add(IdentityBlock b) { blocks_.push_back(std::move(b)); }

 private:
  std::vector<IdentityBlock> blocks_;
  std::vector<IdentityGroup> groups_;
  int score_ = 0;
  double seconds_ = 0;
};

/// 包一层眼睛: 每看一眼都按身份改类别名 (Identity 要比它活得久)
class IdentityEye final : public IEye {
 public:
  IdentityEye(IEye& inner, Identity*& identity) : inner_(inner), identity_(identity) {}
  std::vector<Target> look() override;
  std::vector<Obstacle> obstacles() const override { return obstacles_; }
  /// 上一次看到的 (改过类别名的)
  const std::vector<Target>& last() const { return last_; }

 private:
  IEye& inner_;
  Identity*& identity_;  ///< 指向当前的身份 (中途再认一次会换)
  std::vector<Target> last_;
  std::vector<Obstacle> obstacles_;
};

}  // namespace vision::task
