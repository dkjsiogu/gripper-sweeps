#pragma once

// 屏幕界面 (按 1024x600 的 7 寸屏设计; 屏幕更大时版面铺满: 相机画面跟着变大, 字不放大, 多出的高度给表格)。
//
// 两页: 平时是干活时看的识别页 (下面这些); 一局开始以后 (有分拣记录文件) 换成 "分拣记录" 页:
//   左边刚进盒的这一件 (大图、名称、序号、成功总数、储物盒), 右边和规则示例一样的表 序号 | 货物名称 | 图片 | 成功总数。
// 识别页 (没有待机页, 也不显示 IP、温度这些系统信息):
// 小屏、不能触摸、人站在一两步以外看, 信息这么排 (槽位表最显眼):
//   - 顶栏: 左边彩色状态标签 (运行 绿 / 准备 蓝 / 注意 黄 / 没运行 灰) + 一句 "正在干什么"; 右边时间。
//   - 左上 顶视相机 (D435i, 1024x600 时 640x360): 任务程序给的画面叠上识别到的积木。常驻视觉 (推积木) 时每块写上
//          颜色 + 形状; 夹爪分拣时是抓取顺序、下一块白框。任务程序没运行时是 hmi 自己开相机的实时画面 (不叠框)。
//   - 左下 侧边相机 (16:9) + 托盘上看到的: 几块、几块看不全、几类, 每一类几块。
//   - 右边 (整列) 槽位表: 像表格一样 6 行, 每行 槽位 | 颜色 | 形状 | 块数 (tools/slots.py 写的文件;
//          没有这个文件时用夹爪分拣程序写在状态板上的每一类第几格)。夹爪分拣连着下位机时上面多一张下位机卡片。
//   - 字号: 最小 18 px (次要的), 正文 22 px, 标题 28 px, 大数字 44 px。

#include <cstdint>
#include <string>
#include <vector>

#include "vision/hmi/board.hpp"
#include "vision/hmi/canvas.hpp"
#include "vision/hmi/font.hpp"
#include "vision/hmi/records.hpp"
#include "vision/hmi/slots.hpp"

namespace vision::hmi {

/// 屏幕交互按钮驱动的分拣任务状态
enum class TaskState { Idle, Running, Resetting };

/// 画一帧要的东西
struct View {
  const State* state = nullptr;  ///< 状态板上的内容; nullptr = 从没有程序写过
  bool alive = false;            ///< 有程序正在写 (任务程序运行中); false 时 state 是上次运行留下的
  bool crashed = false;          ///< 上次的程序没好好退出 (崩溃、被杀)
  const std::uint8_t* image = nullptr;  ///< 顶视相机画面 (BGR, 紧凑)
  int image_width = 0, image_height = 0;
  double image_age_s = 1e9;      ///< 顶视画面是多久以前的
  bool image_from_board = false; ///< 顶视画面是任务程序给的 (state 里积木的轮廓是对着这张画面的, 可以叠上去)
  const std::uint8_t* wrist = nullptr;  ///< 夹爪相机画面 (BGR, 紧凑)
  int wrist_width = 0, wrist_height = 0;
  double wrist_age_s = 1e9;      ///< 夹爪画面是多久以前的
  std::int64_t now_ms = 0;       ///< 现在 (Unix 毫秒)
  const std::vector<SlotEntry>* slots = nullptr;  ///< 槽位文件 (空表表示全部空槽; nullptr 时回退到状态板类别)
  const std::vector<RecordRow>* records = nullptr;  ///< 分拣记录 (非 nullptr = 画记录页, 空表 = 等第一件)
  TaskState task_state = TaskState::Idle;         ///< 当前由 HMI 按钮控制的分拣任务状态
  std::string task_hint;                          ///< 顶栏附加提示 (例如 "分拣运行中" / "已重置并归位")
};

class Ui {
 public:
  explicit Ui(const FontSet& fonts);
  void draw(Canvas& canvas, const View& view);
  /// 顶栏交互按钮的当前像素矩形 (由 draw() 更新, 供鼠标点击命中判定)
  Rect start_button() const { return start_btn_; }
  Rect reset_button() const { return reset_btn_; }

  static constexpr int kWidth = 1024, kHeight = 600;

 private:
  void top_bar(Canvas& c, const View& v);
  void camera_panel(Canvas& c, const Rect& r, const View& v);
  void map_panel(Canvas& c, const Rect& r, const State& s);
  void wrist_panel(Canvas& c, const Rect& r, const View& v);
  /// 储物盒槽位表: 6 行, 槽位 | 颜色 | 形状 | 块数
  void slots_card(Canvas& c, const Rect& r, const View& v);
  void gantry_card(Canvas& c, const Rect& r, const View& v);
  void progress_card(Canvas& c, const Rect& r, const View& v);
  /// 分拣记录页 (顶栏下面整块)
  void records_page(Canvas& c, const Rect& r, const View& v);
  void latest_card(Canvas& c, const Rect& r, const RecordRow* row);
  void records_table(Canvas& c, const Rect& r, const std::vector<RecordRow>& rows);

  Color class_color_of(const State& s, int cls) const;

  const Font& s_;    // 18 小字
  const Font& m_;    // 22 正文
  const Font& mb_;   // 22 粗
  const Font& l_;    // 28 粗, 标题
  const Font& num_;  // 30 等宽粗, 坐标、时间
  const Font& xl_;   // 44 粗, 大数字
  float w_ = kWidth, h_ = kHeight;  ///< 这一帧的版面大小 (画布大小, 至少 1024x600)
  Rect start_btn_{};                ///< 顶栏 "开始 [Space]" 按钮矩形
  Rect reset_btn_{};                ///< 顶栏 "重置 [R]" 按钮矩形
};

}  // namespace vision::hmi
