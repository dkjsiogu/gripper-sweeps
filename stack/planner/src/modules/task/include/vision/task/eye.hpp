#pragma once

// "眼睛": 看一眼桌面, 告诉任务程序现在有哪些积木、各在龙门坐标的什么位置。
// 任务程序只认这个接口, 不关心背后是 "真相机 + 识别 + 手眼标定" 还是模拟。

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "vision/control/gantry.hpp"
#include "vision/task/hand_eye.hpp"

namespace vision {
class CapturePipeline;
struct Frame;
}
namespace vision::detector {
class IDetector;
}
namespace vision::control {
class SimGantry;
}

namespace vision::task {

/// 画面里的一个点, 按图像大小归一化 (0~1, 左上角是 0,0)
struct ImagePoint {
  float u = 0, v = 0;
};

/// 一块积木, 已经换算到龙门坐标
struct Target {
  std::string label;      ///< 类别名, 例如 "red_cube"; 空 = 不认识
  float score = 1;        ///< 置信度 0~1
  control::Position top;  ///< 顶面中心 (龙门坐标, mm)
  control::Position camera;  ///< 顶面中心在相机坐标系里 (mm, 手眼换算之前; 标定用。模拟的眼睛里和 top 一样)
  /// 识别器量的高度 (顶面离它旁边托盘底面多高, mm; 0 = 不知道)。托盘底面不平, 用它算这块积木底下的底面在哪
  double height = 0;
  /// 顶面轮廓 (龙门坐标, 凸多边形)。空 = 不知道多大 (只当成一个点)。算夹爪会不会碰到它用
  std::vector<control::Position> footprint;
  /// 顶上的棱的两个端点 (龙门坐标)。空 = 平顶。三角块侧躺、圆柱侧躺时有: 只能顺着棱夹两头的端面
  std::vector<control::Position> ridge;
  /// 整块都看得见: 没被前面的积木挡住, 也没出画面。看不全的不抓 (位置和类别不可靠), 但它占着地方
  bool visible = true;
  /// 这一块要夹到顶面以下多深 (mm; 0 = 用 SorterConfig::grip_depth)。立体模型认出尖顶、横躺的按最宽处算
  double grip_depth = 0;
  /// 这一块最浅可以只夹到顶面以下多深 (mm; 0 = 只按 grip_depth)。竖直侧面的块可以夹高处, 从高邻块中间下得去
  double grip_depth_min = 0;
  /// 顶面轮廓在彩色画面里的位置 (归一化 0~1)。只给屏幕显示用; 模拟的眼睛没有
  std::vector<ImagePoint> outline;
  /// 顶面平均颜色 (CIE Lab: L 0~100, a/b 约 -100~100)。供腕部相机视觉伺服和夹后判空按颜色锁定目标
  std::array<float, 3> lab{0, 0, 0};
  bool has_lab = false;
  /// YOLO-cls + 深度几何特征 (供腕部相机多视角概率融合与复核)
  std::string shape;
  float shape_conf = 0;
  std::vector<float> shape_probs;
  std::vector<float> shape_embed;
  float length_mm = 0;
  float width_mm = 0;
  float fill = 0;

  Target(std::string l = {}, float s = 1, control::Position t = {}) : label(std::move(l)), score(s), top(t) {}
};

/// 托盘上不是积木的高东西 (托盘的墙、凸起) 上的一个点, 已经换算到龙门坐标。手指不能压上去
struct Obstacle {
  control::Position top;  ///< 这一点 (龙门坐标, mm)
  double height = 0;      ///< 离旁边托盘底面多高 (mm)
};

class IEye {
 public:
  virtual ~IEye() = default;

  /// 看一眼, 返回现在托盘上的全部积木 (包括认不出来的、看不全的)。调用前龙门要已经停在不挡相机的地方
  virtual std::vector<Target> look() = 0;

  /// 上一次 look() 看到的障碍 (稀疏的点)。看不出来的眼睛返回空
  virtual std::vector<Obstacle> obstacles() const { return {}; }
};

struct CameraEyeOptions {
  int settle_ms = 150;          ///< 龙门停下后等多久再拍 (等晃动停下来)
  int frame_timeout_ms = 2000;  ///< 等不到新的一帧就报错
};

/// 真相机: 等一帧龙门停稳之后拍的图 -> 识别 -> 手眼标定换算到龙门坐标。
/// pipeline 和 detector 要比返回的对象活得久; pipeline 要已经 start()
std::unique_ptr<IEye> make_camera_eye(CapturePipeline& pipeline, detector::IDetector& detector, HandEye hand_eye,
                                      CameraEyeOptions options = {});

/// 存下来的一帧 (grab_one 存的): 每次 look() 都识别这一帧。离线检查识别和抓取计划用。detector 要比返回的对象活得久
std::unique_ptr<IEye> make_frame_eye(Frame frame, detector::IDetector& detector, HandEye hand_eye);

/// 模拟: 直接读模拟下位机桌面上的积木 (位置是准的), 不需要相机。用来测任务流程
std::unique_ptr<IEye> make_sim_eye(const control::SimGantry& sim);

}  // namespace vision::task
