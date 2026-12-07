#pragma once

// 腕部广角相机视觉伺服与夹后判空模块:
//   - IWristEye: 供 Sorter 使用的抽象接口 (便于单元测试注入模拟腕部眼睛, 不依赖真相机)
//   - WristCamera: 真机 V4L2 (1280x720 MJPG) 共享采集线程 + OpenCV 8 参数有理畸变 3D 棱柱投影精定位
//                  + 两指间夹持颜色判空 + 实时画面叠加 HUD 回调 (同时供小屏双摄显示, 避免多进程抢占设备)

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "vision/control/gantry.hpp"
#include "vision/imgproc/color_gains.hpp"
#include "vision/task/eye.hpp"

namespace vision::detector {
class ShapeClassifier;
}

namespace vision::task {

struct Gripper;

/// 腕部相机近景去畸变形状分类结果
struct WristShapeResult {
  bool valid = false;
  std::string shape;
  float confidence = 0;
  std::vector<float> probs;
  std::vector<float> embed;
};

/// 腕部相机单帧精测结果
struct WristMeasurement {
  bool valid = false;
  double x = 0;           ///< 腕部相机精测出的目标顶面中心 X (龙门坐标, mm)
  double y = 0;           ///< 腕部相机精测出的目标顶面中心 Y (龙门坐标, mm)
  double residual_mm = 0; ///< 相对传入 target.top 的偏移距离 (mm)
  double area_ratio = 0;  ///< 观测轮廓面积 / 3D 棱柱预测投影面积
  double confidence = 0;  ///< 0 ~ 1
};

/// 夹后判空结果
enum class GraspCheck {
  Uncertain,  ///< 无法可靠判断 (无新帧 / 无色灰白积木 / 相机未就绪) -> 保守按已夹住放行
  Holding,    ///< 明确看到目标积木被夹在两指之间
  Empty,      ///< 明确空夹 / 积木已滑脱
};

/// 供任务层 (Sorter) 调用的腕部视觉接口
class IWristEye {
 public:
  virtual ~IWristEye() = default;

  /// 腕部相机已就绪且标定外参有效
  virtual bool ready() const = 0;

  /// 相机曝光 + USB 传输延迟估计 (秒), 用于按轨迹插值对齐拍摄瞬间龙门位姿
  virtual double latency_s() const { return 0.028; }

  /// 返回比 last_seq 更新的一帧距离现在的精确年龄 (秒, 基于 V4L2 单调时钟 + 固定曝光/伺服滞后); 无新帧返回 < 0
  virtual double fresh_frame_age_s(std::uint64_t last_seq) const {
    (void)last_seq;
    return latency_s();
  }

  /// 在最新一帧腕部画面里精测 target 的实际龙门 XY 中心。
  /// gantry_at_shot: 拍摄瞬间龙门位姿 (mm); roll_deg: 当前 Roll 舵机角;
  /// frame_seq: 传入上次处理过的帧序号, 无新帧时直接返回 valid = false
  virtual WristMeasurement measure(const Target& target, const control::Position& gantry_at_shot, double roll_deg,
                                   std::uint64_t& frame_seq) = 0;

  /// 夹住并拉开后检查两指之间是否确实夹着目标积木 (frame_seq 无新帧返回 Uncertain)
  virtual GraspCheck check_grasp(const Target& target, double roll_deg, const Gripper& gripper,
                                 std::uint64_t& frame_seq) = 0;

  /// 用腕部相机去畸变俯视裁剪 + YOLO-cls 识别 target 的几何形状 (被机身/夹爪遮挡或未加载模型返回 valid = false)
  virtual WristShapeResult classify_target(const Target& target, const control::Position& gantry_at_shot,
                                           std::uint64_t& frame_seq) {
    (void)target;
    (void)gantry_at_shot;
    (void)frame_seq;
    return {};
  }

  /// 将最新腕部画面里的近景俯视分类与 target 现有的 D435i+深度结果融合, 必要时改判 target.label (返回是否改判)
  virtual bool refine_target(Target& target, const control::Position& gantry_at_shot, float wrist_weight = 0.55f) {
    (void)target;
    (void)gantry_at_shot;
    (void)wrist_weight;
    return false;
  }

  /// 通知当前不在跟踪/判空阶段, 清除预览叠加框
  virtual void clear_overlay() {}
};

/// 腕部相机内参 + 6 自由度外参配置 (config/wrist_camera.yaml)
struct WristCameraConfig {
  int width = 1280;
  int height = 720;
  /// 相机倒着装 (camera.rotate: 180): 每帧先转 180 度再用; camera_matrix / dist_coeffs 已经换算成转过以后的
  bool rotate_180 = false;
  /// 打开相机后按顺序设的 V4L2 控制项 (camera.controls: 名字 -> 值; 名字是小写、空格换成下划线, 见 tools/uvc_ctrl.py)。
  /// 固定相机看固定的场景: 曝光、白平衡、对焦都要锁住, 和空托盘底图比才比得了
  std::vector<std::pair<std::string, int>> controls;
  /// 软件白平衡 (camera.color_gains: [b, g, r]): 转完 180 度马上乘, 预览、识别、存图用的都是乘过的
  ColorGains color_gains;
  cv::Mat camera_matrix;  ///< 3x3 CV_64F
  cv::Mat dist_coeffs;    ///< 1x8 (rational) 或 1x5 CV_64F
  cv::Mat rvec_cg;        ///< 3x1 CV_64F: 移动腕部模式 P_cam = R_cg * (P_gantry - g_carriage) + t_cg
  cv::Mat tvec_cg;        ///< 3x1 CV_64F
  cv::Mat rvec_cw;        ///< 3x1 CV_64F: 固定侧边模式 P_cam = R_cw * P_gantry + t_cw
  cv::Mat tvec_cw;        ///< 3x1 CV_64F
  bool is_fixed = false;  ///< true = 固定在托盘短边的侧边相机 (fixed 节点); false = 装在 Z 滑块上的腕部相机
  double fixed_error_px = 99.0;  ///< fixed 外参标定重投影误差 (px); > 3.5 时避免自动改判实时类别
  bool has_extrinsics = false;
  double latency_s = 0.028;
  int bracket_u = 760;    ///< 右下角绿色 3D 打印夹爪支架屏蔽区起始列
  int bracket_v = 600;    ///< 右下角绿色 3D 打印夹爪支架屏蔽区起始行
  int min_u = 380;        ///< 画面最左侧托盘外地板截止列
  int max_u = 1005;       ///< 画面右侧 Z 轴滑块机身遮挡区起始列
  int max_v = 465;        ///< 画面底部夹爪手指/螺栓遮挡区起始行
  int diag_uv_max = 1460; ///< 右下角夹爪/Roll 舵机前景斜边安全界 (要求 u + v <= diag_uv_max)
  int min_hold_px = 2400; ///< 夹持确认的最小目标色像素数 (实测夹住 10000~18000, 空夹 0~100)

  /// 从 wrist_camera.yaml 的 camera、extrinsics (旧移动腕部) 和 fixed (新固定侧边) 读取;
  /// 若 fixed 有效则优先进入固定侧边模式; 外参均缺失时 has_extrinsics = false (仍可用于预览)
  static WristCameraConfig from_yaml(const cv::FileNode& camera, const cv::FileNode& extrinsics,
                                     const cv::FileNode& fixed = {});
};

/// 真机腕部相机: 单一 V4L2 后台采集线程同时服务实时视觉伺服、夹后判空和 HMI 双摄预览
class WristCamera final : public IWristEye {
 public:
  using PreviewCallback = std::function<void(const cv::Mat& bgr)>;

  explicit WristCamera(WristCameraConfig config, PreviewCallback on_preview = {}, int preview_max_w = 640,
                       int preview_max_h = 400);
  ~WristCamera() override;
  WristCamera(const WristCamera&) = delete;
  WristCamera& operator=(const WristCamera&) = delete;

  bool ready() const override;
  double latency_s() const override { return cfg_.latency_s; }
  double fresh_frame_age_s(std::uint64_t last_seq) const override;

  WristMeasurement measure(const Target& target, const control::Position& gantry_at_shot, double roll_deg,
                           std::uint64_t& frame_seq) override;

  GraspCheck check_grasp(const Target& target, double roll_deg, const Gripper& gripper,
                         std::uint64_t& frame_seq) override;

  WristShapeResult classify_target(const Target& target, const control::Position& gantry_at_shot,
                                   std::uint64_t& frame_seq) override;

  bool refine_target(Target& target, const control::Position& gantry_at_shot, float wrist_weight = 0.55f) override;

  /// 注入与 D435i 识别器共享的 GPU TensorRT YOLO-cls 形状分类器
  void set_shape_classifier(std::shared_ptr<detector::ShapeClassifier> clf);

  /// 可选原图回调 (1280x720 BGR, 供 picker --watch 的 wrist_req 抓原图用)
  void set_raw_tap(PreviewCallback tap);

  /// 拷贝一份最新一帧 1280x720 BGR 原图 (已转正并乘过 color_gains), 无帧返回 false
  bool grab_latest(cv::Mat& out) const;

  bool is_fixed() const { return cfg_.is_fixed; }
  double fixed_error_px() const { return cfg_.fixed_error_px; }

  /// 与空托盘侧视底图 bg_side 在右半边固定斜坡区做相位相关, 检测支架是否偏移/撞歪; 无帧或尺寸不符返回 false
  bool check_drift_against(const cv::Mat& bg_side, double& dx, double& dy, double& resp) const;
  /// 纯算法接口: 直接比较两张侧视图 (供单元测试与离线检测)
  static bool check_drift_images(const cv::Mat& bg_side, const cv::Mat& cur_side, double& dx, double& dy, double& resp);
  /// 支架确认在原位: 相关度 >= kDriftMinResp (画面和底图对得上) 且偏移 <= kDriftMaxPx。
  /// 相关度实测: 同一支架 0.72~0.97 (斜坡卡白块 0.45~0.48), 换过支架 / 画面颠倒 0.003~0.20, 门限取 0.35 留足双边余量
  /// (和 tools/sidecam.py 同一规则)。相关度低时偏移量没有意义, 一律当 "不能确认" —— 撞得越歪相关度越低, 不能放行
  static constexpr double kDriftMaxPx = 2.0;
  static constexpr double kDriftMinResp = 0.35;
  static bool drift_ok(double dx, double dy, double resp) {
    return resp >= kDriftMinResp && std::hypot(dx, dy) <= kDriftMaxPx;
  }
  /// 在侧边预览画面持久显示支架偏移告警横幅
  void set_drift_warning(const std::string& msg);

  void clear_overlay() override;

  /// 纯算法接口 (便于单元测试直接喂合成/离线图验证 3D 棱柱投影 + 质心反解、判空与去畸变正射形状分类)
  WristMeasurement measure_image(const cv::Mat& bgr, const Target& target, const control::Position& gantry_at_shot,
                                 double roll_deg);
  GraspCheck check_grasp_image(const cv::Mat& bgr, const Target& target, double roll_deg, const Gripper& gripper);
  WristShapeResult classify_target_image(const cv::Mat& bgr, const Target& target,
                                         const control::Position& gantry_at_shot);

 private:
  struct HudState {
    std::chrono::steady_clock::time_point expires{};
    std::string label;
    cv::Scalar color{0, 255, 0};
    bool has_roi = false;
    cv::Rect roi;
    std::vector<cv::Point2f> pred_hull;
    bool has_pred = false;
    cv::Point2f pred_center{};
    bool has_obs = false;
    cv::Point2f obs_center{};
  };

  void capture_loop();
  bool latest_frame(cv::Mat& out, std::uint64_t& seq) const;
  void set_hud(HudState hud);
  void draw_hud(cv::Mat& bgr) const;

  bool project_prism_hull(const std::vector<cv::Point2d>& base_xy, double z_top, double height,
                          const control::Position& gantry, std::vector<cv::Point2f>& hull, cv::Point2d& centroid,
                          double& area) const;

  WristCameraConfig cfg_;
  PreviewCallback on_preview_;
  PreviewCallback raw_tap_;
  mutable std::mutex tap_mu_;
  mutable std::mutex clf_mu_;
  std::shared_ptr<detector::ShapeClassifier> shape_clf_;
  int preview_max_w_ = 640;
  int preview_max_h_ = 400;

  mutable std::mutex frame_mu_;
  cv::Mat latest_bgr_;
  std::uint64_t latest_seq_ = 0;
  double latest_shot_s_ = 0.0;  ///< CLOCK_MONOTONIC (秒)
  std::atomic<bool> opened_{false};

  mutable std::mutex hud_mu_;
  HudState hud_;

  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace vision::task
