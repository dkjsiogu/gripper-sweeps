// 真相机的 "眼睛": 采集流水线 -> 积木识别 -> 手眼标定换算到龙门坐标

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "vision/detector/detector.hpp"
#include "vision/pipeline/capture_pipeline.hpp"
#include "vision/task/eye.hpp"

namespace vision::task {
namespace {

/// 识别一帧, 换算到龙门坐标。看不全的 (被挡住、出画面) 也报: 不抓它, 但它占着地方, 夹爪不能碰
std::vector<Target> recognize(detector::IDetector& detector, const HandEye& hand_eye, const Frame& frame,
                              std::vector<Obstacle>& obstacles) {
  std::vector<Target> targets;
  for (const auto& b : detector.detect(frame)) {
    Target t;
    t.label = b.label;
    t.score = b.score;
    t.visible = b.fully_visible();
    t.top = hand_eye.to_gantry(cv::Point3d(b.top.x, b.top.y, b.top.z));
    t.camera = {b.top.x, b.top.y, b.top.z};
    t.height = b.features.height;
    for (const auto& p : b.footprint) t.footprint.push_back(hand_eye.to_gantry(cv::Point3d(p.x, p.y, p.z)));
    for (const auto& p : b.ridge) t.ridge.push_back(hand_eye.to_gantry(cv::Point3d(p.x, p.y, p.z)));
    if (frame.image.cols > 0 && frame.image.rows > 0) {
      for (const auto& p : b.outline) {
        t.outline.push_back({p.x / static_cast<float>(frame.image.cols), p.y / static_cast<float>(frame.image.rows)});
      }
    }
    t.lab = {b.features.lab[0], b.features.lab[1], b.features.lab[2]};
    t.has_lab = true;
    t.shape = b.features.shape;
    t.shape_conf = b.features.shape_conf;
    t.shape_probs = b.features.shape_probs;
    t.shape_embed = b.features.shape_embed;
    t.length_mm = b.features.length;
    t.width_mm = b.features.width;
    t.fill = b.features.fill;
    targets.push_back(t);
  }
  obstacles.clear();
  for (const auto& b : detector.obstacles()) {
    obstacles.push_back({hand_eye.to_gantry(cv::Point3d(b.point.x, b.point.y, b.point.z)), b.height});
  }
  return targets;
}

/// 存下来的一帧 (离线检查识别和计划用): 每次 look() 都识别这一帧
class FrameEye final : public IEye {
 public:
  FrameEye(Frame frame, detector::IDetector& detector, HandEye hand_eye)
      : frame_(std::move(frame)), detector_(detector), hand_eye_(hand_eye) {}
  std::vector<Target> look() override { return recognize(detector_, hand_eye_, frame_, obstacles_); }
  std::vector<Obstacle> obstacles() const override { return obstacles_; }

 private:
  Frame frame_;
  detector::IDetector& detector_;
  HandEye hand_eye_;
  std::vector<Obstacle> obstacles_;
};

class CameraEye final : public IEye {
 public:
  CameraEye(CapturePipeline& pipeline, detector::IDetector& detector, HandEye hand_eye, CameraEyeOptions options)
      : pipeline_(pipeline), detector_(detector), hand_eye_(hand_eye), options_(options) {}

  std::vector<Target> look() override { return recognize(detector_, hand_eye_, settled_frame(), obstacles_); }

  std::vector<Obstacle> obstacles() const override { return obstacles_; }

 private:
  /// 等一帧龙门停稳之后才拍的图。邮箱里现成的那帧可能是龙门还在画面里、或者还在晃的时候拍的
  Frame settled_frame() {
    using namespace std::chrono;
    const auto settled = Clock::now() + milliseconds(options_.settle_ms);
    const auto deadline = settled + milliseconds(options_.frame_timeout_ms);
    Frame frame;
    while (true) {
      const auto left = duration_cast<milliseconds>(deadline - Clock::now()).count();
      if (left <= 0) {
        const std::string why = pipeline_.error();
        throw std::runtime_error("等不到相机的新画面" + (why.empty() ? std::string(" (相机断开了?)") : ": " + why));
      }
      if (!pipeline_.wait_frame(frame, seq_, static_cast<int>(left))) continue;
      const auto shot = frame.capture_timestamp != Clock::time_point{} ? frame.capture_timestamp
                                                                        : frame.host_timestamp;
      if (shot >= settled) return frame;
    }
  }

  CapturePipeline& pipeline_;
  detector::IDetector& detector_;
  HandEye hand_eye_;
  CameraEyeOptions options_;
  std::uint64_t seq_ = 0;
  std::vector<Obstacle> obstacles_;
};

}  // namespace

std::unique_ptr<IEye> make_frame_eye(Frame frame, detector::IDetector& detector, HandEye hand_eye) {
  return std::make_unique<FrameEye>(std::move(frame), detector, hand_eye);
}

std::unique_ptr<IEye> make_camera_eye(CapturePipeline& pipeline, detector::IDetector& detector, HandEye hand_eye,
                                      CameraEyeOptions options) {
  return std::make_unique<CameraEye>(pipeline, detector, hand_eye, options);
}

}  // namespace vision::task
